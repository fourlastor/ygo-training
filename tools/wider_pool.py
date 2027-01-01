"""A pool made wider: which of the new lists are learned and which are left out, the pairings that
share the duels by kind, the pairs a network is measured on, and what they say
(experiments/2026-12-25-wider-pool.md; experiments/commands/wider-pool.sh).

A list's theme or kind is read from files as tools/deck_clusters.py writes them: {"clusters":
{LIST: KIND}}. Of the new lists some themes are left out whole and, of every other theme with
enough of them, one list: what the network makes of those tells learning a deck from learning its
theme, and a theme from what carries to any deck.

  split THEMES NEW FIRST OUTPUT
                               {"learned": [...], "variants": [...], "themes": [...]}, of the new
                               lists of the folder NEW; no theme is left out whole that a list of
                               the folder FIRST comes near
  pairings KINDS THEMES SPLIT OUTPUT
                               weights of ordered pairings (`train --self-play-weights`) in which
                               every kind, of the first pool or the new lists, has as many seats
  shares OUTPUT SHARE=KINDS...   the same of groups of lists that each have their share of the seats,
                               every kind of a group alike within it: KINDS a file of kinds, a folder
                               of lists each a kind of its own, or `hand-made`, the library's decks
  suites KINDS THEMES SPLIT DIRECTORY
                               a suite a group, the hand-made decks one of them, each pair of its
                               lists played both ways round, so that how good the lists are cancels;
                               one more, "piloted", has the lists learned and their pilots in the
                               other seat, players that no network was trained with
  whole FILE                   whether a measure is one: fails where more than a case in a hundred
                               did, names those left out
  report DIRECTORY [--start NETWORK/POINT] [--apart NETWORK=NETWORK/POINT]
                               DIRECTORY/NETWORK/POINT/GROUP.json, by the readings fixed before;
                               and what the searches found that lie beside them, search-GROUP.json:
                               a game, and less where the network began on the same deals
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from champion_from_nothing_report import OF_A_SEARCH, Searched, searches_less

GROUPS = ("tournament", "learned", "variants", "themes", "hand-made", "piloted")
KEEPS = -0.015
CARRIES = 0.5
# The share of a Main Deck in common from which a theme counts as one the first pool plays.
NEAR = 0.35
# What is told of a search.
TOLD = ("won", "searched", "gain", "lead", "large", "asked")
# The share of a suite's cases that may fail, a card's script at fault, and are left out.
FAILED = 0.01


def clusters(path: Path) -> dict[str, str]:
    """Each list's kind."""
    return {name: str(kind) for name, kind in json.loads(path.read_text())["clusters"].items()}


def members(kinds: dict[str, str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = defaultdict(list)
    for name in sorted(kinds):
        found[kinds[name]].append(name)
    return dict(found)


def main_deck(path: Path) -> Counter[int]:
    """The cards of a list's Main Deck, by passcode."""
    found: Counter[int] = Counter()
    for line in path.read_text().splitlines():
        if line.startswith(("#extra", "!side")):
            break
        if line.strip().isdigit():
            found[int(line)] += 1
    return found


def nearest(new: Path, first: Path, themes: dict[str, str]) -> dict[str, float]:
    """For each theme, the most that a list of it shares of its Main Deck with one of the first
    pool."""
    pool = [main_deck(path) for path in sorted(first.glob("*.ydk"))]
    found: dict[str, float] = defaultdict(float)
    for name, theme in themes.items():
        deck = main_deck(new / f"{name}.ydk")
        shared = max((deck & other).total() for other in pool) / deck.total()
        found[theme] = max(found[theme], shared)
    return dict(found)


def split(
    themes: dict[str, str], near: dict[str, float], left_out: int, fewest: int, seed: int
) -> dict[str, list[str]]:
    """The new lists that are learned, those left out of a theme that is learned, and those of
    the themes left out whole, none of them a theme with ``NEAR`` of a Main Deck in common with a
    list of the first pool.  A theme gives up a list where it has at least ``fewest``."""
    draw, by = random.Random(seed), members(themes)
    whole = set(draw.sample([theme for theme in sorted(by) if near[theme] < NEAR], left_out))
    variants = [
        draw.choice(by[theme])
        for theme in sorted(by)
        if theme not in whole and len(by[theme]) >= fewest
    ]
    apart = set(variants)
    return {
        "learned": [x for x in sorted(themes) if themes[x] not in whole and x not in apart],
        "variants": sorted(variants),
        "themes": [x for x in sorted(themes) if themes[x] in whole],
    }


def pairings(
    kinds: dict[str, str], themes: dict[str, str], learned: list[str], count: int, seed: int
) -> dict[str, float]:
    """``count`` ordered pairings drawn with a kind for each seat, every kind alike, and a list of
    it, alike too: a pairing drawn twice weighs double."""
    pool = {f"first {name}": kind for name, kind in members(kinds).items()}
    pool |= {f"new {name}": kind for name, kind in members({x: themes[x] for x in learned}).items()}
    draw, names, found = random.Random(seed), sorted(pool), defaultdict(float)
    for _ in range(count):
        first, second = (draw.choice(pool[draw.choice(names)]) for _ in range(2))
        found[f"{first}>{second}"] += 1.0
    return dict(sorted(found.items()))


def shared(groups: list[tuple[float, dict[str, str]]], count: int, seed: int) -> dict[str, float]:
    """``count`` ordered pairings in which each group, of its share and the kind of each of its
    lists, has its share of the seats, every kind of it alike and every list of a kind: the places
    of a seat are handed out in turn, not drawn, so that no list has one fewer than another by
    luck; which meet is drawn."""
    if any(share <= 0 for share, _ in groups):
        raise ValueError("A group's share is above zero")
    named = [name for _, kinds in groups for name in kinds]
    if len(named) != len(set(named)):
        raise ValueError("A list is of two groups")
    whole = sum(share for share, _ in groups)
    weights = {
        name: share / whole / len(by) / len(by[kind])
        for share, kinds in groups
        for by in (members(kinds),)
        for name, kind in kinds.items()
    }
    draw, names = random.Random(seed), sorted(weights)
    sums = list(itertools.accumulate(weights[name] for name in names))
    seats = []
    for _ in range(2):
        start, at, seat = draw.random(), 0, []
        for place in range(count):
            mark = (place + start) / count * sums[-1]
            while at < len(names) - 1 and sums[at] <= mark:
                at += 1
            seat.append(names[at])
        draw.shuffle(seat)
        seats.append(seat)
    found: dict[str, float] = defaultdict(float)
    for first, second in zip(*seats):
        found[f"{first}>{second}"] += 1.0
    return dict(sorted(found.items()))


def kinds_of(named: str) -> dict[str, str]:
    """The kinds of a group of lists: of a file of them, or each list of a folder, or each of the
    library's decks, a kind of its own."""
    if named == "hand-made":
        return {name: name for name in hand_made()}
    path = Path(named)
    if path.is_dir():
        return {found.stem: found.stem for found in sorted(path.glob("*.ydk"))}
    return clusters(path)


def suite(
    name: str, lists: list[str], pairs: int, seed: int, other: str = "checkpoint"
) -> dict[str, Any]:
    """Pairs of the lists, each of them in as many as any other but one or two, played both ways
    round on the same deals against ``other``."""
    draw, cases, made = random.Random(f"{seed} {name}"), [], 0
    while made < pairs:
        order = lists[:]
        draw.shuffle(order)
        for first, second in zip(order[::2], order[1::2]):
            if made == pairs:
                break
            for way, (learner, opponent) in enumerate(((first, second), (second, first))):
                cases.append(
                    {
                        "name": f"{made}-{way}",
                        "learner": learner,
                        "opponent": opponent,
                        "opponent_policy": other,
                        "games": 2,
                        "seed_index": made,
                    }
                )
            made += 1
    return {"name": name, "primary": cases[0]["name"], "cases": cases}


def by_pair(path: Path) -> dict[int, float]:
    """The share won in each pair both ways of which were played."""
    found: dict[int, list[float]] = defaultdict(list)
    for name, case in json.loads(path.read_text())["records"][0]["evaluation_suite"].items():
        if "error_type" not in case:
            found[int(name.split("-")[0])].append(case["win_rate"])
    return {pair: statistics.mean(ways) for pair, ways in found.items() if len(ways) == 2}


def mean(values: list[float]) -> tuple[float, float]:
    """A mean and its standard error."""
    if len(values) < 2:
        return (values[0] if values else 0.0), 0.0
    return statistics.mean(values), statistics.stdev(values) / len(values) ** 0.5


def gain(new: dict[int, float], old: dict[int, float]) -> tuple[float, float]:
    """How much more is won than before, on the pairs both played."""
    return mean([new[pair] - old[pair] for pair in new.keys() & old.keys()])


def report(directory: Path, start: str, apart: dict[str, str] | None = None) -> dict[str, Any]:
    """Every network at every point on every group; its gain over where it began: ``start``,
    NETWORK/POINT, but for those of ``apart``, {NETWORK: NETWORK/POINT}, trained on the first pool
    alone."""
    apart = apart or {}
    played: dict[str, dict[str, dict[int, float]]] = defaultdict(dict)
    for path in sorted(directory.glob("*/*/*.json")):
        if path.stem in GROUPS:
            played["/".join(path.parts[-3:-1])][path.stem] = by_pair(path)
    found = {}
    for name, groups in played.items():
        began = apart.get(name.split("/")[0], start)
        before = played.get(began, {})
        found[name] = {
            group: {
                "pairs": len(pairs),
                "won": mean(list(pairs.values())),
                "gain": gain(pairs, before[group]) if group in before and name != began else None,
            }
            for group, pairs in groups.items()
        }
    return {
        "start": start,
        "networks": found,
        "readings": readings(found, start, played, apart),
        "searches": searches(directory, start),
    }


def searches(directory: Path, start: str) -> dict[str, dict[str, Any]]:
    """What the search found in each network searched, by the group its lists are of: a game
    (`Searched.told`), and less the network it began from, on the same deals."""
    read: dict[str, dict[str, Searched]] = defaultdict(dict)
    for path in sorted(directory.glob("*/*/search-*.json")):
        read[path.stem.removeprefix("search-")]["/".join(path.parts[-3:-1])] = Searched(path)
    return {
        group: {
            name: {
                "games": len(one.games),
                "found": one.told(),
                "less": searches_less([one], [some[start]])
                if name != start and start in some
                else None,
            }
            for name, one in sorted(some.items(), key=lambda x: x[0] != start)
        }
        for group, some in read.items()
    }


def readings(
    found: dict[str, Any],
    start: str,
    played: dict[str, dict[str, dict[int, float]]],
    apart: dict[str, str],
) -> list[str]:
    """What was fixed before the runs, for each arm at its last point."""
    last: dict[str, int] = {}
    for name in found:
        arm, _, point = name.partition("/")
        if name != start and name not in apart.values():
            last[arm] = max(last.get(arm, 0), int(point))
    said = []
    for arm, point in sorted(last.items()):
        groups = found[f"{arm}/{point}"]
        if any(not groups.get(group, {}).get("gain") for group in GROUPS[:4]):
            continue
        change, error = groups["tournament"]["gain"]
        if arm in apart:
            said.append(
                f"{arm}: as long on the first pool alone gives its lists {points(change, error)}, "
                f"the new ones {points(*groups['learned']['gain'])}"
            )
            continue
        won, error_won = groups["learned"]["won"]
        rose = groups["learned"]["gain"][0]
        level = "as well as" if won + 2 * error_won >= 0.5 else "not yet as well as"
        said.append(
            f"{arm}: it plays the new lists it learned {level} the other network does "
            f"({100 * won:.1f} ± {100 * error_won:.1f})"
        )
        if change - 2 * error >= KEEPS:
            keeps = "keeps"
        else:
            keeps = "loses" if change + 2 * error < KEEPS else "may lose"
        said.append(f"{arm}: it {keeps} the first pool's lists ({points(change, error)})")
        for group, what in (
            ("variants", "a list it never met of a theme it learned"),
            ("themes", "a theme it never met"),
        ):
            change, error = groups[group]["gain"]
            share = change / rose if rose > 0 else 0.0
            if change <= 2 * error:
                carries = "does not carry"
            else:
                carries = "carries" if share >= CARRIES else "carries in part"
            said.append(
                f"{arm}: practice {carries} to {what} ({points(change, error)}, "
                f"{100 * share:.0f}% of the gain with those it learned)"
            )
    arms = sorted(arm for arm in last if arm not in apart)
    for first, second in itertools.pairwise(arms):
        one, other = (played[f"{arm}/{last[arm]}"] for arm in (first, second))
        said += [
            f"{second} over {first}, {group}: {points(*gain(other[group], one[group]))}"
            for group in GROUPS
            if group in one and group in other
        ]
    return said


def points(value: float, error: float) -> str:
    return f"{100 * value:+.1f} ± {100 * error:.1f}"


def shown(result: dict[str, Any]) -> str:
    groups = [
        group for group in GROUPS if any(group in found for found in result["networks"].values())
    ]
    lines = [
        "won against the other network with the same lists, and the gain over " + result["start"]
    ]
    lines.append(f"{'':28}" + "".join(f"{group:>22}" for group in groups))
    for name, found in sorted(
        result["networks"].items(), key=lambda x: (x[0].split("/")[0], int(x[0].split("/")[1]))
    ):
        row = f"{name:28}"
        for group in groups:
            cell = ""
            if group in found:
                won, error = found[group]["won"]
                cell = f"{100 * won:.1f} ± {100 * error:.1f}"
                if found[group]["gain"]:
                    cell += f" ({100 * found[group]['gain'][0]:+.1f})"
            row += f"{cell:>22}"
        lines.append(row)
    lines += ["", *result["readings"]]
    for group, some in result.get("searches", {}).items():
        lines += ["", f"what the search finds a game, {group}, and less {result['start']}'s"]
        lines.append(f"{'':28}" + "".join(f"{OF_A_SEARCH[key]:>22}" for key in TOLD))
        for name, one in some.items():
            lines.append(f"{name:28}" + "".join(f"{_cell(one, key):>22}" for key in TOLD))
    return "\n".join(lines)


def _cell(one: dict[str, Any], key: str) -> str:
    digits = 2 if key == "large" else 1
    value, error = one["found"][key]
    if one["less"] is None:
        return f"{value:.{digits}f} ± {error:.{digits}f}"
    less, beside = one["less"][key]
    return f"{value:.{digits}f} ({less:+.{digits}f} ± {beside:.{digits}f})"


def hand_made() -> list[str]:
    """The library's own decks."""
    from ygo_training.environment import pool

    return sorted(pool(ROOT))


def written(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    splitting = commands.add_parser("split")
    for name in ("themes", "new", "first", "output"):
        splitting.add_argument(name, type=Path)
    splitting.add_argument("--left-out", type=int, default=13)
    splitting.add_argument("--fewest", type=int, default=4)
    splitting.add_argument("--seed", type=int, default=2025)
    pairing = commands.add_parser("pairings")
    for name in ("kinds", "themes", "split", "output"):
        pairing.add_argument(name, type=Path)
    pairing.add_argument("--count", type=int, default=60_000)
    pairing.add_argument("--seed", type=int, default=2025)
    sharing = commands.add_parser("shares")
    sharing.add_argument("output", type=Path)
    sharing.add_argument("groups", nargs="+", metavar="SHARE=KINDS")
    sharing.add_argument("--count", type=int, default=200_000)
    sharing.add_argument("--seed", type=int, default=2025)
    measuring = commands.add_parser("suites")
    for name in ("kinds", "themes", "split", "directory"):
        measuring.add_argument(name, type=Path)
    measuring.add_argument("--pairs", type=int, default=1000)
    measuring.add_argument("--seed", type=int, default=2025)
    reading = commands.add_parser("report")
    reading.add_argument("directory", type=Path)
    reading.add_argument("--start", default="taken/0")
    reading.add_argument(
        "--apart",
        action="append",
        default=[],
        metavar="NETWORK=NETWORK/POINT",
        help="a network of the first pool alone, and where it is counted from",
    )
    checking = commands.add_parser("whole")
    checking.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "split":
        themes = clusters(args.themes)
        near = nearest(args.new, args.first, themes)
        found = split(themes, near, args.left_out, args.fewest, args.seed)
        written(args.output, found)
        print(", ".join(f"{len(names)} {group}" for group, names in found.items()))
    elif args.command == "pairings":
        learned = json.loads(args.split.read_text())["learned"]
        found = pairings(
            clusters(args.kinds), clusters(args.themes), learned, args.count, args.seed
        )
        written(args.output, found)
        print(f"{len(found)} pairings")
    elif args.command == "shares":
        groups = [
            (float(share), kinds_of(named))
            for share, _, named in (x.partition("=") for x in args.groups)
        ]
        found = shared(groups, args.count, args.seed)
        written(args.output, found)
        print(
            f"{len(found)} pairings of {sum(len(kinds) for _, kinds in groups)} lists, "
            f"{sum(len(set(kinds.values())) for _, kinds in groups)} kinds"
        )
    elif args.command == "suites":
        groups = {"tournament": sorted(clusters(args.kinds)), **json.loads(args.split.read_text())}
        groups["hand-made"] = hand_made()
        for name, lists in groups.items():
            written(args.directory / f"{name}.json", suite(name, lists, args.pairs, args.seed))
        piloted = suite("piloted", groups["learned"], args.pairs, args.seed, "ygo-policies")
        written(args.directory / "piloted.json", piloted)
        print(", ".join(f"{name} {len(lists)}" for name, lists in groups.items()))
    elif args.command == "whole":
        cases = json.loads(args.file.read_text())["records"][0]["evaluation_suite"]
        failed = [name for name, case in cases.items() if "error_type" in case]
        if len(failed) > FAILED * len(cases):
            sys.exit(f"{len(failed)} of the {len(cases)} cases of {args.file} failed")
        if failed:
            print(f"{args.file}: left out, as they failed: {', '.join(failed)}")
    else:
        result = report(args.directory, args.start, dict(x.split("=", 1) for x in args.apart))
        written(args.directory / "report.json", result)
        print(shown(result))


if __name__ == "__main__":
    main()

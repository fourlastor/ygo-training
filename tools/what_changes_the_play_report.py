"""What one change makes of a theme's champion, beside the plain one
(experiments/2026-12-25-what-changes-the-play.md; experiments/commands/what-changes-the-play.sh).

    uv run python tools/what_changes_the_play_report.py [ARM ...] [--output REPORT.json]

For each arm made (a folder of ARMS) and each theme in it, by the record's readings:

1. Its large mistakes a game in its search after 4,000 updates less the plain champion's, game by
   game on the same deals: it pays (0.10 or more under, and by two standard errors), does not
   (less than 0.05 under), or perhaps. Where both were searched again on other deals
   (`search-SEED.json` beside the first), read there too, and once more on all the games.
2. Its points on the theme's measure less the plain champion's at the same updates: weaker (1.5
   points or more under), no weaker, or stronger (2.0 or more over).
3. How far its odds of the better answer have moved from the start's, at the large mistakes of the
   start's search less where the other answer is no better (a lead under 5 points), and that less
   the plain champion's at the same decisions: what the early look of `drills` reads.

What it could not find is left out. An arm that makes a champion's last updates again (`BEGUN`) is
read by all its updates, those before it begins and its own.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from champion_from_nothing_report import LARGE, Searched, less, over_lists, searches_less
from theme_champion_report import LAST, TAKEN, Theme

ARMS = ROOT / "analysis/gen-3/what-changes-the-play"
PLAIN = ROOT / "analysis/gen-3/theme-champion"
END, EARLY = 4000, 1000
# The arms that make a champion's last updates again, and after how many of its updates they begin.
BEGUN = {"released": 3000, "settled": 3000}
# A lead under so many points: the search's answer is no better than the first choice there.
NO_BETTER = 5.0
PAYS, DOES_NOT, ERRORS = 0.10, 0.05, 2.0
WEAKER, STRONGER = 1.5, 2.0
GOES_ON = 0.10


def mistakes(less_: tuple[float, float]) -> str:
    """The first reading, of the large mistakes a game less the plain champion's and its error."""
    under, error = -less_[0], less_[1]
    # As the numbers told, of two digits.
    if round(under, 2) >= PAYS and under >= ERRORS * error:
        return "it pays"
    return "it does not" if round(under, 2) < DOES_NOT else "perhaps"


def strength(points: float) -> str:
    if round(points, 1) <= -WEAKER:
        return "weaker"
    return "stronger" if round(points, 1) >= STRONGER else "no weaker"


def clustered(values: list[float], games: list[int]) -> tuple[float, float]:
    """The mean of values of decisions and its error, the game the unit."""
    mean = sum(values) / len(values)
    sums: dict[int, float] = {}
    for value, game in zip(values, games, strict=True):
        sums[game] = sums.get(game, 0.0) + value - mean
    return mean, math.sqrt(sum(each * each for each in sums.values())) / len(values)


def moved(path: Path) -> dict[str, dict[tuple[int, int], tuple[float, float]]]:
    """Of an asked.json (`tools/every_answer.py mistakes`), by network, at every decision where the
    search left the start's first choice: its lead in points, and how far that network's odds of
    the search's answer over that choice have moved from the start's."""
    found: dict[str, dict[tuple[int, int], tuple[float, float]]] = {}

    def odds(told: list[float]) -> float:
        return math.log(max(told[1], 1e-9)) - math.log(max(told[2], 1e-9))

    for row in json.loads(path.read_text(encoding="utf8"))["decisions"]:
        if row["chosen"] == row["first"] or row["lead"] is None:
            continue
        asked = row["asked"]
        for name, told in asked.items():
            if name != "start" and told is not None and asked["start"] is not None:
                at = (int(row["game"]), int(row["before"]))
                found.setdefault(name, {})[at] = (
                    100 * float(row["lead"]),
                    odds(told) - odds(asked["start"]),
                )
    return found


def learned(moves: dict[tuple[int, int], tuple[float, float]]) -> tuple[float, float]:
    """How far the odds moved at the large mistakes less where the other answer is no better."""
    means = []
    for wanted in (lambda lead: lead >= LARGE, lambda lead: lead < NO_BETTER):
        some = [(move, game) for (game, _), (lead, move) in moves.items() if wanted(lead)]
        means.append(clustered([move for move, _ in some], [game for _, game in some]))
    (at, at_error), (off, off_error) = means
    return at - off, math.hypot(at_error, off_error)


def all_together(searches: list[Searched]) -> Searched:
    """Searches on different deals as one, each game kept apart by its search and its place there."""
    whole = copy.copy(searches[0])
    whole.games = {
        (place, game): told
        for place, one in enumerate(searches)
        for game, told in one.games.items()
    }
    return whole


def beside(one: Searched, other: Searched) -> dict[str, Any]:
    """An arm's search and the plain champion's on the same deals, by the first reading."""
    apart = searches_less([one], [other])
    return {
        "arm": one.told(),
        "plain": other.told(),
        "less": apart,
        "reading": mistakes(apart["large"]),
    }


def begun(arm: str) -> int:
    """After how many of a champion's updates an arm begins, one of several changes too."""
    return max(BEGUN.get(change, 0) for change in arm.split("+"))


def read(arm: Theme, plain: Theme, before: int = 0) -> dict[str, Any]:
    told: dict[str, Any] = {"points": {}, "odds": {}}
    for run in arm.runs(arm.way):
        ours = arm.folder / run / str(END - before) / "search.json"
        theirs = plain.folder / run / str(END) / "search.json"
        if ours.is_file() and theirs.is_file():
            both = [(Searched(ours), Searched(theirs))]
            told["search"] = beside(*both[0])
            for more in sorted(ours.parent.glob("search-*.json")):
                if (theirs.parent / more.name).is_file():
                    both.append((Searched(more), Searched(theirs.parent / more.name)))
                    told.setdefault("again", {})[more.stem.split("-", 1)[1]] = beside(*both[-1])
            if len(both) > 1:
                told["searches"] = beside(*(all_together(list(some)) for some in zip(*both)))
        for made in arm.points():
            point = before + made
            measured = arm.rates([run], made), plain.rates([run], point)
            if all(measured):
                # With the lists it trained on, as the plain champion's own readings are.
                ours, theirs = ({own: each[0][own] for own in plain.trained} for each in measured)
                gap, error = over_lists(less(ours, theirs))
                rates = [over_lists(each)[0] for each in (ours, theirs)]
                told["points"][point] = {"arm": rates[0], "plain": rates[1], "less": (gap, error)}
                if point == END:
                    told["points"][point]["reading"] = strength(gap)
    asked = [each.folder / TAKEN / str(LAST) / "asked.json" for each in (arm, plain)]
    if all(path.is_file() for path in asked):
        ours, theirs = map(moved, asked)
        if before:
            named = (name.rsplit("-", 1) for name in list(ours))
            ours = {f"{run}-{before + int(made)}": ours[f"{run}-{made}"] for run, made in named}
        for name in sorted(ours.keys() & theirs.keys(), key=lambda name: (len(name), name)):
            both = ours[name].keys() & theirs[name].keys()
            apart = {
                at: (ours[name][at][0], ours[name][at][1] - theirs[name][at][1]) for at in both
            }
            told["odds"][name] = {
                "arm": learned(ours[name]),
                "plain": learned(theirs[name]),
                "less": learned(apart),
            }
    return told


def lines_of(arm: str, theme: str, told: dict[str, Any]) -> list[str]:
    def pair(found: tuple[float, float], digits: int = 2, sign: str = "+") -> str:
        return f"{found[0]:{sign}.{digits}f} ± {found[1]:.{digits}f}"

    lines = [f"{arm}, {theme}"]
    on_other_deals = [
        (f"on the deals of {seed}, ", found) for seed, found in told.get("again", {}).items()
    ]
    if "searches" in told:
        on_other_deals.append(("on all of them, ", told["searches"]))
    for deals, search in [("", told["search"]), *on_other_deals] if "search" in told else []:
        ours, theirs, apart = search["arm"], search["plain"], search["less"]
        lines.append(
            f"  {deals}large mistakes a game {ours['large'][0]:.2f}, the plain champion's "
            f"{theirs['large'][0]:.2f}: {pair(apart['large'], 3)}: {search['reading']}"
        )
        lines.append(
            f"  what the search gains {ours['gain'][0]:.1f} points, {theirs['gain'][0]:.1f}: "
            f"{pair(apart['gain'], 1)}"
        )
        # Practice mends the kind of decision it practises, and hardly another.
        lines.append(
            "  of the large mistakes, "
            + "; ".join(
                f"{words} {ours[kind][0]:.2f}, {theirs[kind][0]:.2f}: {pair(apart[kind], 3)}"
                for kind, words in (("main", "Main Phase commands"), ("windows", "chain windows"))
            )
        )
    for point, found in told["points"].items():
        lines.append(
            f"  after {point:,} updates {found['arm']:.1f}% of its games, {found['plain']:.1f}%: "
            f"{pair(found['less'], 1)}" + (f": {found['reading']}" if "reading" in found else "")
        )
    for name, found in told["odds"].items():
        lines.append(
            f"  the odds of the better answer, {name}: {pair(found['arm'])} at the start's "
            f"mistakes, the plain champion's {pair(found['plain'])}: {pair(found['less'])}"
        )
        if name.endswith(f"-{EARLY}"):
            goes = round(found["less"][0], 2) >= GOES_ON
            lines[-1] += f" (an early look {'goes on' if goes else 'stops'})"
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--folder", type=Path, default=ARMS)
    parser.add_argument("--plain", type=Path, default=PLAIN)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    names = args.arms or sorted(
        path.name for path in args.folder.iterdir() if any(path.glob("*/lists.json"))
    )
    found: dict[str, Any] = {}
    for arm in names:
        for folder in sorted(path.parent for path in (args.folder / arm).glob("*/lists.json")):
            told = read(Theme(folder), Theme(args.plain / folder.name), begun(arm))
            found.setdefault(arm, {})[folder.name] = told
            print("\n".join(lines_of(arm, folder.name, told)))
    if args.output is not None:
        args.output.write_text(json.dumps(found, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

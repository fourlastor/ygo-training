"""What specialists of a pairing of themes gain and carry
(experiments/2026-12-26-specialists-of-two-themes.md): the readings fixed before any was made,
over what experiments/commands/theme-specialists.sh measures.

A specialist learned one kind's lists against every list of one other kind. It is read on the
champion's own suite and deals: in its own pairing beside its start and beside the champion that met
every list, at 4,000 and at 8,000 updates; elsewhere, for what it forgets; and by its large mistakes on
the games against that kind of the champion's own search.

    python tools/theme_specialists_report.py --out OUT --name blackwing --against 1 2 4 5 6 7 \\
        --points 480 240 60 --measured MEASURED --longer LONGER --kinds KINDS
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from champion_from_nothing_report import Searched
from from_nothing_report import pairings
from network_search import centre_and_error

# The first reading's marks, in points: a gain that pays, at READ updates; and the champion's own
# after 8,000, which a gain that does not pay stays under.
READ, PAYS, ERRORS = 240, 8.0, 2.0
# The third's, in large mistakes a game.
ERRS_LESS = 0.10
CHAMPION = "champion at 8,000"
Table = dict[tuple[str, str], float]


def table(path: Path) -> Table | None:
    """The share of its games each list wins of each opponent, in points."""
    found = pairings(path)
    return None if not found else {pair: 100 * won for pair, (won, _) in found.items()}


def apart(ours: Table, theirs: Table, own: set[str], others: set[str]) -> float:
    """Our points less theirs, the pairs of these lists each alike."""
    found = [ours[pair] - theirs[pair] for pair in ours if pair[0] in own and pair[1] in others]
    return sum(found) / len(found)


def pays(gain: float, beside: tuple[float, float], champion: float) -> str:
    """The first reading of the specialists' mean gain, what they gain less the champion with its
    error, and the champion's own gain."""
    if gain >= PAYS and beside[0] >= ERRORS * beside[1]:
        return "pays"
    return "does not" if gain < champion else "perhaps"


def errs(difference: tuple[float, float]) -> str:
    """The third reading, of large mistakes a game less the champion's."""
    if difference[0] <= -ERRS_LESS and difference[0] <= -ERRORS * difference[1]:
        return "err less"
    return "do not" if difference[0] > -ERRS_LESS / 2 else "perhaps"


def games_of(paths: list[Path], against: dict[int, set[str]]) -> dict[tuple[int, int, int], float]:
    """Each game's large mistakes in the searches, by its deals, its kind and its index: those
    against a list of one of the kinds, both of whose duels came to an end."""
    found: dict[tuple[int, int, int], float] = {}
    for path in paths:
        told = json.loads(path.read_text(encoding="utf8"))
        opponent = {int(game["index"]): str(game["opponent"]) for game in told["games"]}
        for index, game in Searched(path).games.items():
            for kind, lists in against.items():
                if opponent[index] in lists:
                    found[int(told["seed"]), kind, index] = game["large"]
    return found


def large(ours: dict, theirs: dict) -> dict[str, list[float]]:
    """Large mistakes a game on the deals both came to an end on, and ours less theirs."""
    shared = sorted(set(ours) & set(theirs))
    return {
        "ours": list(centre_and_error([ours[one] for one in shared])),
        "theirs": list(centre_and_error([theirs[one] for one in shared])),
        "less": list(centre_and_error([ours[one] - theirs[one] for one in shared])),
        "games": [len(shared)],
    }


def report(
    out: Path,
    name: str,
    against: list[int],
    points: list[int],
    measured: Path,
    longer: Path,
    kinds: Path,
) -> dict[str, Any]:
    """The readings that can be read of what is measured."""
    clusters = json.loads(kinds.read_text(encoding="utf8"))["clusters"]
    lists = {kind: {one for one, of in clusters.items() if of == kind} for kind in against}
    told_lists = json.loads((measured / "lists.json").read_text(encoding="utf8"))
    met, new = set(told_lists["measured"]), set(told_lists["new"])
    start = table(measured / "taken/16000/recipe-32000.json")
    champions = {
        "champion at 4,000": measured / "continued-2016/4000",
        CHAMPION: longer / "4000",
    }
    won = {one: table(folder / "recipe-32000.json") for one, folder in champions.items()}
    assert start is not None and all(won.values())
    every = {other for _, other in start}
    told: dict[str, Any] = {"start": {}, "champions": {}, "points": {}}
    for kind in against:
        here = [value for (own, other), value in start.items() if other in lists[kind]]
        told["start"][kind] = sum(here) / len(here)
    for one, shares in won.items():
        told["champions"][one] = {
            kind: apart(shares, start, met | new, lists[kind]) for kind in against
        }
    for point in sorted(points):
        ours = {
            kind: table(out / f"{name}-vs-{kind}" / str(point) / "recipe-32000.json")
            for kind in against
        }
        if any(one is None for one in ours.values()):
            continue
        gains = {kind: apart(ours[kind], start, met | new, lists[kind]) for kind in against}
        found: dict[str, Any] = {
            "gains": gains,
            "gain": list(centre_and_error(list(gains.values()))),
            "lists met": sum(apart(ours[k], start, met, lists[k]) for k in against) / len(against),
            "lists new": sum(apart(ours[k], start, new, lists[k]) for k in against) / len(against),
            "elsewhere": list(
                centre_and_error(
                    [apart(ours[k], start, met | new, every - lists[k]) for k in against]
                )
            ),
        }
        for one, gained in told["champions"].items():
            found[f"less {one}"] = list(centre_and_error([gains[k] - gained[k] for k in against]))
        if point == READ:
            whole = told["champions"][CHAMPION]
            found["reading"] = pays(
                found["gain"][0], found[f"less {CHAMPION}"], sum(whole.values()) / len(whole)
            )
        told["points"][str(point)] = found
    searched = {
        "start": [measured / "taken/16000/search.json"],
        "champion at 4,000": sorted((measured / "continued-2016/4000").glob("search*.json")),
        CHAMPION: sorted((longer / "4000").glob("search*.json")),
    }
    told["large"] = {}
    theirs = {one: games_of(paths, lists) for one, paths in searched.items()}
    for one in ("champion at 4,000", CHAMPION):
        told["large"][one] = {"start": large(theirs[one], theirs["start"])}
    for point in sorted(points):
        files = [
            path
            for kind in against
            for path in sorted((out / f"{name}-vs-{kind}" / str(point)).glob("search*.json"))
        ]
        if len(files) < len(against):
            continue
        ours_large: dict[tuple[int, int, int], float] = {}
        for kind in against:
            folder = out / f"{name}-vs-{kind}" / str(point)
            ours_large |= games_of(sorted(folder.glob("search*.json")), {kind: lists[kind]})
        beside = {one: large(ours_large, games) for one, games in theirs.items()}
        told["large"][str(point)] = {**beside, "reading": errs(tuple(beside[CHAMPION]["less"]))}
    return told


def lines_of(told: dict[str, Any]) -> list[str]:
    def pair(found: list[float], digits: int = 1) -> str:
        return f"{found[0]:+.{digits}f} ± {found[1]:.{digits}f}"

    against = list(told["start"])
    lines = [
        "points gained in the pairing, by the other seat's kind: " + " ".join(map(str, against))
    ]
    lines.append("   the start wins      " + " ".join(f"{told['start'][k]:6.1f}" for k in against))
    for one, gained in told["champions"].items():
        mean = sum(gained.values()) / len(gained)
        lines.append(
            f"   {one:<19} " + " ".join(f"{gained[k]:+6.1f}" for k in against) + f"   {mean:+.1f}"
        )
    for point, found in told["points"].items():
        lines.append(
            f"   specialists at {point:<5}" + " ".join(f"{found['gains'][k]:+6.1f}" for k in against)
            + f"   {pair(found['gain'])}"
        )  # fmt: skip
    for point, found in told["points"].items():
        beside = ", ".join(
            f"{pair(found[f'less {one}'])} beside the {one}" for one in told["champions"]
        )
        reading = f": {found['reading']}" if "reading" in found else ""
        lines.append(f"at {point}: {beside}{reading}")
        lines.append(
            f"   lists met {found['lists met']:+.1f}, lists new {found['lists new']:+.1f}; "
            f"against every other kind {pair(found['elsewhere'])}"
        )
    for name, found in told["large"].items():
        reading = f": {found['reading']}" if "reading" in found else ""
        lines.append(f"large mistakes a game, {name}{reading}")
        for one, beside in found.items():
            if one != "reading":
                lines.append(
                    f"   {beside['ours'][0]:.3f}, the {one}'s {beside['theirs'][0]:.3f}: "
                    f"{pair(beside['less'], 3)} over {beside['games'][0]} games"
                )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--against", type=int, nargs="+", required=True)
    parser.add_argument("--points", type=int, nargs="+", required=True)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--longer", type=Path, required=True)
    parser.add_argument("--kinds", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    given = parser.parse_args()
    told = report(
        given.out,
        given.name,
        given.against,
        given.points,
        given.measured,
        given.longer,
        given.kinds,
    )
    if given.output is not None:
        given.output.write_text(json.dumps(told, indent=2) + "\n", encoding="utf8")
    print("\n".join(lines_of(told)))


if __name__ == "__main__":
    main()

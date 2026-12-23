"""A champion shown all a player can tell of the duel, read beside the same champion shown what its
seat keeps of the other player's cards (experiments/2026-12-23-champion-with-the-full-view.md).

    uv run python tools/full_view_report.py OUT/DECK [AGAIN/DECK] [--seed 2016] [--at 4000] \\
        [--output REPORT.json]

OUT/DECK is what experiments/commands/champion-from-nothing.sh measured and searched with a deck:
`full-SEED`, the champion of the full view, and `nothing-SEED`, the one it is read beside, each
after AT updates. AGAIN/DECK holds the two searched again on other deals, where reading 1 asks for
it: the two are then read on the games of both.

The readings, fixed before the run:

1. Whether it leaves its search fewer large mistakes, those judged ten points or more behind: how
   many a game, the full view's champion less the other, game by game on the same deals. Under
   zero by SURE errors: FEWER. Not under it by ERRORS: NOT TOLD APART, with the most it could be.
   Between the two: PERHAPS, and both are searched on other deals.
   Told with it, what that would be had it only grown stronger: a network of the recipe leaves
   FEWER_A_POINT fewer a game for each point it wins more at its first choice.
2. How strong it is, without a mark, one run standing for each: less the other against each of the
   lists, at every point both are measured at.
3. What else the search tells of each, and of the other champion as it goes on: without a mark.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from champion_from_nothing_report import (
    ALL_POINTS,
    ERRORS,
    IN_POINTS,
    OF_A_SEARCH,
    OPPONENTS,
    THIRD,
    Searched,
    Shares,
    less,
    mean_of,
    over_lists,
    searches_less,
    share_of,
    shares,
)
from every_answer import clustered

FULL, KEPT = "full", "nothing"
SURE = 3.0
# How many fewer large mistakes a game the recipe's network leaves for each point stronger: 0.84 at
# 64.0% (2,000 updates) to 0.56 at 78.0% (32,000), five searches
# (experiments/2026-12-19-recipe-to-32000.md).
FEWER_A_POINT = 0.02
# What keeps the games of one search apart from another's.
APART = 1_000_000


class Pooled(Searched):
    """Searches of one network on different deals, as one."""

    def __init__(self, paths: list[Path]) -> None:
        self.games = {}
        self.decisions = []
        for place, path in enumerate(paths):
            one = Searched(path)
            self.games |= {place * APART + game: told for game, told in one.games.items()}
            self.decisions += [(place * APART + game, lead) for game, lead in one.decisions]


def at_every_list(folder: Path, network: str, point: int, opponents: tuple[str, ...]) -> Shares:
    """The network's share against each list, the opponents alike; nothing until all are measured."""
    found = [shares(folder / network / str(point) / f"{opponent}.json") for opponent in opponents]
    kept = [one for one in found if one]
    return mean_of(kept) if len(kept) == len(opponents) else {}


def fewer(large: tuple[float, float]) -> str:
    """The mark of reading 1."""
    if large[0] + SURE * large[1] < 0:
        return "FEWER"
    return "PERHAPS" if large[0] + ERRORS * large[1] < 0 else "NOT TOLD APART"


def read(folders: list[Path], seed: int, at: int) -> dict[str, Any]:
    first = folders[0]
    names = {FULL: f"{FULL}-{seed}", KEPT: f"{KEPT}-{seed}"}
    searched = {}
    for way, name in names.items():
        paths = [folder / name / str(at) / "search.json" for folder in folders]
        absent = [str(path) for path in paths if not path.is_file()]
        if absent:
            raise SystemExit(f"not searched yet: {', '.join(absent)}")
        searched[way] = Pooled(paths)
    difference = searches_less([searched[FULL]], [searched[KEPT]])
    told: dict[str, Any] = {
        "deck": first.name,
        "seed": seed,
        "at": at,
        "deals": len(folders),
        "networks": {},
        "less": difference,
    }
    for way, one in searched.items():
        mean, error = clustered(one.decisions)
        told["networks"][names[way]] = {
            **one.told(),
            "games": len(one.games),
            "each": (100 * mean, 100 * error),
        }
    large = difference["large"]
    told["large"] = {
        "difference": large[0],
        "error": large[1],
        "verdict": fewer(large),
        "at most": max(0.0, ERRORS * large[1] - large[0]),
    }
    told["stronger"] = {}
    for title, opponents in ((THIRD, (THIRD,)), ("alike", OPPONENTS)):
        course = {}
        for point in ALL_POINTS:
            ours, theirs = (at_every_list(first, names[way], point, opponents) for way in names)
            if ours and theirs:
                course[point] = over_lists(less(ours, theirs))
        told["stronger"][title] = course
    stronger = told["stronger"][THIRD].get(at)
    if stronger:
        told["large"]["by strength"] = -FEWER_A_POINT * stronger[0]
        told["large"]["beside strength"] = (
            large[0] + FEWER_A_POINT * stronger[0],
            math.hypot(large[1], FEWER_A_POINT * stronger[1]),
        )
    # The other champion as it goes on: what growing stronger does to its own.
    told["grown"] = {}
    for point in ALL_POINTS:
        path = first / names[KEPT] / str(point) / "search.json"
        won = at_every_list(first, names[KEPT], point, (THIRD,))
        if path.is_file() and won:
            one = Searched(path).told()
            told["grown"][point] = {"won": over_lists(won), "large": one["large"]}
    return told


def lines_of(told: dict[str, Any]) -> list[str]:
    full, kept = told["networks"]
    large = told["large"]
    head = "".join(f"{title:>16}" for title in (*OF_A_SEARCH.values(), "a hundred"))
    lines = [
        (
            f"{told['deck']} from nothing at {told['at']:,} updates, seed {told['seed']}: shown all a"
            f" player can tell ({full}) and shown"
        ),
        (
            f"what its seat keeps ({kept}), each searched against the recipe's network,"
            f" {told['deals']} {'set' if told['deals'] == 1 else 'sets'} of deals."
        ),
        "",
        f"    {'':22}{'games':>6}{head}",
    ]
    for name, values in told["networks"].items():
        cells = "".join(
            f"{share_of(values[key], key in IN_POINTS, '+' * (key == 'gain')):>16}"
            for key in OF_A_SEARCH
        )
        lines.append(f"    {name:22}{values['games']:>6}{cells}{share_of(values['each']):>16}")
    cells = "".join(
        f"{share_of(told['less'][key], key in IN_POINTS, '+'):>16}" for key in OF_A_SEARCH
    )
    lines += [
        f"    {'the first less it':28}{cells}",
        "",
        "1. Whether it leaves its search fewer large mistakes, a game:",
        f"    {share_of((large['difference'], large['error']), False, '+')}: {large['verdict']}"
        + (
            ""
            if large["verdict"] == "FEWER"
            else f", {large['at most']:.2f} fewer at most"
            + (
                "; to be searched again on other deals"
                if large["verdict"] == "PERHAPS" and told["deals"] == 1
                else ""
            )
        ),
    ]
    if "beside strength" in large:
        lines.append(
            f"    {large['by strength']:+.2f} of it as many points stronger explain by the recipe's"
            f" own run; {share_of(large['beside strength'], False, '+')} beside that"
        )
    lines += [
        "",
        "2. How strong it is, less the other, in points; the errors are the games' alone:",
    ]
    for title, named in ((THIRD, "against the recipe's"), ("alike", "the three alike")):
        course = ", ".join(
            f"{point:,} {share_of(pair, sign='+')}"
            for point, pair in told["stronger"][title].items()
        )
        lines.append(f"    {named:22}{course or 'not measured yet'}")
    lines += ["", f"3. {kept} as it goes on, against the recipe's:"]
    lines += [
        f"    {point:>6,} updates: wins {share_of(there['won'])}, large mistakes"
        f" {share_of(there['large'], False)} a game"
        for point, there in told["grown"].items()
    ] or ["    not measured yet"]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=2016)
    parser.add_argument("--at", type=int, default=4000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    told = read(args.folders, args.seed, args.at)
    print("\n".join(lines_of(told)))
    if args.output:
        args.output.write_text(json.dumps(told, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

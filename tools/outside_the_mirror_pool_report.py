"""A champion of its mirror against the pool's network (experiments/2026-11-02-expanded-pool.md,
"Outside the mirror against the pool's network"): the reading fixed on 2026-11-17, before
anything was built.

    uv run python tools/outside_the_mirror_pool_report.py analysis/outside-the-mirror-pool \\
        --points 480 600 720

The directory is what `experiments/commands/outside-the-mirror-pool.sh` leaves, for each
OPPONENT, `all71` and `pool`, playing each deck outside the thirteen:

- `OPPONENT/blackwing-POINT.json`: Blackwing alone after POINT updates of PPO playing
  Blackwing; `OPPONENT/cyber-POINT.json`: `cyber-old` playing Cyber;
- `OPPONENT/SIDE-all71.json`: `all71` playing the side's deck in the same games;
- `OPPONENT/SIDE-pool.json`: the pool's network playing it, beside.

A champion's lack against an opponent is its share of the games won less `all71`'s in the
same games, a deal's games at the three points together. Reading 1: the lack against the
pool's network less the lack against `all71`, the two champions pooled: shows more at -2
points or less by two standard errors, less at +2 or more, the same within 2 either way by
two, otherwise not told apart.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from outside_the_mirror_report import cases, mean, paired, together, won

ERRORS = 2.0
MARK = 0.02
OPPONENTS = ("all71", "pool")
# Each side: its file stem, its deck and its champion.
SIDES = (("blackwing", "Blackwing", "Blackwing alone"), ("cyber", "Cyber", "cyber-old"))


def reading(value: float, error: float) -> str:
    if value + ERRORS * error <= -MARK:
        return "shows more"
    if value - ERRORS * error >= MARK:
        return "shows less"
    if value - ERRORS * error >= -MARK and value + ERRORS * error <= MARK:
        return "the same"
    return "not told apart"


def report(directory: Path, points: list[int]) -> dict[str, Any]:
    result: dict[str, Any] = {"sides": {}}
    differences = []
    for stem, deck, champion in SIDES:
        side: dict[str, Any] = {"deck": deck, "champion": champion}
        for opponent in OPPONENTS:
            folder = directory / opponent
            ours = together([won(folder / f"{stem}-{point}.json") for point in points])
            reference = won(folder / f"{stem}-all71.json")
            pool = won(folder / f"{stem}-pool.json")
            side[opponent] = {
                "lack": paired(ours, reference),
                "against the pool playing it": paired(ours, pool),
                "all71": mean(reference),
                "pool": mean(pool),
                "decks": len(cases(folder / f"{stem}-all71.json")),
            }
        lack = {opponent: side[opponent]["lack"] for opponent in OPPONENTS}
        difference = lack["pool"]["gap"] - lack["all71"]["gap"]
        error = math.hypot(lack["pool"]["error"], lack["all71"]["error"])
        side["difference"] = (difference, error)
        differences.append((difference, error))
        result["sides"][deck] = side
    value = mean([difference for difference, _ in differences])
    error = math.sqrt(sum(e * e for _, e in differences)) / len(differences)
    result["reading"] = (reading(value, error), value, error)
    return result


def shown(result: dict[str, Any]) -> str:
    def p(value: float, error: float) -> str:
        return f"{100 * value:+.1f} ± {100 * error:.1f}"

    verdict, value, error = result["reading"]
    lines = [
        (
            f"1. The pool's network shows more of what a champion of its mirror lacks: {verdict}. "
            f"The lack against the pool's network less that against all71, the two champions "
            f"pooled: {p(value, error)} points."
        ),
        "Beside it, each champion's lack (its share less all71's playing its deck):",
    ]
    for side in result["sides"].values():
        lacks = ", ".join(
            f"against {opponent} {p(side[opponent]['lack']['gap'], side[opponent]['lack']['error'])}"
            f" ({side[opponent]['lack']['ours']:.1%} against {side[opponent]['all71']:.1%})"
            for opponent in OPPONENTS
        )
        lines.append(
            f"  {side['champion']} playing {side['deck']} over {side['pool']['decks']} decks: "
            f"{lacks}; the difference {p(*side['difference'])}"
        )
    lines.append(
        "How hard each opponent is to beat, all71 and the pool's network playing the deck:"
    )
    for side in result["sides"].values():
        lines.append(
            f"  {side['deck']}: all71 wins {side['all71']['all71']:.1%} against all71 and "
            f"{side['pool']['all71']:.1%} against the pool's network; the pool's network wins "
            f"{side['all71']['pool']:.1%} and {side['pool']['pool']:.1%}"
        )
    lines.append("Each champion against the pool's network playing its deck, in the same games:")
    for side in result["sides"].values():
        lines.append(
            f"  {side['champion']}: "
            + ", ".join(
                f"against {opponent} "
                f"{p(side[opponent]['against the pool playing it']['gap'], side[opponent]['against the pool playing it']['error'])}"
                for opponent in OPPONENTS
            )
            + " points"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--points", type=int, nargs="+", default=[480, 600, 720])
    args = parser.parse_args()
    result = report(args.directory, args.points)
    (args.directory / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    print(shown(result))


if __name__ == "__main__":
    main()

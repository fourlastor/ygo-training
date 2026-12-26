"""Whether what a specialist of one pairing learned stands once it is trained on as a champion,
in self-play against every list (experiments/2026-12-26-a-specialist-made-a-champion.md).

    .venv/bin/python tools/specialist_to_champion_report.py weights KINDS DECK --output WEIGHTS.json
    .venv/bin/python tools/specialist_to_champion_report.py suite KINDS DECK OTHER --near 3 21 \\
        [--games 4096] [--each 40 8] --output SUITE.json
    .venv/bin/python tools/specialist_to_champion_report.py report OUT [--points 100 200 500 1000]

`weights`: the champion's duels, DECK against each list of KINDS, each kind by the square root
of its lists. `suite`: DECK against OTHER, the pairing the specialist was made in, GAMES games;
DECK against each list of the kinds NEAR, OTHER's own; and DECK against each other list of
KINDS, EACH games of the one and of the other. `report` reads OUT/ARM/POINT.json, the measures
of the two arms, `specialist` and `plain`, at their starts (0) and at each of POINTS, on the
same deals, into OUT/report.txt.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ARMS = ("specialist", "plain")
CASES = ("pairing", "near", "others")
WON = {"win": 100.0, "loss": 0.0}
# The marks, fixed before the runs.
LASTS, GONE = 0.5, 0.25
BETTER, ERRORS = 1.0, 2.0


def weights(kinds: dict[str, int], deck: str) -> dict[str, float]:
    """Each kind by the square root of its lists, the lists of a kind alike."""
    sizes: dict[int, int] = {}
    for kind in kinds.values():
        sizes[kind] = sizes.get(kind, 0) + 1
    roots = sum(math.sqrt(size) for size in sizes.values())
    return {
        f"{deck}>{other}": 1.0 / (roots * math.sqrt(sizes[kind]))
        for other, kind in sorted(kinds.items())
    }


def suite(
    kinds: dict[str, int], deck: str, other: str, near: list[int], games: int, each: list[int]
) -> dict:
    """The pairing, the lists of its other deck's kinds and all the rest, a case each."""
    lists = sorted(kinds)
    inside = [name for name in lists if kinds[name] in near]
    outside = [name for name in lists if kinds[name] not in near]
    held = {"learner": deck, "opponent_policy": "checkpoint"}
    return {
        "name": f"{deck}-specialist-to-champion",
        "primary": "pairing",
        "cases": [
            {"name": "pairing", "opponent": other, "games": games, **held},
            {"name": "near", "opponent": ",".join(inside), "games": each[0], **held},
            {"name": "others", "opponent": ",".join(outside), "games": each[1], **held},
        ],
    }


def measured(file: Path) -> dict[str, np.ndarray]:
    """What each game of a case was worth, in the order of its deals."""
    cases = json.loads(file.read_text())["records"][0]["evaluation_suite"]
    return {
        case: np.array([WON.get(outcome, 50.0) for outcome in cases[case]["outcomes"]])
        for case in CASES
    }


def told(values: np.ndarray) -> tuple[float, float]:
    """A mean and its standard error."""
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values)))


def report(out: Path, points: list[int]) -> str:
    """The specialist's lead over the plain champion as both train on, and what the marks say."""
    lines, leads = [], {}
    cases = {case["name"]: case for case in json.loads((out / "suite.json").read_text())["cases"]}
    lists = [len(cases[case]["opponent"].split(",")) for case in ("near", "others")]
    found = {
        (arm, point): measured(out / arm / f"{point}.json")
        for arm in ARMS
        for point in [0, *points]
        if (out / arm / f"{point}.json").exists()
    }
    for case in CASES:
        lines.append(f"{case}: won by the specialist trained on, by the plain one, and its lead")
        for point in [0, *points]:
            if any((arm, point) not in found for arm in ARMS):
                continue
            one, other = (found[arm, point][case] for arm in ARMS)
            lead, error = leads[case, point] = told(one - other)
            since = [
                told(found[arm, point][case] - found[arm, 0][case]) if point else (0.0, 0.0)
                for arm in ARMS
            ]
            lines.append(
                f"  {point:5d}: {one.mean():5.1f}% {other.mean():5.1f}%  {lead:+6.2f} ± {error:.2f}"
                f"  (since their starts {since[0][0]:+.2f} ± {since[0][1]:.2f},"
                f" {since[1][0]:+.2f} ± {since[1][1]:.2f})"
            )
    last = points[-1]
    for point in [0, *points]:
        if ("near", point) in leads:
            parts = [
                (leads[case, point], share / sum(lists)) for case, share in zip(CASES[1:], lists)
            ]
            leads["field", point] = (
                sum(lead * share for (lead, _), share in parts),
                math.sqrt(sum((error * share) ** 2 for (_, error), share in parts)),
            )
    if ("pairing", last) in leads:
        lead, error = leads["pairing", last]
        kept = lead / leads["pairing", 0][0]
        if kept >= LASTS and lead > ERRORS * error:
            word = "it lasts"
        elif kept <= GONE or lead <= ERRORS * error:
            word = "it is gone"
        else:
            word = "a part of it lasts"
        lines.append(f"of the lead in its pairing {kept:.2f} is there at {last}: {word}")
        lead, error = leads["field", last]
        if abs(lead) >= BETTER and abs(lead) > ERRORS * error:
            word = "a better start" if lead > 0 else "a worse start"
        else:
            word = "no better a start and no worse"
        lines.append(f"against every list {lead:+.2f} ± {error:.2f} at {last}: {word}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parts = parser.add_subparsers(dest="part", required=True)
    for name in ("weights", "suite"):
        part = parts.add_parser(name)
        part.add_argument("kinds", type=Path)
        part.add_argument("deck")
        if name == "suite":
            part.add_argument("other")
            part.add_argument("--games", type=int, default=4096)
            part.add_argument("--near", type=int, nargs="+", required=True)
            part.add_argument("--each", type=int, nargs=2, default=[40, 8])
        part.add_argument("--output", type=Path, required=True)
    part = parts.add_parser("report")
    part.add_argument("out", type=Path)
    part.add_argument("--points", type=int, nargs="+", default=[100, 200, 500, 1000])
    given = parser.parse_args()
    if given.part == "report":
        text = report(given.out, given.points)
        (given.out / "report.txt").write_text(text + "\n")
        print(text)
        return
    kinds = json.loads(given.kinds.read_text())["clusters"]
    if given.part == "weights":
        made = weights(kinds, given.deck)
    else:
        made = suite(kinds, given.deck, given.other, given.near, given.games, given.each)
    given.output.write_text(json.dumps(made))


if __name__ == "__main__":
    main()

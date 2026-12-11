"""A network from nothing on the tournament lists of 2010-11, read
(experiments/2026-12-11-from-nothing-tournament-lists.md).

    uv run python tools/from_nothing_report.py analysis/gen-3/from-nothing/seed-2012 \\
        --points 500 1000 2000 --duels 520 [--other analysis/gen-3/from-nothing/seed-2013]

OUT holds what experiments/commands/from-nothing.sh measured: OUT/POINT/OPPONENT.json, the
learner's checkpoint after POINT updates in the network's seat. On the pool's lists of the
archetypes the tournament lists play, every ordered pairing: against each deck's pilot
(`pilots`), batch seven's network, gen 1 (`batch-seven`), gen 2's student (`student`) and gen
2's champions, each in the pairings where the other seat plays its deck (`champion-DECK`).
Beside them: against batch seven on the tournament lists (`lists`) and against the learner
at the point before (`before`).

A rate is the network's share of a reading's games, a draw counted as half, each pairing
alike; its standard error the spread of the pairings' shares about it over the square root
of their number. Marks, fixed before the run, for the pilots, gen 1, gen 2's student and gen
2's champions:
- **reached**: the first point whose rate is 50% or more;
- **past**: the first point at which 50% lies two standard errors below its rate;
the duels to a mark lying between that point and the one before. Beside, without a mark;
a point that loses to the point before by two standard errors is told: earlier checkpoints
as opponents then come to agreement. With OTHER, the other seed's OUT: at each point both
made, this run's rate against batch seven less the other's, each pairing on the same deals.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

MARKED = ("pilots", "batch-seven", "student", "champions")
BESIDE = ("lists", "before")
NAMES = {
    "pilots": "the pilots",
    "batch-seven": "gen 1 (batch seven)",
    "student": "gen 2's student",
    "champions": "gen 2's champions",
    "lists": "batch seven on the lists",
    "before": "the point before",
}
ERRORS = 2.0
Pairings = dict[tuple[str, str], tuple[float, int]]


def pairings(path: Path) -> Pairings | None:
    """Each pairing's share of the games and its games, the network's deck first; none
    where the measure is not there or a case of it failed."""
    if not path.is_file():
        return None
    (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
    found: Pairings = {}
    for case in record["evaluation_suite"].values():
        if "error_type" in case:
            return None
    for name, case in record["evaluation_suite"].items():
        learner = name.split("-vs-")[0]
        for opponent, told in case["by_opponent"].items():
            games = int(told["games"])
            won = told["wins"] + 0.5 * (games - told["wins"] - told["losses"])
            found[(learner, opponent)] = (won / max(games, 1), games)
    return found


def champions(at: Path) -> tuple[Pairings | None, int]:
    """The champions' pairings together, where every champion of the readings is measured,
    and how many are."""
    files = sorted(at.glob("champion-*.json"))
    found: Pairings = {}
    measured = 0
    for path in files:
        theirs = pairings(path)
        if theirs is None:
            continue
        measured += 1
        found.update(theirs)
    return (found if files and measured == len(files) else None), measured


def rate(found: Pairings) -> dict[str, float]:
    shares = [share for share, _ in found.values()]
    mean = sum(shares) / len(shares)
    variance = sum((share - mean) ** 2 for share in shares) / max(len(shares) - 1, 1)
    return {
        "rate": mean,
        "error": math.sqrt(variance / len(shares)),
        "pairings": len(shares),
        "games": sum(games for _, games in found.values()),
    }


def difference(ours: Pairings, theirs: Pairings) -> dict[str, float]:
    """Ours less theirs, each pairing on the same deals, over the pairings both played."""
    both = sorted(set(ours) & set(theirs))
    gaps = [ours[key][0] - theirs[key][0] for key in both]
    mean = sum(gaps) / len(gaps)
    variance = sum((gap - mean) ** 2 for gap in gaps) / max(len(gaps) - 1, 1)
    return {"difference": mean, "error": math.sqrt(variance / len(gaps)), "pairings": len(gaps)}


def readings(out: Path, point: int) -> tuple[dict[str, Pairings], int]:
    at = out / str(point)
    found: dict[str, Pairings] = {}
    for name in ("pilots", "batch-seven", "student", "lists", "before"):
        measured = pairings(at / f"{name}.json")
        if measured:
            found[name] = measured
    together, measured = champions(at)
    if together:
        found["champions"] = together
    return found, measured


def report(out: Path, points: list[int], duels: int, other: Path | None = None) -> dict[str, Any]:
    told: dict[str, Any] = {"points": {}, "marks": {}, "losses to the point before": []}
    before = None
    for point in points:
        found, measured = readings(out, point)
        if found or measured:
            told["points"][str(point)] = {
                "duels": point * duels,
                "readings": {name: rate(value) for name, value in found.items()},
                "champions measured": measured,
            }
            back = told["points"][str(point)]["readings"].get("before")
            if back and back["rate"] + ERRORS * back["error"] < 0.5:
                told["losses to the point before"].append({"point": point, "before": before})
        before = point
    for name in MARKED:
        reached = past = None
        for place, point in enumerate(points):
            reading = told["points"].get(str(point), {}).get("readings", {}).get(name)
            if reading is None:
                continue
            if reached is None and reading["rate"] >= 0.5:
                reached = (points[place - 1] if place else 0, point)
            if past is None and reading["rate"] - ERRORS * reading["error"] >= 0.5:
                past = (points[place - 1] if place else 0, point)
        told["marks"][name] = {
            mark: None if value is None else {"after": value[0] * duels, "by": value[1] * duels,
                                              "point": value[1]}
            for mark, value in (("reached", reached), ("past", past))
        }  # fmt: skip
    if other is not None:
        told["two runs"] = {}
        for point in points:
            ours = pairings(out / str(point) / "batch-seven.json")
            theirs = pairings(other / str(point) / "batch-seven.json")
            if ours and theirs:
                told["two runs"][str(point)] = difference(ours, theirs)
    return told


def percent(reading: dict[str, float] | None) -> str:
    if reading is None:
        return "-"
    return f"{100 * reading['rate']:.1f} ± {100 * reading['error']:.1f}"


def millions(value: int) -> str:
    return f"{value / 1e6:.2f}M"


def shown(told: dict[str, Any]) -> str:
    lines = ["The network's share of the games, % ± standard error, each pairing alike", ""]
    columns = [*MARKED, *BESIDE]
    head = f"{'point':>7} {'duels':>8}  " + "  ".join(f"{name:>14}" for name in columns)
    lines += [head, "-" * len(head)]
    for point, found in told["points"].items():
        readings = found["readings"]
        cells = [percent(readings.get(name)) for name in columns]
        lines.append(
            f"{point:>7} {millions(found['duels']):>8}  "
            + "  ".join(f"{cell:>14}" for cell in cells)
        )
        total = found["champions measured"]
        if "champions" not in readings and total:
            lines.append(f"{'':>17}champions: {total} measured, not all yet")
    lines += ["", "Marks (the duels to them lie between the two told):"]
    for name, marks in told["marks"].items():
        parts = []
        for mark in ("reached", "past"):
            value = marks[mark]
            parts.append(
                f"{mark} not yet"
                if value is None
                else f"{mark} at {value['point']} ({millions(value['after'])} to {millions(value['by'])} duels)"
            )
        lines.append(f"  {NAMES[name]}: " + "; ".join(parts))
    for loss in told["losses to the point before"]:
        lines.append(
            f"  The point {loss['point']} loses to {loss['before']} by two standard errors: "
            "earlier checkpoints as opponents come to agreement"
        )
    if "two runs" in told:
        lines += [
            "",
            "Two runs, against batch seven: this run's rate less the other's, paired by deal",
        ]
        for point, found in told["two runs"].items():
            lines.append(
                f"  {point:>7}: {100 * found['difference']:+.1f} ± {100 * found['error']:.1f} points"
                f" ({found['pairings']} pairings)"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--points", type=int, nargs="+", required=True)
    parser.add_argument("--duels", type=int, default=520)
    parser.add_argument("--other", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    told = report(args.out, sorted(args.points), args.duels, args.other)
    if args.output:
        args.output.write_text(json.dumps(told, indent=2) + "\n", encoding="utf8")
    print(shown(told))


if __name__ == "__main__":
    main()

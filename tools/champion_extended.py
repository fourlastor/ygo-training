"""A champion sixteen times as long (experiments/2026-11-28-champion-extended.md), told
without a mark.

A champion's run, continued from its 960th update by the same recipe
(experiments/commands/champion-extended.sh), is measured at each of POINTS by the mean of
its last six checkpoints there (RUNS/DECK-clusters-mean/POINT.pt) on its deck's suite
against batch seven at its first choice (OUT/DECK/clusters-POINT.json), on the deals of its
own measure at 960 (MEASURED/DECK/clusters-960.json) and of batch seven's
(MEASURED/DECK/start.json). Told at each point, each with its standard error over the
opponents (tools/deck_clusters.py gain), against the decks met each cluster alike and
against those held out each deck alike:
- its gain over batch seven, as a champion's gain is read;
- its gain over its mean at 960, paired by opponent on the same deals;
- what it adds over the point before it, paired the same way.
A point not yet measured is left out.

    uv run python tools/champion_extended.py report analysis/champion-extended \\
        --deck game-0104 --measured analysis/many-teachers/champions \\
        --clusters data/deck-clusters/batch-seven.json \\
        --start runs/expanded-pool/batch-seven-mean/3840.pt \\
        --runs ../ygo-second/runs/cluster-champions --points 1920 3840 7680 15360
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import gain
from pairing_exploiters_breadth import measure

# The length the champions are made at, whose measure is the run's own.
MADE = 960
KINDS = {"met": "the decks met, each cluster alike", "held": "those held out, each deck alike"}


def report(
    out: Path,
    found: dict[str, Any],
    deck: str,
    points: list[int],
    start: Path,
    runs: Path,
    measured: Path,
) -> dict[str, Any]:
    clusters, held = found["clusters"], set(found["held"])

    def mean(point: int) -> Path:
        return runs / f"{deck}-clusters-mean" / f"{point}.pt"

    deals, before = measure(measured / deck / "start.json", start, start)
    paths = {MADE: measured / deck / f"clusters-{MADE}.json"}
    paths |= {point: out / deck / f"clusters-{point}.json" for point in points if point != MADE}
    shares: dict[int, dict[str, Any]] = {}
    for point, path in paths.items():
        if not path.is_file():
            continue
        dealt, shares[point] = measure(path, mean(point), start)
        if dealt != deals:
            raise SystemExit(f"{path}: deals {dealt}, not batch seven's {deals}")
    if MADE not in shares:
        raise SystemExit(f"{paths[MADE]}: the champion's own measure at {MADE} is needed")
    opponents = {
        "met": [o for o in before if o not in held],
        "held": [o for o in before if o in held],
    }

    def over(ours: dict[str, Any], theirs: dict[str, Any]) -> dict[str, tuple[float, float]]:
        return {
            kind: gain(ours, theirs, clusters, opponents[kind], kind == "met") for kind in KINDS
        }

    result: dict[str, Any] = {"deck": deck, "points": {}}
    previous = None
    for point in sorted(shares):
        told: dict[str, Any] = {"over start": over(shares[point], before)}
        if previous is not None:
            told["over made"] = over(shares[point], shares[MADE])
            told["over previous"] = {"from": previous, **over(shares[point], shares[previous])}
        result["points"][str(point)] = told
        previous = point
    return result


def shown(result: dict[str, Any]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.2f} ± {pair[1] * 100:.2f}"

    def both(told: dict[str, Any]) -> str:
        return "; ".join(f"{KINDS[kind]} {p(told[kind])}" for kind in KINDS)

    lines = [
        (
            f"{result['deck']}'s champion on its deck's suite against batch seven, each point "
            "by the mean of its last six checkpoints there, in points:"
        )
    ]
    for point, told in result["points"].items():
        lines.append(f"  {point} updates")
        lines.append(f"    over batch seven: {both(told['over start'])}")
        if "over made" in told:
            lines.append(f"    over itself at {MADE}: {both(told['over made'])}")
            if told["over previous"]["from"] != MADE:
                lines.append(
                    f"    over itself at {told['over previous']['from']}: "
                    f"{both(told['over previous'])}"
                )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    reading = commands.add_parser("report")
    reading.add_argument("out", type=Path)
    reading.add_argument("--deck", required=True)
    reading.add_argument("--points", type=int, nargs="+", required=True)
    reading.add_argument("--measured", type=Path, required=True)
    reading.add_argument("--clusters", type=Path, required=True)
    reading.add_argument("--start", type=Path, required=True)
    reading.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    # A measure names the network it played by its whole path: the runs of another checkout
    # (the development machine's worktree) are told by theirs.
    runs = args.runs.resolve()
    result = report(args.out, found, args.deck, args.points, args.start, runs, args.measured)
    (args.out / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    print(shown(result))


if __name__ == "__main__":
    main()

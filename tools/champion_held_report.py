"""Arm (c) of experiments/2026-11-26-champion-other-seat.md, read: the champions made with
batch seven's network held in the other seat, against those of the current recipe.

    uv run python tools/champion_held_report.py data/deck-clusters/batch-seven.json \
        analysis/many-teachers/champions analysis/champion-opponents analysis/champion-held \
        --decks DECK ... --runs runs/champion-held --baseline runs/cluster-champions

Each deck's champion of (c) on its deck's suite against the current recipe's champion of
the deck in the other seat (OUT/DECK/against-baseline.json,
experiments/commands/champion-held.sh), against that champion's own play of the deck there
(AGAINST/DECK/itself.json), on the same deals, both seats at their first choice: what (c)'s
deck wins more, each cluster of the pool alike, and its standard error over the opponents
(tools/deck_clusters.py); the decks pooled. (c) is **stronger** where it wins more by two
standard errors, **weaker** where less by two, and the two are **not told apart**
otherwise. Beside it, without a mark: the same against batch seven's network in the other
seat (OUT/DECK/clusters-960.json against CHAMPIONS/DECK/clusters-960.json), which (c) was
trained against; each deck alone; and the seconds an update of each arm's runs, the median
of each run's from its third update.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import ERRORS, gain, pooled, shares


def reading(value: float, error: float) -> str:
    if value - ERRORS * error > 0.0:
        return "stronger"
    if value + ERRORS * error < 0.0:
        return "weaker"
    return "not told apart"


def seconds(path: Path) -> float | None:
    """The median seconds an update of a run, from its third update."""
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]
    kept = [float(row["wall_seconds"]) for row in rows[2:] if "wall_seconds" in row]
    return statistics.median(kept) if kept else None


def report(
    found: dict[str, Any],
    champions: Path,
    against: Path,
    out: Path,
    decks: list[str],
    runs: Path | None = None,
    baseline: Path | None = None,
) -> dict[str, Any]:
    clusters, held = found["clusters"], set(found["held"])
    result: dict[str, Any] = {"decks": {}}
    gaps, beside = [], []
    for deck in decks:
        start = shares(champions / deck / "start.json")
        met = [o for o in start if o not in held]
        gap = gain(
            shares(out / deck / "against-baseline.json"),
            shares(against / deck / "itself.json"),
            clusters,
            met,
            True,
        )
        trained = gain(
            shares(out / deck / "clusters-960.json"),
            shares(champions / deck / "clusters-960.json"),
            clusters,
            met,
            True,
        )
        told: dict[str, Any] = {"gap": gap, "reading": reading(*gap), "against_start": trained}
        if runs is not None and baseline is not None:
            told["seconds"] = (
                seconds(runs / f"{deck}-clusters" / "metrics.jsonl"),
                seconds(baseline / f"{deck}-clusters" / "metrics.jsonl"),
            )
        result["decks"][deck] = told
        gaps.append(gap)
        beside.append(trained)
    result["pooled"] = pooled(gaps)
    result["reading"] = reading(*result["pooled"])
    result["against_start"] = pooled(beside)
    return result


def points(value: tuple[float, float]) -> str:
    return f"{100 * value[0]:+.2f} ± {100 * value[1]:.2f}"


def shown(result: dict[str, Any]) -> str:
    lines = [
        f"Arm (c) against the current recipe, the current recipe's champion in the other seat: "
        f"its deck wins {points(result['pooled'])} points more, the decks pooled: "
        + (
            "not told apart."
            if result["reading"] == "not told apart"
            else f"the champion made against batch seven held is {result['reading']}."
        ),
        (
            f"Beside it, batch seven's network in the other seat, which (c) was trained "
            f"against: {points(result['against_start'])} points."
        ),
        (
            "Each deck (against the current recipe's champion; against batch seven; seconds "
            "an update, (c) and the current recipe):"
        ),
    ]
    for deck, told in result["decks"].items():
        timed = told.get("seconds")
        shown_seconds = (
            ""
            if timed is None
            else "; " + " and ".join("-" if value is None else f"{value:.1f} s" for value in timed)
        )
        lines.append(
            f"  {deck}: {points(told['gap'])} ({told['reading']}); "
            f"{points(told['against_start'])}{shown_seconds}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clusters", type=Path)
    parser.add_argument("champions", type=Path)
    parser.add_argument("against", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--decks", nargs="+", required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    result = report(
        found, args.champions, args.against, args.out, args.decks, args.runs, args.baseline
    )
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(shown(result))


if __name__ == "__main__":
    main()

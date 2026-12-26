"""How fast a ring of runs went under each of several settings, and what its runs waited for
(``experiments/commands/ring-pace.sh``). Timing only: nothing here says what the runs learn.

    uv run python tools/ring_pace.py runs/gen-3/ring-pace one three more --warm 6

Reads the rows of every run (``metrics.jsonl``) under RUNS/NAME/r*, past each one's first
``--warm``, where its processes and the card's memory begin. An update's ``wall_seconds`` in a
ring is a round of it: every run plays its games and makes its pass in turn. A setting's round
is the median of its runs', its pace the learner's updates an hour, one a run in a round.
Beside them, the medians of what a run spent a round on: its games (and, of them, how long they
waited for the duels' threads), its wait for its turn, its pass, how long the pass waited for a
minibatch, and the steps it made; and the decisions an update held, which the duels' lengths
set: a round is read beside them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean, median

TOLD = {
    "round": "wall_seconds",
    "games": "seconds",
    "of them for the duels": "pool_wait_seconds",
    "its turn": "ring_wait_seconds",
    "its pass": "ppo_update_seconds",
    "of it for minibatches": "pool_minibatch_wait_seconds",
}


def rows(run: Path, warm: int) -> list[dict]:
    """A run's rows of its updates past the first ``warm``, in order."""
    lines = (run / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()][warm:]


def read(runs: list[Path], warm: int) -> dict[str, float] | None:
    """What the updates of a setting's ``runs`` took, past each one's first ``warm``."""
    kept = [row for run in runs for row in rows(run, warm)]
    if not kept:
        return None
    told = {
        name: median(row[key] for row in kept) if all(key in row for row in kept) else float("nan")
        for name, key in TOLD.items()
    }
    told["updates an hour"] = 3600 * len(runs) / told["round"]
    told["steps"] = median(row["ppo_optimizer_steps"] for row in kept)
    told["decisions"] = fmean(row["samples"] for row in kept)
    told["rows"] = len(kept)
    return told


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--warm", type=int, default=6)
    args = parser.parse_args()
    columns = ["updates an hour", *TOLD, "steps", "decisions", "rows"]
    print("  ".join([f"{'':10s}", *columns]))
    first = None
    for name in args.names:
        found = sorted(
            run for run in (args.runs / name).glob("r*") if (run / "metrics.jsonl").exists()
        )
        told = read(found, args.warm)
        if told is None:
            print(f"{name:10s}  no update past the first {args.warm}")
            continue
        first = first or told["updates an hour"]
        cells = [
            f"{told[column]:{len(column)}.{0 if column in ('updates an hour', 'steps', 'decisions', 'rows') else 2}f}"
            for column in columns
        ]
        print(
            "  ".join(
                [f"{name:10s}", *cells, f"{told['updates an hour'] / first:.2f} times the first"]
            )
        )


if __name__ == "__main__":
    main()

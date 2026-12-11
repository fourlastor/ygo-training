"""How fast runs from nothing go on one machine, one alone, several side by side and a ring
of as many (``experiments/commands/ring-timing.sh``). Timing only: nothing here says what
the runs learn.

    uv run python tools/ring_timing.py runs/gen-3/ring-timing --warm 5 --threads 20 \\
        --output analysis/gen-3/ring-timing/report.json

Reads the rows of every run (``metrics.jsonl``) under RUN/alone, RUN/side/r* and
RUN/ring/r*, past each run's first ``--warm`` updates, where its processes, the card's
memory and the server begin. A run's pace is the mean of its updates' seconds (an update's
``wall_seconds``: a run of the ring's, its turn's wait among them, so that each of its
updates is a round of the ring). The machine's updates an hour are those of its runs
added; a learner's are the lone run's, the ring's (the passes of its one learner) and a
run's side by side. Each layout is told with its duels and decisions an hour and its duels'
mean turns, which the network playing them sets: a layout's pace is read beside how long
its duels were.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

LAYOUTS = ("alone", "side", "ring")


def rows(run: Path) -> list[dict]:
    """A run's rows of its updates, in order."""
    found = []
    with (run / "metrics.jsonl").open() as lines:
        for line in lines:
            line = line.strip()
            if line:
                found.append(json.loads(line))
    return found


def runs(directory: Path, layout: str) -> list[Path]:
    """The runs of a layout: RUN/alone itself, or the r* of RUN/side and RUN/ring."""
    place = directory / layout
    if layout == "alone":
        return [place] if (place / "metrics.jsonl").exists() else []
    return sorted(
        (run for run in place.glob("r*") if (run / "metrics.jsonl").exists()),
        key=lambda run: int(run.name[1:]),
    )


def layout(directory: Path, name: str, warm: int) -> dict | None:
    """A layout's pace, its runs' updates past the first ``warm`` each."""
    found = runs(directory, name)
    if not found:
        return None
    paces, duels, decisions, turns, waits, counts = [], [], [], [], [], []
    failed = cut = 0
    for run in found:
        kept = rows(run)[warm:]
        if not kept:
            raise SystemExit(f"{run}: no update past the first {warm}")
        seconds = fmean(float(row["wall_seconds"]) for row in kept)
        paces.append(seconds)
        counts.append(len(kept))
        duels.append(fmean(float(row["duels"]) for row in kept) / seconds * 3600)
        decisions.append(fmean(float(row["decisions"]) for row in kept) / seconds * 3600)
        turns.extend(float(row["self_play_mean_turns"]) for row in kept)
        waits.extend(float(row.get("ring_wait_seconds", 0.0)) for row in kept)
        failed += sum(int(row.get("failed_duels", 0)) for row in kept)
        cut += sum(int(row.get("cutoff_loss_trajectories", 0)) for row in kept)
    machine = sum(3600 / seconds for seconds in paces)
    learner = machine / len(found) if name == "side" else machine
    return {
        "runs": len(found),
        "updates read": counts,
        "seconds an update": fmean(paces),
        "updates an hour": machine,
        "a learner's updates an hour": learner,
        "duels an hour": sum(duels),
        "decisions an hour": sum(decisions),
        "mean turns": fmean(turns),
        "seconds waiting a turn": fmean(waits) if name == "ring" else None,
        "failed duels": failed,
        "cut-off duels": cut,
    }


def report(directory: Path, warm: int) -> dict:
    """Every layout's pace, and the ring against the others."""
    found: dict = {name: layout(directory, name, warm) for name in LAYOUTS}
    alone, side, ring = (found[name] for name in LAYOUTS)
    ratios = {}
    if ring and alone:
        ratios["the ring's learner against the lone run"] = (
            ring["a learner's updates an hour"] / alone["a learner's updates an hour"]
        )
    if ring and side:
        ratios["the ring against the runs side by side, the machine's updates"] = (
            ring["updates an hour"] / side["updates an hour"]
        )
    if side and alone:
        ratios["a run side by side against the lone run"] = (
            side["a learner's updates an hour"] / alone["a learner's updates an hour"]
        )
        ratios["the runs side by side against the lone run, the machine's updates"] = (
            side["updates an hour"] / alone["updates an hour"]
        )
    found["against each other"] = ratios
    return found


def shown(found: dict, threads: int | None) -> list[str]:
    names = {"alone": "One run alone", "side": "Side by side", "ring": "A ring"}
    lines = []
    for name in LAYOUTS:
        told = found[name]
        if told is None:
            lines.append(f"{names[name]}: not made")
            continue
        each = ""
        if threads:
            each = f", {threads if name == 'alone' else threads // told['runs']} threads a run"
        wait = told["seconds waiting a turn"]
        learner = told["a learner's updates an hour"]
        lines.append(
            f"{names[name]}: {told['runs']} run{'s' if told['runs'] > 1 else ''}{each}, "
            f"{told['seconds an update']:.2f} s an update of a run, "
            f"{told['updates an hour']:.0f} updates an hour on the machine, "
            f"{learner:.0f} a learner's; "
            f"{told['duels an hour']:,.0f} duels and {told['decisions an hour']:,.0f} decisions "
            f"an hour; duels of {told['mean turns']:.1f} turns"
            + (f"; {wait:.2f} s an update waiting a turn" if wait is not None else "")
            + f"; {told['failed duels']} failed, {told['cut-off duels']} cut off"
        )
    for what, ratio in found["against each other"].items():
        lines.append(f"{what[0].upper()}{what[1:]}: {ratio:.2f}x")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", type=Path, help="the RUN of ring-timing.sh")
    parser.add_argument("--warm", type=int, default=5, help="each run's first updates left out")
    parser.add_argument("--threads", type=int, help="the machine's threads, the lone run's")
    parser.add_argument("--output", type=Path, help="the report as JSON")
    args = parser.parse_args()
    found = report(args.directory, args.warm)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(found, indent=2) + "\n")
    print("\n".join(shown(found, args.threads)))


if __name__ == "__main__":
    main()

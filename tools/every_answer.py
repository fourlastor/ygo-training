"""The start of experiments/2026-12-17-every-answer-a-turn-on.md's arms, and their pace.

``start FROM TO VERSION``: the ring of FROM (its runs FROM/r0 onwards, the last one the
learner, experiments/commands/ring.sh) as it stood at its runs' checkpoint VERSION, made in TO,
which must not exist: each run's checkpoint VERSION, the learner's every checkpoint up to it
(its past selves among them), every checkpoint's description up to it, each run's metrics to
there and its record, the past selves taken from TO's learner. The checkpoints are hard links:
nothing of FROM's is written, and a ring that goes on in TO writes its own.

``pace RING [RING...] --control CONTROL --from VERSION``: each ring's learner updates an hour
over the updates its runs made after VERSION but the first SKIP of each (the first of a launch
ready the card and the duels in flight), by the median time of a run's update, its runs making
theirs side by side; and the decisions branched and played of an update. The control's the same
way, to its checkpoint UNTIL where one is given, and two thirds of it, the floor the record
holds the dose to: the control a ring of the same start without the update, on the same card.

    python tools/every_answer.py start runs/.../entropy/seed-2016 runs/.../branches/seed-2016 999
    python tools/every_answer.py pace runs/.../every-answer/dose-0.02/seed-2016 \\
        --control runs/.../every-answer/dose-0/seed-2016 --from 999
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
from pathlib import Path

CHECKPOINT = re.compile(r"^model-(\d{5})\.pt(\.json)?$")


def runs_of(ring: Path) -> list[Path]:
    """A ring's runs in their order, the learner last."""
    found = sorted(
        (path for path in ring.iterdir() if re.fullmatch(r"r\d+", path.name)),
        key=lambda path: int(path.name[1:]),
    )
    if len(found) < 2:
        raise SystemExit(f"{ring} holds no ring of two runs or more")
    return found


def start(source: Path, target: Path, version: int) -> None:
    if target.exists():
        raise SystemExit(f"{target} exists: a start is made in a folder of its own")
    runs = runs_of(source)
    learner = runs[-1]
    made = target.resolve()
    for run in runs:
        own = run / "checkpoints" / f"model-{version:05d}.pt"
        if not own.exists():
            raise SystemExit(f"{own} is not there: the ring did not stand at {version} in it")
    for run in runs:
        into = made / run.name
        (into / "checkpoints").mkdir(parents=True)
        for path in sorted((run / "checkpoints").iterdir()):
            match = CHECKPOINT.match(path.name)
            if match is None or int(match.group(1)) > version:
                continue
            # The learner's every checkpoint, its past selves among them; the others' at VERSION.
            if match.group(2) or run == learner or int(match.group(1)) == version:
                os.link(path, into / "checkpoints" / path.name)
        kept = []
        with (run / "metrics.jsonl").open(encoding="utf8") as lines:
            for line in lines:
                if line.strip() and int(json.loads(line)["version"]) <= version:
                    kept.append(line if line.endswith("\n") else line + "\n")
        (into / "metrics.jsonl").write_text("".join(kept), encoding="utf8")
        described = json.loads((run / "run.json").read_text(encoding="utf8"))
        selves = described.get("past_selves")
        if selves:
            if Path(selves["learner"]).resolve() != learner.resolve():
                raise SystemExit(f"{run}'s past selves are not its ring's learner's")
            selves["learner"] = str(made / learner.name)
        (into / "run.json").write_text(
            json.dumps(described, indent=2, sort_keys=True), encoding="utf8"
        )
        for name in sorted(path.name for path in run.iterdir() if path.is_file()):
            if name not in {"metrics.jsonl", "run.json"}:
                shutil.copy2(run / name, into / name)
        print(f"{into}: {len(kept)} updates, the run's checkpoint {version:05d}")


def updates(run: Path, after: int, until: int | None = None) -> list[dict]:
    """A run's metrics after checkpoint ``after`` and to ``until``, in order."""
    found = []
    with (run / "metrics.jsonl").open(encoding="utf8") as lines:
        for line in lines:
            if line.strip():
                metrics = json.loads(line)
                version = int(metrics["version"])
                if version > after and (until is None or version <= until):
                    found.append(metrics)
    return found


def pace_of(ring: Path, after: int, skip: int, until: int | None = None) -> dict[str, float]:
    runs = runs_of(ring)
    times, branched, played = [], [], []
    for run in runs:
        made = updates(run, after, until)[skip:]
        times.extend(float(metrics["wall_seconds"]) for metrics in made)
        branched.extend(float(metrics.get("branched_decisions", 0.0)) for metrics in made)
        played.extend(float(metrics.get("branched_prompts", 0.0)) for metrics in made)
    if not times:
        return {"updates": 0.0}
    median = statistics.median(times)
    return {
        "updates": float(len(times)),
        "median_seconds": median,
        "per_hour": len(runs) * 3600.0 / median,
        "branched": statistics.fmean(branched),
        "played": statistics.fmean(played),
    }


def pace(rings: list[Path], control: Path, after: int, skip: int, until: int | None) -> None:
    base = pace_of(control, after, skip, until)
    floor = 2.0 / 3.0 * base["per_hour"]
    print(
        f"control {control}: {base['per_hour']:.0f} learner updates an hour "
        f"(a run's update {base['median_seconds']:.1f} s, {base['updates']:.0f} updates); "
        f"two thirds {floor:.0f}"
    )
    for ring in rings:
        found = pace_of(ring, after, skip)
        if not found["updates"]:
            print(f"{ring}: no update after {after} past the first {skip}")
            continue
        print(
            f"{ring}: {found['per_hour']:.0f} an hour ({found['per_hour'] / base['per_hour']:.2f} "
            f"of the control's, {'over' if found['per_hour'] >= floor else 'under'} two thirds; "
            f"a run's update {found['median_seconds']:.1f} s over {found['updates']:.0f}); "
            f"{found['branched']:.0f} decisions branched an update, "
            f"{found['played']:.0f} decisions played on from them"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    made = commands.add_parser("start")
    made.add_argument("source", type=Path)
    made.add_argument("target", type=Path)
    made.add_argument("version", type=int)
    told = commands.add_parser("pace")
    told.add_argument("rings", type=Path, nargs="+")
    told.add_argument("--control", type=Path, required=True)
    told.add_argument("--from", dest="after", type=int, required=True)
    told.add_argument("--until", type=int, default=None)
    told.add_argument("--skip", type=int, default=5)
    args = parser.parse_args()
    if args.command == "start":
        start(args.source, args.target, args.version)
    else:
        pace(args.rings, args.control, args.after, args.skip, args.until)


if __name__ == "__main__":
    main()

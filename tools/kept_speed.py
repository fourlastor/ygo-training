"""The kept view's cost in speed: reading 2 of
experiments/2026-12-17-kept-cards-and-belief-head.md.

    YGO_EXTRA_DECKS=LISTS .venv/bin/python tools/kept_speed.py measure CHECKPOINT \\
        --suite SUITE --seed SEED --library before=PATH --library with=PATH --output OUT.json

The network plays itself at its first choice on the suite's deals, DUELS of
them a block, spread over its cases. Each block is played by each build of
the environment in turn, the builds alternated block by block, each block in
a process of its own (`YGO_ENV_LIBRARY`): the policies' pin before the kept
view and the one with it. The network reads its view as now in both, so the
duels are the same: their digests are compared. A block's time is the
library's (the engines, the pilots, the packing of each decision: `Round.
seconds`), each decision's share of it, the network's calls apart, which are
the same work in both. The share the kept view adds is the builds' difference
over the first's, its error from the spread of the blocks' pairs; where it
leaves 1% open, more blocks are asked (`--blocks`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def dealt(suite: dict[str, Any], seed: int, duels: int) -> list[dict[str, Any]]:
    """The suite's games, dealt as `evaluate-suite` deals them, the network
    in both seats: ``duels`` of them, spread evenly over the suite's."""
    from ygo_training.orchestration import evaluation_assignments

    games: list[dict[str, Any]] = []
    for index, case in enumerate(suite["cases"]):
        opponents = str(case["opponent"]).split(",")
        for game in evaluation_assignments(
            opponents,
            int(case["games"]),
            seed + int(case.get("seed_index", index)) * 10_000_000,
        ):
            games.append({**game, "learner": str(case["learner"]), "other": "self"})
    if duels > len(games):
        raise SystemExit(f"The suite deals {len(games)} games, fewer than {duels}")
    return [games[place * len(games) // duels] for place in range(duels)]


def block(args: argparse.Namespace) -> dict[str, Any]:
    """One block, played by the build `YGO_ENV_LIBRARY` names."""
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, _setups

    torch.set_num_threads(args.torch_threads)
    model, _ = load_inference_model(args.checkpoint, device="cpu")
    games = dealt(json.loads(args.suite.read_text()), args.seed, args.duels)
    setups = [
        _setups(game["learner"], [game], {"control": "caller"}, args.limit)[0] for game in games
    ]
    seconds = {"threads": 0.0, "batch": 0.0, "copy": 0.0, "step": 0.0, "network": 0.0}
    decisions = 0
    digests: list[str | None] = [None] * len(games)
    started = time.perf_counter()
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        first = pool.submit(setups)
        answers: Any = ()
        while True:
            stepped = time.perf_counter()
            round_ = pool.step(answers)
            seconds["step"] += time.perf_counter() - stepped
            for name in ("threads", "batch", "copy"):
                seconds[name] += float(round_.seconds.get(name, 0.0))
            for over in round_.finished:
                digests[int(over["duel"]) - first] = str(over["digest"])
            if not len(round_):
                if round_.in_flight:
                    raise SystemExit(f"{round_.in_flight} duels neither ended nor asked")
                break
            called = time.perf_counter()
            batch = {name: torch.from_numpy(array) for name, array in round_.arrays.items()}
            with torch.no_grad():
                logits, _ = model(batch)
            answers = logits.argmax(-1).numpy().astype(np.uint32)
            seconds["network"] += time.perf_counter() - called
            decisions += len(round_)
    return {
        "library": os.environ.get("YGO_ENV_LIBRARY"),
        "duels": len(games),
        "decisions": decisions,
        "seconds": seconds,
        "wall": time.perf_counter() - started,
        "digests": digests,
    }


def measure(args: argparse.Namespace) -> dict[str, Any]:
    libraries = dict(item.split("=", 1) for item in args.library)
    if len(libraries) != 2:
        raise SystemExit("Name two builds: --library before=PATH --library with=PATH")
    blocks: list[dict[str, Any]] = []
    for index in range(args.blocks):
        # Alternated, the first build first in even blocks and last in odd.
        order = list(libraries.items())
        if index % 2:
            order.reverse()
        for name, library in order:
            played = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "block",
                    str(args.checkpoint),
                    *("--suite", str(args.suite), "--seed", str(args.seed)),
                    *("--duels", str(args.duels), "--limit", str(args.limit)),
                    *("--threads", str(args.threads), "--slots", str(args.slots)),
                    *("--torch-threads", str(args.torch_threads)),
                ],
                cwd=ROOT,
                env={**os.environ, "YGO_ENV_LIBRARY": str(Path(library).resolve())},
                text=True,
                capture_output=True,
                check=True,
            )
            told = json.loads(played.stdout.splitlines()[-1])
            blocks.append({"block": index, "build": name, **told})
            print(
                f"block {index} {name}: {told['decisions']:,} decisions, "
                f"{1e6 * told['seconds']['threads'] / told['decisions']:.1f} µs a decision",
                file=sys.stderr,
            )
    result = {
        "checkpoint": str(args.checkpoint),
        "suite": str(args.suite),
        "seed": args.seed,
        "builds": libraries,
        "blocks": blocks,
        "read": read(blocks, list(libraries)),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def read(blocks: list[dict[str, Any]], builds: list[str]) -> dict[str, Any]:
    """Each build's time a decision, by the library's threads and in all but
    the network's calls, and the share the second adds to the first's, its
    error from the spread of the blocks' pairs."""
    before, kept = builds
    told: dict[str, Any] = {}
    paired = {}
    for index in sorted({item["block"] for item in blocks}):
        pair = {item["build"]: item for item in blocks if item["block"] == index}
        if set(pair) == {before, kept}:
            paired[index] = pair
    told["same_duels"] = all(
        pair[before]["digests"] == pair[kept]["digests"] for pair in paired.values()
    )
    for measure_name, of in (("threads", ("threads",)), ("all", ("step",))):
        shares = []
        for pair in paired.values():
            each = {
                name: sum(pair[name]["seconds"][part] for part in of) / pair[name]["decisions"]
                for name in (before, kept)
            }
            shares.append(each[kept] / each[before] - 1)
        mean = sum(shares) / len(shares)
        error = (
            math.sqrt(sum((share - mean) ** 2 for share in shares) / (len(shares) - 1))
            / math.sqrt(len(shares))
            if len(shares) > 1
            else float("nan")
        )
        a_decision = {
            name: sum(sum(pair[name]["seconds"][part] for part in of) for pair in paired.values())
            / sum(pair[name]["decisions"] for pair in paired.values())
            for name in (before, kept)
        }
        told[measure_name] = {
            "seconds_a_decision": a_decision,
            "added": mean,
            "error": error,
            "open": not (mean + 2 * error < 0.01 or mean - 2 * error >= 0.01),
        }
    return told


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("measure", "block"):
        command = commands.add_parser(name)
        command.add_argument("checkpoint", type=Path)
        command.add_argument("--suite", type=Path, required=True)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--duels", type=int, default=2000)
        command.add_argument("--limit", type=int, default=4096)
        command.add_argument("--threads", type=int, default=8)
        command.add_argument("--slots", type=int, default=32)
        command.add_argument("--torch-threads", type=int, default=4)
        if name == "measure":
            command.add_argument("--library", action="append", required=True)
            command.add_argument("--blocks", type=int, default=4)
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "block":
        print(json.dumps(block(args)))
    else:
        told = measure(args)["read"]
        print(json.dumps(told, indent=2))


if __name__ == "__main__":
    main()

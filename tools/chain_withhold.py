"""Chain windows withheld at play (raised on 2026-12-12): a checkpoint in both seats over the
pool's decks, as the chain levers' exposure sweep of 2026-12-02 played them (each deck the
learner's against 33 decks spread over the pool, two games a pair, seed 2012), once as it plays
and once with the learner's seat withholding the chain windows of the moments named
(`SeatSetup::chain_withhold`, `withheld` in crates/ygo-env/src/episode.rs), on the same deals.

Read game by game: the games whose course the withholding changed (another digest of the duel's
questions and answers), the windows withheld a game, and the withheld seat's result over the
plain one's in points, with its standard error over the decks (each deck's games together).

    .venv/bin/python tools/chain_withhold.py OUT.json --checkpoint CHECKPOINT --decks DEALS.json \\
        [--moments draw standby main-end] [--device cuda] [--threads 8] [--slots 256]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# The moments of a turn, as the engine marks them (`moment` in crates/ygo-env/src/episode.rs).
MOMENTS = {"draw": 0x1, "standby": 0x2, "main-end": 0x4, "battle-start": 0x8, "battle-end": 0x10, "end": 0x20}
POINTS = {"win": 1.0, "draw": 0.5, "loss": 0.0}
KEPT = ("learner", "index", "seed", "opponent", "learner_player", "outcome", "terminal", "turns", "digest", "levers")


def assignments(decks: list[str]) -> list[dict[str, Any]]:
    """Each deck the learner's against every sixteenth deck of the pool, two games a pair."""
    from ygo_training.orchestration import evaluation_assignments

    opponents = decks[::16]
    listed = []
    for number, learner in enumerate(decks):
        for game in evaluation_assignments(opponents, 2, 2012):
            listed.append({**game, "index": number * 1000 + int(game["index"]), "learner": learner, "other": "checkpoint"})
    return listed


def played(network: Any, listed: list[dict[str, Any]], withhold: int, args: argparse.Namespace) -> list[dict[str, Any]]:
    from ygo_training.pool import DuelPool, evaluate_games

    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        results = evaluate_games(
            pool, network, args.device, learner=listed[0]["learner"], assignments=listed, limit=4096,
            held=network, chain_withhold=withhold,
        )
    learners = {int(game["index"]): game["learner"] for game in listed}
    return [{key: ({**result, "learner": learners[int(result["index"])]})[key] for key in KEPT} for result in results]


def score(game: dict[str, Any]) -> float:
    return POINTS[str(game["outcome"])] if game["terminal"] else 0.5


def read(plain: list[dict[str, Any]], withheld: list[dict[str, Any]], moments: list[str]) -> dict[str, Any]:
    by_deck: dict[str, list[float]] = defaultdict(list)
    changed: dict[str, int] = defaultdict(int)
    for one, other in zip(plain, withheld, strict=True):
        assert (one["index"], one["seed"]) == (other["index"], other["seed"])
        by_deck[one["learner"]].append(score(other) - score(one))
        changed[one["learner"]] += one["digest"] != other["digest"]
    games = sum(len(values) for values in by_deck.values())
    means = [sum(values) / len(values) for values in by_deck.values()]
    centre = sum(means) / len(means)
    error = math.sqrt(sum((mean - centre) ** 2 for mean in means) / (len(means) - 1) / len(means))
    return {
        "moments": moments,
        "games": games,
        "decks": len(by_deck),
        "changed": sum(changed.values()),
        "withheld_a_game": sum(int(game["levers"].get("withheld", 0)) for game in withheld) / games,
        "points": 100 * centre,
        "error": 100 * error,
        "most_changed": sorted(((deck, count) for deck, count in changed.items()), key=lambda item: -item[1])[:12],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--decks", type=Path, required=True, help="a deals file whose `decks` are the pool's")
    parser.add_argument("--moments", nargs="+", default=["draw", "standby", "main-end"], choices=sorted(MOMENTS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--slots", type=int, default=256)
    args = parser.parse_args()

    from ygo_training.checkpoints import load_inference_model

    network = load_inference_model(args.checkpoint, device=args.device)[0].eval()
    network.requires_grad_(False)
    decks = json.loads(args.decks.read_text())["decks"]
    listed = assignments(decks)
    withhold = 0
    for name in args.moments:
        withhold |= MOMENTS[name]
    began = time.perf_counter()
    plain = played(network, listed, 0, args)
    print(f"{len(plain)} games as it plays in {time.perf_counter() - began:.0f} s", flush=True)
    began = time.perf_counter()
    withheld = played(network, listed, withhold, args)
    print(f"{len(withheld)} games withholding {' '.join(args.moments)} in {time.perf_counter() - began:.0f} s", flush=True)
    reading = read(plain, withheld, args.moments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "reading": reading,
                                       "plain": plain, "withheld": withheld}) + "\n")
    print(
        f"{args.checkpoint}, withholding {' '.join(args.moments)}: {reading['withheld_a_game']:.1f} windows a game; "
        f"the course changed in {reading['changed']} of {reading['games']} games; "
        f"{reading['points']:+.2f} ± {reading['error']:.2f} points over its plain play ({reading['decks']} decks)",
        flush=True,
    )


if __name__ == "__main__":
    main()

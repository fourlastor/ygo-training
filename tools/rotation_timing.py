"""What bringing teachers to the card costs an update: the way it was until
2026-12-04, and the way it is now (`ygo_training.rotation`).

    uv run python tools/rotation_timing.py CHAMPION... --decisions 100

A distillation asks each of its teachers once an update for its decisions:
some 100 of them where 520 duels are shared among 510 decks. Each champion
given here answers the same real decisions, the first DECISIONS of a few duels
played by the first champion through the pool as a run plays them, in one
call read back as an update reads it, three ways:

- kept on the card: what the answers cost by themselves;
- before: each moved to the card weight by weight from memory that is not
  pinned, and moved back after (`frozen_play.on_card` until 2026-12-04);
- now: each in pinned memory, its copy made while the one before answers,
  nothing copied back (`rotation.in_turns`).

The three ways take turns, REPEATS times, so that a card shared with other
work weighs on each alike. Told for each: the milliseconds a teacher, those
over the answers alone, and that cost for an update at 510 teachers kept off
the card, and at 260 (250 kept on it). The moves alone, with no answers, are
told beside. The answers of the three ways are checked to be the same numbers.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from ygo_training import apart
from ygo_training.checkpoints import load_inference_model
from ygo_training.pool import DuelPool, sampled_games
from ygo_training.rotation import in_turns, kept_off_card
from ygo_training.schedules import rollout_games

ROOT = Path(__file__).resolve().parents[1]
OPPONENTS = ["monarch", "heroes", "burn", "gladiator", "lightsworn", "blackwing"]
# Teachers an update asks at the pool's scale: every deck's champion, and those
# past 250 that a 16M student's card keeps beside it.
UPDATE = 510
PAST_KEPT = 260


@contextmanager
def moved_and_back(network: torch.nn.Module, device: str) -> Iterator[None]:
    """A network brought to the card as `frozen_play.on_card` brought it until
    2026-12-04: moved there, and moved back where it was."""
    home = next(network.parameters()).device
    network.to(device)
    try:
        yield
    finally:
        network.to(home)


def loaded(path: Path, device: str) -> torch.nn.Module:
    network, _ = load_inference_model(path, device=device)
    network.requires_grad_(False)
    return network


def decisions(network: torch.nn.Module, count: int, device: str) -> dict[str, torch.Tensor]:
    """The first ``count`` decisions of a few duels ``network`` plays, the
    learner's seat and its opponent's, as the batch a model is given, on
    ``device``."""
    games = rollout_games(2012 * 1024, 2, OPPONENTS, others=["self"] * len(OPPONENTS))
    with DuelPool(ROOT, threads=3, slots=4) as pool:
        trajectories, _ = sampled_games(
            pool,
            network,
            device,
            learner="blackwing",
            games=games,
            limit=4096,
            rollout_seed=2012 * 1024,
            temperature=1.0,
        )
        rows = [step["row"] for trajectory in trajectories for step in trajectory["steps"]]
        if len(rows) < count:
            raise SystemExit(f"the duels gave {len(rows)} decisions, fewer than {count}")
        arrays = pool.batch(rows[:count])
    return {name: torch.from_numpy(array).to(device) for name, array in arrays.items()}


def answer(network: torch.nn.Module, given: dict[str, torch.Tensor]) -> torch.Tensor:
    """A teacher's answers as an update reads them back
    (`optimization.PpoOptimizer._frozen_answers`)."""
    return apart.called(network, given, apart.SCORES)[0].float().cpu()


def timed(work: Callable[[], list[Any]]) -> tuple[float, list[Any]]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    made = work()
    torch.cuda.synchronize()
    return time.perf_counter() - started, made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("champions", type=Path, nargs="+")
    parser.add_argument("--decisions", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise SystemExit("teachers are brought to a card: this needs one")
    device = args.device
    count = len(args.champions)
    with torch.no_grad():
        given = decisions(loaded(args.champions[0], device), args.decisions, device)
        on_card = [loaded(path, device) for path in args.champions]
        before = [loaded(path, "cpu") for path in args.champions]
        now = [kept_off_card(loaded(path, "cpu")) for path in args.champions]

        def resident() -> list[Any]:
            return [answer(network, given) for network in on_card]

        def moved() -> list[Any]:
            made = []
            for network in before:
                with moved_and_back(network, device):
                    made.append(answer(network, given))
            return made

        def turned() -> list[Any]:
            return [answer(network, given) for network in in_turns(now, device)]

        def moved_alone() -> list[Any]:
            for network in before:
                with moved_and_back(network, device):
                    torch.cuda.synchronize()
            return []

        def turned_alone() -> list[Any]:
            for _ in in_turns(now, device):
                torch.cuda.synchronize()
            return []

        ways = {
            "kept on the card": resident,
            "before": moved,
            "now": turned,
            "before, moves alone": moved_alone,
            "now, moves alone": turned_alone,
        }
        # Once each first, not timed: the card's kernels chosen and its memory
        # taken, as in a run's first update.
        answers = {name: way() for name, way in ways.items()}
        for name in ("before", "now"):
            if not all(
                torch.equal(one, other)
                for one, other in zip(answers[name], answers["kept on the card"], strict=True)
            ):
                raise SystemExit(f"{name}: the answers are not those of the teachers kept there")
        seconds: dict[str, list[float]] = {name: [] for name in ways}
        for _ in range(args.repeats):
            for name, way in ways.items():
                spent, _ = timed(way)
                seconds[name].append(spent)
    alone = statistics.median(seconds["kept on the card"]) / count * 1000
    lines = [
        (
            f"{count} champions, {args.decisions} decisions each, {args.repeats} repeats, "
            f"{torch.cuda.get_device_name(0)}; the median of the repeats, ms a teacher:"
        ),
        f"  kept on the card        {alone:7.2f}",
    ]
    for name in ("before", "now"):
        each = statistics.median(seconds[name]) / count * 1000
        over = each - alone
        lines.append(
            f"  {name:<22}  {each:7.2f}  +{over:6.2f} over the answers alone: "
            f"{over * UPDATE / 1000:5.2f} s an update at {UPDATE} kept off the card, "
            f"{over * PAST_KEPT / 1000:5.2f} s at {PAST_KEPT}"
        )
    for name in ("before, moves alone", "now, moves alone"):
        each = statistics.median(seconds[name]) / count * 1000
        spread = [value / count * 1000 for value in seconds[name]]
        lines.append(f"  {name:<22}  {each:7.2f}  (repeats {min(spread):.2f} to {max(spread):.2f})")
    lines.append("The answers of the three ways are the same numbers.")
    report = "\n".join(lines)
    print(report)
    if args.output is not None:
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()

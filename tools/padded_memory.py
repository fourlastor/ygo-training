"""The card's memory of a batch that holds one decision of many answers of
many cards, given to a network whole and apart (`ygo_training.apart`): what
stopped runs by the card's memory from 2026-11-03, two at once.

    uv run python tools/padded_memory.py CHECKPOINT --decisions 520 --answers 150 --members 30

DECISIONS ordinary decisions (two answers to an open chain window, no cards)
beside one selection of ANSWERS answers of MEMBERS cards each, answered as a
round is played (no gradients) and as a minibatch is trained on (its pass and
the gradients back): the most the card held above what it held before, given
whole and apart, and whether the network gave the same scores both ways. A
way that runs out of the card's memory is told so.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.views import (
    ACTIVATE,
    MONSTER,
    OTHER_MONSTER,
    SPELL,
    choice,
    library,
    named,
    view,
)
from ygo_training import apart
from ygo_training.checkpoints import load_inference_model

CODES = (MONSTER, OTHER_MONSTER, SPELL)


def batch(decisions: int, answers: int, members: int) -> dict[str, Any]:
    """The arrays of the batch, as the library makes them."""
    heavy = view(
        choices=[
            choice(
                ACTIVATE,
                named(code=CODES[index % 3]),
                members=[named(code=CODES[(index + k) % 3]) for k in range(members)],
            )
            for index in range(answers)
        ]
    )
    return library().batch([view()] * decisions + [heavy])


def held(function: Callable[[], torch.Tensor]) -> tuple[float | None, torch.Tensor | None]:
    """The most the card held above what it held before ``function``, in GiB,
    and what it gave; none where the card's memory ran out."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    try:
        made = function()
        torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, None
    return (torch.cuda.max_memory_allocated() - before) / 2**30, made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--decisions", type=int, default=520)
    parser.add_argument("--answers", type=int, default=150)
    parser.add_argument("--members", type=int, default=30)
    args = parser.parse_args()
    model, _ = load_inference_model(args.checkpoint, device="cuda")
    arrays = batch(args.decisions, args.answers, args.members)
    given = {name: torch.from_numpy(array).to("cuda") for name, array in arrays.items()}
    offered = given["action_mask"].bool()
    count, width = arrays["action_mask"].shape
    planned = apart.SLOTS
    found: dict[str, Any] = {
        "slots": apart.slots(count, width, arrays["action_member_mask"].shape[2]),
        "slots_apart": planned,
    }
    scores = {}
    for way, slots in (("whole", 1 << 62), ("apart", planned)):
        apart.SLOTS = slots

        def played() -> torch.Tensor:
            with torch.no_grad():
                return apart.answered(model, arrays, "cuda")[0]

        def trained() -> torch.Tensor:
            # As a run trains: cuDNN's pass back through the history's LSTM is
            # made only in training mode.
            model.train()
            try:
                model.zero_grad(set_to_none=True)
                logits, values = apart.called(model, given, apart.SCORES)
                (logits.masked_fill(~offered, 0.0).sum() + values.sum()).backward()
                return logits.detach()
            finally:
                model.eval()

        play, scores[way] = held(played)
        learn, _ = held(trained)
        found[way] = {"play_gib": play, "learn_gib": learn}
    apart.SLOTS = planned
    if scores["whole"] is not None and scores["apart"] is not None:
        found["same_scores"] = bool(
            torch.allclose(scores["whole"][offered], scores["apart"][offered], atol=1e-4)
        )
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()

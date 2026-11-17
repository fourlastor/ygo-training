"""Champions merged by their weights' changes (task arithmetic): the start, plus each
champion's change from it, weight by weight, as a checkpoint to play
(experiments/2026-11-17-champions-distilled.md, the merge beside the distillation).

    uv run python tools/merge_checkpoints.py START CHAMPION ... --output MERGED.pt

The champions are fine-tuned from START. What comes out has START's step and
metadata, says what it is made of (`merged`), and has a fresh optimizer beside it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ygo_training import checkpoints


def merged(
    start: dict[str, torch.Tensor], champions: list[dict[str, torch.Tensor]]
) -> dict[str, torch.Tensor]:
    """START plus the sum of each champion's change from it, taken in doubles. A mark
    (a boolean, as the cards trained on) is set where any of them sets it; anything
    else that is not a float no update moves, and has to be the same in all of them."""
    if any(state.keys() != start.keys() for state in champions):
        raise SystemExit("The checkpoints do not hold the same weights")
    made = {}
    for name, value in start.items():
        if value.is_floating_point():
            change = sum(state[name].double() - value.double() for state in champions)
            made[name] = (value.double() + change).to(value.dtype)
        elif value.dtype == torch.bool:
            made[name] = value.clone()
            for state in champions:
                made[name] |= state[name]
        elif all(torch.equal(state[name], value) for state in champions):
            made[name] = value
        else:
            raise SystemExit(f"{name} is not a float and differs between the checkpoints")
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("start", type=Path)
    parser.add_argument("champions", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, payload = checkpoints.load_inference_model(args.start)

    def state(path: Path) -> dict[str, torch.Tensor]:
        return torch.load(path, map_location="cpu", weights_only=False)["model"]

    model.load_state_dict(merged(state(args.start), [state(path) for path in args.champions]))
    metadata = {
        **payload["metadata"],
        "merged": {"start": str(args.start), "champions": [str(path) for path in args.champions]},
    }
    optimizer = torch.optim.Adam(model.parameters())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoints.save(args.output, model, optimizer, int(payload["step"]), metadata)
    print(f"{args.output}: the start and {len(args.champions)} champions' changes")


if __name__ == "__main__":
    main()

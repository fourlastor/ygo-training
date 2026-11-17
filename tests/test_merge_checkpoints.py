"""`tools/merge_checkpoints.py`: champions merged by their weights' changes from their
start (task arithmetic), as a checkpoint to play."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from ygo_training import checkpoints
from ygo_training.model import PolicyValueNet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "merge_checkpoints", ROOT / "tools/merge_checkpoints.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)


def saved(path: Path, seed: int, step: int) -> dict[str, torch.Tensor]:
    """A checkpoint of a network of its own seed, and that network's weights."""
    torch.manual_seed(seed)
    model = PolicyValueNet()
    checkpoints.save(path, model, torch.optim.Adam(model.parameters()), step, {"duels": 520.0})
    return model.state_dict()


def test_the_merge_is_the_start_and_each_champions_change(tmp_path, monkeypatch):
    start, one, two = (tmp_path / f"{name}.pt" for name in ("start", "one", "two"))
    states = [saved(path, seed, 3840) for seed, path in enumerate((start, one, two))]
    output = tmp_path / "merged" / "merge.pt"
    arguments = ["merge_checkpoints.py", str(start), str(one), str(two), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", arguments)
    tool.main()
    model, payload = checkpoints.load_inference_model(output)
    for name, value in model.state_dict().items():
        if value.is_floating_point():
            expected = (
                states[0][name].double()
                + (states[1][name].double() - states[0][name].double())
                + (states[2][name].double() - states[0][name].double())
            )
            assert torch.allclose(value.double(), expected, atol=1e-5), name
        else:
            assert torch.equal(value, states[0][name]), name
    assert payload["metadata"]["merged"]["champions"] == [str(one), str(two)]
    assert payload["step"] == 3840


def test_one_champion_merged_is_that_champion():
    start = {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor([3])}
    champion = {"w": torch.tensor([1.5, 1.0]), "n": torch.tensor([3])}
    made = tool.merged(start, [champion])
    assert torch.allclose(made["w"], champion["w"]) and torch.equal(made["n"], start["n"])


def test_weights_that_are_not_floats_must_agree():
    start = {"n": torch.tensor([3])}
    with pytest.raises(SystemExit, match="differs"):
        tool.merged(start, [{"n": torch.tensor([4])}])


def test_a_card_trained_on_by_any_of_them_is_trained_on():
    start = {"card_trained": torch.tensor([True, False, False])}
    champions = [
        {"card_trained": torch.tensor([True, True, False])},
        {"card_trained": torch.tensor([True, False, False])},
    ]
    assert tool.merged(start, champions)["card_trained"].tolist() == [True, True, False]

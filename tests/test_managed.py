"""The card's tensors in CUDA's managed memory (`ygo_training.managed`, `train
--managed-memory`): what a run is told, and RMM's count read either way it is
given. RMM itself, and the card, are tried on the CUDA machine
(experiments/commands/managed-memory.sh)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.test_cli import parser
from ygo_training import managed
from ygo_training.__main__ import trainer_config
from ygo_training.config import TrainerConfig


def test_managed_memory_is_the_cards_and_without_graphs():
    with pytest.raises(ValueError, match="a run on a card"):
        TrainerConfig(managed_memory=True, inference_graphs=0)
    with pytest.raises(ValueError, match="inference_graphs 0"):
        TrainerConfig(managed_memory=True, device="cuda")
    assert TrainerConfig(managed_memory=True, device="cuda", inference_graphs=0).managed_memory


def test_a_run_asks_for_managed_memory_by_its_flag():
    asked = parser().parse_args(
        ["train", "--device", "cuda", "--inference-graphs", "0", "--managed-memory"]
    )
    assert trainer_config(asked).managed_memory
    assert not trainer_config(parser().parse_args(["train"])).managed_memory


@pytest.mark.parametrize(
    "counts",
    [
        {"current_bytes": 3, "peak_bytes": 7},
        SimpleNamespace(current_bytes=3, peak_bytes=7),
    ],
)
def test_rmms_count_is_read_as_a_mapping_or_as_attributes(counts, monkeypatch):
    assert not managed.installed()
    monkeypatch.setattr(managed, "_counted", SimpleNamespace(allocation_counts=counts))
    assert managed.installed()
    assert managed.held() == {"now": 3.0, "most": 7.0}

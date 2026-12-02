"""EDOPro's chain levers in an evaluation (`pool.evaluate_games`, `chain_pass`
and `chain_order`; `lever` in `crates/ygo-env/src/episode.rs`): a chain window
that a lever the seat turns on answers is never shown to the network, and one
it would answer is counted where the network is shown it."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from ygo_training.environment import library_path
from ygo_training.evaluation import summarize_results
from ygo_training.orchestration import evaluation_assignments
from ygo_training.pool import DuelPool, evaluate_games

ROOT = Path(__file__).resolve().parents[1]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release"),
]


@pytest.fixture(scope="module")
def model():
    import torch

    torch.set_num_threads(2)
    from ygo_training.model import PolicyValueNet

    torch.manual_seed(45)
    return PolicyValueNet().eval()


def levers(model, **turned_on) -> Counter:
    """The learner's lever counts over the same games, with the levers named."""
    with DuelPool(ROOT, threads=2, slots=8) as duels:
        results = evaluate_games(
            duels,
            model,
            "cpu",
            learner="blackwing",
            assignments=evaluation_assignments(["monarch", "lightsworn", "burn"], 4, 2012),
            limit=4096,
            **turned_on,
        )
    counted = Counter()
    for result in results:
        counted.update(result["levers"])
    assert summarize_results(results)["levers"] == dict(sorted(counted.items()))
    return counted


def test_a_lever_answers_the_windows_it_turns_on_and_none_is_shown(model):
    off = levers(model)
    # With none turned on, nothing is answered for the network, and the
    # windows a lever would answer are shown to it.
    assert off["passed"] == off["ordered"] == 0
    assert off["pass_shown"] > 0
    assert off["pass_differed"] <= off["pass_shown"]
    passing = levers(model, chain_pass=True)
    assert passing["passed"] > 0 and passing["pass_shown"] == 0
    assert passing["ordered"] == 0
    ordering = levers(model, chain_order=True)
    assert ordering["order_shown"] == 0 and ordering["passed"] == 0
    both = levers(model, chain_pass=True, chain_order=True)
    assert both["pass_shown"] == both["order_shown"] == 0
    assert both["passed"] > 0

"""The weight of a frozen reference lowered over a run (`train --distill-decay FINAL FROM TO`),
as the entropy bonus is lowered (tests/test_entropy_decay.py): a network begun from a copy is
held to it at first, and let go by degrees."""

import copy

import pytest
import torch

from tests.test_cli import parser
from tests.test_distill import HELD, config, duel, optimizer, shaken
from ygo_training.__main__ import trainer_config
from ygo_training.config import TrainerConfig
from ygo_training.model import PolicyValueNet
from ygo_training.schedules import decayed_distill_weight


@pytest.fixture
def model() -> PolicyValueNet:
    torch.manual_seed(2012)
    return PolicyValueNet(embedding_dim=8, hidden_dim=16)


def test_the_weight_holds_then_falls_on_a_line_then_holds():
    decay = (0.0, 4000, 5000)
    assert decayed_distill_weight(1.0, decay, 4000) == 1.0
    assert decayed_distill_weight(1.0, decay, 4250) == pytest.approx(0.75)
    assert decayed_distill_weight(1.0, decay, 5000) == 0.0
    assert decayed_distill_weight(1.0, None, 10**6) == 1.0


def test_the_decay_is_checked_and_train_takes_it():
    assert config().distill_decay is None
    assert config(distill_decay=(0.0, 4000.0, 5000.0)).distill_decay == (0.0, 4000, 5000)
    for wrong in ((-0.1, 0, 10), (0.0, 10, 5), (0.0, -1, 5), (0.0, 0.5, 5)):
        with pytest.raises(ValueError, match="distill_decay"):
            config(distill_decay=wrong)
    with pytest.raises(ValueError, match="distill_reference"):
        TrainerConfig(distill_decay=(0.0, 0, 10))
    given = ["train", "--learner", "monarch", "--distill-reference", "frozen.pt"]
    given += ["--distill-weight", "1", "--distill-decks", "monarch"]
    told = trainer_config(parser().parse_args([*given, "--distill-decay", "0", "4000", "5000"]))
    assert told.distill_decay == (0.0, 4000, 5000)
    assert trainer_config(parser().parse_args(given)).distill_decay is None


def test_a_pass_is_held_by_the_weight_of_the_learner_s_update(model):
    """Each pass is the one a run of that constant weight makes, and at 0 PPO's alone."""
    reference = shaken(model)

    def passed(step: int, reference=reference, **changed):
        net = copy.deepcopy(model)
        held = optimizer(net, reference, **changed)
        held.begin_update(step)
        metrics = held.update([duel(*HELD)])
        return torch.cat([value.flatten() for value in net.parameters()]).detach(), metrics

    decay = {"distill_decay": (0.0, 2, 6)}
    # The learner's updates before a run's update N are N - 1: held whole, by half, let go.
    for step, weight in ((1, 1.0), (5, 0.5)):
        faded, metrics = passed(step, **decay)
        constant, plain = passed(step, distill_weight=weight)
        assert torch.equal(faded, constant)
        assert metrics["distill_weight"] == weight and "distill_weight" not in plain
        assert metrics["distill_decisions"] == 6.0
    freed, metrics = passed(7, **decay)
    alone, _ = passed(7, reference=None)
    assert torch.equal(freed, alone)
    assert metrics["distill_weight"] == 0.0 and metrics["distill_decisions"] == 0.0
    # The third run of a ring of four: its update 1 is the learner's pass after 2 updates.
    ring = {"ring_of": 4, "ring_replica": 2, "ring_dir": "ring"}
    assert passed(1, distill_decay=(0.0, 0, 4), **ring)[1]["distill_weight"] == 0.5

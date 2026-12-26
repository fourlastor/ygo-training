"""The entropy bonus counted by how open its duel still is (`train --decided-entropy`,
`ppo.open_still`): whole in an even duel, next to nothing in one all but won or lost."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ygo_training.config import TrainerConfig
from ygo_training.environment import library_path
from ygo_training.ppo import open_still

ROOT = Path(__file__).resolve().parents[1]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


def test_a_duel_is_as_open_as_its_end_is_not_told():
    assert open_still(0.0, 0.1) == 1.0
    assert open_still(-0.6, 0.1) == open_still(0.6, 0.1) == pytest.approx(0.64)
    # All but won or lost, the least; an estimate past the ends too.
    assert open_still(0.99, 0.1) == open_still(-1.2, 0.1) == 0.1
    assert open_still(1.0, 0.0) == 0.0


def test_the_bonus_pushes_each_transaction_by_its_openness_and_is_told_as_it_was():
    import torch

    from ygo_training.ppo import PpoConfig, joint_ppo_loss_components

    logits = [[1.0, 0.0, -0.5], [0.3, 0.0, 0.2], [2.0, 0.0, 0.1]]
    actions = torch.tensor([0, 1, 0])
    # The first two decisions are one transaction's.
    groups, roots = torch.tensor([0, 0, 1]), torch.tensor([0, 2])

    def played(advantages, bonus, openness):
        scores = torch.tensor(logits, requires_grad=True)
        old = torch.distributions.Categorical(logits=scores.detach()).log_prob(actions)
        components = joint_ppo_loss_components(
            scores,
            actions,
            old,
            groups,
            roots,
            torch.tensor(advantages),
            torch.zeros(2),
            torch.zeros(3),
            PpoConfig(entropy_coefficient=bonus, value_coefficient=0.0),
            openness=None if openness is None else torch.tensor(openness),
        )
        components["total"].backward()
        return components, scores.grad

    none, bonus = [0.0, 0.0], 0.3
    whole, push = played(none, bonus, None)
    told, part = played(none, bonus, [0.25, 1.0])
    assert torch.allclose(part[:2], 0.25 * push[:2]) and torch.allclose(part[2], push[2])
    assert torch.equal(told["entropy"], whole["entropy"])
    entropies = torch.distributions.Categorical(logits=torch.tensor(logits)).entropy()
    counted = (0.25 * (entropies[0] + entropies[1]) + entropies[2]) / 2
    assert told["weighted_entropy"].item() == pytest.approx(-bonus * counted.item())
    # Of what the answers earned nothing changes.
    _, earned = played([1.0, -2.0], 0.0, None)
    _, again = played([1.0, -2.0], 0.0, [0.25, 1.0])
    assert torch.equal(earned, again)


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
def test_an_update_counts_a_bonus_by_the_estimate_its_transaction_began_with(monkeypatch):
    from ygo_training import optimization
    from ygo_training.ppo_trainer import PpoTrainer

    config = TrainerConfig(
        workers=1,
        duels=4,
        device="cpu",
        seed=33,
        opponent_decks=["monarch", "burn"],
        pool_threads=2,
        pool_slots=2,
        ppo_epochs=1,
        minibatch=48,
        decided_entropy=0.1,
    )
    asked = optimization.joint_ppo_loss_components
    seen = []

    def watched(*given, **named):
        seen.append(named["openness"])
        return asked(*given, **named)

    monkeypatch.setattr(optimization, "joint_ppo_loss_components", watched)
    with PpoTrainer(ROOT, config) as trainer:
        prepared = trainer.policy_optimizer.prepare_samples
        kept = []

        def prepare(*given, **named):
            found = prepared(*given, **named)
            kept.append(found[0])
            return found

        monkeypatch.setattr(trainer.policy_optimizer, "prepare_samples", prepare)
        told = trainer.train_update()
    first = {}
    for sample in kept[0]:
        first.setdefault(sample.step["_transaction_key"], open_still(sample.step["value"], 0.1))
    found = sorted(round(float(value), 4) for part in seen for value in part)
    assert found == sorted(round(value, 4) for value in first.values())
    assert 0.1 <= min(found) and told["duel_open"] == pytest.approx(
        sum(float(part.mean()) for part in seen) / len(seen), abs=1e-5
    )


@pytest.mark.parametrize("given", [-0.1, 1.0, math.inf])
def test_a_least_that_is_no_share_is_refused(given):
    with pytest.raises(ValueError, match="decided_entropy"):
        TrainerConfig(decided_entropy=given)


def test_training_is_told_the_least():
    from tests.test_cli import parser
    from ygo_training.__main__ import trainer_config

    args = parser().parse_args(["train", "--decided-entropy", "0.1"])
    assert trainer_config(args).decided_entropy == 0.1
    assert trainer_config(parser().parse_args(["train"])).decided_entropy is None

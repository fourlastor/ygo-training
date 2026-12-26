"""The learner's optimizer and its gradient's clip as a run sets them
(docs/gen-3-candidates.md, 16 and 17): Adam as every run before them, or AdamW, whose
decay pulls the layers' matrices and the tables toward 0 at every step and not the
biases; and a step's gradient clipped to a norm of 1 as before, to another, or not at
all, its norm read all the same."""

from __future__ import annotations

import math

import pytest
import torch

from tests.views import SHOWN, step
from ygo_training import checkpoints, optimization
from ygo_training.card_rows import clip_grad_norm_
from ygo_training.config import TrainerConfig
from ygo_training.model import PolicyValueNet
from ygo_training.optimization import PpoOptimizer
from ygo_training.ppo_trainer import optimizer_of
from ygo_training.rewards import OutcomeRewardModel


@pytest.fixture(scope="module")
def model() -> PolicyValueNet:
    torch.manual_seed(2012)
    return PolicyValueNet()


def test_without_a_decay_the_optimizer_is_adam_of_one_group_as_before(model):
    optimizer = optimizer_of(model, TrainerConfig(learning_rate=1e-4))
    assert type(optimizer) is torch.optim.Adam
    (group,) = optimizer.param_groups
    assert group["params"] == list(model.parameters())
    assert group["lr"] == 1e-4 and group["weight_decay"] == 0


def test_with_a_decay_the_matrices_and_tables_decay_and_the_biases_do_not(model):
    optimizer = optimizer_of(model, TrainerConfig(learning_rate=1e-4, weight_decay=0.01))
    assert type(optimizer) is torch.optim.AdamW
    decays, rest = optimizer.param_groups
    assert (decays["decays"], decays["weight_decay"]) == (True, 0.01)
    assert (rest["decays"], rest["weight_decay"]) == (False, 0.0)
    names = {id(value): name for name, value in model.named_parameters()}
    assert all(value.ndim >= 2 for value in decays["params"])
    assert all(value.ndim < 2 for value in rest["params"])
    decayed = {names[id(value)] for value in decays["params"]}
    assert {"card_identity.low.weight", "history.weight_ih_l0", "action.0.weight"} <= decayed
    assert "action.0.bias" not in decayed
    assert len(decays["params"]) + len(rest["params"]) == len(list(model.parameters()))


def test_the_identity_tables_keep_their_multiple_beside_a_decay(model):
    config = TrainerConfig(learning_rate=1e-4, weight_decay=0.01, identity_learning_rate_scale=10.0)
    groups = optimizer_of(model, config).param_groups
    assert [(group["lr_scale"], group["decays"]) for group in groups] == [
        (1.0, True),
        (1.0, False),
        (10.0, True),
    ]
    assert groups[2]["lr"] == pytest.approx(1e-3) and groups[2]["weight_decay"] == 0.01


def test_a_weight_no_answer_moves_decays_by_the_rate_times_the_decay():
    torch.manual_seed(5)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer = optimizer_of(model, TrainerConfig(learning_rate=1e-3, weight_decay=0.01))
    for value in model.parameters():
        value.grad = torch.zeros_like(value)
    optimizer.step()
    for name, value in model.named_parameters():
        kept = 1.0 - 1e-3 * 0.01 if value.ndim >= 2 else 1.0
        assert torch.allclose(value, before[name] * kept, rtol=0, atol=1e-12), name


def test_a_run_of_adamw_goes_on_with_its_decay_and_not_as_adam(tmp_path):
    torch.manual_seed(5)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    config = TrainerConfig(learning_rate=1e-3, weight_decay=0.01)
    trained = optimizer_of(model, config)
    for value in model.parameters():
        value.grad = torch.ones_like(value)
    trained.step()
    path = tmp_path / "model-00001.pt"
    checkpoints.save(path, model, trained, 1, {})
    goes_on = optimizer_of(model, config)
    checkpoints.load(path, model, goes_on)
    assert [group["weight_decay"] for group in goes_on.param_groups] == [0.01, 0.0]
    assert goes_on.state_dict()["state"].keys() == trained.state_dict()["state"].keys()
    with pytest.raises(ValueError):
        checkpoints.load(path, model, optimizer_of(model, TrainerConfig(learning_rate=1e-3)))


def test_a_norm_of_no_bound_clips_nothing_and_reads_the_norm():
    torch.manual_seed(5)
    layer = torch.nn.Linear(4, 3)
    layer(torch.randn(2, 4)).pow(2).sum().mul(100.0).backward()
    grads = [value.grad.clone() for value in layer.parameters()]
    norm = torch.linalg.vector_norm(torch.cat([grad.reshape(-1) for grad in grads]))
    assert float(clip_grad_norm_(layer, math.inf)) == pytest.approx(float(norm))
    assert all(torch.equal(value.grad, grad) for value, grad in zip(layer.parameters(), grads))
    assert float(clip_grad_norm_(layer, 0.25)) == pytest.approx(float(norm))
    clipped = torch.cat([value.grad.reshape(-1) for value in layer.parameters()])
    assert float(torch.linalg.vector_norm(clipped)) == pytest.approx(0.25, rel=1e-5)


@pytest.mark.parametrize(("given", "clipped"), [(1.0, 1.0), (0.25, 0.25), (0.0, math.inf)])
def test_each_step_is_clipped_to_the_run_s_norm(monkeypatch, given, clipped):
    torch.manual_seed(0)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    asked = []

    def clip(network, max_norm):
        asked.append(max_norm)
        return clip_grad_norm_(network, max_norm)

    monkeypatch.setattr(optimization, "clip_grad_norm_", clip)
    optimizer = PpoOptimizer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-3),
        TrainerConfig(ppo_epochs=1, minibatch=64, max_grad_norm=given),
        OutcomeRewardModel(),
        "cpu",
    )
    optimizer.kept = SHOWN
    game = {
        "terminal": True,
        "learner_player": 0,
        "winner": 0,
        "steps": [step(chosen=index % 2) for index in range(4)],
    }
    assert math.isfinite(optimizer.update([game])["gradient_norm"])
    assert asked and set(asked) == {clipped}


def test_the_value_s_part_settles_what_moves_the_layers_both_read_and_not_its_own_steps():
    def stepped(part):
        torch.manual_seed(0)
        model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        optimizer = PpoOptimizer(
            model,
            # A bound far under the gradient's squares, so that a step's size is Adam's alone.
            torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-20),
            TrainerConfig(ppo_epochs=1, minibatch=64, max_grad_norm=0.0, value_coefficient=part),
            OutcomeRewardModel(),
            "cpu",
        )
        optimizer.kept = SHOWN
        steps = [step(chosen=index % 2, value=0.1 * index) for index in range(4)]
        told = optimizer.update(
            [{"terminal": True, "learner_player": 0, "winner": 0, "steps": steps}]
        )
        moved = {name: value.detach() - before[name] for name, value in model.named_parameters()}
        return told, moved

    (_, whole), (_, less), (_, none) = (stepped(part) for part in (0.5, 0.05, 0.0))
    assert not torch.allclose(whole["state.0.weight"], less["state.0.weight"])
    assert not torch.allclose(less["state.0.weight"], none["state.0.weight"])
    # The value's own layers step as far with a tenth of it, and none of it leaves them be.
    torch.testing.assert_close(whole["value.0.weight"], less["value.0.weight"])
    assert not none["value.0.weight"].any()
    # What only the policy reads steps the same with any.
    torch.testing.assert_close(whole["score.0.weight"], none["score.0.weight"])


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("weight_decay", -0.01),
        ("weight_decay", math.nan),
        ("max_grad_norm", -1.0),
        ("value_coefficient", -0.5),
        ("value_coefficient", math.inf),
    ],
)
def test_a_decay_a_norm_or_a_value_s_part_under_0_is_refused(setting, value):
    with pytest.raises(ValueError, match=setting):
        TrainerConfig(**{setting: value})


def test_training_is_told_the_optimizer_s_settings():
    from tests.test_cli import parser
    from ygo_training.__main__ import trainer_config

    args = parser().parse_args(
        [
            "train",
            "--weight-decay",
            "0.01",
            "--max-grad-norm",
            "0",
            "--value-coefficient",
            "0.05",
            "--member-values",
            "levels",
            "--effect-index",
            "kinds",
        ]
    )
    config = trainer_config(args)
    assert (config.weight_decay, config.max_grad_norm) == (0.01, 0.0)
    assert config.value_coefficient == 0.05
    assert (config.member_values, config.effect_index) == ("levels", "kinds")
    plain = trainer_config(parser().parse_args(["train"]))
    assert (plain.weight_decay, plain.max_grad_norm, plain.value_coefficient) == (0.0, 1.0, 0.5)
    assert (plain.member_values, plain.effect_index) == ("whole", "number")

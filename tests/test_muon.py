"""Muon for the matrices of the network's layers, Adam for the rest of it (ygo_training/muon.py)."""

from __future__ import annotations

import copy

import pytest
import torch

from ygo_training import checkpoints
from ygo_training.config import TrainerConfig
from ygo_training.model import PolicyValueNet
from ygo_training.muon import SIZE, Muon, matrices, turned
from ygo_training.ppo_trainer import optimizer_of

RATE = 1e-3


def small() -> PolicyValueNet:
    torch.manual_seed(5)
    return PolicyValueNet(embedding_dim=8, hidden_dim=16)


def graded(model: torch.nn.Module, seed: int) -> None:
    """Gives every weight of ``model`` a gradient drawn from ``seed``."""
    drawn = torch.Generator().manual_seed(seed)
    for value in model.parameters():
        value.grad = torch.randn(value.shape, generator=drawn)


def test_a_turned_matrix_keeps_its_directions_and_loses_their_sizes() -> None:
    drawn = torch.Generator().manual_seed(1)
    # Twelve directions, the last a fiftieth of the first.
    stack = torch.randn(3, 12, 12, generator=drawn)
    left, _, right = torch.linalg.svd(stack)
    stack = left @ torch.diag(torch.logspace(0.0, -1.7, 12)) @ right
    for given, polar in ((stack, left @ right), (torch.cat((stack, stack), 2), None)):
        made = turned(given)
        sizes = torch.linalg.svdvals(made)
        assert sizes.min() > 0.6 and sizes.max() < 1.3
        if polar is not None:
            alike = torch.nn.functional.cosine_similarity(polar.flatten(1), made.flatten(1))
            assert alike.min() > 0.97
    # A tall one is turned as the wide one it is on its side.
    tall = torch.randn(2, 9, 4, generator=drawn)
    assert torch.equal(turned(tall), turned(tall.mT).mT)
    # None is asked for: none is made.
    assert not turned(torch.zeros(1, 4, 6)).any()


def test_the_layers_matrices_are_muon_s_and_the_rest_adam_s_to_the_bit() -> None:
    model = small()
    names = {id(value): name for name, value in model.named_parameters()}
    chosen = {names[id(value)]: gates for value, gates in matrices(model).items()}
    assert chosen["history.weight_ih_l0"] == chosen["history.weight_hh_l0"] == 4
    assert chosen["state.0.weight"] == chosen["score.0.weight"] == 1
    # Not a table, a bias, or a layer that gives one number.
    assert not {"score.2.weight", "value.2.weight", "state.0.bias"} & set(chosen)
    assert not any("embedding" in name or "identity" in name for name in chosen)

    other = copy.deepcopy(model)
    muon = optimizer_of(model, TrainerConfig(learning_rate=RATE, optimizer="muon"))
    adam = optimizer_of(other, TrainerConfig(learning_rate=RATE))
    assert type(muon) is Muon and type(adam) is torch.optim.Adam
    for made in range(3):
        for network, optimizer in ((model, muon), (other, adam)):
            graded(network, made)
            optimizer.step()
    theirs = dict(other.named_parameters())
    for name, value in model.named_parameters():
        assert torch.equal(value, theirs[name]) == (name not in chosen), name


@pytest.mark.parametrize("size", [SIZE, 0.8])
def test_a_matrix_s_step_has_the_size_it_is_told_whatever_its_gradient_s(size: float) -> None:
    model = small()
    config = TrainerConfig(learning_rate=RATE, optimizer="muon", muon_size=size)
    optimizer = optimizer_of(model, config)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    graded(model, 0)
    model.state[0].weight.grad *= 1e-3
    # One gate of the LSTM alone is asked for anything.
    model.history.weight_hh_l0.grad[16:] = 0.0
    optimizer.step()
    for name in ("state.0.weight", "action.0.weight", "score.0.weight"):
        step = dict(model.named_parameters())[name].detach() - before[name]
        # Near it, as the singular values of a turned matrix lie near 1.
        assert 0.65 < float(step.pow(2).mean().sqrt()) / (size * RATE) < 1.25, name
    step = model.history.weight_hh_l0.detach() - before["history.weight_hh_l0"]
    assert 0.65 < float(step[:16].pow(2).mean().sqrt()) / (size * RATE) < 1.25
    assert not step[16:].any()


def test_a_run_of_adam_goes_on_with_muon_and_one_of_muon_with_adam(tmp_path) -> None:
    kinds = {name: TrainerConfig(learning_rate=RATE, optimizer=name) for name in ("adam", "muon")}
    for first, then in (("adam", "muon"), ("muon", "adam"), ("muon", "muon")):
        model = small()
        trained = optimizer_of(model, kinds[first])
        for made in range(2):
            graded(model, made)
            trained.step()
        path = tmp_path / f"{first}-{then}.pt"
        checkpoints.save(path, model, trained, 1, {})
        again = small()
        goes_on = optimizer_of(again, kinds[then])
        checkpoints.load(path, again, goes_on)
        ours, theirs = trained.state_dict()["state"], goes_on.state_dict()["state"]
        assert ours.keys() == theirs.keys()
        for key, state in ours.items():
            assert all(torch.equal(value, theirs[key][name]) for name, value in state.items())
        if first == then:
            for network, optimizer in ((model, trained), (again, goes_on)):
                graded(network, 7)
                optimizer.step()
            assert all(map(torch.equal, model.parameters(), again.parameters()))


def test_training_is_told_its_optimizer_which_is_adam_unless_it_is_said() -> None:
    from tests.test_cli import parser
    from ygo_training.__main__ import trainer_config

    assert trainer_config(parser().parse_args(["train"])).optimizer == "adam"
    given = parser().parse_args(["train", "--optimizer", "muon"])
    assert trainer_config(given).optimizer == "muon"
    # A step of the size of Adam's, unless it is said.
    assert trainer_config(given).muon_size == SIZE
    given = parser().parse_args(["train", "--optimizer", "muon", "--muon-size", "0.8"])
    assert trainer_config(given).muon_size == 0.8
    with pytest.raises(ValueError, match="optimizer"):
        TrainerConfig(optimizer="sgd")
    with pytest.raises(ValueError, match="weight_decay"):
        TrainerConfig(optimizer="muon", weight_decay=0.01)
    for optimizer, size in (("adam", 0.8), ("muon", 0.0), ("muon", float("nan"))):
        with pytest.raises(ValueError, match="muon_size"):
            TrainerConfig(optimizer=optimizer, muon_size=size)

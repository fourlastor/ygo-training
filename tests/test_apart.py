"""Decisions given to a network apart by how many answers they offer
(`ygo_training.apart`), and kept apart in training's minibatches
(`PpoOptimizer._minibatches`, `PpoOptimizer._chunks`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.views import (
    ACTIVATE,
    MONSTER,
    OTHER_MONSTER,
    PASS,
    SPELL,
    choice,
    library,
    named,
    view,
)
from ygo_training import apart
from ygo_training.config import TrainerConfig
from ygo_training.model import PolicyValueNet
from ygo_training.optimization import PpoOptimizer, PreparedSample
from ygo_training.rewards import OutcomeRewardModel

ORDINARY = view()
# A card to name, as many answers as the pool's monsters were some thousands.
NAMING = view(
    choices=[
        choice(ACTIVATE, named(code=(MONSTER, OTHER_MONSTER, SPELL)[index % 3]))
        for index in range(apart.WIDE + 44)
    ]
)
# An ordinary decision with members: a selection that has two cards picked.
PICKED = view(
    choices=[
        choice(
            ACTIVATE,
            named(code=MONSTER),
            members=[named(code=MONSTER), named(code=OTHER_MONSTER)],
        ),
        choice(PASS),
    ]
)


def arrays(*views: dict) -> dict[str, np.ndarray]:
    return library().batch(list(views))


def test_a_batch_of_ordinary_decisions_or_of_wide_ones_alone_is_given_whole():
    assert apart.parts(arrays(ORDINARY, PICKED)) is None
    assert apart.parts(arrays(NAMING, NAMING)) is None


def test_a_batch_with_a_wide_decision_is_given_in_two_parts_each_trimmed():
    whole = arrays(ORDINARY, NAMING, PICKED)
    assert whole["action_mask"].shape[1] == apart.WIDE + 44
    split = apart.parts(whole)
    assert split is not None
    (ordinary, theirs), (broad, mine) = split
    assert ordinary.tolist() == [0, 2] and broad.tolist() == [1]
    # The ordinary decisions to the two answers they offer and the members of
    # the selection; the wide one to its own answers and no member.
    assert theirs["action_mask"].shape == (2, 2)
    assert theirs["action_member_mask"].shape == (2, 2, 2)
    assert mine["action_mask"].shape == (1, apart.WIDE + 44)
    assert mine["action_member_mask"].shape[2] == 0
    assert (theirs["state_card"] == whole["state_card"][[0, 2]]).all()


@pytest.mark.parametrize("board", ["mean-pool", "individual-tokens"])
def test_a_wide_batch_given_apart_is_answered_as_the_whole_batch_is(board):
    torch.manual_seed(7)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16, board_representation=board).eval()
    whole = arrays(ORDINARY, NAMING, PICKED)
    with torch.no_grad():
        expected = model({name: torch.from_numpy(array) for name, array in whole.items()})
        found = apart.answered(model, whole, "cpu")
    offered = torch.from_numpy(whole["action_mask"])
    assert torch.allclose(found[0][offered], expected[0][offered], atol=1e-5)
    assert torch.isneginf(found[0][~offered]).all()
    assert torch.allclose(found[1], expected[1], atol=1e-5)


def optimizer(widths: dict[int, int] | None) -> PpoOptimizer:
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    made = PpoOptimizer(
        model,
        torch.optim.Adam(model.parameters()),
        TrainerConfig(minibatch=4),
        OutcomeRewardModel(),
        "cpu",
    )
    if widths is not None:
        made.widths = lambda rows: np.array([widths.get(row, 2) for row in rows])
    return made


def test_minibatches_are_as_ever_without_a_wide_decision():
    steps = [{"row": row} for row in range(10)]
    expected = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert optimizer(None)._minibatches(steps) == expected
    assert optimizer({})._minibatches(steps) == expected


def test_a_wide_decision_is_a_minibatch_of_its_own_after_the_others():
    steps = [{"row": row} for row in range(10)]
    found = optimizer({3: 3_800, 8: 2_466})._minibatches(steps)
    assert found == [[0, 1, 2, 4], [5, 6, 7, 9], [3], [8]]


def test_a_transaction_with_a_wide_decision_is_a_minibatch_of_its_own():
    # Six transactions of two decisions: the second decision of the third
    # names a card.
    samples = [
        PreparedSample({"row": index, "_transaction_key": index // 2}, 0.0, 0.0, 0.0, False)
        for index in range(12)
    ]
    plain = optimizer(None)._chunks(samples, list(range(12)), 4)
    found = optimizer({5: 3_800})._chunks(samples, list(range(12)), 4)
    assert sorted(found[-1]) == [4, 5]
    assert all(4 not in chunk and 5 not in chunk for chunk in found[:-1])
    # The others are cut from the same shuffle, the third left out.
    rest = [[index for index in chunk if index not in (4, 5)] for chunk in plain]
    assert [index for chunk in found[:-1] for index in chunk] == [
        index for chunk in rest for index in chunk
    ]


# A batch padded far past what its decisions hold (`apart.SLOTS`): a decision of
# many answers of many cards pads every decision beside it to them.


def test_a_batch_within_its_slots_is_planned_whole():
    answers = np.array([2, 3, 2, 30])
    members = np.array([0, 0, 1, 8])
    # Four decisions padded to 30 answers of 8 cards: 4 x 30 x 9 = 1,080 slots.
    assert apart.slots(4, 30, 8) == 1_080
    assert apart.plan(answers, members) is None


def test_a_batch_padded_past_its_decisions_is_planned_in_one_part_trimmed():
    answers = np.array([2, 3, 2, 30])
    members = np.array([0, 0, 1, 8])
    # Padded as its own widest, or not padded at all: given whole.
    assert apart.plan(answers, members, (30, 8)) is None
    # Answers that hold no card are padded to one member at least.
    assert apart.plan(answers, np.zeros(4, dtype=int), (30, 1)) is None
    # Padded to a round's widest that none of its decisions reach.
    for padded in ((3_775, 8), (30, 9)):
        found = apart.plan(answers, members, padded)
        assert found is not None
        assert [part.tolist() for part in found] == [[0, 1, 2, 3]]


def test_a_heavy_decision_is_planned_apart_from_the_light_ones(monkeypatch):
    monkeypatch.setattr(apart, "SLOTS", 64)
    answers = np.array([2, 3, 2, 30, 2])
    members = np.array([0, 0, 1, 8, 0])
    found = apart.plan(answers, members)
    assert found is not None
    assert [part.tolist() for part in found] == [[0, 1, 2, 4], [3]]


def test_decisions_alike_and_past_their_slots_are_planned_in_rows_that_fit(monkeypatch):
    monkeypatch.setattr(apart, "SLOTS", 100)
    answers = np.full(7, 10)
    members = np.full(7, 1)
    # 20 slots a decision: five fit in 100.
    found = apart.plan(answers, members)
    assert found is not None
    assert [part.tolist() for part in found] == [[0, 1, 2, 3, 4], [5, 6]]


def test_a_part_planned_is_planned_whole_again(monkeypatch):
    # The networks stacked give each part to themselves again (`stacked`).
    monkeypatch.setattr(apart, "SLOTS", 4_000)
    generator = np.random.default_rng(7)
    answers = generator.integers(1, 40, size=60)
    answers[[5, 17]] = apart.WIDE + 9
    members = generator.integers(0, 6, size=60)
    found = apart.plan(answers, members)
    assert found is not None
    assert sorted(np.concatenate(found).tolist()) == list(range(60))
    for part in found:
        assert apart.plan(answers[part], members[part]) is None
        # The wide decisions apart from the others, as ever, and every part
        # within its slots but a decision past them on its own.
        assert len(set(apart.wide(answers[part]).tolist())) == 1
        held = apart.slots(len(part), answers[part].max(), members[part].max())
        assert held <= apart.SLOTS or len(part) == 1
    assert any(len(part) > 1 for part in found)


def test_a_seats_decisions_taken_from_a_round_are_given_trimmed_to_their_own():
    # The other seat's decisions of a round in which a card is named: padded to
    # its answers, which none of them offers.
    round_ = arrays(ORDINARY, NAMING, PICKED, ORDINARY)
    theirs = {name: array[[0, 2, 3]] for name, array in round_.items()}
    assert theirs["action_mask"].shape == (3, apart.WIDE + 44)
    split = apart.parts(theirs)
    assert split is not None
    ((rows, part),) = split
    assert rows.tolist() == [0, 1, 2]
    assert part["action_mask"].shape == (3, 2)
    assert part["action_member_mask"].shape == (3, 2, 2)
    # Trimmed, it is given whole: a part is not given apart again.
    assert apart.parts(part) is None


@pytest.mark.parametrize("board", ["mean-pool", "individual-tokens"])
def test_a_seats_decisions_given_trimmed_are_answered_as_given_whole(board):
    torch.manual_seed(5)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16, board_representation=board)
    round_ = arrays(ORDINARY, NAMING, PICKED, HEAVY, ORDINARY)
    theirs = {name: array[[0, 2, 3, 4]] for name, array in round_.items()}
    given = {name: torch.from_numpy(array) for name, array in theirs.items()}
    offered = given["action_mask"]
    with torch.no_grad():
        expected = model(given)
        found = apart.answered(model.eval(), theirs, "cpu")
    assert torch.allclose(found[0][offered], expected[0][offered], atol=1e-5)
    assert torch.isneginf(found[0][~offered]).all()
    assert torch.allclose(found[1], expected[1], atol=1e-5)

    def run(called: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.train().zero_grad()
        logits, values, leads = (
            apart.called(model.evaluate, given, apart.EVALUATED)
            if called
            else model.evaluate(given)
        )
        loss = logits.masked_fill(~offered, 0.0).pow(2).sum() + values.sum()
        loss = loss + leads.masked_fill(~offered, 0.0).sum()
        loss.backward()
        return logits, {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }

    whole, whole_grads = run(False)
    apart_, apart_grads = run(True)
    assert torch.allclose(apart_[offered], whole[offered], atol=1e-5)
    assert whole_grads.keys() == apart_grads.keys()
    for name, grad in whole_grads.items():
        assert torch.allclose(apart_grads[name], grad, atol=1e-4), name


# A selection of many answers, each of several cards.
HEAVY = view(
    choices=[
        choice(
            ACTIVATE,
            named(code=MONSTER),
            members=[
                named(code=(MONSTER, OTHER_MONSTER, SPELL)[(index + k) % 3]) for k in range(4)
            ],
        )
        for index in range(12)
    ]
)


def test_a_batch_past_its_slots_is_given_in_parts_each_trimmed(monkeypatch):
    whole = arrays(ORDINARY, HEAVY, PICKED, ORDINARY)
    assert apart.parts(whole) is None
    monkeypatch.setattr(apart, "SLOTS", 64)
    split = apart.parts(whole)
    assert split is not None
    (light, theirs), (heavy, mine) = split
    assert light.tolist() == [0, 2, 3] and heavy.tolist() == [1]
    assert theirs["action_member_mask"].shape == (3, 2, 2)
    assert mine["action_member_mask"].shape == (1, 12, 4)


@pytest.mark.parametrize("board", ["mean-pool", "individual-tokens"])
def test_a_batch_given_in_parts_is_answered_as_the_whole_batch_is(board, monkeypatch):
    torch.manual_seed(7)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16, board_representation=board).eval()
    whole = arrays(ORDINARY, HEAVY, NAMING, PICKED, HEAVY, ORDINARY)
    with torch.no_grad():
        expected = model({name: torch.from_numpy(array) for name, array in whole.items()})
    monkeypatch.setattr(apart, "SLOTS", 64)
    assert len(apart.parts(whole)) >= 3
    with torch.no_grad():
        found = apart.answered(model, whole, "cpu")
    offered = torch.from_numpy(whole["action_mask"])
    assert torch.allclose(found[0][offered], expected[0][offered], atol=1e-5)
    assert torch.isneginf(found[0][~offered]).all()
    assert torch.allclose(found[1], expected[1], atol=1e-5)


@pytest.mark.parametrize("board", ["mean-pool", "individual-tokens"])
def test_training_called_in_parts_gives_the_whole_batchs_answers_and_gradients(board, monkeypatch):
    torch.manual_seed(11)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16, board_representation=board)
    whole = arrays(ORDINARY, HEAVY, PICKED, HEAVY, NAMING, ORDINARY)
    given = {name: torch.from_numpy(array) for name, array in whole.items()}
    offered = given["action_mask"]

    def run(slots: int) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        monkeypatch.setattr(apart, "SLOTS", slots)
        model.zero_grad()
        logits, values, leads = apart.called(model.evaluate, given, apart.EVALUATED)
        scores, worth = apart.called(model, given, apart.SCORES)
        loss = (
            logits.masked_fill(~offered, 0.0).pow(2).sum()
            + values.sum()
            + leads.sum()
            + scores.masked_fill(~offered, 0.0).sum()
            + worth.sum()
        )
        loss.backward()
        grads = {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        return [logits, values, leads, scores, worth], grads

    expected, expected_grads = run(1 << 30)
    found, found_grads = run(64)
    assert torch.allclose(found[0][offered], expected[0][offered], atol=1e-5)
    assert torch.isneginf(found[0][~offered]).all() and torch.isneginf(found[3][~offered]).all()
    for place in (1, 3, 4):
        assert torch.allclose(found[place], expected[place], atol=1e-5)
    assert torch.allclose(found[2][offered], expected[2][offered], atol=1e-5)
    assert (found[2][~offered] == 0).all()
    assert expected_grads.keys() == found_grads.keys()
    for name, grad in expected_grads.items():
        assert torch.allclose(found_grads[name], grad, atol=1e-4), name

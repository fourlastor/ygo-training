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

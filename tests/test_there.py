"""A learning step asked of what its minibatch holds alone, none of the places it is padded
with (ygo_training/there.py): the answers, the values and the gradients of the call that
works every place out, but for their last digits. In double precision they are the same to
the tenth."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.test_answer_reading import summed
from tests.test_apart import NAMING, ORDINARY, PICKED
from tests.test_full_view import CARDS, CHOICES, telling, vectors
from tests.views import batched, note, view
from ygo_training import apart, there
from ygo_training.checkpoints import counted_here
from ygo_training.config import TrainerConfig
from ygo_training.environment import LIBRARY
from ygo_training.model import READING_ANSWERS, PolicyValueNet
from ygo_training.muon import SIZES, Muon, matrices, turned
from ygo_training.ppo_trainer import PpoTrainer

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / LIBRARY).exists(), reason="the environment is not built: cargo build --release"
)

GEN_3 = {"member_values": "levels", "effect_index": "kinds"}
FULL = {**GEN_3, "seat_view": "full"}
BARE = view(cards=[])
SHOWN = [ORDINARY, PICKED, NAMING, summed([4, 3]), BARE, view(cards=CARDS, choices=CHOICES)]


def told_decisions() -> list[dict[str, Any]]:
    holding = telling(
        {1: {"holds": 0}, 2: {"holds": 0}},
        notes=[note(9, description=1_160)] * 5,
    )
    return [*vectors.told_by_hand(), holding, telling()]


def drawn(**settings: Any) -> PolicyValueNet:
    """A network with every weight drawn, those that begin at 0 too."""
    torch.manual_seed(3)
    model = PolicyValueNet(**{"embedding_dim": 16, "hidden_dim": 32, **settings})
    with torch.no_grad():
        for weight in model.parameters():
            if not weight.any():
                weight.normal_(std=0.1)
    return model


def doubled(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.double() if v.is_floating_point() else v for k, v in batch.items()}


def with_places(model: PolicyValueNet, batch: dict[str, torch.Tensor]) -> there.Batch:
    arrays = {name: value.numpy() for name, value in batch.items()}
    found = model.places(arrays)
    assert found is not None
    return there.sent(arrays, found, "cpu")


def learnt(model: PolicyValueNet, batch: dict[str, torch.Tensor], **how: Any) -> list[Any]:
    """What a call gives, and the gradient of a loss of all of it."""
    model.zero_grad()
    logits, values = model(batch, **how)
    offered = batch["action_mask"]
    chances = torch.log_softmax(logits, dim=1).masked_fill(~offered, 0.0)
    weights = torch.linspace(-1.0, 1.0, chances.shape[1])
    ((chances * weights).sum() + (values * torch.arange(len(values))).sum()).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return [logits.detach(), values.detach(), grads]


def alike(found: list[Any], expected: list[Any]) -> None:
    offered = torch.isfinite(expected[0])
    assert torch.equal(torch.isfinite(found[0]), offered)
    assert torch.allclose(found[0][offered], expected[0][offered], atol=1e-10, rtol=0)
    assert torch.allclose(found[1], expected[1], atol=1e-10, rtol=0)
    assert found[2].keys() == expected[2].keys()
    for name, grad in expected[2].items():
        assert torch.allclose(found[2][name], grad, atol=1e-10, rtol=1e-10), name


@pytest.mark.parametrize(
    "shape",
    [
        {},
        GEN_3,
        {**GEN_3, "answer_layers": 2},
        {**GEN_3, "answer_layers": 2, "layer_norm": True},
        {**GEN_3, "leave_out": ("history",)},
        FULL,
        {**FULL, "answer_layers": 2},
        {**FULL, "answer_layers": 1, "layer_norm": True},
    ],
)
def test_it_gives_the_padded_call_s_answers_and_gradients(shape):
    model = drawn(**shape).double()
    full = shape.get("seat_view") == "full"
    batch = doubled(batched(*(told_decisions() if full else SHOWN)))
    alike(learnt(model, with_places(model, batch)), learnt(model, batch))
    held_back = {"detach_value": True}
    alike(learnt(model, with_places(model, batch), **held_back), learnt(model, batch, **held_back))


@pytest.mark.parametrize("shape", [GEN_3, FULL])
def test_a_batch_of_one_decision_and_one_filled_out_are_answered_the_same(shape):
    model = drawn(**shape, answer_layers=2).double()
    items = told_decisions() if shape is FULL else SHOWN
    whole = doubled(batched(*items))
    for index, item in enumerate(items):
        alone = learnt(model, with_places(model, doubled(batched(item))))
        own = {name: value[index : index + 1] for name, value in whole.items()}
        filled = learnt(model, with_places(model, own))
        count = len(item["choices"])
        assert torch.allclose(filled[0][:, :count], alone[0][:, :count], atol=1e-10, rtol=0)
        assert torch.isneginf(filled[0][:, count:]).all()
        assert torch.allclose(filled[1], alone[1], atol=1e-10, rtol=0)


def test_places_say_where_what_a_batch_holds_lies():
    batch = {name: value.numpy() for name, value in batched(*SHOWN).items()}
    found = there.places(batch, told=False, reading=READING_ANSWERS)
    offered = batch["action_mask"]
    assert len(found["answer"]) == offered.sum() and offered.reshape(-1)[found["answer"]].all()
    assert found.state_cards == batch["state_lengths"].sum()
    assert found.members == 2 and found["member_count"].sum() == batch["action_member_mask"].sum()
    for index, back in (("answer", "answer_back"), ("member_index", "member_back")):
        rows = np.arange(len(found[index]))
        assert np.array_equal(found[back][found[index]], rows)
        assert (found[back] == len(rows)).sum() == len(found[back]) - len(rows)
    # Each answer asks once, and reads its decision's cards and answers, or in
    # a decision of thousands the cards alone.
    asks, telling = found["asks"], found["telling"]
    assert sorted(asks[asks < offered.sum()]) == list(range(int(offered.sum())))
    assert np.array_equal(asks[found["asks_back"]], np.arange(int(offered.sum())))
    answers, cards = offered.sum(1), batch["state_lengths"]
    few = (answers <= READING_ANSWERS) | (cards == 0)
    reads = cards + np.where(few, np.minimum(answers, READING_ANSWERS), 0)
    assert sorted(telling.sum(1)) == sorted(reads)
    assert sum(group.end - group.start for group in found.groups) == len(offered)


def test_decisions_are_grouped_where_that_saves_places():
    alike = np.full(512, 4)
    assert [(g.start, g.end) for g in there._groups(alike, alike)] == [(0, 512)]
    # A few that offer many are a group of their own, and the rest go without their places.
    answers = np.sort(np.concatenate((np.full(400, 3), np.full(100, 8), np.full(12, 40))))
    groups = there._groups(answers, answers + 30)
    assert [(g.start, g.end, g.answers, g.told) for g in groups] == [
        (0, 400, 3, 33),
        (400, 500, 8, 38),
        (500, 512, 40, 70),
    ]
    assert [g.place for g in groups] == [0, 1200, 2000]
    assert len(there._groups(np.array([5]), np.array([9]))) == 1


def test_only_the_learner_s_own_call_is_given_the_places():
    model = drawn(**GEN_3)
    batch = with_places(model, batched(ORDINARY, PICKED))
    seen = []

    def call(given: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append(getattr(given, "there", None))
        return model(given)

    apart.called(call, batch, apart.SCORES, there=True)
    apart.called(call, batch, apart.SCORES)
    assert seen[0] is batch.there and seen[1] is None
    # Part of a batch is another batch: its places are not the whole's.
    assert getattr({name: value[:1] for name, value in batch.items()}, "there", None) is None
    # A network whose board is more than its mean is given every place.
    assert drawn(board_representation="individual-tokens").places({}) is None


@pytest.mark.integration
@pytest.mark.parametrize("more", [{}, {"seat_view": "full", "answer_layers": 2}])
def test_a_run_learns_as_one_given_every_place(tmp_path, more):
    torch.set_num_threads(2)
    settings: dict[str, Any] = {
        "workers": 2,
        "duels": 4,
        "device": "cpu",
        "seed": 29,
        "self_play_duels": 4 if more else 2,
        "opponent_decks": None if more else ["monarch", "gishki"],
        "pool_threads": 2,
        "pool_slots": 2,
        "minibatch": 64,
        "ppo_epochs": 1,
        **more,
    }
    with (
        PpoTrainer(ROOT, TrainerConfig(**settings)) as ours,
        PpoTrainer(ROOT, TrainerConfig(**settings, padded_minibatches=True)) as padded,
    ):
        assert ours._gives_places and not padded._gives_places
        began = {name: value.clone() for name, value in ours.model.state_dict().items()}
        first = ours.train_update(tmp_path / "ours.pt", 1)
        second = padded.train_update(tmp_path / "padded.pt", 1)
        assert first["rollout_decision_fingerprint"] == second["rollout_decision_fingerprint"]
        theirs = padded.model.state_dict()
        far = went = 0.0
        for name, value in ours.model.state_dict().items():
            if value.is_floating_point():
                far += float((value - theirs[name]).pow(2).sum())
                went += float((theirs[name] - began[name]).pow(2).sum())
        assert went > 0.0 and far < 1e-3 * went


def test_a_checkpoint_s_counts_of_steps_are_kept_on_the_processor():
    model = drawn()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for weight in model.parameters():
        weight.grad = torch.ones_like(weight)
    optimizer.step()
    counted_here(optimizer)
    counts = [state["step"] for state in optimizer.state.values()]
    assert counts and all(count.device.type == "cpu" and count == 1 for count in counts)


def test_matrices_filled_out_to_a_like_size_are_turned_as_each_by_itself():
    model = drawn(embedding_dim=8, hidden_dim=16)
    before = {weight: weight.detach().clone() for weight in matrices(model)}
    optimizer = Muon(model.parameters(), matrices(model), lr=1e-2)
    drawing = torch.Generator().manual_seed(4)
    for weight in model.parameters():
        weight.grad = torch.randn(weight.shape, generator=drawing)
    optimizer.step()
    fits = 0
    for weight, count in matrices(model).items():
        shape = (count, -1, weight.shape[1])
        # The first step's momentum: the gradient's part of it, twice.
        along = weight.grad * (0.05 + 0.95 * 0.05)
        size = 1e-2 * 0.2 * max(weight.view(shape).shape[1:]) ** 0.5
        expected = before[weight].view(shape) - size * turned(along.view(shape))
        assert torch.allclose(weight.view(shape), expected, atol=1e-6, rtol=0)
        fits += any(sorted(expected.shape[1:]) <= list(size) for size in SIZES)
    assert fits

"""A card's small tables, their gradients worked out at once (`model._LookedUp`):
the same bits as each table's own lookup gives."""

from __future__ import annotations

import os
from collections.abc import Iterator

import numpy as np
import pytest
import torch

from ygo_training import schema
from ygo_training.model import SORTED_PAST, PolicyValueNet

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.fixture
def reproducible() -> Iterator[None]:
    """PyTorch's deterministic algorithms, as training asks for them
    (`configure_reproducible_torch`): other gradients of the network are
    otherwise summed in no fixed order."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    was = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    yield
    torch.use_deterministic_algorithms(was[0])
    torch.backends.cudnn.deterministic = was[1]


def cards(generator: np.random.Generator, prefix: str, *shape: int) -> dict[str, np.ndarray]:
    sets = [generator.integers(0, 4096, shape) * (generator.random(shape) < 0.6) for _ in range(4)]
    printed = [generator.integers(0, high, shape) for high in (4, 16, 64, 16)]
    return {
        f"{prefix}card": generator.integers(0, 2**32, shape),
        f"{prefix}location": generator.integers(0, schema.LOCATION_VOCAB, shape),
        f"{prefix}position": generator.integers(0, schema.POSITION_VOCAB, shape),
        f"{prefix}controller": generator.integers(0, 2, shape),
        f"{prefix}categories": np.stack(printed + sets, axis=-1),
        f"{prefix}numeric": generator.random((*shape, schema.NUMERIC_COUNT), dtype=np.float32),
        f"{prefix}status": generator.random((*shape, schema.CARD_STATUS_COUNT), dtype=np.float32),
    }


def batch(seed: int, decisions: int, board: int, answers: int, members: int, history: int):
    """Decisions of random cards, in the shapes and ranges of the library's batches."""
    generator = np.random.default_rng(seed)
    offered = generator.integers(1, answers + 1, decisions)
    shape = (decisions, answers)
    return {
        "state_lengths": generator.integers(1, board + 1, decisions),
        "history_lengths": generator.integers(0, history + 1, decisions),
        "action_mask": np.arange(answers)[None, :] < offered[:, None],
        "phase": generator.integers(0, schema.PHASE_VOCAB, decisions),
        "decision_kind": generator.integers(0, schema.DECISION_KIND_VOCAB, decisions),
        "decision_hint": generator.integers(0, schema.HINT_VOCAB, decisions),
        "scalars": generator.random((decisions, schema.SCALAR_COUNT), dtype=np.float32),
        **cards(generator, "state_", decisions, board),
        **cards(generator, "context_", decisions, schema.CONTEXT_COUNT),
        "context_mask": generator.random((decisions, schema.CONTEXT_COUNT)) < 0.5,
        "action_kind": generator.integers(0, schema.ACTION_KIND_VOCAB, shape),
        **cards(generator, "action_", *shape),
        "action_scalars": generator.random((*shape, schema.ACTION_SCALAR_COUNT), dtype=np.float32),
        **cards(generator, "action_member_", *shape, members),
        "action_member_value": generator.integers(0, 2**32, (*shape, members)),
        "action_member_order": generator.random((*shape, members), dtype=np.float32),
        "action_member_mask": generator.random((*shape, members)) < 0.2,
        "history_card": generator.integers(0, 2**32, (decisions, history)),
        "history_location": generator.integers(0, schema.LOCATION_VOCAB, (decisions, history)),
        "history_kind": generator.integers(0, schema.ACTION_KIND_VOCAB, (decisions, history)),
        "history_scalars": generator.random(
            (decisions, history, schema.HISTORY_SCALAR_COUNT), dtype=np.float32
        ),
    }


def answered(model: PolicyValueNet, given: dict[str, torch.Tensor], seed: int):
    """The model's answers to ``given`` and the gradient of every weight."""
    model.zero_grad(set_to_none=True)
    logits, values = model(given)
    generator = torch.Generator().manual_seed(seed)
    weights = torch.randn(logits.shape, generator=generator).to(logits.device)
    loss = (torch.where(given["action_mask"], logits, 0.0) * weights).sum() + values.sum()
    loss.backward()
    grads = {
        name: weight.grad.clone()
        for name, weight in model.named_parameters()
        if weight.grad is not None
    }
    return logits.detach(), values.detach(), grads


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.usefixtures("reproducible")
def test_the_tables_at_once_give_the_answers_and_gradients_of_each_alone(device: str) -> None:
    torch.manual_seed(3)
    model = PolicyValueNet().to(device)
    # Every place past the rows at which a card sums a gradient by sorting it.
    decisions = 512
    sizes = (decisions, 8, 7, 3, 8)
    assert min(decisions * 7, decisions * schema.CONTEXT_COUNT) > SORTED_PAST
    arrays = batch(0, *sizes)
    given = {name: torch.from_numpy(array).to(device) for name, array in arrays.items()}
    model.rows_at_once = True
    at_once = answered(model, given, 1)
    model.rows_at_once = False
    alone = answered(model, given, 1)
    assert torch.equal(at_once[0], alone[0]) and torch.equal(at_once[1], alone[1])
    assert at_once[2].keys() == alone[2].keys()
    for name in alone[2]:
        assert torch.equal(at_once[2][name], alone[2][name]), name


@pytest.mark.parametrize("device", DEVICES)
def test_small_batches_and_answers_without_a_gradient_look_each_table_up_alone(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ygo_training.model as model_module

    joined: list[int] = []
    apply = model_module._LookedUp.apply
    monkeypatch.setattr(
        model_module._LookedUp, "apply", lambda *given: joined.append(1) or apply(*given)
    )
    model = PolicyValueNet().to(device)
    small = {
        name: torch.from_numpy(array).to(device) for name, array in batch(2, 8, 4, 3, 2, 3).items()
    }
    with torch.no_grad():
        model(small)
    assert not joined
    answered(model, small, 2)
    # On a processor every row is added in the order it was looked up: always at once.
    assert bool(joined) == (device == "cpu")

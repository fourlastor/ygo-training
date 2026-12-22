"""A watched update (`train --profile-updates`, ygo_training/profiling.py) and
its reading (tools/card_profile_report.py)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ygo_training import apart
from ygo_training.profiling import PASS, Watch, padded, places

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import card_profile_report as report


def test_places_are_named_by_commas_and_ranges() -> None:
    assert places(None) == set()
    assert places("4") == {4}
    assert places("2,5-7") == {2, 5, 6, 7}
    with pytest.raises(ValueError):
        places("0")
    with pytest.raises(ValueError):
        places("5-3")


def test_padding_is_told_along_each_dimension() -> None:
    offered = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=bool)
    arrays = {
        "action_mask": offered,
        "state_lengths": np.array([[3], [1]]),
        "state_card": np.zeros((2, 4), dtype=np.int64),
        "history_lengths": np.array([[2], [0]]),
        "history_card": np.zeros((2, 2), dtype=np.int64),
        "action_member_mask": np.zeros((2, 4, 2), dtype=bool),
        "context_mask": np.array([[1, 0, 0], [0, 0, 0]], dtype=bool),
    }
    shares = padded(arrays)
    assert shares["decisions"] == (2, 2)
    assert shares["answers"] == (3, 8)
    assert shares["board_cards"] == (4, 8)
    # Two answers of three cards, one of one, of 2 x 4 x 4 places.
    assert shares["board_pairs"] == (7, 32)
    assert shares["history"] == (2, 4)
    assert shares["members"] == (0, 16)
    assert shares["context"] == (1, 6)
    # Of a network shown all a player can tell, the notes of its decisions.
    assert "notes" not in shares
    noted = {"note_lengths": np.array([3, 1]), "note_kind": np.zeros((2, 3), dtype=np.int64)}
    assert padded(arrays | noted)["notes"] == (4, 6)


class Parts(torch.nn.Module):
    """A model with the parts the watch marks."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(4, 4)

    def _placed_cards(self, tensor: torch.Tensor, prefix: str) -> torch.Tensor:
        return self.layer(tensor)

    def _history(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.layer(tensor).relu()

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._placed_cards(tensor, "state_") + self._history(tensor)


def test_a_watched_update_is_kept_and_the_model_left_as_it_was(tmp_path: Path) -> None:
    model = Parts()
    trainer = SimpleNamespace(device="cpu", model=model, batches_seen=None)
    watch = Watch({2}, tmp_path)
    original = apart.answered
    with watch.update(1, 10, trainer):
        assert trainer.batches_seen is None
    assert not list(tmp_path.iterdir())
    with watch.update(2, 11, trainer):
        assert trainer.batches_seen is not None
        assert apart.answered is not original
        with torch.profiler.record_function(PASS):
            model(torch.ones(2, 4)).sum().backward()
        trainer.batches_seen({"action_mask": np.ones((1, 2), dtype=bool)})
    assert apart.answered is original
    assert trainer.batches_seen is None
    assert "_placed_cards" not in vars(model) and "_history" not in vars(model)
    events, described = report.load(tmp_path, 2)
    assert described["version"] == 11
    assert described["padding"]["pass"]["answers_there"] == 2
    names = set(events["names"][events["range_name"]].tolist())
    assert {PASS, "ygo::cards:state", "ygo::history"} <= names
    labels, listed = report.part_labels(events)
    assert len(labels) == len(events["call_start"])
    assert "the board's cards" in listed or not len(events["call_start"])


def events_of(
    pieces: list[tuple[int, int, int]],
    calls: list[tuple[int, int, int, str, int]],
    ranges: list[tuple[int, int, str, int]] = (),
    operations: list[tuple[int, int, str, int, int, int]] = (),
) -> dict[str, np.ndarray]:
    """Events as the watch keeps them: pieces (start, ns, correlation), calls
    (start, ns, correlation, name, thread), ranges (start, ns, name, thread),
    operations (start, ns, name, thread, sequence, forward thread)."""
    names: dict[str, int] = {"a kernel": 0}

    def named(name: str) -> int:
        return names.setdefault(name, len(names))

    def column(rows: list[tuple], place: int) -> np.ndarray:
        return np.array([row[place] for row in rows], dtype=np.int64)

    calls_named = [(s, n, c, named(name), t) for s, n, c, name, t in calls]
    ranges_named = [(s, n, named(name), t) for s, n, name, t in ranges]
    ops_named = [(s, n, named(name), t, q, f) for s, n, name, t, q, f in operations]
    return {
        "kernel_start": column(pieces, 0),
        "kernel_ns": column(pieces, 1),
        "kernel_correlation": column(pieces, 2),
        "kernel_name": np.zeros(len(pieces), dtype=np.int64),
        "kernel_stream": np.zeros(len(pieces), dtype=np.int64),
        "call_start": column(calls_named, 0),
        "call_ns": column(calls_named, 1),
        "call_correlation": column(calls_named, 2),
        "call_name": column(calls_named, 3),
        "call_thread": column(calls_named, 4),
        "range_start": column(ranges_named, 0),
        "range_ns": column(ranges_named, 1),
        "range_name": column(ranges_named, 2),
        "range_thread": column(ranges_named, 3),
        "op_start": column(ops_named, 0),
        "op_ns": column(ops_named, 1),
        "op_name": column(ops_named, 2),
        "op_thread": column(ops_named, 3),
        "op_sequence": column(ops_named, 4),
        "op_forward_thread": column(ops_named, 5),
        "names": np.array(list(names), dtype=np.str_),
    }


def test_a_gap_is_the_processors_until_the_piece_is_launched_and_the_cards_after() -> None:
    # Two pieces of 10 us; the second launched 30 us after the first ended,
    # and started 20 us after that.
    events = events_of(
        pieces=[(0, 10_000, 1), (60_000, 10_000, 2)],
        calls=[(0, 0, 1, "cudaLaunchKernel", 1), (35_000, 5_000, 2, "cudaLaunchKernel", 1)],
    )
    labels = np.full(2, -1)
    found = report.phase(events, (0, 100_000), labels, [], {})
    assert found.own == pytest.approx(20e-6)
    # Not handed over: 10 to 40 us, and the tail from 70 to 100.
    assert found.processor == pytest.approx(60e-6)
    assert found.card == pytest.approx(20e-6)
    assert found.own + found.card + found.processor == pytest.approx(found.wall)
    assert found.launches == 2


def test_a_piece_launched_early_waits_for_the_card() -> None:
    events = events_of(
        pieces=[(0, 10_000, 1), (80_000, 10_000, 2)],
        calls=[(0, 0, 1, "cudaLaunchKernel", 1), (1_000, 1_000, 2, "cudaLaunchKernel", 1)],
    )
    found = report.phase(events, (0, 90_000), np.full(2, -1), [], {})
    assert found.processor == pytest.approx(0.0)
    assert found.card == pytest.approx(70e-6)
    assert found.queued == pytest.approx(70e-6)


def test_the_gradient_is_told_by_the_part_its_forward_was_in() -> None:
    events = events_of(
        pieces=[(5_000, 1_000, 1), (50_000, 1_000, 2), (70_000, 1_000, 3)],
        calls=[
            (2_000, 1_000, 1, "cudaLaunchKernel", 1),
            (45_000, 1_000, 2, "cudaLaunchKernel", 2),
            (65_000, 1_000, 3, "cudaLaunchKernel", 2),
        ],
        ranges=[(0, 10_000, "ygo::cards:state", 1)],
        operations=[
            (1_000, 3_000, "aten::linear", 1, 7, 0),
            (44_000, 3_000, "autograd::engine::evaluate_function: AddmmBackward0", 2, 7, 1),
            (64_000, 3_000, "autograd::engine::evaluate_function: SumBackward0", 2, 8, 1),
        ],
    )
    labels, listed = report.part_labels(events)
    assert [listed[label] if label >= 0 else None for label in labels] == [
        "the board's cards",
        "the gradient of the board's cards",
        None,
    ]
    found = report.phase(events, (0, 100_000), labels, listed, {})
    assert found.by_part == pytest.approx(
        {"the board's cards": 1e-6, "the gradient of the board's cards": 1e-6, "the rest": 1e-6}
    )

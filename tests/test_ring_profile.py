"""Stretches of a ring's updates watched on one clock (`train --profile-card`, `--profile-clock`;
ygo_training/profiling.py) and their reading (tools/ring_profile_report.py)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ygo_training.profiling import Watch, _events, span, stretches

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ring_profile_report as report

SECOND = 1_000_000_000


def test_stretches_that_touch_are_one() -> None:
    assert stretches(None) == []
    assert stretches("7-8") == [(7, 8)]
    assert stretches("3,11-12,4") == [(3, 4), (11, 12)]


def test_an_update_is_watched_one_way(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Watch({4}, tmp_path, card=[(3, 5)])
    with pytest.raises(ValueError):
        Watch(set(), tmp_path, card=[(3, 5)], clock=[(5, 6)])


def test_a_stretch_is_kept_whole_and_nothing_outside_it(tmp_path: Path) -> None:
    trainer = SimpleNamespace(device="cpu")
    watch = Watch(set(), tmp_path, clock=[(2, 3)])
    before = time.time_ns()
    for place in range(1, 5):
        with watch.update(place, 10 + place, trainer), span("pass", threads=True):
            for _ in range(2):
                for name in report.STEP[1:]:
                    with span(name):
                        time.sleep(0.001)
    kept = report.Watched(tmp_path / "clock-2-3.npz")
    assert [file.name for file in sorted(tmp_path.iterdir())] == ["clock-2-3.json", "clock-2-3.npz"]
    assert len(kept.spans("pass")) == 2 and len(kept.spans("forward")) == 4
    assert all(before < begun < ended < time.time_ns() for begun, ended in kept.spans("pass"))
    steps = report.steps_of(kept)
    assert steps["forward"] >= 1.0 and steps["the minibatch"] == 0.0
    took = sum(ended - begun for begun, ended in kept.spans("pass")) / 4 / 1e6
    assert sum(steps.values()) == pytest.approx(took)
    ran, waited = kept.standing("pass")["main"]
    # Asleep for most of it.
    assert 0.0 <= ran < 0.9 and 0.0 <= waited <= 1.0


def test_events_are_told_from_the_epoch() -> None:
    """What the runs of a ring are laid on one clock by: PyTorch's profiler gives its times in
    nanoseconds since the epoch."""
    before = time.time_ns()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
        torch.ones(8, 8, requires_grad=True).sum().backward()
    after = time.time_ns()
    first = int(_events(profiler.profiler.kineto_results)["first_ns"])
    # The profiler's clock is fitted to the system's: within a hundredth of a second.
    assert before - SECOND // 100 < first < after + SECOND // 100


def kept_run(
    folder: Path,
    run: str,
    kind: str,
    ends: tuple[int, int],
    spans: list[tuple[str, float, float]],
    pieces: list[tuple[float, float, float]] = (),
    window: tuple[float, float] = (0.0, 20.0),
) -> None:
    """A stretch as the watch keeps one: spans (name, begun, ended) and pieces of the card's work
    (launched, begun, ended), in seconds."""
    names = sorted({name for name, *_ in spans})
    base = 5 * SECOND

    def at(values: list[float]) -> np.ndarray:
        return np.array([round(value * SECOND) for value in values], dtype=np.int64)

    events = {}
    if pieces:
        events = {
            "kernel_start": at([begun for _, begun, _ in pieces]),
            "kernel_ns": at([ended - begun for _, begun, ended in pieces]),
            "kernel_correlation": np.arange(len(pieces)),
            "kernel_name": np.zeros(len(pieces), dtype=np.int64),
            "kernel_stream": np.zeros(len(pieces), dtype=np.int64),
            "call_start": at([launched for launched, _, _ in pieces]),
            "call_ns": np.zeros(len(pieces), dtype=np.int64),
            "call_correlation": np.arange(len(pieces)),
            "call_name": np.ones(len(pieces), dtype=np.int64),
            "call_thread": np.full(len(pieces), 7),
            "names": np.array(["a kernel", "cudaLaunchKernel"]),
            "first_ns": np.array(base),
        }
    profile = folder / run / "profile"
    profile.mkdir(parents=True, exist_ok=True)
    file = profile / f"{kind}-{ends[0]}-{ends[1]}"
    np.savez_compressed(
        file.with_suffix(".npz"),
        **events,
        span_name=np.array([names.index(name) for name, *_ in spans]),
        span_thread=np.full(len(spans), 7),
        span_start=at([begun for _, begun, _ in spans]) + base,
        span_end=at([ended for *_, ended in spans]) + base,
        span_names=np.array(names),
    )
    described = {
        "kind": kind,
        "first": ends[0],
        "last": ends[1],
        "began": round(window[0] * SECOND) + base,
        "ended": round(window[1] * SECOND) + base,
        "main_thread": 7,
        "thread_names": {"7": "python", "8": "pt_autograd_0", "9": "duels-0", "10": "duels-1"},
        "standing": [
            [
                name,
                round(begun * SECOND) + base,
                round(ended * SECOND) + base,
                {"7": [SECOND, 0], "8": [SECOND // 2, SECOND], "9": [0, SECOND], "10": [SECOND, 0]},
            ]
            for name, begun, ended in spans
            if name in ("pass", "games")
        ],
    }
    file.with_suffix(".json").write_text(json.dumps(described))


def test_the_card_is_told_by_whom_it_works_for(tmp_path: Path) -> None:
    # A pass of r0 from 0 to 10, one of r1 from 10 to 20, each working half of it; r1's games
    # work from 4 to 7, beside r0's pass.
    kept_run(tmp_path, "r0", "card", (1, 2), [("pass", 0.0, 10.0)], [(0.0, 0.0, 5.0)], (0.0, 20.0))
    kept_run(
        tmp_path,
        "r1",
        "card",
        (1, 2),
        [("games", 1.0, 9.0), ("pass", 10.0, 20.0)],
        [(3.5, 4.0, 7.0), (11.0, 12.0, 17.0)],
        (0.0, 25.0),
    )
    runs = [report.Watched(tmp_path / run / "profile" / "card-1-2.npz") for run in ("r0", "r1")]
    shared = report.card_shared(runs)
    assert shared == pytest.approx(
        {
            "watched": 20.0,
            "a pass": 20.0,
            "the pass alone": 9.0,
            "the games alone": 2.0,
            "both": 1.0,
            "idle": 8.0,
            "idle in a pass": 8.0,
            "misplaced": 0.0,
        }
    )
    # r1's pass: launched a second after it began, waited one for the card, worked five.
    split = runs[1].split(runs[1].spans("pass")[0])
    assert (split.own, split.card, split.processor) == pytest.approx((5.0, 1.0, 4.0))
    assert runs[1].standing("games")["duels"] == pytest.approx((1 / 16, 1 / 16))
    assert runs[1].standing("pass")["gradient"] == pytest.approx((0.05, 0.1))


def test_the_same_pieces_are_compared() -> None:
    beside = {"a": (10, 3.0), "b": (10, 1.0), "c": (5, 9.0)}
    alone = {"a": (2, 2.0), "b": (2, 1.0)}
    assert report.lengthened(beside, alone) == pytest.approx(4 / 3)


def told(**changed: float) -> dict[str, float]:
    # A ring bound by its passes: four of 4 s and 0.1 of handing, a run's own 6 s before them.
    kept = {"runs": 4, "pass": 4.0, "handing": 0.1, "own": 10.1, "calls": 2.0}
    return kept | changed


def test_what_the_passes_bound_nothing_in_the_games_hastens() -> None:
    split = {"card": 0.25, "processor": 0.5}
    gains = dict(report.bounds(told(), split, 0.75))
    assert gains["the games' calls take no time"] == pytest.approx(1.0)
    assert gains["the games take no time, and the pass is as it is"] == pytest.approx(1.0)
    assert gains["the others' games cost the pass nothing"] == pytest.approx(16.4 / 12.4)
    assert gains["the pass never waits for the card"] == pytest.approx(16.4 / 12.4)
    # Two seconds a pass: the ring is bound by a run's own 8.1 s then, not by 8.4.
    assert gains["the pass is always handed over in time"] == pytest.approx(16.4 / 8.4)
    # Three passes of 4.1 s against a run's own 10.1: as fast, not faster.
    assert gains["a run fewer, its pass as it is"] == pytest.approx(1.0)


def test_what_a_runs_games_bound_a_run_more_hastens() -> None:
    gains = dict(report.bounds(told(own=20.0), {"card": 0.0, "processor": 0.0}, 1.0))
    assert gains["a run more, its pass as it is"] == pytest.approx(1.0 * (5 / 20.5) / (4 / 20.0))
    assert gains["the games' calls take no time"] == pytest.approx(20.0 / 18.0)


def test_a_setting_is_read_and_its_pace_is_of_the_rounds_not_watched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for place in range(2):
        run = tmp_path / "two" / f"r{place}"
        run.mkdir(parents=True)
        rows = [
            {
                "wall_seconds": 50.0 if update in (3, 4) else 10.0,
                "ppo_update_seconds": 4.0,
                "ppo_optimizer_steps": 100.0,
                "ring_wait_seconds": 2.0,
                "seconds": 3.0,
            }
            for update in range(1, 9)
        ]
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
        parts = [("forward", 1.0, 2.0), ("backward", 2.5, 3.0), ("optimizer", 3.0, 4.0)]
        kept_run(tmp_path / "two", f"r{place}", "clock", (3, 3), [("pass", 1.0, 5.0), *parts])
    found = report.read(tmp_path / "two", 1)
    assert found is not None and found["plain"] == [2, 5, 6, 7]
    assert found["round"] == 10.0 and found["step"] == 40.0
    report.report("two", found, print)
    assert "720 updates an hour" in capsys.readouterr().out
    assert report.read(tmp_path / "none", 1) is None

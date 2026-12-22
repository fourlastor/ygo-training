"""Where a training's updates spend their time, the card's and the processor's:
chosen updates watched by PyTorch's profiler (`train --profile-updates`) and
kept compact, for `tools/card_profile_report.py` to read.

What is kept of a watched update, in OUTPUT/update-PLACE.npz and .json (PLACE
the update's place among those the process makes, 1 its first):

- every piece of the card's work (a kernel, a copy, a fill) with when it ran,
  its stream and its correlation, which is the call of the processor that
  launched it;
- the processor's calls into CUDA (launches, copies, synchronizations) with
  their thread, times and correlation;
- the ranges marked on the processor: the update's games (`GAMES`) and its pass
  (`PASS`), which the trainer always marks and cost nothing unwatched; while it
  is watched, the parts of the model (`ygo::cards:state`, `ygo::cards:context`,
  `ygo::cards:action`, `ygo::cards:action_member`, `ygo::history`,
  `ygo::board`); and PyTorch's own, such as the optimizer's step;
- PyTorch's operations that have a place in the gradient, with their sequence
  numbers, so that the gradient's work can be told by the part of the model its
  operation belongs to;
- how much of each batch the model is given holds decisions and how much only
  pads them, by what it is padded along, for the games' calls and the pass's
  minibatches apart;
- which processors the process's threads ran on, sampled, and the processor
  time each took.

The profiler slows what it watches on the processor's side: an update watched
is longer than one that is not, and its games and pass are timed again by the
updates beside it. The times the card's work took are the card's own.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.profiler import ProfilerActivity, record_function

from . import apart

# The ranges the trainer marks around an update's two halves.
GAMES = "ygo::games"
PASS = "ygo::pass"

# The calls of the processor into CUDA that are kept, by their names: those
# that hand the card work, and those that wait for it.
LAUNCHES = (
    "cudaLaunchKernel",
    "cudaLaunchKernelExC",
    "cuLaunchKernel",
    "cuLaunchKernelEx",
    "cudaMemcpyAsync",
    "cudaMemsetAsync",
    "cudaGraphLaunch",
)
WAITS = (
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "cudaEventSynchronize",
    "cudaMemcpy",
    "cudaStreamWaitEvent",
)


def places(asked: str | None) -> set[int]:
    """The updates named by `--profile-updates`: places among those the
    process makes, 1 its first, by commas, a range as FIRST-LAST."""
    if not asked:
        return set()
    named: set[int] = set()
    for part in asked.split(","):
        first, _, last = part.strip().partition("-")
        lower = int(first)
        upper = int(last) if last else lower
        if lower < 1 or upper < lower:
            raise ValueError(f"--profile-updates names updates from 1, not {part!r}")
        named.update(range(lower, upper + 1))
    return named


class Watch:
    """The updates of a run its profiler watches, and where it keeps them."""

    def __init__(self, watched: set[int], output: Path) -> None:
        self.watched = watched
        self.output = output

    @contextmanager
    def update(self, place: int, version: int, trainer: Any) -> Iterator[None]:
        """Around the update at PLACE among those the process makes (the run's
        VERSION): watched where it is named, as it is where not."""
        if place not in self.watched:
            yield
            return
        device = str(trainer.device)
        on_card = device.startswith("cuda")
        padding = Padding()
        threads = Threads()
        unmark = _mark(trainer.model)
        unwatch = _watch_calls(lambda arrays: padding.seen("games", arrays))
        trainer.batches_seen = lambda arrays: padding.seen("pass", arrays)
        activities = [ProfilerActivity.CPU]
        if on_card:
            activities.append(ProfilerActivity.CUDA)
            torch.cuda.synchronize()
        profiler = torch.profiler.profile(activities=activities)
        threads.start()
        began = time.time()
        profiler.start()
        try:
            yield
            if on_card:
                torch.cuda.synchronize()
        finally:
            profiler.stop()
            ended = time.time()
            threads.stop()
            trainer.batches_seen = None
            unwatch()
            unmark()
        kept = time.perf_counter()
        events = _events(profiler.profiler.kineto_results)
        self.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.output / f"update-{place}.npz", **events)
        described = {
            "place": place,
            "version": version,
            "began": began,
            "ended": ended,
            "device": device,
            "card": torch.cuda.get_device_name(0) if on_card else None,
            "mps": bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY")),
            "pid": os.getpid(),
            "main_thread": threading.get_native_id(),
            "padding": padding.counts,
            "threads": threads.summary(),
            "cores": _cores(),
            "kept_seconds": time.perf_counter() - kept,
        }
        (self.output / f"update-{place}.json").write_text(
            json.dumps(described, indent=1), encoding="utf8"
        )
        print(
            f"update {version} watched by the profiler: {self.output}/update-{place}.npz "
            f"({len(events['kernel_start'])} pieces of the card's work, "
            f"kept in {described['kept_seconds']:.0f} s)",
            flush=True,
        )


def _mark(model: Any) -> Callable[[], None]:
    """Mark the parts of the model while it is watched, each where it is
    called; what undoes it."""
    marked: dict[str, Any] = {}

    def wrapped(name: str, label: Callable[..., str]) -> None:
        original = getattr(model, name, None)
        if original is None:
            return

        def call(*args: Any, **kwargs: Any) -> Any:
            with record_function(label(*args, **kwargs)):
                return original(*args, **kwargs)

        marked[name] = original
        setattr(model, name, call)

    wrapped("_placed_cards", lambda tensor, prefix, *_, **__: f"ygo::cards:{prefix.rstrip('_')}")
    wrapped("_history", lambda *_, **__: "ygo::history")
    wrapped("_attend_board", lambda *_, **__: "ygo::board")

    def unmark() -> None:
        for name in marked:
            # The instance's own attribute goes, and the class's method is
            # called again.
            delattr(model, name)

    return unmark


def _watch_calls(seen: Callable[[dict[str, np.ndarray]], None]) -> Callable[[], None]:
    """Tell SEEN of every batch the games' calls give a network
    (`apart.answered`); what undoes it."""
    original = apart.answered

    def answered(network: Any, arrays: dict[str, np.ndarray], device: Any) -> tuple[Any, Any]:
        seen(arrays)
        return original(network, arrays, device)

    apart.answered = answered

    def unwatch() -> None:
        apart.answered = original

    return unwatch


class Padding:
    """How much of each batch the model is given holds decisions and how much
    only pads them, along each dimension a batch is padded to its widest:
    the board's cards, the seat's earlier answers, the answers, their member
    cards, the context's cards, and the pairs of an answer and a board card
    the board's attention weighs."""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, float]] = {
            "games": defaultdict(float),
            "pass": defaultdict(float),
        }
        self._lock = threading.Lock()

    def seen(self, where: str, arrays: dict[str, np.ndarray]) -> None:
        shares = padded(arrays)
        with self._lock:
            counted = self.counts[where]
            counted["batches"] += 1
            for name, (there, room) in shares.items():
                counted[f"{name}_there"] += there
                counted[f"{name}_room"] += room


def padded(arrays: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """Of a batch, along each dimension it is padded: how many places hold
    something, and how many there are."""
    shares: dict[str, tuple[float, float]] = {}
    offered = arrays.get("action_mask")
    if offered is None:
        return shares
    decisions, answers = offered.shape[:2]
    shares["decisions"] = (float(decisions), float(decisions))
    offered_count = offered.reshape(decisions, -1).sum(axis=1)
    shares["answers"] = (float(offered_count.sum()), float(offered.size))
    cards = arrays.get("state_lengths")
    board = arrays.get("state_card")
    if cards is not None and board is not None:
        lengths = cards.reshape(decisions, -1)[:, 0].astype(np.float64)
        width = board.shape[1]
        shares["board_cards"] = (float(lengths.sum()), float(decisions * width))
        shares["board_pairs"] = (
            float((offered_count * lengths).sum()),
            float(decisions * answers * width),
        )
    history = arrays.get("history_lengths")
    steps = arrays.get("history_card")
    if history is not None and steps is not None:
        lengths = history.reshape(decisions, -1)[:, 0].astype(np.float64)
        shares["history"] = (float(lengths.sum()), float(decisions * steps.shape[1]))
    notes = arrays.get("note_lengths")
    kinds = arrays.get("note_kind")
    if notes is not None and kinds is not None:
        shares["notes"] = (float(notes.sum()), float(decisions * kinds.shape[1]))
    named = arrays.get("named_lengths")
    alone = arrays.get("named_card")
    if named is not None and alone is not None:
        shares["named"] = (float(named.sum()), float(decisions * alone.shape[1]))
    members = arrays.get("action_member_mask")
    if members is not None:
        shares["members"] = (float(members.sum()), float(members.size))
    context = arrays.get("context_mask")
    if context is not None:
        shares["context"] = (float(context.sum()), float(context.size))
    return shares


class Threads:
    """Which processors the process's threads run on, read from /proc every
    so often, with the processor time each took while watched."""

    def __init__(self, every: float = 0.2) -> None:
        self.every = every
        self.samples: list[tuple[float, int, str, int, int]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not Path("/proc/self/task").is_dir():
            return
        self._thread = threading.Thread(target=self._run, name="profile-threads", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        while True:
            now = time.time()
            for task in os.listdir("/proc/self/task"):
                try:
                    stat = Path(f"/proc/self/task/{task}/stat").read_text()
                except OSError:
                    continue
                name = stat[stat.index("(") + 1 : stat.rindex(")")]
                fields = stat[stat.rindex(")") + 2 :].split()
                # From the state, the third field: utime 14 and stime 15,
                # the processor last run on 39.
                ticks = int(fields[11]) + int(fields[12])
                self.samples.append((now, int(task), name, int(fields[36]), ticks))
            if self._stop.wait(self.every):
                return

    def summary(self) -> list[dict[str, Any]]:
        """Each thread: its name, the processor seconds it took between its
        first sample and its last, and the processors it was seen on."""
        tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        seen: dict[int, list[tuple[float, int, str, int, int]]] = defaultdict(list)
        for sample in self.samples:
            seen[sample[1]].append(sample)
        threads = []
        for task, taken in sorted(seen.items()):
            processors: dict[int, int] = defaultdict(int)
            for sample in taken:
                processors[sample[3]] += 1
            threads.append(
                {
                    "tid": task,
                    "name": taken[-1][2],
                    "samples": len(taken),
                    "seconds": (taken[-1][4] - taken[0][4]) / tick,
                    "span": taken[-1][0] - taken[0][0],
                    "processors": {str(cpu): count for cpu, count in sorted(processors.items())},
                }
            )
        return threads


def _cores() -> dict[str, str]:
    """The processors of each kind, where the machine has two (Intel's
    performance and efficient cores)."""
    kinds = {}
    for kind in ("cpu_core", "cpu_atom"):
        listed = Path(f"/sys/devices/{kind}/cpus")
        if listed.exists():
            kinds[kind] = listed.read_text().strip()
    return kinds


def _events(results: Any) -> dict[str, np.ndarray]:
    """The profiler's events, kept compact: times in nanoseconds from the
    first event, names as places in `names`."""
    names: dict[str, int] = {}

    def named(name: str) -> int:
        return names.setdefault(name, len(names))

    kernels: list[tuple[int, int, int, int, int]] = []
    calls: list[tuple[int, int, int, int, int]] = []
    ranges: list[tuple[int, int, int, int]] = []
    operations: list[tuple[int, int, int, int, int, int]] = []
    for event in results.events():
        kind = str(event.activity_type())
        if kind in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append(
                (
                    event.start_ns(),
                    event.duration_ns(),
                    event.correlation_id(),
                    named(event.name()),
                    event.device_resource_id(),
                )
            )
        elif kind in ("cuda_runtime", "cuda_driver"):
            name = event.name()
            if name in LAUNCHES or name in WAITS:
                calls.append(
                    (
                        event.start_ns(),
                        event.duration_ns(),
                        event.correlation_id(),
                        named(name),
                        event.start_thread_id(),
                    )
                )
        elif kind == "user_annotation":
            ranges.append(
                (
                    event.start_ns(),
                    event.duration_ns(),
                    named(event.name()),
                    event.start_thread_id(),
                )
            )
        elif kind == "cpu_op" and event.sequence_nr() >= 0:
            operations.append(
                (
                    event.start_ns(),
                    event.duration_ns(),
                    named(event.name()),
                    event.start_thread_id(),
                    event.sequence_nr(),
                    event.fwd_thread_id(),
                )
            )
    first = min(
        (min(row[0] for row in rows) for rows in (kernels, calls, ranges, operations) if rows),
        default=0,
    )

    def columns(rows: list[tuple[int, ...]], labels: tuple[str, ...]) -> dict[str, np.ndarray]:
        table = np.array(rows, dtype=np.int64).reshape(len(rows), len(labels))
        if len(rows):
            table[:, 0] -= first
        return {label: table[:, place] for place, label in enumerate(labels)}

    return {
        **columns(
            kernels,
            ("kernel_start", "kernel_ns", "kernel_correlation", "kernel_name", "kernel_stream"),
        ),
        **columns(calls, ("call_start", "call_ns", "call_correlation", "call_name", "call_thread")),
        **columns(ranges, ("range_start", "range_ns", "range_name", "range_thread")),
        **columns(
            operations,
            ("op_start", "op_ns", "op_name", "op_thread", "op_sequence", "op_forward_thread"),
        ),
        "names": np.array(list(names), dtype=np.str_),
    }

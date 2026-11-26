"""Where a champion's update spends its time on the card, alone and six at once:
the folder experiments/commands/card-profile.sh fills, read.

    uv run python tools/card_profile_report.py runs/card-profile/STAMP \\
        --output analysis/card-profile/report.txt

For each setting (`alone`, `alone-mps`, `six`) it reads the profiled run's
watched update (`train --profile-updates`, ygo_training/profiling.py), the
rows of every run's updates, and the card's and the processors' samples.

The watched update's games and pass are each taken apart by what the run waited
for, on the card's clock, from the first moment to the last:

- its own work on the card: some piece of the run's work running there;
- handed over, waiting for the card: the next piece launched, not yet running,
  behind the work of other runs or the card's own latency in starting it;
- not yet handed over: the processor had not launched the next piece, being
  busy launching, building, deciding, or blocked in a synchronization.

Its own work is then told by the part of the model it belongs to (the forward
by the part each piece was launched in, the gradient by the forward operation
its own is the gradient of), beside how much of each part's batch only pads;
and the pieces' times at six against alone through MPS, piece for piece.

What it says at the end is fixed beforehand (docs/commands.md, the section on
a watched update): which way of shortening the card's part of an update the
measures point to.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

SETTINGS = ("alone", "alone-mps", "six")
# The marks of the model's parts (ygo_training/profiling.py), what each is
# called here, and what its batch is padded along (`profiling.padded`).
PARTS = {
    "ygo::cards:state": ("the board's cards", "board_cards"),
    "ygo::cards:context": ("the context's cards", "context"),
    "ygo::cards:action": ("the answers' cards", "answers"),
    "ygo::cards:action_member": ("the answers' member cards", "members"),
    "ygo::history": ("the earlier answers", "history"),
    "ygo::board": ("the board's attention", "board_pairs"),
}
OPTIMIZER = ("Optimizer.step", "Optimizer.zero_grad")
LAUNCHES = {
    "cudaLaunchKernel",
    "cudaLaunchKernelExC",
    "cuLaunchKernel",
    "cuLaunchKernelEx",
    "cudaMemcpyAsync",
    "cudaMemsetAsync",
    "cudaGraphLaunch",
}
WAITS = {
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "cudaEventSynchronize",
    "cudaMemcpy",
}
# A piece of the card's work this short is mostly what it costs to start one.
SHORT_NS = 5_000
# A wait for the card this long is more than its latency in starting a piece.
QUEUED_NS = 50_000


@dataclass
class Phase:
    """What one half of the watched update waited for, in seconds."""

    wall: float = 0.0
    own: float = 0.0
    card: float = 0.0
    processor: float = 0.0
    work: float = 0.0
    pieces: int = 0
    short_pieces: int = 0
    short_work: float = 0.0
    launches: int = 0
    launch_seconds: float = 0.0
    waits: int = 0
    wait_seconds: float = 0.0
    queued: float = 0.0
    card_waits: np.ndarray = field(default_factory=lambda: np.zeros(0))
    by_name: dict[str, tuple[int, float]] = field(default_factory=dict)
    by_part: dict[str, float] = field(default_factory=dict)
    durations: np.ndarray = field(default_factory=lambda: np.zeros(0))
    names: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


def load(folder: Path, place: int) -> tuple[dict[str, np.ndarray], dict]:
    """A watched update's events and what was kept beside them."""
    with np.load(folder / f"update-{place}.npz") as kept:
        events = {name: kept[name] for name in kept.files}
    described = json.loads((folder / f"update-{place}.json").read_text(encoding="utf8"))
    return events, described


def spans(events: dict[str, np.ndarray], name: str) -> list[tuple[int, int]]:
    """The marked ranges called NAME, as (start, end) in nanoseconds."""
    names = events["names"]
    if not len(events["range_name"]):
        return []
    chosen = np.flatnonzero(names[events["range_name"]] == name)
    return [
        (int(events["range_start"][i]), int(events["range_start"][i] + events["range_ns"][i]))
        for i in chosen
    ]


class Intervals:
    """Disjoint ranges by thread, each with a label: which one holds a moment."""

    def __init__(self) -> None:
        self._by_thread: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        self._built: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def add(self, thread: int, start: int, end: int, label: int) -> None:
        self._by_thread[thread].append((start, end, label))

    def build(self) -> None:
        for thread, rows in self._by_thread.items():
            rows.sort()
            table = np.array(rows, dtype=np.int64)
            self._built[thread] = (table[:, 0], table[:, 1], table[:, 2])

    def at(self, threads: np.ndarray, moments: np.ndarray) -> np.ndarray:
        """The label of the range holding each moment on its thread, -1 where none."""
        labels = np.full(len(moments), -1, dtype=np.int64)
        for thread, (starts, ends, held) in self._built.items():
            on = np.flatnonzero(threads == thread)
            if not len(on):
                continue
            place = np.searchsorted(starts, moments[on], side="right") - 1
            inside = place >= 0
            inside[inside] = moments[on][inside] < ends[place[inside]]
            labels[on[inside]] = held[place[inside]]
        return labels


def part_labels(events: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """The part of the model, or of the update, each launch of the processor
    was made for: an index into the list of labels returned, -1 where none.

    A launch made inside a part's mark is the part's forward; a launch made in
    the gradient's evaluation of an operation whose forward was inside a part's
    mark is that part's gradient; a launch inside the optimizer's step or its
    zeroing is the optimizer's."""
    names = events["names"]
    labels: list[str] = []
    index: dict[str, int] = {}

    def label(name: str) -> int:
        if name not in index:
            index[name] = len(labels)
            labels.append(name)
        return index[name]

    marks = Intervals()
    range_names = names[events["range_name"]] if len(events["range_name"]) else np.array([])
    for i, name in enumerate(range_names):
        if name in PARTS:
            marked = label(PARTS[name][0])
        elif str(name).startswith(OPTIMIZER):
            marked = label("the optimizer")
        else:
            continue
        start = int(events["range_start"][i])
        marks.add(int(events["range_thread"][i]), start, start + int(events["range_ns"][i]), marked)
    marks.build()

    # The forward operations each part's mark holds, by their thread and sequence.
    op_names = names[events["op_name"]] if len(events["op_name"]) else np.array([])
    backward = np.char.startswith(op_names.astype(str), "autograd::engine::evaluate_function")
    forward = ~backward
    forward_labels = marks.at(events["op_thread"][forward], events["op_start"][forward])
    of_forward = {
        (int(thread), int(sequence)): int(held)
        for thread, sequence, held in zip(
            events["op_thread"][forward],
            events["op_sequence"][forward],
            forward_labels,
            strict=True,
        )
        if held >= 0
    }
    gradients = Intervals()
    for i in np.flatnonzero(backward):
        held = of_forward.get((int(events["op_forward_thread"][i]), int(events["op_sequence"][i])))
        if held is None:
            continue
        start = int(events["op_start"][i])
        gradients.add(
            int(events["op_thread"][i]),
            start,
            start + int(events["op_ns"][i]),
            label(f"the gradient of {labels[held]}"),
        )
    gradients.build()

    threads, moments = events["call_thread"], events["call_start"]
    found = marks.at(threads, moments)
    unmarked = found < 0
    found[unmarked] = gradients.at(threads[unmarked], moments[unmarked])
    return found, labels


def phase(
    events: dict[str, np.ndarray],
    window: tuple[int, int],
    call_labels: np.ndarray,
    labels: list[str],
    known: dict[str, int],
) -> Phase:
    """What the run waited for between the window's two moments. KNOWN numbers
    the pieces' names alike in every setting's file, each of which numbers its
    own."""
    begun, ended = window
    names = events["names"]
    starts = events["kernel_start"]
    chosen = np.flatnonzero((starts >= begun) & (starts < ended))
    order = chosen[np.argsort(starts[chosen], kind="stable")]
    start = starts[order].astype(np.int64)
    taken = events["kernel_ns"][order].astype(np.int64)
    correlation = events["kernel_correlation"][order]
    piece_names = events["kernel_name"][order]
    result = Phase(wall=(ended - begun) / 1e9, pieces=len(order))
    result.durations = taken
    alike = np.array([known.setdefault(str(name), len(known)) for name in names], dtype=np.int64)
    result.names = alike[piece_names] if len(piece_names) else np.zeros(0, dtype=np.int64)

    call_names = names[events["call_name"]] if len(events["call_name"]) else np.array([])
    in_window = (events["call_start"] >= begun) & (events["call_start"] < ended)
    is_launch = np.isin(call_names, list(LAUNCHES)) if len(call_names) else np.zeros(0, bool)
    is_wait = np.isin(call_names, list(WAITS)) if len(call_names) else np.zeros(0, bool)
    result.launches = int((in_window & is_launch).sum())
    result.launch_seconds = float(events["call_ns"][in_window & is_launch].sum()) / 1e9
    result.waits = int((in_window & is_wait).sum())
    result.wait_seconds = float(events["call_ns"][in_window & is_wait].sum()) / 1e9
    if not len(order):
        result.processor = result.wall
        return result

    # Each piece's launch: the call of the processor of the same correlation.
    by_correlation = np.argsort(events["call_correlation"], kind="stable")
    sorted_correlation = events["call_correlation"][by_correlation]
    place = np.searchsorted(sorted_correlation, correlation)
    place = np.minimum(place, max(0, len(sorted_correlation) - 1))
    known = (
        (sorted_correlation[place] == correlation)
        if len(sorted_correlation)
        else np.zeros(len(correlation), bool)
    )
    call = np.where(known, by_correlation[place] if len(by_correlation) else 0, -1)
    handed = np.where(
        known,
        events["call_start"][np.maximum(call, 0)] + events["call_ns"][np.maximum(call, 0)],
        start,
    )

    # The run's work on the card in stretches: where each begins, and where it ends.
    end = start + taken
    reach = np.maximum.accumulate(end)
    opens = np.r_[True, start[1:] > reach[:-1]]
    first = np.flatnonzero(opens)
    last = np.r_[first[1:] - 1, len(start) - 1]
    stretch_start, stretch_end = start[first], reach[last]
    result.own = float((stretch_end - stretch_start).sum()) / 1e9
    result.work = float(taken.sum()) / 1e9
    short = taken < SHORT_NS
    result.short_pieces = int(short.sum())
    result.short_work = float(taken[short].sum()) / 1e9

    # Before each stretch: the gap since the one before (since the window
    # began, for the first), not yet handed over until its first piece was
    # launched, waiting for the card after.
    gap_from = np.r_[begun, stretch_end[:-1]]
    gap_to = stretch_start
    gap = np.maximum(gap_to - gap_from, 0)
    not_handed = np.clip(handed[first] - gap_from, 0, gap)
    waiting = gap - not_handed
    result.processor = (float(not_handed.sum()) + max(0, ended - int(stretch_end[-1]))) / 1e9
    result.card = float(waiting.sum()) / 1e9
    result.card_waits = waiting[1:]
    result.queued = float(waiting[waiting > QUEUED_NS].sum()) / 1e9

    totals: dict[int, list[float]] = defaultdict(lambda: [0, 0.0])
    for name, spent in zip(piece_names.tolist(), taken.tolist(), strict=True):
        totals[name][0] += 1
        totals[name][1] += spent / 1e9
    result.by_name = {str(names[name]): (int(n), s) for name, (n, s) in totals.items()}

    piece_label = np.where(call >= 0, call_labels[np.maximum(call, 0)], -1)
    called = names[piece_names].astype(str)
    copies = np.char.startswith(called, "Memcpy") | np.char.startswith(called, "Memset")
    by_part: dict[str, float] = defaultdict(float)
    for held, spent, copy in zip(
        piece_label.tolist(), taken.tolist(), copies.tolist(), strict=True
    ):
        if copy:
            by_part["copies and fills"] += spent / 1e9
        elif held >= 0:
            by_part[labels[held]] += spent / 1e9
        else:
            by_part["the rest"] += spent / 1e9
    result.by_part = dict(by_part)
    return result


def rows(folder: Path) -> dict[str, list[dict]]:
    """Every run's rows in a setting's folder, by run."""
    return {
        path.parent.name: [json.loads(line) for line in path.read_text().splitlines() if line]
        for path in sorted(folder.glob("*/metrics.jsonl"))
    }


def card_samples(path: Path) -> list[tuple[float, float, float, float, float, float, int]]:
    """The card's samples: when, busy %, memory MiB, watts, SM clock, heat, reasons."""
    samples = []
    if not path.exists():
        return samples
    for line in path.read_text().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            # The card tells its own local time.
            when = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").astimezone().timestamp()
            samples.append(
                (
                    when,
                    float(parts[1]),
                    float(parts[3]),
                    float(parts[4]),
                    float(parts[5]),
                    float(parts[6]),
                    int(parts[7], 16),
                )
            )
        except ValueError:
            continue
    return samples


def cpu_list(listed: str) -> set[int]:
    cpus: set[int] = set()
    for part in listed.split(","):
        if not part:
            continue
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def processor_samples(path: Path) -> dict[int, list[float]]:
    """Each processor's busy share, a sample a second (mpstat -P ALL)."""
    busy: dict[int, list[float]] = defaultdict(list)
    if not path.exists():
        return busy
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 12 or parts[0].count(":") != 2 or not parts[1].isdigit():
            continue
        try:
            busy[int(parts[1])].append(100.0 - float(parts[-1]))
        except ValueError:
            continue
    return busy


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def share(part: float, whole: float) -> str:
    return f"{part / whole:5.1%}" if whole else "   - "


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--profiled", default="game-0109-clusters")
    parser.add_argument("--place", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lines: list[str] = []

    def say(line: str = "") -> None:
        print(line, flush=True)
        lines.append(line)

    present = [s for s in SETTINGS if (args.folder / s / args.profiled / "profile").is_dir()]
    if not present:
        raise SystemExit(f"No watched update under {args.folder}")
    profiles: dict[str, tuple[dict[str, np.ndarray], dict]] = {}
    phases: dict[str, dict[str, Phase]] = {}
    known: dict[str, int] = {}
    for setting in present:
        events, described = load(args.folder / setting / args.profiled / "profile", args.place)
        profiles[setting] = (events, described)
        call_labels, labels = part_labels(events)
        phases[setting] = {}
        for half, mark in (("games", "ygo::games"), ("pass", "ygo::pass")):
            found = spans(events, mark)
            if found:
                phases[setting][half] = phase(events, found[0], call_labels, labels, known)

    described = profiles[present[0]][1]
    say(
        f"Where a champion's update spends its time on the card: {args.profiled}, its update "
        f"{args.place} watched by PyTorch's profiler ({args.folder}; {described.get('card')})"
    )
    say()

    # The updates as they ran, unwatched: every run's rows from its third on.
    say(
        "Updates unwatched, from each run's third on (medians, seconds; the updates an hour of all runs):"
    )
    say(
        f"  {'setting':10} {'runs':>4} {'update':>7} {'games':>6} {'calls':>6} {'pass':>6} {'an hour':>8}"
    )
    for setting in present:
        watched = profiles[setting][1]["version"]
        runs = rows(args.folder / setting)
        walls, games, calls, passes, hourly = [], [], [], [], 0.0
        for run, kept in runs.items():
            steady = [r for r in kept[2:] if not (run == args.profiled and r["version"] == watched)]
            if not steady:
                continue
            walls += [r["wall_seconds"] for r in steady]
            games += [r["seconds"] for r in steady]
            calls += [r.get("inference_seconds", 0.0) for r in steady]
            passes += [r["ppo_update_seconds"] for r in steady]
            hourly += 3600.0 / median([r["wall_seconds"] for r in steady])
        say(
            f"  {setting:10} {len(runs):>4} {median(walls):7.2f} {median(games):6.2f} "
            f"{median(calls):6.2f} {median(passes):6.2f} {hourly:8.0f}"
        )
    say()

    for half in ("pass", "games"):
        say(
            f"The watched update's {half}, from its first moment to its last (seconds, and their "
            "share):"
        )
        say(
            f"  {'setting':10} {'wall':>6}   {'own work':>14}   {'waiting card':>14}   "
            f"{'not handed':>14}   {'pieces':>8} {'launched s':>10} {'syncs':>6} {'blocked s':>9}"
        )
        for setting in present:
            found = phases[setting].get(half)
            if found is None:
                continue
            say(
                f"  {setting:10} {found.wall:6.2f}   {found.own:6.2f} {share(found.own, found.wall)}   "
                f"{found.card:6.2f} {share(found.card, found.wall)}   "
                f"{found.processor:6.2f} {share(found.processor, found.wall)}   "
                f"{found.pieces:8d} {found.launch_seconds:10.2f} {found.waits:6d} {found.wait_seconds:9.2f}"
            )
        for setting in present:
            found = phases[setting].get(half)
            if found is None or not len(found.card_waits):
                continue
            waits = found.card_waits / 1e3
            say(
                f"  {setting:10} waits for the card between stretches (us): median "
                f"{np.median(waits):.1f}, 90th {np.percentile(waits, 90):.1f}, 99th "
                f"{np.percentile(waits, 99):.1f}; over {QUEUED_NS // 1000} us "
                f"{found.queued:.2f} s; pieces under {SHORT_NS // 1000} us "
                f"{found.short_pieces / max(1, found.pieces):.0%} of them, "
                f"{share(found.short_work, found.work).strip()} of their time"
            )
        say()

    base = "alone-mps" if "alone-mps" in phases else "alone"
    if "six" in phases and base in phases:
        say(
            f"The run's own pieces of work at six against {base} (the same pieces, one for one where they match):"
        )
        for half in ("pass", "games"):
            six, alone = phases["six"].get(half), phases[base].get(half)
            if six is None or alone is None:
                continue
            # The k-th piece of a name at six against the k-th of the same name
            # alone: the streams of a run need not interleave the same way twice.
            at_six = np.lexsort((np.arange(len(six.names)), six.names))
            by_itself = np.lexsort((np.arange(len(alone.names)), alone.names))
            matched = len(at_six) == len(by_itself) and bool(
                np.array_equal(six.names[at_six], alone.names[by_itself])
            )
            line = (
                f"  {half}: their time {six.work:.2f} s against {alone.work:.2f} s, "
                f"{six.work / max(alone.work, 1e-9):.2f} times"
            )
            if matched and len(at_six):
                there, here = six.durations[at_six], alone.durations[by_itself]
                short = here < SHORT_NS
                line += (
                    f"; piece for piece median {np.median(there / np.maximum(here, 1)):.2f}, "
                    f"the pieces under {SHORT_NS // 1000} us "
                    f"{there[short].sum() / max(1, here[short].sum()):.2f}, "
                    f"the rest {there[~short].sum() / max(1, here[~short].sum()):.2f}"
                )
            else:
                line += f"; {len(six.durations)} pieces against {len(alone.durations)}, not matched"
            say(line)
        say("  The pass's pieces that took the card longest:")
        six, alone = phases["six"]["pass"], phases[base]["pass"]
        for name, (count, spent) in sorted(six.by_name.items(), key=lambda kv: -kv[1][1])[:15]:
            before = alone.by_name.get(name)
            against = f"{spent / before[1]:5.2f}x" if before and before[1] else "    -"
            say(f"    {spent:6.3f} s {count:7d}  {against}  {name[:96]}")
        say()

    say("The pass's own work on the card by part, with how much of each part's batch only pads:")
    for setting in present:
        found = phases[setting].get("pass")
        if found is None:
            continue
        padding = profiles[setting][1].get("padding", {}).get("pass", {})
        say(f"  {setting} (the card's time in the pass {found.work:.2f} s):")
        padded_time = 0.0
        for part, spent in sorted(found.by_part.items(), key=lambda kv: -kv[1]):
            pads = ""
            for name, (called, along) in PARTS.items():
                if part in (called, f"the gradient of {called}"):
                    there, room = (
                        padding.get(f"{along}_there", 0.0),
                        padding.get(f"{along}_room", 0.0),
                    )
                    if room:
                        pads = f"  padding {1 - there / room:5.1%}"
                        padded_time += spent * (1 - there / room)
            say(f"    {spent:6.3f} s {share(spent, found.work)}  {part}{pads}")
        say(
            f"    on padding at most {padded_time:.2f} s, {share(padded_time, found.work).strip()} of "
            "the pass's card time (its pieces' cost to start does not shrink with them)"
        )
    say()

    say(
        "How much of each batch only pads (the share of its room empty), the games' calls and the pass's minibatches:"
    )
    padding = profiles[present[-1]][1].get("padding", {})
    for half in ("games", "pass"):
        counted = padding.get(half, {})
        if not counted:
            continue
        parts = []
        attended = any(
            "the board's attention" in found.by_part
            for halves in phases.values()
            for found in halves.values()
        )
        alongs = ("board_cards", "answers", "members", "context", "history")
        for along in alongs + (("board_pairs",) if attended else ()):
            room = counted.get(f"{along}_room", 0.0)
            if room:
                parts.append(
                    f"{along.replace('_', ' ')} {1 - counted[f'{along}_there'] / room:.0%}"
                )
        say(f"  {half}: {int(counted.get('batches', 0))} batches; " + ", ".join(parts))
    say()

    say(
        "The machine while each setting ran (the card every half second, the processors every second):"
    )
    for setting in present:
        events, described = profiles[setting]
        samples = card_samples(args.folder / setting / "card.csv")
        watched = [s for s in samples if described["began"] <= s[0] <= described["ended"]]
        cores = described.get("cores", {})
        performance = cpu_list(cores.get("cpu_core", ""))
        efficient = cpu_list(cores.get("cpu_atom", ""))
        busy = processor_samples(args.folder / setting / "processors.txt")

        def mean(values: list[float]) -> float:
            return sum(values) / len(values) if values else float("nan")

        held_back = [s for s in samples if s[6] & ~0x1]
        say(
            f"  {setting}: the card busy {mean([s[1] for s in samples]):.0f}% "
            f"({mean([s[1] for s in watched]):.0f}% while watched), {mean([s[3] for s in samples]):.0f} W "
            f"(at most {max((s[3] for s in samples), default=0):.0f}), memory at most "
            f"{max((s[2] for s in samples), default=0):.0f} MiB, SM clock {mean([s[4] for s in samples]):.0f} MHz, "
            f"clocks held back in {len(held_back)} of {len(samples)} samples; processors busy: "
            f"performance cores {mean([v for c in performance for v in busy.get(c, [])]):.0f}%, "
            f"efficient {mean([v for c in efficient for v in busy.get(c, [])]):.0f}%"
        )
        threads = described.get("threads", [])
        main_thread = described.get("main_thread")
        grouped: dict[str, list[dict]] = defaultdict(list)
        for thread in threads:
            name = "the main thread" if thread["tid"] == main_thread else thread["name"]
            if name.startswith("duels-"):
                name = "duels-*"
            grouped[name].append(thread)
        for name, members in sorted(
            grouped.items(), key=lambda kv: -sum(t["seconds"] for t in kv[1])
        ):
            seconds = sum(t["seconds"] for t in members)
            if seconds < 0.05:
                continue
            span = max(t["span"] for t in members) or 1.0
            seen = defaultdict(int)
            for thread in members:
                for cpu, count in thread["processors"].items():
                    seen[int(cpu) in performance] += count
            on_performance = seen[True] / max(1, seen[True] + seen[False])
            say(
                f"    {name} ({len(members)}): {seconds:.1f} s of processor time over {span:.1f} s, "
                f"{on_performance:.0%} of its samples on performance cores"
            )
    say()

    if "six" in phases:
        six = phases["six"]["pass"]
        alone = phases[base]["pass"] if base in phases else None
        stretch = six.work / alone.work if alone and alone.work else float("nan")
        say(
            "Reading, fixed before the measure (docs/commands.md, the section on a watched update):"
        )
        say(
            f"  At six the pass's {six.wall:.2f} s are {share(six.own, six.wall).strip()} its own work on "
            f"the card, {share(six.card, six.wall).strip()} handed over and waiting for the card, "
            f"{share(six.processor, six.wall).strip()} not yet handed over; its pieces take {stretch:.2f} "
            f"times their time {base}."
        )
        if stretch >= 1.5:
            say(
                "  The card's arithmetic is shared and full: what shortens the card's part is less "
                "work an update (the padding above); fewer launches (a step as a graph) would not."
            )
        elif six.card >= six.processor:
            say(
                "  The run waits mostly for the card, busy with the other runs' work: less of the "
                "card's time an update pays for all six, by the padding above and by the pieces "
                f"under {SHORT_NS // 1000} us (fused, or a step as a graph)."
            )
        else:
            say(
                "  The run waits mostly on its processor's side: launching, building and "
                f"synchronizations ({six.waits} in the pass, {six.wait_seconds:.2f} s blocked). "
                "Fewer synchronizations, which change no number, and fewer launches (a step as a "
                "graph) pay."
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

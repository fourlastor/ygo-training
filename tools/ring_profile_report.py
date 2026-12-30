"""Where the time of a ring's round goes, from stretches of updates every run of it watched on one
clock (``experiments/commands/ring-profile.sh``; ``train --profile-card``, ``--profile-clock``).

    uv run python tools/ring_profile_report.py runs/gen-3/ring-profile four three --warm 6

For each setting (RUNS/NAME/r*, the runs of a ring):

- its pace, by the rounds nothing watched and that follow none that was, and what a step of the pass
  took in them, in the rounds watched, and in the last, where the runs before have no games left to
  play: r3's last pass of a ring of four has the machine to itself;
- a step of the pass by its parts on the processor's clock, and what its threads ran, waited for a
  processor and slept (``--profile-clock``);
- the card over the time all the runs were watched: at work for the pass, for the games of the
  others, for both at once, or idle (``--profile-card``);
- the pass split as ``tools/card_profile_report.py`` splits an update: its own work on the card,
  handed over and waiting for the card, not yet handed over by the processor; beside the others'
  games, and in the last round without them; with how much longer the same pieces of work took.

Then the most each idea could gain: a round is the ring's passes in turn, or what one run needs of its
own (its games, what precedes its turn, its pass) where that is longer; an idea takes a part out of
one of them whole, which none does. The profiler slows the processor's side: the pace is of the
rounds not watched, and the shares, not the seconds, are to be read of those that were.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from card_profile_report import phase

# The spans within a step of the pass, in their order (`ygo_training/optimization.py`).
STEP = ("the minibatch", "forward", "backward", "clip", "optimizer")


class Watched:
    """A run's stretch: its spans, its threads' standing and, of the kind `card`, its events."""

    def __init__(self, file: Path) -> None:
        with np.load(file) as kept:
            self.events = {name: kept[name] for name in kept.files}
        self.told: dict[str, Any] = json.loads(file.with_suffix(".json").read_text("utf8"))
        self.run = file.parent.parent.name
        self.first = int(self.told["first"])
        self.last = int(self.told["last"])
        self.main = int(self.told["main_thread"])

    def spans(self, name: str) -> list[tuple[int, int]]:
        """The spans called NAME of the main thread, begun and ended, in their order."""
        names = self.events["span_names"].tolist()
        if name not in names:
            return []
        chosen = (self.events["span_name"] == names.index(name)) & (
            self.events["span_thread"] == self.main
        )
        begun, ended = self.events["span_start"][chosen], self.events["span_end"][chosen]
        return sorted(zip(begun.tolist(), ended.tolist(), strict=True))

    def pieces(self) -> np.ndarray:
        """The card's work, (begun, ended), on the clock every run shares."""
        if "kernel_start" not in self.events:
            return np.zeros((0, 2), dtype=np.int64)
        begun = self.events["kernel_start"] + int(self.events["first_ns"])
        return np.stack([begun, begun + self.events["kernel_ns"]], axis=1)

    def split(self, window: tuple[int, int]) -> Any:
        """The window as `card_profile_report.phase` splits it."""
        first = int(self.events["first_ns"])
        unlabelled = np.full(len(self.events["call_start"]), -1)
        return phase(self.events, (window[0] - first, window[1] - first), unlabelled, [], {})

    def standing(self, name: str) -> dict[str, tuple[float, float]]:
        """Of the spans called NAME, the share of them each kind of thread ran, and stood waiting
        for a processor: the main thread, the one that works the gradients out, and the mean of
        the duels'."""
        found: dict[str, list[tuple[float, float]]] = {}
        for called, begun, ended, threads in self.told["standing"]:
            if called != name or ended <= begun:
                continue
            kinds: dict[str, list[tuple[float, float]]] = {}
            for task, (ran, waited) in threads.items():
                comm = self.told["thread_names"].get(task, "")
                if int(task) == self.main:
                    kind = "main"
                elif comm.startswith("pt_autograd"):
                    kind = "gradient"
                elif comm.startswith("duels-"):
                    kind = "duels"
                else:
                    continue
                kinds.setdefault(kind, []).append((ran / (ended - begun), waited / (ended - begun)))
            for kind, shares in kinds.items():
                # Of several threads for the gradients, the one that works.
                told = (
                    max(shares)
                    if kind == "gradient"
                    else (fmean(s[0] for s in shares), fmean(s[1] for s in shares))
                )
                found.setdefault(kind, []).append(told)
        return {
            kind: (fmean(s[0] for s in shares), fmean(s[1] for s in shares))
            for kind, shares in found.items()
        }


def united(pieces: np.ndarray) -> np.ndarray:
    """Stretches (begun, ended) made disjoint, in their order."""
    if not len(pieces):
        return np.zeros((0, 2), dtype=np.int64)
    pieces = pieces[np.argsort(pieces[:, 0], kind="stable")]
    reach = np.maximum.accumulate(pieces[:, 1])
    opens = np.flatnonzero(np.r_[True, pieces[1:, 0] > reach[:-1]])
    return np.stack([pieces[opens, 0], reach[np.r_[opens[1:] - 1, len(pieces) - 1]]], axis=1)


def within(pieces: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """What of disjoint ``pieces`` lies in disjoint ``windows``."""
    found = []
    for begun, ended in windows.tolist():
        some = pieces[(pieces[:, 1] > begun) & (pieces[:, 0] < ended)]
        found.append(np.stack([some[:, 0].clip(begun), some[:, 1].clip(max=ended)], axis=1))
    return np.concatenate(found) if found else np.zeros((0, 2), dtype=np.int64)


def length(pieces: np.ndarray) -> float:
    return float((pieces[:, 1] - pieces[:, 0]).sum()) / 1e9


def steps_of(watched: Watched) -> dict[str, float]:
    """The parts of a step of the pass, in milliseconds, the mean over the stretch's passes."""
    totals: dict[str, float] = {}
    count = 0
    for begun, ended in watched.spans("pass"):
        inside = {
            name: [s for s in watched.spans(name) if s[0] >= begun and s[1] <= ended]
            for name in STEP
        }
        forward, optimizer = inside["forward"], inside["optimizer"]
        if not forward or len(forward) != len(optimizer):
            continue
        count += len(forward)
        parts = {name: sum(e - b for b, e in spans) for name, spans in inside.items()}
        parts["forward"] -= parts["the minibatch"]
        parts["the loss"] = sum(
            b[0] - f[1] for f, b in zip(forward, inside["backward"], strict=True)
        )
        parts["between steps"] = sum(
            f[0] - o[1] for o, f in zip(optimizer[:-1], forward[1:], strict=True)
        )
        parts["before the first"] = forward[0][0] - begun
        parts["after the last"] = ended - optimizer[-1][1]
        parts["the rest"] = (ended - begun) - sum(parts.values())
        for name, took in parts.items():
            totals[name] = totals.get(name, 0.0) + took / 1e6
    return {name: took / count for name, took in totals.items()} if count else {}


def card_shared(runs: list[Watched]) -> dict[str, float] | None:
    """The time all the ``runs`` were watched, in seconds, by what the card worked for."""
    begun = max(run.told["began"] for run in runs)
    ended = min(run.told["ended"] for run in runs)
    if ended <= begun:
        return None
    window = np.array([[begun, ended]])
    passing, playing, passes = [], [], []
    for run in runs:
        own = within(united(run.pieces()), window)
        turns = within(np.array(run.spans("pass"), dtype=np.int64).reshape(-1, 2), window)
        passes.append(turns)
        inside = within(own, turns)
        passing.append(inside)
        # What lies outside the run's own passes: its games' work.
        edges = turns.reshape(-1).tolist()
        outside = np.array([begun, *edges, ended], dtype=np.int64).reshape(-1, 2)
        playing.append(within(own, outside))
    of_pass = united(np.concatenate(passing))
    of_games = united(np.concatenate(playing))
    turns = united(np.concatenate(passes))
    busy = united(np.concatenate([of_pass, of_games]))
    either = length(busy)
    both = length(of_pass) + length(of_games) - either
    return {
        "watched": (ended - begun) / 1e9,
        "a pass": length(turns),
        "the pass alone": length(of_pass) - both,
        "the games alone": length(of_games) - both,
        "both": both,
        "idle": (ended - begun) / 1e9 - either,
        "idle in a pass": length(turns) - length(within(busy, turns)),
        "misplaced": 1.0
        - sum(length(within(united(run.pieces()), stretch(run))) for run in runs)
        / max(1e-9, sum(length(united(run.pieces())) for run in runs)),
    }


def stretch(run: Watched) -> np.ndarray:
    return np.array([[run.told["began"], run.told["ended"]]], dtype=np.int64)


def by_name(runs: list[Watched], last: bool) -> dict[str, tuple[int, float]]:
    """The passes' pieces by their name: how many, and what one took in the mean, in us."""
    counts: dict[str, list[float]] = {}
    for run in runs:
        passes = run.spans("pass")
        for window in passes[-1:] if last else passes:
            for name, (count, took) in run.split(window).by_name.items():
                kept = counts.setdefault(name, [0, 0.0])
                kept[0] += count
                kept[1] += took
    return {name: (int(n), 1e6 * took / n) for name, (n, took) in counts.items() if n}


def lengthened(beside: dict[str, tuple[int, float]], alone: dict[str, tuple[int, float]]) -> float:
    """How many times longer the same pieces took beside the others' games than without them."""
    shared = [name for name in beside if name in alone]
    longer = sum(beside[name][0] * beside[name][1] for name in shared)
    return longer / max(1e-9, sum(beside[name][0] * alone[name][1] for name in shared))


def rows_of(run: Path) -> list[dict[str, Any]]:
    lines = (run / "metrics.jsonl").read_text("utf8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def ms_a_step(row: dict[str, Any]) -> float:
    return 1000 * row["ppo_update_seconds"] / max(1.0, row["ppo_optimizer_steps"])


def read(folder: Path, warm: int) -> dict[str, Any] | None:
    """What a setting's runs told: see `main`, which prints it."""
    runs = sorted(run for run in folder.glob("r*") if (run / "metrics.jsonl").exists())
    if not runs:
        return None
    rows = [rows_of(run) for run in runs]
    made = min(map(len, rows))
    stretches = [Watched(file) for run in runs for file in sorted(run.glob("profile/c*-*.npz"))]
    touched: set[int] = set()
    for watched in stretches:
        # The round after is held up by what a stretch leaves to write.
        touched |= set(range(watched.first, watched.last + 2))
    for run in runs:
        for file in run.glob("profile/update-*.npz"):
            place = int(file.stem.split("-")[1])
            touched |= {place, place + 1}
    plain = [p for p in range(warm + 1, made) if p not in touched]
    chosen = [row[p - 1] for row in rows for p in plain]
    told: dict[str, Any] = {"runs": len(runs), "plain": plain, "last": [r[made - 1] for r in rows]}
    told["stretches"] = stretches
    told["watched"] = {
        (w.told["kind"], w.first, w.last): [
            row[p - 1] for row in rows for p in range(w.first, min(w.last, made) + 1)
        ]
        for w in stretches
    }
    if chosen:

        def middle(key: str) -> float:
            return median(float(row.get(key) or 0.0) for row in chosen)

        told["round"] = middle("wall_seconds")
        told["pass"] = middle("ppo_update_seconds")
        told["step"] = median(ms_a_step(row) for row in chosen)
        told["games"] = middle("seconds")
        told["calls"] = middle("inference_seconds")
        told["duels"] = middle("pool_wait_seconds")
        told["packing"] = middle("pool_batch_seconds")
        told["copies"] = middle("pool_copy_seconds")
        told["prepare"] = middle("ring_prepare_seconds")
        told["turn"] = middle("ring_wait_seconds")
        told["handing"] = middle("ring_seconds")
        told["own"] = told["round"] - told["turn"]
    return told


def bounds(told: dict[str, Any], split: dict[str, float], alone: float) -> list[tuple[str, float]]:
    """The most each idea could gain, as times the pace: a round made of the ring's passes, or of
    what a run needs of its own, the longer of them, before and after. ``split`` is the pass by
    `card_profile_report.phase`'s shares, ``alone`` what a step takes without the others' games as
    a share of what it takes beside them."""
    runs, one = told["runs"], told["pass"]
    turn = told["handing"]
    before = told["own"] - one - turn

    def paced(of: int, passing: float, precedes: float) -> float:
        """Updates a second of a ring of ``of``."""
        return of / max(of * (passing + turn), precedes + passing + turn)

    now = paced(runs, one, before)
    ideas = [
        ("the others' games cost the pass nothing", paced(runs, one * alone, before)),
        ("the games' calls take no time", paced(runs, one, before - told["calls"])),
        ("the games take no time, and the pass is as it is", paced(runs, one, 0.0)),
    ]
    for idea, part in (
        ("the pass never waits for the card", "card"),
        ("the pass is always handed over in time", "processor"),
    ):
        if part in split:
            ideas.append((idea, paced(runs, one * (1 - split[part]), before)))
    if runs > 1:
        ideas.append(("a run fewer, its pass as it is", paced(runs - 1, one, before)))
    ideas.append(("a run more, its pass as it is", paced(runs + 1, one, before)))
    return [(name, pace / now) for name, pace in ideas]


def report(name: str, told: dict[str, Any], say: Any) -> None:
    say(f"== {name}: a ring of {told['runs']}")
    if "round" not in told:
        say("no round that nothing watched past the warm-up")
        return
    say(
        f"rounds nothing watched (updates {', '.join(map(str, told['plain']))} of each run): "
        f"{told['round']:.2f} s, {3600 * told['runs'] / told['round']:.0f} updates an hour"
    )
    say(
        f"  a run's own: games {told['games']:.2f} s (calls {told['calls']:.2f}, waiting for the "
        f"duels {told['duels']:.2f}, packing {told['packing']:.2f}, copies {told['copies']:.2f}), "
        f"prepare {told['prepare']:.2f}, its turn waited for {told['turn']:.2f}, weights taken "
        f"{told['handing']:.2f}, pass {told['pass']:.2f}"
    )
    chain = told["runs"] * (told["pass"] + told["handing"])
    say(
        f"  the passes in turn {chain:.2f} s, a run's own work {told['own']:.2f} s: the round is "
        f"bound by {'the passes' if chain > told['own'] else 'what a run does of its own'}"
    )
    last = " ".join(f"{ms_a_step(row):.1f}" for row in told["last"])
    say(f"a step of the pass: {told['step']:.1f} ms; in the last round, r0 on: {last}")
    for (kind, first, end), rows in sorted(told["watched"].items()):
        say(
            f"  watched by the {kind}, updates {first}-{end}: {median(map(ms_a_step, rows)):.1f} ms"
        )
    final = max((w.last for w in told["stretches"]), default=0)
    clocks = [w for w in told["stretches"] if w.told["kind"] == "clock"]
    if clocks:
        parts = [steps_of(w) for w in clocks]
        names = list(dict.fromkeys(name for part in parts for name in part))
        means = {name: fmean(part.get(name, 0.0) for part in parts) for name in names}
        say(
            "a step's parts, ms: "
            + ", ".join(
                f"{name} {took:.2f}" for name, took in sorted(means.items(), key=lambda x: -x[1])
            )
        )
        for where in ("pass", "games"):
            kinds = [w.standing(where) for w in clocks]
            for kind in ("main", "gradient", "duels"):
                shares = [k[kind] for k in kinds if kind in k]
                if shares:
                    say(
                        f"  in the {where}, {kind}: ran {fmean(s[0] for s in shares):.0%}, waited "
                        f"for a processor {fmean(s[1] for s in shares):.0%}"
                    )
    cards = [w for w in told["stretches"] if w.told["kind"] == "card" and "first_ns" in w.events]
    beside = [w for w in cards if w.last != final or len({c.last for c in cards}) == 1]
    ending = [w for w in cards if w.last == final and w not in beside and w.run != "r0"]
    if len(beside) == told["runs"]:
        shared = card_shared(beside)
        if shared is not None:
            whole = shared["watched"]
            say(
                f"the card, {whole:.1f} s of all the runs: for the pass alone "
                f"{shared['the pass alone'] / whole:.0%}, for the games alone "
                f"{shared['the games alone'] / whole:.0%}, both at once {shared['both'] / whole:.0%}, "
                f"idle {shared['idle'] / whole:.0%}; a pass was on {shared['a pass'] / whole:.0%} of "
                f"it, the card idle for {shared['idle in a pass'] / max(1e-9, shared['a pass']):.0%} "
                f"of that (work outside its run's stretch: {shared['misplaced']:.1%})"
            )
    splits: dict[str, dict[str, float]] = {}
    for label, some in (("beside the others' games", beside), ("in the last round", ending)):
        # Of the last round's stretch, its last pass alone.
        found = [
            w.split(window)
            for w in some
            for window in (w.spans("pass")[-1:] if some is ending else w.spans("pass"))
        ]
        found = [f for f in found if f.pieces]
        if not found:
            continue
        wall = sum(f.wall for f in found)
        splits[label] = {
            part: sum(getattr(f, part) for f in found) / wall
            for part in ("own", "card", "processor")
        }
        say(
            f"the pass {label}: its own work on the card {splits[label]['own']:.0%}, waiting for "
            f"the card {splits[label]['card']:.0%}, not yet handed over "
            f"{splits[label]['processor']:.0%}"
        )
    if beside and ending and len(splits) == 2:
        longer = lengthened(by_name(beside, False), by_name(ending, True))
        say(f"  the same pieces of work took {longer:.2f} times as long beside the others' games")
    if len(told["last"]) > 1:
        alone = fmean(ms_a_step(row) for row in told["last"][1:]) / told["step"]
        # Without the card's own record two of the ideas are not told.
        split = splits.get("beside the others' games", {})
        say("at most, for the whole ring:")
        for idea, gain in bounds(told, split, min(1.0, alone)):
            say(f"  {gain:.2f} times  {idea}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--warm", type=int, default=6)
    args = parser.parse_args()
    for name in args.names:
        told = read(args.runs / name, args.warm)
        if told is None:
            print(f"== {name}: nothing under {args.runs / name}")
            continue
        report(name, told, print)


if __name__ == "__main__":
    main()

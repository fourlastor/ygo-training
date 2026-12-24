"""Networks from nothing with pilots opposite while they are young, read beside the one that only
ever met itself (experiments/2026-12-24-early-pilots.md).

    uv run python tools/early_pilots_report.py suite DECK,DECK,... --policy checkpoint \\
        --games 64 --output SUITE.json
    uv run python tools/early_pilots_report.py training RUN --output TRAINING.json
    uv run python tools/early_pilots_report.py report OUT [--output REPORT.json]

`suite`: every ordered pairing of the decks, GAMES games each, a held network or the decks' own
pilots (`--policy ygo-policies`) in the other seat.

`training`: how a run's duels went as it was trained, from the rows of its ring's runs
(RUN/r*/metrics.jsonl): over each WINDOW of the learner's updates, the decisions it learnt from,
and its share of the duels won against pilots and against its past selves.

`report`: what experiments/commands/early-pilots.sh measured in OUT,
OUT/pilots-SHARE/seed-SEED/POINT/OPPONENT.json: the network that had pilots in SHARE per cent of
its duels until LEFT updates (0, the baseline), after POINT updates, playing each of the decks
against each. OPPONENT is one of THREE, networks no run here trains on, read as one, their mean
pairing by pairing; the decks' pilots; or the baseline of the same seed (`baseline`).

A rate is the network's share of the games, a draw a half, in points of a hundred. A difference
of two networks is told pairing by pairing on the same deals, over the seeds both have: the mean
over the pairings, its games' error their spread about it over the square root of their number.
The error of a reading adds how far apart two runs made alike land (from the pairs of seeds at
the reading's point, FLOOR at least), over the seeds.

The readings, fixed before the runs, for each SHARE:

1. Whether pilots pay: at END, over the baseline against the three by ERRORS errors, every seed
   over. Under by as much, every seed under: they harm. Otherwise not told apart.
2. Whether it learnt play or the pilots: at LEFT, and again at END, its lead over the baseline
   against the pilots less its lead against the three. Over by ERRORS errors: a part of what it
   learnt is the pilots'.
3. As many decisions: at END beside the baseline at the point, of those it is measured against the
   three at, by which it had learnt from the nearest to as many, as their training counted them
   (`training.json`): a duel against a pilot teaches from one seat, and a lost one is short. Told
   without a mark.
4. Its habits beside the baseline's, against the three: how often it acts where a chain window
   may be passed, what it sets, activates and attacks with a game, and how often it answers as
   its deck's pilot would. Told without a mark; the seeds' own distance beside.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from champion_from_nothing_report import less, mean_of, of_runs, over_lists, spread
from from_nothing_report import pairings

THREE = ("batch-seven", "student", "recipe-32000")
PILOTS, TWIN = "pilots", "baseline"
NAMES = {"batch-seven": "gen 1", "student": "gen 2", "recipe-32000": "the recipe at 32,000"}
LEFT, END, WINDOW = 2000, 4000, 500
ERRORS = 2.0
RUNS = re.compile(r"pilots-(\d+)/seed-(\d+)")
# What is told of a network's habits, a game but for the two shares.
A_GAME = {
    "sets a game": ("Idle:SetSpellTrap",),
    "activations in its Main Phase": ("Idle:Activate",),
    "special summons": ("Idle:SpecialSummon",),
    "attacks": ("Battle:Attack",),
}
Shares = dict[str, float]


def suite(decks: list[str], policy: str, games: int) -> dict[str, Any]:
    named = {name: f"{name}-vs-the-decks" for name in decks}
    cases = [
        {
            "name": named[deck],
            "learner": deck,
            "opponent": ",".join(decks),
            "opponent_policy": policy,
            "games": games,
        }
        for deck in decks
    ]
    kind = "networks" if policy == "checkpoint" else "pilots"
    return {"name": f"early-pilots-{kind}", "primary": named[decks[0]], "cases": cases}


def rows(run: Path) -> list[tuple[int, dict[str, Any]]]:
    """Each pass of the run's learner, by the learner's update it made, from its ring's runs."""
    places = sorted(run.glob("r*/metrics.jsonl"), key=lambda path: int(path.parent.name[1:]))
    if not places:
        raise SystemExit(f"{run} holds no ring's runs")
    found = []
    for place, path in enumerate(places):
        for number, line in enumerate(path.read_text(encoding="utf8").splitlines()):
            found.append((number * len(places) + place + 1, json.loads(line)))
    return sorted(found, key=lambda one: one[0])


def training(run: Path) -> dict[str, Any]:
    """How the learner's duels went, window by window of its updates."""
    windows: dict[int, dict[str, Any]] = {}
    for update, row in rows(run):
        end = math.ceil(update / WINDOW) * WINDOW
        window = windows.setdefault(end, {"decisions": 0.0, "duels": Counter(), "won": Counter()})
        window["decisions"] += float(row["samples"])
        for kind, duels in (row.get("other_seat_duels") or {}).items():
            if kind != "self":
                window["duels"][kind] += duels
                window["won"][kind] += duels * row["other_seat_win_rate"][kind]
    return {
        str(end): {
            "decisions": window["decisions"],
            "won": {
                kind: 100 * window["won"][kind] / duels
                for kind, duels in sorted(window["duels"].items())
                if duels
            },
        }
        for end, window in sorted(windows.items())
    }


class Measured:
    """The measures of OUT."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.runs: dict[int, list[int]] = {}
        for path in sorted(out.glob("pilots-*/seed-*")):
            found = RUNS.fullmatch(f"{path.parent.name}/{path.name}")
            if found and path.is_dir():
                self.runs.setdefault(int(found[1]), []).append(int(found[2]))

    def file(self, share: int, seed: int, point: int, opponent: str) -> Path:
        return self.out / f"pilots-{share}/seed-{seed}/{point}/{opponent}.json"

    def points(self) -> list[int]:
        found = {
            int(path.name) for path in self.out.glob("pilots-*/seed-*/*") if path.name.isdigit()
        }
        return sorted(found)

    def against(self, share: int, seed: int, point: int, opponent: str) -> Shares | None:
        """The network's share of each pairing's games, in points; the three as one."""
        if opponent == "three":
            read = [self.against(share, seed, point, one) for one in THREE]
            return None if None in read else mean_of([one for one in read if one])
        found = pairings(self.file(share, seed, point, opponent))
        if not found:
            return None
        return {f"{own}>{other}": 100 * won for (own, other), (won, _) in found.items()}

    def apart(self, point: int, opponent: str) -> float:
        """How far apart two runs made alike land at the point, in points a run."""
        groups = [
            [
                over_lists(one)[0]
                for seed in seeds
                if (one := self.against(share, seed, point, opponent))
            ]
            for share, seeds in self.runs.items()
        ]
        return spread(groups)

    def lead(
        self, share: int, point: int, opponent: str, base: int | None = None
    ) -> dict[str, Any] | None:
        """The share's networks less the baseline's (after ``base`` updates where given), over the
        seeds both have."""
        base = point if base is None else base
        by_seed: dict[int, Shares] = {}
        for seed in self.runs.get(share, []):
            ours = self.against(share, seed, point, opponent)
            theirs = self.against(0, seed, base, opponent)
            if ours and theirs:
                by_seed[seed] = less(ours, theirs)
        if not by_seed:
            return None
        gaps = mean_of(list(by_seed.values()))
        lead, games = over_lists(gaps)
        apart = max(self.apart(point, opponent), self.apart(base, opponent))
        return {
            "lead": lead,
            "games": games,
            "error": math.hypot(games, of_runs(apart, len(by_seed), apart, len(by_seed))),
            "seeds": {seed: over_lists(one)[0] for seed, one in by_seed.items()},
            "gaps": gaps,
        }

    def learnt(self, share: int, point: int) -> dict[str, Any] | None:
        """The share's lead over the baseline against the pilots less that against the three: its
        error the games' and the seeds' own distance about it, FLOOR a run at least."""
        pilots, three = (self.lead(share, point, one) for one in (PILOTS, "three"))
        if not pilots or not three:
            return None
        gap, games = over_lists(less(pilots["gaps"], three["gaps"]))
        both = sorted(set(pilots["seeds"]) & set(three["seeds"]))
        seeds = {seed: pilots["seeds"][seed] - three["seeds"][seed] for seed in both}
        error = math.hypot(games, spread([list(seeds.values())]) / math.sqrt(len(seeds)))
        told = {"more": gap, "error": error, "seeds": seeds}
        return {**told, "learnt the pilots": gap > ERRORS * error}

    def decisions(self, share: int, seed: int, point: int) -> float | None:
        """The decisions the run had learnt from after ``point`` updates, where it counted them."""
        path = self.out / f"pilots-{share}/seed-{seed}/training.json"
        windows = json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}
        if str(point) not in windows:
            return None
        return sum(window["decisions"] for end, window in windows.items() if int(end) <= point)

    def as_many(self, share: int) -> tuple[int, float, float] | None:
        """The point by which the baseline had learnt from the nearest to as many decisions as the
        share's networks at END, and the decisions of the two, a run."""
        seeds = [seed for seed in self.runs.get(share, []) if seed in self.runs.get(0, [])]
        ours = [self.decisions(share, seed, END) for seed in seeds]
        if not seeds or None in ours:
            return None
        found = []
        for point in self.points():
            theirs = [
                self.decisions(0, seed, point) if self.against(0, seed, point, "three") else None
                for seed in seeds
            ]
            if None not in theirs:
                found.append((point, sum(ours) / len(seeds), sum(theirs) / len(seeds)))
        return min(found, key=lambda one: abs(one[1] - one[2]), default=None)

    def habits(self, share: int, seed: int, point: int) -> dict[str, float] | None:
        """What the network does against the three, and how often its deck's pilot would too."""
        answers: Counter[str] = Counter()
        games, turns, alike = 0, 0.0, []
        for opponent in THREE:
            path = self.file(share, seed, point, opponent)
            if pairings(path) is None:
                return None
            (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
            for case in record["evaluation_suite"].values():
                answers.update(case.get("learner_answers") or {})
                games += case["games"]
                turns += case["games"] * case.get("mean_turns", 0.0)
                if case.get("pilot_agreement") is not None:
                    alike.append(100 * case["pilot_agreement"])
        windows = answers["Chain:Activate"] + answers["Chain:Pass"]
        told = {"acts at chain windows, %": 100 * answers["Chain:Activate"] / max(windows, 1)}
        told["cards used there a game"] = answers["Chain:Activate"] / games
        for name, kinds in A_GAME.items():
            told[name] = sum(answers[kind] for kind in kinds) / games
        told["turns"] = turns / games
        if alike:
            told["answers as its pilot, %"] = sum(alike) / len(alike)
        return told


def verdict(lead: dict[str, Any]) -> str:
    """The first reading's word."""
    seeds = list(lead["seeds"].values())
    if lead["lead"] > ERRORS * lead["error"] and all(one > 0 for one in seeds):
        return "pay"
    if lead["lead"] < -ERRORS * lead["error"] and all(one < 0 for one in seeds):
        return "harm"
    return "not told apart"


def readings(measured: Measured) -> dict[str, Any]:
    told: dict[str, Any] = {}
    for share in sorted(set(measured.runs) - {0}):
        found: dict[str, Any] = {"leads": {}, "learnt": {}}
        for point in measured.points():
            for opponent in ("three", *THREE, PILOTS):
                lead = measured.lead(share, point, opponent)
                if lead:
                    found["leads"].setdefault(point, {})[opponent] = lead
        end = found["leads"].get(END, {}).get("three")
        if end:
            found["pay"] = {**end, "verdict": verdict(end)}
        for point in (LEFT, END):
            learnt = measured.learnt(share, point)
            if learnt:
                found["learnt"][point] = learnt
        nearest = measured.as_many(share)
        if nearest:
            base, ours, theirs = nearest
            lead = measured.lead(share, END, "three", base)
            if lead:
                found["as many decisions"] = {**lead, "base": base, "learnt from": [ours, theirs]}
        told[str(share)] = found
    return told


def signed(lead: dict[str, Any]) -> str:
    seeds = ", ".join(f"{one:+.1f}" for one in lead["seeds"].values())
    return f"{lead['lead']:+.2f} ± {lead['error']:.2f} (seeds {seeds}; games ± {lead['games']:.2f})"


def lines_of(measured: Measured, told: dict[str, Any]) -> list[str]:
    said = [f"{'':24}" + "".join(f"{point:>8}" for point in measured.points())]
    for share, seeds in sorted(measured.runs.items()):
        for opponent in ("three", PILOTS):
            for seed in seeds:
                found = [measured.against(share, seed, at, opponent) for at in measured.points()]
                rates = "".join(f"{over_lists(one)[0]:8.1f}" if one else " " * 8 for one in found)
                if rates.strip():
                    against = "the three" if opponent == "three" else "the pilots"
                    said.append(f"{f'{share}% {seed}, {against}':24}{rates}")
    for share, found in told.items():
        said += ["", f"Pilots in {share}% of the duels until {LEFT:,} updates, less the baseline:"]
        for point, leads in sorted(found["leads"].items()):
            for opponent, lead in leads.items():
                against = NAMES.get(opponent, f"the {opponent}")
                said.append(f"  {point:>6}, against {against}: {signed(lead)}")
        if "pay" in found:
            said.append(
                f"  1. at {END:,}: they {found['pay']['verdict']}".replace("they not", "not")
            )
        for point, learnt in sorted(found["learnt"].items()):
            seeds = ", ".join(f"{one:+.1f}" for one in learnt["seeds"].values())
            said.append(
                f"  2. at {point:,}: leads by {learnt['more']:+.2f} ± {learnt['error']:.2f} more "
                f"against the pilots than against the three (seeds {seeds}): "
                f"{'' if learnt['learnt the pilots'] else 'not '}told to be the pilots' alone"
            )
        if "as many decisions" in found:
            lead = found["as many decisions"]
            ours, theirs = (count / 1e6 for count in lead["learnt from"])
            said.append(
                f"  3. at {END:,}, of {ours:.1f} million decisions a run, less the baseline at "
                f"{lead['base']:,}, of {theirs:.1f} million: {signed(lead)}"
            )
    for point in (LEFT, END):
        habits = {
            (share, seed): one
            for share, seeds in sorted(measured.runs.items())
            for seed in seeds
            if (one := measured.habits(share, seed, point))
        }
        if habits:
            said += ["", f"4. Against the three at {point:,}, by share and seed:"]
            said.append(f"  {'':32}" + "".join(f"{f'{a}% {b}':>11}" for a, b in habits))
            for name in next(iter(habits.values())):
                said.append(
                    f"  {name:32}" + "".join(f"{one.get(name, 0):11.2f}" for one in habits.values())
                )
    return said


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    made = commands.add_parser("suite")
    made.add_argument("decks", type=lambda given: given.split(","))
    made.add_argument("--policy", choices=("checkpoint", "ygo-policies"), required=True)
    made.add_argument("--games", type=int, default=64)
    made.add_argument("--output", type=Path, required=True)
    trained = commands.add_parser("training")
    trained.add_argument("run", type=Path)
    trained.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("out", type=Path)
    report.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "suite":
        args.output.write_text(json.dumps(suite(args.decks, args.policy, args.games), indent=1))
        return
    if args.command == "training":
        args.output.write_text(json.dumps(training(args.run), indent=1))
        return
    measured = Measured(args.out)
    if 0 not in measured.runs:
        raise SystemExit(f"{args.out} holds no baseline (pilots-0)")
    told = readings(measured)
    print("\n".join(lines_of(measured, told)))
    if args.output:
        kept = json.loads(json.dumps(told))
        args.output.write_text(json.dumps(kept, indent=1))


if __name__ == "__main__":
    main()

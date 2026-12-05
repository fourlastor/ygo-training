"""A floor on the network's confidence (experiments/2026-11-30-confidence-floor.md).

The step fork's champions (CLUSTERS' test), each continued from its 960th update to 1,920 with a
floor (experiments/commands/step-fork.sh, ARM=floor1 and ARM=floor3), are read as the step fork
reads its arms (tools/step_fork.py report), beside its control and its seed arm, the decks met
each cluster alike, deck by deck and the decks pooled:
- each arm's gain over batch seven, over its champion at 960, and over the control at 1,920,
  paired by opponent on the same deals;
- its lead over the control at the single checkpoint of 1,440 (OUT/ARM/DECK/clusters-1440.json,
  measured by the fork's command with POINT=1440 and MEAN_KEPT=1);
- its forced answers a duel, its training duels won and the entropy of their decisions, beside
  the control's, from the runs' own metrics (RUNS/ARM/DECK-clusters/metrics.jsonl);
- the record's rules on them.
A measure not yet made is named and left out. The entropy arms of
experiments/2026-12-03-entropy-bonus.md (ARM=entropy3 and ARM=entropy5, a larger entropy bonus)
are read the same way, named by `--arms control seed entropy3 entropy5`, their results kept
under `--name entropy-report`: every arm but the control and the seed is read as the floors are.
So are the arms of the floor redesigned, its losers counted by their chance
(experiments/2026-12-03-floor-by-chance.md; ARM=chance1 and ARM=chance3), by `--arms control
seed chance1 chance3 --name chance-report`. Every arm's own duels tell besides the KL of its
updates and its chain windows: how many a duel the learner had something to activate at, the
share it activated at, and the chance of the passes it played. A floor's tell its forced
transactions trained on: the share under zero, their mean weight, the share the dual clip held,
and the network's chance of the answers forced, over the first and the second half of the
updates. Where its runs counted them (since 2026-12-05), an arm tells the same by the kind of
decision a floor covers: how many a duel, the entropy of the network's chances at them over the
first and the last hundred updates; for a floor, its forced answers of the kind with their mean
advantage before and after the losers are weighted; at chain windows, the share the network
activated at by its own draw.

`stability` reads the floor's check of stability (ARM=check3 and ARM=check10, game-0104's
champion from its 960th update for 300 updates) by the record's rules, beside game-0104's own run
over the same updates (`--own`, its metrics):

    uv run python tools/confidence_floor.py stability data/deck-clusters/floor-check.json \\
        analysis/step-fork --runs runs/step-fork --arms check3 check10 \\
        --own runs/cluster-champions/game-0104-clusters/metrics.jsonl

    uv run python tools/confidence_floor.py report data/deck-clusters/step-fork.json \\
        analysis/step-fork --measured analysis/many-teachers/champions \\
        --champions runs/cluster-champions --runs runs/step-fork \\
        --start runs/expanded-pool/batch-seven-mean/3840.pt
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step_fork
from deck_clusters import gain, pooled

FLOORS = ["floor1", "floor3"]
ARMS = [step_fork.CONTROL, step_fork.SEED, *FLOORS]
HALF = 1440
# The kinds of decision a floor covers, as the trainer's metrics name them
# (`optimization.DECISION_KINDS`), and as they are told.
KINDS = {
    "idle": "Main Phase commands",
    "battle": "Battle Phase commands",
    "chain": "chain windows",
    "yes_no": "yes-or-no questions",
}
# The updates at each end of a run whose entropy by kind is told.
ENDS = 100
# A floor's lead over the control at 1,920 that goes into the recipe, by ERRORS standard
# errors; both within WITHIN of it, not the lever; one under it by COST, a cost.
INTO, ERRORS, WITHIN, COST = 0.01, 2.0, 0.005, 0.01
# The check of stability: so many updates a run, none of them with a KL over MOST_KL, and the
# median KL of its last hundred at most GROWTH times that of its first.
CHECKED, MOST_KL, GROWTH = 300, 0.1, 2.0


def tried(arms: list[str]) -> list[str]:
    """The arms read against the control: every one but the control and the seed."""
    return [arm for arm in arms if arm not in (step_fork.CONTROL, step_fork.SEED)]


def half_leads(
    found: dict[str, Any], out: Path, measured: Path, runs: Path, start: Path, arms: list[str]
) -> tuple[dict[str, Any], list[str]]:
    """Each tried arm's lead over the control at the single checkpoint of HALF, pooled over the
    decks; and the measures not yet made."""
    clusters, held = found["clusters"], set(found["held"])
    leads: dict[str, list[Any]] = {}
    missing: list[str] = []
    for deck in found["test"]:
        base = measured / deck
        deals = step_fork.dealt(json.loads((base / "start.json").read_text(encoding="utf8")))
        before = step_fork.read(base / "start.json", start, start)
        met = [o for o in before if o not in held]
        ours: dict[str, Any] = {}
        for arm in [step_fork.CONTROL, *tried(arms)]:
            path = out / arm / deck / f"clusters-{HALF}.json"
            if not path.is_file():
                missing.append(f"{arm} {deck} at {HALF}")
                continue
            single = runs / arm / f"{deck}-clusters-mean" / f"{HALF}.pt"
            ours[arm] = step_fork.read(path, single, start, deals)
        if step_fork.CONTROL not in ours:
            continue
        for arm, shares_of in ours.items():
            if arm != step_fork.CONTROL:
                leads.setdefault(arm, []).append(
                    gain(shares_of, ours[step_fork.CONTROL], clusters, met, True)
                )
    told = {arm: {"value": pooled(values), "decks": len(values)} for arm, values in leads.items()}
    return told, missing


def trained(path: Path) -> list[dict[str, Any]]:
    """The updates of a run, from its metrics, in their order."""
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    return [row for row in rows if "duels" in row and "learner_win_rate" in row]


def _adder(sums: dict[str, float]) -> Any:
    """What adds a value to `sums` under a name."""

    def add(name: str, value: float) -> None:
        sums[name] = sums.get(name, 0.0) + value

    return add


def duels_told(found: dict[str, Any], runs: Path, arms: list[str]) -> dict[str, Any]:
    """Each arm's forced answers a duel, its training duels won and the entropy of their
    decisions (each update's weighed by its duels), the mean KL of its updates, its chain
    windows, and a floor's forced transactions trained on, over its updates and decks, from the
    runs' metrics."""
    told: dict[str, Any] = {}
    for arm in arms:
        sums: dict[str, float] = {}
        add = _adder(sums)
        for deck in found["test"]:
            rows = trained(runs / arm / f"{deck}-clusters" / "metrics.jsonl")
            for place, metrics in enumerate(rows):
                add("updates", 1)
                add("duels", metrics["duels"])
                add("forced", metrics.get("floor_forced", 0.0))
                add("won", metrics["learner_win_rate"] * metrics["duels"])
                if "duel_entropy" in metrics:
                    add("entropy", metrics["duel_entropy"] * metrics["duels"])
                    add("entropy duels", metrics["duels"])
                if "duel_approximate_kl" in metrics:
                    add("kl", metrics["duel_approximate_kl"])
                    add("kl updates", 1)
                passes = metrics.get("chain_pass_samples", 0.0)
                add("passes", passes)
                add("activations", metrics.get("chain_activate_samples", 0.0))
                add("pass chance", metrics.get("chain_pass_probability_mean", 0.0) * passes)
                half = "first" if place < len(rows) // 2 else "second"
                if "floor_trained" in metrics:
                    forced = metrics["floor_trained"]
                    lost = metrics["floor_lost"]
                    add("floor trained", forced)
                    add("floor lost", lost)
                    add("floor weight", metrics["floor_weight"] * lost)
                    add("floor clipped", metrics["floor_dual_clipped"])
                    add(f"floor chance {half}", metrics["floor_chance"] * forced)
                    add(f"floor trained {half}", forced)
                for name in KINDS:
                    decisions = metrics.get(f"kind_{name}_decisions")
                    if decisions is None:
                        continue
                    add(f"{name} decisions", decisions)
                    for end, inside in (
                        ("first", place < ENDS),
                        ("last", place >= len(rows) - ENDS),
                    ):
                        if inside:
                            entropy = metrics[f"kind_{name}_entropy"]
                            add(f"{name} entropy {end}", entropy * decisions)
                            add(f"{name} decisions {end}", decisions)
                    if f"floor_{name}_trained" in metrics:
                        for part in ("trained", "lost", "weight_sum", "advantage", "push"):
                            add(f"floor {name} {part}", metrics[f"floor_{name}_{part}"])
                        add(f"floor {name} chance {half}", metrics[f"floor_{name}_chance_sum"])
                        add(f"floor {name} trained {half}", metrics[f"floor_{name}_trained"])
                if "floor_chain_activations" in metrics:
                    add("floor chain activations", metrics["floor_chain_activations"])
        duels = sums.get("duels", 0.0)
        if not duels:
            continue
        windows = sums["passes"] + sums["activations"]
        told[arm] = {
            "updates": int(sums["updates"]),
            "forced a duel": sums["forced"] / duels,
            "won": sums["won"] / duels,
            "entropy": (
                sums["entropy"] / sums["entropy duels"] if sums.get("entropy duels") else None
            ),
            "kl": sums["kl"] / sums["kl updates"] if sums.get("kl updates") else None,
            "chain windows a duel": windows / duels,
            "activated": sums["activations"] / windows if windows else None,
            "pass chance": sums["pass chance"] / sums["passes"] if sums["passes"] else None,
        }
        if sums.get("floor trained"):
            lost = sums["floor lost"]
            told[arm]["floor"] = {
                "trained": int(sums["floor trained"]),
                "lost": lost / sums["floor trained"],
                "weight": sums["floor weight"] / lost if lost else None,
                "clipped": sums["floor clipped"] / lost if lost else None,
                "chance": [
                    sums[f"floor chance {half}"] / sums[f"floor trained {half}"]
                    if sums.get(f"floor trained {half}")
                    else None
                    for half in ("first", "second")
                ],
            }
        kinds = kinds_told(sums, duels)
        if kinds:
            told[arm]["kinds"] = kinds
            if "floor chain trained" in sums:
                # The chain windows the network answered by its own draw, the forced left out.
                own = windows - sums["floor chain trained"]
                acted = sums["activations"] - sums.get("floor chain activations", 0.0)
                kinds["chain"]["own activated"] = acted / own if own else None
    return told


def kinds_told(sums: dict[str, float], duels: float) -> dict[str, Any]:
    """An arm's decisions by the kind a floor covers, from the sums `duels_told` keeps, where its
    runs counted them: how many a duel the learner had more than one answer at, and the entropy
    of the network's chances at them over the first and the last ENDS updates of its runs. For a
    floor, its forced answers of the kind trained on, a duel; the share of them under zero and
    the mean weight of those; a forced answer's mean advantage before and after the losers are
    weighted; and the network's chance of them over the first and the second half of the
    updates."""
    told: dict[str, Any] = {}
    for name in KINDS:
        if f"{name} decisions" not in sums:
            continue
        kind: dict[str, Any] = {
            "a duel": sums[f"{name} decisions"] / duels,
            "entropy": [
                sums[f"{name} entropy {end}"] / sums[f"{name} decisions {end}"]
                if sums.get(f"{name} decisions {end}")
                else None
                for end in ("first", "last")
            ],
        }
        trained = sums.get(f"floor {name} trained")
        if trained is not None:
            lost = sums[f"floor {name} lost"]
            kind["floor"] = {
                "a duel": trained / duels,
                "lost": lost / trained if trained else None,
                "weight": sums[f"floor {name} weight_sum"] / lost if lost else None,
                "advantage": sums[f"floor {name} advantage"] / trained if trained else None,
                "push": sums[f"floor {name} push"] / trained if trained else None,
                "chance": [
                    sums[f"floor {name} chance {half}"] / sums[f"floor {name} trained {half}"]
                    if sums.get(f"floor {name} trained {half}")
                    else None
                    for half in ("first", "second")
                ],
            }
        told[name] = kind
    return told


def rules(arms: dict[str, Any], tested: list[str]) -> list[str]:
    """The record's rules on the tested arms pooled over the decks."""
    leads = {
        arm: told["over control"]["value"]
        for arm, told in arms.items()
        if arm in tested and "over control" in told
    }
    said = []
    into = [
        (value, arm)
        for arm, (value, error) in leads.items()
        if value >= INTO and value > ERRORS * error
    ]
    if into:
        value, arm = max(into)
        said.append(
            f"into the recipe, and worth the slope's test: {arm}, "
            f"{100 * value:+.2f} points over the control"
        )
    within = len(leads) == len(tested) and all(abs(value) <= WITHIN for value, _ in leads.values())
    if within:
        every = "both arms" if len(tested) == 2 else "every arm"
        said.append(f"not the lever: {every} within half a point of the control")
    costs = [
        (value, arm)
        for arm, (value, error) in leads.items()
        if value <= -COST and -value > ERRORS * error
    ]
    for value, arm in sorted(costs):
        said.append(f"a cost: {arm}, {100 * value:+.2f} points under the control")
    if not into and not within and not costs:
        said.append("not decided")
    seed = arms.get(step_fork.SEED, {}).get("over control")
    if seed is not None:
        value, error = seed["value"]
        apart = f"two runs of the recipe {100 * value:+.2f} ± {100 * error:.2f} points apart"
        if abs(value) > step_fork.APART:
            apart += ": over a point, a test of a slope needs twice the decks"
        said.append(apart)
    return said


def report(
    found: dict[str, Any],
    out: Path,
    measured: Path,
    champions: Path,
    runs: Path,
    start: Path,
    arms: list[str],
) -> dict[str, Any]:
    result = step_fork.report(found, out, measured, champions, runs, start, arms)
    result["half"], missing = half_leads(found, out, measured, runs, start, arms)
    result["missing"] += missing
    result["duels"] = duels_told(found, runs, arms)
    result["rules"] = rules(result["arms"], tried(arms))
    return result


def shown(result: dict[str, Any]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{100 * pair[0]:+.2f} ± {100 * pair[1]:.2f}"

    lines = step_fork.shown({**result, "rules": [], "missing": []}).splitlines()
    if result["half"]:
        lines.append(f"Over the control at the single checkpoint of {HALF}:")
        for arm, told in result["half"].items():
            lines.append(f"  {arm} ({told['decks']} decks): {p(told['value'])}")
    if result["duels"]:
        lines.append("Their own duels, over their updates:")
        for arm, told in result["duels"].items():
            forced = ""
            if arm in FLOORS or told["forced a duel"]:
                forced = f"{told['forced a duel']:.2f} answers forced a duel, "
            entropy = ""
            if told.get("entropy") is not None:
                entropy = f", entropy of its decisions {told['entropy']:.3f}"
            kl = "" if told.get("kl") is None else f", KL of an update {told['kl']:.4f}"
            lines.append(
                f"  {arm}: {forced}{100 * told['won']:.1f}% won ({told['updates']} updates)"
                f"{entropy}{kl}"
            )
            if told.get("activated") is not None:
                lines.append(
                    f"    chain windows with something to activate {told['chain windows a duel']:.1f}"
                    f" a duel, {100 * told['activated']:.1f}% of them activated at, the passes"
                    f" played at a chance of {told['pass chance']:.3f}"
                )
            floored = told.get("floor")
            if floored:
                first, second = (
                    "-" if chance is None else f"{chance:.4f}" for chance in floored["chance"]
                )
                weight = "-" if floored["weight"] is None else f"{floored['weight']:.3f}"
                clipped = "-" if floored["clipped"] is None else f"{100 * floored['clipped']:.1f}%"
                lines.append(
                    f"    forced and trained on {floored['trained']}: {100 * floored['lost']:.1f}%"
                    f" under zero, their mean weight {weight}, {clipped} of them held by the"
                    f" dual clip; the network's chance of a forced answer {first} over the first"
                    f" half, {second} over the second"
                )
            lines += kinds_shown(told.get("kinds", {}))
    lines += [f"  {rule}" for rule in result["rules"]]
    if result["missing"]:
        lines.append("Not yet measured: " + ", ".join(result["missing"]))
    return "\n".join(lines)


def kinds_shown(kinds: dict[str, Any]) -> list[str]:
    """An arm's lines by the kind of decision (`kinds_told`)."""

    def number(value: float | None, digits: int, signed: bool = False) -> str:
        if value is None:
            return "-"
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"

    lines = []
    if kinds:
        lines.append(
            "    by the kind of decision, those with more than one answer a duel and the entropy"
            f" of the network's chances at them over the first and the last {ENDS} updates:"
        )
    for name, kind in kinds.items():
        first, last = (number(value, 3) for value in kind["entropy"])
        lines.append(f"      {KINDS[name]}: {kind['a duel']:.1f} a duel, entropy {first}, {last}")
        floored = kind.get("floor")
        if floored:
            lost = "-" if floored["lost"] is None else f"{100 * floored['lost']:.1f}%"
            early, late = (number(value, 4) for value in floored["chance"])
            lines.append(
                f"        forced {floored['a duel']:.2f} a duel, {lost} under zero at a mean"
                f" weight of {number(floored['weight'], 3)}; a forced answer's mean advantage"
                f" {number(floored['advantage'], 3, True)}, with the losers weighted"
                f" {number(floored['push'], 3, True)}; the network's chance of them {early} over"
                f" the first half, {late} over the second"
            )
        if "own activated" in kind:
            own = kind["own activated"]
            share = "-" if own is None else f"{100 * own:.1f}%"
            lines.append(f"        activated at by the network's own draw: {share}")
    return lines


def _weighed(rows: list[dict[str, Any]], name: str) -> float:
    """The mean of `name` over updates, each weighed by its duels."""
    duels = sum(row["duels"] for row in rows)
    return sum(float(row[name]) * row["duels"] for row in rows) / duels


def _windows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The learner's chain windows over updates, as `duels_told` tells an arm's: how many a
    duel it had something to activate at, the share it activated at, and the mean chance of
    the passes it played."""
    duels = sum(row["duels"] for row in rows)
    passes = sum(row.get("chain_pass_samples", 0.0) for row in rows)
    activations = sum(row.get("chain_activate_samples", 0.0) for row in rows)
    chance = sum(
        row.get("chain_pass_probability_mean", 0.0) * row.get("chain_pass_samples", 0.0)
        for row in rows
    )
    windows = passes + activations
    return {
        "a duel": windows / duels,
        "activated": activations / windows if windows else None,
        "pass chance": chance / passes if passes else None,
    }


def checked(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """A run of the check of stability read by the record's rules: its updates, whether every
    loss stayed finite, the most KL of an update and where, the median KL of its first and its
    last hundred updates; told beside, by the hundred, each hundred's updates weighed by their
    duels, the entropy of its duels, its training duels won and its chain windows; and a
    floor's own numbers."""
    kls = [float(row.get("duel_approximate_kl", math.nan)) for row in rows]
    losses = [float(row.get("ppo_loss", math.nan)) for row in rows]
    finite = all(math.isfinite(value) for value in kls + losses)
    most = max(range(len(kls)), key=lambda place: kls[place]) if kls else None
    first = statistics.median(kls[:100]) if len(kls) >= 100 else None
    last = statistics.median(kls[200:CHECKED]) if len(kls) >= CHECKED else None
    hundreds = [rows[at : at + 100] for at in range(0, min(len(rows), CHECKED), 100)]
    told: dict[str, Any] = {
        "updates": len(rows),
        "finite": finite,
        "most kl": None if most is None else [kls[most], most + 1],
        "median kl": [first, last],
        "entropy": [
            _weighed(part, "duel_entropy")
            for part in hundreds
            if all("duel_entropy" in row for row in part)
        ],
        "won": [_weighed(part, "learner_win_rate") for part in hundreds],
        "chain windows": [_windows(part) for part in hundreds],
    }
    if rows and "floor_trained" in rows[0]:
        forced = sum(row["floor_trained"] for row in rows)
        lost = sum(row["floor_lost"] for row in rows)
        told["floor"] = {
            "forced a duel": sum(row.get("floor_forced", 0.0) for row in rows)
            / sum(row["duels"] for row in rows),
            "lost": lost / forced if forced else None,
            "weight": (
                sum(row["floor_weight"] * row["floor_lost"] for row in rows) / lost
                if lost
                else None
            ),
            "clipped": sum(row["floor_dual_clipped"] for row in rows) / lost if lost else None,
            "chance": [
                statistics.fmean(row["floor_chance"] for row in rows[at : at + 100])
                for at in range(0, min(len(rows), CHECKED), 100)
            ],
        }
    told["passes"] = bool(
        len(rows) >= CHECKED
        and finite
        and kls
        and max(kls) <= MOST_KL
        and first is not None
        and last is not None
        and last <= GROWTH * first
    )
    return told


def stability(
    found: dict[str, Any], runs: Path, arms: list[str], made: int, own: Path | None
) -> dict[str, Any]:
    """The floor's check of stability (the record's design): its runs of CLUSTERS' one deck,
    each read by `checked`, beside that deck's own run over the same updates where `own` names
    its metrics; and whether the check passes, every run of it passing."""
    (deck,) = found["test"]
    result: dict[str, Any] = {"deck": deck, "runs": {}, "missing": []}
    for arm in arms:
        rows = trained(runs / arm / f"{deck}-clusters" / "metrics.jsonl")
        if not rows:
            result["missing"].append(arm)
            continue
        result["runs"][arm] = checked(rows[:CHECKED])
    if own is not None and own.is_file():
        result["own"] = checked(trained(own)[made : made + CHECKED])
    result["passes"] = not result["missing"] and all(
        told["passes"] for told in result["runs"].values()
    )
    return result


def stability_shown(result: dict[str, Any]) -> str:
    lines = [f"The floor's check of stability, {result['deck']}'s champion from its 960th update:"]

    def told_line(name: str, told: dict[str, Any]) -> list[str]:
        most = told["most kl"]
        first, last = told["median kl"]
        medians = (
            "-"
            if first is None or last is None
            else f"{first:.4f} over its first hundred, {last:.4f} over its last"
        )
        entropy = ", ".join(f"{value:.3f}" for value in told["entropy"])
        found = [
            f"  {name}: {told['updates']} updates, every loss "
            + ("finite" if told["finite"] else "NOT finite")
            + ("" if most is None else f"; the most KL {most[0]:.4f} (update {most[1]})")
            + f"; median KL {medians}; entropy of its duels by the hundred {entropy}"
        ]
        windows = told["chain windows"]

        def share(value: float | None) -> str:
            return "-" if value is None else f"{100 * value:.1f}%"

        found.append(
            "    by the hundred: training duels won "
            + ", ".join(f"{100 * value:.1f}%" for value in told["won"])
            + "; chain windows with something to activate a duel "
            + ", ".join(f"{part['a duel']:.1f}" for part in windows)
            + ", activated at "
            + ", ".join(share(part["activated"]) for part in windows)
            + ", the passes played at a chance of "
            + ", ".join(
                "-" if part["pass chance"] is None else f"{part['pass chance']:.3f}"
                for part in windows
            )
        )
        floored = told.get("floor")
        if floored:
            chance = ", ".join(f"{value:.4f}" for value in floored["chance"])
            weight = "-" if floored["weight"] is None else f"{floored['weight']:.3f}"
            clipped = "-" if floored["clipped"] is None else f"{100 * floored['clipped']:.1f}%"
            lost = "-" if floored["lost"] is None else f"{100 * floored['lost']:.1f}%"
            found.append(
                f"    {floored['forced a duel']:.2f} answers forced a duel, {lost} of those trained"
                f" on under zero, their mean weight {weight}, {clipped} held by the dual clip;"
                f" the network's chance of a forced answer by the hundred {chance}"
            )
        return found

    for arm, told in result["runs"].items():
        lines += told_line(arm, told)
        lines.append("    passes" if told["passes"] else "    FAILS")
    if "own" in result:
        lines += told_line("its own run, no floor", result["own"])
    if result["missing"]:
        lines.append("Not yet run: " + ", ".join(result["missing"]))
    lines.append(
        "The check passes: the arms may run"
        if result["passes"]
        else "The check does not pass: the arms do not run"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    checking = commands.add_parser("stability")
    checking.add_argument("clusters", type=Path)
    checking.add_argument("out", type=Path)
    checking.add_argument("--runs", type=Path, default=Path("runs/step-fork"))
    checking.add_argument("--arms", nargs="+", default=["check3", "check10"])
    checking.add_argument("--made", type=int, default=960, help="the update the runs began after")
    checking.add_argument("--own", type=Path, help="the metrics of the deck's own run")
    reporting = commands.add_parser("report")
    reporting.add_argument("clusters", type=Path)
    reporting.add_argument("out", type=Path)
    reporting.add_argument(
        "--measured", type=Path, default=Path("analysis/many-teachers/champions")
    )
    reporting.add_argument("--champions", type=Path, default=Path("runs/cluster-champions"))
    reporting.add_argument("--runs", type=Path, default=Path("runs/step-fork"))
    reporting.add_argument(
        "--start", type=Path, default=Path("runs/expanded-pool/batch-seven-mean/3840.pt")
    )
    reporting.add_argument("--arms", nargs="+", default=ARMS)
    reporting.add_argument("--name", default="floor-report", help="OUT/NAME.json keeps the results")
    args = parser.parse_args()
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    if args.command == "stability":
        result = stability(found, args.runs, args.arms, args.made, args.own)
        print(stability_shown(result))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "check-report.json").write_text(
            json.dumps(result, indent=1) + "\n", encoding="utf8"
        )
        return
    result = report(
        found, args.out, args.measured, args.champions, args.runs, args.start, args.arms
    )
    print(shown(result))
    (args.out / f"{args.name}.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()

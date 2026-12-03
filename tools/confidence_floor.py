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

    uv run python tools/confidence_floor.py report data/deck-clusters/step-fork.json \\
        analysis/step-fork --measured analysis/many-teachers/champions \\
        --champions runs/cluster-champions --runs runs/step-fork \\
        --start runs/expanded-pool/batch-seven-mean/3840.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step_fork
from deck_clusters import gain, pooled

FLOORS = ["floor1", "floor3"]
ARMS = [step_fork.CONTROL, step_fork.SEED, *FLOORS]
HALF = 1440
# A floor's lead over the control at 1,920 that goes into the recipe, by ERRORS standard
# errors; both within WITHIN of it, not the lever; one under it by COST, a cost.
INTO, ERRORS, WITHIN, COST = 0.01, 2.0, 0.005, 0.01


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


def duels_told(found: dict[str, Any], runs: Path, arms: list[str]) -> dict[str, Any]:
    """Each arm's forced answers a duel, its training duels won and the entropy of their
    decisions (each update's weighed by its duels), over its updates and decks, from the runs'
    metrics."""
    told: dict[str, Any] = {}
    for arm in arms:
        forced = duels = won = updates = entropy = entropy_duels = 0.0
        for deck in found["test"]:
            path = runs / arm / f"{deck}-clusters" / "metrics.jsonl"
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf8").splitlines():
                metrics = json.loads(line)
                if "duels" not in metrics or "learner_win_rate" not in metrics:
                    continue
                updates += 1
                duels += metrics["duels"]
                forced += metrics.get("floor_forced", 0.0)
                won += metrics["learner_win_rate"] * metrics["duels"]
                if "duel_entropy" in metrics:
                    entropy += metrics["duel_entropy"] * metrics["duels"]
                    entropy_duels += metrics["duels"]
        if duels:
            told[arm] = {
                "updates": int(updates),
                "forced a duel": forced / duels,
                "won": won / duels,
                "entropy": entropy / entropy_duels if entropy_duels else None,
            }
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
            lines.append(
                f"  {arm}: {forced}{100 * told['won']:.1f}% won ({told['updates']} updates)"
                f"{entropy}"
            )
    lines += [f"  {rule}" for rule in result["rules"]]
    if result["missing"]:
        lines.append("Not yet measured: " + ", ".join(result["missing"]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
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
    result = report(
        found, args.out, args.measured, args.champions, args.runs, args.start, args.arms
    )
    print(shown(result))
    (args.out / f"{args.name}.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()

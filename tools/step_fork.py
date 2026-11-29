"""A champion's step, forked from 960 (experiments/2026-11-29-step-fork.md).

Each champion of CLUSTERS' test, made by the recipe from the fifth round (CHAMPIONS), is
continued from its 960th update to 1,920 by each arm (experiments/commands/step-fork.sh) and
measured by the mean of its last six checkpoints at 1,920 (RUNS/ARM/DECK-clusters-mean/1920.pt)
on its deck's suite against batch seven at its first choice (OUT/ARM/DECK/clusters-1920.json),
on the deals of its champion's own measure (MEASURED/DECK: the suite, batch seven's measure
start.json and the champion's at 960, clusters-960.json). Told against the decks met, each
cluster alike, each with its standard error over the opponents (tools/deck_clusters.py gain),
deck by deck and the decks pooled:
- each arm's gain over batch seven, and over its champion at 960: its doubling;
- each arm's lead over the control at 1,920, paired by opponent on the same deals, and that
  lead as a share of the control's doubling;
- the record's rules on them.
A measure not yet made is named and left out.

    uv run python tools/step_fork.py report data/deck-clusters/step-fork.json analysis/step-fork \\
        --measured analysis/many-teachers/champions --champions runs/cluster-champions \\
        --runs runs/step-fork --start runs/expanded-pool/batch-seven-mean/3840.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import gain, pooled, shares
from pairing_exploiters_curve import relative

ARMS = ["control", "seed", "low", "small", "drop"]
CONTROL, SEED = "control", "seed"
# The champions are made at MADE updates; the arms go on to POINT.
MADE, POINT = 960, 1920
# An arm's lead over the control that goes into the recipe, by ERRORS standard errors.
INTO = 0.01
ERRORS = 2.0
# Every arm's lead within this of the control: the step is not the lever.
WITHIN = 0.005
# Two runs of the recipe further apart than this: a test of a slope needs more decks.
APART = 0.01


def read(path: Path, played: Path, held: Path, deals: tuple[Any, Any] | None = None) -> Any:
    """A measure's shares by opponent, checked to be of the networks it is named for, and with
    `deals` (a seed and a suite), played on them."""
    found = json.loads(path.read_text(encoding="utf8"))
    (record,) = found["records"]
    if relative(record["checkpoint"]) != relative(played):
        raise SystemExit(f"{path}: measures {record['checkpoint']}, not {played}")
    if relative(found["opponent_checkpoint"]["path"]) != relative(held):
        raise SystemExit(f"{path}: held {found['opponent_checkpoint']['path']}, not {held}")
    for name, case in record["evaluation_suite"].items():
        if "error" in case:
            raise SystemExit(f"{path}: the case {name} failed")
    if deals is not None and dealt(found) != deals:
        raise SystemExit(f"{path}: played on other deals than its champion's")
    return shares(path)


def dealt(found: dict[str, Any]) -> tuple[Any, Any]:
    """A measure's deals: its seed and its suite, the suite read from where it lies."""
    suite = json.loads(Path(relative(found["suite"])).read_text(encoding="utf8"))
    return found.get("seed"), suite


def report(
    found: dict[str, Any],
    out: Path,
    measured: Path,
    champions: Path,
    runs: Path,
    start: Path,
    arms: list[str],
) -> dict[str, Any]:
    clusters, held = found["clusters"], set(found["held"])
    result: dict[str, Any] = {"decks": {}, "arms": {}, "missing": []}
    for deck in found["test"]:
        base = measured / deck
        before = read(base / "start.json", start, start)
        deals = dealt(json.loads((base / "start.json").read_text(encoding="utf8")))
        made = read(
            base / f"clusters-{MADE}.json",
            champions / f"{deck}-clusters-mean" / f"{MADE}.pt",
            start,
            deals,
        )
        met = [o for o in before if o not in held]
        ours: dict[str, Any] = {}
        for arm in arms:
            path = out / arm / deck / f"clusters-{POINT}.json"
            if not path.is_file():
                result["missing"].append(f"{arm} {deck}")
                continue
            mean = runs / arm / f"{deck}-clusters-mean" / f"{POINT}.pt"
            ours[arm] = read(path, mean, start, deals)
        told: dict[str, Any] = {MADE: gain(made, before, clusters, met, True)}
        for arm, shares_of in ours.items():
            entry = {
                "over start": gain(shares_of, before, clusters, met, True),
                "over made": gain(shares_of, made, clusters, met, True),
            }
            if arm != CONTROL and CONTROL in ours:
                entry["over control"] = gain(shares_of, ours[CONTROL], clusters, met, True)
            told[arm] = entry
        result["decks"][deck] = told
    for arm in arms:
        for key in ("over start", "over made", "over control"):
            values = [
                told[arm][key]
                for told in result["decks"].values()
                if arm in told and key in told[arm]
            ]
            if values:
                result["arms"].setdefault(arm, {})[key] = {
                    "value": pooled(values),
                    "decks": len(values),
                }
    result["rules"] = rules(result["arms"])
    return result


def rules(arms: dict[str, Any]) -> list[str]:
    """The record's rules on the arms pooled over the decks."""
    leads = {
        arm: told["over control"]["value"]
        for arm, told in arms.items()
        if arm not in (CONTROL, SEED) and "over control" in told
    }
    said = []
    into = [
        (value, arm)
        for arm, (value, error) in leads.items()
        if value >= INTO and value > ERRORS * error
    ]
    if into:
        value, arm = max(into)
        said.append(f"into the recipe: {arm}, {100 * value:+.2f} points over the control")
    within = bool(leads) and all(abs(value) <= WITHIN for value, _ in leads.values())
    if within:
        said.append("the step is not the lever: every arm within half a point of the control")
    if not into and not within:
        said.append("not decided")
    if SEED in arms and "over control" in arms[SEED]:
        value, error = arms[SEED]["over control"]["value"]
        apart = f"two runs of the recipe {100 * value:+.2f} ± {100 * error:.2f} points apart"
        if abs(value) > APART:
            apart += ": over a point, a test of a slope needs twice the decks"
        said.append(apart)
    return said


def shown(result: dict[str, Any]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{100 * pair[0]:+.2f} ± {100 * pair[1]:.2f}"

    lines = [
        f"The arms at {POINT} updates against batch seven, the decks met each cluster alike, in points:"
    ]
    doubling = result["arms"].get(CONTROL, {}).get("over made", {}).get("value")
    for arm, told in result["arms"].items():
        parts = [f"over batch seven {p(told['over start']['value'])}"]
        if "over made" in told:
            parts.append(f"over its champion at {MADE} {p(told['over made']['value'])}")
        if "over control" in told:
            lead = told["over control"]["value"]
            share = ""
            if doubling is not None and doubling[0] > 0:
                share = f", {lead[0] / doubling[0]:+.2f} of the control's doubling"
            parts.append(f"over the control {p(lead)}{share}")
        decks = max(entry["decks"] for entry in told.values())
        lines.append(f"  {arm} ({decks} decks): " + "; ".join(parts))
    lines.append("By deck, over its champion at 960 (and over the control):")
    for deck, told in result["decks"].items():
        row = [f"960 over batch seven {p(told[MADE])}"]
        for arm, entry in told.items():
            if arm == MADE:
                continue
            cell = f"{arm} {p(entry['over made'])}"
            if "over control" in entry:
                cell += f" ({p(entry['over control'])})"
            row.append(cell)
        lines.append(f"  {deck}: " + "; ".join(row))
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
    args = parser.parse_args()
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    result = report(
        found, args.out, args.measured, args.champions, args.runs, args.start, args.arms
    )
    print(shown(result))
    (args.out / "report.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

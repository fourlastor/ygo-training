"""What makes a network learn faster? Each change to gen 3's recipe from nothing, read beside the
recipe itself (experiments/2026-12-26-what-learns-faster.md;
experiments/commands/from-nothing-changes.sh).

    uv run python tools/learns_faster_report.py [CHANGE ...] [--output REPORT.json]

For each change made (a folder of CHANGES) and each point both were measured at, its share of the
games against batch seven on the tournament lists, and that less the recipe's, each pairing on the
same deals, with its standard error. The recipe is `taken` of the runs from nothing and, where it is
made at that point, its second run among the changes (`recipe`): each pairing's mean of the two. Or,
with `--beside CHANGE`, the recipe is that change's own runs, of every seed it was made of: what is
made on top of a change that was taken is read beside it.

Then how much faster it learns. `taken`'s shares at 500, 1,000, 2,000 updates and on make a curve,
a straight line between two points over the logarithm of the updates (and gone on with before the
first and after the last), moved to pass through the recipe's mean at the point read. The updates at
which it reaches the change's share, over the change's own, is how many times as fast the change
learns **a duel**; between what bounds, by the error of two runs of one recipe (`APART`, of the runs
from nothing made by 2026-12-26) by the curve's slope there. That times how many times as fast its
updates come is how many times as fast it learns **an hour**: beside the recipe's second run, or
`--pace`, a run of the recipe on the machine the change was made on. An update's time is the median
of a row's wall seconds from its `SETTLED`th row to the last that both have made: a run's first rows
ready its kernels, a machine's other work slows some, and updates come slower as a network learns.

Last, where the launcher's part `mean` measured it for both, the mean of the change's last checkpoints
beside the mean of the recipe's second run's over the same updates.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from from_nothing_report import Pairings, difference, pairings, rate

CHANGES = ROOT / "analysis/gen-3/what-learns-faster"
CHANGES_RUNS = ROOT / "runs/gen-3/what-learns-faster"
RECIPE = ROOT / "analysis/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016"
RECIPE_RUN = ROOT / "runs/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016"
READING = "lists.json"
SETTLED = 20
# How far one run's share lies from its recipe's by chance, its deals and all else.
APART = 0.007
AGAIN = "recipe"

Curve = list[tuple[int, float]]


def curve(out: Path) -> Curve:
    """The share of the games at every point measured in ``out``, by its updates."""
    points = sorted(int(at.name) for at in out.glob("*") if at.name.isdigit())
    found = [(point, pairings(out / str(point) / READING)) for point in points]
    return [(point, rate(played)["rate"]) for point, played in found if played]


def reached(shares: Curve, share: float) -> tuple[float, float]:
    """The updates at which the curve reaches ``share``, and its slope there, by a doubling."""
    if len(shares) < 2:
        raise ValueError("a curve has two points at least")
    pieces = list(itertools.pairwise(shares))
    piece = next((piece for piece in pieces if share <= piece[1][1]), pieces[-1])
    (first, low), (last, high) = piece
    slope = (high - low) / math.log2(last / first)
    if slope <= 0.0:
        raise ValueError(f"the curve does not rise between {first} and {last} updates")
    return first * 2.0 ** ((share - low) / slope), slope


def together(runs: list[Pairings]) -> Pairings:
    """The mean of several runs' shares, over the pairings all of them played."""
    all_played = set(runs[0]).intersection(*runs[1:])
    return {
        key: (statistics.mean(played[key][0] for played in runs), runs[0][key][1])
        for key in sorted(all_played)
    }


def row_seconds(run: Path) -> list[float]:
    """How long each row of a ring's learner took, by its last run's metrics; none without them."""
    path = run / "r3/metrics.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf8") as rows:
        told = [json.loads(row) for row in rows]
    return [float(row["wall_seconds"]) for row in told if "wall_seconds" in row]


def paces(run: Path, other: Path) -> tuple[float | None, float | None]:
    """The updates an hour of two rings' learners, each over the rows both have made; of one alone
    over all of its own."""
    ours, theirs = row_seconds(run), row_seconds(other)
    if ours and theirs:
        both = min(len(ours), len(theirs))
        ours, theirs = ours[:both], theirs[:both]

    def pace(seconds: list[float]) -> float | None:
        settled = seconds[SETTLED:]
        # A row is four of the learner's updates, one of each of its runs.
        return 4 * 3600.0 / statistics.median(settled) if settled else None

    return pace(ours), pace(theirs)


def read(change: Path, run: Path, recipes: list[Path], paced: Path) -> dict[str, Any]:
    """What one change came to, point by point, beside the recipe's runs, the first of which gives
    the curve; ``paced`` tells how fast the recipe's updates come."""
    shares = curve(recipes[0])
    ours, theirs = paces(run, paced)
    quicker = ours / theirs if ours and theirs else None
    told: dict[str, Any] = {"updates an hour": ours, "the recipe's": theirs, "points": {}}
    for point, share in curve(change):
        found = [pairings(recipe / str(point) / READING) for recipe in recipes]
        made = [played for played in found if played]
        mine = pairings(change / str(point) / READING)
        if point not in dict(shares) or not mine:
            continue
        played = together(made)
        apart = difference(mine, played)
        moved = rate(played)["rate"] - dict(shares)[point]
        updates, slope = reached([(at, held + moved) for at, held in shares], share)
        faster = updates / point
        error = APART * math.sqrt(1.0 + 1.0 / len(made)) / slope
        told["points"][point] = {
            "share": share,
            "recipe": rate(played)["rate"],
            "its runs": len(made),
            "less": apart["difference"],
            "error": apart["error"],
            "doubling": slope,
            "a duel": faster,
            "between": [faster * 2.0**-error, faster * 2.0**error],
            "an hour": faster * quicker if quicker else None,
        }
    return told


def means(change: Path, recipe: Path) -> dict[str, Any]:
    """The means of the change's checkpoints measured, each beside the recipe's over the same
    updates where that is measured too."""
    told: dict[str, Any] = {}
    for at in sorted(change.glob("mean-*")):
        mine, theirs = pairings(at / READING), pairings(recipe / at.name / READING)
        if not mine:
            continue
        told[at.name] = {"share": rate(mine)["rate"]}
        if theirs and recipe != change:
            apart = difference(mine, theirs)
            told[at.name] |= {
                "recipe": rate(theirs)["rate"],
                "less": apart["difference"],
                "error": apart["error"],
            }
    return told


def mean_line(name: str, told: dict[str, Any]) -> str:
    over = " to ".join(f"{int(update):,}" for update in name.split("-")[1:])
    beside = ""
    if "less" in told:
        beside = (
            f", the recipe's {100 * told['recipe']:.1f}"
            f" ({100 * told['less']:+.1f} ± {100 * told['error']:.1f})"
        )
    return f"  the mean of its checkpoints of {over}: {100 * told['share']:.1f}% won{beside}"


def line(point: int, told: dict[str, Any]) -> str:
    hour = f", {told['an hour']:.2f} times an hour" if told["an hour"] else ""
    low, high = told["between"]
    return (
        f"  {point:>6,} updates: {100 * told['share']:.1f}% won, the recipe {100 * told['recipe']:.1f}"
        f" ({100 * told['less']:+.1f} ± {100 * told['error']:.1f}; a doubling is worth "
        f"{100 * told['doubling']:.1f}): it learns {told['a duel']:.2f} times as fast a duel "
        f"({low:.2f} to {high:.2f}){hour}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("changes", nargs="*", help="the changes to read (default: all made)")
    parser.add_argument("--changes-from", type=Path, default=CHANGES)
    parser.add_argument("--runs-from", type=Path, default=CHANGES_RUNS)
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    parser.add_argument("--recipe-run", type=Path, default=RECIPE_RUN)
    parser.add_argument(
        "--pace", type=Path, help="a run of the recipe on the machine the changes were made on"
    )
    parser.add_argument("--beside", help="a change whose own runs are the recipe, as muon")
    parser.add_argument("--seed", type=int, default=2016)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    seed = f"seed-{args.seed}"
    base = args.beside or AGAIN
    made = args.changes or sorted(
        at.name for at in args.changes_from.glob("*") if (at / seed).is_dir() and at.name != base
    )
    again = args.runs_from / base / seed
    paced = args.pace or (again if row_seconds(again) else args.recipe_run)
    beside = [args.recipe, args.changes_from / AGAIN / seed]
    if args.beside:
        first = args.changes_from / args.beside / seed
        others = sorted((args.changes_from / args.beside).glob("seed-*"))
        beside = [first, *(other for other in others if other != first)]
    report = {}
    for name in made:
        recipes = beside if name != base else beside[:1]
        report[name] = told = read(
            args.changes_from / name / seed, args.runs_from / name / seed, recipes, paced
        )
        hour = told["updates an hour"]
        print(f"{name}{f': {hour:,.0f} updates an hour' if hour else ''}")
        for point, points in told["points"].items():
            print(line(point, points))
        told["means"] = means(args.changes_from / name / seed, args.changes_from / base / seed)
        for at, share in told["means"].items():
            print(mean_line(at, share))
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

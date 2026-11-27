"""Champions against a stronger opponent (experiments/commands/stronger-opponent.sh), read by
the mark fixed on 2026-11-27 (experiments/2026-11-27-stronger-opponent.md).

Arm a's champions were trained with batch seven's network held in the other seat, arm b's
with the 128 teachers' wide student held there, on the same opponents and deals. Each is
measured on its deck against each deck of the yardstick, played by that deck's own
champion, by batch seven and by the student, on the same deals for every network.

The reading, against the yardstick decks' own champions: what arm b's deck wins more than
arm a's, deal by deal, each yardstick deck alike, the decks pooled. Arm b is **stronger**
where it wins more by two standard errors, **weaker** where less by two, and the two are
otherwise **not told apart**.

Told beside, without a mark: each deck alone; the same against batch seven and against the
student; arm (c)'s champions (`beside`) against arm a and arm b; each arm's seconds an
update. Standard errors are of the deals; a deck's, of its yardstick decks' means; the
decks pooled, of the decks' means.

    uv run python tools/stronger_opponent_report.py analysis/stronger-opponent \\
        --decks game-0010 ... --yardstick flamvell ... --runs runs/stronger-opponent \\
        --start runs/expanded-pool/batch-seven-mean/3840.pt \\
        --student runs/many-teachers-128/wide/student-mean/4096.pt \\
        --champions runs/cluster-champions --beside runs/champion-held --points 960
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

ERRORS = 2.0
WHO = ("a", "b", "beside")
KINDS = ("champion", "batch-seven", "student")


def score(outcome: str) -> float:
    """A game for the seat it is told of: a draw is half a win."""
    return 1.0 if outcome == "win" else 0.0 if outcome == "loss" else 0.5


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def spread(values: list[float]) -> float:
    """The standard error of the values' mean."""
    middle = mean(values)
    return math.sqrt(
        sum((value - middle) ** 2 for value in values) / (len(values) - 1) / len(values)
    )


def pooled(parts: list[tuple[float, float]]) -> tuple[float, float]:
    """The mean of several means, and its standard error."""
    return (
        sum(value for value, _ in parts) / len(parts),
        math.sqrt(sum(error**2 for _, error in parts)) / len(parts),
    )


def reading(value: float, error: float) -> str:
    if value - ERRORS * error > 0.0:
        return "stronger"
    if value + ERRORS * error < 0.0:
        return "weaker"
    return "not told apart"


class Measures:
    """The games of every measure, each checked to be of the networks it is named for."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.deals: dict[tuple[str, str], tuple[Any, Any]] = {}

    def champion(self, who: str, deck: str) -> Path:
        if who == "beside":
            return self.args.beside / f"{deck}-clusters-mean" / "960.pt"
        return self.args.runs / who / f"{deck}-clusters-mean" / f"{self.args.points}.pt"

    def held(self, kind: str, other: str) -> Path:
        if kind == "champion":
            return self.args.champions / f"{other}-clusters-mean" / "960.pt"
        return self.args.start if kind == "batch-seven" else self.args.student

    def games(self, who: str, deck: str, kind: str, other: str) -> list[float]:
        """The games of WHO's champion of DECK against OTHER played by KIND."""
        path = (
            self.args.out
            / who
            / deck
            / (f"champion.{other}.json" if kind == "champion" else f"{kind}.json")
        )
        found = json.loads(path.read_text(encoding="utf8"))
        records = found["records"]
        if len(records) != 1:
            raise SystemExit(f"{path}: one network measured, not {len(records)}")
        played, held = self.champion(who, deck), self.held(kind, other)
        if Path(records[0]["checkpoint"]).resolve() != played.resolve():
            raise SystemExit(f"{path}: measures {records[0]['checkpoint']}, not {played}")
        if Path(found["opponent_checkpoint"]["path"]).resolve() != held.resolve():
            raise SystemExit(f"{path}: held {found['opponent_checkpoint']['path']}, not {held}")
        case = records[0]["evaluation_suite"].get(f"{deck}-vs-{other}")
        if case is None or "error" in case:
            raise SystemExit(f"{path}: the case {deck}-vs-{other} failed or is missing")
        # Every network measured on the same deals of a deck and an opponent.
        deals = (found.get("seed"), len(case["outcomes"]))
        if self.deals.setdefault((deck, other), deals) != deals:
            raise SystemExit(f"{path}: not the deals the others were measured on")
        return [score(outcome) for outcome in case["outcomes"]]


def compared(
    measures: Measures, one: str, other_one: str, deck: str, kind: str, yardstick: list[str]
) -> tuple[float, float]:
    """What ONE's deck wins more than OTHER_ONE's against KIND, deal by deal, each yardstick
    deck alike."""
    parts = []
    for other in yardstick:
        mine = measures.games(one, deck, kind, other)
        theirs = measures.games(other_one, deck, kind, other)
        parts.append((mean(mine) - mean(theirs), spread([a - b for a, b in zip(mine, theirs)])))
    return pooled(parts)


def rate(measures: Measures, who: str, deck: str, kind: str, yardstick: list[str]) -> float:
    return mean([mean(measures.games(who, deck, kind, other)) for other in yardstick])


def seconds(path: Path) -> float | None:
    """The median seconds an update of a run, from its third update."""
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]
    kept = [float(row["wall_seconds"]) for row in rows[2:] if "wall_seconds" in row]
    return statistics.median(kept) if kept else None


def report(args: argparse.Namespace) -> dict[str, Any]:
    measures = Measures(args)
    decks, yardstick = args.decks, args.yardstick
    result: dict[str, Any] = {"decks": {}}
    for deck in decks:
        told: dict[str, Any] = {
            "rates": {
                who: {kind: rate(measures, who, deck, kind, yardstick) for kind in KINDS}
                for who in WHO
            },
            "b_over_a": {
                kind: compared(measures, "b", "a", deck, kind, yardstick) for kind in KINDS
            },
            "beside_over_a": compared(measures, "beside", "a", deck, "champion", yardstick),
            "beside_over_b": compared(measures, "beside", "b", deck, "champion", yardstick),
            "seconds": {
                arm: seconds(args.runs / arm / f"{deck}-clusters" / "metrics.jsonl")
                for arm in ("a", "b")
            },
        }
        told["reading"] = reading(*told["b_over_a"]["champion"])
        result["decks"][deck] = told
    each = list(result["decks"].values())
    result["pooled"] = {kind: pooled([told["b_over_a"][kind] for told in each]) for kind in KINDS}
    result["reading"] = reading(*result["pooled"]["champion"])
    result["beside_over_a"] = pooled([told["beside_over_a"] for told in each])
    result["beside_over_b"] = pooled([told["beside_over_b"] for told in each])
    return result


def points(value: tuple[float, float]) -> str:
    return f"{100 * value[0]:+.2f} ± {100 * value[1]:.2f}"


def shown(result: dict[str, Any]) -> str:
    pooled_ = result["pooled"]
    lines = [
        (
            "Against the yardstick decks' own champions, arm b (the student held) over arm a "
            f"(batch seven held), the decks pooled: {points(pooled_['champion'])} points: "
            f"**{result['reading']}**."
        ),
        (
            f"Beside: against batch seven {points(pooled_['batch-seven'])}, against the "
            f"student {points(pooled_['student'])}; arm (c)'s champions over arm a "
            f"{points(result['beside_over_a'])} and over arm b "
            f"{points(result['beside_over_b'])}, against the yardstick's champions."
        ),
        (
            "Each deck (b over a against the champions, batch seven, the student; the rates "
            "of a, b and (c) against the champions; seconds an update of a and b):"
        ),
    ]
    for deck, told in result["decks"].items():
        over = told["b_over_a"]
        rates = told["rates"]
        timed = " and ".join(
            "-" if value is None else f"{value:.1f} s" for value in told["seconds"].values()
        )
        lines.append(
            f"  {deck}: {points(over['champion'])} ({told['reading']}); "
            f"{points(over['batch-seven'])}; {points(over['student'])}; "
            + ", ".join(f"{100 * rates[who]['champion']:.1f}%" for who in WHO)
            + f"; {timed}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--decks", nargs="+", required=True)
    parser.add_argument("--yardstick", nargs="+", required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--champions", type=Path, required=True)
    parser.add_argument("--beside", type=Path, required=True)
    parser.add_argument("--points", type=int, default=960)
    args = parser.parse_args()
    result = report(args)
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(shown(result))


if __name__ == "__main__":
    main()

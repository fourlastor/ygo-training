"""Bigger updates' report (experiments/2026-11-17-bigger-updates.md): the reading fixed on
2026-11-17, before anything was built.

    .venv/bin/python tools/bigger_updates_report.py analysis/bigger-updates \\
        --runs runs/bigger-updates --duels 520 --updates 1920

OUT holds the measure of experiments/commands/bigger-updates.sh: `start.json`, and for
each arm, named by its duels an update, a file at its half and at its end, all on the same
deals. Reading 1: the larger arm at its end against the smaller at its end, game by game:
equivalent when no more than half a point under by two standard errors, worse when half a
point under or more by two, otherwise not told apart.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from deck_lists_report import paired
from first_batch_report import cases, games

MARK = -0.005
ERRORS = 2.0


def reading(gap: float, error: float) -> str:
    if gap - ERRORS * error >= MARK:
        return "equivalent"
    if gap + ERRORS * error <= MARK:
        return "worse"
    return "not told apart"


def run_figures(path: Path) -> dict[str, float]:
    """An arm's mean seconds an update, clip fraction and divergence in an update."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]

    def mean(name: str) -> float:
        values = [float(row[name]) for row in rows if name in row]
        return sum(values) / len(values) if values else float("nan")

    return {
        "updates": float(len(rows)),
        "seconds": mean("wall_seconds"),
        "clip": mean("duel_clip_fraction"),
        "divergence": mean("duel_approximate_kl"),
    }


def report(out: Path, runs: Path | None, duels: int, updates: int) -> dict[str, Any]:
    small, large = str(duels), str(2 * duels)
    start = games(cases(out / "start.json"))
    played = {
        (small, "end"): games(cases(out / small / f"{updates}.json")),
        (small, "half"): games(cases(out / small / f"{updates // 2}.json")),
        (large, "end"): games(cases(out / large / f"{updates // 2}.json")),
        (large, "half"): games(cases(out / large / f"{updates // 4}.json")),
    }
    gap, error = paired(played[(large, "end")], played[(small, "end")])
    half = paired(played[(large, "half")], played[(small, "half")])
    found: dict[str, Any] = {
        "small": small,
        "large": large,
        "games": len(start),
        "start": sum(start) / len(start),
        "reading": reading(gap, error),
        "gap": (gap, error),
        "half": half,
        "against start": {
            f"{name} at its {when}": paired(told, start) for (name, when), told in played.items()
        },
    }
    if runs is not None:
        found["runs"] = {
            name: run_figures(runs / f"bigger-updates-{name}" / "metrics.jsonl")
            for name in (small, large)
            if (runs / f"bigger-updates-{name}" / "metrics.jsonl").is_file()
        }
    return found


def shown(found: dict[str, Any]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.2f} ± {pair[1] * 100:.2f}"

    small, large = found["small"], found["large"]
    lines = [
        (
            f"1. A bigger update learns as much for the duels it plays: {found['reading']}. "
            f"`{large}` at its end against `{small}` at its end, game by game over "
            f"{found['games']:,} games: {p(found['gap'])} points."
        ),
        "Beside it:",
        f"  at their halves, `{large}` against `{small}`: {p(found['half'])} points",
        f"  the start wins {found['start']:.1%} of the games, which the arms play against it",
    ]
    for name, pair in found["against start"].items():
        lines.append(f"  `{name}` against the start: {p(pair)} points")
    for name, figures in found.get("runs", {}).items():
        lines.append(
            f"  `{name}`: {figures['updates']:.0f} updates, {figures['seconds']:.1f} s an update, "
            f"clip fraction {figures['clip']:.3f}, divergence in an update "
            f"{figures['divergence']:.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=Path, default=None)
    parser.add_argument("--duels", type=int, default=520)
    parser.add_argument("--updates", type=int, default=1920)
    args = parser.parse_args()
    found = report(args.out, args.runs, args.duels, args.updates)
    print(shown(found))
    (args.out / "report.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

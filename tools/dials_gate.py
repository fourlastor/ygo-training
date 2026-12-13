"""The gates of the long run of both dials (experiments/2026-12-13-both-dials-long-run.md): the
run with both dials beside seed B and, where given, each run with one of them, pairing by pairing
on the same deals (a pairing's case and opponent, as `evaluate-suite` keeps them), the mean over
a suite's pairings and its error from their spread, the suites pooled each alike. Three rules,
each read where its readings are given; those named by --hold hold the run:

  first-control  At its first choice (OUT/POINT: the pilots, batch seven, gen 2's student, gen
                 2's champions and the lists) it is not under seed B by more than twice the error.
  first-dials    At its first choice it is under no run of one dial by more than twice the error.
  drawn          With its answers drawn (OUT/POINT/sampled: the pilots, batch seven, the student
                 and the champions), its cost against seed B is not more than the one-dial runs'
                 costs added by more than twice the error: pairing by pairing, both + (runs - 1) x
                 seed B - the runs of one dial, not under twice its error.

Exit 0 where every rule held by holds, 1 where one fails, which holds the parts queued after it,
2 where a reading is missing. The same reading goes to OUT/gate-POINT.txt of the run with both.
At 4,000 updates the drawn rule holds and the first choice is read beside it; at 8,000, where the
runs of one dial have stopped, the first choice against seed B holds:

    python3 tools/dials_gate.py --point 4000 --hold drawn \\
        --both analysis/gen-3/from-nothing/dials/both/seed-2016 \\
        --dial analysis/gen-3/from-nothing/dials/entropy/seed-2016 \\
        --dial analysis/gen-3/from-nothing/dials/ach/seed-2016 \\
        --control ~/ygo-training/from-nothing/seed-2016
    python3 tools/dials_gate.py --point 8000 --hold first-control \\
        --both analysis/gen-3/from-nothing/dials/both/seed-2016 --control ~/ygo-training/from-nothing/seed-2016
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

FIRST = ("pilots", "batch-seven", "student", "champions", "lists")
DRAWN = ("pilots", "batch-seven", "student", "champions")


class Missing(Exception):
    pass


def rates(path: Path) -> dict[tuple[str, str, str], float]:
    out = {}
    for record in json.loads(path.read_text())["records"]:
        for case, result in record["evaluation_suite"].items():
            for opponent, cell in result["by_opponent"].items():
                if cell["games"]:
                    out[(path.name, case, opponent)] = (cell["wins"] + 0.5 * cell["draws"]) / cell[
                        "games"
                    ]
    return out


def suite(folders: list[Path], name: str) -> list[dict[tuple[str, str, str], float]]:
    """Each folder's rates on a suite: the champions' are the files the first folder holds, each
    of which every folder must hold."""
    if name == "champions":
        files = sorted(path.name for path in folders[0].glob("champion-*.json"))
    else:
        files = [f"{name}.json"]
    if not files:
        raise Missing(f"no champion's measure in {folders[0]}")
    tables = []
    for folder in folders:
        table = {}
        for file in files:
            if not (folder / file).is_file():
                raise Missing(f"{folder / file}")
            table.update(rates(folder / file))
        tables.append(table)
    return tables


def pooled(
    folders: list[Path], weights: list[float], suites: tuple[str, ...]
) -> tuple[float, float, list[str]]:
    """The suites' means each alike, of each pairing's sum of the folders' rates by weight, and
    their error; beside them each suite's own, as text."""
    means, errors, cells = [], [], []
    for name in suites:
        tables = suite(folders, name)
        keys = sorted(set.intersection(*(set(table) for table in tables)))
        values = [sum(w * table[key] for w, table in zip(weights, tables)) for key in keys]
        if len(values) < 2:
            raise Missing(f"{name}: {len(values)} pairings in common")
        mean = sum(values) / len(values)
        error = math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1) / len(values))
        means.append(mean)
        errors.append(error)
        cells.append(f"{name} {100 * mean:+.2f} ± {100 * error:.2f} ({len(values)})")
    return sum(means) / len(means), math.sqrt(sum(e * e for e in errors)) / len(errors), cells


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--point", type=int, default=4000)
    parser.add_argument("--both", type=Path, required=True, help="the run with both dials' OUT")
    parser.add_argument(
        "--dial", type=Path, action="append", default=[], help="a run with one dial's OUT"
    )
    parser.add_argument("--control", type=Path, required=True, help="seed B's OUT")
    parser.add_argument(
        "--hold",
        action="append",
        default=[],
        choices=("first-control", "first-dials", "drawn"),
        help="a rule that holds the run where it fails",
    )
    args = parser.parse_args()
    if not args.hold:
        parser.error("name the rules that hold the run (--hold)")
    if {"first-dials", "drawn"} & set(args.hold) and not args.dial:
        parser.error("the rules first-dials and drawn read the runs of one dial (--dial)")
    point = str(args.point)
    both, dials, control = (
        args.both / point,
        [dial / point for dial in args.dial],
        args.control / point,
    )
    lines, held = [], False

    def say(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    def verdict(rule: str, failed: bool, failing: str, passing: str) -> str:
        nonlocal held
        if rule not in args.hold:
            return f"{failing if failed else passing} (read, does not hold)"
        held |= failed
        return failing if failed else passing

    say(f"The gate at {point} updates (holding: {', '.join(args.hold)}), pairing by pairing on the")
    say("same deals, points of winning chance, the suites each alike (each suite's mean, error and")
    say("pairings beside):")
    try:
        mean, error, cells = pooled([both, control], [1.0, -1.0], FIRST)
        under = mean < -2 * error
        say(
            f"  first-control, at its first choice, both less seed B: {100 * mean:+.2f} ± {100 * error:.2f}"
            f" -> {verdict('first-control', under, 'UNDER it by more than twice the error', 'not under it')}"
            f"   {'; '.join(cells)}"
        )
        for dial in dials:
            mean, error, cells = pooled([both, dial], [1.0, -1.0], FIRST)
            under = mean < -2 * error
            say(
                f"  first-dials, at its first choice, both less {dial.parent.parent.name}:"
                f" {100 * mean:+.2f} ± {100 * error:.2f}"
                f" -> {verdict('first-dials', under, 'UNDER it by more than twice the error', 'not under it')}"
                f"   {'; '.join(cells)}"
            )
        if dials:
            drawn = [folder / "sampled" for folder in (both, *dials, control)]
            mean, error, cells = pooled([drawn[0], drawn[-1]], [1.0, -1.0], DRAWN)
            say(
                f"  drawn, both less seed B: {100 * mean:+.2f} ± {100 * error:.2f}   {'; '.join(cells)}"
            )
            for index, dial in enumerate(dials):
                mean, error, cells = pooled([drawn[1 + index], drawn[-1]], [1.0, -1.0], DRAWN)
                say(
                    f"  drawn, {dial.parent.parent.name} less seed B: {100 * mean:+.2f} ± {100 * error:.2f}"
                    f"   {'; '.join(cells)}"
                )
            weights = [1.0] + [-1.0] * len(dials) + [len(dials) - 1.0]
            mean, error, cells = pooled(drawn, weights, DRAWN)
            over = mean < -2 * error
            say(
                f"  drawn, both's cost beyond the one-dial runs' added: {100 * mean:+.2f} ± {100 * error:.2f}"
                f" -> {verdict('drawn', over, 'MORE than their sum by more than twice the error', 'not more than their sum')}"
                f"   {'; '.join(cells)}"
            )
    except Missing as missing:
        say(f"  a reading is missing: {missing}")
        (args.both / f"gate-{point}.txt").write_text("\n".join(lines) + "\n")
        return 2
    say(
        "The run with both dials goes on."
        if not held
        else "The run with both dials is held: a rule that holds failed."
    )
    (args.both / f"gate-{point}.txt").write_text("\n".join(lines) + "\n")
    return 1 if held else 0


if __name__ == "__main__":
    sys.exit(main())

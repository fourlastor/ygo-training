"""The readings of a batch of Rogue Duelist's decks (experiments/2026-12-08-rogue-duelist-batch.md).

    uv run python tools/rogue_duelist_report.py analysis/rogue-duelist/batch-one \\
        --points 3840,6660 --run batch-one --decks runs/rogue-duelist/batch-one.decks

The directory is what `experiments/commands/rogue-duelist-batch.sh` leaves: `ai/start/DECK.json`
and `ai/network/DECK.json`, batch seven's network and the batch's network at its last point
against their AI, each with each of the decks their game fields (`indexed.txt`) against each of
them on the same deals (tools/outside_duels.py play); `0/learn.json` and `POINT/learn.json`,
each deck the batch trained against batch seven at the lists drawn for it, played by batch
seven and by the batch's network at each point (evaluate-suite).

The readings, fixed on 2026-12-08 before anything was built:

1. Against their AI: the network's share of the games won against their AI, draws as half,
   less batch seven's on the same deals, each deck their game fields taken as ours with its
   games against all of theirs, and those decks alike, with its standard error over them: over
   zero by two standard errors **gains**, under zero by two **loses**, otherwise **not told
   apart**.
2. Their decks learn: the mean over the decks the batch trained of their share against batch
   seven at the last point, less at the start, the deals paired: at least 2 points by two
   standard errors **learns**, at most 1 point by two **does not**, otherwise **not decided**.

Told beside them, without a mark: each network's share against their AI, and by who went
first; the decks their game fields that the batch did not train; the gain at the points before
the last, and its share of the last; the decks that gained most and least; the games their AI
could not finish, left out; the hours of the run's updates.

With `--against`, another batch's directory played on the same deals, and `--against-point`,
its last point, the readings of a twin (experiments/2026-12-11-rogue-duelist-theirs-alone.md),
fixed on 2026-12-11 before anything was built:

3. Against their AI: the network's share less the other's on the same deals, each deck their
   game fields taken as ours and those decks alike, the standard error over them; against
   batch seven, the network's share at its last point less the other's at its own, the deals
   paired. Over zero by two standard errors it **plays better**, under zero by two it **plays
   worse**, otherwise **not told apart**; the decks that differ most and least told beside.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from first_batch_report import cases, games, learns
from fourteen_decks_report import ERRORS
from specialist_distillation_report import spent
from two_decks_report import error, mean, paired

# Reading 2's marks, batch seven's.
LEARNS = 0.02
DOES_NOT = 0.01
NETWORKS = ("start", "network")
# The decks named among those that gained most and least.
NAMED = 5


def against_ai(path: Path) -> tuple[list[float], list[float], int]:
    """Our side's games against their AI in a file, won or not, draws as half: all of them,
    and those our side began; and how many their AI could not finish, left out."""
    played: list[float] = []
    first: list[float] = []
    failed = 0
    for game in json.loads(path.read_text(encoding="utf8"))["games"]:
        if game.get("failed") or game.get("failure"):
            failed += 1
            continue
        ours = 1 - game["outside"]
        won = 0.5 if game["winner"] is None else float(game["winner"] == ours)
        played.append(won)
        # Seat 0 goes first.
        if ours == 0:
            first.append(won)
    return played, first, failed


def gains(gain: float, error_: float) -> str:
    """Reading 1."""
    if gain - ERRORS * error_ > 0:
        return "gains"
    if gain + ERRORS * error_ < 0:
        return "loses"
    return "not told apart"


def ai_reading(directory: Path, trained: set[str]) -> dict[str, Any]:
    fielded = (directory / "indexed.txt").read_text(encoding="utf8").split()
    shares: dict[str, dict[str, float]] = {name: {} for name in NETWORKS}
    first: dict[str, list[float]] = {name: [] for name in NETWORKS}
    failed = {name: 0 for name in NETWORKS}
    for deck in fielded:
        for name in NETWORKS:
            path = directory / "ai" / name / f"{deck}.json"
            if not path.is_file():
                raise SystemExit(f"Missing {path}")
            played, began, lost = against_ai(path)
            shares[name][deck] = mean(played)
            first[name] += began
            failed[name] += lost
    gaps = [shares["network"][deck] - shares["start"][deck] for deck in fielded]
    gain, error_ = mean(gaps), error(gaps)
    each = {deck: shares["network"][deck] - shares["start"][deck] for deck in fielded}
    ranked = sorted(each, key=lambda deck: each[deck])
    return {
        "decks": len(fielded),
        "gain": gain,
        "error": error_,
        "reading": gains(gain, error_),
        "shares": {name: mean(list(shares[name].values())) for name in NETWORKS},
        "first": {name: mean(first[name]) if first[name] else None for name in NETWORKS},
        "failed": failed,
        "untrained": {
            deck: {"start": shares["start"][deck], "network": shares["network"][deck]}
            for deck in fielded
            if deck not in trained
        },
        "most": [(deck, each[deck]) for deck in reversed(ranked[-NAMED:])],
        "least": [(deck, each[deck]) for deck in ranked[:NAMED]],
    }


def learn_reading(directory: Path, points: list[int]) -> dict[str, Any]:
    start = cases(directory / "0" / "learn.json")
    tables = {point: cases(directory / str(point) / "learn.json") for point in points}
    last = points[-1]
    found = {point: paired(games(tables[point]), games(start)) for point in points}
    each = {name: mean(tables[last][name]) - mean(start[name]) for name in start}
    ranked = sorted(each, key=lambda name: each[name])
    return {
        "start": mean(games(start)),
        "gains": found,
        "reading": learns(found[last]["gap"], found[last]["error"], LEARNS, DOES_NOT),
        "of the last": {
            point: found[point]["gap"] / found[last]["gap"] if found[last]["gap"] else None
            for point in points[:-1]
        },
        "most": [(name.split("-vs-")[0], each[name]) for name in reversed(ranked[-NAMED:])],
        "least": [(name.split("-vs-")[0], each[name]) for name in ranked[:NAMED]],
    }


def better(gain: float, error_: float) -> str:
    """Reading 3's marks."""
    if gain - ERRORS * error_ > 0:
        return "plays better"
    if gain + ERRORS * error_ < 0:
        return "plays worse"
    return "not told apart"


def compared(directory: Path, point: int, other: Path, other_point: int) -> dict[str, Any]:
    """Reading 3: the network against another batch's, on the same deals."""
    fielded = (directory / "indexed.txt").read_text(encoding="utf8").split()
    if (other / "indexed.txt").read_text(encoding="utf8").split() != fielded:
        raise SystemExit(f"{other} played other decks against their AI")
    each = {}
    for deck in fielded:
        ours, _, _ = against_ai(directory / "ai" / "network" / f"{deck}.json")
        theirs, _, _ = against_ai(other / "ai" / "network" / f"{deck}.json")
        each[deck] = mean(ours) - mean(theirs)
    gaps = list(each.values())
    ranked = sorted(each, key=lambda deck: each[deck])
    ours_learned = cases(directory / str(point) / "learn.json")
    theirs_learned = cases(other / str(other_point) / "learn.json")
    if sorted(ours_learned) != sorted(theirs_learned):
        raise SystemExit(f"{other} was measured against batch seven on another suite")
    learned = paired(games(ours_learned), games(theirs_learned))
    return {
        "other": other.name,
        "point": other_point,
        "against their AI": {
            "gain": mean(gaps),
            "error": error(gaps),
            "reading": better(mean(gaps), error(gaps)),
            "most": [(deck, each[deck]) for deck in reversed(ranked[-NAMED:])],
            "least": [(deck, each[deck]) for deck in ranked[:NAMED]],
        },
        "against batch seven": {
            "gain": learned["gap"],
            "error": learned["error"],
            "reading": better(learned["gap"], learned["error"]),
        },
    }


def report(
    directory: Path,
    points: list[int],
    run: str,
    trained: set[str],
    against: tuple[Path, int] | None = None,
) -> dict[str, Any]:
    found = {
        "against their AI": ai_reading(directory, trained),
        "learn": learn_reading(directory, points),
        "hours": spent(directory, run),
    }
    if against is not None:
        found["against"] = compared(directory, points[-1], *against)
    return found


def points_(value: float) -> str:
    return f"{100 * value:+.1f}"


def shown(found: dict[str, Any], points: list[int]) -> str:
    ai, learned = found["against their AI"], found["learn"]
    last = points[-1]
    lines = [
        (
            f"1. Against their AI: {ai['reading']}, {points_(ai['gain'])} ±"
            f" {100 * ai['error']:.1f} points over batch seven, the {ai['decks']} decks their"
            " game fields alike."
        ),
        (
            f"2. Their decks learn: {learned['reading']},"
            f" {points_(learned['gains'][last]['gap'])} ±"
            f" {100 * learned['gains'][last]['error']:.1f} points against batch seven at"
            f" {last:,} updates, the deals paired."
        ),
    ]
    against = compared_shown(found["against"], last) if "against" in found else []
    lines += against[:1]
    lines += [
        "Told beside:",
        (
            f"  Against their AI, the share won: batch seven {ai['shares']['start']:.1%}, the"
            f" network {ai['shares']['network']:.1%}; where our side began, batch seven"
            f" {ai['first']['start']:.1%}, the network {ai['first']['network']:.1%}."
        ),
        (
            f"  Games their AI could not finish, left out: batch seven {ai['failed']['start']},"
            f" the network {ai['failed']['network']}."
        ),
    ]
    for deck, told in ai["untrained"].items():
        lines.append(
            f"  {deck}, not trained (it names a card): batch seven {told['start']:.1%},"
            f" the network {told['network']:.1%} against their AI."
        )
    lines.append(
        "  Against their AI, most: "
        + ", ".join(f"{deck} {points_(gain)}" for deck, gain in ai["most"])
        + "; least: "
        + ", ".join(f"{deck} {points_(gain)}" for deck, gain in ai["least"])
    )
    lines.append(f"  Against batch seven, batch seven itself at the start: {learned['start']:.1%}.")
    for point in points[:-1]:
        gap = learned["gains"][point]
        share = learned["of the last"][point]
        lines.append(
            f"  At {point:,} updates: {points_(gap['gap'])} ± {100 * gap['error']:.1f} points"
            + (f", {share:.0%} of the last point's gain." if share is not None else ".")
        )
    lines.append(
        "  Against batch seven, most: "
        + ", ".join(f"{deck} {points_(gain)}" for deck, gain in learned["most"])
        + "; least: "
        + ", ".join(f"{deck} {points_(gain)}" for deck, gain in learned["least"])
    )
    hours = found["hours"]
    lines.append(f"  The run's updates: {'not measured' if hours is None else f'{hours:.1f} h'}.")
    lines += against[1:]
    return "\n".join(lines)


def compared_shown(against: dict[str, Any], last: int) -> list[str]:
    ai, learned = against["against their AI"], against["against batch seven"]
    other = f"{against['other']} at {against['point']:,}"
    return [
        (
            f"3. Against {other}: against their AI, {ai['reading']}, {points_(ai['gain'])} ±"
            f" {100 * ai['error']:.1f} points, the decks alike; against batch seven,"
            f" {learned['reading']}, {points_(learned['gain'])} ±"
            f" {100 * learned['error']:.1f} points at {last:,} updates, the deals paired."
        ),
        (
            f"  Against their AI over {other}, most: "
            + ", ".join(f"{deck} {points_(gain)}" for deck, gain in ai["most"])
            + "; least: "
            + ", ".join(f"{deck} {points_(gain)}" for deck, gain in ai["least"])
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--points", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--decks", type=Path, required=True, help="the run's trained decks")
    parser.add_argument(
        "--against", type=Path, help="another batch's directory, played on the same deals"
    )
    parser.add_argument("--against-point", type=int, help="its last point")
    args = parser.parse_args()
    if (args.against is None) != (args.against_point is None):
        parser.error("--against and --against-point go together")
    points = [int(point) for point in args.points.split(",")]
    trained = {
        line for line in args.decks.read_text(encoding="utf8").split() if line.startswith("rd-")
    }
    against = None if args.against is None else (args.against, args.against_point)
    found = report(args.directory, points, args.run, trained, against)
    (args.directory / "report.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf8")
    print(shown(found, points))


if __name__ == "__main__":
    main()

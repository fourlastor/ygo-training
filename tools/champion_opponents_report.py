"""Whether a champion plays the other seat better or worse than the network it began from
(experiments/2026-11-26-champion-other-seat.md, its first reading), read.

    uv run python tools/champion_opponents_report.py data/deck-clusters/batch-seven.json \
        analysis/many-teachers/champions analysis/champion-opponents --decks DECK ... \
        --check DECK

Each deck's champion on its deck's suite with itself in the other seat (OUT/DECK/itself.json,
experiments/commands/champion-opponents.sh) and with the start there
(CHAMPIONS/DECK/clusters-960.json), on the same deals, each at its first choice: what the
champion's deck wins more against itself than against the start, each cluster of the pool
alike, and its standard error over the opponents (tools/deck_clusters.py); the decks
pooled. The champion plays the other seat **worse** than the start where its deck wins
more against it by two standard errors, **better** where less by two, and the two are
**not told apart** otherwise. Beside it, without a mark: each deck alone, the champion's own
gain over the start on its deck, and whether CHECK's measure against the start, played
again (OUT/CHECK/start-again.json), is the same game for game.

The second reading, where its measures are made: the champion's deck at its first choice
as before, and in the other seat the champion and the start each drawing its answers as a
network draws in the games it trains on (OUT/DECK/itself-drawn.json, start-drawn.json).
The champion drawing against the start at its first choice, the opponent of a champion
made against it held: **better** or **worse** by the same marks. The champion drawing
against the start drawing, the opponent a champion trains against at the end of its run
and at its beginning: it grows **stronger** over the run where the deck wins less against
the champion drawing by two standard errors, **weaker** where more by two, and the two are
**not told apart** otherwise. Beside it, without a mark: what drawing costs each network
in the other seat, and each deck alone.

The third reading, where its measures are made: the start playing the deck at its first
choice and the champion the other seat (OUT/DECK/start-against-champion.json), against the
start playing both (CHAMPIONS/DECK/start.json), on the same deals. The champion plays the
other seat **better in general** where the start's deck wins less against it by two
standard errors, **worse in general** where more by two; otherwise the two are **not told
apart**, and what it plays better against its own deck is counterplay to that deck's play.
Beside it: how much of the first reading's difference that keeps, and each deck alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import ERRORS, gain, games_of, pooled, shares


def reading(value: float, error: float) -> str:
    if value - ERRORS * error > 0.0:
        return "worse"
    if value + ERRORS * error < 0.0:
        return "better"
    return "not told apart"


# The second reading's measures, each deck's.
DRAWN = ("itself-drawn", "start-drawn")
# What the second reading's second mark says of the opponent over the run.
GROWS = {"better": "stronger", "worse": "weaker", "not told apart": "not told apart"}


def drawn_report(
    found: dict[str, Any], champions: Path, out: Path, decks: list[str]
) -> dict[str, Any] | None:
    """The second reading, where every deck's measures of it are made."""
    if not all((out / deck / f"{name}.json").is_file() for deck in decks for name in DRAWN):
        return None
    clusters, held = found["clusters"], set(found["held"])
    told: dict[str, Any] = {"decks": {}}
    parts: dict[str, list[tuple[float, float]]] = {
        "against_first": [],
        "over_the_run": [],
        "drawing_itself": [],
        "drawing_start": [],
    }
    for deck in decks:
        start = shares(champions / deck / "start.json")
        against_start = shares(champions / deck / "clusters-960.json")
        itself = shares(out / deck / "itself.json")
        itself_drawn = shares(out / deck / "itself-drawn.json")
        start_drawn = shares(out / deck / "start-drawn.json")
        met = [o for o in start if o not in held]
        made = {
            "against_first": gain(itself_drawn, against_start, clusters, met, True),
            "over_the_run": gain(itself_drawn, start_drawn, clusters, met, True),
            "drawing_itself": gain(itself_drawn, itself, clusters, met, True),
            "drawing_start": gain(start_drawn, against_start, clusters, met, True),
        }
        told["decks"][deck] = made
        for name, value in made.items():
            parts[name].append(value)
    for name, values in parts.items():
        told[name] = pooled(values)
    told["reading against_first"] = reading(*told["against_first"])
    told["reading over_the_run"] = GROWS[reading(*told["over_the_run"])]
    return told


# The third reading's marks, of the champion's play of the other seat in general.
GENERAL = {"better": "better in general", "worse": "worse in general"}


def general_report(
    found: dict[str, Any], champions: Path, out: Path, decks: list[str]
) -> dict[str, Any] | None:
    """The third reading, where every deck's measure of it is made."""
    name = "start-against-champion"
    if not all((out / deck / f"{name}.json").is_file() for deck in decks):
        return None
    clusters, held = found["clusters"], set(found["held"])
    told: dict[str, Any] = {"decks": {}}
    gaps = []
    for deck in decks:
        start = shares(champions / deck / "start.json")
        met = [o for o in start if o not in held]
        gap = gain(shares(out / deck / f"{name}.json"), start, clusters, met, True)
        told["decks"][deck] = gap
        gaps.append(gap)
    told["pooled"] = pooled(gaps)
    told["reading"] = GENERAL.get(reading(*told["pooled"]), "not told apart")
    return told


def report(
    found: dict[str, Any], champions: Path, out: Path, decks: list[str], check: str | None
) -> dict[str, Any]:
    clusters, held = found["clusters"], set(found["held"])
    result: dict[str, Any] = {"decks": {}}
    gaps, gains = [], []
    for deck in decks:
        start = shares(champions / deck / "start.json")
        against_start = shares(champions / deck / "clusters-960.json")
        itself = shares(out / deck / "itself.json")
        met = [o for o in start if o not in held]
        gap = gain(itself, against_start, clusters, met, True)
        own = gain(against_start, start, clusters, met, True)
        result["decks"][deck] = {"gap": gap, "gain": own, "reading": reading(*gap)}
        gaps.append(gap)
        gains.append(own)
    result["pooled"] = pooled(gaps)
    result["gain"] = pooled(gains)
    result["reading"] = reading(*result["pooled"])
    again = None if check is None else out / check / "start-again.json"
    if again is not None and again.is_file():
        result["check"] = {
            "deck": check,
            "same": games_of(again) == games_of(champions / check / "clusters-960.json"),
        }
    drawn = drawn_report(found, champions, out, decks)
    if drawn is not None:
        result["drawn"] = drawn
    general = general_report(found, champions, out, decks)
    if general is not None:
        general["keeps"] = (
            general["pooled"][0] / result["pooled"][0] if result["pooled"][0] else 0.0
        )
        result["general"] = general
    return result


def points(value: tuple[float, float]) -> str:
    return f"{100 * value[0]:+.2f} ± {100 * value[1]:.2f}"


def shown(result: dict[str, Any]) -> str:
    lines = [
        f"The champion in the other seat against the start there: its deck wins "
        f"{points(result['pooled'])} points more against itself, the decks pooled: the "
        f"champion plays the other seat {result['reading']}"
        + ("" if result["reading"] == "not told apart" else " than the start")
        + ".",
        f"Its own gain over the start on its deck, beside it: {points(result['gain'])} points.",
        "Each deck (against itself less against the start; its own gain):",
    ]
    for deck, told in result["decks"].items():
        lines.append(f"  {deck}: {points(told['gap'])} ({told['reading']}); {points(told['gain'])}")
    check = result.get("check")
    if check is not None:
        lines.append(
            f"{check['deck']}'s measure against the start played again: "
            + ("the same game for game." if check["same"] else "NOT the same games.")
        )
    drawn = result.get("drawn")
    if drawn is not None:
        against = drawn["reading against_first"]
        grows = drawn["reading over_the_run"]
        lines.append(
            "Second reading, the other seat drawing its answers as in the games a champion "
            "trains on:"
        )
        lines.append(
            f"  The champion drawing against the start at its first choice: its deck wins "
            f"{points(drawn['against_first'])} points more against it: the champion drawing "
            f"plays the other seat {against}"
            + ("" if against == "not told apart" else " than the start at its first choice")
            + "."
        )
        lines.append(
            f"  The champion drawing against the start drawing: its deck wins "
            f"{points(drawn['over_the_run'])} points more against the champion: "
            + (
                "not told apart."
                if grows == "not told apart"
                else f"over its run the opponent it trains against grows {grows}."
            )
        )
        lines.append(
            f"  Beside it, what drawing costs in the other seat: the champion "
            f"{points(drawn['drawing_itself'])} points, the start "
            f"{points(drawn['drawing_start'])}."
        )
        lines.append(
            "  Each deck (the champion drawing less the start's first choice; less the start "
            "drawing; drawing's cost to the champion; to the start):"
        )
        for deck, made in drawn["decks"].items():
            lines.append(
                f"    {deck}: {points(made['against_first'])}; {points(made['over_the_run'])}; "
                f"{points(made['drawing_itself'])}; {points(made['drawing_start'])}"
            )
    general = result.get("general")
    if general is not None:
        lines.append(
            f"Third reading, the start playing the deck and the champion the other seat, "
            f"against the start in both: the start's deck wins {points(general['pooled'])} "
            f"points more against the champion: "
            + (
                "not told apart, what the champion plays better against its own deck is "
                "counterplay to that deck's play."
                if general["reading"] == "not told apart"
                else f"the champion plays the other seat {general['reading']}."
            )
        )
        lines.append(
            f"  Beside it: {general['keeps']:.2f} of the first reading's difference; each deck: "
            + "; ".join(f"{deck} {points(gap)}" for deck, gap in general["decks"].items())
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clusters", type=Path)
    parser.add_argument("champions", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--decks", nargs="+", required=True)
    parser.add_argument("--check")
    args = parser.parse_args()
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    result = report(found, args.champions, args.out, args.decks, args.check)
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(shown(result))


if __name__ == "__main__":
    main()

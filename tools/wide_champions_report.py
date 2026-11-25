"""Champions twice as wide (experiments/2026-11-25-wide-champions.md), read.

    uv run python tools/wide_champions_report.py \
        data/deck-clusters/batch-seven-wide-champions.json analysis/wide-champions

Each deck's champion made twice as wide, against the champion of the same recipe at the
network's width, on the same deals of the deck's suite against batch seven's network
(OUT/standard/DECK and OUT/wide/DECK, as experiments/commands/wide-champions.sh measures
them): what the wide one wins over the standard one at the last point, each cluster of
the pool alike, as a champion's gain is read (tools/deck_clusters.py), its standard error
over the opponents; the decks pooled. Width pays where it is a point or more by two
standard errors, does not where it is half a point or less by two, and is not told apart
otherwise. Beside it, without a mark: each deck alone, each width's gain over the start at
each point, the wide one over the standard one at the first point, and what doubling the
updates adds at each width, from the first point to the last.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import ERRORS, gain, pooled, shares

PAYS, DOES_NOT = 0.01, 0.005
WIDTHS = ("standard", "wide")


def reading(value: float, error: float) -> str:
    if value - ERRORS * error >= PAYS:
        return "pays"
    if value + ERRORS * error <= DOES_NOT:
        return "does not pay"
    return "not told apart"


def read(found: dict[str, Any], directory: Path, points: list[int]) -> dict[str, Any]:
    """Each deck's measures and the decks pooled, as (value, standard error) in shares."""
    clusters, held = found["clusters"], set(found["held"])
    first, last = points[0], points[-1]
    decks: dict[str, dict[str, tuple[float, float]]] = {}
    for deck in found["test"]:
        start = shares(directory / "standard" / deck / "start.json")
        met = [o for o in start if o not in held]
        measured = {
            (width, point): shares(directory / width / deck / f"clusters-{point}.json")
            for width in WIDTHS
            for point in points
        }
        told = {
            "wide over standard": gain(
                measured["wide", last], measured["standard", last], clusters, met, True
            ),
            f"wide over standard at {first}": gain(
                measured["wide", first], measured["standard", first], clusters, met, True
            ),
        }
        for width in WIDTHS:
            for point in points:
                told[f"{width} {point}"] = gain(measured[width, point], start, clusters, met, True)
            told[f"{width} doubling"] = gain(
                measured[width, last], measured[width, first], clusters, met, True
            )
        decks[deck] = told
    names = list(next(iter(decks.values())))
    together = {name: pooled([told[name] for told in decks.values()]) for name in names}
    value, error = together["wide over standard"]
    return {
        "points": points,
        "reading": (reading(value, error), value, error),
        "pooled": together,
        "decks": decks,
    }


def shown(result: dict[str, Any]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.2f} ± {pair[1] * 100:.2f}"

    first, last = result["points"][0], result["points"][-1]
    told, together = result["reading"], result["pooled"]
    lines = [
        (
            f"Champions twice as wide, the {len(result['decks'])} decks pooled, each cluster "
            "of the pool alike (points):"
        ),
        (
            f"Width pays for a deck's champion: {told[0]}, the wide champion "
            f"{p(told[1:3])} over the standard one at {last} updates (pays at +1.00, does not "
            "at +0.50, by two standard errors)."
        ),
        "Beside it:",
        f"  the wide over the standard at {first}: {p(together[f'wide over standard at {first}'])}",
    ]
    for width in WIDTHS:
        parts = "; ".join(
            f"at {point} {p(together[f'{width} {point}'])}" for point in result["points"]
        )
        lines.append(f"  {width} over the start: {parts}")
    for width in WIDTHS:
        lines.append(
            f"  {width}: doubling from {first} to {last} adds {p(together[f'{width} doubling'])}"
        )
    lines.append(
        f"Each deck, points: over the start at {first} and {last}, standard / wide; "
        f"the wide over the standard at {last}:"
    )
    for deck, parts in result["decks"].items():
        widths = " / ".join(
            ", ".join(p(parts[f"{width} {point}"]) for point in (first, last)) for width in WIDTHS
        )
        lines.append(f"  {deck}: {widths}; {p(parts['wide over standard'])}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clusters", type=Path, help="the decks' clusters file, its test the decks")
    parser.add_argument(
        "directory", type=Path, help="OUT of experiments/commands/wide-champions.sh"
    )
    parser.add_argument("--points", type=int, nargs="+", default=[480, 960])
    parser.add_argument("--output", type=Path, help="the result as JSON, beside what is printed")
    args = parser.parse_args()
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    result = read(found, args.directory, sorted(args.points))
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
    print(shown(result))


if __name__ == "__main__":
    main()

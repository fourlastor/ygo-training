"""Distillation on the teachers' duels, read
(experiments/2026-12-01-teacher-driven-distillation.md): each arm against the
control, the student of sixteen teachers distilled on its own duels, and the
arms against each other, paired deck by deck on the same deals.

    uv run python tools/teacher_driven_report.py data/deck-clusters/batch-seven.json \\
        data/deck-clusters/batch-seven-teachers.json analysis/many-teachers/champions \\
        analysis/many-teachers/student analysis/teacher-driven --arms first drawn \\
        --points 256 512

For each point and each arm (OUT/ARM, as experiments/commands/teacher-driven.sh makes
it): on the sixteen decks, its gain over the start and the share of the champions'
gains, the sixteen pooled, as the control's report tells them
(`tools/deck_clusters.py distilled-report`); its gain less the control's, each deck's
opponents paired on the same deals, each cluster alike (`deck_clusters.gain`), the
sixteen pooled; on the rest of the pool, its gain over the start and less the
control's. Then the arm that draws less the arm that takes its first choice, the
same way. The readings fixed before it ran, at the last point and told beside at the
others: an arm **keeps more** than what it is set against where its gain is over by
two standard errors, **keeps less** where under by two, otherwise **not told apart**;
the rest of the pool **holds** where no more than half a point under the start by two
standard errors, **slides** where half a point under or more by two.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import ERRORS, gain, pooled, shares, slides_reading

Pair = tuple[float, float]


def reading(value: Pair) -> str:
    mean, error = value
    if mean - ERRORS * error > 0.0:
        return "keeps more"
    if mean + ERRORS * error < 0.0:
        return "keeps less"
    return "not told apart"


def taught(teachers: dict[str, Any]) -> list[tuple[int, str]]:
    """The test decks of the teachers' clusters and each one's cluster."""
    return [(int(teachers["clusters"][deck]), deck) for deck in teachers["test"]]


def measured_at(
    found: dict[str, Any],
    decks: list[tuple[int, str]],
    measured: Path,
    ours: Path,
    theirs: Path | None,
    name: str,
) -> dict[str, Any]:
    """``ours`` (a student's measures, as `champions-distilled.sh` keeps them) at
    ``name``: its gains and the champions' on the taught decks, and the rest; and
    where ``theirs`` is given, its gain less theirs, paired deck by deck."""
    clusters, held = found["clusters"], set(found["held"])
    gains, champions, against, decks_told = [], [], [], {}
    for cluster, deck in decks:
        start = shares(measured / deck / "start.json")
        met = [o for o in start if o not in held]
        mine = shares(ours / f"cluster-{cluster}" / deck / f"{name}.json")
        told: dict[str, Any] = {
            "gain": gain(mine, start, clusters, met, True),
            "champion": gain(
                shares(measured / deck / "clusters-960.json"), start, clusters, met, True
            ),
        }
        gains.append(told["gain"])
        champions.append(told["champion"])
        if theirs is not None:
            other = shares(theirs / f"cluster-{cluster}" / deck / f"{name}.json")
            told["against"] = gain(mine, other, clusters, met, True)
            against.append(told["against"])
        decks_told[deck] = told
    rest, rest_against = [], []
    for place in sorted((ours / "others").glob("*")):
        mine_path, start_path = place / f"{name}.json", place / "start.json"
        if not (mine_path.is_file() and start_path.is_file()):
            continue
        start, mine = shares(start_path), shares(mine_path)
        met = [o for o in start if o not in held]
        rest.append(gain(mine, start, clusters, met, True))
        if theirs is not None:
            other_path = theirs / "others" / place.name / f"{name}.json"
            if other_path.is_file():
                rest_against.append(gain(mine, shares(other_path), clusters, met, True))
    result: dict[str, Any] = {
        "gain": pooled(gains),
        "champions": pooled(champions),
        "decks": decks_told,
    }
    result["share"] = result["gain"][0] / result["champions"][0]
    if against:
        result["against"] = pooled(against)
        result["reading"] = reading(result["against"])
    if rest:
        result["rest"] = pooled(rest)
        result["rest reading"] = slides_reading(*result["rest"])
    if rest_against:
        result["rest against"] = pooled(rest_against)
    return result


def report(
    found: dict[str, Any],
    teachers: dict[str, Any],
    measured: Path,
    control: Path,
    out: Path,
    arms: list[str],
    points: list[int],
) -> dict[str, Any]:
    decks = taught(teachers)
    result: dict[str, Any] = {"points": {}, "last": max(points)}
    for point in points:
        name = f"student-{point}"
        told: dict[str, Any] = {
            "control": measured_at(found, decks, measured, control, None, name),
            "arms": {
                arm: measured_at(found, decks, measured, out / arm, control, name) for arm in arms
            },
        }
        if {"first", "drawn"} <= set(arms):
            told["drawn against first"] = measured_at(
                found, decks, measured, out / "drawn", out / "first", name
            )
        result["points"][point] = told
    return result


def points_shown(value: Pair) -> str:
    return f"{100 * value[0]:+.2f} ± {100 * value[1]:.2f}"


def shown(result: dict[str, Any]) -> str:
    lines = []
    last = result["last"]
    for point, told in sorted(result["points"].items()):
        mark = "the readings" if point == last else "told beside"
        control = told["control"]
        lines.append(
            f"At {point} updates ({mark}): the control keeps {control['share']:.3f} of the "
            f"champions' gains ({points_shown(control['gain'])} of "
            f"{points_shown(control['champions'])} points), the rest "
            f"{points_shown(control['rest'])} against the start."
        )
        for arm, entry in told["arms"].items():
            lines.append(
                f"  {arm}: keeps {entry['share']:.3f} ({points_shown(entry['gain'])} points); "
                f"against the control {points_shown(entry['against'])} points: "
                f"{entry['reading']}; the rest {points_shown(entry['rest'])} against the start "
                f"({entry['rest reading']}), {points_shown(entry['rest against'])} against the "
                "control"
            )
        if "drawn against first" in told:
            entry = told["drawn against first"]
            lines.append(
                f"  drawn against first: {points_shown(entry['against'])} points: "
                f"{entry['reading'].replace('keeps', 'drawing keeps')}; the rest "
                f"{points_shown(entry['rest against'])}"
            )
        lines.append("  Each deck, its gain against the control (first; drawn):")
        for deck in told["control"]["decks"]:
            parts = [
                points_shown(entry["decks"][deck]["against"]) for entry in told["arms"].values()
            ]
            lines.append(f"    {deck}: {'; '.join(parts)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("clusters", type=Path)
    parser.add_argument("teachers", type=Path)
    parser.add_argument("measured", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", nargs="+", default=["first", "drawn"])
    parser.add_argument("--points", nargs="+", type=int, default=[256, 512])
    args = parser.parse_args()
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    teachers = json.loads(args.teachers.read_text(encoding="utf8"))
    result = report(found, teachers, args.measured, args.control, args.out, args.arms, args.points)
    (args.out / "report.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    print(shown(result))


if __name__ == "__main__":
    main()

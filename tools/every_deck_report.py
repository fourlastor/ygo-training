"""The distillation of every deck, read (experiments/2026-11-17-champions-distilled.md, its
design of 2026-12-09): one student, `37m`, taught by the champions of the 512 decks that
take a learner's seat, measured on a quarter of the games
(experiments/2026-12-02-student-measure-budget.md).

    uv run python tools/every_deck_report.py data/deck-clusters/batch-seven-teachers-512.json \\
        analysis/gen2-students-512/before analysis/gen2-students-512/37m \\
        --record analysis/gen2-students-256-record/37m \\
        --record-teachers data/deck-clusters/batch-seven-teachers-256.json \\
        --points 4096 8192 --runs runs/gen2-students-512/37m \\
        --output analysis/gen2-students-512/report.json

TEACHERS is the teachers' file (its test decks the taught decks), BEFORE the champions'
measures (cluster-CLUSTER/DECK/start.json and single.json, sixteen games against each deck
met) and OUT the student's as experiments/commands/teachers-512.sh makes them
(cluster-CLUSTER/DECK/student-POINT.json, four games against each deck met, the first four
of BEFORE's deals; held/DECK/start.json and student-POINT.json, each deck held out in the
learner's seat). RECORD holds `37m-record`'s measures at RECORD_POINT updates, sixteen
games, the 256 students' (RECORD_TEACHERS' decks); a measure is read on the deals of the
fewest games of those it is set against (`deck_clusters.shares`).

The readings, at the last of POINTS, told beside at the others:
1. *The student*: the taught decks pooled, each deck's opponents each cluster alike, its gain
   over batch seven's network less three quarters of the champions' (**keeps it** where over
   nothing by two standard errors) and less half of it (**does not** where under nothing by
   two); otherwise not told apart.
2. *Twice the decks*: on RECORD_TEACHERS' decks, the student less `37m-record`, paired by
   deal: **keeps more** where over by two standard errors, **keeps less** where under by
   two, otherwise not told apart; told in points and in the share of the champions' gains.
3. *The length*: the student at the last point less itself at the first, the taught decks
   pooled: **still rises** where over by two standard errors, **falls** where under by two,
   otherwise not told apart.
Told beside: by cluster, the share kept; the decks held out, the student's gain over batch
seven's network on decks no network was trained on; over the updates
(RUNS/student/metrics.jsonl), the divergence from the teachers, the seconds an update and
the hours. A reading nearer one of its marks than a quarter of a point is told as one to be
measured longer, up to the full sixteen games of its decks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import (
    ERRORS,
    KEEPS,
    LOSES,
    fewest,
    gain,
    keeps_reading,
    kept,
    pooled,
    shares,
)

Pair = tuple[float, float]
# A reading nearer a mark than this is measured longer (a quarter of a point).
NEAR = 0.0025


def taught(teachers: dict[str, Any]) -> list[tuple[int, str]]:
    """The taught decks, each with its cluster."""
    return [(int(teachers["clusters"][deck]), deck) for deck in teachers["test"]]


def compared(value: Pair, over: str, under: str) -> str:
    mean, error = value
    if mean - ERRORS * error > 0.0:
        return over
    if mean + ERRORS * error < 0.0:
        return under
    return "not told apart"


def student_at(
    found: dict[str, Any], decks: list[tuple[int, str]], before: Path, out: Path, point: int
) -> dict[str, Any]:
    """Reading 1 at ``point``, the share kept by cluster, and the decks held out."""
    clusters, held = found["clusters"], set(found["held"])
    gains, champions, keeps, loses = [], [], [], []
    by_cluster: dict[int, dict[str, list[Pair]]] = {}
    for cluster, deck in decks:
        ours = shares(out / f"cluster-{cluster}" / deck / f"student-{point}.json")
        cut = fewest(ours, held)
        place = before / f"cluster-{cluster}" / deck
        start, champion = shares(place / "start.json", cut), shares(place / "single.json", cut)
        met = [o for o in start if o not in held]
        gains.append(gain(ours, start, clusters, met, True))
        champions.append(gain(champion, start, clusters, met, True))
        keeps.append(kept(ours, champion, start, clusters, met, KEEPS))
        loses.append(kept(ours, champion, start, clusters, met, LOSES))
        told = by_cluster.setdefault(cluster, {"gain": [], "champion": []})
        told["gain"].append(gains[-1])
        told["champion"].append(champions[-1])
    result: dict[str, Any] = {
        "decks": len(gains),
        "gain": pooled(gains),
        "champions": pooled(champions),
        "keeps": pooled(keeps),
        "loses": pooled(loses),
    }
    result["share"] = result["gain"][0] / result["champions"][0]
    result["reading 1"] = keeps_reading(result["keeps"], result["loses"])
    result["clusters"] = {
        cluster: pooled(told["gain"])[0] / pooled(told["champion"])[0]
        for cluster, told in sorted(by_cluster.items())
    }
    unseen = []
    for place in sorted((out / "held").glob("*")):
        ours_path, start_path = place / f"student-{point}.json", place / "start.json"
        if ours_path.is_file() and start_path.is_file():
            ours, start = shares(ours_path), shares(start_path)
            met = [o for o in start if o not in held]
            unseen.append(gain(ours, start, clusters, met, True))
    if unseen:
        result["held"] = pooled(unseen)
        result["held decks"] = len(unseen)
    return result


def against_record(
    found: dict[str, Any],
    decks: list[tuple[int, str]],
    before: Path,
    out: Path,
    point: int,
    record: Path,
    record_point: int,
) -> dict[str, Any]:
    """Reading 2 at ``point``: the student less `37m-record` on its decks, on the same
    deals, in points and in the share of the champions' gains."""
    clusters, held = found["clusters"], set(found["held"])
    gaps, champions, theirs_gains = [], [], []
    for cluster, deck in decks:
        name = Path(f"cluster-{cluster}") / deck
        ours = shares(out / name / f"student-{point}.json")
        theirs_path = record / name / f"student-{record_point}.json"
        cut = min(fewest(ours, held), fewest(shares(theirs_path), held))
        ours, theirs = shares(out / name / f"student-{point}.json", cut), shares(theirs_path, cut)
        start = shares(before / name / "start.json", cut)
        champion = shares(before / name / "single.json", cut)
        met = [o for o in start if o not in held]
        gaps.append(gain(ours, theirs, clusters, met, True))
        champions.append(gain(champion, start, clusters, met, True))
        theirs_gains.append(gain(theirs, start, clusters, met, True))
    gap, champion = pooled(gaps), pooled(champions)
    return {
        "decks": len(gaps),
        "points": gap,
        "share": (gap[0] / champion[0], gap[1] / champion[0]),
        "record share": pooled(theirs_gains)[0] / champion[0],
        "reading 2": compared(gap, "keeps more", "keeps less"),
    }


def rise(
    found: dict[str, Any], decks: list[tuple[int, str]], out: Path, first: int, last: int
) -> dict[str, Any]:
    """Reading 3: the student at ``last`` less itself at ``first``, on the same deals."""
    clusters, held = found["clusters"], set(found["held"])
    gaps = []
    for cluster, deck in decks:
        place = out / f"cluster-{cluster}" / deck
        late_path, early_path = place / f"student-{last}.json", place / f"student-{first}.json"
        cut = min(fewest(shares(late_path), held), fewest(shares(early_path), held))
        late, early = shares(late_path, cut), shares(early_path, cut)
        met = [o for o in late if o not in held]
        gaps.append(gain(late, early, clusters, met, True))
    gap = pooled(gaps)
    return {"points": gap, "reading 3": compared(gap, "still rises", "falls")}


def over_updates(runs: Path | None) -> dict[str, Any]:
    """The divergence from the teachers over the first and last 64 updates, the seconds an
    update and the hours of updates."""
    path = None if runs is None else runs / "student" / "metrics.jsonl"
    if path is None or not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seconds = [float(row["wall_seconds"]) for row in rows if "wall_seconds" in row]
    told: dict[str, Any] = {
        "updates": len(rows),
        "hours": sum(seconds) / 3600,
        "seconds an update": sum(seconds) / len(seconds) if seconds else None,
    }
    values = [float(row["distill_divergence"]) for row in rows if "distill_divergence" in row]
    if values:
        told["divergence"] = {
            "first": sum(values[:64]) / len(values[:64]),
            "last": sum(values[-64:]) / len(values[-64:]),
        }
    return told


def near_marks(result: dict[str, Any]) -> list[str]:
    """The readings at the last point nearer their marks than a quarter of a point."""
    last = result["points"][result["last"]]
    near = []
    if abs(last["student"]["keeps"][0]) < NEAR:
        near.append("reading 1, three quarters of the gains")
    if abs(last["student"]["loses"][0]) < NEAR:
        near.append("reading 1, half of the gains")
    if "against the record" in last and abs(last["against the record"]["points"][0]) < NEAR:
        near.append("reading 2")
    if "rise" in result and abs(result["rise"]["points"][0]) < NEAR:
        near.append("reading 3")
    return near


def report(
    found: dict[str, Any],
    before: Path,
    out: Path,
    points: list[int],
    record: Path | None,
    record_teachers: dict[str, Any] | None,
    record_point: int,
    runs: Path | None,
) -> dict[str, Any]:
    decks = taught(found)
    result: dict[str, Any] = {"last": max(points), "points": {}}
    for point in sorted(points):
        told: dict[str, Any] = {"student": student_at(found, decks, before, out, point)}
        if record is not None and record_teachers is not None:
            told["against the record"] = against_record(
                found, taught(record_teachers), before, out, point, record, record_point
            )
        result["points"][point] = told
    if len(points) > 1:
        result["rise"] = rise(found, decks, out, min(points), max(points))
        result["rise"]["from"] = min(points)
    result["near"] = near_marks(result)
    result["over the updates"] = over_updates(runs)
    return result


def points_shown(value: Pair) -> str:
    return f"{100 * value[0]:+.2f} ± {100 * value[1]:.2f}"


def shown(result: dict[str, Any]) -> str:
    lines = []
    for point, told in sorted(result["points"].items()):
        mark = "the readings" if point == result["last"] else "told beside"
        student = told["student"]
        lines.append(f"At {point} updates ({mark}):")
        lines.append(
            f"  1. {student['reading 1']}: {student['decks']} decks, keeps "
            f"{student['share']:.3f} of the champions' gains ({points_shown(student['gain'])} "
            f"of {points_shown(student['champions'])} points); less three quarters "
            f"{points_shown(student['keeps'])}, less half {points_shown(student['loses'])}"
        )
        lines.append(
            "     by cluster: "
            + ", ".join(f"{c} {share:.2f}" for c, share in student["clusters"].items())
        )
        if "against the record" in told:
            record = told["against the record"]
            lines.append(
                f"  2. {record['reading 2']}: on {record['decks']} decks, "
                f"{points_shown(record['points'])} points over `37m-record`, "
                f"{record['share'][0]:+.3f} ± {record['share'][1]:.3f} of the gains "
                f"(the record keeps {record['record share']:.3f})"
            )
        if "held" in student:
            lines.append(
                f"  the {student['held decks']} decks held out: "
                f"{points_shown(student['held'])} points over batch seven's network"
            )
    if "rise" in result:
        rise_told = result["rise"]
        lines.append(
            f"3. {rise_told['reading 3']}: {result['last']} less {rise_told['from']}, "
            f"{points_shown(rise_told['points'])} points"
        )
    if result["near"]:
        lines.append(f"Near their marks, measured longer: {'; '.join(result['near'])}.")
    updates = result["over the updates"]
    if updates:
        line = f"{updates['updates']} updates, {updates['hours']:.1f} hours"
        if updates["seconds an update"] is not None:
            line += f", {updates['seconds an update']:.1f} seconds an update"
        if "divergence" in updates:
            divergence = updates["divergence"]
            line += (
                f"; the divergence from the teachers {divergence['first']:.4f} "
                f"to {divergence['last']:.4f}"
            )
        lines.append(line)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("teachers", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--points", nargs="+", type=int, default=[4096, 8192])
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--record-teachers", type=Path, default=None)
    parser.add_argument("--record-point", type=int, default=4096)
    parser.add_argument("--runs", type=Path, default=None)
    # Beside the student's own report (`deck_clusters.py distilled-report`, OUT/report.json).
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    found = json.loads(args.teachers.read_text(encoding="utf8"))
    record_teachers = (
        None
        if args.record_teachers is None
        else json.loads(args.record_teachers.read_text(encoding="utf8"))
    )
    result = report(
        found,
        args.before,
        args.out,
        args.points,
        args.record,
        record_teachers,
        args.record_point,
        args.runs,
    )
    args.output.write_text(json.dumps(result, indent=1), encoding="utf8")
    print(shown(result))


if __name__ == "__main__":
    main()

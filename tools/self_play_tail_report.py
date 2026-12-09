"""A tail of self-play after the distillation, read
(experiments/2026-12-03-self-play-tail.md): its two arms from the student at FROM updates,
`tail` (PPO's policy term on) and `control` (off), measured on a quarter of the games
(experiments/2026-12-02-student-measure-budget.md) and read as fixed before it ran.

    uv run python tools/self_play_tail_report.py data/deck-clusters/batch-seven-teachers-256.json \\
        analysis/gen2-students-256-record/before analysis/gen2-students-256-record/37m \\
        analysis/self-play-tail --points 4608 5120 --runs runs/self-play-tail

TEACHERS is the teachers' file (its test decks the taught decks), BEFORE the champions'
measures (cluster-CLUSTER/DECK/start.json and single.json, sixteen games against each deck
met) and STUDENT the student's own at FROM (cluster-CLUSTER/DECK/student-FROM.json, the
same). OUT holds what experiments/commands/self-play-tail.sh measured: each arm's
(OUT/ARM/37m: cluster-CLUSTER/DECK/student-POINT.json, four games against each deck met,
and others/DECK/student-POINT.json on the rest of the pool), the student's at FROM on the
rest (OUT/student/others/DECK/student-FROM.json) and the head to head (OUT/head/DECK/ARM.json,
the arm in the learner's seat and the other arm in the other). Every measure of more games
is read on the first deals of the measure it is set against, the same deals
(`deck_clusters.shares`).

Told, for each arm at each point, the taught decks pooled (each deck's opponents each
cluster alike) and by cluster: the share of the champions' gains it keeps, and its gain
over the student at FROM; `tail` less `control`, paired by deal; the rest of the pool
against the student at FROM; at the last point, `tail` against `control` head to head;
over the updates (RUNS/ARM/37m/student/metrics.jsonl), the divergence from the teachers,
the entropy of the duels and the training duels won.

Decided at the last point, L what the student at FROM falls short of its champions'
gains on their measures, the taught decks pooled:
- **pays**: `tail` over `control` by a quarter of L or more by two standard errors
  (`tail` less `control`, less two of its errors, at L/4 or over), and the rest of the
  pool not under `control` by half a point and two standard errors;
- **a cost**: `tail` under `control` by two standard errors;
- **not the lever**: neither, and `tail` within a tenth of L of `control`;
- **not decided**: none of these.
A reading nearer one of its marks than a quarter of a point is told as such: it is
measured longer, up to the full sixteen games of its decks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import ERRORS, SLIDES, fewest, gain, pooled, shares, spread

Pair = tuple[float, float]
ARMS = ("tail", "control")
WIDTH = "37m"
# A reading nearer a mark than this is measured longer (a quarter of a point).
NEAR = 0.0025


def taught(teachers: dict[str, Any]) -> list[tuple[int, str]]:
    """The taught decks, each with its cluster."""
    return [(int(teachers["clusters"][deck]), deck) for deck in teachers["test"]]


def shortfall(
    found: dict[str, Any], decks: list[tuple[int, str]], before: Path, student: Path, at: int
) -> Pair:
    """L: the champions' gain less the student's at ``at``, on their own measures, each
    deck's opponents each cluster alike, the decks pooled."""
    clusters, held = found["clusters"], set(found["held"])
    gaps = []
    for cluster, deck in decks:
        champion = shares(before / f"cluster-{cluster}" / deck / "single.json")
        ours = shares(student / f"cluster-{cluster}" / deck / f"student-{at}.json")
        met = [o for o in champion if o not in held]
        gaps.append(gain(champion, ours, clusters, met, True))
    return pooled(gaps)


def arm_at(
    found: dict[str, Any],
    decks: list[tuple[int, str]],
    before: Path,
    student: Path,
    out: Path,
    arm: str,
    point: int,
    at: int,
) -> dict[str, Any]:
    """An arm at ``point``: on the taught decks its gain, its champions' and over the
    student at ``at``, on the same deals; by cluster; on the rest, over the student."""
    clusters, held = found["clusters"], set(found["held"])
    measured = out / arm / WIDTH
    gains, champions, over, by_cluster = [], [], [], {}
    for cluster, deck in decks:
        ours = shares(measured / f"cluster-{cluster}" / deck / f"student-{point}.json")
        cut = fewest(ours, held)
        place = before / f"cluster-{cluster}" / deck
        start, champion = shares(place / "start.json", cut), shares(place / "single.json", cut)
        theirs = shares(student / f"cluster-{cluster}" / deck / f"student-{at}.json", cut)
        met = [o for o in start if o not in held]
        gains.append(gain(ours, start, clusters, met, True))
        champions.append(gain(champion, start, clusters, met, True))
        over.append(gain(ours, theirs, clusters, met, True))
        told = by_cluster.setdefault(cluster, {"gain": [], "champion": []})
        told["gain"].append(gains[-1])
        told["champion"].append(champions[-1])
    result: dict[str, Any] = {
        "gain": pooled(gains),
        "champions": pooled(champions),
        "over the student": pooled(over),
        "clusters": {},
    }
    result["share"] = result["gain"][0] / result["champions"][0]
    for cluster, told in sorted(by_cluster.items()):
        mine, theirs = pooled(told["gain"]), pooled(told["champion"])
        result["clusters"][cluster] = {"gain": mine, "share": mine[0] / theirs[0]}
    rest = []
    for place in sorted((measured / "others").glob("*")):
        ours_path = place / f"student-{point}.json"
        theirs_path = out / "student" / "others" / place.name / f"student-{at}.json"
        if ours_path.is_file() and theirs_path.is_file():
            ours, theirs = shares(ours_path), shares(theirs_path)
            met = [o for o in ours if o not in held]
            rest.append(gain(ours, theirs, clusters, met, True))
    if rest:
        result["rest over the student"] = pooled(rest)
        result["rest decks"] = len(rest)
    return result


def arms_paired(
    found: dict[str, Any], decks: list[tuple[int, str]], out: Path, point: int
) -> dict[str, Any]:
    """`tail` less `control` at ``point``, each deck's opponents paired on the same deals,
    on the taught decks pooled and by cluster, and on the rest of the pool."""
    clusters, held = found["clusters"], set(found["held"])
    gaps, by_cluster = [], {}
    for cluster, deck in decks:
        name = Path(f"cluster-{cluster}") / deck / f"student-{point}.json"
        tail, control = (shares(out / arm / WIDTH / name) for arm in ARMS)
        met = [o for o in tail if o not in held]
        gaps.append(gain(tail, control, clusters, met, True))
        by_cluster.setdefault(cluster, []).append(gaps[-1])
    rest = []
    for place in sorted((out / "tail" / WIDTH / "others").glob("*")):
        paths = [
            out / arm / WIDTH / "others" / place.name / f"student-{point}.json" for arm in ARMS
        ]
        if all(path.is_file() for path in paths):
            tail, control = (shares(path) for path in paths)
            met = [o for o in tail if o not in held]
            rest.append(gain(tail, control, clusters, met, True))
    result: dict[str, Any] = {
        "taught": pooled(gaps),
        "clusters": {cluster: pooled(told) for cluster, told in sorted(by_cluster.items())},
    }
    if rest:
        result["rest"] = pooled(rest)
    return result


def head_to_head(found: dict[str, Any], out: Path) -> Pair | None:
    """`tail`'s score over half against `control`, each deck once in each arm's hands
    on the same deals (OUT/head/DECK/ARM.json, the arm in the learner's seat): half of
    `tail`'s share less `control`'s, opponent by opponent, each cluster alike, the decks
    pooled."""
    clusters, held = found["clusters"], set(found["held"])
    edges = []
    for place in sorted((out / "head").glob("*")):
        paths = [place / f"{arm}.json" for arm in ARMS]
        if not all(path.is_file() for path in paths):
            continue
        tail, control = (shares(path) for path in paths)
        gaps = {o: (tail[o][0] - control[o][0]) / 2 for o in tail if o in control and o not in held}
        edges.append(spread(gaps, clusters, True))
    return pooled(edges) if edges else None


def over_updates(runs: Path | None, arm: str) -> dict[str, Any]:
    """The divergence from the teachers, the duels' entropy and the training duels won,
    over the arm's first and last 64 updates, and its hours of updates."""
    if runs is None:
        return {}
    path = runs / arm / WIDTH / "student" / "metrics.jsonl"
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    told: dict[str, Any] = {
        "updates": len(rows),
        "hours": sum(float(row.get("wall_seconds", 0.0)) for row in rows) / 3600,
    }
    for key in ("distill_divergence", "duel_entropy", "learner_win_rate"):
        values = [float(row[key]) for row in rows if key in row]
        if values:
            told[key] = {
                "first": sum(values[:64]) / len(values[:64]),
                "last": sum(values[-64:]) / len(values[-64:]),
            }
    return told


def decided(paired: dict[str, Any], length: float) -> dict[str, Any]:
    """The verdict at the last point and the marks each reading is near."""
    diff, error = paired["taught"]
    rest = paired.get("rest")
    pays_margin = diff - ERRORS * error
    slides = rest is not None and rest[0] + ERRORS * rest[1] <= SLIDES
    if pays_margin >= length / 4 and not slides:
        verdict = "pays"
    elif diff + ERRORS * error < 0.0:
        verdict = "a cost"
    elif abs(diff) <= length / 10:
        verdict = "not the lever"
    else:
        verdict = "not decided"
    marks = {"a quarter of L": length / 4, "none": 0.0, "a tenth of L": length / 10}
    marks["less a tenth of L"] = -length / 10
    near = [name for name, mark in marks.items() if abs(diff - mark) < NEAR]
    if rest is not None and abs(rest[0] - SLIDES) < NEAR:
        near.append("the rest, half a point under")
    return {"verdict": verdict, "near": near, "L": length}


def report(
    found: dict[str, Any],
    before: Path,
    student: Path,
    out: Path,
    points: list[int],
    at: int,
    runs: Path | None,
) -> dict[str, Any]:
    decks = taught(found)
    result: dict[str, Any] = {
        "L": shortfall(found, decks, before, student, at),
        "at": at,
        "last": max(points),
        "points": {},
    }
    for point in points:
        result["points"][point] = {
            "arms": {
                arm: arm_at(found, decks, before, student, out, arm, point, at) for arm in ARMS
            },
            "tail less control": arms_paired(found, decks, out, point),
        }
    last = result["points"][result["last"]]
    result["decided"] = decided(last["tail less control"], result["L"][0])
    result["head to head"] = head_to_head(found, out)
    result["over the updates"] = {arm: over_updates(runs, arm) for arm in ARMS}
    return result


def points_shown(value: Pair) -> str:
    return f"{100 * value[0]:+.2f} ± {100 * value[1]:.2f}"


def shown(result: dict[str, Any]) -> str:
    length = result["L"]
    lines = [
        (
            f"L, what the student at {result['at']} falls short of its champions' gains: "
            f"{points_shown(length)} points."
        )
    ]
    for point, told in sorted(result["points"].items()):
        mark = "the readings" if point == result["last"] else "told beside"
        lines.append(f"At {point} updates ({mark}):")
        for arm, entry in told["arms"].items():
            line = (
                f"  {arm}: keeps {entry['share']:.3f} of the champions' gains "
                f"({points_shown(entry['gain'])} of {points_shown(entry['champions'])} "
                f"points), {points_shown(entry['over the student'])} over the student"
            )
            if "rest over the student" in entry:
                line += (
                    f"; the rest ({entry['rest decks']} decks) "
                    f"{points_shown(entry['rest over the student'])} over the student"
                )
            lines.append(line)
        paired = told["tail less control"]
        line = f"  tail less control: {points_shown(paired['taught'])} points"
        if "rest" in paired:
            line += f"; the rest {points_shown(paired['rest'])}"
        lines.append(line)
        lines.append(
            "  by cluster (tail's share kept, control's; tail less control): "
            + "; ".join(
                f"{cluster} {told['arms']['tail']['clusters'][cluster]['share']:.2f}, "
                f"{told['arms']['control']['clusters'][cluster]['share']:.2f}; "
                f"{points_shown(gap)}"
                for cluster, gap in paired["clusters"].items()
            )
        )
    verdict = result["decided"]
    lines.append(
        f"Decided: {verdict['verdict']}"
        + (f" (near {', '.join(verdict['near'])}: measured longer)" if verdict["near"] else "")
        + "."
    )
    if result["head to head"] is not None:
        edge = result["head to head"]
        lines.append(
            f"Head to head: tail scores {0.5 + edge[0]:.3f} against control "
            f"({points_shown(edge)} points over half)."
        )
    for arm, told in result["over the updates"].items():
        if not told:
            continue
        parts = [f"  {arm}: {told['updates']} updates, {told['hours']:.1f} hours"]
        for key, value in told.items():
            if isinstance(value, dict):
                parts.append(f"{key} {value['first']:.4f} to {value['last']:.4f}")
        lines.append("; ".join(parts))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("teachers", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("student", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--points", nargs="+", type=int, default=[4608, 5120])
    parser.add_argument("--from-point", type=int, default=4096)
    parser.add_argument("--runs", type=Path, default=None)
    args = parser.parse_args()
    found = json.loads(args.teachers.read_text(encoding="utf8"))
    result = report(
        found, args.before, args.student, args.out, args.points, args.from_point, args.runs
    )
    (args.out / "report.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    print(shown(result))


if __name__ == "__main__":
    main()

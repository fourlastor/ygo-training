"""The pool's decks clustered by their matchups, and champions trained against the
clusters (experiments/2026-11-02-expanded-pool.md, the champions against the pool's
clusters).

    .venv/bin/python tools/deck_clusters.py counts OLD.json PAIRINGS.json --output COUNTS.json
    .venv/bin/python tools/deck_clusters.py clusters COUNTS.json --output CLUSTERS.json
    .venv/bin/python tools/deck_clusters.py weights CLUSTERS.json DECK ARM --output WEIGHTS.json
    .venv/bin/python tools/deck_clusters.py suite CLUSTERS.json DECK --output SUITE.json
    .venv/bin/python tools/deck_clusters.py report CLUSTERS.json DIR --points 480 960

`counts` reads measured pairings (`evaluate-suite` files whose cases are a deck
against each of the others): each learner deck's wins, losses and games against
each opponent.

`clusters`: each learner deck's results against the opponents, as logits of its
win rates (half a game added each way), less its own mean and each opponent's mean,
so that what is left is who beats whom and not how strong either is; their first
COMPONENTS main directions (an SVD); and K clusters of them, k-means on the cosine
(k-means++, STARTS starts). Measured on batch seven's games, clusters made so let a
cluster's other decks predict a deck's matchups about as well as its own games from
the other seat, where clusters by cards or card texts do not (analysis/deck-clusters).
Then TEST decks to train champions of, one from each of the TEST largest clusters:
its game Deck nearest the cluster's mean strength (not game-0195 or game-0484, which
fill the engine's memory); and HELD decks of each cluster, drawn at random but not a
test deck, held out of every champion's opponents.

`weights`: a champion's duels against itself (`train --self-play-weights`), its deck
in one seat and a deck of the pool in the other, none held out: by `clusters`, each
cluster alike and each deck of a cluster alike; by `uniform`, each deck alike.

`suite`: a champion's measure, its deck against every deck of the pool played by
another network (`--opponent-checkpoint`): GAMES against each deck it met in
training, HELD_GAMES against each held out.

`report` reads the measure in DIR (DECK/start.json, DECK/ARM-POINT.json) and takes
the readings fixed before anything was built.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# Decks whose fusion searches fill the engine's memory: never a test deck.
HEAVY = {"game-0195", "game-0484"}
ARMS = ("clusters", "uniform")
# The readings' marks, in points of a result.
GAINS, DOES_NOT = 0.03, 0.01
HOLDS, FAILS = 0.5, 0.25
SAMPLING = 0.01
ERRORS = 2.0


# The clusters.


def counts(paths: list[Path]) -> dict[str, dict[str, list[int]]]:
    """Each learner deck's wins, losses and games against each opponent, from
    `evaluate-suite` files of cases named LEARNER-vs-..."""
    found: dict[str, dict[str, list[int]]] = {}
    for path in paths:
        for record in json.loads(path.read_text(encoding="utf8"))["records"]:
            for name, case in record["evaluation_suite"].items():
                learner = name.split("-vs-")[0]
                for opponent, told in case["by_opponent"].items():
                    row = found.setdefault(learner, {}).setdefault(opponent, [0, 0, 0])
                    row[0] += int(told["wins"])
                    row[1] += int(told["losses"])
                    row[2] += int(told["games"])
    return found


def residuals(
    table: dict[str, dict[str, list[int]]],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """The learners, the opponents, each learner's logit results against each
    opponent less both means (zero where not measured), and its mean win rate."""
    learners = sorted(table)
    opponents = sorted({opponent for row in table.values() for opponent in row})
    place = {opponent: index for index, opponent in enumerate(opponents)}
    wins = np.zeros((len(learners), len(opponents)))
    games = np.zeros_like(wins)
    for row, learner in enumerate(learners):
        for opponent, (won, lost, played) in table[learner].items():
            # A draw is half a win.
            wins[row, place[opponent]] += won + 0.5 * (played - won - lost)
            games[row, place[opponent]] += played
    measured = games > 0
    rate = (wins + 0.5) / (games + 1.0)
    logit = np.where(measured, np.log(rate / (1.0 - rate)), 0.0)
    own = np.zeros(len(learners))
    their = np.zeros(len(opponents))
    for _ in range(50):
        own = np.where(measured, logit - their, 0.0).sum(1) / np.maximum(measured.sum(1), 1)
        their = np.where(measured, logit - own[:, None], 0.0).sum(0) / np.maximum(
            measured.sum(0), 1
        )
    left = np.where(measured, logit - own[:, None] - their[None, :], 0.0)
    strength = wins.sum(1) / np.maximum(games.sum(1), 1)
    return learners, opponents, left, strength


def embedded(left: np.ndarray, components: int) -> np.ndarray:
    """The rows' first main directions, each of length one."""
    centred = left - left.mean(0)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    points = u[:, :components] * s[:components]
    return points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-12)


def kmeans(points: np.ndarray, k: int, seed: int, starts: int = 20) -> np.ndarray:
    """k-means on the cosine (rows of length one): the labels of the start whose
    points are nearest their centres, k-means++ for each start."""
    generator = np.random.default_rng(seed)
    best: tuple[float, np.ndarray] | None = None
    for _ in range(starts):
        centres = [points[generator.integers(len(points))]]
        for _ in range(1, k):
            near = np.max(points @ np.array(centres).T, axis=1)
            spread = np.clip(1.0 - near, 0.0, None) ** 2
            if spread.sum() <= 0.0:
                centres.append(points[generator.integers(len(points))])
                continue
            centres.append(points[generator.choice(len(points), p=spread / spread.sum())])
        centre = np.array(centres)
        labels = np.full(len(points), -1)
        for _ in range(100):
            moved = np.argmax(points @ centre.T, axis=1)
            if np.array_equal(moved, labels):
                break
            labels = moved
            for cluster in range(k):
                inside = points[labels == cluster]
                if len(inside):
                    total = inside.sum(0)
                    centre[cluster] = total / max(np.linalg.norm(total), 1e-12)
        cost = float(np.sum(1.0 - np.sum(points * centre[labels], axis=1)))
        if best is None or cost < best[0]:
            best = (cost, labels.copy())
    assert best is not None
    # Clusters numbered by size, the largest first.
    sizes = np.bincount(best[1], minlength=k)
    order = {int(old): new for new, old in enumerate(np.argsort(-sizes, kind="stable"))}
    return np.array([order[int(label)] for label in best[1]])


def chosen(
    decks: list[str], labels: np.ndarray, strength: np.ndarray, tests: int, held: int, seed: int
) -> tuple[list[str], list[str]]:
    """The test decks, one of each of the largest clusters, and the decks held out."""
    test = []
    for cluster in range(tests):
        inside = [i for i in np.flatnonzero(labels == cluster)]
        mean = float(strength[inside].mean())
        candidates = [i for i in inside if decks[i].startswith("game-") and decks[i] not in HEAVY]
        test.append(decks[min(candidates, key=lambda i: (abs(strength[i] - mean), decks[i]))])
    generator = np.random.default_rng(seed)
    out = []
    for cluster in range(int(labels.max()) + 1):
        inside = [decks[i] for i in np.flatnonzero(labels == cluster) if decks[i] not in test]
        if len(inside) > held:
            out += sorted(generator.choice(inside, size=held, replace=False).tolist())
    return test, sorted(out)


def clustered(
    table: dict[str, dict[str, list[int]]], k: int, components: int, tests: int, held: int,
    seed: int,
) -> dict[str, Any]:  # fmt: skip
    learners, _, left, strength = residuals(table)
    labels = kmeans(embedded(left, components), k, seed)
    test, out = chosen(learners, labels, strength, tests, held, seed)
    return {
        "k": k,
        "components": components,
        "seed": seed,
        "clusters": {deck: int(label) for deck, label in zip(learners, labels, strict=True)},
        "strength": {deck: round(float(s), 4) for deck, s in zip(learners, strength, strict=True)},
        "test": test,
        "held": out,
    }


# A champion's duels and measure.


def weights(found: dict[str, Any], deck: str, arm: str) -> dict[str, float]:
    """`train --self-play-weights` of a champion of ``deck``: its duels against each
    deck of the pool not held out, by cluster or each deck alike."""
    held = set(found["held"])
    members: dict[int, list[str]] = {}
    for other, cluster in sorted(found["clusters"].items()):
        if other not in held:
            members.setdefault(cluster, []).append(other)
    if arm == "clusters":
        each = {
            other: 1.0 / (len(members) * len(inside))
            for inside in members.values()
            for other in inside
        }
    elif arm == "uniform":
        total = sum(len(inside) for inside in members.values())
        each = {other: 1.0 / total for inside in members.values() for other in inside}
    else:
        raise ValueError(f"no arm {arm}")
    return {f"{deck}>{other}": weight for other, weight in sorted(each.items())}


def suite(found: dict[str, Any], deck: str, games: int, held_games: int) -> dict[str, Any]:
    held = set(found["held"])
    met = [other for other in sorted(found["clusters"]) if other not in held]
    return {
        "name": f"cluster-champions-{deck}",
        "primary": f"{deck}-vs-met-checkpoint",
        "cases": [
            {
                "name": f"{deck}-vs-met-checkpoint",
                "learner": deck,
                "opponent": ",".join(met),
                "opponent_policy": "checkpoint",
                "games": games,
            },
            {
                "name": f"{deck}-vs-held-checkpoint",
                "learner": deck,
                "opponent": ",".join(sorted(held)),
                "opponent_policy": "checkpoint",
                "games": held_games,
            },
        ],
    }


# The report.


def shares(path: Path) -> dict[str, tuple[float, int]]:
    """Each opponent's share of the games won and the games, of a measure."""
    (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
    found = {}
    for case in record["evaluation_suite"].values():
        for opponent, told in case["by_opponent"].items():
            played = int(told["games"])
            won = told["wins"] + 0.5 * (played - told["wins"] - told["losses"])
            found[opponent] = (won / max(played, 1), played)
    return found


def gain(
    ours: dict[str, tuple[float, int]], theirs: dict[str, tuple[float, int]],
    clusters: dict[str, int], opponents: list[str], by_cluster: bool,
) -> tuple[float, float]:  # fmt: skip
    """The mean of ours less theirs over ``opponents`` (both on the same deals), each
    cluster alike or each deck alike, and its standard error over the opponents."""
    gaps = {o: ours[o][0] - theirs[o][0] for o in opponents if o in ours and o in theirs}
    if not gaps:
        return math.nan, math.nan
    if by_cluster:
        inside: dict[int, list[str]] = {}
        for o in gaps:
            inside.setdefault(clusters[o], []).append(o)
        weight = {
            o: 1.0 / (len(inside) * len(members)) for members in inside.values() for o in members
        }
    else:
        weight = {o: 1.0 / len(gaps) for o in gaps}
    mean = sum(weight[o] * gaps[o] for o in gaps)
    # Each opponent's gap varies by its own games; the spread of the gaps about
    # their mean stands for it.
    spread = sum((gaps[o] - mean) ** 2 for o in gaps) / max(len(gaps) - 1, 1)
    return mean, math.sqrt(spread * sum(w * w for w in weight.values()))


def pooled(values: list[tuple[float, float]]) -> tuple[float, float]:
    mean = sum(v for v, _ in values) / len(values)
    return mean, math.sqrt(sum(e * e for _, e in values)) / len(values)


def gains_reading(value: float, error: float) -> str:
    if value - ERRORS * error >= GAINS:
        return "gains"
    if value + ERRORS * error <= DOES_NOT:
        return "does not"
    return "not told apart"


def holds_reading(held: float, met: float, error: float) -> str:
    """Reading 2, from the gains against the decks held out and against those met in
    the same clusters, ``error`` that of held less HOLDS times met."""
    if held - HOLDS * met - ERRORS * error >= 0.0:
        return "holds"
    if held - FAILS * met + ERRORS * error <= 0.0:
        return "does not hold"
    return "not told apart"


def sampling_reading(value: float, error: float) -> str:
    if value - ERRORS * error >= SAMPLING:
        return "pays"
    if value + ERRORS * error <= -SAMPLING:
        return "costs"
    return "not told apart"


def report(found: dict[str, Any], directory: Path, points: list[int]) -> dict[str, Any]:
    clusters = found["clusters"]
    held = set(found["held"])
    last = points[-1]
    result: dict[str, Any] = {"decks": {}}
    one, held_parts, met_parts, apart, sampled = [], [], [], [], []
    for deck in found["test"]:
        start = shares(directory / deck / "start.json")
        met = [o for o in start if o not in held]
        out = [o for o in start if o in held]
        # The clusters with a deck held out, and their decks met.
        held_clusters = {clusters[o] for o in out}
        met_there = [o for o in met if clusters[o] in held_clusters]
        told: dict[str, Any] = {}
        for arm in ARMS:
            for point in points:
                path = directory / deck / f"{arm}-{point}.json"
                if not path.is_file():
                    continue
                ours = shares(path)
                told[f"{arm}-{point}"] = {
                    "met by cluster": gain(ours, start, clusters, met, True),
                    "met by deck": gain(ours, start, clusters, met, False),
                    "held": gain(ours, start, clusters, out, False),
                    "met where held": gain(ours, start, clusters, met_there, False),
                }
        result["decks"][deck] = told
        one.append(told[f"clusters-{last}"]["met by cluster"])
        for arm in ARMS:
            held_parts.append(told[f"{arm}-{last}"]["held"])
            met_parts.append(told[f"{arm}-{last}"]["met where held"])
        ours_c, ours_u = (
            shares(directory / deck / f"clusters-{last}.json"),
            shares(directory / deck / f"uniform-{last}.json"),
        )
        sampled.append(gain(ours_c, ours_u, clusters, met, True))
        apart.append(gain(ours_c, ours_u, clusters, met, False))
    value, error = pooled(one)
    result["reading 1"] = (gains_reading(value, error), value, error)
    held_value, held_error = pooled(held_parts)
    met_value, met_error = pooled(met_parts)
    combined = math.sqrt(held_error**2 + (HOLDS * met_error) ** 2)
    result["reading 2"] = (
        holds_reading(held_value, met_value, combined) if value > 0 else "not read: no gain",
        held_value,
        held_error,
        met_value,
        met_error,
    )
    value, error = pooled(sampled)
    result["reading 3"] = (sampling_reading(value, error), value, error)
    result["sampling by deck"] = pooled(apart)
    return result


def shown(result: dict[str, Any], points: list[int]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.1f} ± {pair[1] * 100:.1f}"

    one, two, three = result["reading 1"], result["reading 2"], result["reading 3"]
    lines = [
        (
            f"1. A champion plays its deck better against the pool: {one[0]}, "
            f"{p(one[1:3])} points against the start, each cluster alike, the three decks pooled."
        ),
        (
            f"2. The clusters hold for decks held out: {two[0]}, {p(two[1:3])} points against "
            f"them, {p(two[3:5])} against the decks met of their clusters."
        ),
        (
            f"3. Sampling by clusters pays: {three[0]}, the clusters' champion {p(three[1:3])} "
            f"points over the uniform one, each cluster alike ({p(result['sampling by deck'])} "
            "each deck alike)."
        ),
        "Each deck, points against the start (met by cluster / by deck / held out):",
    ]
    for deck, told in result["decks"].items():
        for name, parts in told.items():
            lines.append(
                f"  {deck} {name}: {p(parts['met by cluster'])} / {p(parts['met by deck'])} / "
                f"{p(parts['held'])}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    counting = commands.add_parser("counts")
    counting.add_argument("measures", type=Path, nargs="+")
    counting.add_argument("--output", type=Path, required=True)
    clustering = commands.add_parser("clusters")
    clustering.add_argument("counts", type=Path)
    clustering.add_argument("--k", type=int, default=16)
    clustering.add_argument("--components", type=int, default=8)
    clustering.add_argument("--tests", type=int, default=3)
    clustering.add_argument("--held", type=int, default=2)
    clustering.add_argument("--seed", type=int, default=2012)
    clustering.add_argument("--output", type=Path, required=True)
    weighing = commands.add_parser("weights")
    weighing.add_argument("clusters", type=Path)
    weighing.add_argument("deck")
    weighing.add_argument("arm", choices=ARMS)
    weighing.add_argument("--output", type=Path, required=True)
    measuring = commands.add_parser("suite")
    measuring.add_argument("clusters", type=Path)
    measuring.add_argument("deck")
    measuring.add_argument("--games", type=int, default=16)
    measuring.add_argument("--held-games", type=int, default=64)
    measuring.add_argument("--output", type=Path, required=True)
    reporting = commands.add_parser("report")
    reporting.add_argument("clusters", type=Path)
    reporting.add_argument("directory", type=Path)
    reporting.add_argument("--points", type=int, nargs="+", default=[480, 960])
    args = parser.parse_args()
    if args.command == "counts":
        args.output.write_text(json.dumps(counts(args.measures)) + "\n", encoding="utf8")
    elif args.command == "clusters":
        table = json.loads(args.counts.read_text(encoding="utf8"))
        found = clustered(table, args.k, args.components, args.tests, args.held, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(found, indent=1) + "\n", encoding="utf8")
        sizes = np.bincount(list(found["clusters"].values()))
        print(f"{len(found['clusters'])} decks in {found['k']} clusters {sizes.tolist()}")
        print(f"test decks {found['test']}; held out {len(found['held'])}")
    elif args.command == "weights":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        args.output.write_text(json.dumps(weights(found, args.deck, args.arm)) + "\n")
    elif args.command == "suite":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        args.output.write_text(
            json.dumps(suite(found, args.deck, args.games, args.held_games), indent=1) + "\n"
        )
    else:
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        print(shown(report(found, args.directory, args.points), args.points))


if __name__ == "__main__":
    main()

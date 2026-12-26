"""The pool's decks clustered by their matchups, and champions trained against the
clusters (experiments/2026-11-16-champions-against-clusters.md).

    .venv/bin/python tools/deck_clusters.py counts OLD.json PAIRINGS.json --output COUNTS.json
    .venv/bin/python tools/deck_clusters.py clusters COUNTS.json --output CLUSTERS.json
    .venv/bin/python tools/deck_clusters.py kinds LISTS --output CLUSTERS.json
    .venv/bin/python tools/deck_clusters.py weights CLUSTERS.json DECK ARM --output WEIGHTS.json
    .venv/bin/python tools/deck_clusters.py suite CLUSTERS.json DECK --output SUITE.json
    .venv/bin/python tools/deck_clusters.py cut-suite SUITE.json --games 4 --output CUT.json
    .venv/bin/python tools/deck_clusters.py report CLUSTERS.json DIR --points 480 960
    .venv/bin/python tools/deck_clusters.py cluster-weights CLUSTERS.json CLUSTER \\
        [--arm roots] --output W.json
    .venv/bin/python tools/deck_clusters.py measured CLUSTERS.json CLUSTER --count 7
    .venv/bin/python tools/deck_clusters.py champions-report CLUSTERS.json DIR --which 1 2 \\
        --points 960 1920 --runs RUNS --before BEFORE
    .venv/bin/python tools/deck_clusters.py distill-weights CLUSTERS.json --taught 1 2 \\
        --teachers single --learner taught --output W.json
    .venv/bin/python tools/deck_clusters.py distill-teachers CLUSTERS.json --taught 1 2 \\
        --teachers single --checkpoints ONE.pt TWO.pt --output TEACHERS.json
    .venv/bin/python tools/deck_clusters.py others CLUSTERS.json --taught 1 2 [--among all] \
        [--per-cluster 4]
    .venv/bin/python tools/deck_clusters.py teachers CLUSTERS.json [--per-cluster 4] --output TEACHERS.json
    .venv/bin/python tools/deck_clusters.py every CLUSTERS.json --first TEACHERS.json --output EVERY.json
    .venv/bin/python tools/deck_clusters.py lengths-report TEACHERS.json DIR --points 120 240 480 960
    .venv/bin/python tools/deck_clusters.py distilled-report CLUSTERS.json DIR --before BEFORE \\
        --taught 1 2 --teachers single --points 240 480 --runs RUNS
    .venv/bin/python tools/deck_clusters.py new-decks-report CLUSTERS.json DIR \\
        --names 37m-record 16m-record --before BEFORE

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

`kinds`: the tournament lists of the folder LISTS (tools/tournament_lists.py) by their
cards, as such a file: two lists are as like as the copies of the Main Deck they share
over the larger Main Deck, and the likest two clusters are joined, their likeness the
mean over their lists' pairs, until none are as like as LIKE. Cluster 1 is the largest;
none is held out (experiments/2026-12-22-champion-from-nothing.md).

`weights`: a champion's duels against itself (`train --self-play-weights`), its deck
in one seat and a deck of the pool in the other, none held out: by `clusters`, each
cluster alike and each deck of a cluster alike; by `uniform`, each deck alike; by
`roots`, between the two, each cluster by the square root of its decks and each deck
of a cluster alike.

`suite`: a champion's measure, its deck against every deck of the pool played by
another network (`--opponent-checkpoint`): GAMES against each deck it met in
training, HELD_GAMES against each held out (none, and no case of them, at 0).
`cut-suite`: a measure of fewer games, SUITE's case of the decks met alone, GAMES
against each: the first GAMES of its deals (`orchestration.evaluation_assignments`
deals a case's games by its place in the suite, each opponent's place and the game),
so that a network measured on it is paired deal by deal with those measured on SUITE
(experiments/2026-12-02-student-measure-budget.md, a quarter of the games).

`report` reads the measure in DIR (DECK/start.json, DECK/ARM-POINT.json) and takes
the readings fixed before anything was built.

Champions of a cluster's decks (experiments/2026-11-17-champions-of-clusters.md): `cluster-weights`
gives a champion of CLUSTER (its number, or a deck of it) its duels against itself, a deck
of the cluster in the learner's seat, each alike, and a deck of the pool in the other, each
cluster alike and each deck of a cluster alike, none held out in either, or by another ARM of
`weights` (`--arm roots` for a theme of the tournament lists:
experiments/2026-12-24-theme-champion.md); `measured` names the decks it is
measured on, the cluster's test deck, COUNT more drawn at random and its decks held out;
`champions-report` reads that measure in DIR (cluster-CLUSTER/DECK/start.json,
cluster-POINT.json, and on a test deck single.json, the deck's own champion) and takes
that design's readings.

Champions distilled on-policy (experiments/2026-11-17-champions-distilled.md), their
teachers by TEACHERS: `clusters`, the champion of each taught cluster teaching the
cluster's decks; `single`, the champion of each test deck of a taught cluster teaching
that deck alone. `distill-weights` gives the student its duels against itself, in the
learner's seat every deck not held out with the taught decks at SHARE times another's
share, or by `--learner taught` the taught decks alone, the other seat by cluster; `distill-teachers` names each teacher and the decks it teaches
(`train --distill-teachers`); `others` draws a deck of each other cluster to measure the
rest of the pool on (`--among all`: of every cluster, its test deck aside; PER_CLUSTER
of each where named); `teachers`
gives every cluster a test deck, chosen as the largest clusters' were, and PER_CLUSTER
less one more of its game Decks drawn at random, for a teacher of each; `every` makes
every deck that takes a learner's seat a test deck, FIRST's in their order and the rest
by name, for the distillation of every deck; `distilled-report` reads the measure in DIR (the taught clusters'
measured decks in cluster-CLUSTER/DECK beside BEFORE's start and champion, the others in
others/DECK, the decks held out in held/DECK) and takes that design's readings, and
`merge-keeps` its first on the merge. A student measured on fewer games than BEFORE's
(`cut-suite`) is read against BEFORE's first deals alone, the same deals.
`new-decks-report` reads the champions of decks no network was trained on, the test
decks of CLUSTERS, against the students NAMES measured beside them on the same deals in
DIR/DECK (experiments/2026-12-06-new-deck-champions.md), BEFORE's champions beside.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Decks whose fusion searches fill the engine's memory: never a test deck.
HEAVY = {"game-0195", "game-0484"}
ARMS = ("clusters", "uniform")
# How a champion's duels are shared out: the arms' ways, and by the square root of a cluster.
SHARES = (*ARMS, "roots")
# Two tournament lists of one kind share half their Main Decks.
LIKE = 0.5
# The readings' marks, in points of a result.
GAINS, DOES_NOT = 0.03, 0.01
HOLDS, FAILS = 0.5, 0.25
SAMPLING = 0.01
ERRORS = 2.0
# The readings of the champions of a cluster: a gain over its decks, and the share of a
# deck's own champion's gain it keeps or does not.
CLUSTER_GAINS, CLUSTER_DOES_NOT = 0.02, 0.005
KEEPS, LOSES = 0.75, 0.5
# The champions distilled: the rest of the pool holds no more than half a point under
# the start; the taught clusters' decks at four times another's share of the seat.
SLIDES = -0.005
SHARE = 4.0
# The champions distilled: each taught cluster's champion, or its test deck's own, and
# the file of the champions' measure that holds its games on a deck's suite.
TEACHERS = ("clusters", "single")
# The student's learner seat: every deck, or the taught decks alone (distillation alone).
LEARNERS = ("all", "taught")
# The rest of the pool: a deck of each cluster not taught, or of every cluster but its
# test deck.
AMONG = ("untaught", "all")
CHAMPION_FILES = {"clusters": "cluster-1920.json", "single": "single.json"}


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


def other_seat(found: dict[str, Any], arm: str) -> dict[str, float]:
    """A champion's other seat: the share of its duels against each deck of the pool not
    held out, by cluster, each deck alike, or each cluster by the root of its decks."""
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
    elif arm == "roots":
        roots = sum(math.sqrt(len(inside)) for inside in members.values())
        each = {
            other: 1.0 / (roots * math.sqrt(len(inside)))
            for inside in members.values()
            for other in inside
        }
    else:
        raise ValueError(f"no arm {arm}")
    return dict(sorted(each.items()))


def weights(found: dict[str, Any], deck: str, arm: str) -> dict[str, float]:
    """`train --self-play-weights` of a champion of ``deck``: its duels against each
    deck of the pool not held out, by ``arm`` (`other_seat`)."""
    return {f"{deck}>{other}": weight for other, weight in other_seat(found, arm).items()}


def suite(found: dict[str, Any], deck: str, games: int, held_games: int) -> dict[str, Any]:
    """A deck's measure: ``games`` against each deck met, first, and ``held_games``
    against each held out, a case of its own where there are any."""
    held = set(found["held"])
    met = [other for other in sorted(found["clusters"]) if other not in held]
    cases = [
        {
            "name": f"{deck}-vs-met-checkpoint",
            "learner": deck,
            "opponent": ",".join(met),
            "opponent_policy": "checkpoint",
            "games": games,
        }
    ]
    if held_games > 0:
        cases.append(
            {
                "name": f"{deck}-vs-held-checkpoint",
                "learner": deck,
                "opponent": ",".join(sorted(held)),
                "opponent_policy": "checkpoint",
                "games": held_games,
            }
        )
    return {
        "name": f"cluster-champions-{deck}",
        "primary": f"{deck}-vs-met-checkpoint",
        "cases": cases,
    }


def cut_suite(measured: dict[str, Any], games: int) -> dict[str, Any]:
    """``measured``'s case of the decks met alone, ``games`` against each: the first of
    its deals, since a case's deals are dealt by its place in the suite, the first here
    as there, each opponent's place and the game."""
    first = measured["cases"][0]
    if not first["name"].endswith("-vs-met-checkpoint") or "seed_index" in first:
        raise SystemExit("the suite's first case is not of the decks met, dealt by its place")
    if not 0 < games <= int(first["games"]):
        raise SystemExit(f"a cut plays from 1 to {first['games']} games, not {games}")
    return {**measured, "name": f"{measured['name']}-{games}", "cases": [{**first, "games": games}]}


# The tournament lists' kinds.


def kinds(decks: dict[str, Counter[int]], like: float = LIKE) -> dict[str, Any]:
    """The lists of ``decks``, each its Main Deck's copies by card, clustered by them:
    average linkage of the share of the larger Main Deck two lists have in common, until
    no two clusters are as like as ``like``. The largest cluster is 1."""
    if not 0.0 < like <= 1.0:
        raise SystemExit(f"lists are as like as a share from 0 to 1, not {like}")
    names = sorted(decks)
    cards = sorted({card for deck in decks.values() for card in deck})
    column = {card: at for at, card in enumerate(cards)}
    copies = np.zeros((len(names), len(cards)), dtype=np.int64)
    for row, name in enumerate(names):
        for card, count in decks[name].items():
            copies[row, column[card]] = count
    size = copies.sum(1)
    likeness = np.array(
        [
            np.minimum(copies[row], copies).sum(1) / np.maximum(size[row], size)
            for row in range(len(names))
        ]
    )
    # Never joined with itself, nor with a cluster joined to another before.
    apart = -2.0
    np.fill_diagonal(likeness, apart)
    weight = np.ones(len(names))
    label = np.arange(len(names))
    while True:
        one, two = np.unravel_index(likeness.argmax(), likeness.shape)
        if likeness[one, two] < like:
            break
        joined = (weight[one] * likeness[one] + weight[two] * likeness[two]) / (
            weight[one] + weight[two]
        )
        likeness[one] = likeness[:, one] = joined
        likeness[one, one] = apart
        likeness[two] = likeness[:, two] = apart
        weight[one] += weight[two]
        label[label == two] = one
    inside: dict[int, list[str]] = {}
    for name, cluster in zip(names, label.tolist(), strict=True):
        inside.setdefault(cluster, []).append(name)
    ordered = sorted(inside.values(), key=lambda lists: (-len(lists), lists[0]))
    return {
        "like": like,
        "clusters": {
            name: number
            for name, number in sorted(
                (name, number) for number, lists in enumerate(ordered, start=1) for name in lists
            )
        },
        "held": [],
    }


# Champions of a cluster's decks.


def members(found: dict[str, Any]) -> dict[int, list[str]]:
    """Each cluster's decks, none held out."""
    held = set(found["held"])
    inside: dict[int, list[str]] = {}
    for deck, cluster in sorted(found["clusters"].items()):
        if deck not in held:
            inside.setdefault(cluster, []).append(deck)
    return inside


def cluster_weights(found: dict[str, Any], cluster: int, arm: str = "clusters") -> dict[str, float]:
    """`train --self-play-weights` of a champion of ``cluster``: a deck of the cluster in
    the learner's seat, each alike, and a deck of the pool in the other, by ``arm``
    (`other_seat`): each cluster alike, or by the root of its decks; none held out in either."""
    own = members(found)[cluster]
    others = other_seat(found, arm)
    each = {f"{deck}>{other}": others[other] / len(own) for deck in own for other in others}
    return dict(sorted(each.items()))


def pairing_weights(found: dict[str, Any], cluster: int, against: int) -> dict[str, float]:
    """`train --self-play-weights` of a specialist of a pairing of clusters: a deck of
    ``cluster`` in the learner's seat and one of ``against`` in the other, each pair alike;
    none held out in either."""
    own, others = (members(found)[one] for one in (cluster, against))
    return {f"{deck}>{other}": 1 / (len(own) * len(others)) for deck in own for other in others}


def cluster_of(found: dict[str, Any], named: str) -> int:
    """A cluster by its number, or by the name of a deck of it."""
    cluster = found["clusters"].get(named)
    if cluster is None and named.isdigit() and int(named) in found["clusters"].values():
        cluster = int(named)
    if cluster is None:
        raise SystemExit(f"{named} is no cluster, nor a deck of one")
    return int(cluster)


def measured(found: dict[str, Any], cluster: int, count: int, seed: int) -> dict[str, list[str]]:
    """The decks a champion of ``cluster`` is measured on: the cluster's test deck,
    ``count`` more of its decks drawn at random, and its decks held out."""
    test = [deck for deck in found["test"] if found["clusters"][deck] == cluster]
    others = [deck for deck in members(found)[cluster] if deck not in test]
    held = sorted(deck for deck in found["held"] if found["clusters"][deck] == cluster)
    return {"test": test, "drawn": sorted(random.Random(seed).sample(others, count)), "held": held}


# Champions distilled on-policy.


def taught_decks(found: dict[str, Any], taught: list[int], teachers: str) -> dict[int, list[str]]:
    """The decks each taught cluster's teachers teach: by ``clusters`` the cluster's,
    none held out, its champion's; by ``single`` its test decks, each its own
    champion's."""
    if teachers not in TEACHERS:
        raise SystemExit(f"teachers are one of {', '.join(TEACHERS)}, not {teachers}")
    inside = members(found)
    if teachers == "clusters":
        return {cluster: inside[cluster] for cluster in taught}
    tests = {
        cluster: [d for d in found["test"] if found["clusters"][d] == cluster] for cluster in taught
    }
    if not all(tests.values()):
        raise SystemExit("a taught cluster has a test deck or more")
    return tests


def distill_weights(
    found: dict[str, Any], taught: list[int], share: float, teachers: str = "clusters",
    learner: str = "all",
) -> dict[str, float]:  # fmt: skip
    """`train --self-play-weights` of the student the teachers of ``taught`` are
    distilled into: in the learner's seat, by ``all``, every deck not held out, those the
    teachers teach at ``share`` times another's share, or, by ``taught``, those alone,
    each alike; in the other seat a deck of the pool, each cluster alike and each deck of
    a cluster alike; never a deck held out."""
    if learner not in LEARNERS:
        raise SystemExit(f"the learner's seat is one of {', '.join(LEARNERS)}, not {learner}")
    inside = members(found)
    more = {deck for decks in taught_decks(found, taught, teachers).values() for deck in decks}
    seat = {deck: share if deck in more else 1.0 for decks in inside.values() for deck in decks}
    if learner == "taught":
        seat = {deck: 1.0 for deck in more}
    total = sum(seat.values())
    other = {deck: 1.0 / (len(inside) * len(decks)) for decks in inside.values() for deck in decks}
    return {
        f"{deck}>{against}": seat[deck] / total * weight
        for deck in sorted(seat)
        for against, weight in sorted(other.items())
    }


def distill_teachers(
    found: dict[str, Any], taught: list[int], champions: list[str], teachers: str = "clusters"
) -> list[dict[str, Any]]:
    """`train --distill-teachers`: each teacher and the decks it teaches: by
    ``clusters`` each taught cluster's champion, those of its cluster it trained, none
    held out; by ``single`` each test deck's own champion, that deck alone, the test
    decks of the taught clusters in their order (one champion a test deck)."""
    decks = taught_decks(found, taught, teachers)
    if teachers == "clusters":
        if len(taught) != len(champions):
            raise SystemExit("one champion a taught cluster")
        return [
            {"checkpoint": champion, "decks": decks[cluster]}
            for cluster, champion in zip(taught, champions, strict=True)
        ]
    each = [deck for cluster in taught for deck in decks[cluster]]
    if len(each) != len(champions):
        raise SystemExit("one champion a taught test deck")
    return [
        {"checkpoint": champion, "decks": [deck]}
        for deck, champion in zip(each, champions, strict=True)
    ]


def others(
    found: dict[str, Any], taught: list[int], seed: int, among: str = "untaught",
    per_cluster: int = 1,
) -> list[str]:  # fmt: skip
    """A deck drawn at random from each cluster not taught (``untaught``), or from every
    cluster but never a test deck (``all``: where each cluster's test deck is taught),
    none held out and none that fills the engine's memory: the rest of the pool,
    measured. ``per_cluster`` decks of each where more than one, drawn together."""
    if among not in AMONG:
        raise SystemExit(f"the rest is drawn among {', '.join(AMONG)}, not {among}")
    drawing = random.Random(seed)
    tests = set(found["test"])
    drawn = []
    for cluster, decks in sorted(members(found).items()):
        if among != "all" and cluster in taught:
            continue
        open_ = [d for d in decks if d not in HEAVY and (among != "all" or d not in tests)]
        if per_cluster == 1:
            drawn.append(drawing.choice(open_))
            continue
        if len(open_) < per_cluster:
            raise SystemExit(f"cluster {cluster} has {len(open_)} decks to draw, not {per_cluster}")
        drawn += sorted(drawing.sample(open_, per_cluster))
    return drawn


def teachers(found: dict[str, Any], per_cluster: int = 1, seed: int = 2012) -> dict[str, Any]:
    """The clusters with ``per_cluster`` test decks in each: the first chosen as `chosen`
    chose them for the largest, its game Deck nearest the cluster's mean strength; the
    others drawn at random among its other game Decks. Never one that fills the engine's
    memory nor one held out (which stay unplayed); the rest as it was."""
    if per_cluster < 1:
        raise SystemExit("a cluster has a test deck or more")
    held = set(found["held"])
    strength = found["strength"]
    drawing = random.Random(seed)
    test = []
    for cluster, decks in sorted(_all_members(found).items()):
        mean = sum(strength[deck] for deck in decks) / len(decks)
        candidates = [
            deck for deck in decks
            if deck.startswith("game-") and deck not in HEAVY and deck not in held
        ]  # fmt: skip
        if len(candidates) < per_cluster:
            raise SystemExit(f"cluster {cluster} has too few game Decks to teach")
        first = min(candidates, key=lambda deck: (abs(strength[deck] - mean), deck))
        others = [deck for deck in candidates if deck != first]
        test += [first, *sorted(drawing.sample(others, per_cluster - 1))]
    return {**found, "test": test}


def every(found: dict[str, Any], first: list[str]) -> dict[str, Any]:
    """Every deck that takes a learner's seat a test deck, for a champion of each to
    teach it: ``first`` (the teachers before) in their order, then the rest by name;
    none held out and none that fills the engine's memory."""
    eligible = [d for d in sorted(found["clusters"]) if d not in set(found["held"]) | HEAVY]
    unknown = [d for d in first if d not in eligible]
    if unknown:
        raise SystemExit(f"not decks that take a learner's seat: {' '.join(unknown)}")
    return {**found, "test": [*first, *(d for d in eligible if d not in set(first))]}


def _all_members(found: dict[str, Any]) -> dict[int, list[str]]:
    """Each cluster's decks, those held out among them."""
    inside: dict[int, list[str]] = {}
    for deck, cluster in sorted(found["clusters"].items()):
        inside.setdefault(cluster, []).append(deck)
    return inside


def slides_reading(value: float, error: float) -> str:
    if value - ERRORS * error >= SLIDES:
        return "holds"
    if value + ERRORS * error <= SLIDES:
        return "slides"
    return "not told apart"


def distilled_report(
    found: dict[str, Any], directory: Path, before: Path, taught: list[int], names: list[str],
    runs: Path | None = None, teachers: str = "clusters",
) -> dict[str, Any]:  # fmt: skip
    """The measure of the champions distilled in ``directory``, for each of ``names``
    (`student-POINT` or `merge`): on the taught decks measured the fraction of each
    champion's gain kept, beside ``before``'s start and champion on the same deals
    (`cluster-1920.json` by ``clusters``, `single.json` by ``single``); the gain over the
    start of the taught clusters' other decks measured, not taught, and of those held
    out; and on the other clusters' decks the gain over the start."""
    clusters, held = found["clusters"], set(found["held"])
    taught_by = taught_decks(found, taught, teachers)
    result: dict[str, Any] = {"names": {}, "hours": None, "divergence": {}, "teachers": teachers}
    for name in names:
        keeps, loses, never, untaught, rest = [], [], [], [], []
        by_cluster: dict[int, dict[str, list[tuple[float, float]]]] = {}
        decks: dict[str, Any] = {}
        for cluster in taught:
            folder = directory / f"cluster-{cluster}"
            if not folder.is_dir():
                continue
            parts = by_cluster.setdefault(cluster, {"ours": [], "champion": []})
            for place in sorted(folder.iterdir()):
                ours_path = place / f"{name}.json"
                start_path = before / f"cluster-{cluster}" / place.name / "start.json"
                champion_path = (
                    before / f"cluster-{cluster}" / place.name / CHAMPION_FILES[teachers]
                )
                if not ours_path.is_file() or not start_path.is_file():
                    continue
                # A student measured on fewer games than before is read on before's
                # first deals alone: the same deals.
                ours = shares(ours_path)
                cut = fewest(ours, held)
                start = shares(start_path, cut)
                met = [o for o in start if o not in held]
                told: dict[str, Any] = {"gain": gain(ours, start, clusters, met, True)}
                if place.name in held:
                    never.append(told["gain"])
                elif place.name not in taught_by[cluster]:
                    untaught.append(told["gain"])
                elif champion_path.is_file():
                    champion = shares(champion_path, cut)
                    told["champion"] = gain(champion, start, clusters, met, True)
                    keeps.append(kept(ours, champion, start, clusters, met, KEEPS))
                    loses.append(kept(ours, champion, start, clusters, met, LOSES))
                    parts["ours"].append(told["gain"])
                    parts["champion"].append(told["champion"])
                decks[f"{cluster} {place.name}"] = told
        for place in sorted((directory / "others").glob("*")):
            ours_path, start_path = place / f"{name}.json", place / "start.json"
            if ours_path.is_file() and start_path.is_file():
                start, ours = shares(start_path), shares(ours_path)
                met = [o for o in start if o not in held]
                rest.append(gain(ours, start, clusters, met, True))
                decks[f"other {place.name}"] = {"gain": rest[-1]}
        # The decks held out of every champion's and the student's duels, each in the
        # learner's seat against the decks met: decks never trained on.
        unseen = []
        for place in sorted((directory / "held").glob("*")):
            ours_path, start_path = place / f"{name}.json", place / "start.json"
            if ours_path.is_file() and start_path.is_file():
                start, ours = shares(start_path), shares(ours_path)
                met = [o for o in start if o not in held]
                unseen.append(gain(ours, start, clusters, met, True))
                decks[f"held {place.name}"] = {"gain": unseen[-1]}
        entry: dict[str, Any] = {"decks": decks}
        if keeps:
            entry["keeps"], entry["loses"] = pooled(keeps), pooled(loses)
            entry["reading 1"] = keeps_reading(entry["keeps"], entry["loses"])
            entry["clusters"] = {
                cluster: {"ours": pooled(parts["ours"]), "champion": pooled(parts["champion"])}
                for cluster, parts in by_cluster.items()
                if parts["ours"]
            }
        if rest:
            entry["rest"] = pooled(rest)
            entry["reading 2"] = slides_reading(*entry["rest"])
        if untaught:
            entry["untaught"] = pooled(untaught)
        if never:
            entry["held"] = pooled(never)
        if unseen:
            entry["unseen"] = pooled(unseen)
        result["names"][name] = entry
    metrics = None if runs is None else runs / "student" / "metrics.jsonl"
    if metrics is not None and metrics.is_file():
        rows = [json.loads(line) for line in metrics.read_text().splitlines() if line]
        result["hours"] = sum(float(row.get("wall_seconds", 0.0)) for row in rows) / 3600
        names_kept = sorted({key for row in rows for key in row if key.startswith("distill_")})
        result["divergence"] = {
            key: [row[key] for row in rows if key in row][-1]
            for key in names_kept
            if key.endswith("divergence")
        }
    return result


def distilled_shown(result: dict[str, Any], names: list[str], read: str) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.1f} ± {pair[1] * 100:.1f}"

    last = result["names"][read]
    lines = []
    if "reading 1" in last:
        lines.append(
            f"1. The student keeps a champion's gain: {last['reading 1']}. Its gain less three "
            f"quarters of the champion's: {p(last['keeps'])} points; less half of it: "
            f"{p(last['loses'])}; the champions' decks pooled."
        )
    if "reading 2" in last:
        lines.append(
            f"2. The rest of the pool holds: {last['reading 2']}, {p(last['rest'])} points "
            "against the start over a deck of each other cluster."
        )
    lines.append("Each measured (each cluster: the gain / its champion's, the share kept):")
    for name in names:
        entry = result["names"].get(name, {})
        parts = [f"  {name}:"]
        for cluster, told in entry.get("clusters", {}).items():
            share = told["ours"][0] / told["champion"][0] if told["champion"][0] else math.nan
            parts.append(
                f"cluster {cluster} {p(told['ours'])} / {p(told['champion'])} ({share:.2f});"
            )
        if "reading 1" in entry:
            parts.append(f"reading 1 {entry['reading 1']};")
        if "untaught" in entry:
            parts.append(f"the taught clusters' decks not taught {p(entry['untaught'])};")
        if "held" in entry:
            parts.append(f"held out {p(entry['held'])};")
        if "rest" in entry:
            parts.append(f"the rest {p(entry['rest'])} ({entry['reading 2']})")
        if "unseen" in entry:
            parts[-1] += "" if parts[-1].endswith(";") else ";"
            parts.append(f"the decks held out, never trained on, {p(entry['unseen'])}")
        lines.append(" ".join(parts))
    if result.get("hours") is not None:
        lines.append(f"  the student: {result['hours']:.1f} hours of updates")
    for key, value in result.get("divergence", {}).items():
        lines.append(f"  {key} at the end: {value:.4f}")
    return "\n".join(lines)


# How short a champion can be.


def lengths_report(
    found: dict[str, Any],
    directory: Path,
    decks: list[str],
    points: list[int],
    arm: str = "single",
) -> dict[str, Any]:
    """Each champion's gain on its deck's suite at each of ``points`` (its single
    checkpoint, ``DECK/single-POINT.json``, or with ``arm`` "clusters" its mean of
    the last checkpoints there, ``DECK/clusters-POINT.json``) and at its mean of 960
    (``DECK/clusters-960.json``), against the start (``DECK/start.json``), each
    cluster alike; and, the decks pooled, each point's gain, its share of the last
    point's and what the last adds to it (its error as if the two were measured
    apart, which overstates it: both are played on the same deals)."""
    clusters, held = found["clusters"], set(found["held"])
    result: dict[str, Any] = {"decks": {}, "pooled": {}}
    by_point: dict[int, list[tuple[float, float]]] = {point: [] for point in points}
    for deck in decks:
        folder = directory / deck
        start_path = folder / "start.json"
        if not start_path.is_file():
            continue
        start = shares(start_path)
        met = [o for o in start if o not in held]
        told: dict[str, Any] = {}
        for point in points:
            path = folder / f"{arm}-{point}.json"
            if path.is_file():
                told[str(point)] = gain(shares(path), start, clusters, met, True)
                by_point[point].append(told[str(point)])
        mean = folder / "clusters-960.json"
        if arm != "clusters" and mean.is_file():
            told["mean 960"] = gain(shares(mean), start, clusters, met, True)
        result["decks"][deck] = told
    last = points[-1]
    if by_point[last]:
        whole = pooled(by_point[last])
        for point in points:
            if len(by_point[point]) == len(by_point[last]):
                value = pooled(by_point[point])
                result["pooled"][str(point)] = {
                    "gain": value,
                    "share": value[0] / whole[0] if whole[0] else math.nan,
                    "last adds": (whole[0] - value[0], math.hypot(whole[1], value[1])),
                }
    return result


def lengths_shown(result: dict[str, Any], points: list[int]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.1f} ± {pair[1] * 100:.1f}"

    lines = [f"The champions pooled, each point's gain and its share of {points[-1]}'s:"]
    for point, told in result["pooled"].items():
        line = f"  {point} updates: {p(told['gain'])} points, {told['share']:.2f}"
        if point != str(points[-1]):
            line += f"; {points[-1]} adds {p(told['last adds'])}"
        lines.append(line)
    if any("mean 960" in told for told in result["decks"].values()):
        lines.append("Each champion (and its mean of 960, which teaches):")
    else:
        lines.append("Each champion:")
    for deck, told in result["decks"].items():
        parts = [f"{point}: {p(told[str(point)])}" for point in points if str(point) in told]
        if "mean 960" in told:
            parts.append(f"mean 960: {p(told['mean 960'])}")
        lines.append(f"  {deck}: " + "; ".join(parts))
    return "\n".join(lines)


# Champions of decks no network was trained on (experiments/2026-12-06-new-deck-champions.md).


def new_decks_report(
    found: dict[str, Any], directory: Path, names: list[str], before: Path | None = None
) -> dict[str, Any]:
    """The measure of the champions of the test decks in ``directory``, decks no network
    was trained on: on each deck's suite, `DECK/start.json`, `DECK/clusters-960.json` and
    a file for each of ``names``, the gain of the champion and of each of ``names`` over
    the start against the decks met, each cluster alike; the decks pooled, the share of
    the champions' gains each of ``names`` keeps, read by the distillation's marks; and,
    with ``before`` (`cluster-N/DECK/start.json` and `single.json`, the champions a
    student was taught by), those champions' gains on their own decks beside."""
    clusters, held = found["clusters"], set(found["held"])
    result: dict[str, Any] = {"decks": {}, "names": {}, "teachers": None}
    parts: dict[str, dict[str, list[tuple[float, float]]]] = {
        name: {"gain": [], "champion": [], "keeps": [], "loses": []} for name in names
    }
    for deck in found["test"]:
        start_path = directory / deck / "start.json"
        champion_path = directory / deck / "clusters-960.json"
        if not start_path.is_file() or not champion_path.is_file():
            continue
        start, champion = shares(start_path), shares(champion_path)
        met = [o for o in start if o not in held]
        told: dict[str, Any] = {"champion": gain(champion, start, clusters, met, True)}
        for name in names:
            path = directory / deck / f"{name}.json"
            if not path.is_file():
                continue
            ours = shares(path)
            told[name] = gain(ours, start, clusters, met, True)
            parts[name]["gain"].append(told[name])
            parts[name]["champion"].append(told["champion"])
            parts[name]["keeps"].append(kept(ours, champion, start, clusters, met, KEEPS))
            parts[name]["loses"].append(kept(ours, champion, start, clusters, met, LOSES))
        result["decks"][deck] = told
    if result["decks"]:
        result["champion"] = pooled([told["champion"] for told in result["decks"].values()])
    for name, each in parts.items():
        if not each["gain"]:
            continue
        ours, theirs = pooled(each["gain"]), pooled(each["champion"])
        keeps, loses = pooled(each["keeps"]), pooled(each["loses"])
        result["names"][name] = {
            "decks": len(each["gain"]), "gain": ours, "champion": theirs,
            "share": ours[0] / theirs[0] if theirs[0] else math.nan,
            "keeps": keeps, "loses": loses, "reading": keeps_reading(keeps, loses),
        }  # fmt: skip
    if before is not None:
        gains = []
        for place in sorted(before.glob("cluster-*/*")):
            start_path, champion_path = place / "start.json", place / "single.json"
            if start_path.is_file() and champion_path.is_file():
                start = shares(start_path)
                met = [o for o in start if o not in held]
                gains.append(gain(shares(champion_path), start, clusters, met, True)[0])
        if gains:
            mean = sum(gains) / len(gains)
            deviation = math.sqrt(sum((g - mean) ** 2 for g in gains) / max(len(gains) - 1, 1))
            result["teachers"] = {
                "decks": len(gains), "mean": mean, "deviation": deviation,
                "under": {
                    deck: sum(g < told["champion"][0] for g in gains) / len(gains)
                    for deck, told in result["decks"].items()
                },
            }  # fmt: skip
    return result


def new_decks_shown(result: dict[str, Any], names: list[str]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.1f} ± {pair[1] * 100:.1f}"

    lines = []
    for name in names:
        entry = result["names"].get(name)
        if entry is None:
            continue
        lines.append(
            f"{name} keeps a new deck's champion's gain: {entry['reading']}. It keeps "
            f"{entry['share']:.2f} of the gains ({p(entry['gain'])} of {p(entry['champion'])} "
            f"points); its gain less three quarters of the champion's {p(entry['keeps'])}, "
            f"less half of it {p(entry['loses'])}; {entry['decks']} decks pooled."
        )
    if "champion" in result:
        lines.append(f"The champions' gain, the decks pooled: {p(result['champion'])} points.")
    lines.append("Each deck (the champion's gain; each network's and its share of it):")
    for deck, told in result["decks"].items():
        parts = [f"  {deck}: champion {p(told['champion'])};"]
        for name in names:
            if name in told:
                whole = told["champion"][0]
                share = told[name][0] / whole if whole else math.nan
                parts.append(f"{name} {p(told[name])} ({share:.2f});")
        lines.append(" ".join(parts))
    teachers = result.get("teachers")
    if teachers:
        lines.append(
            f"Beside, the champions that taught, each on its own deck: {teachers['mean'] * 100:+.1f}"
            f" points on average, {teachers['deviation'] * 100:.1f} their deviation, "
            f"{teachers['decks']} decks; "
            + ", ".join(
                f"{deck}'s over {share:.0%} of theirs" for deck, share in teachers["under"].items()
            )
        )
    return "\n".join(lines)


# The report.


def shares(path: Path, games: int | None = None) -> dict[str, tuple[float, int]]:
    """Each opponent's share of the games won and the games, of a measure. With
    ``games``, the decks met alone, and of them only the first ``games`` deals against
    each where the measure played more (`first_deals`): a measure of fewer games played
    the first of its deals (`cut_suite`)."""
    (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
    found = {}
    for name, case in record["evaluation_suite"].items():
        if games is not None and not name.endswith("-vs-met-checkpoint"):
            continue
        told_each = case["by_opponent"]
        if games is not None and any(int(told["games"]) > games for told in told_each.values()):
            found.update(first_deals(path, name, case, games))
            continue
        for opponent, told in told_each.items():
            played = int(told["games"])
            won = told["wins"] + 0.5 * (played - told["wins"] - told["losses"])
            found[opponent] = (won / max(played, 1), played)
    return found


def first_deals(
    path: Path, name: str, case: dict[str, Any], games: int
) -> dict[str, tuple[float, int]]:
    """A case's share against each opponent over its first ``games`` deals, from how
    each of its games ended: they are told in the order they were dealt, each
    opponent's together in the order of its tally (`evaluation.summarize_results`), which
    the tally of each opponent's games checks."""
    outcomes = case.get("outcomes")
    if outcomes is None:
        raise SystemExit(f"{path}: {name} tells no game's end, so no deal of it is told")
    played = {int(told["games"]) for told in case["by_opponent"].values()}
    if len(played) != 1 or len(outcomes) != next(iter(played)) * len(case["by_opponent"]):
        raise SystemExit(f"{path}: {name} played its opponents unevenly")
    each = next(iter(played))
    found = {}
    for place, (opponent, told) in enumerate(case["by_opponent"].items()):
        theirs = outcomes[place * each : (place + 1) * each]
        if theirs.count("win") != told["wins"] or theirs.count("loss") != told["losses"]:
            raise SystemExit(f"{path}: {name}'s games against {opponent} are not told together")
        first = theirs[:games]
        won = first.count("win") + 0.5 * (len(first) - first.count("win") - first.count("loss"))
        found[opponent] = (won / len(first), len(first))
    return found


def fewest(measured: dict[str, tuple[float, int]], held: set[str]) -> int | None:
    """The fewest games a measure played against a deck met, none where it met none."""
    played = [games for opponent, (_, games) in measured.items() if opponent not in held]
    return min(played) if played else None


def gain(
    ours: dict[str, tuple[float, int]], theirs: dict[str, tuple[float, int]],
    clusters: dict[str, int], opponents: list[str], by_cluster: bool,
) -> tuple[float, float]:  # fmt: skip
    """The mean of ours less theirs over ``opponents`` (both on the same deals), each
    cluster alike or each deck alike, and its standard error over the opponents."""
    gaps = {o: ours[o][0] - theirs[o][0] for o in opponents if o in ours and o in theirs}
    return spread(gaps, clusters, by_cluster)


def spread(
    gaps: dict[str, float], clusters: dict[str, int], by_cluster: bool
) -> tuple[float, float]:
    """The mean of ``gaps``, each cluster alike or each deck alike, and its standard
    error over the opponents."""
    if not gaps:
        return math.nan, math.nan
    if by_cluster:
        inside: dict[int, list[str]] = {}
        for o in gaps:
            inside.setdefault(clusters[o], []).append(o)
        weight = {o: 1.0 / (len(inside) * len(group)) for group in inside.values() for o in group}
    else:
        weight = {o: 1.0 / len(gaps) for o in gaps}
    mean = sum(weight[o] * gaps[o] for o in gaps)
    # Each opponent's gap varies by its own games; the spread of the gaps about
    # their mean stands for it.
    variance = sum((gaps[o] - mean) ** 2 for o in gaps) / max(len(gaps) - 1, 1)
    return mean, math.sqrt(variance * sum(w * w for w in weight.values()))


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


def kept(
    ours: dict[str, tuple[float, int]], single: dict[str, tuple[float, int]],
    start: dict[str, tuple[float, int]], clusters: dict[str, int], opponents: list[str],
    fraction: float,
) -> tuple[float, float]:  # fmt: skip
    """The gain of ``ours`` less ``fraction`` of ``single``'s, both against ``start`` on
    the same deals, each cluster alike, and its standard error over the opponents."""
    gaps = {
        o: (ours[o][0] - start[o][0]) - fraction * (single[o][0] - start[o][0])
        for o in opponents
        if o in ours and o in single and o in start
    }
    return spread(gaps, clusters, True)


def cluster_gains_reading(value: float, error: float) -> str:
    if value - ERRORS * error >= CLUSTER_GAINS:
        return "gains"
    if value + ERRORS * error <= CLUSTER_DOES_NOT:
        return "does not"
    return "not told apart"


def keeps_reading(keeps: tuple[float, float], loses: tuple[float, float]) -> str:
    """Reading 2 of the champions of a cluster, from its gain less three quarters of the
    deck's own champion's (``keeps``) and less half of it (``loses``)."""
    if keeps[0] - ERRORS * keeps[1] >= 0.0:
        return "keeps it"
    if loses[0] + ERRORS * loses[1] <= 0.0:
        return "does not"
    return "not told apart"


def games_of(path: Path) -> dict[str, Any]:
    """How each game of a measure ended, case by case."""
    (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
    return {
        name: case.get("outcomes", case.get("by_opponent"))
        for name, case in record["evaluation_suite"].items()
    }


def champions_report(
    found: dict[str, Any], directory: Path, which: list[int], points: list[int],
    runs: Path | None = None, before: Path | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The measure of the champions of a cluster in ``directory``: each measured deck's
    gain at each point, the readings, the hours of each run and, with ``before``, whether
    the games of the morning's measure of a test deck play again as they did."""
    clusters, held = found["clusters"], set(found["held"])
    result: dict[str, Any] = {"points": {}, "decks": {}, "hours": {}, "again": {}}
    for point in points:
        trained, keeps, loses, never = [], [], [], []
        for cluster in which:
            folder = directory / f"cluster-{cluster}"
            for place in sorted(folder.iterdir()):
                path = place / f"cluster-{point}.json"
                if not (place / "start.json").is_file() or not path.is_file():
                    continue
                start, ours = shares(place / "start.json"), shares(path)
                met = [o for o in start if o not in held]
                told: dict[str, Any] = {"gain": gain(ours, start, clusters, met, True)}
                if (place / "single.json").is_file():
                    single = shares(place / "single.json")
                    told["single"] = gain(single, start, clusters, met, True)
                    told["keeps"] = kept(ours, single, start, clusters, met, KEEPS)
                    told["loses"] = kept(ours, single, start, clusters, met, LOSES)
                    keeps.append(told["keeps"])
                    loses.append(told["loses"])
                (never if place.name in held else trained).append(told["gain"])
                result["decks"].setdefault(f"{cluster} {place.name}", {})[point] = told
        entry: dict[str, Any] = {"trained": pooled(trained) if trained else (math.nan, math.nan)}
        entry["reading 1"] = cluster_gains_reading(*entry["trained"])
        if keeps:
            entry["keeps"], entry["loses"] = pooled(keeps), pooled(loses)
            entry["reading 2"] = keeps_reading(entry["keeps"], entry["loses"])
        if never:
            entry["held"] = pooled(never)
        result["points"][point] = entry
    for cluster in which:
        metrics = None if runs is None else runs / f"cluster-{cluster}" / "metrics.jsonl"
        if metrics is not None and metrics.is_file():
            rows = [json.loads(line) for line in metrics.read_text().splitlines() if line]
            result["hours"][cluster] = (
                sum(float(row.get("wall_seconds", 0.0)) for row in rows) / 3600
            )
        if before is None:
            continue
        for place in sorted((directory / f"cluster-{cluster}").iterdir()):
            if (place / "single.json").is_file() and (before / place.name).is_dir():
                result["again"][place.name] = {
                    name: games_of(place / mine) == games_of(before / place.name / theirs)
                    for name, mine, theirs in (
                        ("start", "start.json", "start.json"),
                        ("its own champion", "single.json", "clusters-960.json"),
                    )
                    if (before / place.name / theirs).is_file()
                }
    return result


def champions_shown(result: dict[str, Any], points: list[int]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.1f} ± {pair[1] * 100:.1f}"

    last = result["points"][points[-1]]
    lines = [
        (
            f"1. A champion of a cluster plays its decks better: {last['reading 1']}, "
            f"{p(last['trained'])} points against the start over the decks it trained that "
            "are measured, the clusters pooled."
        )
    ]
    if "reading 2" in last:
        lines.append(
            f"2. As much as a deck's own champion: {last['reading 2']}. Its gain less three "
            f"quarters of the deck's champion's: {p(last['keeps'])} points; less half of it: "
            f"{p(last['loses'])}; the test decks pooled."
        )
    lines.append("At each point (the decks trained / the readings' measures / those held out):")
    for point, entry in result["points"].items():
        line = f"  {point}: trained {p(entry['trained'])} ({entry['reading 1']})"
        if "reading 2" in entry:
            line += f"; less 3/4 {p(entry['keeps'])}, less 1/2 {p(entry['loses'])}"
            line += f" ({entry['reading 2']})"
        if "held" in entry:
            line += f"; held out {p(entry['held'])}"
        lines.append(line)
    lines.append("Each deck, its gain against the start (and its own champion's):")
    for deck, told in result["decks"].items():
        parts = []
        for point, found in told.items():
            part = f"{point}: {p(found['gain'])}"
            if "single" in found:
                part += f" (its own champion {p(found['single'])})"
            parts.append(part)
        lines.append(f"  cluster {deck}: " + "; ".join(parts))
    for cluster, hours in result["hours"].items():
        lines.append(f"  the champion of cluster {cluster}: {hours:.1f} hours of updates")
    for deck, again in result["again"].items():
        lines.append(
            f"  {deck}, the morning's games played again: "
            + ", ".join(
                f"{name} {'as they were' if same else 'NOT as they were'}"
                for name, same in again.items()
            )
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
    telling_kinds = commands.add_parser("kinds")
    telling_kinds.add_argument("lists", type=Path)
    telling_kinds.add_argument("--like", type=float, default=LIKE)
    telling_kinds.add_argument("--output", type=Path, required=True)
    weighing = commands.add_parser("weights")
    weighing.add_argument("clusters", type=Path)
    weighing.add_argument("deck")
    weighing.add_argument("arm", choices=SHARES)
    weighing.add_argument("--output", type=Path, required=True)
    measuring = commands.add_parser("suite")
    measuring.add_argument("clusters", type=Path)
    measuring.add_argument("deck")
    measuring.add_argument("--games", type=int, default=16)
    measuring.add_argument("--held-games", type=int, default=64)
    measuring.add_argument("--output", type=Path, required=True)
    cutting = commands.add_parser("cut-suite")
    cutting.add_argument("suite", type=Path)
    cutting.add_argument("--games", type=int, required=True)
    cutting.add_argument("--output", type=Path, required=True)
    reporting = commands.add_parser("report")
    reporting.add_argument("clusters", type=Path)
    reporting.add_argument("directory", type=Path)
    reporting.add_argument("--points", type=int, nargs="+", default=[480, 960])
    whole = commands.add_parser("cluster-weights")
    whole.add_argument("clusters", type=Path)
    whole.add_argument("cluster", help="its number, or a deck of it")
    whole.add_argument("--arm", choices=SHARES, default="clusters")
    whole.add_argument("--against", help="a cluster, or a deck of it: the other seat's decks")
    whole.add_argument("--output", type=Path, required=True)
    naming = commands.add_parser("measured")
    naming.add_argument("clusters", type=Path)
    naming.add_argument("cluster", type=int)
    naming.add_argument("--count", type=int, default=7)
    naming.add_argument("--seed", type=int, default=2012)
    champions = commands.add_parser("champions-report")
    champions.add_argument("clusters", type=Path)
    champions.add_argument("directory", type=Path)
    champions.add_argument("--which", type=int, nargs="+", default=[1, 2])
    champions.add_argument("--points", type=int, nargs="+", default=[960, 1920])
    champions.add_argument("--runs", type=Path, default=None)
    champions.add_argument("--before", type=Path, default=None)
    weighing_student = commands.add_parser("distill-weights")
    weighing_student.add_argument("clusters", type=Path)
    weighing_student.add_argument("--taught", type=int, nargs="+", default=[1, 2])
    weighing_student.add_argument("--share", type=float, default=SHARE)
    weighing_student.add_argument("--teachers", choices=TEACHERS, default="clusters")
    weighing_student.add_argument("--learner", choices=LEARNERS, default="all")
    weighing_student.add_argument("--output", type=Path, required=True)
    naming_teachers = commands.add_parser("distill-teachers")
    naming_teachers.add_argument("clusters", type=Path)
    naming_teachers.add_argument("--taught", type=int, nargs="+", default=[1, 2])
    naming_teachers.add_argument("--teachers", choices=TEACHERS, default="clusters")
    naming_teachers.add_argument("--checkpoints", nargs="+", required=True)
    naming_teachers.add_argument("--output", type=Path, required=True)
    drawing_others = commands.add_parser("others")
    drawing_others.add_argument("clusters", type=Path)
    drawing_others.add_argument("--taught", type=int, nargs="+", default=[1, 2])
    drawing_others.add_argument("--seed", type=int, default=2012)
    drawing_others.add_argument("--among", choices=AMONG, default="untaught")
    drawing_others.add_argument("--per-cluster", type=int, default=1)
    new_decks = commands.add_parser("new-decks-report")
    new_decks.add_argument("clusters", type=Path)
    new_decks.add_argument("directory", type=Path)
    new_decks.add_argument("--names", nargs="+", default=["37m-record", "16m-record"])
    new_decks.add_argument("--before", type=Path, default=None)
    lengths = commands.add_parser("lengths-report")
    lengths.add_argument("clusters", type=Path)
    lengths.add_argument("directory", type=Path)
    lengths.add_argument("--points", type=int, nargs="+", default=[120, 240, 480, 960])
    lengths.add_argument("--arm", choices=("single", "clusters"), default="single")
    lengths.add_argument("--output", type=Path, default=None)
    teaching = commands.add_parser("teachers")
    teaching.add_argument("clusters", type=Path)
    teaching.add_argument("--per-cluster", type=int, default=1)
    teaching.add_argument("--seed", type=int, default=2012)
    teaching.add_argument("--output", type=Path, required=True)
    everything = commands.add_parser("every")
    everything.add_argument("clusters", type=Path)
    everything.add_argument("--first", type=Path, required=True)
    everything.add_argument("--output", type=Path, required=True)
    for command in ("distilled-report", "merge-keeps"):
        reading = commands.add_parser(command)
        reading.add_argument("clusters", type=Path)
        reading.add_argument("directory", type=Path)
        reading.add_argument("--before", type=Path, required=True)
        reading.add_argument("--taught", type=int, nargs="+", default=[1, 2])
        reading.add_argument("--points", type=int, nargs="+", default=[240, 480])
        reading.add_argument("--runs", type=Path, default=None)
        reading.add_argument("--teachers", choices=TEACHERS, default="clusters")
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
    elif args.command == "kinds":
        from tournament_lists import main_decks

        found = kinds(main_decks(args.lists), args.like)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(found, indent=1) + "\n", encoding="utf8")
        sizes = Counter(found["clusters"].values())
        print(
            f"{len(found['clusters'])} lists of {len(sizes)} kinds, "
            f"{', '.join(str(count) for _, count in sorted(sizes.items()))}"
        )
    elif args.command == "weights":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        args.output.write_text(json.dumps(weights(found, args.deck, args.arm)) + "\n")
    elif args.command == "suite":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        args.output.write_text(
            json.dumps(suite(found, args.deck, args.games, args.held_games), indent=1) + "\n"
        )
    elif args.command == "cut-suite":
        measured_suite = json.loads(args.suite.read_text(encoding="utf8"))
        args.output.write_text(json.dumps(cut_suite(measured_suite, args.games), indent=1) + "\n")
    elif args.command == "cluster-weights":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        cluster = cluster_of(found, args.cluster)
        shares = (
            cluster_weights(found, cluster, args.arm)
            if args.against is None
            else pairing_weights(found, cluster, cluster_of(found, args.against))
        )
        args.output.write_text(json.dumps(shares) + "\n")
    elif args.command == "measured":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        print(json.dumps(measured(found, args.cluster, args.count, args.seed)))
    elif args.command == "distill-weights":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        made = distill_weights(found, args.taught, args.share, args.teachers, args.learner)
        args.output.write_text(json.dumps(made) + "\n")
    elif args.command == "distill-teachers":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        made = distill_teachers(found, args.taught, args.checkpoints, args.teachers)
        args.output.write_text(json.dumps(made, indent=1) + "\n")
    elif args.command == "others":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        print(" ".join(others(found, args.taught, args.seed, args.among, args.per_cluster)))
    elif args.command == "new-decks-report":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        result = new_decks_report(found, args.directory, args.names, args.before)
        (args.directory / "report.json").write_text(json.dumps(result, indent=1) + "\n")
        print(new_decks_shown(result, args.names))
    elif args.command == "lengths-report":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        result = lengths_report(found, args.directory, found["test"], args.points, args.arm)
        output = args.output or args.directory / "lengths.json"
        output.write_text(json.dumps(result, indent=1) + "\n")
        print(lengths_shown(result, args.points))
    elif args.command == "teachers":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        made = teachers(found, args.per_cluster, args.seed)
        args.output.write_text(json.dumps(made, indent=1) + "\n", encoding="utf8")
        print(" ".join(made["test"]))
    elif args.command == "every":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        first = json.loads(args.first.read_text(encoding="utf8"))["test"]
        made = every(found, first)
        args.output.write_text(json.dumps(made, indent=1) + "\n", encoding="utf8")
        print(f"{len(made['test'])} test decks")
    elif args.command == "merge-keeps":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        result = distilled_report(
            found, args.directory, args.before, args.taught, ["merge"], None, args.teachers
        )
        print("merge" if result["names"]["merge"].get("reading 1") == "keeps it" else "start")
    elif args.command == "distilled-report":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        names = [f"student-{point}" for point in args.points] + ["merge"]
        result = distilled_report(
            found, args.directory, args.before, args.taught, names, args.runs, args.teachers
        )
        (args.directory / "report.json").write_text(json.dumps(result, indent=1) + "\n")
        print(distilled_shown(result, names, f"student-{args.points[-1]}"))
    elif args.command == "champions-report":
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        result = champions_report(
            found, args.directory, args.which, args.points, args.runs, args.before
        )
        (args.directory / "report.json").write_text(json.dumps(result, indent=1) + "\n")
        print(champions_shown(result, args.points))
    else:
        found = json.loads(args.clusters.read_text(encoding="utf8"))
        print(shown(report(found, args.directory, args.points), args.points))


if __name__ == "__main__":
    main()

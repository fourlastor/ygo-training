"""`tools/deck_clusters.py`: the decks clustered by their matchups, a champion's
weights and measure, and the report's readings, on numbers whose answers are known."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location("deck_clusters", ROOT / "tools/deck_clusters.py")
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)


def measure_file(path: Path, cases: dict[str, dict[str, tuple[int, int, int]]]) -> Path:
    """An `evaluate-suite` file of cases LEARNER-vs-..., each opponent's wins,
    losses and games."""
    suite = {
        name: {
            "by_opponent": {
                opponent: {"wins": w, "losses": l, "games": g}
                for opponent, (w, l, g) in told.items()
            }
        }
        for name, told in cases.items()
    }
    path.write_text(json.dumps({"records": [{"evaluation_suite": suite}]}))
    return path


def test_counts_add_up_the_cases_of_each_learner(tmp_path: Path) -> None:
    one = measure_file(tmp_path / "a.json", {"x-vs-each-checkpoint": {"y": (3, 4, 8)}})
    two = measure_file(tmp_path / "b.json", {"x-vs-each-checkpoint": {"y": (1, 1, 2)}})
    assert tool.counts([one, two]) == {"x": {"y": [4, 5, 10]}}


def strengths_only(learners: int = 12, opponents: int = 10) -> dict:
    """Results that are the two decks' strengths alone: no deck beats another more
    than their strengths say."""
    table = {}
    for i in range(learners):
        for j in range(opponents):
            logit = 0.3 * i - 0.2 * j
            p = 1.0 / (1.0 + np.exp(-logit))
            games = 1000
            wins = round(p * (games + 1) - 0.5)
            table.setdefault(f"d{i:02d}", {})[f"o{j:02d}"] = [wins, games - wins, games]
    return table


def test_what_is_left_of_strengths_alone_is_nothing() -> None:
    learners, opponents, left, strength = tool.residuals(strengths_only())
    assert len(learners) == 12 and len(opponents) == 10
    assert np.abs(left).max() < 0.01
    # The strongest learner wins most.
    assert strength.argmax() == 11


def test_two_kinds_of_deck_are_told_apart() -> None:
    # Half the learners beat the first half of the opponents and lose to the
    # other half; the other learners the other way about.
    generator = np.random.default_rng(1)
    table = {}
    for i in range(40):
        for j in range(30):
            good = (i < 20) == (j < 15)
            p = 0.7 if good else 0.3
            wins = int(generator.binomial(64, p))
            table.setdefault(f"d{i:02d}", {})[f"o{j:02d}"] = [wins, 64 - wins, 64]
    _, _, left, _ = tool.residuals(table)
    labels = tool.kmeans(tool.embedded(left, 4), 2, seed=3)
    first = set(labels[:20].tolist())
    assert len(first) == 1 and set(labels[20:].tolist()) == {1 - first.pop()}


def found_clusters() -> dict:
    return {
        "clusters": {"a": 0, "b": 0, "c": 0, "d": 1, "e": 2, "f": 2},
        "held": ["c"],
        "test": ["a"],
    }


def test_a_champion_meets_each_cluster_alike_and_no_deck_held_out() -> None:
    weights = tool.weights(found_clusters(), "a", "clusters")
    assert "a>c" not in weights
    assert sum(weights.values()) == pytest.approx(1.0)
    # Three clusters a third each; the first two decks of the first share theirs.
    assert weights["a>a"] == pytest.approx(1 / 6) and weights["a>b"] == pytest.approx(1 / 6)
    assert weights["a>d"] == pytest.approx(1 / 3)
    assert weights["a>e"] == pytest.approx(1 / 6)


def test_the_uniform_arm_meets_each_deck_alike() -> None:
    weights = tool.weights(found_clusters(), "a", "uniform")
    assert set(weights) == {"a>a", "a>b", "a>d", "a>e", "a>f"}
    assert all(w == pytest.approx(0.2) for w in weights.values())


def test_by_roots_a_cluster_is_met_by_the_square_root_of_its_decks() -> None:
    weights = tool.weights(found_clusters(), "a", "roots")
    assert sum(weights.values()) == pytest.approx(1.0)
    # Clusters of two decks met, one and two: a cluster of two is met not twice as often as the
    # one alone but the square root of it, its decks alike.
    pair = weights["a>a"] + weights["a>b"]
    assert weights["a>a"] == pytest.approx(weights["a>b"])
    assert pair == pytest.approx(math.sqrt(2) * weights["a>d"])
    assert weights["a>e"] + weights["a>f"] == pytest.approx(pair)


def test_lists_that_share_half_their_main_decks_are_a_kind() -> None:
    decks = {
        # Six of eight copies shared, then two of eight with the first two.
        "tl-00001": Counter({1: 3, 2: 3, 3: 2}),
        "tl-00002": Counter({1: 3, 2: 3, 4: 2}),
        "tl-00003": Counter({5: 3, 6: 3, 3: 2}),
        # As like the second as half, and not at all like the first: their mean is a quarter.
        "tl-00004": Counter({4: 2, 1: 1, 2: 1, 7: 3, 8: 1}),
        # A Deck of twice the cards holds all of the third's: half of the larger is shared.
        "tl-00005": Counter({5: 3, 6: 3, 3: 2, 9: 3, 10: 3, 11: 2}),
    }
    found = tool.kinds(decks)
    kinds = found["clusters"]
    assert kinds["tl-00001"] == kinds["tl-00002"]
    assert kinds["tl-00003"] == kinds["tl-00005"]
    assert len(set(kinds.values())) == 3
    # The largest first, by name where two are as large; none held out.
    assert [kinds[name] for name in sorted(kinds)] == [1, 1, 2, 3, 2]
    assert found["held"] == []
    # Any likeness at all joins them, in time; only the same Deck does at 1.
    assert len(set(tool.kinds(decks, 0.01)["clusters"].values())) == 1
    assert len(set(tool.kinds(decks, 1.0)["clusters"].values())) == 5


def test_the_tournament_lists_kinds_are_the_committed_ones() -> None:
    from tournament_lists import main_decks

    committed = json.loads(
        (ROOT / "data/deck-clusters/tournament-lists-2011.json").read_text(encoding="utf8")
    )
    assert tool.kinds(main_decks(ROOT / "data/decks/tournament-lists-2011")) == committed
    # The champions' two decks: of the largest kind, X-Sabers, and of a kind of two.
    sizes = Counter(committed["clusters"].values())
    assert len(sizes) == 60 and sum(sizes.values()) == 613
    assert sizes[committed["clusters"]["tl-00151"]] == 93
    assert sizes[committed["clusters"]["tl-25772"]] == 2


def test_the_measure_plays_the_decks_met_and_more_games_against_those_held_out() -> None:
    cases = tool.suite(found_clusters(), "a", 16, 64)["cases"]
    assert cases[0]["opponent"] == "a,b,d,e,f" and cases[0]["games"] == 16
    assert cases[1]["opponent"] == "c" and cases[1]["games"] == 64
    assert all(case["opponent_policy"] == "checkpoint" for case in cases)


def test_a_gain_each_cluster_alike_or_each_deck_alike() -> None:
    clusters = {"a": 0, "b": 0, "c": 1}
    ours = {"a": (0.6, 16), "b": (0.6, 16), "c": (0.3, 16)}
    theirs = {"a": (0.5, 16), "b": (0.5, 16), "c": (0.5, 16)}
    by_cluster, _ = tool.gain(ours, theirs, clusters, ["a", "b", "c"], True)
    by_deck, _ = tool.gain(ours, theirs, clusters, ["a", "b", "c"], False)
    assert by_cluster == pytest.approx((0.1 - 0.2) / 2)
    assert by_deck == pytest.approx((0.1 + 0.1 - 0.2) / 3)


@pytest.mark.parametrize(
    ("value", "error", "reading"),
    [(0.05, 0.01, "gains"), (0.04, 0.01, "not told apart"), (0.0, 0.004, "does not")],
)
def test_the_first_reading(value: float, error: float, reading: str) -> None:
    assert tool.gains_reading(value, error) == reading


@pytest.mark.parametrize(
    ("held", "met", "error", "reading"),
    [
        (0.05, 0.05, 0.01, "holds"),
        (0.0, 0.08, 0.005, "does not hold"),
        (0.025, 0.06, 0.01, "not told apart"),
    ],
)
def test_the_second_reading(held: float, met: float, error: float, reading: str) -> None:
    assert tool.holds_reading(held, met, error) == reading


def test_the_report_reads_a_measure(tmp_path: Path) -> None:
    found = found_clusters()
    deck = tmp_path / "a"
    deck.mkdir()
    opponents = ["a", "b", "d", "e", "f"]

    def file(name: str, rate: float, held_rate: float) -> None:
        cases = {
            "a-vs-met-checkpoint": {
                o: (round(16 * rate), 16 - round(16 * rate), 16) for o in opponents
            },
            "a-vs-held-checkpoint": {"c": (round(64 * held_rate), 64 - round(64 * held_rate), 64)},
        }
        measure_file(deck / f"{name}.json", cases)

    file("start", 0.5, 0.5)
    for arm in tool.ARMS:
        for point in (480, 960):
            file(f"{arm}-{point}", 0.75 if arm == "clusters" else 0.625, 0.75)
    result = tool.report(found, tmp_path, [480, 960])
    assert result["reading 1"][1] == pytest.approx(0.25)
    assert result["reading 3"][1] == pytest.approx(0.125)
    shown = tool.shown(result, [480, 960])
    assert "1. A champion plays its deck better against the pool: " in shown


def test_a_champion_of_a_cluster_plays_its_decks_against_the_pool_by_cluster() -> None:
    weights = tool.cluster_weights(found_clusters(), 0)
    # The cluster's decks but the one held out, each alike, against each cluster alike.
    assert {pair.split(">")[0] for pair in weights} == {"a", "b"}
    assert not any("c" in pair.split(">") for pair in weights)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["a>a"] == pytest.approx(1 / 12) and weights["b>d"] == pytest.approx(1 / 6)
    assert weights["b>f"] == pytest.approx(1 / 12)


def test_a_champion_of_a_theme_meets_each_kind_by_the_root_of_its_lists() -> None:
    found = found_clusters()
    weights = tool.cluster_weights(found, 0, "roots")
    assert sum(weights.values()) == pytest.approx(1.0)
    # Each of its decks has the champion's duels of its own, one of two decks half of them.
    for deck in ("a", "b"):
        own = tool.weights(found, deck, "roots")
        assert {pair for pair in weights if pair.startswith(f"{deck}>")} == set(own)
        assert all(weights[pair] == pytest.approx(share / 2) for pair, share in own.items())


def test_a_specialist_of_two_clusters_plays_any_deck_of_one_against_any_of_the_other() -> None:
    weights = tool.pairing_weights(found_clusters(), 0, 2)
    # Neither the deck held out nor a deck of a third cluster; each pair alike.
    assert set(weights) == {"a>e", "a>f", "b>e", "b>f"}
    assert all(share == pytest.approx(1 / 4) for share in weights.values())


def test_a_cluster_is_named_by_its_number_or_a_deck_of_it() -> None:
    found = {"clusters": {"tl-00001": 1, "tl-00002": 2}, "held": []}
    assert tool.cluster_of(found, "2") == tool.cluster_of(found, "tl-00002") == 2
    for no_such in ("3", "tl-00003"):
        with pytest.raises(SystemExit, match="is no cluster"):
            tool.cluster_of(found, no_such)


def test_a_champion_of_a_cluster_is_measured_on_its_test_deck_more_drawn_and_those_held() -> None:
    found = {
        "clusters": {"a": 0, "b": 0, "c": 0, "g": 0, "h": 0, "d": 1},
        "held": ["c", "d"],
        "test": ["a", "d"],
    }
    told = tool.measured(found, 0, 2, seed=2012)
    assert told["test"] == ["a"] and told["held"] == ["c"]
    assert len(told["drawn"]) == 2 and set(told["drawn"]) <= {"b", "g", "h"}
    assert told == tool.measured(found, 0, 2, seed=2012)


@pytest.mark.parametrize(
    ("value", "error", "reading"),
    [(0.03, 0.004, "gains"), (0.03, 0.006, "not told apart"), (0.0, 0.002, "does not")],
)
def test_the_champions_first_reading(value: float, error: float, reading: str) -> None:
    assert tool.cluster_gains_reading(value, error) == reading


@pytest.mark.parametrize(
    ("keeps", "loses", "reading"),
    [
        ((0.01, 0.004), (0.03, 0.004), "keeps it"),
        ((-0.03, 0.004), (-0.01, 0.004), "does not"),
        ((-0.01, 0.004), (0.01, 0.004), "not told apart"),
    ],
)
def test_the_champions_second_reading(keeps: tuple, loses: tuple, reading: str) -> None:
    assert tool.keeps_reading(keeps, loses) == reading


def test_the_champions_report_reads_a_measure(tmp_path: Path) -> None:
    found = found_clusters()
    opponents = ["a", "b", "d", "e", "f"]

    def file(path: Path, rate: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        won = round(64 * rate)
        cases = {
            "x-vs-met-checkpoint": {o: (won, 64 - won, 64) for o in opponents},
            "x-vs-held-checkpoint": {"c": (32, 32, 64)},
        }
        measure_file(path, cases)

    folder = tmp_path / "out" / "cluster-0"
    # The test deck: its own champion gains 0.2, the champion of its cluster 0.2 at its
    # end and 0.1 at its half; a deck drawn gains 0.05 at the end; the one held out 0.02.
    for name, rate in (("start", 0.5), ("single", 0.7), ("cluster-2", 0.6), ("cluster-4", 0.7)):
        file(folder / "a" / f"{name}.json", rate)
    for name, rate in (("start", 0.5), ("cluster-2", 0.5), ("cluster-4", 0.55)):
        file(folder / "b" / f"{name}.json", rate)
    for name, rate in (("start", 0.5), ("cluster-2", 0.5), ("cluster-4", 0.52)):
        file(folder / "c" / f"{name}.json", rate)
    before = tmp_path / "before" / "a"
    file(before / "start.json", 0.5)
    file(before / "clusters-960.json", 0.6)
    runs = tmp_path / "runs" / "cluster-0"
    runs.mkdir(parents=True)
    (runs / "metrics.jsonl").write_text("\n".join([json.dumps({"wall_seconds": 1200.0})] * 3))
    result = tool.champions_report(
        found, tmp_path / "out", [0], [2, 4], tmp_path / "runs", tmp_path / "before"
    )
    end, half = result["points"][4], result["points"][2]
    assert end["trained"][0] == pytest.approx((0.2 + 0.05) / 2, abs=0.01)
    assert end["reading 1"] == "gains"
    assert end["keeps"][0] == pytest.approx(0.2 - 0.75 * 0.2, abs=0.01)
    assert end["reading 2"] == "keeps it"
    assert half["reading 2"] == "does not"
    assert end["held"][0] == pytest.approx(0.02, abs=0.01)
    assert result["hours"][0] == pytest.approx(1.0)
    assert result["again"]["a"] == {"start": True, "its own champion": False}
    shown = tool.champions_shown(result, [2, 4])
    assert "1. A champion of a cluster plays its decks better: gains" in shown
    assert "2. As much as a deck's own champion: keeps it." in shown


# Champions distilled on-policy.


def test_the_student_plays_every_deck_the_taught_ones_more_and_none_held_out() -> None:
    weights = tool.distill_weights(found_clusters(), [0], 4.0)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert not any("c" in pair.split(">") for pair in weights)
    seat: dict[str, float] = {}
    for pair, weight in weights.items():
        seat[pair.split(">")[0]] = seat.get(pair.split(">")[0], 0.0) + weight
    # a and b of the taught cluster at four times d's, e's and f's share.
    assert seat["a"] == pytest.approx(4 * seat["d"]) and seat["b"] == pytest.approx(seat["a"])
    assert seat["e"] == pytest.approx(seat["d"])
    # The other seat by cluster: d alone is its cluster's.
    assert weights["a>d"] == pytest.approx(2 * weights["a>e"])


def test_each_taught_cluster_has_its_champion_and_the_decks_it_trained() -> None:
    teachers = tool.distill_teachers(found_clusters(), [0, 2], ["one.pt", "two.pt"])
    assert teachers == [
        {"checkpoint": "one.pt", "decks": ["a", "b"]},
        {"checkpoint": "two.pt", "decks": ["e", "f"]},
    ]
    with pytest.raises(SystemExit, match="one champion"):
        tool.distill_teachers(found_clusters(), [0], ["one.pt", "two.pt"])


def test_the_rest_of_the_pool_is_a_deck_of_each_other_cluster() -> None:
    drawn = tool.others(found_clusters(), [0], seed=2012)
    assert drawn[0] == "d" and drawn[1] in {"e", "f"} and len(drawn) == 2
    assert drawn == tool.others(found_clusters(), [0], seed=2012)


@pytest.mark.parametrize(
    ("value", "error", "reading"),
    [(0.0, 0.002, "holds"), (-0.02, 0.004, "slides"), (-0.004, 0.002, "not told apart")],
)
def test_the_rest_holds_or_slides(value: float, error: float, reading: str) -> None:
    assert tool.slides_reading(value, error) == reading


def test_the_distilled_report_reads_a_measure(tmp_path: Path) -> None:
    found = found_clusters()
    opponents = ["a", "b", "d", "e", "f"]

    def file(path: Path, rate: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        won = round(64 * rate)
        cases = {"x-vs-met-checkpoint": {o: (won, 64 - won, 64) for o in opponents}}
        measure_file(path, cases)

    before, out = tmp_path / "before" / "cluster-0", tmp_path / "out"
    # The taught deck a: its champion gains 0.2, the student 0.175 at its end, the
    # merge 0.05; the held-out deck c gains 0.05; the other deck d holds.
    for deck in ("a", "c"):
        file(before / deck / "start.json", 0.5)
    file(before / "a" / "cluster-1920.json", 0.7)
    file(out / "cluster-0" / "a" / "student-4.json", 0.675)
    file(out / "cluster-0" / "a" / "student-2.json", 0.6)
    file(out / "cluster-0" / "a" / "merge.json", 0.55)
    file(out / "cluster-0" / "c" / "student-4.json", 0.55)
    file(out / "others" / "d" / "start.json", 0.5)
    file(out / "others" / "d" / "student-4.json", 0.5)
    names = ["student-2", "student-4", "merge"]
    result = tool.distilled_report(found, out, tmp_path / "before", [0], names)
    end = result["names"]["student-4"]
    assert end["keeps"][0] == pytest.approx(0.175 - 0.75 * 0.2, abs=0.01)
    assert end["reading 1"] == "keeps it" and end["reading 2"] == "holds"
    assert end["held"][0] == pytest.approx(0.05, abs=0.01)
    assert result["names"]["merge"]["reading 1"] == "does not"
    shown = tool.distilled_shown(result, names, "student-4")
    assert "1. The student keeps a champion's gain: keeps it." in shown
    assert "2. The rest of the pool holds: holds" in shown


def test_a_single_deck_champion_teaches_its_test_deck_alone() -> None:
    teachers = tool.distill_teachers(found_clusters(), [0], ["one.pt"], "single")
    assert teachers == [{"checkpoint": "one.pt", "decks": ["a"]}]
    # Cluster 2 has no test deck, so no champion of one to teach it.
    with pytest.raises(SystemExit, match="a test deck or more"):
        tool.distill_teachers(found_clusters(), [0, 2], ["one.pt", "two.pt"], "single")
    with pytest.raises(SystemExit, match="one champion a taught test deck"):
        tool.distill_teachers(found_clusters(), [0], ["one.pt", "two.pt"], "single")


def test_several_test_decks_of_a_cluster_are_each_taught_by_its_own_champion() -> None:
    found = {**found_clusters(), "test": ["a", "b", "d"]}
    teachers = tool.distill_teachers(found, [0, 1], ["a.pt", "b.pt", "d.pt"], "single")
    assert teachers == [
        {"checkpoint": "a.pt", "decks": ["a"]},
        {"checkpoint": "b.pt", "decks": ["b"]},
        {"checkpoint": "d.pt", "decks": ["d"]},
    ]
    with pytest.raises(SystemExit, match="one champion a taught test deck"):
        tool.distill_teachers(found, [0, 1], ["a.pt", "b.pt"], "single")
    # Distilling alone, the learner's seat holds the taught test decks alike.
    weights = tool.distill_weights(found, [0, 1], 4.0, "single", "taught")
    seat: dict[str, float] = {}
    for pair, weight in weights.items():
        seat[pair.split(">")[0]] = seat.get(pair.split(">")[0], 0.0) + weight
    assert seat == pytest.approx({"a": 1 / 3, "b": 1 / 3, "d": 1 / 3})
    with pytest.raises(SystemExit, match="teachers are one of"):
        tool.distill_teachers(found_clusters(), [0], ["one.pt"], "decks")


def test_the_student_plays_the_single_deck_champions_decks_more() -> None:
    weights = tool.distill_weights(found_clusters(), [0], 4.0, "single")
    assert sum(weights.values()) == pytest.approx(1.0)
    seat: dict[str, float] = {}
    for pair, weight in weights.items():
        seat[pair.split(">")[0]] = seat.get(pair.split(">")[0], 0.0) + weight
    # The test deck a at four times the share of b, of its cluster but not taught.
    assert seat["a"] == pytest.approx(4 * seat["b"]) and seat["b"] == pytest.approx(seat["d"])
    assert "c" not in seat


def test_the_distilled_report_reads_single_deck_teachers(tmp_path: Path) -> None:
    found = found_clusters()
    opponents = ["a", "b", "d", "e", "f"]

    def file(path: Path, rate: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        won = round(64 * rate)
        cases = {"x-vs-met-checkpoint": {o: (won, 64 - won, 64) for o in opponents}}
        measure_file(path, cases)

    before, out = tmp_path / "before" / "cluster-0", tmp_path / "out"
    # The test deck a: its own champion gains 0.2 (the champion of its cluster 0.1, not
    # its teacher here), the student 0.175; b, of its cluster but not taught, 0.05; c,
    # held out, 0.025.
    for deck in ("a", "b", "c"):
        file(before / deck / "start.json", 0.5)
    file(before / "a" / "single.json", 0.7)
    file(before / "a" / "cluster-1920.json", 0.6)
    file(before / "b" / "cluster-1920.json", 0.6)
    file(out / "cluster-0" / "a" / "student-4.json", 0.675)
    file(out / "cluster-0" / "b" / "student-4.json", 0.55)
    file(out / "cluster-0" / "c" / "student-4.json", 0.525)
    result = tool.distilled_report(
        found, out, tmp_path / "before", [0], ["student-4"], None, "single"
    )
    end = result["names"]["student-4"]
    assert end["keeps"][0] == pytest.approx(0.175 - 0.75 * 0.2, abs=0.01)
    assert end["reading 1"] == "keeps it"
    assert end["clusters"][0]["champion"][0] == pytest.approx(0.2, abs=0.01)
    assert end["untaught"][0] == pytest.approx(0.05, abs=0.01)
    assert end["held"][0] == pytest.approx(0.025, abs=0.01)
    shown = tool.distilled_shown(result, ["student-4"], "student-4")
    assert "the taught clusters' decks not taught +4.7" in shown  # 35 of 64 games


def test_the_student_distilling_alone_plays_only_the_taught_decks() -> None:
    weights = tool.distill_weights(found_clusters(), [0], 4.0, "single", "taught")
    assert sum(weights.values()) == pytest.approx(1.0)
    assert {pair.split(">")[0] for pair in weights} == {"a"}
    # The other seat by cluster, none held out: d alone is its cluster's.
    assert weights["a>d"] == pytest.approx(2 * weights["a>e"])
    assert not any("c" in pair.split(">") for pair in weights)
    with pytest.raises(SystemExit, match="learner's seat"):
        tool.distill_weights(found_clusters(), [0], 4.0, "single", "some")


def test_every_cluster_gets_a_test_deck_nearest_its_mean_and_never_one_held_out():
    found = {
        "clusters": {"game-1": 0, "game-2": 0, "game-3": 0, "named": 1, "game-4": 1, "game-5": 1},
        "strength": {"game-1": 0.2, "game-2": 0.5, "game-3": 0.8, "named": 0.5, "game-4": 0.4,
                     "game-5": 0.6},
        "held": ["game-2"],
        "test": ["game-1"],
    }  # fmt: skip
    made = tool.teachers(found)
    # Cluster 0's mean is 0.5: game-2 is nearest but held out, so the tie of game-1 and
    # game-3 (0.3 away each) goes to the first by name; cluster 1's mean 0.5, two game
    # decks 0.1 away, game-4 first by name; a named deck is never a test deck.
    assert made["test"] == ["game-1", "game-4"]
    assert made["held"] == found["held"] and made["clusters"] == found["clusters"]


def test_more_test_decks_a_cluster_are_drawn_among_its_other_game_decks():
    found = {
        "clusters": {f"game-{i}": i // 5 for i in range(10)} | {"named": 0, "game-0195": 1},
        "strength": {f"game-{i}": 0.1 * (i % 5) for i in range(10)}
        | {"named": 0.2, "game-0195": 0.2},
        "held": ["game-1", "game-6"],
        "test": [],
    }
    made = tool.teachers(found, per_cluster=3, seed=7)
    first = tool.teachers(found)["test"]
    tests = made["test"]
    assert len(tests) == 6 and len(set(tests)) == 6
    # Each cluster's first is the one deck chosen alone; the others its game Decks,
    # never held out, never one that fills the engine's memory, never a named deck.
    assert tests[0] == first[0] and tests[3] == first[1]
    assert all(found["clusters"][d] == 0 for d in tests[:3])
    assert all(found["clusters"][d] == 1 for d in tests[3:])
    assert not set(tests) & {"game-1", "game-6", "game-0195", "named"}
    assert tool.teachers(found, per_cluster=3, seed=7) == made
    with pytest.raises(SystemExit, match="too few game Decks"):
        tool.teachers(found, per_cluster=5)


def test_the_rest_among_all_clusters_is_never_a_test_deck():
    found = found_clusters()
    drawn = tool.others(found, [0], seed=2012, among="all")
    assert len(drawn) == 3 and "a" not in drawn and "c" not in drawn
    assert drawn[0] == "b" and drawn[1] == "d"
    with pytest.raises(SystemExit, match="drawn among"):
        tool.others(found, [0], seed=2012, among="some")


def test_the_lengths_report_tells_each_points_share_of_the_last(tmp_path: Path):
    found = found_clusters()
    found["test"] = ["a"]
    opponents = ["a", "b", "d", "e", "f"]

    def file(path: Path, rate: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        won = round(64 * rate)
        measure_file(path, {"x-vs-met-checkpoint": {o: (won, 64 - won, 64) for o in opponents}})

    for name, rate in (
        ("start", 0.5),
        ("single-1", 0.55),
        ("single-2", 0.6),
        ("clusters-960", 0.62),
    ):
        file(tmp_path / "a" / f"{name}.json", rate)
    result = tool.lengths_report(found, tmp_path, ["a"], [1, 2])
    assert result["pooled"]["2"]["share"] == pytest.approx(1.0)
    assert result["pooled"]["1"]["share"] == pytest.approx(0.05 / 0.1, abs=0.05)
    assert result["pooled"]["1"]["last adds"][0] == pytest.approx(0.05, abs=0.01)
    assert result["decks"]["a"]["mean 960"][0] == pytest.approx(0.12, abs=0.01)
    assert "1 updates:" in tool.lengths_shown(result, [1, 2])

    # The means of a longer run told the same way, by their arm's files.
    file(tmp_path / "a" / "clusters-2040.json", 0.66)
    longer = tool.lengths_report(found, tmp_path, ["a"], [960, 2040], arm="clusters")
    # 40 and 42 games won of 64 where the start won 32.
    assert longer["decks"]["a"]["960"][0] == pytest.approx(8 / 64)
    assert "mean 960" not in longer["decks"]["a"]
    assert longer["pooled"]["960"]["share"] == pytest.approx(8 / 10)
    assert longer["pooled"]["960"]["last adds"][0] == pytest.approx(2 / 64)
    shown = tool.lengths_shown(longer, [960, 2040])
    assert "2040 adds" in shown and "Each champion:" in shown


def test_the_new_decks_report_reads_the_students_against_each_decks_champion(tmp_path: Path):
    found = found_clusters()
    found["clusters"] |= {"n1": 0, "n2": 1}
    found["test"] = ["n1", "n2"]
    opponents = ["a", "b", "c", "d", "e", "f"]

    def file(path: Path, rate: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        won = round(100 * rate)
        measure_file(path, {"x-vs-met-checkpoint": {o: (won, 100 - won, 100) for o in opponents}})

    out, before = tmp_path / "out", tmp_path / "before"
    # n1: the champion gains 0.2, the student 0.15 (three quarters); n2: 0.1 and 0.05 (a
    # half). The other student was measured on n1 alone, and keeps all of it.
    for deck, start, champion, student in (("n1", 0.5, 0.7, 0.65), ("n2", 0.4, 0.5, 0.45)):
        file(out / deck / "start.json", start)
        file(out / deck / "clusters-960.json", champion)
        file(out / deck / "37m-record.json", student)
    file(out / "n1" / "16m-record.json", 0.7)
    # The champions that taught: 0.1 and 0.3 on their own decks.
    for place, gained in (("cluster-0/a", 0.1), ("cluster-1/d", 0.3)):
        file(before / place / "start.json", 0.5)
        file(before / place / "single.json", 0.5 + gained)
    result = tool.new_decks_report(found, out, ["37m-record", "16m-record"], before)
    wide = result["names"]["37m-record"]
    assert result["decks"]["n1"]["champion"][0] == pytest.approx(0.2)
    assert wide["share"] == pytest.approx(0.10 / 0.15)
    assert wide["keeps"][0] == pytest.approx((0.0 - 0.025) / 2)
    assert wide["loses"][0] == pytest.approx((0.05 + 0.0) / 2)
    assert wide["reading"] == "not told apart"
    narrow = result["names"]["16m-record"]
    assert narrow["decks"] == 1 and narrow["share"] == pytest.approx(1.0)
    assert narrow["reading"] == "keeps it"
    teachers = result["teachers"]
    assert teachers["decks"] == 2 and teachers["mean"] == pytest.approx(0.2)
    assert teachers["under"] == {"n1": pytest.approx(0.5), "n2": pytest.approx(0.0)}
    shown = tool.new_decks_shown(result, ["37m-record", "16m-record"])
    assert "37m-record keeps a new deck's champion's gain: not told apart" in shown
    assert "n2: champion +10.0 ± 0.0; 37m-record +5.0 ± 0.0 (0.50);" in shown


# A quarter of the games (experiments/2026-12-02-student-measure-budget.md).


def outcomes_file(path: Path, deck: str, told: dict[str, str]) -> Path:
    """An `evaluate-suite` file of the decks met, each opponent's games in the order
    they were dealt ('w' a win, 'l' a loss, 'd' a draw), with how each ended."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ending = {"w": "win", "l": "loss", "d": "draw"}
    by_opponent = {
        o: {"wins": games.count("w"), "losses": games.count("l"), "games": len(games)}
        for o, games in told.items()
    }
    outcomes = [ending[g] for games in told.values() for g in games]
    case = {"by_opponent": by_opponent, "outcomes": outcomes}
    path.write_text(
        json.dumps({"records": [{"evaluation_suite": {f"{deck}-vs-met-checkpoint": case}}]})
    )
    return path


def test_a_measure_without_games_held_out_has_no_case_of_them() -> None:
    cases = tool.suite(found_clusters(), "a", 4, 0)["cases"]
    assert [case["name"] for case in cases] == ["a-vs-met-checkpoint"]
    assert cases[0]["games"] == 4


def test_a_cut_suite_plays_the_first_deals_of_the_decks_met_alone() -> None:
    measured = tool.suite(found_clusters(), "a", 16, 64)
    cut = tool.cut_suite(measured, 4)
    assert [case["name"] for case in cut["cases"]] == ["a-vs-met-checkpoint"]
    assert cut["cases"][0] == {**measured["cases"][0], "games": 4}
    with pytest.raises(SystemExit, match="from 1 to 16"):
        tool.cut_suite(measured, 32)
    swapped = {**measured, "cases": measured["cases"][::-1]}
    with pytest.raises(SystemExit, match="not of the decks met"):
        tool.cut_suite(swapped, 4)


def test_the_rest_draws_several_decks_of_each_cluster_and_one_as_before() -> None:
    # Two clusters of six decks; 00 and 10 their test decks, 05 held out, and in the
    # second a deck that fills the engine's memory.
    clusters = {f"{c}{i}": c for c in (0, 1) for i in range(6)}
    found = {"clusters": {**clusters, "game-0195": 1}, "held": ["05"], "test": ["00", "10"]}
    drawn = tool.others(found, [0, 1], seed=2012, among="all", per_cluster=4)
    assert len(drawn) == 8 and len(set(drawn)) == 8
    assert not {"00", "10", "05", "game-0195"} & set(drawn)
    assert tool.others(found, [0, 1], 2012, "all") == tool.others(found, [0, 1], 2012, "all", 1)
    with pytest.raises(SystemExit, match="to draw"):
        tool.others(found, [0, 1], seed=2012, among="all", per_cluster=5)


def test_a_measure_is_cut_to_its_first_deals(tmp_path: Path) -> None:
    path = outcomes_file(tmp_path / "m.json", "a", {"b": "wwlldddd", "d": "lwwwwwww"})
    assert tool.shares(path) == {"b": (0.5, 8), "d": (0.875, 8)}
    assert tool.shares(path, 4) == {"b": (0.5, 4), "d": (0.75, 4)}
    assert tool.shares(path, 2) == {"b": (1.0, 2), "d": (0.5, 2)}
    assert tool.shares(path, 8) == tool.shares(path)


def test_a_measure_whose_games_are_not_told_together_is_not_cut(tmp_path: Path) -> None:
    path = outcomes_file(tmp_path / "m.json", "a", {"b": "wwll", "d": "llll"})
    told = json.loads(path.read_text())
    case = told["records"][0]["evaluation_suite"]["a-vs-met-checkpoint"]
    case["outcomes"] = ["win", "loss", "win", "loss", "loss", "loss", "loss", "loss"]
    case["by_opponent"]["b"]["wins"] = 2
    path.write_text(json.dumps(told))
    assert tool.shares(path, 4)["b"] == (0.5, 4)
    case["by_opponent"]["b"]["wins"], case["by_opponent"]["d"]["wins"] = 1, 1
    path.write_text(json.dumps(told))
    with pytest.raises(SystemExit, match="not told together"):
        tool.shares(path, 2)


def test_a_student_measured_on_a_quarter_is_read_on_the_same_deals(tmp_path: Path) -> None:
    found = found_clusters()
    before, out = tmp_path / "before" / "cluster-0", tmp_path / "out"
    met = ["a", "b", "d", "e", "f"]
    # Before, sixteen games each: the start wins its first four deals' half and loses
    # the rest; the champion wins its first four and loses the rest. The student, on
    # those four deals alone, wins three of them.
    outcomes_file(before / "a" / "start.json", "a", {o: "wwll" + "l" * 12 for o in met})
    outcomes_file(before / "a" / "single.json", "a", {o: "wwww" + "l" * 12 for o in met})
    outcomes_file(out / "cluster-0" / "a" / "student-4.json", "a", {o: "wwwl" for o in met})
    outcomes_file(out / "held" / "c" / "start.json", "c", {o: "wwll" for o in met})
    outcomes_file(out / "held" / "c" / "student-4.json", "c", {o: "wwwl" for o in met})
    result = tool.distilled_report(
        found, out, tmp_path / "before", [0], ["student-4"], None, "single"
    )
    end = result["names"]["student-4"]
    # On the four deals: the champion gains 0.5, the student 0.25, half of it.
    assert end["clusters"][0]["champion"][0] == pytest.approx(0.5)
    assert end["clusters"][0]["ours"][0] == pytest.approx(0.25)
    assert end["keeps"][0] == pytest.approx(0.25 - 0.75 * 0.5)
    assert end["unseen"][0] == pytest.approx(0.25)
    shown = tool.distilled_shown(result, ["student-4"], "student-4")
    assert "the decks held out, never trained on, +25.0" in shown


def test_every_deck_that_takes_a_seat_is_taught_the_first_in_their_order() -> None:
    found = {
        "clusters": {"z": 0, "a": 0, "b": 1, "c": 1, "game-0195": 1, "h": 0},
        "held": ["h"],
        "test": ["z"],
    }
    assert tool.every(found, ["z", "c"])["test"] == ["z", "c", "a", "b"]
    with pytest.raises(SystemExit, match="h"):
        tool.every(found, ["h"])

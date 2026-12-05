import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from answer_values import (
    alternatives,
    best_alternatives,
    capped,
    decided,
    fitted,
    head_of,
    joined,
    kinds_rating,
    kinds_table,
    margin_of,
    mean_and_error,
    paired_lead,
    per_game,
    quarter_of,
    ratio_by_game,
    told_of,
    top_tenth,
    within,
)


def test_a_games_place_falls_in_the_fitted_the_choosing_or_the_read_places():
    assert [quarter_of(place) for place in range(6)] == [
        "fit",
        "read",
        "choose",
        "read",
        "fit",
        "read",
    ]


def test_a_lead_is_paired_world_by_world_in_the_first_eight_worlds_only():
    first = [0.0, 1.0, None, 0.0, 0.5, 0.0, 1.0, 0.0, 1.0, 1.0]
    other = [1.0, 1.0, 1.0, None, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0]
    # Worlds 0, 1, 4, 5, 6, 7: +1, 0, 0, +1, -1, 0; worlds 8 and 9 are the second stage's.
    assert paired_lead(first, other) == pytest.approx(1 / 6)
    assert paired_lead([None] * 8, [1.0] * 8) is None
    assert paired_lead([0.0, math.nan] + [None] * 6, [math.nan, 1.0] + [0.0] * 6) is None


def decision(game: int, turn: int, first: int = 0, chosen: int = 0) -> dict:
    return {
        "game": game,
        "turn": turn,
        "kind": "Idle",
        "answers": 3,
        "first": first,
        "chosen": chosen,
    }


def test_each_searched_decision_is_joined_to_its_label_a_games_in_order():
    decisions = [decision(0, 1), decision(17, 1), decision(0, 3, 1, 2), decision(34, 2)]
    rows = [decision(0, 1), decision(0, 3, 1, 2), decision(17, 1)]
    made = joined(decisions, rows)
    # Game 34 has no labels (a game the labels left out): its decision is left out.
    assert [(d["game"], d["turn"]) for d, _ in made] == [(0, 1), (17, 1), (0, 3)]
    assert all(d == row for d, row in made)


def test_a_label_that_is_not_the_records_stops_the_join():
    with pytest.raises(SystemExit, match="first"):
        joined([decision(0, 1, first=1)], [decision(0, 1, first=2)])
    with pytest.raises(SystemExit, match="left over"):
        joined([decision(0, 1)], [decision(0, 1), decision(0, 2)])
    with pytest.raises(SystemExit, match="more searched decisions"):
        joined([decision(0, 1), decision(0, 2)], [decision(0, 1)])


def features_of(rows: list[dict]) -> dict:
    """Features of decisions given as dicts of place, game, kind and candidates (first
    first): each candidate a dict of kind, log chance and results."""
    state, action = [], []
    decision_rows: dict[str, list] = {"place": [], "game": [], "kind": []}
    candidate_rows: dict[str, list] = {
        "decision": [],
        "first": [],
        "kind": [],
        "log_chance": [],
        "results": [],
    }
    for index, row in enumerate(rows):
        state.append(np.full(4, index / 64, dtype=np.float32))
        decision_rows["place"].append(row["place"])
        decision_rows["game"].append(row["game"])
        decision_rows["kind"].append(row.get("kind", 0))
        for number, candidate in enumerate(row["candidates"]):
            action.append(np.full(4, float(number), dtype=np.float32))
            candidate_rows["decision"].append(index)
            candidate_rows["first"].append(number == 0)
            candidate_rows["kind"].append(candidate["kind"])
            candidate_rows["log_chance"].append(candidate.get("log_chance", -1.0))
            results = list(candidate["results"]) + [math.nan] * (8 - len(candidate["results"]))
            candidate_rows["results"].append(results)
    meta = {"hidden": 4, "answer_kinds": 6, "decisions": len(rows), "checkpoint": "test"}
    return {
        "state": np.stack(state),
        "action": np.stack(action),
        "decision_place": np.asarray(decision_rows["place"]),
        "decision_game": np.asarray(decision_rows["game"]),
        "decision_kind": np.asarray(decision_rows["kind"]),
        "candidate_decision": np.asarray(candidate_rows["decision"]),
        "candidate_first": np.asarray(candidate_rows["first"], dtype=bool),
        "candidate_kind": np.asarray(candidate_rows["kind"]),
        "candidate_log_chance": np.asarray(candidate_rows["log_chance"], dtype=np.float64),
        "candidate_results": np.asarray(candidate_rows["results"], dtype=np.float64),
        "meta": np.asarray(json.dumps(meta)),
    }


def test_the_alternatives_are_read_against_their_first_choice_and_the_unplayed_counted():
    features = features_of(
        [
            {
                "place": 1,
                "game": 17,
                "candidates": [
                    {"kind": 1, "results": [0.0, 1.0, 0.0, 0.0]},
                    {"kind": 2, "results": [1.0, 1.0, math.nan, 1.0]},
                    {"kind": 3, "results": [math.nan, math.nan, math.nan, math.nan]},
                ],
            },
            {
                "place": 2,
                "game": 34,
                "candidates": [
                    {"kind": 4, "results": [1.0]},
                    {"kind": 1, "results": [0.0]},
                ],
            },
        ]
    )
    found = alternatives(features)
    assert found["left_out"] == 1
    assert found["candidate"].tolist() == [1, 4]
    assert found["first"].tolist() == [0, 3]
    assert found["lead"].tolist() == pytest.approx([2 / 3, -1.0])
    assert found["quarter"].tolist() == ["read", "choose"]
    assert found["kind"].tolist() == [2, 1]
    assert found["first_kind"].tolist() == [1, 4]
    assert found["game"].tolist() == [17, 34]


def test_the_margin_gains_most_on_the_choosing_places_and_switches_ties_together():
    best = np.array([0.9, 0.5, 0.5, 0.2, -0.1])
    leads = np.array([10.0, 5.0, -2.0, -20.0, 30.0])
    # Switching from the top: 10, then 13 with both 0.5s, -7, 23: switching all gains most,
    # and the margin is set a rating's unit under the lowest.
    assert margin_of(best, leads) == pytest.approx(-0.6)
    # Without the last, 13 is the most, between 0.5 and 0.2.
    assert margin_of(best[:4], leads[:4]) == pytest.approx(0.35)
    # Where no switch gains, none is made.
    assert margin_of(best, -np.abs(leads)) == math.inf
    # Of margins that gain alike, the highest.
    assert margin_of(np.array([0.9, 0.5]), np.array([4.0, 0.0])) == pytest.approx(0.7)


def test_the_margin_is_raised_so_that_the_read_places_switch_at_most_so_many_times():
    best = np.array([0.1, 0.4, 0.3, 0.2, 0.5])
    assert capped(0.0, best, 5) == 0.0
    assert capped(0.0, best, 2) == pytest.approx(0.3)
    assert int((best > capped(0.0, best, 2)).sum()) == 2
    # A margin already over the cap's stays.
    assert capped(0.45, best, 2) == 0.45


def test_a_ratio_and_its_error_by_game():
    values = np.array([1.0, 3.0, 2.0, 6.0])
    games = np.array([0, 0, 1, 2])
    mean, error = ratio_by_game(values, games)
    assert mean == pytest.approx(3.0)
    # Sums by game 4, 2, 6 over counts 2, 1, 1: residuals 4-6, 2-3, 6-3.
    assert error == pytest.approx(math.sqrt(3 / 2 * (4 + 1 + 9)) / 4)


def test_t_reads_the_tenth_rated_highest():
    ratings = np.arange(20, dtype=np.float64)
    leads = np.arange(20, dtype=np.float64) * 10
    games = np.arange(20) % 4
    t, _ = top_tenth(ratings, leads, games)
    # The two highest: 190 and 180.
    assert t == pytest.approx(185.0)


def test_g_counts_every_read_game_and_its_error_is_by_game():
    gains = per_game(np.array([2.0, 3.0, -1.0]), np.array([1, 1, 5]), np.array([1, 3, 5, 7]))
    assert gains.tolist() == [5.0, 0.0, -1.0, 0.0]
    mean, error = mean_and_error(gains)
    assert mean == pytest.approx(1.0)
    assert error == pytest.approx(np.std([5.0, 0.0, -1.0, 0.0], ddof=1) / 2)


def test_the_correlation_within_a_decision_leaves_out_its_level():
    ratings = np.array([1.0, 2.0, 11.0, 12.0, 5.0])
    leads = np.array([2.0, 4.0, -8.0, -6.0, 100.0])
    decisions = np.array([0, 0, 1, 1, 2])
    # Within each decision a rating higher by 1 has a lead higher by 2; the third decision
    # has one alternative and tells nothing.
    assert within(ratings, leads, decisions) == pytest.approx(1.0)


def test_each_decisions_best_alternative_is_the_earlier_on_a_tie():
    ratings = np.array([0.1, 0.3, 0.3, -1.0, -2.0])
    decisions = np.array([0, 0, 0, 1, 1])
    assert best_alternatives(ratings, decisions) == {0: 1, 1: 3}


def test_the_kinds_baseline_rates_a_pair_by_its_fitted_mean_and_an_unseen_one_by_all():
    found = {
        "quarter": np.array(["fit", "fit", "fit", "read", "read"]),
        "first_kind": np.array([1, 1, 2, 1, 3]),
        "kind": np.array([2, 2, 1, 2, 3]),
        "lead": np.array([0.1, 0.3, -0.4, 5.0, 5.0]),
    }
    table = kinds_table(found)
    assert table[(1, 2)] == pytest.approx(0.2)
    assert kinds_rating(found, table).tolist() == pytest.approx([0.2, 0.2, -0.4, 0.2, 0.0])


def read_case() -> dict:
    """Alternatives of eight decisions: four on choosing places (2 mod 4), four on read ones
    (odd), one alternative each but the first read decision's two."""
    return {
        "quarter": np.array(["choose"] * 4 + ["read"] * 5),
        "decision": np.array([0, 1, 2, 3, 4, 4, 5, 6, 7]),
        "game": np.array([2, 2, 6, 6, 1, 1, 1, 3, 3]),
        "decision_kind": np.array([0, 0, 2, 2, 0, 0, 2, 0, 2]),
        "lead": np.array([0.2, 0.1, -0.3, -0.05, 0.1, -0.2, 0.05, -0.1, 0.3]),
    }


def test_a_raters_rule_is_chosen_on_the_choosing_places_and_read_on_the_odd_ones():
    found = read_case()
    ratings = np.array([0.9, 0.8, 0.1, 0.0, 0.2, 0.95, 0.7, 0.85, 0.3])
    told, gains = told_of(ratings, found, most=10)
    # On the choosing places 20 + 10 points gain most: the margin falls between 0.8 and 0.1.
    assert told["margin chosen"] == pytest.approx(0.45)
    # On the read places: decision 4 takes its second alternative (0.95, -20), decision 5
    # (0.7, +5) and decision 6 (0.85, -10) switch; decision 7 (0.3) does not.
    assert told["switches"] == 3
    assert gains.tolist() == pytest.approx([-15.0, -10.0])
    assert told["G"][0] == pytest.approx(-12.5)
    assert told["by kind"]["Idle"]["switches"] == 2
    assert told["by kind"]["Chain"]["G"][0] == pytest.approx(2.5)
    # T: the tenth of five read alternatives is one, rated 0.95, at -20 points.
    assert told["T"][0] == pytest.approx(-20.0)
    capped_told, _ = told_of(ratings, found, most=1)
    assert capped_told["switches"] == 1


def test_the_kind_head_values_answers_of_one_kind_alike_and_both_adds_the_two():
    torch.manual_seed(0)
    state = torch.randn(3, 4)
    action = torch.randn(3, 4)
    kind = torch.tensor([2, 2, 5])
    by_kind = head_of("kind", 4, 6)
    values = by_kind(state[[0, 0, 0]], action, kind)
    assert values[0] == values[1]
    assert values[0] != values[2]
    both = head_of("both", 4, 6)
    added = both.answer(state, action, kind) + both.kind(state, action, kind)
    assert torch.allclose(both(state, action, kind), added)


def test_a_head_is_fitted_on_the_fitted_places_and_kept_at_its_best_choosing_epoch():
    # Leads that a kind tells: an alternative of kind 2 leads by 0.5, of kind 3 trails by 0.5.
    rows = []
    for index in range(64):
        # Both kinds in every quarter: a quarter is the place, the index modulo 4.
        kind = 2 if (index // 4) % 2 else 3
        lead = 0.5 if kind == 2 else -0.5
        rows.append(
            {
                "place": [0, 2, 1, 3][index % 4],
                "game": index,
                "candidates": [
                    {"kind": 1, "results": [0.5] * 8},
                    {"kind": kind, "results": [0.5 + lead] * 8},
                ],
            }
        )
    features = features_of(rows)
    found = alternatives(features)
    _, log, kept = fitted(
        "kind", features, found, epochs=30, rate=1e-2, minibatch=8, seed=2012, device="cpu"
    )
    assert len(log) == 30
    assert kept == min(range(1, 31), key=lambda epoch: log[epoch - 1]["choose"])
    assert log[kept - 1]["choose"] < 0.01


def reading(t: tuple, g: tuple, over_chance: tuple, kind_over: tuple = (0.0, 1.0)) -> dict:
    raters = {name: {"T": (0.0, 1.0), "G": (-5.0, 1.0)} for name in ("answer", "kind", "both")}
    raters["answer"] = {"T": t, "G": g}
    return {
        "raters": raters,
        "paired G": {
            "answer - chance": over_chance,
            "kind - chance": (0.0, 1.0),
            "both - chance": (0.0, 1.0),
            "kind - answer": kind_over,
            "both - answer": (0.0, 1.0),
        },
    }


def test_the_records_rules():
    beside = reading((1.0, 1.0), (1.0, 1.0), (0.0, 1.0))
    passing = decided(reading((3.0, 1.0), (2.5, 1.0), (2.5, 1.0)), beside)
    assert passing["best"] == "answer"
    assert passing["verdict"] == "a value of the answers worth its next gate"
    # Short of +2.0 a game, but over the chance baseline and T positive: not decided.
    assert decided(reading((3.0, 1.0), (1.9, 0.5), (2.5, 1.0)), beside)["verdict"].startswith(
        "not decided"
    )
    # T at zero or below closes it, as does G not over the chance baseline's.
    assert decided(reading((-0.1, 1.0), (2.5, 1.0), (2.5, 1.0)), beside)["verdict"] == "closed"
    assert decided(reading((3.0, 1.0), (2.5, 1.0), (1.9, 1.0)), beside)["verdict"] == "closed"
    # The 15,360 of another sign holds a pass back.
    other = reading((-1.0, 1.0), (1.0, 1.0), (0.0, 1.0))
    held = decided(reading((3.0, 1.0), (2.5, 1.0), (2.5, 1.0)), other)
    assert held["verdict"].startswith("not decided")
    # The kind is kept over the answer only by two standard errors.
    kept = decided(reading((3.0, 1.0), (2.5, 1.0), (2.5, 1.0), (2.1, 1.0)), beside)
    assert kept["the kind kept over the answer"] == {"kind": True, "both": False}

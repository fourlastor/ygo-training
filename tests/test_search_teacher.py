import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from search_teacher import (
    bucket_of,
    half_of,
    outcome,
    rules,
    share,
    shares,
    shown_as_labelled,
    stopped,
)


def choice(code: int, kind: int = 1, description: int = 0) -> dict:
    card = {"code": code, "controller": 0, "location": 2}
    return {"kind": kind, "description": description, "card": card, "members": []}


# Answers 0 and 1 are one card's copies where they lie alike; 2 and 3 likewise; 4 another.
VIEW = {"choices": [choice(10), choice(10), choice(20), choice(20), choice(30)]}


def test_the_halves_are_the_parity_of_a_games_place():
    assert [half_of(place) for place in range(4)] == ["even", "odd", "even", "odd"]


def test_chances_fall_in_the_searchs_buckets():
    assert bucket_of(0.005) == "under 0.01"
    assert bucket_of(0.01) == "under 0.05"
    assert bucket_of(0.1) == "under 0.2"
    assert bucket_of(0.3) == "under 0.5"
    assert bucket_of(0.7) == "0.5 or more"


def test_a_left_decision_counts_copies_of_the_searchs_answer_as_it():
    # The search left the first choice (0) for answer 2.
    assert outcome(VIEW, 0, 2, 2) == "search"
    assert outcome(VIEW, 0, 2, 3) == "search"
    assert outcome(VIEW, 0, 2, 0) == "first"
    assert outcome(VIEW, 0, 2, 1) == "first"
    assert outcome(VIEW, 0, 2, 4) == "other"


def test_a_kept_decision_moves_only_to_another_card():
    assert outcome(VIEW, 0, 0, 0) == "kept"
    assert outcome(VIEW, 0, 0, 1) == "kept"
    assert outcome(VIEW, 0, 0, 2) == "moved"


def test_shares_and_their_errors():
    found = shares(["search", "search", "other", "first", "kept", "kept", "kept", "moved"])
    assert found["left"] == 4 and found["kept"] == 4
    assert found["H"][0] == 0.5 and found["C"][0] == 0.25 and found["D"][0] == 0.25
    assert math.isclose(found["H"][1], math.sqrt(0.25 / 4))
    # H less C over the same decisions: the variance of a multinomial difference.
    assert math.isclose(found["H-C"][1], math.sqrt((0.75 - 0.25**2) / 4))
    assert math.isclose(found["H-D"][1], math.sqrt(found["H"][1] ** 2 + found["D"][1] ** 2))
    value, error = share(0, 0)
    assert math.isnan(value) and math.isnan(error)


def test_the_fit_stops_when_enough_of_the_left_decisions_take_the_searchs_answer():
    assert stopped(["search"] * 9 + ["first"], 0.9)
    assert not stopped(["search"] * 8 + ["first", "other"], 0.9)
    assert stopped([], 0.9)


def test_labels_teach_only_a_network_shown_what_the_searched_one_was(tmp_path):
    kept, plain = SimpleNamespace(seat_view="kept"), SimpleNamespace(seat_view="shown")
    (tmp_path / "labels.json").write_text(json.dumps({"view": "kept"}))
    shown_as_labelled(tmp_path, kept, kept)
    with pytest.raises(SystemExit, match="shown as 'kept', not 'shown'"):
        shown_as_labelled(tmp_path, plain)
    with pytest.raises(ValueError, match="different views"):
        shown_as_labelled(tmp_path, kept, plain)
    # Labels that do not say are of a network shown what a pilot is.
    (tmp_path / "labels.json").write_text(json.dumps({"checkpoint": "a.pt"}))
    shown_as_labelled(tmp_path, plain)


def test_the_records_rules():
    def read(h: float, c_gap: tuple, d_gap: tuple) -> dict:
        return {"H": (h, 0.01), "H-C": c_gap, "H-D": d_gap}

    assert rules(read(0.2, (0.15, 0.02), (0.18, 0.02))).startswith("H, C and D meet")
    assert rules(read(0.04, (0.03, 0.01), (0.03, 0.01))) == "not a teacher"
    assert rules(read(0.2, (0.01, 0.02), (0.18, 0.02))) == "not a teacher"
    assert rules(read(0.07, (0.06, 0.02), (0.06, 0.02))) == "not decided"

"""A deal's par (tools/deal_par.py, experiments/2026-11-24-deal-par.md)."""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np

from ygo_training.pool import DuelPool

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("deal_par", ROOT / "tools/deal_par.py")
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)


def test_the_engine_seed_of_a_duel_is_the_one_a_seeded_duel_has():
    # DuelOptions::seeded: [seed, (seed * 1103515245 + 12345) & 0xffffffff, 3, 4].
    assert tool.engine_seed(7) == [7, (7 * 1103515245 + 12345) & 0xFFFFFFFF, 3, 4]
    assert tool.engine_seed(40_000_000)[1] < 2**32


def test_a_variant_keeps_the_opening_hands_and_shuffles_the_rest():
    record = {
        "seed": [1, 2, 3, 4],
        "flags": 5,
        "start_lp": 8000,
        "start_hand": 5,
        "draw_count": 1,
        "decks": [
            {"main": list(range(100, 140)), "extra": [1, 2]},
            {"main": list(range(200, 240)), "extra": [3]},
        ],
        "responses": [[0, "00"]],
    }
    made = tool.variant(record, 41, 5)
    assert made["seed"] == tool.engine_seed(41) and made["responses"] == []
    assert (made["flags"], made["start_hand"]) == (5, 5)
    for before, after in zip(record["decks"], made["decks"], strict=True):
        assert after["main"][:5] == before["main"][:5]
        assert sorted(after["main"][5:]) == sorted(before["main"][5:])
        assert after["main"][5:] != before["main"][5:]
        assert after["extra"] == before["extra"]
    # The record itself is left as it was, and another seed shuffles otherwise.
    assert record["decks"][0]["main"] == list(range(100, 140))
    assert tool.variant(record, 42, 5)["decks"][0]["main"] != made["decks"][0]["main"]


def _first_hand(pool: DuelPool, setup: dict) -> tuple[list[int], dict | None]:
    """Seat 0's hand at its first decision, the first answer taken at every one, and
    the duel's record where it is kept."""
    pool.submit([setup], show=True)
    hand, record, answers = None, None, ()
    while True:
        round_ = pool.step(answers)
        for over in round_.finished:
            record = over.get("record")
        if not len(round_):
            return hand, record
        if hand is None:
            view = round_.views[0]
            hand = [
                card["code"]
                for card in view["cards"]
                if card["location"] == 2 and card["controller"] == 0
            ]
        answers = np.zeros(len(round_), dtype=np.int64)


def test_a_variant_of_a_dealt_duel_opens_with_its_hands():
    seat = {"control": "caller"}
    with DuelPool(ROOT, threads=1, slots=2) as pool:
        dealt = {"seed": 7, "decks": ["blackwing", "blackwing"], "limit": 4096}
        hand, record = _first_hand(
            pool, {**dealt, "seats": [seat, {"control": "pilot"}], "keep_record": True}
        )
        assert record is not None
        main = record["decks"][0]["main"]
        # Seat 0 goes first and draws: its first five and the sixth of its Deck.
        assert Counter(hand) == Counter(main[:6])
        made = tool.variant(record, 40_000_123, 5)
        again, _ = _first_hand(
            pool, {**dealt, "seats": [seat, {"control": "pilot"}], "record": made}
        )
        assert Counter(again) == Counter(made["decks"][0]["main"][:6])


def _played(results: np.ndarray, par: np.ndarray) -> dict:
    return {"one": {"results": results, "par": par}}


def test_par_that_tells_the_results_pays_and_par_that_does_not_is_no_gain():
    drawn = np.random.default_rng(3)
    deals, plays = 4000, 16
    worth = drawn.uniform(0.0, 1.0, deals)
    par = (drawn.uniform(size=(deals, plays)) < worth[:, None]).astype(float)
    told = np.stack(
        [drawn.uniform(size=deals) < worth, drawn.uniform(size=deals) < 1 - worth], 1
    ).astype(float)
    measured = tool.measures(_played(told, par), plays)
    # A result drawn at its deal's worth: par takes away the worth's variance, 1/12 of
    # the 1/4 a game has, a gain of 1.5 (a little less with par of 16 plays).
    assert 1.35 < measured["gain"] < 1.6
    assert abs(measured["gain_unlimited"] - 1.5) < 0.12
    untold = (drawn.uniform(size=(deals, 2)) < 0.5).astype(float)
    alone = tool.measures(_played(untold, par), plays)
    assert alone["gain"] < 1.0 and abs(alone["correlation"]) < 0.05
    # Each deal's two games from both seats cancel its worth by themselves.
    assert measured["both_seats"] > 1.3
    share = tool.decided({"one": {"par": par}}, plays)
    assert abs(share - 1 / 3) < 0.03


def test_the_marks():
    assert tool.reading(1.7, 0.05) == "pays"
    assert tool.reading(1.05, 0.02) == "does not pay"
    assert tool.reading(1.3, 0.05) == "not told apart"

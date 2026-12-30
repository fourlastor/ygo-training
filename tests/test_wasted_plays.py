import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from wasted_plays import (
    beyond,
    moved,
    result_of,
    same_answer,
    stands,
    table_of,
    told,
)

LOCATIONS = {
    1: "Deck",
    2: "Hand",
    3: "MonsterZone",
    4: "SpellTrapZone",
    5: "Graveyard",
    6: "Banished",
    7: "Extra",
    8: "Overlay",
}
TYPHOON, BOTTOMLESS, SHURA, WALL = 5318639, 29401950, 58820853, 100


def card(controller, location, code, position=0, attack=0, defense=0, counters=0):
    return {
        "controller": controller,
        "location": location,
        "code": code,
        "position": position,
        "attack": attack,
        "defense": defense,
        "counters": counters,
    }


def whole(cards, life=(8000, 8000), player=0):
    return {"player": player, "life_points": list(life), "cards": cards}


def table(cards, life=(8000, 8000)):
    return table_of(whole(cards, life), 0, LOCATIONS)


def test_a_table_is_told_from_either_seat():
    shown = whole(
        [card(0, 2, TYPHOON), card(1, 3, WALL, 4, 0, 2200), card(0, 5, SHURA)], (7000, 3000)
    )
    mine = table_of(shown, 0, LOCATIONS)
    assert mine.mine.life == 7000 and mine.theirs.life == 3000
    assert mine.mine.held == Counter({("Hand", 0, TYPHOON, 0, 0, 0): 1})
    assert mine.mine.gone == Counter({("Graveyard", SHURA): 1})
    assert mine.theirs.held == Counter({("MonsterZone", 4, WALL, 0, 2200, 0): 1})
    # The other seat's is the same table turned, whoever's decision showed it.
    assert table_of(shown, 1, LOCATIONS) == mine.turned()
    assert table_of({**shown, "player": 1}, 1, LOCATIONS) == mine


def test_a_card_spent_on_nothing_is_a_wasted_play():
    # Mystical Space Typhoon on the seat's own Bottomless Trap Hole, and the same turn without it.
    own = table([card(0, 5, TYPHOON), card(0, 5, BOTTOMLESS), card(1, 3, WALL, 4, 0, 2200)])
    other = table([card(0, 2, TYPHOON), card(0, 4, BOTTOMLESS, 8), card(1, 3, WALL, 4, 0, 2200)])
    assert [stands(own, other, tier) for tier in ("exact", "placed", "cards")] == ["better"] * 3
    assert stands(other, own) == "worse"
    assert stands(own, own) == "same"
    assert beyond(own.mine, other.mine) == sorted([TYPHOON, BOTTOMLESS])
    assert moved(own, other) == 2


def test_life_points_given_for_nothing_are_a_wasted_play():
    # An attack into a wall: 200 Life Points, and nothing else.
    cards = [card(0, 3, SHURA, 1, 1800, 1200), card(1, 3, WALL, 4, 0, 2200)]
    assert stands(table(cards, (7800, 8000)), table(cards)) == "better"
    assert moved(table(cards, (7800, 8000)), table(cards)) == 1


def test_a_table_that_differs_otherwise_is_no_wasted_play_by_the_exact_tiers():
    # The attack turned their monster face-up: the cards held are the same, the table is not.
    own = table([card(1, 3, WALL, 4, 0, 2200)], (7800, 8000))
    other = table([card(1, 3, WALL, 8, 0, 2200)])
    assert stands(own, other, "exact") == "apart"
    assert stands(own, other, "placed") == "better"
    assert stands(own, other, "cards") == "better"
    # A card set in one line and still in the hand in the other.
    set_ = table([card(0, 4, BOTTOMLESS, 8)])
    kept = table([card(0, 2, BOTTOMLESS)])
    assert stands(set_, kept, "placed") == "apart"
    assert stands(set_, kept, "cards") == "same"


def test_a_trade_is_apart_and_a_card_taken_from_them_is_better():
    # Typhoon spent on their Set card: each line has something the other lacks.
    spent = table([card(0, 5, TYPHOON), card(1, 5, BOTTOMLESS)])
    held = table([card(0, 2, TYPHOON), card(1, 4, BOTTOMLESS, 8)])
    assert [stands(held, spent, tier) for tier in ("exact", "placed", "cards")] == ["apart"] * 3
    # The same card of theirs gone at no cost of the seat's.
    free = table([card(0, 2, TYPHOON), card(1, 5, BOTTOMLESS)])
    assert stands(held, free) == "better"
    # More in the Graveyard with nothing fewer held is no part of the exact tiers.
    milled = table([card(0, 2, TYPHOON), card(0, 5, SHURA), card(1, 4, BOTTOMLESS, 8)])
    assert stands(held, milled, "exact") == "apart"
    assert stands(held, milled, "cards") == "same"


def test_a_line_that_ends_the_duel_is_its_result():
    going = table([card(0, 2, TYPHOON)])
    assert stands(going, 1.0) == "better"
    assert stands(going, 0.0) == "worse"
    assert stands(1.0, going) == "worse"
    assert stands(0.0, going) == "better"
    assert stands(0.5, going) == "apart"
    assert stands(0.0, 1.0) == "better"
    assert stands(1.0, 1.0) == "same"
    assert result_of({"winner": 1}, 1) == 1.0
    assert result_of({"winner": 1}, 0) == 0.0
    assert result_of({"winner": 2}, 0) == 0.5
    assert result_of({"winner": None}, 0) == 0.5


def test_the_same_play_is_a_card_its_kind_and_its_effect():
    activate = {"kind": 6, "card": {"code": TYPHOON}, "description": 0}
    assert same_answer(activate) == (6, TYPHOON, 0)
    assert same_answer({**activate, "card": {"code": TYPHOON, "location": 4}}) == (6, TYPHOON, 0)
    assert same_answer({**activate, "kind": 5}) != same_answer(activate)
    # An answer that names no card, or one the seat cannot see, cannot be kept for later.
    assert same_answer({"kind": 12, "card": None, "description": 0}) is None
    assert same_answer({"kind": 7, "card": {"code": 0}, "description": 0}) is None


def row(game, at, verdicts, **more):
    exact, placed, cards = verdicts
    return {
        "game": game,
        "at": at,
        "kept": False,
        "ends": [None, None],
        "exact": exact,
        "placed": placed,
        "cards": cards,
        "said": "Activate Mystical Space Typhoon",
        "other": "Pass",
        "moved": 2,
        "life": [0, 0],
        "spared": ["Mystical Space Typhoon"],
        "theirs_fewer": [],
        "graveyard": False,
        **more,
    }


def test_the_report_counts_a_decision_once_and_tells_the_duels_end_apart():
    rows = [
        row(0, 4, ("better", "better", "better")),
        # Another answer of the same decision: the decision is counted once.
        row(0, 4, ("better", "better", "better"), other="Activate Book of Moon"),
        row(0, 9, ("apart", "apart", "better")),
        row(1, 2, ("better", "better", "better"), ends=[None, 1.0]),
        row(1, 7, ("same", "same", "same"), moved=0),
        row(1, 8, ("better", "better", "better"), graveyard=True),
    ]
    counts = Counter(games=2, decisions=40, examined=5, strayed=1)
    report = "\n".join(told(rows, counts))
    assert "2 games, 40 decisions with a choice, 5 looked at; 6 lines of another answer" in report
    assert "1 strayed, not read" in report
    # Three decisions of two games by the exact tier: one a win this turn the network left,
    # two by the table, one of those with a card of a use in the Graveyard spent.
    by_game = [line for line in report.splitlines() if "by the table" in line]
    exact = next(line for line in by_game if line.split()[0] == "exact")
    assert "1.50" in exact and "not taken 0.50" in exact and "not avoided 0.00" in exact
    assert "table 1.00" in exact and "spent 0.50" in exact
    cards = next(line for line in by_game if line.split()[0] == "cards")
    assert "2.00" in cards
    assert "   2  Activate Mystical Space Typhoon  ->  Pass: keeps Mystical Space Typhoon" in report

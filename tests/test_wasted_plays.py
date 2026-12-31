import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from wasted_plays import (
    Game,
    beyond,
    faced,
    first_choice,
    key_of,
    lines_of,
    marks_of,
    moved,
    result_of,
    same_answer,
    sort_of,
    stands,
    steps_before,
    table_of,
    told,
    whatever,
    world_seed,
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
        "seat": 0,
        "turn": at,
        "at": at,
        "answer": 10 * at,
        "step": 0,
        "kind": "Idle",
        "offers": 5,
        "chosen": 0,
        "given": 1,
        "kept": False,
        "result": 1.0,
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


def test_the_report_counts_a_turn_once_and_tells_the_duels_end_apart():
    rows = [
        row(0, 4, ("better", "better", "better")),
        # Another answer of the same decision, and another decision of the same turn: one turn.
        row(0, 4, ("better", "better", "better"), other="Activate Book of Moon", given=2),
        row(0, 5, ("better", "better", "better"), turn=4),
        row(0, 9, ("apart", "apart", "better")),
        row(1, 2, ("better", "better", "better"), ends=[None, 1.0], result=0.0),
        row(1, 7, ("same", "same", "same"), moved=0),
        row(1, 8, ("better", "better", "better"), graveyard=True),
    ]
    counts = Counter(games=2, decisions=40, examined=6, strayed=1)
    report = "\n".join(told(rows, counts))
    assert "2 games, 40 decisions with a choice, 6 looked at; 7 lines of another answer" in report
    assert "1 strayed, not read" in report
    # Three turns of two games by the exact tier: one a win that turn the network left, two by
    # the table, one of those with a card of a use in the Graveyard spent.
    by_tier = [line for line in report.splitlines() if "by the table" in line and "(" in line]
    exact = next(line for line in by_tier if line.split()[0] == "exact")
    assert " 1.50 " in exact and "not taken 0.50" in exact and "not avoided 0.00" in exact
    assert "table 1.00" in exact and "spent 0.50" in exact
    cards = next(line for line in by_tier if line.split()[0] == "cards")
    assert " 2.00 " in cards
    assert "   1.00  a card of its own kept" in report
    assert "   0.50  a win that turn not taken" in report
    assert "of 1 turns with a win not taken, the game was lost after it in 1" in report
    assert "   3  Activate Mystical Space Typhoon  ->  Pass: keeps Mystical Space Typhoon" in report


def test_a_play_wasted_in_every_world_is_told_from_one_wasted_in_this_one():
    assert whatever(None) is None
    assert whatever(["undealt", "undealt"]) is None
    assert whatever(["better"] * 8) == "every"
    assert whatever(["better"] * 7 + ["undealt"]) == "every"
    assert whatever(["better"] * 6 + ["same", "apart"]) == "most"
    assert whatever(["better"] * 5 + ["same"] * 3) == "few"
    rows = [
        row(0, 4, ("better", "better", "better")),
        row(0, 9, ("better", "better", "better"), said="Activate Monster Reborn", other="EndTurn"),
        row(1, 3, ("better", "better", "better"), ends=[None, 1.0]),
    ]
    dealt = {
        key_of(rows[0]): ["better"] * 4,
        key_of(rows[1]): ["same", "apart", "better", "same"],
        key_of(rows[2]): ["better", "better", "better", "same"],
    }
    report = "\n".join(told(rows, Counter(games=2), dealt=dealt))
    kept = next(line for line in report.splitlines() if "a card of its own kept" in line)
    assert "1.00" in kept and "every other world dealt 0.50" in kept and "or more 0.50" in kept
    won = next(line for line in report.splitlines() if "a win that turn not taken;" in line)
    assert "every other world dealt 0.00" in won and "or more 0.50" in won
    assert "of 3 marked plays asked again in other worlds" in report
    assert "better in every one for 33%, in three of four or more for 67%" in report
    every = report.split("exact and in every other world dealt:")[1]
    assert "Mystical Space Typhoon" in every and "Monster Reborn" not in every


def test_what_a_better_line_leaves_more_of():
    assert sort_of(row(0, 1, ("better",) * 3)) == "a card of its own kept"
    assert sort_of(row(0, 1, ("better",) * 3, ends=[None, 1.0])) == "a win that turn not taken"
    assert sort_of(row(0, 1, ("better",) * 3, ends=[0.0, None])) == "a loss that turn not avoided"
    plain = {"spared": [], "theirs_fewer": []}
    assert sort_of(row(0, 1, ("better",) * 3, **plain, life=[200, 0])) == "its Life Points kept"
    assert sort_of(row(0, 1, ("better",) * 3, **plain, life=[0, -900])) == "more damage dealt"
    taken = {"spared": [], "theirs_fewer": ["Book of Moon"]}
    assert sort_of(row(0, 1, ("better",) * 3, **taken)) == "a card of theirs taken"


def test_other_worlds_have_seeds_of_their_own():
    seeds = {
        world_seed(seed, at, number) for seed in (1, 2) for at in (0, 7) for number in range(8)
    }
    assert len(seeds) == 32
    assert all(0 < seed < 2**63 for seed in seeds)


def test_two_copies_of_a_card_are_one_first_choice_whatever_the_rounding():
    assert first_choice(np.array([0.5, 2.0, 1.0])) == 1
    # Scored alike but for rounding: the earlier, whichever came out a hair higher.
    assert first_choice(np.array([0.5, 2.0, 2.000001])) == 1
    assert first_choice(np.array([0.5, 2.000001, 2.0])) == 1
    assert first_choice(np.array([0.5, 2.0, 2.01])) == 2
    assert first_choice(np.array([-np.inf, 2.0, -np.inf])) == 1


def test_options_and_declarations_are_counted_apart():
    rows = [
        row(0, 4, ("better", "better", "better")),
        row(0, 6, ("better", "better", "better"), kind="Announce"),
        row(1, 2, ("same", "same", "same"), kind="Option", moved=0),
    ]
    report = "\n".join(told(rows, Counter(games=2, examined=500, controls=8, controls_same=8)))
    assert "1 lines of another answer" in report
    assert "   0.50  a card of its own kept" in report
    assert "left out of all the above, 2 lines at options and declarations" in report
    assert "1 of them marked" in report
    assert "decisions in a thousand looked at with a play marked, exact: 2.0" in report
    assert "of 8 lines given the game's own answer again, 8 leave the game's table" in report


def test_the_earlier_steps_of_a_selection_are_answered_as_the_game_answered_them():
    decisions = [{"answer": answer} for answer in (3, 5, 9, 9, 9, 12)]
    assert steps_before(decisions, 0) == []
    assert steps_before(decisions, 2) == []
    assert steps_before(decisions, 4) == decisions[2:4]
    assert steps_before(decisions, 5) == []


def test_the_marks_of_a_game_are_a_line_a_seat_with_as_many_plays_not_marked():
    game = ("runs/part-3.jsonl", 0)
    rows = [
        row(game, 4, ("better", "better", "better")),
        # The same decision's other answer, better in every world; a later step, left out;
        # the other seat's; a line that is not better.
        row(game, 4, ("better", "better", "better"), given=3),
        row(game, 5, ("better", "better", "better"), step=2),
        row(game, 7, ("better", "better", "better"), seat=1, kind="Chain"),
        row(game, 8, ("worse", "worse", "worse")),
        # An answer that is better only with the wasted play held from the seat afterwards,
        # and one that is better both ways.
        row(game, 4, ("same", "same", "same"), given=2),
        row(game, 4, ("better", "better", "better"), given=2, kept=True),
        row(game, 4, ("better", "better", "better"), given=3, kept=True),
    ]
    dealt = {key_of(rows[1]): ["better"] * 8, key_of(rows[0]): ["better", "same"]}
    decisions = [
        [40, 0, "Idle", 0, 0, 5],
        [50, 0, "SelectCards", 2, 0, 4],
        [60, 0, "Battle", 0, 2, 3],
        [65, 0, "SelectCards", 0, 1, 4],
        [70, 1, "Chain", 0, 0, 5],
        [80, 0, "Idle", 0, 1, 7],
        [90, 1, "YesNo", 0, 1, 2],
    ]
    played = {
        game: {"game": 0, "seed": 7, "decks": ["a", "b"], "record": {}, "decisions": decisions}
    }
    first, second = marks_of(rows, dealt, played, random.Random(1))
    assert (first["game"], first["seat"]) == ("part-3/0", 0)
    assert (first["decks"], first["setup_seed"]) == (["a", "b"], 7)
    assert first["marks"] == [
        {
            "at": 40,
            "kind": "Idle",
            "of": 5,
            "wasted": 0,
            "better": [1, 3, 2],
            "every": [3],
            "held": [2],
            "what": "a card of its own kept",
        }
    ]
    # One decision not marked, of those the look-ahead looks at, with the answer given there.
    (other,) = first["unmarked"]
    assert other in (
        {"at": 60, "kind": "Battle", "of": 3, "answer": 2},
        {"at": 80, "kind": "Idle", "of": 7, "answer": 1},
    )
    assert first["at"] == sorted([40, other["at"]])
    assert second["seat"] == 1 and [mark["at"] for mark in second["marks"]] == [70]
    assert second["unmarked"] == [{"at": 90, "kind": "YesNo", "of": 2, "answer": 1}]


def test_a_network_with_another_opposite_goes_first_in_every_other_game():
    games = faced(["own"], ["first", "second"], 8)
    # A pair twice in turn, the network judged (0) with its own deck at its seat each time.
    assert games[0] == (["own", "first"], (0, 1))
    assert games[1] == (["first", "own"], (1, 0))
    assert games[2] == (["own", "second"], (0, 1))
    assert games[4] == games[0]
    assert all(decks[sides.index(0)] == "own" for decks, sides in games)
    assert sum(sides == (0, 1) for _, sides in games) == 4


def decided(player, answer):
    return {
        "player": player,
        "turn": 1,
        "kind": "Idle",
        "answer": answer,
        "step": 0,
        "chosen": 0,
        "chances": [0.6, 0.3, 0.1],
        "said": ["Pass", "Activate Mystical Space Typhoon", "Activate Book of Moon"],
        "play": None,
        "value": 0.9,
    }


def test_only_the_judged_networks_plays_get_lines_where_another_sits_opposite():
    setup = {"seed": 7, "decks": ["first", "own"]}
    game = Game(0, setup, [{}, {}], None, LOCATIONS, sides=(1, 0))
    game.record = {"responses": [1, 2, 3]}
    game.firsts = {1: table([]), 2: table([])}
    game.decisions = [decided(0, 0), decided(1, 1), decided(1, 2)]
    lines = lines_of(game, 6, 1)
    # The other network answers at seat 0: its decision gets no line, and each line is played
    # on by the same two networks at the same seats.
    assert [(line.at, line.given) for line in lines] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert all(line.sides == (1, 0) for line in lines)
    assert game.told()["sides"] == [1, 0] and game.told()["values"] == [0.9, 0.9, 0.9]
    # A network against itself is judged at both seats.
    game.sides = (0, 0)
    assert {line.at for line in lines_of(game, 6, 1)} == {0, 1, 2}


def test_the_report_says_whose_plays_it_counts():
    rows = [row(0, 4, ("better", "better", "better"))]
    alone = "\n".join(told(rows, Counter(games=1, decisions=9, examined=9)))
    facing = "\n".join(told(rows, Counter(games=1, decisions=9, examined=4, opposite=1)))
    assert "a game (both seats):" in alone
    assert "a game (one seat, another network opposite):" in facing

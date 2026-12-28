"""`tools/network_search.py`: the worlds of a decision, the answers played on and the one taken,
on numbers whose answers are known, and the report; through the pool, a search that never leaves
its first choice plays the plain games, every game played on from a decision comes to it, and a
search is the same every time."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.test_web_client_duels import needs_the_environment, network

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("network_search", ROOT / "tools/network_search.py")
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules["network_search"] = tool
SPEC.loader.exec_module(tool)


def test_a_worlds_seed_is_the_decisions_and_the_worlds() -> None:
    seeds = {tool.world_seed(7, answer, world) for answer in range(50) for world in range(50)}
    assert len(seeds) == 2500
    assert all(0 <= seed < 2**64 for seed in seeds)
    assert tool.world_seed(7, 3, 4) == tool.world_seed(7, 3, 4)
    assert tool.world_seed(7, 3, 4) != tool.world_seed(8, 3, 4)


def test_how_a_game_ended_for_a_seat() -> None:
    assert tool.result({"winner": 1}, 1) == 1.0
    assert tool.result({"winner": 0}, 1) == 0.0
    assert tool.result({"winner": 2}, 0) == 0.5
    assert tool.result({"winner": None, "limit": True}, 0) == 0.5
    assert tool.result({"winner": 1, "failure": "a world cannot be dealt"}, 1) is None


def choice(kind: int, code: int | None) -> dict:
    card = None if code is None else {"code": code, "controller": 0, "location": 2}
    return {"kind": kind, "description": 0, "card": card, "members": []}


def test_the_likeliest_answers_count_copies_of_a_card_once() -> None:
    # Two copies of a card in hand to summon, another card, and the end of the turn.
    view = {"choices": [choice(1, 100), choice(1, 100), choice(1, 200), choice(10, None)]}
    scores = np.array([2.0, 2.5, -1.0, 0.5])
    assert tool.candidates(view, scores, 6) == [1, 3, 2]
    assert tool.candidates(view, scores, 2) == [1, 3]
    # An answer of next to no chance is one; one not offered is none.
    assert tool.candidates(view, np.array([0.0, 0.0, -80.0, -1e9]), 6) == [0, 2, 3]
    assert tool.candidates(view, np.array([1.0, -np.inf, 0.0, -np.inf]), 6) == [0, 2]


def test_a_pilots_answer_stands_first_whatever_the_network_thinks_of_it() -> None:
    # Two copies of a card in hand to summon, another card, and the end of the turn.
    view = {"choices": [choice(1, 100), choice(1, 100), choice(1, 200), choice(10, None)]}
    scores = np.array([2.0, 2.5, -9.0, 0.5])
    assert tool.candidates(view, scores, 6, given=2) == [2, 1, 3]
    assert tool.candidates(view, scores, 2, given=2) == [2, 1]
    # The copy it gives is kept for the likelier one.
    assert tool.candidates(view, scores, 6, given=0) == [0, 3, 2]


def test_a_pilot_named_plays_the_learners_list(tmp_path, monkeypatch) -> None:
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    (tmp_path / "two" / "tl-1.ydk").write_text("#main\n")
    monkeypatch.setenv("YGO_EXTRA_DECKS", f"{tmp_path / 'one'}:{tmp_path / 'two'}")
    listed = str((tmp_path / "two" / "tl-1.ydk").resolve())

    def piloted(pilot: str | None, learner: str) -> tuple:
        return tool.piloted(argparse.Namespace(pilot=pilot), learner)

    # No pilot, the learner's deck's own, and the same one named: the deck as it is.
    assert piloted(None, "tl-1") == ("tl-1", None)
    assert piloted("", "blackwing") == ("blackwing", None)
    assert piloted("blackwing", "blackwing") == ("blackwing", None)
    assert piloted("blackwing", "tl-1") == ("blackwing", listed)
    with pytest.raises(SystemExit, match="tl-2.ydk"):
        piloted("blackwing", "tl-2")
    game = {"learner_player": 1, "opponent": "lightsworn", "seed": 5}
    setup = tool.setup_of("blackwing", game, 4096, ("shown", "shown"), learner_list=listed)
    assert setup["decks"] == ["lightsworn", "blackwing"] and setup["lists"] == [None, listed]
    assert "lists" not in tool.setup_of("blackwing", game, 4096, ("shown", "shown"))


def test_a_decision_is_searched_unless_a_card_is_banished_unknown() -> None:
    cards = [{"location": 2, "code": 5}, {"location": 6, "code": 7}]
    # A Main and a Battle Phase command, a chain window, a yes-or-no question.
    for kind in (1, 2, 3, 4):
        assert tool.searchable({"step": 0, "cards": cards}, kind)
    # An option, the second step of a transaction, a card banished face-down.
    assert not tool.searchable({"step": 0, "cards": cards}, 5)
    assert not tool.searchable({"step": 1, "cards": cards}, 3)
    assert not tool.searchable({"step": 0, "cards": [*cards, {"location": 6, "code": 0}]}, 1)


def test_paired_gaps_and_their_error() -> None:
    gap, error, count = tool.paired([1.0, 0.0, None, 1.0], [0.0, 0.0, 1.0, None])
    assert (gap, count) == (0.5, 2)
    assert error == pytest.approx(0.5)
    assert tool.paired([None], [1.0]) == (0.0, math.inf, 0)


def test_the_answers_a_later_stage_plays() -> None:
    first, better, level = [0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]
    worse, best = [0.0] * 4, [1.0] * 4
    results = {0: first, 1: better, 2: level, 3: worse, 4: best}
    assert tool.staged(results, 0, 2) == [0, 4, 1]
    assert tool.staged(results, 0, 1) == [0, 4]
    # None did better than the first choice: no later stage.
    assert tool.staged({0: first, 2: level, 3: worse}, 0, 2) == []
    # A world without a result counts in none.
    assert tool.staged({0: [None, 0.0], 1: [1.0, None]}, 0, 2) == [0, 1]


def test_the_answer_taken() -> None:
    worlds = 32
    first = [0.0] * worlds
    ahead = [float(world % 2) for world in range(worlds)]
    # One world better in 32: a lead of one standard error.
    slightly = [float(world == 0) for world in range(worlds)]
    always = [1.0] * worlds
    assert tool.decided({0: first, 1: ahead, 2: slightly}, 0, 1.645) == (1, 0.5)
    assert tool.decided({0: first, 2: slightly}, 0, 1.645) == (0, 0.0)
    assert tool.decided({0: first, 2: slightly}, 0, 0.9) == (2, 1 / 32)
    # The one that leads most, a lead the same in every world among them.
    assert tool.decided({0: first, 1: ahead, 3: always}, 0, 1.645) == (3, 1.0)
    assert tool.decided({0: first, 1: ahead}, 0, math.inf) == (0, 0.0)


# What a decision searched with screens beside it keeps beyond what the search alone keeps.
BESIDE = ("screens", "fresh_plays", "played")


def driven(generator: object, task: dict, played: dict) -> None:
    """A decision's search played to its end on known plays: `played[answer][world]` its result
    and its values at the horizons (none where the play ended first), each come to at its 5th
    decision of 9; a play the search drops at a horizon (`task["stop_at"]`) that comes to it
    there, with no result (STOPPED)."""
    for plays in generator:
        for answer, world in plays:
            found, values = played[answer][world]
            count = 9
            stop = task.get("stop_at", {}).get((answer, world))
            if stop is not None and values[stop] is not None:
                found, count = tool.STOPPED, 5
            task["results"][answer][world] = found
            if "plays" in task:
                reach = [None if value is None else 5 for value in values]
                task["plays"][answer][world] = (values, reach, count)


# Answers 0 (the first choice), 1 and 2 of a decision, in six worlds: each play's result and its
# values at two horizons (none where it ended before one); two worlds a stage and two judged.
PLAYED = {
    answer: [(found, values or [None, None]) for found, values in worlds]
    for answer, worlds in {
        0: [(0.0, [0.2, -0.5]), (0.0, [-0.4, -0.5]), (0.0, [0.0, -0.5]), (1.0, [0.0, -0.5]),
            (0.0, None), (1.0, None)],
        1: [(1.0, [0.5, None]), (0.0, [0.1, None]), (1.0, [0.8, -0.6]), (1.0, [0.8, -0.6]),
            (1.0, None), (1.0, None)],
        2: [(0.0, [-0.1, 0.3]), (0.0, [-0.5, 0.3]), (0.0, [-0.2, 0.4]), (0.0, [-0.2, 0.4]),
            (0.0, None), (1.0, None)],
    }.items()
}


def searched_task() -> dict:
    return {
        "game": 0, "cut": 3, "kind": 1, "first": 0, "candidates": [0, 1, 2],
        "chances": np.array([0.7, 0.2, 0.1]), "kinds": ["a", "b", "c"],
        "view": {"turn": 2, "choices": [{}, {}, {}]},
    }


def said(view: dict, answer: int) -> str:
    return f"answer {answer}"


def test_screens_beside_a_search_make_their_own_stages_and_leave_its_answer_alone() -> None:
    # A screen at each of two horizons. The search plays 0 and 1 on (1 won a world 0 did not)
    # and takes 1. The first horizon's screen does too, by its values. The second's plays 0, 2
    # and 1 on: where a play ended before the horizon its end counts (1's first two worlds, a win
    # 1 and a loss -1), and it takes 2, which only it played on: judged beside the first choice
    # with the search's.
    played = PLAYED
    args = argparse.Namespace(stages=[2, 4], judge=2, kept=2, z=1.645, horizons=[1, 2])
    task = searched_task
    alone, beside = task(), task()
    driven(tool.searching(alone, args), alone, played)
    driven(tool.searching_screened(beside, args), beside, played)
    for key in ("played", "worlds", "chosen", "lead", "judged", "fresh"):
        assert beside[key] == alone[key]
    assert (alone["chosen"], alone["judged"]["lead"]) == (1, 0.5)
    first, second = beside["screens"]
    assert (first["played"], first["chosen"], first["lead"]) == ([0, 1], 1, pytest.approx(0.6))
    assert first["judged"] == alone["judged"]
    assert (second["played"], second["chosen"], second["lead"]) == ([0, 2, 1], 2, pytest.approx(0.85))
    assert second["judged"] == {"lead": 0.0, "error": 0.0, "worlds": 2}
    assert beside["judged_answers"] == [0, 1, 2]
    # 2's later worlds, played for the second screen alone, go as far as its horizon only.
    assert beside["stop_at"] == {(2, 2): 1, (2, 3): 1}
    whole = task()
    to_the_end = argparse.Namespace(**vars(args), to_the_end=True)
    driven(tool.searching_screened(whole, to_the_end), whole, played)
    assert whole["stop_at"] == {} and whole["screens"] == beside["screens"]
    # Kept as the search keeps a decision: its own results as alone, 2's later worlds the
    # second screen's alone; the plays and screens beside them.
    places = [{"game": {"index": 7, "opponent": "x"}}]
    kept_alone = tool.told(alone, places, said)
    kept = tool.told(beside, places, said)
    assert kept["candidates"][2]["results"] == [0.0, 0.0, None, None]
    assert kept["played"] == [0, 1]
    assert {key: value for key, value in kept.items() if key not in BESIDE} | {
        "candidates": [
            {key: value for key, value in candidate.items() if key != "plays"}
            for candidate in kept["candidates"]
        ]
    } == kept_alone
    assert kept["candidates"][1]["plays"][0] == [1.0, 0.5, None, 5, None, 9]
    assert [screen["chosen"] for screen in kept["screens"]] == [1, 2]
    assert sorted(kept["fresh_plays"]) == ["0", "1", "2"]
    assert kept["fresh_plays"]["2"][1] == [1.0, None, None, None, None, 9]
    # Read: the first screen found what the search did, the second nothing, each play of theirs
    # stopped at the horizon (5 decisions) where it came to it.
    found = {
        "horizons": [1, 2], "stages": [2, 4], "z": 1.645, "games": [{"index": 7}],
        "decisions": [kept],
    }
    lines = tool.screen_lines(found)
    text = "\n".join(lines)
    assert "the search: +50.00" in text
    at_one = next(index for index, line in enumerate(lines) if line.startswith("    1 turn:"))
    at_two = next(index for index, line in enumerate(lines) if line.startswith("    2 turns:"))
    # Each screen at the run's bar and at the two stricter ones, replayed from the same plays: the
    # first screen's lead over the first choice is 4.9 standard errors, the second's 29.
    # Each screen at the run's bar and at the two stricter ones, each with the three least leads,
    # replayed from the same plays: the first screen's value leads the first choice by 0.6 (30
    # points of chance), 4.9 standard errors; the second's by 0.85, 29 standard errors.
    bars = [
        f"at z {z}, a lead of {least} points or more"
        for z in ("1.645", "2.326", "3.09")
        for least in (0, 1, 2)
    ]
    first_rows, second_rows = lines[at_one + 1 : at_one + 10], lines[at_two + 1 : at_two + 10]
    assert [line.split(":")[0].strip() for line in first_rows] == bars
    assert [line.split(": ")[1].split(" ±")[0] for line in first_rows] == ["+50.00"] * 9
    assert [line.split(": ")[1].split(" ±")[0] for line in second_rows] == ["+0.00"] * 9
    # The replay takes what the run's screens took at its bar; at a bar of 10 only the second
    # screen still leaves the first choice, and for a least lead over its 42.5 points neither.
    assert [tool.screen_pick(kept, slot, 1.645) for slot in (0, 1)] == [(1, 0.5), (2, 0.0)]
    assert [tool.screen_pick(kept, slot, 10.0) for slot in (0, 1)] == [(0, 0.0), (2, 0.0)]
    assert tool.screen_pick(kept, 1, 1.645, 0.42) == (2, 0.0)
    assert tool.screen_pick(kept, 1, 1.645, 0.43) == (0, 0.0)
    # The search's plays: 3 answers in 2 worlds, 2 of them on to 4, 2 judged in 2: 14 plays of
    # 9 decisions. The first screen's, the same plays at 5 where they came to the horizon.
    assert "its plays 0.0M decisions" in text
    assert tool.screen_lines({**found, "horizons": []}) == []
    # What the search found for each 1,000 games played on counts its own 14, not the screens'
    # beside them: 50 points in the one game.
    judged = {**found, "judge": 2, "played": {"branches": 30}}
    assert tool.own_plays(judged) == 14
    assert "+3571.429 points for each 1,000 games played on" in "\n".join(tool.judged_lines(judged))


def test_a_search_by_a_screen_alone_stops_its_stages_at_the_horizon_and_judges_to_the_end() -> None:
    # The plays above, as a search by the screen of two turns on alone plays them: its stages
    # are the second screen's, 0, 2 and 1 played on, each play dropped where it comes to the
    # horizon (1's first two worlds ended first: a win and a loss), and it takes 2, its value's
    # lead 0.85, 29 standard errors; judged beside the first choice in the fresh worlds played to
    # the end.
    played = {
        answer: [(found, values[1:]) for found, values in worlds]
        for answer, worlds in PLAYED.items()
    }

    def search(screen: list) -> dict:
        args = argparse.Namespace(stages=[2, 4], judge=2, kept=2, z=1.645, screen=screen)
        task = searched_task()
        driven(tool.searching_by_screen(task, args), task, played)
        return task

    task = search([2, 1.645, 0])
    assert (task["played"], task["worlds"], task["chosen"]) == ([0, 2, 1], 4, 2)
    assert task["lead"] == pytest.approx(0.85)
    assert task["stop_at"] == {
        (answer, world): 0 for answer in (0, 1, 2) for world in range(4)
    }
    assert task["results"][1] == {0: 1.0, 1: 0.0, 2: tool.STOPPED, 3: tool.STOPPED}
    assert task["judged"] == {"lead": 0.0, "error": 0.0, "worlds": 2}
    assert task["fresh"] == {0: [0.0, 1.0], 2: [0.0, 1.0]}
    assert task["screens"] == [
        {"horizon": 2, "played": [0, 2, 1], "worlds": 4, "chosen": 2,
         "lead": task["lead"], "judged": task["judged"]}
    ]
    # Kept as a search keeps a decision with screens beside it: a stopped play's result none,
    # its values and the decisions it took to the horizon kept.
    places = [{"game": {"index": 7, "opponent": "x"}}]
    kept = tool.told(task, places, said)
    assert [candidate["results"] for candidate in kept["candidates"]] == [
        [None] * 4, [1.0, 0.0, None, None], [None] * 4
    ]
    assert kept["candidates"][2]["plays"][0] == [tool.STOPPED, 0.3, 5, 5]
    assert kept["candidates"][1]["plays"][0] == [1.0, None, None, 9]
    assert kept["fresh_plays"]["2"] == [[0.0, None, None, 9], [1.0, None, None, 9]]
    # It takes what the same screen beside a search takes from the same plays, at the bar and
    # the least lead it is given (`screen_pick`, which the screen agreed on was read by): over
    # 42 points of chance 2 still, over 43 the first choice, which is not judged.
    with_screens = searched_task()
    screens = argparse.Namespace(stages=[2, 4], judge=2, kept=2, z=1.645, horizons=[1, 2])
    driven(tool.searching_screened(with_screens, screens), with_screens, PLAYED)
    beside = tool.told(with_screens, places, said)
    for z, least in ((1.645, 0), (10.0, 0), (1.645, 42), (1.645, 43), (100.0, 0)):
        alone = search([2, z, least])
        lead = alone["judged"]["lead"] if alone["judged"] else 0.0
        assert tool.screen_pick(beside, 1, z, least / 100) == (alone["chosen"], lead)
        if alone["chosen"] == 0:
            assert alone["judged"] is None and alone["judged_answers"] == []
    assert search([2, 1.645, 43])["chosen"] == 0 and search([2, 100.0, 0])["chosen"] == 0
    # Where it names no screen, the one agreed on 2026-12-14.
    assert tool.screen_of(argparse.Namespace(screen=[])) == (2, 3.09, 0.02)
    assert tool.screen_of(argparse.Namespace(screen=[1, 2.326, 1])) == (1, 2.326, 0.01)
    assert tool.screen_of(argparse.Namespace()) is None
    assert tool.horizons_of(argparse.Namespace(screen=[], horizons=None)) == [2]
    # Read: its leads judged as the search's are, the stops and what its plays cost, nothing of
    # the screens beside a search.
    found = {
        "checkpoint": "a.pt", "opponent": "b.pt", "case": "c", "candidates": 3,
        "stages": [2, 4], "judge": 2, "z": 1.645, "horizons": [2],
        "screen": {"turns": 2, "z": 1.645, "least": 0.0},
        "games": [{"index": 7, "searched": 1.0, "plain": 0.0}],
        "decisions": [kept],
        "played": {"branches": 18, "decisions": 98},
        "seconds": {"searched": 3600.0},
    }
    told = tool.report(found)
    assert told.splitlines()[0] == (
        "a.pt searched by its value alone, against b.pt held, 1 games of c: 3 answers, worlds "
        "2/4 each played to the value 2 turns on, judged in 2 fresh, z 1.645, a lead of 0 "
        "points or more"
    )
    assert "the answers taken lead the first choice by +0.00 ± " in told
    # 12 stage plays, 10 stopped at 5 decisions and 2 ended at 9; 4 judged, at 9 each.
    assert (
        "  played to the value 2 turns on: 83% of its stages' 12 plays came to it, the rest "
        "ended first; its plays 0.00M decisions, 104 a searched decision (its stages 68, its "
        "judgement 36)"
    ) in told.splitlines()
    assert "screens by a value beside the search" not in told
    assert "every other answer" not in told


def test_the_report() -> None:
    found = {
        "checkpoint": "a.pt",
        "opponent": "b.pt",
        "compare": "c.pt",
        "case": "x-vs-met",
        "candidates": 6,
        "stages": [8, 32],
        "judge": 32,
        "z": 1.645,
        "seconds": {"plain": 60.0, "searched": 3600.0},
        "played": {"branches": 10, "decisions": 500, "strayed": 0, "failed": 1, "undealt": 1},
        "games": [
            {"index": 0, "searched": 1.0, "plain": 0.0},
            {"index": 1, "searched": 1.0, "plain": 1.0},
            {"index": 2, "searched": 0.5, "plain": 0.0},
            {"index": 3, "searched": None, "plain": 1.0},
        ],
        "decisions": [
            {
                "game": 0,
                "kind": "Idle",
                "first": 0,
                "chosen": 2,
                "compare": 2,
                "judged": {"lead": 0.25, "error": 0.1, "worlds": 32},
                "candidates": [
                    {
                        "answer": 0,
                        "chance": 0.9,
                        "kind": "EndTurn",
                        "results": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                    },
                    {
                        "answer": 2,
                        "chance": 0.03,
                        "kind": "Activate",
                        "results": [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                    },
                ],
            },
            {
                "game": 1,
                "kind": "Battle",
                "first": 1,
                "chosen": 1,
                "compare": 1,
                "judged": None,
                "candidates": [
                    {"answer": 1, "chance": 0.6, "kind": "Attack", "results": [1.0] * 8}
                ],
            },
        ],
    }
    measured = {
        "records": [
            {
                "checkpoint": "a.pt",
                "evaluation_suite": {"x-vs-met": {"outcomes": ["loss", "win", "loss", "loss"]}},
            }
        ]
    }
    told = tool.report(found, measured)
    assert "worlds 8/32, judged in 32 fresh, z 1.645" in told
    assert "won: plain 33.3%, searched 83.3%" in told
    assert "+50.00 ± 28.87 points (3 games)" in told
    assert "searched 2 decisions (0.5 a game); the first choice left at 1 (50.0%)" in told
    assert "Idle: 1 searched, left at 1" in told
    assert "Battle: 1 searched, left at 0" in told
    assert "under 0.01 0, under 0.05 1, under 0.2 0, under 0.5 0, 0.5 or more 0" in told
    assert "EndTurn -> Activate 1" in told
    # One game of four found a quarter of a result: the game the unit.
    assert (
        "judged in 32 fresh worlds: the answers taken lead the first choice by +6.25 ± 6.25 "
        "points a game (4 games), +12.500 a searched decision; 100% of it in answers under a "
        "chance of 5%"
    ) in told
    assert (
        "by the chance of the answer taken, points a game: under 0.01 +0.00 (0), under 0.05 "
        "+6.25 (1), under 0.2 +0.00 (0), under 0.5 +0.00 (0), 0.5 or more +0.00 (0)"
    ) in told
    assert "by the kind of decision, points a game: Idle +6.25 (1)" in told
    assert "+2500.000 points for each 1,000 games played on" in told
    assert (
        "every other answer in the first 8 worlds, its lead over the first choice by its chance, "
        "points a decision: under 0.05 +25.0 (1)"
    ) in told
    assert "left 1 of 1; the first choice where it was kept 1 of 1;" in told
    assert "the search took it 1 of 1" in told
    assert (
        "10 games from their decisions, 500 decisions (250 a searched decision); 0 came to another"
    ) in told
    assert (
        "1 stopped by the engine, 1 of them where the world could not be dealt; 1.00 h searching"
    ) in told
    assert "ended as in the measure 3 of 4 times" in told


def searched(leads: list[list[float]], chance: float = 0.03) -> dict:
    """A search whose game `g` had decisions whose answers taken were judged at `leads[g]`."""
    decisions = [
        {
            "game": game,
            "kind": "Idle",
            "first": 0,
            "chosen": 1,
            "judged": {"lead": lead, "error": 0.1, "worlds": 32},
            "candidates": [
                {"answer": 0, "chance": 1 - chance, "kind": "EndTurn", "results": [0.0] * 8},
                {"answer": 1, "chance": chance, "kind": "Activate", "results": [0.0] * 8},
            ],
        }
        for game, game_leads in enumerate(leads)
        for lead in game_leads
    ]
    games = [{"index": game} for game in range(len(leads))]
    return {"checkpoint": "x.pt", "games": games, "decisions": decisions}


def test_the_leads_a_game_take_the_game_as_their_unit() -> None:
    told = tool.readings(searched([[0.1, 0.1], [], [], []]))
    assert told["lead"] == pytest.approx(0.05)
    assert told["error"] == pytest.approx(0.05)
    assert (told["games"], told["decisions"]) == (4, 2)
    assert told["per_decision"] == pytest.approx(0.1)
    assert told["under_5"] == pytest.approx(1.0)
    # A lead in an answer of 30%, and a lead that is no lead.
    assert tool.readings(searched([[0.1], [0.1]], chance=0.3))["under_5"] == 0.0
    assert tool.readings(searched([[-0.1], [0.0]]))["under_5"] is None


def test_the_rules_of_the_record() -> None:
    steady, half = searched([[0.03]] * 8), searched([[0.02]] * 8)
    told = tool.decide(steady, half)
    assert "x.pt: +3.00 ± 0.00 points a game, 100% under 5%" in told
    assert "a teacher worth its next gate" in told
    assert "a floor worth an arm" in told
    assert "shift only" not in told and "route closed" not in told
    # Most of the lead in likely answers, and gone at the long champion's.
    likely, gone = searched([[0.03]] * 8, chance=0.3), searched([[0.005]] * 8)
    told = tool.decide(likely, gone)
    assert "a shift only" in told
    assert "teacher" not in told and "floor" not in told
    # Under a point, not told from nothing.
    noise = searched([[0.01], [-0.01], [0.0], [0.01]])
    assert "route closed" in tool.decide(noise, noise)
    # Between the marks.
    assert "not decided" in tool.decide(searched([[0.015]] * 8, chance=0.3), steady)


def test_a_searched_decision_in_words() -> None:
    decision = {
        "before": 7,
        "turn": 3,
        "kind": "Chain",
        "answers": 2,
        "first": 1,
        "chosen": 0,
        "candidates": [
            {"answer": 1, "chance": 0.999, "said": "Chain: Pass", "results": [0.0, 1.0, 0.0]},
            {"answer": 0, "chance": 0.001, "said": "Chain: Activate X", "results": [1.0, 1.0, None]},
        ],
        "judged": {"lead": 0.5, "error": 0.5, "worlds": 2},
    }
    lines = tool.decision_said(decision)
    assert lines[0] == "answer 7, turn 3, Chain (2 answers):"
    assert lines[1].split() == ["first", "99.9%", "Chain:", "Pass"]
    assert lines[2].split()[:4] == ["TAKEN", "0.1%", "+50.0", "±"]
    assert lines[3] == "  judged in 2 fresh worlds: +50.0 ± 50.0"
    # A lead judged in fewer than two worlds that could be dealt has no error.
    decision["judged"] = {"lead": 1.0, "error": None, "worlds": 1}
    assert tool.decision_said(decision)[3] == "  judged in 1 fresh worlds: +100.0"


@pytest.mark.integration
@needs_the_environment
def test_a_search_through_the_pool_plays_its_games_and_comes_to_every_decision() -> None:
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool, evaluate_games

    # One network at both seats of a mirror: games the deal decides, where an answer's worlds
    # differ, so that some answer leads another. (Two untrained networks, one wins every world.)
    model = held = network(3)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 4, 52_000)
    ]
    with DuelPool(ROOT, threads=2, slots=4) as pool:
        plain = evaluate_games(
            pool, model, "cpu", learner="blackwing", assignments=games, limit=4096, held=held
        )

    def search(z: float) -> tuple:
        args = argparse.Namespace(
            candidates=3, stages=[2, 3], judge=2, kept=2, z=z, most=4, limit=4096
        )
        with (
            Environment(ROOT) as environment,
            DuelPool(ROOT, threads=2, slots=64, groups=2) as pool,
        ):
            return tool.search_games(
                pool,
                (model, held),
                held,
                "cpu",
                "blackwing",
                games,
                args,
                describer(environment),
                pool.choice_names,
            )

    # Never leaving its first choice, the search plays the plain games, and judges nothing.
    ends, decisions, stats = search(math.inf)
    outcomes = {"win": 1.0, "loss": 0.0, "draw": 0.5}
    assert [end["searched"] for end in ends] == [outcomes[game["outcome"]] for game in plain]
    assert 0 < len(decisions) <= 4 * len(games)
    assert all(decision["chosen"] == decision["first"] for decision in decisions)
    assert all(decision["judged"] is None for decision in decisions)
    # Every game played on from a decision came to it, and every world of every answer has
    # its result but one the engine could not deal, which has none.
    assert stats["strayed"] == 0
    assert stats["failed"] == stats["undealt"]
    assert stats["branches"] >= 2 * sum(len(decision["candidates"]) for decision in decisions)
    first_worlds = [
        value
        for decision in decisions
        for candidate in decision["candidates"]
        for value in candidate["results"][:2]
    ]
    assert first_worlds.count(None) <= stats["undealt"] < len(first_worlds) / 2
    assert all("compare" in decision for decision in decisions)
    # A search that leaves its first choice for any lead: the same every time, and where it
    # left it, the answer taken and the first choice judged in fresh worlds, each with a result.
    once = search(-math.inf)
    assert search(-math.inf) == once
    left = [decision for decision in once[1] if decision["chosen"] != decision["first"]]
    assert left
    for decision in left:
        assert decision["judged"]["worlds"] == 2
        assert set(decision["fresh"]) == {str(decision["first"]), str(decision["chosen"])}
        assert all(value is not None for values in decision["fresh"].values() for value in values)
    assert all(
        decision["judged"] is None
        for decision in once[1]
        if decision["chosen"] == decision["first"]
    )


def test_games_against_some_decks_are_the_suites_own(tmp_path) -> None:
    # Those decks' games of the whole suite, on the same deals and under the same numbers.
    case = {"name": "a", "learner": "x", "opponent": "p,q,r", "opponent_policy": "checkpoint", "games": 4}
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"name": "s", "primary": "a", "cases": [case]}), encoding="utf8")

    def games(against, count=None):
        return tool.suite_games(
            argparse.Namespace(
                suite=suite, case=None, seed=2012, per_opponent=2, games=count, against=against
            )
        )[2]

    every = games(None)
    assert len(every) == 6
    assert games(["r", "p"]) == [game for game in every if game["opponent"] != "q"]
    assert games(["r"], 1) == [game for game in every if game["opponent"] == "r"][:1]
    with pytest.raises(SystemExit, match="meets no z"):
        games(["p", "z"])


def test_each_network_is_told_the_pairings_it_plays() -> None:
    games = [{"opponent": "burn"}, {"opponent": "heroes", "learner": "monarch"}]
    ours, theirs = tool.pairings_of("blackwing", games)
    assert ours == {("blackwing", "burn"), ("monarch", "heroes")}
    assert theirs == {("burn", "blackwing"), ("heroes", "monarch")}


def test_games_among_lists_are_drawn_as_training_draws_its_pairs(tmp_path, monkeypatch) -> None:
    # Ordered pairs of the folder's lists, the learner's first, drawn from every pair as
    # training's duels against itself draw them; the learner's seat in turn, a deal a game.
    from ygo_training.environment import EXTRA_DECKS
    from ygo_training.schedules import allocate_balanced_pairs

    for name in ("tl-00003", "tl-00001", "tl-00002"):
        (tmp_path / f"{name}.ydk").write_text("#main\n", encoding="utf8")
    (tmp_path / "README.md").write_text("not a list\n", encoding="utf8")
    args = argparse.Namespace(lists=tmp_path, games=7, seed=11)
    # The environment reads the lists only where YGO_EXTRA_DECKS names their folder.
    monkeypatch.setenv(EXTRA_DECKS, "/elsewhere")
    with pytest.raises(SystemExit, match=EXTRA_DECKS):
        tool.suite_games(args)
    monkeypatch.setenv(EXTRA_DECKS, os.pathsep.join(["/elsewhere", str(tmp_path)]))
    name, learner, games = tool.suite_games(args)
    lists = ["tl-00001", "tl-00002", "tl-00003"]
    pairs = allocate_balanced_pairs([(a, b) for a in lists for b in lists], 7, seed=11)
    assert [(game["learner"], game["opponent"]) for game in games] == pairs
    assert len(set(pairs)) == 7
    assert [game["index"] for game in games] == list(range(7))
    assert [game["learner_player"] for game in games] == [0, 1, 0, 1, 0, 1, 0]
    assert len({game["seed"] for game in games}) == 7
    assert all(game["other"] == "checkpoint" for game in games)
    assert learner == games[0]["learner"] and str(tmp_path) in name
    # A game's own list is the learner's deck of its duel, in the seat the game gives it.
    for game in games[:2]:
        setup = tool.setup_of("blackwing", game, 4096, ("kept", "shown"))
        seat = game["learner_player"]
        assert setup["decks"][seat] == game["learner"]
        assert setup["decks"][1 - seat] == game["opponent"]
        # Each seat is shown what its network was trained on, the learner's named first.
        assert setup["seats"][seat] == {"control": "caller", "kept": True}
        assert setup["seats"][1 - seat] == {"control": "caller"}
    with pytest.raises(SystemExit, match="--games"):
        tool.suite_games(argparse.Namespace(lists=tmp_path, games=None, seed=11))


@pytest.mark.integration
@needs_the_environment
def test_a_search_of_a_pilots_play_that_changes_nothing_plays_the_pilots_games() -> None:
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool, evaluate_games

    model = held = network(3)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 6, 52_000)
    ][:4]
    with DuelPool(ROOT, threads=2, slots=4) as pool:
        plain = evaluate_games(
            pool, model, "cpu", learner="blackwing", assignments=games, limit=4096, held=held,
            pilot=True,
        )  # fmt: skip
    args = argparse.Namespace(
        candidates=3, stages=[2, 3], judge=2, kept=2, z=math.inf, most=4, limit=4096, pilot=""
    )
    with Environment(ROOT) as environment, DuelPool(ROOT, threads=2, slots=64, groups=2) as pool:
        ends, decisions, stats = tool.search_games(
            pool, (model, held), held, "cpu", "blackwing", games, args, describer(environment),
            pool.choice_names,
        )  # fmt: skip
    # An answer a caller's seat is never offered, in whose place the network's stands, is the one
    # thing a game can differ by.
    assert sum(end["withdrawn"] for end in ends) == stats["withdrawn"]
    whole = [
        (end["digest"], game["digest"])
        for end, game in zip(ends, plain, strict=True)
        if not end["withdrawn"]
    ]
    assert len(whole) >= 2
    assert all(searched == played for searched, played in whole)
    # An untrained network's first choices are not what the pilot answers.
    assert decisions and all(decision["chosen"] == decision["first"] for decision in decisions)
    likeliest = [
        max(decision["candidates"], key=lambda one: one["chance"])["answer"]
        for decision in decisions
    ]
    assert likeliest != [decision["first"] for decision in decisions]
    assert stats["strayed"] == 0


@pytest.mark.integration
@needs_the_environment
def test_a_game_followed_goes_on_as_it_was_played_whatever_its_search_takes(tmp_path) -> None:
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.pool import DuelPool

    model, player = network(3), network(5)
    games = [
        {"index": index, "learner": "blackwing", "opponent": "blackwing", "learner_player": index % 2,
         "seed": 61_000 + index, "other": "checkpoint"}
        for index in range(2)
    ]  # fmt: skip

    def search(learner: object, games: list, z: float, follow: Path | None) -> tuple:
        args = argparse.Namespace(
            candidates=3, stages=[2, 3], judge=2, kept=2, z=z, most=2, limit=4096, follow=follow
        )
        with (
            Environment(ROOT) as environment,
            DuelPool(ROOT, threads=2, slots=64, groups=2) as pool,
        ):
            return tool.search_games(
                pool, (learner, model), None, "cpu", "blackwing", games, args,
                describer(environment), pool.choice_names,
            )  # fmt: skip

    # Another player's games, and the search of them by a network that would play otherwise.
    made, _, _ = search(player, games, math.inf, None)
    kept = [
        {**game, "answers": end["answers"], "digest": end["digest"]}
        for game, end in zip(games, made, strict=True)
    ]
    follow = tmp_path / "games.json"
    follow.write_text(json.dumps(kept), encoding="utf8")
    name, learner, read = tool.suite_games(argparse.Namespace(follow=follow, games=None))
    assert (str(follow) in name, learner, read) == (True, "blackwing", kept)
    ends, decisions, _ = search(model, read, -math.inf, follow)
    assert [end["answers"] for end in ends] == [end["answers"] for end in made]
    assert [end["digest"] for end in ends] == [end["digest"] for end in made]
    # The answer given stands first, and the search left some of them.
    of_game = {game["index"]: game["answers"] for game in kept}
    assert decisions
    for decision in decisions:
        assert decision["first"] == of_game[decision["game"]][decision["before"]]
        assert decision["candidates"][0]["answer"] == decision["first"]
    assert any(decision["chosen"] != decision["first"] for decision in decisions)
    # Without answers a game is followed as the network plays it.
    plain, _, _ = search(model, games, math.inf, None)
    own, left, _ = search(model, games, -math.inf, follow)
    assert [end["digest"] for end in own] == [end["digest"] for end in plain]
    assert any(decision["chosen"] != decision["first"] for decision in left)
    # A game that does not come to its digest again is refused.
    with Environment(ROOT) as environment:
        tool.played_as_recorded(environment, read, 4096, ("shown", "shown"))
        with pytest.raises(SystemExit, match="game 1 does not play again"):
            tool.played_as_recorded(
                environment, [read[0], {**read[1], "digest": "0"}], 4096, ("shown", "shown")
            )


@pytest.mark.integration
@needs_the_environment
def test_games_that_name_their_learners_deck_play_it_plain_searched_and_recorded() -> None:
    # A game among lists names its learner's deck: the plain game plays it (`evaluate_games`),
    # as the searched game and its record do, in the seat the game gives it.
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.pool import DuelPool, evaluate_games

    model = held = network(3)
    decks = [
        ("lightsworn", "blackwing"),
        ("blackwing", "lightsworn"),
        ("lightsworn", "lightsworn"),
        ("lightsworn", "blackwing"),
    ]
    games = [
        {
            "index": index,
            "learner": own,
            "opponent": other,
            "learner_player": index % 2,
            "seed": 61_000 + 10_000 * index,
            "other": "checkpoint",
        }
        for index, (own, other) in enumerate(decks)
    ]
    with DuelPool(ROOT, threads=2, slots=4) as pool:
        plain = evaluate_games(
            pool, model, "cpu", learner="blackwing",
            assignments=[{**game, "keep_record": True} for game in games], limit=4096, held=held,
        )  # fmt: skip
    args = argparse.Namespace(
        candidates=3, stages=[2, 3], judge=2, kept=2, z=math.inf, most=4, limit=4096
    )
    with Environment(ROOT) as environment:
        with DuelPool(ROOT, threads=2, slots=64, groups=2) as pool:
            ends, decisions, _ = tool.search_games(
                pool, (model, held), held, "cpu", "blackwing", games, args,
                describer(environment), pool.choice_names,
            )  # fmt: skip
        rows = tool.game_records(environment, ends, plain, "blackwing")
    # Never leaving its first choice, the search plays the plain games, each on its own decks.
    outcomes = {"win": 1.0, "loss": 0.0, "draw": 0.5}
    assert [end["searched"] for end in ends] == [outcomes[game["outcome"]] for game in plain]
    assert decisions and all(decision["chosen"] == decision["first"] for decision in decisions)
    for game, end, row in zip(games, ends, rows, strict=True):
        seat = int(game["learner_player"])
        assert end["learner"] == game["learner"]
        assert end["setup"]["decks"][seat] == game["learner"]
        assert end["setup"]["decks"][1 - seat] == game["opponent"]
        assert (row["a"], row["b"]) == (game["learner"], game["opponent"])
        for which in ("search", "baseline"):
            assert row[which]["record"]["players"][seat] == f"Learner ({game['learner']})"


def test_games_searched_in_seats_that_draw_their_zones_play_again_only_in_such_seats() -> None:
    full, others = ("full", "full"), ("shown", "kept")
    assert tool.views_again({"views": ["full", "full"]}, full) == ["full", "full"]
    # A pilot places the cards of every other seat, whatever it is shown.
    assert tool.views_again({"views": ["kept", "shown"]}, others) == ["shown", "kept"]
    # A search from before its views were kept was one of seats shown what a pilot is.
    assert tool.views_again({}, others) == ["shown", "kept"]
    for found, views in (
        ({"views": ["full", "full"]}, others),
        ({"views": ["full", "shown"]}, ("shown", "full")),
        ({}, full),
    ):
        with pytest.raises(SystemExit, match="do not play again in seats shown"):
            tool.views_again(found, views)


@pytest.mark.integration
@needs_the_environment
@pytest.mark.parametrize("seen", ["kept", "full"])
def test_a_search_of_a_network_shown_more_than_a_pilot_is_read_in_the_seats_it_was_made_in(
    seen, monkeypatch, tmp_path
) -> None:
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.inference import scored
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool, evaluate_games

    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from every_answer import asked, mistakes, positions, views_asked

    model = held = network(3, seen)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 2, 52_000)
    ]
    with DuelPool(ROOT, threads=2, slots=4) as pool:
        plain = evaluate_games(
            pool, model, "cpu", learner="blackwing",
            assignments=[{**game, "keep_record": True} for game in games], limit=4096, held=held,
        )  # fmt: skip
    args = argparse.Namespace(
        candidates=3, stages=[2, 3], judge=2, kept=2, z=-math.inf, most=4, limit=4096
    )
    with Environment(ROOT) as environment:
        with DuelPool(ROOT, threads=2, slots=64, groups=2) as pool:
            ends, decisions, stats = tool.search_games(
                pool, (model, held), held, "cpu", "blackwing", games, args,
                describer(environment), pool.choice_names,
            )  # fmt: skip
        # Every game played on from a decision came to it, its zones the same, and every searched
        # game is played again from its answers.
        assert decisions and stats["strayed"] == 0 and stats["failed"] == stats["undealt"]
        rows = tool.game_records(environment, ends, plain, "blackwing")
        assert all(row["search"]["record"] is not None for row in rows)
        # Each decision read again is the one searched: the network's first choice there is the
        # search's, among as many answers.
        found = {"views": [seen, seen], "decisions": decisions}
        records = {row["index"]: row for row in rows}
        again = list(positions(environment, found, records, seen))
        assert len(again) == len(decisions)
        for decision, view in again:
            assert ("told" in view) == (seen == "full")
            count = len(view["choices"])
            assert count == decision["answers"]
            scores = scored(model, environment, [view], "cpu")[0][0, :count]
            assert int(scores.argmax()) == decision["first"]
        # A network shown what a pilot is is asked at them only where a pilot placed the cards.
        plainly = network(5)
        if seen == "full":
            with pytest.raises(SystemExit, match="do not play again in seats shown"):
                next(positions(environment, found, records, "shown"))
            with pytest.raises(ValueError, match="networks trained on different views"):
                views_asked(model, plainly)
            return
        shown = list(positions(environment, found, records, "shown"))
        assert len(shown) == len(decisions)
        # Asked in one pass, each network answers what its own seat is shown, as asked alone.
        order = [decision for decision, _ in again]
        assert [decision for decision, _ in shown] == order
        alone = {
            "start": asked(model, environment, [view for _, view in again], order, "cpu"),
            "plainly": asked(plainly, environment, [view for _, view in shown], order, "cpu"),
        }
    output = tmp_path / "search.json"
    kept = {**found, "checkpoint": "start.pt", "records": rows}
    kept["games"] = [
        {key: end[key] for key in ("index", "opponent", "learner_player")} for end in ends
    ]
    tool.write_found(output, kept)
    made = {"start.pt": model, "plainly.pt": plainly}
    monkeypatch.setattr(
        "ygo_training.checkpoints.load_inference_model",
        lambda path, device: (made[Path(path).name], None),
    )
    asking = argparse.Namespace(
        search=output, start=Path("start.pt"), networks=["plainly=plainly.pt"],
        to=tmp_path / "asked.json", games=None, device="cpu",
    )  # fmt: skip
    mistakes(asking)
    told = json.loads((tmp_path / "asked.json").read_text())
    assert told["unplayed"] == told["unplayed_games"] == told["start_apart"] == 0
    assert len(told["decisions"]) == len(decisions)
    for name, answers in alone.items():
        # By game and by the decision's place in it, as the search tells them.
        asked_of = {
            (int(decision["game"]), int(decision["before"])): answer
            for decision, answer in zip(order, answers, strict=True)
        }
        for row in told["decisions"]:
            assert row["asked"][name] == pytest.approx(
                asked_of[row["game"], row["before"]], abs=1e-5
            )

    # A game that is another duel in one network's seat is left out for every network, and told.
    gone = int(order[0]["game"])

    def parted(environment, found, records, view):
        for decision, one in positions(environment, found, records, view):
            yield decision, None if view == "shown" and int(decision["game"]) == gone else one

    monkeypatch.setattr("every_answer.positions", parted)
    mistakes(asking)
    left = json.loads((tmp_path / "asked.json").read_text())
    assert left["unplayed_games"] == 1
    assert left["unplayed"] == sum(int(decision["game"]) == gone for decision in order)
    assert [(row["game"], row["before"]) for row in left["decisions"]] == [
        (row["game"], row["before"]) for row in told["decisions"] if row["game"] != gone
    ]


def test_a_searchs_records_are_written_where_asked_or_beside_it(tmp_path) -> None:
    # Its records a game a line, apart from its output, which keeps none of them.
    rows = [{"index": 3}, {"index": 1}]
    output, records = tmp_path / "a" / "out.json.part", tmp_path / "b" / "out.records.jsonl"
    tool.write_found(output, {"games": [], "records": rows}, records)
    assert json.loads(output.read_text()) == {"games": []}
    assert [json.loads(line) for line in records.read_text().splitlines()] == rows
    tool.write_found(tmp_path / "out.json", {"games": [], "records": rows})
    assert tool.records_path(tmp_path / "out.json") == tmp_path / "out.records.jsonl"
    assert (tmp_path / "out.records.jsonl").read_text().count("\n") == 2


@pytest.mark.integration
@needs_the_environment
def test_a_searched_game_is_played_again_from_its_answers_and_kept_with_the_plain_one() -> None:
    # Each searched game is played again from its deal and its answers, both seats', to the
    # digest the search came to (`game_records`), where the search left its first choice too; its
    # record plays again as the engine's own, and beside the plain game's is kept as the policies'
    # bench keeps a search's row. A searched decision's answer is the one at its place among them.
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool, evaluate_games

    model = held = network(3)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 4, 52_000)
    ]
    with DuelPool(ROOT, threads=2, slots=4) as pool:
        plain = evaluate_games(
            pool, model, "cpu", learner="blackwing",
            assignments=[{**game, "keep_record": True} for game in games], limit=4096, held=held,
        )  # fmt: skip
    args = argparse.Namespace(
        candidates=3, stages=[2, 3], judge=2, kept=2, z=-math.inf, most=4, limit=4096
    )
    with Environment(ROOT) as environment:
        with DuelPool(ROOT, threads=2, slots=64, groups=2) as pool:
            ends, decisions, _ = tool.search_games(
                pool, (model, held), held, "cpu", "blackwing", games, args,
                describer(environment), pool.choice_names,
            )  # fmt: skip
        rows = tool.game_records(environment, ends, plain, "blackwing")
        assert [row["index"] for row in rows] == [int(game["index"]) for game in games]
        for row, end in zip(rows, ends, strict=True):
            for which in ("search", "baseline"):
                duel = row[which]
                assert duel["record"] is not None
                assert duel["record"]["players"][row["seat"]] == "Learner (blackwing)"
                again = {
                    "seed": row["seed"],
                    "decks": end["setup"]["decks"],
                    "seats": [{"control": "record", "alone": True}] * 2,
                    "record": duel["record"],
                }
                with environment.start(again) as episode:
                    while (over := episode.advance()["over"]) is None:
                        pass
                assert over["digest"] == duel["digest"] and over["winner"] == duel["winner"]
                assert over["turns"] == duel["turns"] and over["departures"] == 0
            assert row["search"]["answers"] == end["answers"]
        # Answers that do not take a game to its end, or past it, play none again.
        end = ends[0]
        assert tool.recorded_game(environment, end["setup"], end["answers"][:-1]) is None
        assert tool.recorded_game(environment, end["setup"], [*end["answers"], 0]) is None
    # The search left its first choice: some searched games parted from their plain ones.
    assert any(row["search"]["digest"] != row["baseline"]["digest"] for row in rows)
    by_index = {row["index"]: row for row in rows}
    for decision in decisions:
        answers = by_index[decision["game"]]["search"]["answers"]
        assert answers[decision["before"]] == decision["chosen"]


def row_scores(network: object, arrays: dict, rows: object, device: str) -> np.ndarray:
    """Scores of a decision's answers from its own row alone: a hash of its fixed-width numbers,
    its kind and its answer. A network's scores round by what else is in their batch, and two
    answers alike (copies of a card) can then trade places."""
    import hashlib

    rows = np.asarray(rows, dtype=np.int64)
    mask = arrays["action_mask"][rows].astype(bool)
    scalars = arrays["scalars"][rows]
    kinds = arrays["decision_kind"][rows]
    scores = np.full(mask.shape, -np.inf)
    for place in range(len(rows)):
        key = scalars[place].tobytes() + kinds[place].tobytes()
        for answer in np.flatnonzero(mask[place]):
            digest = hashlib.blake2b(key + int(answer).to_bytes(2, "little"), digest_size=8)
            scores[place, answer] = int.from_bytes(digest.digest(), "little") % 100_003 / 10_000
    return scores


@needs_the_environment
def test_a_games_search_is_its_own_however_many_duels_play_it(monkeypatch) -> None:
    # Every game is played at once in COPIES duels alike, a stage's plays shared out among them,
    # each going back to the decision it saved (`Pool::save`, `Pool::resume`). With answers a
    # decision's own row decides, the search is the same whatever the copies, decision by
    # decision and world by world. (Checked on 2026-12-12 against the search it replaced, which
    # played each play on in a duel played again to its decision: the same 16 decisions.)
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool

    monkeypatch.setattr(tool, "scores_of", row_scores)
    model = held = network(3)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 4, 52_000)
    ]

    def search(copies: int) -> tuple:
        args = argparse.Namespace(
            candidates=3, stages=[2, 3], judge=2, kept=2, z=-math.inf, most=4, limit=4096,
            copies=copies,
        )
        slots = tool.slots_for(len(games), copies, 2)
        with (
            Environment(ROOT) as environment,
            DuelPool(ROOT, threads=2, slots=slots, groups=tool.GROUPS) as pool,
        ):
            ends, decisions, stats = tool.search_games(
                pool, (model, held), held, "cpu", "blackwing", games, args,
                describer(environment), pool.choice_names,
            )
        return ends, decisions, stats["branches"], stats["decisions"]

    alone = search(1)
    assert alone[1] and any(decision["judged"] for decision in alone[1])
    assert search(3) == alone
    with pytest.raises(SystemExit, match="copies"):
        search(5)


@needs_the_environment
def test_games_shared_out_among_processes_are_put_together_as_one_process_plays_them(
    monkeypatch,
) -> None:
    # With --shards, each process searches every SHARDS-th game (`play_shards`), and `together`
    # puts their outputs back as one process's: the same games, decisions in the same order, and
    # the same plays summed.
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool

    monkeypatch.setattr(tool, "scores_of", row_scores)
    model = held = network(3)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 4, 52_000)
    ]

    def search(some: list) -> dict:
        args = argparse.Namespace(
            candidates=3, stages=[2, 3], judge=2, kept=2, z=-math.inf, most=4, limit=4096,
            copies=2,
        )
        slots = tool.slots_for(len(some), 2, 2)
        with (
            Environment(ROOT) as environment,
            DuelPool(ROOT, threads=2, slots=slots, groups=tool.GROUPS) as pool,
        ):
            ends, decisions, stats = tool.search_games(
                pool, (model, held), held, "cpu", "blackwing", some, args,
                describer(environment), pool.choice_names,
            )
        seconds = {"plain": 1.0, "searched": 2.0, "spent": {"network_seconds": 1.0}}
        records = [{"index": end["index"], "answers": end["answers"]} for end in ends]
        return {
            "games": ends, "decisions": decisions, "played": dict(stats), "seconds": seconds,
            "records": records,
        }  # fmt: skip

    alone = search(games)
    shared = tool.together([search(games[shard::2]) for shard in range(2)], games)
    assert len({decision["game"] for decision in alone["decisions"]}) > 1
    assert shared["games"] == alone["games"]
    assert shared["decisions"] == alone["decisions"]
    assert shared["records"] == alone["records"]
    assert shared["played"] == alone["played"]
    assert shared["seconds"]["by_shard"] == [2.0, 2.0]
    assert shared["seconds"]["spent"] == {"network_seconds": 2.0}


def row_values(network: object, arrays: dict, rows: object, device: str) -> tuple:
    """`row_scores`, and beside them a value its decision's row alone decides."""
    import hashlib

    rows = np.asarray(rows, dtype=np.int64)
    scalars = arrays["scalars"][rows]
    worth = np.array(
        [
            int.from_bytes(hashlib.blake2b(scalars[place].tobytes(), digest_size=8).digest(), "little")
            % 20_001
            / 10_000
            - 1.0
            for place in range(len(rows))
        ]
    )
    return row_scores(network, arrays, rows, device), worth


@needs_the_environment
def test_screens_beside_a_search_through_the_pool_leave_its_games_as_they_were(
    monkeypatch,
) -> None:
    # With HORIZONS (`searching_screened`), the screens' plays and judgements come beside the
    # search's: its games, decisions, answers, results and judgements are those it makes alone.
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool

    monkeypatch.setattr(tool, "scores_of", row_scores)
    monkeypatch.setattr(tool, "scores_and_values_of", row_values)
    model = held = network(3)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 4, 52_000)
    ]

    def search(horizons: list | None, to_the_end: bool = False) -> tuple:
        args = argparse.Namespace(
            candidates=3, stages=[2, 3], judge=2, kept=2, z=-math.inf, most=4, limit=4096,
            copies=2, horizons=horizons, to_the_end=to_the_end,
        )
        slots = tool.slots_for(len(games), 2, 2)
        with (
            Environment(ROOT) as environment,
            DuelPool(ROOT, threads=2, slots=slots, groups=tool.GROUPS) as pool,
        ):
            return tool.search_games(
                pool, (model, held), held, "cpu", "blackwing", games, args,
                describer(environment), pool.choice_names,
            )

    alone = search(None)
    ends, decisions, stats = search([1, 2])
    assert ends == alone[0]
    own = []
    for decision in decisions:
        kept = {key: value for key, value in decision.items() if key not in BESIDE}
        kept["candidates"] = [
            {key: value for key, value in candidate.items() if key != "plays"}
            for candidate in decision["candidates"]
        ]
        own.append(kept)
    assert own == alone[1]
    assert stats["branches"] >= alone[2]["branches"]
    # Every play keeps its result, its value at each horizon and the decisions it took to get
    # there, the second horizon no sooner than the first; a screen that left its first choice
    # was judged beside it.
    plays = [
        play
        for decision in decisions
        for candidate in decision["candidates"]
        for play in candidate["plays"]
        if play is not None
    ] + [
        play
        for decision in decisions
        for judged in decision["fresh_plays"].values()
        for play in judged
        if play is not None
    ]
    assert any(play[1] is not None for play in plays)
    for _, one, two, at_one, at_two, count in plays:
        assert (one is None) == (at_one is None) and (two is None) == (at_two is None)
        assert one is None or -1.0 <= one <= 1.0
        assert two is None or (at_one is not None and at_one <= at_two <= count)
    left = [
        (decision, screen)
        for decision in decisions
        for screen in decision["screens"]
        if screen["chosen"] != decision["first"]
    ]
    assert left
    for decision, screen in left:
        assert screen["judged"] is not None
        assert {str(decision["first"]), str(screen["chosen"])} <= set(decision["fresh_plays"])
    # The plays made for the screens alone, dropped at the furthest horizon one reads them at,
    # come to what they come to when played to the end: the same values there, and the same
    # stages, answers and judgements for the screens; no result, and fewer decisions made.
    whole_ends, whole, whole_stats = search([1, 2], to_the_end=True)
    assert whole_ends == ends
    assert stats["stopped"] > 0 and "stopped" not in whole_stats
    assert stats["branches"] == whole_stats["branches"]
    assert stats["decisions"] < whole_stats["decisions"]
    stopped = 0
    for decision, other in zip(decisions, whole, strict=True):
        assert decision["screens"] == other["screens"]
        assert decision["fresh_plays"] == other["fresh_plays"]
        for candidate, alike in zip(decision["candidates"], other["candidates"], strict=True):
            for play, full in zip(candidate["plays"], alike["plays"], strict=True):
                if play is None or play[0] != tool.STOPPED:
                    assert play == full
                    continue
                stopped += 1
                _, one, two, at_one, at_two, count = play
                assert full[0] != tool.STOPPED and count <= full[5]
                assert (one, at_one) == (full[1], full[3])
                assert (two, at_two) in ((full[2], full[4]), (None, None))
                assert count in (at_one, at_two)
    assert stopped == stats["stopped"]


@pytest.mark.integration
@needs_the_environment
def test_a_search_by_a_screen_alone_through_the_pool_takes_what_the_screen_beside_one_does(
    monkeypatch,
) -> None:
    # A game's first searched decision is alike in a search with a screen beside it and in one
    # made by that screen alone (`searching_by_screen`): the screen's stages from plays that come
    # to the same values at its horizon, dropped there or played on, take the same answer
    # (`screen_pick`), judged alike in the same fresh worlds played to the end. Every play of its
    # stages is dropped at the horizon or ended before it; its judgement's are played to the end.
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool

    monkeypatch.setattr(tool, "scores_of", row_scores)
    monkeypatch.setattr(tool, "scores_and_values_of", row_values)
    model = held = network(3)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 4, 52_000)
    ]

    def search(**given: object) -> tuple:
        args = argparse.Namespace(
            candidates=3, stages=[2, 3], judge=2, kept=2, z=-math.inf, most=4, limit=4096,
            copies=2, **given,
        )
        slots = tool.slots_for(len(games), 2, 2)
        with (
            Environment(ROOT) as environment,
            DuelPool(ROOT, threads=2, slots=slots, groups=tool.GROUPS) as pool,
        ):
            return tool.search_games(
                pool, (model, held), held, "cpu", "blackwing", games, args,
                describer(environment), pool.choice_names,
            )

    def firsts(decisions: list) -> dict:
        found: dict = {}
        for decision in decisions:
            found.setdefault(decision["game"], decision)
        return found

    _, with_screen, _ = search(horizons=[1])
    ends, alone, stats = search(screen=[1, -math.inf, 0])
    assert len(ends) == len(games)
    beside_first, alone_first = firsts(with_screen), firsts(alone)
    assert beside_first.keys() == alone_first.keys()
    left = 0
    for game, decision in alone_first.items():
        other = beside_first[game]
        assert (decision["before"], decision["first"]) == (other["before"], other["first"])
        assert decision["screens"][0]["played"] == other["screens"][0]["played"]
        judged = decision["judged"]["lead"] if decision["judged"] else 0.0
        assert (decision["chosen"], judged) == tool.screen_pick(other, 0, -math.inf, 0.0)
        left += decision["chosen"] != decision["first"]
        for candidate, alike in zip(decision["candidates"], other["candidates"], strict=True):
            for play, full in zip(candidate["plays"], alike["plays"], strict=False):
                if play is not None and full is not None:
                    assert (play[1], play[2]) == (full[1], full[2])
    assert left
    for decision in alone:
        for candidate in decision["candidates"]:
            for play in candidate["plays"]:
                if play is None:
                    continue
                result, value, reach, count = play
                if result == tool.STOPPED:
                    assert value is not None and count == reach
                else:
                    assert value is None
        for fresh in decision["fresh_plays"].values():
            assert all(play is None or play[0] != tool.STOPPED for play in fresh)
    assert stats["stopped"] > 0

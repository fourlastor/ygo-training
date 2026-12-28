"""`tools/whole_lines.py`: how a line is followed in another world, how the best of several is chosen
and read, on cases whose answers are known; and through the pool, a turn's plays: the game played on
from its turn ends as it did, and a drawn turn given again is the same turn."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tests.test_web_client_duels import needs_the_environment, network

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("whole_lines", ROOT / "tools/whole_lines.py")
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules["whole_lines"] = tool
SPEC.loader.exec_module(tool)

IDLE, BATTLE, CHAIN, CARDS = 1, 2, 3, 7
SUMMON, SET, ENTER, PASS, PICK = ("summon",), ("set",), ("enter",), ("pass",), ("pick",)
LINE = [(IDLE, SUMMON), (CHAIN, PASS), (IDLE, SET), (CARDS, PICK), (IDLE, ENTER)]


def offering(*offered: tuple[str, ...]):
    return lambda wanted: offered.index(wanted) if wanted in offered else None


def test_a_line_is_followed_answer_by_answer() -> None:
    following = tool.Following(LINE)
    given = [
        following.next(IDLE, offering(ENTER, SUMMON)),
        following.next(CHAIN, offering(PASS)),
        following.next(IDLE, offering(SET, ENTER)),
        following.next(CARDS, offering(PICK)),
        following.next(IDLE, offering(ENTER)),
    ]
    assert given == [1, 0, 0, 0, 0]
    assert following.at == len(LINE)
    # Past its end the turn is the network's.
    assert following.next(BATTLE, offering(SUMMON)) is None
    assert following.left


def test_a_question_the_line_did_not_meet_is_the_networks_and_one_not_asked_is_passed_over() -> (
    None
):
    following = tool.Following(LINE)
    # Asked for cards before the chain window: not in the line there, and the line goes on.
    assert following.next(IDLE, offering(SUMMON)) == 0
    assert following.next(CARDS, offering(PICK)) is None
    # No window this time: the pass is passed over at the next command.
    assert following.next(IDLE, offering(SET)) == 0
    # Cards it does not offer: the network's, and the line goes on at the next command.
    assert following.next(CARDS, offering(("other",))) is None
    assert following.next(IDLE, offering(ENTER)) == 0
    assert not following.left


def test_a_command_not_offered_ends_the_line() -> None:
    following = tool.Following(LINE)
    assert following.next(IDLE, offering(SUMMON)) == 0
    assert following.next(IDLE, offering(ENTER)) is None
    assert following.left
    assert following.next(IDLE, offering(SET)) is None


def made(results: list[list[float]]):
    """Plays whose results are known: `results[make][world]`."""
    return [lambda world, of_one=of_one: {"result": of_one[world]} for of_one in results]


def chosen(results: list[list[float]], stages: tuple[int, int], kept: int):
    tried: list[list[float | None]] = []
    asked = []
    choosing = tool.chosen_of(made(results), stages, kept, tried)
    try:
        while True:
            asked.append(len(next(choosing)))
    except StopIteration as done:
        return done.value, asked, tried


def test_the_best_line_is_chosen_over_both_stages() -> None:
    # The second line leads after one world, the third after all three; the last is not kept.
    results = [[0.5, 0.5, 0.5], [0.9, 0.1, 0.1], [0.8, 0.8, 0.8], [0.1, 1.0, 1.0]]
    best, asked, tried = chosen(results, (1, 2), 2)
    assert best == 2
    assert asked == [4, 6]
    assert [len(one) for one in tried] == [3, 3, 3, 1]
    # Where none does better, the turn of first choices stands.
    assert chosen([[0.5, 0.5], [0.5, 0.5], [0.4, 0.4]], (1, 1), 1)[0] == 0


def step(answer: int, own: bool, name: str) -> dict:
    return {"own": own, "answer": answer, "kind": IDLE, "as": (name,)}


def test_drawn_turns_alike_count_once_and_none_is_the_first_choices() -> None:
    first = {"steps": [step(0, True, "a"), step(1, False, "theirs"), step(2, True, "b")]}
    other = {"steps": [step(0, True, "a"), step(3, True, "c")]}
    another = {"steps": [step(5, True, "d")]}
    own = tool.line_of(first["steps"])
    assert own == [(IDLE, ("a",)), (IDLE, ("b",))]
    assert tool.raw_of(first["steps"]) == (0, 1, 2)
    assert tool.distinct([first, other, dict(other), another], 5, own) == [other, another]
    assert tool.distinct([other, another], 1, own) == [other]


def test_the_records_first_reading() -> None:
    assert tool.verdict(6.0, 3.0, 1.0) == "whole lines find more"
    assert tool.verdict(6.0, 3.0, 2.0) == "perhaps"
    assert tool.verdict(3.9, 3.0, 0.1) == "perhaps"
    assert tool.verdict(3.0, 3.0, 0.1) == "no more"
    assert tool.verdict(-1.0, -3.0, 0.1) == "no more"


def test_a_lead_is_read_over_the_worlds_both_have() -> None:
    turn = {"judged": {"first": [0.0, 1.0, None, 0.0], "whole": [1.0, 1.0, 1.0, 0.0]}}
    assert tool.lead_of(turn, "whole") == pytest.approx(100 / 3)
    # It chose the turn of first choices.
    assert tool.lead_of(turn, "single") == 0.0
    turn["judged"]["first"] = [None] * 4
    assert tool.lead_of(turn, "whole") is None


@pytest.mark.integration
@needs_the_environment
@pytest.mark.parametrize("copies", [1, 3])
def test_a_turns_plays_through_the_pool(copies: int) -> None:
    from ygo_training.pool import DuelPool, views_of

    model = network(3)
    views = views_of(model, model)
    games = tool.games_of(["blackwing", "lightsworn"], 6, 5)
    with DuelPool(ROOT, threads=2, slots=8) as pool:
        turns = tool.turns_of(pool, model, "cpu", games, views, 5)[:3]
    assert len(turns) == 3
    args = argparse.Namespace(draws=6, lines=4, stages=[2, 2], kept=2, judge=3)
    told: dict[str, dict] = {}

    def searcher(turn):
        # A drawn turn given again by its answers, and followed by what they are, in the game's own
        # world: the same turn both times.
        drawn = [tool.play_of(stop=1, told=True, draws=draw) for draw in range(3)]
        yield drawn
        again = [
            tool.play_of(script=tool.raw_of(play["steps"]), stop=1, told=True) for play in drawn
        ]
        followed = [
            tool.play_of(line=tool.line_of(play["steps"]), stop=1, told=True) for play in drawn
        ]
        yield [*again, *followed]
        told[turn["name"]] = {"drawn": drawn, "again": again, "followed": followed}
        yield from tool.searched(turn, args)

    stats: Counter = Counter()
    with DuelPool(ROOT, threads=2, slots=8) as pool:
        tool.drive(pool, model, "cpu", turns, searcher, copies, stats)
        assert not pool.failed()
    for turn in turns:
        plays = told[turn["name"]]
        for drawn, again, followed in zip(*plays.values(), strict=True):
            answers = tool.raw_of(drawn["steps"])
            assert answers
            assert tool.raw_of(again["steps"]) == answers
            # One of two copies of a card is as good as the other.
            assert tool.line_of(followed["steps"]) == tool.line_of(drawn["steps"])
            assert followed["followed"] == 1.0
        found = turn["found"]
        assert found["as_it_was"]
        assert all(len(results) == 3 for results in found["judged"].values())
        assert all(len(line["in_worlds"]) in (2, 4) for line in found["lines"])
        assert len(found["first_in_worlds"]) == len(found["first_on_deal"]) == 4
        assert found["single"]["plays"] >= 0
    assert np.isfinite(sum(stats.values()))

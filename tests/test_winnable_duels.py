"""`tools/winnable_duels.py`: the finds, the decisions near a game's end, the games' kinds, how
many chance alone makes of skill and the report on numbers whose answers are known; through the
pool, the games as a measure plays them, every answer given played on in its game's own world
ending as the game did, the same finds every time, and each judged find played in every fresh
world."""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import pytest

from tests.test_web_client_duels import needs_the_environment, network

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location("winnable_duels", ROOT / "tools/winnable_duels.py")
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules["winnable_duels"] = tool
SPEC.loader.exec_module(tool)


def task(game: int, first: int, results: dict[int, float | None]) -> dict:
    return {
        "game": game,
        "first": first,
        "candidates": [first, *results],
        "results": {first: {}, **{answer: {None: value} for answer, value in results.items()}},
    }


def test_the_finds_are_the_answers_that_won_in_the_games_own_world() -> None:
    tasks = [task(0, 0, {1: 1.0, 2: 0.0}), task(0, 3, {4: 0.5, 5: None}), task(1, 1, {0: 1.0})]
    tasks.append({"game": 2, "first": 0, "candidates": [0, 1]})  # a game won: never played on
    finds = tool.finds_of(tasks)
    assert [(each["game"], answer) for each, answer in finds] == [(0, 1), (1, 0)]
    # The first of each game, where they are limited.
    more = [*finds, (tasks[0], 2)]
    assert [(t["game"], a) for t, a in tool.judged_finds(more, 1)] == [(0, 1), (1, 0)]
    assert tool.judged_finds(more, None) == more


def test_only_the_decisions_near_a_games_end_are_played_on_with_the_last_turns(
    monkeypatch,
) -> None:
    planned = []
    monkeypatch.setattr(
        tool,
        "play_branches",
        lambda pool, networks, device, played, plan, stats: planned.extend(plan),
    )
    played = [{"over": {"turns": 10}}, {"over": {"turns": 6}}, {"over": {"turns": 9}}]
    tasks = [
        {"game": 0, "turn": 5, "first": 0, "candidates": [0, 1]},  # 5 turns before the last
        {"game": 0, "turn": 8, "first": 0, "candidates": [0, 2]},  # 2
        {"game": 1, "turn": 3, "first": 1, "candidates": [1, 0]},  # 3
        {"game": 1, "turn": 6, "first": 1, "candidates": [1, 3]},  # the last
        {"game": 2, "turn": 9, "first": 0, "candidates": [0, 1]},  # a game won
    ]
    checked = tool.hindsight(None, None, "cpu", played, tasks, {0, 1}, tool.Counter(), 3)
    # The other answers near the end, then the answer given at each game's first of them.
    assert [(each["game"], each["turn"], answer, world) for each, answer, world in planned] == [
        (0, 8, 2, None),
        (1, 3, 0, None),
        (1, 6, 3, None),
        (0, 8, 0, None),
        (1, 3, 1, None),
    ]
    assert {game: each["turn"] for game, each in checked.items()} == {0: 8, 1: 3}
    assert "results" not in tasks[0] and "results" not in tasks[4]
    planned.clear()
    tool.hindsight(None, None, "cpu", played, tasks, {0, 1}, tool.Counter())
    assert len(planned) == 4 + 2


def fair(lead: float, error: float | None, worlds: int = 32) -> dict:
    return {
        "found": [1.0] * worlds,
        "given": [0.0] * worlds,
        "lead": lead,
        "error": error,
        "worlds": worlds,
    }


def test_a_find_of_skill_leads_by_z_standard_errors() -> None:
    assert tool.of_skill({"fair": fair(0.30, 0.10)}, 1.645)
    assert not tool.of_skill({"fair": fair(0.15, 0.10)}, 1.645)
    assert not tool.of_skill({"fair": fair(-0.30, 0.10)}, 1.645)
    assert not tool.of_skill({"fair": fair(0.30, None)}, 1.645)
    assert not tool.of_skill({"fair": fair(0.30, 0.10, worlds=1)}, 1.645)
    assert not tool.of_skill({"fair": None}, 1.645)


def test_a_game_of_more_finds_is_held_to_more_standard_errors() -> None:
    assert tool.corrected(1.645, 0) == tool.corrected(1.645, 1) == 1.645
    assert tool.corrected(1.645, 2) == pytest.approx(1.960, abs=1e-3)
    assert tool.corrected(1.645, 20) == pytest.approx(2.807, abs=1e-3)

    def lost(*fairs: dict | None) -> dict:
        return {
            "games": [{"index": 0, "result": tool.LOST}],
            "finds": [{"game": 0, "fair": each} for each in fairs],
        }

    # A find leading by 1.8 standard errors makes its game of skill alone, not beside another
    # tested; finds not tested do not count.
    assert tool.kinds_of(lost(fair(0.18, 0.10)), 1.645) == {0: "skill"}
    assert tool.kinds_of(lost(fair(0.18, 0.10), fair(0.01, 0.10)), 1.645) == {0: "hindsight"}
    assert tool.kinds_of(lost(fair(0.25, 0.10), fair(0.01, 0.10)), 1.645) == {0: "skill"}
    untested = lost(fair(0.18, 0.10), None, fair(0.30, None, worlds=1))
    assert tool.kinds_of(untested, 1.645) == {0: "skill"}


def test_chance_alone_makes_games_of_skill_as_often_as_the_level_says() -> None:
    """Fifty lost games whose finds won in each of their 32 worlds where the answer given lost:
    their signs drawn at random, a find leads by 1.645 standard errors where 21 or more of its 32
    worlds come up its way, by the 1.960 of a game of two finds where 22 or more do."""

    def games(finds_a_game: int) -> dict:
        return {
            "games": [{"index": index, "result": tool.LOST} for index in range(50)]
            + [{"index": 50, "result": tool.WON}],
            "finds": [
                {"game": index, "fair": fair(1.0, 0.0)}
                for index in range(51)
                for _ in range(finds_a_game)
            ],
        }

    def tail(least: int) -> float:
        return sum(math.comb(32, count) for count in range(least, 33)) / 2**32

    mean, most = tool.by_chance(games(1), 1.645)
    assert mean == pytest.approx(50 * tail(21), abs=0.4)
    assert most >= round(50 * tail(21))
    mean, _ = tool.by_chance(games(2), 1.645)
    assert mean == pytest.approx(50 * (1 - (1 - tail(22)) ** 2), abs=0.4)
    # The same every time.
    assert tool.by_chance(games(2), 1.645)[0] == mean


def found_of() -> dict:
    """Four lost games: one of skill, one of hindsight only, one with nothing found, one whose
    find was not judged; a game won and one drawn."""

    def finding(game: int, chance: float, judged: dict | None, left: int) -> dict:
        return {
            "game": game,
            "opponent": "x",
            "turn": 12 - left,
            "turns_left": left,
            "kind": "Idle",
            "answers": 4,
            "given": {"answer": 0, "chance": 0.9, "kind": "summon", "said": "a"},
            "found": {"answer": 1, "chance": chance, "kind": "set", "said": "b"},
            "fair": judged,
        }

    games = [
        {
            "index": index,
            "opponent": "x",
            "learner_player": 0,
            "result": value,
            "turns": 12,
            "decisions": 5,
            "check": 0.0 if value == 0.0 else None,
        }
        for index, value in [(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (4, 1.0), (5, 0.5)]
    ]
    return {
        "checkpoint": "c.pt",
        "opponent": "o.pt",
        "case": "case",
        "judge": 32,
        "most_finds": None,
        "seconds": {"hindsight": 3600.0, "fair": 1800.0},
        "played": {
            "hindsight": {"branches": 40, "decisions": 900},
            "fair": {"branches": 128, "decisions": 4000},
        },
        "games": games,
        "tried": [
            {
                "game": 0,
                "kind": "Idle",
                "results": {"1": 1.0, "2": 0.0},
                "chances": {"0": 0.9, "1": 0.004, "2": 0.096},
            },
        ],
        "finds": [
            finding(0, 0.004, fair(0.40, 0.10), 1),
            finding(1, 0.6, fair(0.11, 0.12), 9),
            finding(1, 0.03, fair(0.05, 0.12), 3),
            finding(3, 0.3, None, 5),
        ],
    }


def test_each_lost_game_is_of_skill_of_hindsight_or_with_nothing_found() -> None:
    kinds = tool.kinds_of(found_of(), 1.645)
    assert kinds == {0: "skill", 1: "hindsight", 2: "nothing", 3: "hindsight"}


def test_the_report() -> None:
    told = tool.report(found_of(), 1.645)
    assert "won 1, lost 4, drawn 1, stopped 0" in told
    assert (
        "winnable in hindsight, an answer that wins in the game's own world: 3 (75.0 ± 21.7%)"
        in told
    )
    assert (
        "of skill, a find leading the answer given in 32 fresh worlds by 1.645 standard errors, "
        "more where the game had more finds tested (Bonferroni): 1 (25.0 ± 21.7%)"
    ) in told
    assert "by chance alone, the finds' gaps in their worlds given random signs: " in told
    assert "of hindsight only: 2 (50.0 ± 25.0%)" in told
    assert "nothing found by one answer: 1 (25.0 ± 21.7%)" in told
    assert "The finds: 4 in 3 games (1.3 a game), 3 judged in 32 fresh worlds" in told
    # Each game's finds averaged, 0.40 and (0.11 + 0.05) / 2; each game's last, 0.40 and 0.05.
    assert "their lead over the answer given in fresh worlds: +24.0 ± 16.0 points" in told
    assert "each game's last find judged, the nearest its end: +22.5 ± 17.5 points" in told
    assert "    0-1 turns: +40.0 points, 1 find, 100.0% ahead by 20 points or more" in told
    assert "    2-3 turns: +5.0 points, 1 find, 0.0% ahead" in told
    assert "4-7 turns" not in told
    assert "    8 turns or more: +11.0 points, 1 find, 0.0% ahead" in told
    assert "the answers found won 100.0%, the answers given 0.0%" in told
    assert "by kind of decision, finds (of skill): Idle 4 (1)" in told
    assert (
        "under 0.01 1 (1), under 0.05 1 (0), under 0.2 0 (0), under 0.5 1 (0), 0.5 or more 1 (0)"
        in told
    )
    assert "under 0.01 100.0% of 1, under 0.2 0.0% of 1" in told
    assert "ended as the game did in 4 of 4 lost games" in told
    assert "Played on, hindsight: 40 games from their decisions (10 a lost game)" in told


@pytest.fixture(scope="module")
def through_the_pool():
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool, evaluate_games

    # One untrained network at both seats of a mirror: games the deal decides.
    model = held = network(3)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 8, 52_000)
    ]
    with DuelPool(ROOT, threads=2, slots=4) as pool:
        plain = evaluate_games(
            pool, model, "cpu", learner="blackwing", assignments=games, limit=4096, held=held
        )
    args = argparse.Namespace(candidates=3, limit=4096)

    def run() -> tuple:
        with (
            Environment(ROOT) as environment,
            DuelPool(ROOT, threads=2, slots=64, groups=2) as pool,
        ):
            played, tasks = tool.plain_games(
                pool,
                (model, held),
                "cpu",
                "blackwing",
                games,
                args,
                describer(environment),
                pool.choice_names,
            )
            ends = [
                tool.result(game["over"], int(game["game"]["learner_player"])) for game in played
            ]
            lost = {place for place, end in enumerate(ends) if end == tool.LOST}
            hindsight = tool.Counter()
            tool.hindsight(pool, (model, held), "cpu", played, tasks, lost, hindsight)
            # Every answer given in a lost game, played on in its own world, ends as it did.
            given = tool.Counter()
            mine = [each for each in tasks if each["game"] in lost]
            tool.play_branches(
                pool,
                (model, held),
                "cpu",
                played,
                [(each, each["first"], tool.ACTUAL) for each in mine],
                given,
            )
            finds = tool.finds_of(tasks)
            fair = tool.Counter()
            tool.fairly(pool, (model, held), "cpu", played, finds, 2, fair)
        return plain, ends, lost, tasks, finds, hindsight, given, fair

    return run


@needs_the_environment
def test_through_the_pool(through_the_pool) -> None:
    plain, ends, lost, tasks, finds, hindsight, given, fair = through_the_pool()
    # The games as a measure plays them.
    outcomes = {"win": 1.0, "loss": 0.0, "draw": 0.5}
    assert ends == [outcomes[game["outcome"]] for game in plain]
    assert lost and tasks
    mine = [each for each in tasks if each["game"] in lost]
    # Every play came to its decision, and every answer given ended as its game did.
    assert hindsight["strayed"] == given["strayed"] == fair["strayed"] == 0
    assert all(each["results"][each["first"]][None] == tool.LOST for each in mine)
    # Every other answer has its result in the game's own world, where nothing is dealt.
    assert hindsight["undealt"] == 0
    assert all(None in each["results"][answer] for each in mine for answer in each["candidates"])
    assert finds
    # The same finds every time.
    again = through_the_pool()
    assert [(t["game"], t["cut"], a) for t, a in again[4]] == [
        (t["game"], t["cut"], a) for t, a in finds
    ]
    # Each judged find and its answer given played in both fresh worlds, but one not dealt.
    values = [
        each["results"][answer].get(world)
        for each, found in finds
        for answer in (each["first"], found)
        for world in range(2)
    ]
    assert values.count(None) <= fair["undealt"]
    assert fair["branches"] == 2 * (len({id(each) for each, _ in finds}) + len(finds))

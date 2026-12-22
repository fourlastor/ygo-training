"""`tools/outside_duels.py` and the outside seat of an episode: a duel AI of another project
answers its seat with the engine's own bytes."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import pytest

from tests.test_web_client_duels import needs_the_environment
from ygo_training.environment import DuelError, Environment

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("outside_duels", ROOT / "tools/outside_duels.py")
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

# OCGCore's prompts of the main phase and of a chain window, the answers that end the turn
# and pass, and one that answers no chain window: the hundredth of its effects.
SELECT_IDLECMD = 11
SELECT_CHAIN = 16
END_TURN = bytes.fromhex("07000000")
PASS = bytes.fromhex("ffffffff")
HUNDREDTH = bytes.fromhex("64000000")


def test_a_list_is_read_without_its_side_deck(tmp_path: Path) -> None:
    path = tmp_path / "deck.ydk"
    path.write_text(
        "#created by someone\n#main\n89631139\n89631139\n#extra\n44508094\n!side\n5318639\n"
    )
    assert tool.ydk(path) == {"main": [89631139, 89631139], "extra": [44508094]}


def test_the_report_counts_draws_as_half_and_failures_apart(tmp_path: Path, capsys) -> None:
    games = [
        {"ours": "a", "theirs": "b", "outside": 1, "seed": 1, "winner": 0},
        {"ours": "a", "theirs": "b", "outside": 0, "seed": 2, "winner": 0},
        {"ours": "a", "theirs": "a", "outside": 0, "seed": 3, "winner": None},
        {"ours": "a", "theirs": "a", "outside": 1, "seed": 4, "failed": "the outside AI: no"},
    ]
    path = tmp_path / "out.json"
    path.write_text(json.dumps({"ours": "network", "games": games}))
    tool.report(argparse.Namespace(output=path))
    said = capsys.readouterr().out
    # Won from seat 0, lost from seat 1, a draw from seat 1: 1.5 of 3.
    assert "In all: 50.0%" in said and "of 3" in said
    assert "first: 100.0%" in said and "second: 25.0%" in said
    assert "Games that failed: 1" in said


def outside_episode(environment: Environment):
    seats = [
        {"control": "outside", "alone": True, "observe": False, "handover": False},
        {"control": "pilot", "alone": False, "observe": False, "handover": False},
    ]
    return environment.start(
        {"seed": 7, "decks": ["blackwing", "monarch"], "seats": seats, "limit": 4096}
    )


@pytest.mark.integration
@needs_the_environment
def test_an_outside_seat_is_handed_its_prompt_and_answered_in_the_engines_bytes() -> None:
    with Environment(ROOT) as environment:
        with outside_episode(environment) as episode:
            event = episode.advance()
            request = event["outside"]
            assert event["decision"] is None and request["player"] == 0
            # Each prompt last of what it heard: chain windows passed to the main phase.
            while bytes.fromhex(request["messages"][-1])[0] == SELECT_CHAIN:
                episode.answer(PASS)
                request = episode.advance()["outside"]
            assert bytes.fromhex(request["messages"][-1])[0] == SELECT_IDLECMD
            # Both players' board, the Deck shown by its size alone.
            assert sorted(request["zones"]) == sorted(
                f"{p},{loc}" for p in (0, 1) for loc in (1, 2, 4, 8, 16, 32, 64)
            )
            episode.answer(END_TURN)
            # The duel goes on to the other seat's turn and back to this one.
            assert episode.advance()["outside"]["player"] == 0
        with outside_episode(environment) as episode:
            request = episode.advance()["outside"]
            assert bytes.fromhex(request["messages"][-1])[0] == SELECT_CHAIN
            episode.answer(HUNDREDTH)
            with pytest.raises(DuelError, match="rejected"):
                episode.advance()


def test_against_the_pilots_the_other_side_is_a_pilot_seat() -> None:
    listed = {"name": "a", "id": tool.PLACEHOLDER, "list": "/a.ydk", "main": [], "extra": []}
    pooled = {"name": "monarch", "id": "monarch", "list": None, "main": [], "extra": []}
    seats = tool.seats_of(listed, listed, 1, pilot=False, against="pilot")
    assert seats[0] == {
        "control": "caller",
        "alone": False,
        "observe": False,
        "handover": False,
        "policy": "generic",
    }
    assert seats[1]["control"] == "pilot" and seats[1]["policy"] == "generic"
    # A network is shown what it was trained on, a pilot in its seat what any pilot is.
    keeps = SimpleNamespace(seat_view="kept")
    shown = tool.seats_of(listed, listed, 1, pilot=False, against="pilot", network=keeps)
    assert shown == [{**seats[0], "kept": True}, seats[1]]
    piloted = tool.seats_of(listed, listed, 1, pilot=True, against="pilot")
    assert tool.seats_of(listed, listed, 1, True, "pilot", network=keeps) == piloted
    # A deck of the pool is played by its own pilot; against the outside AI, as before.
    assert "policy" not in tool.seats_of(pooled, pooled, 0, pilot=True, against="pilot")[0]
    outside = tool.seats_of(pooled, listed, 0, pilot=True)
    assert outside[0]["control"] == "outside" and outside[1]["control"] == "pilot"
    with pytest.raises(ValueError):
        tool.seats_of(pooled, pooled, 0, pilot=True, against="nobody")


def matches(tmp_path: Path, gap: float, seed: int = 7) -> list[Path]:
    """The three matches' games drawn from the logistic model: the network 2.0, the AI 1.0
    and the pilots 0 strong, each deck its own strength, the first seat 0.2, and ``gap``
    where the network meets the AI."""
    import random

    drawing = random.Random(seed)
    decks = [f"d{index}" for index in range(10)]
    strength = {deck: drawing.gauss(0.0, 0.5) for deck in decks}
    players = {"network": 2.0, "ai": 1.0, "pilot": 0.0}
    paths = []
    for ours, theirs in tool.MATCHES:
        games = []
        for mine, other in itertools.product(decks, repeat=2):
            for game in range(24):
                outside = game % 2
                first = outside == 1
                x = players[ours] + strength[mine] - players[theirs] - strength[other]
                x += 0.2 if first else -0.2
                if (ours, theirs) == ("network", "ai"):
                    x += gap
                won = drawing.random() < 1.0 / (1.0 + math.exp(-x))
                seat = 1 - outside
                games.append(
                    {
                        "ours": mine,
                        "theirs": other,
                        "outside": outside,
                        "seed": game,
                        "winner": seat if won else outside,
                    }
                )
        path = tmp_path / f"{ours}-{theirs}.json"
        path.write_text(json.dumps({"ours": ours, "games": games}))
        paths.append(path)
    return paths


def test_the_yardstick_finds_no_gap_where_strength_carries(tmp_path: Path) -> None:
    result = tool.yardstick(matches(tmp_path, 0.0), resamples=60)
    assert result["reading"] == "as its strength (not told apart)"
    assert abs(result["strengths"]["network"] - 2.0) < 0.25
    assert abs(result["strengths"]["ai"] - 1.0) < 0.25
    assert abs(result["observed"] - result["foretold"]) < 0.03


def test_the_yardstick_finds_the_gap_where_the_network_falls_short(tmp_path: Path) -> None:
    result = tool.yardstick(matches(tmp_path, -0.6), resamples=60)
    assert result["reading"] == "less than its strength"
    assert abs(result["gap"] + 0.6) < 0.25
    assert result["observed"] < result["foretold"]
    assert "**less than its strength**" in tool.yardstick_shown(result)


@pytest.mark.integration
@needs_the_environment
def test_a_duel_against_the_pilots_needs_no_outside_ai() -> None:
    blackwing = {"name": "blackwing", "id": "blackwing", "list": None, "main": [], "extra": []}
    monarch = {"name": "monarch", "id": "monarch", "list": None, "main": [], "extra": []}
    with Environment(ROOT) as environment:
        game = tool.played(
            environment, None, None, blackwing, monarch, 1, 7, True, "cpu", against="pilot"
        )
    assert "failed" not in game and game["winner"] in (0, 1, None) and game["turns"] > 0
    assert game["asked"] == 0


def test_the_other_side_plays_its_own_decks_where_they_are_named(tmp_path: Path) -> None:
    for name in "abc":
        (tmp_path / f"{name}.ydk").write_text("#main\n89631139\n#extra\n!side\n")
    a, b, c = (tool.listed_deck(tmp_path / f"{name}.ydk") for name in "abc")
    assert a["main"] == [89631139] and a["id"] == tool.PLACEHOLDER
    named = [(ours["name"], theirs["name"]) for ours, theirs in tool.pairings([a], [b, c])]
    assert named == [("a", "b"), ("a", "c")]
    alone = [(ours["name"], theirs["name"]) for ours, theirs in tool.pairings([b, c], [])]
    assert alone == [("b", "b"), ("b", "c"), ("c", "b"), ("c", "c")]


def test_against_itself_both_seats_are_the_outside_ai() -> None:
    listed = {"name": "a", "id": tool.PLACEHOLDER, "list": "/a.ydk", "main": [1], "extra": []}
    seats = tool.seats_of(listed, listed, 1, pilot=False, itself=True)
    assert seats == [tool.OUTSIDE_SEAT, tool.OUTSIDE_SEAT]
    with pytest.raises(ValueError):
        tool.seats_of(listed, listed, 1, pilot=False, against="pilot", itself=True)


class Speaker:
    """An outside AI that answers every prompt with the same bytes, and keeps what it was
    asked."""

    def __init__(self, answer: list[int]) -> None:
        self.answer = answer
        self.asked: list[dict] = []

    def ask(self, request: dict) -> dict:
        self.asked.append(request)
        return {"response": self.answer}


class Scripted:
    """An episode that prompts the seats in a given order, then ends."""

    def __init__(self, players: list[int]) -> None:
        self.events = [
            {"outside": {"player": player, "messages": ["10"], "zones": {}}, "decision": None}
            for player in players
        ]
        self.events.append(
            {"over": {"winner": 1, "reason": 16, "turns": 3, "decisions": 0, "limit": False}}
        )
        self.answered: list[bytes] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def advance(self) -> dict:
        return self.events.pop(0)

    def answer(self, response: bytes) -> None:
        self.answered.append(response)


class Started:
    def __init__(self, episode: Scripted) -> None:
        self.episode = episode
        self.setups: list[dict] = []

    def start(self, setup: dict) -> Scripted:
        self.setups.append(setup)
        return self.episode


def test_against_itself_each_seat_is_answered_by_its_own_instance() -> None:
    ours = {"name": "a", "id": tool.PLACEHOLDER, "list": "/a.ydk", "main": [1, 2], "extra": [3]}
    theirs = {"name": "b", "id": tool.PLACEHOLDER, "list": "/b.ydk", "main": [4], "extra": []}
    episode = Scripted([1, 0, 0, 1])
    environment = Started(episode)
    other, own = Speaker([1]), Speaker([2])
    # Their side in seat 1: our side, seat 0, goes first.
    game = tool.played(
        environment, None, other, ours, theirs, 1, 2012, False, "cpu", ours_bridge=own
    )
    assert other.asked[0]["start"] == {
        "seat": 1, "deck": {"main": [4], "extra": []}, "lp": [8000, 8000], "seed": 2012
    }  # fmt: skip
    assert own.asked[0]["start"] == {
        "seat": 0, "deck": {"main": [1, 2], "extra": [3]}, "lp": [8000, 8000], "seed": 2012
    }  # fmt: skip
    assert len(other.asked) == 3 and len(own.asked) == 3
    assert episode.answered == [bytes([1]), bytes([2]), bytes([2]), bytes([1])]
    assert environment.setups[0]["seats"] == [tool.OUTSIDE_SEAT, tool.OUTSIDE_SEAT]
    assert game["winner"] == 1 and game["asked"] == 4 and game["outside"] == 1
    assert game["reason"] == 16


def test_a_traced_decision_keeps_each_answer_and_its_probability() -> None:
    import torch

    card = {"card": 3, "code": 33244944, "controller": 0, "location": 2}
    decision = {
        "turn": 4,
        "phase": 4,
        "question": {"kind": 1, "hint": 0},
        "chain": [{"code": 72892473, "controller": 0, "source": 1, "targets": []}],
        "choices": [{"kind": 6, "card": card}, {"kind": 10, "card": None}],
    }
    turn, phase, kind, hint, link, answers, probabilities, choice = tool.traced(
        decision, torch.tensor([0.0, math.log(3.0)]), 1
    )
    assert (turn, phase, kind, hint, link, choice) == (4, 4, 1, 0, 72892473, 1)
    assert answers == [[6, 33244944, 2], [10, None, None]]
    assert probabilities == [0.25, 0.75]

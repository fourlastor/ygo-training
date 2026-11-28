"""`tools/outside_duels.py` and the outside seat of an episode: a duel AI of another project
answers its seat with the engine's own bytes."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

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

"""`tools/outside_misplays.py`: a replay of an outside AI's duel played again exactly, and played
on from one of its decisions with either answer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.test_web_client_duels import needs_the_environment, network
from ygo_training.environment import Environment

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "outside_misplays", ROOT / "tools/outside_misplays.py"
)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules["outside_misplays"] = tool
SPEC.loader.exec_module(tool)


def a_replay(environment: Environment) -> dict:
    """A duel two pilots played, kept as `tools/outside_duels.py play --records` keeps one,
    seat 0 standing for the outside AI."""
    seats = [{"control": "pilot", "alone": False, "observe": False, "handover": False}] * 2
    setup = {"seed": 7, "decks": ["blackwing", "monarch"], "seats": seats, "keep_record": True}
    with environment.start(setup) as episode:
        while (over := episode.advance()["over"]) is None:
            pass
    return {"outside": 0, "seed": 7, "winner": over["winner"], "record": over["record"]}


@pytest.mark.integration
@needs_the_environment
@pytest.mark.parametrize("seen", ["shown", "kept", "full"])
def test_a_replay_plays_again_and_on_from_a_decision_with_either_answer(seen: str) -> None:
    model = network(3, seen)
    with Environment(ROOT) as environment:
        replay = a_replay(environment)
        views, over = tool.played(environment, model, replay)
        # Both seats recorded: the duel itself, the outside seat's decisions read whole.
        assert over["record"]["responses"] == replay["record"]["responses"]
        assert views and all(int(view["player"]) == 0 for view in views)
        assert all(("told" in view) == (seen == "full") for view in views)
        departed = [
            view
            for view in views
            if view["step"] == 0
            and not tool.alike(
                view, int(view["chosen"]), tool.first_choice(model, environment, view)
            )
        ]
        assert departed, "the pilot and the network part somewhere"
        view = departed[0]
        cut = int(view["answer"])
        _, theirs = tool.played(environment, model, replay, cut=cut, answer="theirs", shown=view)
        _, ours = tool.played(environment, model, replay, cut=cut, answer="ours", shown=view)
        responses = replay["record"]["responses"]
        assert theirs["record"]["responses"][: cut + 1] == responses[: cut + 1]
        assert ours["record"]["responses"][:cut] == responses[:cut]
        assert ours["record"]["responses"][cut] != responses[cut]
        # A playout of a seed is the same every time.
        once = tool.played(environment, model, replay, cut=cut, answer="ours", sampled=5)[1]
        again = tool.played(environment, model, replay, cut=cut, answer="ours", sampled=5)[1]
        assert once["record"]["responses"] == again["record"]["responses"]
        seen = tool.board(view, {})
        assert set(seen) == {"turn", "life points", "theirs", "ours"}
        assert seen["life points"] == {
            "theirs": view["life_points"][0],
            "ours": view["life_points"][1],
        }

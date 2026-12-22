"""`tools/battle_readings.py`: what a view shows of the other player, the monsters that reach its
Life Points, the decisions measured, an attack's outcome; through the environment, duels played
twice alike, rows only at measured decisions, every attack declared settled."""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import pytest

from tests.test_web_client_duels import needs_the_environment, network

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("battle_readings", ROOT / "tools/battle_readings.py")
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules["battle_readings"] = tool
SPEC.loader.exec_module(tool)


def card(
    controller: int,
    location: int,
    position: int,
    attack: int = 0,
    can_attack: bool = False,
    code: int = 1,
):
    return {
        "controller": controller,
        "location": location,
        "position": position,
        "attack": attack,
        "can_attack": can_attack,
        "code": code,
    }


def view(question: int, cards: list, choices: list, life=(8000, 3000), hand=2, player=0) -> dict:
    return {
        "player": player,
        "turn": 3,
        "phase": 4,
        "life_points": list(life),
        "piles": [[30, 30], [3, hand], [0, 0], [0, 0], [0, 0]],
        "cards": cards,
        "question": {"kind": question},
        "choices": choices,
    }


def test_what_a_view_shows_and_what_is_measured() -> None:
    cards = [
        card(0, tool.MONSTERS, 1, 1800, True, code=11),
        card(0, tool.MONSTERS, 1, 1400, True, code=12),
        card(0, tool.MONSTERS, 4, 2500, False, code=13),
        card(1, tool.SPELLS_TRAPS, 2),
        card(1, tool.SPELLS_TRAPS, 8),
        card(1, tool.SPELLS_TRAPS, 1),
        card(0, tool.SPELLS_TRAPS, 2),
    ]
    attack = {"kind": tool.ATTACK, "card": {"card": 0, "code": 11}}
    battle = view(tool.BATTLE, cards, [attack, {"kind": tool.ENTER_MAIN2, "card": None}])
    seen = tool.board(battle)
    assert seen == {
        "their_monsters": 0,
        "their_set": 2,
        "their_hand": 2,
        "their_lp": 3000,
        "my_lp": 8000,
    }
    assert tool.reach(battle) == 1800
    assert tool.measured(battle) == "battle"
    assert (
        tool.measured(view(tool.BATTLE, cards, [{"kind": tool.ENTER_MAIN2, "card": None}])) is None
    )
    main = view(
        tool.IDLE,
        cards,
        [{"kind": tool.ENTER_BATTLE, "card": None}, {"kind": tool.END_TURN, "card": None}],
    )
    assert tool.reach(main) == 3200
    assert tool.measured(main) == "main"
    assert tool.measured({**main, "life_points": [8000, 3300]}) is None
    guarded = view(tool.IDLE, [*cards, card(1, tool.MONSTERS, 8)], main["choices"])
    assert tool.measured(guarded) is None
    assert [tool.set_band(count) for count in (0, 1, 2, 3, 5)] == [
        "none",
        "one or two",
        "one or two",
        "three or more",
        "three or more",
    ]


def test_an_attacks_outcome() -> None:
    before = {
        "life": [8000, 4000],
        "face_up": [Counter({11: 1}), Counter({21: 1})],
        "battles": [Counter({11: 0}), Counter({21: 0})],
        "count": [1, 2],
    }
    attack = {"snapshot": before, "attacker": 0, "code": 11}

    def after(life=4000, mine=1, battles=0):
        return {
            "life": [8000, life],
            "face_up": [Counter({11: mine}), Counter({21: 1})],
            "battles": [Counter({11: battles}), Counter({21: 0})],
            "count": [mine, 2],
        }

    assert tool.outcome(attack, after(mine=0)) == "lost"
    assert tool.outcome(attack, after()) == "stopped"
    assert tool.outcome(attack, after(battles=1)) == "battled"
    assert tool.outcome(attack, after(life=2200)) == "battled"
    # A damage calculation seen earlier in the turn counts though the last view no longer shows it.
    assert tool.outcome({**attack, "battled": True}, after()) == "battled"
    # Seen from the other seat: the snapshot is by the seats' own numbers.
    shown = card(1, tool.MONSTERS, 1, 1800, code=11)
    shown["battles"] = 1
    hidden = card(0, tool.MONSTERS, 8, code=0)
    hidden["battles"] = 0
    other = tool.snapshot(view(tool.BATTLE, [shown, hidden], [], life=(3000, 8000), player=1))
    assert other["life"] == [8000, 3000]
    assert other["face_up"][0] == Counter({11: 1}) and other["count"] == [1, 1]
    assert other["battles"][0] == Counter({11: 1})


def plain(row: dict) -> dict:
    """A row without its chances, which a batch of another size may give a last bit apart."""
    return {key: value for key, value in row.items() if key not in ("attack", "end")}


def test_two_networks_asked_at_the_same_decisions_are_of_one_view() -> None:
    models = {"network": network(5, "kept"), "beside": network(6)}
    with pytest.raises(ValueError, match="different views"):
        tool.play_all(None, [], models, "cpu", 1)


@needs_the_environment
@pytest.mark.parametrize("seen", ["shown", "full"])
def test_duels_played_twice_alike(monkeypatch, seen) -> None:
    from ygo_training.environment import Environment

    monkeypatch.setenv("YGO_EXTRA_DECKS", str(tool.LISTS))
    environment = Environment(str(ROOT))
    names = list(environment.decks)
    models = {"network": network(5, seen), "beside": network(6, seen)}
    entries = tool.entries_home(names, 6, 61_000, models["network"])
    for entry in entries:
        entry["setup"]["limit"] = 1500
    assert [entry["kinds"] for entry in entries[:3]] == [
        ["list", "list"],
        ["list", "pool"],
        ["list", "game"],
    ]
    first = tool.play_all(environment, entries, models, "cpu", 4)
    again = tool.play_all(environment, [dict(entry) for entry in entries], models, "cpu", 2)
    by_index = {duel.entry["index"]: duel for duel in again}
    for duel in first:
        twin = by_index[duel.entry["index"]]
        assert duel.over["digest"] == twin.over["digest"]
        assert duel.attacks == twin.attacks
        assert [plain(row) for row in duel.rows] == [plain(row) for row in twin.rows]
        for row, other in zip(duel.rows, twin.rows):
            for name in ("network", "beside"):
                assert abs(row["attack"][name] - other["attack"][name]) < 1e-5
        for row in duel.rows:
            assert row["what"] in ("battle", "main") and set(row["attack"]) == {"network", "beside"}
        for attack in duel.attacks:
            assert attack["outcome"] in ("lost", "stopped", "battled", "ended")
        assert not duel.pending
    assert sum(len(duel.rows) for duel in first) > 0

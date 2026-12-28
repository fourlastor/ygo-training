"""Rules written by hand over a network's choices: what a rule is told, and what it decides."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from ygo_training.edopro import FirstChoice
from ygo_training.environment import Environment, library_path
from ygo_training.model import PolicyValueNet
from ygo_training.pool import DuelPool
from ygo_training.rules import Position, Ruled, Words, games_of, played, rules_of, told

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "rules.py"
MIRROR = ["blackwing"]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


class Named(Words):
    """The library's names, without the library."""

    def __init__(self) -> None:
        self.of = {
            "choice": {7: "Attack", 12: "Pass", 13: "Yes", 14: "No", 20: "Cards"},
            "decision": {3: "Chain", 4: "YesNo", 7: "SelectCards"},
            "location": {2: "Hand", 3: "MonsterZone", 4: "SpellTrapZone", 5: "Graveyard"},
            "phase": {3: "Main1", 4: "BattleStart"},
            "position": {1: "FaceUpAttack", 4: "FaceUpDefense", 8: "FaceDownDefense"},
        }
        self.names = {1: "Goldd", 2: "Fortress", 3: "Gearframe", 5318639: "Mystical Space Typhoon"}


def card(code, *, mine=True, location=3, position=1, attack=0, defense=0, **more):
    return {
        "code": code,
        "controller": 0 if mine else 1,
        "location": location,
        "position": position,
        "attack": attack,
        "defense": defense,
        **more,
    }


def view_of(kind, choices, cards=(), chain=()):
    return {
        "answer": 0,
        "turn": 7,
        "turn_player": 0,
        "phase": 4,
        "life_points": [8000, 6500],
        "summon_used": True,
        "piles": [[22, 21], [2, 3], [15, 11], [0, 0], [9, 1]],
        "cards": list(cards),
        "chain": list(chain),
        "question": {"kind": kind},
        "choices": choices,
    }


def attack_going_on(*theirs):
    """The engine's question whether an attack of 2300 goes on."""
    return view_of(
        4,
        [{"kind": 13, "description": 30}, {"kind": 14, "description": 30}],
        [card(1, attack=2300, defense=1400, attacking=True), *theirs],
    )


def test_a_position_is_told_in_the_games_words():
    hidden = card(0, mine=False, location=4, position=8)
    position = Position(
        attack_going_on(card(2, mine=False, attack=2500), hidden), [0.9, 0.1], Named()
    )

    assert (position.kind, position.turn, position.my_turn) == ("YesNo", 7, True)
    assert (position.life, position.their_life) == (8000, 6500)
    assert [found.name for found in position.monsters] == ["Goldd"]
    assert [found.name for found in position.their_monsters] == ["Fortress"]
    # A card its seat cannot see has no name, and is face-down.
    assert [(found.name, found.face_down) for found in position.their_backrow] == [(None, True)]
    assert position.attacker is not None and position.attacker.attack == 2300
    assert (position.count("hand"), position.count("graveyard", mine=False)) == (2, 11)
    assert position.network.kind == "Yes"
    assert position.but(position.network).kind == "No"
    assert position.find("No").chance == pytest.approx(0.1)
    assert position.find("Attack") is None


@pytest.mark.parametrize(
    ("theirs", "stops"),
    [
        ([card(2, mine=False, attack=2500)], True),
        # One it beats, one in Defense Position it beats, one it cannot see, none at all.
        ([card(2, mine=False, attack=2500), card(3, mine=False, attack=1800)], False),
        ([card(2, mine=False, attack=2500, defense=1600, position=4)], False),
        ([card(0, mine=False, position=8)], False),
        ([], False),
    ],
)
def test_the_example_stops_an_attack_every_monster_beats(theirs, stops):
    ruled = Ruled(rules_of(EXAMPLE), Named())

    chosen, rule, _ = ruled(attack_going_on(*theirs), [0.99, 0.01], {})

    assert chosen == (1 if stops else 0)
    assert rule == ("rule_stop_a_lost_attack" if stops else None)


def test_the_example_aims_a_typhoon_at_the_other_players_card():
    mine, theirs = card(1, location=4), card(2, mine=False, location=4)
    choices = [{"kind": 20, "members": [mine]}, {"kind": 20, "members": [theirs]}]
    typhoon = [{"code": 5318639, "controller": 0}]
    ruled = Ruled(rules_of(EXAMPLE), Named())

    assert ruled(view_of(7, choices, chain=typhoon), [0.7, 0.3], {})[0] == 1
    # Nothing of the other player's to aim at, or another card's question: left as it was.
    assert ruled(view_of(7, choices[:1], chain=typhoon), [1.0], {})[0] == 0
    assert ruled(view_of(7, choices), [0.7, 0.3], {})[0] == 0
    assert ruled.changed == Counter({"rule_spare_its_own_spells": 1})


def test_the_first_rule_that_answers_decides(tmp_path):
    path = tmp_path / "mine.py"
    path.write_text(
        "def rule_nothing(position):\n    return None\n\n"
        "def rule_no(position):\n"
        "    position.memory['asked'] = position.memory.get('asked', 0) + 1\n"
        "    return position.find('No')\n\n"
        "def rule_yes(position):\n    return position.find('Yes')\n\n"
        "def helper(position):\n    raise AssertionError\n"
    )
    rules = rules_of(path)
    ruled = Ruled(rules, Named())
    memory: dict = {}

    assert [name for name, _ in rules] == ["rule_nothing", "rule_no", "rule_yes"]
    assert ruled(attack_going_on(), [0.8, 0.2], memory)[:2] == (1, "rule_no")
    # Where the network says the same, the rule decided and changed nothing.
    assert ruled(attack_going_on(), [0.2, 0.8], memory)[:2] == (1, None)
    assert (ruled.decided["rule_no"], ruled.changed["rule_no"]) == (2, 1)
    assert memory == {"asked": 2}


def test_a_file_without_rules_or_an_answer_not_offered_is_refused(tmp_path):
    empty = tmp_path / "empty.py"
    empty.write_text("def stop(position):\n    return None\n")
    wrong = tmp_path / "wrong.py"
    wrong.write_text("def rule_wrong(position):\n    return 1\n")

    with pytest.raises(SystemExit, match="holds no rule"):
        rules_of(empty)
    with pytest.raises(SystemExit, match="rule_wrong returned 1"):
        Ruled(rules_of(wrong), Named())(attack_going_on(), [0.5, 0.5], {})


def test_a_match_is_told_by_its_deals():
    assert games_of(["a"], ["b", "c"], 4, 10) == [
        {"decks": ("a", "b"), "seat": 0, "seed": 10},
        {"decks": ("a", "b"), "seat": 1, "seed": 10},
        {"decks": ("a", "c"), "seat": 0, "seed": 11},
        {"decks": ("a", "c"), "seat": 1, "seed": 11},
    ]
    changed = [Counter(), Counter(rule_a=2), Counter(), Counter()]
    lines = told([1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], changed)

    assert "75.0% won" in lines[1] and "50.0% won" in lines[2]
    assert "+25.0 ± 25.0" in lines[3]
    assert "rule_a: changed 2 choices, in 1 duels; there 100.0% won, 0.0% without" in lines[4]


def test_a_rule_is_also_counted_where_its_change_is_a_duels_first():
    # rule_late changes a choice in three duels, but only in the last is its change the first:
    # in the other two rule_early had already parted the two games.
    changed = [
        Counter({"rule_early": 1, "rule_late": 1}),
        Counter({"rule_early": 2, "rule_late": 1}),
        Counter(),
        Counter({"rule_late": 1}),
    ]
    lines = told([1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0], changed)

    early = next(line for line in lines if "rule_early" in line)
    late = next(line for line in lines if "rule_late" in line)
    assert "in 2 duels; there 100.0% won, 50.0% without" in early
    assert "the first change of 2 duels: there 100.0% won, 50.0% without" in early
    assert "in 3 duels; there 66.7% won, 66.7% without" in late
    assert "the first change of 1 duels: there 0.0% won, 100.0% without" in late


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
def test_rules_play_whole_duels_at_their_own_seat(tmp_path):
    """Rules that never answer play the network's own duels; one that does changes only its seat's."""
    quiet, least = tmp_path / "quiet.py", tmp_path / "least.py"
    quiet.write_text("def rule_quiet(position):\n    return None\n")
    least.write_text(
        "def rule_least(position):\n"
        "    return min(position.choices, key=lambda choice: choice.chance)\n"
    )
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16).eval()
    games = games_of(MIRROR, MIRROR, 4, 2030)
    with Environment(ROOT) as environment:
        words = Words(environment)
    seen = []
    with DuelPool(ROOT, threads=2, slots=4) as pool:
        plain = played(pool, model, "cpu", games, None, 400)
        same = played(pool, model, "cpu", games, Ruled(rules_of(quiet), words), 400)
        ruled = Ruled(rules_of(least), words)
        played(pool, model, "cpu", games, ruled, 400, lambda *noted: seen.append(noted))

    assert same == plain
    assert ruled.changed["rule_least"] == len(seen) > 0
    assert all(position.network.number != taken for _, _, position, taken in seen)
    # A card the seat cannot see has no name, and the other player's hand is such.
    cards = [card for _, _, position, _ in seen for card in position.cards]
    assert all((card.name is None) == (card.code == 0) for card in cards)
    assert all(card.code == 0 for card in cards if card.location == "Hand" and not card.mine)


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
def test_a_seat_in_a_room_takes_what_a_rule_says(tmp_path):
    path = tmp_path / "least.py"
    path.write_text(
        "def rule_least(position):\n"
        "    position.memory['answers'] = position.memory.get('answers', 0) + 1\n"
        "    return min(position.choices, key=lambda choice: choice.chance)\n"
    )
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16).eval()
    with Environment(ROOT) as environment:
        ruled = Ruled(rules_of(path), Words(environment))
        plain, seat = FirstChoice(model, environment), FirstChoice(model, environment, ruled=ruled)
        shown = {"control": "caller"}
        setup = {"seed": 3, "decks": MIRROR * 2, "seats": [shown, shown]}
        with environment.start(setup) as episode:
            views = []
            while len(views) < 3:
                given = episode.advance()["decision"]
                views.append(given)
                episode.choose(plain(given))
        assert all(seat(view) != plain(view) for view in views)
        assert (seat.memory, seat.rule) == ({"answers": 3}, "rule_least")
        # Another duel begins with nothing kept.
        seat(views[0])
        assert seat.memory == {"answers": 1}

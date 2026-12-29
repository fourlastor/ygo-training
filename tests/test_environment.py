"""Duels through the environment's shared library."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from ygo_training.environment import DuelError, Environment, library_path

ROOT = Path(__file__).resolve().parents[1]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release"),
]

DUELS = [
    (7, ["blackwing", "monarch"]),
    (8, ["monarch", "blackwing"]),
    (11, ["heroes", "spellcaster"]),
]


@pytest.fixture(scope="module")
def environment():
    with Environment(ROOT) as opened:
        yield opened


def play(environment: Environment, setup: dict[str, Any], decide=None):
    """Run a duel to its end: observed decisions, the caller's own, the end."""
    samples, decisions = [], []
    with environment.start(setup) as episode:
        while True:
            event = episode.advance()
            samples += event["samples"]
            if event["decision"] is not None:
                decisions.append(event["decision"])
                episode.choose(decide(event["decision"]))
            if event["over"] is not None:
                return samples, decisions, event["over"]


def pilots(seed: int, decks: list[str], **more: Any) -> dict[str, Any]:
    return {
        "seed": seed,
        "decks": decks,
        "seats": [{"control": "pilot"}, {"control": "pilot"}],
        **more,
    }


def outcome(over: dict[str, Any]) -> tuple:
    return over["digest"], over["winner"], over["turns"], over["decisions"]


def test_the_pool_names_each_policy_with_its_deck(environment):
    blackwing = environment.decks["blackwing"]
    assert blackwing["deck"] == "Blackwing Assassin"
    assert len(blackwing["main"]) >= 40
    assert environment.decklist("blackwing") == [*blackwing["main"], *blackwing["extra"]]
    assert environment.vocabulary["decision"]["Idle"] == 1
    assert environment.vocabulary["choice"]["Cancel"] == 23


@pytest.mark.parametrize("seed,decks", DUELS)
def test_a_duel_is_the_same_every_time(environment, seed, decks):
    first = play(environment, pilots(seed, decks))[2]
    second = play(environment, pilots(seed, decks))[2]
    assert first["winner"] in (0, 1, 2)
    assert outcome(first) == outcome(second)
    assert outcome(play(environment, pilots(seed + 1, decks))[2]) != outcome(first)


@pytest.mark.parametrize("seed,decks", DUELS)
@pytest.mark.parametrize("caller", [0, 1])
def test_a_caller_that_follows_its_pilot_plays_the_pilots_duel(environment, seed, decks, caller):
    expected = play(environment, pilots(seed, decks))[2]
    seats = [{"control": "pilot"}, {"control": "pilot"}]
    seats[caller] = {"control": "caller"}
    _, decisions, over = play(
        environment,
        {"seed": seed, "decks": decks, "seats": seats},
        lambda decision: decision["label"],
    )
    assert outcome(over) == outcome(expected)
    place = environment.vocabulary["decision"]["Place"]
    cancel = environment.vocabulary["choice"]["Cancel"]
    shuffle = environment.vocabulary["choice"]["ShuffleHand"]
    assert decisions
    for decision in decisions:
        assert decision["player"] == caller
        assert len(decision["choices"]) > 1
        assert decision["question"]["kind"] != place
        assert all(choice["kind"] not in (cancel, shuffle) for choice in decision["choices"])
        assert decision["label"] == decision["pilot"]
        assert decision["chosen"] is None


@pytest.mark.parametrize("seed,decks", DUELS)
def test_a_record_plays_again_with_the_same_decisions(environment, seed, decks):
    setup = pilots(seed, decks, keep_record=True)
    setup["seats"][1]["observe"] = True
    samples, _, over = play(environment, setup)
    assert samples and all(sample["player"] == 1 for sample in samples)
    again = {
        "seed": seed,
        "decks": decks,
        "seats": [{"control": "record", "alone": True}, {"control": "record", "observe": True}],
        "record": over["record"],
    }
    replayed, _, end = play(environment, again)
    assert outcome(end) == outcome(over)
    assert end["departures"] == 0
    assert replayed == samples


@pytest.mark.parametrize("seed,decks", DUELS)
def test_a_face_down_card_of_the_other_player_has_no_identity(environment, seed, decks):
    setup = pilots(seed, decks)
    for seat in setup["seats"]:
        seat["observe"] = True
    samples, _, _ = play(environment, setup)
    face_down = {
        environment.vocabulary["position"]["FaceDownAttack"],
        environment.vocabulary["position"]["FaceDownDefense"],
    }
    hand = environment.vocabulary["location"]["Hand"]
    hidden = 0
    for sample in samples:
        for card in sample["cards"]:
            if card["controller"] == 1 and card["position"] in face_down:
                hidden += 1
                assert (card["code"], card["attack"], card["defense"], card["level"]) == (
                    0,
                    0,
                    0,
                    0,
                )
            if card["controller"] == 0 and (card["position"] or card["location"] == hand):
                assert card["code"] != 0
    assert hidden > 0


@pytest.mark.parametrize(("seed", "decks"), DUELS)
def test_every_turns_end_tells_the_cards_the_next_turn_begins_with(environment, seed, decks):
    """What a reserve is counted from (`ygo_training/rewards.py`): at a turn's first decision with
    nothing played yet, its player's hand is a card more than the turn before left it, and the
    other's hand and both fields are what they were."""
    seats = [{"control": "caller"}, {"control": "caller"}]
    _, decisions, over = play(
        environment,
        {"seed": seed, "decks": decks, "seats": seats},
        lambda decision: decision["label"],
    )
    ends = over["ends"]
    assert len(ends) == over["turns"] - 1
    assert [whose for whose, _, _ in ends] == [turn % 2 for turn in range(len(ends))]
    idle = environment.vocabulary["decision"]["Idle"]
    with sqlite3.connect(ROOT / "native/ygo-policies/vendor/BabelCdb/cards.cdb") as cards:
        tokens = {code for (code,) in cards.execute("select id from datas where type & 0x4000")}
    compared, seen = 0, set()
    for decision in decisions:
        turn, seat = decision["turn"], decision["player"]
        if turn in seen or turn < 2:
            continue
        seen.add(turn)
        if decision["question"]["kind"] != idle or any(
            card["code"] in tokens for card in decision["cards"]
        ):
            continue
        count = {
            (side, place): sum(
                card["controller"] == side and card["location"] in place
                for card in decision["cards"]
            )
            for side in (0, 1)
            for place in ((2,), (2, 3, 4))
        }
        _, hands, held = ends[turn - 2]
        assert [count[0, (2,)] - 1, count[1, (2,)]] == [hands[seat], hands[1 - seat]]
        assert [count[0, (2, 3, 4)] - 1, count[1, (2, 3, 4)]] == [held[seat], held[1 - seat]]
        compared += 1
    assert compared


def test_a_choice_that_is_not_offered_is_refused(environment):
    setup = {
        "seed": 7,
        "decks": ["blackwing", "monarch"],
        "seats": [{"control": "caller"}, {"control": "pilot"}],
    }
    with environment.start(setup) as episode:
        decision = episode.advance()["decision"]
        with pytest.raises(DuelError, match="offers"):
            episode.choose(len(decision["choices"]))
        with pytest.raises(DuelError, match="not been answered"):
            episode.advance()
        episode.choose(decision["label"])
        assert episode.advance()["over"] is None


# A card of no database, for a folder of further cards: a Field Spell with no effect.
FIELD = 999_000_001
# The rule of a deck beside its list: the field in its seat's Field Zone at its first Standby
# Phase, as a game's rule places one.
FIELD_RULE = f"""local tp = ...
local place = Effect.GlobalEffect()
place:SetType(EFFECT_TYPE_FIELD + EFFECT_TYPE_CONTINUOUS)
place:SetCode(EVENT_PHASE + PHASE_STANDBY)
place:SetCountLimit(1)
place:SetCondition(function() return Duel.IsTurnPlayer(tp) end)
place:SetOperation(function(e)
	Duel.MoveToField(Duel.CreateToken(tp, {FIELD}), tp, tp, LOCATION_FZONE, POS_FACEUP, true)
	e:Reset()
end)
Duel.RegisterEffect(place, tp)
"""


def further_cards(folder: Path) -> Path:
    """A folder of further cards: the field's row and its script."""
    folder.mkdir()
    with sqlite3.connect(folder / "cards.cdb") as cards:
        cards.execute(
            "CREATE TABLE datas (id INTEGER PRIMARY KEY, ot INTEGER, alias INTEGER, "
            "setcode INTEGER, type INTEGER, atk INTEGER, def INTEGER, level INTEGER, "
            "race INTEGER, attribute INTEGER, category INTEGER)"
        )
        cards.execute("CREATE TABLE texts (id INTEGER PRIMARY KEY, name TEXT, desc TEXT)")
        cards.execute("INSERT INTO datas VALUES (?, 3, 0, 0, 524290, 0, 0, 0, 0, 0, 0)", (FIELD,))
        cards.execute("INSERT INTO texts VALUES (?, 'A field', 'No effect.')", (FIELD,))
    (folder / f"c{FIELD}.lua").write_text(
        "local s,id=GetID()\nfunction s.initial_effect(c)\nend\n", encoding="utf8"
    )
    return folder


def test_a_decks_rule_runs_for_its_seat_with_a_card_of_further_cards(tmp_path, monkeypatch):
    """A further card is the engine's beside its own, and a deck's rule runs for whichever seat
    the deck sits in, in its record played again too; the pool's duels are as they were."""
    from ygo_training.environment import EXTRA_CARDS, EXTRA_DECKS

    decks = tmp_path / "decks"
    decks.mkdir()
    source = ROOT / "data/decks/games/game-0001.ydk"
    (decks / "ruled-0001.ydk").write_text(source.read_text())
    (decks / "ruled-0001.lua").write_text(FIELD_RULE, encoding="utf8")
    monkeypatch.setenv(EXTRA_DECKS, str(decks))
    monkeypatch.setenv(EXTRA_CARDS, str(further_cards(tmp_path / "cards")))
    with Environment(ROOT) as opened:
        spells = opened.vocabulary["location"]["SpellTrapZone"]
        for seat in (0, 1):
            setup = pilots(7, ["blackwing", "ruled-0001"][:: 1 if seat else -1], keep_record=True)
            setup["seats"][seat]["observe"] = True
            samples, _, over = play(opened, setup)
            assert over["failure"] is None and over["record"]["rules"][seat] == [FIELD_RULE]
            assert over["record"]["rules"][1 - seat] == []
            # Its own Field Zone, from the first turn the seat plays (the second, going second),
            # once its Standby Phase is past.
            placed = {
                sample["turn"]
                for sample in samples
                if any(
                    card["controller"] == 0 and card["location"] == spells and card["code"] == FIELD
                    for card in sample["cards"]
                )
            }
            assert min(placed) == 2 - (1 - seat) and max(placed) == over["turns"]
            again = {
                "seed": 7,
                "decks": setup["decks"],
                "seats": [
                    {"control": "record", "alone": True},
                    {"control": "record", "alone": True},
                ],
                "record": over["record"],
            }
            again["seats"][seat] = {"control": "record", "observe": True}
            replayed, _, end = play(opened, again)
            assert outcome(end) == outcome(over) and replayed == samples
        with_further = play(opened, pilots(7, ["blackwing", "monarch"]))[2]
    monkeypatch.delenv(EXTRA_DECKS)
    monkeypatch.delenv(EXTRA_CARDS)
    with Environment(ROOT) as opened:
        assert outcome(play(opened, pilots(7, ["blackwing", "monarch"]))[2]) == outcome(
            with_further
        )


def test_an_unknown_deck_is_refused(environment):
    with pytest.raises(DuelError, match="no deck"):
        environment.start(pilots(7, ["blackwing", "no-such-deck"]))


def test_a_folder_of_further_lists_is_seated_as_the_games_decks_are(tmp_path, monkeypatch):
    from ygo_training.environment import EXTRA_DECKS, deck_folders, listed

    source = ROOT / "data/decks/games/game-0001.ydk"
    (tmp_path / "outside-0001.ydk").write_text(source.read_text())
    monkeypatch.setenv(EXTRA_DECKS, str(tmp_path))
    assert "outside-0001" in listed(ROOT)
    assert deck_folders(ROOT).decode().split(":")[-1] == str(tmp_path)
    with Environment(ROOT) as opened:
        assert opened.decklist("outside-0001") == opened.decklist("game-0001")
        over = play(opened, pilots(7, ["outside-0001", "blackwing"]))[2]
        assert over["winner"] in (0, 1, 2)

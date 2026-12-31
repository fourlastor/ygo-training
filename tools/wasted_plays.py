"""Plays of the network that another answer shows to be wasted, with no estimate of winning asked.

A play is wasted where another answer the network was offered leaves, by the end of the turn, the
same table but for more of its own: a card still in its hand or on its field that the play sent
away, Life Points it gave, or a card of the other player's still there that the other answer
removed. The two lines are played in the very same duel, dealt and drawn alike: the game as the
network played it against itself, and the same game with the one answer changed, the network at
both seats by its first choices after it. Their tables are set side by side with nothing hidden
(a setup's `whole`) at the first decision of a later turn, or their results where a line ends the
duel before that.

    python tools/wasted_plays.py play CHECKPOINT --decks DECK... --games N --seed S --out FILE
    python tools/wasted_plays.py play CHECKPOINT --games-file GAMES.jsonl --out FILE
    python tools/wasted_plays.py play CHECKPOINT --other CHECKPOINT --decks DECK... --against DECK...
    python tools/wasted_plays.py read FILE...
    python tools/wasted_plays.py marks FILE... --out MARKS.jsonl

Three ways of holding two tables to each other, the strictest first (`TIERS`): `exact`, every
card in the same place, position, ATK, DEF and counters; `placed`, every card in the same place;
`cards`, the same cards held, wherever in the hand or on the field. In the first two a card held
in one line and not in the other has to be in the Graveyard or banished, in the Deck or the
Extra Deck there, and nothing else may differ.

An answer put off and given later in the same turn leaves the same table and tells nothing.
With `--held`, where the network gives the answer again after the other one, the line is played
once more with that answer kept from it until the turn's end.

The one duel tells what a play came to, not what its seat could know: a monster brought back
into a Set card that destroys it is wasted there, and was a fair risk. With `--worlds N`, each
play marked is asked again in N other worlds, what its seat cannot see dealt again at the
decision (`Episode::deal`), both answers played on in each. The seats remember what they were
shown (a seat's `remembers`), so that no world holds a hand its seat knows to be impossible. A
play wasted in every one of them is wasted whatever the other player holds.

With `--games-file`, the games are recorded ones and one seat's answers are judged as they were
given, a person's among them: a line a game, `{"game", "seat", "record", "at"}`, `at` the
numbers of engine answers given before each decision to judge. The seat's own line is the
record's; every other one is played on by the network. `marks` writes such a file of the games
`play` played itself, with the plays it marked and as many it did not, drawn at random.

With `--other`, another network sits opposite: the first plays `--decks` against the other's
`--against`, going first in every other game, and only its own plays are judged. A line is
played on by each network's first choices at its own seat. What is counted is then one seat's,
about half of what a network counts against itself.

Each line keeps the network's value at its decision (`value`, from -1, lost, to 1, won), so that
the plays of a duel all but decided can be told from the others.

It counts too little, never too much: both lines are played on by the network's first choices,
so a better first step that it does not know how to follow up is not seen. An option or a
declaration is counted apart (`ASIDE`): the plain view shows their answers alike, the first
offered is taken, and a waste there is the view's.

Each line is the duel played again by its record up to the decision, the network's from there
(a recorded seat handed over): the pool shows no table of a duel that plays on from a decision
it saved (`Pool::save`). It is exact, and slower than plays in place (`tools/in_place.py`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
from collections import Counter, deque
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Where a card is still its player's to use, and where it has gone.
HELD = ("Hand", "MonsterZone", "SpellTrapZone", "Overlay")
GONE = ("Graveyard", "Banished")
# How closely two tables are held to each other, the strictest first.
TIERS = ("exact", "placed", "cards")
VERDICTS = ("same", "better", "worse", "apart")
# Decisions whose answers the plain view shows alike: counted apart.
ASIDE = ("Option", "Announce")
# The decisions the look-ahead looks at where people play.
LOOKED = ("Idle", "Battle", "Chain", "YesNo")
# Scores this near the highest are one first choice: two copies of a card are scored alike but
# for rounding, which differs with the decisions a decision is asked beside.
TIE = 1e-4
# A card with a use of its own in the Graveyard or on its way there, by its text: sending it
# there may be what its player wants, and a line that keeps it is not plainly the better one.
GRAVEYARD_USE = re.compile(
    r"this card is in (your|the) Graveyard"
    r"|this card (is|was) sent to the Graveyard"
    r"|this card (is|was) sent from"
    r"|this card (is|was) destroyed"
    r"|this card from (your|the) Graveyard"
    r"|this card in (your|the) Graveyard",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Side:
    """One player's side of a table: Life Points, the cards still theirs to use, each with
    where and how it lies, and the cards that have gone."""

    life: int
    held: Counter[tuple[str, int, int, int, int, int]]
    gone: Counter[tuple[str, int]]


@dataclass(frozen=True)
class Table:
    """A table from one seat: its own side and the other player's."""

    mine: Side
    theirs: Side

    def turned(self) -> Table:
        """The same table from the other seat."""
        return Table(self.theirs, self.mine)


def table_of(whole: dict[str, Any], seat: int, locations: dict[int, str]) -> Table:
    """The table of a decision shown with nothing hidden (an event's ``whole``), from ``seat``.
    Zones are no part of it: a view tells none."""
    own = int(whole["player"]) == seat
    held: tuple[Counter[Any], Counter[Any]] = (Counter(), Counter())
    gone: tuple[Counter[Any], Counter[Any]] = (Counter(), Counter())
    for card in whole["cards"]:
        side = 0 if (int(card["controller"]) == 0) == own else 1
        where = locations.get(int(card["location"]), "?")
        code = int(card["code"])
        if where in HELD:
            lies = (
                where,
                int(card["position"]),
                code,
                int(card["attack"]),
                int(card["defense"]),
                int(card["counters"]),
            )
            held[side][lies] += 1
        elif where in GONE:
            gone[side][(where, code)] += 1
    first, second = (int(points) for points in whole["life_points"])
    life = (first, second) if own else (second, first)
    return Table(Side(life[0], held[0], gone[0]), Side(life[1], held[1], gone[1]))


def _keyed(held: Counter[Any], tier: str) -> Counter[Any]:
    """The cards held as ``tier`` tells them apart."""
    if tier == "exact":
        return held
    keyed: Counter[Any] = Counter()
    for (where, _, code, *_), count in held.items():
        keyed[(where, code) if tier == "placed" else code] += count
    return keyed


def _within(few: Counter[Any], many: Counter[Any]) -> bool:
    return all(many[key] >= count for key, count in few.items())


def _no_worse(first: Table, second: Table, tier: str) -> bool:
    """Whether ``second`` leaves the seat no worse off than ``first`` in anything ``tier``
    counts: no fewer Life Points or cards of its own, no more of the other player's."""
    if second.mine.life < first.mine.life or second.theirs.life > first.theirs.life:
        return False
    if not _within(_keyed(first.mine.held, tier), _keyed(second.mine.held, tier)):
        return False
    if not _within(_keyed(second.theirs.held, tier), _keyed(first.theirs.held, tier)):
        return False
    if tier == "cards":
        return True
    # Nothing else differs: a card gone in one line only is one the other still holds.
    return _moved_only(first.mine, second.mine) and _moved_only(second.theirs, first.theirs)


def _moved_only(spent: Side, kept: Side) -> bool:
    """Whether the two sides differ in what has gone only by cards ``kept`` still holds: none
    gone in ``kept`` alone, and each gone in ``spent`` alone held in ``kept`` beyond ``spent``."""
    if not _within(kept.gone, spent.gone):
        return False
    gone: Counter[int] = Counter()
    for (_, code), count in (spent.gone - kept.gone).items():
        gone[code] += count
    return _within(gone, _keyed(kept.held, "cards") - _keyed(spent.held, "cards"))


def stands(own: Table | float, other: Table | float, tier: str = "exact") -> str:
    """How the line of another answer stands to the network's own, for the seat: ``same``,
    ``better`` (the network's play was wasted), ``worse`` or ``apart`` (each has something the
    other lacks). A line that ended the duel is its result for the seat, 1 won and 0 lost:
    winning is better than any table, losing worse, and a duel drawn or stopped is apart from
    one that goes on."""
    if isinstance(own, float) or isinstance(other, float):
        if isinstance(own, float) and isinstance(other, float):
            return "same" if own == other else "better" if other > own else "worse"
        ended, others = (other, True) if isinstance(other, float) else (own, False)
        if ended not in (0.0, 1.0):
            return "apart"
        return "better" if (ended == 1.0) == others else "worse"
    up, down = _no_worse(own, other, tier), _no_worse(other, own, tier)
    return "same" if up and down else "better" if up else "worse" if down else "apart"


def moved(own: Table, other: Table) -> int:
    """How many cards lie otherwise in the two tables, a player's Life Points counted as one."""
    count = 0
    for first, second in ((own.mine, other.mine), (own.theirs, other.theirs)):
        apart = sum(((first.held - second.held) + (second.held - first.held)).values())
        apart += sum(((first.gone - second.gone) + (second.gone - first.gone)).values())
        # A card that lies otherwise is counted in both tables, one that left for a Deck in one.
        count += (apart + 1) // 2 + (first.life != second.life)
    return count


def beyond(first: Side, second: Side) -> list[int]:
    """The cards ``second`` holds beyond those of ``first``, by their codes."""
    more = _keyed(second.held, "cards") - _keyed(first.held, "cards")
    return sorted(more.elements())


def first_choice(scores: np.ndarray) -> int:
    """The network's first choice of the answers scored: the highest, and of those within
    rounding of it the earliest, so that a game is played alike however its decisions are
    asked together."""
    return int(np.flatnonzero(scores >= scores.max() - TIE)[0])


def result_of(over: dict[str, Any], seat: int) -> float:
    """A duel's result for ``seat``: 1 won, 0 lost, a half drawn or stopped."""
    winner = over.get("winner")
    if winner is None or int(winner) == 2:
        return 0.5
    return float(int(winner) == seat)


def same_answer(choice: dict[str, Any]) -> tuple[int, int, int] | None:
    """What makes two answers the same play of a card: its kind, the card and the effect. None
    for an answer that names no card, which cannot be kept for later."""
    card = choice.get("card")
    if not card or not int(card.get("code") or 0):
        return None
    return (int(choice["kind"]), int(card["code"]), int(choice.get("description") or 0))


class Cards:
    """The names of cards, and which have a use of their own in the Graveyard."""

    def __init__(self, database: Path) -> None:
        self.names: dict[int, str] = {}
        self.graveyard: set[int] = set()
        if database.is_file():
            with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as texts:
                for code, name, text in texts.execute("select id, name, desc from texts"):
                    self.names[int(code)] = str(name)
                    if GRAVEYARD_USE.search(str(text)):
                        self.graveyard.add(int(code))

    def named(self, codes: list[int]) -> list[str]:
        return [self.names.get(code, f"card {code}") for code in codes]


def chances_of(scores: np.ndarray) -> np.ndarray:
    """The network's chances of the answers scored."""
    chances = np.exp(scores - scores.max())
    return chances / chances.sum()


def decision_of(
    view: dict[str, Any], chosen: int, chances: np.ndarray, words: Any, value: float | None = None
) -> dict:
    """A decision as the lines are played from it: where it lies in its duel, the answer given,
    the network's chances of each and its value there."""
    from ygo_training.rules import Choice

    return {
        "player": int(view["player"]),
        "turn": int(view["turn"]),
        "own_turn": int(view["turn_player"]) == 0,
        "phase": words.of["phase"].get(int(view["phase"]), "?"),
        "kind": words.of["decision"].get(int(view["question"]["kind"]), "?"),
        # The engine's answers before the decision, and its step in a selection of several.
        "answer": int(view["answer"]),
        "step": int(view["step"]),
        "chosen": chosen,
        "chances": [float(chance) for chance in chances],
        "said": [
            repr(Choice(number, choice, float(chances[number]), words))
            for number, choice in enumerate(view["choices"])
        ],
        "play": same_answer(view["choices"][chosen]),
        "value": value,
    }


def steps_before(decisions: list[dict[str, Any]], at: int) -> list[dict[str, Any]]:
    """The decisions before ``at`` that the engine was given no answer between: the earlier
    steps of the same selection, which a record does not tell apart."""
    first = at
    while first and decisions[first - 1]["answer"] == decisions[at]["answer"]:
        first -= 1
    return decisions[first:at]


def seats_of(network: Any, recorded: bool = False, alone: bool = False, observe: bool = False):
    """Both seats of a duel the network answers, shown what it was trained on, remembering what
    they were shown where a world is dealt. With ``recorded``, a recorded duel's seats, the
    network's from where the record ends."""
    from ygo_training.pool import SHOWN, view_of

    seat: dict[str, Any] = {**SHOWN[view_of(network)], "remembers": True}
    if alone:
        seat["alone"] = True
    if recorded:
        seat.update(control="record", handover=True, observe=observe)
    else:
        seat["control"] = "caller"
    return [dict(seat), dict(seat)]


def seats_for(networks: list[Any], sides: tuple[int, int], **how: bool) -> list[dict[str, Any]]:
    """The two seats of a duel, each shown what the network that answers at it was trained on:
    ``sides`` names that network for either seat, as `seats_of` is asked for one."""
    return [seats_of(networks[side], **how)[seat] for seat, side in enumerate(sides)]


def faced(
    decks: list[str], against: list[str], games: int
) -> list[tuple[list[str], tuple[int, int]]]:
    """The games of a network with another one opposite: for each, the decks by seat and the
    network at either seat, 0 the one judged. Every pair of a deck and one opposite twice in
    turn, the network judged going first in the one and second in the other."""
    pairs = [(first, second) for first in decks for second in against]
    found: list[tuple[list[str], tuple[int, int]]] = []
    for number in range(games):
        own, other = pairs[(number // 2) % len(pairs)]
        found.append(([other, own], (1, 0)) if number % 2 else ([own, other], (0, 1)))
    return found


class Run:
    """A duel the network is asked in: `move` takes it to the next decision the network
    answers, whose view it returns, or to where the run is done; `answer` gives that decision
    its answer by the network's scores, with its value there. Where two networks play,
    ``sides`` names the one that answers at either seat."""

    setup: dict[str, Any]
    episode: Any = None
    done = False
    sides: tuple[int, int] = (0, 0)

    def move(self) -> dict[str, Any] | None:
        raise NotImplementedError

    def answer(self, scores: np.ndarray, value: float | None = None) -> None:
        raise NotImplementedError


class Game(Run):
    """A game as the network plays it against itself by its first choices, or against another
    network opposite (``sides``): its decisions, its table at the first decision of each turn,
    and its record, by which it is played again."""

    def __init__(
        self,
        number: int,
        setup: dict[str, Any],
        handed: list[dict[str, Any]],
        words: Any,
        locations: dict[int, str],
        sides: tuple[int, int] = (0, 0),
    ) -> None:
        self.number = number
        self.sides = sides
        self.setup = {**setup, "keep_record": True}
        # What the game is played again with: the seats of its record, handed over.
        self.again = {**setup, "seats": handed}
        self.seed = int(setup["seed"])
        self.words = words
        self.locations = locations
        self.decisions: list[dict[str, Any]] = []
        # From the seat that goes first; None where a table could not be had.
        self.firsts: dict[int, Table | None] = {}
        self.over: dict[str, Any] | None = None
        self.record: dict[str, Any] = {}
        self._view: dict[str, Any] = {}

    def move(self) -> dict[str, Any] | None:
        event = self.episode.advance()
        if event.get("over") is not None:
            self.over, self.done = event["over"], True
            self.record = event["over"].get("record") or {}
            return None
        self._view = event["decision"]
        turn = int(self._view["turn"])
        if turn not in self.firsts:
            self.firsts[turn] = table_of(event["whole"], 0, self.locations)
        return self._view

    def answer(self, scores: np.ndarray, value: float | None = None) -> None:
        view = self._view
        row = scores[: len(view["choices"])].astype(np.float64)
        chosen = first_choice(row)
        self.decisions.append(decision_of(view, chosen, chances_of(row), self.words, value))
        self.episode.choose(chosen)

    def cut(self, answers: int) -> dict[str, Any]:
        """The setup of the game played again by the first ``answers`` answers of its record,
        the network's from there."""
        record = {**self.record, "responses": self.record["responses"][:answers]}
        return {**self.again, "record": record, "whole": True}

    def outcome(self, seat: int, turn: int) -> Table | float | None:
        """What the game left its ``seat`` after ``turn``: the table at the first decision of
        a later turn, or the duel's result where no decision came after it; None where neither
        is known."""
        later = [other for other in self.firsts if other > turn]
        if not later:
            return self.ended(seat)
        table = self.firsts[min(later)]
        return table if table is None or seat == 0 else table.turned()

    def ended(self, seat: int) -> float | None:
        return result_of(self.over or {}, seat)

    def told(self) -> dict[str, Any]:
        """The game as `marks` needs it: its record, and where each decision lies in it; with
        the value its network gave at each, and the network at either seat."""
        return {
            "game": self.number,
            "seed": self.seed,
            "decks": self.setup["decks"],
            "sides": list(self.sides),
            "record": self.record,
            "decisions": [
                [d["answer"], d["player"], d["kind"], d["step"], d["chosen"], len(d["said"])]
                for d in self.decisions
            ],
            "values": [
                None if d["value"] is None else round(d["value"], 4) for d in self.decisions
            ],
        }


class Told(Game):
    """A recorded game, one seat's answers judged as they were given: the decisions asked of
    it (a line's ``at``), each with the answer its record gives and the network's chances
    there, and the tables its record left at the turns after them."""

    def __init__(
        self,
        number: int,
        line: dict[str, Any],
        setup: dict[str, Any],
        seats: tuple[list[dict[str, Any]], list[dict[str, Any]]],
        environment: Any,
        words: Any,
        locations: dict[int, str],
    ) -> None:
        setup = {
            **setup,
            "seed": int(line.get("setup_seed", 0)),
            "decks": line.get("decks") or ["", ""],
        }
        observed, handed = seats
        super().__init__(number, setup, handed, words, locations)
        self.name = line.get("game", number)
        self.seat = int(line["seat"])
        self.asked = sorted({int(at) for at in line["at"]})
        self.record = line["record"]
        self.seed = self.seed * 1_000_003 + number
        # Its record played whole, both seats' decisions told: to the duel's end, or to the
        # first question it has no answer to.
        self.setup = {**setup, "seats": observed, "record": self.record}
        self.environment = environment
        self.unfound = 0
        self._waiting: list[dict[str, Any]] | None = None

    def move(self) -> dict[str, Any] | None:
        if self._waiting is None:
            self._waiting = self._replay()
        if not self._waiting:
            self.done = True
            return None
        return self._waiting[0]

    def answer(self, scores: np.ndarray, value: float | None = None) -> None:
        assert self._waiting
        view = self._waiting.pop(0)
        row = scores[: len(view["choices"])].astype(np.float64)
        given = decision_of(view, int(view["chosen"]), chances_of(row), self.words, value)
        self.decisions.append(given)

    def _replay(self) -> list[dict[str, Any]]:
        """Play the record whole; the views of the decisions to judge, and the tables at the
        first decision of the turns after them."""
        samples: list[dict[str, Any]] = []
        while True:
            event = self.episode.advance()
            samples += event.get("samples") or []
            if event.get("over") is not None:
                self.over = event["over"]
                break
            if event.get("decision") is not None:
                # The record ran out before the duel's end.
                break
        wanted = set(self.asked)
        found = [
            view
            for view in samples
            if int(view["player"]) == self.seat
            and int(view["step"]) == 0
            and int(view["answer"]) in wanted
        ]
        self.unfound = len(wanted - {int(view["answer"]) for view in found})
        starts: dict[int, int] = {}
        for view in samples:
            starts.setdefault(int(view["turn"]), int(view["answer"]))
        for view in found:
            later = [turn for turn in starts if turn > int(view["turn"])]
            if later and min(later) not in self.firsts:
                self.firsts[min(later)] = self._sight(starts[min(later)])
        return found

    def _sight(self, answers: int) -> Table | None:
        """The table where the record has given ``answers`` answers, from the seat that goes
        first: the decision that comes there, shown with nothing hidden."""
        with self.environment.start(self.cut(answers)) as episode:
            while True:
                event = episode.advance()
                if event.get("over") is not None:
                    return None
                view = event.get("decision")
                if view is not None:
                    if int(view["answer"]) != answers:
                        return None
                    return table_of(event["whole"], 0, self.locations)

    def ended(self, seat: int) -> float | None:
        # A recorded duel that stops with no winner was left: what it came to is not known.
        if self.over is None or self.over.get("winner") is None:
            return None
        return result_of(self.over, seat)


class Play(Run):
    """A game played again with one answer changed: its record's answers up to the decision
    ``at``, ``given`` there, then the first choices of the network at either seat to the first
    decision of a later turn. With ``kept``, the game's answer there is kept from the seat for
    the rest of the turn wherever it has another. With ``world``, what the seat cannot see at
    the decision is dealt again from that seed before it is answered."""

    def __init__(
        self, game: Game, at: int, given: int, kept: bool = False, world: int | None = None
    ) -> None:
        self.game = game
        self.sides = game.sides
        self.at = at
        self.given = given
        self.kept = kept
        # The seed of another world, dealt at the decision before it is answered.
        self.world = world
        self.undealt = False
        # The asking again in other worlds this play is one of.
        self.dealt: Dealt | None = None
        # A line given the game's own answer, which has to leave the game's table.
        self.control = False
        self.decision = game.decisions[at]
        self.seat = int(self.decision["player"])
        # The decisions the network is not asked: the earlier steps of the selection, answered
        # as the game answered them, and the decision itself.
        self.first = [*steps_before(game.decisions, at), self.decision]
        self.setup = game.cut(int(self.decision["answer"]))
        self.step = 0
        self.outcome: Table | float | None = None
        self.strayed = False
        self.again = False
        self._view: dict[str, Any] = {}

    def move(self) -> dict[str, Any] | None:
        while True:
            event = self.episode.advance()
            if event.get("over") is not None:
                self.outcome, self.done = result_of(event["over"], self.seat), True
                return None
            view = event.get("decision")
            if view is None:
                continue
            if self.step < len(self.first):
                asked = self.first[self.step]
                if (
                    len(view["choices"]) != len(asked["said"])
                    or int(view["player"]) != self.seat
                    or int(view["answer"]) != asked["answer"]
                    or int(view["step"]) != asked["step"]
                ):
                    # Not the decision the game had there: the line is not read.
                    self.strayed = self.done = True
                    return None
                self.step += 1
                if asked is not self.decision:
                    self.episode.choose(asked["chosen"])
                    continue
                if self.world is not None and not self.episode.deal(self.world):
                    # No such world can be dealt: the duel ended there, unanswered.
                    self.undealt = self.done = True
                    return None
                self.episode.choose(self.given)
                continue
            if int(view["turn"]) > int(self.decision["turn"]):
                self.outcome = table_of(event["whole"], self.seat, self.game.locations)
                self.done = True
                return None
            self._view = view
            return view

    def answer(self, scores: np.ndarray, value: float | None = None) -> None:
        view = self._view
        row = scores[: len(view["choices"])].astype(np.float64)
        play = self.decision["play"]
        if play is not None and int(view["player"]) == self.seat:
            same = [
                number
                for number, choice in enumerate(view["choices"])
                if same_answer(choice) == play
            ]
            if self.kept and same and len(same) < len(row):
                row[same] = -np.inf
            elif first_choice(row) in same:
                self.again = True
        self.episode.choose(first_choice(row))


def row_of(play: Play, cards: Cards) -> dict[str, Any]:
    """What a line told, as one row of the output."""
    game, decision = play.game, play.decision
    own = game.outcome(play.seat, int(decision["turn"]))
    other = play.outcome
    assert own is not None and other is not None
    row: dict[str, Any] = {
        "game": game.number,
        "decks": game.setup["decks"],
        "seed": game.seed,
        "seat": play.seat,
        "at": play.at,
        "answer": decision["answer"],
        "step": decision["step"],
        "turn": decision["turn"],
        "own_turn": decision["own_turn"],
        "phase": decision["phase"],
        "kind": decision["kind"],
        "offers": len(decision["said"]),
        "chosen": decision["chosen"],
        "said": decision["said"][decision["chosen"]],
        "said_chance": decision["chances"][decision["chosen"]],
        "value": decision.get("value"),
        "given": play.given,
        "other": decision["said"][play.given],
        "other_chance": decision["chances"][play.given],
        "kept": play.kept,
        "again": play.again,
        "result": game.ended(play.seat),
        "ends": [
            own if isinstance(own, float) else None,
            other if isinstance(other, float) else None,
        ],
        **{tier: stands(own, other, tier) for tier in TIERS},
    }
    if isinstance(own, Table) and isinstance(other, Table):
        spent = (own.mine.gone - other.mine.gone).elements()
        row.update(
            moved=moved(own, other),
            life=[other.mine.life - own.mine.life, other.theirs.life - own.theirs.life],
            spared=cards.named(beyond(own.mine, other.mine)),
            lost=cards.named(beyond(other.mine, own.mine)),
            theirs_more=cards.named(beyond(own.theirs, other.theirs)),
            theirs_fewer=cards.named(beyond(other.theirs, own.theirs)),
            graveyard=any(code in cards.graveyard for _, code in spent),
        )
    return row


def drive(
    environment: Any, network: Any, device: str, waiting: deque[Run], width: int
) -> Iterator[Run]:
    """Take the runs of ``waiting`` to their ends, ``width`` of them at a time, the network
    asked once for all that wait on it; each is given back as it is done, and what is added
    to ``waiting`` meanwhile is played as well. Given several networks, each is asked for the
    decisions of the seats a run names it for (`Run.sides`)."""
    import torch

    from ygo_training.pool import _called

    networks = list(network) if isinstance(network, (list, tuple)) else [network]
    active: list[Run] = []
    while waiting or active:
        while waiting and len(active) < width:
            run = waiting.popleft()
            run.episode = environment.start(run.setup)
            active.append(run)
        asked = [(run, view) for run in active if (view := run.move()) is not None]
        for run in active:
            if run.done:
                run.episode.close()
                yield run
        active = [run for run in active if not run.done]
        if not asked:
            continue
        for which, called in enumerate(networks):
            theirs = [(run, view) for run, view in asked if run.sides[int(view["player"])] == which]
            if not theirs:
                continue
            arrays = environment.batch([view for _, view in theirs])
            with torch.no_grad():
                logits, values = _called(called, arrays, device, None)
            scores = logits.float().cpu().numpy()
            worth = values.float().cpu().numpy().reshape(len(theirs), -1)[:, 0]
            for (run, _), row, value in zip(theirs, scores, worth, strict=True):
                run.answer(row, float(value))


def setups_of(
    decks: list[str], against: list[str], games: int, seed: int, seats: list[dict], limit: int
) -> list[dict[str, Any]]:
    """The games: every pair of a deck and one opposite in turn, a seed each."""
    pairs = [(first, second) for first in decks for second in against]
    return [
        {
            "seed": seed + number,
            "decks": list(pairs[number % len(pairs)]),
            "seats": [dict(seat) for seat in seats],
            "limit": limit,
            "whole": True,
        }
        for number in range(games)
    ]


def lines_of(game: Game, answers: int, every: int) -> list[Play]:
    """The lines to play of a game: at every ``every``-th of its decisions, each of the other
    answers that were offered, the likeliest ``answers`` of them by the network's chances. A
    decision the game left no table after is left out, and so is one of another network
    opposite."""
    lines = []
    for at, decision in enumerate(game.decisions):
        if at % every or game.outcome(decision["player"], decision["turn"]) is None:
            continue
        if game.sides[decision["player"]]:
            # The other network's decision: its plays are not judged.
            continue
        chosen = decision["chosen"]
        others = [number for number in np.argsort(decision["chances"])[::-1] if number != chosen]
        lines += [Play(game, at, int(number)) for number in others[:answers]]
    return lines


def world_seed(seed: int, at: int, number: int) -> int:
    """The seed of the ``number``-th other world of a game's decision."""
    return (seed * 1_000_003 + at * 8_191 + number + 1) & 0x7FFF_FFFF_FFFF_FFFF


class Dealt:
    """A marked play asked again in other worlds: in each, the answer that was given and the
    other one played on, the two lines held together until all are played."""

    def __init__(self, line: Play, worlds: int) -> None:
        self.line = line
        self.pairs: list[tuple[Play, Play]] = []
        for number in range(worlds):
            seed = world_seed(line.game.seed, line.at, number)
            own = Play(line.game, line.at, line.decision["chosen"], world=seed)
            other = Play(line.game, line.at, line.given, line.kept, world=seed)
            own.dealt = other.dealt = self
            self.pairs.append((own, other))
        self.left = 2 * worlds

    def plays(self) -> list[Play]:
        return [play for pair in self.pairs for play in pair]

    def verdicts(self) -> list[str]:
        """How the other answer stands in each world, ``undealt`` where it could not be dealt."""
        return [
            "undealt"
            if own.outcome is None or other.outcome is None
            else stands(own.outcome, other.outcome)
            for own, other in self.pairs
        ]


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import CARDS_DATABASE, Environment
    from ygo_training.rules import Words

    if not args.decks and not args.games_file:
        raise SystemExit("--decks or --games-file")
    if args.other and args.games_file:
        raise SystemExit("--other is for the games the network plays, not for recorded ones")
    torch.set_num_threads(args.torch_threads)
    model, _ = load_inference_model(args.checkpoint, device=args.device)
    networks = [model]
    if args.other:
        networks.append(load_inference_model(args.other, device=args.device)[0])
    counts: Counter[str] = Counter()
    drawn = random.Random(args.seed * 7_919 + args.part)
    with Environment(args.root) as environment, args.out.open("w") as out:
        words = Words(environment)
        locations = dict(words.of["location"])
        cards = Cards(environment.root / CARDS_DATABASE)
        handed = seats_of(model, recorded=True, alone=args.alone)
        waiting: deque[Run]
        if args.games_file:
            with args.games_file.open() as lines:
                told_games = [json.loads(line) for line in lines if line.strip()]
            setup = {"limit": args.limit}
            seats = (seats_of(model, recorded=True, alone=args.alone, observe=True), handed)
            waiting = deque(
                Told(number, line, setup, seats, environment, words, locations)
                for number, line in enumerate(told_games)
                if number % args.of == args.part
            )
        else:
            for deck in [*args.decks, *args.against]:
                if deck not in environment.decks:
                    raise SystemExit(f"Unknown deck: {deck}")
            if args.other:
                counts["opposite"] = 1
                waiting = deque(
                    Game(
                        number,
                        {
                            "seed": args.seed + number,
                            "decks": decks,
                            "seats": seats_for(networks, sides, alone=args.alone),
                            "limit": args.limit,
                            "whole": True,
                        },
                        seats_for(networks, sides, recorded=True, alone=args.alone),
                        words,
                        locations,
                        sides,
                    )
                    for number, (decks, sides) in enumerate(
                        faced(args.decks, args.against or args.decks, args.games)
                    )
                    if number % args.of == args.part
                )
            else:
                setups = setups_of(
                    args.decks,
                    args.against or args.decks,
                    args.games,
                    args.seed,
                    seats_of(model, alone=args.alone),
                    args.limit,
                )
                waiting = deque(
                    Game(number, setup, handed, words, locations)
                    for number, setup in enumerate(setups)
                    if number % args.of == args.part
                )
        for run in drive(environment, networks, args.device, waiting, args.width):
            if isinstance(run, Game):
                counts["games"] += 1
                counts["decisions"] += len(run.decisions)
                lines = lines_of(run, args.answers, args.every)
                counts["examined"] += len({line.at for line in lines})
                waiting.extend(lines)
                if isinstance(run, Told):
                    counts["unfound"] += run.unfound
                    continue
                out.write(json.dumps({"played": run.told()}) + "\n")
                # The game's own answer given again has to leave the game's table.
                for at in drawn.sample(
                    range(len(run.decisions)), min(args.controls, len(run.decisions))
                ):
                    control = Play(run, at, run.decisions[at]["chosen"])
                    control.control = True
                    waiting.append(control)
                continue
            assert isinstance(run, Play)
            if run.control:
                own = run.game.outcome(run.seat, int(run.decision["turn"]))
                counts["controls"] += 1
                counts["controls_same"] += (
                    not run.strayed
                    and run.outcome is not None
                    and stands(own, run.outcome) == "same"
                )
                continue
            if run.dealt is not None:
                asked = run.dealt
                asked.left -= 1
                if not asked.left:
                    line = asked.line
                    about = {"game": line.game.number, "at": line.at, "given": line.given}
                    told_ = {**about, "kept": line.kept, "worlds": asked.verdicts()}
                    out.write(json.dumps({"dealt": told_}) + "\n")
                    counts["dealt"] += 1
                continue
            if run.strayed:
                counts["strayed"] += 1
                continue
            counts["lines"] += 1
            row = row_of(run, cards)
            if isinstance(run.game, Told):
                row["game_name"] = run.game.name
            out.write(json.dumps(row) + "\n")
            if args.held and run.again and not run.kept:
                waiting.append(Play(run.game, run.at, run.given, kept=True))
            if args.worlds and row["exact"] == "better":
                waiting.extend(Dealt(run, args.worlds).plays())
        out.write(json.dumps({"counts": dict(counts)}) + "\n")
    print(f"{args.out}: {dict(counts)}", flush=True)


def whatever(worlds: list[str] | None) -> str | None:
    """How a marked play fares in the other worlds dealt: ``every`` where the other answer is
    better in each of them, ``most`` in three of four or more, ``few`` in fewer; None where none
    was dealt."""
    dealt = [verdict for verdict in worlds or [] if verdict != "undealt"]
    if not dealt:
        return None
    better = sum(verdict == "better" for verdict in dealt)
    return "every" if better == len(dealt) else "most" if 4 * better >= 3 * len(dealt) else "few"


def gain(row: dict[str, Any]) -> str:
    """What the other answer of a line that is better by the table keeps or takes."""
    parts = []
    if row["spared"]:
        parts.append("keeps " + ", ".join(row["spared"]))
    if row["theirs_fewer"]:
        parts.append("takes " + ", ".join(row["theirs_fewer"]))
    if row["life"][0]:
        parts.append(f"{row['life'][0]:+} Life Points")
    if row["life"][1]:
        parts.append(f"theirs {row['life'][1]:+}")
    return "; ".join(parts) or "the same cards, lying better"


def sort_of(row: dict[str, Any]) -> str:
    """What a line that is better leaves more of, in a word or two."""
    if row["ends"][1] == 1.0:
        return "a win that turn not taken"
    if row["ends"] != [None, None]:
        return "a loss that turn not avoided"
    if row["spared"]:
        return "a card of its own kept"
    if row["life"][0] > 0:
        return "its Life Points kept"
    if row["theirs_fewer"]:
        return "a card of theirs taken"
    if row["life"][1] < 0:
        return "more damage dealt"
    return "the same cards, lying better"


def told(
    rows: list[dict[str, Any]],
    counts: Counter[str],
    show: int = 12,
    dealt: dict[Any, list[str]] | None = None,
) -> list[str]:
    """What the lines tell, as the lines of a report. Plays are counted by turns: a turn once,
    however many of its decisions are marked."""
    games = max(counts["games"], 1)
    aside = [row for row in rows if row["kind"] in ASIDE]
    rows = [row for row in rows if row["kind"] not in ASIDE]
    lines = [row for row in rows if not row["kept"]]
    kept = [row for row in rows if row["kept"]]
    report = [
        f"{counts['games']} games, {counts['decisions']} decisions with a choice, "
        f"{counts['examined']} looked at; {len(lines)} lines of another answer"
        + (f", {len(kept)} more with the play kept from the seat" if kept else "")
        + (f"; {counts['strayed']} strayed, not read" if counts["strayed"] else ""),
        "how the other answer's table stands to the network's own, of those lines:",
        "  " + "".join(f"{name:>9}" for name in ("", *VERDICTS)),
    ]
    for tier in TIERS:
        tally = Counter(row[tier] for row in lines)
        shares = "".join(f"{tally[name] / max(len(lines), 1):9.1%}" for name in VERDICTS)
        report.append(f"  {tier:>9}{shares}")

    def turns(chosen: list[dict[str, Any]]) -> float:
        return len({(row["game"], row["seat"], row["turn"]) for row in chosen}) / games

    def decisions(chosen: list[dict[str, Any]]) -> float:
        looked = max(counts["examined"], 1)
        return 1000 * len({(row["game"], row["at"]) for row in chosen}) / looked

    whose = "one seat, another network opposite" if counts["opposite"] else "both seats"
    report.append(f"turns with a decision where another answer leaves more, a game ({whose}):")
    for tier in TIERS:
        better = [row for row in rows if row[tier] == "better"]
        sorts = Counter()
        for name in ("a win that turn not taken", "a loss that turn not avoided"):
            sorts[name] = turns([row for row in better if sort_of(row) == name])
        table = [row for row in better if row["ends"] == [None, None]]
        plain = [row for row in table if not row.get("graveyard")]
        report.append(
            f"  {tier:>9}  {turns(better):5.2f}  ("
            + ", ".join(f"{name} {share:.2f}" for name, share in sorts.items())
            + f", by the table {turns(table):.2f}, of those with no card of a use in the"
            f" Graveyard spent {turns(plain):.2f})"
        )
    marked = [row for row in rows if row["exact"] == "better"]
    by_sort: dict[str, list[dict[str, Any]]] = {}
    for row in marked:
        by_sort.setdefault(sort_of(row), []).append(row)
    fares = {id(row): whatever((dealt or {}).get(key_of(row))) for row in marked}
    asked = [row for row in marked if fares[id(row)] is not None]
    report.append("exact, by what the other answer leaves more of, turns a game:")
    for name in sorted(by_sort, key=lambda name: -turns(by_sort[name])):
        line = f"  {turns(by_sort[name]):5.2f}  {name}"
        if asked:
            every = [row for row in by_sort[name] if fares[id(row)] == "every"]
            most = [row for row in by_sort[name] if fares[id(row)] in ("every", "most")]
            line += (
                f"; in every other world dealt {turns(every):.2f},"
                f" in three of four or more {turns(most):.2f}"
            )
        report.append(line)
    table = [row for row in marked if row["ends"] == [None, None]]
    by_decision = (
        f"decisions in a thousand looked at with a play marked, exact: {decisions(marked):.1f},"
        f" by the table {decisions(table):.1f}"
    )
    if asked:
        every = [row for row in asked if fares[id(row)] == "every"]
        most = [row for row in asked if fares[id(row)] in ("every", "most")]
        certain = [row for row in table if fares[id(row)] == "every"]
        report.append(
            f"  of {len(asked)} marked plays asked again in other worlds, the other answer is"
            f" better in every one for {len(every) / len(asked):.0%}, in three of four or more"
            f" for {len(most) / len(asked):.0%}; turns a game: {turns(every):.2f} and"
            f" {turns(most):.2f}"
        )
        report.append(
            f"by the table and in every other world dealt: {turns(certain):.2f} turns a game,"
            f" in {len({row['game'] for row in certain})} games"
        )
        by_decision += (
            f"; in every other world dealt {decisions(every):.1f},"
            f" by the table {decisions(certain):.1f}"
        )
    report.append(by_decision)
    wins = [row for row in marked if row["ends"][1] == 1.0]
    if any(row.get("result") is not None for row in wins):
        left = {(row["game"], row["seat"], row["turn"]): row.get("result") for row in wins}
        report.append(
            f"of {len(left)} turns with a win not taken, the game was lost after it in"
            f" {sum(result == 0.0 for result in left.values())}"
        )
    apart = [row["moved"] for row in lines if "moved" in row and row["exact"] != "same"]
    if apart:
        spread = Counter(min(count, 6) for count in apart)
        report.append(
            "cards that lie otherwise where the tables are not the same: "
            + ", ".join(
                f"{'6 or more' if count == 6 else count}: {spread[count] / len(apart):.0%}"
                for count in sorted(spread)
            )
        )
    if aside:
        report.append(
            f"left out of all the above, {len(aside)} lines at options and declarations, whose"
            f" answers the plain view shows alike: {sum(row['exact'] == 'better' for row in aside)}"
            " of them marked"
        )
    if counts["controls"]:
        report.append(
            f"of {counts['controls']} lines given the game's own answer again,"
            f" {counts['controls_same']} leave the game's table"
        )
    if counts["unfound"]:
        report.append(f"{counts['unfound']} decisions asked for were not found in their records")
    lists = [("exact", table)]
    if asked:
        lists.append(("exact and in every other world dealt", certain))
    for name, chosen in lists:
        wasted: Counter[str] = Counter()
        for row in chosen:
            wasted[
                f"{row['said']}  ->  {row['other']}{' (kept)' if row['kept'] else ''}: {gain(row)}"
            ] += 1
        if wasted:
            report.append(f"the commonest by the table, {name}:")
            report += [f"  {count:4}  {what}" for what, count in wasted.most_common(show)]
    return report


def key_of(row: dict[str, Any]) -> tuple[Any, int, int, bool]:
    """What tells a line apart, and joins it to its asking in other worlds."""
    return (row["game"], int(row["at"]), int(row.get("given", -1)), bool(row["kept"]))


def gathered(paths: list[Path]) -> tuple[list[dict], dict[Any, list[str]], Counter[str], dict]:
    """The rows of the files, a game named by its file and number: the lines, the askings in
    other worlds, the counts and the games played."""
    rows: list[dict[str, Any]] = []
    dealt: dict[Any, list[str]] = {}
    counts: Counter[str] = Counter()
    played: dict[Any, dict[str, Any]] = {}
    for path in paths:
        with path.open() as lines:
            for line in lines:
                row = json.loads(line)
                if "counts" in row:
                    counts.update(row["counts"])
                elif "dealt" in row:
                    asked = {**row["dealt"], "game": (str(path), row["dealt"]["game"])}
                    dealt[key_of(asked)] = asked["worlds"]
                elif "played" in row:
                    played[(str(path), row["played"]["game"])] = row["played"]
                else:
                    rows.append({**row, "game": (str(path), row["game"])})
    return rows, dealt, counts, played


def read(args: argparse.Namespace) -> None:
    rows, dealt, counts, _ = gathered(args.files)
    print("\n".join(told(rows, counts, args.show, dealt)))


def marks_of(
    rows: list[dict[str, Any]],
    dealt: dict[Any, list[str]],
    played: dict[Any, dict[str, Any]],
    drawn: random.Random,
) -> list[dict[str, Any]]:
    """The games with their marked plays, a line a game and seat, as `--games-file` reads them
    and as the look-ahead is asked: ``at``, the engine's answers before each decision; for a
    marked one the answer that was wasted and those that are better, as numbers among the
    ``of`` answers offered, with those better in every other world dealt and those better only
    with the wasted play held from the seat for the rest of the turn; and as many decisions that
    are not marked, of those the look-ahead looks at, drawn at random."""
    found: dict[Any, dict[int, dict[str, Any]]] = {}
    for row in rows:
        if row["exact"] != "better" or row["step"]:
            continue
        mark = found.setdefault((row["game"], row["seat"]), {}).setdefault(
            row["answer"],
            {
                "at": row["answer"],
                "kind": row["kind"],
                "of": row["offers"],
                "wasted": row["chosen"],
                "better": [],
                "every": [],
                "held": [],
                "what": sort_of(row),
            },
        )
        if row["given"] not in mark["better"]:
            mark["better"].append(row["given"])
            mark["held"].append(row["given"])
        if not row["kept"] and row["given"] in mark["held"]:
            mark["held"].remove(row["given"])
        if whatever(dealt.get(key_of(row))) == "every" and row["given"] not in mark["every"]:
            mark["every"].append(row["given"])
    lines = []
    for (game, seat), marked in sorted(
        found.items(), key=lambda item: (str(item[0][0]), item[0][1])
    ):
        about = played[game]
        others = [
            {"at": answer, "kind": kind, "of": offers, "answer": chosen}
            for answer, player, kind, step, chosen, offers, *_ in about["decisions"]
            if player == seat and not step and kind in LOOKED and answer not in marked
        ]
        unmarked = drawn.sample(others, min(len(marked), len(others)))
        lines.append(
            {
                "game": f"{Path(game[0]).stem}/{game[1]}",
                "seat": seat,
                "decks": about["decks"],
                "setup_seed": about["seed"],
                "record": about["record"],
                "at": sorted({*marked, *(other["at"] for other in unmarked)}),
                "marks": [marked[answer] for answer in sorted(marked)],
                "unmarked": sorted(unmarked, key=lambda other: other["at"]),
            }
        )
    return lines


def marks(args: argparse.Namespace) -> None:
    rows, dealt, _, played = gathered(args.files)
    rows = [row for row in rows if row["kind"] not in ASIDE]
    lines = marks_of(rows, dealt, played, random.Random(args.seed))
    with args.out.open("w") as out:
        for line in lines:
            out.write(json.dumps(line) + "\n")
    count = sum(len(line["marks"]) for line in lines)
    every = sum(bool(mark["every"]) for line in lines for mark in line["marks"])
    others = sum(len(line["unmarked"]) for line in lines)
    print(
        f"{args.out}: {len(lines)} lines of a game and seat, {count} marked decisions,"
        f" {every} of them in every other world dealt, {others} not marked"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    played = commands.add_parser("play", help="play the lines and write what each tells")
    played.add_argument("checkpoint", type=Path)
    played.add_argument("--root", type=Path, default=ROOT)
    played.add_argument("--decks", nargs="+", default=[])
    played.add_argument("--against", nargs="+", default=[], help="the decks opposite (--decks)")
    played.add_argument("--other", type=Path, help="another network opposite, its plays not judged")
    played.add_argument("--games-file", type=Path, help="recorded games, a seat's answers judged")
    played.add_argument("--alone", action="store_true", help="no pilot beside the seats")
    played.add_argument("--games", type=int, default=8)
    played.add_argument("--seed", type=int, default=1)
    played.add_argument("--part", type=int, default=0, help="this process's share of the games")
    played.add_argument("--of", type=int, default=1)
    played.add_argument("--answers", type=int, default=6, help="other answers a decision, at most")
    played.add_argument("--every", type=int, default=1, help="every so many decisions of a game")
    played.add_argument("--held", action="store_true", help="also keep a play given again")
    played.add_argument("--worlds", type=int, default=0, help="other worlds a marked play")
    played.add_argument("--controls", type=int, default=4, help="own answers given again, a game")
    played.add_argument("--width", type=int, default=64, help="duels played at a time")
    played.add_argument("--limit", type=int, default=4096)
    played.add_argument("--device", default="cpu")
    played.add_argument("--torch-threads", type=int, default=1)
    played.add_argument("--out", type=Path, required=True)
    played.set_defaults(run=play)
    told_ = commands.add_parser("read", help="what the lines of one or more files tell")
    told_.add_argument("files", nargs="+", type=Path)
    told_.add_argument("--show", type=int, default=12)
    told_.set_defaults(run=read)
    marked = commands.add_parser("marks", help="the games and their marked plays, a file")
    marked.add_argument("files", nargs="+", type=Path)
    marked.add_argument("--seed", type=int, default=1)
    marked.add_argument("--out", type=Path, required=True)
    marked.set_defaults(run=marks)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

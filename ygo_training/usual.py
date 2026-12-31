"""Turns that end on another table than the usual one: tried, or paid for (`train --odd-share`,
`train --usual-penalty`; experiments/2026-12-31-pushed-from-its-usual-turns.md).

Both begin at the first command of one of a learner's own turns, drawn by the seed of its own answer
there (`turn_drawn`), with the decision saved in its duel (`pool.DuelPool.save`) and the turn played
several times from it, each to its end; both read the table as the turn ends (`Table`) and nothing
else of it: no zone, no battle position, and nothing of the way it came about.

*Unusual turns tried* (`Runs`). The turn is run through several times in another world, what its seat
cannot see dealt again, the first time by the network's first choices, the usual turn, and then by
answers drawn from its chances; the other seat takes its first choices throughout, so that the ends
differ by the turn's own answers. The one that ends least like the others is played in the duel,
answer by answer as it went (`Line`), unless the network's value of what it leaves is too far under
the usual turn's. Every run lies in one world, not the duel's own, and none the seat could tell from
it: nothing hidden chooses the turn. Being unusual is never paid. The answers are learned from the
duel's result with the chance the network gave them, as any others; what came before the turn is not
judged by it (`cuts`), and the value is not taught by it.

An answer played oftener than its chance and losing is pushed down however small that chance is, and
a chance once down among the millionths can come back a thousandfold in one update, whose loss is
then that one answer's: the first run of 2026-12-31 broke so, as the floor of 2026-11-30 had. Two
things stand against it. No answer the network gives less than ``least`` is drawn for a run, nor
followed in the duel (`likely`); and a transaction of an odd turn whose advantage is under zero is
bounded as a floor's are (`ppo.DUAL_CLIP`), at its full weight.

*A price on the usual end* (`Plays`). The turn is played in the duel as it lies by ordinary networks in
the learner's seat, and then by the learner; its decisions there are credited with how much its end
holds that the ordinary ones do not, less how much the ordinary ones hold that the others of them do
not (`newness`), at a price. What the ordinary turns leave is told to the credit alone, never to a
network. What a network might do to be paid for nothing stands in the record with what is done
against it: less on the table is not new, nor is a card spent or a full hand.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .branches import _mixed, _uniform

# What sets apart the draw of the turns taken, of a turn's runs or plays, and of the world they lie in.
TURN_DRAWS = 0x5455524E
RUN_DRAWS = 0x52554E53
RUN_WORLD = 0x52574C44
# The decisions that offer a turn's commands, the Main Phase's and the Battle Phase's.
MAIN, BATTLE = 1, 2
COMMANDS = (MAIN, BATTLE)
# The engine's places of a card, and how a card lies face-down.
HAND, MONSTERS, SPELLS, GRAVE, BANISHED, UNDER = 0x02, 0x04, 0x08, 0x10, 0x20, 0x80
FACE_DOWN = 0x0A
# How much a card counts in how far apart two ends lie (`apart`), by where one end has it and the
# other has not; and 1,000 Life Points, up to so many cards' worth a player.
WEIGHTS = {HAND: 0.1, MONSTERS: 1.0, SPELLS: 1.0, UNDER: 0.5, GRAVE: 0.5, BANISHED: 0.5}
LIFE_AT_MOST = 2.0
# How far a duel that is over lies from one that is not, or that another won.
OVER = 10.0
# What another end has to lie from the usual one to be another: one card on the field.
ANOTHER = 1.0
# How many cards an end has to hold that another does not to be wholly new beside it (`newness`),
# and how much of a card 1,000 points of damage are, up to one.
WHOLLY = 2.0
DAMAGE = 0.5
# A turn begun with the duel as good as decided is left as it is: past this value either way, 95
# points of winning chance or 5.
DECIDED = 0.9


@dataclass(frozen=True)
class Tried:
    """How unusual turns are tried (`train --odd-share` and what goes with it): in what share of
    the learner's turns, by how many runs, the first the usual turn, drawn at what temperature,
    how many points of winning chance the one tried may lie under the usual one, and the least
    chance of an answer the runs may draw, as the network plays."""

    share: float
    runs: int = 8
    temperature: float = 1.0
    points: float = 5.0
    least: float = 0.001


@dataclass(frozen=True)
class Priced:
    """How a usual end is priced (`train --usual-penalty` and what goes with it): in what share of
    the learner's turns, by how many ordinary plays, how much a turn wholly unlike them earns, how
    often the learner's own past self among those who make them is a newer one, in its updates,
    and under what share of the points against the network the run began from the price is off."""

    share: float
    price: float
    plays: int = 4
    every: int = 500
    floor: float = 0.48


def likely(logits: Any, temperature: float, least: float) -> Any:
    """The scores of each decision's answers, those of a chance under ``least`` at
    ``temperature`` taken out, its likeliest answer never."""
    import torch

    chances = torch.softmax(logits.float() / temperature, dim=-1)
    out = chances < least
    out.scatter_(-1, logits.argmax(-1, keepdim=True), False)
    return logits.masked_fill(out, float("-inf"))


def turn_drawn(root: int, share: float) -> bool:
    """Whether the turn whose first command's own draw is seeded by ``root`` is taken, at
    ``share``."""
    return share > 0.0 and _uniform(_mixed(int(root) ^ TURN_DRAWS)) < share


def run_seed(root: int, run: int) -> int:
    """What seeds the ``run``-th play of the turn of ``root``: each has draws of its own."""
    return _mixed(_mixed(int(root) ^ RUN_DRAWS) + int(run)) & 0x7FFF_FFFF_FFFF_FFFF


def world_of_runs(root: int) -> int:
    """The seed of the one world the runs of the turn of ``root`` lie in."""
    return _mixed(int(root) ^ RUN_WORLD) & 0x7FFF_FFFF_FFFF_FFFF


# Tables.


@dataclass(frozen=True)
class Table:
    """What a turn left: each player's Life Points and cards, a card by where it lies, its code and
    whether it is face-down; or who won, where the duel ended in it (``over``, 2 for nobody)."""

    life: tuple[int, int] = (0, 0)
    cards: tuple[Counter, Counter] = field(default_factory=lambda: (Counter(), Counter()))
    over: int | None = None


def table_of(end: bytes | str | None) -> Table | None:
    """The table of an end as a round tells it (`pool.Round.ends`); none of a play that stopped
    before its turn did."""
    if end is None:
        return None
    told = json.loads(end)
    if "over" in told:
        return Table(over=2 if told["over"] is None else int(told["over"]))
    sides = told["left"]
    cards = []
    for side in sides:
        held = Counter(
            (place, code, bool(lies[0] & FACE_DOWN) and place in (MONSTERS, SPELLS))
            for place, code, lies, _ in side["held"]
        )
        held.update((place, code, False) for place, code in side["gone"])
        cards.append(held)
    return Table((int(sides[0]["life"]), int(sides[1]["life"])), (cards[0], cards[1]))


def apart(one: Table, other: Table) -> float:
    """How far apart two ends of a turn lie, in cards on the field: what each has that the other has
    not, by its place (`WEIGHTS`), and the Life Points between them."""
    if one.over is not None or other.over is not None:
        return 0.0 if one.over == other.over else OVER
    found = 0.0
    for player in (0, 1):
        ours, theirs = one.cards[player], other.cards[player]
        for more, fewer in ((ours, theirs), (theirs, ours)):
            found += sum(WEIGHTS[card[0]] * count for card, count in (more - fewer).items())
        found += min(LIFE_AT_MOST, abs(one.life[player] - other.life[player]) / 1000.0)
    return found


def _shown(table: Table, player: int) -> tuple[Counter, Counter]:
    """What of ``player``'s side a turn may be paid for: its monsters by their names, face-down or
    not, and its Spells and Traps face-up."""
    monsters: Counter = Counter()
    spells: Counter = Counter()
    for (place, code, face_down), count in table.cards[player].items():
        if place == MONSTERS:
            monsters[code] += count
        elif place == SPELLS and not face_down:
            spells[code] += count
    return monsters, spells


def newness(one: Table, other: Table, player: int) -> float:
    """How much of ``player``'s turn that ended as ``one`` is new beside the same turn ended as
    ``other``, from 0 to 1: the monsters and the face-up Spells and Traps of its own that the other
    end has not, the other player's monsters gone that the other end has, and the damage. What it
    has less of is not new, nor a Spell or Trap it Set, nor a monster Set in place of Summoned,
    nor a card in its hand or one it spent (`WHOLLY`, `DAMAGE`)."""
    assert one.over is None and other.over is None
    rival = 1 - player
    ours, before = _shown(one, player), _shown(other, player)
    own = sum(sum((now - then).values()) for now, then in zip(ours, before, strict=True))
    gone = sum((_shown(other, rival)[0] - _shown(one, rival)[0]).values())
    damage = max(0, other.life[rival] - one.life[rival]) / 1000.0
    return min(1.0, (own + gone + min(1.0, DAMAGE * damage)) / WHOLLY)


# Unusual turns tried.


def _card_of(arrays: dict[str, np.ndarray], part: str, row: int, *at: int) -> tuple[int, int, int]:
    """The card a part of the decision at ``row`` names: its code, where it lies and whose it is;
    by its place among the cards the decision gives once, where its seat is shown all a player can
    tell (`schema.TOLD_ARRAY_SCHEMA`)."""
    names = ("card", "location", "controller")
    if f"{part}_place" not in arrays:
        return tuple(int(arrays[f"{part}_{name}"][row, *at]) for name in names)  # type: ignore[return-value]
    place = int(arrays[f"{part}_place"][row, *at])
    if place == 0:
        return 0, 0, 0
    among, index = ("state", place - 1) if place > 0 else ("named", -place - 1)
    return tuple(int(arrays[f"{among}_{name}"][row, index]) for name in names)  # type: ignore[return-value]


def answer_as(arrays: dict[str, np.ndarray], row: int, answer: int) -> tuple[Any, ...]:
    """An answer by what it is, the same in any world that offers it: its kind, its card and where
    that lies, the number, the effect or the option it names, and the cards it holds."""
    held = np.flatnonzero(arrays["action_member_mask"][row, answer]).tolist()
    # value_low, value_high and effect_index (ACTION_SCALARS in ygo_training/schema.py).
    scalars = arrays["action_scalars"][row, answer]
    return (
        int(arrays["action_kind"][row, answer]),
        _card_of(arrays, "action", row, answer),
        round(float(scalars[2]), 4),
        round(float(scalars[3]), 4),
        round(float(scalars[5]), 4),
        int(arrays["action_option"][row, answer]) if "action_option" in arrays else 0,
        tuple(sorted(_card_of(arrays, "action_member", row, answer, at) for at in held)),
    )


def offered_as(arrays: dict[str, np.ndarray], row: int, wanted: tuple[Any, ...]) -> int | None:
    """The first answer the decision at ``row`` offers that is ``wanted``; none where it offers
    none."""
    like = np.flatnonzero(
        arrays["action_mask"][row] & (arrays["action_kind"][row] == wanted[0])
    ).tolist()
    return next((at for at in like if answer_as(arrays, row, at) == wanted), None)


class Line:
    """A turn followed in the duel as it went in a run: ``steps`` the decisions of its seat
    ``player`` in ``turn`` after the first, each its kind and its answer as `answer_as` tells it."""

    def __init__(
        self, steps: list[tuple[int, tuple[Any, ...]]], player: int = 0, turn: int = 0
    ) -> None:
        self.steps, self.player, self.turn = steps, player, turn
        self.at = 0
        self.left = False

    def next(self, kind: int, find: Callable[[tuple[Any, ...]], int | None]) -> int | None:
        """The line's answer to a decision of ``kind``, ``find`` telling which answer offered there
        is the one it wants; none where the network is to answer. A command it cannot give ends the
        line (``left``). A question the line did not meet is the network's, and the line goes on
        after it; one it met that the duel does not ask is passed over at the next command."""
        if self.left:
            return None
        at = self.at
        if kind in COMMANDS:
            while at < len(self.steps) and self.steps[at][0] not in COMMANDS:
                at += 1
        if at < len(self.steps) and self.steps[at][0] == kind:
            answer = find(self.steps[at][1])
            if answer is not None:
                self.at = at + 1
                return answer
        self.left = kind in COMMANDS
        return None


class Runs:
    """The runs through one turn: ``firsts`` the first answer of each, with the logarithm of its
    chance and its kind, that of the network's first choices first, for the seat ``player``, drawn
    by ``root``. `next` tells the next run, `told` what it came to; once there is none, ``chosen``
    is the run to play in the duel, or None, and ``came_to`` why."""

    def __init__(
        self, firsts: list[tuple[int, float, int]], player: int, root: int, points: float
    ) -> None:
        self.firsts, self.player, self.root = firsts, player, root
        # How far under the usual turn's the value of a turn tried may lie: in values, from -1 to 1.
        self.within = points / 50.0
        self.world = world_of_runs(root)
        self.run = 0
        self.lines: list[list[tuple[int, tuple[Any, ...]]]] = [[] for _ in firsts]
        self.chances = [chance for _, chance, _ in firsts]
        self.tables: list[Table | None] = []
        self.values: list[float | None] = []
        self.chosen: int | None = None
        self.came_to = ""

    @property
    def seed(self) -> int:
        """What seeds the run under way."""
        return run_seed(self.root, self.run)

    def answered(self, kind: int, answer: tuple[Any, ...], chance: float) -> None:
        """An answer of the turn's seat in the run under way, and the logarithm of its chance."""
        self.lines[self.run].append((kind, answer))
        self.chances[self.run] += chance

    def told(self, end: bytes | None, value: float | None) -> int | None:
        """How the turn ended in the run under way, and the network's value for the seat of what it
        left; the first answer of the next run, or None where that was the last."""
        self.tables.append(table_of(end))
        self.values.append(value)
        self.run += 1
        if self.run < len(self.firsts):
            return self.firsts[self.run][0]
        self._choose()
        return None

    def _choose(self) -> None:
        usual, worth = self.tables[0], self.values[0]
        if usual is None or worth is None:
            self.came_to = "stopped"
            return
        there = [at for at, table in enumerate(self.tables) if table is not None]
        far: dict[int, float] = {}
        others = under = 0
        for at in there[1:]:
            if apart(self.tables[at], usual) < ANOTHER:  # type: ignore[arg-type]
                continue
            others += 1
            if self.values[at] is None or self.values[at] < worth - self.within:  # type: ignore[operator]
                under += 1
                continue
            far[at] = sum(
                apart(self.tables[at], self.tables[other])  # type: ignore[arg-type]
                for other in there
                if other != at
            ) / (len(there) - 1)
        if not far:
            self.came_to = "worse" if under else "alike"
            return
        # The first of those as far as each other, so that nothing but the runs decides.
        self.chosen = max(far, key=lambda at: (far[at], -at))
        self.came_to = "tried"


def cuts(
    units: dict[int, list[list[tuple[int, dict[str, Any]]]]],
) -> Iterator[tuple[int, int, float]]:
    """Where the credit of a duel's transactions is cut for the odd turns in it: the seat, the place
    of its transaction and the value for it of the position the odd turn began in, which that
    transaction's credit ends at. ``units`` are each seat's transactions, each its steps with their
    places in the duel; the first decision of an odd turn says so (``odd`` is ``first``)."""
    for player, of_seat in units.items():
        for at, members in enumerate(of_seat):
            begun, step = members[0]
            if step.get("odd") != "first":
                continue
            value = float(step["value"])
            if at:
                yield player, at - 1, value
            before = [
                place
                for place, theirs in enumerate(units.get(1 - player, []))
                if theirs[0][0] < begun
            ]
            if before:
                yield 1 - player, before[-1], -value


# A price on the usual end.


class Plays:
    """The ordinary plays of one turn: ``firsts`` the first answer of each with who plays it, for the
    seat ``player``, drawn by ``root``. `next` tells the next play, `told` how it ended; `credit`
    what the learner's own turn earns once it has ended."""

    def __init__(self, firsts: list[tuple[int, int]], player: int, root: int) -> None:
        self.firsts, self.player, self.root = firsts, player, root
        self.run = 0
        self.tables: list[Table | None] = []

    @property
    def who(self) -> int:
        """Who plays the turn in the play under way."""
        return self.firsts[self.run][1]

    @property
    def seed(self) -> int:
        """What seeds the play under way."""
        return run_seed(self.root, self.run)

    def told(self, end: bytes | None) -> int | None:
        """How the turn ended in the play under way; the first answer of the next, or None where
        that was the last."""
        self.tables.append(table_of(end))
        self.run += 1
        return self.firsts[self.run][0] if self.run < len(self.firsts) else None

    def credit(self, end: bytes | None) -> tuple[float, float] | None:
        """How new the learner's turn that ended as ``end`` is beside the ordinary ones, and how new
        those are beside each other; none where the duel ended in any of them, or one stopped."""
        own, usual = table_of(end), self.tables
        if own is None or own.over is not None or len(usual) < 2:
            return None
        if any(table is None or table.over is not None for table in usual):
            return None
        pairs = [
            newness(one, other, self.player)  # type: ignore[arg-type]
            for at, one in enumerate(usual)
            for place, other in enumerate(usual)
            if at != place
        ]
        found = [newness(own, other, self.player) for other in usual]  # type: ignore[arg-type]
        return sum(found) / len(found), sum(pairs) / len(pairs)

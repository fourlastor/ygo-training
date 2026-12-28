"""Rules written by hand over a network's own choice (docs/rules.md).

A file of rules is Python: each function of it whose name begins with ``rule_`` is
asked at every decision of the network's seat, in the order they are written, with
the decision as a :class:`Position`. The first that returns a choice of it decides;
where none does, the network's first choice stands.

A rule is told what the network's seat is shown and the network's own odds, nothing
else: a card its seat cannot see has no name here either. It is a player of its own
over a network: what a network in training is offered and shown does not change.
"""

from __future__ import annotations

import argparse
import inspect
import math
import runpy
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from .environment import CARDS_DATABASE, Environment

# The engine's own questions of a yes or no that a rule is likely to ask about, by the
# number each is asked with; a card's own have larger numbers.
ATTACK_AGAIN = 30
ATTACK_DIRECTLY = 31
# Where the counts of a view's `piles` stand, each for this seat and the other.
PILES = ("deck", "hand", "graveyard", "banished", "extra")


class Words:
    """The names the library and the card database have for the numbers of a view."""

    def __init__(self, environment: Environment) -> None:
        vocabulary = environment.vocabulary
        self.of = {
            kind: {number: name for name, number in vocabulary[kind].items()}
            for kind in ("choice", "decision", "location", "phase", "position")
        }
        self.names: dict[int, str] = {}
        database = environment.root / CARDS_DATABASE
        if database.is_file():
            with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as texts:
                self.names = {
                    int(code): str(name)
                    for code, name in texts.execute("select id, name from texts")
                }

    def card(self, code: int) -> str | None:
        """A card's name, None where the seat cannot see which it is."""
        return self.names.get(code, f"card {code}") if code else None


class Card:
    """A card as the seat sees it. ``name`` is None where it cannot see which it is."""

    def __init__(self, card: dict[str, Any], words: Words) -> None:
        self.code = int(card["code"])
        self.name = words.card(self.code)
        self.mine = int(card["controller"]) == 0
        self.location = words.of["location"].get(int(card["location"]), "?")
        self.position = words.of["position"].get(int(card["position"]), "?")
        self.attack = int(card.get("attack") or 0)
        self.defense = int(card.get("defense") or 0)
        self.level = int(card.get("level") or 0)
        self.counters = int(card.get("counters") or 0)
        self.attacking = bool(card.get("attacking"))
        self.attacked = bool(card.get("attacked"))
        self.can_attack = bool(card.get("can_attack"))
        self.targeted = bool(card.get("targeted"))

    @property
    def face_down(self) -> bool:
        return "FaceDown" in self.position

    @property
    def in_attack(self) -> bool:
        return "Attack" in self.position

    @property
    def strength(self) -> int:
        """What an attack on it, or by it, is measured against: its ATK or its DEF."""
        return self.attack if self.in_attack else self.defense

    def __repr__(self) -> str:
        return self.name or "a card it cannot see"


class Choice:
    """An answer the engine offers: what it does (``kind``), its cards, and the network's
    chance of it (``chance``, 0 to 1)."""

    def __init__(self, number: int, choice: dict[str, Any], chance: float, words: Words) -> None:
        self.number = number
        self.kind = words.of["choice"].get(int(choice["kind"]), "?")
        cards = choice.get("members") or ([choice["card"]] if choice.get("card") else [])
        self.cards = [Card(card, words) for card in cards]
        self.description = int(choice.get("description") or 0)
        self.chance = chance

    @property
    def card(self) -> Card | None:
        return self.cards[0] if self.cards else None

    def names(self, name: str) -> bool:
        """Whether one of its cards has this name."""
        return any(card.name == name for card in self.cards)

    def __repr__(self) -> str:
        about = ", ".join(f"{card}{'' if card.mine else ' (theirs)'}" for card in self.cards)
        return f"{self.kind} {about}" if about else self.kind


class Position:
    """A decision of the network's seat, as its seat is shown it. ``memory`` is a dict of the
    duel's own, empty at its start: what a rule keeps there it finds at later decisions."""

    def __init__(
        self,
        view: dict[str, Any],
        chances: Sequence[float],
        words: Words,
        memory: dict[Any, Any] | None = None,
    ) -> None:
        self.memory: dict[Any, Any] = {} if memory is None else memory
        self.choices = [
            Choice(number, choice, float(chances[number]), words)
            for number, choice in enumerate(view["choices"])
        ]
        self.kind = words.of["decision"].get(int(view["question"]["kind"]), "?")
        self.turn = int(view["turn"])
        self.my_turn = int(view["turn_player"]) == 0
        self.phase = words.of["phase"].get(int(view["phase"]), "?")
        self.life, self.their_life = (int(points) for points in view["life_points"])
        self.summon_used = bool(view["summon_used"])
        self._view = view
        self._words = words

    @cached_property
    def cards(self) -> list[Card]:
        """Every card the seat is shown, wherever it lies."""
        return [Card(card, self._words) for card in self._view["cards"]]

    @cached_property
    def chain(self) -> list[Card]:
        """The cards of the chain being built, the first link first."""
        return [
            Card({"location": 0, "position": 0, **link}, self._words)
            for link in self._view["chain"]
        ]

    @property
    def network(self) -> Choice:
        """The network's own first choice."""
        return max(self.choices, key=lambda choice: choice.chance)

    @property
    def attacker(self) -> Card | None:
        """The monster whose attack is under way."""
        return next((card for card in self.cards if card.attacking), None)

    @property
    def attack_again(self) -> bool:
        """The engine asks whether an attack goes on now that its targets have changed."""
        return self.kind == "YesNo" and self.choices[0].description == ATTACK_AGAIN

    def _at(self, mine: bool, *locations: str) -> list[Card]:
        return [card for card in self.cards if card.mine == mine and card.location in locations]

    @property
    def hand(self) -> list[Card]:
        return self._at(True, "Hand")

    @property
    def monsters(self) -> list[Card]:
        return self._at(True, "MonsterZone")

    @property
    def their_monsters(self) -> list[Card]:
        return self._at(False, "MonsterZone")

    @property
    def backrow(self) -> list[Card]:
        return self._at(True, "SpellTrapZone")

    @property
    def their_backrow(self) -> list[Card]:
        return self._at(False, "SpellTrapZone")

    @property
    def graveyard(self) -> list[Card]:
        return self._at(True, "Graveyard")

    @property
    def their_graveyard(self) -> list[Card]:
        return self._at(False, "Graveyard")

    def count(self, pile: str, mine: bool = True) -> int:
        """How many cards are in a ``deck``, a ``hand``, a ``graveyard``, ``banished`` or an
        ``extra`` Deck, this seat's or the other's."""
        return int(self._view["piles"][PILES.index(pile)][0 if mine else 1])

    def find(self, kind: str, name: str | None = None) -> Choice | None:
        """The likeliest choice of a kind, of a card of this name where one is given."""
        found = [
            choice
            for choice in self.choices
            if choice.kind == kind and (name is None or choice.names(name))
        ]
        return max(found, key=lambda choice: choice.chance, default=None)

    def but(self, *refused: Choice | None) -> Choice | None:
        """The network's likeliest choice other than these, None where nothing else is offered."""
        numbers = {choice.number for choice in refused if choice is not None}
        left = [choice for choice in self.choices if choice.number not in numbers]
        return max(left, key=lambda choice: choice.chance, default=None)

    def __repr__(self) -> str:
        whose = "its own" if self.my_turn else "the other player's"
        return (
            f"turn {self.turn} ({whose}), {self.phase}, {self.life} against {self.their_life}, "
            f"{self.kind}; hand {self.hand}, field {self.monsters + self.backrow}, "
            f"opposite {self.their_monsters + self.their_backrow}"
        )


Rule = Callable[[Position], Choice | None]


def rules_of(path: Path) -> list[tuple[str, Rule]]:
    """The rules of a file, by name, in the order they are written."""
    found = runpy.run_path(str(path))
    rules = [
        (name, function)
        for name, function in found.items()
        if name.startswith("rule_") and inspect.isfunction(function)
    ]
    if not rules:
        raise SystemExit(f"{path} holds no rule: a function whose name begins with rule_")
    return rules


class Ruled:
    """A file's rules over a network's odds, and what each did."""

    def __init__(self, rules: list[tuple[str, Rule]], words: Words) -> None:
        self.rules = rules
        self.words = words
        # How often each rule decided, and how often that was another choice than the network's.
        self.decided: Counter[str] = Counter()
        self.changed: Counter[str] = Counter()

    def __call__(
        self, view: dict[str, Any], chances: Sequence[float], memory: dict[Any, Any]
    ) -> tuple[int, str | None, Position]:
        """The number of the choice taken, the rule that took another than the network's, if
        one did, and the position."""
        position = Position(view, chances, self.words, memory)
        network = position.network.number
        for name, rule in self.rules:
            choice = rule(position)
            if choice is None:
                continue
            if not isinstance(choice, Choice) or position.choices[choice.number] is not choice:
                raise SystemExit(
                    f"{name} returned {choice!r}, not a choice of the position it was given"
                )
            self.decided[name] += 1
            if choice.number == network:
                return network, None, position
            self.changed[name] += 1
            return choice.number, name, position
        return network, None, position


def games_of(own: list[str], against: list[str], games: int, seed: int) -> list[dict[str, Any]]:
    """The deals of a match: every pair of an own deck and one opposite in turn, the seats in turn."""
    pairs = [(mine, other) for mine in own for other in against]
    return [
        {
            "decks": pairs[number // 2 % len(pairs)],
            "seat": number % 2,
            "seed": seed + number // 2,
        }
        for number in range(games)
    ]


def played(
    pool: Any,
    network: Any,
    device: str,
    games: list[dict[str, Any]],
    ruled: Ruled | None,
    limit: int,
    noted: Callable[[int, str, Position, int], None] | None = None,
) -> list[float]:
    """Each game's result for its seat, 1 won, a half drawn or stopped, 0 lost: the network at
    both seats by its first choice, and with ``ruled`` the rules over it at the game's seat.
    ``noted`` hears each choice a rule changed: the game, the rule, the position, the choice."""
    import torch

    from .pool import _called, seat_of

    seat = seat_of(network)
    setups = [
        {
            "seed": game["seed"],
            "decks": list(game["decks"]) if game["seat"] == 0 else list(game["decks"])[::-1],
            "seats": [dict(seat), dict(seat)],
            "limit": limit,
        }
        for game in games
    ]
    first = pool.submit(setups, show=ruled is not None)
    memories: list[dict[Any, Any]] = [{} for _ in games]
    results = [math.nan] * len(games)
    answers: Any = ()
    while any(math.isnan(result) for result in results):
        round_ = pool.step(answers)
        for over in round_.finished:
            number = int(over["duel"]) - first
            if over.get("failure") is not None:
                raise SystemExit(f"game {number} was stopped by the engine: {over['failure']}")
            winner = over["winner"]
            drawn = winner is None or int(winner) == 2
            results[number] = 0.5 if drawn else float(int(winner) == games[number]["seat"])
        if not len(round_):
            answers = ()
            continue
        with torch.no_grad():
            logits, _ = _called(network, round_.arrays, device, None)
            answers = logits.argmax(-1).cpu().numpy().astype(np.int64)
            chances = None if ruled is None else torch.softmax(logits.float(), -1).cpu().numpy()
        if ruled is None or chances is None:
            continue
        for row, duel in enumerate(round_.duel.tolist()):
            number = duel - first
            if int(round_.player[row]) != games[number]["seat"]:
                continue
            taken, rule, position = ruled(round_.views[row], chances[row], memories[number])
            if rule is not None:
                answers[row] = taken
                if noted is not None:
                    noted(number, rule, position, taken)
    return results


def told(with_rules: list[float], without: list[float], changed: list[Counter[str]]) -> list[str]:
    """A match in words: the same deals with the rules and without, and beside each other. The two
    games of a deal, one a seat, are one of the draws its error is from."""
    ruled, plain = np.asarray(with_rules), np.asarray(without)
    pairs = len(ruled) // 2 * 2
    apart = (ruled - plain)[:pairs].reshape(-1, 2).mean(-1)
    error = apart.std(ddof=1) / math.sqrt(len(apart)) if len(apart) > 1 else math.nan
    lines = [
        f"{len(ruled)} duels against the network itself, each deal from both seats",
        f"  with the rules     {100 * ruled.mean():5.1f}% won",
        f"  without them       {100 * plain.mean():5.1f}% won on the same deals",
        f"  the rules' worth   {100 * apart.mean():+5.1f} ± {100 * error:.1f} points",
    ]
    names = sorted({name for game in changed for name in game})
    # Until a duel's first changed choice its two games are one game: only there are the won and
    # the lost of a rule's duels those of the same positions. A rule that speaks later speaks
    # where the rules before it have brought the game, which the game without them never saw.
    opened = [next(iter(game), None) for game in changed]
    for name in names:
        where = np.array([name in game for game in changed])
        first = np.array([name == rule for rule in opened])
        lines.append(
            f"  {name}: changed {sum(game[name] for game in changed)} choices, in {where.sum()} duels; "
            f"there {100 * ruled[where].mean():.1f}% won, {100 * plain[where].mean():.1f}% without"
            + (
                f"; the first change of {first.sum()} duels: "
                f"there {100 * ruled[first].mean():.1f}% won, {100 * plain[first].mean():.1f}% without"
                if first.any()
                else ""
            )
        )
    if not names:
        lines.append("  no rule changed a choice")
    return lines


def match(args: argparse.Namespace) -> None:
    """The ``rules`` command: a network with a file's rules against the network without them."""
    from .checkpoints import load_inference_model
    from .pool import DuelPool

    if args.games < 2 or args.games % 2:
        raise SystemExit("--games is even: each deal is played from both seats")
    rules = rules_of(args.rules)
    model, _ = load_inference_model(args.checkpoint, device=args.device)
    with Environment(args.root) as environment:
        words = Words(environment)
        own = args.deck or [args.default_deck]
        for deck in [*own, *args.against]:
            if deck not in environment.decks:
                raise SystemExit(f"Unknown deck: {deck}")
    games = games_of(own, args.against or own, args.games, args.seed)
    ruled = Ruled(rules, words)
    changed: list[Counter[str]] = [Counter() for _ in games]
    shown: Counter[str] = Counter()

    def noted(number: int, rule: str, position: Position, taken: int) -> None:
        changed[number][rule] += 1
        shown[rule] += 1
        if shown[rule] <= args.show:
            network = position.network
            print(
                f"{rule}: {position}\n    the network: {network} ({network.chance:.0%}); "
                f"the rule: {position.choices[taken]} ({position.choices[taken].chance:.0%})",
                flush=True,
            )

    with DuelPool(Path(args.root), threads=args.threads, slots=args.slots) as pool:
        with_rules = played(pool, model, args.device, games, ruled, args.limit, noted)
        without = played(pool, model, args.device, games, None, args.limit)
    print(
        f"{args.rules} over {args.checkpoint.name}: "
        + "\n".join(told(with_rules, without, changed))
    )

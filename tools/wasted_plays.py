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
    python tools/wasted_plays.py read FILE...

Three ways of holding two tables to each other, the strictest first (`TIERS`): `exact`, every
card in the same place, position, ATK, DEF and counters; `placed`, every card in the same place;
`cards`, the same cards held, wherever in the hand or on the field. In the first two a card held
in one line and not in the other has to be in the Graveyard or banished, in the Deck or the
Extra Deck there, and nothing else may differ.

An answer put off and given later in the same turn leaves the same table and tells nothing.
With `--held`, where the network gives the answer again after the other one, the line is played
once more with that answer kept from it until the turn's end.

Each line is a duel played again from its deal, by the game's own answers up to its decision:
the pool shows no table of a duel that plays on from a decision it saved (`Pool::save`). It is
exact, and slower than plays in place (`tools/in_place.py`); a check that is kept moves there,
with the library showing such a duel's table.
"""

from __future__ import annotations

import argparse
import json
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


class Run:
    """A duel the network is asked in: `move` takes it to the next decision the network
    answers, whose view it returns, or to where the run is done; `answer` gives that decision
    its answer by the network's scores."""

    setup: dict[str, Any]
    episode: Any = None
    done = False

    def move(self) -> dict[str, Any] | None:
        raise NotImplementedError

    def answer(self, scores: np.ndarray) -> None:
        raise NotImplementedError


class Game(Run):
    """A game as the network plays it against itself by its first choices: its decisions, and
    its table at the first decision of each turn."""

    def __init__(
        self, number: int, setup: dict[str, Any], words: Any, locations: dict[int, str]
    ) -> None:
        self.number = number
        self.setup = setup
        self.words = words
        self.locations = locations
        self.decisions: list[dict[str, Any]] = []
        # From the seat that goes first.
        self.firsts: dict[int, Table] = {}
        self.over: dict[str, Any] | None = None
        self._view: dict[str, Any] = {}

    def move(self) -> dict[str, Any] | None:
        event = self.episode.advance()
        if event.get("over") is not None:
            self.over, self.done = event["over"], True
            return None
        self._view = event["decision"]
        turn = int(self._view["turn"])
        if turn not in self.firsts:
            self.firsts[turn] = table_of(event["whole"], 0, self.locations)
        return self._view

    def answer(self, scores: np.ndarray) -> None:
        from ygo_training.rules import Choice

        view = self._view
        row = scores[: len(view["choices"])].astype(np.float64)
        chances = np.exp(row - row.max())
        chances /= chances.sum()
        chosen = int(row.argmax())
        self.decisions.append(
            {
                "player": int(view["player"]),
                "turn": int(view["turn"]),
                "own_turn": int(view["turn_player"]) == 0,
                "phase": self.words.of["phase"].get(int(view["phase"]), "?"),
                "kind": self.words.of["decision"].get(int(view["question"]["kind"]), "?"),
                "answer": int(view["answer"]),
                "step": int(view["step"]),
                "chosen": chosen,
                "chances": [float(chance) for chance in chances],
                "said": [
                    repr(Choice(number, choice, float(chances[number]), self.words))
                    for number, choice in enumerate(view["choices"])
                ],
                "play": same_answer(view["choices"][chosen]),
            }
        )
        self.episode.choose(chosen)

    def outcome(self, seat: int, turn: int) -> Table | float:
        """What the game left its ``seat`` after ``turn``: the table at the first decision of
        a later turn, or the duel's result where no decision came after it."""
        later = [other for other in self.firsts if other > turn]
        if not later:
            return result_of(self.over or {}, seat)
        table = self.firsts[min(later)]
        return table if seat == 0 else table.turned()


class Play(Run):
    """A game played again with one answer changed: its own answers up to the decision
    ``at``, ``given`` there, then the network's first choices at both seats to the first
    decision of a later turn. With ``kept``, the game's answer there is kept from the seat for
    the rest of the turn wherever it has another."""

    def __init__(self, game: Game, at: int, given: int, kept: bool = False) -> None:
        self.game = game
        self.setup = game.setup
        self.at = at
        self.given = given
        self.kept = kept
        self.decision = game.decisions[at]
        self.seat = int(self.decision["player"])
        self.step = 0
        self.outcome: Table | float | None = None
        self.strayed = False
        self.again = False
        self._view: dict[str, Any] = {}

    def move(self) -> dict[str, Any] | None:
        decisions = self.game.decisions
        while True:
            event = self.episode.advance()
            if event.get("over") is not None:
                self.outcome, self.done = result_of(event["over"], self.seat), True
                return None
            view = event["decision"]
            if self.step < self.at:
                self.episode.choose(decisions[self.step]["chosen"])
                self.step += 1
                continue
            if self.step == self.at:
                asked = self.decision
                if (
                    len(view["choices"]) != len(asked["said"])
                    or int(view["player"]) != self.seat
                    or int(view["answer"]) != asked["answer"]
                    or int(view["step"]) != asked["step"]
                ):
                    # Not the decision the game had there: the line is not read.
                    self.strayed = self.done = True
                    return None
                self.episode.choose(self.given)
                self.step += 1
                continue
            if int(view["turn"]) > int(self.decision["turn"]):
                self.outcome = table_of(event["whole"], self.seat, self.game.locations)
                self.done = True
                return None
            self._view = view
            return view

    def answer(self, scores: np.ndarray) -> None:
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
            elif int(row.argmax()) in same:
                self.again = True
        self.episode.choose(int(row.argmax()))
        self.step += 1


def row_of(play: Play, cards: Cards) -> dict[str, Any]:
    """What a line told, as one row of the output."""
    game, decision = play.game, play.decision
    own = game.outcome(play.seat, int(decision["turn"]))
    other = play.outcome
    assert other is not None
    row: dict[str, Any] = {
        "game": game.number,
        "decks": game.setup["decks"],
        "seed": game.setup["seed"],
        "seat": play.seat,
        "at": play.at,
        "turn": decision["turn"],
        "own_turn": decision["own_turn"],
        "phase": decision["phase"],
        "kind": decision["kind"],
        "offers": len(decision["said"]),
        "said": decision["said"][decision["chosen"]],
        "said_chance": decision["chances"][decision["chosen"]],
        "other": decision["said"][play.given],
        "other_chance": decision["chances"][play.given],
        "kept": play.kept,
        "again": play.again,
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
    to ``waiting`` meanwhile is played as well."""
    import torch

    from ygo_training.pool import _called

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
        arrays = environment.batch([view for _, view in asked])
        with torch.no_grad():
            logits, _ = _called(network, arrays, device, None)
        scores = logits.float().cpu().numpy()
        for (run, _), row in zip(asked, scores, strict=True):
            run.answer(row)


def setups_of(
    decks: list[str], against: list[str], games: int, seed: int, seat: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """The games: every pair of a deck and one opposite in turn, a seed each."""
    pairs = [(first, second) for first in decks for second in against]
    return [
        {
            "seed": seed + number,
            "decks": list(pairs[number % len(pairs)]),
            "seats": [dict(seat), dict(seat)],
            "limit": limit,
            "whole": True,
        }
        for number in range(games)
    ]


def lines_of(game: Game, answers: int, every: int) -> list[Play]:
    """The lines to play of a game: at every ``every``-th of its decisions, each of the other
    answers the network was offered, the likeliest ``answers`` of them by its own chances."""
    lines = []
    for at, decision in enumerate(game.decisions):
        if at % every:
            continue
        chosen = decision["chosen"]
        others = [number for number in np.argsort(decision["chances"])[::-1] if number != chosen]
        lines += [Play(game, at, int(number)) for number in others[:answers]]
    return lines


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import CARDS_DATABASE, Environment
    from ygo_training.pool import seat_of
    from ygo_training.rules import Words

    torch.set_num_threads(args.torch_threads)
    model, _ = load_inference_model(args.checkpoint, device=args.device)
    counts: Counter[str] = Counter()
    with Environment(args.root) as environment, args.out.open("w") as out:
        for deck in [*args.decks, *args.against]:
            if deck not in environment.decks:
                raise SystemExit(f"Unknown deck: {deck}")
        words = Words(environment)
        locations = dict(words.of["location"])
        cards = Cards(environment.root / CARDS_DATABASE)
        setups = setups_of(
            args.decks,
            args.against or args.decks,
            args.games,
            args.seed,
            seat_of(model),
            args.limit,
        )
        waiting: deque[Run] = deque(
            Game(number, setup, words, locations)
            for number, setup in enumerate(setups)
            if number % args.of == args.part
        )
        for run in drive(environment, model, args.device, waiting, args.width):
            if isinstance(run, Game):
                counts["games"] += 1
                counts["decisions"] += len(run.decisions)
                lines = lines_of(run, args.answers, args.every)
                counts["examined"] += len({line.at for line in lines})
                waiting.extend(lines)
                continue
            assert isinstance(run, Play)
            if run.strayed:
                counts["strayed"] += 1
            else:
                counts["lines"] += 1
                out.write(json.dumps(row_of(run, cards)) + "\n")
                if args.held and run.again and not run.kept:
                    waiting.append(Play(run.game, run.at, run.given, kept=True))
        out.write(json.dumps({"counts": dict(counts)}) + "\n")
    print(f"{args.out}: {dict(counts)}", flush=True)


def told(rows: list[dict[str, Any]], counts: Counter[str], show: int = 12) -> list[str]:
    """What the lines tell, as the lines of a report."""
    games = max(counts["games"], 1)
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

    def decisions(chosen: list[dict[str, Any]]) -> int:
        return len({(row["game"], row["at"]) for row in chosen})

    report.append("decisions where another answer leaves more, a game (both seats' together):")
    for tier in TIERS:
        better = [row for row in rows if row[tier] == "better"]
        # By the duel's end: the other answer wins this turn, or the network's own loses in it.
        won = [row for row in better if row["ends"][1] == 1.0]
        lost = [row for row in better if row["ends"][0] == 0.0 and row["ends"][1] != 1.0]
        table = [row for row in better if row["ends"] == [None, None]]
        plain = [row for row in table if not row.get("graveyard")]
        report.append(
            f"  {tier:>9}  {decisions(better) / games:6.2f}"
            f"  (a win this turn not taken {decisions(won) / games:.2f}, a loss this turn not"
            f" avoided {decisions(lost) / games:.2f}, by the table {decisions(table) / games:.2f},"
            f" of those with no card of a use in the Graveyard spent {decisions(plain) / games:.2f})"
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
    for tier in ("exact", "cards"):
        wasted: Counter[str] = Counter()
        for row in rows:
            if row[tier] != "better" or row["ends"] != [None, None]:
                continue
            gain = []
            if row["spared"]:
                gain.append("keeps " + ", ".join(row["spared"]))
            if row["theirs_fewer"]:
                gain.append("takes " + ", ".join(row["theirs_fewer"]))
            if row["life"][0]:
                gain.append(f"{row['life'][0]:+} Life Points")
            if row["life"][1]:
                gain.append(f"theirs {row['life'][1]:+}")
            wasted[
                f"{row['said']}  ->  {row['other']}{' (kept)' if row['kept'] else ''}:"
                f" {'; '.join(gain) or 'the same cards, lying better'}"
            ] += 1
        if wasted:
            report.append(f"the commonest, {tier}:")
            report += [f"  {count:4}  {what}" for what, count in wasted.most_common(show)]
    return report


def read(args: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for path in args.files:
        with path.open() as lines:
            for line in lines:
                row = json.loads(line)
                if "counts" in row:
                    counts.update(row["counts"])
                else:
                    rows.append({**row, "game": (str(path), row["game"])})
    print("\n".join(told(rows, counts, args.show)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    played = commands.add_parser("play", help="play the lines and write what each tells")
    played.add_argument("checkpoint", type=Path)
    played.add_argument("--root", type=Path, default=ROOT)
    played.add_argument("--decks", nargs="+", required=True)
    played.add_argument("--against", nargs="+", default=[], help="the decks opposite (--decks)")
    played.add_argument("--games", type=int, default=8)
    played.add_argument("--seed", type=int, default=1)
    played.add_argument("--part", type=int, default=0, help="this process's share of the games")
    played.add_argument("--of", type=int, default=1)
    played.add_argument("--answers", type=int, default=6, help="other answers a decision, at most")
    played.add_argument("--every", type=int, default=1, help="every so many decisions of a game")
    played.add_argument("--held", action="store_true", help="also keep a play given again")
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
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

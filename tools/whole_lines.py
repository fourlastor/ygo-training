"""Whole turns of a network searched as lines, and judged where the unseen cards are dealt again
(experiments/2026-12-28-do-winning-lines-hold.md).

A line is all a seat answers from a turn's first command to the turn's end. For each of TURNS turns,
each from another game a checkpoint plays with itself on the lists of YGO_EXTRA_DECKS:

- lines are drawn from the network's own chances, in the game's own world, beside the turn of its
  first choices;
- the best of them is chosen in worlds where all the seat cannot see is dealt again, by the value two
  turns on, as the screen of tools/network_search.py reads a play;
- the best is chosen a second time in the game's own world, where what follows the turn is drawn:
  what repeating one deal would find;
- the same turn is searched one decision at a time by that screen (its stages, bar and least lead);
- all three are judged beside the turn of first choices in the same fresh worlds, played to the end,
  and the second in its own world too.

In another world a line is followed by what its answers are (`Following`): the kind, the card, the
target; from where it cannot go on the network plays its first choices.

  python tools/whole_lines.py play CHECKPOINT OUT.json [--turns 300] [--shard I --shards N]
  python tools/whole_lines.py report OUT.json...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from network_search import (
    MASK,
    SCREEN,
    SEARCHED,
    UNDEALT,
    decided,
    in_order,
    mean,
    paired,
    result,
    scores_and_values_of,
    setup_of,
    staged,
    world_seed,
)

# The decision kinds of a command (Idle, Battle in native/ygo-model-input/seat/src/view.rs).
COMMANDS = (1, 2)
IDLE = 1
# The first world, or draw, lines are judged in: none they are chosen in.
JUDGED_FROM = 1000
# The chance of winning a turn's first command lies between, by the network's value.
CHANCE = (0.1, 0.9)
# How many answers of a decision the search of one decision plays on, as the screen's.
CANDIDATES = 6
# The screen's stages of worlds, and how many answers beside the first choice its second keeps.
SCREEN_STAGES = (8, 32)
SCREEN_KEPT = 2


# Lines.


def answer_as(arrays: dict[str, np.ndarray], row: int, answer: int) -> tuple[Any, ...]:
    """An answer by what it is: its kind, its card and where that lies, the effect or the number it
    names, and the cards it holds; the same in any world that offers it."""
    held = np.flatnonzero(arrays["action_member_mask"][row, answer])
    members = tuple(
        sorted(
            (
                int(arrays["action_member_card"][row, answer, at]),
                int(arrays["action_member_location"][row, answer, at]),
                int(arrays["action_member_controller"][row, answer, at]),
            )
            for at in held.tolist()
        )
    )
    # value_low, value_high and effect_index (ACTION_SCALARS in ygo_training/schema.py).
    scalars = arrays["action_scalars"][row, answer]
    return (
        int(arrays["action_kind"][row, answer]),
        int(arrays["action_card"][row, answer]),
        int(arrays["action_location"][row, answer]),
        int(arrays["action_controller"][row, answer]),
        round(float(scalars[2]), 4),
        round(float(scalars[3]), 4),
        round(float(scalars[5]), 4),
        members,
    )


def offered_as(
    arrays: dict[str, np.ndarray], row: int, wanted: tuple[Any, ...], scores: np.ndarray
) -> int | None:
    """The answer the decision of `row` offers that is `wanted`, the likeliest of several alike by
    `scores`; none where it offers none."""
    like = np.flatnonzero(
        arrays["action_mask"][row]
        & (arrays["action_kind"][row] == wanted[0])
        & (arrays["action_card"][row] == wanted[1])
    )
    found = [int(at) for at in like if answer_as(arrays, row, int(at)) == wanted]
    return max(found, key=lambda at: float(scores[at])) if found else None


class Following:
    """A line followed in another world: which of its answers comes next, and whether it still goes
    on. A step is (decision kind, answer as `answer_as` tells it)."""

    def __init__(self, line: list[tuple[int, tuple[Any, ...]]]) -> None:
        self.line = line
        self.at = 0
        self.left = False

    def next(self, kind: int, find: Any) -> int | None:
        """The line's answer to a decision of `kind`, `find` telling which answer offered there is
        the one it wants; none where the network is to answer. A command it cannot give ends the
        line. A question between two commands that the line has no like answer to is the network's,
        and the line goes on after it; one the line answered and this world does not ask is
        passed over at the next command."""
        if self.left:
            return None
        if kind not in COMMANDS:
            if self.at < len(self.line) and self.line[self.at][0] == kind:
                answer = find(self.line[self.at][1])
                if answer is not None:
                    self.at += 1
                    return answer
            return None
        after = self.at
        while after < len(self.line) and self.line[after][0] not in COMMANDS:
            after += 1
        if after < len(self.line) and self.line[after][0] == kind:
            answer = find(self.line[after][1])
            if answer is not None:
                self.at = after + 1
                return answer
        self.left = True
        return None


# Plays.


def play_of(
    script: tuple[int, ...] = (),
    line: list[tuple[int, tuple[Any, ...]]] | None = None,
    world: int | None = None,
    dealt_at: int = 0,
    stop: int | None = None,
    draws: int | None = None,
    after: int | None = None,
    told: bool = False,
) -> dict[str, Any]:
    """A play on from a turn's first command. SCRIPT is the answers of both seats from there, given as
    they are; from its end the turn's seat follows LINE where there is one, draws its answers in the
    turn by the seed DRAWS where there is one, and otherwise plays its first choices, as the other
    seat always does in the turn. After the turn both play first choices, or draw by the seed AFTER.
    WORLD is dealt at the DEALT_AT-th decision, none: the game's own. STOP drops the play so many
    turns on: at 1 at the first decision after the turn, at 2 or more at the seat's first there, its
    value the play's result. TOLD keeps the turn's decisions."""
    return {
        "script": script,
        "line": line,
        "world": world,
        "dealt_at": dealt_at,
        "stop": stop,
        "draws": draws,
        "after": after,
        "told": told,
        "steps": [],
        "result": None,
        "undealt": False,
        "followed": None,
    }


def candidates_of(
    arrays: dict[str, np.ndarray], row: int, scores: np.ndarray, count: int
) -> list[int]:
    """The `count` likeliest answers of a decision, alike ones counted once."""
    seen, kept = set(), []
    for at in np.argsort(-scores, kind="stable").tolist():
        if not np.isfinite(scores[at]) or not arrays["action_mask"][row, at]:
            continue
        told = answer_as(arrays, row, at)
        if told in seen:
            continue
        seen.add(told)
        kept.append(at)
        if len(kept) == count:
            break
    return kept


def chances_of(scores: np.ndarray) -> np.ndarray:
    finite = np.isfinite(scores)
    chances = np.zeros(len(scores))
    chances[finite] = np.exp(scores[finite] - scores[finite].max())
    return chances / chances.sum()


class Duel:
    """One of a turn's duels: played again to its first command, saved there, then given the turn's
    plays one after another."""

    __slots__ = ("after", "count", "following", "own", "play", "seen", "step", "turn")

    def __init__(self, turn: dict[str, Any]) -> None:
        self.turn = turn
        self.step = 0
        self.seen = False
        self.play: dict[str, Any] | None = None
        self.count = 0
        self.following: Following | None = None
        self.own: Any = None
        self.after: Any = None


def drive(
    pool: Any,
    network: Any,
    device: str,
    turns: list[dict[str, Any]],
    searcher: Any,
    copies: int,
    stats: Counter,
) -> None:
    """Every turn's plays, asked for by its generator (`searcher(turn)`, which yields lists of plays
    and reads their results where they were made), in COPIES duels a turn."""
    duels = [Duel(turn) for turn in turns for _ in range(copies)]
    for turn in turns:
        turn["gen"] = searcher(turn)
        turn["queue"] = deque(next(turn["gen"]))
        turn["running"] = 0
        turn["idle"] = []
        turn["over"] = False
    first = pool.submit([duel.turn["setup"] for duel in duels])
    going = len(duels)

    def seed_of(turn: dict[str, Any], play: dict[str, Any], engine_answer: int) -> int:
        return world_seed(int(turn["game"]["seed"]), engine_answer, int(play["world"]))

    def opened(duel: Duel) -> tuple[int, int | None]:
        """The next play of a duel at its turn's first command: the answer it gives there and the
        seed of the world dealt before it, none where none is."""
        turn = duel.turn
        play = turn["queue"].popleft()
        turn["running"] += 1
        duel.play, duel.count = play, 1
        duel.following = None if play["line"] is None else Following(play["line"])
        seed = int(turn["game"]["seed"])
        duel.own = duel.after = None
        if play["draws"] is not None:
            duel.own = np.random.default_rng(world_seed(seed, turn["engine_answer"], play["draws"]))
        if play["after"] is not None:
            duel.after = np.random.default_rng(
                world_seed(seed, turn["engine_answer"] + 1, play["after"])
            )
        stats["plays"] += 1
        if play["script"]:
            answer = int(play["script"][0])
        else:
            answer = answered(duel, turn["arrays"], 0, turn["scores"], own=True, within=True)
        if play["told"]:
            tell(
                duel, turn["arrays"], 0, turn["scores"], answer, own=True, at=turn["engine_answer"]
            )
        dealt = play["world"] is not None and play["dealt_at"] == 0
        return answer, seed_of(turn, play, turn["engine_answer"]) if dealt else None

    def answered(
        duel: Duel,
        arrays: dict[str, np.ndarray],
        row: int,
        scores: np.ndarray,
        own: bool,
        within: bool,
    ) -> int:
        """The answer a play gives past its script."""
        if within and own:
            if duel.following is not None:
                found = duel.following.next(
                    int(arrays["decision_kind"][row]),
                    lambda wanted: offered_as(arrays, row, wanted, scores),
                )
                if found is not None:
                    return found
            drawing = duel.own
        else:
            drawing = None if within else duel.after
        if drawing is None:
            return int(scores.argmax())
        return int((scores + drawing.gumbel(size=len(scores))).argmax())

    def tell(
        duel: Duel,
        arrays: dict[str, np.ndarray],
        row: int,
        scores: np.ndarray,
        answer: int,
        own: bool,
        at: int,
    ) -> None:
        kind = int(arrays["decision_kind"][row])
        step: dict[str, Any] = {"own": own, "answer": answer, "kind": kind}
        if own:
            chances = chances_of(scores)
            step["as"] = answer_as(arrays, row, answer)
            step["chance"] = float(chances[answer])
            step["first"] = int(scores.argmax())
            # The first decision of its transaction (`step` of SCALARS), of a kind the screen
            # searches: what the search of one decision at a time plays on.
            if kind in SEARCHED and round(float(arrays["scalars"][row, -1]) * 100) == 0:
                step["engine_answer"] = at
                step["candidates"] = candidates_of(arrays, row, scores, CANDIDATES)
        duel.play["steps"].append(step)

    def closed(duel: Duel, told: float | None) -> None:
        play = duel.play
        play["result"] = told
        if duel.following is not None:
            play["followed"] = duel.following.at / max(1, len(duel.following.line))
        duel.play = None
        duel.turn["running"] -= 1
        duel.turn["idle"].append(duel)

    def number(duel: Duel) -> int:
        return first + order[id(duel)]

    order = {id(duel): at for at, duel in enumerate(duels)}

    def go_on(turn: dict[str, Any]) -> int:
        """A turn's idle duels given its next plays; how many were let go, its last being made."""
        while True:
            while turn["queue"] and turn["idle"]:
                duel = turn["idle"].pop()
                answer, seed = opened(duel)
                pool.resume(number(duel), answer, seed)
            if turn["queue"] or turn["running"]:
                return 0
            if turn["over"]:
                return 0
            try:
                turn["queue"].extend(next(turn["gen"]))
            except StopIteration:
                turn["over"] = True
                gone = turn["idle"]
                for duel in gone:
                    pool.release(number(duel))
                turn["idle"] = []
                return len(gone)

    round_ = pool.step([])
    told_at = time.perf_counter()
    began = told_at
    while True:
        touched: list[dict[str, Any]] = []
        for over in round_.finished:
            duel = duels[int(over["duel"]) - first]
            if not over.get("parked"):
                if duel.play is not None or not duel.seen:
                    raise SystemExit(f"a duel of {duel.turn['name']} ended before its turn came")
                continue
            failure = str(over.get("failure") or "")
            if failure:
                stats["failed"] += 1
                stats["undealt"] += int(failure.startswith(UNDEALT))
                duel.play["undealt"] = failure.startswith(UNDEALT)
            closed(duel, result(over, int(duel.turn["game"]["learner_player"])))
            touched.append(duel.turn)
        rows = len(round_)
        arrays = round_.arrays
        chosen = np.zeros(rows, dtype=np.uint32)
        asked: list[int] = []
        numbers = round_.duel.tolist() if rows else []
        for row, duel_number in enumerate(numbers):
            duel = duels[duel_number - first]
            if duel.play is None:
                if duel.step < duel.turn["cut"]:
                    chosen[row] = duel.turn["answers"][duel.step]
                    duel.step += 1
                    stats["replayed"] += 1
                    continue
            elif duel.count < len(duel.play["script"]) and not duel.play["told"]:
                play = duel.play
                if play["world"] is not None and play["dealt_at"] == duel.count:
                    pool.deal(duel_number, seed_of(duel.turn, play, int(round_.answer[row])))
                chosen[row] = play["script"][duel.count]
                duel.count += 1
                continue
            asked.append(row)
        if asked:
            at = np.asarray(asked, dtype=np.int64)
            scores, worth = scores_and_values_of(network, arrays, at, device)
            stats["decisions"] += len(asked)
            turn_numbers = np.rint(arrays["scalars"][at, 2] * 100).astype(np.int64).tolist()
            for place, row in enumerate(asked):
                duel_number = numbers[row]
                duel = duels[duel_number - first]
                turn = duel.turn
                mine = scores[place]
                if duel.play is None:
                    # Come to its turn's first command: saved, and its first play begun there.
                    if (
                        int(round_.answer[row]) != turn["engine_answer"]
                        or int(arrays["decision_kind"][row]) != IDLE
                    ):
                        raise SystemExit(f"{turn['name']} played again to another decision")
                    if "arrays" not in turn:
                        turn["arrays"] = {
                            name: array[row : row + 1].copy() for name, array in arrays.items()
                        }
                        turn["scores"] = mine.copy()
                    duel.seen = True
                    pool.save(duel_number)
                    if not turn["queue"]:
                        raise SystemExit("a turn's first plays are fewer than its duels")
                    answer, seed = opened(duel)
                    if seed is not None:
                        pool.deal(duel_number, seed)
                    chosen[row] = answer
                    continue
                play = duel.play
                own = int(round_.player[row]) == int(turn["game"]["learner_player"])
                ahead = turn_numbers[place] - turn["turn"]
                stop = play["stop"]
                if stop is not None and ahead >= stop and (own or stop == 1):
                    pool.stop(duel_number)
                    closed(duel, (float(worth[place]) + 1) / 2)
                    stats["stopped"] += 1
                    touched.append(turn)
                    continue
                if play["world"] is not None and play["dealt_at"] == duel.count:
                    pool.deal(duel_number, seed_of(turn, play, int(round_.answer[row])))
                if duel.count < len(play["script"]):
                    answer = int(play["script"][duel.count])
                else:
                    answer = answered(duel, arrays, row, mine, own, ahead == 0)
                if play["told"] and ahead == 0:
                    tell(duel, arrays, row, mine, answer, own, int(round_.answer[row]))
                chosen[row] = answer
                duel.count += 1
        for turn in touched:
            going -= go_on(turn)
        if not rows and not touched:
            if going:
                raise SystemExit(f"{going} duels neither ended nor asked")
            break
        round_ = pool.step(chosen)
        if time.perf_counter() - told_at >= 120:
            told_at = time.perf_counter()
            done = sum(turn["over"] for turn in turns)
            print(
                f"{done} of {len(turns)} turns, {stats['plays']} plays, {stats['decisions']} decisions, "
                f"{(told_at - began) / 60:.0f} min",
                flush=True,
            )


# The search of a turn.


def distinct(found: list[dict[str, Any]], count: int, beside: list[Any]) -> list[dict[str, Any]]:
    """The first `count` drawn turns unlike each other and unlike BESIDE."""
    seen, kept = {tuple(beside)}, []
    for play in found:
        line = line_of(play["steps"])
        if tuple(line) in seen:
            continue
        seen.add(tuple(line))
        kept.append(play)
        if len(kept) == count:
            break
    return kept


def line_of(steps: list[dict[str, Any]]) -> list[tuple[int, tuple[Any, ...]]]:
    return [(step["kind"], step["as"]) for step in steps if step["own"]]


def raw_of(steps: list[dict[str, Any]]) -> tuple[int, ...]:
    return tuple(step["answer"] for step in steps)


def chosen_of(
    makes: list[Any], stages: tuple[int, int], kept: int, tried: list[list[float | None]]
) -> Iterator[Any]:
    """The best of MAKES, each a function that makes a play in a world: all in the first stage's
    worlds, the KEPT best and the first of them in the second's; the most by its mean over both,
    the first of them (the turn of first choices) where none did better. TRIED is given each one's
    results. A generator of plays, its return the place of the best."""
    first, more = stages
    plays = [[make(world) for world in range(first)] for make in makes]
    yield [play for of_one in plays for play in of_one]
    for of_one in plays:
        tried.append([play["result"] for play in of_one])
    order = sorted(range(1, len(makes)), key=lambda at: -(mean(tried[at]) or 0.0))[:kept]
    again = {at: [makes[at](first + world) for world in range(more)] for at in [0, *order]}
    yield [play for of_one in again.values() for play in of_one]
    for at, of_one in again.items():
        tried[at] += [play["result"] for play in of_one]
    return max([0, *order], key=lambda at: (mean(tried[at]) or 0.0, -at))


def one_at_a_time(
    turn: dict[str, Any], begun: dict[str, Any], kept: dict[str, Any]
) -> Iterator[Any]:
    """The turn searched one decision at a time, as the screen of tools/network_search.py searches a
    game: at each command, chain window and yes or no in its order the likeliest answers played on in
    worlds dealt there, the value two turns on; another taken where it leads the first choice by the
    screen's bar and least lead, and the turn played on by first choices from there."""
    turns_on, z, least = SCREEN
    trace, place = begun, 0
    kept.update(searched=0, plays=0, changes=[])
    last = -1
    while True:
        steps = trace["steps"]
        while place < len(steps) and len(steps[place].get("candidates", ())) < 2:
            place += 1
        if place == len(steps):
            break
        step = steps[place]
        raw = raw_of(steps[:place])
        listed = [step["first"], *(at for at in step["candidates"] if at != step["first"])]
        results: dict[int, dict[int, float | None]] = {answer: {} for answer in listed}
        played, done = listed, 0
        for total in SCREEN_STAGES:
            made = {
                (answer, world): play_of(
                    script=(*raw, answer), world=world, dealt_at=place, stop=turns_on
                )
                for answer in played
                for world in range(done, total)
            }
            yield list(made.values())
            kept["plays"] += len(made)
            for (answer, world), play in made.items():
                results[answer][world] = play["result"]
            done = total
            if total != SCREEN_STAGES[-1]:
                ordered = {answer: in_order(results[answer], done) for answer in played}
                going = staged(ordered, step["first"], SCREEN_KEPT)
                if not going:
                    played = [step["first"]]
                    break
                played = going
        ordered = {answer: in_order(results[answer], done) for answer in played}
        answer, lead = decided(ordered, step["first"], z)
        kept["searched"] += 1
        if lead < least:
            answer = step["first"]
        if answer != step["first"]:
            again = play_of(script=(*raw, answer), stop=1, told=True)
            yield [again]
            trace = again
            last = place
            kept["changes"].append({"at": place, "kind": step["kind"], "lead": lead})
        place += 1
    # What it changed, and what led there: after its last change the turn is first choices.
    kept["line"] = line_of(trace["steps"][: last + 1])


def searched(turn: dict[str, Any], args: argparse.Namespace) -> Iterator[Any]:
    """A turn's whole search, a generator of plays (`drive`); what it found kept in `turn["found"]`."""
    found = turn["found"] = {}
    begun = play_of(stop=1, told=True)
    drawn = [play_of(stop=1, told=True, draws=draw) for draw in range(args.draws)]
    # The game itself, played on from here by first choices in its own world: it ends as it did.
    itself = play_of()
    yield [begun, itself, *drawn]
    found["as_it_was"] = itself["result"] == turn["won"]
    own = line_of(begun["steps"])
    lines = distinct(drawn, args.lines, own)
    found["first"] = own
    found["first_chance"] = math.prod(step["chance"] for step in begun["steps"] if step["own"])
    found["distinct"] = len({tuple(line_of(play["steps"])) for play in drawn})
    made = [line_of(play["steps"]) for play in lines]
    raws = [raw_of(play["steps"]) for play in lines]
    stages = (args.stages[0], args.stages[1])

    def anew(line: Any, stop: int | None) -> Any:
        return lambda world: play_of(line=line, world=world, stop=stop)

    def here(raw: tuple[int, ...], stop: int | None) -> Any:
        return lambda draw: play_of(script=raw, after=draw, stop=stop)

    turns_on = SCREEN[0]
    in_worlds: list[list[float | None]] = []
    best = yield from chosen_of(
        [anew(line, turns_on) for line in [None, *made]], stages, args.kept, in_worlds
    )
    on_deal: list[list[float | None]] = []
    raw_first = raw_of(begun["steps"])
    best_here = yield from chosen_of(
        [here(raw, turns_on) for raw in [raw_first, *raws]], stages, args.kept, on_deal
    )
    single: dict[str, Any] = {}
    yield from one_at_a_time(turn, begun, single)

    # Judged: every one in the same fresh worlds, to the end; the deal's own in its world as well.
    judged = range(JUDGED_FROM, JUDGED_FROM + args.judge)
    picks: dict[str, Any] = {"first": None}
    if best:
        picks["whole"] = made[best - 1]
    if best_here:
        picks["deal"] = made[best_here - 1]
    if single["changes"]:
        picks["single"] = single["line"]
    fresh = {
        name: [play_of(line=line, world=world) for world in judged] for name, line in picks.items()
    }
    there = {"first": [play_of(script=raw_first, after=draw) for draw in judged]}
    if best_here:
        there["deal"] = [play_of(script=raws[best_here - 1], after=draw) for draw in judged]
    yield [play for plays in (*fresh.values(), *there.values()) for play in plays]
    found["judged"] = {name: [play["result"] for play in plays] for name, plays in fresh.items()}
    found["followed"] = {
        name: [play["followed"] for play in plays]
        for name, plays in fresh.items()
        if name != "first"
    }
    found["judged_there"] = {
        name: [play["result"] for play in plays] for name, plays in there.items()
    }
    found["single"] = single
    found["best"], found["best_here"] = best, best_here
    found["lines"] = [
        {
            "line": line,
            "chance": math.prod(step["chance"] for step in play["steps"] if step["own"]),
            "chances": [step["chance"] for step in play["steps"] if step["own"]],
            "in_worlds": in_worlds[at + 1],
            "on_deal": on_deal[at + 1],
        }
        for at, (line, play) in enumerate(zip(made, lines, strict=True))
    ]
    found["first_in_worlds"], found["first_on_deal"] = in_worlds[0], on_deal[0]


# The turns.


def games_of(names: list[str], count: int, seed: int) -> list[dict[str, Any]]:
    """COUNT games between lists drawn at random, the searching seat first in every other one."""
    rng = np.random.default_rng(seed)
    games = []
    for index in range(count):
        own, other = (names[int(at)] for at in rng.integers(len(names), size=2))
        games.append(
            {
                "index": index,
                "learner": own,
                "opponent": other,
                "learner_player": index % 2,
                "seed": int(rng.integers(1 << 62)) & MASK,
            }
        )
    return games


def turns_of(
    pool: Any, network: Any, device: str, games: list[dict[str, Any]], views: Any, seed: int
) -> list[dict[str, Any]]:
    """A turn of each game, played by the network with itself at first choices: one drawn from those
    whose first Main Phase command its value gives a chance within CHANCE."""
    setups = [setup_of(game["learner"], game, 4096, views) for game in games]
    first = pool.submit(setups)
    kept: list[dict[str, Any]] = [
        {"answers": [], "turns": [], "seen": set(), "over": None} for _ in games
    ]
    left = len(games)
    chosen: Any = []
    while left:
        round_ = pool.step(chosen)
        for over in round_.finished:
            kept[int(over["duel"]) - first]["over"] = over
            left -= 1
        rows = len(round_)
        if not rows:
            chosen = []
            continue
        scores, worth = scores_and_values_of(network, round_.arrays, np.arange(rows), device)
        chosen = scores.argmax(-1).astype(np.uint32)
        scalars = round_.arrays["scalars"]
        for row, number in enumerate(round_.duel.tolist()):
            game = kept[number - first]
            seat = int(games[number - first]["learner_player"])
            if (
                int(round_.player[row]) == seat
                and int(round_.arrays["decision_kind"][row]) == IDLE
                and scalars[row, 8] > 0.5
            ):
                turn = round(float(scalars[row, 2]) * 100)
                chance = (float(worth[row]) + 1) / 2
                if turn not in game["seen"]:
                    game["seen"].add(turn)
                    if CHANCE[0] <= chance <= CHANCE[1]:
                        game["turns"].append(
                            {
                                "cut": len(game["answers"]),
                                "engine_answer": int(round_.answer[row]),
                                "turn": turn,
                                "chance": chance,
                            }
                        )
            game["answers"].append(int(chosen[row]))
    rng = np.random.default_rng(seed + 1)
    turns = []
    for game, setup, played in zip(games, setups, kept, strict=True):
        drawn = float(rng.random())
        if not played["turns"] or played["over"].get("failure"):
            continue
        turn = played["turns"][int(drawn * len(played["turns"]))]
        turns.append(
            {
                "name": f"game {game['index']}, turn {turn['turn']}",
                "game": game,
                "setup": setup,
                "answers": played["answers"][: turn["cut"]],
                "won": result(played["over"], int(game["learner_player"])),
                **turn,
            }
        )
    return turns


def play(args: argparse.Namespace) -> None:
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, views_of

    folders = [Path(name) for name in os.environ.get("YGO_EXTRA_DECKS", "").split(":") if name]
    names = sorted(file.stem for folder in folders for file in folder.glob("*.ydk"))
    if not names:
        raise SystemExit("YGO_EXTRA_DECKS names no lists to play")
    # More games than turns: a few have no turn within CHANCE.
    games = games_of(names, math.ceil(args.turns * 1.2) + 2, args.seed)
    model = load_inference_model(args.checkpoint, device=args.device)[0].eval()
    views = views_of(model, model)
    if "full" in views:
        raise SystemExit(
            "a network shown all a player can tell names its cards otherwise: not read here"
        )
    began = time.perf_counter()
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        turns = turns_of(pool, model, args.device, games, views, args.seed)[: args.turns]
    turns = turns[args.shard :: args.shards]
    print(f"{len(turns)} turns after {time.perf_counter() - began:.0f} s", flush=True)
    stats: Counter = Counter()
    slots = math.ceil(len(turns) * args.copies / args.threads)
    with DuelPool(ROOT, threads=args.threads, slots=slots) as pool:
        drive(
            pool, model, args.device, turns, lambda turn: searched(turn, args), args.copies, stats
        )
        stats["failures_told"] = len(pool.failed())
    seconds = time.perf_counter() - began
    found = {
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "shard": args.shard,
        "shards": args.shards,
        "draws": args.draws,
        "lines": args.lines,
        "stages": list(args.stages),
        "kept": args.kept,
        "judge": args.judge,
        "seconds": seconds,
        "played": dict(stats),
        "turns": [
            {
                **{key: turn[key] for key in ("name", "game", "cut", "turn", "chance", "won")},
                **turn["found"],
            }
            for turn in turns
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    part = args.output.with_suffix(".part")
    part.write_text(json.dumps(found) + "\n", encoding="utf8")
    part.replace(args.output)
    print(f"{dict(stats)} in {seconds / 60:.1f} min", flush=True)


# The report.


def lead_of(turn: dict[str, Any], name: str, where: str = "judged") -> float | None:
    """What a turn's pick won over its first choices in the same worlds, in points; 0 where it picked
    the first choices, none where a world of it could not be dealt."""
    judged = turn[where]
    if name not in judged:
        return 0.0
    lead, _, count = paired(judged[name], judged["first"])
    return 100 * lead if count else None


def spread(values: list[float]) -> tuple[float, float]:
    count = len(values)
    centre = sum(values) / count
    if count < 2:
        return centre, math.inf
    return centre, math.sqrt(sum((value - centre) ** 2 for value in values) / (count - 1) / count)


def verdict(whole: float, single: float, error: float) -> str:
    """The first reading of the record: whole lines against single decisions."""
    if whole >= 1.5 * single and whole - single >= 2 * error and whole > 0:
        return "whole lines find more"
    if whole < 1.1 * single or whole <= 0:
        return "no more"
    return "perhaps"


def report(files: list[Path]) -> str:
    runs = [json.loads(file.read_text(encoding="utf8")) for file in files]
    turns = [turn for run in runs for turn in run["turns"]]
    kept = [
        turn
        for turn in turns
        if all(lead_of(turn, name) is not None for name in ("whole", "deal", "single"))
    ]
    plays = sum(run["played"]["plays"] for run in runs)
    said = [
        f"{len(kept)} turns ({len(turns) - len(kept)} left out: no world could be dealt), {plays:,} plays, "
        + f"{sum(run['seconds'] for run in runs) / 3600:.1f} h of a process",
    ]
    strayed = sum(not turn["as_it_was"] for turn in turns)
    if strayed:
        said.append(
            f"NOT TO BE READ: {strayed} games played on from their turn did not end as they did"
        )
    first = [100 * (mean(turn["judged"]["first"]) or 0.0) for turn in kept]
    said.append(f"The turns of first choices win {spread(first)[0]:.1f}% in fresh worlds")
    leads = {name: [lead_of(turn, name) for turn in kept] for name in ("whole", "single", "deal")}
    for name, words in (
        ("whole", "the best line chosen in worlds dealt again"),
        ("single", "the turn searched one decision at a time"),
        ("deal", "the best line of the very deal"),
    ):
        centre, error = spread(leads[name])
        others = sum(name in turn["judged"] for turn in kept)
        said.append(
            f"{centre:+6.2f} ± {error:.2f} points, {words} (another turn at {others} of {len(kept)})"
        )
    gaps = [a - b for a, b in zip(leads["whole"], leads["single"], strict=True)]
    gap, error = spread(gaps)
    whole, single = spread(leads["whole"])[0], spread(leads["single"])[0]
    said.append(
        f"{gap:+6.2f} ± {error:.2f}, whole lines less single decisions: {verdict(whole, single, error)}"
    )
    used = spread([float(turn["single"]["plays"]) for turn in kept])[0]
    given = spread(
        [
            float(
                sum(len(line["in_worlds"]) for line in turn["lines"]) + len(turn["first_in_worlds"])
            )
            for turn in kept
        ]
    )[0]
    said.append(
        f"Plays a turn to choose: whole lines {given:.0f}, single decisions {used:.0f} over "
        f"{spread([float(turn['single']['searched']) for turn in kept])[0]:.1f} decisions; "
        f"{spread([float(len(turn['lines'])) for turn in kept])[0]:.0f} lines a turn of "
        f"{spread([float(turn['distinct']) for turn in kept])[0]:.0f} unlike each other drawn"
    )
    there = [lead_of(turn, "deal", "judged_there") for turn in kept]
    at_home, home_error = spread([lead for lead in there if lead is not None])
    share = spread(leads["deal"])[0] / at_home if at_home > 0 else math.nan
    said.append(
        f"The very deal's best line leads by {at_home:.2f} ± {home_error:.2f} there; {share:.2f} of it is left in "
        f"fresh worlds: {'the lines hold' if share >= 0.5 else 'luck' if share <= 0.25 else 'between the marks'}"
    )
    for name in ("whole", "single", "deal"):
        followed = [
            part for turn in kept if name in turn["followed"] for part in turn["followed"][name]
        ]
        if followed:
            said.append(
                f"  {name}: {100 * sum(followed) / len(followed):.0f}% of a line's answers given in a fresh world"
            )
    large = [turn for turn, lead in zip(kept, leads["whole"], strict=True) if lead >= 20]
    said.append(f"{len(large)} turns whose line leads by 20 points or more in fresh worlds")
    return "\n".join(said)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    playing = commands.add_parser("play")
    playing.add_argument("checkpoint", type=Path)
    playing.add_argument("output", type=Path)
    playing.add_argument("--turns", type=int, default=300)
    playing.add_argument(
        "--draws", type=int, default=128, help="the turns drawn, for LINES unlike each other"
    )
    playing.add_argument("--lines", type=int, default=64)
    playing.add_argument(
        "--stages", type=int, nargs=2, default=[6, 24], help="the worlds a line is chosen in"
    )
    playing.add_argument("--kept", type=int, default=8, help="the lines the second stage keeps")
    playing.add_argument("--judge", type=int, default=64)
    playing.add_argument("--seed", type=int, default=2028)
    playing.add_argument(
        "--copies", type=int, default=8, help="the duels a turn's plays are shared among"
    )
    playing.add_argument("--threads", type=int, default=8)
    playing.add_argument("--slots", type=int, default=64)
    playing.add_argument("--shard", type=int, default=0)
    playing.add_argument("--shards", type=int, default=1)
    playing.add_argument("--device", default="cuda")
    reporting = commands.add_parser("report")
    reporting.add_argument("found", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "report":
        print(report(args.found))
        return
    if args.draws + 2 < args.copies:
        raise SystemExit("a turn's first plays are its draws: as many as COPIES, but for two")
    play(args)


if __name__ == "__main__":
    main()

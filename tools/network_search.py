"""A search with the network as its judge (experiments/2026-11-29-network-search.md).

    .venv/bin/python tools/network_search.py play OUT.json --checkpoint CHECKPOINT \\
        --opponent OPPONENT (--suite SUITE [--case NAME] [--per-opponent 1] [--games N] \\
        | --lists FOLDER --games N | --follow GAMES.json) \\
        [--compare OTHER] [--pilot [DECK]] [--candidates 6] [--stages 8 32] [--judge 32] [--kept 2] \\
        [--z 1.645] [--most N] [--withhold MOMENT ...] [--horizons H ... [--to-the-end]] \\
        [--screen [TURNS BAR LEAST]] [--copies 8] \\
        [--threads 24] [--slots 256] [--shards 3] [--device cuda] [--records RECORDS.jsonl]
    .venv/bin/python tools/network_search.py report OUT.json [--measured MEASURE.json]
    .venv/bin/python tools/network_search.py story OUT.json --game INDEX --to DIRECTORY \
        [--records RECORDS.jsonl]
    .venv/bin/python tools/network_search.py decide SHORT.json LONG.json

`play` takes, of the suite's case (its primary unless CASE names another, one played against
a checkpoint), PER_OPPONENT games against each opponent deck, on the deals a measure of the
suite plays them on (seed 2012; the first GAMES of them with --games), CHECKPOINT in the
learner's seat and OPPONENT held in the other, both at their first choice: once so, the plain
games, and once with CHECKPOINT's seat searched (at most MOST of its decisions a game with
--most). With LISTS in place of a suite, GAMES games among the lists of FOLDER (its `.ydk`
files, which YGO_EXTRA_DECKS must name), each seat on any of them alike: ordered pairs of them,
the learner's list first, drawn as training's duels against itself draw them from every pair
(`allocate_balanced_pairs`, `train --self-play-pairs all`) by the seed, the learner's seat in
turn from the first, each game on its deal (the seed and 10,000 a game after it).

At each Main or Battle Phase command, chain window and yes-or-no question of its seat, the
first decision of its transaction, with two answers or more (copies of a card counted once),
its CANDIDATES likeliest answers are each played on from there in worlds dealt again from what
its seat cannot see (`Episode::deal` in crates/ygo-env: the order of its own Deck, the other
player's Deck, hand, Set Spells and Traps and the Set monsters it does not know, and the
engine's chance), CHECKPOINT then answering its seat and OPPONENT the other, both at their
first choice. Every answer is played in the same worlds. STAGES counts worlds in all: the first
number for every answer, the next for the first choice and the KEPT others that did best so
far, of those that did better than it (none where none did). The first choice is left only for
an answer whose result over the same worlds leads it by Z standard errors, the one that leads
most; a won game counts 1, a lost one 0, a draw or one the limit stops a half. Where it is left,
the answer taken and the first choice are played again in JUDGE worlds the stages never dealt:
the answer's lead there, judged in fresh worlds, is what the search found at the decision (the
worlds that chose an answer flatter it). A decision where a card is banished face-down unknown
to the seat is not searched: a world leaves it where it is. A game played on from a decision
that the engine stops counts in no world. With COMPARE, the first choice of that checkpoint at
each searched decision is kept beside it. With WITHHOLD (draw, standby, main-end, battle-start,
battle-end, end), the learner's seat passes the chain windows of those moments without asking, in
the plain games, the searched ones and every game played on (`SeatSetup::chain_withhold` in
crates/ygo-env): they are never searched.

With PILOT, the learner's seat is played by its deck's pilot, or by DECK's with the learner's
list (one of YGO_EXTRA_DECKS), in the plain games and in the searched ones, and it is the pilot's
play that is searched: its answer stands in the first choice's place, beside CHECKPOINT's
likeliest, and every answer is played on from by CHECKPOINT in that seat, as when its own play is
searched. What a search finds in a pilot's games and in CHECKPOINT's on the same deals is so told
by one judge.

With FOLLOW in place of a suite, the games of a file, played before by any player
(experiments/2026-12-28-does-another-player-know-better.md): a list of games, each its `index`,
`learner`, `opponent`, `learner_player` and `seed`, with every answer of both seats in order
(`answers`) and the `digest` it came to, which it must come to again before it is searched. The
answer given stands in the first choice's place, beside CHECKPOINT's likeliest, as a pilot's does,
and the game goes on as it was played, whatever the search would take: every decision searched is
one its player came to. A game without `answers` is followed as CHECKPOINT and OPPONENT play it at
their first choices, so that the two are searched alike.

With HORIZONS, beside the search, the screens a value would make in its place
(experiments/2026-12-12-value-screen.md). Every play keeps, for each horizon H, the value
CHECKPOINT's network gives its seat at the seat's first decision of a turn H or more after the
searched decision's (from its view; 1 won, -1 lost) and how many decisions the play took to get
there; a play that ends first keeps its end instead (a win 1, a loss -1, a draw or the limit 0).
A horizon's screen makes the search's stages and takes its answer by its rules with those values
in place of the results: the answers it plays on in a later stage are played there too, and
where it leaves the first choice, its answer is judged in the search's fresh worlds beside the
first choice. A play made for the screens alone goes as far as the furthest horizon a screen
reads it at, and is dropped there (`Pool::stop`; with --to-the-end, as
the check of 2026-12-13 played them, to the game's end): it keeps its values and no result
(STOPPED). The search's own answers, results and judgement are those it makes without them; the
game goes on with its answer.

With SCREEN, the search is made by a value's screen alone: where it names none, the one agreed on
2026-12-14 (SCREEN: the value two turns on, a bar of 3.09 standard errors and a lead of 2 points
of chance or more; experiments/2026-12-12-value-screen.md). Its stages are the screen of TURNS
turns on's, every play of theirs dropped at the horizon, or at its end where it ends first; its
answer leaves the first choice where it leads it by BAR standard errors and by LEAST points of
chance or more (the most leading of those over the bar), and is judged beside it in JUDGE fresh
worlds played to the end, as the search's is. Its plays keep what HORIZONS keeps of them for its
one horizon, and the game goes on with its answer.

RECORDS (beside OUT.json, OUT.records.jsonl, where not given) keeps each game's two duels, a game
a line in the suite's order, as the policies' bench keeps a search's row: the searched duel
(`search`), played again once searched from its deal and its answers, both seats', and kept
where it comes to the digest the search came to, and the plain one (`baseline`), with their
winners, turns and digests and the searched duel's answers. Two searches of one suite and case
keep the same deals on the same lines. `policy-bench replay --input RECORDS --duel LINE --which
search|baseline` tells one, nothing hidden; `story` tells both duels of a game and its searched
decisions.

The searched games are played at once, each in COPIES duels alike, and each searches its own
decisions one after another, a stage's plays shared out among its duels: a duel saves the decision
(`Pool::save` in crates/ygo-env), plays an answer on from it in a world, goes back to it and plays
the next (`Pool::resume`); none is played again from the deal. A game's results are its own,
whatever else is played beside it and however many duels play it. The games are shared out among
SHARDS processes, each with its share of THREADS, and their outputs put together as one search's:
one process's main thread, which packs, copies and passes the rounds through the networks, is what
a search waits on, its pool's threads idle most of the time. On the development machine, three
processes searched twice as many decisions as one in the same time (21,246 decisions a second
against 10,680, of the same games, on 12 threads), their threads then busy all the time.

`report` tells the searched games' rate against the plain games', game by game; how often the
search left the first choice, for answers of which chance and of which kind; the leads judged in
fresh worlds, summed game by game (the gain of the searched play over the first choice's is the
sum, along its games, of the leads of the answers it took), by the chance of the answer taken
and by the kind of decision; every other answer's lead over the first choice in the first
worlds, by its chance; with COMPARE, how often the answer it took is the other checkpoint's
first choice; and with MEASURE, the suite's measure of CHECKPOINT (`evaluate-suite` with these
deals), how many plain games ended as there. `decide` reads the record's rules on a short
champion's search (SHORT) and a long one's (LONG).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, deque
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ygo_training.edopro_review import alike

# The decisions searched, in the environment's vocabulary (decision_kind in
# native/ygo-model-input/seat/src/view.rs): a Main or a Battle Phase command, a chain window and
# a yes-or-no question.
SEARCHED = {1: "Idle", 2: "Battle", 3: "Chain", 4: "YesNo"}
# Where a view has a card banished; one whose code it shows as 0 is hidden from the seat.
BANISHED = 6
# The pool's groups: each game is played in one, all its duels with it, one group's decisions passed
# through the network while the other's duels are played on.
GROUPS = 2
MASK = 0xFFFF_FFFF_FFFF_FFFF
# The world of a game played on from a decision with nothing dealt again: the game's own.
ACTUAL = None
# The chances an answer that left the first choice is told by.
BINS = (0.01, 0.05, 0.2, 0.5)
# Where a search's time goes, kept as it plays (`spent`): the network's passes, and each round of
# the pool's (`Round.seconds`: the slowest thread's stepping, the batch packed, its copy here and
# the wait for the threads), by its group and how many decisions it held.
SPENT: Counter = Counter()
# The rounds told apart by how many decisions they hold: under each of these.
ROUND_SIZES = (64, 256, 1024, 4096)


def world_seed(seed: int, answer: int, world: int) -> int:
    """The seed of the world `world` of the decision at the engine's answer `answer` of the
    game dealt by `seed`: the same for every answer played on from it."""
    mixed = (
        (seed * 0x9E37_79B9_7F4A_7C15)
        ^ ((answer + 1) * 0xD1B5_4A32_D192_ED03)
        ^ ((world + 1) * 0x94D0_49BB_1331_11EB)
    )
    return mixed & MASK


# How the failure of a world that could not be dealt begins (`Episode::deal`).
UNDEALT = "a world cannot be dealt"
# The result of a play made for a search's screens alone, dropped at the furthest horizon one
# reads it at (`searching_screened`), or of a play of a search by a screen alone
# (`searching_by_screen`): it has its values there, and no end.
STOPPED = "stopped"
# The screen a search is made by alone where --screen names none, agreed on 2026-12-14
# (experiments/2026-12-12-value-screen.md): the value two turns on, a bar of 3.09 standard errors
# (one-sided 0.1%) and a lead of 2 points of chance or more.
SCREEN = (2, 3.09, 0.02)


def result(over: dict[str, Any], seat: int) -> float | None:
    """How a game ended for `seat`: 1 won, 0 lost, a half drawn or stopped by the limit; None
    where the engine stopped it (a world that could not be dealt among the reasons)."""
    if over.get("failure") is not None:
        return None
    winner = over.get("winner")
    if winner is None or int(winner) == 2:
        return 0.5
    return 1.0 if int(winner) == seat else 0.0


def candidates(
    view: dict[str, Any], scores: np.ndarray, count: int, given: int | None = None
) -> list[int]:
    """The `count` likeliest answers of a decision by the network's scores, copies of one card
    alike counted once (the likelier kept), the first choice first. With GIVEN, the answer given
    there whatever its score, it is the first of them."""
    offered = len(view["choices"])
    order = sorted(range(offered), key=lambda index: -float(scores[index]))
    if given is not None:
        order.remove(given)
        order.insert(0, given)
    kept: list[int] = []
    for index in order:
        if not np.isfinite(scores[index]):
            continue
        if any(alike(view, index, other) for other in kept):
            continue
        kept.append(index)
        if len(kept) == count:
            break
    return kept


def searchable(view: dict[str, Any], kind: int) -> bool:
    """A Main or Battle Phase command, a chain window or a yes-or-no question, the first decision
    of its transaction, where no card is banished face-down unknown to the seat."""
    if kind not in SEARCHED or int(view["step"]) != 0:
        return False
    return not any(
        int(card["location"]) == BANISHED and int(card["code"]) == 0 for card in view["cards"]
    )


def in_order(found: dict[int, float | None], worlds: int, start: int = 0) -> list[float | None]:
    """An answer's results in the `worlds` worlds from `start`, world by world, None where a
    world has none."""
    return [found.get(world) for world in range(start, start + worlds)]


def mean(values: list[float | None]) -> float | None:
    told = [value for value in values if value is not None]
    return sum(told) / len(told) if told else None


def paired(one: list[float | None], other: list[float | None]) -> tuple[float, float, int]:
    """The mean of `one` less `other` over the worlds both have, its standard error and how
    many worlds."""
    gaps = [a - b for a, b in zip(one, other, strict=True) if a is not None and b is not None]
    count = len(gaps)
    if count == 0:
        return 0.0, math.inf, 0
    centre = sum(gaps) / count
    if count < 2:
        return centre, math.inf, count
    spread = sum((gap - centre) ** 2 for gap in gaps) / (count - 1)
    return centre, math.sqrt(spread / count), count


def staged(results: dict[int, list[float | None]], first: int, kept: int) -> list[int]:
    """The answers played on in a later stage: the first choice and the `kept` others that did
    best so far, of those that did better than it; none where none did."""
    base = mean(results[first])
    if base is None:
        return []
    better = [
        (told, index)
        for index, values in results.items()
        if index != first and (told := mean(values)) is not None and told > base
    ]
    ahead = [index for _, index in sorted(better, key=lambda pair: (-pair[0], pair[1]))[:kept]]
    return [first, *ahead] if ahead else []


def decided(results: dict[int, list[float | None]], first: int, z: float) -> tuple[int, float]:
    """The answer taken: the first choice, unless another's results over the same worlds lead
    it by `z` standard errors (of those, the one that leads most); and its lead."""
    best, lead = first, 0.0
    for index, values in results.items():
        if index == first:
            continue
        gap, error, count = paired(values, results[first])
        if count >= 2 and gap > 0 and gap >= z * error and gap > lead:
            best, lead = index, gap
    return best, lead


def bin_of(chance: float) -> str:
    for edge in BINS:
        if chance < edge:
            return f"under {edge:g}"
    return f"{BINS[-1]:g} or more"


# The play.


def piloted(args: argparse.Namespace, learner: str) -> tuple[str, str | None]:
    """The deck the learner's seat is set up with and the file of the list it plays in place of
    that deck's own, none where it plays its own: with a pilot named (`--pilot DECK`), DECK's
    pilot plays LEARNER's list, one YGO_EXTRA_DECKS names."""
    pilot = getattr(args, "pilot", None)
    if not pilot or pilot == learner:
        return learner, None
    folders = [Path(name) for name in os.environ.get("YGO_EXTRA_DECKS", "").split(":") if name]
    for folder in folders:
        if (folder / f"{learner}.ydk").is_file():
            return str(pilot), str((folder / f"{learner}.ydk").resolve())
    raise SystemExit(f"no list {learner}.ydk in the folders of YGO_EXTRA_DECKS for {pilot} to play")


def setup_of(
    learner: str,
    game: dict[str, Any],
    limit: int,
    views: Sequence[str],
    withhold: int = 0,
    learner_list: str | None = None,
) -> dict[str, Any]:
    """A game's duel as an evaluation sets it up (`ygo_training.pool.evaluate_games`): the
    learner's seat and the held checkpoint's, both asked, each shown what its network was trained
    on, VIEWS in that order (`ygo_training.pool.views_of`); the learner's withholding the chain
    windows of the moments of WITHHOLD (`SeatSetup::chain_withhold` in crates/ygo-env). A game
    that names its own learner's deck plays it in place of LEARNER; with LEARNER_LIST the
    learner's seat plays that file's list in place of its deck's (`piloted`)."""
    from ygo_training.pool import SHOWN

    learner = str(game.get("learner", learner))
    seat = int(game["learner_player"])
    opponent = str(game["opponent"])
    mine, other = ({"control": "caller", **SHOWN[view]} for view in views)
    seats: list[dict[str, Any]] = [mine, other] if seat == 0 else [other, mine]
    if withhold:
        seats[seat]["chain_withhold"] = int(withhold)
    setup = {
        "seed": int(game["seed"]),
        "decks": [learner, opponent] if seat == 0 else [opponent, learner],
        "seats": seats,
        "limit": int(limit),
    }
    if learner_list is not None:
        setup["lists"] = [learner_list, None] if seat == 0 else [None, learner_list]
    return setup


def views_again(found: dict[str, Any], views: Sequence[str]) -> list[str]:
    """VIEWS, those of the networks asked at a search's games played again by their answers, the
    learner's then the other's, for `setup_of`. A seat shown all a player can tell draws the zones
    of its cards itself, where a pilot places every other's: games searched in such seats play
    again only in such seats, and any others only in others."""
    from ygo_training.schema import FULL_VIEWS

    searched = found.get("views", ["shown"] * len(views))
    if [view in FULL_VIEWS for view in views] != [view in FULL_VIEWS for view in searched]:
        raise SystemExit(
            f"games searched in seats shown {' and '.join(searched)} do not play again in seats "
            f"shown {' and '.join(views)}"
        )
    return list(views)


# The moments of a turn whose chain windows the learner's seat may withhold (`moment` in
# crates/ygo-env/src/episode.rs).
MOMENTS = {"draw": 0x1, "standby": 0x2, "main-end": 0x4, "battle-start": 0x8, "battle-end": 0x10, "end": 0x20}


def withheld_moments(args: argparse.Namespace) -> int:
    """The engine's timings of the moments --withhold names, together."""
    withhold = 0
    for name in getattr(args, "withhold", None) or []:
        withhold |= MOMENTS[name]
    return withhold


def screen_of(args: argparse.Namespace) -> tuple[int, float, float] | None:
    """The screen a search is made by alone (--screen): the turns on its value is read, the bar in
    standard errors and the least lead in chance (--screen names it in points); SCREEN where it
    names none, and none for a search by its plays' results."""
    named = getattr(args, "screen", None)
    if named is None:
        return None
    if not named:
        return SCREEN
    turns, z, least = named
    return int(turns), float(z), float(least) / 100


def horizons_of(args: argparse.Namespace) -> list[int]:
    """The horizons a search's plays keep their values at: its screen's for a search by a screen
    alone, HORIZONS beside a search."""
    screen = screen_of(args)
    if screen is not None:
        return [screen[0]]
    return [int(horizon) for horizon in (getattr(args, "horizons", None) or [])]


def scores_of(network: Any, arrays: dict[str, np.ndarray], rows: np.ndarray, device: str) -> Any:
    """The network's scores of the answers of the decisions of `rows` of a round's arrays."""
    import torch

    from ygo_training import apart

    began = time.perf_counter()
    with torch.no_grad():
        logits, _ = apart.answered(
            network, {name: array[rows] for name, array in arrays.items()}, device
        )
    scores = logits.float().cpu().numpy()
    SPENT["network_seconds"] += time.perf_counter() - began
    SPENT["network_passes"] += 1
    SPENT["network_decisions"] += len(rows)
    return scores


def scores_and_values_of(
    network: Any, arrays: dict[str, np.ndarray], rows: np.ndarray, device: str
) -> tuple[Any, Any]:
    """`scores_of`, and from the same pass the network's value of each decision: how it holds
    the duel will end for the seat, from its view, from 1 (won) to -1 (lost)."""
    import torch

    from ygo_training import apart

    began = time.perf_counter()
    with torch.no_grad():
        logits, values = apart.answered(
            network, {name: array[rows] for name, array in arrays.items()}, device
        )
    scores = logits.float().cpu().numpy()
    worth = values.float().cpu().numpy().reshape(len(rows))
    SPENT["network_seconds"] += time.perf_counter() - began
    SPENT["network_passes"] += 1
    SPENT["network_decisions"] += len(rows)
    return scores, worth


def finished(pool: Any, group: int) -> Any:
    """`pool.finish(group)`, where its time went kept in `SPENT`."""
    began = time.perf_counter()
    round_ = pool.finish(group)
    name = "rounds"
    SPENT[f"{name}_finish_seconds"] += time.perf_counter() - began
    for part, seconds in round_.seconds.items():
        SPENT[f"{name}_{part}_seconds"] += seconds
    SPENT[f"{name}_rounds"] += 1
    size = next((f"under {edge}" for edge in ROUND_SIZES if len(round_) < edge), f"{ROUND_SIZES[-1]} or more")
    SPENT[f"{name}_rounds {size}"] += 1
    SPENT[f"{name}_decisions {size}"] += len(round_)
    return round_


def spent_line(spent: dict[str, float], seconds: float) -> str:
    """Where the time of a search went, from its `SPENT`."""
    if not seconds:
        return "  where the time went: not kept"
    parts = []
    # A search before the games were played at once kept its games' rounds and its branches' apart.
    names = [name for name in ("games", "branches", "rounds") if f"{name}_rounds" in spent]
    for name in names:
        finish = spent.get(f"{name}_finish_seconds", 0.0)
        threads = spent.get(f"{name}_threads_seconds", 0.0)
        batch = spent.get(f"{name}_batch_seconds", 0.0)
        copy = spent.get(f"{name}_copy_seconds", 0.0)
        parts.append(
            f"{name}' rounds {100 * finish / seconds:.0f}% ({spent.get(f'{name}_rounds', 0):.0f} rounds: "
            f"threads {100 * threads / seconds:.0f}%, packing {100 * batch / seconds:.0f}%, "
            f"copy {100 * copy / seconds:.0f}%)"
        )
    network = spent.get("network_seconds", 0.0)
    rest = seconds - network - sum(spent.get(f"{name}_finish_seconds", 0.0) for name in names)
    sized = names[-1] if names else "rounds"
    sizes = ", ".join(
        f"{label} {spent.get(f'{sized}_rounds {label}', 0):.0f} "
        f"({100 * spent.get(f'{sized}_decisions {label}', 0) / max(spent.get('decisions', 1), 1):.0f}% of decisions)"
        for label in [f"under {edge}" for edge in ROUND_SIZES] + [f"{ROUND_SIZES[-1]} or more"]
    )
    line = (
        f"  where the time went: the network {100 * network / seconds:.0f}% "
        f"({spent.get('network_passes', 0):.0f} passes, {spent.get('network_decisions', 0):.0f} decisions); "
        + "; ".join(parts)
        + f"; the rest here {100 * rest / seconds:.0f}%\n"
        f"  {'branches' if sized == 'branches' else 'the'} rounds by their decisions: {sizes}"
    )
    if "replayed" in spent:
        replayed = spent["replayed"]
        line += (
            f"; of the decisions played on, {100 * replayed / max(spent.get('decisions', 1), 1):.0f}% "
            "the game played again to its decision"
        )
    return line


def first_choices(network: Any, arrays: dict[str, np.ndarray], rows: Any, device: str) -> Any:
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        return np.zeros(0, dtype=np.int64)
    return scores_of(network, arrays, rows, device).argmax(-1)


def searching(task: dict[str, Any], args: argparse.Namespace) -> Any:
    """The search of a decision, stage by stage (`staged`, `decided`): each stage's plays, an answer
    and a world each, yielded in turn, their results in `task["results"]` when it goes on; at its
    end the answer taken, and where it left the first choice, the two judged in fresh worlds."""
    stages = [int(count) for count in args.stages]
    task["results"] = {answer: {} for answer in task["candidates"]}
    task["played"] = list(task["candidates"])
    task["worlds"] = stages[0]
    yield [(answer, world) for answer in task["candidates"] for world in range(stages[0])]
    for done, total in pairwise(stages):
        if task["worlds"] < done:
            continue
        ordered = {answer: in_order(task["results"][answer], done) for answer in task["played"]}
        going = staged(ordered, task["first"], args.kept)
        task["played"] = going or [task["first"]]
        if going:
            task["worlds"] = total
            yield [(answer, world) for answer in going for world in range(done, total)]
    ordered = {
        answer: in_order(task["results"][answer], task["worlds"]) for answer in task["played"]
    }
    task["chosen"], task["lead"] = decided(ordered, task["first"], args.z)
    # Judged: where the first choice was left, the answer taken and the first choice again, in
    # worlds no stage dealt.
    start, judge = stages[-1], int(args.judge)
    task["judged"] = None
    if not judge or task["chosen"] == task["first"]:
        return
    pair = (task["first"], task["chosen"])
    yield [(answer, world) for answer in pair for world in range(start, start + judge)]
    task["fresh"] = {answer: in_order(task["results"][answer], judge, start) for answer in pair}
    lead, error, count = paired(task["fresh"][task["chosen"]], task["fresh"][task["first"]])
    task["judged"] = {
        "lead": lead,
        "error": error if math.isfinite(error) else None,
        "worlds": count,
    }


def judgement(one: list[float | None], other: list[float | None]) -> dict[str, Any]:
    """`one`'s lead over `other` in the same fresh worlds, as a judged decision keeps it."""
    lead, error, count = paired(one, other)
    return {"lead": lead, "error": error if math.isfinite(error) else None, "worlds": count}


def screened(task: dict[str, Any], answer: int, slot: int) -> dict[int, float | None]:
    """An answer's plays as the screen of the horizon of `slot` reads them, world by world: the
    value its play came to there, or where the play ended first its end (a win 1, a loss -1, a
    draw or the limit 0); none where the engine stopped it, as for its result, and where a play
    dropped at a horizon (STOPPED) did not come to this one."""
    read: dict[int, float | None] = {}
    for world, found in task["results"][answer].items():
        values = task["plays"][answer][world][0]
        if found is None:
            read[world] = None
        elif values[slot] is not None:
            read[world] = values[slot]
        elif found == STOPPED:
            read[world] = None
        else:
            read[world] = 2.0 * found - 1.0
    return read


def searching_screened(task: dict[str, Any], args: argparse.Namespace) -> Any:
    """`searching`, and beside it the screen of each of HORIZONS (`screened`): its stages the
    search's, read by its values in place of the results, the answers it plays on in a later
    stage played there too, and the answer it takes, where it leaves the first choice, judged in
    the search's fresh worlds beside the first choice. The search's own stages, answer and
    judgement are those `searching` makes; `task["own_worlds"]` holds how many of an answer's
    worlds it played them in. A later stage's play of an answer only screens play on is made as
    far as the furthest horizon they read it at: `task["stop_at"]` holds that horizon's place in
    HORIZONS by the play's answer and world (none with --to-the-end)."""
    stages = [int(count) for count in args.stages]
    task["results"] = {answer: {} for answer in task["candidates"]}
    task["plays"] = {answer: {} for answer in task["candidates"]}
    task["played"] = list(task["candidates"])
    task["worlds"] = stages[0]
    task["own_worlds"] = {answer: stages[0] for answer in task["candidates"]}
    task["stop_at"] = {}
    to_the_end = bool(getattr(args, "to_the_end", False))
    task["screens"] = screens = [
        {"horizon": int(horizon), "played": list(task["candidates"]), "worlds": stages[0]}
        for horizon in args.horizons
    ]
    yield [(answer, world) for answer in task["candidates"] for world in range(stages[0])]
    for done, total in pairwise(stages):
        wanted: set[int] = set()
        own: set[int] = set()
        if task["worlds"] >= done:
            ordered = {answer: in_order(task["results"][answer], done) for answer in task["played"]}
            going = staged(ordered, task["first"], args.kept)
            task["played"] = going or [task["first"]]
            if going:
                task["worlds"] = total
                task["own_worlds"].update(dict.fromkeys(going, total))
                wanted.update(going)
                own.update(going)
        # The furthest horizon each answer only screens play on is read at, by its place.
        furthest: dict[int, int] = {}
        for slot, screen in enumerate(screens):
            if screen["worlds"] < done:
                continue
            ordered = {
                answer: in_order(screened(task, answer, slot), done) for answer in screen["played"]
            }
            going = staged(ordered, task["first"], args.kept)
            screen["played"] = going or [task["first"]]
            if going:
                screen["worlds"] = total
                wanted.update(going)
                for answer in going:
                    at = furthest.get(answer)
                    if at is None or screen["horizon"] > screens[at]["horizon"]:
                        furthest[answer] = slot
        if not to_the_end:
            for answer, slot in furthest.items():
                if answer not in own:
                    task["stop_at"].update({(answer, world): slot for world in range(done, total)})
        if wanted:
            yield [
                (answer, world)
                for answer in task["candidates"]
                if answer in wanted
                for world in range(done, total)
            ]
    ordered = {
        answer: in_order(task["results"][answer], task["worlds"]) for answer in task["played"]
    }
    task["chosen"], task["lead"] = decided(ordered, task["first"], args.z)
    for slot, screen in enumerate(screens):
        ordered = {
            answer: in_order(screened(task, answer, slot), screen["worlds"])
            for answer in screen["played"]
        }
        screen["chosen"], screen["lead"] = decided(ordered, task["first"], args.z)
        screen["judged"] = None
    # Judged: the first choice and every answer taken in its place, the search's or a screen's,
    # in the same worlds no stage dealt.
    start, judge = stages[-1], int(args.judge)
    task["judged"] = None
    taken = [task["chosen"], *(screen["chosen"] for screen in screens)]
    pair = [task["first"], *dict.fromkeys(answer for answer in taken if answer != task["first"])]
    task["fresh_worlds"] = (start, judge)
    task["judged_answers"] = pair if judge and len(pair) > 1 else []
    if not task["judged_answers"]:
        return
    yield [(answer, world) for answer in pair for world in range(start, start + judge)]
    fresh = {answer: in_order(task["results"][answer], judge, start) for answer in pair}
    if task["chosen"] != task["first"]:
        task["fresh"] = {answer: fresh[answer] for answer in (task["first"], task["chosen"])}
        task["judged"] = judgement(fresh[task["chosen"]], fresh[task["first"]])
    for screen in screens:
        if screen["chosen"] != task["first"]:
            screen["judged"] = judgement(fresh[screen["chosen"]], fresh[task["first"]])


def searching_by_screen(task: dict[str, Any], args: argparse.Namespace) -> Any:
    """The search of a decision made by a value's screen alone (`screen_of`): the stages
    `searching` makes, read by the value each play comes to TURNS on (`screened`, at its one
    horizon) in place of its result, and every play of theirs dropped there (`task["stop_at"]`),
    or at its end where it ends first; the answer taken where it leads the first choice by BAR
    standard errors and by LEAST in chance or more (a value's lead is twice its chance's), the
    most leading of those over the bar, its lead the value's; and where it left the first choice,
    the two judged in fresh worlds played to the end. Kept as a decision with screens beside a
    search is (`told`), its one screen's stages, answer and judgement its own."""
    turns, z, least = screen_of(args)
    stages = [int(count) for count in args.stages]
    task["results"] = {answer: {} for answer in task["candidates"]}
    task["plays"] = {answer: {} for answer in task["candidates"]}
    task["played"] = list(task["candidates"])
    task["worlds"] = stages[0]
    task["stop_at"] = {}

    def stopped(plays: list[tuple[int, int]]) -> list[tuple[int, int]]:
        task["stop_at"].update(dict.fromkeys(plays, 0))
        return plays

    yield stopped([(answer, world) for answer in task["candidates"] for world in range(stages[0])])
    for done, total in pairwise(stages):
        if task["worlds"] < done:
            continue
        ordered = {answer: in_order(screened(task, answer, 0), done) for answer in task["played"]}
        going = staged(ordered, task["first"], args.kept)
        task["played"] = going or [task["first"]]
        if going:
            task["worlds"] = total
            yield stopped([(answer, world) for answer in going for world in range(done, total)])
    ordered = {
        answer: in_order(screened(task, answer, 0), task["worlds"]) for answer in task["played"]
    }
    chosen, lead = decided(ordered, task["first"], z)
    # The answer that leads most of those over the bar: under the least lead, so is every other.
    if lead < 2.0 * least:
        chosen, lead = task["first"], 0.0
    task["chosen"], task["lead"], task["judged"] = chosen, lead, None
    screen = {
        "horizon": turns,
        "played": list(task["played"]),
        "worlds": task["worlds"],
        "chosen": chosen,
        "lead": lead,
        "judged": None,
    }
    task["screens"] = [screen]
    start, judge = stages[-1], int(args.judge)
    task["fresh_worlds"] = (start, judge)
    pair = [task["first"], chosen]
    task["judged_answers"] = pair if judge and chosen != task["first"] else []
    if not task["judged_answers"]:
        return
    yield [(answer, world) for answer in pair for world in range(start, start + judge)]
    task["fresh"] = {answer: in_order(task["results"][answer], judge, start) for answer in pair}
    task["judged"] = screen["judged"] = judgement(task["fresh"][chosen], task["fresh"][pair[0]])


def slots_for(games: int, copies: int, threads: int) -> int:
    """The duels a thread of the pool holds, for every game's duels to start in the first round
    of its group: a group's duels go to the threads in turn, by their numbers."""
    return GROUPS * math.ceil(math.ceil(games / GROUPS) * copies / threads)


def search_games(
    pool: Any,
    networks: tuple[Any, Any],
    compare: Any,
    device: str,
    learner: str,
    games: list[dict[str, Any]],
    args: argparse.Namespace,
    describe: Any,
    choice_names: dict[int, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter]:
    """The games with the learner's seat searched: each game's end, every searched decision as it
    was decided, and what was played to decide them.

    Every game is played at once, in COPIES duels alike given the same answers, in one of the
    pool's groups (`pool` has `GROUPS`, and a thread holds `slots_for` duels); each searches its
    own decisions one after another, a stage's plays shared out among its duels. A searched
    decision is saved in each of them (`Pool::save` in crates/ygo-env), which plays an answer on
    from it in a world, goes back to it (`Pool::resume`) and plays the next, none played again from
    the deal; decided, each goes back to it a last time and plays on with the answer taken."""
    from ygo_training.pool import views_of

    model, held = networks
    copies = int(getattr(args, "copies", 1))
    stages = [int(count) for count in args.stages]
    if not 1 <= copies <= 2 * stages[0]:
        raise SystemExit(f"from 1 to {2 * stages[0]} copies: a game's duels share its first stage")
    withhold = withheld_moments(args)
    stats: Counter = Counter()
    # Whose play is searched: its deck's pilot's, or the network's.
    pilot = getattr(args, "pilot", None) is not None
    # Whether each game goes on as it was played, whatever its search takes.
    follow = getattr(args, "follow", None) is not None
    played = [
        {
            "game": game,
            "setup": setup_of(
                learner,
                game,
                args.limit,
                views_of(*networks),
                withhold,
                getattr(args, "learner_list", None),
            ),
            "answers": [],
            "over": None,
            "duels": [],
            "ended": 0,
            "search": None,
            "searched": 0,
            "withdrawn": 0,
        }
        for game in games
    ]
    if not played:
        return [], [], stats
    # A group's games are submitted before its first round, which starts all their duels, so that
    # a game's duels wait together; its first duel alone is shown.
    going = [0] * GROUPS
    for group in range(GROUPS):
        for place in range(group, len(played), GROUPS):
            game = played[place]
            game["group"] = group
            game["duels"] = [pool.submit([game["setup"]], show=True)]
            if copies > 1:
                more = pool.submit([game["setup"]] * (copies - 1))
                game["duels"] += list(range(more, more + copies - 1))
            going[group] += 1
        pool.begin(group, ())
    base = played[0]["duels"][0]
    game_of = np.zeros(len(played) * copies, dtype=np.int64)
    for place, game in enumerate(played):
        for duel in game["duels"]:
            game_of[duel - base] = place
    seat_of = np.array([int(game["game"]["learner_player"]) for game in played], dtype=np.int64)
    searching_now = np.zeros(len(played), dtype=bool)
    decided_at: list[tuple[int, int, dict[str, Any]]] = []
    # With HORIZONS, or a screen alone, each duel's play as it goes (`searching_screened`,
    # `searching_by_screen`): the searched decision's turn, its decisions so far, and at each
    # horizon the value it came to and at which of them.
    horizons = horizons_of(args)
    searcher = (
        searching_by_screen
        if screen_of(args) is not None
        else searching_screened
        if horizons
        else searching
    )
    duels = len(played) * copies
    play_turn = np.zeros(duels, dtype=np.int64)
    play_count = np.zeros(duels, dtype=np.int64)
    play_values = np.full((duels, len(horizons)), np.nan)
    play_reach = np.full((duels, len(horizons)), -1, dtype=np.int64)
    # The place in HORIZONS of the horizon a play is dropped at (`searching_screened`,
    # `searching_by_screen`), -1 for none: played to its end.
    play_stop = np.full(duels, -1, dtype=np.int64)
    turn_at = 0
    if horizons:
        from ygo_training.schema import SCALARS

        turn_at = SCALARS.index("turn")

    def seed_of(game: dict[str, Any], task: dict[str, Any], world: int | None) -> int | None:
        if world is ACTUAL:
            return None
        return world_seed(int(game["game"]["seed"]), task["engine_answer"], world)

    def begun_play(duel: int, task: dict[str, Any], answer: int, world: int | None) -> None:
        """A duel's play leaves the searched decision: nothing reached yet."""
        at = duel - base
        play_turn[at] = int(task["view"]["turn"])
        play_count[at] = 0
        play_values[at] = np.nan
        play_reach[at] = -1
        play_stop[at] = task["stop_at"].get((answer, world), -1)

    def ended_play(duel: int) -> tuple[list[float | None], list[int | None], int]:
        """A duel's play as it ended: its value at each horizon and the decisions it took to get
        there, none where it ended first; and its decisions in all."""
        at = duel - base
        values = [None if math.isnan(value) else float(value) for value in play_values[at]]
        reach = [None if count < 0 else int(count) for count in play_reach[at]]
        return values, reach, int(play_count[at])

    def go_on(place: int) -> None:
        """Give a game's idle duels the next plays of its search; past a stage's last, the next
        stage's; past its last, every duel back to the decision with the answer taken."""
        game = played[place]
        search = game["search"]
        while True:
            while search["queue"] and search["idle"]:
                duel = search["idle"].pop()
                answer, world = search["queue"].popleft()
                pool.resume(duel, answer, seed_of(game, search["task"], world))
                search["running"][duel] = (answer, world)
                if horizons:
                    begun_play(duel, search["task"], answer, world)
                stats["branches"] += 1
            if search["queue"] or search["running"]:
                return
            try:
                search["queue"].extend(next(search["gen"]))
            except StopIteration:
                break
        task = search["task"]
        if len(search["idle"]) != copies:
            raise SystemExit(f"game {place}: {len(search['idle'])} of its duels at the decision")
        answer = task["first"] if follow else task["chosen"]
        for duel in game["duels"]:
            pool.resume(duel, answer, None, release=True)
        game["answers"].append(answer)
        decided_at.append((task["cut"], place, told(task, played, describe)))
        game["search"] = None
        searching_now[place] = False

    began = time.perf_counter()
    told_at = began
    begun = [True] * GROUPS
    while any(begun):
        for group in range(GROUPS):
            if not begun[group]:
                continue
            round_ = finished(pool, group)
            begun[group] = False
            # Plays ended: a game's own end, its duels together, or a play on from its decision.
            for over in round_.finished:
                duel = int(over["duel"])
                place = int(game_of[duel - base])
                game = played[place]
                if not over.get("parked"):
                    game["ended"] += 1
                    if duel == game["duels"][0]:
                        game["over"] = over
                    going[group] -= int(game["ended"] == copies)
                    continue
                search = game["search"]
                answer, world = search["running"].pop(duel)
                failure = over.get("failure")
                stats["failed"] += int(failure is not None)
                # A world the engine could not deal (`Episode::deal`): no result, as a world that
                # failed, but counted apart.
                stats["undealt"] += int(str(failure or "").startswith(UNDEALT))
                search["task"]["results"][answer][world] = result(over, int(seat_of[place]))
                if horizons:
                    search["task"]["plays"][answer][world] = ended_play(duel)
                search["idle"].append(duel)
                go_on(place)
            rows = len(round_)
            chosen = np.zeros(rows, dtype=np.int64)
            if rows:
                at = round_.duel - base
                places = game_of[at]
                own = round_.player == seat_of[places]
                own_rows = np.flatnonzero(own)
                their_rows = np.flatnonzero(~own)
                scores = np.zeros((0, 0))
                worth = np.zeros(0)
                if len(own_rows) and horizons:
                    scores, worth = scores_and_values_of(model, round_.arrays, own_rows, device)
                    chosen[own_rows] = scores.argmax(-1)
                elif len(own_rows):
                    scores = scores_of(model, round_.arrays, own_rows, device)
                    chosen[own_rows] = scores.argmax(-1)
                chosen[their_rows] = first_choices(held, round_.arrays, their_rows, device)
                in_search = searching_now[places]
                if pilot:
                    # The game's own decisions are its deck's pilot's; what is played on from
                    # them, the network's. Where the pilot's answer is one a caller's seat is
                    # never offered (`Trail::offered`: a command given at the same position
                    # before), the network's stands.
                    pilots = own_rows[~in_search[own_rows]]
                    offered = pilots[round_.label[pilots] >= 0]
                    chosen[offered] = round_.label[offered]
                    for place in set(places[pilots].tolist()) - set(places[offered].tolist()):
                        played[place]["withdrawn"] += 1
                        stats["withdrawn"] += 1
                stats["decisions"] += int(in_search.sum())
                # The games' own decisions: a game's duels wait at the same one, and are given
                # its first duel's answer, or start its search.
                by_game: dict[int, list[int]] = {}
                for row in np.flatnonzero(~in_search).tolist():
                    by_game.setdefault(int(places[row]), []).append(row)
                own_index = np.full(rows, -1, dtype=np.int64)
                own_index[own_rows] = np.arange(len(own_rows))
                if horizons:
                    # The plays' decisions: each counted, and at the seat's, the value kept at
                    # each horizon its turn has come to and none has been kept at yet.
                    playing = np.flatnonzero(in_search)
                    play_count[at[playing]] += 1
                    mine = playing[own[playing]]
                    turns = np.rint(round_.arrays["scalars"][mine, turn_at] * 100).astype(np.int64)
                    for slot, horizon in enumerate(horizons):
                        come = np.isnan(play_values[at[mine], slot]) & (
                            turns >= play_turn[at[mine]] + horizon
                        )
                        reached = mine[come]
                        play_values[at[reached], slot] = worth[own_index[reached]]
                        play_reach[at[reached], slot] = play_count[at[reached]]
                    # A play made for the screens alone, come to the furthest horizon they read
                    # it at, or a stage's play of a search by a screen alone, come to its
                    # horizon: dropped where it waits, unanswered, and its duel given the next.
                    stops = play_stop[at[mine]]
                    over = mine[stops >= 0]
                    over = over[~np.isnan(play_values[at[over], play_stop[at[over]]])]
                    for row in over.tolist():
                        duel = int(round_.duel[row])
                        place = int(places[row])
                        search = played[place]["search"]
                        pool.stop(duel)
                        answer, world = search["running"].pop(duel)
                        search["task"]["results"][answer][world] = STOPPED
                        search["task"]["plays"][answer][world] = ended_play(duel)
                        play_stop[duel - base] = -1
                        search["idle"].append(duel)
                        stats["stopped"] += 1
                        go_on(place)
                tasks = []
                for place, game_rows in by_game.items():
                    game = played[place]
                    duels = round_.duel[game_rows].tolist()
                    if sorted(duels) != game["duels"]:
                        raise SystemExit(f"game {place}'s duels do not wait together")
                    row = game_rows[duels.index(game["duels"][0])]
                    stats["game_decisions"] += 1
                    if follow and "answers" in game["game"]:
                        # Its duel came to its digest by these answers (`played_as_recorded`).
                        chosen[row] = int(game["game"]["answers"][len(game["answers"])])
                    task = None
                    searched = args.most is None or game["searched"] < args.most
                    if own[row] and searched:
                        view = round_.views[row]
                        kind = int(round_.arrays["decision_kind"][row])
                        if searchable(view, kind):
                            position = int(own_index[row])
                            listed = candidates(
                                view,
                                scores[position],
                                args.candidates,
                                int(chosen[row]) if pilot or follow else None,
                            )
                            if len(listed) >= 2:
                                logits = scores[position][: len(view["choices"])]
                                finite = np.isfinite(logits)
                                chances = np.zeros(len(logits))
                                chances[finite] = np.exp(logits[finite] - logits[finite].max())
                                chances /= chances.sum()
                                task = {
                                    "game": place,
                                    "row": row,
                                    "cut": len(game["answers"]),
                                    "engine_answer": int(round_.answer[row]),
                                    "kind": kind,
                                    "offered": int(round_.arrays["action_mask"][row].sum()),
                                    "first": int(chosen[row]),
                                    "candidates": listed,
                                    "chances": chances,
                                    "view": view,
                                    "kinds": [
                                        choice_names.get(
                                            int(round_.arrays["action_kind"][row, answer]), "?"
                                        )
                                        for answer in range(len(view["choices"]))
                                    ],
                                }
                    if task is None:
                        answer = int(chosen[row])
                        chosen[game_rows] = answer
                        game["answers"].append(answer)
                    else:
                        tasks.append((task, game_rows))
                if tasks and compare is not None:
                    beside = first_choices(
                        compare, round_.arrays, [task["row"] for task, _ in tasks], device
                    )
                    for (task, _), other in zip(tasks, beside.tolist(), strict=True):
                        task["compare"] = int(other)
                # A search begun: each of the game's duels saves the decision and plays on.
                for task, game_rows in tasks:
                    place = task["game"]
                    game = played[place]
                    generator = searcher(task, args)
                    search = {
                        "task": task,
                        "gen": generator,
                        "queue": deque(next(generator)),
                        "running": {},
                        "idle": [],
                    }
                    game["search"] = search
                    game["searched"] += 1
                    searching_now[place] = True
                    for row in game_rows:
                        duel = int(round_.duel[row])
                        answer, world = search["queue"].popleft()
                        pool.save(duel)
                        seed = seed_of(game, task, world)
                        if seed is not None:
                            pool.deal(duel, seed)
                        chosen[row] = answer
                        search["running"][duel] = (answer, world)
                        if horizons:
                            begun_play(duel, task, answer, world)
                        stats["branches"] += 1
            if going[group]:
                pool.begin(group, chosen.astype(np.uint32))
                begun[group] = True
            elif rows:
                raise SystemExit(f"group {group}: {rows} decisions of games that ended")
        if time.perf_counter() - told_at >= 300:
            told_at = time.perf_counter()
            print(
                f"{shard_of(args)}{len(decided_at)} decisions searched, {sum(going)} games going, "
                f"{(told_at - began) / 3600:.2f} h\n"
                + spent_line({**SPENT, "decisions": stats["decisions"]}, told_at - began),
                flush=True,
            )
    stats["failures_told"] += len(pool.failed())
    ends = []
    for game in played:
        seat = int(game["game"]["learner_player"])
        ends.append(
            {
                "index": int(game["game"]["index"]),
                # The learner's deck where the game names its own (--lists).
                **({"learner": str(game["game"]["learner"])} if "learner" in game["game"] else {}),
                "opponent": str(game["game"]["opponent"]),
                "learner_player": seat,
                "searched": result(game["over"], seat),
                "searched_turns": int(game["over"]["turns"]),
                "decisions_searched": game["searched"],
                # At how many decisions the network's answer stood in for a pilot's.
                **({"withdrawn": game["withdrawn"]} if pilot else {}),
                # What plays the game again (`recorded_game`): its deal and every answer of
                # both seats in order, and the digest and the winner it comes to.
                "setup": game["setup"],
                "answers": game["answers"],
                "digest": str(game["over"]["digest"]),
                "winner": game["over"]["winner"],
            }
        )
    # In the order of the games' answers, game by game at each.
    decisions = [kept for _, _, kept in sorted(decided_at, key=lambda entry: entry[:2])]
    return ends, decisions, stats


def play_kept(task: dict[str, Any], answer: int, world: int) -> list[Any] | None:
    """A play as a search with screens keeps it: its result, its value at each horizon, the
    decisions it took to get to each (none where it ended first), and its decisions in all; none
    where the answer was not played in the world."""
    if world not in task["results"][answer]:
        return None
    values, reach, count = task["plays"][answer][world]
    rounded = [None if value is None else round(value, 4) for value in values]
    return [task["results"][answer][world], *rounded, *reach, count]


def told(task: dict[str, Any], played: list[dict[str, Any]], describe: Any) -> dict[str, Any]:
    """A searched decision as the output keeps it."""
    view = task["view"]
    game = played[task["game"]]["game"]
    chances = task["chances"]
    worlds = task["worlds"]
    # Beside screens, an answer's results are kept only in the worlds the search played it in;
    # a play dropped at a horizon has none.
    own = task.get("own_worlds")

    def results_of(answer: int) -> list[float | None]:
        found = in_order(task["results"][answer], worlds)
        if own is not None:
            found = [value if world < own[answer] else None for world, value in enumerate(found)]
        return [None if value == STOPPED else value for value in found]

    kept = {
        "game": int(game["index"]),
        "opponent": str(game["opponent"]),
        # The game's answers before it, both seats'.
        "before": int(task["cut"]),
        "turn": int(view["turn"]),
        "kind": SEARCHED[task["kind"]],
        "answers": len(view["choices"]),
        "first": task["first"],
        "chosen": task["chosen"],
        "lead": task["lead"],
        "worlds": worlds,
        "judged": task["judged"],
        "candidates": [
            {
                "answer": answer,
                "chance": float(chances[answer]),
                "kind": task["kinds"][answer],
                "said": describe(view, answer),
                "results": results_of(answer),
            }
            for answer in task["candidates"]
        ],
    }
    if "fresh" in task:
        kept["fresh"] = {str(answer): values for answer, values in task["fresh"].items()}
    if "screens" in task:
        stage_worlds = max([worlds, *(screen["worlds"] for screen in task["screens"])])
        for candidate in kept["candidates"]:
            candidate["plays"] = [
                play_kept(task, candidate["answer"], world) for world in range(stage_worlds)
            ]
        kept["played"] = list(task["played"])
        kept["screens"] = [
            {key: screen[key] for key in ("horizon", "played", "worlds", "chosen", "lead", "judged")}
            for screen in task["screens"]
        ]
        start, judge = task["fresh_worlds"]
        kept["fresh_plays"] = {
            str(answer): [play_kept(task, answer, world) for world in range(start, start + judge)]
            for answer in task["judged_answers"]
        }
    if "compare" in task:
        kept["compare"] = task["compare"]
        kept["compare_said"] = describe(view, task["compare"])
    return kept


def lists_games(args: argparse.Namespace) -> tuple[str, str, list[dict[str, Any]]]:
    """GAMES games among the lists of the folder LISTS, which YGO_EXTRA_DECKS must name: ordered
    pairs of them, the learner's list first, drawn by the seed as training's duels against
    itself draw them from every pair (`allocate_balanced_pairs`, `--self-play-pairs all`), so
    that each seat has any list alike; the learner's seat in turn from the first, each game on
    its own deal. Their name, the first game's list (each game names its own) and them."""
    import os

    from ygo_training.environment import EXTRA_DECKS
    from ygo_training.schedules import allocate_balanced_pairs

    if not args.games or args.games < 1:
        raise SystemExit("among lists, --games says how many games")
    folder = Path(args.lists).resolve()
    named = [
        Path(part).resolve() for part in os.environ.get(EXTRA_DECKS, "").split(os.pathsep) if part
    ]
    if folder not in named:
        raise SystemExit(f"{EXTRA_DECKS} must name {args.lists}, where its lists are read")
    lists = sorted(path.stem for path in folder.glob("*.ydk"))
    if not lists:
        raise SystemExit(f"no lists in {args.lists}")
    pairs = allocate_balanced_pairs(
        [(own, other) for own in lists for other in lists], args.games, seed=args.seed
    )
    games = [
        {
            "index": index,
            "learner": own,
            "opponent": other,
            "learner_player": index % 2,
            "seed": args.seed + 10_000 * index,
            "other": "checkpoint",
        }
        for index, (own, other) in enumerate(pairs)
    ]
    return f"among the lists of {args.lists}", games[0]["learner"], games


def followed_games(args: argparse.Namespace) -> tuple[str, str, list[dict[str, Any]]]:
    """The games of the file FOLLOW, played before, the first GAMES of them where it is given:
    their name, the first game's list (each names its own) and them."""
    if getattr(args, "pilot", None) is not None:
        raise SystemExit("a game followed is searched as it was played: no --pilot")
    games = json.loads(args.follow.read_text(encoding="utf8"))
    if args.games is not None:
        games = games[: args.games]
    if not games:
        raise SystemExit(f"no games in {args.follow}")
    if len({int(game["index"]) for game in games}) != len(games):
        raise SystemExit(f"two games of one index in {args.follow}")
    if any(("answers" in game) != ("digest" in game) for game in games):
        raise SystemExit(f"a game of {args.follow} has its answers or its digest alone")
    return (
        f"the games of {args.follow}",
        str(games[0]["learner"]),
        [{**game, "other": "checkpoint"} for game in games],
    )


def played_as_recorded(
    environment: Any, games: list[dict[str, Any]], limit: int, views: Sequence[str]
) -> None:
    """Refuse the games to follow of which one does not come to its digest again by its answers."""
    for game in games:
        if "answers" not in game:
            continue
        over = recorded_game(environment, setup_of("", game, limit, views), game["answers"])
        if over is None or str(over["digest"]) != str(game["digest"]):
            raise SystemExit(f"game {game['index']} does not play again to its digest")


def suite_games(args: argparse.Namespace) -> tuple[str, str, list[dict[str, Any]]]:
    """The games of the suite's case (its primary unless --case names another, one played
    against a checkpoint): PER_OPPONENT against each opponent deck, on the deals a measure of
    the suite plays them on, those with --against's decks alone where it names some (the
    first GAMES with --games). Its name, its learner and them.
    With LISTS, the games among the lists of that folder (`lists_games`); with FOLLOW, those of
    that file (`followed_games`)."""
    if getattr(args, "follow", None) is not None:
        return followed_games(args)
    if getattr(args, "lists", None) is not None:
        return lists_games(args)
    from ygo_training.evaluation_suite import against_checkpoint, load_evaluation_suite
    from ygo_training.orchestration import evaluation_assignments

    suite = load_evaluation_suite(args.suite)
    names = [str(case["name"]) for case in suite["cases"]]
    name = args.case or str(suite["primary"])
    place = names.index(name)
    case = suite["cases"][place]
    if not against_checkpoint(case):
        raise SystemExit(f"{name} is not played against a checkpoint")
    learner = str(case["learner"])
    opponents = [deck.strip() for deck in str(case["opponent"]).split(",") if deck.strip()]
    each = int(case["games"])
    seed = args.seed + int(case.get("seed_index", place)) * 10_000_000
    games = [
        {**game, "other": "checkpoint"}
        for game in evaluation_assignments(opponents, each, seed)
        if (int(game["index"]) % each - int(game["index"]) // each) % each < args.per_opponent
    ]
    against = getattr(args, "against", None)
    if against is not None:
        unmet = sorted(set(against) - set(opponents))
        if unmet:
            raise SystemExit(f"{name} meets no {', '.join(unmet[:5])}")
        games = [game for game in games if game["opponent"] in set(against)]
    if args.games is not None:
        games = games[: args.games]
    return name, learner, games


def pairings_of(
    learner: str, games: Sequence[dict[str, Any]]
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """The pairings of decks the learner's network plays in GAMES, its own first, and the held
    one's: a checkpoint folded for one pairing (`tools/fold_deck_lists.py`) loads for that alone."""
    ours = {(str(game.get("learner", learner)), str(game["opponent"])) for game in games}
    return ours, {(other, own) for own, other in ours}


def shard_of(args: argparse.Namespace) -> str:
    """What a line of a shard's process begins with: nothing where the games are not shared out."""
    return "" if getattr(args, "shard", None) is None else f"shard {args.shard}: "


def together(outputs: list[dict[str, Any]], games: list[dict[str, Any]]) -> dict[str, Any]:
    """The outputs of the processes `games` were shared out among, as one process's: its games,
    decisions and records in its order, what was played summed, and the time each spent
    searching."""
    order = {int(game["index"]): place for place, game in enumerate(games)}
    played: Counter = Counter()
    spent: Counter = Counter()
    for found in outputs:
        played.update(found["played"])
        spent.update(found["seconds"]["spent"])
    merged = {
        **outputs[0],
        "seconds": {
            "plain": max(found["seconds"]["plain"] for found in outputs),
            "searched": max(found["seconds"]["searched"] for found in outputs),
            "recorded": max(found["seconds"].get("recorded", 0.0) for found in outputs),
            "spent": dict(spent),
            "by_shard": [found["seconds"]["searched"] for found in outputs],
        },
        "played": dict(played),
        "games": sorted(
            (game for found in outputs for game in found["games"]), key=lambda game: order[game["index"]]
        ),
        "decisions": sorted(
            (decision for found in outputs for decision in found["decisions"]),
            key=lambda decision: (decision["before"], order[decision["game"]]),
        ),
    }
    if "records" in outputs[0]:
        merged["records"] = sorted(
            (row for found in outputs for row in found["records"]),
            key=lambda row: order[int(row["index"])],
        )
    return merged


def play_shards(args: argparse.Namespace) -> None:
    """`play` in SHARDS processes, each with every SHARDS-th game from its own and its share of the
    threads, their outputs put together in OUTPUT as one process's: the games and decisions in its
    order, what was played summed, and the time each process spent searching."""
    import multiprocessing
    import multiprocessing.connection
    import shutil
    import tempfile

    _, _, games = suite_games(args)
    context = multiprocessing.get_context("spawn")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # The processes' outputs, kept until theirs together is written: a failure after hours of
    # searching leaves them to read.
    kept = Path(tempfile.mkdtemp(dir=args.output.parent, prefix=f".{args.output.stem}-shards-"))
    shards = []
    for shard in range(args.shards):
        given = argparse.Namespace(**vars(args))
        given.shard = shard
        given.threads = max(1, args.threads // args.shards + int(shard < args.threads % args.shards))
        given.output = kept / f"shard-{shard}.json"
        shards.append((given.output, context.Process(target=play, args=(given,), name=f"shard {shard}")))
    for _, process in shards:
        process.start()
    try:
        # The first to fail ends them all.
        running = {process.sentinel: process for _, process in shards}
        while running:
            for sentinel in multiprocessing.connection.wait(list(running)):
                process = running.pop(sentinel)
                process.join()
                if process.exitcode != 0:
                    raise SystemExit(f"{process.name} ended with {process.exitcode}; outputs in {kept}")
    finally:
        for _, process in shards:
            if process.is_alive():
                process.terminate()
                process.join()
    outputs = [json.loads(path.read_text(encoding="utf8")) for path, _ in shards]
    found = together(outputs, games)
    write_found(args.output, found, getattr(args, "records", None))
    shutil.rmtree(kept)
    print(report(found), flush=True)


def play(args: argparse.Namespace) -> None:
    if args.shards > 1 and getattr(args, "shard", None) is None:
        play_shards(args)
        return
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.pool import DuelPool, evaluate_games, one_view, views_of

    device = args.device
    name, learner, games = suite_games(args)
    ours, theirs = pairings_of(learner, games)
    model = load_inference_model(args.checkpoint, device=device, pairings=ours)[0].eval()
    held = load_inference_model(args.opponent, device=device, pairings=theirs)[0].eval()
    compare = None
    if args.compare is not None:
        compare = load_inference_model(args.compare, device=device, pairings=ours)[0].eval()
        one_view(model, compare)
    learner, args.learner_list = piloted(args, learner)
    shard = getattr(args, "shard", None)
    if shard is not None:
        games = games[shard :: args.shards]
    print(f"{shard_of(args)}{len(games)} games of {name}", flush=True)
    started = time.perf_counter()
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        # Each kept with its record (`game_records`).
        plain = evaluate_games(
            pool, model, device, learner=learner,
            assignments=[{**game, "keep_record": True} for game in games], limit=args.limit,
            held=held, chain_withhold=withheld_moments(args), pilot=args.pilot is not None,
            learner_list=args.learner_list,
        )  # fmt: skip
        # A plain game the engine stopped counts in no pair, as a searched one.
        stopped = {int(failed["index"]) for failed in pool.failed() if "index" in failed}
    seconds = {"plain": time.perf_counter() - started}
    print(f"{shard_of(args)}plain games played in {seconds['plain']:.0f} s", flush=True)
    started = time.perf_counter()
    SPENT.clear()
    with Environment(ROOT) as environment:
        describe = describer(environment)
        if getattr(args, "follow", None) is not None:
            played_as_recorded(environment, games, args.limit, views_of(model, held))
        slots = slots_for(len(games), args.copies, args.threads)
        with DuelPool(ROOT, threads=args.threads, slots=slots, groups=GROUPS) as pool:
            ends, decisions, stats = search_games(
                pool,
                (model, held),
                compare,
                device,
                learner,
                games,
                args,
                describe,
                pool.choice_names,
            )
        seconds["searched"] = time.perf_counter() - started
        started = time.perf_counter()
        records = game_records(environment, ends, plain, learner)
    seconds["recorded"] = time.perf_counter() - started
    seconds["spent"] = {**SPENT, "decisions": stats["decisions"]}
    # A searched game whose answers did not play it again to the digest the search came to.
    stats["unrecorded"] = sum(row["search"]["record"] is None for row in records)
    outcomes = {"win": 1.0, "loss": 0.0, "draw": 0.5}
    screen = screen_of(args)
    by_index = {int(game["index"]): game for game in plain}
    for end in ends:
        game = by_index[end["index"]]
        # What plays it again is in the records.
        for key in ("setup", "answers", "winner"):
            del end[key]
        end["plain_digest"] = str(game["digest"])
        end["plain"] = (
            None
            if end["index"] in stopped
            else outcomes[str(game["outcome"])]
            if game["terminal"]
            else 0.5
        )
    found = {
        "checkpoint": str(args.checkpoint),
        "opponent": str(args.opponent),
        "compare": None if args.compare is None else str(args.compare),
        # The deck whose pilot's play was searched; none, CHECKPOINT's own.
        "pilot": None if args.pilot is None else learner,
        "suite": None if args.suite is None else str(args.suite),
        "lists": None if getattr(args, "lists", None) is None else str(args.lists),
        "follow": None if getattr(args, "follow", None) is None else str(args.follow),
        "case": name,
        "seed": args.seed,
        "per_opponent": args.per_opponent,
        "against": getattr(args, "against", None),
        "candidates": args.candidates,
        "stages": [int(count) for count in args.stages],
        "judge": int(args.judge),
        "kept": args.kept,
        # The bar its answers were taken at: a screen's, for a search by a screen alone.
        "z": args.z if screen is None else screen[1],
        "most": args.most,
        "withhold": list(args.withhold or []),
        # What each seat was shown, the learner's then the other's: what plays a game again
        # by its answers sets its seats up alike (`setup_of`).
        "views": list(views_of(model, held)),
        "horizons": horizons_of(args),
        "to_the_end": bool(getattr(args, "to_the_end", False)),
        "screen": None
        if screen is None
        else {"turns": screen[0], "z": screen[1], "least": screen[2]},
        "copies": args.copies,
        "shards": args.shards,
        "seconds": seconds,
        "played": dict(stats),
        "games": ends,
        "decisions": decisions,
        "records": records,
    }
    if shard is None:
        write_found(args.output, found, getattr(args, "records", None))
        print(report(found), flush=True)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(found) + "\n", encoding="utf8")
        print(f"{shard_of(args)}searched in {seconds['searched'] / 3600:.2f} h", flush=True)


# The records.


def records_path(output: Path) -> Path:
    """Where a search's records are written: beside its output, OUTPUT.records.jsonl."""
    return output.with_suffix(".records.jsonl")


def recorded_game(
    environment: Any, setup: dict[str, Any], answers: list[int]
) -> dict[str, Any] | None:
    """A game's duel played again from its deal, given its answers in order, its record kept: its
    end (`Over` in crates/ygo-env, with its record), or None where the answers do not take it to
    its end, too few or too many, or one of them is refused."""
    from ygo_training.environment import DuelError

    given = 0
    try:
        with environment.start({**setup, "keep_record": True}) as episode:
            while True:
                event = episode.advance()
                if event["decision"] is not None:
                    if given == len(answers):
                        return None
                    episode.choose(int(answers[given]))
                    given += 1
                if event["over"] is not None:
                    return event["over"] if given == len(answers) else None
    except DuelError:
        return None


def plain_winner(game: dict[str, Any]) -> int | None:
    """The seat that won a plain game (`evaluate_games`), 2 for a draw, None where the limit or
    the engine stopped it."""
    if not game["terminal"]:
        return None
    seat = int(game["learner_player"])
    return {"win": seat, "loss": 1 - seat, "draw": 2}[str(game["outcome"])]


def game_records(
    environment: Any, ends: list[dict[str, Any]], plain: list[dict[str, Any]], learner: str
) -> list[dict[str, Any]]:
    """Each game's two duels as the policies' bench keeps a search's row, its record told with
    `policy-bench replay --which search` or `--which baseline` (`story`): the searched duel
    played again from its answers (`recorded_game`), its record kept where it comes to the digest
    the search came to (None otherwise), and the plain duel as it was played. Beside each, its
    winner, turns and digest, and the searched duel's answers, both seats', in order: a searched
    decision's place among them is its `before`. The players are named by their decks."""
    by_index = {int(game["index"]): game for game in plain}
    rows = []
    for end in ends:
        seat = int(end["learner_player"])
        own, opponent = str(end.get("learner", learner)), str(end["opponent"])
        names = [f"Learner ({own})", f"Held ({opponent})"][:: 1 if seat == 0 else -1]
        over = recorded_game(environment, end["setup"], end["answers"])
        if over is not None and str(over["digest"]) != end["digest"]:
            over = None
        game = by_index[int(end["index"])]
        rows.append(
            {
                "index": int(end["index"]),
                # The learner's deck: its pilot, should the bench be asked alongside (--recheck).
                "a": own,
                "b": opponent,
                "seat": seat,
                "seed": int(end["setup"]["seed"]),
                "search": {
                    "record": None if over is None else {**over["record"], "players": names},
                    "winner": end["winner"],
                    "turns": int(end["searched_turns"]),
                    "digest": end["digest"],
                    "answers": [int(answer) for answer in end["answers"]],
                },
                "baseline": {
                    "record": None
                    if game.get("record") is None
                    else {**game["record"], "players": names},
                    "winner": plain_winner(game),
                    "turns": int(game["turns"]),
                    "digest": str(game["digest"]),
                },
            }
        )
    return rows


def write_found(output: Path, found: dict[str, Any], records: Path | None = None) -> None:
    """A search's records, a game a line in its order, in RECORDS (beside the output where not
    given, `records_path`); then its output, which is there only once they are."""
    rows = found.pop("records")
    records = records_path(output) if records is None else records
    for path in (output, records):
        path.parent.mkdir(parents=True, exist_ok=True)
    records.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    output.write_text(json.dumps(found) + "\n", encoding="utf8")


def story(args: argparse.Namespace) -> None:
    """Game GAME of a search told in DIRECTORY: its searched and its plain duel by the policies'
    bench, nothing hidden (game-GAME-search.story.txt, game-GAME-baseline.story.txt), and the
    search's decisions of that game (game-GAME-decisions.txt)."""
    import subprocess

    from ygo_training.edopro_review import BENCH, POLICIES_DIRECTORY

    found = json.loads(args.output.read_text(encoding="utf8"))
    records = args.records or records_path(args.output)
    rows = [
        json.loads(line) for line in records.read_text(encoding="utf8").splitlines() if line.strip()
    ]
    place = next((place for place, row in enumerate(rows) if int(row["index"]) == args.game), None)
    if place is None:
        raise SystemExit(f"no game {args.game} in {records}")
    bench = ROOT / BENCH
    if not bench.is_file():
        raise SystemExit(f"the policies' bench is not built: {bench}")
    args.to.mkdir(parents=True, exist_ok=True)
    stem = args.to / f"game-{args.game:04d}"
    written = []
    for which in ("search", "baseline"):
        if rows[place][which]["record"] is None:
            print(f"the {which} duel of game {args.game} has no record", file=sys.stderr)
            continue
        told_to = Path(f"{stem}-{which}.story.txt").resolve()
        subprocess.run(
            [str(bench), "replay", "--input", str(records.resolve()), "--duel", str(place),
             "--which", which, "--output", str(told_to)],
            cwd=ROOT / POLICIES_DIRECTORY,
            check=True,
        )  # fmt: skip
        written.append(told_to)
    row = rows[place]
    lines = [
        (
            f"Game {args.game} of {args.output}: the learner's seat {row['seat']}, "
            f"{row['a']} against {row['b']}; searched {result_said(row['search'], row['seat'])}, "
            f"plain {result_said(row['baseline'], row['seat'])}."
        ),
        "Each searched decision: its place among the game's answers, both seats', and its turn;",
        "each answer the search played with its chance and its lead over the first choice, in",
        "points, over the worlds both were played in (in a search by a screen alone, by the",
        "value they came to at its horizon); where the first choice was left, the lead of the",
        "answer taken judged in fresh worlds, played to the end.",
        "",
    ]
    for decision in sorted(
        (decision for decision in found["decisions"] if int(decision["game"]) == args.game),
        key=lambda decision: int(decision["before"]),
    ):
        lines += decision_said(decision, by_screen=found.get("screen") is not None)
    told_to = Path(f"{stem}-decisions.txt")
    told_to.write_text("\n".join(lines) + "\n", encoding="utf8")
    written.append(told_to)
    print("\n".join(str(path) for path in written))


def result_said(duel: dict[str, Any], seat: int) -> str:
    """How a recorded duel ended for the learner's seat, in words."""
    winner = duel["winner"]
    ended = (
        "stopped"
        if winner is None
        else "drawn"
        if int(winner) == 2
        else "won"
        if int(winner) == seat
        else "lost"
    )
    return f"{ended} in {duel['turns']} turns"


def decision_said(decision: dict[str, Any], by_screen: bool = False) -> list[str]:
    """A searched decision in words (`story`): each answer played with its chance and its lead
    over the first choice over the worlds both were played in, by their results, or in a search
    by a screen alone by the value they came to at its horizon (`screen_values`), a value's lead
    twice its chance's."""
    by_answer = {int(candidate["answer"]): candidate for candidate in decision["candidates"]}
    first = by_answer[int(decision["first"])]

    def lead_of(candidate: dict[str, Any]) -> tuple[float, float, int]:
        if not by_screen:
            return paired(candidate["results"], first["results"])
        gap, error, worlds = paired(
            screen_values(decision, int(candidate["answer"]), 0),
            screen_values(decision, int(first["answer"]), 0),
        )
        return gap / 2, error / 2, worlds
    lines = [
        (
            f"answer {decision['before']}, turn {decision['turn']}, {decision['kind']} "
            f"({decision['answers']} answers):"
        )
    ]
    for candidate in decision["candidates"]:
        lead, error, worlds = lead_of(candidate)
        mark = (
            "first"
            if candidate is first
            else "TAKEN"
            if int(candidate["answer"]) == int(decision["chosen"])
            else ""
        )
        gap = "" if candidate is first or not worlds else f"{100 * lead:+6.1f} ± {100 * error:4.1f}"
        lines.append(
            f"  {mark:5s} {100 * candidate['chance']:5.1f}%  {gap:15s} {candidate['said']}"
        )
    judged = decision.get("judged")
    if judged:
        # A lead judged in fewer than two worlds that could be dealt has no error.
        error = "" if judged["error"] is None else f" ± {100 * judged['error']:.1f}"
        lines.append(
            f"  judged in {judged['worlds']} fresh worlds: {100 * judged['lead']:+.1f}{error}"
        )
    lines.append("")
    return lines


# The report.

ORDER = [f"under {edge:g}" for edge in BINS] + [f"{BINS[-1]:g} or more"]


def centre_and_error(values: list[float]) -> tuple[float, float]:
    """The mean of `values` and its standard error."""
    count = len(values)
    if not count:
        return 0.0, math.inf
    centre = sum(values) / count
    if count < 2:
        return centre, math.inf
    spread = sum((value - centre) ** 2 for value in values) / (count - 1)
    return centre, math.sqrt(spread / count)


def chance_of(decision: dict[str, Any], answer: int) -> float:
    return next(float(c["chance"]) for c in decision["candidates"] if c["answer"] == answer)


def judged_leads(decisions: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
    """The searched decisions whose answer taken was judged in fresh worlds, with its lead."""
    return [
        (decision, float(decision["judged"]["lead"]))
        for decision in decisions
        if decision.get("judged") and decision["judged"]["worlds"]
    ]


def readings(found: dict[str, Any]) -> dict[str, Any]:
    """What the record's rules read of a search: the leads judged in fresh worlds summed game by
    game, their mean and its standard error (the game the unit); the lead a searched decision;
    and the share of the lead in answers the network gave under 5%."""
    sums = {int(game["index"]): 0.0 for game in found["games"]}
    under = total = 0.0
    for decision, lead in judged_leads(found["decisions"]):
        sums[int(decision["game"])] += lead
        total += lead
        if chance_of(decision, decision["chosen"]) < 0.05:
            under += lead
    lead, error = centre_and_error(list(sums.values()))
    return {
        "lead": lead,
        "error": error,
        "games": len(sums),
        "decisions": len(found["decisions"]),
        "per_decision": total / max(len(found["decisions"]), 1),
        "under_5": under / total if total > 0 else None,
    }


def judged_lines(found: dict[str, Any]) -> list[str]:
    """The leads judged in fresh worlds: a game, by the chance of the answer taken and by the
    kind of decision; and what was found for the games played on."""
    told = readings(found)
    share = (
        "the lead not over zero, no share of it under a chance of 5%"
        if told["under_5"] is None
        else f"{100 * told['under_5']:.0f}% of it in answers under a chance of 5%"
    )
    lines = [
        (
            f"  judged in {found['judge']} fresh worlds: the answers taken lead the first choice "
            f"by {100 * told['lead']:+.2f} ± {100 * told['error']:.2f} points a game "
            f"({told['games']} games), {100 * told['per_decision']:+.3f} a searched decision; "
            f"{share}"
        )
    ]
    games = max(told["games"], 1)
    by_chance, in_chance, by_kind, in_kind = Counter(), Counter(), Counter(), Counter()
    for decision, lead in judged_leads(found["decisions"]):
        label = bin_of(chance_of(decision, decision["chosen"]))
        by_chance[label] += lead
        in_chance[label] += 1
        by_kind[decision["kind"]] += lead
        in_kind[decision["kind"]] += 1
    lines.append(
        "    by the chance of the answer taken, points a game: "
        + ", ".join(
            f"{label} {100 * by_chance[label] / games:+.2f} ({in_chance[label]})" for label in ORDER
        )
    )
    if in_kind:
        lines.append(
            "    by the kind of decision, points a game: "
            + ", ".join(
                f"{kind} {100 * by_kind[kind] / games:+.2f} ({in_kind[kind]})"
                for kind in sorted(in_kind)
            )
        )
    plays = own_plays(found)
    if plays:
        found_points = 100 * told["lead"] * told["games"] / plays * 1000
        lines.append(f"    {found_points:+.3f} points for each 1,000 games played on")
    return lines


def own_plays(found: dict[str, Any]) -> int:
    """The games the search played on of its own: every one played, but with screens beside it
    (HORIZONS) those its stages and judgement made, not those made for the screens alone."""
    decisions = found["decisions"]
    if not any("screens" in decision for decision in decisions):
        return int(found["played"].get("branches", 0))
    first_stage, judge = int(found["stages"][0]), int(found["judge"])
    staged = sum(
        decision["worlds"]
        if candidate["answer"] in decision["played"] and decision["worlds"] > first_stage
        else first_stage
        for decision in decisions
        for candidate in decision["candidates"]
    )
    return staged + sum(
        2 * judge for decision in decisions if judge and decision["chosen"] != decision["first"]
    )


def other_answers(found: dict[str, Any]) -> str | None:
    """Every other answer's lead over the first choice in the worlds every answer was played
    in, by its chance, no threshold: where better play lies, and how much worse the rest is."""
    worlds = int(found["stages"][0])
    lead, count = Counter(), Counter()
    for decision in found["decisions"]:
        by_answer = {candidate["answer"]: candidate for candidate in decision["candidates"]}
        base = by_answer[decision["first"]]["results"][:worlds]
        for candidate in decision["candidates"]:
            if candidate["answer"] == decision["first"]:
                continue
            gap, _, told = paired(candidate["results"][:worlds], base)
            if told:
                label = bin_of(candidate["chance"])
                lead[label] += gap
                count[label] += 1
    if not count:
        return None
    return (
        f"  every other answer in the first {worlds} worlds, its lead over the first choice by "
        "its chance, points a decision: "
        + ", ".join(
            f"{label} {100 * lead[label] / count[label]:+.1f} ({count[label]})"
            for label in ORDER
            if count[label]
        )
    )


def decide(short: dict[str, Any], long: dict[str, Any]) -> str:
    """The record's rules, read on the searches of a short champion (SHORT) and of a long one."""
    a, b = readings(short), readings(long)

    def said(found: dict[str, Any], told: dict[str, Any]) -> str:
        share = "" if told["under_5"] is None else f", {100 * told['under_5']:.0f}% under 5%"
        return (
            f"{found['checkpoint']}: {100 * told['lead']:+.2f} ± {100 * told['error']:.2f} "
            f"points a game{share}"
        )

    over = a["lead"] > 2 * a["error"]
    met = []
    if a["lead"] < 0.01 and not over:
        met.append("route closed: under a point a game, not over zero by two standard errors")
    if over and a["lead"] >= 0.02 and b["lead"] >= 0.5 * a["lead"]:
        met.append(
            "a teacher worth its next gate: two points a game or more, over zero by two "
            "standard errors, and the long champion's lead at least half of it"
        )
    if over and a["under_5"] is not None and a["under_5"] >= 0.5:
        met.append("a floor worth an arm: half of the lead or more in answers under 5%")
    if over and b["lead"] < 0.25 * a["lead"]:
        met.append("a shift only: the long champion's lead under a quarter of the short one's")
    rules = met or ["none of the rules met: not decided"]
    return "\n".join([said(short, a), said(long, b), *(f"  {rule}" for rule in rules)])


# The bars a screen is read at beside the run's own, from the same plays (one-sided 1% and
# 0.1%): a stricter bar takes fewer answers than the run's, each judged already but where it takes
# another than the run's screen did. And the least lead it leaves the first choice for, in points
# of chance (a value's lead is twice its chance's): two answers that come to almost the same
# position read almost the same values in every world, and a lead of a hundredth of a point is
# then many times its standard error.
STRICTER = (2.326, 3.090)
LEAST = (0.0, 0.01, 0.02)


def screen_values(decision: dict[str, Any], answer: int, slot: int) -> list[float | None]:
    """An answer's plays as the screen of the horizon of `slot` read them, world by world, from a
    decision kept (`screened`)."""
    candidate = next(c for c in decision["candidates"] if c["answer"] == answer)
    read: list[float | None] = []
    for play in candidate["plays"]:
        if play is None or play[0] is None:
            read.append(None)
        elif play[1 + slot] is not None:
            read.append(play[1 + slot])
        else:
            read.append(None if play[0] == STOPPED else 2.0 * play[0] - 1.0)
    return read


def fresh_results(decision: dict[str, Any], answer: int) -> list[float | None] | None:
    """An answer's results in the fresh worlds, from a decision kept; none where it was not
    judged."""
    plays = decision["fresh_plays"].get(str(answer))
    return None if plays is None else [None if play is None else play[0] for play in plays]


def screen_pick(
    decision: dict[str, Any], slot: int, z: float, least: float = 0.0
) -> tuple[int, float | None]:
    """The answer the screen of `slot` takes at the bar `z`, from a decision kept, where it leads
    the first choice by LEAST in chance at least, and its lead judged in the fresh worlds: 0 where
    it keeps the first choice, none where the answer it takes was not judged."""
    screen = decision["screens"][slot]
    first = decision["first"]
    ordered = {
        answer: screen_values(decision, answer, slot)[: screen["worlds"]]
        for answer in screen["played"]
    }
    # The answer that leads most of those over the bar: under the least lead, so is every other.
    chosen, lead = decided(ordered, first, z)
    if chosen == first or lead < 2.0 * least:
        return first, 0.0
    taken, base = fresh_results(decision, chosen), fresh_results(decision, first)
    if taken is None or base is None:
        return chosen, None
    lead, _, count = paired(taken, base)
    return chosen, lead if count else 0.0


def screen_lines(found: dict[str, Any]) -> list[str]:
    """With HORIZONS, how each screen's values told the plays' ends, what it found and what it
    would cost. Of the plays that came to the horizon: the share of the results' spread the values
    account for (r²), and paired with the first choice in the same world where their results
    differ, how often the values lie on the side the results do. Its leads judged in the search's
    fresh worlds, summed game by game as the search's are, and their share of the search's on the
    same decisions, at the run's bar and the stricter of STRICTER, each with the least leads of
    LEAST, replayed from the same plays. And the decisions a search of it would play, each play
    stopped at the horizon or its end and its judgement played to the end, against the search's
    own."""
    horizons = [int(horizon) for horizon in found.get("horizons") or []]
    if not horizons:
        return []
    count_at, first_stage = 1 + 2 * len(horizons), int(found["stages"][0])
    decisions = found["decisions"]
    own = readings(found)
    run_z = float(found.get("z", 1.645))
    bars = [run_z, *(z for z in STRICTER if z > run_z)]
    lines = [
        (
            "  screens by a value beside the search, its plays and judgement kept apart (leads "
            "judged in its fresh worlds, points a game):"
        )
    ]

    def stage_plays(decision: dict[str, Any], played: list[int], worlds: int) -> list[list[Any]]:
        """The plays of a decision's stages made by what played `played` on to `worlds`."""
        plays = []
        for candidate in decision["candidates"]:
            on = worlds if candidate["answer"] in played and worlds > first_stage else first_stage
            plays += [play for play in candidate["plays"][:on] if play is not None]
        return plays

    def judged_cost(decision: dict[str, Any], taken: int) -> int:
        """The decisions of the judgement of `taken` beside the first choice, played to the end;
        an answer not judged counted as the first choice's."""
        if taken == decision["first"]:
            return 0
        base = decision["fresh_plays"].get(str(decision["first"])) or []
        other = decision["fresh_plays"].get(str(taken)) or base
        return sum(play[count_at] for play in (*base, *other) if play is not None)

    spent_own = sum(
        play[count_at]
        for decision in decisions
        for play in stage_plays(decision, decision["played"], decision["worlds"])
    ) + sum(judged_cost(decision, decision["chosen"]) for decision in decisions)
    lines.append(
        f"    the search: {100 * own['lead']:+.2f} ± {100 * own['error']:.2f}, "
        f"{0 if own['under_5'] is None else 100 * own['under_5']:.0f}% of it under 5%, the first "
        f"choice left at {sum(d['chosen'] != d['first'] for d in decisions)}; its plays "
        f"{spent_own / 1e6:.1f}M decisions ({spent_own / max(len(decisions), 1):.0f} a searched "
        "decision)"
    )
    for slot, horizon in enumerate(horizons):
        at_value, at_reach = 1 + slot, 1 + len(horizons) + slot
        predicted, results, reached, ended, at, lengths = [], [], 0, 0, 0, 0
        sided = agreed = 0
        for decision in decisions:
            plays = [play for candidate in decision["candidates"] for play in candidate["plays"]]
            plays += [play for judged in decision["fresh_plays"].values() for play in judged]
            for play in plays:
                if play is None or play[0] is None or play[0] == STOPPED:
                    continue
                lengths += play[count_at]
                if play[at_value] is None:
                    ended += 1
                    continue
                reached += 1
                at += play[at_reach]
                predicted.append((play[at_value] + 1.0) / 2.0)
                results.append(play[0])
            first = next(c for c in decision["candidates"] if c["answer"] == decision["first"])
            for candidate in decision["candidates"]:
                if candidate is first:
                    continue
                for mine, base in zip(candidate["plays"], first["plays"], strict=False):
                    if mine is None or base is None or mine[0] is None or base[0] is None:
                        continue
                    if STOPPED in (mine[0], base[0]):
                        continue
                    if mine[0] == base[0]:
                        continue
                    seen = [
                        play[0] if play[at_value] is None else (play[at_value] + 1.0) / 2.0
                        for play in (mine, base)
                    ]
                    sided += 1
                    agreed += (seen[0] - seen[1]) * (mine[0] - base[0]) > 0
        told_line = f"    {horizon} turn{'s' if horizon > 1 else ''}:"
        if predicted:
            told_, results_ = np.asarray(predicted), np.asarray(results)
            spread = float(((results_ - results_.mean()) ** 2).sum())
            r2 = 1.0 - float(((results_ - told_) ** 2).sum()) / spread if spread > 0 else math.nan
            correlation = float(np.corrcoef(told_, results_)[0, 1]) if len(told_) > 1 else math.nan
            told_line += (
                f" {100 * reached / max(reached + ended, 1):.0f}% of the plays came to the "
                f"horizon, at {at / max(reached, 1):.1f} decisions (a play "
                f"{lengths / max(reached + ended, 1):.1f}); its values r² {r2:.3f}, correlation "
                f"{correlation:.3f}; beside the first choice where the results differ, on their "
                f"side {100 * agreed / max(sided, 1):.1f}% ({sided} worlds)"
            )
        lines.append(told_line)
        staged_cost = sum(
            play[count_at] if play[at_reach] is None else play[at_reach]
            for decision in decisions
            for screen in (decision["screens"][slot],)
            for play in stage_plays(decision, screen["played"], screen["worlds"])
        )
        for z, least in ((z, least) for z in bars for least in LEAST):
            sums = {int(game["index"]): 0.0 for game in found["games"]}
            gaps = dict.fromkeys(sums, 0.0)
            under = total = 0.0
            same = other = alone = missed = unjudged = 0
            spent = staged_cost
            for decision in decisions:
                screen = decision["screens"][slot]
                if z == run_z and not least:
                    chosen, judged = screen["chosen"], screen["judged"]
                    lead = float(judged["lead"]) if judged and judged["worlds"] else 0.0
                else:
                    chosen, found_lead = screen_pick(decision, slot, z, least)
                    unjudged += found_lead is None
                    lead = found_lead or 0.0
                own_lead = (
                    float(decision["judged"]["lead"])
                    if decision.get("judged") and decision["judged"]["worlds"]
                    else 0.0
                )
                sums[int(decision["game"])] += lead
                gaps[int(decision["game"])] += lead - own_lead
                total += lead
                left = chosen != decision["first"]
                own_left = decision["chosen"] != decision["first"]
                if left and chance_of(decision, chosen) < 0.05:
                    under += lead
                same += left and chosen == decision["chosen"]
                other += left and own_left and chosen != decision["chosen"]
                alone += left and not own_left
                missed += own_left and not left
                spent += judged_cost(decision, chosen)
            lead, error = centre_and_error(list(sums.values()))
            gap, gap_error = centre_and_error(list(gaps.values()))
            share = f"{100 * lead / own['lead']:.0f}%" if own["lead"] > 0 else "-"
            lines.append(
                f"      at z {z:g}, a lead of {100 * least:g} points or more: {100 * lead:+.2f} ± "
                f"{100 * error:.2f} ({share} of the search's; {100 * gap:+.2f} ± "
                f"{100 * gap_error:.2f} over it), {100 * under / total if total > 0 else 0:.0f}% "
                f"of it under 5%; the first choice left at {same + other + alone} (the search's "
                f"answer {same}, another where it left {other}, where it kept it {alone}; kept "
                f"where the search left {missed})"
                + (f", {unjudged} not judged" if unjudged else "")
                + f"; its plays stopped there {spent / 1e6:.1f}M decisions, "
                f"{spent / max(spent_own, 1):.2f} of the search's"
            )
    return lines


def screened_lines(found: dict[str, Any]) -> list[str]:
    """A search made by a screen alone (--screen): the share of its stages' plays that came to
    the horizon, the rest ended first, and the decisions its plays took, its stages' and its
    judgement's, a searched decision (a search's own are `screen_lines`' "its plays")."""
    count_at = 1 + 2 * len(found["horizons"])
    decisions = found["decisions"]
    staged = judged = came = plays = 0
    for decision in decisions:
        for candidate in decision["candidates"]:
            for play in candidate["plays"]:
                if play is None:
                    continue
                plays += 1
                came += play[0] == STOPPED
                staged += play[count_at]
        judged += sum(
            play[count_at]
            for fresh in decision["fresh_plays"].values()
            for play in fresh
            if play is not None
        )
    searched = max(len(decisions), 1)
    turns = int(found["screen"]["turns"])
    return [
        (
            f"  played to the value {turns} turn{'s' if turns > 1 else ''} on: "
            f"{100 * came / max(plays, 1):.0f}% of its stages' {plays} plays came to it, the rest "
            f"ended first; its plays {(staged + judged) / 1e6:.2f}M decisions, "
            f"{(staged + judged) / searched:.0f} a searched decision (its stages "
            f"{staged / searched:.0f}, its judgement {judged / searched:.0f})"
        )
    ]


def report(found: dict[str, Any], measured: dict[str, Any] | None = None) -> str:
    games = found["games"]
    screen = found.get("screen")
    worlds = "/".join(str(count) for count in found["stages"])
    bar = f"z {found['z']}"
    if screen:
        turns = int(screen["turns"])
        worlds += f" each played to the value {turns} turn{'s' if turns > 1 else ''} on"
        bar += f", a lead of {100 * screen['least']:g} points or more"
    if found.get("judge"):
        worlds += f", judged in {found['judge']} fresh"
    lines = [
        (
            f"{found['checkpoint']} searched{' by its value alone' if screen else ''}, against "
            f"{found['opponent']} held, {len(games)} games of {found['case']}: "
            f"{found['candidates']} answers, worlds {worlds}, {bar}"
        )
    ]
    pairs = [
        (game["searched"], game["plain"])
        for game in games
        if game["searched"] is not None and game["plain"] is not None
    ]
    if pairs:
        gaps = [searched - plain for searched, plain in pairs]
        centre = sum(gaps) / len(gaps)
        spread = (
            math.sqrt(sum((gap - centre) ** 2 for gap in gaps) / (len(gaps) - 1) / len(gaps))
            if len(gaps) > 1
            else math.inf
        )
        plain = 100 * sum(plain for _, plain in pairs) / len(pairs)
        searched = 100 * sum(searched for searched, _ in pairs) / len(pairs)
        lines.append(
            f"  won: plain {plain:.1f}%, searched {searched:.1f}%; searched over plain, game by "
            f"game, {100 * centre:+.2f} ± {100 * spread:.2f} points ({len(pairs)} games)"
        )
    decisions = found["decisions"]
    left = [decision for decision in decisions if decision["chosen"] != decision["first"]]
    lines.append(
        f"  searched {len(decisions)} decisions ({len(decisions) / max(len(games), 1):.1f} a game); "
        f"the first choice left at {len(left)} ({100 * len(left) / max(len(decisions), 1):.1f}%)"
    )
    for kind in sorted({decision["kind"] for decision in decisions}):
        of = [decision for decision in decisions if decision["kind"] == kind]
        moved = sum(decision["chosen"] != decision["first"] for decision in of)
        lines.append(f"    {kind}: {len(of)} searched, left at {moved}")
    if left:
        chance = Counter()
        kinds = Counter()
        for decision in left:
            by_answer = {candidate["answer"]: candidate for candidate in decision["candidates"]}
            taken = by_answer[decision["chosen"]]
            chance[bin_of(taken["chance"])] += 1
            kinds[f"{by_answer[decision['first']]['kind']} -> {taken['kind']}"] += 1
        lines.append(
            "  the answer taken where the first choice was left, by its chance: "
            + ", ".join(f"{label} {chance[label]}" for label in ORDER)
        )
        lines.append(
            "  by kind, first choice -> taken: "
            + ", ".join(f"{pair} {count}" for pair, count in kinds.most_common(8))
        )
    if found.get("judge"):
        lines += judged_lines(found)
    # A search by a screen alone has few results in its stages' worlds: its plays stopped there.
    others = None if screen else other_answers(found)
    if others is not None:
        lines.append(others)
    lines += screened_lines(found) if screen else screen_lines(found)
    beside = [decision for decision in decisions if "compare" in decision]
    if beside:
        moved = [decision for decision in beside if decision["chosen"] != decision["first"]]
        same = [decision for decision in beside if decision["chosen"] == decision["first"]]
        differs = [decision for decision in beside if decision["compare"] != decision["first"]]
        lines.append(
            f"  {found['compare']}'s first choice: the answer taken where the first choice was "
            f"left {sum(d['compare'] == d['chosen'] for d in moved)} of {len(moved)}; the first "
            f"choice where it was kept {sum(d['compare'] == d['first'] for d in same)} of "
            f"{len(same)}; where it is another than the first choice, the search took it "
            f"{sum(d['chosen'] == d['compare'] for d in differs)} of {len(differs)}"
        )
    played = found["played"]
    lines.append(
        f"  played on: {played.get('branches', 0)} games from their decisions, "
        f"{played.get('decisions', 0)} decisions "
        f"({played.get('decisions', 0) / max(len(decisions), 1):.0f} a searched decision); "
        f"{played.get('strayed', 0)} came to another "
        f"decision, {played.get('failed', 0)} stopped by the engine, "
        f"{played.get('undealt', 0)} of them where the world could not be dealt; "
        f"{found['seconds'].get('searched', 0) / 3600:.2f} h searching"
        + (
            ""
            if "unrecorded" not in played
            else f"; {played['unrecorded']} searched games not played again to their digest"
        )
    )
    if "spent" in found["seconds"]:
        # Each process's time where the games were shared out among several.
        searching = sum(found["seconds"].get("by_shard") or [found["seconds"].get("searched", 0)])
        lines.append(spent_line(found["seconds"]["spent"], searching))
    if measured is not None:
        record = measured["records"][0]
        outcomes = record["evaluation_suite"][found["case"]]["outcomes"]
        value = {"win": 1.0, "loss": 0.0, "draw": 0.5}
        alike_ends = sum(value.get(outcomes[game["index"]], 0.5) == game["plain"] for game in games)
        lines.append(
            f"  the plain games ended as in the measure {alike_ends} of {len(games)} times "
            f"({record['checkpoint']})"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    playing = commands.add_parser("play")
    playing.add_argument("output", type=Path)
    playing.add_argument("--checkpoint", type=Path, required=True)
    playing.add_argument("--opponent", type=Path, required=True)
    games_of = playing.add_mutually_exclusive_group(required=True)
    games_of.add_argument("--suite", type=Path)
    games_of.add_argument("--lists", type=Path,
                          help="GAMES games among the lists of this folder, each seat on any alike")
    games_of.add_argument("--follow", type=Path, metavar="GAMES",
                          help="games played before, searched at every decision as they were played")
    playing.add_argument("--case")
    playing.add_argument("--per-opponent", type=int, default=1)
    playing.add_argument("--against", type=lambda told: told.split(","), metavar="DECKS",
                         help="of the suite's games, those against these decks alone, by commas")
    playing.add_argument("--games", type=int)
    playing.add_argument("--compare", type=Path)
    playing.add_argument("--pilot", nargs="?", const="", metavar="DECK",
                         help="the learner's seat is a pilot's, its deck's or DECK's with the "
                         "learner's list: its play is searched, and played on from by CHECKPOINT")
    playing.add_argument("--candidates", type=int, default=6)
    playing.add_argument("--stages", type=int, nargs="+", default=[8, 32])
    playing.add_argument("--judge", type=int, default=32)
    playing.add_argument("--kept", type=int, default=2)
    playing.add_argument("--z", type=float, default=1.645)
    playing.add_argument("--most", type=int)
    playing.add_argument("--seed", type=int, default=2012)
    playing.add_argument("--withhold", nargs="+", choices=sorted(MOMENTS),
                         help="the learner's seat withholds the chain windows of these moments")
    playing.add_argument("--horizons", type=int, nargs="+",
                         help="beside the search, the screens a value this many turns on would make")
    playing.add_argument("--to-the-end", action="store_true",
                         help="the plays made for the screens alone played to the game's end")
    playing.add_argument("--screen", type=float, nargs="*", metavar="TURNS BAR LEAST",
                         help="the search made by the screen of a value TURNS on alone, at a bar of "
                         "BAR standard errors and a lead of LEAST points or more (alone: 2 3.09 2)")
    playing.add_argument("--limit", type=int, default=4096)
    playing.add_argument("--threads", type=int, default=24)
    playing.add_argument("--slots", type=int, default=256, help="a thread's duels in the plain games")
    playing.add_argument("--copies", type=int, default=8,
                         help="the duels each searched game is played in, a stage's plays shared among them")
    playing.add_argument("--shards", type=int, default=3,
                         help="the processes the games are shared out among, each with its share of the threads")
    playing.add_argument("--device", default="cuda")
    playing.add_argument("--records", type=Path,
                         help="where each game's records are written (OUTPUT.records.jsonl)")
    telling = commands.add_parser("story")
    telling.add_argument("output", type=Path)
    telling.add_argument("--game", type=int, required=True)
    telling.add_argument("--to", type=Path, required=True)
    telling.add_argument("--records", type=Path, help="the search's records (OUT.records.jsonl)")
    reading = commands.add_parser("report")
    reading.add_argument("output", type=Path)
    reading.add_argument("--measured", type=Path)
    deciding = commands.add_parser("decide")
    deciding.add_argument("short", type=Path)
    deciding.add_argument("long", type=Path)
    args = parser.parse_args()
    if args.command == "play":
        if args.shards < 1:
            raise SystemExit("one process at least")
        if args.candidates < 2 or not args.stages or sorted(args.stages) != args.stages:
            raise SystemExit("two answers or more, and stages of worlds that grow")
        if args.judge < 0:
            raise SystemExit("no fewer than no fresh worlds")
        if args.screen is not None:
            if len(args.screen) not in (0, 3):
                raise SystemExit("a screen is its turns, its bar and its least lead, or none named")
            if args.horizons or args.to_the_end:
                raise SystemExit("a search by a screen alone has no screens beside it")
            turns = screen_of(args)[0]
            if turns < 1 or turns != (args.screen or [turns])[0]:
                raise SystemExit("a screen reads its value a whole number of turns on, one or more")
        play(args)
    elif args.command == "story":
        story(args)
    elif args.command == "decide":
        print(
            decide(
                json.loads(args.short.read_text(encoding="utf8")),
                json.loads(args.long.read_text(encoding="utf8")),
            )
        )
    else:
        found = json.loads(args.output.read_text(encoding="utf8"))
        measured = (
            None if args.measured is None else json.loads(args.measured.read_text(encoding="utf8"))
        )
        print(report(found, measured))


if __name__ == "__main__":
    main()

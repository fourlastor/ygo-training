"""A search with the network as its judge (experiments/2026-11-29-network-search.md).

    .venv/bin/python tools/network_search.py play OUT.json --checkpoint CHECKPOINT \\
        --opponent OPPONENT --suite SUITE [--case NAME] [--per-opponent 1] [--games N] \\
        [--compare OTHER] [--candidates 6] [--stages 8 32] [--judge 32] [--kept 2] \\
        [--z 1.645] [--most N] [--withhold MOMENT ...] [--threads 24] [--slots 256] [--device cuda]
    .venv/bin/python tools/network_search.py report OUT.json [--measured MEASURE.json]
    .venv/bin/python tools/network_search.py decide SHORT.json LONG.json

`play` takes, of the suite's case (its primary unless CASE names another, one played against
a checkpoint), PER_OPPONENT games against each opponent deck, on the deals a measure of the
suite plays them on (seed 2012; the first GAMES of them with --games), CHECKPOINT in the
learner's seat and OPPONENT held in the other, both at their first choice: once so, the plain
games, and once with CHECKPOINT's seat searched (at most MOST of its decisions a game with
--most).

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
comes to it by the game's own answers; one that comes to another decision (none should) or
that the engine stops counts in no world. With COMPARE, the first choice of that checkpoint at
each searched decision is kept beside it. With WITHHOLD (draw, standby, main-end, battle-start,
battle-end, end), the learner's seat passes the chain windows of those moments without asking, in
the plain games, the searched ones and every game played on (`SeatSetup::chain_withhold` in
crates/ygo-env): they are never searched.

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
import sys
import time
from collections import Counter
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
# The pool's groups: the games, and what is played on from their decisions.
GAMES, BRANCHES = 0, 1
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


def result(over: dict[str, Any], seat: int) -> float | None:
    """How a game ended for `seat`: 1 won, 0 lost, a half drawn or stopped by the limit; None
    where the engine stopped it (a world that could not be dealt among the reasons)."""
    if over.get("failure") is not None:
        return None
    winner = over.get("winner")
    if winner is None or int(winner) == 2:
        return 0.5
    return 1.0 if int(winner) == seat else 0.0


def candidates(view: dict[str, Any], scores: np.ndarray, count: int) -> list[int]:
    """The `count` likeliest answers of a decision by the network's scores, copies of one card
    alike counted once (the likelier kept), the first choice first."""
    offered = len(view["choices"])
    order = sorted(range(offered), key=lambda index: -float(scores[index]))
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


def setup_of(learner: str, game: dict[str, Any], limit: int, withhold: int = 0) -> dict[str, Any]:
    """A game's duel as an evaluation sets it up (`ygo_training.pool.evaluate_games`): the
    learner's seat and the held checkpoint's, both asked; the learner's withholding the chain
    windows of the moments of WITHHOLD (`SeatSetup::chain_withhold` in crates/ygo-env)."""
    seat = int(game["learner_player"])
    opponent = str(game["opponent"])
    seats: list[dict[str, Any]] = [{"control": "caller"}, {"control": "caller"}]
    if withhold:
        seats[seat]["chain_withhold"] = int(withhold)
    return {
        "seed": int(game["seed"]),
        "decks": [learner, opponent] if seat == 0 else [opponent, learner],
        "seats": seats,
        "limit": int(limit),
    }


# The moments of a turn whose chain windows the learner's seat may withhold (`moment` in
# crates/ygo-env/src/episode.rs).
MOMENTS = {"draw": 0x1, "standby": 0x2, "main-end": 0x4, "battle-start": 0x8, "battle-end": 0x10, "end": 0x20}


def withheld_moments(args: argparse.Namespace) -> int:
    """The engine's timings of the moments --withhold names, together."""
    withhold = 0
    for name in getattr(args, "withhold", None) or []:
        withhold |= MOMENTS[name]
    return withhold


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


def finished(pool: Any, group: int) -> Any:
    """`pool.finish(group)`, where its time went kept in `SPENT`."""
    began = time.perf_counter()
    round_ = pool.finish(group)
    name = "games" if group == GAMES else "branches"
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
    for name in ("games", "branches"):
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
    rest = seconds - network - sum(spent.get(f"{name}_finish_seconds", 0.0) for name in ("games", "branches"))
    sizes = ", ".join(
        f"{label} {spent.get(f'branches_rounds {label}', 0):.0f} "
        f"({100 * spent.get(f'branches_decisions {label}', 0) / max(spent.get('decisions', 1), 1):.0f}% of decisions)"
        for label in [f"under {edge}" for edge in ROUND_SIZES] + [f"{ROUND_SIZES[-1]} or more"]
    )
    replayed = spent.get("replayed", 0)
    return (
        f"  where the time went: the network {100 * network / seconds:.0f}% "
        f"({spent.get('network_passes', 0):.0f} passes, {spent.get('network_decisions', 0):.0f} decisions); "
        + "; ".join(parts)
        + f"; the rest here {100 * rest / seconds:.0f}%\n"
        f"  branches' rounds by their decisions: {sizes}; of the decisions played on, "
        f"{100 * replayed / max(spent.get('decisions', 1), 1):.0f}% the game played again to its decision"
    )


def first_choices(network: Any, arrays: dict[str, np.ndarray], rows: Any, device: str) -> Any:
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        return np.zeros(0, dtype=np.int64)
    return scores_of(network, arrays, rows, device).argmax(-1)


def play_branches(
    pool: Any,
    networks: tuple[Any, Any],
    device: str,
    games: list[dict[str, Any]],
    plan: list[tuple[dict[str, Any], int, int | None]],
    stats: Counter,
) -> None:
    """Each of `plan` (a searched decision, an answer, a world) played on from its decision: the
    game played again to it by its own answers, the world dealt there (none at `ACTUAL`: the
    game's own world, its chance going on as it would) and the answer given, then the searching
    checkpoint's seat and the held one's at their first choices; its result for the searching
    seat kept under the answer and the world."""
    if not plan:
        return
    model, held = networks
    branches = []
    for task, answer, world in plan:
        game = games[task["game"]]
        branches.append(
            {
                "task": task,
                "answer": answer,
                "world": world,
                "answers": game["answers"],
                "cut": task["cut"],
                "seat": int(game["game"]["learner_player"]),
                "seed": None
                if world is ACTUAL
                else world_seed(int(game["game"]["seed"]), task["engine_answer"], world),
                "step": 0,
                "came": None,
            }
        )
    first = pool.submit([games[task["game"]]["setup"] for task, _, _ in plan])
    waiting = {first + offset: branch for offset, branch in enumerate(branches)}
    stats["branches"] += len(branches)
    pool.begin(BRANCHES, ())
    round_ = finished(pool, BRANCHES)
    while True:
        for over in round_.finished:
            branch = waiting.pop(int(over["duel"]))
            value = result(over, branch["seat"]) if branch["came"] else None
            stats["strayed"] += int(branch["came"] is False)
            failure = over.get("failure")
            stats["failed"] += int(failure is not None)
            # A world the engine could not deal (`Episode::deal`): no result, as a world that
            # failed, but counted apart.
            stats["undealt"] += int(str(failure or "").startswith(UNDEALT))
            branch["task"]["results"][branch["answer"]][branch["world"]] = value
        # The games waiting in the other group count among those in flight.
        if not waiting:
            break
        if not len(round_):
            raise SystemExit(f"{len(waiting)} games played on neither ended nor asked")
        chosen = np.zeros(len(round_), dtype=np.int64)
        own, theirs = [], []
        mask = round_.arrays["action_mask"]
        for row, duel in enumerate(round_.duel.tolist()):
            branch = waiting[duel]
            step = branch["step"]
            branch["step"] = step + 1
            if step < branch["cut"]:
                chosen[row] = branch["answers"][step]
                stats["replayed"] += 1
                continue
            if step == branch["cut"]:
                task = branch["task"]
                branch["came"] = (
                    int(round_.answer[row]) == task["engine_answer"]
                    and int(round_.arrays["decision_kind"][row]) == task["kind"]
                    and int(mask[row].sum()) == task["offered"]
                )
                if branch["came"]:
                    if branch["seed"] is not None:
                        pool.deal(duel, branch["seed"])
                    chosen[row] = branch["answer"]
                    continue
            (own if int(round_.player[row]) == branch["seat"] else theirs).append(row)
        stats["decisions"] += len(round_)
        chosen[own] = first_choices(model, round_.arrays, own, device)
        chosen[theirs] = first_choices(held, round_.arrays, theirs, device)
        pool.begin(BRANCHES, chosen.astype(np.uint32))
        round_ = finished(pool, BRANCHES)
    taken = pool.failed()
    stats["failures_told"] += len(taken)


def search(
    pool: Any,
    networks: tuple[Any, Any],
    device: str,
    games: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    args: argparse.Namespace,
    stats: Counter,
) -> None:
    """The answers of the searched decisions `tasks`, stage by stage (`staged`, `decided`)."""
    stages = [int(count) for count in args.stages]
    for task in tasks:
        task["results"] = {answer: {} for answer in task["candidates"]}
        task["played"] = list(task["candidates"])
        task["worlds"] = stages[0]
    plan = [
        (task, answer, world)
        for task in tasks
        for answer in task["candidates"]
        for world in range(stages[0])
    ]
    play_branches(pool, networks, device, games, plan, stats)
    for done, total in pairwise(stages):
        plan = []
        for task in tasks:
            if task["worlds"] < done:
                continue
            ordered = {answer: in_order(task["results"][answer], done) for answer in task["played"]}
            going = staged(ordered, task["first"], args.kept)
            task["played"] = going or [task["first"]]
            if going:
                task["worlds"] = total
                plan += [(task, answer, world) for answer in going for world in range(done, total)]
        play_branches(pool, networks, device, games, plan, stats)
    for task in tasks:
        ordered = {
            answer: in_order(task["results"][answer], task["worlds"]) for answer in task["played"]
        }
        task["chosen"], task["lead"] = decided(ordered, task["first"], args.z)
    # Judged: where the first choice was left, the answer taken and the first choice again, in
    # worlds no stage dealt.
    start, judge = stages[-1], int(args.judge)
    left = [task for task in tasks if judge and task["chosen"] != task["first"]]
    plan = [
        (task, answer, world)
        for task in left
        for answer in (task["first"], task["chosen"])
        for world in range(start, start + judge)
    ]
    play_branches(pool, networks, device, games, plan, stats)
    for task in tasks:
        task["judged"] = None
    for task in left:
        task["fresh"] = {
            answer: in_order(task["results"][answer], judge, start)
            for answer in (task["first"], task["chosen"])
        }
        lead, error, count = paired(task["fresh"][task["chosen"]], task["fresh"][task["first"]])
        task["judged"] = {
            "lead": lead,
            "error": error if math.isfinite(error) else None,
            "worlds": count,
        }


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
    """The games with the learner's seat searched: each game's end and answers, every searched
    decision as it was decided, and what was played to decide them."""
    model, held = networks
    stats: Counter = Counter()
    played = [
        {"game": game, "setup": setup_of(learner, game, args.limit, withheld_moments(args)), "answers": [], "over": None}
        for game in games
    ]
    first = pool.submit([game["setup"] for game in played], show=True)
    searched_in = [0] * len(played)
    decisions: list[dict[str, Any]] = []
    pool.begin(GAMES, ())
    round_ = finished(pool, GAMES)
    began = time.perf_counter()
    while True:
        for over in round_.finished:
            played[int(over["duel"]) - first]["over"] = over
        going = sum(game["over"] is None for game in played)
        if not going:
            break
        if not len(round_):
            raise SystemExit(f"{going} games neither ended nor asked")
        places = (round_.duel - first).tolist()
        players = round_.player.tolist()
        own = np.array(
            [
                row
                for row, place in enumerate(places)
                if players[row] == int(played[place]["game"]["learner_player"])
            ],
            dtype=np.int64,
        )
        theirs = np.setdiff1d(np.arange(len(round_)), own)
        chosen = np.zeros(len(round_), dtype=np.int64)
        chosen[theirs] = first_choices(held, round_.arrays, theirs, device)
        tasks = []
        if len(own):
            scores = scores_of(model, round_.arrays, own, device)
            chosen[own] = scores.argmax(-1)
            for position, row in enumerate(own.tolist()):
                place = places[row]
                view = round_.views[row]
                kind = int(round_.arrays["decision_kind"][row])
                if args.most is not None and searched_in[place] >= args.most:
                    continue
                if not searchable(view, kind):
                    continue
                listed = candidates(view, scores[position], args.candidates)
                if len(listed) < 2:
                    continue
                searched_in[place] += 1
                logits = scores[position][: len(view["choices"])]
                finite = np.isfinite(logits)
                chances = np.zeros(len(logits))
                chances[finite] = np.exp(logits[finite] - logits[finite].max())
                chances /= chances.sum()
                tasks.append(
                    {
                        "game": place,
                        "row": row,
                        "cut": len(played[place]["answers"]),
                        "engine_answer": int(round_.answer[row]),
                        "kind": kind,
                        "offered": int(round_.arrays["action_mask"][row].sum()),
                        "first": int(chosen[row]),
                        "candidates": listed,
                        "chances": chances,
                        "view": view,
                        "kinds": [
                            choice_names.get(int(round_.arrays["action_kind"][row, answer]), "?")
                            for answer in range(len(view["choices"]))
                        ],
                    }
                )
        if tasks:
            if compare is not None:
                beside = first_choices(
                    compare, round_.arrays, [task["row"] for task in tasks], device
                )
                for task, other in zip(tasks, beside.tolist(), strict=True):
                    task["compare"] = int(other)
            search(pool, networks, device, played, tasks, args, stats)
            for task in tasks:
                chosen[task["row"]] = task["chosen"]
                decisions.append(told(task, played, describe))
        for row, place in enumerate(places):
            played[place]["answers"].append(int(chosen[row]))
        stats["game_decisions"] += len(round_)
        if SPENT["games_rounds"] % 25 == 0:
            spent = {**SPENT, "replayed": stats["replayed"], "decisions": stats["decisions"]}
            print(
                f"{SPENT['games_rounds']:.0f} rounds of the games, {len(decisions)} decisions searched, "
                f"{going} games going, {(time.perf_counter() - began) / 3600:.2f} h\n"
                + spent_line(spent, time.perf_counter() - began),
                flush=True,
            )
        pool.begin(GAMES, chosen.astype(np.uint32))
        round_ = finished(pool, GAMES)
    ends = []
    for game, searched in zip(played, searched_in, strict=True):
        seat = int(game["game"]["learner_player"])
        ends.append(
            {
                "index": int(game["game"]["index"]),
                "opponent": str(game["game"]["opponent"]),
                "learner_player": seat,
                "searched": result(game["over"], seat),
                "searched_turns": int(game["over"]["turns"]),
                "decisions_searched": searched,
            }
        )
    return ends, decisions, stats


def told(task: dict[str, Any], played: list[dict[str, Any]], describe: Any) -> dict[str, Any]:
    """A searched decision as the output keeps it."""
    view = task["view"]
    game = played[task["game"]]["game"]
    chances = task["chances"]
    worlds = task["worlds"]
    kept = {
        "game": int(game["index"]),
        "opponent": str(game["opponent"]),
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
                "results": in_order(task["results"][answer], worlds),
            }
            for answer in task["candidates"]
        ],
    }
    if "fresh" in task:
        kept["fresh"] = {str(answer): values for answer, values in task["fresh"].items()}
    if "compare" in task:
        kept["compare"] = task["compare"]
        kept["compare_said"] = describe(view, task["compare"])
    return kept


def suite_games(args: argparse.Namespace) -> tuple[str, str, list[dict[str, Any]]]:
    """The games of the suite's case (its primary unless --case names another, one played
    against a checkpoint): PER_OPPONENT against each opponent deck, on the deals a measure of
    the suite plays them on (the first GAMES with --games). Its name, its learner and them."""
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
    if args.games is not None:
        games = games[: args.games]
    return name, learner, games


def play(args: argparse.Namespace) -> None:
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.pool import DuelPool, evaluate_games

    device = args.device
    model = load_inference_model(args.checkpoint, device=device)[0].eval()
    held = load_inference_model(args.opponent, device=device)[0].eval()
    compare = None
    if args.compare is not None:
        compare = load_inference_model(args.compare, device=device)[0].eval()
    name, learner, games = suite_games(args)
    print(f"{len(games)} games of {name}", flush=True)
    started = time.perf_counter()
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        plain = evaluate_games(
            pool, model, device, learner=learner, assignments=games, limit=args.limit, held=held,
            chain_withhold=withheld_moments(args),
        )
        # A plain game the engine stopped counts in no pair, as a searched one.
        stopped = {int(failed["index"]) for failed in pool.failed() if "index" in failed}
    seconds = {"plain": time.perf_counter() - started}
    print(f"plain games played in {seconds['plain']:.0f} s", flush=True)
    started = time.perf_counter()
    SPENT.clear()
    with Environment(ROOT) as environment:
        describe = describer(environment)
        with DuelPool(ROOT, threads=args.threads, slots=args.slots, groups=2) as pool:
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
    seconds["spent"] = {**SPENT, "replayed": stats["replayed"], "decisions": stats["decisions"]}
    outcomes = {"win": 1.0, "loss": 0.0, "draw": 0.5}
    by_index = {int(game["index"]): game for game in plain}
    for end in ends:
        game = by_index[end["index"]]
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
        "suite": str(args.suite),
        "case": name,
        "seed": args.seed,
        "per_opponent": args.per_opponent,
        "candidates": args.candidates,
        "stages": [int(count) for count in args.stages],
        "judge": int(args.judge),
        "kept": args.kept,
        "z": args.z,
        "most": args.most,
        "withhold": list(args.withhold or []),
        "seconds": seconds,
        "played": dict(stats),
        "games": ends,
        "decisions": decisions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found) + "\n", encoding="utf8")
    print(report(found), flush=True)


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
    branches = found["played"].get("branches", 0)
    if branches:
        found_points = 100 * told["lead"] * told["games"] / branches * 1000
        lines.append(f"    {found_points:+.3f} points for each 1,000 games played on")
    return lines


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


def report(found: dict[str, Any], measured: dict[str, Any] | None = None) -> str:
    games = found["games"]
    worlds = "/".join(str(count) for count in found["stages"])
    if found.get("judge"):
        worlds += f", judged in {found['judge']} fresh"
    lines = [
        (
            f"{found['checkpoint']} searched, against {found['opponent']} held, "
            f"{len(games)} games of {found['case']}: {found['candidates']} answers, "
            f"worlds {worlds}, z {found['z']}"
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
    others = other_answers(found)
    if others is not None:
        lines.append(others)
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
        f"{played.get('decisions', 0)} decisions; {played.get('strayed', 0)} came to another "
        f"decision, {played.get('failed', 0)} stopped by the engine, "
        f"{played.get('undealt', 0)} of them where the world could not be dealt; "
        f"{found['seconds'].get('searched', 0) / 3600:.2f} h searching"
    )
    if "spent" in found["seconds"]:
        lines.append(spent_line(found["seconds"]["spent"], found["seconds"].get("searched", 0)))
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
    playing.add_argument("--suite", type=Path, required=True)
    playing.add_argument("--case")
    playing.add_argument("--per-opponent", type=int, default=1)
    playing.add_argument("--games", type=int)
    playing.add_argument("--compare", type=Path)
    playing.add_argument("--candidates", type=int, default=6)
    playing.add_argument("--stages", type=int, nargs="+", default=[8, 32])
    playing.add_argument("--judge", type=int, default=32)
    playing.add_argument("--kept", type=int, default=2)
    playing.add_argument("--z", type=float, default=1.645)
    playing.add_argument("--most", type=int)
    playing.add_argument("--seed", type=int, default=2012)
    playing.add_argument("--withhold", nargs="+", choices=sorted(MOMENTS),
                         help="the learner's seat withholds the chain windows of these moments")
    playing.add_argument("--limit", type=int, default=4096)
    playing.add_argument("--threads", type=int, default=24)
    playing.add_argument("--slots", type=int, default=256)
    playing.add_argument("--device", default="cuda")
    reading = commands.add_parser("report")
    reading.add_argument("output", type=Path)
    reading.add_argument("--measured", type=Path)
    deciding = commands.add_parser("decide")
    deciding.add_argument("short", type=Path)
    deciding.add_argument("long", type=Path)
    args = parser.parse_args()
    if args.command == "play":
        if args.candidates < 2 or not args.stages or sorted(args.stages) != args.stages:
            raise SystemExit("two answers or more, and stages of worlds that grow")
        if args.judge < 0:
            raise SystemExit("no fewer than no fresh worlds")
        play(args)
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

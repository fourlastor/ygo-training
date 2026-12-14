"""Duels a seat could have won: a search that sees what the seat could not finds them cheaply, and a
fair one keeps those it could have won for what it saw (agreed on 2026-12-08).

    .venv/bin/python tools/winnable_duels.py find OUT.json --checkpoint CHECKPOINT \\
        --opponent OPPONENT --suite SUITE [--case NAME] [--per-opponent 1] [--games N] \\
        [--last-turns K] [--candidates 6] [--judge 32] [--most-finds N] [--copies 8] \\
        [--threads 24] [--slots 256] [--device cuda]
    .venv/bin/python tools/winnable_duels.py report OUT.json [--z 1.645]

`find` plays, of the suite's case (its primary unless CASE names another, one played against a
checkpoint), PER_OPPONENT games against each opponent deck, on the deals a measure of the suite
plays them on (seed 2012; the first GAMES of them with --games), CHECKPOINT in the learner's
seat and OPPONENT held in the other, both at their first choice: the games as a measure plays
them.

In each game CHECKPOINT's seat lost, at each Main or Battle Phase command, chain window and
yes-or-no question of that seat, the first decision of its transaction, with two answers or more
among its CANDIDATES likeliest (copies of a card counted once; `tools/network_search.py`'s
decisions), every one of them but the answer given is played on from there in the game's own
world: nothing dealt again, the engine's chance going on as it would, both seats then at their
first choice, as the credit measurement's greedy pairs played them. Each is one play, as the
game's own world is one. With --last-turns, only the decisions at most K turns before the
game's last (the game's turns less the decision's turn, at most K) are. An answer that wins is a
find: the game was winnable in hindsight. As a check, the answer given at the first decision
searched in each lost game is played on the same way: it ends as the game did.

Each find is then judged fairly: it and the answer given are played on in JUDGE worlds dealt
again from what the seat could see (`Episode::deal`: the order of its own Deck, the other
player's Deck, hand, Set Spells and Traps and the Set monsters it does not know, and the
engine's chance), both seats at their first choice after, as the network search judges an
answer in fresh worlds; the given answer's worlds are a decision's, shared by its finds. With
--most-finds, only the first that many finds of a game are judged.

Every play is made in place, as the network search makes its plays (`Pool::save` and
`Pool::resume`): a lost game is played again by its own answers in up to COPIES duels, its plays
dealt to them in turn in the order of its decisions, and each duel saves a decision it has plays
of and plays them one after another from it, none from the deal, then goes on with the game's own
answer there, or after its last plays is let go.

`report` tells, of the games lost: those with a find (winnable in hindsight); those where a find
leads the answer given in the fresh worlds by Z standard errors, Z raised by Bonferroni's
correction for the finds tested in the game (judged in two worlds or more) so that the game,
not each find, is held to the level Z gives one (losses of skill: one answer would have done
better for what the seat could see); those whose finds do not (of hindsight only); and those
with none (nothing found by one answer). Beside: how many games would be of skill by chance
alone (each find's results in its worlds, found less given, their signs drawn at random); the
finds' mean lead in fresh worlds, game by game, which a find's own few worlds cannot tell
alone, each game's last find's, and by the turns between the decision and the game's last (a
win in hindsight far from the end is mostly the engine's chance and the hidden cards); the fair
rates of the answers found and given; the finds by kind of decision and by the chance the
network gave them; the check; and what was played.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from network_search import (
    ACTUAL,
    ORDER,
    SEARCHED,
    UNDEALT,
    bin_of,
    candidates,
    centre_and_error,
    first_choices,
    in_order,
    paired,
    result,
    scores_of,
    searchable,
    setup_of,
    suite_games,
    world_seed,
)

# A game's result for the searched seat: lost, and won.
LOST, WON = 0.0, 1.0
# The turns between a decision and its game's end the report tells finds' leads by.
LEFT = ((0, 1), (2, 3), (4, 7), (8, None))
# The draws of random signs that tell how many games chance alone makes of skill.
DRAWS = 200
# The pool's one group: the games, and the games played on from their decisions.
GROUP = 0
# The duels of a game its plays on from its decisions are shared out among, at most.
COPIES = 8


def play_in_place(
    pool: Any,
    networks: tuple[Any, Any],
    device: str,
    games: list[dict[str, Any]],
    plan: list[tuple[dict[str, Any], int, int | None]],
    stats: Counter,
    copies: int = COPIES,
) -> None:
    """Each of `plan` (a searched decision, an answer, a world) played on from its decision in
    place, as the network search plays an answer on (`Pool::save` and `Pool::resume` in
    crates/ygo-env): the world dealt there (none at `ACTUAL`: the game's own world, its chance
    going on as it would) and the answer given, then the searching checkpoint's seat and the held
    one's at their first choices to the end; its result for the searching seat kept under the
    answer and the world.

    A game's plays, in the order of its decisions, are dealt in turn to up to `copies` duels of it,
    each the game played again by its own answers, checked to come to each decision it has plays
    of. There it saves the decision and plays them one after another, each from the decision, none
    from the deal; then it goes on with the game's own answer there, or after its last plays it is
    let go."""
    if not plan:
        return
    model, held = networks
    # Each game's plays in the order of its decisions, then dealt to its duels in turn.
    of_game: dict[int, list[tuple[dict[str, Any], int, int | None]]] = defaultdict(list)
    for task, answer, world in sorted(plan, key=lambda play: (play[0]["game"], play[0]["cut"])):
        of_game[task["game"]].append((task, answer, world))
    duels = []
    for place, plays in of_game.items():
        count = max(1, min(int(copies), len(plays)))
        for copy in range(count):
            mine: dict[int, list[tuple[dict[str, Any], int, int | None]]] = defaultdict(list)
            for task, answer, world in plays[copy::count]:
                mine[task["cut"]].append((task, answer, world))
            duels.append(
                {
                    "game": place,
                    "plays": mine,
                    "cuts": deque(sorted(mine)),
                    "step": 0,
                    "queue": deque(),
                    "running": None,
                    "cut": None,
                    "strayed": False,
                }
            )
    first = pool.submit([games[duel["game"]]["setup"] for duel in duels])
    by_number = {first + offset: duel for offset, duel in enumerate(duels)}
    stats["branches"] += len(plan)
    stats["duels"] += len(duels)

    def seed_of(task: dict[str, Any], world: int | None) -> int | None:
        if world is ACTUAL:
            return None
        return world_seed(int(games[task["game"]]["game"]["seed"]), task["engine_answer"], world)

    def unplayed(duel: dict[str, Any]) -> int:
        """A duel's plays it did not come to, or did not end: no result."""
        left = list(duel["queue"])
        if duel["running"] is not None:
            left.append(duel["running"])
        for cut in duel["cuts"]:
            left += duel["plays"][cut]
        duel["queue"].clear()
        duel["cuts"].clear()
        duel["running"] = None
        for task, answer, world in left:
            task["results"][answer][world] = None
        return len(left)

    going = len(duels)
    letting_go = False
    pool.begin(GROUP, ())
    while True:
        round_ = pool.finish(GROUP)
        for over in round_.finished:
            number = int(over["duel"])
            duel = by_number[number]
            failure = over.get("failure")
            if not over.get("parked"):
                # The game played again ended before its last plays: they have no result.
                stats["failed" if failure is not None else "strayed"] += unplayed(duel)
                going -= 1
                continue
            task, answer, world = duel["running"]
            stats["failed"] += int(failure is not None)
            # A world the engine could not deal (`Episode::deal`): no result, as a world that
            # failed, but counted apart.
            stats["undealt"] += int(str(failure or "").startswith(UNDEALT))
            seat = int(games[duel["game"]]["game"]["learner_player"])
            task["results"][answer][world] = result(over, seat)
            if duel["queue"]:
                task, answer, world = duel["queue"].popleft()
                pool.resume(number, answer, seed_of(task, world))
                duel["running"] = (task, answer, world)
            elif duel["cuts"]:
                cut = duel["cut"]
                pool.resume(number, games[duel["game"]]["answers"][cut], None, release=True)
                duel["running"] = None
                duel["step"] = cut + 1
            else:
                pool.release(number)
                duel["running"] = None
                going -= 1
                letting_go = True
        rows = len(round_)
        if going and not rows and not round_.finished:
            raise SystemExit(f"{going} duels played on neither ended nor asked")
        chosen = np.zeros(rows, dtype=np.int64)
        own, theirs = [], []
        for row, number in enumerate(round_.duel.tolist()):
            duel = by_number[number]
            game = games[duel["game"]]
            if duel["running"] is None and not duel["strayed"]:
                step = duel["step"]
                duel["step"] = step + 1
                cut = duel["cuts"][0]
                if step < cut:
                    chosen[row] = game["answers"][step]
                    stats["replayed"] += 1
                    continue
                task = duel["plays"][cut][0][0]
                came = (
                    step == cut
                    and int(round_.answer[row]) == task["engine_answer"]
                    and int(round_.arrays["decision_kind"][row]) == task["kind"]
                    and int(round_.arrays["action_mask"][row].sum()) == task["offered"]
                )
                if came:
                    duel["cuts"].popleft()
                    duel["queue"].extend(duel["plays"][cut])
                    task, answer, world = duel["queue"].popleft()
                    pool.save(number)
                    seed = seed_of(task, world)
                    if seed is not None:
                        pool.deal(number, seed)
                    chosen[row] = answer
                    duel["running"] = (task, answer, world)
                    duel["cut"] = cut
                    continue
                # Played again to another decision: its plays have no result, and it goes on at
                # the first choices to its end.
                stats["strayed"] += unplayed(duel)
                duel["strayed"] = True
            seat = int(game["game"]["learner_player"])
            (own if int(round_.player[row]) == seat else theirs).append(row)
        stats["decisions"] += rows
        chosen[own] = first_choices(model, round_.arrays, own, device)
        chosen[theirs] = first_choices(held, round_.arrays, theirs, device)
        if not going and not letting_go:
            if rows:
                raise SystemExit(f"{rows} decisions of duels played on that ended")
            break
        pool.begin(GROUP, chosen.astype(np.uint32))
        letting_go = False
    stats["failures_told"] += len(pool.failed())


def plain_games(
    pool: Any,
    networks: tuple[Any, Any],
    device: str,
    learner: str,
    games: list[dict[str, Any]],
    args: argparse.Namespace,
    describe: Any,
    choice_names: dict[int, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The games at both seats' first choices, as a measure plays them: each game's answers and
    end; and the learner's seat's decisions a search takes (`searchable`) with two answers or
    more among its CANDIDATES likeliest, each as it was met."""
    model, held = networks
    played = [
        {"game": game, "setup": setup_of(learner, game, args.limit), "answers": [], "over": None}
        for game in games
    ]
    first = pool.submit([game["setup"] for game in played], show=True)
    tasks: list[dict[str, Any]] = []
    pool.begin(GROUP, ())
    round_ = pool.finish(GROUP)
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
        if len(own):
            scores = scores_of(model, round_.arrays, own, device)
            chosen[own] = scores.argmax(-1)
            for position, row in enumerate(own.tolist()):
                view = round_.views[row]
                kind = int(round_.arrays["decision_kind"][row])
                if not searchable(view, kind):
                    continue
                listed = candidates(view, scores[position], args.candidates)
                if len(listed) < 2:
                    continue
                logits = scores[position][: len(view["choices"])]
                finite = np.isfinite(logits)
                chances = np.zeros(len(logits))
                chances[finite] = np.exp(logits[finite] - logits[finite].max())
                chances /= chances.sum()
                place = places[row]
                tasks.append(
                    {
                        "game": place,
                        "cut": len(played[place]["answers"]),
                        "engine_answer": int(round_.answer[row]),
                        "kind": kind,
                        "offered": int(round_.arrays["action_mask"][row].sum()),
                        "first": int(chosen[row]),
                        "candidates": listed,
                        "turn": int(view["turn"]),
                        "answers": len(view["choices"]),
                        "about": {
                            answer: {
                                "chance": float(chances[answer]),
                                "kind": choice_names.get(
                                    int(round_.arrays["action_kind"][row, answer]), "?"
                                ),
                                "said": describe(view, answer),
                            }
                            for answer in listed
                        },
                    }
                )
        for row, place in enumerate(places):
            played[place]["answers"].append(int(chosen[row]))
        pool.begin(GROUP, chosen.astype(np.uint32))
        round_ = pool.finish(GROUP)
    return played, tasks


def turns_left(task: dict[str, Any], played: list[dict[str, Any]]) -> int:
    """The turns between a decision and its game's end."""
    return int(played[task["game"]]["over"]["turns"]) - int(task["turn"])


def hindsight(
    pool: Any,
    networks: tuple[Any, Any],
    device: str,
    played: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    lost: set[int],
    stats: Counter,
    last_turns: int | None = None,
    copies: int = COPIES,
) -> dict[int, dict[str, Any]]:
    """Step 1: every answer of the lost games' decisions (of their last `last_turns` turns) but
    the one given, played on in the game's own world; and the answer given at each lost game's
    first decision searched, the check. The checked decision of each lost game."""
    mine = [
        task
        for task in tasks
        if task["game"] in lost and (last_turns is None or turns_left(task, played) <= last_turns)
    ]
    for task in mine:
        task["results"] = {answer: {} for answer in task["candidates"]}
    checked: dict[int, dict[str, Any]] = {}
    for task in mine:
        checked.setdefault(task["game"], task)
    plan = [
        (task, answer, ACTUAL)
        for task in mine
        for answer in task["candidates"]
        if answer != task["first"]
    ]
    plan += [(task, task["first"], ACTUAL) for task in checked.values()]
    play_in_place(pool, networks, device, played, plan, stats, copies=copies)
    return checked


def finds_of(tasks: list[dict[str, Any]]) -> list[tuple[dict[str, Any], int]]:
    """The answers that won in a game's own world, in the order they were met."""
    return [
        (task, answer)
        for task in tasks
        if "results" in task
        for answer in task["candidates"]
        if answer != task["first"] and task["results"][answer].get(ACTUAL) == WON
    ]


def judged_finds(
    finds: list[tuple[dict[str, Any], int]], most: int | None
) -> list[tuple[dict[str, Any], int]]:
    """The finds judged in fresh worlds: every one, or the first `most` of each game."""
    if most is None:
        return list(finds)
    taken: Counter = Counter()
    kept = []
    for task, answer in finds:
        if taken[task["game"]] < most:
            taken[task["game"]] += 1
            kept.append((task, answer))
    return kept


def fairly(
    pool: Any,
    networks: tuple[Any, Any],
    device: str,
    played: list[dict[str, Any]],
    judged: list[tuple[dict[str, Any], int]],
    worlds: int,
    stats: Counter,
    copies: int = COPIES,
) -> None:
    """Step 2: each judged find and its decision's answer given, played on in `worlds` worlds
    dealt again from what the seat could see; the given answer's once a decision."""
    decisions = {id(task): task for task, _ in judged}
    plan = [(task, task["first"], world) for task in decisions.values() for world in range(worlds)]
    plan += [(task, answer, world) for task, answer in judged for world in range(worlds)]
    play_in_place(pool, networks, device, played, plan, stats, copies=copies)


def told_find(
    task: dict[str, Any], answer: int, game: dict[str, Any], left: int, worlds: int, judged: bool
) -> dict[str, Any]:
    """A find as the output keeps it, `left` the turns between it and its game's end."""
    first = task["first"]
    fair = None
    if judged:
        found = in_order(task["results"][answer], worlds)
        given = in_order(task["results"][first], worlds)
        lead, error, count = paired(found, given)
        fair = {
            "found": found,
            "given": given,
            "lead": lead,
            "error": error if math.isfinite(error) else None,
            "worlds": count,
        }
    return {
        "game": int(game["index"]),
        "opponent": str(game["opponent"]),
        "turn": task["turn"],
        "turns_left": left,
        "kind": SEARCHED[task["kind"]],
        "answers": task["answers"],
        "given": {"answer": first, **task["about"][first]},
        "found": {"answer": answer, **task["about"][answer]},
        "fair": fair,
    }


def find(args: argparse.Namespace) -> None:
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.pool import DuelPool

    device = args.device
    model = load_inference_model(args.checkpoint, device=device)[0].eval()
    held = load_inference_model(args.opponent, device=device)[0].eval()
    networks = (model, held)
    name, learner, games = suite_games(args)
    print(f"{len(games)} games of {name}", flush=True)
    seconds: dict[str, float] = {}
    hindsight_stats: Counter = Counter()
    fair_stats: Counter = Counter()
    with Environment(ROOT) as environment:
        describe = describer(environment)
        with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
            started = time.perf_counter()
            played, tasks = plain_games(
                pool, networks, device, learner, games, args, describe, pool.choice_names
            )
            ends = [result(game["over"], int(game["game"]["learner_player"])) for game in played]
            lost = {place for place, end in enumerate(ends) if end == LOST}
            seconds["plain"] = time.perf_counter() - started
            print(f"plain games played in {seconds['plain']:.0f} s, {len(lost)} lost", flush=True)
            started = time.perf_counter()
            checked = hindsight(
                pool,
                networks,
                device,
                played,
                tasks,
                lost,
                hindsight_stats,
                args.last_turns,
                args.copies,
            )
            finds = finds_of(tasks)
            seconds["hindsight"] = time.perf_counter() - started
            print(f"{len(finds)} finds in {seconds['hindsight']:.0f} s", flush=True)
            started = time.perf_counter()
            judged = judged_finds(finds, args.most_finds)
            fairly(pool, networks, device, played, judged, args.judge, fair_stats, args.copies)
            seconds["fair"] = time.perf_counter() - started
    counted = Counter(task["game"] for task in tasks)
    ended = []
    for place, game in enumerate(played):
        check = checked.get(place)
        ended.append(
            {
                "index": int(game["game"]["index"]),
                "opponent": str(game["game"]["opponent"]),
                "learner_player": int(game["game"]["learner_player"]),
                "result": ends[place],
                "turns": int(game["over"]["turns"]),
                "decisions": counted[place],
                "check": None if check is None else check["results"][check["first"]].get(ACTUAL),
            }
        )
    judged_ids = {(id(task), answer) for task, answer in judged}
    found = {
        "checkpoint": str(args.checkpoint),
        "opponent": str(args.opponent),
        "suite": str(args.suite),
        "case": name,
        "seed": args.seed,
        "per_opponent": args.per_opponent,
        "last_turns": args.last_turns,
        "candidates": args.candidates,
        "judge": args.judge,
        "most_finds": args.most_finds,
        "copies": args.copies,
        "seconds": seconds,
        "played": {"hindsight": dict(hindsight_stats), "fair": dict(fair_stats)},
        "games": ended,
        "tried": [
            {
                "game": int(played[task["game"]]["game"]["index"]),
                "kind": SEARCHED[task["kind"]],
                "turns_left": turns_left(task, played),
                "results": {
                    str(answer): task["results"][answer].get(ACTUAL)
                    for answer in task["candidates"]
                    if answer != task["first"]
                },
                "chances": {
                    str(answer): task["about"][answer]["chance"] for answer in task["candidates"]
                },
            }
            for task in tasks
            if "results" in task
        ],
        "finds": [
            told_find(
                task,
                answer,
                played[task["game"]]["game"],
                turns_left(task, played),
                args.judge,
                (id(task), answer) in judged_ids,
            )
            for task, answer in finds
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found) + "\n", encoding="utf8")
    print(report(found, args.z), flush=True)


# The report.


def tested(find: dict[str, Any]) -> bool:
    """A find judged in enough fresh worlds to tell its lead's error."""
    fair = find["fair"]
    return bool(fair) and fair["worlds"] >= 2 and fair["error"] is not None


def of_skill(find: dict[str, Any], z: float) -> bool:
    """A find judged in fresh worlds that leads the answer given by `z` standard errors."""
    if not tested(find):
        return False
    fair = find["fair"]
    return fair["lead"] > 0 and fair["lead"] >= z * fair["error"]


def corrected(z: float, count: int) -> float:
    """The standard errors the best of a game's `count` finds tested must lead by for the game
    to be held to the level `z` gives one find (Bonferroni's correction)."""
    if count <= 1:
        return z
    normal = NormalDist()
    return normal.inv_cdf(1 - (1 - normal.cdf(z)) / count)


def finds_by_game(found: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    finds: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for each in found["finds"]:
        finds[int(each["game"])].append(each)
    return finds


def levels_of(found: dict[str, Any], z: float) -> dict[int, float]:
    """The standard errors a find of each game must lead by: `z`, raised for the game's finds
    tested."""
    return {
        game: corrected(z, sum(tested(each) for each in finds))
        for game, finds in finds_by_game(found).items()
    }


def kinds_of(found: dict[str, Any], z: float) -> dict[int, str]:
    """Each lost game's kind: `skill` (a find leading by `z` standard errors, raised for the
    finds tested in the game), `hindsight` (finds, none of skill) or `nothing`."""
    finds = finds_by_game(found)
    levels = levels_of(found, z)
    kinds = {}
    for game in found["games"]:
        index = int(game["index"])
        if game["result"] != LOST:
            continue
        mine = finds.get(index, [])
        if any(of_skill(each, levels[index]) for each in mine):
            kinds[index] = "skill"
        elif mine:
            kinds[index] = "hindsight"
        else:
            kinds[index] = "nothing"
    return kinds


def by_chance(found: dict[str, Any], z: float, draws: int = DRAWS) -> tuple[float, int]:
    """How many lost games chance alone makes of skill: each tested find's gaps in its worlds,
    found less given, their signs drawn at random, the games then told as `kinds_of` tells
    them; the mean over `draws` draws and their 95th percentile. A find's signs are drawn on
    their own, though a decision's finds share the answer given's worlds: chance is if anything
    overstated."""
    lost = {int(game["index"]) for game in found["games"] if game["result"] == LOST}
    gaps_of = {
        game: [
            [
                a - b
                for a, b in zip(each["fair"]["found"], each["fair"]["given"], strict=True)
                if a is not None and b is not None
            ]
            for each in finds
            if tested(each)
        ]
        for game, finds in finds_by_game(found).items()
        if game in lost
    }
    tests = [(corrected(z, len(gaps_list)), gaps_list) for gaps_list in gaps_of.values()]
    draw = random.Random(0)
    counts = []
    for _ in range(draws):
        count = 0
        for level, gaps_list in tests:
            for gaps in gaps_list:
                signed = [gap if draw.random() < 0.5 else -gap for gap in gaps]
                lead, error = centre_and_error(signed)
                if lead > 0 and lead >= level * error:
                    count += 1
                    break
        counts.append(count)
    counts.sort()
    return sum(counts) / draws, counts[min(draws - 1, math.ceil(0.95 * draws) - 1)]


def told_lead(leads: list[float]) -> str:
    """The mean of leads in points, with its standard error where there are two or more."""
    lead, error = centre_and_error(leads)
    if not math.isfinite(error):
        return f"{100 * lead:+.1f} points"
    return f"{100 * lead:+.1f} ± {100 * error:.1f} points"


def left_line(label: str, leads: list[float]) -> str:
    """Finds' leads in fresh worlds: their mean, and the shares 20 points ahead and behind."""
    ahead = sum(value >= 0.2 for value in leads)
    behind = sum(value <= -0.2 for value in leads)
    return (
        f"    {label}: {told_lead(leads)}, {len(leads)} find{'' if len(leads) == 1 else 's'}, "
        f"{100 * ahead / len(leads):.1f}% ahead by 20 points or more, "
        f"{100 * behind / len(leads):.1f}% behind by 20 or more"
    )


def share(count: int, total: int) -> str:
    """A share of `total` with its standard error, in points."""
    if not total:
        return "-"
    rate = count / total
    error = math.sqrt(rate * (1 - rate) / total)
    return f"{100 * rate:.1f} ± {100 * error:.1f}%"


def report(found: dict[str, Any], z: float = 1.645) -> str:
    games = found["games"]
    ends = Counter(
        "stopped"
        if game["result"] is None
        else {LOST: "lost", WON: "won"}.get(game["result"], "drawn")
        for game in games
    )
    lines = [
        (
            f"{found['checkpoint']} against {found['opponent']} held, {len(games)} games of "
            f"{found['case']}: won {ends['won']}, lost {ends['lost']}, drawn {ends['drawn']}, "
            f"stopped {ends['stopped']}"
        )
    ]
    kinds = kinds_of(found, z)
    levels = levels_of(found, z)
    lost = len(kinds)
    counts = Counter(kinds.values())
    winnable = counts["skill"] + counts["hindsight"]
    judge = found["judge"]
    chance, most_by_chance = by_chance(found, z)
    last = found.get("last_turns")
    within = "" if last is None else f" at most {last} turns before its last"
    lines += [
        f"Of the {lost} games lost:",
        (
            f"  winnable in hindsight, an answer{within} that wins in the game's own world: "
            f"{winnable} ({share(winnable, lost)})"
        ),
        (
            f"  of skill, a find leading the answer given in {judge} fresh worlds by {z:g} "
            f"standard errors, more where the game had more finds tested (Bonferroni): "
            f"{counts['skill']} ({share(counts['skill'], lost)})"
        ),
        (
            f"    by chance alone, the finds' gaps in their worlds given random signs: "
            f"{chance:.1f} games ({DRAWS} draws, 95% of them at most {most_by_chance})"
        ),
        f"  of hindsight only: {counts['hindsight']} ({share(counts['hindsight'], lost)})",
        f"  nothing found by one answer: {counts['nothing']} ({share(counts['nothing'], lost)})",
    ]
    finds = found["finds"]
    judged = [each for each in finds if each["fair"] and each["fair"]["worlds"]]
    most = "" if found.get("most_finds") is None else f", at most {found['most_finds']} a game"
    lines.append(
        f"The finds: {len(finds)} in {winnable} games ({len(finds) / max(winnable, 1):.1f} a "
        f"game), {len(judged)} judged in {judge} fresh worlds{most}"
    )
    if judged:
        leads: dict[int, list[float]] = defaultdict(list)
        for each in judged:
            leads[int(each["game"])].append(float(each["fair"]["lead"]))
        found_rate = [
            value for each in judged for value in each["fair"]["found"] if value is not None
        ]
        given_rate = [
            value for each in judged for value in each["fair"]["given"] if value is not None
        ]
        averaged = [sum(values) / len(values) for values in leads.values()]
        lines.append(
            f"  their lead over the answer given in fresh worlds: {told_lead(averaged)}, a "
            f"game's finds averaged ({len(leads)} games)"
        )
        lines.append(
            "  each game's last find judged, the nearest its end: "
            + told_lead([values[-1] for values in leads.values()])
        )
        lines.append(
            "  by the turns between the decision and the game's last (a win in hindsight far "
            "from the end is mostly the hidden cards and the engine's chance):"
        )
        for low, high in LEFT:
            near = [
                float(each["fair"]["lead"])
                for each in judged
                if low <= int(each["turns_left"])
                and (high is None or int(each["turns_left"]) <= high)
            ]
            label = f"{low} turns or more" if high is None else f"{low}-{high} turns"
            if near:
                lines.append(left_line(label, near))
        lines.append(
            f"  in fresh worlds the answers found won {100 * sum(found_rate) / max(len(found_rate), 1):.1f}%, "
            f"the answers given {100 * sum(given_rate) / max(len(given_rate), 1):.1f}%"
        )
    by_kind, skill_kind = Counter(), Counter()
    by_chance_bin, skill_chance = Counter(), Counter()
    for each in finds:
        label = bin_of(float(each["found"]["chance"]))
        by_kind[each["kind"]] += 1
        by_chance_bin[label] += 1
        if of_skill(each, levels[int(each["game"])]):
            skill_kind[each["kind"]] += 1
            skill_chance[label] += 1
    if finds:
        lines.append(
            "  by kind of decision, finds (of skill): "
            + ", ".join(f"{kind} {by_kind[kind]} ({skill_kind[kind]})" for kind in sorted(by_kind))
        )
        lines.append(
            "  by the chance the network gave the answer found: "
            + ", ".join(
                f"{label} {by_chance_bin[label]} ({skill_chance[label]})" for label in ORDER
            )
        )
    tried = Counter()
    winning = Counter()
    for decision in found["tried"]:
        for answer, value in decision["results"].items():
            label = bin_of(float(decision["chances"][answer]))
            tried[label] += 1
            winning[label] += int(value == WON)
    if tried:
        lines.append(
            "  answers tried in the games' own worlds, the share that won, by their chance: "
            + ", ".join(
                f"{label} {100 * winning[label] / tried[label]:.1f}% of {tried[label]}"
                for label in ORDER
                if tried[label]
            )
        )
    checks = [game["check"] for game in games if game["result"] == LOST]
    held = sum(check == LOST for check in checks)
    told = sum(check is not None for check in checks)
    lines.append(
        f"Check: the answer given, played on in the game's own world, ended as the game did in "
        f"{held} of {told} lost games"
        + ("" if held == told else " (THE OTHERS DID NOT: the finds of those games are not sure)")
    )
    for step in ("hindsight", "fair"):
        played = found["played"].get(step, {})
        lines.append(
            f"Played on, {step}: {played.get('branches', 0)} games from their decisions "
            f"({played.get('branches', 0) / max(lost, 1):.0f} a lost game), "
            f"{played.get('decisions', 0)} decisions; {played.get('strayed', 0)} came to another "
            f"decision, {played.get('failed', 0)} stopped by the engine, "
            f"{played.get('undealt', 0)} of them where the world could not be dealt; "
            f"{found['seconds'].get(step, 0) / 3600:.2f} h"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    finding = commands.add_parser("find")
    finding.add_argument("output", type=Path)
    finding.add_argument("--checkpoint", type=Path, required=True)
    finding.add_argument("--opponent", type=Path, required=True)
    finding.add_argument("--suite", type=Path, required=True)
    finding.add_argument("--case")
    finding.add_argument("--per-opponent", type=int, default=1)
    finding.add_argument("--games", type=int)
    finding.add_argument("--last-turns", type=int)
    finding.add_argument("--candidates", type=int, default=6)
    finding.add_argument("--judge", type=int, default=32)
    finding.add_argument("--most-finds", type=int)
    finding.add_argument("--z", type=float, default=1.645)
    finding.add_argument("--seed", type=int, default=2012)
    finding.add_argument("--limit", type=int, default=4096)
    finding.add_argument("--threads", type=int, default=24)
    finding.add_argument("--slots", type=int, default=256)
    finding.add_argument("--copies", type=int, default=COPIES)
    finding.add_argument("--device", default="cuda")
    reading = commands.add_parser("report")
    reading.add_argument("output", type=Path)
    reading.add_argument("--z", type=float, default=1.645)
    args = parser.parse_args()
    if args.command == "find":
        if args.candidates < 2:
            raise SystemExit("two answers or more")
        if args.judge < 2:
            raise SystemExit("two fresh worlds or more, to tell a lead's error")
        if args.most_finds is not None and args.most_finds < 1:
            raise SystemExit("at least one find a game, where they are limited")
        if args.last_turns is not None and args.last_turns < 0:
            raise SystemExit("no fewer than no turns before a game's end")
        if args.copies < 1:
            raise SystemExit("one duel of a game or more")
        find(args)
    else:
        print(report(json.loads(args.output.read_text(encoding="utf8")), args.z))


if __name__ == "__main__":
    main()

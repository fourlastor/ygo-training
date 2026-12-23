"""Answers played on from decisions planned in advance, in place, as the network search plays its
answers on (`Pool::save` and `Pool::resume` in crates/ygo-env), none from the deal: the plays of
`tools/winnable_duels.py`, `tools/exploiter_departures.py`, `tools/pass_or_activate.py` and
`tools/credit_at_mistakes.py`.

A game is first played to its end, its answers kept; the decisions to play on from are then known,
each by its place among the game's answers (`cut`) and what the engine asked there. Every tool that
plays a decision's answers on does it so (agreed on 2026-12-14). Both seats play on at their
first choices, or, where the plays are drawn, draw their answers from their networks' chances.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from network_search import (
    ACTUAL,
    UNDEALT,
    first_choices,
    result,
    scores_and_values_of,
    scores_of,
    world_seed,
)

# The pool's group the plays are made in: the first, or a pool's one group.
GROUP = 0
# The duels of a game its plays on from its decisions are shared out among, at most.
COPIES = 8


def draw_seed(seed: int, engine_answer: int, draw: int, step: int) -> int:
    """The seed of the answer drawn at the `step`-th decision of a drawn play (both seats' counted
    together, from 0), the draw `draw` played on from the decision at the engine's answer
    `engine_answer` of the game dealt by `seed`: the same for every answer played on from that
    decision, whatever is played beside it and however its calls are batched."""
    return world_seed(world_seed(seed, engine_answer, draw), step, 0)


def play_in_place(
    pool: Any,
    networks: tuple[Any, Any],
    device: str,
    games: list[dict[str, Any]],
    plan: list[tuple[dict[str, Any], int, int | None]],
    stats: Counter,
    copies: int = COPIES,
    group: int = GROUP,
    drawn: bool = False,
    valued: bool = False,
) -> None:
    """Each of `plan` (a searched decision, an answer, a world) played on from its decision in
    place, as the network search plays an answer on (`Pool::save` and `Pool::resume` in
    crates/ygo-env): the world dealt there (none at `ACTUAL`: the game's own world, its chance
    going on as it would) and the answer given, then the searching checkpoint's seat and the held
    one's at their first choices to the end; its result for the searching seat kept under the
    answer and the world.

    Where the plays are `drawn`, a play's world is a draw (0, 1, ...) in the game's own world:
    nothing is dealt again, and after the answer given both seats draw their answers from their
    networks' chances, each by its own seed (`draw_seed`), the same draws for every answer played
    on from the decision. Its result is kept under the answer and the draw.

    Where the plays are `valued`, each keeps beside its result, under the answer and the world in
    its decision's `values`, what the searching network's value says at the first decision of each
    later transaction of its seat, in their order: what the trainer's advantage of that answer is
    made of (`prepare_samples` in ygo_training/optimization.py).

    A decision's `lists`, where it has them, name for a world the deck whose list the other
    player's cards are dealt from there in place of their own (`Episode::deal_from`).

    A game's plays, in the order of its decisions, are dealt in turn to up to `copies` duels of it
    (fewer where the pool holds fewer with every game's at once), each the game played again by
    its own answers, checked to come to each decision it has plays of. There it saves the decision
    and plays them one after another, each from the decision, none from the deal; then it goes on
    with the game's own answer there, or after its last plays it is let go."""
    if not plan:
        return
    model, held = networks
    # Each game's plays in the order of its decisions, then dealt to its duels in turn.
    of_game: dict[int, list[tuple[dict[str, Any], int, int | None]]] = defaultdict(list)
    for task, answer, world in sorted(plan, key=lambda play: (play[0]["game"], play[0]["cut"])):
        of_game[task["game"]].append((task, answer, world))
    # Each game's duels as many as the pool holds with every game's at once, from one to `copies`:
    # a duel more would only wait for a slot, to play its game again.
    room = max(1, int(getattr(pool, "capacity", 0)) // max(1, len(of_game)))
    duels = []
    for place, plays in of_game.items():
        count = max(1, min(int(copies), len(plays), room))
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
                    # The transaction of the decision played on from, and the one the play is in.
                    "at": None,
                    "transaction": None,
                    "values": [],
                    "strayed": False,
                }
            )
    first = pool.submit([games[duel["game"]]["setup"] for duel in duels])
    by_number = {first + offset: duel for offset, duel in enumerate(duels)}
    stats["branches"] += len(plan)
    stats["duels"] += len(duels)

    def seed_of(task: dict[str, Any], world: int | None) -> int | None:
        if world is ACTUAL or drawn:
            return None
        return world_seed(int(games[task["game"]]["game"]["seed"]), task["engine_answer"], world)

    def list_of(task: dict[str, Any], world: int | None) -> str | None:
        return task.get("lists", {}).get(world)

    def started(duel: dict[str, Any], play: tuple[dict[str, Any], int, int | None]) -> None:
        duel["running"] = play
        duel["drawn"] = 0
        duel["transaction"] = duel["at"]
        duel["values"] = []

    def answers_of(network: Any, round_: Any, rows: list[int], own: int = 0) -> Any:
        """The answers of `rows` of a round: drawn where their duel plays a drawn play, at the
        first choices otherwise (a duel played again to another decision goes on so to its end).
        Of the first `own` of them, the searching seat's of valued plays, the values are kept."""
        if not drawn and not own:
            return first_choices(network, round_.arrays, rows, device)
        if not rows:
            return np.zeros(0, dtype=np.int64)
        asked = np.asarray(rows, dtype=np.int64)
        if own:
            scores, worth = scores_and_values_of(network, round_.arrays, asked, device)
            for row, value in zip(rows[:own], worth[:own].tolist(), strict=True):
                duel = by_number[int(round_.duel[row])]
                transaction = int(round_.transaction[row])
                if duel["running"] is not None and transaction != duel["transaction"]:
                    duel["transaction"] = transaction
                    duel["values"].append(value)
        else:
            scores = scores_of(network, round_.arrays, asked, device)
        answers = scores.argmax(-1)
        if not drawn:
            return answers
        import torch

        from ygo_training.inference import _sample_with_seeds

        drawing, seeds = [], []
        for at, row in enumerate(rows):
            duel = by_number[int(round_.duel[row])]
            if duel["running"] is None:
                continue
            task, _, draw = duel["running"]
            seed = int(games[duel["game"]]["game"]["seed"])
            seeds.append(draw_seed(seed, task["engine_answer"], int(draw), duel["drawn"]))
            duel["drawn"] += 1
            drawing.append(at)
        if drawing:
            picked = _sample_with_seeds(torch.from_numpy(scores[drawing]), seeds, 1.0)
            answers[drawing] = picked.numpy()
        stats["drawn"] += len(drawing)
        return answers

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
            if valued:
                task["values"][answer][world] = None
        return len(left)

    going = len(duels)
    letting_go = False
    pool.begin(group, ())
    while True:
        round_ = pool.finish(group)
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
            if valued:
                task["values"][answer][world] = duel["values"]
            if duel["queue"]:
                task, answer, world = duel["queue"].popleft()
                pool.resume(number, answer, seed_of(task, world), deck=list_of(task, world))
                started(duel, (task, answer, world))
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
                        pool.deal(number, seed, list_of(task, world))
                    chosen[row] = answer
                    duel["at"] = int(round_.transaction[row])
                    started(duel, (task, answer, world))
                    duel["cut"] = cut
                    continue
                # Played again to another decision: its plays have no result, and it goes on at
                # the first choices to its end.
                stats["strayed"] += unplayed(duel)
                duel["strayed"] = True
            seat = int(game["game"]["learner_player"])
            (own if int(round_.player[row]) == seat else theirs).append(row)
        stats["decisions"] += rows
        if valued and model is held:
            # One network at both seats: asked once a round.
            chosen[own + theirs] = answers_of(model, round_, own + theirs, len(own))
        else:
            chosen[own] = answers_of(model, round_, own, len(own) if valued else 0)
            chosen[theirs] = answers_of(held, round_, theirs)
        if not going and not letting_go:
            if rows:
                raise SystemExit(f"{rows} decisions of duels played on that ended")
            break
        pool.begin(group, chosen.astype(np.uint32))
        letting_go = False
    stats["failures_told"] += len(pool.failed())

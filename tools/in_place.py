"""Answers played on from decisions planned in advance, in place, as the network search plays its
answers on (`Pool::save` and `Pool::resume` in crates/ygo-env), none from the deal: the plays of
`tools/winnable_duels.py` and `tools/exploiter_departures.py`.

A game is first played to its end, its answers kept; the decisions to play on from are then known,
each by its place among the game's answers (`cut`) and what the engine asked there. Every tool that
plays a decision's answers on does it so (agreed on 2026-12-14).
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

from network_search import ACTUAL, UNDEALT, first_choices, result, world_seed

# The pool's group the plays are made in: the first, or a pool's one group.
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
    group: int = GROUP,
) -> None:
    """Each of `plan` (a searched decision, an answer, a world) played on from its decision in
    place, as the network search plays an answer on (`Pool::save` and `Pool::resume` in
    crates/ygo-env): the world dealt there (none at `ACTUAL`: the game's own world, its chance
    going on as it would) and the answer given, then the searching checkpoint's seat and the held
    one's at their first choices to the end; its result for the searching seat kept under the
    answer and the world.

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
        pool.begin(group, chosen.astype(np.uint32))
        letting_go = False
    stats["failures_told"] += len(pool.failed())

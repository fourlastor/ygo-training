"""The step's signal with branch credit against the head's: the fourth
measurement of experiments/2026-10-23-credit-offline.md.

    .venv/bin/python tools/branch_credit.py measure CHECKPOINT --run-json RUN.json --output OUT.json
    .venv/bin/python tools/branch_credit.py report OUT.json

`measure` builds the trainer as the run's `run.json` says (as
`tools/update_signal.py` does) and takes the games of the run's next
UPDATES updates. The same duels, in the same GROUPS of each update, give two
gradients a group:

- **the head's credit**: the duels played as the run's update plays them,
  the network's answers drawn, and the policy term of the update's
  objective at its start, with GAE at the run's λ from the head: the
  group's mean over its transactions, as `update_signal.py` takes it;
- **branch credit**: each duel played at the network's first choice for
  both seats, the trunk. Among the transactions the network's seats begin
  in it with at least two answers, BRANCHES are drawn with replacement,
  each at a chance in proportion to what its first choice leaves the other
  answers (1 - π(a*)); at each, an answer drawn from the policy's chances
  without the first choice is given, the duel played again to that decision
  and on from it at the first choice, a branch, whose credit is its result
  less the trunk's for the seat that decided. A duel's gradient is that of
  a loss: the credits, negated, times the answers' log-chances, times the
  duel's total of 1 - π(a*) over BRANCHES, so that it estimates, over every
  transaction the network begins, the sum over the other answers of
  π(b) (Q(b) - Q(a*)) ∇ log π(b). A group's is its duels' mean.

Play is counted in the network's decisions: the duels' for the head's
credit; for branch credit, the trunk's and each branch's after its
decision. In training a branch would come to its decision by the trunk's
answers with no network (a recorded duel played again); here the network
plays it again, which is not counted.

The groups of a block of updates are kept summed, as `update_signal.py`
keeps them.

`report` takes the reading as fixed on 2026-11-16, before anything was
built:

1. Branch credit gives the step more signal: its signal per decision
   played is at least twice the head's, the gap more than two standard
   errors (a block of updates left out at a time); less signal at half or
   less by two standard errors; otherwise not told apart.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from decision_pairing import digest, result_for
from update_signal import (
    block_parts,
    by_blocks,
    flat,
    group_gradients,
    groups_of,
    jackknifed,
    signal_reading,
    trainer_for,
    update_games,
)

# The turns a branch is told by, beside the reading.
TURNS = ((1, 1), (2, 2), (3, 6), (7, 10_000))


# The branches of a duel and their weights, on numbers alone.


def leaving(chances: list[np.ndarray], firsts: list[int]) -> np.ndarray:
    """What each decision's first choice leaves the other answers."""
    return np.array(
        [max(1.0 - float(each[first]), 0.0) for each, first in zip(chances, firsts, strict=True)]
    )


def branch_points(
    chances: list[np.ndarray], firsts: list[int], count: int, generator: np.random.Generator
) -> list[tuple[int, int]]:
    """``count`` branches of a duel, each a decision and the answer given
    there: the decision drawn with replacement at a chance in proportion to
    what its first choice leaves the other answers, the answer from its
    chances without the first choice. None where nothing is left."""
    left = leaving(chances, firsts)
    total = float(left.sum())
    if total <= 0.0:
        return []
    drawn = []
    for place in generator.choice(len(left), size=count, p=left / total):
        others = np.array(chances[place], dtype=float)
        others[firsts[place]] = 0.0
        drawn.append((int(place), int(generator.choice(len(others), p=others / others.sum()))))
    return drawn


def weights(credits: np.ndarray, total: float, count: int) -> np.ndarray:
    """Each branch's weight on its answer's log-chance in its duel's loss:
    its credit, negated, times the duel's total left over the branches
    drawn."""
    return -np.asarray(credits, dtype=float) * total / count


# The signal of each credit and their gap, by blocks of groups.


def per_decision(arm: dict[str, Any]) -> dict[str, float]:
    """A credit's signal per decision played, its noise scale in decisions,
    and their errors (`update_signal.by_blocks`, a group's play in
    decisions)."""
    return by_blocks(
        np.array(arm["gram"]), np.array(arm["squares"]), np.array(arm["counts"]),
        float(arm["play_per_group"]),
    )  # fmt: skip


def signal_of(arm: dict[str, Any], kept: np.ndarray) -> float:
    diagonal, shared = block_parts(
        np.array(arm["gram"]), np.array(arm["squares"]), np.array(arm["counts"]), kept
    )
    noise = float(arm["play_per_group"]) * (diagonal - shared)
    return shared / noise if noise > 0.0 else math.inf


def signal_gap(one: dict[str, Any], other: dict[str, Any]) -> tuple[float, float]:
    """The signal per decision played of ``one`` less ``other``'s, on the same
    blocks, and its error by leaving a block out at a time."""
    every = np.arange(len(one["counts"]))
    gap = signal_of(one, every) - signal_of(other, every)
    each = [
        signal_of(one, np.delete(every, block)) - signal_of(other, np.delete(every, block))
        for block in every
    ]
    return gap, jackknifed(each)


def agreement(found: dict[str, Any], kept: np.ndarray) -> float:
    """How far the two credits' steps point the same way: what one's groups
    share with the other's (groups apart, a group's own pair left out, as it
    shares its duels) over the root of what each shares within."""
    counts = np.array(found["counts"])
    groups = float(counts[kept].sum())
    across = np.array(found["cross_gram"])[np.ix_(kept, kept)].sum()
    across = (float(across) - float(np.array(found["cross_same"])[kept].sum())) / (
        groups * (groups - 1)
    )
    shared = []
    for name in ("head", "branch"):
        arm = found[name]
        shared.append(block_parts(np.array(arm["gram"]), np.array(arm["squares"]), counts, kept)[1])
    if min(shared) <= 0.0:
        return math.nan
    return across / math.sqrt(shared[0] * shared[1])


# The plays.


def greedy_plays(trainer: Any, pool: Any, plays: list[dict[str, Any]], keep: bool) -> list[dict]:
    """``plays`` played to their end with the network at its first choice
    for both seats, each a game (`game`) and, for a branch, the network's
    decisions before the one it is played again to (`branch`), the trunk's
    answers to them (`record`), the answer given there (`forced`) and the
    view it must come to (`expected`). A branch comes to its decision by the
    trunk's answers, not by the network's first choice again: two answers
    of nearly the same score can change places from one batch to another.
    What each found: for a trunk, its answers, the rows its decisions are
    kept under (with ``keep``) and its candidates, the decisions that begin
    a transaction of the network's seats with at least two answers (their
    place, seat, row, chances, first choice, turn and view); for a branch,
    whether it came to its decision (where it does not, it is played on at
    the first choice and left out) and the network's decisions after it;
    for both, the network's decisions and the duel's end."""
    import torch

    from ygo_training.pool import _setups

    config = trainer.config
    model = trainer.model
    setups = [
        _setups(config.learner_deck, [play["game"]], {"control": "caller"}, config.limit)[0]
        for play in plays
    ]
    found: list[dict[str, Any]] = [
        {
            "decisions": 0,
            "answers": [],
            "candidates": [],
            "rows": [],
            "keys": set(),
            "came": None,
            "later": 0,
        }
        for _ in plays
    ]
    first = pool.submit(setups, keep=keep, show=True)
    answers: Any = ()
    while True:
        round_ = pool.step(answers)
        for over in round_.finished:
            found[int(over["duel"]) - first]["over"] = {
                name: over.get(name) for name in ("winner", "limit", "decisions", "turns")
            }
        if not len(round_):
            if round_.in_flight:
                raise SystemExit(f"{round_.in_flight} duels neither ended nor asked")
            break
        batch = {name: torch.from_numpy(array) for name, array in round_.arrays.items()}
        with torch.no_grad():
            logits, _ = model(batch)
        chosen = logits.argmax(-1).tolist()
        chances = torch.softmax(logits, dim=-1).numpy()
        for row, duel in enumerate(round_.duel.tolist()):
            play, told = plays[duel - first], found[duel - first]
            step = told["decisions"]
            player = int(round_.player[row])
            key = (player, int(round_.transaction[row]))
            begins = key not in told["keys"]
            told["keys"].add(key)
            if "branch" not in play:
                kept = int(round_.row[row])
                if kept >= 0:
                    told["rows"].append(kept)
                # An answer of no chance (barred, or too unlikely for the
                # number) can lie between two with some: the row is kept to
                # its last answer with a chance, each in its column.
                possible = np.flatnonzero(chances[row] > 0)
                if begins and len(possible) >= 2:
                    view = round_.views[row]
                    told["candidates"].append(
                        {
                            "step": step,
                            "player": player,
                            "row": kept,
                            "chances": chances[row][: possible[-1] + 1].astype(float).tolist(),
                            "first": int(chosen[row]),
                            "turn": int(view.get("turn", -1)),
                            "view": digest(view),
                        }
                    )
            elif step < play["branch"]:
                chosen[row] = play["record"][step]
            elif step == play["branch"]:
                told["came"] = digest(round_.views[row]) == play["expected"]
                if told["came"]:
                    chosen[row] = play["forced"]
            else:
                told["later"] += 1
            told["answers"].append(int(chosen[row]))
            told["decisions"] = step + 1
        answers = np.array(chosen, dtype=np.uint32)
    for told in found:
        del told["keys"]
    return found


def branch_gradient(
    trainer: Any, pool: Any, rows: list[int], answers: list[int], weighed: list[float],
    duels: int, chunk: int,
) -> np.ndarray:  # fmt: skip
    """The gradient of a group's branch loss: the weighed log-chances of the
    answers given at the kept decisions ``rows``, over the group's duels."""
    import torch

    parameters = [parameter for parameter in trainer.model.parameters() if parameter.requires_grad]
    total = np.zeros(sum(parameter.numel() for parameter in parameters))
    for start in range(0, len(rows), chunk):
        arrays = pool.batch(rows[start : start + chunk])
        batch = {name: torch.from_numpy(array) for name, array in arrays.items()}
        logits, _ = trainer.model(batch)
        chances = torch.log_softmax(logits, dim=-1)
        given = torch.tensor(answers[start : start + chunk], dtype=torch.long)
        picked = chances[torch.arange(len(given)), given]
        loss = (torch.tensor(weighed[start : start + chunk], dtype=picked.dtype) * picked).sum()
        total += flat(torch.autograd.grad(loss / duels, parameters, allow_unused=True), parameters)
    return total


def branched(
    trainer: Any, games: list[dict[str, Any]], groups: list[list[int]], args: argparse.Namespace,
    generator: np.random.Generator,
) -> tuple[list[np.ndarray], list[int], list[dict[str, Any]], list[dict[str, Any]]]:  # fmt: skip
    """Branch credit of an update's games: each group's gradient and play,
    and what each trunk and each branch found."""
    from ygo_training.pool import DuelPool

    trainer.model.eval()
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        trunks = greedy_plays(trainer, pool, [{"game": game} for game in games], keep=True)
        plays, owners = [], []
        for duel, (game, trunk) in enumerate(zip(games, trunks, strict=True)):
            candidates = trunk["candidates"]
            chances = [np.array(candidate["chances"]) for candidate in candidates]
            firsts = [candidate["first"] for candidate in candidates]
            trunk["left"] = float(leaving(chances, firsts).sum()) if candidates else 0.0
            for place, answer in branch_points(chances, firsts, args.branches, generator):
                candidate = candidates[place]
                plays.append(
                    {
                        "game": game,
                        "branch": candidate["step"],
                        "record": trunk["answers"][: candidate["step"]],
                        "forced": answer,
                        "expected": candidate["view"],
                    }
                )
                owners.append((duel, place, answer))
        wanted = {trunks[duel]["candidates"][place]["row"] for duel, place, _ in owners}
        let_go = [row for trunk in trunks for row in trunk["rows"] if row not in wanted]
        if let_go:
            pool.forget_rows(let_go)
        found = greedy_plays(trainer, pool, plays, keep=False)
        told: list[dict[str, Any]] = []
        by_duel: dict[int, list[tuple[int, int, float]]] = {}
        for (duel, place, answer), branch in zip(owners, found, strict=True):
            candidate = trunks[duel]["candidates"][place]
            seat = candidate["player"]
            came = bool(branch["came"])
            credit = (
                result_for(branch["over"], seat) - result_for(trunks[duel]["over"], seat)
                if came
                else 0.0
            )
            told.append(
                {
                    "duel": duel,
                    "turn": candidate["turn"],
                    "first": candidate["chances"][candidate["first"]],
                    "credit": credit,
                    "came": came,
                    "later": branch["later"],
                }
            )
            if came:
                by_duel.setdefault(duel, []).append((candidate["row"], answer, credit))
        trainer.model.train()
        gradients, play = [], []
        for group in groups:
            rows: list[int] = []
            answers: list[int] = []
            weighed: list[float] = []
            for duel in group:
                listed = by_duel.get(duel, [])
                rows += [row for row, _, _ in listed]
                answers += [answer for _, answer, _ in listed]
                weighed += weights(
                    np.array([credit for _, _, credit in listed]), trunks[duel]["left"],
                    args.branches,
                ).tolist()  # fmt: skip
            gradients.append(
                branch_gradient(
                    trainer, pool, rows, answers, weighed, len(group), args.branch_chunk
                )
            )
            inside = set(group)
            play.append(
                sum(trunks[duel]["decisions"] for duel in group)
                + sum(branch["later"] for branch in told if branch["duel"] in inside)
            )
    trunk_told = [
        {"decisions": trunk["decisions"], "candidates": len(trunk["candidates"]),
         "left": trunk["left"]}
        for trunk in trunks
    ]  # fmt: skip
    return gradients, play, trunk_told, told


def headed(
    trainer: Any, games: list[dict[str, Any]], seed: int, later: int, args: argparse.Namespace
) -> tuple[list[np.ndarray], list[int], list[list[int]]]:
    """The head's credit of an update's games: each group's gradient and
    play, and the groups."""
    trainer.model.train()
    optimizer = trainer.policy_optimizer
    trajectories, _ = trainer._learner_games(games, seed, labels=False)
    if [trajectory["episode_index"] for trajectory in trajectories] != [
        int(game["episode_index"]) for game in games
    ]:
        raise SystemExit("the update's duels are not its games in order")
    optimizer.begin_update(trainer.measured_from + later)
    samples, advantages, _ = optimizer.prepare_samples(trajectories)
    by_duel: dict[int, list[int]] = {}
    for index, sample in enumerate(samples):
        by_duel.setdefault(int(sample.step["_transaction_key"][0]), []).append(index)
    groups = groups_of(trajectories, args.groups)
    gradients, play = [], []
    for group in groups:
        indices = [index for duel in group for index in by_duel.get(duel, [])]
        gradients.append(
            group_gradients(trainer, samples, advantages, indices, args.chunk, with_value=False)[0]
        )
        play.append(len(indices))
    return gradients, play, groups


def measure(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(args.torch_threads)
    if args.updates % args.blocks:
        raise SystemExit("BLOCKS must divide UPDATES")
    described = json.loads(args.run_json.read_text())
    trainer = trainer_for(args.checkpoint, described, args)
    size = sum(
        parameter.numel() for parameter in trainer.model.parameters() if parameter.requires_grad
    )
    names = ("head", "branch")
    sums = {name: np.zeros((args.blocks, size)) for name in names}
    squares = {name: np.zeros(args.blocks) for name in names}
    same = np.zeros(args.blocks)
    counts = np.zeros(args.blocks)
    play: dict[str, list[int]] = {name: [] for name in names}
    duels: list[int] = []
    trunks: list[dict[str, Any]] = []
    branches: list[dict[str, Any]] = []
    started = time.perf_counter()
    for later in range(args.updates):
        block = later * args.blocks // args.updates
        seed, games = update_games(trainer, later)
        head, head_play, groups = headed(trainer, games, seed, later, args)
        generator = np.random.default_rng([args.seed, later])
        branch, branch_play, trunk_told, branch_told = branched(
            trainer, games, groups, args, generator
        )
        for one, other in zip(head, branch, strict=True):
            sums["head"][block] += one
            sums["branch"][block] += other
            squares["head"][block] += float(one @ one)
            squares["branch"][block] += float(other @ other)
            same[block] += float(one @ other)
            counts[block] += 1
        play["head"] += head_play
        play["branch"] += branch_play
        duels += [len(group) for group in groups]
        for told in branch_told:
            told["update"] = later
        trunks += trunk_told
        branches += branch_told
        print(
            f"update {later + 1} of {args.updates}: {len(games)} duels, "
            f"{len(branch_told)} branches, {time.perf_counter() - started:.0f} s",
            flush=True,
        )
    trainer.close()
    found: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "updates": args.updates,
        "blocks": args.blocks,
        "branches_a_duel": args.branches,
        "groups": int(counts.sum()),
        "duels_per_group": float(np.mean(duels)),
        "counts": counts.tolist(),
        "seconds": time.perf_counter() - started,
        "cross_gram": (sums["head"] @ sums["branch"].T).tolist(),
        "cross_same": same.tolist(),
        "trunks": trunks,
        "branches": branches,
    }
    for name in names:
        found[name] = {
            "gram": (sums[name] @ sums[name].T).tolist(),
            "squares": squares[name].tolist(),
            "counts": counts.tolist(),
            "play_per_group": float(np.mean(play[name])),
        }
    return found


# The report.


def report(found: dict[str, Any]) -> dict[str, Any]:
    head = per_decision(found["head"])
    branch = per_decision(found["branch"])
    gap, error = signal_gap(found["branch"], found["head"])
    every = np.arange(len(found["counts"]))
    agree = agreement(found, every)
    agree_error = jackknifed([agreement(found, np.delete(every, block)) for block in every])
    in_duels = by_blocks(
        np.array(found["head"]["gram"]), np.array(found["head"]["squares"]),
        np.array(found["counts"]), float(found["duels_per_group"]),
    )  # fmt: skip
    decisions_a_duel = found["head"]["play_per_group"] / found["duels_per_group"]
    branches = found["branches"]
    credit = np.array([branch["credit"] for branch in branches], dtype=float)
    came = np.array([branch["came"] for branch in branches], dtype=bool)
    turn = np.array([branch["turn"] for branch in branches], dtype=int)
    by_turn = {}
    for low, high in TURNS:
        if low == high:
            name = f"turn {low}"
        elif high < TURNS[-1][1]:
            name = f"turns {low}-{high}"
        else:
            name = f"turns {low} on"
        inside = came & (turn >= low) & (turn <= high)
        if inside.any():
            by_turn[name] = {
                "branches": int(inside.sum()),
                "apart": float((credit[inside] != 0.0).mean()),
            }
    trunks = found["trunks"]
    return {
        "reading": signal_reading(branch["signal_per_duel"], head["signal_per_duel"], error),
        "head": head,
        "branch": branch,
        "gap": gap,
        "gap_error": error,
        "head_in_duels": in_duels,
        "decisions_a_duel": decisions_a_duel,
        "agreement": agree,
        "agreement_error": agree_error,
        "groups": found["groups"],
        "branches": len(branches),
        "not_came": int((~came).sum()),
        "apart": float((credit[came] != 0.0).mean()) if came.any() else 0.0,
        "by_turn": by_turn,
        "trunk_decisions": float(np.mean([trunk["decisions"] for trunk in trunks])),
        "branch_later": float(np.mean([branch["later"] for branch in branches])),
        "without_branches": float(np.mean([trunk["left"] <= 0.0 for trunk in trunks])),
        "head_play_per_group": found["head"]["play_per_group"],
        "branch_play_per_group": found["branch"]["play_per_group"],
    }


def shown(result: dict[str, Any]) -> str:
    head, branch = result["head"], result["branch"]
    a_duel = result["decisions_a_duel"]
    lines = [
        (
            f"{result['groups']} groups; {result['branches']:,} branches "
            f"({result['not_came']} not coming to their decision)"
        ),
        (
            f"1. Branch credit gives the step more signal: {result['reading']}. A decision "
            f"played: branch credit {branch['signal_per_duel']:.3e} ± "
            f"{branch['signal_error']:.3e}, the head's {head['signal_per_duel']:.3e} ± "
            f"{head['signal_error']:.3e}; the gap {result['gap']:+.3e} ± "
            f"{result['gap_error']:.3e}."
        ),
        "Beside it:",
        (
            f"  the head's in duels, as on 2026-10-22: "
            f"{result['head_in_duels']['signal_per_duel']:.2e} ± "
            f"{result['head_in_duels']['signal_error']:.2e} a duel, a noise scale of "
            f"{result['head_in_duels']['noise_scale']:,.0f} ± "
            f"{result['head_in_duels']['error']:,.0f} duels"
        ),
        (
            f"  in duels of play ({a_duel:.0f} decisions a duel played as training plays): "
            f"branch credit {branch['signal_per_duel'] * a_duel:.2e}, the head's "
            f"{head['signal_per_duel'] * a_duel:.2e} a duel; noise scales "
            f"{branch['noise_scale'] / a_duel:,.0f} and {head['noise_scale'] / a_duel:,.0f} "
            f"duels of play (shared parts {branch['shared_z']:.1f} and {head['shared_z']:.1f} "
            f"errors from none)"
        ),
        (
            f"  the two steps point the same way at {result['agreement']:.2f} ± "
            f"{result['agreement_error']:.2f}"
        ),
        (
            f"  a branch ends apart from its trunk at {result['apart']:.1%}; "
            + "; ".join(
                f"{name} {told['apart']:.1%} of {told['branches']:,}"
                for name, told in result["by_turn"].items()
            )
        ),
        (
            f"  a duel's play: its trunk {result['trunk_decisions']:.0f} decisions, a branch "
            f"{result['branch_later']:.0f} after its decision; a group "
            f"{result['branch_play_per_group']:,.0f} against "
            f"{result['head_play_per_group']:,.0f} played as training plays; "
            f"{result['without_branches']:.1%} of the trunks with nothing to branch"
        ),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    measuring = commands.add_parser("measure")
    measuring.add_argument("checkpoint", type=Path)
    measuring.add_argument("--run-json", type=Path, required=True, help="the run's run.json")
    measuring.add_argument("--output", type=Path, required=True)
    measuring.add_argument("--updates", type=int, default=32)
    measuring.add_argument("--groups", type=int, default=8, help="groups of an update's duels")
    measuring.add_argument("--blocks", type=int, default=16, help="blocks of updates")
    measuring.add_argument("--branches", type=int, default=8, help="branches a duel")
    measuring.add_argument("--seed", type=int, default=2012, help="of the branches drawn")
    measuring.add_argument("--learners", default=None, help="comma-separated; the run's by default")
    measuring.add_argument(
        "--opponents", default=None, help="comma-separated; the run's by default"
    )
    measuring.add_argument("--threads", type=int, default=16, help="the pools' threads")
    measuring.add_argument("--slots", type=int, default=24)
    measuring.add_argument("--torch-threads", type=int, default=8)
    measuring.add_argument("--chunk", type=int, default=1024, help="samples a part, for memory")
    measuring.add_argument("--branch-chunk", type=int, default=512, help="branches a part")
    measuring.add_argument(
        "--scratch-run",
        type=Path,
        default=ROOT / "runs" / "branch-credit",
        help="the run the trainer is told of; nothing is written there",
    )
    reported = commands.add_parser("report")
    reported.add_argument("found", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        print(shown(report(json.loads(args.found.read_text()))))
        return
    found = measure(args)
    args.output.write_text(json.dumps(found))
    print(shown(report(found)))


if __name__ == "__main__":
    main()

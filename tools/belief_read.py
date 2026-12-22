"""The belief head's own numbers: reading 5 of
experiments/2026-12-17-kept-cards-and-belief-head.md, beside the arm's verdict, without one.

    YGO_EXTRA_DECKS=LISTS .venv/bin/python tools/belief_read.py play CHECKPOINT \\
        --duels N --output OUT.json
    .venv/bin/python tools/belief_read.py gradients RUN/r0 RUN/r1 ... [--span 500] --output OUT.json

`play`: the network of CHECKPOINT plays N duels of its run's own dealing (its lists, its pairs, its
seats; `orchestration._games`, its past selves left out) against itself at its first choice, from
rollouts the run never reaches: those of its schedule from the index HELD on. At each of its
decisions, the head kept beside the checkpoint guesses the other player's cards the decision does
not show its seat (`DuelPool.hidden`, from the duel with nothing hidden). Of each hidden card, the
head's cross-entropy under its group's distribution, beside two guesses that read nothing: each
card's share of the copies in the run's lists, and that share among the cards that can be where the
card is (the Main Deck's for the hand, the monsters' for a face-down monster, the Spells' and Traps'
for a face-down Spell or Trap). By group, and by span of turns. Neither guess is the head's to beat:
they tell what it learned beyond the lists.

`gradients`: from the metrics of a ring's runs, at each update's first minibatch, the policy
loss's gradient's norm over the head's at a weight of 1 (as tools/belief_probe.py reads it) and
the two gradients' cosine, the median of each span of SPAN updates of the learner.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import statistics
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

GROUPS = ("hand", "monsters", "spells")
# The first of the rollouts a run never reaches: no run makes a million updates.
HELD = 1_000_000
# The spans of turns told apart, as reading 1 told them.
# The spans of turns told apart, by their first turn; the last goes on to the end.
SPANS = (0, 1, 2, 3, 5, 7, 11)
GUESSES = ("head", "lists", "where")
CARDS = ROOT / "native/ygo-policies/vendor/BabelCdb/cards.cdb"
TYPE_MONSTER, TYPE_SPELL, TYPE_TRAP = 0x1, 0x2, 0x4


def span_name(index: int) -> str:
    low = SPANS[index]
    if index + 1 == len(SPANS):
        return f"{low}+"
    high = SPANS[index + 1] - 1
    return f"{low}" if low == high else f"{low}-{high}"


def priors(names: list[str], codes: np.ndarray) -> dict[str, np.ndarray]:
    """Each guess that reads nothing, as log-probabilities over the head's entries (its cards, then
    any other): each card's share of the copies in the lists ``names``, and that share among the
    cards that can be in each group. An entry no copy reaches is given half a copy."""
    from ygo_training.environment import Environment

    with Environment(ROOT) as environment:
        main: dict[int, int] = {}
        every: dict[int, int] = {}
        for name in names:
            entry = environment.decks[name]
            for code in entry["main"]:
                main[int(code)] = main.get(int(code), 0) + 1
                every[int(code)] = every.get(int(code), 0) + 1
            for code in entry["extra"]:
                every[int(code)] = every.get(int(code), 0) + 1
    with sqlite3.connect(f"file:{CARDS}?mode=ro", uri=True) as db:
        kinds = dict(db.execute("select id, type from datas"))
    place = {int(code): index for index, code in enumerate(codes.tolist())}
    width = len(place) + 1

    def logs(counts: dict[int, int], keep: Any) -> np.ndarray:
        copies = np.full(width, 0.5)
        for code, count in counts.items():
            if keep(code):
                copies[place.get(code, width - 1)] += count
        return np.log(copies / copies.sum())

    monster = lambda code: bool(kinds.get(code, 0) & TYPE_MONSTER)
    spell = lambda code: bool(kinds.get(code, 0) & (TYPE_SPELL | TYPE_TRAP))
    shares = logs(every, lambda code: True)
    return {
        "lists": np.stack([shares, shares, shares]),
        "where": np.stack(
            [logs(main, lambda code: True), logs(every, monster), logs(every, spell)]
        ),
    }


def held(run: dict[str, Any], duels: int) -> list[dict[str, Any]]:
    """``duels`` duels of the run's own dealing against itself, from its rollouts of the index
    `HELD` on, as its schedule numbers their seeds (`TrainingSchedule.rollout_seed`). The
    network sits in both seats of every one: a run's past selves, where it has them, are left
    out."""
    from ygo_training.schedules import (
        ROLLOUT_SEED_SLOTS,
        ROLLOUT_SEED_STRIDE,
        RUN_SEED_MULTIPLIER,
        allocate_matchup_seats,
        rollout_games,
    )

    if int(run["duels"]) != int(run["self_play_duels"]):
        raise SystemExit("A run whose duels are all against itself, as the arms' are")
    games: list[dict[str, Any]] = []
    index = HELD
    while len(games) < duels:
        slot = (int(run["seed"]) * RUN_SEED_MULTIPLIER + index) % ROLLOUT_SEED_SLOTS
        seed = slot * ROLLOUT_SEED_STRIDE
        learners, opponents, others = allocate_matchup_seats(
            list(run["learners"]),
            list(run["opponents"]),
            int(run["duels"]),
            itself=int(run["self_play_duels"]),
            seed=seed ^ 0x4F50504F,
            pairs=str(run["self_play_pairs"]),
        )
        games.extend(rollout_games(seed, int(run["workers"]), opponents, learners, others))
        index += 1
    return games[:duels]


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.belief_head import BeliefHead
    from ygo_training.checkpoints import beside, load_inference_model
    from ygo_training.pool import DuelPool, _setups, seat_of

    torch.set_num_threads(args.torch_threads)
    model, _ = load_inference_model(args.checkpoint, device=args.device)
    model.eval()
    payload = torch.load(
        beside(args.checkpoint, "belief-head"), map_location=args.device, weights_only=False
    )
    codes = payload["belief-head"]["codes"]
    head = BeliefHead(model, codes.tolist()).to(args.device)
    head.load_state_dict(payload["belief-head"])
    head.eval()
    run = json.loads((args.checkpoint.parent.parent / "run.json").read_text(encoding="utf8"))
    against = int(run["duels"]) > int(run["self_play_duels"])
    names = sorted({*run["learners"], *(run["opponents"] if against else [])})
    guesses = {
        name: torch.from_numpy(array).float()
        for name, array in priors(names, codes.cpu().numpy()).items()
    }
    if run.get("pair_weights") or run.get("learner_seat") is not None:
        raise SystemExit("A run dealt by weights or with a fixed seat: not read here")
    games = held(run, args.duels)
    setups = _setups(run["learners"][0], games, seat_of(model), args.limit, hidden=True)
    # Of each group and each span of turns: the hidden cards, and each guess's summed loss.
    cards = np.zeros((len(GROUPS), len(SPANS)))
    summed = np.zeros((len(GUESSES), len(GROUPS), len(SPANS)))
    decisions = 0
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        pool.submit(setups, keep=True, show=True)
        answers: Any = ()
        while True:
            round_ = pool.step(answers)
            if not len(round_):
                if round_.in_flight:
                    raise SystemExit(f"{round_.in_flight} duels neither ended nor asked")
                break
            rows = round_.row
            if (rows < 0).any():
                raise SystemExit("a decision of a duel not kept")
            hidden = pool.hidden(rows)
            batch = {
                name: torch.from_numpy(array).to(args.device)
                for name, array in round_.arrays.items()
            }
            with torch.no_grad():
                logits, _, state, _, _ = model.parts(batch)
                guessed = head(state).float().cpu()
            answers = logits.argmax(-1).cpu().numpy().astype(np.uint32)
            code = torch.from_numpy(hidden["hidden_code"].astype(np.int64))
            group = torch.from_numpy(hidden["hidden_group"].astype(np.int64))
            entries = head.entries(code.to(head.codes.device)).cpu()
            index = group.clamp(min=1) - 1
            losses = [
                -guessed.gather(1, index.unsqueeze(-1).expand(-1, -1, head.cards))
                .gather(2, entries.unsqueeze(-1))
                .squeeze(-1),
                *(-guesses[name][index, entries] for name in GUESSES[1:]),
            ]
            turns = np.array([int(view["turn"]) for view in round_.views])
            span = np.searchsorted(np.array(SPANS), turns, side="right") - 1
            present = (group > 0).numpy()
            where = (index.numpy()[present], np.broadcast_to(span[:, None], present.shape)[present])
            np.add.at(cards, where, 1)
            for place, loss in enumerate(losses):
                np.add.at(summed[place], where, loss.numpy()[present])
            decisions += len(turns)
            pool.forget_rows(rows)

    def told(count: np.ndarray, total: np.ndarray) -> dict[str, Any]:
        number = float(count.sum())
        return {
            "cards": int(number),
            **{
                name: float(total[place].sum()) / max(number, 1.0)
                for place, name in enumerate(GUESSES)
            },
        }

    read: dict[str, Any] = {"all": told(cards, summed)}
    for group_place, name in enumerate(GROUPS):
        read[name] = told(cards[group_place], summed[:, group_place])
    for span_place in range(len(SPANS)):
        read[f"turn {span_name(span_place)}"] = told(cards[:, span_place], summed[:, :, span_place])
        for group_place, name in enumerate(GROUPS):
            read[f"{name}, turn {span_name(span_place)}"] = told(
                cards[group_place, span_place], summed[:, group_place, span_place]
            )
    found = {
        "checkpoint": str(args.checkpoint),
        "held": HELD,
        "duels": args.duels,
        "decisions": decisions,
        "head_cards": int(codes.numel()),
        "even": math.log(int(codes.numel()) + 1),
        "read": read,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=1) + "\n", encoding="utf8")
    print(f"{decisions} decisions; an even guess {found['even']:.2f} a card")
    for key, entry in read.items():
        if not entry["cards"]:
            continue
        print(
            f"  {key:22s} {entry['cards']:8d} cards: head {entry['head']:.3f}, lists {entry['lists']:.3f}, where it lies {entry['where']:.3f}"
        )


def gradients(args: argparse.Namespace) -> None:
    """Of a ring's runs (`experiments/commands/ring.sh`), given in their order, each making one
    pass in turn: the update of run ``k`` of ``of`` numbered ``i`` among its own is the
    learner's ``i * of + k``, so a span of the learner's updates is the same span of each run's
    own, over ``of``."""
    of = len(args.runs)
    own = max(args.span // of, 1)
    spans: dict[int, dict[str, list[float]]] = {}
    for run in args.runs:
        lines = (run / "metrics.jsonl").read_text(encoding="utf8").splitlines()
        for place, line in enumerate(row for row in lines if row.strip()):
            row = json.loads(line)
            if "belief_head_gradient_norm" not in row:
                continue
            entry = spans.setdefault(place // own, {"policy_over_head": [], "cosine": []})
            head = float(row["belief_head_gradient_norm"])
            if head > 0:
                entry["policy_over_head"].append(
                    float(row["belief_head_policy_gradient_norm"]) / head
                )
            entry["cosine"].append(float(row["belief_head_gradient_cosine"]))
    read = [
        {
            "updates": [span * own * of, (span + 1) * own * of],
            "rows": len(entry["cosine"]),
            **{
                name: statistics.median(values) if values else None
                for name, values in entry.items()
            },
        }
        for span, entry in sorted(spans.items())
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"runs": [str(run) for run in args.runs], "read": read}, indent=1) + "\n",
        encoding="utf8",
    )
    for entry in read:
        ratio = entry["policy_over_head"]
        print(
            f"  updates {entry['updates'][0]:6d}-{entry['updates'][1]:6d}: policy over head "
            f"{'-' if ratio is None else f'{ratio:.3f}'}, cosine {entry['cosine']:+.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    playing = commands.add_parser("play")
    playing.add_argument("checkpoint", type=Path)
    playing.add_argument("--duels", type=int, default=1000)
    playing.add_argument("--limit", type=int, default=4096)
    playing.add_argument("--threads", type=int, default=8)
    playing.add_argument("--slots", type=int, default=64)
    playing.add_argument("--torch-threads", type=int, default=4)
    playing.add_argument("--device", default="cpu")
    playing.add_argument("--output", type=Path, required=True)
    reading = commands.add_parser("gradients")
    reading.add_argument(
        "runs", type=Path, nargs="+", help="the ring's run folders in their order (r0, r1, ...)"
    )
    reading.add_argument("--span", type=int, default=500)
    reading.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "play":
        if "YGO_EXTRA_DECKS" not in os.environ:
            parser.error("YGO_EXTRA_DECKS names the lists the run plays")
        play(args)
    else:
        gradients(args)


if __name__ == "__main__":
    main()

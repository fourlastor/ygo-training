"""What each view of a duel costs in speed (`TrainerConfig.seat_view`).

    YGO_EXTRA_DECKS=LISTS .venv/bin/python tools/view_speed.py CHECKPOINT \\
        --output OUT.json [--duels 120 --device cuda --memory 0.2]

The engine's side: CHECKPOINT, a network shown what its seat keeps, plays
itself at its first choice, DUELS of them between the lists `YGO_EXTRA_DECKS`
names, and its answers are kept. They are then given again, with no network
asked, in seats of each kind: shown what the seat keeps with its pilot beside
it, as a run trains such a network; the same with no pilot (`alone`); and shown
all a player can tell, beside which none sits. No zone is left to a pilot nor
drawn by a seat, so that every kind plays the same duels: their digests are
compared. A duel's time is that of the library (the engine, the pilots, what
the seat keeps and the packing: `Round.seconds`), one duel at a time on one
thread.

The networks' side: a network of each view, of CHECKPOINT's shape and from one
seed, called on the same decisions, as many a call as `--minibatch`, each shown
them as its seat is: a call as a round of play makes it, and a training pass
(the call, the loss of its answers and its backward pass). The arrays a call of
each view sends to the card are counted.

A duel or a minibatch is timed `--repeats` times in every kind, the kinds by
turns, and its time is the least of them: what else the machine does only adds
to it, and a run beside this one that works in waves would fall on one kind
more than on another. The kinds are compared by their sums, the error from how
the duels, or the minibatches, differ in it.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEATS: dict[str, dict[str, Any]] = {
    "kept": {"control": "caller", "kept": True},
    "kept, no pilot": {"control": "caller", "kept": True, "alone": True},
    "full": {"control": "caller", "full": True},
}


def setups(duels: int, seed: int, seat: dict[str, Any]) -> list[dict[str, Any]]:
    """Duels between the lists brought in from outside the pool, or between
    the pool's decks where there are none."""
    from ygo_training.environment import listed, pool

    names = sorted(listed(ROOT)) or sorted(pool(ROOT))
    rng = random.Random(seed)
    return [
        {
            "seed": seed + index,
            "decks": [rng.choice(names), rng.choice(names)],
            "seats": [seat, seat],
            "options": {"delegate_placement": False, "skip_single": True, "history": 32},
            "limit": 4096,
        }
        for index in range(duels)
    ]


def played(
    pool: Any, dealt: list[dict[str, Any]], answer: Any, keep: bool = False
) -> dict[str, Any]:
    """The duels taken to their end, ``answer`` told each round and where its
    decisions' duels stand among ``dealt``: how long the library took, the
    duels' digests, and the row and the duel of each decision, in the order
    they were asked."""
    pool.forget()
    first = pool.submit(dealt, keep=keep)
    seconds = 0.0
    digests: list[str | None] = [None] * len(dealt)
    rows: list[int] = []
    of: list[int] = []
    answers: Any = ()
    while True:
        round_ = pool.step(answers)
        seconds += float(round_.seconds.get("threads", 0.0))
        for over in round_.finished:
            digests[int(over["duel"]) - first] = str(over["digest"])
        if not len(round_):
            if round_.in_flight:
                raise SystemExit(f"{round_.in_flight} duels neither ended nor asked")
            break
        places = round_.duel - first
        answers = answer(round_, places)
        rows += round_.row.tolist()
        of += places.tolist()
    if None in digests:
        raise SystemExit("a duel ended without its digest")
    return {"seconds": seconds, "digests": digests, "rows": rows, "of": of}


def again(given: list[list[int]]) -> Any:
    """What answers the duels as they were answered: those of ``given``, by
    the duel's place."""
    left = [iter(answers) for answers in given]
    return lambda _, places: np.asarray([next(left[at]) for at in places.tolist()], np.uint32)


def by_turns(kinds: list[str], repeats: int) -> list[str]:
    """The kinds, each ``repeats`` times, none always after the same one."""
    return [kind for turn in range(repeats) for kind in (kinds[::-1] if turn % 2 else kinds)]


def compared(times: dict[str, list[float]], base: str) -> dict[str, dict[str, float]]:
    """How much more each kind takes than ``base`` over all that was timed,
    and the error of it from how its parts differ."""
    found = {}
    ones = times[base]
    for kind, others in times.items():
        if kind != base:
            ratio = sum(others) / sum(ones)
            off = [other - ratio * one for one, other in zip(ones, others, strict=True)]
            spread = math.sqrt(sum(each * each for each in off) * len(off) / (len(off) - 1))
            found[kind] = {"added": ratio - 1, "error": spread / sum(ones)}
    return found


def asked(pool: Any, model: Any, args: argparse.Namespace) -> tuple[list[list[int]], list[str]]:
    """The answers the network gives itself in each duel, and their digests."""
    import torch

    given: list[list[int]] = [[] for _ in range(args.duels)]

    def first_choice(round_: Any, places: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits, _ = model({name: torch.from_numpy(of) for name, of in round_.arrays.items()})
        chosen = logits.argmax(-1).numpy().astype(np.uint32)
        for place, answer in zip(places.tolist(), chosen.tolist(), strict=True):
            given[place].append(answer)
        return chosen

    found = played(pool, setups(args.duels, args.seed, SEATS["kept"]), first_choice)
    return given, found["digests"]


def engines(given: list[list[int]], digests: list[str], args: argparse.Namespace) -> dict[str, Any]:
    """The library's time a decision in each kind of seat, on one and the same
    duels."""
    from ygo_training.pool import DuelPool

    least = {kind: [math.inf] * args.duels for kind in SEATS}
    with DuelPool(ROOT, threads=1, slots=1) as pool:
        for kind in by_turns(list(SEATS), args.repeats):
            for place, setup in enumerate(setups(args.duels, args.seed, SEATS[kind])):
                found = played(pool, [setup], again(given[place : place + 1]))
                if found["digests"] != digests[place : place + 1]:
                    raise SystemExit(f"{kind}: duel {place} is not the network's own")
                least[kind][place] = min(least[kind][place], found["seconds"])
    decisions = [len(answers) for answers in given]
    return {
        "duels": args.duels,
        "decisions": sum(decisions),
        "seconds_a_decision": {kind: sum(least[kind]) / sum(decisions) for kind in SEATS},
        "less_the_kept_view": compared(least, "kept"),
        "by_duel": {"decisions": decisions, **least},
    }


def networks(pool: Any, model: Any, given: list[list[int]], args: argparse.Namespace) -> dict:
    """The time of a call and of a training pass of a network of each view."""
    import torch

    from ygo_training import copies
    from ygo_training.model import PolicyValueNet

    cuda = args.device.startswith("cuda")
    if cuda:
        torch.cuda.set_per_process_memory_fraction(args.memory)
    torch.use_deterministic_algorithms(True)
    views = ["kept", "full"]
    built = {}
    for view in views:
        torch.manual_seed(7)
        built[view] = PolicyValueNet(
            model.embedding_dim,
            model.hidden_dim,
            board_representation=args.board or model.board_representation,
            member_values=model.member_values,
            effect_index=model.effect_index,
            identity_codes=getattr(model.card_identity, "codes", None),
            seat_view=view,
        ).to(args.device)
    # The decisions of the duels in one order for both, each kept as its seat saw it.
    minibatches: dict[str, list[dict[str, np.ndarray]]] = {}
    for view in views:
        found = played(pool, setups(args.duels, args.seed, SEATS[view]), again(given), keep=True)
        # A decision by its duel and its place there, however the rounds fell.
        counted = [0] * args.duels
        placed = []
        for row, duel in zip(found["rows"], found["of"], strict=True):
            placed.append((duel, counted[duel], row))
            counted[duel] += 1
        rows = [row for _, _, row in sorted(placed)]
        order = np.random.default_rng(args.seed).permutation(len(rows))
        chosen = [rows[place] for place in order[: args.minibatch * args.minibatches].tolist()]
        if len(chosen) < 2 * args.minibatch:
            raise SystemExit(f"{len(rows)} decisions are too few for calls of {args.minibatch}")
        minibatches[view] = [
            pool.batch(chosen[at : at + args.minibatch])
            for at in range(0, len(chosen) - args.minibatch + 1, args.minibatch)
        ]

    def wait() -> None:
        if cuda:
            torch.cuda.synchronize()

    def call(view: str, arrays: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            built[view](copies.sent(arrays, args.device))

    def trained(view: str, arrays: dict[str, np.ndarray]) -> None:
        network = built[view]
        network.zero_grad(set_to_none=True)
        batch = copies.sent(arrays, args.device)
        logits, values = network(batch)
        loss = torch.where(batch["action_mask"], logits, 0.0).square().sum() + values.square().sum()
        loss.backward()

    count = len(minibatches["kept"])
    told: dict[str, Any] = {
        "minibatch": args.minibatch,
        "minibatches": count,
        "board_representation": args.board or model.board_representation,
        "parameters": {
            view: sum(weight.numel() for weight in built[view].parameters()) for view in views
        },
        "bytes_a_decision": {
            view: sum(array.nbytes for arrays in minibatches[view] for array in arrays.values())
            / (args.minibatch * count)
            for view in views
        },
    }
    for name, work in (("a call", call), ("a training pass", trained)):
        least = {view: [math.inf] * count for view in views}
        for view in views:
            work(view, minibatches[view][0])
        for place in range(count):
            for view in by_turns(views, args.repeats):
                wait()
                started = time.perf_counter()
                work(view, minibatches[view][place])
                wait()
                least[view][place] = min(least[view][place], time.perf_counter() - started)
        told[name] = {
            "milliseconds": {view: 1e3 * sum(least[view]) / count for view in views},
            **compared(least, "kept")["full"],
        }
    return told


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--duels", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20_261_222)
    parser.add_argument("--threads", type=int, default=6, help="of the network's own games")
    parser.add_argument("--slots", type=int, default=48)
    parser.add_argument("--torch-threads", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--memory", type=float, default=0.2, help="the share of a card's to use")
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--minibatches", type=int, default=16)
    parser.add_argument("--board", help="another reading of the board than the checkpoint's")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, view_of

    torch.set_num_threads(args.torch_threads)
    model, _ = load_inference_model(args.checkpoint, device="cpu")
    if view_of(model) != "kept":
        raise SystemExit(f"{args.checkpoint} is shown {view_of(model)!r}, not what its seat keeps")
    model.eval()
    found: dict[str, Any] = {"checkpoint": str(args.checkpoint), "seed": args.seed}
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        given, digests = asked(pool, model, args)
        found["library"] = library = engines(given, digests, args)
        found["networks"] = read = networks(pool, model, given, args)
    args.output.write_text(json.dumps(found, indent=2) + "\n")
    print(f"{library['decisions']:,} decisions of {args.duels} duels, the same in every seat")
    for kind, seconds in library["seconds_a_decision"].items():
        less = library["less_the_kept_view"].get(kind)
        print(
            f"  {kind}: {1e6 * seconds:.1f} µs a decision"
            + ("" if less is None else f" ({less['added']:+.1%} ± {less['error']:.1%})")
        )
    for name in ("a call", "a training pass"):
        print(
            f"  {name} of {args.minibatch}: {read[name]['milliseconds']['kept']:.1f} ms kept, "
            f"{read[name]['milliseconds']['full']:.1f} ms full "
            f"({read[name]['added']:+.1%} ± {read[name]['error']:.1%})"
        )
    sent = read["bytes_a_decision"]
    print(f"  bytes a decision sent: {sent['kept']:,.0f} kept, {sent['full']:,.0f} full")


if __name__ == "__main__":
    main()

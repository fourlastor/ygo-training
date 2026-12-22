"""Where an outside AI's choices cost it a game, read from the replays of
`tools/outside_duels.py play --records`, as a person's duel is read (`tools/web_client_reading.py
what-if`).

    uv run python tools/outside_misplays.py OUT.json --replays DIR --checkpoint CHECKPOINT \\
        [--lost 40] [--playouts 64] [--every-kind] [--workers 8] [--sample-seed 2012]

A replay is played again exactly, both seats recorded. `--lost` of the games the outside AI lost
are read, drawn by `--sample-seed`. At each decision of the outside AI's seat (a Main or Battle
Phase command, every kind with `--every-kind`) where CHECKPOINT's first choice is another answer,
the game is cut and played on twice from there, with the outside AI's answer and with the
checkpoint's, the checkpoint then answering both seats, the zones its cards go to included: once
by its first choices and PLAYOUTS times sampled from its probabilities. The outside AI's wins of
each are told, a branch marked where the checkpoint's answer wins a sixth of the playouts more or
less. A playout measures a choice as the checkpoint would follow it up, not as the outside AI
would. Each branch goes to OUT.json with the decision as the outside AI's seat saw it: life points,
both hands as it knew them, both fields.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from contextlib import closing
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ygo_training.checkpoints import load_inference_model
from ygo_training.edopro import CARDS_DATABASE, describer
from ygo_training.edopro_review import alike
from ygo_training.environment import Environment
from ygo_training.inference import scored
from ygo_training.pool import SHOWN, view_of

COMMANDS = ("Idle", "Battle")
APART = 6
# A deck of the pool in whose place a list was played: the record holds its cards.
PLACEHOLDER = "blackwing"
HAND, MONSTERS, SPELLS, GRAVE = 2, 3, 4, 5
POSITIONS = {1: "ATK", 2: "set", 4: "DEF", 8: "set"}


def first_choice(model: torch.nn.Module, environment: Environment, view: dict[str, Any]) -> int:
    count = len(view["choices"])
    return int(scored(model, environment, [view], "cpu")[0][0, :count].argmax())


def sampled_choice(
    model: torch.nn.Module, environment: Environment, view: dict[str, Any], rng: random.Random
) -> int:
    count = len(view["choices"])
    scores = scored(model, environment, [view], "cpu")[0][0, :count]
    weights = torch.softmax(scores.double(), -1).tolist()
    return rng.choices(range(count), weights)[0]


def played(
    environment: Environment,
    model: torch.nn.Module,
    replay: dict[str, Any],
    *,
    cut: int | None = None,
    answer: str | None = None,
    shown: dict[str, Any] | None = None,
    sampled: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The replay, both seats recorded and the outside AI's observed, whole or cut before the
    engine's answer `cut`: there the outside AI's question is answered as `answer` says
    ("theirs": as recorded, `shown` the view read whole; "ours": the checkpoint's first choice),
    and every one after by the checkpoint at both seats, by its first choice or with `sampled`
    drawn from its probabilities by that seed. Its views of the outside AI's seat, and the end."""
    record = dict(replay["record"])
    if cut is not None:
        record["responses"] = record["responses"][:cut]
    outside = int(replay["outside"])
    seats = [
        {
            **SHOWN[view_of(model)],
            "control": "record",
            "handover": True,
            "observe": player == outside,
            "alone": True,
        }
        for player in (0, 1)
    ]
    setup = {
        "seed": int(replay["seed"]),
        "decks": [PLACEHOLDER, PLACEHOLDER],
        "seats": seats,
        "record": record,
        "keep_record": True,
        "limit": 4096,
        # No pilot: the checkpoint places the cards once a seat is its own.
        "options": {"delegate_placement": False, "skip_single": True, "history": 32},
    }
    rng = random.Random(sampled)
    views: list[dict[str, Any]] = []
    handed = False
    with environment.start(setup) as episode:
        while True:
            event = episode.advance()
            views.extend(view for view in event["samples"] if int(view["player"]) == outside)
            view = event["decision"]
            if view is not None:
                if int(view["player"]) == outside and not handed:
                    handed = True
                    if answer == "theirs":
                        assert shown is not None
                        if [c["kind"] for c in view["choices"]] != [
                            c["kind"] for c in shown["choices"]
                        ]:
                            raise ValueError(f"another decision at answer {cut}")
                        choice = int(shown["chosen"])
                    else:
                        choice = first_choice(model, environment, view)
                elif sampled is None:
                    choice = first_choice(model, environment, view)
                else:
                    choice = sampled_choice(model, environment, view, rng)
                episode.choose(choice)
            if event["over"] is not None:
                return views, event["over"]


WORKER: dict[str, Any] = {}


def _start(checkpoint: str) -> None:
    torch.set_num_threads(1)
    WORKER["environment"] = Environment(ROOT)
    WORKER["model"] = load_inference_model(Path(checkpoint), device="cpu")[0]


def _branch(task: tuple[str, int, str, int | None, dict[str, Any]]) -> tuple[tuple, bool]:
    path, cut, answer, sampled, view = task
    replay = json.loads(Path(path).read_text(encoding="utf8"))
    _, over = played(
        WORKER["environment"],
        WORKER["model"],
        replay,
        cut=cut,
        answer=answer,
        shown=view,
        sampled=sampled,
    )
    return (path, cut, answer, sampled), over["winner"] == int(replay["outside"])


def board(view: dict[str, Any], names: dict[int, str]) -> dict[str, Any]:
    """The decision as the seat saw it: life points, hands, fields, Graveyards."""

    def card(c: dict[str, Any]) -> str:
        name = names.get(int(c["code"]), "a hidden card") if int(c["code"]) else "a hidden card"
        if int(c["location"]) == MONSTERS:
            return f"{name} ({POSITIONS.get(int(c['position']), '?')} {c['attack']}/{c['defense']})"
        if int(c["location"]) == SPELLS:
            return f"{name} ({'set' if int(c['position']) in (2, 8, 10) else 'face-up'})"
        return name

    sides: dict[str, dict[str, list[str]]] = {"theirs": {}, "ours": {}}
    for c in view["cards"]:
        where = {
            HAND: "hand",
            MONSTERS: "monsters",
            SPELLS: "spells and traps",
            GRAVE: "graveyard",
        }.get(int(c["location"]))
        if where:
            side = "theirs" if int(c["controller"]) == 0 else "ours"
            sides[side].setdefault(where, []).append(card(c))
    lp = view["life_points"]
    return {"turn": int(view["turn"]), "life points": {"theirs": lp[0], "ours": lp[1]}, **sides}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lost", type=int, default=40)
    parser.add_argument("--playouts", type=int, default=64)
    parser.add_argument("--every-kind", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sample-seed", type=int, default=2012)
    args = parser.parse_args()

    torch.set_num_threads(4)
    model, _ = load_inference_model(args.checkpoint, device="cpu")
    paths = sorted(args.replays.glob("*.json"))
    lost = []
    for path in paths:
        replay = json.loads(path.read_text(encoding="utf8"))
        if replay.get("winner") is not None and replay["winner"] != replay["outside"]:
            lost.append(path)
    chosen = sorted(random.Random(args.sample_seed).sample(lost, min(args.lost, len(lost))))
    print(
        f"{len(lost)} of {len(paths)} replays lost by the outside AI; {len(chosen)} read",
        flush=True,
    )
    tasks, branches = [], []
    with Environment(ROOT) as environment:
        describe = describer(environment)
        with closing(
            sqlite3.connect(f"file:{environment.root / CARDS_DATABASE}?mode=ro", uri=True)
        ) as db:
            names = {
                int(code): str(name) for code, name in db.execute("select id, name from texts")
            }
        for path in chosen:
            replay = json.loads(path.read_text(encoding="utf8"))
            views, over = played(environment, model, replay)
            if over["record"]["responses"] != replay["record"]["responses"]:
                print(f"{path.name}: does not play again as recorded", flush=True)
                continue
            for view in views:
                said = [describe(view, index) for index in range(len(view["choices"]))]
                if view["step"] != 0 or (
                    not args.every_kind and said[0].split(":")[0] not in COMMANDS
                ):
                    continue
                first = first_choice(model, environment, view)
                if alike(view, int(view["chosen"]), first):
                    continue
                branches.append(
                    {
                        "replay": path.name,
                        "ours": replay["ours"],
                        "theirs": replay["theirs"],
                        "outside": replay["outside"],
                        "answer": int(view["answer"]),
                        "theirs_answer": said[int(view["chosen"])],
                        "ours_answer": said[first],
                        "board": board(view, names),
                    }
                )
                for answer in ("theirs", "ours"):
                    for seed in [None, *range(args.playouts)]:
                        tasks.append((str(path), int(view["answer"]), answer, seed, view))
    print(f"{len(branches)} decisions to branch, {len(tasks)} playouts", flush=True)
    won: dict[tuple, bool] = {}
    with Pool(args.workers, initializer=_start, initargs=(str(args.checkpoint),)) as pool:
        for done, (key, result) in enumerate(pool.imap_unordered(_branch, tasks, chunksize=8), 1):
            won[key] = result
            if done % 2000 == 0:
                print(f"{done} of {len(tasks)} playouts", flush=True)
    for branch in branches:
        path = str(args.replays / branch["replay"])
        for answer in ("theirs", "ours"):
            branch[f"{answer}_first"] = won[(path, branch["answer"], answer, None)]
            branch[f"{answer}_wins"] = sum(
                won[(path, branch["answer"], answer, seed)] for seed in range(args.playouts)
            )
        gap = branch["ours_wins"] - branch["theirs_wins"]
        branch["marked"] = abs(gap) * APART >= args.playouts
    args.output.write_text(
        json.dumps({"playouts": args.playouts, "read": len(chosen), "branches": branches}, indent=1)
        + "\n"
    )
    marked = [b for b in branches if b["marked"] and b["ours_wins"] > b["theirs_wins"]]
    print(
        f"{len(branches)} decisions branched; the checkpoint's answer better by a sixth or more at "
        f"{len(marked)}, the outside AI's at {sum(b['marked'] for b in branches) - len(marked)}"
    )


if __name__ == "__main__":
    main()

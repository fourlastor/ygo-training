"""The duels of a distillation's updates played once by the networks their decisions are held
to, each decision's answer kept with the scores its network gave the decision's answers
(experiments/2026-11-17-champions-distilled.md, "Two hundred and fifty-six teachers, on-policy
and from a record"). A student taught from the record plays each duel again by its answers
and is held to the recorded scores, no network asked.

    uv run python tools/distill_record.py deals ARGUMENTS OUT --start 82800 --updates 4096
    uv run python tools/distill_record.py parts OUT --teachers TEACHERS --group 8
    OMP_NUM_THREADS=8 uv run python tools/distill_record.py record OUT --champions FOLDER \\
        --reference CHECKPOINT [--worker 0 --workers 3]
    uv run python tools/distill_record.py join OUT

deals. The games the run of the train arguments in ARGUMENTS (a JSON list) deals, as its
coordinator deals them (`orchestration.Coordinator`): the rollouts from START, the run's
first, to the last its updates' duels in flight reach (its updates, and `--ahead` more),
into OUT/deals.npz, and the arguments beside them.

parts. The games in parts that each need few networks. A seat is held to the champion of its
deck where its deck has one (`--teachers`, the run's `distill_teachers` file) and to the
reference otherwise. The decks with a champion go in groups of `--group`: a part holds the
games of a group's learners against a group's decks, or where either deck has no champion
against the reference, so that it needs two groups' champions at most, or one and the
reference (OUT/parts.json).

record. The parts not recorded yet, each played by its networks at their first choice through
the policies' pool (`pool.taught_games`, `scored`), into OUT/parts/K: its games
(`games.json`: deal, seats, end, digest, decisions), each decision's answer
(`answers.npy`), how many answers it offered (`widths.npy`) and the scores of those answers
(`scores.npy`, in the decisions' order). A part is written whole or not at all, so a
recording stopped goes on from the part it stood at; with `--workers` each process takes
its `--worker`'s share of the parts, shared so that each has about as many games. A recording binds the games to the engine, the scripts, the
card database, the pilots and the networks it was made with (OUT/about.json): played again
with others, a game ends with another digest. It goes on at another checkout only where
nothing the duels' library is built from differs (`same_duels`), and each part keeps the
checkout it was recorded at.

join. Every part recorded, put together as a student reads them (`distill_records`): OUT/joined,
each game by its deal with its digest, its decisions and where they start, and every
decision's answer, width and scores. Each game listed is there once, or nothing is written.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# A part's games played at once at most, the pool's slots then filled again.
CHUNK = 2_000


def revisions() -> dict[str, str]:
    """The checkout and its submodules where the games were recorded."""
    found = {
        "checkout": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    }
    status = subprocess.run(
        ["git", "submodule", "status", "--recursive"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for line in status.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            found[parts[1]] = parts[0].lstrip("+-U")
    return found


# What the duels' library is built from: a recording goes on at another checkout
# only where none of these differ between the two.
DUELS = ("crates", "native", "Cargo.toml", "Cargo.lock")


def same_duels(before: dict[str, str], now: dict[str, str]) -> bool:
    """Whether games recorded at ``before`` are played as at ``now`` (both
    `revisions`): the same submodules, and nothing the duels' library is built
    from changed between the two checkouts. Elsewhere a checkout changes how the
    networks are asked, which can break a near tie otherwise, not the duels."""
    if {k: v for k, v in before.items() if k != "checkout"} != {
        k: v for k, v in now.items() if k != "checkout"
    }:
        return False
    if before["checkout"] == now["checkout"]:
        return True
    differ = subprocess.run(
        ["git", "diff", "--quiet", before["checkout"], now["checkout"], "--", *DUELS],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    return differ.returncode == 0


def config_of(arguments: list[str]) -> Any:
    """The run's configuration from its train arguments, as `train` reads them."""
    from ygo_training.__main__ import DEFAULT_LEARNER, trainer_config
    from ygo_training.cli_parser import build_parser

    # Every command's handler named, none of them run: the train arguments alone are read.
    handlers: dict[str, Any] = defaultdict(lambda: lambda args: None)
    parser = build_parser(handlers=handlers, default_learner=DEFAULT_LEARNER)
    return trainer_config(parser.parse_args(["train", *arguments]))


def dealt(config: Any, start: int, blocks: int) -> list[dict[str, Any]]:
    """The games of the ``blocks`` rollouts from ``start``, each with its rollout (``block``)
    and its place there (``slot``), as the run's coordinator deals them."""
    from ygo_training.environment import pool as policy_decks
    from ygo_training.orchestration import Coordinator

    opponents = config.opponent_decks or sorted(
        name for name in policy_decks(ROOT) if name != config.learner_deck
    )
    coordinator = Coordinator(
        config=config,
        reward_model=None,
        opponents=opponents,
        pilot_games=None,
        learner_games=None,
    )
    found = []
    for block in range(start, start + blocks):
        seed = coordinator.schedule.rollout_seed(block)
        for slot, game in enumerate(coordinator._games(seed, imitation_only=False)):
            found.append({**game, "block": block, "slot": slot})
    return found


def deals(args: argparse.Namespace) -> None:
    arguments = json.loads(Path(args.arguments).read_text(encoding="utf8"))
    config = config_of(arguments)
    if not config.duels_in_flight:
        raise SystemExit("the run keeps no duels in flight: its blocks are its updates alone")
    ahead = config.duels_in_flight // config.duels - 1
    blocks = args.updates + ahead + args.ahead
    games = dealt(config, args.start, blocks)
    others = {str(game.get("other", "pilot")) for game in games}
    if others != {"self"}:
        raise SystemExit(f"every game of a distillation's run is against itself, not {others}")
    met = set(config.distill_decks or [])
    for game in games:
        if game["learner"] not in met or game["opponent"] not in met:
            raise SystemExit(f"a game of decks the run does not distil: {game}")
    decks = sorted({game["learner"] for game in games} | {game["opponent"] for game in games})
    place = {deck: index for index, deck in enumerate(decks)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "deals.npz",
        block=np.array([game["block"] for game in games], dtype=np.int64),
        slot=np.array([game["slot"] for game in games], dtype=np.int32),
        seed=np.array([game["seed"] for game in games], dtype=np.int64),
        learner=np.array([place[game["learner"]] for game in games], dtype=np.int32),
        opponent=np.array([place[game["opponent"]] for game in games], dtype=np.int32),
        learner_player=np.array([game["learner_player"] for game in games], dtype=np.int8),
        episode_index=np.array([game["episode_index"] for game in games], dtype=np.int32),
        worker=np.array([game["worker"] for game in games], dtype=np.int32),
    )
    (out / "deals.json").write_text(
        json.dumps(
            {
                "arguments": arguments,
                "start": args.start,
                "updates": args.updates,
                "blocks": blocks,
                "games": len(games),
                "decks": decks,
                "limit": config.limit,
                "keys": sorted(games[0]),
            },
            indent=1,
        )
        + "\n",
        encoding="utf8",
    )
    seeds = np.array([game["seed"] for game in games], dtype=np.int64)
    print(
        f"{len(games)} games of {blocks} rollouts from {args.start}, {len(decks)} decks, "
        f"{len(np.unique(seeds))} deals"
    )


def read_deals(out: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(out / "deals.npz") as found:
        arrays = {name: found[name] for name in found.files}
    return arrays, json.loads((out / "deals.json").read_text(encoding="utf8"))


def taught_decks(teachers: Path) -> dict[str, int]:
    """Each deck a champion teaches, and that champion's place in the run's teachers."""
    found = {}
    for index, teacher in enumerate(json.loads(teachers.read_text(encoding="utf8"))):
        for deck in teacher["decks"]:
            found[str(deck)] = index
    return found


def parts(args: argparse.Namespace) -> None:
    out = Path(args.out)
    arrays, about = read_deals(out)
    decks = about["decks"]
    taught = taught_decks(Path(args.teachers))
    champions = sorted(deck for deck in decks if deck in taught)
    group_of = {deck: index // args.group for index, deck in enumerate(champions)}
    learners = [decks[index] for index in arrays["learner"]]
    opponents = [decks[index] for index in arrays["opponent"]]
    keyed: dict[tuple[int, int], list[int]] = {}
    for index, (learner, opponent) in enumerate(zip(learners, opponents, strict=True)):
        key = (group_of.get(learner, -1), group_of.get(opponent, -1))
        keyed.setdefault(key, []).append(index)
    found = []
    for number, (key, games) in enumerate(sorted(keyed.items())):
        learner_group, opponent_group = key
        named = {deck for deck in champions if group_of[deck] in (learner_group, opponent_group)}
        found.append(
            {
                "part": number,
                "learners": learner_group,
                "opponents": opponent_group,
                "champions": sorted(named),
                "reference": min(key) < 0,
                "games": games,
            }
        )
    (out / "parts.json").write_text(
        json.dumps({"group": args.group, "teachers": str(args.teachers), "parts": found}) + "\n",
        encoding="utf8",
    )
    sizes = sorted(len(part["games"]) for part in found)
    print(
        f"{len(found)} parts of {len(champions)} champions in groups of {args.group}: "
        f"{sizes[0]} to {sizes[-1]} games, {sum(sizes)} in all"
    )


def shares(parts: list[dict[str, Any]], workers: int) -> list[list[dict[str, Any]]]:
    """The parts each of ``workers`` processes records: the largest first, each to the
    one with the fewest games so far, so that they end near one another."""
    held: list[list[dict[str, Any]]] = [[] for _ in range(workers)]
    loads = [0] * workers
    for part in sorted(parts, key=lambda part: (-len(part["games"]), part["part"])):
        least = min(range(workers), key=lambda worker: (loads[worker], worker))
        held[least].append(part)
        loads[least] += len(part["games"])
    return held


def record(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.card_rows import database_rows
    from ygo_training.checkpoints import load_inference_model, value_fingerprint
    from ygo_training.pool import DuelPool, taught_games

    out = Path(args.out)
    arrays, about = read_deals(out)
    decks = about["decks"]
    planned = json.loads((out / "parts.json").read_text(encoding="utf8"))
    taught = taught_decks(Path(planned["teachers"]))
    champion_of = {deck: Path(args.champions) / args.layout.format(deck=deck) for deck in taught}
    known = out / "about.json"
    made = {
        "reference": str(Path(args.reference).resolve()),
        "champions": str(Path(args.champions).resolve()),
        "layout": args.layout,
        "revisions": revisions(),
    }
    if known.is_file():
        before = json.loads(known.read_text(encoding="utf8"))
        if before["reference"] != made["reference"]:
            raise SystemExit(f"{out} was recorded with another reference: {before['reference']}")
        if not same_duels(before["revisions"], made["revisions"]):
            raise SystemExit(f"{out} was recorded with other duels: {before['revisions']}")
    else:
        known.write_text(json.dumps(made, indent=1) + "\n", encoding="utf8")
    loaded: dict[Path, Any] = {}
    fingerprints: dict[str, str] = {}
    # The networks kept to the rows of their card identity that duels read, as a
    # run keeps them (`card_rows`): the same answers for under a quarter of the card.
    rows = None if args.whole_card_tables else database_rows(ROOT)

    def network(path: Path) -> Any:
        if path not in loaded:
            model, _ = load_inference_model(path, device=args.device)
            model.requires_grad_(False)
            model.eval()
            fingerprints[str(path)] = value_fingerprint(model.state_dict())
            if rows is not None:
                model.card_identity.keep(rows)
            loaded[path] = model
        return loaded[path]

    mine = shares(planned["parts"], args.workers)[args.worker]
    started = time.perf_counter()
    played = 0
    with DuelPool(ROOT, threads=args.pool_threads, slots=args.pool_slots) as duels:
        for part in mine:
            folder = out / "parts" / f"{part['part']:05d}"
            if (folder / "games.json").is_file():
                continue
            needed = {Path(args.reference)} | {champion_of[deck] for deck in part["champions"]}
            for path in list(loaded):
                if path not in needed:
                    del loaded[path]
            teachers = {
                deck: network(champion_of[deck])
                if deck in taught
                else network(Path(args.reference))
                for index in part["games"]
                for deck in (decks[arrays["learner"][index]], decks[arrays["opponent"][index]])
            }
            begun = time.perf_counter()
            games, answers, widths, scores = [], [], [], []
            for at in range(0, len(part["games"]), CHUNK):
                chunk = part["games"][at : at + CHUNK]
                listed = [
                    {
                        "episode_index": int(arrays["episode_index"][index]),
                        "worker": int(arrays["worker"][index]),
                        "seed": int(arrays["seed"][index]),
                        "learner": decks[arrays["learner"][index]],
                        "opponent": decks[arrays["opponent"][index]],
                        "learner_player": int(arrays["learner_player"][index]),
                        "other": "self",
                    }
                    for index in chunk
                ]
                duels.forget()
                trajectories, _ = taught_games(
                    duels,
                    teachers,
                    args.device,
                    learner=listed[0]["learner"],
                    games=listed,
                    limit=int(about["limit"]),
                    grouped=False,
                    scored=True,
                )
                for index, game, trajectory in zip(chunk, listed, trajectories, strict=True):
                    steps = trajectory["steps"]
                    games.append(
                        {
                            **game,
                            "index": int(index),
                            "block": int(arrays["block"][index]),
                            "slot": int(arrays["slot"][index]),
                            "winner": trajectory["winner"],
                            "turns": int(trajectory["turns"]),
                            "terminal": bool(trajectory["terminal"]),
                            "digest": str(trajectory["digest"]),
                            "decisions": len(steps),
                        }
                    )
                    answers.extend(int(step["chosen"]) for step in steps)
                    widths.extend(len(step["scores"]) for step in steps)
                    scores.extend(step["scores"] for step in steps)
            part_folder = folder.with_name(f"{folder.name}.part")
            part_folder.mkdir(parents=True, exist_ok=True)
            np.save(part_folder / "answers.npy", np.asarray(answers, dtype=np.int16))
            np.save(part_folder / "widths.npy", np.asarray(widths, dtype=np.int16))
            np.save(
                part_folder / "scores.npy",
                np.concatenate(scores).astype(np.float32) if scores else np.zeros(0, np.float32),
            )
            (part_folder / "games.json").write_text(
                json.dumps(
                    {
                        "part": part["part"],
                        "checkout": made["revisions"]["checkout"],
                        "networks": {
                            deck: fingerprints[
                                str(champion_of[deck] if deck in taught else Path(args.reference))
                            ]
                            for deck in sorted(teachers)
                        },
                        "games": games,
                    }
                )
                + "\n",
                encoding="utf8",
            )
            os.replace(part_folder, folder)
            played += len(part["games"])
            seconds = time.perf_counter() - begun
            print(
                f"{time.strftime('%H:%M')} part {part['part']} ({len(part['games'])} games, "
                f"{len({*teachers.values()})} networks): {len(part['games']) / seconds:.1f} "
                f"games a second, {len(answers) / max(1, len(games)):.0f} decisions a game",
                flush=True,
            )
    hours = (time.perf_counter() - started) / 3600
    print(f"worker {args.worker}: {played} games in {hours:.2f} h", flush=True)
    del torch


def join(args: argparse.Namespace) -> None:
    from ygo_training.distill_records import JOINED

    out = Path(args.out)
    arrays, _ = read_deals(out)
    planned = json.loads((out / "parts.json").read_text(encoding="utf8"))["parts"]
    folders = [out / "parts" / f"{part['part']:05d}" for part in planned]
    missing = [folder for folder in folders if not (folder / "games.json").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} parts are not recorded yet, the first {missing[0]}")
    seeds, digests, decisions, step_start, score_start = [], [], [], [], []
    steps = scored = 0
    sizes = []
    for folder in folders:
        games = json.loads((folder / "games.json").read_text(encoding="utf8"))["games"]
        widths = np.load(folder / "widths.npy")
        if sum(game["decisions"] for game in games) != len(widths):
            raise SystemExit(f"{folder}: its games' decisions are not its widths'")
        # Where each decision's scores start among the part's.
        starts = np.zeros(len(widths) + 1, dtype=np.int64)
        np.cumsum(widths, out=starts[1:])
        at = 0
        for game in games:
            seeds.append(int(game["seed"]))
            digests.append(int(game["digest"], 16))
            decisions.append(int(game["decisions"]))
            step_start.append(steps + at)
            score_start.append(scored + int(starts[at]))
            at += int(game["decisions"])
        sizes.append((len(widths), int(starts[-1])))
        steps += len(widths)
        scored += int(starts[-1])
    listed = np.sort(arrays["seed"])
    found = np.asarray(seeds, dtype=np.int64)
    order = np.argsort(found, kind="stable")
    if not np.array_equal(found[order], listed):
        raise SystemExit("the parts do not hold every game listed, each once")
    part_folder = out / f"{JOINED}.part"
    part_folder.mkdir(parents=True, exist_ok=True)
    answers = np.lib.format.open_memmap(part_folder / "answers.npy", "w+", np.int16, (steps,))
    widths = np.lib.format.open_memmap(part_folder / "widths.npy", "w+", np.int16, (steps,))
    scores = np.lib.format.open_memmap(part_folder / "scores.npy", "w+", np.float32, (scored,))
    steps = scored = 0
    for folder, (count, width) in zip(folders, sizes, strict=True):
        answers[steps : steps + count] = np.load(folder / "answers.npy")
        widths[steps : steps + count] = np.load(folder / "widths.npy")
        scores[scored : scored + width] = np.load(folder / "scores.npy")
        steps += count
        scored += width
    for written in (answers, widths, scores):
        written.flush()
    del answers, widths, scores
    np.savez(
        part_folder / "games.npz",
        seed=found[order],
        digest=np.asarray(digests, dtype=np.uint64)[order],
        decisions=np.asarray(decisions, dtype=np.int32)[order],
        step_start=np.asarray(step_start, dtype=np.int64)[order],
        score_start=np.asarray(score_start, dtype=np.int64)[order],
    )
    os.replace(part_folder, out / JOINED)
    print(f"{len(found)} games, {steps} decisions, {scored} scores joined in {out / JOINED}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("deals")
    listing.add_argument("arguments", help="the run's train arguments, a JSON list")
    listing.add_argument("out")
    listing.add_argument("--start", type=int, required=True, help="the run's first rollout")
    listing.add_argument("--updates", type=int, required=True)
    listing.add_argument(
        "--ahead", type=int, default=1, help="rollouts more than the duels in flight reach"
    )
    listing.set_defaults(func=deals)
    parting = commands.add_parser("parts")
    parting.add_argument("out")
    parting.add_argument("--teachers", required=True, help="the run's distill_teachers file")
    parting.add_argument("--group", type=int, default=8)
    parting.set_defaults(func=parts)
    recording = commands.add_parser("record")
    recording.add_argument("out")
    recording.add_argument("--champions", required=True, help="the folder of the champions")
    recording.add_argument(
        "--layout",
        default="runs/cluster-champions/{deck}-clusters-mean/960.pt",
        help="a champion's path in the folder",
    )
    recording.add_argument("--reference", required=True, help="the network of every other deck")
    recording.add_argument("--device", default="cuda")
    recording.add_argument("--worker", type=int, default=0)
    recording.add_argument("--workers", type=int, default=1)
    recording.add_argument("--pool-threads", type=int, default=8)
    recording.add_argument("--pool-slots", type=int, default=84)
    recording.add_argument(
        "--whole-card-tables",
        action="store_true",
        help="keep the networks' card identity tables whole, as `train --whole-card-tables`",
    )
    recording.set_defaults(func=record)
    joining = commands.add_parser("join")
    joining.add_argument("out")
    joining.set_defaults(func=join)
    args = parser.parse_args()
    if args.command == "record":
        import torch

        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    args.func(args)


if __name__ == "__main__":
    main()

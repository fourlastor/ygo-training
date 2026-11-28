"""Duels against a duel AI of another project, seated outside the episode.

    uv run python tools/outside_duels.py play OUT.json --bridge BRIDGE.mjs \\
        [--checkpoint CHECKPOINT | --pilot] --decks A.ydk B.ydk ... [--pool-decks NAME ...] \\
        [--games 2] [--seed 2012] [--cards CARDS.json] [--node node]
    uv run python tools/outside_duels.py report OUT.json

`play`: every pairing of the decks named, each deck against each and itself, `--games`
deals a pairing (half with each side first), our side played by `--checkpoint` at its first
choice (its deck's pilot, or the generic one for a list no pilot was written for, placing its
cards) or by the pilots themselves (`--pilot`), the other side by the outside AI. The outside
AI is a program speaking the JSON lines of Rogue Duelist's EDOPro bridge
(`tools/edopro_ai_bridge.mjs` of github.com/Thronior/ygo-rogue-duelist): `start` with its seat,
deck, life points and seed, then `decide` with the messages and board an outside seat is handed
(`Control::Outside` of `crates/ygo-env`: what an EDOPro client is sent, redacted for its seat),
answered with the engine's raw bytes. With `--records`, each game's replay goes to a file
of its own there: the game's result and the engine's record of it (`Recorded`). `.ydk` lists are played as lists (`Setup.lists`); a deck
of the pool (`--pool-decks`) as itself. Each game's deck pair, seats, seed, winner, turns and
answers go to OUT.json, a game the outside AI could not finish (an error, an answer the engine
refused) apart from the results.

`report`: our side's share of the games won, by pairing and in all, draws as half, the games
that failed told apart.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# A deck of the pool in whose place a list is played: a seat needs a deck's name, its cards
# are the list's.
PLACEHOLDER = "blackwing"
LIMIT = 4096


def ydk(path: Path) -> dict[str, list[int]]:
    """A `.ydk` list: its Main and Extra Deck codes, the Side Deck left out."""
    found: dict[str, list[int]] = {"main": [], "extra": []}
    part = None
    for line in path.read_text(encoding="utf8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("#main"):
            part = "main"
        elif line.startswith("#extra"):
            part = "extra"
        elif line.startswith("!side"):
            part = None
        elif part and line.split()[:1] and line.split()[0].isdigit():
            found[part].append(int(line.split()[0]))
    return found


def unhex(written: str) -> list[int]:
    return list(bytes.fromhex(written))


class Bridge:
    """The outside AI, one JSON object a line on its standard input and output."""

    def __init__(self, node: str, bridge: Path, cards: Path | None):
        command = [node, str(bridge)] + (["--cards", str(cards)] if cards else [])
        # Started from this repository, not from the downloaded one's folder.
        self.process = subprocess.Popen(
            command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def ask(self, request: dict[str, Any]) -> dict[str, Any]:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("the outside AI ended")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"the outside AI: {reply['error']}")
        return reply

    def close(self) -> None:
        if self.process.stdin:
            self.process.stdin.close()
        self.process.wait(timeout=30)


def decks_of(args: argparse.Namespace, environment) -> list[dict[str, Any]]:
    """Each deck named: its name, the pool's deck or list it is, and its cards."""
    found = []
    for path in args.decks:
        cards = ydk(path)
        found.append({"name": path.stem, "id": PLACEHOLDER, "list": str(path.resolve()), **cards})
    for name in args.pool_decks:
        deck = environment.decks[name]
        found.append(
            {"name": name, "id": name, "list": None, "main": deck["main"], "extra": deck["extra"]}
        )
    return found


def played(
    environment,
    model,
    bridge: Bridge,
    ours: dict,
    theirs: dict,
    outside: int,
    seed: int,
    pilot: bool,
    device: str,
    keep: bool = False,
) -> dict[str, Any]:
    """One duel, the outside AI in seat `outside` (seat 0 goes first)."""
    from ygo_training.environment import DuelError
    from ygo_training.inference import scored

    decks = [theirs, ours] if outside == 0 else [ours, theirs]
    # Our side: a deck's own pilot, or the generic one for a list.
    own = {
        "control": "pilot" if pilot else "caller",
        "alone": False,
        "observe": False,
        "handover": False,
    }
    if ours["list"] is not None:
        own["policy"] = "generic"
    seats: list[dict[str, Any]] = [{}, {}]
    seats[outside] = {"control": "outside", "alone": True, "observe": False, "handover": False}
    seats[1 - outside] = own
    setup = {
        "seed": seed,
        "decks": [deck["id"] for deck in decks],
        "lists": [deck["list"] for deck in decks],
        "seats": seats,
        "limit": LIMIT,
        "life_points": None,
        "record": None,
        "keep_record": keep,
        "options": {"delegate_placement": True, "skip_single": True, "history": 32},
        "whole": False,
        "whole_deck": 0,
        "follow": False,
    }
    game = {"ours": ours["name"], "theirs": theirs["name"], "outside": outside, "seed": seed}
    bridge.ask(
        {
            "start": {
                "seat": outside,
                "deck": {"main": theirs["main"], "extra": theirs["extra"]},
                "lp": [8000, 8000],
                "seed": seed,
            }
        }
    )
    asked = 0
    with environment.start(setup) as episode:
        while True:
            try:
                event = episode.advance()
            except DuelError as error:  # the engine refused an answer
                game["failed"] = f"the duel: {error}"
                return game
            request = event.get("outside")
            if request is not None:
                asked += 1
                messages = [unhex(message) for message in request["messages"]]
                zones = {key: unhex(zone) for key, zone in request["zones"].items()}
                try:
                    reply = bridge.ask({"decide": {"messages": messages, "zones": zones}})
                except RuntimeError as error:
                    game["failed"] = str(error)
                    return game
                episode.answer(bytes(reply["response"]))
            decision = event.get("decision")
            if decision is not None:
                count = len(decision["choices"])
                episode.choose(
                    int(scored(model, environment, [decision], device)[0][0, :count].argmax())
                )
            over = event.get("over")
            if over is not None:
                game.update(
                    winner=over["winner"],
                    turns=over["turns"],
                    answers=over["decisions"],
                    asked=asked,
                    record=over.get("record"),
                    limit=over["limit"],
                    failure=over.get("failure"),
                )
                return game


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import Environment

    torch.set_num_threads(args.threads)
    model = None
    if not args.pilot:
        model, _ = load_inference_model(args.checkpoint, device=args.device)
    games: list[dict[str, Any]] = []
    if args.output.is_file():
        games = json.loads(args.output.read_text(encoding="utf8"))["games"]
    done = {(g["ours"], g["theirs"], g["outside"], g["seed"]) for g in games}
    with Environment(ROOT) as environment:
        decks = decks_of(args, environment)
        bridge = Bridge(args.node, args.bridge, args.cards)
        try:
            for ours, theirs in itertools.product(decks, repeat=2):
                for game in range(args.games):
                    seed = args.seed + game
                    outside = game % 2
                    if (ours["name"], theirs["name"], outside, seed) in done:
                        continue
                    found = played(
                        environment,
                        model,
                        bridge,
                        ours,
                        theirs,
                        outside,
                        seed,
                        args.pilot,
                        args.device,
                        keep=args.records is not None,
                    )
                    record = found.pop("record", None)
                    if args.records is not None and record is not None:
                        # A replay a game: both decks as the engine was given them, the
                        # engine's seed and every answer with who gave it (`Recorded`).
                        args.records.mkdir(parents=True, exist_ok=True)
                        name = f"{ours['name']}~{theirs['name']}~{outside}~{seed}.json"
                        (args.records / name).write_text(
                            json.dumps({**found, "record": record}) + "\n"
                        )
                    games.append(found)
                    args.output.write_text(
                        json.dumps(
                            {
                                "ours": "pilots" if args.pilot else str(args.checkpoint),
                                "games": games,
                            },
                            indent=1,
                        )
                        + "\n"
                    )
                    print(json.dumps(found), flush=True)
        finally:
            bridge.close()


def shares(results: list[float]) -> str:
    share = sum(results) / len(results)
    error = (share * (1 - share) / len(results)) ** 0.5
    return f"{share:.1%} ± {error:.1%} of {len(results)}"


def report(args: argparse.Namespace) -> None:
    found = json.loads(args.output.read_text(encoding="utf8"))
    every: list[float] = []
    by: dict[str, dict[str, list[float]]] = {"our deck": {}, "their deck": {}, "our seat": {}}
    failed = []
    for game in found["games"]:
        if "failed" in game or game.get("failure"):
            failed.append(game)
            continue
        ours = 1 - game["outside"]
        won = 0.5 if game["winner"] is None else float(game["winner"] == ours)
        every.append(won)
        by["our deck"].setdefault(game["ours"], []).append(won)
        by["their deck"].setdefault(game["theirs"], []).append(won)
        by["our seat"].setdefault("first" if ours == 0 else "second", []).append(won)
    print(f"Our side: {found['ours']}; games won by our side, draws as half")
    if every:
        print(f"In all: {shares(every)}")
    for kind, groups in by.items():
        print(f"By {kind}:")
        for name, results in sorted(groups.items(), key=lambda item: -sum(item[1]) / len(item[1])):
            print(f"  {name}: {shares(results)}")
    print(f"Games that failed: {len(failed)}")
    for game in failed[:10]:
        print(
            f"  {game['ours']} vs {game['theirs']} seed {game['seed']}: {game.get('failed') or game.get('failure')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    playing = commands.add_parser("play")
    playing.add_argument("output", type=Path)
    playing.add_argument("--bridge", type=Path, required=True)
    playing.add_argument("--cards", type=Path)
    playing.add_argument("--node", default="node")
    side = playing.add_mutually_exclusive_group(required=True)
    side.add_argument("--checkpoint", type=Path)
    side.add_argument("--pilot", action="store_true")
    playing.add_argument("--decks", type=Path, nargs="*", default=[])
    playing.add_argument("--pool-decks", nargs="*", default=[])
    playing.add_argument("--games", type=int, default=2)
    playing.add_argument("--seed", type=int, default=2012)
    playing.add_argument("--device", default="cpu")
    playing.add_argument("--threads", type=int, default=4)
    playing.add_argument(
        "--records", type=Path, help="a folder for each game's replay, with the record"
    )
    reading = commands.add_parser("report")
    reading.add_argument("output", type=Path)
    args = parser.parse_args()
    {"play": play, "report": report}[args.command](args)


if __name__ == "__main__":
    main()

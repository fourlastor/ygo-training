"""Duels against a duel AI of another project, seated outside the episode.

    uv run python tools/outside_duels.py play OUT.json --bridge BRIDGE.mjs \\
        [--checkpoint CHECKPOINT | --pilot | --itself] --decks A.ydk B.ydk ... \\
        [--pool-decks NAME ...] \\
        [--their-decks C.ydk ...] [--games 2] [--seed 2012] [--cards CARDS.json] [--node node] \\
        [--against outside|pilot] [--records DIR] [--trace FILE]
    uv run python tools/outside_duels.py report OUT.json
    uv run python tools/outside_duels.py yardstick NETWORK-VS-AI.json PILOT-VS-AI.json \\
        NETWORK-VS-PILOT.json [--resamples 2000]

`play`: every pairing of the decks named, each deck against each and itself, or with
`--their-decks` each of ours against each of those, the other side's alone; `--games`
deals a pairing (half with each side first), our side played by `--checkpoint` at its first
choice (its deck's pilot, or the generic one for a list no pilot was written for, placing its
cards) or by the pilots themselves (`--pilot`), the other side by the outside AI. The outside
AI is a program speaking the JSON lines of Rogue Duelist's EDOPro bridge
(`tools/edopro_ai_bridge.mjs` of github.com/Thronior/ygo-rogue-duelist): `start` with its seat,
deck, life points and seed, then `decide` with the messages and board an outside seat is handed
(`Control::Outside` of `crates/ygo-env`: what an EDOPro client is sent, redacted for its seat),
answered with the engine's raw bytes. With `--records`, each game's replay goes to a file
of its own there: the game's result and the engine's record of it (`Recorded`). `.ydk` lists are played as lists (`Setup.lists`); a deck
of the pool (`--pool-decks`) as itself. Each game's deck pair, seats, seed, winner, turns,
answers and the engine's reason for the win (1 Life Points, 2 deck-out, 16 and up a card's own,
as Exodia's) go to OUT.json, a game the outside AI could not finish (an error, an answer the
engine refused) apart from the results. With `--trace FILE`, each game's decisions of the network
are added to FILE, a line a game: at each, what was asked, every answer with its card, the
network's probability of each and the answer it gave (`traced`).

With `--against pilot` the other side is played by the pilots in place of the outside AI (the
generic one for a list), no outside AI is started, and `--bridge` is not needed: a third
player against whom both our side and the outside AI are measured. `outside` in OUT.json is
then the pilots' seat.

With `--itself` our side is played by the outside AI as well, a second instance of it in our
seat, with our lists: the outside AI against itself on the same deals, the share each of our
decks wins in its hands, which a network's share with the same deck is set beside.

`report`: our side's share of the games won, by pairing and in all, draws as half, the games
that failed told apart.

`yardstick`: what our network should win against the outside AI if its strength carried to it
as it shows against the pilots (experiments/2026-12-01-outside-ai-yardstick.md). With each
player's strength and each deck's, and the logistic model of a game's result, the network's
logit against the AI is its logit against the pilots plus the pilots' logit against the AI,
every ordered pairing of the decks played in all three, so that the decks' strengths cancel.
The gap is the network's logit against the AI less that prediction, and its standard error is
of decks drawn again (`--resamples` times; a pairing weighed by how often both of its decks
are drawn). The cards our network never played hurt it alike against the pilots and the AI,
so they do not enter the gap.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import subprocess
import sys
from collections import Counter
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


def listed_deck(path: Path) -> dict[str, Any]:
    """A `.ydk` list as a deck: its name, played in a deck of the pool's place, its cards."""
    return {"name": path.stem, "id": PLACEHOLDER, "list": str(path.resolve()), **ydk(path)}


def decks_of(args: argparse.Namespace, environment) -> list[dict[str, Any]]:
    """Each deck named: its name, the pool's deck or list it is, and its cards."""
    found = [listed_deck(path) for path in args.decks]
    for name in args.pool_decks:
        deck = environment.decks[name]
        found.append(
            {"name": name, "id": name, "list": None, "main": deck["main"], "extra": deck["extra"]}
        )
    return found


AGAINST = ("outside", "pilot")


def pairings(ours: list[dict], theirs: list[dict]) -> list[tuple[dict, dict]]:
    """Each of our side's decks against each of the other side's, or, where the other side
    has none of its own, against each of ours and itself."""
    return list(itertools.product(ours, theirs or ours))


OUTSIDE_SEAT = {"control": "outside", "alone": True, "observe": False, "handover": False}


def seats_of(
    ours: dict,
    theirs: dict,
    outside: int,
    pilot: bool,
    against: str = "outside",
    itself: bool = False,
    network: Any = None,
) -> list[dict[str, Any]]:
    """The two seats of a duel: our side, played by the `network` (`caller`), shown what it was
    trained on, the pilots or, `itself`, the outside AI, and the other side in seat `outside`,
    played by the outside AI or, `against` the pilots, by them. A list is played by the generic
    pilot."""
    from ygo_training.pool import SHOWN, view_of

    if against not in AGAINST:
        raise ValueError(f"the other side is one of {AGAINST}, not {against!r}")
    if itself and against != "outside":
        raise ValueError("the outside AI plays itself only against the outside AI")
    own: dict[str, Any] = (
        dict(OUTSIDE_SEAT)
        if itself
        else {
            "control": "pilot" if pilot else "caller",
            "alone": False,
            "observe": False,
            "handover": False,
            **({} if pilot else SHOWN[view_of(network)]),
        }
    )
    if ours["list"] is not None and not itself:
        own["policy"] = "generic"
    if against == "outside":
        other = dict(OUTSIDE_SEAT)
    else:
        other = {"control": "pilot", "alone": False, "observe": False, "handover": False}
        if theirs["list"] is not None:
            other["policy"] = "generic"
    seats: list[dict[str, Any]] = [{}, {}]
    seats[outside] = other
    seats[1 - outside] = own
    return seats


def traced(decision: dict[str, Any], scores: Any, choice: int) -> list[Any]:
    """One of our network's decisions as `--trace` keeps it: the turn and phase, the question's
    kind and hint, the code of the chain's last link (the card whose effect asks, while one
    resolves), each answer's kind, card code and location (a card the seat cannot see has the
    code 0), the network's probability of each answer and the one it gave."""
    import torch

    question = decision["question"]
    chain = decision.get("chain") or []
    answers = [
        [answer["kind"], (answer["card"] or {}).get("code"), (answer["card"] or {}).get("location")]
        for answer in decision["choices"]
    ]
    probabilities = torch.softmax(scores.double(), -1).tolist()
    return [
        decision["turn"],
        decision["phase"],
        question["kind"],
        question.get("hint"),
        chain[-1]["code"] if chain else None,
        answers,
        [round(probability, 4) for probability in probabilities],
        choice,
    ]


def played(
    environment,
    model,
    bridge: Bridge | None,
    ours: dict,
    theirs: dict,
    outside: int,
    seed: int,
    pilot: bool,
    device: str,
    keep: bool = False,
    against: str = "outside",
    ours_bridge: Bridge | None = None,
    trace: list[Any] | None = None,
) -> dict[str, Any]:
    """One duel, the other side in seat `outside` (seat 0 goes first): the outside AI, or
    `against` the pilots, the pilots. With `ours_bridge`, our side is the outside AI as well,
    that second instance of it."""
    from ygo_training.environment import DuelError
    from ygo_training.inference import scored

    itself = ours_bridge is not None
    decks = [theirs, ours] if outside == 0 else [ours, theirs]
    seats = seats_of(ours, theirs, outside, pilot, against, itself=itself, network=model)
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
    if against == "outside":
        assert bridge is not None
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
    if ours_bridge is not None:
        ours_bridge.ask(
            {
                "start": {
                    "seat": 1 - outside,
                    "deck": {"main": ours["main"], "extra": ours["extra"]},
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
                # Each seat's prompts to its own instance.
                speaker = ours_bridge if itself and request["player"] != outside else bridge
                assert speaker is not None
                asked += 1
                messages = [unhex(message) for message in request["messages"]]
                zones = {key: unhex(zone) for key, zone in request["zones"].items()}
                try:
                    reply = speaker.ask({"decide": {"messages": messages, "zones": zones}})
                except RuntimeError as error:
                    game["failed"] = str(error)
                    return game
                episode.answer(bytes(reply["response"]))
            decision = event.get("decision")
            if decision is not None:
                count = len(decision["choices"])
                scores = scored(model, environment, [decision], device)[0][0, :count]
                choice = int(scores.argmax())
                if trace is not None:
                    trace.append(traced(decision, scores, choice))
                episode.choose(choice)
            over = event.get("over")
            if over is not None:
                game.update(
                    winner=over["winner"],
                    reason=over.get("reason"),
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
    if args.itself and args.against != "outside":
        raise SystemExit("--itself plays the outside AI against itself: --against outside")
    if args.trace is not None and args.checkpoint is None:
        raise SystemExit("--trace keeps a network's decisions: --checkpoint names it")
    model = None
    if args.checkpoint is not None:
        model, _ = load_inference_model(args.checkpoint, device=args.device)
    games: list[dict[str, Any]] = []
    if args.output.is_file():
        games = json.loads(args.output.read_text(encoding="utf8"))["games"]
    done = {(g["ours"], g["theirs"], g["outside"], g["seed"]) for g in games}
    with Environment(ROOT) as environment:
        decks = decks_of(args, environment)
        others = [listed_deck(path) for path in args.their_decks]
        if args.itself and any(not deck["main"] for deck in decks):
            raise SystemExit("--itself: the outside AI plays lists, named by --decks")
        bridge = ours_bridge = None
        if args.against == "outside":
            if args.bridge is None:
                raise SystemExit("--bridge names the outside AI's bridge")
            bridge = Bridge(args.node, args.bridge, args.cards)
            if args.itself:
                ours_bridge = Bridge(args.node, args.bridge, args.cards)
        try:
            for ours, theirs in pairings(decks, others):
                for game in range(args.games):
                    seed = args.seed + game
                    outside = game % 2
                    if (ours["name"], theirs["name"], outside, seed) in done:
                        continue
                    trace: list[Any] | None = [] if args.trace is not None else None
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
                        against=args.against,
                        ours_bridge=ours_bridge,
                        trace=trace,
                    )
                    if trace is not None:
                        key = {name: found[name] for name in ("ours", "theirs", "outside", "seed")}
                        with args.trace.open("a") as traces:
                            traces.write(json.dumps({**key, "decisions": trace}) + "\n")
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
                                "ours": "pilots"
                                if args.pilot
                                else "outside"
                                if args.itself
                                else str(args.checkpoint),
                                "against": args.against,
                                "games": games,
                            },
                            indent=1,
                        )
                        + "\n"
                    )
                    print(json.dumps(found), flush=True)
        finally:
            for opened in (bridge, ours_bridge):
                if opened is not None:
                    opened.close()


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
    print(
        f"Our side: {found['ours']}, against {found.get('against', 'outside')}; "
        "games won by our side, draws as half"
    )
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


# The three matches of the yardstick, by the players of our side and the other.
MATCHES = (("network", "ai"), ("pilot", "ai"), ("network", "pilot"))
# The gap is told apart from none at two standard errors.
ERRORS = 2.0


def results_of(path: Path, ours: str, theirs: str) -> list[dict[str, Any]]:
    """A match's games, each its players, decks, whether our side went first and what it won
    (draws as half); the games that failed left out."""
    found = []
    for game in json.loads(path.read_text(encoding="utf8"))["games"]:
        if "failed" in game or game.get("failure"):
            continue
        seat = 1 - game["outside"]
        won = 0.5 if game["winner"] is None else float(game["winner"] == seat)
        found.append(
            {
                "players": (ours, theirs),
                "decks": (game["ours"], game["theirs"]),
                "first": seat == 0,
                "won": won,
            }
        )
    return found


def fitted(
    games: list[dict[str, Any]], decks: list[str], weights: list[float] | None = None
) -> tuple[Any, Any]:
    """The logistic model of a game's result, fitted by iterated least squares: our side's
    player less the other's (the pilots fixed at 0), our deck less the other's (the first
    deck fixed at 0), the first seat's edge, and the gap where the network meets the AI.
    Its estimates and their covariance."""
    import numpy as np

    players = ["network", "ai"]
    columns = len(players) + (len(decks) - 1) + 2
    rows = np.zeros((len(games), columns))
    place = {deck: index for index, deck in enumerate(decks[1:])}
    for row, game in enumerate(games):
        for player, sign in zip(game["players"], (1.0, -1.0)):
            if player in players:
                rows[row, players.index(player)] += sign
        for deck, sign in zip(game["decks"], (1.0, -1.0)):
            if deck in place:
                rows[row, len(players) + place[deck]] += sign
        rows[row, -2] = 1.0 if game["first"] else -1.0
        rows[row, -1] = 1.0 if set(game["players"]) == {"network", "ai"} else 0.0
    won = np.array([game["won"] for game in games])
    weight = np.ones(len(games)) if weights is None else np.asarray(weights, dtype=float)
    beta = np.zeros(columns)
    for _ in range(50):
        chance = 1.0 / (1.0 + np.exp(-(rows @ beta)))
        spread = weight * chance * (1.0 - chance)
        information = rows.T @ (spread[:, None] * rows) + 1e-9 * np.eye(columns)
        step = np.linalg.solve(information, rows.T @ (weight * (won - chance)))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    chance = 1.0 / (1.0 + np.exp(-(rows @ beta)))
    spread = weight * chance * (1.0 - chance)
    information = rows.T @ (spread[:, None] * rows) + 1e-9 * np.eye(columns)
    return beta, np.linalg.inv(information)


def yardstick_reading(gap: float, error: float) -> str:
    if gap + ERRORS * error < 0:
        return "less than its strength"
    if gap - ERRORS * error > 0:
        return "more than its strength"
    return "as its strength (not told apart)"


def yardstick(paths: list[Path], resamples: int = 2000, seed: int = 2012) -> dict[str, Any]:
    """What the network wins against the AI beside what its strength against the pilots and
    the pilots' against the AI foretell: the gap in the logistic model, with its error of
    decks drawn again."""
    if len(paths) != len(MATCHES):
        raise SystemExit("the yardstick reads three matches: network-AI, pilots-AI, network-pilots")
    games = [
        game
        for path, (ours, theirs) in zip(paths, MATCHES)
        for game in results_of(path, ours, theirs)
    ]
    decks = sorted({deck for game in games for deck in game["decks"]})
    beta, covariance = fitted(games, decks)
    gap = float(beta[-1])
    drawing = random.Random(seed)
    gaps = []
    for _ in range(resamples):
        drawn = Counter(drawing.choice(decks) for _ in decks)
        weights = [drawn[game["decks"][0]] * drawn[game["decks"][1]] for game in games]
        gaps.append(float(fitted(games, decks, weights)[0][-1]))
    mean = sum(gaps) / len(gaps)
    error = math.sqrt(sum((value - mean) ** 2 for value in gaps) / max(len(gaps) - 1, 1))
    shares = {}
    for ours, theirs in MATCHES:
        won = [game["won"] for game in games if game["players"] == (ours, theirs)]
        shares[f"{ours}-{theirs}"] = (sum(won) / len(won), len(won))
    # The network's share against the AI, and what the model without the gap foretells of
    # the same games.
    against = [game for game in games if game["players"] == ("network", "ai")]
    foretold = []
    for game in against:
        x = float(beta[0]) - float(beta[1])
        for deck, sign in zip(game["decks"], (1.0, -1.0)):
            if deck in decks[1:]:
                x += sign * float(beta[2 + decks[1:].index(deck)])
        x += float(beta[-2]) * (1.0 if game["first"] else -1.0)
        foretold.append(1.0 / (1.0 + math.exp(-x)))
    return {
        "shares": shares,
        "strengths": {"network": float(beta[0]), "ai": float(beta[1]), "pilots": 0.0},
        "first": float(beta[-2]),
        "gap": gap,
        "gap_model_error": float(math.sqrt(covariance[-1, -1])),
        "gap_error": error,
        "observed": shares["network-ai"][0],
        "foretold": sum(foretold) / len(foretold),
        "elo": gap * 400.0 / math.log(10.0),
        "reading": yardstick_reading(gap, error),
        "decks": len(decks),
    }


def yardstick_shown(result: dict[str, Any]) -> str:
    shares = result["shares"]
    lines = [
        "Matches, our side's share of the games (draws as half):",
        *(f"  {name}: {share:.1%} of {count}" for name, (share, count) in shares.items()),
        (
            f"The network against the AI: {result['observed']:.1%} won where its strength "
            f"against the pilots foretells {result['foretold']:.1%}."
        ),
        (
            f"The gap: {result['gap']:+.3f} ± {result['gap_error']:.3f} in the logit "
            f"({result['elo']:+.0f} Elo; the model's own error ± {result['gap_model_error']:.3f}), "
            f"{result['decks']} decks drawn again: **{result['reading']}**."
        ),
    ]
    return "\n".join(lines)


def measured(args: argparse.Namespace) -> None:
    result = yardstick(args.matches, args.resamples)
    print(yardstick_shown(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    playing = commands.add_parser("play")
    playing.add_argument("output", type=Path)
    playing.add_argument("--bridge", type=Path)
    playing.add_argument("--against", choices=AGAINST, default="outside")
    playing.add_argument("--cards", type=Path)
    playing.add_argument("--node", default="node")
    side = playing.add_mutually_exclusive_group(required=True)
    side.add_argument("--checkpoint", type=Path)
    side.add_argument("--pilot", action="store_true")
    side.add_argument(
        "--itself", action="store_true", help="our side played by the outside AI as well"
    )
    playing.add_argument("--decks", type=Path, nargs="*", default=[])
    playing.add_argument("--pool-decks", nargs="*", default=[])
    playing.add_argument(
        "--their-decks", type=Path, nargs="*", default=[],
        help="the other side's lists, where they are not our side's",
    )  # fmt: skip
    playing.add_argument(
        "--trace", type=Path, help="each game's decisions of the network, a line a game"
    )
    playing.add_argument("--games", type=int, default=2)
    playing.add_argument("--seed", type=int, default=2012)
    playing.add_argument("--device", default="cpu")
    playing.add_argument("--threads", type=int, default=4)
    playing.add_argument(
        "--records", type=Path, help="a folder for each game's replay, with the record"
    )
    reading = commands.add_parser("report")
    reading.add_argument("output", type=Path)
    measuring = commands.add_parser("yardstick")
    measuring.add_argument("matches", type=Path, nargs=3)
    measuring.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    {"play": play, "report": report, "yardstick": measured}[args.command](args)


if __name__ == "__main__":
    main()

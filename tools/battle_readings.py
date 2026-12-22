"""How a network battles, read beside the pass or activate test (proposed on 2026-12-18,
experiments/2026-12-18-pass-or-activate.md):

  sets      at the battle commands where an attack is offered, the chance of attacking by the
            cards the other player has Set in its Spell & Trap Zones (none, one or two, three or
            more) and whether it holds cards in hand, an open field (no monster of its) apart;
  lethal    the battle commands where the monsters offered an attack reach the other player's
            Life Points through an open field, and the Main Phases where those that can attack
            reach them with the Battle Phase offered: how often the seat does not attack, or
            ends the turn; with no Set card almost never right;
  punished  of the attacks declared, the share that lose the attacker (no longer face-up on its
            seat's field once the attack is over: its seat's next battle command, the end of the
            phase or of the turn) or are stopped (it stays, but goes through no damage
            calculation, as a card counts them, and the other player loses no Life Points), by
            the defending Deck: the tournament lists, the pool's decks, the games' decks. Into
            an open field a lost attacker is lost to a card; into monsters, also to a battle.

The fourth reading, the search's departures in both directions, is read from the searches
themselves (`directions`).

Duels are played through the environment's episodes, every answer the first choice of its seat's
network, as evaluations play them. At each measured decision both networks are shown it (the one
playing and the other), and the pilot's answer is the one the environment asks alongside.

  home      the network in both seats: one seat on a tournament list, the other on a tournament
            list, a pool's deck or a game's deck by turns; both seats measured;
  searched  a search's plain games (--found): the network at the learner's seat, the checkpoint
            the search held at the other (--beside), each duel's digest the search's.

usage: battle_readings.py play OUT.json --setting home|searched --network CKPT --beside CKPT
                         [--found FOUND.json] [--duels N] [--width N] [--seed N] [--device cpu]
       battle_readings.py report OUT.json ...
       battle_readings.py directions LABEL=FOUND.json ...
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LISTS = ROOT / "data/decks/tournament-lists-2011"

# A view's numbers (native/ygo-model-input/seat/src/view.rs).
IDLE, BATTLE = 1, 2
ACTIVATE, ATTACK, ENTER_BATTLE, ENTER_MAIN2, END_TURN = 6, 7, 8, 9, 10
MONSTERS, SPELLS_TRAPS = 3, 4
FACE_UP, FACE_DOWN = (1, 4), (2, 8)
MAIN2, END = 9, 10
KINDS = {
    ACTIVATE: "activate",
    ATTACK: "attack",
    ENTER_MAIN2: "main 2",
    END_TURN: "end",
    ENTER_BATTLE: "battle",
}
LIMIT = 4096
SEED = 20261218
SETS = ("none", "one or two", "three or more")


def set_band(count: int) -> str:
    return SETS[0] if count == 0 else SETS[1] if count <= 2 else SETS[2]


def board(view: dict[str, Any]) -> dict[str, int]:
    """What the deciding seat sees of the other player."""
    theirs = [card for card in view["cards"] if card["controller"] == 1]
    return {
        "their_monsters": sum(card["location"] == MONSTERS for card in theirs),
        "their_set": sum(
            card["location"] == SPELLS_TRAPS and card["position"] in FACE_DOWN for card in theirs
        ),
        "their_hand": int(view["piles"][1][1]),
        "their_lp": int(view["life_points"][1]),
        "my_lp": int(view["life_points"][0]),
    }


def snapshot(view: dict[str, Any]) -> dict[str, Any]:
    """Each seat's Life Points, monsters, face-up monsters by code and the damage calculations they
    went through this turn, by the seats' own numbers."""
    me = int(view["player"])
    life = [0, 0]
    life[me], life[1 - me] = int(view["life_points"][0]), int(view["life_points"][1])
    face_up: list[Counter[int]] = [Counter(), Counter()]
    battles: list[Counter[int]] = [Counter(), Counter()]
    count = [0, 0]
    for card in view["cards"]:
        if card["location"] != MONSTERS:
            continue
        seat = me if card["controller"] == 0 else 1 - me
        count[seat] += 1
        if card["position"] in FACE_UP:
            face_up[seat][int(card["code"])] += 1
            battles[seat][int(card["code"])] += int(card["battles"])
    return {"life": life, "face_up": face_up, "battles": battles, "count": count}


def outcome(attack: dict[str, Any], after: dict[str, Any]) -> str:
    """An attack declared, by what the field shows once it is over: the attacker lost; or it went
    through a damage calculation (seen at any decision of the turn since), or the other player
    lost Life Points; or it was stopped."""
    before, seat, code = attack["snapshot"], attack["attacker"], attack["code"]
    if after["face_up"][seat][code] < before["face_up"][seat][code]:
        return "lost"
    if (
        attack.get("battled")
        or after["battles"][seat][code] > before["battles"][seat][code]
        or after["life"][1 - seat] < before["life"][1 - seat]
    ):
        return "battled"
    return "stopped"


def reach(view: dict[str, Any]) -> int:
    """The ATK of the monsters a battle command offers an attack to, or of those that can attack
    at a Main Phase: face-up in Attack Position, able to attack."""
    if view["question"]["kind"] == BATTLE:
        return sum(
            int(view["cards"][choice["card"]["card"]]["attack"])
            for choice in view["choices"]
            if choice["kind"] == ATTACK
        )
    return sum(
        int(card["attack"])
        for card in view["cards"]
        if card["controller"] == 0
        and card["location"] == MONSTERS
        and card["position"] == 1
        and card["can_attack"]
    )


def measured(view: dict[str, Any]) -> str | None:
    """A battle command offering an attack; a Main Phase offering the Battle Phase with lethal on
    board through an open field."""
    kinds = {choice["kind"] for choice in view["choices"]}
    question = view["question"]["kind"]
    if question == BATTLE and ATTACK in kinds:
        return "battle"
    if question == IDLE and ENTER_BATTLE in kinds:
        seen = board(view)
        if seen["their_monsters"] == 0 and 0 < seen["their_lp"] <= reach(view):
            return "main"
    return None


def chances(scores: np.ndarray, count: int) -> np.ndarray:
    top = scores[:count].astype(np.float64)
    top = np.exp(top - top.max())
    return top / top.sum()


class Duel:
    """One duel played through an episode, its measured decisions and its attacks."""

    def __init__(self, environment: Any, entry: dict[str, Any]) -> None:
        self.entry = entry
        self.episode = environment.start(entry["setup"])
        self.view: dict[str, Any] | None = None
        self.over: dict[str, Any] | None = None
        self.pending: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []
        self.attacks: list[dict[str, Any]] = []

    def advance(self) -> bool:
        """Play on to the next decision (True) or the duel's end (False)."""
        while True:
            event = self.episode.advance()
            if event["over"] is not None:
                self.over = event["over"]
                for attack in self.pending:
                    won = self.over.get("winner") == attack["attacker"]
                    self.attacks.append({**attack["row"], "outcome": "battled" if won else "ended"})
                self.pending = []
                self.episode.close()
                return False
            view = event["decision"]
            if view is None:
                continue
            self.settle(view)
            self.view = view
            return True

    def settle(self, view: dict[str, Any]) -> None:
        """Attacks over by this view: the turn or the phase moved on, or the attacker's seat is at
        its next battle command."""
        if not self.pending:
            return
        now = snapshot(view)
        left = []
        for attack in self.pending:
            seat, code = attack["attacker"], attack["code"]
            same_turn = int(view["turn"]) == attack["row"]["turn"]
            if same_turn:
                # A card's damage calculations are this turn's: read them while the turn lasts.
                if now["battles"][seat][code] > attack["snapshot"]["battles"][seat][code]:
                    attack["battled"] = True
                attack["last"] = now
            over = (
                not same_turn
                or int(view["phase"]) in (MAIN2, END)
                or (int(view["player"]) == seat and view["question"]["kind"] == BATTLE)
            )
            if over:
                last = now if same_turn else attack.get("last") or now
                self.attacks.append({**attack["row"], "outcome": outcome(attack, last)})
            else:
                left.append(attack)
        self.pending = left

    def row(
        self, view: dict[str, Any], what: str, shown: dict[str, np.ndarray], agent: str
    ) -> None:
        seat = int(view["player"])
        kinds = [int(choice["kind"]) for choice in view["choices"]]
        pilot = view.get("pilot")
        seen = board(view)
        self.rows.append(
            {
                "what": what,
                "duel": self.entry["index"],
                "seat": seat,
                "agent": agent,
                "own": self.entry["kinds"][seat],
                "their": self.entry["kinds"][1 - seat],
                "turn": int(view["turn"]),
                "phase": int(view["phase"]),
                **seen,
                "reach": reach(view),
                "attack": {
                    name: float(sum(c for c, k in zip(chance, kinds) if k == ATTACK))
                    for name, chance in shown.items()
                },
                "end": {
                    name: float(sum(c for c, k in zip(chance, kinds) if k == END_TURN))
                    for name, chance in shown.items()
                },
                "first": {name: kinds[int(np.argmax(chance))] for name, chance in shown.items()},
                "pilot": kinds[pilot]
                if isinstance(pilot, int) and 0 <= pilot < len(kinds)
                else None,
            }
        )

    def choose(self, view: dict[str, Any], index: int, agent: str) -> None:
        choice = view["choices"][index]
        if view["question"]["kind"] == BATTLE and choice["kind"] == ATTACK:
            seat = int(view["player"])
            seen = board(view)
            self.pending.append(
                {
                    "attacker": seat,
                    "code": int(choice["card"]["code"]),
                    "snapshot": snapshot(view),
                    "row": {
                        "duel": self.entry["index"],
                        "seat": seat,
                        "agent": agent,
                        "own": self.entry["kinds"][seat],
                        "their": self.entry["kinds"][1 - seat],
                        "turn": int(view["turn"]),
                        "direct": seen["their_monsters"] == 0,
                        "their_set": seen["their_set"],
                        "their_hand": seen["their_hand"],
                    },
                }
            )
        self.episode.choose(index)


def play_all(
    environment: Any, entries: list[dict[str, Any]], models: dict[str, Any], device: str, width: int
) -> list[Duel]:
    """Every duel to its end, `width` at once, each seat answered at its network's first choice.
    The networks are of one view: each is asked at the other's measured decisions too."""
    from ygo_training.inference import scored
    from ygo_training.pool import one_view

    one_view(*models.values())
    queue, active, done = deque(entries), [], []
    began, decisions, reported = time.perf_counter(), 0, 0
    while queue or active:
        while queue and len(active) < width:
            duel = Duel(environment, queue.popleft())
            (active if duel.advance() else done).append(duel)
        if not active:
            continue
        wanted: dict[str, list[int]] = {name: [] for name in models}
        for place, duel in enumerate(active):
            seat = int(duel.view["player"])
            player = duel.entry["players"][seat]
            wanted[player].append(place)
            if duel.entry["measured"][seat] and measured(duel.view):
                for name in models:
                    if name != player:
                        wanted[name].append(place)
        scores: dict[tuple[str, int], np.ndarray] = {}
        for name, places in wanted.items():
            if places:
                logits, _ = scored(
                    models[name], environment, [active[place].view for place in places], device
                )
                for place, row in zip(places, logits.float().cpu().numpy()):
                    scores[(name, place)] = row
        still = []
        for place, duel in enumerate(active):
            view = duel.view
            seat = int(view["player"])
            player = duel.entry["players"][seat]
            count = len(view["choices"])
            what = measured(view) if duel.entry["measured"][seat] else None
            if what:
                duel.row(
                    view,
                    what,
                    {name: chances(scores[(name, place)], count) for name in models},
                    player,
                )
            duel.choose(view, int(np.argmax(scores[(player, place)][:count])), player)
            decisions += 1
            (still if duel.advance() else done).append(duel)
        active = still
        if len(done) // 250 != reported:
            reported = len(done) // 250
            print(
                f"{len(done)} duels done, {decisions} decisions, {time.perf_counter() - began:.0f} s",
                flush=True,
            )
    seconds = time.perf_counter() - began
    print(f"{len(done)} duels, {decisions} decisions in {seconds:.0f} s", flush=True)
    return done


def entries_home(names: list[str], duels: int, seed: int, network: Any) -> list[dict[str, Any]]:
    """One seat on a tournament list, the other on a list, a pool's deck or a game's deck by turns,
    the list's seat by turns too, `network` at both."""
    from ygo_training.pool import seat_of

    lists = sorted(name for name in names if name.startswith("tl-"))
    pool = sorted(name for name in names if not name.startswith(("tl-", "game-", "rd-")))
    games = sorted(name for name in names if name.startswith("game-"))
    if not lists:
        raise SystemExit(f"no tournament lists: YGO_EXTRA_DECKS must name {LISTS}")
    rng = random.Random(seed)
    entries = []
    for index in range(duels):
        other = ("list", "pool", "game")[index % 3]
        first = rng.choice(lists)
        second = rng.choice({"list": lists, "pool": pool, "game": games}[other])
        seat = (index // 3) % 2
        decks = [first, second] if seat == 0 else [second, first]
        entries.append(
            {
                "index": index,
                "setup": {
                    "seed": seed + index,
                    "decks": decks,
                    "seats": [seat_of(network), seat_of(network)],
                    "limit": LIMIT,
                },
                "players": ["network", "network"],
                "decks": decks,
                "kinds": ["list", other] if seat == 0 else [other, "list"],
                "measured": [True, True],
            }
        )
    return entries


def kind_of(deck: str) -> str:
    return "list" if deck.startswith("tl-") else "game" if deck.startswith("game-") else "pool"


def entries_searched(found_path: Path, networks: tuple[Any, Any]) -> list[dict[str, Any]]:
    """A search's plain games: its deals, the first of `networks` at the learner's seat."""
    from tools.network_search import setup_of, suite_games
    from ygo_training.pool import views_of

    found = json.loads(found_path.read_text())
    if found.get("withhold"):
        raise SystemExit("a search that withheld chain windows is not played here")
    _, learner, games = suite_games(
        argparse.Namespace(
            suite=ROOT / found["suite"],
            case=found["case"],
            seed=int(found["seed"]),
            per_opponent=int(found["per_opponent"]),
            games=None,
        )
    )
    searched = {int(game["index"]): game for game in found["games"]}
    entries = []
    for game in games:
        index = int(game["index"])
        if index not in searched:
            continue
        mine = searched[index]
        if mine["opponent"] != game["opponent"] or int(mine["learner_player"]) != int(
            game["learner_player"]
        ):
            raise SystemExit(f"game {index} is not the search's")
        seat = int(game["learner_player"])
        decks = [learner, game["opponent"]] if seat == 0 else [game["opponent"], learner]
        players = ["network", "beside"] if seat == 0 else ["beside", "network"]
        entries.append(
            {
                "index": index,
                "setup": setup_of(learner, game, LIMIT, views_of(*networks)),
                "players": players,
                "decks": decks,
                "kinds": [kind_of(deck) for deck in decks],
                "measured": [True, True],
                "digest": mine.get("plain_digest"),
            }
        )
    return entries


def play(args: argparse.Namespace) -> None:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if args.setting == "home":
        os.environ["YGO_EXTRA_DECKS"] = str(LISTS)
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import Environment

    environment = Environment(str(ROOT))
    models = {}
    for name, path in (("network", args.network), ("beside", args.beside)):
        model, _ = load_inference_model(Path(path), device=args.device)
        models[name] = model.eval()
    if args.setting == "home":
        entries = entries_home(list(environment.decks), args.duels, args.seed, models["network"])
    else:
        if args.found is None:
            raise SystemExit("--found names the search whose plain games are played")
        networks = (models["network"], models["beside"])
        entries = entries_searched(args.found, networks)[: args.duels]
    began = time.perf_counter()
    duels = play_all(environment, entries, models, args.device, args.width)
    duels.sort(key=lambda duel: duel.entry["index"])
    out = {
        "setting": args.setting,
        "network": str(args.network),
        "beside": str(args.beside),
        "found": str(args.found) if args.found else None,
        "duels": [
            {
                "index": duel.entry["index"],
                "decks": duel.entry["decks"],
                "kinds": duel.entry["kinds"],
                "players": duel.entry["players"],
                "winner": duel.over.get("winner"),
                "turns": duel.over.get("turns"),
                "limit": duel.over.get("limit"),
                "failure": duel.over.get("failure"),
                "digest": duel.over.get("digest"),
                "expected": duel.entry.get("digest"),
            }
            for duel in duels
        ],
        "rows": [row for duel in duels for row in duel.rows],
        "attacks": [attack for duel in duels for attack in duel.attacks],
        "seconds": time.perf_counter() - began,
    }
    if args.setting == "searched":
        print(as_searched(out), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))


def as_searched(out: dict[str, Any]) -> str:
    """How many duels are the search's plain games: by their digest where the search kept one (its
    searches since its duels were recorded), and by their result."""
    duels = out["duels"]
    kept = [duel for duel in duels if duel["expected"]]
    digests = (
        f"digests as the search's plain games: {sum(duel['digest'] == duel['expected'] for duel in kept)} of {len(kept)}"
        if kept
        else "the search kept no digest of its plain games"
    )
    found = {
        int(game["index"]): game for game in json.loads(Path(out["found"]).read_text())["games"]
    }
    alike = 0
    for duel in duels:
        seat = duel["players"].index("network")
        result = 0.5 if duel["winner"] not in (0, 1) else float(duel["winner"] == seat)
        alike += result == found[int(duel["index"])]["plain"]
    return f"{digests}; results as its plain games: {alike} of {len(duels)}"


def share(hits: float, total: int) -> str:
    return f"{100 * hits / total:5.1f}" if total else f"{'-':>5s}"


def report(args: argparse.Namespace) -> None:
    for path in args.outputs:
        out = json.loads(Path(path).read_text())
        setting = out["setting"]
        print(f"== {path}: {setting}, {len(out['duels'])} duels")
        if setting == "searched":
            print(f"   {as_searched(out)}")
        groups = (
            [("the network", "network", None)]
            if setting == "home"
            else [
                ("the network's seat", "network", None),
                ("the held checkpoint's seat", "beside", None),
            ]
        )
        names = ("network", "beside")
        for title, agent, _ in groups:
            rows = [row for row in out["rows"] if row["agent"] == agent]
            battle = [row for row in rows if row["what"] == "battle"]
            print(
                f"\n  sets, {title}: battle commands offering an attack; chance of attacking %, first choice an attack %"
            )
            print(
                f"  {'field':14s} {'Set':14s} {'hand':5s} {'n':>6s}   {'network':>13s}   {'held':>13s}   {'pilot':>6s}"
            )
            for field_name, open_field in (("open field", True), ("their monsters", False)):
                for band in SETS:
                    for hand_name, has_hand in (("none", False), ("some", True)):
                        chosen = [
                            row
                            for row in battle
                            if (row["their_monsters"] == 0) == open_field
                            and set_band(row["their_set"]) == band
                            and (row["their_hand"] > 0) == has_hand
                        ]
                        if not chosen:
                            continue
                        cells = []
                        for name in names:
                            chance = sum(row["attack"][name] for row in chosen)
                            first = sum(row["first"][name] == ATTACK for row in chosen)
                            cells.append(
                                f"{share(chance, len(chosen))} {share(first, len(chosen))}"
                            )
                        piloted = [row for row in chosen if row["pilot"] is not None]
                        pilot = share(sum(row["pilot"] == ATTACK for row in piloted), len(piloted))
                        print(
                            f"  {field_name:14s} {band:14s} {hand_name:5s} {len(chosen):6d}   {cells[0]:>13s}   {cells[1]:>13s}   {pilot:>6s}"
                        )
            print(
                f"\n  lethal, {title}: through an open field, the share % not attacking (first choice main 2 or end)"
            )
            print(
                f"  {'where':8s} {'Set':14s} {'n':>6s}   {'network':>8s} {'held':>8s} {'pilot':>8s}"
            )
            for where in ("battle", "main"):
                for band in SETS:
                    chosen = [
                        row
                        for row in rows
                        if row["what"] == where
                        and row["their_monsters"] == 0
                        and 0 < row["their_lp"] <= row["reach"]
                        and set_band(row["their_set"]) == band
                    ]
                    if not chosen:
                        continue
                    held_back = (ENTER_MAIN2, END_TURN) if where == "battle" else (END_TURN,)
                    cells = [
                        share(sum(row["first"][name] in held_back for row in chosen), len(chosen))
                        for name in names
                    ]
                    piloted = [row for row in chosen if row["pilot"] is not None]
                    cells.append(
                        share(sum(row["pilot"] in held_back for row in piloted), len(piloted))
                    )
                    print(
                        f"  {where:8s} {band:14s} {len(chosen):6d}   {cells[0]:>8s} {cells[1]:>8s} {cells[2]:>8s}"
                    )
            turns = defaultdict(lambda: False)
            for row in rows:
                if (
                    row["their_monsters"] == 0
                    and row["their_set"] == 0
                    and 0 < row["their_lp"] <= row["reach"]
                ):
                    turns[(row["duel"], row["seat"], row["turn"])] = True
            ended = {
                (duel["index"], duel["winner"], duel["turns"])
                for duel in out["duels"]
                if duel["winner"] in (0, 1)
            }
            won = sum((duel, seat, turn) in ended for duel, seat, turn in turns)
            print(
                f"  turns with lethal on board, no Set card: {len(turns)}, the duel won that turn: {won} ({share(won, len(turns))}%)"
            )
            attacks = [attack for attack in out["attacks"] if attack["agent"] == agent]
            print(
                f"\n  punished, {title}: attacks declared, the attacker's Deck and the defender's;"
                " lost %, stopped %, both %"
            )
            for own in ("list", "pool", "game"):
                for their in ("list", "pool", "game"):
                    pairing = [a for a in attacks if a["own"] == own and a["their"] == their]
                    if not pairing:
                        continue
                    for direct_name, direct in (("open field", True), ("into monsters", False)):
                        chosen = [a for a in pairing if a["direct"] == direct]
                        if not chosen:
                            continue
                        lost = sum(a["outcome"] in ("lost", "ended") for a in chosen)
                        stopped = sum(a["outcome"] == "stopped" for a in chosen)
                        print(
                            f"  {own:5s} into {their:5s} {direct_name:14s} {len(chosen):6d}"
                            f"   {share(lost, len(chosen))} {share(stopped, len(chosen))}"
                            f" {share(lost + stopped, len(chosen))}"
                        )
                    for band in SETS:
                        chosen = [
                            a for a in pairing if a["direct"] and set_band(a["their_set"]) == band
                        ]
                        if chosen:
                            bad = sum(a["outcome"] != "battled" for a in chosen)
                            print(
                                f"  {own:5s} into {their:5s}   open field, Set {band:14s} {len(chosen):6d}"
                                f"   punished {share(bad, len(chosen))}%"
                            )
        print()


HOLD = {"EnterMain2", "EndTurn"}


def direction(kind: str, first: str, chosen: str) -> str:
    if kind == "Battle":
        if first in HOLD and chosen == "Attack":
            return "battle: held back, the search attacked"
        if first == "Attack" and chosen in HOLD:
            return "battle: attacked, the search held back"
        return "battle: other"
    if kind == "Chain":
        if first == "Pass" and chosen == "Activate":
            return "chain: passed, the search activated"
        if first == "Activate" and chosen == "Pass":
            return "chain: activated, the search passed"
        return "chain: other"
    if kind == "Idle":
        if first == "EndTurn" and chosen != "EndTurn":
            return "main: ended the turn, the search acted"
        if chosen == "EndTurn":
            return "main: acted, the search ended the turn"
        return "main: other"
    return f"{kind.lower()}: other"


def directions(args: argparse.Namespace) -> None:
    """The search's departures, each judged in fresh worlds: by the way they go, their count and
    their judged lead in points a game."""
    for given in args.searches:
        label, path = given.split("=", 1)
        found = json.loads(Path(path).read_text())
        games = len(found["games"])
        rows: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
        for decision in found["decisions"]:
            judged = decision.get("judged") or {}
            if decision["chosen"] == decision["first"] or not judged.get("worlds"):
                continue
            kinds = {candidate["answer"]: candidate["kind"] for candidate in decision["candidates"]}
            key = direction(decision["kind"], kinds[decision["first"]], kinds[decision["chosen"]])
            rows[key][0] += 1
            rows[key][1] += judged["lead"]
        print(f"{label} ({games} games): departures, a game, their lead in points a game")
        for key in sorted(rows):
            count, lead = rows[key]
            print(f"  {key:44s} {count:5d} {count / games:7.3f} {100 * lead / games:7.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    playing = commands.add_parser("play")
    playing.add_argument("out", type=Path)
    playing.add_argument("--setting", choices=("home", "searched"), required=True)
    playing.add_argument("--network", type=Path, required=True)
    playing.add_argument("--beside", type=Path, required=True)
    playing.add_argument("--found", type=Path)
    playing.add_argument("--duels", type=int, default=3000)
    playing.add_argument("--width", type=int, default=64)
    playing.add_argument("--seed", type=int, default=SEED)
    playing.add_argument("--device", default="cpu")
    reporting = commands.add_parser("report")
    reporting.add_argument("outputs", nargs="+")
    reading = commands.add_parser("directions")
    reading.add_argument("searches", nargs="+")
    args = parser.parse_args()
    {"play": play, "report": report, "directions": directions}[args.command](args)


if __name__ == "__main__":
    main()

"""Do a search's leads need the other player's list?
(experiments/2026-12-22-leads-without-the-list.md, its readings fixed before it ran.)

A network search deals its worlds from the other player's own cards still hidden, so it knows
their list, which its seat does not (`Episode::deal` in crates/ygo-env). At a search's large
mistakes (its answer judged BAR points or more ahead of the network's first choice in fresh
worlds) both answers are played on to the end again, in WORLDS worlds the search never dealt,
two ways, the seeds of the worlds the same for both answers and both ways:

  own      from the other player's own list, as the search deals them;
  fitting  each from a list drawn among those of the folder that fit the position, the other
           player's own among them (`Episode::deal_from`).

A list fits where its Main and Extra Decks have as many cards as the other player's, whose piles
are open to both, it holds every card of theirs the seat was shown up to the decision, as often as
it was shown them at once, with those it can still tell apart after (`SeatSetup::kept`), and it
has enough others for the cards they have Set. Lists that fit are drawn by how many ways their
Main Decks' cards could have been those shown: the product, over the cards shown, of the ways to
choose as many of the list's copies; a card of the Extra Deck, there from the start, tells only
that the list has it. A world drawn from the player's own list is the world of its seed dealt
either way, and is played once.

Every play is made in place (tools/in_place.py), both seats at their first choices, from games
played again by their recorded answers and kept where they come to their digests (`prepared` in
tools/pass_or_activate.py).

    YGO_EXTRA_DECKS=LISTS .venv/bin/python tools/without_the_list.py play SEARCH.json --to OUT.json \\
        [--checkpoint CHECKPOINT] [--worlds 32] [--bar 10] [--limit N] [--threads 6] \\
        [--slots 256] [--copies 8] [--processes 8] [--device cuda] [--card-share SHARE]
    .venv/bin/python tools/without_the_list.py report OUT.json [OUT.json ...] \\
        [--students MISTAKES.json --uptake ONE LESS]

`report` tells the mean lead each way and the share of it that stands, by how open the list was
(the chance left to the player's own list, how many fit), by turn and by kind; with --students, a
gate's file of its students' answers at the same decisions, the leads at the mistakes whose
correction the student ONE took and LESS did not.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from in_place import COPIES, play_in_place
from network_search import records_path, world_seed
from pass_or_activate import candidate, games_of, prepared

# The first of the worlds dealt here: past every world a search deals or judges its answers in.
FIRST = 100_000
CARDS = ROOT / "native/ygo-policies/vendor/BabelCdb/cards.cdb"
MONSTER, SPELL_OR_TRAP, RITUAL = 0x1, 0x6, 0x80
# Fusion, Synchro, Xyz, Link: a monster of the Extra Deck.
EXTRA = 0x40 | 0x2000 | 0x800000 | 0x4000000
# The locations of a view's cards (`location` in native/ygo-model-input/seat/src/view.rs).
MONSTER_ZONE, SPELL_ZONE = 3, 4
WAYS = ("own", "fitting")


class Lists:
    """The lists of the folder YGO_EXTRA_DECKS names, each card under the name it has in a duel
    (the card it is another print of), with the counts a position is held against."""

    def __init__(self) -> None:
        folder = Path(os.environ["YGO_EXTRA_DECKS"])
        rows = sqlite3.connect(f"file:{CARDS}?mode=ro", uri=True).execute(
            "select id, alias, type, level from datas"
        )
        printed = {code: (alias or code, kind, level & 0xFF) for code, alias, kind, level in rows}
        self.names, piles = [], []
        for path in sorted(folder.glob("*.ydk")):
            held, listed = [], False
            for line in map(str.strip, path.read_text().splitlines()):
                if line.startswith(("#", "!")):
                    listed = line in ("#main", "#extra")
                elif line.isdigit() and listed:
                    held.append(int(line))
            # The engine puts a card in the Deck its kind belongs in, whichever its list names it
            # under.
            extra = [
                code for code in held if printed[code][1] & MONSTER and printed[code][1] & EXTRA
            ]
            self.names.append(path.stem)
            piles.append(([code for code in held if code not in extra], extra))
        self.place = {name: at for at, name in enumerate(self.names)}
        codes = sorted({printed[code][0] for main, extra in piles for code in main + extra})
        self.column = {code: at for at, code in enumerate(codes)}
        self.counts = np.zeros((len(piles), len(codes)), dtype=np.int64)
        for row, (main, extra) in enumerate(piles):
            for code in main + extra:
                self.counts[row, self.column[printed[code][0]]] += 1
        self.sizes = np.array([[len(main), len(extra)] for main, extra in piles])
        self.drawn = np.array(
            [not (printed[code][1] & MONSTER and printed[code][1] & EXTRA) for code in codes]
        )
        self.spells = np.array([bool(printed[code][1] & SPELL_OR_TRAP) for code in codes])
        self.settable = np.array(
            [
                bool(kind & MONSTER) and not kind & (EXTRA | RITUAL) and level <= 4
                for _, kind, level in (printed[code] for code in codes)
            ]
        )

    def shown(self, view: dict[str, Any], own: int) -> tuple[np.ndarray, int, int]:
        """The other player's cards a view shows, each no more often than their list `own` holds it
        (the rest are the seat's own, or tokens), and their Set Spells and Traps and Set monsters
        it does not name."""
        seen = np.zeros(len(self.column), dtype=np.int64)
        spells = monsters = 0
        for card in view["cards"]:
            if card["controller"] != 1:
                continue
            if card["code"]:
                at = self.column.get(card["code"])
                if at is not None:
                    seen[at] += 1
            elif card["location"] == SPELL_ZONE:
                spells += 1
            elif card["location"] == MONSTER_ZONE:
                monsters += 1
        return np.minimum(seen, self.counts[own]), spells, monsters

    def fitting(
        self, own: int, ever: np.ndarray, now: np.ndarray, spells: int, monsters: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The lists that fit, by their places, and the chance of each: the cards shown up to the
        decision, those shown at it, and the Set Spells and Traps and Set monsters not named."""
        fit = (self.sizes == self.sizes[own]).all(1) & (self.counts >= ever).all(1)
        left = self.counts - now
        fit &= (left[:, self.spells].sum(1) >= spells) & (left[:, self.settable].sum(1) >= monsters)
        places = np.flatnonzero(fit)
        held = np.flatnonzero((ever > 0) & self.drawn)
        ways = np.array(
            [
                math.prod(math.comb(int(self.counts[at, c]), int(ever[c])) for c in held)
                for at in places
            ],
            dtype=np.float64,
        )
        return places, ways / ways.sum() if len(ways) else ways


def _shown_along(
    environment: Any, lists: Lists, row: dict[str, Any], views: Sequence[str]
) -> dict[int, tuple[np.ndarray, int, int]] | None:
    """What a game's seat is shown of the other player's cards at each of its decisions, by the
    answers given before it, the game played again by its recorded answers in seats shown VIEWS,
    its own then the other's (`setup_of`); shown what it keeps, the cards it was shown before and
    can still tell apart too. None where the game does not come to its digest: what a seat is
    offered can turn on what it is shown."""
    from network_search import setup_of

    from ygo_training.environment import DuelError

    seat, own = int(row["seat"]), lists.place[str(row["b"])]
    game = {"learner_player": seat, "opponent": row["b"], "seed": row["seed"]}
    setup = setup_of(str(row["a"]), game, 4096, views)
    along: dict[int, tuple[np.ndarray, int, int]] = {}
    given = 0
    with environment.start(setup) as episode:
        try:
            while (event := episode.advance())["over"] is None:
                view = event["decision"]
                if view is None:
                    continue
                if int(view["player"]) == seat:
                    along[given] = lists.shown(view, own)
                episode.choose(int(row["search"]["answers"][given]))
                given += 1
        except (DuelError, IndexError):
            return None
    return along if event["over"]["digest"] == row["search"]["digest"] else None


def _positions(
    job: tuple[list[dict[str, Any]], dict[int, set[int]], Sequence[str]],
) -> list[dict[str, Any]]:
    """At the decisions wanted of each game of a share, the lists that fit and the chance of each,
    and how many fit the position alone, as the seat was shown it in the search."""
    rows, wanted, views = job
    os.nice(19)
    from ygo_training.environment import Environment

    lists, found = Lists(), []
    with Environment(ROOT) as environment:
        for row in rows:
            index, own = int(row["index"]), lists.place[str(row["b"])]
            along = _shown_along(environment, lists, row, views)
            if along is None:
                # No SystemExit, which would end a process of the pool and leave it waiting.
                raise RuntimeError(f"game {index} does not play again")
            # A seat shown more than a pilot is was shown what it keeps already.
            more = ("kept", views[1])
            kept = _shown_along(environment, lists, row, more) if views[0] == "shown" else along
            ever = np.zeros(len(lists.column), dtype=np.int64)
            for given, (now, spells, monsters) in along.items():
                ever = np.maximum(ever, now)
                if kept is not None:
                    ever = np.maximum(ever, kept[given][0])
                if given in wanted[index]:
                    places, chances = lists.fitting(own, ever, now, spells, monsters)
                    found.append(
                        {
                            "game": index,
                            "before": given,
                            "own": own,
                            "kept": kept is not None,
                            "places": places.tolist(),
                            "chances": chances.tolist(),
                            "shown": int(ever.sum()),
                            "position": len(lists.fitting(own, now, now, spells, monsters)[0]),
                        }
                    )
    return found


def positions(
    path: Path, wanted: dict[int, set[int]], processes: int, views: Sequence[str]
) -> dict[tuple[int, int], dict[str, Any]]:
    lines = records_path(path).read_text().splitlines()
    rows = [row for row in map(json.loads, lines) if int(row["index"]) in wanted]
    shares = [
        (rows[at::processes], wanted, views) for at in range(processes) if rows[at::processes]
    ]
    with get_context("spawn").Pool(len(shares)) as pool:
        found = [one for share in pool.map(_positions, shares) for one in share]
    return {(one["game"], one["before"]): one for one in found}


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if args.card_share is not None:
        # Beside a run on the same card, which must not find it full.
        torch.cuda.set_per_process_memory_fraction(args.card_share)
    began = time.perf_counter()
    found = json.loads(args.search.read_text())
    if found["checkpoint"] != found["opponent"]:
        raise SystemExit("a search against another checkpoint is not played here")
    mistakes = [
        decision
        for decision in found["decisions"]
        if (decision.get("judged") or {}).get("worlds")
        and 100 * float(decision["judged"]["lead"]) >= args.bar
    ][: args.limit]
    wanted: dict[int, set[int]] = defaultdict(set)
    for decision in mistakes:
        wanted[int(decision["game"])].add(int(decision["before"]))
    views = found.get("views", ("shown", "shown"))
    fits = positions(args.search, wanted, args.processes, views)
    names = Lists().names
    print(
        f"{len(mistakes)} large mistakes in {len(wanted)} games, their lists told in {time.perf_counter() - began:.0f} s",
        flush=True,
    )
    model = load_inference_model(args.checkpoint or Path(found["checkpoint"]), device=args.device)[
        0
    ].eval()
    order = sorted(wanted)
    games = games_of(found, args.search, order, (model, model))
    worlds = list(range(FIRST, FIRST + args.worlds))
    checks: Counter = Counter()
    stats: Counter = Counter()
    told = []
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        prepared(pool, (model, model), args.device, games, checks)
        print(f"checks {dict(checks)}, {time.perf_counter() - began:.0f} s", flush=True)
        plan, kept = [], []
        for decision in mistakes:
            place = order.index(int(decision["game"]))
            game, before = games[place], int(decision["before"])
            if game["failed"] is not None:
                continue
            asked, fit = game["asked"][before], fits[(int(decision["game"]), before)]
            answers = [int(decision["first"]), int(decision["chosen"])]
            # The lists of the worlds, drawn by the chance of each: the same for both answers.
            rng = np.random.default_rng(
                world_seed(int(game["game"]["seed"]), asked["engine_answer"], FIRST - 1)
            )
            drawn = rng.choice(fit["places"], size=len(worlds), p=fit["chances"]).tolist()
            own = {
                "game": place,
                "cut": before,
                **asked,
                "results": {answer: {} for answer in answers},
            }
            other = {**own, "results": {answer: {} for answer in answers}}
            other["lists"] = {
                world: names[at] for world, at in zip(worlds, drawn) if at != fit["own"]
            }
            for answer in answers:
                plan += [(own, answer, world) for world in worlds]
                plan += [(other, answer, world) for world in other["lists"]]
            kept.append((decision, fit, drawn, own, other))
        # Why the duels that failed did, which the plays' own count leaves out.
        failures: Counter = Counter()
        ask = pool.failed

        def failed() -> list[dict[str, Any]]:
            told_now = ask()
            failures.update(str(one["failure"])[:120] for one in told_now)
            return told_now

        pool.failed = failed
        started = time.perf_counter()
        play_in_place(pool, (model, model), args.device, games, plan, stats, copies=args.copies)
        seconds = time.perf_counter() - started
    print(f"{len(plan)} plays in {seconds:.0f} s, {dict(stats)}", flush=True)
    for why, count in failures.most_common(8):
        print(f"  {count} {why}")
    for decision, fit, drawn, own, other in kept:
        results = {}
        for way, task in (("own", own), ("fitting", other)):
            results[way] = {
                name: [
                    (own if way == "own" or at == fit["own"] else task)["results"][answer].get(
                        world
                    )
                    for world, at in zip(worlds, drawn)
                ]
                for name, answer in (
                    ("first", int(decision["first"])),
                    ("chosen", int(decision["chosen"])),
                )
            }
        told.append(
            {
                "search": args.search.stem,
                **{
                    key: decision[key]
                    for key in ("game", "before", "turn", "kind", "first", "chosen")
                },
                "judged": float(decision["judged"]["lead"]),
                "said": [
                    str(candidate(decision, decision[key])["said"]) for key in ("first", "chosen")
                ],
                "fit": len(fit["places"]),
                "position": fit["position"],
                "kept": fit["kept"],
                "shown": fit["shown"],
                "chance_own": float(
                    sum(c for p, c in zip(fit["places"], fit["chances"]) if p == fit["own"])
                ),
                "lists": [names[at] for at in drawn],
                "results": results,
            }
        )
    out = {
        "search": str(args.search),
        "worlds": args.worlds,
        "bar": args.bar,
        "large": len(mistakes),
        "checks": dict(checks),
        "stats": dict(stats),
        "failures": dict(failures),
        "seconds": time.perf_counter() - began,
        "mistakes": told,
    }
    args.to.parent.mkdir(parents=True, exist_ok=True)
    args.to.write_text(json.dumps(out) + "\n")
    print(f"written {args.to} in {out['seconds']:.0f} s", flush=True)


# The report.


def leads(mistake: dict[str, Any]) -> tuple[float, float] | None:
    """A mistake's lead each way, in points: the search's answer's results less the first choice's
    over the worlds both have a result in; None where a way has no such world."""
    found = []
    for way in WAYS:
        results = mistake["results"][way]
        pairs = [
            (a, b)
            for a, b in zip(results["chosen"], results["first"])
            if a is not None and b is not None
        ]
        if not pairs:
            return None
        found.append(100 * sum(a - b for a, b in pairs) / len(pairs))
    return found[0], found[1]


def spread(rows: list[tuple[Any, float]]) -> float:
    """The standard error of the sum of ROWS (a game, a value), a game's values not taken as apart."""
    sums: dict[Any, float] = defaultdict(float)
    for game, value in rows:
        sums[game] += value
    count = len(sums)
    return math.sqrt(sum(value * value for value in sums.values()) * count / max(1, count - 1))


def told(name: str, some: list[tuple[Any, float, float]]) -> str:
    """A line of the report: the mistakes, the mean lead each way, their difference and the share
    of the lead that stands, each with its error by games."""
    count = len(some)
    if count < 2:
        return f"  {name:<34} {count:5d}"
    own, fitting = sum(a for _, a, _ in some) / count, sum(b for _, _, b in some) / count
    cells = []
    for mean, values in (
        (own, [(g, a - own) for g, a, _ in some]),
        (fitting, [(g, b - fitting) for g, _, b in some]),
        (fitting - own, [(g, b - a - (fitting - own)) for g, a, b in some]),
    ):
        cells.append(f"{mean:+7.2f} ± {spread(values) / count:4.2f}")
    share = fitting / own
    error = spread([(g, b - share * a) for g, a, b in some]) / (count * abs(own))
    return f"  {name:<34} {count:5d}   {cells[0]}   {cells[1]}   {cells[2]}   {share:5.2f} ± {error:4.2f}"


def report(args: argparse.Namespace) -> None:
    mistakes, large = [], 0
    for path in args.found:
        one = json.loads(path.read_text())
        mistakes += one["mistakes"]
        large += one["large"]
    rows = []
    for mistake in mistakes:
        lead = leads(mistake)
        if lead is not None:
            rows.append((mistake, ((mistake["search"], mistake["game"]), *lead)))
    dealt = [
        sum(value is not None for value in m["results"][way][a])
        for m, _ in rows
        for way in WAYS
        for a in ("first", "chosen")
    ]
    print(
        f"{large} large mistakes, {len(rows)} told, {sum(dealt) / len(dealt):.1f} worlds a way with a result"
    )
    print(
        f"  {'':<34} {'':>5}   {'own list':>14}   {'lists fitting':>14}   {'difference':>14}   {'share':>12}"
    )

    def lines(title: str, parts: list[tuple[str, Any]]) -> None:
        print(title)
        for name, among in parts:
            print(told(name, [row for mistake, row in rows if among(mistake)]))

    lines("all", [("large mistakes", lambda m: True)])
    lines(
        "by the chance left to the player's own list",
        [
            ("open: a half or less", lambda m: m["chance_own"] <= 0.5),
            ("  of it a tenth or less", lambda m: m["chance_own"] <= 0.1),
            ("  of it more than a tenth", lambda m: 0.1 < m["chance_own"] <= 0.5),
            ("more than a half", lambda m: m["chance_own"] > 0.5),
        ],
    )
    bands = [(1, 1), (2, 5), (6, 30), (31, 613)]
    lines(
        "by the lists that fit",
        [(f"{a} to {b}", lambda m, a=a, b=b: a <= m["fit"] <= b) for a, b in bands],
    )
    turns = [(1, 2), (3, 4), (5, 6), (7, 9), (10, 99)]
    lines(
        "by turn",
        [(f"turns {a} to {b}", lambda m, a=a, b=b: a <= m["turn"] <= b) for a, b in turns],
    )
    kinds = Counter(m["kind"] for m, _ in rows)
    lines(
        "by kind",
        [(kind, lambda m, kind=kind: m["kind"] == kind) for kind, _ in kinds.most_common()],
    )
    if args.students:
        asked = {
            (d["game"], d["before"]): d["asked"]
            for d in json.loads(args.students.read_text())["decisions"]
        }
        one, less = args.uptake

        def took(mistake: dict[str, Any], student: str) -> bool:
            answers = asked.get((mistake["game"], mistake["before"]))
            return answers is not None and int(answers[student][0]) == int(mistake["chosen"])

        lines(
            f"by the correction taken by {one} and by {less}",
            [
                (f"{one} alone", lambda m: took(m, one) and not took(m, less)),
                ("both", lambda m: took(m, one) and took(m, less)),
                (f"{less} alone", lambda m: took(m, less) and not took(m, one)),
                ("neither", lambda m: not took(m, one) and not took(m, less)),
            ],
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    playing = commands.add_parser("play")
    playing.add_argument("search", type=Path)
    playing.add_argument("--to", type=Path, required=True)
    playing.add_argument("--checkpoint", type=Path)
    playing.add_argument("--worlds", type=int, default=32)
    playing.add_argument("--bar", type=float, default=10.0)
    playing.add_argument("--limit", type=int)
    playing.add_argument("--threads", type=int, default=6)
    playing.add_argument("--slots", type=int, default=256)
    playing.add_argument("--copies", type=int, default=COPIES)
    playing.add_argument("--processes", type=int, default=8)
    playing.add_argument("--device", default="cuda")
    playing.add_argument("--card-share", type=float, help="the most of the card's memory to hold")
    playing.set_defaults(run=play)
    reporting = commands.add_parser("report")
    reporting.add_argument("found", type=Path, nargs="+")
    reporting.add_argument("--students", type=Path)
    reporting.add_argument("--uptake", nargs=2, default=("searched-1280", "replayed-1280"))
    reporting.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

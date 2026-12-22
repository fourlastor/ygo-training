"""Is passing a wrong belief? (experiments/2026-12-18-pass-or-activate.md, its readings fixed
before it ran.)

At the chain windows where a network search found passing a large mistake (`mistake`: the
network's first choice Pass, the search's answer an activation judged BAR points or more ahead in
fresh worlds; tools/network_search.py), and beside them at KEPT chain windows of each search where
it kept Pass with an activation among its candidates (`kept`: the likeliest of them), both answers
are played on to the end in the duel's own world: the hidden cards as they are, nothing dealt
again, the engine's chance going on as it would. Four ways:

  held-first     the search's held checkpoint in the other seat, both seats at their first choice:
                 one play an answer, as the search plays its own;
  held-drawn     the held checkpoint, both seats drawing their answers from their networks'
                 chances: DRAWS plays an answer, the same draws for both (`in_place.draw_seed`);
  itself-first   the searching checkpoint in both seats from the decision on, at first choice;
  itself-drawn   the searching checkpoint in both seats, drawing, as its training plays.

A search whose held checkpoint is the searching one is played the first two ways alone. One of
two checkpoints trained on different views (`pool.one_view`) is refused: the searching one would
be asked in the other seat at decisions shown as it never learned them.

Every play is made in place (tools/in_place.py): each game's searched duel played again by its
answers, as the search's records keep them, and kept where it comes to their digest. A search made
before its duels were recorded has each played again from its deal by the answers it gave: both
seats at their first choice but at the decisions it searched, where its answer is given; kept
where every decision it searched comes again at its place, offered as many answers, and the duel
ends with the result and turns the search's game ended with. At every decision searched, the
first choice is asked again and told beside.

A window's lead is its activation's mean result less Pass's, in points of the searching seat's
chance to win (a draw a half), the plays of a draw paired.

    .venv/bin/python tools/pass_or_activate.py play LABEL=SEARCH.json [LABEL=SEARCH.json ...] \\
        --to OUT.json [--network LABEL=CHECKPOINT] [--draws 16] [--kept 30] [--bar 10] \\
        [--threads 6] [--slots 256] [--device cpu]
    .venv/bin/python tools/pass_or_activate.py report OUT.json [OUT.json ...]
    .venv/bin/python tools/pass_or_activate.py among LABEL=AMONG_LISTS.json,ON_SUITE.json \\
        [LABEL=... ...] [--cards 12]

`among` reads the follow-up among the tournament lists (fixed on 2026-12-18, before it ran): for
each network, passing's cost at the chain windows of its search against itself among the lists
(tools/network_search.py --lists) against its search against itself on a suite, per game the
judged leads in points of the departures that passed where the search activated, and its reading
by the marks fixed beforehand (`among_reading`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from in_place import COPIES, GROUP, play_in_place
from network_search import (
    ACTUAL,
    centre_and_error,
    first_choices,
    records_path,
    result,
    setup_of,
    suite_games,
    views_again,
    withheld_moments,
)

WAYS = ("held-first", "held-drawn", "itself-first", "itself-drawn")
# A duel's limit of decisions, an evaluation's.
LIMIT = 4096
# The seed the kept windows are drawn with, a search's label mixed in.
SEED = 20261218
# The bands of the activation's chance the report tells the windows by.
BANDS = (0.001, 0.01, 0.05)


def candidate(decision: dict[str, Any], answer: int) -> dict[str, Any]:
    return next(c for c in decision["candidates"] if int(c["answer"]) == int(answer))


def windows_of(label: str, found: dict[str, Any], bar: float, kept: int) -> list[dict[str, Any]]:
    """A search's windows: every large mistake at a chain window, and KEPT of the chain windows it
    kept Pass at with an activation among its candidates, drawn, with the likeliest activation."""
    mistakes, others = [], []
    for decision in found["decisions"]:
        if decision["kind"] != "Chain" or candidate(decision, decision["first"])["kind"] != "Pass":
            continue
        if int(decision["chosen"]) != int(decision["first"]):
            judged = decision.get("judged") or {}
            other = candidate(decision, decision["chosen"])
            if other["kind"] == "Activate" and judged.get("worlds"):
                lead = float(judged["lead"])
                if 100 * lead >= bar:
                    mistakes.append((decision, other, lead))
            continue
        activations = [c for c in decision["candidates"] if c["kind"] == "Activate"]
        if activations:
            others.append((decision, max(activations, key=lambda c: float(c["chance"])), None))
    rng = np.random.default_rng(SEED + zlib.crc32(label.encode()))
    count = min(kept, len(others))
    drawn = sorted(rng.choice(len(others), size=count, replace=False).tolist()) if count else []
    windows = []
    for role, chosen in (("mistake", mistakes), ("kept", [others[at] for at in drawn])):
        for decision, other, judged in chosen:
            windows.append(
                {
                    "label": label,
                    "role": role,
                    "game": int(decision["game"]),
                    "before": int(decision["before"]),
                    "turn": int(decision["turn"]),
                    "answers": int(decision["answers"]),
                    "pass": int(decision["first"]),
                    "activate": int(other["answer"]),
                    "card": str(other["said"]).removeprefix("Chain: Activate "),
                    "pass_chance": float(candidate(decision, decision["first"])["chance"]),
                    "activate_chance": float(other["chance"]),
                    "judged": judged,
                }
            )
    return windows


def games_of(
    found: dict[str, Any], path: Path, wanted: list[int], networks: tuple[Any, Any]
) -> list[dict[str, Any]]:
    """The games of a search's windows: each duel's setup, its seats shown what ``networks``, the
    learner's and the other's, were trained on, and its searched duel's answers where its records
    keep them (None where they do not, found by `prepared`), with how it ended."""
    from ygo_training.pool import views_of

    withhold = withheld_moments(argparse.Namespace(withhold=found.get("withhold") or []))
    views = views_again(found, views_of(*networks))
    ends = {int(game["index"]): game for game in found["games"]}
    searched: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for decision in found["decisions"]:
        searched[int(decision["game"])][int(decision["before"])] = decision
    records = records_path(path)
    rows = None
    if records.exists():
        rows = {int(row["index"]): row for row in map(json.loads, records.read_text().splitlines())}
    else:
        dealing = argparse.Namespace(
            suite=ROOT / found["suite"],
            case=found["case"],
            seed=found["seed"],
            per_opponent=found["per_opponent"],
            games=None,
        )
        _, learner, dealt = suite_games(dealing)
        by_index = {int(game["index"]): game for game in dealt}
    games = []
    for index in wanted:
        end = ends[index]
        if rows is not None:
            row = rows[index]
            game = {
                "index": index,
                "learner_player": int(row["seat"]),
                "opponent": str(row["b"]),
                "seed": int(row["seed"]),
            }
            deck, answers, digest = (
                str(row["a"]),
                [int(a) for a in row["search"]["answers"]],
                str(row["search"]["digest"]),
            )
        else:
            game, deck, answers, digest = by_index[index], learner, None, None
        if int(game["learner_player"]) != int(end["learner_player"]) or str(
            game["opponent"]
        ) != str(end["opponent"]):
            raise SystemExit(f"game {index} is not the search's: its seat or opponent differs")
        games.append(
            {
                "game": game,
                "setup": setup_of(deck, game, LIMIT, views, withhold),
                "answers": answers,
                "searched": searched[index],
                "digest": digest,
                "result": float(end["searched"]),
                "turns": int(end["searched_turns"]),
            }
        )
    return games


def prepared(
    pool: Any, networks: tuple[Any, Any], device: str, games: list[dict[str, Any]], stats: Counter
) -> None:
    """Each game's searched duel played again from its deal: by its recorded answers, or found
    anew (both seats at their first choice but at a decision searched, where its answer is
    given). At each decision searched: what the engine asked there (`asked`), checked to be the
    searching seat's with as many answers offered, and its first choice asked again. A game kept
    (`failed` None) where each check holds and its duel ends as the search's did."""
    model, held = networks
    for game in games:
        game.update(given=[], over=None, failed=None, asked={})
    first = pool.submit([game["setup"] for game in games])
    pool.begin(GROUP, ())
    while True:
        round_ = pool.finish(GROUP)
        for over in round_.finished:
            games[int(over["duel"]) - first]["over"] = over
        going = sum(game["over"] is None for game in games)
        if not going:
            break
        if not len(round_):
            raise SystemExit(f"{going} games played again neither ended nor asked")
        places = (round_.duel - first).tolist()
        players = round_.player.tolist()
        own, theirs = [], []
        for row, place in enumerate(places):
            game = games[place]
            mine = players[row] == int(game["game"]["learner_player"])
            if mine and (game["answers"] is None or len(game["given"]) in game["searched"]):
                own.append(row)
            elif not mine and game["answers"] is None:
                theirs.append(row)
        firsts = dict(zip(own, first_choices(model, round_.arrays, own, device).tolist()))
        firsts.update(zip(theirs, first_choices(held, round_.arrays, theirs, device).tolist()))
        chosen = np.zeros(len(round_), dtype=np.int64)
        for row, place in enumerate(places):
            game = games[place]
            step = len(game["given"])
            decision = game["searched"].get(step)
            if decision is not None:
                offered = int(round_.arrays["action_mask"][row].sum())
                if players[row] != int(game["game"]["learner_player"]) or offered != int(
                    decision["answers"]
                ):
                    game["failed"] = game["failed"] or "a decision searched not at its place"
                else:
                    game["asked"][step] = {
                        "engine_answer": int(round_.answer[row]),
                        "kind": int(round_.arrays["decision_kind"][row]),
                        "offered": offered,
                    }
                    stats["first choices asked again"] += 1
                    stats["alike"] += int(firsts[row] == int(decision["first"]))
            if game["answers"] is not None:
                if step < len(game["answers"]):
                    answer = game["answers"][step]
                else:
                    game["failed"] = game["failed"] or "past its recorded answers"
                    answer = 0
            elif decision is not None and step in game["asked"]:
                answer = int(decision["chosen"])
            else:
                answer = firsts[row]
            chosen[row] = answer
            game["given"].append(int(answer))
        pool.begin(GROUP, chosen.astype(np.uint32))
    for game in games:
        over, seat = game["over"], int(game["game"]["learner_player"])
        if game["failed"] is None:
            if over.get("failure") is not None:
                game["failed"] = "the engine stopped the duel"
            elif game["digest"] is not None and str(over["digest"]) != game["digest"]:
                game["failed"] = "not the recorded digest"
            elif game["answers"] is not None and len(game["given"]) != len(game["answers"]):
                game["failed"] = "not all its recorded answers given"
            elif result(over, seat) != game["result"] or int(over["turns"]) != game["turns"]:
                game["failed"] = "not the search's end"
            elif any(before not in game["asked"] for before in game["searched"]):
                game["failed"] = "a decision searched not come to"
        if game["answers"] is None:
            game["answers"] = game["given"]
        stats["games played again"] += 1
        if game["failed"] is not None:
            stats[f"game failed: {game['failed']}"] += 1


def played(
    pool: Any,
    networks: tuple[Any, Any],
    device: str,
    games: list[dict[str, Any]],
    windows: list[dict[str, Any]],
    way: str,
    draws: int,
    copies: int,
) -> Counter:
    """Every window's two answers played on in its duel's own world, the way WAY: kept in the
    window's `results`, each answer's results in the order of its plays."""
    model, held = networks
    others = (model, held) if way.startswith("held") else (model, model)
    drawn = way.endswith("drawn")
    worlds = list(range(draws)) if drawn else [ACTUAL]
    plan, tasks = [], []
    for window in windows:
        task = {
            "game": window["place"],
            "cut": window["before"],
            **games[window["place"]]["asked"][window["before"]],
            "results": {window["pass"]: {}, window["activate"]: {}},
        }
        for world in worlds:
            plan.append((task, window["pass"], world))
            plan.append((task, window["activate"], world))
        tasks.append((window, task))
    stats: Counter = Counter()
    play_in_place(pool, others, device, games, plan, stats, copies=copies, drawn=drawn)
    for window, task in tasks:
        window.setdefault("results", {})[way] = {
            name: [task["results"][window[name]].get(world) for world in worlds]
            for name in ("pass", "activate")
        }
    return stats


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, one_view

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    named = dict(given.split("=", 1) for given in args.network)
    out: dict[str, Any] = {
        "draws": args.draws,
        "bar": args.bar,
        "kept": args.kept,
        "searches": {},
        "windows": [],
        "seconds": {},
    }
    began = time.perf_counter()
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        for given in args.searches:
            label, path = given.split("=", 1)
            path = Path(path)
            found = json.loads(path.read_text())
            checkpoint = Path(named.get(label, found["checkpoint"]))
            checkpoint = checkpoint if checkpoint.is_absolute() else ROOT / checkpoint
            opponent = ROOT / found["opponent"]
            itself = (
                checkpoint.resolve() == opponent.resolve()
                or found["opponent"] == found["checkpoint"]
            )
            model = load_inference_model(checkpoint, device=args.device)[0].eval()
            held = model if itself else load_inference_model(opponent, device=args.device)[0].eval()
            one_view(model, held)
            windows = windows_of(label, found, args.bar, args.kept)
            if args.limit:
                windows = [
                    window
                    for role in ("mistake", "kept")
                    for window in [w for w in windows if w["role"] == role][: args.limit]
                ]
            wanted = sorted({window["game"] for window in windows})
            games = games_of(found, path, wanted, (model, held))
            place_of = {index: place for place, index in enumerate(wanted)}
            stats: dict[str, Any] = {}
            started = time.perf_counter()
            checks: Counter = Counter()
            prepared(pool, (model, held), args.device, games, checks)
            stats["prepared"] = dict(checks)
            out["seconds"][f"{label} prepared"] = time.perf_counter() - started
            live = []
            for window in windows:
                window["place"] = place_of[window["game"]]
                game = games[window["place"]]
                window["seat"] = int(game["game"]["learner_player"])
                window["own"] = (window["turn"] % 2 == 1) == (window["seat"] == 0)
                window["failed"] = game["failed"]
                if game["failed"] is None:
                    live.append(window)
            print(
                f"{label}: {sum(w['role'] == 'mistake' for w in windows)} mistakes and "
                f"{sum(w['role'] == 'kept' for w in windows)} kept windows in {len(games)} games, "
                f"{len(windows) - len(live)} in games that failed; checks {dict(checks)}",
                flush=True,
            )
            ways = WAYS[:2] if itself else WAYS
            for way in ways:
                started = time.perf_counter()
                stats[way] = dict(
                    played(
                        pool, (model, held), args.device, games, live, way, args.draws, args.copies
                    )
                )
                seconds = time.perf_counter() - started
                out["seconds"][f"{label} {way}"] = seconds
                print(f"{label}: {way} in {seconds:.0f} s, {stats[way]}", flush=True)
            for window in windows:
                window.pop("place", None)
            out["searches"][label] = {
                "search": str(path),
                "checkpoint": str(checkpoint),
                "opponent": str(opponent),
                "itself": itself,
                "recorded": records_path(path).exists(),
                "ways": list(ways),
                "stats": stats,
            }
            out["windows"].extend(windows)
    out["seconds"]["all"] = time.perf_counter() - began
    Path(args.to).parent.mkdir(parents=True, exist_ok=True)
    Path(args.to).write_text(json.dumps(out) + "\n")
    print(f"written {args.to} in {out['seconds']['all']:.0f} s", flush=True)


# The report.


def lead(window: dict[str, Any], way: str) -> float | None:
    """A window's lead the way WAY, in points: the activation's results less Pass's, a draw's two
    plays paired, those with both results."""
    results = (window.get("results") or {}).get(way)
    if results is None:
        return None
    pairs = [
        (a, p)
        for a, p in zip(results["activate"], results["pass"])
        if a is not None and p is not None
    ]
    if not pairs:
        return None
    return 100 * sum(a - p for a, p in pairs) / len(pairs)


def clustered(rows: list[tuple[Any, float]]) -> tuple[float, float, int, int]:
    """The mean of the values of ROWS (a cluster, a value) and its standard error, the values of a
    cluster (a search's game) not taken as apart: the mean, the error, the values, the clusters."""
    count = len(rows)
    if not count:
        return math.nan, math.nan, 0, 0
    centre = sum(value for _, value in rows) / count
    sums: dict[Any, float] = defaultdict(float)
    for cluster, value in rows:
        sums[cluster] += value - centre
    clusters = len(sums)
    if clusters < 2:
        return centre, math.inf, count, clusters
    variance = sum(s * s for s in sums.values()) / (count * count) * clusters / (clusters - 1)
    return centre, math.sqrt(variance), count, clusters


def measured(windows: list[dict[str, Any]], way: str) -> tuple[float, float, int, int]:
    rows = []
    for window in windows:
        value = lead(window, way)
        if value is not None:
            rows.append(((window["label"], window["game"]), value))
    return clustered(rows)


def errors(measure: tuple[float, float, int, int]) -> str:
    """A mean in its standard errors, as the reading counts them."""
    centre, error = measure[0], measure[1]
    if error > 0:
        return f"{centre / error:+.1f}"
    return "+inf" if centre > 0 else "-inf" if centre < 0 else "+0.0"


def told(name: str, windows: list[dict[str, Any]], ways: tuple[str, ...] = WAYS) -> str:
    cells = []
    for way in ways:
        centre, error, count, _ = measured(windows, way)
        cells.append(f"{'-':>19s}" if not count else f"{centre:+6.1f} ± {error:4.1f} ({count:3d})")
    return f"  {name:34s} " + "  ".join(cells)


def header(ways: tuple[str, ...] = WAYS) -> str:
    return f"  {'':34s} " + "  ".join(f"{way:>19s}" for way in ways)


def band_of(chance: float) -> str:
    edges = ("under 0.1%", "0.1% to 1%", "1% to 5%")
    for edge, name in zip(BANDS, edges):
        if chance < edge:
            return name
    return "5% or more"


def report(args: argparse.Namespace) -> None:
    outputs = [json.loads(Path(given).read_text()) for given in args.outputs]
    searches: dict[str, Any] = {}
    windows: list[dict[str, Any]] = []
    for output in outputs:
        searches.update(output["searches"])
        windows.extend(output["windows"])
    draws = {output["draws"] for output in outputs}
    print(f"searches: {', '.join(searches)}; draws {', '.join(map(str, sorted(draws)))}")
    print()
    print("CHECKS")
    for label, search in searches.items():
        prepared_ = search["stats"]["prepared"]
        mine = [w for w in windows if w["label"] == label]
        failed = Counter(w["failed"] for w in mine if w["failed"])
        print(
            f"  {label}: {'recorded' if search['recorded'] else 'found anew'}; "
            f"{sum(w['role'] == 'mistake' for w in mine)} mistakes, "
            f"{sum(w['role'] == 'kept' for w in mine)} kept; games played again "
            f"{prepared_.get('games played again', 0)}, windows in games that failed "
            f"{sum(failed.values())} {dict(failed) or ''}; first choice asked again alike "
            f"{prepared_.get('alike', 0)}/{prepared_.get('first choices asked again', 0)}"
        )
        for way in search["ways"]:
            stats = search["stats"][way]
            print(
                f"    {way}: {stats.get('branches', 0)} plays, failed {stats.get('failed', 0)}, "
                f"strayed {stats.get('strayed', 0)}, decisions {stats.get('decisions', 0)}"
            )
    live = [w for w in windows if not w["failed"]]
    held = [w for w in live if not searches[w["label"]]["itself"]]
    mistakes = [w for w in held if w["role"] == "mistake"]
    print()
    print("THE READING: the activation's lead over Pass at the large mistakes against the held")
    print("checkpoint, in points of winning chance (± the error, games as clusters; windows)")
    print(header())
    print(told("large mistakes", mistakes))
    lead_itself = measured(mistakes, "itself-drawn")
    lead_held = measured(mistakes, "held-first")
    if lead_itself[0] > 3 * lead_itself[1]:
        verdict = "A WRONG BELIEF IN ITS OWN PLAY"
    elif lead_itself[0] <= 2 * lead_itself[1]:
        if lead_held[0] > 3 * lead_held[1]:
            verdict = "THE HELD CHECKPOINT'S ALONE"
        else:
            verdict = "THE SEARCH'S ALONE"
    else:
        verdict = "WEAK"
    print(f"  itself-drawn {errors(lead_itself)} SE, held-first {errors(lead_held)} SE: {verdict}")
    print()
    print("Beside, without a mark")
    print(header())
    for label in searches:
        if not searches[label]["itself"]:
            print(told(label, [w for w in mistakes if w["label"] == label]))
    print(told("the seat's own turn", [w for w in mistakes if w["own"]]))
    print(told("the other's turn", [w for w in mistakes if not w["own"]]))
    for band in ("under 0.1%", "0.1% to 1%", "1% to 5%", "5% or more"):
        print(
            told(
                f"activation at {band}",
                [w for w in mistakes if band_of(w["activate_chance"]) == band],
            )
        )
    cards = Counter(w["card"] for w in mistakes)
    for card, _ in cards.most_common(8):
        print(told(card, [w for w in mistakes if w["card"] == card]))
    kept = [w for w in held if w["role"] == "kept"]
    print(told("kept windows (the search kept Pass)", kept))
    for label in searches:
        if not searches[label]["itself"]:
            print(told(f"  kept, {label}", [w for w in kept if w["label"] == label]))
    itself = [w for w in live if searches[w["label"]]["itself"]]
    if itself:
        print()
        print("The searches whose held checkpoint is the searching one")
        print(header(WAYS[:2]))
        print(told("large mistakes", [w for w in itself if w["role"] == "mistake"], WAYS[:2]))
        print(told("kept windows", [w for w in itself if w["role"] == "kept"], WAYS[:2]))
    print()
    judged = [100 * w["judged"] for w in mistakes]
    centre = measured(mistakes, "held-first")[0]
    if judged:
        print(
            f"  the lead judged in fresh worlds {sum(judged) / len(judged):+.1f} at the large mistakes; "
            f"held-first keeps {centre / (sum(judged) / len(judged)):.2f} of it"
        )
    for way in WAYS:
        values = [lead(w, way) for w in mistakes]
        values = [v for v in values if v is not None]
        if values:
            ahead = sum(v > 0 for v in values)
            even = sum(v == 0 for v in values)
            print(
                f"  {way}: the activation ahead at {100 * ahead / len(values):.1f}%, even at "
                f"{100 * even / len(values):.1f}%, behind at "
                f"{100 * (len(values) - ahead - even) / len(values):.1f}% of {len(values)}"
            )


# The follow-up among the tournament lists (fixed on 2026-12-18, before it ran): passing's cost
# among the lists against the suite's, the same network against itself in both. Taught by the
# lists where among them it is at most TAUGHT of the suite's, APART standard errors of their
# difference apart or more; not the lists' where it is NOT_THE_LISTS of it or more; partly
# between.
TAUGHT = 1 / 3
NOT_THE_LISTS = 2 / 3
APART = 2.0
# A chain window's departure by its first choice's kind and the answer taken's.
DEPARTURES = {("Pass", "Activate"): "passed", ("Activate", "Pass"): "activated"}


def chain_departures(found: dict[str, Any]) -> dict[str, Any]:
    """A search's departures at chain windows, each judged in fresh worlds: per game, in points,
    the judged leads of those that passed where the search activated (`passed`) and of those
    that activated where it passed (`activated`), summed, a game with none 0; how many of each,
    the judged leads of the activations passed by what they said, and the chain windows
    searched."""
    games = [int(game["index"]) for game in found["games"]]
    cost: dict[str, Counter] = {way: Counter() for way in DEPARTURES.values()}
    counts: Counter = Counter()
    cards: dict[str, list[float]] = defaultdict(list)
    windows = 0
    for decision in found["decisions"]:
        if decision["kind"] != "Chain":
            continue
        windows += 1
        judged = decision.get("judged") or {}
        if decision["chosen"] == decision["first"] or not judged.get("worlds"):
            continue
        kinds = {int(c["answer"]): c["kind"] for c in decision["candidates"]}
        way = DEPARTURES.get((kinds[int(decision["first"])], kinds[int(decision["chosen"])]))
        if way is None:
            continue
        points = 100 * float(judged["lead"])
        cost[way][int(decision["game"])] += points
        counts[way] += 1
        if way == "passed":
            cards[str(candidate(decision, decision["chosen"])["said"])].append(points)
    return {
        "games": len(games),
        "windows": windows,
        "counts": counts,
        "cards": cards,
        **{way: [float(cost[way][game]) for game in games] for way in cost},
    }


def among_reading(lists: tuple[float, float], suite: tuple[float, float]) -> tuple[str, float]:
    """Passing's cost among the lists against the suite's, each its mean a game and its error:
    the reading, and how many standard errors of their difference the two are apart."""
    (home, home_error), (away, away_error) = lists, suite
    error = math.hypot(home_error, away_error)
    apart = (away - home) / error if error > 0 else math.copysign(math.inf, away - home)
    if away <= 0:
        return "no cost on the suite", apart
    if home <= TAUGHT * away and apart >= APART:
        return "taught by the lists", apart
    if home >= NOT_THE_LISTS * away:
        return "not the lists'", apart
    return "partly", apart


def points_of(found: dict[str, Any], which: str) -> str:
    """The searching seat's points a game, plain or searched, of the games it has one."""
    values = [float(game[which]) for game in found["games"] if game.get(which) is not None]
    return f"{100 * sum(values) / len(values):.1f}" if values else "-"


def among(args: argparse.Namespace) -> None:
    """The follow-up among the tournament lists: for each network, passing's cost among the lists
    against the suite's, its reading by the marks fixed before it ran, and what is told beside."""
    readings = []
    for given in args.networks:
        label, _, paths = given.partition("=")
        lists_path, _, suite_path = paths.partition(",")
        if not lists_path or not suite_path:
            raise SystemExit(f"{given}: LABEL=AMONG_LISTS.json,ON_SUITE.json")
        lists_found = json.loads(Path(lists_path).read_text(encoding="utf8"))
        suite_found = json.loads(Path(suite_path).read_text(encoding="utf8"))
        if not lists_found.get("lists") or suite_found.get("lists") or not suite_found.get("suite"):
            raise SystemExit(f"{label}: the first search among lists, the second on a suite")
        searched = {Path(found[key]).resolve() for found in (lists_found, suite_found)
                    for key in ("checkpoint", "opponent")}  # fmt: skip
        if len(searched) != 1:
            raise SystemExit(f"{label}: both searches of one network, against itself")
        home, away = chain_departures(lists_found), chain_departures(suite_found)
        cost = centre_and_error(home["passed"]), centre_and_error(away["passed"])
        reading, apart = among_reading(*cost)
        readings.append(reading)
        print(
            f"{label}: among the lists {home['games']} games, on the suite {away['games']},"
            " the network against itself"
        )
        print(
            f"  passing's cost, points a game: among the lists {cost[0][0]:.2f} ± {cost[0][1]:.2f},"
            f" on the suite {cost[1][0]:.2f} ± {cost[1][1]:.2f}"
            f" ({cost[0][0] / cost[1][0] if cost[1][0] else math.nan:.2f} of it,"
            f" {apart:.1f} standard errors apart): {reading}"
        )
        for way, said in (("passed", "passed where the search activated"),
                          ("activated", "activated where the search passed")):  # fmt: skip
            line = []
            for name, found in (("lists", home), ("suite", away)):
                count, total = found["counts"][way], sum(found[way])
                each = total / count if count else 0.0
                line.append(
                    f"{name} {total / found['games']:.2f} ({count / found['games']:.3f} a game,"
                    f" {each:.1f} each)"
                )
            print(f"  {said}, points a game: " + "; ".join(line))
        print(
            "  chain windows searched a game: "
            f"lists {home['windows'] / home['games']:.1f}, suite {away['windows'] / away['games']:.1f}"
        )
        print(
            "  the network's points, plain and searched: "
            f"lists {points_of(lists_found, 'plain')} and {points_of(lists_found, 'searched')}, "
            f"suite {points_of(suite_found, 'plain')} and {points_of(suite_found, 'searched')}"
        )
        most = sorted(home["cards"].items(), key=lambda item: -sum(item[1]))[: args.cards]
        if most:
            print("  passed most among the lists (departures, their points):")
            for said, leads in most:
                print(f"    {said:56s} {len(leads):4d} {sum(leads):8.1f}")
    print(f"the answer: {readings[0] if len(set(readings)) == 1 else 'split'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    playing = sub.add_parser("play")
    playing.add_argument("searches", nargs="+", help="LABEL=SEARCH.json")
    playing.add_argument("--to", required=True)
    playing.add_argument("--network", action="append", default=[], help="LABEL=CHECKPOINT")
    playing.add_argument("--draws", type=int, default=16)
    playing.add_argument("--kept", type=int, default=30)
    playing.add_argument("--bar", type=float, default=10.0)
    playing.add_argument(
        "--limit",
        type=int,
        default=0,
        help="the first windows of each role of each search, a trial",
    )
    playing.add_argument("--copies", type=int, default=COPIES)
    playing.add_argument("--threads", type=int, default=6)
    playing.add_argument("--slots", type=int, default=256)
    playing.add_argument("--device", default="cpu")
    reporting = sub.add_parser("report")
    reporting.add_argument("outputs", nargs="+")
    reading = sub.add_parser("among")
    reading.add_argument("networks", nargs="+", help="LABEL=AMONG_LISTS.json,ON_SUITE.json")
    reading.add_argument("--cards", type=int, default=12, help="the cards passed most told")
    args = parser.parse_args()
    {"play": play, "report": report, "among": among}[args.command](args)


if __name__ == "__main__":
    main()

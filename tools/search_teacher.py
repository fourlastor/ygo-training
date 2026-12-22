"""The search as a teacher: its gate (experiments/2026-11-30-search-teacher-gate.md).

    .venv/bin/python tools/search_teacher.py labels SEARCH.json OUT [--threads 24] \\
        [--slots 256] [--device cuda]
    .venv/bin/python tools/search_teacher.py fit OUT CHECKPOINT FITTED.pt [--rate 1e-4] \\
        [--minibatch 256] [--epochs 200] [--until 0.9] [--seed 2012] [--device cuda]
    .venv/bin/python tools/search_teacher.py read OUT FITTED.pt --unfitted CHECKPOINT
    .venv/bin/python tools/search_teacher.py played SEARCH.json FITTED_MEASURE.json \\
        UNFITTED_MEASURE.json --fitted FITTED.pt --unfitted CHECKPOINT \\
        --start BATCH_SEVEN --clusters CLUSTERS

`labels` plays each game of a network search (`tools/network_search.py play`, its SEARCH.json)
anew as the search played it: the searched checkpoint in the learner's seat and the held one in
the other, both at their first choice, and at each decision the search searched, in order, the
answer the search took. Each such decision is checked against the record, its first choice,
its number of answers, its kind and its turn, and each game's end against the searched game's;
a game that departs from the record is left out and counted. Every searched decision of the
games kept is written to OUT/labels.jsonl.gz with the view it was packed from: its game's place
among the search's games and the half that place falls in (even or odd), the first choice, the
answer taken, whether the search left the first choice, the chance the network gave the answer
taken, and the lead the fresh worlds judged it by. A sample of the views is packed again by the
library and the checkpoint's first choice over it checked against the record's.

`fit` fits CHECKPOINT to the answers the search took at every searched decision of the even
half, left and kept alike: cross-entropy on the policy's scores alone, Adam at RATE with the
recipe's clipping of the gradient's norm at 1, minibatches of MINIBATCH decisions in an order
shuffled from SEED, until the first epoch at whose end UNTIL of the even half's left decisions
have the search's answer as the first choice, or EPOCHS. Copies of a card where they lie alike
count as one answer (`edopro_review.alike`), as the search counts them. Each epoch's shares on
the even half are kept beside the checkpoint (FITTED.pt.log.json).

`read` tells, on each half, of the fitted checkpoint's first choices:
- H: of the decisions where the search left the first choice, the share where the fitted
  checkpoint's first choice is the search's answer;
- C: of those, the share where it is another answer, neither the search's nor the first choice;
- D: of the decisions where the search kept the first choice, the share where the fitted
  checkpoint's first choice is another;
each with its standard error; H by the chance the network gave the search's answer, by the kind
of decision, and by whether the fresh worlds judged the answer ahead; and the chance the fitted
and the unfitted checkpoints give the search's answer where it was taken. Then the record's
rules on H, C and D (the 960's decide). OUT/read-FITTED.json keeps it all.

`played` reads the fitted checkpoint's measure on its deck's suite against batch seven
(`evaluate-suite`, the deals of the unfitted checkpoint's measure) beside the unfitted one's,
paired by opponent: its lead against the decks met each cluster alike, against those whose
search game fell in the odd half and in the even half, and against the decks held out each deck
alike (`tools/deck_clusters.py gain`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from network_search import (
    SEARCHED,
    candidates,
    first_choices,
    result,
    scores_of,
    searchable,
    setup_of,
)

from ygo_training.edopro_review import alike

# The pool's group the games are played in: the first of two, as the network search's pool had
# them when the searches this tool reads were made, the same slots of a thread its games had.
GAMES = 0
# The chances the search's answer is told by, as the search's report tells them.
BUCKETS = (0.01, 0.05, 0.2, 0.5)
# How many of the views are packed again to check them against the record.
CHECKED = 2048
# Decisions packed at once where nothing is learned.
CHUNK = 512


def half_of(place: int) -> str:
    """The half a game's place among the search's games falls in: the even half is fitted,
    the odd half held out."""
    return "even" if place % 2 == 0 else "odd"


def bucket_of(chance: float) -> str:
    for edge in BUCKETS:
        if chance < edge:
            return f"under {edge:g}"
    return f"{BUCKETS[-1]:g} or more"


def outcome(view: dict[str, Any], first: int, chosen: int, now: int) -> str:
    """What a checkpoint whose first choice is `now` does at a searched decision whose first
    choice was `first` and whose answer taken was `chosen`: at a left decision, `search` (H),
    `other` (C) or `first`; at a kept one, `kept` or `moved` (D). Copies alike count as one."""
    if chosen != first:
        if alike(view, now, chosen):
            return "search"
        if alike(view, now, first):
            return "first"
        return "other"
    return "kept" if alike(view, now, first) else "moved"


def share(count: int, total: int) -> tuple[float, float]:
    """A share and its binomial standard error."""
    if not total:
        return math.nan, math.nan
    value = count / total
    return value, math.sqrt(value * (1 - value) / total)


def shares(outcomes: list[str]) -> dict[str, Any]:
    """H, C and D of a set of decisions' outcomes, with their standard errors, and the
    standard errors of H less C (the same decisions) and of H less D (two sets)."""
    left = [o for o in outcomes if o in ("search", "other", "first")]
    kept = [o for o in outcomes if o in ("kept", "moved")]
    h = share(left.count("search"), len(left))
    c = share(left.count("other"), len(left))
    d = share(kept.count("moved"), len(kept))
    n = len(left)
    gap_c = math.sqrt(max(h[0] + c[0] - (h[0] - c[0]) ** 2, 0.0) / n) if n else math.nan
    gap_d = math.sqrt(h[1] ** 2 + d[1] ** 2) if n and kept else math.nan
    return {
        "left": n,
        "kept": len(kept),
        "H": h,
        "C": c,
        "D": d,
        "H-C": (h[0] - c[0], gap_c),
        "H-D": (h[0] - d[0], gap_d),
    }


def stopped(left_outcomes: list[str], until: float) -> bool:
    """The fit's stop: at least `until` of the fitted half's left decisions have the search's
    answer as their first choice."""
    if not left_outcomes:
        return True
    return left_outcomes.count("search") / len(left_outcomes) >= until


def rules(read: dict[str, Any]) -> str:
    """The record's rules on H, C and D of the odd half (the played part is `played`'s)."""
    h, c_gap, d_gap = read["H"][0], read["H-C"], read["H-D"]
    over_c = c_gap[0] >= 2 * c_gap[1]
    over_d = d_gap[0] >= 2 * d_gap[1]
    if h >= 0.10 and over_c and over_d:
        return (
            "H, C and D meet a teacher worth designing (if the fitted checkpoint is not "
            "behind in play)"
        )
    if h < 0.05 or not over_c or not over_d:
        return "not a teacher"
    return "not decided"


# The labels.


def resolved(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def labels(args: argparse.Namespace) -> None:
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import Environment
    from ygo_training.evaluation_suite import load_evaluation_suite
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool, views_of

    found = json.loads(args.search.read_text(encoding="utf8"))
    device = args.device
    model = load_inference_model(resolved(found["checkpoint"]), device=device)[0].eval()
    held = load_inference_model(resolved(found["opponent"]), device=device)[0].eval()
    suite = load_evaluation_suite(resolved(found["suite"]))
    names = [str(case["name"]) for case in suite["cases"]]
    place_of_case = names.index(found["case"])
    case = suite["cases"][place_of_case]
    learner = str(case["learner"])
    opponents = [deck.strip() for deck in str(case["opponent"]).split(",") if deck.strip()]
    each = int(case["games"])
    seed = int(found["seed"]) + int(case.get("seed_index", place_of_case)) * 10_000_000
    per_opponent = int(found["per_opponent"])
    games = [
        {**game, "other": "checkpoint"}
        for game in evaluation_assignments(opponents, each, seed)
        if (int(game["index"]) % each - int(game["index"]) // each) % each < per_opponent
    ]
    searched_games = found["games"]
    if [int(game["index"]) for game in games] != [int(game["index"]) for game in searched_games]:
        raise SystemExit("the suite's games are not the search's")
    recorded: dict[int, deque[dict[str, Any]]] = defaultdict(deque)
    for decision in found["decisions"]:
        recorded[int(decision["game"])].append(decision)
    count, most = int(found["candidates"]), found.get("most")
    limit = int(args.limit)

    started = time.perf_counter()
    views = views_of(model, held)
    played = [
        {"game": game, "setup": setup_of(learner, game, limit, views), "over": None}
        for game in games
    ]
    searched_in = [0] * len(played)
    departed: dict[int, str] = {}
    kept: list[list[dict[str, Any]]] = [[] for _ in played]
    with DuelPool(ROOT, threads=args.threads, slots=args.slots, groups=2) as pool:
        first = pool.submit([game["setup"] for game in played], show=True)
        pool.begin(GAMES, ())
        round_ = pool.finish(GAMES)
        while True:
            for over in round_.finished:
                played[int(over["duel"]) - first]["over"] = over
            if all(game["over"] is not None for game in played):
                break
            if not len(round_):
                raise SystemExit("games neither ended nor asked")
            places = (round_.duel - first).tolist()
            players = round_.player.tolist()
            own = np.array(
                [
                    row
                    for row, place in enumerate(places)
                    if players[row] == int(played[place]["game"]["learner_player"])
                ],
                dtype=np.int64,
            )
            theirs = np.setdiff1d(np.arange(len(round_)), own)
            chosen = np.zeros(len(round_), dtype=np.int64)
            chosen[theirs] = first_choices(held, round_.arrays, theirs, device)
            if len(own):
                scores = scores_of(model, round_.arrays, own, device)
                chosen[own] = scores.argmax(-1)
                for position, row in enumerate(own.tolist()):
                    place = places[row]
                    view = round_.views[row]
                    kind = int(round_.arrays["decision_kind"][row])
                    if most is not None and searched_in[place] >= int(most):
                        continue
                    if not searchable(view, kind):
                        continue
                    if len(candidates(view, scores[position], count)) < 2:
                        continue
                    searched_in[place] += 1
                    if place in departed:
                        continue
                    index = int(played[place]["game"]["index"])
                    queue = recorded[index]
                    told = queue.popleft() if queue else None
                    why = departure(told, view, kind, int(chosen[row]))
                    if why is not None:
                        departed[place] = why
                        continue
                    chosen[row] = int(told["chosen"])
                    kept[place].append(label_of(told, view, place, played[place]["game"]))
            pool.begin(GAMES, chosen.astype(np.uint32))
            round_ = pool.finish(GAMES)
    for place, game in enumerate(played):
        if place in departed:
            continue
        index = int(game["game"]["index"])
        if recorded[index]:
            departed[place] = f"{len(recorded[index])} searched decisions left over"
            continue
        searched = searched_games[place]
        seat = int(game["game"]["learner_player"])
        if result(game["over"], seat) != searched["searched"] or int(game["over"]["turns"]) != int(
            searched["searched_turns"]
        ):
            departed[place] = "it ends otherwise than the searched game"
    seconds = time.perf_counter() - started

    rows = [row for place, made in enumerate(kept) if place not in departed for row in made]
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out / "labels.jsonl.gz", "wt", encoding="utf8") as written:
        for row in rows:
            written.write(json.dumps(row) + "\n")

    # A sample of the views packed again by the library: the checkpoint's first choice over it
    # is the record's where fitting from the views gives the network what the search showed it.
    rng = np.random.default_rng(int(args.seed))
    sample = sorted(rng.choice(len(rows), size=min(CHECKED, len(rows)), replace=False).tolist())
    agreeing = 0
    with Environment(ROOT) as environment:
        for start in range(0, len(sample), CHUNK):
            part = [rows[i] for i in sample[start : start + CHUNK]]
            firsts = first_of(model, environment, [row["view"] for row in part], device)
            agreeing += sum(
                int(now) == int(row["first"]) for now, row in zip(firsts, part, strict=True)
            )
    summary = {
        "search": str(args.search),
        "checkpoint": found["checkpoint"],
        "opponent": found["opponent"],
        "view": views[0],
        "games": len(played),
        "departed": {str(place): why for place, why in sorted(departed.items())},
        "decisions": len(rows),
        "left": sum(row["left"] for row in rows),
        "by_half": {
            half: {
                "decisions": sum(row["half"] == half for row in rows),
                "left": sum(row["left"] and row["half"] == half for row in rows),
            }
            for half in ("even", "odd")
        },
        "checked": len(sample),
        "checked_agreeing": agreeing,
        "seconds": seconds,
    }
    (args.out / "labels.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=1))


def departure(
    told: dict[str, Any] | None, view: dict[str, Any], kind: int, first: int
) -> str | None:
    """Why a searched decision played again is not the record's, or None where it is."""
    if told is None:
        return "a searched decision the record does not hold"
    if SEARCHED[kind] != told["kind"]:
        return f"a {SEARCHED[kind]} decision where the record has a {told['kind']} one"
    if len(view["choices"]) != int(told["answers"]):
        return f"{len(view['choices'])} answers where the record has {told['answers']}"
    if int(view["turn"]) != int(told["turn"]):
        return f"turn {view['turn']} where the record has {told['turn']}"
    if first != int(told["first"]):
        return f"first choice {first} where the record has {told['first']}"
    return None


def label_of(
    told: dict[str, Any], view: dict[str, Any], place: int, game: dict[str, Any]
) -> dict[str, Any]:
    chances = {int(c["answer"]): float(c["chance"]) for c in told["candidates"]}
    first, chosen = int(told["first"]), int(told["chosen"])
    return {
        "place": place,
        "game": int(game["index"]),
        "opponent": str(game["opponent"]),
        "half": half_of(place),
        "turn": int(told["turn"]),
        "kind": str(told["kind"]),
        "answers": int(told["answers"]),
        "first": first,
        "chosen": chosen,
        "left": chosen != first,
        "chance": chances.get(chosen, math.nan),
        "first_chance": chances.get(first, math.nan),
        "judged": told.get("judged"),
        "view": view,
    }


def shown_as_labelled(labels: Path, *networks: Any) -> None:
    """Refuses networks not trained on the view the labels' decisions were shown in, the searched
    network's (`pool.view_of`): what a pilot is, where the labels do not say."""
    from ygo_training.pool import one_view

    view = json.loads((labels / "labels.json").read_text(encoding="utf8")).get("view", "shown")
    if one_view(*networks) != view:
        raise SystemExit(f"{labels} holds decisions shown as {view!r}, not {one_view(*networks)!r}")


def loaded(out: Path) -> list[dict[str, Any]]:
    with gzip.open(out / "labels.jsonl.gz", "rt", encoding="utf8") as read:
        return [json.loads(line) for line in read]


def first_of(model: Any, environment: Any, views: list[dict[str, Any]], device: str) -> list[int]:
    """The checkpoint's first choices at `views`, packed by the library."""
    return [int(i) for i in scores_and_chances(model, environment, views, device)[0]]


def scores_and_chances(
    model: Any, environment: Any, views: list[dict[str, Any]], device: str
) -> tuple[np.ndarray, list[np.ndarray]]:
    """The first choices of `views` and each one's chances over its answers."""
    import torch

    from ygo_training import apart

    with torch.no_grad():
        logits, _ = apart.answered(model, environment.batch(views), device)
        chances = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    firsts = logits.float().argmax(-1).cpu().numpy()
    return firsts, [chances[row, : len(view["choices"])] for row, view in enumerate(views)]


# The fit.


def fit(args: argparse.Namespace) -> None:
    import torch

    from ygo_training import apart
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import Environment

    torch.manual_seed(int(args.seed))
    rows = [row for row in loaded(args.labels) if row["half"] == "even"]
    # The model has nothing that differs between training and play but the history's LSTM,
    # whose backward the card computes only in training mode; it is told so as the trainer's
    # updates tell it, and read in play's.
    model, _ = load_inference_model(args.checkpoint, device=args.device)
    shown_as_labelled(args.labels, model)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.rate))
    rng = np.random.default_rng(int(args.seed))
    log: list[dict[str, Any]] = []
    started = time.perf_counter()
    with Environment(ROOT) as environment:
        firsts = all_firsts(model, environment, rows, args.device)
        log.append({"epoch": 0, **told_of(rows, firsts), "seconds": 0.0})
        print(said(log[-1]), flush=True)
        for epoch in range(1, int(args.epochs) + 1):
            order = rng.permutation(len(rows))
            losses = []
            model.train()
            for start in range(0, len(rows), int(args.minibatch)):
                batch = [rows[i] for i in order[start : start + int(args.minibatch)]]
                logits, _ = apart.answered(
                    model, environment.batch([row["view"] for row in batch]), args.device
                )
                targets = torch.tensor([int(row["chosen"]) for row in batch], device=logits.device)
                loss = torch.nn.functional.cross_entropy(logits.float(), targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            firsts = all_firsts(model, environment, rows, args.device)
            log.append(
                {
                    "epoch": epoch,
                    "loss": sum(losses) / len(losses),
                    **told_of(rows, firsts),
                    "seconds": time.perf_counter() - started,
                }
            )
            print(said(log[-1]), flush=True)
            left = [
                outcome(row["view"], row["first"], row["chosen"], now)
                for row, now in zip(rows, firsts, strict=True)
                if row["left"]
            ]
            if stopped(left, float(args.until)):
                break
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    payload["model"] = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    args.fitted.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.fitted)
    Path(f"{args.fitted}.log.json").write_text(
        json.dumps(
            {
                "labels": str(args.labels),
                "checkpoint": str(args.checkpoint),
                "rate": float(args.rate),
                "minibatch": int(args.minibatch),
                "epochs": int(args.epochs),
                "until": float(args.until),
                "seed": int(args.seed),
                "decisions": len(rows),
                "log": log,
            },
            indent=1,
        )
        + "\n",
        encoding="utf8",
    )


def all_firsts(model: Any, environment: Any, rows: list[dict[str, Any]], device: str) -> list[int]:
    firsts: list[int] = []
    for start in range(0, len(rows), CHUNK):
        firsts += first_of(
            model, environment, [row["view"] for row in rows[start : start + CHUNK]], device
        )
    return firsts


def told_of(rows: list[dict[str, Any]], firsts: list[int]) -> dict[str, Any]:
    outcomes = [
        outcome(row["view"], row["first"], row["chosen"], now)
        for row, now in zip(rows, firsts, strict=True)
    ]
    found = shares(outcomes)
    return {key: found[key] for key in ("left", "kept", "H", "C", "D")}


def said(entry: dict[str, Any]) -> str:
    loss = f" loss {entry['loss']:.4f}" if "loss" in entry else ""
    return (
        f"epoch {entry['epoch']}{loss}: H {entry['H'][0]:.3f} C {entry['C'][0]:.3f} "
        f"D {entry['D'][0]:.4f} ({entry['seconds']:.0f} s)"
    )


# The reading.


def read(args: argparse.Namespace) -> None:
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import Environment

    rows = loaded(args.labels)
    fitted = load_inference_model(args.fitted, device=args.device)[0].eval()
    unfitted = load_inference_model(args.unfitted, device=args.device)[0].eval()
    shown_as_labelled(args.labels, fitted, unfitted)
    now: list[int] = []
    fitted_chance: list[float] = []
    before: list[int] = []
    unfitted_chance: list[float] = []
    with Environment(ROOT) as environment:
        for start in range(0, len(rows), CHUNK):
            part = rows[start : start + CHUNK]
            views = [row["view"] for row in part]
            for network, firsts_out, chances_out in (
                (fitted, now, fitted_chance),
                (unfitted, before, unfitted_chance),
            ):
                firsts, chances = scores_and_chances(network, environment, views, args.device)
                firsts_out += [int(i) for i in firsts]
                chances_out += [
                    searched_chance(row["view"], row["chosen"], chance)
                    for row, chance in zip(part, chances, strict=True)
                ]
    result_ = {
        "labels": str(args.labels),
        "fitted": str(args.fitted),
        "unfitted": str(args.unfitted),
        "unfitted_agreeing": sum(
            int(b) == int(row["first"]) for b, row in zip(before, rows, strict=True)
        ),
        "decisions": len(rows),
        "halves": {},
    }
    for half in ("odd", "even"):
        chosen = [i for i, row in enumerate(rows) if row["half"] == half]
        outcomes = {
            i: outcome(rows[i]["view"], rows[i]["first"], rows[i]["chosen"], now[i]) for i in chosen
        }
        told = shares(list(outcomes.values()))
        left = [i for i in chosen if rows[i]["left"]]

        def h_of(group: list[int], outcomes: dict[int, str] = outcomes) -> dict[str, Any]:
            return {
                "left": len(group),
                "H": share(sum(outcomes[i] == "search" for i in group), len(group)),
            }

        by_bucket: dict[str, list[int]] = defaultdict(list)
        by_kind: dict[str, list[int]] = defaultdict(list)
        by_judged: dict[str, list[int]] = defaultdict(list)
        for i in left:
            by_bucket[bucket_of(rows[i]["chance"])].append(i)
            by_kind[rows[i]["kind"]].append(i)
            judged = rows[i]["judged"]
            ahead = judged is not None and float(judged["lead"]) > 0
            by_judged["judged ahead" if ahead else "judged not ahead"].append(i)
        told["by_chance"] = {key: h_of(group) for key, group in sorted(by_bucket.items())}
        told["by_kind"] = {key: h_of(group) for key, group in sorted(by_kind.items())}
        told["by_judged"] = {key: h_of(group) for key, group in sorted(by_judged.items())}
        told["chance_of_search_answer"] = {
            "fitted": float(np.mean([fitted_chance[i] for i in left])) if left else math.nan,
            "unfitted": float(np.mean([unfitted_chance[i] for i in left])) if left else math.nan,
        }
        told["rules"] = rules(told) if half == "odd" else None
        result_["halves"][half] = told
    name = Path(args.fitted).stem
    (args.labels / f"read-{name}.json").write_text(json.dumps(result_, indent=1) + "\n")
    text = shown(result_)
    (args.labels / f"read-{name}.txt").write_text(text + "\n")
    print(text)


def searched_chance(view: dict[str, Any], chosen: int, chances: np.ndarray) -> float:
    """The chance a checkpoint gives the search's answer, its copies alike counted with it."""
    return float(sum(chances[a] for a in range(len(chances)) if alike(view, a, chosen)))


def shown(found: dict[str, Any]) -> str:
    def p(pair: Any) -> str:
        return f"{pair[0] * 100:.1f}% ± {pair[1] * 100:.1f}"

    lines = [
        (
            f"{found['fitted']} read on {found['labels']} ({found['decisions']} searched "
            "decisions; the unfitted checkpoint's first choice is the record's at "
            f"{found['unfitted_agreeing']})"
        )
    ]
    for half, told in found["halves"].items():
        lines.append(
            f"  {half} half{' (held out)' if half == 'odd' else ' (fitted)'}: "
            f"{told['left']} decisions left, {told['kept']} kept"
        )
        lines.append(f"    H {p(told['H'])}, C {p(told['C'])}, D {p(told['D'])}")
        lines.append(f"    H less C {p(told['H-C'])}, H less D {p(told['H-D'])}")
        for name, key in (("chance", "by_chance"), ("kind", "by_kind"), ("judged", "by_judged")):
            parts = [f"{k} {p(v['H'])} ({v['left']})" for k, v in told[key].items()]
            lines.append(f"    H by {name}: " + "; ".join(parts))
        chances = told["chance_of_search_answer"]
        lines.append(
            f"    chance of the search's answer where it was taken: fitted "
            f"{chances['fitted'] * 100:.1f}%, unfitted {chances['unfitted'] * 100:.1f}%"
        )
        if told["rules"]:
            lines.append(f"    by the record's rules: {told['rules']}")
    return "\n".join(lines)


# The played measure.


def played(args: argparse.Namespace) -> None:
    from deck_clusters import gain
    from pairing_exploiters_breadth import measure

    found = json.loads(args.clusters.read_text(encoding="utf8"))
    clusters, held = found["clusters"], set(found["held"])
    search = json.loads(args.search.read_text(encoding="utf8"))
    odd = {str(game["opponent"]) for place, game in enumerate(search["games"]) if place % 2}
    deals, ours = measure(args.fitted_measure, args.fitted.resolve(), args.start.resolve())
    dealt, theirs = measure(args.unfitted_measure, args.unfitted.resolve(), args.start.resolve())
    if deals != dealt:
        raise SystemExit(f"the measures' deals differ: {deals} and {dealt}")
    met = [o for o in theirs if o not in held]
    groups = {
        "the decks met, each cluster alike": (met, True),
        "the odd half's decks, each cluster alike": ([o for o in met if o in odd], True),
        "the even half's decks, each cluster alike": ([o for o in met if o not in odd], True),
        "the decks held out, each deck alike": ([o for o in theirs if o in held], False),
    }
    told = {
        name: gain(ours, theirs, clusters, group, alike_)
        for name, (group, alike_) in groups.items()
    }
    lines = [
        f"{args.fitted} over {args.unfitted}, paired by opponent on the same deals, in points:"
    ]
    for name, (value, error) in told.items():
        lines.append(f"  {name}: {value * 100:+.2f} ± {error * 100:.2f}")
    value, error = told["the decks met, each cluster alike"]
    behind = value + 2 * error < 0
    lines.append(
        f"  behind the unfitted checkpoint by two standard errors: {'yes' if behind else 'no'}"
    )
    text = "\n".join(lines)
    out = args.fitted_measure.with_suffix(".played.txt")
    out.write_text(text + "\n")
    Path(f"{out}.json").write_text(
        json.dumps({name: list(pair) for name, pair in told.items()} | {"behind": behind}) + "\n"
    )
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    labelling = commands.add_parser("labels")
    labelling.add_argument("search", type=Path)
    labelling.add_argument("out", type=Path)
    labelling.add_argument("--threads", type=int, default=24)
    labelling.add_argument("--slots", type=int, default=256)
    labelling.add_argument("--limit", type=int, default=4096)
    labelling.add_argument("--seed", type=int, default=2012)
    labelling.add_argument("--device", default="cuda")
    fitting = commands.add_parser("fit")
    fitting.add_argument("labels", type=Path)
    fitting.add_argument("checkpoint", type=Path)
    fitting.add_argument("fitted", type=Path)
    fitting.add_argument("--rate", type=float, default=1e-4)
    fitting.add_argument("--minibatch", type=int, default=256)
    fitting.add_argument("--epochs", type=int, default=200)
    fitting.add_argument("--until", type=float, default=0.9)
    fitting.add_argument("--seed", type=int, default=2012)
    fitting.add_argument("--device", default="cuda")
    reading = commands.add_parser("read")
    reading.add_argument("labels", type=Path)
    reading.add_argument("fitted", type=Path)
    reading.add_argument("--unfitted", type=Path, required=True)
    reading.add_argument("--device", default="cuda")
    playing = commands.add_parser("played")
    playing.add_argument("search", type=Path)
    playing.add_argument("fitted_measure", type=Path)
    playing.add_argument("unfitted_measure", type=Path)
    playing.add_argument("--fitted", type=Path, required=True)
    playing.add_argument("--unfitted", type=Path, required=True)
    playing.add_argument("--start", type=Path, required=True)
    playing.add_argument("--clusters", type=Path, required=True)
    args = parser.parse_args()
    {"labels": labels, "fit": fit, "read": read, "played": played}[args.command](args)


if __name__ == "__main__":
    main()

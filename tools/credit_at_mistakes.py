"""Does PPO's own credit point at the search's answers?
(experiments/2026-12-23-credit-at-the-mistakes.md, its readings fixed before it was built.)

At the decisions a network search calls large mistakes (`mistake`: its answer judged BAR points or
more ahead of the network's first choice in fresh worlds; tools/network_search.py), and beside them
at KEPT of the decisions where it kept the first choice (`kept`: the likeliest other candidate in
the place of the search's answer), the network plays on as its training plays: at both seats, every
answer drawn from its chances, in the duel's own world. DRAWS times each: the search's answer given,
the first choice given, and the network's own draw given, the same draws after each
(`in_place.draw_seed`).

Of each play are kept what the network's value says at the first decision of each later transaction
of the seat, and how the duel ended. The trainer's advantage is made of these alone
(`prepare_samples` in ygo_training/optimization.py): with λ, an answer's return is the mean of the
values k transactions on, weighing (1 - λ)λ^(k-1), with the duel's reward for what is left
(`returned`), and its advantage that return less the value at the decision. `report` tells how far
the search's answer is ahead of the first choice in what the duels came to (λ 1) and in what PPO is
told of them (the trainer's λ), and reads the two by the marks fixed beforehand (`reading`).

Each searched duel is played again by its recorded answers, both seats shown what the searching
network was trained on: a pilot places a seat's cards by what the seat is shown, so where the other
seat was shown less in the search the duel may be another, and is left out where it does not come
to the recorded digest.

    .venv/bin/python tools/credit_at_mistakes.py play LABEL=SEARCH.json [LABEL=SEARCH.json ...] \\
        --to OUT.json [--draws 16] [--kept 200] [--bar 10] [--threads 6] [--slots 256] \\
        [--device cpu]
    .venv/bin/python tools/credit_at_mistakes.py report OUT.json [OUT.json ...]

Another network than the searched one plays on where its checkpoint is given behind the search,
LABEL=SEARCH.json@CHECKPOINT: an earlier or a later one of the same run, at the decisions the
searched one's search picked (experiments/2026-12-23-credit-along-the-run.md). `along` reads such
networks in the order they were given: what the credit said while the run moved toward its mistakes,
and whether the odds of the two answers moved as it said (`pull`).

    .venv/bin/python tools/credit_at_mistakes.py along OUT.json [OUT.json ...] --searched LABEL
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from in_place import COPIES, GROUP, draw_seed, play_in_place
from network_search import judged_leads, scores_and_values_of
from pass_or_activate import clustered, games_of

# The seed the kept decisions are drawn with, a search's label mixed in.
SEED = 20261223
# The step of a draw's stream the decision's own answer is drawn by, before any a play comes to.
AT_THE_DECISION = 1 << 20
# The λ of the trainer's advantages, and those told beside it.
TRAINED = 0.95
LAMBDAS = (0.0, 0.5, 0.8, 0.9, TRAINED, 0.98, 1.0)
# How many of the seat's transactions on the head's lead is told.
AHEAD = (1, 2, 3, 5, 10, 20)
# The bands of the search's answer's chance, and of the lead judged in points.
BANDS = (0.001, 0.01, 0.05)
JUDGED = 20.0
# The recipe's entropy bonus, on advantages divided by their spread.
ENTROPY = 0.03
KINDS = {
    "Idle": "the Main Phase",
    "Chain": "chain windows",
    "Battle": "the Battle Phase",
    "YesNo": "yes or no",
}


def reward(result: float) -> float:
    """A duel's end as the trainer rewards it (ygo_training/rewards.py): RESULT the seat's, 1 won, 0
    lost and a half drawn."""
    from ygo_training.rewards import terminal_outcome_reward

    return terminal_outcome_reward({1.0: 0, 0.0: 1}.get(float(result)), 0)


def returned(values: list[float], end: float, lam: float) -> float:
    """The return the trainer's advantage of an answer is made of, less the value at the decision:
    VALUES what the head says at the first decision of each later transaction of the seat, END the
    duel's reward."""
    total, left = 0.0, 1.0
    for value in values:
        total += left * (1.0 - lam) * value
        left *= lam
    return total + left * end


def ahead(values: list[float], end: float, count: int) -> float:
    """What the head says COUNT of the seat's transactions on, or the duel's reward where it ended
    before."""
    return values[count - 1] if len(values) >= count else end


def points(value: float) -> float:
    """A difference of rewards, or of the values that stand for them, in points of the seat's chance
    to win."""
    return 50.0 * value


# The plays.


def parsed(given: str) -> tuple[str, Path, Path | None]:
    """A search as it is given, LABEL=SEARCH.json, and the network that plays on where it is not the
    searched one, @CHECKPOINT."""
    label, rest = given.split("=", 1)
    search, _, checkpoint = rest.partition("@")
    return label, Path(search), Path(checkpoint) if checkpoint else None


def decisions_of(
    label: str, found: dict[str, Any], bar: float, kept: int, drawn_by: str | None = None
) -> list[dict[str, Any]]:
    """A search's decisions to be played on: every large mistake, with the search's answer, and KEPT
    of those where it kept the first choice, drawn, with the likeliest other candidate: the same
    ones wherever DRAWN_BY is the same, the label where it is not given."""
    leads = {id(decision): lead for decision, lead in judged_leads(found["decisions"])}
    mistakes, others = [], []
    for decision in found["decisions"]:
        chances = {int(c["answer"]): float(c["chance"]) for c in decision["candidates"]}
        first = int(decision["first"])
        if int(decision["chosen"]) != first:
            if 100 * leads.get(id(decision), 0.0) >= bar:
                mistakes.append((decision, int(decision["chosen"]), leads[id(decision)]))
        elif rest := {answer: chance for answer, chance in chances.items() if answer != first}:
            others.append((decision, max(rest, key=lambda answer: rest[answer]), None))
    rng = np.random.default_rng(SEED + zlib.crc32((drawn_by or label).encode()))
    count = min(kept, len(others))
    drawn = sorted(rng.choice(len(others), size=count, replace=False).tolist()) if count else []
    return [
        {
            "label": label,
            "role": role,
            "game": int(decision["game"]),
            "before": int(decision["before"]),
            "turn": int(decision["turn"]),
            "kind": str(decision["kind"]),
            "answers": int(decision["answers"]),
            "first": int(decision["first"]),
            "other": other,
            "judged": judged,
            "said": {
                str(c["answer"]): str(c["said"])
                for c in decision["candidates"]
                if int(c["answer"]) in (int(decision["first"]), other)
            },
        }
        for role, some in (("mistake", mistakes), ("kept", [others[at] for at in drawn]))
        for decision, other, judged in some
    ]


def asked_again(
    pool: Any,
    network: Any,
    device: str,
    games: list[dict[str, Any]],
    wanted: list[set[int]],
    stats: Counter,
) -> None:
    """Each game's searched duel played again from its deal by its recorded answers; at each of its
    WANTED decisions, what the engine asked there, the network's chances of its answers and its
    value (`asked`). A game `failed` where it does not come to the recorded digest."""
    import torch

    for game in games:
        if game["answers"] is None:
            raise SystemExit("a search without its duels' records is not played on here")
        game.update(step=0, over=None, failed=None, asked={})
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
        rows = [row for row, place in enumerate(places) if games[place]["step"] in wanted[place]]
        if rows:
            scores, worth = scores_and_values_of(
                network, round_.arrays, np.asarray(rows, dtype=np.int64), device
            )
            chances = torch.softmax(torch.from_numpy(scores), dim=-1).numpy()
        chosen = np.zeros(len(round_), dtype=np.int64)
        for at, row in enumerate(rows):
            game = games[places[row]]
            if int(round_.player[row]) != int(game["game"]["learner_player"]):
                game["failed"] = "a decision searched not at its place"
                continue
            offered = int(round_.arrays["action_mask"][row].sum())
            game["asked"][game["step"]] = {
                "engine_answer": int(round_.answer[row]),
                "kind": int(round_.arrays["decision_kind"][row]),
                "offered": offered,
                "scores": scores[at],
                "chances": chances[at][:offered].tolist(),
                "value": float(worth[at]),
            }
        for row, place in enumerate(places):
            game = games[place]
            if game["step"] < len(game["answers"]):
                chosen[row] = game["answers"][game["step"]]
            else:
                game["failed"] = "past its recorded answers"
            game["step"] += 1
        pool.begin(GROUP, chosen.astype(np.uint32))
    for game, places_wanted in zip(games, wanted, strict=True):
        over = game["over"]
        if over.get("failure") is not None:
            game["failed"] = "the engine stopped the duel"
        elif str(over["digest"]) != str(game["digest"]):
            game["failed"] = "not the recorded digest"
        elif not places_wanted <= set(game["asked"]):
            game["failed"] = game["failed"] or "a decision searched not come to"
        stats["games played again"] += 1
        if game["failed"] is not None:
            stats[f"game failed: {game['failed']}"] += 1


def own_draws(asked: dict[str, Any], seed: int, draws: int) -> list[int]:
    """The network's own answers at a decision, drawn from its chances, one a draw."""
    import torch

    from ygo_training.inference import _sample_with_seeds

    seeds = [
        draw_seed(seed, asked["engine_answer"], draw, AT_THE_DECISION) for draw in range(draws)
    ]
    scores = torch.from_numpy(np.repeat(asked["scores"][None], draws, axis=0))
    return _sample_with_seeds(scores, seeds, 1.0).tolist()


def played_on(
    pool: Any,
    network: Any,
    device: str,
    games: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    draws: int,
    copies: int,
) -> Counter:
    """Each decision's answers played on DRAWS times as the network's training plays: kept in its
    `plays`, by answer, each draw's values and result; and the network's own draws there (`own`)."""
    plan, tasks = [], []
    for decision in decisions:
        game = games[decision["place"]]
        asked = game["asked"][decision["before"]]
        own = own_draws(asked, int(game["game"]["seed"]), draws)
        task = {
            "game": decision["place"],
            "cut": decision["before"],
            "engine_answer": asked["engine_answer"],
            "kind": asked["kind"],
            "offered": asked["offered"],
            "results": {answer: {} for answer in {decision["first"], decision["other"], *own}},
        }
        task["values"] = {answer: {} for answer in task["results"]}
        for draw, answer in enumerate(own):
            for given in {decision["first"], decision["other"], answer}:
                plan.append((task, given, draw))
        odds = float(asked["scores"][decision["other"]] - asked["scores"][decision["first"]])
        decision.update(own=own, value=asked["value"], chances=asked["chances"], odds=odds)
        tasks.append((decision, task))
    stats: Counter = Counter()
    play_in_place(
        pool, (network, network), device, games, plan, stats, copies=copies, drawn=True, valued=True
    )
    for decision, task in tasks:
        decision["plays"] = {
            str(answer): {
                str(draw): [[round(value, 5) for value in task["values"][answer][draw]], result]
                for draw, result in by_draw.items()
                if result is not None
            }
            for answer, by_draw in task["results"].items()
        }
    return stats


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    out: dict[str, Any] = {
        "draws": args.draws,
        "bar": args.bar,
        "kept": args.kept,
        "searches": {},
        "decisions": [],
    }
    began = time.perf_counter()
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        for given in args.searches:
            label, path, another = parsed(given)
            found = json.loads(path.read_text(encoding="utf8"))
            checkpoint = ROOT / (another or found["checkpoint"])
            network = load_inference_model(checkpoint, device=args.device)[0].eval()
            drawn_by = str(found["checkpoint"]) if another else None
            decisions = decisions_of(label, found, args.bar, args.kept, drawn_by)
            if args.limit:
                decisions = [
                    decision
                    for role in ("mistake", "kept")
                    for decision in [d for d in decisions if d["role"] == role][: args.limit]
                ]
            indices = sorted({decision["game"] for decision in decisions})
            games = games_of(found, path, indices, (network, network))
            place_of = {index: place for place, index in enumerate(indices)}
            wanted: list[set[int]] = [set() for _ in indices]
            for decision in decisions:
                decision["place"] = place_of[decision["game"]]
                wanted[decision["place"]].add(decision["before"])
            checks: Counter = Counter()
            started = time.perf_counter()
            asked_again(pool, network, args.device, games, wanted, checks)
            live = [d for d in decisions if games[d["place"]]["failed"] is None]
            print(
                f"{label}: {sum(d['role'] == 'mistake' for d in decisions)} large mistakes and "
                f"{sum(d['role'] == 'kept' for d in decisions)} kept decisions in {len(games)} "
                f"games, {len(decisions) - len(live)} in games that failed; {dict(checks)}, "
                f"{time.perf_counter() - started:.0f} s",
                flush=True,
            )
            started = time.perf_counter()
            stats = played_on(pool, network, args.device, games, live, args.draws, args.copies)
            seconds = time.perf_counter() - started
            print(f"{label}: played on in {seconds:.0f} s, {dict(stats)}", flush=True)
            for decision in decisions:
                decision["failed"] = games[decision.pop("place")]["failed"]
            out["searches"][label] = {
                "search": str(path),
                "checkpoint": str(another or found["checkpoint"]),
                "searched": str(found["checkpoint"]),
                "checks": dict(checks),
                "stats": dict(stats),
                "seconds": seconds,
            }
            out["decisions"].extend(decisions)
            # Written after each network: those done can be read while the rest play.
            out["seconds"] = time.perf_counter() - began
            args.to.parent.mkdir(parents=True, exist_ok=True)
            args.to.write_text(json.dumps(out) + "\n", encoding="utf8")
            print(f"written {args.to} at {out['seconds']:.0f} s", flush=True)


# The report.


Measure = Callable[[list[float], float], float]


def ended(decision: dict[str, Any]) -> list[tuple[int, list[Any]]]:
    """Of each draw all three of whose plays ended, the network's own answer there and the plays:
    the other answer's, the first choice's and its own draw's."""
    found = []
    for draw, own in enumerate(decision["own"]):
        answers = (decision["other"], decision["first"], own)
        plays = [decision["plays"][str(answer)].get(str(draw)) for answer in answers]
        if None not in plays:
            found.append((own, plays))
    return found


def pairs(decision: dict[str, Any], measure: Measure) -> list[tuple[float, float, float]]:
    """Of each draw all three of whose plays ended, what MEASURE makes of its play's values and
    reward, in points: the other answer's, the first choice's, the network's own draw's."""
    told = []
    for _, plays in ended(decision):
        other, first, drawn = (points(measure(values, reward(end))) for values, end in plays)
        told.append((other, first, drawn))
    return told


def by_return(lam: float) -> Measure:
    return lambda values, end: returned(values, end, lam)


def by_ahead(count: int) -> Measure:
    return lambda values, end: ahead(values, end, count)


def rows_of(decisions: Iterable[dict[str, Any]], measure: Measure) -> list[tuple[Any, float]]:
    """Each decision's game and its lead by MEASURE: the other answer less the first choice, the mean
    of its draws."""
    rows = []
    for decision in decisions:
        if told := pairs(decision, measure):
            lead = sum(other - first for other, first, _ in told) / len(told)
            rows.append(((decision["label"], decision["game"]), lead))
    return rows


def share_of(some: list[tuple[Any, float]], whole: list[tuple[Any, float]]) -> tuple[float, float]:
    """The mean of SOME over the mean of WHOLE, the same decisions in the same order, and its
    standard error, a game's decisions taken together."""
    centre = clustered(whole)[0]
    if not some or not centre:
        return math.nan, math.nan
    share = clustered(some)[0] / centre
    left = [
        (game, one - share * other) for (game, one), (_, other) in zip(some, whole, strict=True)
    ]
    return share, clustered(left)[1] / abs(centre)


def less(
    some: list[tuple[Any, float]], whole: list[tuple[Any, float]], share: float
) -> tuple[float, float]:
    """The mean of SOME less SHARE of WHOLE, decision by decision, and its standard error."""
    rows = [
        (game, one - share * other) for (game, one), (_, other) in zip(some, whole, strict=True)
    ]
    return clustered(rows)[:2]


def spread_of(decisions: Iterable[dict[str, Any]], measure: Measure) -> float:
    """How far one draw of the other answer strays from what its draws come to at its decision: the
    standard deviation within a decision, over them all."""
    variances = []
    for decision in decisions:
        told = [other for other, _, _ in pairs(decision, measure)]
        if len(told) > 1:
            variances.append(float(np.var(told, ddof=1)))
    return math.sqrt(sum(variances) / len(variances)) if variances else math.nan


def pushes(decision: dict[str, Any], measure: Measure) -> tuple[float, float] | None:
    """What a policy gradient does in expectation, with the returns of MEASURE at a decision, to the
    scores of the other answer and of the first choice, in points: each one's chance times how far
    its return is ahead of what the network's draws come to there. The odds of the one against the
    other go by the difference; were the pushes not weighed by the chances, by the two returns'.

    What the draws come to is the returns weighed by the chances: the two answers' from all their
    plays, the rest's from the network's own draws of it, and of the two alone where it drew none."""
    told = pairs(decision, measure)
    if not told:
        return None
    mine = float(decision["chances"][decision["other"]])
    first = float(decision["chances"][decision["first"]])
    other_return = sum(one for one, _, _ in told) / len(told)
    first_return = sum(one for _, one, _ in told) / len(told)
    rest = [
        drawn
        for (own, _), (_, _, drawn) in zip(ended(decision), told, strict=True)
        if own not in (decision["other"], decision["first"])
    ]
    left = max(0.0, 1.0 - mine - first) if rest else 0.0
    whole = mine * other_return + first * first_return
    whole += left * sum(rest) / max(len(rest), 1)
    mean = whole / (mine + first + left)
    return mine * (other_return - mean), first * (first_return - mean)


def bonus(decision: dict[str, Any]) -> tuple[float, float]:
    """What an entropy bonus of 1 adds to the two scores' pushes at a decision."""
    chances = np.asarray(decision["chances"], dtype=np.float64)
    logs = np.log(np.maximum(chances, 1e-12))
    pushed = -chances * (logs - float((chances * logs).sum()))
    return float(pushed[decision["other"]]), float(pushed[decision["first"]])


def reading(decisions: list[dict[str, Any]]) -> tuple[str, str]:
    """The two readings of a network's large mistakes, by the marks fixed on 2026-12-23."""
    ends, told = rows_of(decisions, by_return(1.0)), rows_of(decisions, by_return(TRAINED))
    worth, error = clustered(ends)[:2]
    if worth > 3 * error:
        own = "mistakes in its own play"
    elif worth > 2 * error:
        own = "weak: ahead in its own play by two to three standard errors"
    else:
        own = "the search's alone"
    credit, spread = clustered(told)[:2]
    third, third_error = less(told, ends, 1 / 3)
    half, half_error = less(told, ends, 1 / 2)
    if credit <= 2 * spread or third < -2 * third_error:
        estimate = "the estimate is at fault"
    elif credit > 3 * spread and half >= -2 * half_error:
        estimate = "the estimate points right"
    else:
        estimate = "the estimate points right in part"
    return own, estimate if own.startswith("mistakes") else "not read: they are not its own"


def said(pair: tuple[float, ...], digits: int = 1) -> str:
    return f"{pair[0]:+.{digits}f} ± {pair[1]:.{digits}f}"


def groups_of(decisions: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """A network's large mistakes by kind, by the chance it gave the search's answer, and by the
    lead judged."""

    def chance(decision: dict[str, Any]) -> float:
        return float(decision["chances"][decision["other"]])

    groups = [(name, [d for d in decisions if d["kind"] == kind]) for kind, name in KINDS.items()]
    for low, high in zip((0.0, *BANDS), (*BANDS, 1.01), strict=True):
        name = f"a chance under {high:.1%}" if high in BANDS else f"a chance of {low:.0%} or more"
        groups.append((name, [d for d in decisions if low <= chance(d) < high]))
    for name, wide in (
        (f"judged under {JUDGED:.0f} ahead", False),
        (f"judged {JUDGED:.0f} or more", True),
    ):
        groups.append((name, [d for d in decisions if (100 * d["judged"] >= JUDGED) == wide]))
    return [(name, some) for name, some in groups if some]


def told_of(label: str, decisions: list[dict[str, Any]], search: dict[str, Any]) -> list[str]:
    live = [d for d in decisions if d["label"] == label and d["failed"] is None]
    mistakes = [d for d in live if d["role"] == "mistake"]
    kept = [d for d in live if d["role"] == "kept"]
    left_out = sum(d["label"] == label and d["failed"] is not None for d in decisions)
    ends, credit = by_return(1.0), by_return(TRAINED)
    own, estimate = reading(mistakes)
    lines = [
        "",
        (
            f"{label} ({search['checkpoint']}): {len(mistakes)} large mistakes, {len(kept)} kept"
            f" decisions; {left_out} left out."
        ),
        f"  1. {own.upper()}",
        f"  2. {estimate.upper()}",
        "  The search's answer less the first choice, in points:",
        f"    {'':34}{'decisions':>10}{'judged':>9}{'T, the ends':>15}{'E, as PPO':>15}{'E of T':>15}",
    ]
    for name, some in (
        ("the large mistakes", mistakes),
        *groups_of(mistakes),
        ("kept: the likeliest other answer", kept),
    ):
        whole, part = rows_of(some, ends), rows_of(some, credit)
        judged = [100 * d["judged"] for d in some if d["judged"] is not None]
        share, error = share_of(part, whole)
        lines.append(
            f"    {name:34}{len(whole):>10}{(f'{sum(judged) / len(judged):+.1f}' if judged else ''):>9}"
            f"{said(clustered(whole)):>15}{said(clustered(part)):>15}{f'{share:.2f} ± {error:.2f}':>15}"
        )
    lines += [
        (
            "  By λ, at the large mistakes: the lead, how far one draw of the search's answer strays,"
            " how clear a draw is\n  (the lead over that), and the draws of it at a decision whose mean"
            " stands two standard errors from none:"
        ),
        f"    {'λ':>6}{'the lead':>15}{'one draw strays':>18}{'clear by':>10}{'draws':>8}{'kept: the lead':>18}",
    ]
    for lam in LAMBDAS:
        lead = clustered(rows_of(mistakes, by_return(lam)))
        strays = spread_of(mistakes, by_return(lam))
        clear = lead[0] / strays if strays else math.nan
        lines.append(
            f"    {lam:>6}{said(lead):>15}{strays:>18.1f}{clear:>10.3f}"
            f"{(f'{(2 / clear) ** 2:,.0f}' if clear > 0 else '-'):>8}"
            f"{said(clustered(rows_of(kept, by_return(lam)))):>18}"
        )
    lines.append("  The lead the head reads this many of the seat's transactions on:")
    lines.append(
        "    "
        + ", ".join(
            f"{count}: {said(clustered(rows_of(mistakes, by_ahead(count))))}" for count in AHEAD
        )
        + f", the end: {said(clustered(rows_of(mistakes, ends)))}"
    )
    chances = sorted(float(d["chances"][d["other"]]) for d in mistakes)
    lines.append(
        f"  The network draws the search's answer at {sum(chances) / len(chances):.1%} of them,"
        f" {chances[len(chances) // 2]:.1%} at the median one."
    )
    # What the trainer's update makes of the returns, by the chances: added on 2026-12-23, before the
    # plays were read.
    strayed = [
        drawn - points(decision["value"])
        for decision in kept
        for _, _, drawn in pairs(decision, credit)
    ]
    spread = float(np.std(strayed)) if strayed else math.nan
    lines += [
        (
            "  What PPO's step makes of it, each push weighed by its answer's chance, in points: on"
            " the search's answer, on\n  the first choice, and on the odds of the one against the"
            f" other; what the entropy bonus of {ENTROPY} adds to the odds\n  (the advantages of the"
            f" kept decisions spread by {spread:.1f} points); how often the step alone takes the odds"
            " the search's way:"
        ),
        (
            f"    {'':34}{'its answer':>15}{'first choice':>15}{'the odds':>15}{'the bonus':>15}"
            f"{'its way':>9}"
        ),
    ]
    for name, some in (("the large mistakes", mistakes), *groups_of(mistakes)):
        rows = [
            ((d["label"], d["game"]), *pushed, ENTROPY * spread * (bonus(d)[0] - bonus(d)[1]))
            for d in some
            if (pushed := pushes(d, credit)) is not None
        ]
        columns = [
            [(game, mine) for game, mine, _, _ in rows],
            [(game, first) for game, _, first, _ in rows],
            [(game, mine - first) for game, mine, first, _ in rows],
            [(game, added) for game, _, _, added in rows],
        ]
        its_way = sum(value > 0 for _, value in columns[2]) / max(len(rows), 1)
        lines.append(
            f"    {name:34}"
            + "".join(f"{said(clustered(column), 2):>15}" for column in columns)
            + f"{its_way:>9.0%}"
        )
    # The advantage itself, against the value at the decision and over the network's own draw.
    for name, at in (("the search's answer", 0), ("the first choice", 1), ("its own draw", 2)):
        against, over, above, count = [], [], 0, 0
        for decision in mistakes:
            told = pairs(decision, credit)
            if not told:
                continue
            game = (decision["label"], decision["game"])
            value = points(decision["value"])
            against.append((game, sum(three[at] for three in told) / len(told) - value))
            over.append((game, sum(three[at] - three[2] for three in told) / len(told)))
            above += sum(three[at] > value for three in told)
            count += len(told)
        lines.append(
            f"  The advantage of {name}: {said(clustered(against))} against the value there, one"
            f" draw's above zero {above / max(count, 1):.1%} of the time"
            + (f"; {said(clustered(over))} over its own draw." if at < 2 else ".")
        )
    return lines


def report(args: argparse.Namespace) -> None:
    searches, decisions = read(args.outputs)
    lines = ["Does PPO's own credit point at the search's answers?"]
    for label, search in searches.items():
        lines += told_of(label, decisions, search)
    print("\n".join(lines))


# Along a run.


# The odds of the two answers are held within a thousand to one either way.
FAR = math.log(1000.0)


def said_of(decision: dict[str, Any], measure: Measure) -> tuple[float, float]:
    """The other answer's lead over the first choice at a decision, the mean of its draws, and the
    variance that mean owes to the draws."""
    leads = [other - first for other, first, _ in pairs(decision, measure)]
    if len(leads) < 2:
        return math.nan, math.nan
    return sum(leads) / len(leads), float(np.var(leads, ddof=1)) / len(leads)


def fitted(rows: np.ndarray) -> np.ndarray:
    """Of rows of a change of the odds, the credit, the credit's own noise and the odds it started
    from: by how much a point of credit moved the odds between decisions that started alike, what
    the credit moved in all, what moved them where it said nothing, and how closely the change goes
    with the credit. The draws' noise is taken out of the credit's spread."""
    change, credit, noise, start = rows.T
    x, y, z = credit - credit.mean(), change - change.mean(), start - start.mean()
    count = len(rows) - 1
    xx = float(x @ x) / count - float(noise.mean())
    zz, xz = float(z @ z) / count, float(x @ z) / count
    xy, zy = float(x @ y) / count, float(z @ y) / count
    left = xx * zz - xz * xz
    slope = (xy * zz - zy * xz) / left
    carried = slope * float(credit.mean())
    # What is left of either once the odds it started from are taken out.
    own, moved = xx - xz * xz / zz, float(y @ y) / count - zy * zy / zz
    close = (xy - xz * zy / zz) / math.sqrt(own * moved) if own > 0 and moved > 0 else math.nan
    return np.array([slope, carried, float(change.mean()) - carried, close])


def pull(rows: list[tuple[Any, float, float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """`fitted` of rows with the game before each, and its standard errors, a game left out at a
    time."""
    games: dict[Any, list[int]] = {}
    for place, row in enumerate(rows):
        games.setdefault(row[0], []).append(place)
    table = np.array([row[1:] for row in rows], dtype=np.float64)
    without = np.array([fitted(np.delete(table, places, axis=0)) for places in games.values()])
    spread = ((without - without.mean(axis=0)) ** 2).sum(axis=0)
    return fitted(table), np.sqrt(spread * (len(games) - 1) / len(games))


def before(points_told: list[tuple[tuple[float, float], tuple[float, float]]]) -> str:
    """What the networks before the searched one say, by the marks fixed on 2026-12-23: of each, how
    far the search's answer is ahead in its own play and in its credit, with their errors."""
    kinds = []
    for (worth, worth_error), (credit, credit_error) in points_told:
        if credit > 3 * credit_error:
            kinds.append("credit right")
        elif credit > 2 * credit_error:
            kinds.append("weak")
        elif worth > 3 * worth_error:
            kinds.append("credit at fault")
        elif worth <= 2 * worth_error:
            kinds.append("mistake right")
        else:
            kinds.append("weak")
    verdicts = {
        "credit right": "other lessons pull it away",
        "credit at fault": "its estimate misled it",
        "mistake right": "the mistake was right for a weaker player",
    }
    for kind, verdict in verdicts.items():
        if 2 * kinds.count(kind) > len(kinds):
            return f"{verdict} ({', '.join(kinds)})"
    return f"mixed ({', '.join(kinds)})"


def read(outputs: list[Path]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """The searches of several outputs, in their order, and all their decisions."""
    decisions: list[dict[str, Any]] = []
    searches: dict[str, dict[str, Any]] = {}
    for path in outputs:
        found = json.loads(Path(path).read_text(encoding="utf8"))
        if set(found["searches"]) & set(searches):
            raise SystemExit(f"{path} holds a search told already")
        searches.update(found["searches"])
        decisions += found["decisions"]
    return searches, decisions


def along(args: argparse.Namespace) -> None:
    searches, decisions = read(args.outputs)
    labels = list(searches)
    if args.searched not in labels:
        raise SystemExit(f"{args.searched} is not among {', '.join(labels)}")
    told: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = {label: {} for label in labels}
    for decision in decisions:
        if decision["failed"] is None:
            key = (decision["role"], decision["game"], decision["before"])
            told[decision["label"]][key] = decision
    common = sorted(set.intersection(*(set(some) for some in told.values())))
    ends, credit = by_return(1.0), by_return(TRAINED)
    lines = [f"Along the run, at the decisions of {args.searched}'s search:"]
    for role, name in (("mistake", "large mistakes"), ("kept", "kept decisions")):
        keys = [key for key in common if key[0] == role]
        if not keys:
            continue
        lines += [
            "",
            f"  The {len(keys)} {name}: the other answer against {args.searched}'s first choice",
            (
                f"    {'':10}{'chance of the other':>22}{'of the first':>14}{'plays the other':>17}"
                f"{'the first':>11}{'T, the ends':>15}{'E, as PPO':>15}{'push on odds':>15}"
            ),
        ]
        points_told = []
        for label in labels:
            some = [told[label][key] for key in keys]
            others = sorted(d["chances"][d["other"]] for d in some)
            firsts = [d["chances"][d["first"]] for d in some]
            best = [int(np.argmax(d["chances"])) for d in some]
            worth, credited = (clustered(rows_of(some, m))[:2] for m in (ends, credit))
            rows = [
                ((label, d["game"]), one[0] - one[1])
                for d in some
                if (one := pushes(d, credit)) is not None
            ]
            if role == "mistake" and labels.index(label) < labels.index(args.searched):
                points_told.append((worth, credited))
            lines.append(
                f"    {label:10}{sum(others) / len(others):>14.1%},{others[len(others) // 2]:>7.1%}"
                f"{sum(firsts) / len(firsts):>14.1%}"
                f"{sum(b == d['other'] for b, d in zip(best, some, strict=True)) / len(some):>17.1%}"
                f"{sum(b == d['first'] for b, d in zip(best, some, strict=True)) / len(some):>11.1%}"
                f"{said(worth):>15}{said(credited):>15}{said(clustered(rows), 2):>15}"
            )
        if points_told:
            lines.append(f"  1. {before(points_told).upper()}")
        # The two long stretches, before the searched network and after it, then each step.
        at = labels.index(args.searched)
        stretches = [
            (first, last) for first, last in ((0, at), (at, len(labels) - 1)) if last - first > 1
        ] + [(step, step + 1) for step in range(len(labels) - 1)]
        lines += [
            (
                "  How the odds of the other answer moved (natural logarithm), by how much 10 points of"
                " credit moved them between\n  decisions that started alike, what the credit moved in"
                " all, what moved them where it said nothing:"
            ),
            (
                f"    {'':18}{'moved':>15}{'10 points move':>17}{'the credit':>15}{'the rest':>15}"
                f"{'goes with it':>15}"
            ),
        ]
        for first, last in stretches:
            rows = []
            for key in keys:
                on_the_way = [said_of(told[label][key], credit) for label in labels[first:last]]
                start, end = (
                    max(-FAR, min(FAR, told[labels[place]][key]["odds"])) for place in (first, last)
                )
                count = len(on_the_way)
                mean = sum(one for one, _ in on_the_way) / count
                noise = sum(one for _, one in on_the_way) / count**2
                if not math.isnan(mean):
                    rows.append((key[1], end - start, mean, noise, start))
            moved = clustered([(game, change) for game, change, *_ in rows])[:2]
            (slope, carried, rest, close), errors = pull(rows)
            lines.append(
                f"    {labels[first] + ' to ' + labels[last]:18}{said(moved, 2):>15}"
                f"{said((10 * slope, 10 * errors[0]), 2):>17}{said((carried, errors[1]), 2):>15}"
                f"{said((rest, errors[2]), 2):>15}{said((close, errors[3]), 2):>15}"
            )
            if role == "mistake" and (first, last) == (0, at):
                follows = "does" if slope > 3 * errors[0] else "may"
                follows = "does not" if slope <= 2 * errors[0] else follows
                elsewhere = (
                    " and something else pulls to the mistake" if rest < -3 * errors[2] else ""
                )
                lines.append(f"  2. THE CREDIT {follows.upper()} MOVE THE ODDS{elsewhere.upper()}")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="what", required=True)
    playing = commands.add_parser("play")
    playing.add_argument("searches", nargs="+", metavar="LABEL=SEARCH.json[@CHECKPOINT]")
    playing.add_argument("--to", type=Path, required=True)
    playing.add_argument("--draws", type=int, default=16)
    playing.add_argument("--kept", type=int, default=200)
    playing.add_argument("--bar", type=float, default=10.0)
    playing.add_argument("--limit", type=int, help="of each role, for a trial")
    playing.add_argument("--copies", type=int, default=COPIES)
    playing.add_argument("--threads", type=int, default=6)
    playing.add_argument("--slots", type=int, default=256)
    playing.add_argument("--device", default="cpu")
    playing.set_defaults(handled=play)
    told = commands.add_parser("report")
    told.add_argument("outputs", nargs="+")
    told.set_defaults(handled=report)
    moving = commands.add_parser("along")
    moving.add_argument("outputs", nargs="+", type=Path)
    moving.add_argument("--searched", required=True, metavar="LABEL")
    moving.set_defaults(handled=along)
    args = parser.parse_args()
    args.handled(args)


if __name__ == "__main__":
    main()

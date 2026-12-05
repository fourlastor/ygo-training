"""A value for every answer, learned from the search's results: its gate
(experiments/2026-12-04-answer-values-gate.md).

    .venv/bin/python tools/answer_values.py features SEARCH.json LABELS OUT.npz \\
        [--chunk 128] [--device cuda]
    .venv/bin/python tools/answer_values.py fit FEATURES.npz FITTED.pt \\
        --head answer|kind|both [--epochs 50] [--rate 1e-3] [--minibatch 512] [--seed 2012] \\
        [--device cuda]
    .venv/bin/python tools/answer_values.py read FEATURES.npz OUT.json \\
        --answer FITTED.pt --kind FITTED.pt --both FITTED.pt [--most 1500] [--device cuda]
    .venv/bin/python tools/answer_values.py decide READ_960.json READ_15360.json OUT.txt

`features` joins each decision of a network search (`tools/network_search.py play`, its
SEARCH.json) to its row of the search teacher's labels (`tools/search_teacher.py labels`, the
folder LABELS), each game's decisions in their order, every one checked against the record:
its turn, kind, number of answers, first choice and answer taken. The searched checkpoint's
body runs once over each decision's view, packed by the library, without a gradient, and its
state and the representation of each answer the search played on are kept, with each such
answer's kind, the log chance the network gives it (its first choice checked again against the
record's) and its results in the search's first eight worlds, a world it has no result in as
NaN.

`fit` fits one head to the frozen representations: every alternative to a first choice in the
games whose place among the search's is 0 mod 4, by squared error between its predicted lead
(its value less the first choice's) and its lead in the first eight worlds, paired world by
world, in units of win rate; Adam at RATE, minibatches of MINIBATCH alternatives in an order
shuffled from SEED, EPOCHS epochs, the epoch whose error is least on the places 2 mod 4 kept.
The heads, each begun afresh under SEED:
- `answer`: the model's own head of an answer's lead (`PolicyValueNet.lead`) over the state
  and the answer;
- `kind`: a head of the state of the same shape with one output for each kind of answer, an
  answer's value its kind's output;
- `both`: the two, their values added.

`read` rates every alternative by each fitted head and by two baselines, the log chance the
network gives it and, for its pair of kinds (the first choice's and its own), the mean lead of
that pair on places 0 mod 4. At each decision the alternative a rater rates highest is taken
over the first choice where its rating is over a margin: the margin that gains most on places
2 mod 4, raised where needed so that the odd places switch at most MOST times. On the odd
places, for each rater, in points, with standard errors by game: T, the mean lead of the tenth
of alternatives it rates highest; G, its rule's switches' leads summed by game, a game; T and
G by the kind of decision; the correlation of rated and read leads within a decision (and
pooled, beside it); each fit's length and error.

`decide` applies the record's rules to the 960's reading, with the 15,360's beside it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The kinds of decision the search searched, as its record names them.
DECISION_KINDS = ("Idle", "Battle", "Chain", "YesNo")
# The first stage's worlds: every answer the search played on was played in these.
WORLDS = 8
# The decisions packed and run at once.
CHUNK = 128
# The raters read beside each other: the three heads and the two baselines.
HEADS = ("answer", "kind", "both")
BASELINES = ("chance", "kinds")
# The least a head's G must be, in points a game, for a value worth its next gate.
LEAST_GAIN = 2.0


def resolved(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def quarter_of(place: int) -> str:
    """Where a game falls by its place among the search's games: `fit` (0 mod 4), `choose`
    (2 mod 4) or `read` (the odd places)."""
    if place % 2:
        return "read"
    return "fit" if place % 4 == 0 else "choose"


def paired_lead(first: list[float | None], other: list[float | None]) -> float | None:
    """An alternative's lead over the first choice in the first stage's worlds, paired world
    by world: the mean of its result less the first choice's over the worlds where both have
    one; None where no world is left."""
    differences = [
        float(b) - float(a)
        for a, b in zip(first[:WORLDS], other[:WORLDS], strict=True)
        if a is not None and b is not None and not math.isnan(a) and not math.isnan(b)
    ]
    return sum(differences) / len(differences) if differences else None


def joined(
    decisions: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Each searched decision beside its label, a game's decisions in their order. A label
    that is not the record's stops it; a game the labels left out is left out with its
    decisions."""
    by_game: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_game[int(row["game"])].append(row)
    taken: dict[int, int] = defaultdict(int)
    made = []
    for decision in decisions:
        game = int(decision["game"])
        if game not in by_game:
            continue
        place = taken[game]
        if place >= len(by_game[game]):
            raise SystemExit(f"game {game}: more searched decisions than labels")
        row = by_game[game][place]
        taken[game] += 1
        for name in ("turn", "kind", "answers", "first", "chosen"):
            if row[name] != decision[name]:
                raise SystemExit(
                    f"game {game}, searched decision {place}: its label's {name} is "
                    f"{row[name]}, the record's {decision[name]}"
                )
        made.append((decision, row))
    for game, labels in by_game.items():
        if taken[game] != len(labels):
            raise SystemExit(f"game {game}: {len(labels) - taken[game]} labels left over")
    return made


# The features.


def features(args: argparse.Namespace) -> None:
    import torch
    from search_teacher import loaded

    from ygo_training import apart, copies
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import Environment

    found = json.loads(args.search.read_text(encoding="utf8"))
    pairs = joined(found["decisions"], loaded(args.labels))
    place_of = {int(game["index"]): place for place, game in enumerate(found["games"])}
    model = load_inference_model(resolved(found["checkpoint"]), device=args.device)[0].eval()
    started = time.perf_counter()

    states: list[np.ndarray] = []
    decision_rows: dict[str, list[int]] = defaultdict(list)
    candidate_rows: dict[str, list[Any]] = defaultdict(list)
    actions: list[np.ndarray] = []
    disagreeing = 0
    chance_gap = 0.0
    with Environment(ROOT) as environment, torch.no_grad():
        for start in range(0, len(pairs), int(args.chunk)):
            part = pairs[start : start + int(args.chunk)]
            arrays = environment.batch([row["view"] for _, row in part])
            split = apart.parts(arrays) or [(np.arange(len(part)), arrays)]
            made: dict[int, tuple[Any, Any, Any, Any]] = {}
            for rows, sub in split:
                logits, _, state, _, action = model.parts(copies.sent(sub, args.device))
                logits = logits.float()
                chances = torch.log_softmax(logits, dim=-1)
                for local, row in enumerate(rows.tolist()):
                    made[row] = (
                        state[local].float().cpu().numpy(),
                        action[local].float().cpu().numpy(),
                        chances[local].cpu().numpy(),
                        np.asarray(sub["action_kind"][local]),
                    )
                    if int(logits[local].argmax()) != int(part[row][0]["first"]):
                        disagreeing += 1
            for row, (decision, label) in enumerate(part):
                state, action, chances, kinds = made[row]
                index = len(states)
                states.append(state)
                decision_rows["place"].append(place_of[int(decision["game"])])
                decision_rows["game"].append(int(decision["game"]))
                decision_rows["kind"].append(DECISION_KINDS.index(str(decision["kind"])))
                decision_rows["turn"].append(int(decision["turn"]))
                for candidate in decision["candidates"]:
                    answer = int(candidate["answer"])
                    actions.append(action[answer])
                    candidate_rows["decision"].append(index)
                    candidate_rows["answer"].append(answer)
                    candidate_rows["first"].append(answer == int(decision["first"]))
                    candidate_rows["kind"].append(int(kinds[answer]))
                    candidate_rows["log_chance"].append(float(chances[answer]))
                    candidate_rows["results"].append(
                        [
                            math.nan if value is None else float(value)
                            for value in candidate["results"][:WORLDS]
                        ]
                    )
                    chance_gap = max(
                        chance_gap,
                        abs(math.exp(float(chances[answer])) - float(candidate["chance"])),
                    )
            print(f"{start + len(part)} of {len(pairs)} decisions", flush=True)

    meta = {
        "search": str(args.search),
        "labels": str(args.labels),
        "checkpoint": found["checkpoint"],
        "decisions": len(states),
        "candidates": len(actions),
        "hidden": int(model.hidden_dim),
        "answer_kinds": int(model.action_kind_embedding.num_embeddings),
        "first_choices_disagreeing": disagreeing,
        "largest_chance_gap": chance_gap,
        "seconds": time.perf_counter() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        state=np.stack(states).astype(np.float32),
        action=np.stack(actions).astype(np.float32),
        decision_place=np.asarray(decision_rows["place"], dtype=np.int64),
        decision_game=np.asarray(decision_rows["game"], dtype=np.int64),
        decision_kind=np.asarray(decision_rows["kind"], dtype=np.int64),
        decision_turn=np.asarray(decision_rows["turn"], dtype=np.int64),
        candidate_decision=np.asarray(candidate_rows["decision"], dtype=np.int64),
        candidate_answer=np.asarray(candidate_rows["answer"], dtype=np.int64),
        candidate_first=np.asarray(candidate_rows["first"], dtype=bool),
        candidate_kind=np.asarray(candidate_rows["kind"], dtype=np.int64),
        candidate_log_chance=np.asarray(candidate_rows["log_chance"], dtype=np.float64),
        candidate_results=np.asarray(candidate_rows["results"], dtype=np.float64),
        meta=np.asarray(json.dumps(meta)),
    )
    print(json.dumps(meta, indent=1))
    if disagreeing:
        raise SystemExit(f"{disagreeing} first choices are not the record's")


def alternatives(features: dict[str, np.ndarray]) -> dict[str, Any]:
    """Every alternative to a first choice with its lead (in units of win rate), the
    candidates it is read from and its decision's game, place and kind; and how many
    alternatives were left out for want of a world both have a result in."""
    first_of: dict[int, int] = {}
    for candidate, (decision, first) in enumerate(
        zip(
            features["candidate_decision"].tolist(),
            features["candidate_first"].tolist(),
            strict=True,
        )
    ):
        if first:
            first_of[int(decision)] = candidate
    results = features["candidate_results"]
    made: dict[str, list[Any]] = defaultdict(list)
    left_out = 0
    for candidate, decision in enumerate(features["candidate_decision"].tolist()):
        if features["candidate_first"][candidate]:
            continue
        first = first_of[int(decision)]
        lead = paired_lead(results[first].tolist(), results[candidate].tolist())
        if lead is None:
            left_out += 1
            continue
        made["candidate"].append(candidate)
        made["first"].append(first)
        made["decision"].append(int(decision))
        made["lead"].append(lead)
    decision = np.asarray(made["decision"], dtype=np.int64)
    candidate = np.asarray(made["candidate"], dtype=np.int64)
    first = np.asarray(made["first"], dtype=np.int64)
    place = features["decision_place"][decision]
    return {
        "candidate": candidate,
        "first": first,
        "decision": decision,
        "lead": np.asarray(made["lead"], dtype=np.float64),
        "place": place,
        "game": features["decision_game"][decision],
        "decision_kind": features["decision_kind"][decision],
        "quarter": np.asarray([quarter_of(int(p)) for p in place.tolist()]),
        "kind": features["candidate_kind"][candidate],
        "first_kind": features["candidate_kind"][first],
        "log_chance": features["candidate_log_chance"][candidate],
        "left_out": left_out,
    }


def loaded_features(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


# The heads.


def head_of(name: str, hidden: int, kinds: int) -> Any:
    """A head of `name` begun afresh: a module that gives an answer its value from the
    decision's state, the answer's representation and its kind."""
    import torch
    from torch import nn

    class Answer(nn.Module):
        """The model's head of an answer's lead (`PolicyValueNet.lead`), over the state and
        the answer."""

        def __init__(self) -> None:
            super().__init__()
            self.lead = nn.Sequential(
                nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 1)
            )

        def forward(self, state: Any, action: Any, kind: Any) -> Any:
            return self.lead(torch.cat((state, action), dim=-1)).squeeze(-1)

    class Kind(nn.Module):
        """A head of the state with an output for each kind of answer."""

        def __init__(self) -> None:
            super().__init__()
            self.by_kind = nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, kinds)
            )

        def forward(self, state: Any, action: Any, kind: Any) -> Any:
            return self.by_kind(state).gather(-1, kind.unsqueeze(-1)).squeeze(-1)

    class Both(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.answer = Answer()
            self.kind = Kind()

        def forward(self, state: Any, action: Any, kind: Any) -> Any:
            return self.answer(state, action, kind) + self.kind(state, action, kind)

    return {"answer": Answer, "kind": Kind, "both": Both}[name]()


def predicted(head: Any, tensors: dict[str, Any], rows: Any) -> Any:
    """The leads `head` predicts for the alternatives `rows`: each one's value less its
    first choice's."""
    state = tensors["state"][tensors["decision"][rows]]
    alternative = tensors["candidate"][rows]
    first = tensors["first"][rows]
    own = head(state, tensors["action"][alternative], tensors["kind"][alternative])
    theirs = head(state, tensors["action"][first], tensors["kind"][first])
    return own - theirs


def standardized(features: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The body's states and answers, each dimension less its mean and over its spread on the
    decisions of places 0 mod 4 (one that does not vary there is 0): the same information, at
    a scale a head begun afresh can be fitted to."""
    fitted_places = features["decision_place"] % 4 == 0
    answers = fitted_places[features["candidate_decision"]]

    def scaled(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
        mean = values[rows].mean(0)
        spread = values[rows].std(0)
        made = (values - mean) / np.where(spread > 0, spread, 1.0)
        made[:, spread == 0] = 0.0
        return made.astype(np.float32)

    return scaled(features["state"], fitted_places), scaled(features["action"], answers)


def tensors_of(
    features: dict[str, np.ndarray], found: dict[str, Any], device: str, scaled: bool = False
) -> dict:
    import torch

    state, action = standardized(features) if scaled else (features["state"], features["action"])
    return {
        "state": torch.as_tensor(state, device=device),
        "action": torch.as_tensor(action, device=device),
        "kind": torch.as_tensor(features["candidate_kind"], device=device),
        "decision": torch.as_tensor(found["decision"], device=device),
        "candidate": torch.as_tensor(found["candidate"], device=device),
        "first": torch.as_tensor(found["first"], device=device),
        "lead": torch.as_tensor(found["lead"], dtype=torch.float32, device=device),
    }


def error_of(head: Any, tensors: dict[str, Any], rows: Any, chunk: int = 8192) -> float:
    """The mean squared error of `head` over the alternatives `rows`, in units of win rate."""
    import torch

    total = 0.0
    with torch.no_grad():
        for start in range(0, len(rows), chunk):
            some = rows[start : start + chunk]
            total += float(((predicted(head, tensors, some) - tensors["lead"][some]) ** 2).sum())
    return total / max(len(rows), 1)


def fitted(
    name: str,
    features: dict[str, np.ndarray],
    found: dict[str, Any],
    *,
    epochs: int,
    rate: float,
    minibatch: int,
    seed: int,
    device: str,
    scaled: bool = False,
) -> tuple[Any, list[dict[str, Any]], int]:
    """The head `name` fitted on the alternatives of places 0 mod 4, the epoch whose error is
    least on places 2 mod 4 kept: the head, each epoch's errors and the epoch kept. With
    `scaled` it reads the body's outputs `standardized`."""
    import copy

    import torch

    meta = json.loads(str(features["meta"]))
    torch.manual_seed(seed)
    head = head_of(name, int(meta["hidden"]), int(meta["answer_kinds"])).to(device)
    tensors = tensors_of(features, found, device, scaled)
    fit_rows = torch.as_tensor(np.flatnonzero(found["quarter"] == "fit"), device=device)
    choose_rows = torch.as_tensor(np.flatnonzero(found["quarter"] == "choose"), device=device)
    optimizer = torch.optim.Adam(head.parameters(), lr=rate)
    rng = np.random.default_rng(seed)
    log: list[dict[str, Any]] = []
    best, kept = math.inf, 0
    state = copy.deepcopy(head.state_dict())
    for epoch in range(1, epochs + 1):
        head.train()
        order = fit_rows[torch.as_tensor(rng.permutation(len(fit_rows)), device=device)]
        losses = []
        for start in range(0, len(order), minibatch):
            rows = order[start : start + minibatch]
            loss = ((predicted(head, tensors, rows) - tensors["lead"][rows]) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        head.eval()
        chosen = error_of(head, tensors, choose_rows)
        log.append({"epoch": epoch, "fit": sum(losses) / len(losses), "choose": chosen})
        if chosen < best:
            best, kept = chosen, epoch
            state = copy.deepcopy(head.state_dict())
    head.load_state_dict(state)
    head.eval()
    return head, log, kept


def fit(args: argparse.Namespace) -> None:
    import torch

    features = loaded_features(args.features)
    found = alternatives(features)
    started = time.perf_counter()
    head, log, kept = fitted(
        args.head,
        features,
        found,
        epochs=int(args.epochs),
        rate=float(args.rate),
        minibatch=int(args.minibatch),
        seed=int(args.seed),
        device=args.device,
        scaled=bool(args.standardized),
    )
    tensors = tensors_of(features, found, args.device, bool(args.standardized))
    errors = {
        quarter: error_of(
            head,
            tensors,
            torch.as_tensor(np.flatnonzero(found["quarter"] == quarter), device=args.device),
        )
        for quarter in ("fit", "choose", "read")
    }
    told = {
        "features": str(args.features),
        "head": args.head,
        "epochs": int(args.epochs),
        "rate": float(args.rate),
        "minibatch": int(args.minibatch),
        "seed": int(args.seed),
        "standardized": bool(args.standardized),
        "kept": kept,
        "errors": errors,
        "alternatives": {
            quarter: int((found["quarter"] == quarter).sum())
            for quarter in ("fit", "choose", "read")
        },
        "left_out": int(found["left_out"]),
        "seconds": time.perf_counter() - started,
        "log": log,
    }
    args.fitted.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": args.head, "model": head.state_dict(), "told": told}, args.fitted)
    Path(f"{args.fitted}.json").write_text(json.dumps(told, indent=1) + "\n", encoding="utf8")
    print(json.dumps({name: value for name, value in told.items() if name != "log"}, indent=1))


# The reading.


def kinds_table(found: dict[str, Any]) -> dict[tuple[int, int], float]:
    """The mean lead of each pair of kinds (the first choice's, the alternative's) on places
    0 mod 4, and under the key (-1, -1) the mean over all of them, which rates a pair the
    places 0 mod 4 do not show."""
    fit_rows = found["quarter"] == "fit"
    sums: dict[tuple[int, int], float] = defaultdict(float)
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for first, kind, lead in zip(
        found["first_kind"][fit_rows].tolist(),
        found["kind"][fit_rows].tolist(),
        found["lead"][fit_rows].tolist(),
        strict=True,
    ):
        sums[(first, kind)] += lead
        counts[(first, kind)] += 1
    table = {pair: sums[pair] / counts[pair] for pair in sums}
    table[(-1, -1)] = float(found["lead"][fit_rows].mean()) if fit_rows.any() else 0.0
    return table


def kinds_rating(found: dict[str, Any], table: dict[tuple[int, int], float]) -> np.ndarray:
    return np.asarray(
        [
            table.get((first, kind), table[(-1, -1)])
            for first, kind in zip(
                found["first_kind"].tolist(), found["kind"].tolist(), strict=True
            )
        ],
        dtype=np.float64,
    )


def best_alternatives(ratings: np.ndarray, decisions: np.ndarray) -> dict[int, int]:
    """Each decision's alternative rated highest (the earlier on a tie), by its row."""
    best: dict[int, int] = {}
    for row, decision in enumerate(decisions.tolist()):
        if decision not in best or ratings[row] > ratings[best[decision]]:
            best[decision] = row
    return best


def margin_of(best: np.ndarray, leads: np.ndarray) -> float:
    """The margin that gains most where each decision takes its best-rated alternative when
    its rating `best` is over the margin, the read leads of those alternatives `leads`:
    between two ratings, so that ties switch together; infinite where no switch gains, and of
    margins that gain alike the highest."""
    if not len(best):
        return math.inf
    order = np.argsort(-best, kind="stable")
    ordered = best[order]
    sums = np.cumsum(leads[order])
    # Where each run of equal ratings ends: a margin switches the whole run or none of it.
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    gains = sums[ends]
    place = int(np.argmax(gains))
    if gains[place] <= 0:
        return math.inf
    end = int(ends[place])
    below = ordered[end + 1] if end + 1 < len(ordered) else ordered[end] - 1.0
    return float((ordered[end] + below) / 2)


def capped(margin: float, best: np.ndarray, most: int) -> float:
    """The margin raised, where needed, so that the ratings `best` over it are at most `most`."""
    if int((best > margin).sum()) <= most:
        return margin
    ordered = np.sort(best)[::-1]
    return max(margin, float(ordered[most]))


def ratio_by_game(values: np.ndarray, games: np.ndarray) -> tuple[float, float]:
    """The mean of `values` and its standard error with the games as clusters."""
    if not len(values):
        return math.nan, math.nan
    _, inverse = np.unique(games, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(np.float64)
    mean = float(sums.sum() / counts.sum())
    clusters = len(sums)
    if clusters < 2:
        return mean, math.nan
    spread = float(((sums - mean * counts) ** 2).sum())
    return mean, math.sqrt(clusters / (clusters - 1) * spread) / float(counts.sum())


def top_tenth(ratings: np.ndarray, leads: np.ndarray, games: np.ndarray) -> tuple[float, float]:
    """T: the mean lead of the tenth of alternatives rated highest (the earlier on a tie),
    with its standard error by game."""
    if not len(ratings):
        return math.nan, math.nan
    count = math.ceil(len(ratings) / 10)
    order = np.argsort(-ratings, kind="stable")[:count]
    return ratio_by_game(leads[order], games[order])


def per_game(values: np.ndarray, games: np.ndarray, every: np.ndarray) -> np.ndarray:
    """`values` summed by game, over the games `every` (0 where a game has none)."""
    place = {int(game): index for index, game in enumerate(every.tolist())}
    sums = np.zeros(len(every))
    for value, game in zip(values.tolist(), games.tolist(), strict=True):
        sums[place[int(game)]] += value
    return sums


def mean_and_error(values: np.ndarray) -> tuple[float, float]:
    if not len(values):
        return math.nan, math.nan
    if len(values) < 2:
        return float(values.mean()), math.nan
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values)))


def within(ratings: np.ndarray, leads: np.ndarray, decisions: np.ndarray) -> float:
    """The correlation of ratings and leads within a decision: each taken from its decision's
    mean, over the decisions with two alternatives or more."""
    _, inverse, counts = np.unique(decisions, return_inverse=True, return_counts=True)
    means_r = np.bincount(inverse, weights=ratings) / counts
    means_l = np.bincount(inverse, weights=leads) / counts
    keep = counts[inverse] >= 2
    x = (ratings - means_r[inverse])[keep]
    y = (leads - means_l[inverse])[keep]
    scale = math.sqrt(float((x**2).sum()) * float((y**2).sum()))
    return float((x * y).sum() / scale) if scale > 0 else math.nan


def pooled(ratings: np.ndarray, leads: np.ndarray) -> float:
    if len(ratings) < 2 or np.std(ratings) == 0 or np.std(leads) == 0:
        return math.nan
    return float(np.corrcoef(ratings, leads)[0, 1])


def told_of(
    ratings: np.ndarray, found: dict[str, Any], most: int
) -> tuple[dict[str, Any], np.ndarray]:
    """What is told of a rater whose ratings of every alternative are `ratings`, in points, and
    its rule's gain by game over the odd places' games."""
    lead = found["lead"] * 100
    every = np.unique(found["game"][found["quarter"] == "read"])
    best = {
        quarter: best_alternatives(
            ratings[found["quarter"] == quarter], found["decision"][found["quarter"] == quarter]
        )
        for quarter in ("choose", "read")
    }
    rows = {quarter: np.flatnonzero(found["quarter"] == quarter) for quarter in ("choose", "read")}
    choose_best = np.asarray(sorted(best["choose"].values()), dtype=np.int64)
    chosen = margin_of(ratings[rows["choose"]][choose_best], lead[rows["choose"]][choose_best])
    read_best = np.asarray(sorted(best["read"].values()), dtype=np.int64)
    read_rows = rows["read"][read_best]
    margin = capped(chosen, ratings[read_rows], most)
    switched = read_rows[ratings[read_rows] > margin]
    gains = per_game(lead[switched], found["game"][switched], every)

    read = rows["read"]
    told: dict[str, Any] = {
        "alternatives": len(read),
        "games": len(every),
        "T": top_tenth(ratings[read], lead[read], found["game"][read]),
        "G": mean_and_error(gains),
        "switches": len(switched),
        "margin chosen": chosen,
        "margin": margin,
        "correlation within a decision": within(ratings[read], lead[read], found["decision"][read]),
        "correlation pooled": pooled(ratings[read], lead[read]),
        "by kind": {},
    }
    for index, name in enumerate(DECISION_KINDS):
        mine = read[found["decision_kind"][read] == index]
        flips = switched[found["decision_kind"][switched] == index]
        told["by kind"][name] = {
            "alternatives": len(mine),
            "T": top_tenth(ratings[mine], lead[mine], found["game"][mine]),
            "G": mean_and_error(per_game(lead[flips], found["game"][flips], every)),
            "switches": len(flips),
        }
    return told, gains


def read(args: argparse.Namespace) -> None:
    import torch

    features = loaded_features(args.features)
    found = alternatives(features)
    meta = json.loads(str(features["meta"]))
    stored_heads = {
        name: torch.load(getattr(args, name), map_location=args.device, weights_only=False)
        for name in HEADS
    }
    scales = {bool(stored["told"].get("standardized", False)) for stored in stored_heads.values()}
    if len(scales) != 1:
        raise SystemExit("the heads were not all fitted to the body's outputs at one scale")
    scaled = scales.pop()
    tensors = tensors_of(features, found, args.device, scaled)
    ratings: dict[str, np.ndarray] = {}
    fits: dict[str, Any] = {}
    for name in HEADS:
        path = getattr(args, name)
        stored = stored_heads[name]
        if stored["head"] != name:
            raise SystemExit(f"{path} holds the head {stored['head']}, not {name}")
        head = head_of(name, int(meta["hidden"]), int(meta["answer_kinds"])).to(args.device)
        head.load_state_dict(stored["model"])
        head.eval()
        rows = torch.arange(len(found["lead"]), device=args.device)
        with torch.no_grad():
            ratings[name] = np.concatenate(
                [
                    predicted(head, tensors, rows[start : start + 8192]).double().cpu().numpy()
                    for start in range(0, len(rows), 8192)
                ]
            )
        fits[name] = {
            "kept": stored["told"]["kept"],
            "errors": stored["told"]["errors"],
            "root error in points": {
                quarter: math.sqrt(error) * 100
                for quarter, error in stored["told"]["errors"].items()
            },
        }
    ratings["chance"] = found["log_chance"].astype(np.float64)
    ratings["kinds"] = kinds_rating(found, kinds_table(found))

    told: dict[str, Any] = {}
    gains: dict[str, np.ndarray] = {}
    for name in (*HEADS, *BASELINES):
        told[name], gains[name] = told_of(ratings[name], found, int(args.most))
        if name in fits:
            told[name]["fit"] = fits[name]
    paired = {
        f"{name} - chance": mean_and_error(gains[name] - gains["chance"]) for name in HEADS
    } | {
        f"{name} - answer": mean_and_error(gains[name] - gains["answer"])
        for name in ("kind", "both")
    }
    reading = {
        "features": str(args.features),
        "checkpoint": meta["checkpoint"],
        "decisions": int(meta["decisions"]),
        "alternatives": {
            quarter: int((found["quarter"] == quarter).sum())
            for quarter in ("fit", "choose", "read")
        },
        "left_out": int(found["left_out"]),
        "most": int(args.most),
        "standardized": scaled,
        "raters": told,
        "paired G": paired,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reading, indent=1) + "\n", encoding="utf8")
    print(shown(reading))


def shown(reading: dict[str, Any]) -> str:
    """A reading told in lines, in points."""

    def pm(pair: Any, digits: int = 2) -> str:
        value, error = pair
        return f"{value:+.{digits}f} ± {error:.{digits}f}"

    lines = [
        f"{reading['checkpoint']}: {reading['decisions']} decisions; alternatives "
        + ", ".join(f"{quarter} {count}" for quarter, count in reading["alternatives"].items())
        + f"; {reading['left_out']} left out without a world both have a result in.",
    ]
    for name, told in reading["raters"].items():
        line = (
            f"  {name}: T {pm(told['T'])}, G {pm(told['G'])} a game in {told['switches']} "
            f"switches (margin {told['margin']:.4g}, chosen {told['margin chosen']:.4g}); "
            f"correlation within a decision {told['correlation within a decision']:.3f} "
            f"(pooled {told['correlation pooled']:.3f})"
        )
        if "fit" in told:
            fit = told["fit"]
            line += f"; kept epoch {fit['kept']}, root error " + ", ".join(
                f"{q} {e:.2f}" for q, e in fit["root error in points"].items()
            )
        lines.append(line)
        for kind, part in told["by kind"].items():
            lines.append(
                f"      {kind}: T {pm(part['T'])} of {part['alternatives']}, "
                f"G {pm(part['G'])} in {part['switches']} switches"
            )
    for name, pair in reading["paired G"].items():
        lines.append(f"  G {name}, paired by game: {pm(pair)}")
    return "\n".join(lines)


# The rules.


def over(pair: Any, by: float = 2.0) -> bool:
    value, error = pair
    return bool(np.isfinite(value) and np.isfinite(error) and value > by * error)


def decided(first: dict[str, Any], beside: dict[str, Any]) -> dict[str, Any]:
    """The record's rules on the 960's reading `first`, with the 15,360's `beside`."""
    raters = first["raters"]
    best = max(HEADS, key=lambda name: raters[name]["G"][0])
    told = raters[best]
    t, g = told["T"], told["G"]
    over_chance = first["paired G"][f"{best} - chance"]
    other = beside["raters"][best]
    holds = {
        "T over zero by two standard errors": over(t),
        f"G at least +{LEAST_GAIN:.1f} points a game": g[0] >= LEAST_GAIN,
        "G over zero by two standard errors": over(g),
        "G over the chance baseline's by two standard errors, paired by game": over(over_chance),
        "at 15,360 its T and its G over zero": other["T"][0] > 0 and other["G"][0] > 0,
    }
    if all(holds.values()):
        verdict = "a value of the answers worth its next gate"
    elif t[0] <= 0 or not over(over_chance):
        verdict = "closed"
    else:
        verdict = "not decided: fitted once more with the network's body free"
    kind = {name: over(first["paired G"][f"{name} - answer"]) for name in ("kind", "both")}
    return {"best": best, "holds": holds, "verdict": verdict, "the kind kept over the answer": kind}


def decide(args: argparse.Namespace) -> None:
    first = json.loads(args.first.read_text(encoding="utf8"))
    beside = json.loads(args.beside.read_text(encoding="utf8"))
    made = decided(first, beside)
    lines = [
        "At 960 (it decides):",
        shown(first),
        "",
        "At 15,360 (told beside):",
        shown(beside),
        "",
        f"The best head by G at 960: {made['best']}.",
    ]
    lines += [f"  {rule}: {'yes' if held else 'no'}" for rule, held in made["holds"].items()]
    lines.append(f"Verdict: {made['verdict']}.")
    for name, kept in made["the kind kept over the answer"].items():
        lines.append(
            f"  ({name}) over (answer) by two standard errors, paired by game: "
            f"{'yes' if kept else 'no'}"
        )
    text = "\n".join(lines)
    args.out.write_text(text + "\n", encoding="utf8")
    Path(f"{args.out}.json").write_text(json.dumps(made, indent=1) + "\n", encoding="utf8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("features")
    making.add_argument("search", type=Path)
    making.add_argument("labels", type=Path)
    making.add_argument("out", type=Path)
    making.add_argument("--chunk", type=int, default=CHUNK)
    making.add_argument("--device", default="cuda")
    fitting = commands.add_parser("fit")
    fitting.add_argument("features", type=Path)
    fitting.add_argument("fitted", type=Path)
    fitting.add_argument("--head", choices=HEADS, required=True)
    fitting.add_argument("--epochs", type=int, default=50)
    fitting.add_argument("--rate", type=float, default=1e-3)
    fitting.add_argument("--minibatch", type=int, default=512)
    fitting.add_argument("--seed", type=int, default=2012)
    fitting.add_argument("--standardized", action="store_true")
    fitting.add_argument("--device", default="cuda")
    reading = commands.add_parser("read")
    reading.add_argument("features", type=Path)
    reading.add_argument("out", type=Path)
    for name in HEADS:
        reading.add_argument(f"--{name}", type=Path, required=True)
    reading.add_argument("--most", type=int, default=1500)
    reading.add_argument("--device", default="cuda")
    deciding = commands.add_parser("decide")
    deciding.add_argument("first", type=Path)
    deciding.add_argument("beside", type=Path)
    deciding.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "features":
        sys.path.insert(0, str(ROOT / "tools"))
    {"features": features, "fit": fit, "read": read, "decide": decide}[args.command](args)


if __name__ == "__main__":
    main()

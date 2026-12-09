"""What a card's record tells of what training wrote into its identity, beside its text
(experiments/2026-12-09-card-records-identities.md).

    OMP_NUM_THREADS=4 uv run python tools/card_identities.py \\
        runs/gen2-students-256-record/37m/student-mean/4096.pt --start-width 96 \\
        --output analysis/card-identities/37m-record.json

A card's identity is two rows, of the low and the high 16 bits of its passcode
(`CardIdentityEmbedding`). The low row of a card that no other card of the pool shares is
the card's own. What training wrote into it is the row less its untrained value. Every run
of the project draws its tables at seed 2012 (`tools/identity_keys.py`). A network widened
from another (`tools/widen_checkpoint.py`, `--start-width`) keeps that network's draw in its
first columns and its own draw in the rest. The part of the movement that a linear map of
the untrained key predicts is removed. What is left, read through the first layer of the
card's token (`placed_card_encoder`, the weights of the low row's columns), is the target.

Each card is described three ways:
- P, its printed data from the card database as the input carries it, set codes apart;
- T, its text's vector (`data/card-descriptions.npz`);
- R, its record (`tools/card_records.py`), a bag of names (`names`) weighted by TF-IDF
  and reduced to 256 numbers (`record_vectors`).

Ridge fits of the target are made on each set and on their sums. Every card is predicted by
the fit that did not see its group (its archetype, or its name). The fits are read by R²,
with errors by bootstrap over the groups.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.card_records import pool_codes

SEED = 2012
DATABASE = ROOT / "native" / "ygo-policies" / "vendor" / "BabelCdb" / "cards.cdb"
DESCRIPTIONS = ROOT / "data" / "card-descriptions.npz"
RECORDS = ROOT / "analysis" / "card-records" / "records.jsonl"
# The numbers kept of a record, as many as of a text.
WIDTH = 256
FOLDS = 10
INNER = 5
STRENGTHS = tuple(10.0 ** (-1 + 0.5 * step) for step in range(13))
DRAWS = 2000
SETS = ("P", "T", "R", "P+T", "P+R", "P+T+R")
# The seeds of the folds' other deals, told beside.
OTHER_DEALS = (2013, 2014, 2015, 2016)
# A declared effect's fields read bit by bit.
BIT_FIELDS = ("category", "range", "property", "property2")


# The untrained rows and the student's.


def untrained_low(width: int, start_width: int | None = None) -> np.ndarray:
    """The low identity table as a network of ``width`` began it, drawn at SEED. Where it
    was widened from a network of ``start_width``, that network's draw is in its first
    columns."""
    import torch

    from ygo_training.model import PolicyValueNet

    def drawn(embedding: int) -> torch.Tensor:
        # The identity's tables are the network's first parameters: its other widths do
        # not change their draw.
        torch.manual_seed(SEED)
        return PolicyValueNet(embedding).card_identity.low.weight.detach().clone()

    table = drawn(width)
    if start_width is not None:
        narrow = drawn(start_width)
        table[:, : narrow.shape[1]] = narrow
    return table.numpy()


def student(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """A checkpoint's low identity table, its card token's first weights of the low row's
    columns, and its identity's width."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["model"]
    low = state["card_identity.low.weight"].numpy()
    high = state["card_identity.high.weight"]
    reading = state["placed_card_encoder.0.weight"][:, : low.shape[1]].numpy()
    return low, reading, low.shape[1] + high.shape[1]


def moved_rows(low: np.ndarray, untrained: np.ndarray) -> np.ndarray:
    """Which rows training moved. Row 0, a card the seat cannot see, is never counted."""
    still = (low == untrained).all(axis=1)
    if still.mean() < 0.5:
        raise SystemExit(
            "most identity rows moved: this is not a network the seed and widths given began"
        )
    moved = ~still
    moved[0] = False
    return moved


def targets(
    low: np.ndarray, untrained: np.ndarray, reading: np.ndarray, codes: Sequence[int]
) -> tuple[dict[str, np.ndarray], float]:
    """Each card's targets, read through the card token's weights: what training wrote into
    its low row less what its key predicts of that (`movement`), the movement whole
    (`raw`), and the row whole (`whole`). Also the share of the movement's reading that the
    key predicts."""
    rows = np.array([code & 0xFFFF for code in codes])
    key = untrained[rows].astype(np.float64)
    movement = low[rows].astype(np.float64) - key
    fitted, *_ = np.linalg.lstsq(key, movement, rcond=None)
    left = movement - key @ fitted
    read = reading.astype(np.float64).T
    found = {
        "movement": left @ read,
        "raw": movement @ read,
        "whole": low[rows].astype(np.float64) @ read,
    }
    raw = found["raw"] - found["raw"].mean(axis=0)
    kept = found["movement"] - found["movement"].mean(axis=0)
    return found, float(1.0 - (kept**2).sum() / (raw**2).sum())


# The cards and their printed data.


class Database:
    """The card database's rows of the cards read."""

    def __init__(self, path: Path = DATABASE) -> None:
        connection = sqlite3.connect(path)
        self.data = {
            row[0]: row[1:]
            for row in connection.execute(
                "select id, alias, setcode, type, atk, def, level, race, attribute from datas"
            )
        }
        self.names = dict(connection.execute("select id, name from texts"))

    def kind(self, code: int) -> str:
        kind = self.data[code][2]
        return "monster" if kind & 0x1 else "spell" if kind & 0x2 else "trap"

    def group(self, code: int) -> str:
        """A card's group: its first set code's archetype, or where it has none its name,
        which a printing shares with its card."""
        setcode = self.data[code][1]
        for place in range(4):
            found = (setcode >> (16 * place)) & 0xFFFF
            if found:
                return f"archetype {found & 0xFFF:#x}"
        return f"name {self.names.get(code, code)}"

    def printed(self, codes: Sequence[int]) -> np.ndarray:
        """P: each flag of a card's type, its attribute and race one-hot, its level, rank or
        rating one-hot to 13, its ATK and DEF in thousands, and a flag of each that is `?`."""
        found = []
        for code in codes:
            _, _, kind, attack, defence, level, race, attribute = self.data[code]
            unknown_attack, unknown_defence = attack == -2, defence == -2
            found.append(
                [(kind >> bit) & 1 for bit in range(32)]
                + [(attribute >> bit) & 1 for bit in range(8)]
                + [(race >> bit) & 1 for bit in range(32)]
                + [int(min(level & 0xFF, 13) == value) for value in range(14)]
                + [
                    0.0 if unknown_attack else attack / 1000,
                    0.0 if unknown_defence else defence / 1000,
                    float(unknown_attack),
                    float(unknown_defence),
                ]
            )
        return np.array(found, dtype=np.float64)


def text_rows(codes: Sequence[int], path: Path = DESCRIPTIONS) -> tuple[np.ndarray, np.ndarray]:
    """T: each card's text vector, and its row of the table (0 where it has none)."""
    with np.load(path) as table:
        row = dict(zip(table["codes"].tolist(), table["rows"].tolist(), strict=True))
        rows = np.array([row.get(code, 0) for code in codes])
        return table["descriptions"].astype(np.float64)[rows], rows


# A record as a bag of names.


def calls(expression: Any) -> Iterator[str]:
    """Every call named in an expression of a record: each list whose first item is a
    name."""
    if isinstance(expression, dict):
        for value in expression.values():
            yield from calls(value)
    elif isinstance(expression, list):
        if expression and isinstance(expression[0], str):
            yield expression[0]
        for item in expression:
            yield from calls(item)


def _side(value: Any) -> str:
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else "?"


def zones(expression: Any) -> Iterator[str]:
    """The locations of both sides of every zones call in an expression."""
    if isinstance(expression, dict):
        for value in expression.values():
            yield from zones(value)
    elif isinstance(expression, list):
        if len(expression) >= 4 and expression[0] == "zones":
            yield f"zones:{_side(expression[2])}:{_side(expression[3])}"
        for item in expression:
            yield from zones(item)


def _bits(prefix: str, value: Any) -> Iterator[str]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        for bit in range(value.bit_length()):
            if (value >> bit) & 1:
                yield f"{prefix}:{bit}"


def effect_names(effect: dict[str, Any], prefix: str = "") -> Iterator[str]:
    """What an effect declares: its type, each bit of it, its event, both together, where
    it is registered, each bit of its category, range and properties, its functions, the
    procedure that made it and whether the engine did, its count limit, its target range
    and its value."""
    kind, event = effect.get("type"), effect.get("code")
    yield f"{prefix}type:{kind}"
    yield from _bits(f"{prefix}type", kind)
    yield f"{prefix}event:{event}"
    yield f"{prefix}type×event:{kind}:{event}"
    registered = effect.get("registered")
    if isinstance(registered, list):
        registered = registered[0] if registered else None
    yield f"{prefix}registered:{registered}"
    for field in BIT_FIELDS:
        yield from _bits(f"{prefix}{field}", effect.get(field))
    for function in effect.get("functions") or []:
        yield f"{prefix}function:{function}"
    if "procedure" in effect:
        yield f"{prefix}procedure:{effect['procedure']}"
    if effect.get("engine"):
        yield f"{prefix}engine"
    if "count_limit" in effect:
        limit = effect["count_limit"]
        limit = limit if isinstance(limit, list) else [limit]
        yield f"{prefix}count limit:{_side(limit[0] if limit else None)}"
        if len(limit) > 1 and limit[1] is not None:
            yield f"{prefix}count limit:code"
    if "target_range" in effect:
        sides = effect["target_range"]
        sides = (list(sides) if isinstance(sides, list) else []) + [None, None]
        yield f"{prefix}target range:{_side(sides[0])}:{_side(sides[1])}"
    if "value" in effect:
        value = effect["value"]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            yield f"{prefix}value:number"
        else:
            for call in calls(value):
                yield f"{prefix}value:{call}"


def event_names(event: Any) -> Iterator[str]:
    """What an event of an outcome tells: its kind; an action's name and every call named
    in what it acts on; an operation info's category; a pick's purpose and every call named
    in what it picks among; an effect made as it resolves; any other's calls."""
    if not isinstance(event, list) or not event or not isinstance(event[0], str):
        return
    kind = event[0]
    yield f"event:{kind}"
    if kind == "do" and len(event) > 1:
        yield f"do:{event[1]}"
        for call in calls(event[2:]):
            yield f"do:{event[1]}:{call}"
    elif kind in ("info", "maybe info") and len(event) > 1:
        yield f"info:{_side(event[1])}"
    elif kind == "pick" and len(event) > 1:
        yield f"pick:{event[1]}"
        for call in calls(event[2:]):
            yield f"pick:{call}"
    elif kind == "effect" and len(event) > 1:
        yield f"made:{event[1]}"
        if len(event) > 3 and isinstance(event[3], dict):
            yield from effect_names(event[3], "made ")
    else:
        for call in calls(event[1:]):
            yield f"{kind}:{call}"


def names(record: dict[str, Any]) -> Counter[str]:
    """A record as a bag of names (the record of the experiment, its recipe)."""
    bag: Counter[str] = Counter()
    for effect in record.get("effects") or []:
        bag.update(effect_names(effect))
        runs = effect.get("runs") or {}
        for question in runs.get("asked") or []:
            bag.update(f"ask:{call}" for call in calls(question))
        for outcome in runs.get("outcomes") or []:
            bag[f"ended:{outcome.get('ended')}"] += 1
            for event in outcome.get("events") or []:
                bag.update(event_names(event))
    for found in record.get("filters") or []:
        if isinstance(found, dict):
            bag.update(f"filter:{call}" for call in calls(found.get("terms")))
    for action in record.get("card") or []:
        if isinstance(action, list) and len(action) > 1 and action[0] == "do":
            bag[f"card:{action[1]}"] += 1
    for procedure in record.get("procedures") or []:
        if isinstance(procedure, list) and procedure:
            bag[f"procedure:{procedure[0]}"] += 1
    for kind in record.get("lists") or {}:
        bag[f"lists:{kind}"] += 1
    bag.update(zones([record.get("effects"), record.get("filters"), record.get("card")]))
    return bag


def record_vectors(bags: Sequence[Counter[str]], width: int = WIDTH) -> np.ndarray:
    """The bags as TF-IDF vectors of length one, reduced to ``width`` numbers by their
    leading directions, each number set to mean 0 and spread 1 over the bags. An empty bag
    is a vector of zeros before the numbers are set."""
    vocabulary = sorted({name for bag in bags for name in bag})
    index = {name: place for place, name in enumerate(vocabulary)}
    count = len(bags)
    documents = np.zeros(len(vocabulary))
    for bag in bags:
        for name in bag:
            documents[index[name]] += 1
    idf = np.log((1 + count) / (1 + documents)) + 1
    rows = []
    for bag in bags:
        places = np.array([index[name] for name in bag], dtype=np.int64)
        values = np.array([1 + np.log(bag[name]) for name in bag]) * idf[places]
        length = np.linalg.norm(values)
        rows.append((places, values / length if length > 0 else values))
    # The bags' Gram matrix, worked out a block of names at a time.
    gram = np.zeros((count, count))
    block = 2048
    for start in range(0, len(vocabulary), block):
        dense = np.zeros((count, min(block, len(vocabulary) - start)))
        for row, (places, values) in enumerate(rows):
            inside = (places >= start) & (places < start + block)
            dense[row, places[inside] - start] = values[inside]
        gram += dense @ dense.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1][:width]
    coordinates = eigenvectors[:, order] * np.sqrt(np.clip(eigenvalues[order], 0.0, None))
    spread = coordinates.std(axis=0)
    return (coordinates - coordinates.mean(axis=0)) / np.where(spread > 0, spread, 1.0)


# The fits.


def deal(groups: Sequence[str], folds: int, seed: int) -> np.ndarray:
    """Each card's fold. Groups go largest first, each to the fold with the fewest cards.
    Groups of one size go in an order drawn at ``seed``."""
    sizes = Counter(groups)
    ordered = sorted(sizes)
    drawn = np.random.default_rng(seed).permutation(len(ordered))
    place = {group: int(drawn[at]) for at, group in enumerate(ordered)}
    held = [0] * folds
    fold = {}
    for group in sorted(ordered, key=lambda name: (-sizes[name], place[name])):
        chosen = min(range(folds), key=lambda at: (held[at], at))
        fold[group] = chosen
        held[chosen] += sizes[group]
    return np.array([fold[group] for group in groups])


def standardized(fitted: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Each feature less its mean and over its spread on the fitted cards. A feature that
    does not vary there is dropped."""
    mean, spread = fitted.mean(axis=0), fitted.std(axis=0)
    keep = spread > 1e-9
    return [(found[:, keep] - mean[keep]) / spread[keep] for found in (fitted, *others)]


def ridge(
    x: np.ndarray, ys: Sequence[np.ndarray], new: np.ndarray, strengths: Sequence[float]
) -> list[list[np.ndarray]]:
    """For each target of ``ys``, the predictions at ``new`` of ridge fits on ``x`` at each
    strength, each fit with its intercept."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    projected = new @ vt.T
    found = []
    for y in ys:
        mean = y.mean(axis=0)
        uy = u.T @ (y - mean)
        found.append([projected @ ((s / (s**2 + a))[:, None] * uy) + mean for a in strengths])
    return found


def predicted(
    x: np.ndarray,
    ys: Sequence[np.ndarray],
    groups: Sequence[str],
    folds: np.ndarray,
    seed: int = SEED,
) -> tuple[list[np.ndarray], list[list[float]]]:
    """Each card's prediction of each target by the fit of the other folds. Each fit's
    strength is chosen within its cards by INNER grouped folds, the least squared error
    over every output. Also the strengths chosen, by target and fold."""
    out = [np.zeros_like(y) for y in ys]
    chosen: list[list[float]] = [[] for _ in ys]
    for fold in sorted(set(folds.tolist())):
        test = folds == fold
        fitted = np.flatnonzero(~test)
        inner = deal([groups[at] for at in fitted], INNER, seed)
        errors = np.zeros((len(ys), len(STRENGTHS)))
        for part in range(INNER):
            held = fitted[inner == part]
            kept = fitted[inner != part]
            fit_x, held_x = standardized(x[kept], x[held])
            paths = ridge(fit_x, [y[kept] for y in ys], held_x, STRENGTHS)
            for target, path in enumerate(paths):
                for at, guess in enumerate(path):
                    errors[target, at] += ((ys[target][held] - guess) ** 2).sum()
        fit_x, test_x = standardized(x[~test], x[test])
        for target, y in enumerate(ys):
            strength = STRENGTHS[int(np.argmin(errors[target]))]
            out[target][test] = ridge(fit_x, [y[~test]], test_x, [strength])[0][0]
            chosen[target].append(strength)
    return out, chosen


# The readings.


def r2(y: np.ndarray, guess: np.ndarray, weights: np.ndarray | None = None) -> float:
    """1 less the total squared error over the outputs, over the total variance around the
    mean of the cards read, each card counted by its weight."""
    weights = np.ones(len(y)) if weights is None else weights
    mean = (weights[:, None] * y).sum(axis=0) / weights.sum()
    total = (weights * ((y - mean) ** 2).sum(axis=1)).sum()
    return float(1.0 - (weights * ((y - guess) ** 2).sum(axis=1)).sum() / total)


class Bootstrap:
    """Draws of the groups with replacement, each card counted as often as its group is
    drawn. Each R² is read on a draw's cards with the predictions fixed."""

    def __init__(self, groups: Sequence[str], draws: int = DRAWS, seed: int = SEED) -> None:
        names_ = sorted(set(groups))
        place = {name: at for at, name in enumerate(names_)}
        of_card = np.array([place[group] for group in groups])
        rng = np.random.default_rng(seed)
        drawn = rng.integers(0, len(names_), size=(draws, len(names_)))
        counts = np.stack([np.bincount(row, minlength=len(names_)) for row in drawn])
        self.weights = counts[:, of_card].astype(np.float64)

    def r2s(self, y: np.ndarray, guesses: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Each guess's R² in every draw."""
        total_weight = self.weights.sum(axis=1)
        squares = self.weights @ (y**2).sum(axis=1)
        sums = self.weights @ y
        total = squares - (sums**2).sum(axis=1) / total_weight
        return {
            name: 1.0 - self.weights @ ((y - guess) ** 2).sum(axis=1) / total
            for name, guess in guesses.items()
        }


def beside_text(gain: float, error: float, text_gain: float) -> tuple[str, float]:
    """Reading 1, the record beside the text, and its bar τ."""
    bar = max(0.005, 0.1 * text_gain)
    if gain - 2 * error > 0 and gain >= bar:
        return "adds", bar
    if gain + 2 * error < bar:
        return "adds nothing", bar
    return "not decided", bar


def in_place_of_text(difference: float, error: float) -> str:
    """Reading 2, the record in place of the text."""
    if difference - 2 * error > 0:
        return "better"
    if difference + 2 * error < 0:
        return "worse"
    return "as good"


def retrieval(y: np.ndarray, guess: np.ndarray) -> dict[str, float]:
    """Each card's own target's rank among the cards' targets by cosine with its
    prediction, both less the cards' mean target: the median rank and the share in the
    first ten."""
    centre = y.mean(axis=0)
    guessed, true = guess - centre, y - centre
    guessed = guessed / (np.linalg.norm(guessed, axis=1, keepdims=True) + 1e-12)
    true = true / (np.linalg.norm(true, axis=1, keepdims=True) + 1e-12)
    cosines = guessed @ true.T
    rank = (cosines > np.diag(cosines)[:, None]).sum(axis=1) + 1
    return {"median rank": float(np.median(rank)), "first ten": float((rank <= 10).mean())}


def readings(
    y: np.ndarray, guesses: dict[str, np.ndarray], groups: Sequence[str], decides: bool
) -> dict[str, Any]:
    """The R² of each set with its error, G and D with theirs, and the text's gain over the
    printed data; where ``decides``, the marks' readings."""
    drawn = Bootstrap(groups).r2s(y, guesses)
    found: dict[str, Any] = {
        "cards": len(y),
        "r2": {
            name: {"value": r2(y, guess), "error": float(drawn[name].std(ddof=1))}
            for name, guess in guesses.items()
        },
    }

    def difference(first: str, second: str) -> dict[str, float]:
        return {
            "value": found["r2"][first]["value"] - found["r2"][second]["value"],
            "error": float((drawn[first] - drawn[second]).std(ddof=1)),
        }

    found["G"] = difference("P+T+R", "P+T")
    found["D"] = difference("P+R", "P+T")
    found["text gain"] = difference("P+T", "P")
    found["record gain"] = difference("P+R", "P")
    if decides:
        verdict, bar = beside_text(
            found["G"]["value"], found["G"]["error"], found["text gain"]["value"]
        )
        found["reading 1"] = {"verdict": verdict, "bar": bar}
        found["reading 2"] = {"verdict": in_place_of_text(found["D"]["value"], found["D"]["error"])}
    return found


def features(printed: np.ndarray, text: np.ndarray, record: np.ndarray) -> dict[str, np.ndarray]:
    parts = {"P": printed, "T": text, "R": record}
    return {name: np.hstack([parts[part] for part in name.split("+")]) for name in SETS}


def measure(
    checkpoint: Path,
    start_width: int | None,
    records: Path = RECORDS,
    database: Path = DATABASE,
    descriptions: Path = DESCRIPTIONS,
) -> dict[str, Any]:
    pool = pool_codes()
    cards = Database(database)
    low, reading, width = student(checkpoint)
    untrained = untrained_low(width, start_width)
    moved = moved_rows(low, untrained)
    # Each record read as its bag of names and whether it holds an effect, one at a time.
    bags: dict[int, Counter[str]] = {}
    effects: dict[int, bool] = {}
    with records.open(encoding="utf8") as lines:
        for line in lines:
            if line.strip():
                record = json.loads(line)
                bags[int(record["code"])] = names(record)
                effects[int(record["code"])] = bool(record.get("effects"))
    described = [code for code in pool if bags.get(code)]
    vectors = dict(zip(described, record_vectors([bags[code] for code in described]), strict=True))
    lows = Counter(code & 0xFFFF for code in pool)
    _, text_row = text_rows(pool, descriptions)
    has_text = dict(zip(pool, (text_row > 0).tolist(), strict=True))
    counts = {"pool": len(pool)}
    sample = [code for code in pool if lows[code & 0xFFFF] == 1]
    counts["own low row"] = len(sample)
    sample = [code for code in sample if moved[code & 0xFFFF]]
    counts["moved"] = len(sample)
    sample = [code for code in sample if effects.get(code)]
    counts["an effect recorded"] = len(sample)
    sample = [code for code in sample if has_text[code]]
    counts["a text vector"] = len(sample)

    groups = [cards.group(code) for code in sample]
    kinds = np.array([cards.kind(code) for code in sample])
    text, _ = text_rows(sample, descriptions)
    sets = features(cards.printed(sample), text, np.array([vectors[code] for code in sample]))
    wanted, key_share = targets(low, untrained, reading, sample)
    names_ = list(wanted)
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "start width": start_width,
        "counts": counts,
        "kinds": dict(Counter(kinds.tolist())),
        "groups": len(set(groups)),
        "archetypes": len({group for group in groups if group.startswith("archetype")}),
        "cards in archetypes": sum(group.startswith("archetype") for group in groups),
        "record names": len({name for code in described for name in bags[code]}),
        "records reduced": len(described),
        "key's share of the movement": key_share,
        "target variance": {
            name: float(((y - y.mean(axis=0)) ** 2).sum(axis=1).mean())
            for name, y in wanted.items()
        },
    }
    folds = deal(groups, FOLDS, SEED)
    guesses: dict[str, dict[str, np.ndarray]] = {name: {} for name in names_}
    strengths: dict[str, dict[str, list[float]]] = {name: {} for name in names_}
    for name, x in sets.items():
        out, chosen = predicted(x, [wanted[target] for target in names_], groups, folds)
        for target, guess, picked in zip(names_, out, chosen, strict=True):
            guesses[target][name] = guess
            strengths[target][name] = picked
        print(f"{name}: fitted", file=sys.stderr, flush=True)
    report["targets"] = {
        target: readings(wanted[target], guesses[target], groups, target == "movement")
        for target in names_
    }
    report["strengths"] = strengths["movement"]
    report["by kind"] = {}
    for kind in ("monster", "spell", "trap"):
        inside = np.flatnonzero(kinds == kind)
        report["by kind"][kind] = readings(
            wanted["movement"][inside],
            {name: guess[inside] for name, guess in guesses["movement"].items()},
            [groups[at] for at in inside],
            False,
        )
    report["retrieval"] = {
        name: retrieval(wanted["movement"], guesses["movement"][name])
        for name in ("P+T", "P+R", "P+T+R")
    }
    report["other deals"] = {}
    sums = ("P", "P+T", "P+R", "P+T+R")
    for seed in OTHER_DEALS:
        dealt = deal(groups, FOLDS, seed)
        read = {}
        for name in sums:
            out, _ = predicted(sets[name], [wanted["movement"]], groups, dealt, seed)
            read[name] = r2(wanted["movement"], out[0])
        read["G"] = read["P+T+R"] - read["P+T"]
        read["D"] = read["P+R"] - read["P+T"]
        report["other deals"][str(seed)] = read
        print(f"deal {seed}: read", file=sys.stderr, flush=True)
    return report


def summary(report: dict[str, Any]) -> str:
    lines = [f"{report['checkpoint']}", f"cards: {report['counts']}, kinds {report['kinds']}"]
    lines.append(
        f"groups {report['groups']} ({report['archetypes']} archetypes, "
        f"{report['cards in archetypes']} cards in them); record names {report['record names']}"
    )
    share = report["key's share of the movement"]
    lines.append(f"the key predicts {share:.3f} of the movement's reading")
    for target, read in report["targets"].items():
        lines.append(f"\n{target} ({read['cards']} cards)")
        for name, value in read["r2"].items():
            lines.append(f"  R² {name:6} {value['value']:+.4f} ± {value['error']:.4f}")
        for name in ("text gain", "record gain", "G", "D"):
            lines.append(f"  {name:11} {read[name]['value']:+.4f} ± {read[name]['error']:.4f}")
        if "reading 1" in read:
            lines.append(
                f"  reading 1, the record beside the text: {read['reading 1']['verdict']} "
                f"(bar {read['reading 1']['bar']:.4f})"
            )
            lines.append(
                f"  reading 2, the record in place of the text: {read['reading 2']['verdict']}"
            )
    lines.append("\nby kind (movement)")
    for kind, read in report["by kind"].items():
        values = ", ".join(f"{name} {value['value']:+.4f}" for name, value in read["r2"].items())
        lines.append(
            f"  {kind} ({read['cards']}): {values}; G {read['G']['value']:+.4f} ± "
            f"{read['G']['error']:.4f}, D {read['D']['value']:+.4f} ± {read['D']['error']:.4f}"
        )
    lines.append(
        "retrieval (movement): "
        + "; ".join(
            f"{name} median rank {value['median rank']:.0f}, first ten {value['first ten']:.3f}"
            for name, value in report["retrieval"].items()
        )
    )
    for seed, read in report["other deals"].items():
        lines.append(
            f"deal {seed}: " + ", ".join(f"{name} {value:+.4f}" for name, value in read.items())
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--start-width",
        type=int,
        help="the identity width of the network this one was widened from, if it was",
    )
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = measure(args.checkpoint, args.start_width, records=args.records)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(summary(report))


if __name__ == "__main__":
    main()

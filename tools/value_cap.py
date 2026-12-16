"""The value's cap, offline: the game, the data or the network's reading of cards
(experiments/2026-12-15-value-cap-offline.md), and on its duels the attention block's shape
screened (experiments/2026-12-16-attention-block-screen.md).

    YGO_EXTRA_DECKS=LISTS .venv/bin/python tools/value_cap.py play CHECKPOINT --lists LISTS --output DIR
    YGO_EXTRA_DECKS=LISTS .venv/bin/python tools/value_cap.py deals CHECKPOINT --lists LISTS --output DIR
    .venv/bin/python tools/value_cap.py fit DIR --view seat --shape mean --duels 80000 --seed 1
    .venv/bin/python tools/value_cap.py report DIR

``play``: the duels. CHECKPOINT against itself on the lists of LISTS, both seats drawing their
answers as in training, a fresh deal each: two lists drawn at random, the one sitting first at
random, a seed of its own. In rollouts of ``--chunk``. Of each duel one seat at random, and of its
decisions its first and ``--kept`` less one drawn at random from the rest; of each, the seat's view
and the whole view (``whole_deck`` 5) as the model is given them, only what a value reads, with the
turn, the seat's result and the checkpoint's own value as played. Written to DIR/data, a rollout at
a time, so that it goes on from where it stood when started again.

``deals``: ``--deals`` deals drawn the same way, each played ``--plays`` times by CHECKPOINT
against itself, the answers drawn afresh each time: the results, for the deal's share
(DIR/deals.npz).

``fit``: a value alone from nothing on DIR's duels, of the view and shape asked, taught on the
first ``--duels`` duels, stopped on the stopping duels, its estimates of the read duels written
(DIR/fits/VIEW-SHAPE-DUELS-sSEED). The shapes: (a) `mean`, (b) `groups`, (c) `attention`, (a) as
wide `wide`, and (c)'s variants of the screen (ATTENTION).

``report``: the readings fixed in the record, of every fit made, beside the checkpoint's own value
and the deal's share (DIR/report.txt).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import itertools
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Rollout seeds of this experiment's own: a duel's deal is its rollout's seed plus its place.
ROLLOUT_BASE = 1_500_000
DEALS_BASE = ROLLOUT_BASE + 300_000
PLAYS_BASE = ROLLOUT_BASE + 400_000
STRIDE = 1_024
TAG = 20261215
WHOLE_DECK = 5
HISTORY = 32
LIMIT = 4_096
# The places a card is packed under (ygo-model-input's `view::location`): Deck, hand, Monster
# Zone, Spell & Trap Zone, Graveyard, banished, Extra Deck, overlay.
GROUP_LOCATIONS = (1, 2, 3, 4, 5, 6, 7, 8)
VIEWS = ("seat", "whole")
# (c) and its variants, the attention block's shape screened (experiments/2026-12-16-attention-
# block-screen.md): its layers, its width (each card brought to it, four heads, a feedforward
# twice as wide), how the attended cards are summed up for the state (their mean, or a learned
# summary token reading them) and which cards attend (every card of the view, or the cards in
# the Monster and Spell & Trap Zones alone, every card's plain mean beside them).
ATTENTION = {
    "attention": (2, 96, "mean", "every"),
    "attention-1": (1, 96, "mean", "every"),
    "attention-4": (4, 96, "mean", "every"),
    "attention-192": (2, 192, "mean", "every"),
    "attention-token": (2, 96, "token", "every"),
    "attention-field": (2, 96, "mean", "field"),
}
SHAPES = (
    "mean",
    "groups",
    "attention",
    "wide",
    *(shape for shape in ATTENTION if shape != "attention"),
)
# (a) with its state's and value's layers this wide: as many parameters as (b) and (c) have
# beside the card identities, the control of their size.
WIDE = 286
# The places of the field (ygo-model-input's `view::location`), as `individual-tokens` reads them.
FIELD_LOCATIONS = (3, 4)
STAGES = ((1, 2), (3, 4), (5, 6), (7, 10), (11, 10_000))

CARD_FIELDS = {
    "card": ("int32", ()),
    "categories": ("int16", (8,)),
    "controller": ("uint8", ()),
    "location": ("uint8", ()),
    "position": ("uint8", ()),
    "numeric": ("float32", (17,)),
    "status": ("float32", (13,)),
}
CONTEXT_FIELDS = {**CARD_FIELDS, "mask": ("uint8", ())}
POSITION_FIELDS = {
    "duel": ("int32", ()),
    "seat": ("int8", ()),
    "first": ("uint8", ()),
    "decision": ("int16", ()),
    "turn": ("int16", ()),
    "result": ("int8", ()),
    "head": ("float32", ()),
    "phase": ("uint8", ()),
    "decision_kind": ("uint8", ()),
    "decision_hint": ("uint8", ()),
    "scalars": ("float32", (24,)),
    "history_lengths": ("uint8", ()),
    "history_card": ("int32", (HISTORY,)),
    "history_kind": ("uint8", (HISTORY,)),
    "history_location": ("uint8", (HISTORY,)),
    "history_scalars": ("float32", (HISTORY, 2)),
    **{f"{view}_lengths": ("int16", ()) for view in VIEWS},
    **{
        f"{view}_context_{name}": (dtype, (7, *tail))
        for view in VIEWS
        for name, (dtype, tail) in CONTEXT_FIELDS.items()
    },
}
CARD_ARRAYS = {f"{view}_{name}": field for view in VIEWS for name, field in CARD_FIELDS.items()}
# What is kept of a position beside what the model reads.
NOTED = ("duel", "seat", "first", "decision", "turn", "result", "head")


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1))
    os.replace(temporary, path)


def _lists(folder: Path) -> list[str]:
    found = sorted(path.stem for path in folder.glob("tl-*.ydk"))
    if not found:
        raise SystemExit(f"No list in {folder}")
    return found


def _result(trajectory: dict[str, Any], seat: int) -> int:
    """The seat's result: 1 a win, -1 a loss, 0 a draw or a duel cut at the limit."""
    winner = trajectory.get("winner")
    if not trajectory.get("terminal") or winner not in (0, 1):
        return 0
    return 1 if int(winner) == seat else -1


def _games(
    lists: list[str], rollout: int, count: int, generator: np.random.Generator
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """``count`` duels of seed B against itself, each two lists drawn at random, the list in
    seat 0 drawn too, and the seat kept of each."""
    learners = generator.integers(len(lists), size=count)
    opponents = generator.integers(len(lists), size=count)
    places = generator.integers(2, size=count)
    kept = generator.integers(2, size=count)
    games = [
        {
            "index": place,
            "episode_index": place,
            "worker": 0,
            "seed": rollout + place,
            "learner": lists[int(learners[place])],
            "opponent": lists[int(opponents[place])],
            "learner_player": int(places[place]),
            "other": "self",
        }
        for place in range(count)
    ]
    return games, kept


def _arrays(
    seat: dict[str, np.ndarray], whole: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """What a value reads of the packed decisions, in the stored types: by position, and each
    view's cards one after another."""
    from ygo_training.schema import SCALARS

    by_position: dict[str, np.ndarray] = {}
    cards: dict[str, np.ndarray] = {}
    if seat["history_card"].shape[1] > HISTORY:
        raise SystemExit(f"A history of {seat['history_card'].shape[1]} steps, over {HISTORY}")
    for name in ("phase", "decision_kind", "decision_hint", "scalars", "history_lengths"):
        by_position[name] = seat[name]
    for name in ("history_card", "history_kind", "history_location", "history_scalars"):
        by_position[name] = _padded(seat[name], HISTORY)
    turn = SCALARS.index("turn")
    by_position["turn"] = np.rint(seat["scalars"][:, turn] * 100)
    for view, arrays in (("seat", seat), ("whole", whole)):
        lengths = arrays["state_lengths"]
        by_position[f"{view}_lengths"] = lengths
        present = np.arange(arrays["state_card"].shape[1])[None, :] < lengths[:, None]
        for name in CARD_FIELDS:
            cards[f"{view}_{name}"] = arrays[f"state_{name}"][present]
        for name in CONTEXT_FIELDS:
            by_position[f"{view}_context_{name}"] = _padded(arrays[f"context_{name}"], 7)
    if by_position["history_lengths"].max(initial=0) > HISTORY:
        raise SystemExit("A history longer than its width")
    stored = {
        name: np.ascontiguousarray(array, dtype=POSITION_FIELDS[name][0])
        for name, array in by_position.items()
    }
    for name, array in by_position.items():
        if not np.array_equal(stored[name].astype(array.dtype), array):
            raise SystemExit(f"{name} does not keep its values in {POSITION_FIELDS[name][0]}")
    kept = {
        name: np.ascontiguousarray(array, dtype=CARD_ARRAYS[name][0])
        for name, array in cards.items()
    }
    for name, array in cards.items():
        if not np.array_equal(kept[name].astype(array.dtype), array):
            raise SystemExit(f"{name} does not keep its values in {CARD_ARRAYS[name][0]}")
    return stored, kept


def _padded(array: np.ndarray, width: int) -> np.ndarray:
    """``array`` with its second axis padded with zeros to ``width``."""
    if array.shape[1] > width:
        raise SystemExit(f"{array.shape[1]} slots, over {width}")
    padded = np.zeros((array.shape[0], width, *array.shape[2:]), dtype=array.dtype)
    padded[:, : array.shape[1]] = array
    return padded


class Store:
    """DIR/data: each array a file of its rows one after another, and index.json, which says
    how many rollouts, positions and cards of each view are in them."""

    def __init__(self, folder: Path, described: dict[str, Any]):
        self.folder = folder / "data"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path = self.folder / "index.json"
        fields = {
            name: [dtype, list(tail)]
            for name, (dtype, tail) in {**POSITION_FIELDS, **CARD_ARRAYS}.items()
        }
        if self.index_path.is_file():
            self.index = json.loads(self.index_path.read_text())
            if self.index["described"] != described or self.index["fields"] != fields:
                raise SystemExit(f"{self.index_path} was played otherwise")
        else:
            self.index = {
                "described": described,
                "fields": fields,
                "chunks": 0,
                "positions": 0,
                "cards": {view: 0 for view in VIEWS},
                "without": 0,
                "cut": 0,
                "seconds": 0.0,
            }
        # Rows written past the index's count, by a rollout stopped as it was written, go.
        for name, (dtype, tail) in {**POSITION_FIELDS, **CARD_ARRAYS}.items():
            count = (
                self.index["positions"]
                if name in POSITION_FIELDS
                else self.index["cards"][name.split("_", 1)[0]]
            )
            size = count * np.dtype(dtype).itemsize * int(np.prod(tail, dtype=np.int64))
            path = self.folder / f"{name}.bin"
            with open(path, "ab") as handle:
                handle.truncate(size)

    def append(
        self,
        positions: dict[str, np.ndarray],
        cards: dict[str, np.ndarray],
        noted: dict[str, Any],
    ) -> None:
        if set(positions) != set(POSITION_FIELDS) or set(cards) != set(CARD_ARRAYS):
            raise SystemExit("A rollout's arrays are not the store's")
        for name, array in {**positions, **cards}.items():
            with open(self.folder / f"{name}.bin", "ab") as handle:
                handle.write(np.ascontiguousarray(array).tobytes())
                handle.flush()
                os.fsync(handle.fileno())
        self.index["chunks"] += 1
        self.index["positions"] += len(positions["duel"])
        for view in VIEWS:
            self.index["cards"][view] += len(cards[f"{view}_card"])
        for name, value in noted.items():
            self.index[name] += value
        _write_json(self.index_path, self.index)


def _trim() -> None:
    """glibc's malloc gives back to the system the memory it holds free, where it is glibc's."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _rollout(
    pool: Any,
    model: Any,
    sampled_games: Any,
    args: argparse.Namespace,
    lists: list[str],
    chunk: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int, int]:
    """The positions kept of one rollout's duels: their positions' and cards' arrays, then how
    many of its duels gave the seat kept no decision and how many were cut. Everything else of
    its duels is let go when it returns."""
    rollout = (ROLLOUT_BASE + chunk) * STRIDE
    generator = np.random.default_rng([TAG, chunk])
    games, kept = _games(lists, rollout, args.chunk, generator)
    trajectories, _ = sampled_games(
        pool,
        model,
        args.device,
        learner=lists[0],
        games=games,
        limit=LIMIT,
        rollout_seed=rollout,
        temperature=1.0,
        whole=True,
        whole_deck=WHOLE_DECK,
    )
    rows: list[int] = []
    noted: dict[str, list[float]] = {
        "duel": [], "seat": [], "first": [], "decision": [], "result": [], "head": []
    }  # fmt: skip
    without = cut = 0
    for place, trajectory in enumerate(trajectories):
        seat = int(kept[place])
        steps = [step for step in trajectory["steps"] if int(step["player"]) == seat]
        cut += not trajectory.get("terminal")
        if not steps:
            without += 1
            continue
        drawn = np.random.default_rng([TAG, chunk, place]).permutation(len(steps) - 1)
        chosen = [0, *sorted(int(index) + 1 for index in drawn[: args.kept - 1])]
        result = _result(trajectory, seat)
        for index in chosen:
            rows.append(int(steps[index]["row"]))
            noted["duel"].append(chunk * args.chunk + place)
            noted["seat"].append(seat)
            noted["first"].append(index == 0)
            noted["decision"].append(index)
            noted["result"].append(result)
            noted["head"].append(float(steps[index]["value"]))
    parts_positions: list[dict[str, np.ndarray]] = []
    parts_cards: list[dict[str, np.ndarray]] = []
    for start in range(0, len(rows), args.batch):
        part = rows[start : start + args.batch]
        positions, cards = _arrays(pool.batch(part), pool.batch(part, whole=True))
        parts_positions.append(positions)
        parts_cards.append(cards)
    pool.forget()
    positions = {
        name: np.concatenate([part[name] for part in parts_positions])
        for name in parts_positions[0]
    }
    for name, values in noted.items():
        positions[name] = np.asarray(values, dtype=POSITION_FIELDS[name][0])
    cards = {name: np.concatenate([part[name] for part in parts_cards]) for name in parts_cards[0]}
    return positions, cards, without, cut


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, sampled_games

    if os.environ.get("YGO_EXTRA_DECKS") != str(args.lists):
        raise SystemExit("YGO_EXTRA_DECKS must name LISTS")
    torch.set_num_threads(args.torch_threads)
    lists = _lists(args.lists)
    total = args.train + args.stop + args.read
    if total % args.chunk or args.chunk > STRIDE:
        raise SystemExit("The duels come in rollouts of CHUNK, at most 1,024 each")
    described = {
        "checkpoint": str(args.checkpoint),
        "lists": len(lists),
        "chunk": args.chunk,
        "train": args.train,
        "stop": args.stop,
        "read": args.read,
        "kept": args.kept,
        "whole_deck": WHOLE_DECK,
        "temperature": 1.0,
        "limit": LIMIT,
    }
    store = Store(args.output, described)
    model, _ = load_inference_model(args.checkpoint, device=args.device)
    slots = -(-args.chunk // args.threads)
    slots = -(-slots // args.groups) * args.groups
    with DuelPool(ROOT, threads=args.threads, slots=slots, groups=args.groups) as pool:
        for chunk in range(store.index["chunks"], total // args.chunk):
            started = time.perf_counter()
            positions, cards, without, cut = _rollout(
                pool, model, sampled_games, args, lists, chunk
            )
            seconds = time.perf_counter() - started
            store.append(positions, cards, {"without": without, "cut": cut, "seconds": seconds})
            print(
                f"{time.strftime('%H:%M:%S')} rollout {chunk + 1} of {total // args.chunk}: "
                f"{len(positions['duel'])} positions, {len(cards['seat_card'])} and "
                f"{len(cards['whole_card'])} cards, {cut} cut, {without} without a decision; "
                f"{seconds:.1f} s",
                flush=True,
            )
            # What is left of a rollout is let go, and the memory malloc keeps of it given back,
            # before the next is played: its duels are not kept alive beside the next one's.
            del positions, cards
            gc.collect()
            _trim()


def deals(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, sampled_games

    if os.environ.get("YGO_EXTRA_DECKS") != str(args.lists):
        raise SystemExit("YGO_EXTRA_DECKS must name LISTS")
    if args.deals > STRIDE:
        raise SystemExit("At most 1,024 deals")
    torch.set_num_threads(args.torch_threads)
    lists = _lists(args.lists)
    output = args.output / "deals.npz"
    model, _ = load_inference_model(args.checkpoint, device=args.device)
    games, _ = _games(lists, DEALS_BASE * STRIDE, args.deals, np.random.default_rng([TAG, 1]))
    results = np.zeros((args.deals, args.plays), dtype=np.int8)
    slots = -(-args.deals // args.threads)
    slots = -(-slots // args.groups) * args.groups
    started = time.perf_counter()
    with DuelPool(ROOT, threads=args.threads, slots=slots, groups=args.groups) as pool:
        for play in range(args.plays):
            trajectories, _ = sampled_games(
                pool,
                model,
                args.device,
                learner=lists[0],
                games=games,
                limit=LIMIT,
                rollout_seed=(PLAYS_BASE + play) * STRIDE,
                temperature=1.0,
            )
            pool.forget()
            results[:, play] = [_result(trajectory, 0) for trajectory in trajectories]
            print(
                f"{time.strftime('%H:%M:%S')} play {play + 1} of {args.plays}: "
                f"{time.perf_counter() - started:.0f} s",
                flush=True,
            )
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        results=results,
        learner=np.array([game["learner"] for game in games]),
        opponent=np.array([game["opponent"] for game in games]),
        learner_player=np.array([game["learner_player"] for game in games]),
        seed=np.array([game["seed"] for game in games]),
    )


class Data:
    """DIR/data's positions of one view, mapped from their files: whole batches of the arrays a
    value reads, as the model is given them."""

    def __init__(self, folder: Path, view: str):
        index = json.loads((folder / "data" / "index.json").read_text())
        self.described = index["described"]
        count = index["positions"]
        cards = index["cards"][view]

        def mapped(name: str, rows: int) -> np.ndarray:
            dtype, tail = index["fields"][name]
            return np.memmap(
                folder / "data" / f"{name}.bin", dtype=dtype, mode="r", shape=(rows, *tail)
            )

        self.count = count
        self.view = view
        self.positions = {
            name: mapped(name, count)
            for name in POSITION_FIELDS
            if not name.startswith(tuple(f"{other}_" for other in VIEWS))
            or name.startswith(f"{view}_")
        }
        self.lengths = np.asarray(self.positions[f"{view}_lengths"], dtype=np.int64)
        self.offsets = np.zeros(count + 1, dtype=np.int64)
        np.cumsum(self.lengths, out=self.offsets[1:])
        if self.offsets[-1] != cards:
            raise SystemExit(f"The {view} view's cards are {cards}, its lengths {self.offsets[-1]}")
        self.cards = {name: mapped(f"{view}_{name}", cards) for name in CARD_FIELDS}
        self.duel = np.asarray(self.positions["duel"], dtype=np.int64)

    def where(self, first: int, last: int) -> np.ndarray:
        """The positions of the duels from ``first`` to before ``last``."""
        return np.arange(
            np.searchsorted(self.duel, first, side="left"),
            np.searchsorted(self.duel, last, side="left"),
        )

    def batch(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        lengths = self.lengths[rows]
        width = max(int(lengths.max(initial=0)), 1)
        present = np.arange(width)[None, :] < lengths[:, None]
        at = np.where(present, self.offsets[rows][:, None] + np.arange(width)[None, :], 0)
        batch: dict[str, np.ndarray] = {"state_lengths": lengths}
        for name, array in self.cards.items():
            values = np.asarray(array[at.ravel()]).reshape(len(rows), width, *array.shape[1:])
            values[~present] = 0
            batch[f"state_{name}"] = values
        for name, array in self.positions.items():
            if name.startswith(f"{self.view}_context_"):
                batch["context_" + name[len(f"{self.view}_context_") :]] = np.asarray(array[rows])
            elif not name.startswith(f"{self.view}_") and name not in NOTED:
                batch[name] = np.asarray(array[rows])
        return batch


def tensors(batch: dict[str, np.ndarray], device: str) -> dict[str, Any]:
    """The arrays as the model reads them: indices as int64, masks as bool, the rest float32."""
    import torch

    out = {}
    for name, array in batch.items():
        if name in ("context_mask",):
            value = torch.from_numpy(np.ascontiguousarray(array, dtype=np.bool_))
        elif array.dtype.kind == "f":
            value = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
        else:
            value = torch.from_numpy(np.ascontiguousarray(array, dtype=np.int64))
        out[name] = value.to(device, non_blocking=True)
    return out


def network(checkpoint: Path, shape: str, seed: int) -> Any:
    """A value alone, begun anew from ``seed``: seed B's network's modules for the cards, the
    context and the history, the state's cards summed up by ``shape``, the state's two layers
    and a value head of two, its output a logit of winning."""
    import torch
    from torch import nn

    from ygo_training.card_table import CardTable
    from ygo_training.checkpoints import (
        saved_answer_reading,
        saved_card_options,
        saved_identity_codes,
        saved_network_widths,
    )
    from ygo_training.config import left_out
    from ygo_training.model import PolicyValueNet
    from ygo_training.schema import CONTEXT_COUNT, SCALAR_COUNT

    inspected = torch.load(checkpoint, map_location="cpu", weights_only=False)
    described = inspected.get("metadata", {})
    cards = saved_card_options(described)
    if str(described.get("board_representation")) != "mean-pool" or cards["card_descriptions"]:
        raise SystemExit("Seed B's network reads the board as one mean and no description")
    torch.manual_seed(seed)
    trunk = PolicyValueNet(
        **saved_network_widths(described),
        board_representation="mean-pool",
        leave_out=left_out(described.get("leave_out", ())),
        cards=CardTable.of_state(inspected["model"]),
        descriptions=False,
        hide_identities=0.0,
        identity_codes=saved_identity_codes(inspected["model"]),
        **saved_answer_reading(described),
    )

    class Block(nn.Module):
        def __init__(self, width: int, heads: int, inner: int):
            super().__init__()
            self.first = nn.LayerNorm(width)
            self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
            self.second = nn.LayerNorm(width)
            self.forward_layers = nn.Sequential(
                nn.Linear(width, inner), nn.ReLU(), nn.Linear(inner, width)
            )

        def forward(self, x: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
            read = self.first(x)
            x = (
                x
                + self.attention(read, read, read, key_padding_mask=padding, need_weights=False)[0]
            )
            return x + self.forward_layers(self.second(x))

    class Pool(nn.Module):
        """A learned summary token reading the attended cards in place of their mean:
        `s + attention(s, cards)`, then `x + feedforward(LayerNorm(x))`, a LayerNorm after."""

        def __init__(self, width: int, heads: int, inner: int):
            super().__init__()
            self.summary = nn.Parameter(torch.randn(1, 1, width) * 0.02)
            self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
            self.second = nn.LayerNorm(width)
            self.forward_layers = nn.Sequential(
                nn.Linear(width, inner), nn.ReLU(), nn.Linear(inner, width)
            )
            self.last = nn.LayerNorm(width)

        def forward(self, cards: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
            summary = self.summary.expand(cards.shape[0], -1, -1)
            x = (
                summary
                + self.attention(
                    summary, cards, cards, key_padding_mask=padding, need_weights=False
                )[0]
            )
            return self.last(x + self.forward_layers(self.second(x))).squeeze(1)

    class ValueFit(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = trunk
            card = trunk.card_representation_dim
            hidden = trunk.hidden_dim
            inner = WIDE if shape == "wide" else hidden
            if shape in ("mean", "wide"):
                board = card
            elif shape == "groups":
                self.down = nn.Sequential(nn.Linear(card, 32), nn.ReLU())
                board = 2 * 2 * len(GROUP_LOCATIONS) * 32
            elif shape in ATTENTION:
                layers, width, pool, cards_read = ATTENTION[shape]
                self.down = nn.Linear(card, width)
                self.blocks = nn.ModuleList([Block(width, 4, 2 * width) for _ in range(layers)])
                self.last = nn.LayerNorm(width)
                board = width
                if pool == "token":
                    self.pool = Pool(width, 4, 2 * width)
                if cards_read == "field":
                    board += card
            else:
                raise SystemExit(f"A shape is one of {SHAPES}")
            rest = 12 + 8 + 8 + SCALAR_COUNT + CONTEXT_COUNT * 48 + hidden
            self.state = nn.Sequential(
                nn.Linear(board + rest, inner), nn.ReLU(), nn.Linear(inner, inner), nn.ReLU()
            )
            self.value = nn.Sequential(nn.Linear(inner, inner), nn.ReLU(), nn.Linear(inner, 1))
            locations = torch.full((16,), -1, dtype=torch.int64)
            for place, location in enumerate(GROUP_LOCATIONS):
                locations[location] = place
            self.register_buffer("locations", locations, persistent=False)

        def board(self, tokens: torch.Tensor, present: torch.Tensor, tensor: dict) -> torch.Tensor:
            if shape in ("mean", "wide"):
                return trunk._masked_mean(tokens, present)
            if shape == "groups":
                down = self.down(tokens)
                place = self.locations[tensor["state_location"]]
                group = tensor["state_controller"] * len(GROUP_LOCATIONS) + place
                count = 2 * len(GROUP_LOCATIONS)
                member = torch.nn.functional.one_hot(group.clamp_min(0), count).to(down.dtype)
                member = member * (present & (place >= 0)).unsqueeze(-1).to(down.dtype)
                sums = torch.einsum("btg,btd->bgd", member, down)
                means = sums / member.sum(1).clamp_min(1).unsqueeze(-1)
                # The vectors are at least 0, so an empty group's max is 0.
                maxes = (down.unsqueeze(2) * member.unsqueeze(-1)).amax(1)
                return torch.cat((means, maxes), dim=-1).flatten(1)
            _, _, pool, cards_read = ATTENTION[shape]
            attending = present
            if cards_read == "field":
                location = tensor["state_location"]
                attending = present & (
                    (location == FIELD_LOCATIONS[0]) | (location == FIELD_LOCATIONS[1])
                )
            # A row with no card to attend reads its first place, so that no attention is over
            # nothing, and what it reads is dropped by the mask after.
            empty = ~attending.any(1)
            padding = ~attending
            padding[:, 0] &= ~empty
            down = self.down(tokens)
            for block in self.blocks:
                down = block(down, padding)
            down = self.last(down)
            if pool == "token":
                read = self.pool(down, padding) * (~empty).unsqueeze(-1).to(down.dtype)
            else:
                read = trunk._masked_mean(down, attending)
            if cards_read == "field":
                read = torch.cat((read, trunk._masked_mean(tokens, present)), dim=-1)
            return read

        def forward(self, tensor: dict) -> torch.Tensor:
            described = trunk._descriptions()
            tokens = trunk._placed_cards(tensor, "state_", described)
            present = trunk._present(tensor["state_lengths"], tokens.shape[1])
            context = trunk.context_encoder(trunk._placed_cards(tensor, "context_", described))
            context = context * tensor["context_mask"].unsqueeze(-1)
            state = self.state(
                torch.cat(
                    (
                        self.board(tokens, present, tensor),
                        trunk.phase_embedding(tensor["phase"]),
                        trunk.decision_kind_embedding(tensor["decision_kind"]),
                        trunk.hint_embedding(tensor["decision_hint"]),
                        tensor["scalars"],
                        context.flatten(1),
                        trunk._history(tensor, described),
                    ),
                    dim=-1,
                )
            )
            return self.value(state).squeeze(-1)

    return ValueFit()


def _prefetched(data: Data, order: np.ndarray, size: int, device: str, depth: int = 6):
    """The batches of ``order`` in minibatches of ``size``, made in a thread ahead of use."""
    waiting: queue.Queue = queue.Queue(maxsize=depth)

    def make() -> None:
        for start in range(0, len(order), size):
            rows = np.sort(order[start : start + size])
            waiting.put((rows, tensors(data.batch(rows), "cpu")))
        waiting.put(None)

    threading.Thread(target=make, daemon=True).start()
    while (item := waiting.get()) is not None:
        rows, batch = item
        yield rows, {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def _estimates(model: Any, data: Data, rows: np.ndarray, device: str) -> np.ndarray:
    """The logits of ``rows``, in their order."""
    import torch

    model.eval()
    out = np.zeros(len(rows), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(rows), 2_048):
            part = rows[start : start + 2_048]
            out[start : start + len(part)] = (
                model(tensors(data.batch(part), device)).float().cpu().numpy()
            )
    model.train()
    return out


def _log_loss(logits: np.ndarray, results: np.ndarray) -> float:
    target = (results + 1.0) / 2.0
    # log(1 + exp(-z)) and log(1 + exp(z)), stably.
    loss = np.logaddexp(0.0, -logits) * target + np.logaddexp(0.0, logits) * (1.0 - target)
    return float(loss.mean())


def fit(args: argparse.Namespace) -> None:
    import torch

    torch.set_num_threads(args.torch_threads)
    data = Data(args.folder, args.view)
    described = data.described
    if args.duels > described["train"]:
        raise SystemExit(f"At most {described['train']} duels to train on")
    name = f"{args.view}-{args.shape}-{args.duels}-s{args.seed}"
    out = args.folder / "fits" / name
    if (out / "read.npy").is_file():
        print(f"{name} is made", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    train = data.where(0, args.duels)
    if len(train) < args.minibatch:
        raise SystemExit(f"{len(train)} positions to train on, under a minibatch")
    stopping = data.where(described["train"], described["train"] + described["stop"])
    read = data.where(described["train"] + described["stop"], 10**12)
    results = {
        "stop": np.asarray(data.positions["result"][stopping], dtype=np.float64),
    }
    checkpoint = Path(args.checkpoint or described["checkpoint"])
    model = network(checkpoint, args.shape, args.seed).to(args.device)
    # The parameters the value reads: those a step gives a gradient.
    probe = tensors(data.batch(train[: args.minibatch]), args.device)
    model(probe).sum().backward()
    used = [parameter for parameter in model.parameters() if parameter.grad is not None]
    model.zero_grad(set_to_none=True)
    identity = sum(parameter.numel() for parameter in model.trunk.card_identity.parameters())
    counted = {
        "parameters": sum(parameter.numel() for parameter in used),
        "card_identities": identity,
    }
    optimizer = torch.optim.Adam(used, lr=args.learning_rate)
    generator = np.random.default_rng([TAG, args.seed, args.duels])
    curve: list[dict[str, Any]] = []
    best = math.inf
    since = 0
    step = 0
    started = time.perf_counter()
    stopped = False
    while not stopped:
        order = generator.permutation(train)
        order = order[: len(order) - len(order) % args.minibatch]
        for rows, batch in _prefetched(data, order, args.minibatch, args.device):
            target = (torch.as_tensor(data.positions["result"][rows], dtype=torch.float32) + 1) / 2
            logits = model(batch)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target.to(args.device)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(used, 1.0)
            optimizer.step()
            step += 1
            if step % args.every:
                continue
            stop_loss = _log_loss(_estimates(model, data, stopping, args.device), results["stop"])
            better = stop_loss < best
            if better:
                best = stop_loss
                since = 0
                torch.save(model.state_dict(), out / "best.pt")
            else:
                since += 1
                if since % args.halve == 0:
                    for group in optimizer.param_groups:
                        group["lr"] /= 2
            curve.append(
                {
                    "step": step,
                    "stop_log_loss": stop_loss,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "seconds": time.perf_counter() - started,
                }
            )
            print(
                f"{name} step {step}: stopping duels' log loss {stop_loss:.4f}"
                f"{' (best)' if better else ''}, {time.perf_counter() - started:.0f} s",
                flush=True,
            )
            if since >= args.patience or step >= args.steps:
                stopped = True
                break
    model.load_state_dict(torch.load(out / "best.pt", map_location=args.device))
    np.save(out / "read.npy", _estimates(model, data, read, args.device))
    _write_json(
        out / "fit.json",
        {
            "view": args.view,
            "shape": args.shape,
            "duels": args.duels,
            "seed": args.seed,
            "positions": len(train),
            **counted,
            "steps": step,
            "best_stop_log_loss": best,
            "seconds": time.perf_counter() - started,
            "curve": curve,
        },
    )


# The readings ----------------------------------------------------------------------------


def _sums(values: np.ndarray, results: np.ndarray, groups: np.ndarray, count: int) -> np.ndarray:
    """By duel: positions, the results' sum and squares, and the value's error, sums and
    products, its log loss on p = (v + 1) / 2."""
    p = np.clip((values + 1.0) / 2.0, 1e-6, 1 - 1e-6)
    target = (results + 1.0) / 2.0
    loss = -(target * np.log(p) + (1 - target) * np.log(1 - p))
    columns = [
        np.ones_like(results),
        results,
        results**2,
        (values - results) ** 2,
        values,
        values**2,
        values * results,
        loss,
    ]
    return np.stack([np.bincount(groups, weights=c, minlength=count) for c in columns], axis=1)


def _readings(totals: np.ndarray) -> np.ndarray:
    """r², log loss and slope from summed columns [..., 8]."""
    n = totals[..., 0]
    mean_y = totals[..., 1] / n
    var_y = totals[..., 2] / n - mean_y**2
    r2 = 1.0 - (totals[..., 3] / n) / var_y
    mean_v = totals[..., 4] / n
    var_v = totals[..., 5] / n - mean_v**2
    slope = (totals[..., 6] / n - mean_v * mean_y) / np.where(var_v > 0, var_v, np.nan)
    return np.stack((r2, totals[..., 7] / n, slope), axis=-1)


def _calibration(values: np.ndarray, results: np.ndarray) -> float:
    """The mean gap between p and the share won, in tenths of p."""
    p = (values + 1.0) / 2.0
    won = (results + 1.0) / 2.0
    tenth = np.clip((p * 10).astype(np.int64), 0, 9)
    gap = 0.0
    for part in range(10):
        chosen = tenth == part
        if chosen.any():
            gap += chosen.mean() * abs(p[chosen].mean() - won[chosen].mean())
    return float(gap)


def deal_share(results: np.ndarray) -> float:
    """Of a result's variance, the share that is the deal's (``tools/update_signal.py``)."""
    plays = results.shape[1]
    within = float(results.var(axis=1, ddof=1).mean())
    between = float(results.mean(axis=1).var(ddof=1))
    deal = max(between - within / plays, 0.0)
    total = deal + within
    return deal / total if total > 0.0 else 0.0


def _mark(gap: float, error: float) -> str:
    if error <= 0 or not math.isfinite(error):
        return ""
    times = abs(gap) / error
    side = "over" if gap > 0 else "under"
    if times >= 3:
        return side
    if times >= 2:
        return f"{side}, to be confirmed"
    return "not told apart"


def report(args: argparse.Namespace) -> None:
    folder: Path = args.folder
    index = json.loads((folder / "data" / "index.json").read_text())
    described = index["described"]
    count = index["positions"]

    def mapped(name: str) -> np.ndarray:
        dtype, tail = index["fields"][name]
        return np.memmap(
            folder / "data" / f"{name}.bin", dtype=dtype, mode="r", shape=(count, *tail)
        )

    duel = np.asarray(mapped("duel"), dtype=np.int64)
    first_read = described["train"] + described["stop"]
    read = np.arange(np.searchsorted(duel, first_read), count)
    results = np.asarray(mapped("result"), dtype=np.float64)[read]
    turns = np.asarray(mapped("turn"), dtype=np.int64)[read]
    firsts = np.asarray(mapped("first"), dtype=bool)[read]
    head = np.asarray(mapped("head"), dtype=np.float64)[read]
    groups = duel[read] - first_read
    duels = int(groups.max()) + 1
    estimates: dict[str, np.ndarray] = {"seed B's head": head}
    fits = {}
    for made in sorted((folder / "fits").glob("*/fit.json")):
        shown = json.loads(made.read_text())
        logits = np.load(made.parent / "read.npy").astype(np.float64)
        estimates[made.parent.name] = np.tanh(logits / 2.0)  # 2p - 1
        fits[made.parent.name] = shown
    generator = np.random.default_rng(TAG)
    draws = np.concatenate(
        [
            np.ones((1, duels)),
            generator.multinomial(duels, np.full(duels, 1 / duels), size=args.draws),
        ]
    )
    subsets = {"every decision": np.ones(len(read), dtype=bool), "first decision": firsts}
    for low, high in STAGES:
        label = f"turns {low}-{high}" if high < 10_000 else f"turns {low} on"
        subsets[label] = (turns >= low) & (turns <= high)
    # readings[subset][estimate] = [draws, 3]
    readings: dict[str, dict[str, np.ndarray]] = {}
    for subset, chosen in subsets.items():
        readings[subset] = {}
        for name, values in estimates.items():
            sums = _sums(values[chosen], results[chosen], groups[chosen], duels)
            readings[subset][name] = _readings(draws @ sums)
    lines = [
        f"{len(read)} positions of {duels} duels read; ± by {args.draws} resamples of the duels",
        "",
    ]
    if (folder / "deals.npz").is_file():
        played = np.load(folder / "deals.npz")
        seat0 = played["results"].astype(np.float64)
        both = np.concatenate([seat0, -seat0])
        deal_count = seat0.shape[0]
        share = deal_share(both)
        shares = []
        for _ in range(args.draws):
            picked = generator.integers(deal_count, size=deal_count)
            shares.append(deal_share(np.concatenate([seat0[picked], -seat0[picked]])))
        lines += [
            (
                f"The deal's share of a seat's result: {share:.3f} ± {np.std(shares):.3f} "
                f"({deal_count} deals, {seat0.shape[1]} plays each; seat 0's alone "
                f"{deal_share(seat0):.3f})"
            ),
            "",
        ]
    for subset, chosen in subsets.items():
        lines.append(f"{subset}: r², log loss, slope")
        for name, estimate in estimates.items():
            values = readings[subset][name]
            whole, error = values[0], np.nanstd(values[1:], axis=0)
            extra = ""
            if subset == "every decision":
                extra = f"  calibration gap {_calibration(estimate[chosen], results[chosen]):.3f}"
            lines.append(
                f"  {name:30s} {whole[0]:+.3f} ± {error[0]:.3f}   {whole[1]:.4f} ± {error[1]:.4f}"
                f"   {whole[2]:.3f} ± {error[2]:.3f}{extra}"
            )
        lines.append("")
    # The fits' spread: (a)'s two fits on the seat's view at 80,000.
    spread = None
    pair = [name for name in fits if name.startswith("seat-mean-80000-")]
    if len(pair) >= 2:
        one, two = readings["every decision"][pair[0]], readings["every decision"][pair[1]]
        spread = float(abs(one[0, 0] - two[0, 0]))
        lines.append(f"The fits' spread: {pair[0]} less {pair[1]} {one[0, 0] - two[0, 0]:+.4f}")
        lines.append("")

    def compared(label: str, first: str, second: str, own: float | None = None) -> None:
        """``first`` less ``second``, its error the paired bootstrap's and a fits' spread
        together: ``own`` where given, else (a)'s."""
        for subset in ("every decision", "first decision"):
            if first not in estimates or second not in estimates:
                return
            gaps = readings[subset][first][:, 0] - readings[subset][second][:, 0]
            se = float(np.std(gaps[1:]))
            error = math.sqrt(se**2 + ((spread or 0.0) if own is None else own) ** 2)
            mark = _mark(float(gaps[0]), error) if subset == "every decision" else ""
            lines.append(
                f"  {label:44s} {subset:15s} {gaps[0]:+.4f} ± {se:.4f} (with the spread "
                f"{error:.4f}) {mark}"
            )

    sizes = sorted({fit["duels"] for fit in fits.values()})
    first_seed = {}
    for name, fit_ in fits.items():
        key = (fit_["view"], fit_["shape"], fit_["duels"])
        if key not in first_seed or fit_["seed"] < fits[first_seed[key]]["seed"]:
            first_seed[key] = name
    lines.append("The shape, r² less (a)'s, and less (a) as wide where it is made")
    for view in VIEWS:
        for size in sizes:
            for shape, other in (
                ("groups", "mean"),
                ("attention", "mean"),
                ("wide", "mean"),
                ("groups", "wide"),
                ("attention", "wide"),
            ):
                if (view, shape, size) in first_seed and (view, other, size) in first_seed:
                    compared(
                        f"{view} {size}: {shape} less {other}",
                        first_seed[(view, shape, size)],
                        first_seed[(view, other, size)],
                    )
    # The attention block's shape screened (experiments/2026-12-16-attention-block-screen.md):
    # each variant less (c) as first fitted, its error with (c)'s own two fits' spread at the
    # size where both are made, else (a)'s; and each less (a), told beside.
    variants = [shape for shape in ATTENTION if shape != "attention"]
    if any(key[1] in variants for key in first_seed):
        lines += ["", "The attention's shape, r² less (c)'s, its error with (c)'s own spread"]
        for view in VIEWS:
            for size in sizes:
                if (view, "attention", size) not in first_seed:
                    continue
                pair = sorted(
                    (
                        name
                        for name, fit_ in fits.items()
                        if (fit_["view"], fit_["shape"], fit_["duels"]) == (view, "attention", size)
                    ),
                    key=lambda name: fits[name]["seed"],
                )
                own = None
                if len(pair) >= 2:
                    one, two = (
                        readings["every decision"][pair[0]],
                        readings["every decision"][pair[1]],
                    )
                    own = float(abs(one[0, 0] - two[0, 0]))
                    lines.append(
                        f"  (c)'s spread, {view} {size}: {pair[0]} less {pair[1]} "
                        f"{one[0, 0] - two[0, 0]:+.4f}"
                    )
                for shape in variants:
                    if (view, shape, size) in first_seed:
                        compared(
                            f"{view} {size}: {shape} less attention",
                            first_seed[(view, shape, size)],
                            first_seed[(view, "attention", size)],
                            own,
                        )
                for shape in variants:
                    if (view, shape, size) in first_seed and (view, "mean", size) in first_seed:
                        compared(
                            f"{view} {size}: {shape} less mean",
                            first_seed[(view, shape, size)],
                            first_seed[(view, "mean", size)],
                        )
    lines += ["", "The data, r² less the smaller size's"]
    for view in VIEWS:
        for shape in SHAPES:
            for small, large in itertools.pairwise(sizes):
                if (view, shape, small) in first_seed and (view, shape, large) in first_seed:
                    compared(
                        f"{view} {shape}: {large} less {small}",
                        first_seed[(view, shape, large)],
                        first_seed[(view, shape, small)],
                    )
    lines += ["", "The hidden cards, the whole view's r² less the seat's"]
    for shape in SHAPES:
        for size in sizes:
            if ("whole", shape, size) in first_seed and ("seat", shape, size) in first_seed:
                compared(
                    f"{shape} {size}: whole less seat",
                    first_seed[("whole", shape, size)],
                    first_seed[("seat", shape, size)],
                )
    lines += ["", "Seed B's own head, r² less each fit's on the seat's view"]
    for (view, shape, size), name in sorted(first_seed.items()):
        if view == "seat":
            compared(f"head less {name}", "seed B's head", name)
    lines += ["", "The fits"]
    for name, fit_ in fits.items():
        lines.append(
            f"  {name:30s} {fit_['parameters']:>10,} parameters ({fit_['card_identities']:,} "
            f"card identities), {fit_['positions']:,} positions, {fit_['steps']:,} steps, "
            f"best stopping log loss {fit_['best_stop_log_loss']:.4f}, "
            f"{fit_['seconds'] / 60:.1f} minutes"
        )
    lines += [
        "",
        (
            f"Duels: {index['chunks'] * described['chunk']:,}, cut at the limit {index['cut']}, "
            f"a seat without a decision {index['without']}; positions {count:,}"
        ),
    ]
    text = "\n".join(lines) + "\n"
    (folder / "report.txt").write_text(text)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("play", "deals"):
        command = commands.add_parser(name)
        command.add_argument("checkpoint", type=Path)
        command.add_argument("--lists", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cuda")
        command.add_argument("--threads", type=int, default=18)
        command.add_argument("--groups", type=int, default=2)
        command.add_argument("--torch-threads", type=int, default=2)
        if name == "play":
            command.add_argument("--chunk", type=int, default=1_000)
            command.add_argument("--train", type=int, default=300_000)
            command.add_argument("--stop", type=int, default=10_000)
            command.add_argument("--read", type=int, default=20_000)
            command.add_argument("--kept", type=int, default=6)
            command.add_argument("--batch", type=int, default=512)
        else:
            command.add_argument("--deals", type=int, default=512)
            command.add_argument("--plays", type=int, default=16)
    command = commands.add_parser("fit")
    command.add_argument("folder", type=Path)
    command.add_argument("--view", choices=VIEWS, required=True)
    command.add_argument("--shape", choices=SHAPES, required=True)
    command.add_argument("--duels", type=int, required=True)
    command.add_argument("--seed", type=int, default=1)
    command.add_argument("--checkpoint", type=Path)
    command.add_argument("--device", default="cuda")
    command.add_argument("--torch-threads", type=int, default=2)
    command.add_argument("--minibatch", type=int, default=512)
    command.add_argument("--learning-rate", type=float, default=3e-4)
    command.add_argument("--every", type=int, default=500)
    command.add_argument("--halve", type=int, default=3)
    command.add_argument("--patience", type=int, default=10)
    command.add_argument("--steps", type=int, default=100_000)
    command = commands.add_parser("report")
    command.add_argument("folder", type=Path)
    command.add_argument("--draws", type=int, default=1_000)
    args = parser.parse_args()
    {"play": play, "deals": deals, "fit": fit, "report": report}[args.command](args)


if __name__ == "__main__":
    main()

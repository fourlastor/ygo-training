"""Decisions given to a network apart by how many answers they offer.

A batch pads each decision to its widest (`ygo_model_input`'s `batch`): a
decision that names a card offers some thousands of answers, and in a round of
hundreds of decisions every one of them is padded to that width, which the
network's call on the card then holds for every answer of every decision. Such
a batch is given to the network in two parts, the decisions of ordinary width
trimmed to their own widest and the wide ones on their own, and what comes back
is put together again row by row, as a call on the whole batch would have
given it: the network works out each answer of a decision on its own, and an
answer that only pads is none.

A batch with no decision wider than `WIDE`, or with only such decisions, is
given whole, as it always was. Training keeps such decisions apart before they
are batched (`ygo_training.optimization`), from the widths the pool tells
(`DuelPool.widths`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# The answers past which a decision is wide: an ordinary decision offers some
# dozens at most, one that names a card thousands.
WIDE = 256


def wide(widths: Any) -> np.ndarray:
    """Which of decisions offering ``widths`` answers are wide."""
    return np.asarray(widths) > WIDE


def trimmed(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A batch's arrays padded no further than its own decisions reach: its
    answers to the most any of them offers, and their members likewise."""
    answers = int(arrays["action_mask"].sum(1).max(initial=0))
    members = int(arrays["action_member_mask"].sum(-1).max(initial=0))
    cut: dict[str, np.ndarray] = {}
    for name, array in arrays.items():
        if name.startswith("action_member_"):
            cut[name] = array[:, :answers, :members]
        elif name.startswith("action_"):
            cut[name] = array[:, :answers]
        else:
            cut[name] = array
    return cut


def parts(arrays: dict[str, np.ndarray]) -> list[tuple[np.ndarray, dict[str, np.ndarray]]] | None:
    """The rows of a batch padded beyond `WIDE` answers, the ordinary
    decisions and the wide ones, each with its arrays trimmed; none where the
    batch is given whole."""
    mask = arrays["action_mask"]
    if mask.shape[1] <= WIDE:
        return None
    offered = mask.sum(1)
    ordinary, broad = np.flatnonzero(offered <= WIDE), np.flatnonzero(offered > WIDE)
    if not len(ordinary) or not len(broad):
        return None
    return [
        (rows, trimmed({name: array[rows] for name, array in arrays.items()}))
        for rows in (ordinary, broad)
    ]


def answered(network: Any, arrays: dict[str, np.ndarray], device: Any) -> tuple[Any, Any]:
    """The scores of a batch's answers and the values of its decisions, from
    ``network`` called on the batch whole or apart (`parts`): the scores of
    answers a decision does not offer are minus infinity either way."""
    import torch

    split = parts(arrays)
    if split is None:
        given = {name: torch.from_numpy(array).to(device) for name, array in arrays.items()}
        return network(given)
    count, width = arrays["action_mask"].shape
    logits = values = None
    for rows, part in split:
        given = {name: torch.from_numpy(array).to(device) for name, array in part.items()}
        some, worth = network(given)
        if logits is None:
            logits = some.new_full((count, width), float("-inf"))
            values = worth.new_zeros((count, *worth.shape[1:]))
        index = torch.from_numpy(rows).to(some.device)
        logits[index, : some.shape[1]] = some
        values[index] = worth
    return logits, values

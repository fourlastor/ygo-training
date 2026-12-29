"""Decisions given to a network apart, by how many answers they offer and how
many cards their answers hold.

A batch pads each decision to its widest (`ygo_model_input`'s `batch`): to the
most answers any of its decisions offers, and each answer to the most cards any
answer holds (its members). The network then encodes every card slot of every
answer of every decision, padded or not, and what its call holds on the card
grows as decisions x answers x members. Two kinds of decision make a batch far
larger than what it holds:

- a decision that names a card offers some thousands of answers, and every
  decision of its round is padded to that width (`WIDE`);
- a decision that offers many answers of many cards each, a selection of
  materials say, pads every decision of its batch to them: a round of some
  hundreds of decisions, few of them with members, then holds millions of card
  slots where its decisions need thousands. Such rounds stopped runs by the
  card's memory from 2026-11-03, two runs at once, where a run's update needed
  some 1 GB at its median; a probe of the pool's rounds on 2026-11-18 found
  their card slots padding some 130 times over.

Such a batch is given to the network in parts, each trimmed to its own widest:
the decisions of ordinary width apart from the wide ones, as ever; and, in a
batch padded past `SLOTS` card slots, its decisions apart by their own slots
where that saves at least half, a part with no padding to save in rows that
fit. What comes back is put together again row by row, as a call on the whole
batch would have given it: the network works out each answer of a decision on
its own, and an answer, or a card of an answer, that only pads is none.

A batch padded to no more than `SLOTS`, with no decision wider than `WIDE` or
with only such decisions, is given whole, as it always was: its padded shape
alone tells, so nothing is asked of the card to know it. The decisions of one
seat taken from a round keep the round's padding, which the other seat's may
set: a card to name, some thousands of answers wide, padded each of some
hundreds of the other seat's ordinary decisions to it and stopped a run of a
game's boss decks by the card's memory on 2026-12-06. Where a batch is padded
past what its own decisions reach and is not cut, it is given in one part
trimmed to them. Training keeps wide
decisions apart before they are batched (`ygo_training.optimization`), from
the widths the pool tells (`DuelPool.widths`); its calls on a minibatch are
given apart here as play's are (`called`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

# The answers past which a decision is wide: an ordinary decision offers some
# dozens at most, one that names a card thousands.
WIDE = 256
# The card slots past which a batch is given apart: each answer's own card and
# its members, over every answer of every decision as the batch pads them. The
# pool's rounds and minibatches were no more than some 110,000 at the probe of
# 2026-11-18, and are given whole; the rounds that stopped runs held millions.
SLOTS = 1 << 17


def wide(widths: Any) -> np.ndarray:
    """Which of decisions offering ``widths`` answers are wide."""
    return np.asarray(widths) > WIDE


def slots(count: int, answers: int, members: int) -> int:
    """The card slots of ``count`` decisions padded to ``answers`` answers of
    ``members`` cards each: an answer's own card and its members."""
    return int(count) * int(answers) * (int(members) + 1)


def own(arrays: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Each decision's answers and the most cards any of its answers holds."""
    mask = np.asarray(arrays["action_mask"])
    members = np.asarray(arrays["action_member_mask"])
    return mask.sum(1), members.sum(-1).max(-1, initial=0)


def plan(
    answers: np.ndarray, members: np.ndarray, padded: tuple[int, int] | None = None
) -> list[np.ndarray] | None:
    """The rows of a batch whose decisions offer ``answers`` answers of at most
    ``members`` cards each, in the parts it is given in, each to be trimmed to
    its own widest; none where it is given whole. A batch ``padded`` to more
    answers or members than its decisions reach is one part trimmed where it
    is not cut: the decisions of one seat taken from a round keep the round's
    padding, a card of the other seat's to name say."""
    rows = np.arange(len(answers))
    groups = [rows]
    broad = answers > WIDE
    if broad.any() and not broad.all():
        groups = [rows[~broad], rows[broad]]
    found = [part for group in groups for part in _within(group, answers, members)]
    if len(found) > 1:
        return found
    # The library pads an answer to one member at least (`ygo_model_input`'s
    # `batch`): a batch of answers that hold none is padded no further.
    if padded is not None and (
        int(answers.max(initial=0)) < padded[0]
        or max(int(members.max(initial=0)), 1) < padded[1]
    ):
        return found
    return None


def _within(rows: np.ndarray, answers: np.ndarray, members: np.ndarray) -> list[np.ndarray]:
    """``rows`` in parts of no more than `SLOTS` card slots each as padded to
    their own widest: apart by the decisions' own slots where that saves at
    least half of them, otherwise in rows that fit; a decision past `SLOTS` on
    its own is a part alone."""
    if len(rows) <= 1:
        return [rows]
    whole = slots(len(rows), answers[rows].max(), members[rows].max())
    if whole <= SLOTS:
        return [rows]
    order = rows[np.argsort(answers[rows] * (members[rows] + 1), kind="stable")]
    offered, held = answers[order], members[order]
    # Cut after each place: the lighter decisions before it padded to their
    # widest, the heavier after it to theirs.
    light = (np.maximum.accumulate(offered), np.maximum.accumulate(held))
    heavy = (
        np.maximum.accumulate(offered[::-1])[::-1],
        np.maximum.accumulate(held[::-1])[::-1],
    )
    cut = np.arange(1, len(order))
    split = cut * light[0][cut - 1] * (light[1][cut - 1] + 1) + (len(order) - cut) * heavy[0][
        cut
    ] * (heavy[1][cut] + 1)
    best = int(np.argmin(split))
    if int(split[best]) * 2 <= whole:
        place = int(cut[best])
        return _within(np.sort(order[:place]), answers, members) + _within(
            np.sort(order[place:]), answers, members
        )
    each = max(1, SLOTS // max(1, slots(1, answers[rows].max(), members[rows].max())))
    return [rows[start : start + each] for start in range(0, len(rows), each)]


def planned(arrays: dict[str, Any]) -> list[np.ndarray] | None:
    """`plan` of a batch, from its padded shape alone where that is within
    `WIDE` and `SLOTS`."""
    count, width = arrays["action_mask"].shape
    members = arrays["action_member_mask"].shape[2]
    if width <= WIDE and slots(count, width, members) <= SLOTS:
        return None
    return plan(*own(arrays), (width, members))


def trimmed(
    arrays: dict[str, Any],
    answers: int | None = None,
    members: int | None = None,
    named: int | None = None,
) -> dict[str, Any]:
    """A batch's arrays padded no further than its own decisions reach: its
    answers to the most any of them offers, and their members likewise (from
    its masks where not given); and the cards named by their code alone, which
    a decision whose seat is shown all a player can tell gives beside its
    answers, as many as those answers where it names a card."""
    if answers is None:
        answers = int(np.asarray(arrays["action_mask"]).sum(1).max(initial=0))
    if members is None:
        members = int(np.asarray(arrays["action_member_mask"]).sum(-1).max(initial=0))
    if named is None and "named_lengths" in arrays:
        named = int(np.asarray(arrays["named_lengths"]).max(initial=0))
    cut: dict[str, Any] = {}
    for name, array in arrays.items():
        if name.startswith("action_member_"):
            cut[name] = array[:, :answers, :members]
        elif name.startswith("action_"):
            cut[name] = array[:, :answers]
        elif name.startswith("named_") and name != "named_lengths":
            cut[name] = array[:, : max(named or 0, 1)]
        else:
            cut[name] = array
    return cut


def parts(arrays: dict[str, np.ndarray]) -> list[tuple[np.ndarray, dict[str, np.ndarray]]] | None:
    """The rows of a batch given apart (`plan`), each with its arrays trimmed;
    none where the batch is given whole."""
    found = planned(arrays)
    if found is None:
        return None
    return [
        (rows, trimmed({name: array[rows] for name, array in arrays.items()})) for rows in found
    ]


def answered(network: Any, arrays: dict[str, np.ndarray], device: Any) -> tuple[Any, Any]:
    """The scores of a batch's answers and the values of its decisions, from
    ``network`` called on the batch whole or apart (`parts`): the scores of
    answers a decision does not offer are minus infinity either way."""
    import torch

    from . import copies

    # Each batch to the card in one copy, not waited for (`copies`).
    split = parts(arrays)
    if split is None:
        return network(copies.sent(arrays, device))
    count, width = arrays["action_mask"].shape
    logits = values = None
    for rows, part in split:
        some, worth = network(copies.sent(part, device))
        if logits is None:
            logits = some.new_full((count, width), float("-inf"))
            values = worth.new_zeros((count, *worth.shape[1:]))
        index = copies.moved(torch.from_numpy(rows), some.device)
        logits[index, : some.shape[1]] = some
        values[index] = worth
    return logits, values


# What a network gives for each answer, by its place among what a call returns,
# with what an answer that only pads is given: the scores of a call
# (`PolicyValueNet.forward`), the scores and leads of `evaluate`, and the scores
# and answers of `parts`.
SCORES = {0: float("-inf")}
EVALUATED = {0: float("-inf"), 2: 0.0}
PARTS = {0: float("-inf"), 4: 0.0}


def called(
    function: Callable[[dict[str, Any]], tuple[Any, ...]],
    given: dict[str, Any],
    by_answer: dict[int, float],
    *,
    there: bool = False,
) -> tuple[Any, ...]:
    """What ``function`` gives for a batch of tensors ``given``, called on the
    batch whole or apart (`plan`), as a call on the whole would have given it:
    each of its returns in ``by_answer`` one for each answer, padded where a
    part is narrower with the value ``by_answer`` names; every other one for
    each decision. Gradients reach every part. A tensor of the batch whose
    first dimension is not its decisions' is given to every part whole.

    A batch that comes with where what it holds lies (`there.Batch`) has nothing to
    be parted for: it is given whole, with ``there`` for a ``function`` that takes it
    so, the learner's own forward call, and as its arrays alone to any other."""
    import torch

    from . import copies

    if getattr(given, "there", None) is not None:
        if there:
            return function(given)
        given = dict(given)
    mask = given["action_mask"]
    count, width = mask.shape
    if width <= WIDE and slots(count, width, given["action_member_mask"].shape[2]) <= SLOTS:
        return function(given)
    answers, members = own(
        {name: given[name].detach().cpu().numpy() for name in ("action_mask", "action_member_mask")}
    )
    found = plan(answers, members, (width, given["action_member_mask"].shape[2]))
    if found is None:
        return function(given)
    named = given["named_lengths"].cpu().numpy() if "named_lengths" in given else None
    made: list[Any] | None = None
    for rows in found:
        index = copies.moved(torch.from_numpy(rows), mask.device)
        part = trimmed(
            {
                name: value[index] if value.shape[:1] == (count,) else value
                for name, value in given.items()
            },
            int(answers[rows].max(initial=0)),
            int(members[rows].max(initial=0)),
            None if named is None else int(named[rows].max(initial=0)),
        )
        some = function(part)
        if made is None:
            made = [
                None
                if value is None
                else value.new_full((count, width, *value.shape[2:]), by_answer[place])
                if place in by_answer
                else value.new_zeros((count, *value.shape[1:]))
                for place, value in enumerate(some)
            ]
        for place, value in enumerate(some):
            if value is None:
                continue
            if place in by_answer:
                made[place][index, : value.shape[1]] = value
            else:
                made[place][index] = value
    assert made is not None
    return tuple(made)

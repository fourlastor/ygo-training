"""What a batch holds, apart from the places it is padded with.

A batch pads every decision to its widest: as many answers as the decision that offers
most, as many cards as the one that shows most. Of a minibatch of 512 decisions of gen 3's
recipe (2026-12-29) a decision had 3.6 answers in the 22.7 places it was given, 37 cards in
76 and 1.8 notes in 27, and the card worked every place out and took a gradient through it:
the network's part of a learning step took 18.2 ms so and 11.0 on what is there alone.

Here is where a batch's own cards, answers, members and notes lie (`places`), worked out on
the processor from the arrays the library built, whole numbers alone: nothing the arrays do
not say. A network given them beside its batch (`Batch.there`) encodes each card, answer,
member and note once, a row each, and lays rows out in places again only where a sum or an
attention goes over them (`PolicyValueNet.forward`). Its sums are the padded call's in
another order: the same but for their last digits.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import torch
from torch import Tensor

# What one more group of decisions costs an attention (`_groups`), in the places of an answer
# it would have to save: some dozens of pieces to start on a card.
GROUP = 1000
GROUPS = 3


@dataclass
class Group:
    """Decisions that lie one after the other in the order of an attention, given places for
    as many answers and as many of what they read as the widest of them has."""

    start: int
    end: int
    answers: int
    told: int
    # Where their answers' places begin among those of every group.
    place: int

    @property
    def places(self) -> int:
        return (self.end - self.start) * self.answers


@dataclass
class Places:
    """Where what a batch holds lies. A row is counted among those of its own kind, in the
    order of the batch; ``*_back`` names the row of each place, or as many as there are rows
    where a place holds none; ``*_at`` the row of a card among all of them (`cards`) counted
    from 1, or 0 for none."""

    arrays: dict[str, Any]
    # How many cards of the state there are: the first rows of the batch's cards.
    state_cards: int
    # The most members an answer has.
    members: int
    groups: tuple[Group, ...]

    def __getitem__(self, name: str) -> Any:
        return self.arrays[name]

    def __contains__(self, name: str) -> bool:
        return name in self.arrays


class Batch(dict[str, Tensor]):
    """A batch's arrays and, beside them, where what it holds lies. What is made of it, a part
    of its decisions say, is a dict of its own and has no such places."""

    there: Places | None = None


def _of(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The places at which a mask is true, and the row of each of its places among them."""
    index = np.flatnonzero(mask)
    back = np.full(mask.size, len(index), dtype=np.int64)
    back[index] = np.arange(len(index))
    return index, back


def _groups(answers: np.ndarray, told: np.ndarray) -> tuple[Group, ...]:
    """Decisions of ``answers`` answers, fewest first, that read ``told`` rows each, in the
    groups that give them the fewest places, a group more where it saves over `GROUP`."""
    cuts = [0, len(answers)]
    for _ in range(GROUPS - 1):
        best, where = 0, 0
        for start, end in pairwise(cuts):
            if end - start < 2:
                continue
            within = answers[start:end]
            before = np.arange(1, end - start)
            saved = before * (within[-1] - within[:-1])
            at = int(saved.argmax())
            if saved[at] > best:
                best, where = int(saved[at]), start + at + 1
        if best <= GROUP:
            break
        cuts = sorted({*cuts, where})
    found, place = [], 0
    for start, end in pairwise(cuts):
        group = Group(start, end, int(answers[end - 1]), int(told[start:end].max()), place)
        place += group.places
        found.append(group)
    return tuple(found)


def _reading(
    found: dict[str, np.ndarray], cards: np.ndarray, answers: np.ndarray, most: int
) -> tuple[Group, ...]:
    """The places of an attention of each decision's answers over its cards and its answers:
    ``cards`` and ``answers`` how many it has, those of a decision of more than ``most``
    answers read by none of them unless it has no card."""
    rows, offered = int(cards.sum()), int(answers.sum())
    telling = np.where((answers <= most) | (cards == 0), np.minimum(answers, most), 0)
    order = np.argsort(answers, kind="stable")
    first_card = np.cumsum(cards) - cards
    first_answer = np.cumsum(answers) - answers
    groups = _groups(answers[order], (cards + telling)[order])
    # What each decision reads: its cards, and its answers after them.
    width = max(int((cards + telling).max(initial=0)), 1)
    place = np.arange(width)[None]
    mine, of_answers = cards[order, None], telling[order, None]
    told = np.where(
        place < mine,
        first_card[order, None] + place,
        np.where(
            place < mine + of_answers,
            rows + first_answer[order, None] + place - mine,
            rows + offered,
        ),
    ).reshape(-1)
    held = np.flatnonzero(told < rows + offered)
    back = np.full(rows + offered, told.size, dtype=np.int64)
    back[told[held]] = held
    # A decision with nothing to read reads its first place, which holds nothing.
    tells = place < np.maximum(mine + of_answers, 1)
    found.update(told=told, told_back=back, telling=tells)
    # The answers that read, group after group.
    asks, asks_back = [], np.empty(offered, dtype=np.int64)
    for group in groups:
        those = order[group.start : group.end]
        column = np.arange(group.answers)[None]
        there = column < answers[those, None]
        row = np.where(there, first_answer[those, None] + column, offered).reshape(-1)
        at = np.flatnonzero(there)
        asks_back[row[at]] = group.place + at
        asks.append(row)
    found["asks"], found["asks_back"] = np.concatenate(asks), asks_back
    return groups


def places(arrays: Mapping[str, np.ndarray], *, told: bool, reading: int = 0) -> Places:
    """Where what a batch holds lies, for a network ``told`` all a player can tell, or one
    whose question and answers have cards of their own; with ``reading`` its answers read the
    cards, and each other in a decision of no more than so many."""
    offered = arrays["action_mask"]
    count, answers = offered.shape
    lengths = arrays["state_lengths"]
    width = arrays["state_card"].shape[1]
    found: dict[str, np.ndarray] = {}
    shown = np.arange(width)[None] < lengths[:, None]
    found["state"], found["state_back"] = _of(shown)
    cards = len(found["state"])
    found["context"], found["context_back"] = _of(arrays["context_mask"])
    found["answer"], found["answer_back"] = _of(offered)
    found["answer_decision"] = found["answer"] // answers
    held = arrays["action_member_mask"]
    member = np.flatnonzero(held)
    of_answer = found["answer_back"][member // held.shape[2]]
    member, of_answer = (value[of_answer < len(found["answer"])] for value in (member, of_answer))
    found["member"] = member
    counts = np.bincount(of_answer, minlength=len(found["answer"]))
    most = max(int(counts.max(initial=0)), 1)
    # Each member's place among its answer's own.
    first = np.cumsum(counts) - counts
    index = of_answer * most + np.arange(len(member)) - first[of_answer]
    back = np.full(len(counts) * most, len(member), dtype=np.int64)
    back[index] = np.arange(len(member))
    found.update(member_index=index, member_back=back, member_count=counts)
    if told:
        others = arrays["named_card"].shape[1]
        named = np.arange(others)[None] < arrays["named_lengths"][:, None]
        found["named"] = np.flatnonzero(named)
        # The row of each card a decision has, by where the batch pads it, from 1.
        row = np.zeros((count, width + others), dtype=np.int64)
        row[:, :width][shown] = np.arange(cards) + 1
        row[:, width:][named] = np.arange(len(found["named"])) + 1 + cards

        def at(place: np.ndarray, those: np.ndarray) -> np.ndarray:
            """The cards at ``those`` of the places an array gives, as the input counts them:
            the state's from 1, the others below zero, and none at 0."""
            decision = those // (place.size // count) if count else those
            where = place.reshape(-1)[those]
            column = np.where(where < 0, width - where - 1, where - 1)
            return np.where(where == 0, 0, row[decision, column])

        found["context_at"] = at(arrays["context_place"], found["context"])
        found["answer_at"] = at(arrays["action_place"], found["answer"])
        found["member_at"] = at(arrays["action_member_place"], member)
        holds = np.flatnonzero((arrays["hold_card"] != 0) | (arrays["hold_host"] != 0))
        found["hold_card"] = at(arrays["hold_card"], holds)
        found["hold_host"] = at(arrays["hold_host"], holds)
        noted = np.arange(arrays["note_card"].shape[1])[None] < arrays["note_lengths"][:, None]
        found["note"], found["note_back"] = _of(noted)
    else:
        # The cards of the question, of the answers that have one and of their members come
        # after the state's.
        has = arrays["action_scalars"].reshape(-1, arrays["action_scalars"].shape[2])[:, 0]
        with_card = has[found["answer"]] != 0
        found["named"] = found["answer"][with_card]
        after = cards + len(found["context"])
        found["context_at"] = np.arange(cards, after) + 1
        found["answer_at"] = np.where(with_card, np.cumsum(with_card) + after, 0)
        after += len(found["named"])
        found["member_at"] = np.arange(after, after + len(member)) + 1
    groups: tuple[Group, ...] = ()
    if reading:
        groups = _reading(found, np.asarray(lengths), offered.sum(1), reading)
    return Places(found, cards, most, groups)


def _rows(x: Tensor, at: Tensor) -> Tensor:
    """The rows of ``x`` at ``at``, and nothing where that is as many as it has."""
    return torch.cat((x, x.new_zeros(1, *x.shape[1:]))).index_select(0, at)


class _Moved(torch.autograd.Function):
    """The rows of a matrix brought to other places, each to one at most: ``to`` names the row
    each place holds, or as many as there are rows for none, and ``back`` the place of each
    row the same way. So the gradient is brought back as the rows were brought, by looking
    rows up, where that of a look-up would be summed."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, to: Tensor, back: Tensor) -> Tensor:
        ctx.save_for_backward(back)
        return _rows(x, to)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        return _rows(grad, ctx.saved_tensors[0]), None, None


class _Given(torch.autograd.Function):
    """A decision's row given to each of its answers, the answers' gradients summed over the
    places the batch gives them."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, decision: Tensor, back: Tensor) -> Tensor:
        ctx.save_for_backward(back)
        ctx.count = x.shape[0]
        return x.index_select(0, decision)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        laid = _rows(grad, ctx.saved_tensors[0])
        return laid.view(ctx.count, -1, grad.shape[-1]).sum(1), None, None


class _Added(torch.autograd.Function):
    """A table of ``count`` rows, each the sum of the rows of ``x`` given to it."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, to: Tensor, count: int) -> Tensor:
        ctx.save_for_backward(to)
        return torch.ops.aten.embedding_dense_backward(x, to, count, -1, False)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        return grad.index_select(0, ctx.saved_tensors[0]), None, None


def moved(x: Tensor, to: Tensor, back: Tensor) -> Tensor:
    return _Moved.apply(x, to, back)


def laid(x: Tensor, index: Tensor, back: Tensor, *shape: int) -> Tensor:
    """Rows in the places of a batch again, nothing where it holds none: ``index`` the place of
    each row, ``back`` the row of each place."""
    return _Moved.apply(x, back, index).view(*shape, x.shape[-1])


def given(x: Tensor, decision: Tensor, back: Tensor) -> Tensor:
    return _Given.apply(x, decision, back)


def added(x: Tensor, to: Tensor, count: int) -> Tensor:
    return _Added.apply(x, to, count)


def held(value: Tensor, at: Tensor, of: int) -> Tensor:
    """What an array of a batch gives at the places ``at`` of its first ``of`` dimensions."""
    return value.flatten(0, of - 1).index_select(0, at)


def sent(arrays: Mapping[str, np.ndarray], found: Places, device: Any) -> Batch:
    """A batch and its places on ``device``, on a card in one copy (`copies.sent`)."""
    from . import copies

    names = {f"there {name}": value for name, value in found.arrays.items()}
    whole = copies.sent({**arrays, **names}, device)
    batch = Batch({name: whole[name] for name in arrays})
    batch.there = Places(
        {name: whole[f"there {name}"] for name in found.arrays},
        found.state_cards,
        found.members,
        found.groups,
    )
    return batch

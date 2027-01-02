"""Networks of one shape answering their decisions in one call: their
weights stacked (`torch.func`), each network's decisions laid out beside the
others' and filled out with zeros to as many as the most of them.

A copy's teachers, one network for each deck, answer a round of their decks'
decisions so (`pool.taught_games`) in place of a call for each deck.

Of a hundred champions in the other seat (`deck_champions.DeckChampions`) a
round asks some once and others ten times, and many not at all: laid out as
they are, each filled out to as many as the most of them, the call would hold
many times the round's decisions. With ``spread`` the weights of the networks
asked alone are taken, those of one asked more than `_each` decisions taken
again for the rest. A card's identity, half of what a network holds, is read
where it lies, none of it taken.

`torch.func.vmap` does not take `torch.nn.LSTM`: the history's LSTM is
written out from its equations here, and its sums are not worked out in the
order PyTorch's own kernels work them out, so the answers are the networks'
own only to their last digits.

With ``largest`` the call is answered from graphs of fixed sizes
(`graphs.Graphs`, CUDA graphs on a card), the networks' decisions laid end to
end, each network's filled out to the next of the counts of decisions a graph
holds, as a single network's call is.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

from . import apart, copies
from .graphs import Graphs, counts
from .model import CardRowEmbedding


def lstm(steps: torch.Tensor, cells: torch.nn.LSTM) -> torch.Tensor:
    """An LSTM of one layer over every step of every row, from zero states,
    as `torch.nn.LSTM` works it out: its output at each step."""
    inputs = F.linear(steps, cells.weight_ih_l0, cells.bias_ih_l0)
    hidden = steps.new_zeros((steps.shape[0], cells.hidden_size))
    cell = steps.new_zeros((steps.shape[0], cells.hidden_size))
    outputs = []
    for step in range(steps.shape[1]):
        gates = inputs[:, step] + F.linear(hidden, cells.weight_hh_l0, cells.bias_hh_l0)
        enter, forget, cell_gate, out = gates.chunk(4, -1)
        cell = torch.sigmoid(forget) * cell + torch.sigmoid(enter) * torch.tanh(cell_gate)
        hidden = torch.sigmoid(out) * torch.tanh(cell)
        outputs.append(hidden)
    return torch.stack(outputs, 1)


class Laid(torch.nn.Module):
    """Stacked networks as one model of their decisions laid end to end, as
    many of each network's: what a graph of them records."""

    def __init__(self, stacked: Stacked) -> None:
        super().__init__()
        self.stacked = stacked

    def forward(self, tensors: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        networks = len(self.stacked.decks)
        count = next(iter(tensors.values())).shape[0] // networks
        laid = {
            name: tensor.view(networks, count, *tensor.shape[1:])
            for name, tensor in tensors.items()
        }
        logits, values = self.stacked.call(self.stacked.params, self.stacked.buffers, laid)
        return logits.reshape(networks * count, -1), values.reshape(networks * count)


class Stacked:
    """The networks ``models``, by deck, answering together on ``device``,
    from graphs of calls of up to ``largest`` decisions of each where it is
    named."""

    def __init__(
        self,
        models: dict[Any, torch.nn.Module],
        device: str,
        *,
        largest: int = 0,
        spread: bool = False,
    ) -> None:
        if not models:
            raise ValueError("Networks stacked are one at least")
        if spread and largest:
            raise ValueError("Networks spread out by what they are asked have no fixed sizes")
        self.decks = sorted(models)
        self.place = {deck: place for place, deck in enumerate(self.decks)}
        self.device = str(device)
        params, buffers = stack_module_state([models[deck] for deck in self.decks])
        self.params = {name: value.detach().to(self.device) for name, value in params.items()}
        self.buffers = {name: value.to(self.device) for name, value in buffers.items()}
        # The shape the stacked weights are put in, holding none of its own.
        base = copy.deepcopy(models[self.decks[0]]).to("meta")
        if base.history.num_layers != 1 or base.history.bidirectional:
            raise ValueError("The history's LSTM written out is of one layer and one way")

        def history(tensor: dict[str, Any], described: Any = None) -> Any:
            steps = base._history_steps(tensor, described)
            return base._history_read(lstm(steps, base.history), tensor["history_lengths"])

        base._history = history
        self.spread = spread
        # Every network's rows of cards, one network's after another's, where they are spread out.
        self.cards: torch.Tensor | None = None
        self.codes: torch.Tensor | None = None
        if spread:
            self._cards_laid(base)

        def one(params: dict[str, Any], buffers: dict[str, Any], tensors: dict[str, Any]) -> Any:
            return functional_call(base, (params, buffers), (tensors,))

        self.call = vmap(one)
        # The counts of decisions of each network a graph holds.
        self.counts = counts(largest) if largest else []
        self.graphs: Graphs | None = None
        if largest:
            self.graphs = Graphs(Laid(self), self.device, largest=largest)
            self.graphs.counts = [len(self.decks) * count for count in self.counts]

    def begin_update(self) -> None:
        """An update's games begin (`graphs.Graphs.begin_update`)."""
        if self.graphs is not None:
            self.graphs.begin_update()

    def answer(self, arrays: dict[str, np.ndarray], decks: np.ndarray) -> torch.Tensor:
        """The logits of each decision of ``arrays`` by the network of its
        deck (``decks``, one for each), in their order.  A batch that holds
        decisions far wider than the others is answered apart (`apart`)."""
        split = apart.parts(arrays)
        if split is not None:
            count, width = arrays["action_mask"].shape
            logits = None
            for some, part in split:
                found = self.answer(part, decks[some])
                if logits is None:
                    logits = found.new_full((count, width), float("-inf"))
                logits[copies.moved(torch.from_numpy(some), found.device), : found.shape[1]] = found
            return logits
        rows = {deck: np.flatnonzero(decks == deck) for deck in sorted(set(decks.tolist()))}
        missing = [deck for deck in rows if deck not in self.place]
        if missing:
            raise ValueError(f"No network stacked plays {', '.join(map(str, missing))}")
        if self.spread:
            return self._spread(arrays, rows)
        most = max(len(found) for found in rows.values())
        # From a graph, each network's decisions are as many as a graph holds.
        each = next((count for count in self.counts if count >= most), most)
        networks = len(self.decks)
        laid = {}
        for name, array in arrays.items():
            whole = np.zeros((networks, each, *array.shape[1:]), dtype=array.dtype)
            for deck, found in rows.items():
                whole[self.place[deck], : len(found)] = array[found]
            laid[name] = whole
        made = None
        if self.graphs is not None:
            made = self.graphs.answer(
                {
                    name: whole.reshape(networks * each, *whole.shape[2:])
                    for name, whole in laid.items()
                }
            )
        if made is None:
            # In one copy, not waited for (`copies`).
            tensors = copies.sent(laid, self.device)
            with torch.no_grad():
                logits, _ = self.call(self.params, self.buffers, tensors)
        else:
            # A graph's answers are filled out to its widths: the call's are
            # the first of them.
            width = arrays["action_mask"].shape[-1]
            logits = made[0].reshape(networks, each, -1)[..., :width]
        answered = torch.empty(
            (len(decks), logits.shape[-1]), dtype=logits.dtype, device=logits.device
        )
        for deck, found in rows.items():
            places = copies.moved(torch.from_numpy(found), logits.device)
            answered[places] = logits[self.place[deck], : len(found)]
        return answered

    def put(self, out: Any, deck: Any, model: torch.nn.Module) -> None:
        """The network ``model`` of ``deck`` in the place of ``out``'s, of the
        same shape and made with the same cards. What was asked before answers
        as it was: the copies come after it on the device."""
        if not self.spread:
            raise ValueError("Networks are put in others' places where they are spread out")
        if deck in self.place:
            raise ValueError(f"A network of {deck} is among those stacked")
        at = self.place.pop(out)
        given = {**dict(model.named_parameters()), **dict(model.named_buffers())}
        cards = given.pop("card_identity.table.weight").detach()
        codes = given.pop("card_identity.codes")
        assert self.cards is not None and self.codes is not None
        if cards.shape[0] != self.rows_each or not torch.equal(codes.cpu(), self._codes_held):
            raise ValueError("The networks stacked were not made with the same cards")
        self.cards[at * self.rows_each : (at + 1) * self.rows_each].copy_(cards)
        for name, value in given.items():
            held = self.params if name in self.params else self.buffers
            held[name][at].copy_(value.detach())
        self.place[deck] = at
        self.decks[at] = deck

    def _cards_laid(self, base: Any) -> None:
        """The networks' rows of cards laid one network's after another's, and
        a card's identity read there, by the network's own place among them
        (``of``), in place of a table each is given."""
        identity = base.card_identity
        if not isinstance(identity, CardRowEmbedding):
            raise TypeError("Networks are spread out where each card has a row of its own")
        codes = self.buffers.pop("card_identity.codes")
        if not bool((codes == codes[:1]).all()):
            raise ValueError("The networks stacked were not made with the same cards")
        self.codes = codes[0].contiguous()
        self._codes_held = self.codes.cpu()
        tables = self.params.pop("card_identity.table.weight")
        self.cards = tables.flatten(0, 1)
        self.rows_each = tables.shape[1]
        base.card_identity = _CardsOfAll(self.codes, self.cards, self.rows_each)
        self.buffers["card_identity.of"] = torch.arange(
            len(self.decks), dtype=torch.int64, device=self.device
        )

    def _spread(self, arrays: dict[str, np.ndarray], rows: dict[Any, np.ndarray]) -> torch.Tensor:
        """`answer` by the networks asked alone, each taken as often as its
        decisions fill a place of `_each` of them."""
        each = _each([len(found) for found in rows.values()])
        places = [
            (self.place[deck], found[start : start + each])
            for deck, found in rows.items()
            for start in range(0, len(found), each)
        ]
        # The decision of the round at each place laid out: none, one that only fills.
        at = np.full((len(places), each), -1, dtype=np.int64)
        for index, (_, found) in enumerate(places):
            at[index, : len(found)] = found
        held = at >= 0
        laid = {}
        for name, array in arrays.items():
            whole = np.zeros((*at.shape, *array.shape[1:]), dtype=array.dtype)
            whole[held] = array[at[held]]
            laid[name] = whole
        tensors = copies.sent(laid, self.device)
        which = [place for place, _ in places]
        params, buffers = self.params, self.buffers
        if which != list(range(len(self.decks))):
            taken = copies.moved(torch.tensor(which, dtype=torch.int64), self.device)
            params = {name: value.index_select(0, taken) for name, value in params.items()}
            buffers = {name: value.index_select(0, taken) for name, value in buffers.items()}
        with torch.no_grad():
            logits, _ = self.call(params, buffers, tensors)
        answered = torch.empty(
            (int(held.sum()), logits.shape[-1]), dtype=logits.dtype, device=logits.device
        )
        filled = copies.moved(torch.from_numpy(np.flatnonzero(held)), logits.device)
        answered[copies.moved(torch.from_numpy(at[held]), logits.device)] = logits.flatten(0, 1)[
            filled
        ]
        return answered


# What taking a network's weights for a place costs the card beside answering one more decision
# there, in decisions.
TAKEN = 2.0


def _each(asked: list[int]) -> int:
    """How many decisions a place holds where networks are asked ``asked``
    each: what costs the least over its places, filled or not."""
    return min(
        range(1, max(asked) + 1),
        key=lambda each: sum(-(-count // each) for count in asked) * (each + TAKEN),
    )


class _CardsOfAll(torch.nn.Module):
    """A card's identity in one network of several (`CardRowEmbedding`), read
    from the rows of all of them laid one network's after another's: this
    network's begin after those of the ``of`` before it."""

    def __init__(self, codes: torch.Tensor, cards: torch.Tensor, each: int) -> None:
        super().__init__()
        self.register_buffer("of", torch.zeros((), dtype=torch.int64, device="meta"))
        # Not the module's own: shared by every network, and never taken.
        self.__dict__.update(codes=codes, cards=cards, each=each)

    def forward(self, card: torch.Tensor) -> torch.Tensor:
        codes = self.codes
        place = torch.searchsorted(codes, card).clamp_max(len(codes) - 1)
        place = torch.where(codes[place] == card, place, len(codes))
        return F.embedding(place + self.of * self.each, self.cards)

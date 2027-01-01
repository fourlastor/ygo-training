"""Dynamic-action policy/value network over one decision of a seat."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from . import there
from .card_rows import HALVES, CardRows, kept_of_whole, kept_table, whole_tables
from .card_table import CODES, ROWS, TABLE, CardTable
from .config import (
    BOARD_REPRESENTATIONS,
    EFFECT_INDEXES,
    LEAVE_OUT,
    MEMBER_VALUES,
    SEAT_VIEWS,
    left_out,
)
from .schema import (
    ACTION_KIND_VOCAB,
    ACTION_SCALAR_COUNT,
    ACTION_SCALARS,
    CARD_ARRAYS,
    CARD_COMPONENT_VOCAB,
    CARD_FACT_COUNT,
    CARD_STATUS_COUNT,
    CATEGORY_COUNT,
    CONTEXT_COUNT,
    DECISION_KIND_VOCAB,
    EFFECT_VOCAB,
    FULL_VIEWS,
    HINT_VOCAB,
    HISTORY_SCALAR_COUNT,
    HISTORY_SCALARS,
    LOCATION_VOCAB,
    NOTE_KIND_VOCAB,
    NOTE_SCALAR_COUNT,
    NUMERIC_COUNT,
    OPTION_VOCAB,
    PHASE_VOCAB,
    POSITION_VOCAB,
    SCALAR_COUNT,
    TOLD_SCALAR_COUNT,
)

# The environment's numbers for the two zones of the field.
MONSTER_ZONE = 3
SPELL_TRAP_ZONE = 4

# The effect an answer names, as the input gives it: its index among its
# card's strings, capped at 15 and divided by 15 (`input/src/pack.rs`), in
# the answers' scalars and the history's. A network that reads it as one of
# `EFFECT_KINDS` (`PolicyValueNet.effect_index`) looks each up in a table of
# its own, `EFFECT_WIDTH` wide.
ACTION_EFFECT = ACTION_SCALARS.index("effect_index")
HISTORY_EFFECT = HISTORY_SCALARS.index("effect_index")
EFFECT_KINDS = 16
EFFECT_WIDTH = 8
# What a member's value is capped at and divided by where a network reads
# it as the input gives an answer's own (`PolicyValueNet.member_values`).
MEMBER_LEVELS = 16

# The cards of the seat's view read by each other before the state reads them
# (`PolicyValueNet.board_representation` ``attended-mean``, format 19): the
# block that read a value best of those screened offline on seed B's duels
# (experiments/2026-12-16-attention-block-screen.md), each card brought to
# `ATTENDED_WIDTH` numbers, `ATTENDED_LAYERS` layers of `ATTENDED_HEADS` heads.
ATTENDED_WIDTH = 96
ATTENDED_LAYERS = 2
ATTENDED_HEADS = 4
# The answers of a network that read the cards themselves and each other
# (`PolicyValueNet.answer_layers`, format 23): as wide and with as many heads
# as the block above, in as many layers as the network is made with.
READING_WIDTH = 96
READING_HEADS = 4
# The answers of a decision that has no more of them than this read each
# other. A card named from the whole pool has thousands, each of which would
# read all the rest: they read the cards alone.
READING_ANSWERS = 64

# What a network that reads all a player can tell (`PolicyValueNet.seat_view`
# ``full``, format 21) brings to its first layers beside the rest: an option
# or a declaration, the kind of a note, and the notes of a decision, each read
# to `NOTE_WIDTH` numbers and summed. A decision has some two notes, one in a
# hundred more than eleven (300 duels between tournament lists, 2026-12-22):
# the sum is divided by `NOTES_OVER`.
OPTION_WIDTH = 16
NOTE_KIND_WIDTH = 16
NOTE_WIDTH = 64
NOTES_OVER = 4.0

# A table's gradient on a card is summed one of two ways (PyTorch's
# `embedding_dense_backward`, measured on 2026-11-26): for this many rows looked
# up or fewer, by a kernel that adds them a chunk at a time as they come; for
# more, by sorting them and adding each row's in the order they were looked up.
SORTED_PAST = 3072


def _with_columns(layer: nn.Linear, at: int, count: int) -> nn.Linear:
    """``layer`` reading ``count`` more inputs from its input ``at``: their
    weights 0, every other weight its own. Nothing is drawn."""
    wide = nn.utils.skip_init(nn.Linear, layer.in_features + count, layer.out_features)
    with torch.no_grad():
        weight = layer.weight
        wide.weight.copy_(
            torch.cat((weight[:, :at], weight.new_zeros(len(weight), count), weight[:, at:]), 1)
        )
        wide.bias.copy_(layer.bias)
    return wide


def _silent(inputs: int, outputs: int) -> nn.Linear:
    """A layer that gives nothing until it learns: every weight 0, no bias.
    Nothing is drawn."""
    layer = nn.utils.skip_init(nn.Linear, inputs, outputs, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


def _with_columns_replaced(layer: nn.Linear, at: int, count: int, by: int) -> nn.Linear:
    """``layer`` reading ``by`` inputs from its input ``at`` in place of the
    ``count`` it read there: their weights drawn as a layer as wide draws its
    own (within the inverse square root of its inputs, `nn.Linear`'s), every
    other weight its own."""
    inputs = layer.in_features - count + by
    replaced = nn.utils.skip_init(nn.Linear, inputs, layer.out_features)
    with torch.no_grad():
        weight = layer.weight
        bound = inputs**-0.5
        drawn = weight.new_empty(len(weight), by).uniform_(-bound, bound)
        replaced.weight.copy_(torch.cat((weight[:, :at], drawn, weight[:, at + count :]), 1))
        replaced.bias.copy_(layer.bias)
    return replaced


def _lstm_with_columns(lstm: nn.LSTM, at: int, count: int) -> nn.LSTM:
    """``lstm`` reading ``count`` more inputs from its input ``at``, as
    `_with_columns` makes a layer."""
    if lstm.num_layers != 1 or lstm.bidirectional or lstm.proj_size:
        raise ValueError("An LSTM of one layer, one way and no projection is widened here")
    wide = nn.LSTM(
        lstm.input_size + count, lstm.hidden_size, batch_first=lstm.batch_first, device="meta"
    ).to_empty(device=lstm.weight_ih_l0.device)
    with torch.no_grad():
        for name, value in lstm.named_parameters():
            if name.startswith("weight_ih"):
                value = torch.cat(
                    (value[:, :at], value.new_zeros(len(value), count), value[:, at:]), 1
                )
            getattr(wide, name).copy_(value)
    return wide


class _LookedUp(torch.autograd.Function):
    """The rows of several tables, each looked up as its own lookup looks it
    up, and the gradients of all of them worked out as one table's: the rows
    looked up of every table, table after table, in a table as tall as all of
    them and as wide as the widest. Each row of a table is then given what it
    was given in the order its own lookup gives it, and summed in the same
    chunks: past `SORTED_PAST` rows, each table's gradient is to the bit what
    its own lookup's is, for the card's work of one gradient where each table
    had one (docs/commands.md, a watched update)."""

    @staticmethod
    def forward(ctx: Any, count: int, *given: Tensor) -> tuple[Tensor, ...]:
        indices, weights = given[:count], given[count:]
        joined, start = [], 0
        for index, weight in zip(indices, weights, strict=True):
            flat = index.reshape(-1)
            joined.append(flat + start if start else flat)
            start += weight.shape[0]
        ctx.save_for_backward(torch.cat(joined))
        ctx.looked = [
            (index.numel(), weight.shape[0], weight.shape[1])
            for index, weight in zip(indices, weights, strict=True)
        ]
        return tuple(
            nn.functional.embedding(index, weight)
            for index, weight in zip(indices, weights, strict=True)
        )

    @staticmethod
    def backward(ctx: Any, *grads: Tensor | None) -> tuple[Tensor | None, ...]:
        (joined,) = ctx.saved_tensors
        given = next(grad for grad in grads if grad is not None)
        width = max(columns for _, _, columns in ctx.looked)
        rows = sum(height for _, height, _ in ctx.looked)
        whole = given.new_zeros((joined.shape[0], width))
        start = 0
        for grad, (count, _, columns) in zip(grads, ctx.looked, strict=True):
            if grad is not None:
                whole[start : start + count, :columns] = grad.reshape(count, columns)
            start += count
        summed = torch.ops.aten.embedding_dense_backward(whole, joined, rows, -1, False)
        weights, start = [], 0
        for _, height, columns in ctx.looked:
            weights.append(summed[start : start + height, :columns])
            start += height
        return (None, *([None] * len(ctx.looked)), *weights)


class CardIdentityEmbedding(nn.Module):
    """Collision-free uint32 card identity using two 16-bit components.

    It may be kept to the rows of the codes duels show (`keep`, `card_rows`):
    a code's halves are then found among the rows kept, and a half that is
    not kept reads a last row of zeros, which never learns."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        low_dim = embedding_dim // 2
        high_dim = embedding_dim - low_dim
        self.low = nn.Embedding(CARD_COMPONENT_VOCAB, low_dim)
        self.high = nn.Embedding(CARD_COMPONENT_VOCAB, high_dim)
        # The rows kept, where the tables are kept to some; whether they learn;
        # and of tables that learn, the whole tables as they were read, in the
        # machine's memory, for them to be written whole.
        self.rows: CardRows | None = None
        self.learns = False
        self._whole: dict[str, Tensor] | None = None

    def keep(self, rows: CardRows, *, learns: bool = False) -> None:
        """The tables kept to ``rows``, each with a last row of zeros. Tables
        that do not learn (a teacher's, a checkpoint's held for the other
        seat) are kept once their state is taken, and never write it again.
        Tables that ``learns`` keep their whole tables beside, write them
        whole with the rows kept as they are, and read whole tables to the
        rows kept: their optimizer is told (`card_rows.whole_optimizer`)."""
        if self.rows is not None:
            raise ValueError("A card identity is kept to its rows once")
        if learns:
            self._whole = {
                half: getattr(self, half).weight.detach().to("cpu", copy=True) for half in HALVES
            }
        self.low = kept_table(self.low.weight, rows.low, learns=learns)
        self.high = kept_table(self.high.weight, rows.high, learns=learns)
        self.rows = rows
        self.learns = learns
        rows.places(self.low.weight.device)
        self.register_state_dict_post_hook(whole_tables)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        if self.rows is not None:
            kept_of_whole(self, state_dict, prefix)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, card: Tensor) -> Tensor:
        low = card & 0xFFFF
        high = (card >> 16) & 0xFFFF
        if self.rows is not None:
            low_places, high_places = self.rows.places(card.device)
            low, high = low_places[low], high_places[high]
        return torch.cat((self.low(low), self.high(high)), dim=-1)


class CardRowEmbedding(nn.Module):
    """A card's identity as a row of its own (docs/gen-3-candidates.md, 15):
    one for each code of ``codes``, the cards of the databases the engine
    read when the network was made and 0, a card that is hidden. A code not
    among them reads a last row of zeros, which never learns. The codes are
    kept in the network's state, so that a card's row is the one it was
    made with, whatever databases a later run reads.

    The two halves (`CardIdentityEmbedding`) share their rows by the bits of
    a passcode: 94% of the pool's cards share their high row with other
    cards of it. Made from them (`of_halves`), each card's row begins as its
    two halves side by side: the network answers as theirs does until it
    learns, and only the sharing is gone."""

    def __init__(self, codes: Tensor, embedding_dim: int):
        super().__init__()
        codes = torch.as_tensor(codes).detach().to("cpu", torch.int64).reshape(-1)
        if not len(codes) or int(codes[0]) != 0 or int(codes[-1]) >= 1 << 32:
            raise ValueError("A network's cards are 32-bit codes, 0 the first")
        if len(codes) > 1 and not bool((codes[1:] > codes[:-1]).all()):
            raise ValueError("A network's cards are in order, each once")
        self.register_buffer("codes", codes.clone())
        # Made as it is given, its rows set after: no generator is drawn
        # from, so that every weight drawn after it is drawn as for halves.
        self.table = nn.Embedding.from_pretrained(
            torch.zeros(len(codes) + 1, embedding_dim), freeze=False, padding_idx=len(codes)
        )

    @classmethod
    def of_halves(cls, halves: CardIdentityEmbedding, codes: Tensor) -> CardRowEmbedding:
        """A row for each code of ``codes``, each its two halves of
        ``halves`` side by side."""
        if halves.rows is not None:
            raise ValueError("A card's rows are made of whole halves")
        made = cls(codes, halves.low.embedding_dim + halves.high.embedding_dim)
        made = made.to(halves.low.weight.device)
        with torch.no_grad():
            made.table.weight[:-1] = torch.cat(
                (
                    halves.low.weight[made.codes & 0xFFFF],
                    halves.high.weight[(made.codes >> 16) & 0xFFFF],
                ),
                dim=-1,
            )
        return made

    def keep(self, rows: CardRows, *, learns: bool = False) -> None:
        """Nothing to keep (`CardIdentityEmbedding.keep`): a row for each card
        it was made with, and for no other code."""

    def forward(self, card: Tensor) -> Tensor:
        codes = self.codes
        place = torch.searchsorted(codes, card).clamp_max(codes.shape[0] - 1)
        return self.table(torch.where(codes[place] == card, place, codes.shape[0]))


class NormedLinear(nn.Linear):
    """A layer whose numbers are normalised over the layer (LayerNorm,
    https://arxiv.org/abs/1607.06450) before anything reads them: whatever
    the size of what it reads, and however far its weights have grown, what
    it gives keeps one size, each number with a gain and a shift of its own.
    It is an `nn.Linear` in every other way, its weights under the same
    names."""

    def __init__(self, inputs: int, outputs: int, device: torch.device | str | None = None):
        super().__init__(inputs, outputs, device=device)
        self.gain = nn.Parameter(torch.ones(outputs, device=device))
        self.shift = nn.Parameter(torch.zeros(outputs, device=device))

    @classmethod
    def of(cls, layer: nn.Linear) -> NormedLinear:
        """``layer``, its own weights, with what it gives normalised. No
        number is drawn: every weight drawn after it is as without."""
        made = cls(layer.in_features, layer.out_features, device="meta")
        made.weight, made.bias = layer.weight, layer.bias
        made.gain = nn.Parameter(torch.ones_like(layer.bias))
        made.shift = nn.Parameter(torch.zeros_like(layer.bias))
        return made

    def forward(self, x: Tensor) -> Tensor:
        return nn.functional.layer_norm(super().forward(x), self.gain.shape, self.gain, self.shift)


class _AttendingLayer(nn.Module):
    """A layer of cards that read each other: ``x + attention(LayerNorm(x))``,
    then ``x + feedforward(LayerNorm(x))``, the feedforward twice as wide.
    The attention is `nn.MultiheadAttention`'s, its weights begun as it begins
    them, and worked out here by its sums, as `PolicyValueNet._attend_board`
    is: the same with a gradient and without, and the same at every call
    where the trainer asks a card for deterministic algorithms."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError(f"A width of {width} is not shared among {heads} heads")
        self.heads = heads
        self.first = nn.LayerNorm(width)
        # Every head's queries, keys and values at once, and what the heads
        # read brought back: `nn.MultiheadAttention`'s in_proj and out_proj.
        self.attend_in = nn.Linear(width, 3 * width)
        self.attend_out = nn.Linear(width, width)
        nn.init.xavier_uniform_(self.attend_in.weight)
        nn.init.zeros_(self.attend_in.bias)
        nn.init.zeros_(self.attend_out.bias)
        self.second = nn.LayerNorm(width)
        self.forward_layers = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, width)
        )

    def forward(self, x: Tensor, attending: Tensor) -> Tensor:
        batch, cards, width = x.shape
        shape = (batch, cards, 3, self.heads, width // self.heads)
        queries, keys, values = self.attend_in(self.first(x)).view(shape).permute(2, 0, 3, 1, 4)
        scores = queries @ keys.transpose(-1, -2) * (width // self.heads) ** -0.5
        scores = scores.masked_fill(~attending[:, None, None, :], float("-inf"))
        read = (scores.softmax(-1) @ values).transpose(1, 2).reshape(batch, cards, width)
        x = x + self.attend_out(read)
        return x + self.forward_layers(self.second(x))


class AttendedCards(nn.Module):
    """The cards of a state read by each other, then their mean: each card
    brought to ``width`` numbers, ``layers`` layers of cards that read each
    other (`_AttendingLayer`), a LayerNorm after them, and the mean of the
    cards there are. A card reads every card of the state, hands, Graveyards
    and Extra Deck as well as the field."""

    def __init__(
        self,
        card: int,
        width: int = ATTENDED_WIDTH,
        layers: int = ATTENDED_LAYERS,
        heads: int = ATTENDED_HEADS,
    ):
        super().__init__()
        self.width = width
        self.down = nn.Linear(card, width)
        self.layers = nn.ModuleList(_AttendingLayer(width, heads) for _ in range(layers))
        self.last = nn.LayerNorm(width)

    def forward(self, cards: Tensor, present: Tensor) -> Tensor:
        return PolicyValueNet._masked_mean(self.each(cards, present), present)

    def each(self, cards: Tensor, present: Tensor) -> Tensor:
        """Every card once it has read the others, before their mean."""
        if cards.shape[1] == 0:
            return cards.new_zeros(cards.shape[0], 0, self.width)
        # A state of no card, as a row a batch is filled out with, reads its
        # first place, so that no attention is over nothing; what it reads
        # is dropped by the mean after.
        attending = present.clone()
        attending[:, 0] |= ~present.any(1)
        x = self.down(cards)
        for layer in self.layers:
            x = layer(x, attending)
        return self.last(x)


class _ReadingLayer(nn.Module):
    """A layer of answers that read: ``x + attention(LayerNorm(x))``, where
    each answer asks and the cards and the answers themselves tell, then
    ``x + feedforward(LayerNorm(x))``, the feedforward twice as wide. The
    attention is `nn.MultiheadAttention`'s, its weights begun as it begins
    them, and worked out by its sums, as `_AttendingLayer`'s is."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError(f"A width of {width} is not shared among {heads} heads")
        self.heads = heads
        self.first = nn.LayerNorm(width)
        self.asks = nn.Linear(width, width)
        self.keys = nn.Linear(width, width)
        self.values = nn.Linear(width, width)
        self.attend_out = nn.Linear(width, width)
        for layer in (self.asks, self.keys, self.values):
            # A third each of `nn.MultiheadAttention`'s in_proj, drawn as the whole of it is.
            nn.init.xavier_uniform_(layer.weight, gain=2**-0.5)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.attend_out.bias)
        self.second = nn.LayerNorm(width)
        self.forward_layers = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, width)
        )

    def _of_heads(self, given: Tensor) -> Tensor:
        batch, many, width = given.shape
        return given.view(batch, many, self.heads, width // self.heads).transpose(1, 2)

    def forward(self, x: Tensor, cards: Tensor, telling: Tensor) -> Tensor:
        # The cards tell, and as many of the first answers as ``telling`` has
        # places after them.
        asking = self.first(x)
        told = torch.cat((cards, asking[:, : telling.shape[1] - cards.shape[1]]), dim=1)
        queries = self._of_heads(self.asks(asking))
        keys, values = self._of_heads(self.keys(told)), self._of_heads(self.values(told))
        scores = queries @ keys.transpose(-1, -2) * (x.shape[-1] // self.heads) ** -0.5
        scores = scores.masked_fill(~telling[:, None, None, :], float("-inf"))
        x = x + self.attend_out((scores.softmax(-1) @ values).transpose(1, 2).reshape(x.shape))
        return x + self.forward_layers(self.second(x))

    def rows(self, x: Tensor, cards: Tensor, at: there.Places) -> Tensor:
        """The same of the answers and the cards a batch holds, a row each (`there`): they are
        laid out in places for the attention alone, a group of decisions at a time."""
        asking = self.first(x)
        told = torch.cat((cards, asking))
        width = x.shape[1]
        telling = at["telling"]
        tells = there.laid(
            torch.cat((self.keys(told), self.values(told)), dim=-1),
            at["told_back"],
            at["told"],
            *telling.shape,
        )
        queries = there.moved(self.asks(asking), at["asks"], at["asks_back"])
        read = []
        for group in at.groups:
            mine = slice(group.start, group.end)
            keys, values = (
                self._of_heads(part) for part in tells[mine, : group.told].split(width, dim=-1)
            )
            asks = queries[group.place : group.place + group.places]
            scores = self._of_heads(asks.view(-1, group.answers, width)) @ keys.transpose(-1, -2)
            scores = (scores * (width // self.heads) ** -0.5).masked_fill(
                ~telling[mine, None, None, : group.told], float("-inf")
            )
            read.append((scores.softmax(-1) @ values).transpose(1, 2).reshape(-1, width))
        x = x + self.attend_out(there.moved(torch.cat(read), at["asks_back"], at["asks"]))
        return x + self.forward_layers(self.second(x))


class ReadingAnswers(nn.Module):
    """What each answer reads of the cards of the state, each apart, and of
    the other answers: an answer and the state it would be given in brought
    to ``width`` numbers, and so each card; ``layers`` layers of answers that
    read the cards and each other (`_ReadingLayer`); a LayerNorm; and what
    was read brought back to an answer's numbers, to be added to them. That
    last layer begins at 0: until training moves it an answer is what it was
    without. The answers of a decision of more than `READING_ANSWERS` read the
    cards alone."""

    def __init__(
        self,
        card: int,
        hidden: int,
        layers: int,
        width: int = READING_WIDTH,
        heads: int = READING_HEADS,
    ):
        super().__init__()
        self.answer = nn.Linear(2 * hidden, width)
        self.card = nn.Linear(card, width)
        self.cards = nn.LayerNorm(width)
        self.layers = nn.ModuleList(_ReadingLayer(width, heads) for _ in range(layers))
        self.last = nn.LayerNorm(width)
        self.read = nn.Linear(width, hidden)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def forward(self, answers: Tensor, offered: Tensor, cards: Tensor, present: Tensor) -> Tensor:
        # As a decision has its own answers, not as its batch is filled out:
        # few enough to read each other, or with no card to read.
        few = offered.sum(1, keepdim=True) <= READING_ANSWERS
        tells = offered & (few | ~present.any(1, keepdim=True))
        telling = torch.cat((present, tells[:, :READING_ANSWERS]), dim=1)
        # A row of no card and no answer, as one a batch is filled out with,
        # reads its first place, so that no attention is over nothing; what
        # it reads is an answer that is not offered.
        telling[:, 0] |= ~telling.any(1)
        x, cards = self.answer(answers), self.cards(self.card(cards))
        for layer in self.layers:
            x = layer(x, cards, telling)
        return self.read(self.last(x))

    def rows(self, answers: Tensor, cards: Tensor, at: there.Places) -> Tensor:
        """The same of the answers and the cards a batch holds, a row each (`there`)."""
        x, cards = self.answer(answers), self.cards(self.card(cards))
        for layer in self.layers:
            x = layer.rows(x, cards, at)
        return self.read(self.last(x))


class PolicyValueNet(nn.Module):
    """Scores only the answers a decision offers.

    Its input is the batch the library builds of decisions, described in
    ``schema.py``.  Every card, wherever it appears (in the state, in the
    decision's context, as the card or a member of an answer), goes through
    one encoder of a card where it lies.

    From format 16 a model may be told more of a card than its input gives,
    by the code the input carries (``card_table``): with ``descriptions`` a
    fixed vector of what the card's text says, through a layer of its own
    and added to the card's identity wherever the identity is read; with
    ``hide_identities`` the identity of that share of the cards hidden in
    each update of training (``hide``), and at play the identity of every
    card it was not trained on (``play``), which it keeps.

    From format 17, with ``identity_codes`` a card's identity is a row of its own
    for each of those codes (`CardRowEmbedding`), made of the two halves the
    network draws first: under one seed it begins as the network of halves,
    every other weight the same.

    From format 18 (docs/gen-3-candidates.md, 18) it may read an answer's
    members and effect otherwise than every network before it: with
    ``member_values`` ``levels`` each member's value as the input gives the
    answer's own (`_member_values`); with ``effect_index`` ``kinds`` the effect
    an answer names, in the answers and in the history, as one of sixteen,
    each a row of a table of its own (`effect_kinds`). The input is the same.

    From format 19 (docs/gen-3-candidates.md, 1) its state may read the cards
    of the seat's view once each has read the others: with
    ``board_representation`` ``attended-mean`` the state reads their mean
    through `AttendedCards` in place of the plain mean of the cards. Under one
    seed it begins as the network that reads the plain mean, every other
    weight the same.

    From format 21 (docs/gen-3-candidates.md, 22) it may be shown all a player
    can tell: with ``seat_view`` ``full`` its input holds arrays of its own for
    that (`schema.TOLD_ARRAY_SCHEMA`). What was done to a card and by it is read
    by the one encoder of a card where it lies; a card reads the one it lies
    under or holds to, and those under it or holding to it (`_holding`); a card
    of the state that the question or an answer names is read as it is there
    (`_named_cards`); and the state reads the notes the seat keeps (`_notes`).
    What is read so begins at 0: under one seed the network begins as the one
    shown what the seat keeps, every other weight the same.

    From format 22 its layers may be normalised (``layer_norm``): what each
    layer before a ReLU gives (`NormedLinear`), and the mean of the state's
    cards as the state reads it. Without it nothing in the network is but the
    attention's: what its layers give is a tenth of a unit in size when it
    begins and grows as it trains, and of what reaches the state's first layer
    then the cards are a fiftieth
    (experiments/2026-12-26-what-learns-faster.md). The history is read as it
    is, small when it begins: normalised, an LSTM that has learned nothing
    would be two thirds of what the state reads. Under one seed it begins with
    the weights of the one without.

    From format 23 its answers may read the cards themselves (``answer_layers``,
    `ReadingAnswers`): each, before it is scored, every card of the state apart
    and every other answer, over that many layers of attention, where without
    an answer has its own cards and the state's one mean of all of them. What
    an answer reads is added to it, and begins at 0: under one seed it begins
    with the weights of the one without and answers as it does. The value
    reads the state as before. Where the cards read each other first
    (``attended-mean``) it is those the answers read, each once it has read the
    others.
    """

    def __init__(
        self,
        embedding_dim: int = 96,
        hidden_dim: int = 192,
        *,
        board_representation: str = "mean-pool",
        leave_out: tuple[str, ...] = (),
        cards: CardTable | None = None,
        descriptions: bool = False,
        hide_identities: float = 0.0,
        identity_codes: Tensor | None = None,
        member_values: str = "whole",
        effect_index: str = "number",
        seat_view: str = "shown",
        layer_norm: bool = False,
        answer_layers: int = 0,
    ):
        super().__init__()
        if board_representation not in BOARD_REPRESENTATIONS:
            raise ValueError(f"Unknown board representation {board_representation!r}")
        if member_values not in MEMBER_VALUES:
            raise ValueError(
                f"A member's value is read as one of {MEMBER_VALUES}, not {member_values!r}"
            )
        if effect_index not in EFFECT_INDEXES:
            raise ValueError(
                f"An answer's effect is read as one of {EFFECT_INDEXES}, not {effect_index!r}"
            )
        self.member_values = member_values
        self.effect_index = effect_index
        if seat_view not in SEAT_VIEWS:
            raise ValueError(f"A seat is shown one of {SEAT_VIEWS}, not {seat_view!r}")
        # What the seat the network plays is shown: what a pilot is, or what
        # the seat keeps of the other player's cards, on which nothing of the
        # network depends, or all a player can tell, which it has weights for
        # (`TrainerConfig.seat_view`). It is the view the network was trained
        # on, and plays with.
        self.seat_view = seat_view
        if any(part not in LEAVE_OUT for part in leave_out):
            raise ValueError(f"A model leaves out only {', '.join(LEAVE_OUT)}, not {leave_out!r}")
        self.board_representation = board_representation
        # What the model does not read of its input: each part is given
        # nothing where it was, and the network keeps every weight it has,
        # so that every model begins as the same network under one seed and
        # is set to read what its checkpoint was taught to (`checkpoints`).
        self.leave_out = left_out(leave_out)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        # Whether a card's small tables have their gradients worked out at once
        # where that gives the same bits (`_rows`); off, each its own, as the
        # tests compare.
        self.rows_at_once = True
        self.card_identity: CardIdentityEmbedding | CardRowEmbedding = CardIdentityEmbedding(
            embedding_dim
        )
        if identity_codes is not None:
            self.card_identity = CardRowEmbedding.of_halves(self.card_identity, identity_codes)
        self.card_kind_embedding = nn.Embedding(4, 8)
        self.attribute_embedding = nn.Embedding(16, 8)
        self.race_embedding = nn.Embedding(64, 12)
        self.level_embedding = nn.Embedding(16, 8)
        self.setcode_embedding = nn.Embedding(4096, 16)
        self.card_numeric = nn.Sequential(
            nn.Linear(NUMERIC_COUNT, 32), nn.ReLU(), nn.Linear(32, 24), nn.ReLU()
        )
        self.location_embedding = nn.Embedding(LOCATION_VOCAB, 16)
        self.position_embedding = nn.Embedding(POSITION_VOCAB, 12)
        self.controller_embedding = nn.Embedding(2, 4)
        self.phase_embedding = nn.Embedding(PHASE_VOCAB, 12)
        self.decision_kind_embedding = nn.Embedding(DECISION_KIND_VOCAB, 8)
        self.hint_embedding = nn.Embedding(HINT_VOCAB, 8)
        self.action_kind_embedding = nn.Embedding(ACTION_KIND_VOCAB, 24)
        self.card_representation_dim = embedding_dim + 8 + 8 + 12 + 8 + 16 + 24
        card = self.card_representation_dim
        self.placed_card_encoder = nn.Sequential(
            nn.Linear(card + 16 + 12 + 4 + CARD_STATUS_COUNT, card),
            nn.ReLU(),
        )
        self.context_encoder = nn.Sequential(nn.Linear(card, 48), nn.ReLU())
        self.action_member_encoder = nn.Sequential(nn.Linear(card + 3, embedding_dim), nn.ReLU())
        self.history = nn.LSTM(
            embedding_dim + 16 + 24 + HISTORY_SCALAR_COUNT, hidden_dim, batch_first=True
        )
        self.state = nn.Sequential(
            nn.Linear(
                card + 12 + 8 + 8 + SCALAR_COUNT + CONTEXT_COUNT * 48 + hidden_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.action = nn.Sequential(
            nn.Linear(card + 24 + ACTION_SCALAR_COUNT + embedding_dim + 1, hidden_dim),
            nn.ReLU(),
        )
        # Both representations own these parameters, so that their arms are
        # matched: pooling bypasses them, while tokens let each answer attend
        # to every card on the field.
        self.board_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.board_key = nn.Linear(card, hidden_dim, bias=False)
        self.board_value = nn.Linear(card, hidden_dim, bias=False)
        self.board_fusion = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.score = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Tanh()
        )
        # The lead an answer is predicted to have over the pilot's (see
        # `evaluate`).  The last parameters of the model: a checkpoint saved
        # before the head existed holds every one before it, in its place.
        # Worked out only where it is asked for: since its loss went
        # (2026-11-05) nothing that plays or trains reads it.
        self.lead = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        # What is told of a card beside its input.  Its parameters come after
        # every other: under one seed a model begins as the one that is not
        # told them, and they are drawn after it.
        if not 0.0 <= hide_identities <= 1.0:
            raise ValueError("A model hides the identities of a share of the cards: 0 to 1")
        self.reads_descriptions = bool(descriptions)
        self.hide_identities = float(hide_identities)
        if self.reads_descriptions or self.hides_identities:
            if cards is None:
                raise ValueError(
                    "A model told the cards' descriptions, or that hides their identities, "
                    "is given a card table"
                )
            self.register_buffer(CODES, cards.codes.clone())
        if self.reads_descriptions:
            assert cards is not None
            if cards.rows is None or cards.descriptions is None:
                raise ValueError("A model told the cards' descriptions is given a table of them")
            self.register_buffer(ROWS, cards.rows.clone())
            self.register_buffer(TABLE, cards.descriptions.clone())
            # A card without a description, or not in the table, adds nothing.
            self.description = nn.Linear(cards.width, embedding_dim, bias=False)
        if self.hides_identities:
            assert cards is not None
            count = len(cards.codes)
            # The cards of the table trained on: shown, with their identity,
            # in the games and the training of an update.
            self.register_buffer("card_trained", torch.zeros(count, dtype=torch.bool))
            # What is hidden now: the cards of the table so marked, and with
            # `hides_unknown` every code not in it but 0, a card not seen.
            self.register_buffer(
                "card_hidden", torch.zeros(count, dtype=torch.bool), persistent=False
            )
            self.register_buffer(
                "hides_unknown", torch.zeros((), dtype=torch.bool), persistent=False
            )
            # What a hidden card's identity is read as.
            self.hidden_identity = nn.Parameter(torch.zeros(embedding_dim))
        # The effect an answer names, as one of sixteen: its table drawn after
        # every other weight, and read by the answers' first layer and the
        # history's beside the kind of answer, by columns that begin at 0.
        # Under one seed the network begins as the one that reads the effect
        # as a number, every other weight the same, and answers as it does to
        # the rounding of a wider layer's sums.
        if effect_index == "kinds":
            self.effect_embedding = nn.Embedding(EFFECT_KINDS, EFFECT_WIDTH)
            self.action[0] = _with_columns(self.action[0], card + 24, EFFECT_WIDTH)
            self.history = _lstm_with_columns(self.history, embedding_dim + 16 + 24, EFFECT_WIDTH)
        # The cards of the state read by each other before the state reads
        # their mean: the block drawn after every other weight, then the
        # columns of the state's first layer that read what it gives, in
        # place of those that read the plain mean.
        if board_representation == "attended-mean":
            self.attended_cards = AttendedCards(card)
            self.state[0] = _with_columns_replaced(self.state[0], 0, card, ATTENDED_WIDTH)
        # All a player can tell: its tables and the notes' layer drawn after
        # every other weight, and what reads them, of the layers there are,
        # by columns that begin at 0.
        if self.reads_told:
            self.told_effect_embedding = nn.Embedding(EFFECT_VOCAB, EFFECT_WIDTH)
            self.option_embedding = nn.Embedding(OPTION_VOCAB, OPTION_WIDTH)
            self.note_kind_embedding = nn.Embedding(NOTE_KIND_VOCAB, NOTE_KIND_WIDTH)
            self.note_encoder = nn.Sequential(
                nn.Linear(
                    embedding_dim
                    + NOTE_KIND_WIDTH
                    + 4
                    + 16
                    + EFFECT_WIDTH
                    + OPTION_WIDTH
                    + NOTE_SCALAR_COUNT,
                    NOTE_WIDTH,
                ),
                nn.ReLU(),
            )
            # What a card reads of the one it lies under or holds to, and of
            # those that lie under it or hold to it.
            self.holder = _silent(card, card)
            self.held = _silent(card, card)
            for layer, columns in (
                (self.placed_card_encoder, CARD_FACT_COUNT),
                (self.context_encoder, EFFECT_WIDTH),
                (self.action, OPTION_WIDTH),
                (self.state, NOTE_WIDTH + TOLD_SCALAR_COUNT),
            ):
                layer[0] = _with_columns(layer[0], layer[0].in_features, columns)
        # The answers' reading of the cards and of each other, drawn after
        # every other weight and adding nothing at first.
        if isinstance(answer_layers, bool) or answer_layers != int(answer_layers):
            raise ValueError(f"answer_layers is a number of layers, not {answer_layers!r}")
        if answer_layers < 0:
            raise ValueError("answer_layers is 0 or more")
        self.answer_layers = int(answer_layers)
        if self.answer_layers:
            told = ATTENDED_WIDTH if board_representation == "attended-mean" else card
            self.reading_answers = ReadingAnswers(told, hidden_dim, self.answer_layers)
        # The layers normalised, once each is as wide as what it reads.
        self.layer_norm = bool(layer_norm)
        if self.layer_norm:
            for layers in (
                self.card_numeric,
                self.placed_card_encoder,
                self.context_encoder,
                self.action_member_encoder,
                self.state,
                self.action,
                self.score,
                self.value,
                *((self.note_encoder,) if self.reads_told else ()),
            ):
                for place in range(len(layers) - 1):
                    if isinstance(layers[place + 1], nn.ReLU):
                        layers[place] = NormedLinear.of(layers[place])
            self.board_norm = nn.LayerNorm(
                ATTENDED_WIDTH if board_representation == "attended-mean" else card
            )

    @property
    def hides_identities(self) -> bool:
        return self.hide_identities > 0.0

    @property
    def reads_told(self) -> bool:
        """Whether the network is shown all a player can tell (formats 21 and 25)."""
        return self.seat_view in FULL_VIEWS

    @staticmethod
    def effect_kinds(effect: Tensor) -> Tensor:
        """The effect an answer names, as the input gives it, as one of
        `EFFECT_KINDS`: the index it was before it was divided by 15."""
        return (effect * (EFFECT_KINDS - 1)).round().to(torch.int64).clamp(0, EFFECT_KINDS - 1)

    def _member_values(self, member_value: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """A member's value, the engine's number of a card of a selection (its
        level in a sum, its worth as a tribute, the counters a split takes
        from it), as the network reads its low and high halves: divided by
        65,535 (`whole`), where a level 4 reads 0.00006; or as the input
        gives the answer's own value, capped at 16 and divided by 16
        (`levels`), where it reads 0.25."""
        low, high = member_value & 0xFFFF, (member_value >> 16) & 0xFFFF
        if self.member_values == "levels":
            return (
                low.clamp_max(MEMBER_LEVELS).to(dtype) / float(MEMBER_LEVELS),
                high.clamp_max(MEMBER_LEVELS).to(dtype) / float(MEMBER_LEVELS),
            )
        return low.to(dtype) / 65535.0, high.to(dtype) / 65535.0

    @property
    def card_rows(self) -> str:
        """How a card's identity is read: ``halves``, two rows shared by the
        bits of its code, or ``cards``, a row of its own (format 17)."""
        return "cards" if isinstance(self.card_identity, CardRowEmbedding) else "halves"

    def hide(self, hidden: Tensor) -> None:
        """Hide the identities of the cards of the table ``hidden`` marks and
        show every other, as in the games and the training of an update."""
        self.card_hidden.copy_(hidden)
        self.hides_unknown.fill_(False)

    def play(self) -> None:
        """Hide what is hidden at play: the identity of every card of the
        table not trained on, and of every code not in the table but 0."""
        if self.hides_identities:
            self.card_hidden.copy_(~self.card_trained)
            self.hides_unknown.fill_(True)

    def trained_on(self, cards: Tensor) -> None:
        """Keep the cards of the table ``cards`` marks among those trained on."""
        self.card_trained.logical_or_(cards.to(self.card_trained.device))

    def _descriptions(self) -> Tensor | None:
        """Every description of the table as the model adds it to an
        identity, worked out once a call; none where it is not told them."""
        if not self.reads_descriptions:
            return None
        return self.description(self.card_descriptions)

    def _identity(self, card: Tensor, described: Tensor | None = None) -> Tensor:
        """A card's identity as the model reads it: learnt from its code,
        hidden where the model hides it, its description added where the
        model is told them (``described``, from ``_descriptions``)."""
        identity = self.card_identity(card)
        if not (self.reads_descriptions or self.hides_identities):
            return identity
        codes = self.card_codes
        place = torch.searchsorted(codes, card).clamp_max(codes.shape[0] - 1)
        known = codes[place] == card
        if self.hides_identities:
            hidden = torch.where(known, self.card_hidden[place], self.hides_unknown) & (card != 0)
            identity = torch.where(
                hidden.unsqueeze(-1), self.hidden_identity.to(identity.dtype), identity
            )
        if self.reads_descriptions:
            if described is None:
                described = self._descriptions()
            assert described is not None
            identity = (
                identity + described[torch.where(known, self.card_description_rows[place], 0)]
            )
        return identity

    @staticmethod
    def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
        weights = mask.unsqueeze(-1).to(values.dtype)
        return (values * weights).sum(-2) / weights.sum(-2).clamp_min(1)

    @staticmethod
    def _present(lengths: Tensor, width: int) -> Tensor:
        return torch.arange(width, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)

    def _rows(self, looked: list[tuple[nn.Embedding, Tensor]]) -> list[Tensor]:
        """Each index's rows of its table, as the table's own lookup gives
        them. Where they are learnt, their gradients are worked out at once
        (`_LookedUp`) wherever that gives the same bits: on a card, every
        lookup past `SORTED_PAST` rows; on a processor, which adds every row
        in the order it was looked up, always."""
        tables = [table for table, _ in looked]
        indices = [index for _, index in looked]
        if (
            self.rows_at_once
            and torch.is_grad_enabled()
            and any(table.weight.requires_grad for table in tables)
            and (
                indices[0].device.type == "cpu"
                or all(index.numel() > SORTED_PAST for index in indices)
            )
        ):
            return list(_LookedUp.apply(len(looked), *indices, *(table.weight for table in tables)))
        return [table(index) for table, index in looked]

    def _card_representation(
        self,
        card: Tensor,
        categories: Tensor,
        numeric: Tensor,
        described: Tensor | None = None,
        rows: list[Tensor] | None = None,
    ) -> Tensor:
        """Combine the identity index with structured, public card metadata:
        ``rows`` its kind's, attribute's, race's, level's and set codes' rows,
        where they are looked up already (`_placed_cards`)."""
        if categories.shape[-1] != CATEGORY_COUNT or numeric.shape[-1] != NUMERIC_COUNT:
            raise ValueError("Unexpected card metadata schema")
        setcodes = categories[..., 4:8]
        if rows is None:
            rows = self._rows(self._card_tables(categories))
        kind, attribute, race, level, set_embedding = rows
        set_mask = (setcodes != 0).unsqueeze(-1)
        set_embedding = (set_embedding * set_mask).sum(-2) / set_mask.sum(-2).clamp_min(1)
        return torch.cat(
            (
                self._identity(card, described),
                kind,
                attribute,
                race,
                level,
                set_embedding,
                self.card_numeric(numeric),
            ),
            dim=-1,
        )

    def _card_tables(self, categories: Tensor) -> list[tuple[nn.Embedding, Tensor]]:
        """A card's printed data, by the table each part of it is looked up in."""
        return [
            (self.card_kind_embedding, categories[..., 0]),
            (self.attribute_embedding, categories[..., 1]),
            (self.race_embedding, categories[..., 2]),
            (self.level_embedding, categories[..., 3]),
            (self.setcode_embedding, categories[..., 4:8]),
        ]

    def _placed_cards(
        self,
        tensor: dict[str, Tensor],
        prefix: str,
        described: Tensor | None = None,
        facts: Tensor | None = None,
    ) -> Tensor:
        """Encode the cards under ``prefix``, each where it lies and as it is,
        with ``facts``, what was done to it and by it, where the network is
        shown that."""
        categories = tensor[f"{prefix}categories"]
        rows = self._rows(
            [
                *self._card_tables(categories),
                (self.location_embedding, tensor[f"{prefix}location"]),
                (self.position_embedding, tensor[f"{prefix}position"]),
                (self.controller_embedding, tensor[f"{prefix}controller"]),
            ]
        )
        return self.placed_card_encoder(
            torch.cat(
                (
                    self._card_representation(
                        tensor[f"{prefix}card"],
                        categories,
                        tensor[f"{prefix}numeric"],
                        described,
                        rows[:5],
                    ),
                    *rows[5:],
                    tensor[f"{prefix}status"],
                    *(() if facts is None else (facts,)),
                ),
                dim=-1,
            )
        )

    def _told_cards(
        self, tensor: dict[str, Tensor], described: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Of a network shown all a player can tell, every card of a decision,
        each encoded once: the state's; and, behind a row of nothing, those
        and the cards the question and the answers name that are none of them
        (`_at_places`)."""
        if "state_fact" not in tensor:
            raise ValueError(
                "A network shown all a player can tell is given a decision without it: its seat "
                "is set up as its checkpoint says (`pool.seat_of`)"
            )
        width = tensor["state_card"].shape[1]
        whole = {
            f"placed_{name}": torch.cat((tensor[f"state_{name}"], tensor[f"named_{name}"]), dim=1)
            for name in CARD_ARRAYS
        }
        # Nothing was done to a card that lies nowhere the seat is told of.
        named = whole["placed_card"].shape[1] - width
        facts = nn.functional.pad(tensor["state_fact"], (0, 0, 0, named))
        cards = self._placed_cards(whole, "placed_", described, facts)
        cards = self._holding(cards, tensor["hold_card"], tensor["hold_host"])
        return cards[:, :width], nn.functional.pad(cards, (0, 0, 1, 0))

    def _holding(self, cards: Tensor, holding: Tensor, hosts: Tensor) -> Tensor:
        """The cards, each with what it reads of the one it lies under or
        holds to, and of all that lie under it or hold to it: ``holding`` the
        rows of those that do, counted from 1, and ``hosts`` of the ones they
        do it to, or 0."""
        rows = torch.arange(1, cards.shape[1] + 1, device=cards.device)
        held = (holding.unsqueeze(-1) == rows).to(cards.dtype)
        host = (hosts.unsqueeze(-1) == rows).to(cards.dtype)
        return (
            cards
            + held.transpose(1, 2) @ self.holder(host @ cards)
            + host.transpose(1, 2) @ self.held(held @ cards)
        )

    @staticmethod
    def _at_places(cards: Tensor, place: Tensor, width: int) -> Tensor:
        """The card at each ``place`` of a decision, of ``cards`` as
        `_told_cards` gives them, ``width`` of them the state's: one of those
        by its row counted from 1, below zero one of the others by its row
        counted from 1, and nothing at 0."""
        batch, count, size = cards.shape
        row = torch.where(place < 0, width - place, place).flatten(1)
        first = torch.arange(batch, device=place.device) * count
        found = nn.functional.embedding(
            row + first.unsqueeze(1), cards.reshape(batch * count, size)
        )
        return found.view(*place.shape, size)

    def _named_cards(
        self,
        tensor: dict[str, Tensor],
        part: str,
        described: Tensor | None,
        cards: tuple[Tensor, Tensor] | None,
    ) -> Tensor:
        """The cards the question or its answers name, by the ``part`` of the
        input that names them: encoded as they lie, or, of a network shown all
        a player can tell, found among ``cards``, its own (`_told_cards`)."""
        if cards is None:
            return self._placed_cards(tensor, f"{part}_", described)
        state, placed = cards
        return self._at_places(placed, tensor[f"{part}_place"], state.shape[1])

    def _notes(self, tensor: dict[str, Tensor], described: Tensor | None = None) -> Tensor:
        """What the seat keeps in mind: its notes, each read, and their sum."""
        notes = self._each_note(tensor, described)
        kept = self._present(tensor["note_lengths"], notes.shape[1])
        return (notes * kept.unsqueeze(-1)).sum(1) / NOTES_OVER

    def _each_note(self, tensor: dict[str, Tensor], described: Tensor | None) -> Tensor:
        return self.note_encoder(
            torch.cat(
                (
                    self._identity(tensor["note_card"], described),
                    *self._rows(
                        [
                            (self.note_kind_embedding, tensor["note_kind"]),
                            (self.controller_embedding, tensor["note_controller"]),
                            (self.location_embedding, tensor["note_location"]),
                            (self.told_effect_embedding, tensor["note_effect"]),
                            (self.option_embedding, tensor["note_option"]),
                        ]
                    ),
                    tensor["note_scalars"],
                ),
                dim=-1,
            )
        )

    def _history(self, tensor: dict[str, Tensor], described: Tensor | None = None) -> Tensor:
        """The seat's own earlier answers, oldest first."""
        steps = self._history_steps(tensor, described)
        # The batch is given packed, every row at the length the batch is
        # padded to: the same steps of the same rows.  On a card cuDNN then
        # works them out its standard way.  For a padded batch of an LSTM of
        # at most 192 hidden units PyTorch has it use a kernel that takes ten
        # times as long at the batches of an update (docs/commands.md, "The
        # LSTM is given a packed batch").  A row's history has a step at
        # least, an empty one where it has no earlier answer.
        whole = torch.full((steps.shape[0],), steps.shape[1], dtype=torch.int64)
        packed, _ = self.history(pack_padded_sequence(steps, whole, batch_first=True))
        output, _ = pad_packed_sequence(packed, batch_first=True)
        return self._history_read(output, tensor["history_lengths"])

    def _history_steps(self, tensor: dict[str, Tensor], described: Tensor | None = None) -> Tensor:
        """What the history's LSTM reads at each of a row's steps."""
        looked = [
            (self.location_embedding, tensor["history_location"]),
            (self.action_kind_embedding, tensor["history_kind"]),
        ]
        if self.effect_index == "kinds":
            effect = self.effect_kinds(tensor["history_scalars"][..., HISTORY_EFFECT])
            looked.append((self.effect_embedding, effect))
        return torch.cat(
            (
                self._identity(tensor["history_card"], described),
                *self._rows(looked),
                tensor["history_scalars"],
            ),
            dim=-1,
        )

    @staticmethod
    def _history_read(output: Tensor, lengths: Tensor) -> Tensor:
        """Each row's history: the LSTM's output at its last step, none
        where it has no step."""
        batch = torch.arange(output.shape[0], device=output.device)
        return output[batch, lengths.clamp_min(1) - 1] * (lengths > 0).unsqueeze(-1)

    def encode_state(
        self,
        tensor: dict[str, Tensor],
        described: Tensor | None = None,
        cards: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The state, the token of each of its cards, and which are on the
        field: ``cards`` a decision's own where they are encoded already
        (`_told_cards`)."""
        return self._encoded(tensor, described, cards)[:3]

    def _state(
        self,
        tensor: dict[str, Tensor],
        described: Tensor | None,
        board: Tensor,
        context: Tensor,
        notes: Callable[[], Tensor],
    ) -> Tensor:
        """The state, from what was read of its board, of the cards the question names and,
        by a network shown all a player can tell, of the seat's ``notes``."""

        def read(part: str, width: int, reading: Callable[[], Tensor]) -> Tensor:
            if part in self.leave_out:
                return board.new_zeros(board.shape[0], width)
            return reading()

        return self.state(
            torch.cat(
                (
                    board,
                    self.phase_embedding(tensor["phase"]),
                    self.decision_kind_embedding(tensor["decision_kind"]),
                    self.hint_embedding(tensor["decision_hint"]),
                    tensor["scalars"],
                    context.flatten(1),
                    read("history", self.hidden_dim, lambda: self._history(tensor, described)),
                    *((notes(), tensor["told_scalars"]) if self.reads_told else ()),
                ),
                dim=-1,
            )
        )

    def _encoded(
        self,
        tensor: dict[str, Tensor],
        described: Tensor | None = None,
        cards: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """What `encode_state` gives, and the cards as answers that read
        them do (`ReadingAnswers`): their tokens, or with ``attended-mean``
        each once it has read the others."""
        if described is None:
            described = self._descriptions()
        if self.reads_told and cards is None:
            cards = self._told_cards(tensor, described)
        board_tokens = (
            self._placed_cards(tensor, "state_", described) if cards is None else cards[0]
        )
        present = self._present(tensor["state_lengths"], board_tokens.shape[1])
        about = self._named_cards(tensor, "context", described, cards)
        if self.reads_told:
            effect = self.told_effect_embedding(tensor["context_effect"])
            about = torch.cat((about, effect), dim=-1)
        context = self.context_encoder(about)
        context = context * tensor["context_mask"].unsqueeze(-1)

        read_cards = board_tokens
        if self.board_representation == "attended-mean":
            read_cards = self.attended_cards.each(board_tokens, present)
        board = self._masked_mean(read_cards, present)
        if self.layer_norm:
            board = self.board_norm(board)
        state = self._state(
            tensor, described, board, context, lambda: self._notes(tensor, described)
        )
        location = tensor["state_location"]
        on_field = present & ((location == MONSTER_ZONE) | (location == SPELL_TRAP_ZONE))
        return state, board_tokens, on_field, read_cards

    def _attend_board(self, action: Tensor, board_tokens: Tensor, board_mask: Tensor) -> Tensor:
        query = self.board_query(action)
        keys = self.board_key(board_tokens)
        values = self.board_value(board_tokens)
        scores = torch.einsum("bah,bch->bac", query, keys) / query.shape[-1] ** 0.5
        weights = torch.softmax(scores.masked_fill(~board_mask.unsqueeze(1), -1e9), dim=-1)
        weights = weights * board_mask.unsqueeze(1)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        context = torch.einsum("bac,bch->bah", weights, values)
        return action + self.board_fusion(context)

    def forward(
        self, tensor: dict[str, Tensor], *, detach_value: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Logits over the answers, masked where there is none, and the state's value.

        With ``detach_value`` the value head reads the state and no gradient
        of its own reaches it.  The lead of each answer is not worked out:
        nothing that plays or trains reads it (`evaluate` gives it).

        A batch given with where what it holds lies (`there.Batch`) is worked out
        from that alone, none of the places it is padded with: the same numbers
        but for their last digits."""
        found = getattr(tensor, "there", None)
        if found is not None:
            return self._of_rows(tensor, found, detach_value=detach_value)
        logits, value, _, _, _, _ = self._evaluated(tensor, detach_value=detach_value)
        return logits, value

    def places(self, arrays: Mapping[str, np.ndarray]) -> there.Places | None:
        """Where what a batch holds lies, as `forward` is given it beside the
        batch; none for a network that has to be given every place."""
        if self.board_representation != "mean-pool":
            return None
        return there.places(
            arrays, told=self.reads_told, reading=READING_ANSWERS if self.answer_layers else 0
        )

    def _of_rows(
        self, tensor: dict[str, Tensor], at: there.Places, *, detach_value: bool = False
    ) -> tuple[Tensor, Tensor]:
        """`forward` of what a batch holds, each card, answer, member and note a row."""
        described = self._descriptions()
        decisions, places = tensor["state_card"].shape
        cards = self._cards_of_rows(tensor, at, described)
        state_cards = cards[1 : 1 + at.state_cards]
        # Every card the question, the answers and their members name, looked up at once.
        named = (at["context_at"], at["answer_at"], at["member_at"])
        about, own, member = nn.functional.embedding(torch.cat(named), cards).split(
            [len(rows) for rows in named]
        )
        if self.reads_told:
            effect = there.held(tensor["context_effect"], at["context"], 2)
            about = torch.cat((about, self.told_effect_embedding(effect)), dim=-1)
        context = there.laid(
            self.context_encoder(about), at["context"], at["context_back"], decisions, CONTEXT_COUNT
        )
        board = there.laid(state_cards, at["state"], at["state_back"], decisions, places).sum(1)
        board = board / tensor["state_lengths"].unsqueeze(-1).clamp_min(1)
        if self.layer_norm:
            board = self.board_norm(board)
        state = self._state(
            tensor, described, board, context, lambda: self._notes_of_rows(tensor, at, described)
        )

        offered = at["answer"]
        scalars = there.held(tensor["action_scalars"], offered, 2)
        low, high = self._member_values(
            there.held(tensor["action_member_value"], at["member"], 3), state.dtype
        )
        order = there.held(tensor["action_member_order"], at["member"], 3)
        members = self.action_member_encoder(
            torch.cat((member, torch.stack((low, high, order), dim=-1)), dim=-1)
        )
        count = at["member_count"].unsqueeze(-1)
        members = there.laid(
            members, at["member_index"], at["member_back"], len(offered), at.members
        ).sum(1) / count.clamp_min(1)
        effect = (
            [self.effect_embedding(self.effect_kinds(scalars[..., ACTION_EFFECT]))]
            if self.effect_index == "kinds"
            else []
        )
        option = (
            [self.option_embedding(there.held(tensor["action_option"], offered, 2))]
            if self.reads_told
            else []
        )
        action = self.action(
            torch.cat(
                (
                    own * scalars[..., :1],
                    self.action_kind_embedding(there.held(tensor["action_kind"], offered, 2)),
                    *effect,
                    scalars,
                    members,
                    count.to(state.dtype) / 64.0,
                    *option,
                ),
                dim=-1,
            )
        )
        mine = there.given(state, at["answer_decision"], at["answer_back"])
        state_action = torch.cat((mine, action), dim=-1)
        if self.answer_layers:
            action = action + self.reading_answers.rows(state_action, state_cards, at)
            state_action = torch.cat((mine, action), dim=-1)
        mask = tensor["action_mask"]
        logits = there.laid(self.score(state_action), offered, at["answer_back"], *mask.shape)
        logits = logits.squeeze(-1).masked_fill(~mask, float("-inf"))
        value = self.value(state.detach() if detach_value else state).squeeze(-1)
        return logits, value

    def _cards_of_rows(
        self, tensor: dict[str, Tensor], at: there.Places, described: Tensor | None
    ) -> Tensor:
        """Every card a batch holds, each encoded once, behind a row of nothing: the state's;
        then, of a network shown all a player can tell, those its decisions name besides, or
        those of the question, of the answers and of their members, which have their own."""
        parts = [("state", at["state"], 2)]
        if self.reads_told:
            parts.append(("named", at["named"], 2))
        else:
            parts += [
                ("context", at["context"], 2),
                ("action", at["named"], 2),
                ("action_member", at["member"], 3),
            ]
        whole = {
            f"placed_{name}": torch.cat(
                [there.held(tensor[f"{part}_{name}"], rows, of) for part, rows, of in parts]
            )
            for name in CARD_ARRAYS
        }
        if not self.reads_told:
            cards = self._placed_cards(whole, "placed_", described)
            return nn.functional.pad(cards, (0, 0, 1, 0))
        facts = nn.functional.pad(
            there.held(tensor["state_fact"], at["state"], 2), (0, 0, 0, len(at["named"]))
        )
        cards = self._placed_cards(whole, "placed_", described, facts)
        cards = nn.functional.pad(cards, (0, 0, 1, 0))
        holding, hosts = at["hold_card"], at["hold_host"]
        if not len(holding):
            return cards
        host, held = nn.functional.embedding(torch.cat((hosts, holding)), cards).chunk(2)
        read = torch.cat((self.holder(host), self.held(held)))
        cards = cards + there.added(read, torch.cat((holding, hosts)), len(cards))
        # What was read for none is no card's.
        return nn.functional.pad(cards[1:], (0, 0, 1, 0))

    def _notes_of_rows(
        self, tensor: dict[str, Tensor], at: there.Places, described: Tensor | None
    ) -> Tensor:
        """`_notes` of the notes there are."""
        notes = {
            name: there.held(value, at["note"], 2)
            for name, value in tensor.items()
            if name.startswith("note_") and name != "note_lengths"
        }
        return (
            there.laid(
                self._each_note(notes, described),
                at["note"],
                at["note_back"],
                *tensor["note_card"].shape,
            ).sum(1)
            / NOTES_OVER
        )

    def evaluate(
        self,
        tensor: dict[str, Tensor],
        *,
        detach_lead: bool = False,
        detach_value: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """What `forward` gives, and the lead predicted for every answer.

        An answer's lead is how much more often it wins than the pilot's
        answer to the same decision, in units of win rate, as a search
        measures it over worlds both are played out in.  0 where there is no
        answer.  With ``detach_lead`` the head reads the policy's view of an
        answer and no gradient of its own reaches that view; with
        ``detach_value`` the value head reads the state the same way.
        """
        logits, value, leads, _, _, _ = self._evaluated(
            tensor, leads=True, detach_lead=detach_lead, detach_value=detach_value
        )
        assert leads is not None
        return logits, value, leads

    def parts(self, tensor: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """What `forward` gives, worked out the same way, and what it is
        worked out from: the state, the token of each of its cards, and each
        answer.  A head beside the network reads them
        (`ygo_training/card_head.py`)."""
        logits, value, _, state, board_tokens, action = self._evaluated(tensor)
        return logits, value, state, board_tokens, action

    def _evaluated(
        self,
        tensor: dict[str, Tensor],
        *,
        leads: bool = False,
        detach_lead: bool = False,
        detach_value: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor, Tensor, Tensor]:
        described = self._descriptions()
        cards = self._told_cards(tensor, described) if self.reads_told else None
        state, board_tokens, board_mask, read_cards = self._encoded(tensor, described, cards)
        scalars = tensor["action_scalars"]
        low, high = self._member_values(tensor["action_member_value"], state.dtype)
        members = self.action_member_encoder(
            torch.cat(
                (
                    self._named_cards(tensor, "action_member", described, cards),
                    low.unsqueeze(-1),
                    high.unsqueeze(-1),
                    tensor["action_member_order"].unsqueeze(-1),
                ),
                dim=-1,
            )
        )
        member_mask = tensor["action_member_mask"]
        effect = (
            [self.effect_embedding(self.effect_kinds(scalars[..., ACTION_EFFECT]))]
            if self.effect_index == "kinds"
            else []
        )
        option = [self.option_embedding(tensor["action_option"])] if self.reads_told else []
        action = self.action(
            torch.cat(
                (
                    # An answer without a card has none to encode.
                    self._named_cards(tensor, "action", described, cards) * scalars[..., :1],
                    self.action_kind_embedding(tensor["action_kind"]),
                    *effect,
                    scalars,
                    self._masked_mean(members, member_mask),
                    member_mask.sum(-1, keepdim=True).to(state.dtype) / 64.0,
                    *option,
                ),
                dim=-1,
            )
        )
        if self.board_representation == "individual-tokens":
            action = self._attend_board(action, board_tokens, board_mask)
        many = state.unsqueeze(1).expand(-1, action.shape[1], -1)
        state_action = torch.cat((many, action), dim=-1)
        if self.answer_layers:
            present = self._present(tensor["state_lengths"], board_tokens.shape[1])
            action = action + self.reading_answers(
                state_action, tensor["action_mask"], read_cards, present
            )
            state_action = torch.cat((many, action), dim=-1)
        logits = (
            self.score(state_action).squeeze(-1).masked_fill(~tensor["action_mask"], float("-inf"))
        )
        # The lead of each answer, where it is asked for. Worked out at every
        # call it was some 4% of a 16m or 37m student's training step and
        # more of a call with no gradient (docs/commands.md, its section on
        # the lead head).
        lead = None
        if leads:
            read = state_action.detach() if detach_lead else state_action
            lead = self.lead(read).squeeze(-1).masked_fill(~tensor["action_mask"], 0.0)
        value = self.value(state.detach() if detach_value else state).squeeze(-1)
        return logits, value, lead, state, board_tokens, action

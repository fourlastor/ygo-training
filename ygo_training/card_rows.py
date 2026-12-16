"""The rows of a network's card identity tables that duels read.

A card's identity is a row of each of two tables of 65,536 rows, found by the
low and the high halves of its code (`model.CardIdentityEmbedding`): any code
has its rows, and no list of cards was needed when the tables were made
(format 8, 2026-07-30). A duel shows no code but a card's of the databases the
engine reads, or 0 for a card that is hidden. On 2026-12-07 the policies'
14,759 cards had 13,206 low halves and 1,526 high, a ninth of the rows, and
the pool's 4,066 cards fewer still. The other rows are never read nor learnt,
yet they lay in the card's memory, and a network that learns worked out
their gradient, its optimizer's moments of them and their share of the
gradient's norm at every step.

A network kept to the rows of those codes (`CardIdentityEmbedding.keep`)
answers every duel as the whole tables do, the same numbers to the bit, and
learns as they do: the rows it reads learn the same, and the others never
move, as an optimizer's moments stay 0 for a row no gradient reaches. The
gradient's norm, by which a step is clipped, is summed as the whole tables
lay it out (`clip_grad_norm_`): a sum's rounding follows where its numbers
lie. A network that does not learn (a teacher, a checkpoint held for the
other seat) is kept to them as it is loaded, once its fingerprint is taken,
and never writes its tables again.
One that learns keeps its whole tables beside, in the machine's memory, and
writes them whole, as its optimizer writes its moments (`whole_optimizer`):
no checkpoint changes.

Measured on the development machine's card on 2026-12-07: a 7M teacher took
27.6 MiB of it, 24.0 of them the two tables, and 512 teachers 13.8 GiB, more
than the card has; kept to the databases' rows, 6.3 MiB a teacher and 3.2
GiB for the 512. A training
step of a 16m and of a 37m student, on the same minibatches, spent 2.6 and
11.1 ms on the tables, a tenth and a seventh of the step; a 7M champion's,
0.5 ms.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .environment import card_databases
from .schema import CARD_COMPONENT_VOCAB

# The two tables of an identity, by the names of its modules.
HALVES = ("low", "high")


@dataclass(frozen=True, eq=False)
class CardRows:
    """The rows kept of each table, in order, each once: those of the low
    halves of the codes kept, and of their high halves, row 0 the first of
    both. Nothing of it changes, and every network kept to it shares it."""

    low: Tensor
    high: Tensor
    # Where each row of a table lies among those kept, on each device it is
    # asked on: one past them, at the row of zeros, where it is not kept.
    _places: dict[torch.device, tuple[Tensor, Tensor]] = field(
        default_factory=dict, init=False, repr=False
    )
    # The rows kept of each table, on each device other than the processor
    # they are read on.
    _rows_on: dict[tuple[str, torch.device], Tensor] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        for kept in (self.low, self.high):
            if kept.dtype != torch.int64 or kept.ndim != 1 or kept.device.type != "cpu":
                raise ValueError("A table's rows kept are a row of 64-bit integers")
            if not len(kept) or int(kept[0]) != 0 or int(kept[-1]) >= CARD_COMPONENT_VOCAB:
                raise ValueError("A table's rows kept are among its rows, row 0 the first")
            if len(kept) > 1 and not bool((kept[1:] > kept[:-1]).all()):
                raise ValueError("A table's rows kept are in order, each once")

    @classmethod
    def of_codes(cls, codes: Iterable[int]) -> CardRows:
        """The rows of ``codes`` and of 0, a card that is hidden."""
        kept = {0, *(int(code) for code in codes)}
        if min(kept) < 0 or max(kept) >= 1 << 32:
            raise ValueError("A card's code is a 32-bit number")
        return cls(
            torch.tensor(sorted({code & 0xFFFF for code in kept}), dtype=torch.int64),
            torch.tensor(sorted({code >> 16 for code in kept}), dtype=torch.int64),
        )

    def of(self, half: str) -> Tensor:
        """The rows kept of the table ``half`` (`HALVES`)."""
        return {"low": self.low, "high": self.high}[half]

    def on(self, half: str, device: torch.device | str) -> Tensor:
        """The rows kept of the table ``half`` on ``device``, copied there once:
        a copy from the processor at each step that reads them waits for the
        card to finish what it was given before."""
        device = torch.device(device)
        if device.type == "cpu":
            return self.of(half)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        found = self._rows_on.get((half, device))
        if found is None:
            found = self.of(half).to(device)
            self._rows_on[(half, device)] = found
        return found

    def places(self, device: torch.device | str) -> tuple[Tensor, Tensor]:
        """For each table, where each of its rows lies among those kept, on
        ``device``: made there once, before a CUDA graph of the calls that
        read them is captured."""
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        found = self._places.get(device)
        if found is None:
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "The rows kept are placed on the card before a graph of their calls is captured"
                )
            low, high = (_places(kept).to(device) for kept in (self.low, self.high))
            found = (low, high)
            self._places[device] = found
        return found

    def __deepcopy__(self, memo: dict[int, Any]) -> CardRows:
        # A network copied shares its rows, as nothing of them changes.
        return self


def _places(kept: Tensor) -> Tensor:
    place = torch.full((CARD_COMPONENT_VOCAB,), len(kept), dtype=torch.int64)
    place[kept] = torch.arange(len(kept), dtype=torch.int64)
    return place


def database_rows(root: Path) -> CardRows:
    """The rows of every card of the databases the engine reads at ``root``
    (`environment.card_databases`, which `EXTRA_CARDS` adds to), and of 0."""
    return _database_rows(_databases(root))


def database_codes(root: Path) -> Tensor:
    """Every card of the databases the engine reads at ``root``, and 0, in
    order: the cards a network of a row each is made with
    (`model.CardRowEmbedding`)."""
    return torch.tensor(_database_codes(_databases(root)), dtype=torch.int64)


def _databases(root: Path) -> tuple[Path, ...]:
    return tuple(path.resolve() for path in card_databases(Path(root).resolve()))


@cache
def _database_codes(paths: tuple[Path, ...]) -> tuple[int, ...]:
    codes: set[int] = {0}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path}: no card database there")
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as database:
            codes.update(code for (code,) in database.execute("SELECT id FROM datas"))
    return tuple(sorted(codes))


@cache
def _database_rows(paths: tuple[Path, ...]) -> CardRows:
    return CardRows.of_codes(_database_codes(paths))


def kept_table(weight: Tensor, rows: Tensor, *, learns: bool) -> nn.Embedding:
    """A table of the rows ``rows`` of ``weight`` and a last row of zeros,
    which a half not kept reads and which never learns."""
    with torch.no_grad():
        table = torch.cat((weight[rows.to(weight.device)], weight.new_zeros(1, weight.shape[1])))
    return nn.Embedding.from_pretrained(table, freeze=not learns, padding_idx=len(rows))


def whole_tables(module: nn.Module, state: dict[str, Any], prefix: str, _metadata: Any) -> None:
    """The tables of ``module``, an identity kept to rows, written whole into
    its ``state``: the whole tables it keeps beside, with the rows kept as
    they now are. One that does not learn keeps none."""
    whole = module._whole
    if whole is None:
        raise RuntimeError(
            "A network kept to the rows of its card identity that does not learn has no whole "
            "tables to write: its state is taken before it is kept"
        )
    for half in HALVES:
        kept = getattr(module, half).weight.detach()
        written = whole[half].to(kept.device, copy=True)
        written[module.rows.of(half).to(kept.device)] = kept[:-1]
        state[f"{prefix}{half}.weight"] = written


def kept_of_whole(module: nn.Module, state: dict[str, Any], prefix: str) -> None:
    """Whole tables in ``state`` for ``module``, an identity kept to rows,
    kept beside it and given to its tables as their rows kept."""
    for half in HALVES:
        key = f"{prefix}{half}.weight"
        whole = state.get(key)
        if whole is None or whole.ndim != 2 or whole.shape[0] != CARD_COMPONENT_VOCAB:
            # Left for the table's own loading to tell.
            continue
        if module._whole is None:
            raise RuntimeError(
                "A network kept to the rows of its card identity that does not learn is "
                "loaded whole, then kept"
            )
        module._whole[half] = whole.detach().to("cpu", copy=True)
        rows = module.rows.of(half).to(whole.device)
        state[key] = torch.cat((whole[rows], whole.new_zeros(1, *whole.shape[1:])))


def whole_optimizer(optimizer: torch.optim.Optimizer, network: nn.Module) -> None:
    """``optimizer``'s state written whole and read whole for the tables of
    ``network`` kept to rows while it learns: each moment of such a table is
    written with 0 at every row not kept, as an optimizer of the whole tables
    holds it there, and read back to the rows kept. Reading refuses a state
    in which a row not kept has moved: the network was trained with cards
    the run's databases do not have, which it is given (`EXTRA_CARDS`), or
    it learns with its whole tables."""
    kept = _learning(network)
    if kept:
        optimizer.register_state_dict_post_hook(partial(_written_whole, kept))
        optimizer.register_load_state_dict_pre_hook(partial(_read_whole, kept))


def clip_grad_norm_(network: nn.Module, max_norm: float) -> Tensor:
    """`torch.nn.utils.clip_grad_norm_` of ``network``'s weights, with the norm
    summed as the whole tables' would be. A sum's order follows where its
    numbers lie, and its rounding with it: the gradient of a table kept to
    rows that learns is laid out whole for the sum, 0 at each row not kept,
    so that the norm, and every gradient clipped by it, are the whole
    tables' to the bit."""
    weights = list(network.parameters())
    # Each table's rows where its gradient is: read from the processor at each
    # step, they made the step wait there for the card's gradient
    # (2026-12-07).
    kept = {
        id(weight): module.rows.on(half, weight.device)
        for module in network.modules()
        if getattr(module, "learns", False)
        for half in HALVES
        for weight in [getattr(module, half).weight]
    }
    grads = [
        _whole(weight.grad, kept[id(weight)]) if id(weight) in kept else weight.grad
        for weight in weights
        if weight.grad is not None
    ]
    total = torch.nn.utils.get_total_norm(grads, 2.0)
    # A norm of no bound clips nothing: the norm is read all the same.
    if math.isfinite(max_norm):
        torch.nn.utils.clip_grads_with_norm_(weights, max_norm, total)
    return total


def parameter_count(network: nn.Module) -> int:
    """How many weights ``network`` has as it is written: a table kept to
    rows counted whole, as its checkpoint holds it."""
    kept = {
        id(getattr(module, half).weight)
        for module in network.modules()
        if isinstance(getattr(module, "rows", None), CardRows)
        for half in HALVES
    }
    return sum(
        CARD_COMPONENT_VOCAB * weight.shape[1] if id(weight) in kept else weight.numel()
        for weight in network.parameters()
    )


def _learning(network: nn.Module) -> dict[int, tuple[Tensor, Tensor]]:
    """Each table of ``network`` kept to rows that learns, by its weight's
    id: its weight, and its rows."""
    return {
        id(weight): (weight, module.rows.of(half))
        for module in network.modules()
        if getattr(module, "learns", False)
        for half in HALVES
        for weight in [getattr(module, half).weight]
    }


def _states(
    optimizer: torch.optim.Optimizer, kept: dict[int, tuple[Tensor, Tensor]], groups: list[dict]
) -> list[tuple[Any, Tensor]]:
    """The key in a state of the optimizer's, whose groups are ``groups``, of
    each weight kept to rows, and its rows: a weight's key is at its place
    among its group's, as the optimizer reads them."""
    found = []
    for group, mine in zip(groups, optimizer.param_groups, strict=False):
        for key, weight in zip(group["params"], mine["params"], strict=False):
            if id(weight) in kept:
                found.append((key, kept[id(weight)][1]))
    return found


def _written_whole(
    kept: dict[int, tuple[Tensor, Tensor]], optimizer: torch.optim.Optimizer, state: dict
) -> dict:
    moments = dict(state["state"])
    for key, rows in _states(optimizer, kept, state["param_groups"]):
        if key in moments:
            moments[key] = {name: _whole(value, rows) for name, value in moments[key].items()}
    state["state"] = moments
    return state


def _read_whole(
    kept: dict[int, tuple[Tensor, Tensor]], optimizer: torch.optim.Optimizer, state: dict
) -> dict:
    moments = dict(state["state"])
    for key, rows in _states(optimizer, kept, state["param_groups"]):
        if key in moments:
            moments[key] = {name: _kept(value, rows) for name, value in moments[key].items()}
    state["state"] = moments
    return state


def _whole(value: Any, rows: Tensor) -> Any:
    """A moment of a table kept to ``rows`` as the whole table's: 0 at every
    row not kept. What is not a moment of its rows (a count of steps) is as
    it is."""
    if not isinstance(value, Tensor) or value.ndim == 0 or value.shape[0] != len(rows) + 1:
        return value
    whole = value.new_zeros((CARD_COMPONENT_VOCAB, *value.shape[1:]))
    whole[rows.to(value.device)] = value[:-1]
    return whole


def _kept(value: Any, rows: Tensor) -> Any:
    """A moment of a whole table at ``rows``, and a last row of zeros."""
    if not isinstance(value, Tensor) or value.ndim == 0 or value.shape[0] != CARD_COMPONENT_VOCAB:
        return value
    rows = rows.to(value.device)
    outside = torch.ones(CARD_COMPONENT_VOCAB, dtype=torch.bool, device=value.device)
    outside[rows] = False
    stray = value[outside] != 0
    moved = int(stray.reshape(stray.shape[0], -1).any(1).sum())
    if moved:
        raise ValueError(
            f"The optimizer's state has moved {moved} rows of a card identity table that no "
            "card of the run's databases reads: the network was trained with cards they lack, "
            "which the run is given (YGO_EXTRA_CARDS), or it learns with its whole tables "
            "(--whole-card-tables)"
        )
    return torch.cat((value[rows], value.new_zeros(1, *value.shape[1:])))

"""Arrays to the card, and numbers back from it, waiting for it once at most.

A copy to the card from memory that is not pinned can wait for the work already
asked of the card before it starts, as the driver stages it, and a number read
back waits for all of it. A minibatch of the pass and a call of the games, some
fifty arrays each, waited for the card at every array, and a step of the pass
read its losses back one by one: six champions at once, the games' calls stood
blocked 1.05 s an update and the pass 0.89 s (docs/commands.md, a watched
update). Here a batch goes to the card in one copy from pinned memory, each of
its arrays a view of one buffer there, beginning where a buffer of its own would
(`ALIGN`); and the numbers of a call or of an update come back after a single
wait. The bytes are the same, and so is every number worked out from them.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

# Where each array of a batch begins in the buffer sent: on a boundary of the
# card's allocator, which begins every buffer of its own on one, so that no
# kernel chosen by where its data lies is another.
ALIGN = 512


def on_card(device: Any) -> bool:
    """Whether ``device`` is a card."""
    return torch.device(device).type == "cuda"


def _dtype(array: np.ndarray) -> torch.dtype:
    return torch.from_numpy(np.empty(0, dtype=array.dtype)).dtype


def _laid_flat(array: np.ndarray) -> bool:
    """Whether ``array`` reaches the card laid out row after row, as a copy of
    its own takes it: PyTorch keeps the strides of an array that fills its
    memory in another order, a transposed one, and lays out any other anew.
    An empty one is sent as it is, which copies nothing and waits for
    nothing, with the strides PyTorch gives it."""
    if not array.size:
        return False
    if array.flags.c_contiguous:
        return True
    return torch.empty_like(torch.from_numpy(array)).is_contiguous()


def sent(arrays: dict[str, np.ndarray], device: Any) -> dict[str, torch.Tensor]:
    """A batch's arrays on ``device``: on a card in one copy from pinned
    memory, not waited for, each array a view of the buffer it went in."""
    if not on_card(device):
        return {name: torch.from_numpy(array).to(device) for name, array in arrays.items()}
    places: dict[str, int] = {}
    alone: dict[str, np.ndarray] = {}
    length = 0
    for name, array in arrays.items():
        if not _laid_flat(array):
            alone[name] = array
            continue
        start = -(-length // ALIGN) * ALIGN
        places[name] = start
        length = start + array.nbytes
    there = None
    if places:
        pinned = torch.empty(max(1, length), dtype=torch.uint8, pin_memory=True)
        host = pinned.numpy()
        for name, start in places.items():
            array = arrays[name]
            host[start : start + array.nbytes] = (
                np.ascontiguousarray(array).reshape(-1).view(np.uint8)
            )
        there = pinned.to(device, non_blocking=True)
    found: dict[str, torch.Tensor] = {}
    for name, array in arrays.items():
        if name in alone:
            found[name] = torch.from_numpy(array).to(device)
            continue
        start = places[name]
        assert there is not None
        found[name] = there[start : start + array.nbytes].view(_dtype(array)).view(array.shape)
    return found


def moved(tensor: torch.Tensor, device: Any) -> torch.Tensor:
    """A tensor on ``device``: from the processor to a card by pinned memory,
    not waited for."""
    if not on_card(device) or tensor.device.type != "cpu":
        return tensor.to(device)
    return tensor.pin_memory().to(device, non_blocking=True)


def tensor(data: Any, device: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    """``torch.tensor(data, dtype=dtype, device=device)``, its copy to a card
    not waited for."""
    return moved(torch.tensor(data, dtype=dtype), device)


def fetched(*tensors: torch.Tensor) -> list[torch.Tensor]:
    """Tensors of a card on the processor, after one wait for it."""
    if not any(value.device.type == "cuda" for value in tensors):
        return [value.cpu() for value in tensors]
    copies = [value.to("cpu", non_blocking=True) for value in tensors]
    card = next(value.device for value in tensors if value.device.type == "cuda")
    torch.cuda.current_stream(card).synchronize()
    return copies


def floats(values: list[Any]) -> list[Any]:
    """``values`` with the numbers among them that are tensors read as floats,
    those on a card after one wait for it; the rest as they are."""
    held: dict[tuple[torch.dtype, torch.device], list[int]] = defaultdict(list)
    for place, value in enumerate(values):
        if isinstance(value, torch.Tensor):
            held[(value.dtype, value.device)].append(place)
    found = list(values)
    if not held:
        return found
    read = fetched(
        *(torch.stack([values[place].reshape(()) for place in places]) for places in held.values())
    )
    for places, numbers in zip(held.values(), read, strict=True):
        for place, number in zip(places, numbers.tolist(), strict=True):
            found[place] = float(number)
    return found

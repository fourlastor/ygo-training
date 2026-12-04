"""Networks a run holds that its card does not keep, brought to the card in turns.

A distillation asks each of its teachers once an update
(`optimization.PpoOptimizer._frozen_answers`), and where the networks its
decisions are held to play its duels (`frozen_play`), at every round of them
(`pool._frozen_answers`). Past `TrainerConfig.resident_teachers` they are kept
in the machine's memory, and each is brought to the card for its answers:

- kept: a network's weights and buffers are views of one buffer of pinned
  memory (`kept_off_card`), which the card copies from by itself; memory that
  is not pinned is staged by the driver, and waited for;
- brought: its copy to the card is not waited for, and the network is given
  back by pointing its weights at that memory again. Nothing of a frozen
  network changes on the card, so nothing is copied back (`on_card`);
- in turns: the next network's copy is made while the one before answers, on
  a stream of the card's own (`in_turns`).

Until 2026-12-04 a network went to the card weight by weight from memory that
was not pinned, and came back the same way: a 7M teacher cost an update 17 ms
over its answers on the development machine's card, shared with other runs,
and costs 1.4 ms now (`tools/rotation_timing.py`; docs/commands.md, Teachers on
the card). The numbers are the same either way, and so is every answer.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

from .copies import ALIGN

# What a network holds where it lies: each weight once with its tensor, and
# each buffer with every module that holds it.
Held = tuple[
    list[tuple[torch.nn.Parameter, torch.Tensor]], list[tuple[torch.nn.Module, str, torch.Tensor]]
]


def _held(network: torch.nn.Module) -> Held:
    weights = [(weight, weight.data) for weight in network.parameters()]
    buffers = [
        (module, name, value)
        for module in network.modules()
        for name, value in module._buffers.items()
        if value is not None
    ]
    return weights, buffers


def _given_back(held: Held) -> None:
    """Each weight and buffer pointed at what it held again, nothing copied."""
    weights, buffers = held
    for weight, value in weights:
        weight.data = value
    for module, name, value in buffers:
        module._buffers[name] = value


def _home(network: torch.nn.Module) -> torch.device | None:
    first = next(network.parameters(), None)
    return None if first is None else first.device


def _there(home: torch.device, device: Any) -> bool:
    """Whether a network whose weights lie on ``home`` is on ``device``: a
    card named without its number is the one PyTorch uses."""
    target = torch.device(device)
    return home.type == target.type and (target.index is None or home.index == target.index)


def _kept_off(network: torch.nn.Module | None, device: Any) -> bool:
    """Whether ``network`` has weights and they are not on ``device``."""
    if network is None:
        return False
    home = _home(network)
    return home is not None and not _there(home, device)


def kept_off_card(network: torch.nn.Module) -> torch.nn.Module:
    """``network``, which lies in the machine's memory, kept there for a card
    to take it in turns: each of its weights and buffers a view of one buffer
    of pinned memory, each where a buffer of its own would begin (`ALIGN`), as
    `copies.sent` lays out a batch. Its numbers are the same. Where PyTorch has
    no card, it is left as it is."""
    if not torch.cuda.is_available():
        return network
    weights, buffers = _held(network)
    tensors = [value for _, value in weights]
    seen = set()
    for _, _, value in buffers:
        if id(value) not in seen:
            seen.add(id(value))
            tensors.append(value)
    if any(value.device.type != "cpu" for value in tensors):
        raise ValueError("a network is kept off the card from the machine's memory")
    places = []
    length = 0
    for value in tensors:
        start = -(-length // ALIGN) * ALIGN
        places.append(start)
        length = start + value.numel() * value.element_size()
    pinned = torch.empty(max(1, length), dtype=torch.uint8, pin_memory=True)
    views: dict[int, torch.Tensor] = {}
    for value, start in zip(tensors, places, strict=True):
        size = value.numel() * value.element_size()
        view = pinned[start : start + size].view(value.dtype).view(value.shape)
        view.copy_(value)
        views[id(value)] = view
    for weight, value in weights:
        weight.data = views[id(value)]
    for module, name, value in buffers:
        module._buffers[name] = views[id(value)]
    return network


@contextmanager
def on_card(network: torch.nn.Module, device: Any) -> Iterator[None]:
    """``network`` on ``device`` while it answers, where it is kept off it (a
    run's teachers past `TrainerConfig.resident_teachers`): its copy there not
    waited for, the card's work after it in line; and after, its weights and
    buffers pointed at what they held again, nothing copied back. A module's
    move changes its weights in place, so what they held is read before it
    moves."""
    if not _kept_off(network, device):
        yield
        return
    held = _held(network)
    network.to(device, non_blocking=True)
    try:
        yield
    finally:
        _given_back(held)


_SIDES: dict[torch.device, torch.cuda.Stream] = {}


def _side(device: torch.device) -> torch.cuda.Stream:
    """The stream a card's networks are copied to it on, beside its work."""
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device not in _SIDES:
        _SIDES[device] = torch.cuda.Stream(device)
    return _SIDES[device]


def _released(network: torch.nn.Module, stream: torch.cuda.Stream) -> None:
    """The card's memory of ``network``, copied on the side stream, kept from
    that stream's next copies until the work ``stream`` was asked of it is
    done."""
    weights, buffers = _held(network)
    for _, value in weights:
        value.record_stream(stream)
    for _, _, value in buffers:
        value.record_stream(stream)


def in_turns(
    networks: Iterable[torch.nn.Module | None], device: Any
) -> Iterator[torch.nn.Module | None]:
    """Each of ``networks`` on ``device`` in its turn, as `on_card` brings it;
    one already there, or none, as it is. On a card the copy of the next one
    kept off it is made on a stream of its own while this one answers, and the
    card's work waits for a copy only where it uses it: two of them at most are
    on the card at once, beside those it keeps. A network is given back when
    its turn ends. Taken to its end, every one is given back; a turn not taken
    leaves the next network's copy on the card until the iterator is closed,
    which ends it."""
    listed = list(networks)
    target = torch.device(device)
    if target.type != "cuda":
        for network in listed:
            if network is None:
                yield None
                continue
            with on_card(network, target):
                yield network
        return
    order = [place for place, network in enumerate(listed) if _kept_off(network, target)]
    if len({id(listed[place]) for place in order}) != len(order):
        raise ValueError("a network kept off the card takes one turn")
    current = torch.cuda.current_stream(target)
    side = _side(target)
    upcoming = iter(order)
    # The copy begun for a turn to come: its place, what its network held,
    # and the event that ends it.
    ahead: tuple[int, Held, torch.cuda.Event] | None = None

    def begun() -> None:
        nonlocal ahead
        place = next(upcoming, None)
        if place is None:
            ahead = None
            return
        network = listed[place]
        assert network is not None
        held = _held(network)
        with torch.cuda.stream(side):
            network.to(target, non_blocking=True)
            done = torch.cuda.Event()
            done.record(side)
        ahead = (place, held, done)

    begun()
    try:
        for place, network in enumerate(listed):
            this = None
            if ahead is not None and ahead[0] == place:
                this = ahead
                current.wait_event(this[2])
                begun()
            try:
                yield network
            finally:
                if this is not None:
                    assert network is not None
                    _released(network, current)
                    _given_back(this[1])
    finally:
        # A copy begun for a turn not taken: only its own stream used it.
        if ahead is not None:
            _given_back(ahead[1])

"""The card's tensors in CUDA's managed memory (`train --managed-memory`).

PyTorch takes every tensor on the card from its own cache of the card's memory,
and a run that asks for more than the card has left stops. In managed memory
the driver pages what does not fit out to the machine's RAM and back as the
card touches it: slower where it does, over PCIe, but not out of memory while
the RAM lasts, so that more runs could share the card than its memory holds.
PyTorch has no setting for it: RMM's pool over managed memory takes the place
of its allocator for the whole process, every thread's tensors in it, as
PyTorch allows only before anything has asked the card for memory.

PyTorch then counts none of the card's memory itself: the trainer tells RMM's
count instead (`held`), and gives back nothing between its games and its pass,
the pool keeping what it took and the driver paging what is idle. Calls from
CUDA graphs need PyTorch's own allocator and are not made with it.

RMM is installed for the runs that ask for it: `uv run --group managed`.
"""

from __future__ import annotations

from typing import Any

# RMM's count of what the run's tensors hold, where managed memory is in use.
_counted: Any = None


def install() -> None:
    """RMM's pool over managed memory as PyTorch's allocator, from now on."""
    global _counted
    if _counted is not None:
        return
    import rmm
    import torch
    from rmm.allocators.torch import rmm_torch_allocator

    pool = rmm.mr.PoolMemoryResource(rmm.mr.ManagedMemoryResource())
    counted = rmm.mr.StatisticsResourceAdaptor(pool)
    rmm.mr.set_current_device_resource(counted)
    torch.cuda.memory.change_current_allocator(rmm_torch_allocator)
    _counted = counted


def installed() -> bool:
    """Whether the run's tensors are in managed memory."""
    return _counted is not None


def held() -> dict[str, float]:
    """The bytes of managed memory the run's tensors hold now and have held at
    most since it began."""
    counts = _counted.allocation_counts

    def count(name: str) -> float:
        return float(counts[name] if isinstance(counts, dict) else getattr(counts, name))

    return {"now": count("current_bytes"), "most": count("peak_bytes")}

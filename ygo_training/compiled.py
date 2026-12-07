"""The learner's training pass compiled by `torch.compile` (`train --compile`).

The call of the network that a step's gradient is worked out from is compiled,
and nothing else: the games, the teachers, the passes without a gradient and
the head that learns how cards work (`parts`) call the plain network. The
compiled call holds the plain network's weights, which the optimizer steps,
the gradient is clipped on and checkpoints keep.

How it is compiled was measured on 2026-12-07 (docs/commands.md, "The
training step compiled again"):

- The cards' tables keep their gradient's own kernel. The compiler rewrites
  `embedding_dense_backward` as an index_put into zeros; under deterministic
  algorithms, which training runs with (`configure_reproducible_torch`), that
  index_put is ATen's deterministic one, 140 to 155 ms of the card's work a
  step, where the kernel takes about 1 ms. It is left out of the compiler's
  decompositions and lowered to that kernel, as the compiler does on XPU.
- Every size is left free: a minibatch's sizes are its decisions', and
  filling them out to fixed sizes costs more than compiling gains.
- The compiler's deterministic mode (`torch._inductor.config.deterministic`):
  it times no kernel on the card to choose one, so two processes compile the
  same kernels and give the same answers and gradients to the bit.
- The LSTM is left to cuDNN: the graph breaks there.

The compiler builds kernels with a C compiler and Python's own headers
(`Python.h`). A Python without them borrows a Python of uv's of the same
version (`python_headers`); with none, the run stops before its first game.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from pathlib import Path
from typing import Any

import torch

# Whether the tables' gradient is lowered to its kernel in this process: a
# lowering of the compiler's, made once (`kept_backend`).
_KERNEL_KEPT = False


def python_headers() -> Path:
    """Where a C compiler finds Python's own headers: this Python's, a folder
    of `CPATH`, or those of a Python of uv's of the same version, which is
    then added to `CPATH`."""
    folders = [sysconfig.get_paths()["include"], *os.environ.get("CPATH", "").split(os.pathsep)]
    for folder in folders:
        if folder and (Path(folder) / "Python.h").exists():
            return Path(folder)
    major, minor, micro = sys.version_info[:3]
    home = os.environ.get("UV_PYTHON_INSTALL_DIR") or str(
        Path.home() / ".local" / "share" / "uv" / "python"
    )

    def release(header: Path) -> tuple[bool, int]:
        # This version's own first, then the latest of its minor's.
        named = header.parents[2].name.split("-")[1].split(".")
        own = int(named[2]) if len(named) > 2 and named[2].isdigit() else -1
        return own == micro, own

    found = sorted(
        Path(home).glob(f"cpython-{major}.{minor}.*/include/python{major}.{minor}/Python.h"),
        key=release,
        reverse=True,
    )
    if not found:
        raise RuntimeError(
            "--compile builds kernels with Python's own headers (Python.h), which this Python "
            f"has not, nor CPATH, nor a Python of uv's {major}.{minor} under {home}: "
            f"uv python install {major}.{minor}.{micro}"
        )
    folder = found[0].parent
    os.environ["CPATH"] = os.pathsep.join(
        part for part in (os.environ.get("CPATH", ""), str(folder)) if part
    )
    return folder


def kept_decompositions() -> dict[Any, Any]:
    """The compiler's decompositions without the cards' tables' gradient."""
    from torch._inductor.decomposition import select_decomp_table

    table = dict(select_decomp_table())
    gradient = torch.ops.aten.embedding_dense_backward
    table.pop(gradient.default, None)
    table.pop(gradient.out, None)
    return table


def kept_backend() -> Any:
    """The compiler, inductor, with the tables' gradient lowered to its own
    kernel (`kept_decompositions`)."""
    from torch._inductor.compile_fx import compile_fx
    from torch._inductor.lowering import make_fallback

    global _KERNEL_KEPT
    if not _KERNEL_KEPT:
        make_fallback(torch.ops.aten.embedding_dense_backward, warn=False, override_decomp=True)
        _KERNEL_KEPT = True
    table = kept_decompositions()

    def backend(graph: torch.fx.GraphModule, inputs: list[Any]) -> Any:
        return compile_fx(graph, inputs, decompositions=table)

    return backend


def training_call(model: torch.nn.Module) -> torch.nn.Module:
    """``model``'s call as a training pass makes it, compiled: on its first
    call and again for what its guards tell apart (the model's mode, whether a
    gradient is taken, a minibatch of a kind not met)."""
    import torch._dynamo
    import torch._inductor.config

    python_headers()
    torch._inductor.config.deterministic = True
    # PyTorch stops compiling after eight versions of a call and from then on
    # runs the plain model without a word; a pass met two.
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    torch._dynamo.config.accumulated_recompile_limit = max(
        torch._dynamo.config.accumulated_recompile_limit, 4096
    )
    return torch.compile(model, dynamic=True, backend=kept_backend())

"""Muon for the matrices of a network's layers, Adam for the rest of it.

Adam sizes every weight's step by itself, and the step it so gives a matrix lies along few of its
directions: in a champion of gen 3 the ten largest of a layer's 192 hold half to three quarters
of a step's squares (2026-12-26), what most decisions ask for. Muon
(https://kellerjordan.github.io/posts/muon/) takes the momentum of a matrix's gradients and steps
as far along each direction it has, so that what few decisions ask for moves the weights too: it
learns a heavy tail's rare classes where Adam learns the common ones
(https://arxiv.org/abs/2509.26030).

A matrix's step is as large as Adam's, number by number: `SIZE` of the rate, as in
https://arxiv.org/abs/2502.16982, and as Adam's own steps in that champion (0.18 to 0.23 of it).
So a run's rate reads as it did. Or it is as large as it is told to be: along the few directions
Adam's step lies in, one of its size moves the weights some seven times less.

The tables, the biases and the layers that give one number stay Adam's, to the bit. A matrix's
state is Adam's as well: the momentum of its gradients, which Muon turns, and that of their
squares, which it keeps and does not read. So a run of Adam goes on with Muon and one of Muon
with Adam, and a ring hands both on and a checkpoint keeps them alike.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import torch

MOMENTUM = 0.95
# The root mean square of a matrix's step, in the rate.
SIZE = 0.2
# Newton-Schulz's iteration toward the matrix whose singular values are all 1: its coefficients
# and how many times it is made, as Muon's author gives them.
COEFFICIENTS = (3.4445, -4.7750, 2.0315)
ITERATIONS = 5
# The matrices that lie one below the other in a weight of an LSTM, one for each of its gates.
GATES = 4


# The sizes matrices are filled out to so that few stacks hold them all (`Muon._move`): a
# network of gen 3 has 47 matrices of 17 sizes.
SIZES = ((16, 64), (48, 128), (100, 200), (200, 256), (200, 400), (400, 1200))


def _size(short: int, long: int) -> tuple[int, int]:
    """The smallest of `SIZES` a matrix fits in, or its own."""
    fits = [size for size in SIZES if short <= size[0] and long <= size[1]]
    return min(fits, key=lambda size: size[0] * size[1], default=(short, long))


def matrices(model: torch.nn.Module) -> dict[torch.nn.Parameter, int]:
    """The weights of ``model`` that Muon steps, each with how many matrices it is: those of its
    linear layers that give more than one number, one each, and its LSTMs', one for each gate."""
    found: dict[torch.nn.Parameter, int] = {}
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and min(module.weight.shape) > 1:
            found[module.weight] = 1
        elif isinstance(module, torch.nn.LSTM):
            for name, weight in module.named_parameters():
                if name.startswith("weight_"):
                    found[weight] = GATES
    return found


def turned(stack: torch.Tensor) -> torch.Tensor:
    """Each matrix of a stack with its directions kept and its singular values brought near 1:
    between some 0.7 and 1.2, but for those too small to come so far, which stay under."""
    a, b, c = COEFFICIENTS
    wide = stack if stack.shape[1] <= stack.shape[2] else stack.mT
    x = wide / wide.flatten(1).norm(dim=1).clamp(min=1e-7)[:, None, None]
    for _ in range(ITERATIONS):
        gram = x @ x.mT
        x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x if wide is stack else x.mT


class Muon(torch.optim.Adam):
    """Adam of ``params``, but for ``matrices``, which Muon steps: each of those weights with how
    many matrices lie one below the other in it. Their steps are of ``size`` in the rate."""

    def __init__(
        self,
        params: Iterable[Any],
        matrices: dict[torch.nn.Parameter, int],
        size: float = SIZE,
        **settings: Any,
    ) -> None:
        super().__init__(params, **settings)
        self.matrices = matrices
        self.size = size

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        groups = self.param_groups
        self._step_matrices(groups)
        # Adam's own step, of the weights that are its own.
        self.param_groups = [
            {**group, "params": [w for w in group["params"] if w not in self.matrices]}
            for group in groups
        ]
        try:
            return super().step(closure)
        finally:
            self.param_groups = groups

    def _step_matrices(self, groups: list[dict[str, Any]]) -> None:
        # Each sum of all the weights is one call, and the matrices are turned in a few stacks:
        # tens of small sums and products a step, each started by itself, would keep a card
        # waiting.
        for group in groups:
            weights = [
                weight
                for weight in group["params"]
                if weight in self.matrices and weight.grad is not None
            ]
            if not weights:
                continue
            for weight in weights:
                state = self.state[weight]
                if not state:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(weight)
                    state["exp_avg_sq"] = torch.zeros_like(weight)
                state["step"] += 1
            grads = [weight.grad for weight in weights]
            squares = [self.state[weight]["exp_avg_sq"] for weight in weights]
            torch._foreach_mul_(squares, group["betas"][1])
            torch._foreach_addcmul_(squares, grads, grads, value=1.0 - group["betas"][1])
            momenta = [self.state[weight]["exp_avg"] for weight in weights]
            torch._foreach_lerp_(momenta, grads, 1.0 - MOMENTUM)
            # Nesterov's: the gradient at hand counted once more.
            along = torch._foreach_lerp(momenta, grads, 1.0 - MOMENTUM)
            self._move(group["lr"], weights, along)

    def _move(
        self, rate: float, weights: list[torch.Tensor], along: Iterable[torch.Tensor]
    ) -> None:
        """Each matrix of ``weights`` a step along its own directions ``along``, the matrices of
        a like size turned together: a smaller one filled out with zeros, which stay zeros in
        every product, as wide as it is long at least."""
        stacks: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
        for weight, step in zip(weights, along, strict=True):
            shape = (self.matrices[weight], -1, weight.shape[1])
            for held, its in zip(weight.data.view(shape), step.view(shape), strict=True):
                if held.shape[0] > held.shape[1]:
                    held, its = held.mT, its.mT
                stacks[_size(*held.shape)].append((held, its))
        for size, pairs in stacks.items():
            stack = pairs[0][1].new_zeros(len(pairs), *size)
            places = [
                each[: held.shape[0], : held.shape[1]]
                for each, (held, _) in zip(stack.unbind(), pairs, strict=True)
            ]
            torch._foreach_copy_(places, [its for _, its in pairs])
            steps = [
                each[: held.shape[0], : held.shape[1]]
                for each, (held, _) in zip(turned(stack).unbind(), pairs, strict=True)
            ]
            # Turned, a matrix's numbers have a root mean square of 1 over its longer side's root.
            torch._foreach_mul_(steps, [-rate * self.size * h.shape[1] ** 0.5 for h, _ in pairs])
            torch._foreach_add_([held for held, _ in pairs], steps)

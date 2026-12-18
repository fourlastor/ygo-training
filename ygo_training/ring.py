"""Several runs of one recipe as one learner, their passes made in turn.

One process plays an update's duels on a few threads and waits on the card
for each call, so a card and a processor that several runs fill hold one
run's duels several times over. Here OF runs play their duels at the same
time, each on its own threads and with its own seed, and make their passes in
turn: run I's Nth pass of a launch is the learner's pass N x OF + I, begun
from the weights, Adam's moments and its counts of steps that the pass before
it left, another run's, and handed on to the next. The learner is then one
optimizer that makes every run's steps one after another, at the recipe's
rate and minibatch, on OF times the duels an hour of one process. A run's
duels are played with the weights of its own last pass: OF - 1 passes old
when they are trained on.

Built by the fresh agent (branch fresh-agent/past-the-doubling, 2026-12-01,
kept in analysis/fresh-agent/past-the-doubling.bundle): a student of sixteen
teachers as four runs made its 512 updates in 39.5 minutes against some 84
for one run on the development card, and measured as the run alone did
(-0.03 +- 0.08 at 512). Brought to main on 2026-12-10, for gen 3's runs from
nothing (docs/gen-3-candidates.md, 10 and 27).

The runs share a folder (`train --ring-dir`; in /dev/shm it costs no disk),
a new one for each launch of them: a pass is written there as pass-N.npz,
read by the run after it and removed. The learner after a launch's last
round is the last run's checkpoint. A run of a ring that goes on
(`--continue`) goes on from the learner's last checkpoint (`--ring-learner`),
every run of it from the same, and the passes of the next launch are
numbered from 0 again in its own folder (`experiments/commands/ring.sh`).

A ring stops as one: asked to stop (`train --stop-file`), its first run
writes in the folder the round it has just made, and every run stops once
it has made that round. A run that began the next round's games stops
without making that update (`RingStopped`).

What learns beside the network with an optimizer of its own is handed on
with it where the trainer names it (`Beside`): the head that guesses the
other player's hidden cards (`ygo_training/belief_head.py`), its weights and
Adam's moments under its name in the same file.

Each update's row tells the learner's pass it was in its launch
(`ring_pass`), how long the run waited for its turn (`ring_wait_seconds`),
what taking the weights took (`ring_seconds`) and handing them on
(`ring_handed_seconds`).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

# The cards a model that hides identities was trained on (`model.trained_on`):
# the learner's are every run's.
CARDS = "card_trained"
# Where the round a ring stops after is written.
STOP = "stop"


# What learns beside the network and is handed on with it: its name, its
# weights and its optimizer.
Beside = tuple[str, torch.nn.Module, torch.optim.Optimizer]


class RingStopped(Exception):
    """The ring stopped before this run's pass: its update is not made."""


def weights(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """The weights a ring hands on: those the optimizer moves."""
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _fresh(group: dict[str, Any], parameter: torch.Tensor) -> dict[str, Any]:
    """Adam's state of a weight no step has moved yet, as `torch.optim.Adam`
    makes it at the weight's first step: a run whose own steps have not moved
    it is handed the learner's."""
    if group.get("amsgrad"):
        raise ValueError("A ring hands on Adam's two moments; amsgrad keeps a third")
    if group.get("capturable") or group.get("fused"):
        step = torch.zeros((), dtype=torch.float32, device=parameter.device)
    else:
        scalar = torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32
        step = torch.tensor(0.0, dtype=scalar, device="cpu")
    return {
        "step": step,
        "exp_avg": torch.zeros_like(parameter, memory_format=torch.preserve_format),
        "exp_avg_sq": torch.zeros_like(parameter, memory_format=torch.preserve_format),
    }


class Ring:
    """One run's place in a ring of ``count`` runs that share ``directory``."""

    def __init__(
        self,
        directory: Path,
        replica: int,
        count: int,
        *,
        wait: float = 900.0,
        ahead: bool = False,
    ):
        if count < 2:
            raise ValueError("A ring is of two runs at least")
        if not 0 <= replica < count:
            raise ValueError("A run's place in a ring is from 0 to its number of runs less 1")
        self.directory = Path(directory)
        self.replica = replica
        self.count = count
        # How long a run waits for the pass before its own, in seconds.
        self.wait = wait
        # An update's samples, and what its frozen networks answer, worked
        # out before the run's turn (`PpoOptimizer.prepare`).
        self.ahead = ahead
        # The passes this run has made in the launch.
        self.made = 0

    def _path(self, number: int) -> Path:
        return self.directory / f"pass-{number:09d}.npz"

    def number(self) -> int:
        """The learner's pass that is this run's next, in the launch."""
        return self.made * self.count + self.replica

    def before(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        beside: Sequence[Beside] = (),
    ) -> dict[str, float]:
        """Before a pass: the weights, moments and counts of steps the
        learner's pass before it left, and those of what learns ``beside``
        it. The launch's first pass begins from the run's own, which every
        run of a launch begins with."""
        number = self.number()
        told = {"ring_pass": float(number), "ring_wait_seconds": 0.0, "ring_seconds": 0.0}
        if number == 0:
            return told
        path = self._path(number - 1)
        waited = time.perf_counter()
        while not path.exists():
            stopped = self.stopped()
            if stopped is not None and self.made > stopped:
                raise RingStopped(f"The ring stopped after its round {stopped}")
            if time.perf_counter() - waited > self.wait:
                raise RuntimeError(f"The pass before this run's did not come: {path}")
            time.sleep(0.005)
        told["ring_wait_seconds"] = time.perf_counter() - waited
        started = time.perf_counter()
        with np.load(path) as loaded:
            handed = {name: loaded[name] for name in loaded.files}
        self._take(model, optimizer, handed)
        for name, module, its_optimizer in beside:
            prefix = f"{name}-"
            if f"{prefix}weights" not in handed:
                raise ValueError(f"The pass before this run's hands on no {name}")
            self._take(
                module,
                its_optimizer,
                {
                    key[len(prefix) :]: value
                    for key, value in handed.items()
                    if key.startswith(prefix)
                },
            )
        # Read by this run alone.
        path.unlink()
        told["ring_seconds"] = time.perf_counter() - started
        return told

    def _take(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        handed: dict[str, np.ndarray],
    ) -> None:
        held = weights(model)
        if handed["sizes"].tolist() != [weight.numel() for weight in held]:
            raise ValueError("The runs of a ring are not of one network")
        groups = {
            id(parameter): group
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        device = held[0].device
        # One copy to the card of each of the three, not one of each weight.
        laid = {
            name: torch.from_numpy(handed[name]).to(device)
            for name in ("weights", "first", "second")
        }
        steps = handed["steps"].tolist()
        with torch.no_grad():
            at = 0
            for weight, count in zip(held, steps, strict=True):
                span = weight.numel()
                weight.copy_(laid["weights"][at : at + span].view_as(weight))
                if count < 0:
                    # No step of the learner has moved it, nor has it moments.
                    optimizer.state.pop(weight, None)
                else:
                    state = optimizer.state[weight]
                    if not state:
                        state.update(_fresh(groups[id(weight)], weight))
                    state["exp_avg"].copy_(laid["first"][at : at + span].view_as(weight))
                    state["exp_avg_sq"].copy_(laid["second"][at : at + span].view_as(weight))
                    if torch.is_tensor(state["step"]):
                        state["step"].fill_(count)
                    else:
                        state["step"] = count
                at += span
            if "cards" in handed:
                getattr(model, CARDS).logical_or_(
                    torch.from_numpy(handed["cards"]).to(getattr(model, CARDS).device)
                )

    def after(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        beside: Sequence[Beside] = (),
    ) -> dict[str, float]:
        """After a pass: its weights, moments and counts of steps handed to
        the next run, and with them the cards the learner was trained on and
        what learns ``beside`` it."""
        started = time.perf_counter()
        arrays = self._laid(model, optimizer)
        cards = getattr(model, CARDS, None)
        if cards is not None:
            arrays["cards"] = cards.cpu().numpy()
        for name, module, its_optimizer in beside:
            arrays.update(
                {f"{name}-{key}": value for key, value in self._laid(module, its_optimizer).items()}
            )
        number = self.number()
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self.directory / f"pass-{number:09d}.part.npz"
        np.savez(partial, **arrays)
        partial.rename(self._path(number))
        self.made += 1
        return {"ring_handed_seconds": time.perf_counter() - started}

    @staticmethod
    def _laid(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, np.ndarray]:
        """The weights a ring hands on, Adam's two moments of each and its
        count of steps, as the arrays of a pass."""
        held = weights(model)
        states = [optimizer.state.get(weight) or {} for weight in held]
        with torch.no_grad():
            laid = {
                "weights": torch.cat([weight.detach().reshape(-1) for weight in held]),
                "first": torch.cat(
                    [
                        (state["exp_avg"] if state else torch.zeros_like(weight)).reshape(-1)
                        for weight, state in zip(held, states, strict=True)
                    ]
                ),
                "second": torch.cat(
                    [
                        (state["exp_avg_sq"] if state else torch.zeros_like(weight)).reshape(-1)
                        for weight, state in zip(held, states, strict=True)
                    ]
                ),
            }
        arrays = {name: tensor.cpu().numpy() for name, tensor in laid.items()}
        arrays["sizes"] = np.array([weight.numel() for weight in held], dtype=np.int64)
        arrays["steps"] = np.array(
            [float(state["step"]) if state else -1.0 for state in states], dtype=np.float64
        )
        return arrays

    def stopped(self) -> int | None:
        """The round of the launch the ring stops after, where it is asked to."""
        path = self.directory / STOP
        if not path.exists():
            return None
        return int(path.read_text(encoding="utf8"))

    def stops(self, asked: bool) -> bool:
        """Whether the run stops after the update it has just made. The first
        run stops where it is ``asked``, and writes the round for the others;
        every other run stops once it has made that round, whatever it is
        asked itself."""
        made = self.made - 1
        if self.replica == 0:
            if asked:
                self.directory.mkdir(parents=True, exist_ok=True)
                partial = self.directory / f"{STOP}.part"
                partial.write_text(str(made), encoding="utf8")
                partial.rename(self.directory / STOP)
            return asked
        stopped = self.stopped()
        return stopped is not None and made >= stopped

    def describe(self) -> dict[str, Any]:
        """What a run's record keeps of its place in a ring: not its folder,
        which is the launch's."""
        return {"of": self.count, "replica": self.replica, "ahead": self.ahead}

"""Runs of one recipe that make their passes in turn (ygo_training/ring.py)."""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import pytest
import torch

from ygo_training.__main__ import _resume_path
from ygo_training.config import TrainerConfig
from ygo_training.muon import Muon
from ygo_training.ring import CARDS, Ring, RingStopped

RUNS = 3
PASSES = 3
# The optimizers a ring hands on: Adam, AdamW, whose decay keeps no state of
# its own, and Muon, whose state is Adam's (`ygo_training.ppo_trainer.optimizer_of`).
OPTIMIZERS = {
    "adam": lambda weights: torch.optim.Adam(weights, lr=0.1),
    "adamw": lambda weights: torch.optim.AdamW(weights, lr=0.1, weight_decay=0.5),
    "muon": lambda weights: _muon(list(weights)),
}


def _muon(weights: list[torch.nn.Parameter]) -> Muon:
    return Muon(weights, {weight: 1 for weight in weights if weight.ndim == 2}, lr=0.1)


class Net(torch.nn.Module):
    """Two layers, one of them moved only by some passes, one never; and the
    cards it was trained on, as a model that hides identities keeps them."""

    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Linear(3, 2)
        self.sometimes = torch.nn.Linear(3, 2)
        self.never = torch.nn.Linear(3, 2)
        self.register_buffer(CARDS, torch.zeros(RUNS * PASSES, dtype=torch.bool))

    def forward(self, batch: torch.Tensor, sometimes: bool) -> torch.Tensor:
        out = self.first(batch)
        return out + self.sometimes(batch) if sometimes else out


def _start() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return Net().state_dict()


def _batch(replica: int, made: int) -> torch.Tensor:
    return torch.randn(4, 3, generator=torch.Generator().manual_seed(100 + replica * 10 + made))


def _step(model: Net, optimizer: torch.optim.Optimizer, replica: int, made: int) -> None:
    # The second layer is moved by every other pass of the learner alone.
    loss = (model(_batch(replica, made), sometimes=(made * RUNS + replica) % 2 == 0) ** 2).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    # The cards the pass was trained on: one of its own.
    getattr(model, CARDS)[made * RUNS + replica] = True


def _ring(
    directory: Path, state: dict[str, torch.Tensor], made_as: str = "adam"
) -> dict[int, tuple[Net, torch.optim.Optimizer]]:
    left: dict[int, tuple[Net, torch.optim.Optimizer]] = {}

    def run(replica: int) -> None:
        model = Net()
        model.load_state_dict(state)
        optimizer = OPTIMIZERS[made_as](model.parameters())
        ring = Ring(directory, replica, RUNS, wait=30)
        for made in range(PASSES):
            told = ring.before(model, optimizer)
            assert told["ring_pass"] == made * RUNS + replica
            _step(model, optimizer, replica, made)
            ring.after(model, optimizer)
        left[replica] = (model, optimizer)

    threads = [threading.Thread(target=run, args=(replica,)) for replica in range(RUNS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(left) == list(range(RUNS))
    return left


def _alone(
    state: dict[str, torch.Tensor], made_as: str = "adam"
) -> tuple[Net, torch.optim.Optimizer]:
    model = Net()
    model.load_state_dict(state)
    optimizer = OPTIMIZERS[made_as](model.parameters())
    for made in range(PASSES):
        for replica in range(RUNS):
            _step(model, optimizer, replica, made)
    return model, optimizer


@pytest.mark.parametrize("made_as", OPTIMIZERS)
def test_runs_that_take_turns_make_one_optimizer_s_steps(tmp_path, made_as):
    """Three runs of three passes each from a network no step has moved: the
    last run's weights, moments and counts of steps after them are those of
    one Adam, or one AdamW, that made the nine steps in the runs' order, to
    the bit, a weight moved by some of the passes alone and one moved by none
    among them."""
    state = _start()
    learner, learned = _ring(tmp_path, state, made_as)[RUNS - 1]
    alone, optimizer = _alone(state, made_as)
    for ours, theirs in zip(learner.parameters(), alone.parameters(), strict=True):
        assert torch.equal(ours, theirs)
        if theirs in optimizer.state:
            for name in ("exp_avg", "exp_avg_sq", "step"):
                assert torch.equal(learned.state[ours][name], optimizer.state[theirs][name])
        else:
            assert ours not in learned.state
    steps = {float(learned.state[weight]["step"]) for weight in learner.sometimes.parameters()}
    assert steps == {5.0}
    assert all(weight not in learned.state for weight in learner.never.parameters())
    # The cards every pass was trained on.
    assert bool(getattr(learner, CARDS).all())
    # What the launch's last pass handed on is left; the others were read.
    assert [path.name for path in tmp_path.iterdir()] == [f"pass-{RUNS * PASSES - 1:09d}.npz"]


def test_a_network_of_another_shape_is_not_taken(tmp_path):
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    Ring(tmp_path, 0, 2).after(model, optimizer)
    other = torch.nn.Linear(3, 3)
    with pytest.raises(ValueError, match="not of one network"):
        Ring(tmp_path, 1, 2).before(other, torch.optim.Adam(other.parameters(), lr=0.1))


def test_a_ring_stops_after_the_round_its_first_run_was_asked_to(tmp_path):
    rings = [Ring(tmp_path, replica, 3, wait=30) for replica in range(3)]
    for ring in rings:
        ring.made = 2
    # Another run asked to stop does not stop the ring, nor itself.
    assert not rings[2].stops(True)
    assert not rings[1].stops(False)
    # The first run asked after its second round: the others stop after it too.
    assert rings[0].stops(True)
    assert rings[1].stops(False)
    assert rings[2].stops(False)
    # A run that began the next round's games does not make its update.
    rings[1].made = 3
    with pytest.raises(RingStopped):
        rings[1].before(Net(), torch.optim.Adam(Net().parameters(), lr=0.1))


def test_a_ring_s_settings_go_together():
    TrainerConfig(ring_of=2, ring_replica=1, ring_dir="/dev/shm/ring")
    with pytest.raises(ValueError, match="two runs"):
        TrainerConfig(ring_of=1, ring_dir="/dev/shm/ring")
    with pytest.raises(ValueError, match="ring_replica"):
        TrainerConfig(ring_of=2, ring_replica=2, ring_dir="/dev/shm/ring")
    with pytest.raises(ValueError, match="ring_dir"):
        TrainerConfig(ring_of=2)
    # A ring hands on the critic with the network, as it does not a card head.
    TrainerConfig(ring_of=2, ring_dir="/dev/shm/ring", critic=True)
    with pytest.raises(ValueError, match="no card head"):
        TrainerConfig(ring_of=2, ring_dir="/dev/shm/ring", card_head=True)
    with pytest.raises(ValueError, match="ring_of"):
        TrainerConfig(ring_ahead=True)


def test_every_run_of_a_ring_goes_on_from_the_learner(tmp_path):
    own, learner = tmp_path / "r0", tmp_path / "r1"
    for run, versions in ((own, (4, 5)), (learner, (3, 5))):
        (run / "checkpoints").mkdir(parents=True)
        for version in versions:
            (run / "checkpoints" / f"model-{version:05}.pt").touch()
    args = argparse.Namespace(continue_run=True, ring_learner=learner, resume=None)
    assert _resume_path(args, own / "checkpoints") == learner / "checkpoints" / "model-00005.pt"
    (learner / "checkpoints" / "model-00006.pt").touch()
    with pytest.raises(ValueError, match="different updates"):
        _resume_path(args, own / "checkpoints")


def test_the_command_line_names_a_ring():
    from tests.test_cli import parser
    from ygo_training.__main__ import trainer_config

    args = parser().parse_args(
        [
            "train",
            "--learner",
            "blackwing",
            "--ring-of",
            "4",
            "--ring-replica",
            "3",
            "--ring-dir",
            "/dev/shm/ring",
            "--ring-ahead",
            "--ring-wait",
            "60",
            "--ring-learner",
            "runs/x/r3",
        ]
    )
    config = trainer_config(args)
    assert (config.ring_of, config.ring_replica, config.ring_dir) == (4, 3, "/dev/shm/ring")
    assert config.ring_ahead and config.ring_wait == 60.0
    assert args.ring_learner == Path("runs/x/r3")
    alone = trainer_config(parser().parse_args(["train", "--learner", "blackwing"]))
    assert (alone.ring_of, alone.ring_dir, alone.ring_ahead) == (0, "", False)


def test_a_run_of_a_ring_is_not_started_again_alone():
    from ygo_training.__main__ import start_again, train

    args = argparse.Namespace(func=train, ring_of=2, stop_file=None)
    error = torch.OutOfMemoryError("CUDA out of memory")
    with pytest.raises(torch.OutOfMemoryError):
        start_again(error, args, ["train", "--ring-of", "2"])

"""A head that guesses the other player's hidden cards, in training only
(ygo_training/belief_head.py, experiments/2026-12-17-kept-cards-and-belief-head.md):
its loss, that nothing that plays reads it, the gradient it gives the network
at its weight, a ring handing it on with the network, and a run that teaches
it, keeps it beside its checkpoints and goes on with it. The targets the pool
tells beside a decision, the input the same with them or without, are held in
tests/test_pool.py."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch

from tests.views import batched, view
from ygo_training.belief_head import GROUPS, BeliefHead, belief_loss
from ygo_training.card_head import scaled
from ygo_training.checkpoints import beside
from ygo_training.config import TrainerConfig
from ygo_training.environment import LIBRARY
from ygo_training.model import PolicyValueNet
from ygo_training.ring import Ring

ROOT = Path(__file__).resolve().parents[1]

built = pytest.mark.skipif(
    not (ROOT / LIBRARY).exists(), reason="the environment is not built: cargo build --release"
)


def _head(codes: list[int]) -> tuple[PolicyValueNet, BeliefHead]:
    torch.manual_seed(5)
    model = PolicyValueNet().eval()
    return model, BeliefHead(model, codes)


def test_the_loss_is_each_hidden_card_s_cross_entropy_summed_over_a_decision():
    """Each hidden card is a draw of its group's distribution; a card the
    head does not know is its last entry; a decision's cards are summed and
    the decisions' sums averaged, one with no hidden card counting nought."""
    model, head = _head([30, 10, 20, 10])
    assert head.codes.tolist() == [10, 20, 30]
    assert head.cards == 4
    state = torch.randn(3, model.hidden_dim)
    code = torch.tensor([[20, 99, 10], [30, 0, 0], [0, 0, 0]])
    group = torch.tensor([[1, 1, 3], [2, 0, 0], [0, 0, 0]])
    assert head.entries(code).tolist() == [[1, 3, 0], [2, 3, 3], [3, 3, 3]]
    loss, parts = belief_loss(head, state, {"hidden_code": code, "hidden_group": group})
    chances = head(state).detach()
    assert chances.shape == (3, len(GROUPS), 4)
    assert torch.allclose(chances.exp().sum(-1), torch.ones(3, len(GROUPS)))
    first = -(chances[0, 0, 1] + chances[0, 0, 3] + chances[0, 2, 0])
    second = -chances[1, 1, 2]
    assert torch.allclose(loss, (first + second) / 3)
    assert parts["belief_head_cards"] == pytest.approx(4 / 3)
    assert parts["belief_head_hand_loss"] == pytest.approx(
        float(-(chances[0, 0, 1] + chances[0, 0, 3]) / 2), rel=1e-5
    )
    assert parts["belief_head_monsters_loss"] == pytest.approx(float(second), rel=1e-5)
    assert parts["belief_head_spells_loss"] == pytest.approx(float(-chances[0, 2, 0]), rel=1e-5)


def test_the_network_gets_the_head_s_gradient_at_its_weight_and_plays_as_without_it():
    """At a weight of 0 the network is given none of the head's gradient and
    the head learns as much; at another weight the network is given that
    share of it.  The answers and the value are the same whatever the head's
    weights are: nothing that plays reads it."""
    model, head = _head([1, 2, 3])
    batch = batched(view(), view())
    logits, value = model(batch)
    targets = {
        "hidden_code": torch.tensor([[2, 3], [1, 0]]),
        "hidden_group": torch.tensor([[1, 2], [3, 0]]),
    }
    weights = [weight for weight in model.parameters() if weight.requires_grad]

    def gradients(weight: float) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        _, _, state, _, _ = model.parts(batch)
        loss, _ = belief_loss(head, scaled(state, weight), targets)
        found = torch.autograd.grad(loss, [*weights, *head.parameters()], allow_unused=True)
        made = [
            torch.zeros_like(w) if g is None else g
            for w, g in zip([*weights, *head.parameters()], found, strict=True)
        ]
        return made[: len(weights)], made[len(weights) :]

    none, taught = gradients(0.0)
    assert all(not bool(gradient.any()) for gradient in none)
    assert any(bool(gradient.any()) for gradient in taught)
    whole, taught_whole = gradients(1.0)
    half, taught_half = gradients(0.5)
    assert any(bool(gradient.any()) for gradient in whole)
    for one, other in zip(whole, half, strict=True):
        assert torch.allclose(one * 0.5, other, atol=1e-7)
    for one, other in zip(taught_whole, taught_half, strict=True):
        assert torch.allclose(one, other)
    with torch.no_grad():
        for weight in head.parameters():
            weight.add_(torch.randn_like(weight))
    again, value_again = model(batch)
    assert torch.equal(logits, again)
    assert torch.equal(value, value_again)
    # The policy network holds nothing of it.
    assert not any(name.startswith("belief") for name in model.state_dict())


def test_a_ring_hands_the_head_on_with_the_network(tmp_path):
    """Two runs that take turns, a head beside the network of each: the
    second run's pass begins from the head's weights and Adam's moments the
    first's left, as it does from the network's."""
    torch.manual_seed(11)
    made = []
    for _ in range(2):
        network = torch.nn.Linear(3, 2)
        head = torch.nn.Linear(2, 4)
        made.append(
            (
                network,
                torch.optim.Adam(network.parameters(), lr=0.1),
                head,
                torch.optim.Adam(head.parameters(), lr=0.1),
            )
        )
    first, second = made
    rings = [Ring(tmp_path, replica, 2, wait=30) for replica in range(2)]

    def step(network, optimizer, head, head_optimizer) -> None:
        loss = (head(network(torch.randn(5, 3))) ** 2).sum()
        optimizer.zero_grad()
        head_optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        head_optimizer.step()

    def run(replica: int) -> None:
        network, optimizer, head, head_optimizer = made[replica]
        beside_it = [("belief-head", head, head_optimizer)]
        rings[replica].before(network, optimizer, beside_it)
        step(network, optimizer, head, head_optimizer)
        rings[replica].after(network, optimizer, beside_it)

    threads = [threading.Thread(target=run, args=(replica,)) for replica in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # The second run's pass began where the first's ended: its head was the
    # first's before its own step, and Adam counted two steps.
    for weight in second[2].parameters():
        assert float(second[3].state[weight]["step"]) == 2.0
    for weight in second[0].parameters():
        assert float(second[1].state[weight]["step"]) == 2.0
    # One without the head beside it is not given a pass that has one, nor
    # the other way about.
    alone = Ring(tmp_path / "alone", 0, 2)
    alone.after(first[0], first[1])
    with pytest.raises(ValueError, match="hands on no belief-head"):
        Ring(tmp_path / "alone", 1, 2).before(
            second[0], second[1], [("belief-head", second[2], second[3])]
        )


def test_the_head_s_settings():
    assert TrainerConfig(belief_head=True, belief_head_weight=0.0).belief_head_weight == 0.0
    with pytest.raises(ValueError, match="non-negative"):
        TrainerConfig(belief_head=True, belief_head_weight=-1.0)
    with pytest.raises(ValueError, match="one head beside the network"):
        TrainerConfig(belief_head=True, card_head=True)
    with pytest.raises(ValueError, match="updates of PPO"):
        TrainerConfig(belief_head=True, imitation_only_updates=1)
    # A ring hands it on, as it does not a card head.
    TrainerConfig(belief_head=True, ring_of=2, ring_dir="ring")


@pytest.mark.integration
@built
def test_a_run_teaches_the_head_keeps_it_beside_its_checkpoints_and_goes_on_with_it(tmp_path):
    run = tmp_path / "run"
    common = ["--device", "cpu", "--workers", "2", "--pool-threads", "2", "--pool-slots", "2"]
    trained = [
        sys.executable,
        "-m",
        "ygo_training",
        "train",
        *common,
        "--duels",
        "2",
        "--updates",
        "1",
        "--ppo-epochs",
        "1",
        "--minibatch",
        "64",
        "--seed",
        "45",
        "--opponents",
        "monarch",
        "--eval-every",
        "0",
        "--belief-head",
        "--belief-head-weight",
        "0.5",
        "--run",
        str(run),
    ]
    for more in ([], ["--continue"]):
        subprocess.run(
            [*trained, *more], cwd=ROOT, text=True, capture_output=True, timeout=300, check=True
        )
    rows = [
        json.loads(line)
        for line in (run / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    for row in rows:
        assert math.isfinite(row["belief_head_loss"]) and row["belief_head_loss"] > 0.0
        assert row["belief_head_gradient_norm"] > 0.0
        assert row["belief_head_policy_gradient_norm"] > 0.0
        assert row["belief_head_cards"] > 0.0
    described = json.loads((run / "run.json").read_text())
    assert described["belief_head"]["weight"] == 0.5
    assert described["belief_head"]["cards"] > 40
    for version in (0, 1):
        checkpoint = run / "checkpoints" / f"model-{version:05d}.pt"
        kept = torch.load(beside(checkpoint, "belief-head"), weights_only=False)
        payload = torch.load(checkpoint, weights_only=False)
        assert kept["step"] == payload["step"] == version + 1
        assert not any("belief" in name for name in payload["model"])


@pytest.mark.integration
@built
def test_a_ring_of_runs_hands_the_head_on_from_pass_to_pass(tmp_path):
    """Two runs that make their passes in turn, as experiments/commands/ring.sh
    launches them, each with the head: every pass after the first takes the
    head the pass before it left, and the learner keeps it beside its
    checkpoints."""
    shared = tmp_path / "shared"
    common = [
        sys.executable,
        "-m",
        "ygo_training",
        "train",
        *["--device", "cpu", "--workers", "2", "--pool-threads", "2", "--pool-slots", "2"],
        *["--duels", "2", "--updates", "2", "--ppo-epochs", "1", "--minibatch", "64"],
        *["--seed", "45", "--opponents", "monarch", "--eval-every", "0", "--init-seed", "7"],
        *["--belief-head", "--belief-head-weight", "0.5", "--ring-of", "2"],
    ]
    runs = [
        subprocess.Popen(
            [
                *common,
                "--ring-replica",
                str(place),
                "--ring-dir",
                f"{shared}/",
                "--training-seed",
                str(7 + place),
                "--run",
                str(tmp_path / f"r{place}"),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for place in range(2)
    ]
    for run in runs:
        output, _ = run.communicate(timeout=600)
        assert run.returncode == 0, output[-3000:]
    for place in range(2):
        rows = [
            json.loads(line)
            for line in (tmp_path / f"r{place}" / "metrics.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert [int(row["ring_pass"]) for row in rows] == [place, place + 2]
        assert all(row["belief_head_loss"] > 0.0 for row in rows)
    learner = tmp_path / "r1" / "checkpoints"
    last = max(learner.glob("model-*.pt"))
    kept = torch.load(beside(last, "belief-head"), weights_only=False)
    network = torch.load(last, weights_only=False)["optimizer"]["state"]
    # The learner's head made the four passes' steps, every run's, as the
    # network did: it was taught at every minibatch of each.
    steps = {float(state["step"]) for state in kept["optimizer"]["state"].values()}
    made = {float(state["step"]) for state in network.values()}
    assert len(steps) == 1 and steps == {max(made)}
    assert max(made) >= 4.0

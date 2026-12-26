"""The learning rate lowered over a run (`train --learning-rate-decay FINAL FROM TO`), as the
entropy bonus is lowered (tests/test_entropy_decay.py): its value at the learner's updates, what
each of the optimizer's groups steps at, the flag, and a run that goes on with it."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.views import SHOWN, step
from ygo_training.config import TrainerConfig
from ygo_training.environment import LIBRARY
from ygo_training.model import PolicyValueNet
from ygo_training.optimization import PpoOptimizer
from ygo_training.ppo_trainer import optimizer_of
from ygo_training.rewards import OutcomeRewardModel
from ygo_training.schedules import decayed_learning_rate

ROOT = Path(__file__).resolve().parents[1]


def test_the_rate_holds_then_falls_on_a_line_then_holds():
    decay = (1e-5, 0, 1000)
    assert decayed_learning_rate(1e-4, decay, 0) == 1e-4
    assert decayed_learning_rate(1e-4, decay, 500) == pytest.approx(5.5e-5)
    assert decayed_learning_rate(1e-4, decay, 1000) == 1e-5
    assert decayed_learning_rate(1e-4, None, 10**6) == 1e-4


def test_the_decay_is_checked_and_train_takes_it():
    from tests.test_cli import parser
    from ygo_training.__main__ import trainer_config

    assert TrainerConfig().learning_rate_decay is None
    told = TrainerConfig(learning_rate=1e-4, learning_rate_decay=(1e-5, 0.0, 1000.0))
    assert told.learning_rate_decay == (1e-5, 0, 1000)
    for wrong in ((-1e-5, 0, 10), (1e-5, 10, 5), (1e-5, -1, 5), (1e-5, 0.5, 5)):
        with pytest.raises(ValueError, match="learning_rate_decay"):
            TrainerConfig(learning_rate_decay=wrong)
    given = ["train", "--learning-rate", "3e-4", "--learning-rate-decay", "3e-5", "0", "1000"]
    config = trainer_config(parser().parse_args(given))
    assert (config.learning_rate, config.learning_rate_decay) == (3e-4, (3e-5, 0, 1000))
    assert trainer_config(parser().parse_args(["train"])).learning_rate_decay is None


@pytest.mark.parametrize("optimizer", ["adam", "muon"])
def test_every_group_steps_at_the_rate_of_the_learner_s_update(optimizer):
    def passes(steps, **settings):
        """The rates the optimizer stepped at in a run's updates ``steps`` (its checkpoints'
        counts), the cards' rows' first, and what its metrics told."""
        torch.manual_seed(0)
        config = TrainerConfig(
            ppo_epochs=1,
            minibatch=64,
            learning_rate=1e-3,
            identity_learning_rate_scale=10.0,
            optimizer=optimizer,
            **settings,
        )
        model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
        stepped = optimizer_of(model, config)
        ppo = PpoOptimizer(model, stepped, config, OutcomeRewardModel(), "cpu")
        ppo.kept = SHOWN
        decisions = [step(chosen=index % 2, value=0.1 * index) for index in range(4)]
        game = {"terminal": True, "learner_player": 0, "winner": 0, "steps": decisions}
        found = []
        for at in steps:
            ppo.begin_update(at)
            metrics = ppo.update([game])
            rates = sorted({group["lr"] for group in stepped.param_groups}, reverse=True)
            found.append((rates, metrics.get("learning_rate")))
        return found

    # A run alone: from 1e-3 at its update 0 to 1e-4 at its update 4, the learner's updates
    # counted before each pass; the cards' rows at ten times it.
    for (rates, told), rate in zip(
        passes([1, 3, 5, 7], learning_rate_decay=(1e-4, 0, 4)),
        (1e-3, 5.5e-4, 1e-4, 1e-4),
        strict=True,
    ):
        assert told == pytest.approx(rate)
        assert rates == pytest.approx([10 * rate, rate])
    # The third run of a ring of four: its updates 1 and 2 are the learner's passes after 2 and 6.
    ring = passes(
        [1, 2], learning_rate_decay=(1e-4, 2, 6), ring_of=4, ring_replica=2, ring_dir="ring"
    )
    assert [told for _, told in ring] == pytest.approx([1e-3, 1e-4])
    # No decay: the rate as it was, and no row tells of it.
    assert [told for _, told in passes([1, 100])] == [None, None]


@pytest.mark.integration
def test_a_run_goes_on_with_its_rate_where_it_had_come_to(tmp_path):
    if not (ROOT / LIBRARY).exists():
        pytest.skip("the environment is not built: cargo build --release")

    def train(*given):
        return subprocess.run(
            [sys.executable, "-m", "ygo_training", "train", "--root", ".", "--device", "cpu",
             "--workers", "2", "--duels", "2", "--pool-threads", "2", "--pool-slots", "2",
             "--ppo-epochs", "1", "--minibatch", "64", "--seed", "45", "--opponents", "monarch",
             "--eval-every", "0", "--learning-rate", "1e-3", "--run", str(tmp_path), *given],
            cwd=ROOT, text=True, capture_output=True, timeout=120, check=False,
            env={**os.environ, "OMP_NUM_THREADS": "2"},
        )  # fmt: skip

    falling = ("--learning-rate-decay", "1e-4", "0", "2")
    for more in (("--updates", "2"), ("--updates", "1", "--continue")):
        made = train(*more, *falling)
        assert made.returncode == 0, made.stdout + made.stderr
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["learning_rate"] for row in rows] == pytest.approx([1e-3, 5.5e-4, 1e-4])
    described = json.loads((tmp_path / "run.json").read_text())
    assert described["learning_rate"] == 1e-3
    assert described["learning_rate_decay"] == {"final": 1e-4, "from": 0, "to": 2}
    # It goes on with it, and not without it.
    without = train("--updates", "1", "--continue")
    assert without.returncode != 0 and "learning_rate_decay" in without.stderr

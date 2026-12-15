"""ACH's threshold moved over a run (`train --logits-threshold-decay FINAL FROM TO`), as the
entropy bonus is lowered (tests/test_entropy_decay.py): its value at the learner's updates, what
a pass is given, the flag, and a run that goes on with it."""

import math

import pytest

from ygo_training.schedules import decayed_logits_threshold


def test_the_threshold_holds_then_moves_on_a_line_then_holds():
    decay = (10.0, 4000, 16000)
    assert decayed_logits_threshold(5.0, decay, 0) == 5.0
    assert decayed_logits_threshold(5.0, decay, 4000) == 5.0
    assert decayed_logits_threshold(5.0, decay, 10000) == pytest.approx(7.5)
    assert decayed_logits_threshold(5.0, decay, 16000) == 10.0
    assert decayed_logits_threshold(5.0, decay, 40000) == 10.0
    # Lower as well as higher, and FROM and TO the same: a step there.
    step = (2.0, 8000, 8000)
    assert decayed_logits_threshold(5.0, step, 7999) == 5.0
    assert decayed_logits_threshold(5.0, step, 8000) == 2.0
    # No decay: the threshold throughout.
    assert decayed_logits_threshold(5.0, None, 10**6) == 5.0


def test_the_decay_is_checked_and_train_takes_it():
    from tests.test_cli import parser
    from ygo_training.config import TrainerConfig

    assert TrainerConfig().logits_threshold_decay is None
    told = TrainerConfig(logits_threshold=5.0, logits_threshold_decay=(10.0, 4000.0, 16000.0))
    assert told.logits_threshold_decay == (10.0, 4000, 16000)
    assert all(isinstance(bound, int) for bound in told.logits_threshold_decay[1:])
    wrongs = (
        (0.0, 0, 10),
        (-1.0, 0, 10),
        (math.inf, 0, 10),
        (math.nan, 0, 10),
        (10.0, 10, 5),
        (10.0, -1, 5),
        (10.0, 0.5, 5),
    )
    for wrong in wrongs:
        with pytest.raises(ValueError, match="logits_threshold_decay"):
            TrainerConfig(logits_threshold=5.0, logits_threshold_decay=wrong)
    # It moves a threshold, and there is none to move without one.
    with pytest.raises(ValueError, match="logits_threshold_decay moves a logits_threshold"):
        TrainerConfig(logits_threshold_decay=(10.0, 0, 10))
    assert parser().parse_args(["train"]).logits_threshold_decay is None
    parsed = parser().parse_args(
        ["train", "--logits-threshold", "5", "--logits-threshold-decay", "10", "4000", "16000"]
    )
    assert parsed.logits_threshold_decay == [10.0, 4000.0, 16000.0]


def test_a_run_goes_on_with_the_decay_it_began_with(tmp_path):
    from ygo_training.run_repository import RunRepository

    repository = RunRepository(tmp_path / "run")
    moved = {"final": 10.0, "from": 4000, "to": 16000}
    repository.initialize({"logits_threshold": 5.0, "logits_threshold_decay": moved})
    repository.initialize(
        {"logits_threshold": 5.0, "logits_threshold_decay": moved}, continue_run=True
    )
    for other in (None, {**moved, "to": 8000}):
        with pytest.raises(ValueError, match="logits_threshold_decay"):
            repository.initialize(
                {"logits_threshold": 5.0, "logits_threshold_decay": other}, continue_run=True
            )
    # A run from before the decay was built goes on, and is kept with none.
    before = RunRepository(tmp_path / "before")
    before.initialize({"logits_threshold": 5.0})
    before.initialize({"logits_threshold": 5.0, "logits_threshold_decay": None}, continue_run=True)


def test_a_pass_is_given_the_threshold_of_the_learner_s_update(monkeypatch):
    import torch

    from tests.views import SHOWN, step
    from ygo_training import optimization
    from ygo_training.config import TrainerConfig
    from ygo_training.model import PolicyValueNet
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.rewards import OutcomeRewardModel

    given: list[float | None] = []
    components = optimization.joint_ppo_loss_components

    def told(*arguments, **named):
        config = next(
            value for value in (*arguments, *named.values()) if hasattr(value, "clip_epsilon")
        )
        given.append(config.logits_threshold)
        return components(*arguments, **named)

    monkeypatch.setattr(optimization, "joint_ppo_loss_components", told)

    def passes(steps, **settings):
        """The threshold each pass was given, and what its metrics told, for a run's updates
        ``steps`` (its checkpoints' counts)."""
        torch.manual_seed(0)
        model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
        optimizer = PpoOptimizer(
            model,
            torch.optim.Adam(model.parameters(), lr=1e-3),
            TrainerConfig(ppo_epochs=1, minibatch=64, logits_threshold=5.0, **settings),
            OutcomeRewardModel(),
            "cpu",
        )
        optimizer.kept = SHOWN
        decisions = [step(chosen=index % 2, value=0.1 * index) for index in range(4)]
        game = {"terminal": True, "learner_player": 0, "winner": 0, "steps": decisions}
        found = []
        for at in steps:
            given.clear()
            optimizer.begin_update(at)
            metrics = optimizer.update([game])
            assert given and len(set(given)) == 1
            assert "logits_held" in metrics
            found.append((given[0], metrics.get("logits_threshold")))
        return found

    # A run alone: from 5 at its update 2 to 10 at its update 6, the learner's updates counted
    # before each pass.
    alone = passes([1, 3, 5, 7, 9], logits_threshold_decay=(10.0, 2, 6))
    assert [threshold for threshold, _ in alone] == pytest.approx([5.0, 5.0, 7.5, 10.0, 10.0])
    assert [threshold for threshold, _ in alone] == [told for _, told in alone]
    # The third run of a ring of four: its updates 1, 2 and 3 are the learner's passes after
    # 2, 6 and 10 of its updates.
    ring = passes(
        [1, 2, 3],
        logits_threshold_decay=(10.0, 2, 10),
        ring_of=4,
        ring_replica=2,
        ring_dir="ring",
    )
    assert [threshold for threshold, _ in ring] == pytest.approx([5.0, 7.5, 10.0])
    # No decay: the threshold as it was, and no row tells of it.
    constant = passes([1, 100])
    assert constant == [(5.0, None), (5.0, None)]


@pytest.mark.integration
def test_a_run_goes_on_with_its_threshold_moved_from_where_it_stands(tmp_path):
    """A run takes a decay that begins at the learner's update it goes on from or later, and
    keeps where it was given; one that would begin before is refused."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    from ygo_training.environment import LIBRARY

    root = Path(__file__).resolve().parents[1]
    if not (root / LIBRARY).exists():
        pytest.skip("the environment is not built: cargo build --release")

    def train(*given):
        return subprocess.run(
            [sys.executable, "-m", "ygo_training", "train", "--root", ".", "--device", "cpu",
             "--workers", "2", "--duels", "2", "--pool-threads", "2", "--pool-slots", "2",
             "--ppo-epochs", "1", "--minibatch", "64", "--seed", "45", "--opponents", "monarch",
             "--eval-every", "0", "--logits-threshold", "5", "--run", str(tmp_path), *given],
            cwd=root, text=True, capture_output=True, timeout=120, check=False,
            env={**os.environ, "OMP_NUM_THREADS": "2"},
        )  # fmt: skip

    made = train("--updates", "1")
    assert made.returncode == 0, made.stdout + made.stderr
    early = train("--updates", "1", "--continue", "--logits-threshold-decay", "10", "0", "2")
    assert early.returncode != 0 and "begins at the learner's update 1" in early.stderr
    given = train("--updates", "2", "--continue", "--logits-threshold-decay", "10", "1", "2")
    assert given.returncode == 0, given.stdout + given.stderr
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row.get("logits_threshold") for row in rows] == [None, 5.0, 10.0]
    described = json.loads((tmp_path / "run.json").read_text())
    assert described["logits_threshold_decay"] == {"final": 10.0, "from": 1, "to": 2}
    assert described["logits_threshold_decay_given"] == 1
    # Given, it is the run's: it goes on with it, and not without it.
    without = train("--updates", "1", "--continue")
    assert without.returncode != 0 and "logits_threshold_decay" in without.stderr

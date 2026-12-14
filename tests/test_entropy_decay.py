"""The entropy bonus lowered over a run (`train --entropy-decay FINAL FROM TO`): its value at
the learner's updates, how a ring's runs count them, what a pass is given, and the flag."""

import pytest

from ygo_training.schedules import decayed_entropy_coefficient, learner_update


def test_the_bonus_holds_then_lowers_on_a_line_then_holds():
    decay = (0.01, 4000, 16000)
    assert decayed_entropy_coefficient(0.03, decay, 0) == 0.03
    assert decayed_entropy_coefficient(0.03, decay, 4000) == 0.03
    assert decayed_entropy_coefficient(0.03, decay, 10000) == pytest.approx(0.02)
    assert decayed_entropy_coefficient(0.03, decay, 13000) == pytest.approx(0.015)
    assert decayed_entropy_coefficient(0.03, decay, 16000) == 0.01
    assert decayed_entropy_coefficient(0.03, decay, 40000) == 0.01
    # FROM and TO the same: a step there.
    step = (0.0, 8000, 8000)
    assert decayed_entropy_coefficient(0.03, step, 7999) == 0.03
    assert decayed_entropy_coefficient(0.03, step, 8000) == 0.0
    # No decay: the bonus throughout.
    assert decayed_entropy_coefficient(0.03, None, 10**6) == 0.03


def test_the_learner_s_updates_are_a_ring_s_every_run_s_passes():
    # A run alone: its own updates, those made before the one of `step`.
    assert learner_update(1) == 0
    assert learner_update(4000) == 3999
    # A ring of four: run I's Nth pass is the learner's N x 4 + I, and the learner's
    # checkpoint at 4,000 updates is its last run's 1,000th (model-00999.pt).
    assert [learner_update(1, of=4, place=place) for place in range(4)] == [0, 1, 2, 3]
    assert learner_update(2, of=4, place=0) == 4
    assert learner_update(1000, of=4, place=3) == 3999
    with pytest.raises(ValueError):
        learner_update(0)
    with pytest.raises(ValueError):
        learner_update(1, of=4, place=4)


def test_the_decay_is_checked_and_train_takes_it():
    from tests.test_cli import parser
    from ygo_training.config import TrainerConfig

    assert TrainerConfig().entropy_decay is None
    told = TrainerConfig(entropy_coefficient=0.03, entropy_decay=(0.01, 4000.0, 16000.0))
    assert told.entropy_decay == (0.01, 4000, 16000)
    assert all(isinstance(bound, int) for bound in told.entropy_decay[1:])
    for wrong in ((-0.01, 0, 10), (0.01, 10, 5), (0.01, -1, 5), (0.01, 0.5, 5)):
        with pytest.raises(ValueError, match="entropy_decay"):
            TrainerConfig(entropy_decay=wrong)
    assert parser().parse_args(["train"]).entropy_decay is None
    parsed = parser().parse_args(["train", "--entropy-decay", "0.01", "4000", "16000"])
    assert parsed.entropy_decay == [0.01, 4000.0, 16000.0]


def test_a_run_goes_on_with_the_decay_it_began_with(tmp_path):
    from ygo_training.run_repository import RunRepository

    repository = RunRepository(tmp_path / "run")
    decayed = {"final": 0.01, "from": 4000, "to": 16000}
    repository.initialize({"entropy_coefficient": 0.03, "entropy_decay": decayed})
    repository.initialize(
        {"entropy_coefficient": 0.03, "entropy_decay": decayed}, continue_run=True
    )
    for other in (None, {**decayed, "to": 8000}):
        with pytest.raises(ValueError, match="entropy_decay"):
            repository.initialize(
                {"entropy_coefficient": 0.03, "entropy_decay": other}, continue_run=True
            )
    # A run from before the decay was built goes on, and is kept with none.
    before = RunRepository(tmp_path / "before")
    before.initialize({"entropy_coefficient": 0.03})
    before.initialize({"entropy_coefficient": 0.03, "entropy_decay": None}, continue_run=True)


def test_a_pass_is_given_the_bonus_of_the_learner_s_update(monkeypatch):
    import torch

    from tests.views import SHOWN, step
    from ygo_training import optimization
    from ygo_training.config import TrainerConfig
    from ygo_training.model import PolicyValueNet
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.rewards import OutcomeRewardModel

    given: list[float] = []
    components = optimization.joint_ppo_loss_components

    def told(*arguments, **named):
        config = next(
            value for value in (*arguments, *named.values()) if hasattr(value, "clip_epsilon")
        )
        given.append(config.entropy_coefficient)
        return components(*arguments, **named)

    monkeypatch.setattr(optimization, "joint_ppo_loss_components", told)

    def passes(steps, **settings):
        """The bonus each pass was given, and what its metrics told, for a run's updates
        ``steps`` (its checkpoints' counts)."""
        torch.manual_seed(0)
        model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
        optimizer = PpoOptimizer(
            model,
            torch.optim.Adam(model.parameters(), lr=1e-3),
            TrainerConfig(ppo_epochs=1, minibatch=64, entropy_coefficient=0.03, **settings),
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
            found.append((given[0], metrics.get("entropy_coefficient")))
        return found

    # A run alone: from 0.03 at its update 2 to 0.01 at its update 6, the learner's updates
    # counted before each pass.
    alone = passes([1, 3, 5, 7, 9], entropy_decay=(0.01, 2, 6))
    assert [bonus for bonus, _ in alone] == pytest.approx([0.03, 0.03, 0.02, 0.01, 0.01])
    assert [bonus for bonus, _ in alone] == [told for _, told in alone]
    # The third run of a ring of four: its updates 1, 2 and 3 are the learner's passes after
    # 2, 6 and 10 of its updates.
    ring = passes(
        [1, 2, 3], entropy_decay=(0.01, 2, 10), ring_of=4, ring_replica=2, ring_dir="ring"
    )
    assert [bonus for bonus, _ in ring] == pytest.approx([0.03, 0.02, 0.01])
    # No decay: the bonus as it was, and no row tells of it.
    constant = passes([1, 100])
    assert constant == [(0.03, None), (0.03, None)]


@pytest.mark.integration
def test_a_run_goes_on_with_its_bonus_lowered_from_where_it_stands(tmp_path):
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
             "--eval-every", "0", "--entropy-coefficient", "0.03", "--run", str(tmp_path),
             *given],
            cwd=root, text=True, capture_output=True, timeout=120, check=False,
            env={**os.environ, "OMP_NUM_THREADS": "2"},
        )  # fmt: skip

    made = train("--updates", "1")
    assert made.returncode == 0, made.stdout + made.stderr
    early = train("--updates", "1", "--continue", "--entropy-decay", "0.01", "0", "2")
    assert early.returncode != 0 and "begins at the learner's update 1" in early.stderr
    given = train("--updates", "2", "--continue", "--entropy-decay", "0.01", "1", "2")
    assert given.returncode == 0, given.stdout + given.stderr
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row.get("entropy_coefficient") for row in rows] == [None, 0.03, 0.01]
    described = json.loads((tmp_path / "run.json").read_text())
    assert described["entropy_decay"] == {"final": 0.01, "from": 1, "to": 2}
    assert described["entropy_decay_given"] == 1
    # Given, it is the run's: it goes on with it, and not without it.
    without = train("--updates", "1", "--continue")
    assert without.returncode != 0 and "entropy_decay" in without.stderr

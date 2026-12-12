"""EDOPro's chain levers in an evaluation (`pool.evaluate_games`, `chain_pass`
and `chain_order`; `lever` in `crates/ygo-env/src/episode.rs`): a chain window
that a lever the seat turns on answers is never shown to the network, and one
it would answer is counted where the network is shown it."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from ygo_training.environment import library_path
from ygo_training.evaluation import summarize_results
from ygo_training.orchestration import evaluation_assignments
from ygo_training.pool import DuelPool, evaluate_games

ROOT = Path(__file__).resolve().parents[1]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release"),
]


@pytest.fixture(scope="module")
def model():
    import torch

    torch.set_num_threads(2)
    from ygo_training.model import PolicyValueNet

    torch.manual_seed(45)
    return PolicyValueNet().eval()


def levers(model, **turned_on) -> Counter:
    """The learner's lever counts over the same games, with the levers named."""
    with DuelPool(ROOT, threads=2, slots=8) as duels:
        results = evaluate_games(
            duels,
            model,
            "cpu",
            learner="blackwing",
            assignments=evaluation_assignments(["monarch", "lightsworn", "burn"], 4, 2012),
            limit=4096,
            **turned_on,
        )
    counted = Counter()
    for result in results:
        counted.update(result["levers"])
    assert summarize_results(results)["levers"] == dict(sorted(counted.items()))
    return counted


def test_a_lever_answers_the_windows_it_turns_on_and_none_is_shown(model):
    off = levers(model)
    # With none turned on, nothing is answered for the network, and the
    # windows a lever would answer are shown to it.
    assert off["passed"] == off["ordered"] == 0
    assert off["pass_shown"] > 0
    assert off["pass_differed"] <= off["pass_shown"]
    passing = levers(model, chain_pass=True)
    assert passing["passed"] > 0 and passing["pass_shown"] == 0
    assert passing["ordered"] == 0
    ordering = levers(model, chain_order=True)
    assert ordering["order_shown"] == 0 and ordering["passed"] == 0
    both = levers(model, chain_pass=True, chain_order=True)
    assert both["pass_shown"] == both["order_shown"] == 0
    assert both["passed"] > 0


def test_the_games_a_run_trains_on_are_answered_by_its_levers(model):
    """In games played to their end and in duels kept in flight, a run's levers
    answer the learner's windows in each of its seats, and only where turned on."""
    from tests.test_frozen_play import GAMES, block
    from ygo_training.pool import Stream, sampled_games

    games, seed = block(0)

    def ended(seat):
        with DuelPool(ROOT, threads=2, slots=6) as duels:
            trajectories, _ = sampled_games(
                duels,
                model,
                "cpu",
                learner="blackwing",
                games=games,
                limit=4096,
                rollout_seed=seed,
                temperature=1.0,
                seat=seat,
            )
        return sum(trajectory["chain_passed"] for trajectory in trajectories)

    def streamed(seat):
        with DuelPool(ROOT, threads=2, slots=6, groups=2) as duels:
            stream = Stream(
                duels, "cpu", learner="blackwing", limit=4096, temperature=1.0, seat=seat
            )
            trajectories, _ = stream.play(model, block, 0, 1, GAMES)
        return sum(trajectory["chain_passed"] for trajectory in trajectories)

    assert ended(None) == 0 and ended({"chain_pass": True}) > 0
    assert streamed(None) == 0 and streamed({"chain_pass": True}) > 0


def test_a_run_records_its_levers_and_goes_on_only_with_them(tmp_path):
    """A run's ``run.json`` says which levers its learner's seats were given,
    and a continuation that would give them others is refused."""
    run = tmp_path / "run"
    common = [
        "--device", "cpu", "--workers", "2", "--pool-threads", "2", "--pool-slots", "2",
        "--duels", "2", "--ppo-epochs", "1", "--minibatch", "64", "--seed", "46",
        "--opponents", "monarch", "--eval-every", "0", "--run", str(run),
    ]  # fmt: skip

    def train(*more: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "ygo_training", "train", *common, *more],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=600,
            check=False,
        )

    first = train("--updates", "1", "--chain-pass")
    assert first.returncode == 0, first.stderr
    recorded = json.loads((run / "run.json").read_text())
    assert (recorded["chain_pass"], recorded["chain_order"]) == (True, False)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["chain_passed"] > 0
    refused = train("--continue", "--updates", "1")
    assert refused.returncode != 0
    assert "chain_pass: True -> False" in refused.stderr


def test_a_seat_withholds_the_windows_of_the_moments_it_names(model):
    """The chain windows of the moments a seat names, withheld (`withheld` in
    crates/ygo-env/src/episode.rs): the Draw and Standby Phases and the Main
    Phases' ends here. A rule of ours, read at play (2026-12-12)."""
    withholding = levers(model, chain_withhold=0x1 | 0x2 | 0x4)
    assert withholding["withheld"] > 0
    off = levers(model)
    assert off["withheld"] == 0
    # The windows withheld are shown where none are: fewer decisions are asked.
    assert withholding["pass_shown"] < off["pass_shown"]


def test_a_game_tells_its_digest(model):
    with DuelPool(ROOT, threads=2, slots=8) as duels:
        results = evaluate_games(
            duels,
            model,
            "cpu",
            learner="blackwing",
            assignments=evaluation_assignments(["monarch"], 2, 2012),
            limit=4096,
        )
    assert all(len(result["digest"]) == 16 for result in results)

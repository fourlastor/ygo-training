"""A floor on the network's confidence (`ygo_training/floor.py`): which decisions it may force,
which answer it forces, and that a forced answer is kept as a drawn one is; through the pool,
that a floor of 0 plays the games it played before, and a floor plays others at its share."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ygo_training import floor
from ygo_training.schema import ACTION_SCALARS, SCALARS

ROOT = Path(__file__).resolve().parents[1]
IDLE, BATTLE, CHAIN, YESNO, SELECT = 1, 2, 3, 4, 7


def arrays(kinds: list[int], steps: list[int], cards: list[list[int]]) -> dict[str, np.ndarray]:
    """Decisions of `kinds` at `steps` of their transactions, each answer a card of `cards`
    (0: no card) where it lies alike, activated."""
    rows, width = len(kinds), max(len(row) for row in cards)
    built = {
        "decision_kind": np.asarray(kinds, dtype=np.int64).reshape(rows, 1),
        "scalars": np.zeros((rows, len(SCALARS)), dtype=np.float32),
        "action_kind": np.full((rows, width), 6, dtype=np.int64),
        "action_scalars": np.zeros((rows, width, len(ACTION_SCALARS)), dtype=np.float32),
        "action_card": np.zeros((rows, width), dtype=np.int64),
        "action_controller": np.zeros((rows, width), dtype=np.int64),
        "action_location": np.full((rows, width), 2, dtype=np.int64),
        "action_member_mask": np.zeros((rows, width, 1), dtype=bool),
        "action_member_card": np.zeros((rows, width, 1), dtype=np.int64),
        "action_member_controller": np.zeros((rows, width, 1), dtype=np.int64),
        "action_member_location": np.zeros((rows, width, 1), dtype=np.int64),
    }
    built["scalars"][:, SCALARS.index("step")] = np.minimum(np.asarray(steps), 10) / 10
    for row, answers in enumerate(cards):
        for answer, card in enumerate(answers):
            built["action_card"][row, answer] = card
            built["action_scalars"][row, answer, ACTION_SCALARS.index("has_card")] = float(card > 0)
    return built


def test_the_floor_covers_the_searched_kinds_at_the_first_decision_of_a_transaction():
    kinds = [IDLE, BATTLE, CHAIN, YESNO, SELECT, IDLE]
    steps = [0, 0, 0, 0, 0, 1]
    given = arrays(kinds, steps, [[1, 2]] * 6)
    rows, covered = floor.coins(given, list(range(6)), 1.0)
    assert covered == 4 and rows.tolist() == [0, 1, 2, 3]
    rows, covered = floor.coins(given, list(range(6)), 0.0)
    assert covered == 4 and rows.tolist() == []


def test_the_floor_falls_at_its_share_of_the_decisions_it_covers():
    count = 20_000
    given = arrays([IDLE] * count, [0] * count, [[1, 2]] * count)
    for share in (0.01, 0.03):
        rows, _ = floor.coins(given, [7 * seed + 3 for seed in range(count)], share)
        assert abs(len(rows) / count - share) < 4 * math.sqrt(share * (1 - share) / count)


def test_copies_alike_are_one_answer_and_the_likelier_is_kept():
    # Answers 0 and 2 are copies of card 5 where they lie alike; 4 offers nothing.
    given = arrays([IDLE], [0], [[5, 6, 5, 7, 8, 9, 10, 11]])
    scores = np.array([1.0, 3.0, 4.0, 2.0, -np.inf, 0.5, 0.2, 0.1])
    kept = floor.likeliest(scores, given, 0)
    assert kept == [2, 1, 3, 5, 6, 7]
    # Another place makes another answer of the same card.
    given["action_location"][0, 0] = 4
    assert floor.likeliest(scores, given, 0)[:3] == [2, 1, 3]
    assert 0 in floor.likeliest(scores, given, 0)


def test_a_forced_answer_is_one_of_the_second_to_sixth_likeliest_and_the_same_every_time():
    count = 3_000
    cards = [[5, 6, 5, 7, 8, 9, 10, 11]] * count
    given = arrays([IDLE] * count, [0] * count, cards)
    scores = np.tile(np.array([1.0, 3.0, 4.0, 2.0, 1.5, 0.5, 0.2, 0.1]), (count, 1))
    seeds = [11 * seed for seed in range(count)]
    rows = np.arange(count)
    told = floor.forced(scores, given, rows, seeds)
    assert told == floor.forced(scores, given, rows, seeds)
    # The first choice is 2, its copy 0; the next five distinct are 1, 3, 4, 5, 6.
    drawn = list(told.values())
    assert set(drawn) == {1, 3, 4, 5, 6}
    for answer in (1, 3, 4, 5, 6):
        assert abs(drawn.count(answer) / count - 0.2) < 0.04
    # A decision whose answers are all one leaves the drawn answer.
    alike = arrays([IDLE], [0], [[5, 5]])
    assert floor.forced(np.array([[1.0, 2.0]]), alike, np.array([0]), [1]) == {}


def test_a_forced_answer_is_kept_with_the_chance_the_network_gave_it():
    import torch

    given = arrays([CHAIN, IDLE], [0, 0], [[0, 3], [1, 2]])
    scores = torch.tensor([[2.0, -1.0]])
    drawn = torch.tensor([0, 1])
    log_probs = torch.tensor([-0.05, -0.3])
    forced = floor.applied(drawn, log_probs, scores, np.array([0]), given, [5, 6], 1.0)
    assert forced == 1 and drawn.tolist() == [1, 1]
    expected = torch.log_softmax(scores[0], dim=-1)[1]
    assert torch.isclose(log_probs[0], expected) and log_probs[1].item() == pytest.approx(-0.3)


def _built() -> bool:
    from ygo_training.environment import library_path

    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
def test_through_the_pool_no_floor_plays_as_before_and_a_floor_forces_its_share():
    import torch

    from ygo_training.config import TrainerConfig
    from ygo_training.pool import DuelPool, sampled_games
    from ygo_training.ppo_trainer import PpoTrainer
    from ygo_training.schedules import rollout_games

    torch.set_num_threads(2)
    opponents = ["monarch", "heroes", "burn", "gladiator", "lightsworn"]
    config = TrainerConfig(workers=2, duels=2, device="cpu", seed=45, opponent_decks=opponents)
    seed = 9 * 1024
    games = rollout_games(seed, 3, [opponents[game % 5] for game in range(10)])

    def played(share: float | None):
        settings = {} if share is None else {"floor": share}
        with DuelPool(ROOT, threads=3, slots=4) as pool:
            return sampled_games(
                pool,
                trainer.model,
                "cpu",
                learner="blackwing",
                games=games,
                limit=4096,
                rollout_seed=seed,
                temperature=1.0,
                **settings,
            )

    def steps_of(trajectories):
        return [
            (step["chosen"], round(step["log_prob"], 5))
            for trajectory in trajectories
            for step in trajectory["steps"]
        ]

    with PpoTrainer(ROOT, config) as trainer:
        before, asked = played(None)
        unchanged, asked_zero = played(0.0)
        assert steps_of(unchanged) == steps_of(before)
        assert "floor_forced" not in asked and "floor_forced" not in asked_zero
        floored, asked_floor = played(0.2)
        assert asked_floor["floor_covered"] > 50
        share = asked_floor["floor_forced"] / asked_floor["floor_covered"]
        assert 0.1 < share < 0.3
        assert steps_of(floored) != steps_of(before)
        # A forced answer's chance is the network's, as a drawn answer's is: mostly unlikely.
        assert all(math.isfinite(log_prob) for _, log_prob in steps_of(floored))

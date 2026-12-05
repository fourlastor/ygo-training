"""A floor on the network's confidence, its losers counted by their chance
(`ygo_training/floor.py`, experiments/2026-12-03-floor-by-chance.md): which decisions it may
force, which answer it forces, that a forced answer is kept as a drawn one is with the weight its
transaction is learned from where it loses, and how the loss takes it (`ppo`); what an update
tells by the kind of decision (`optimization.decision_kind_metrics`, `kind_entropy`); that a run
stops on a loss or a score gone non-finite; through the pool, that a floor of 0 plays the games
it played before, and a floor plays others at its share."""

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
    # The first choice is 2, its copy 0; the next five distinct are 1, 3, 4, 5, 6, the five
    # each forced answer was drawn among.
    drawn = [answer for answer, _ in told.values()]
    assert {among for _, among in told.values()} == {5}
    assert set(drawn) == {1, 3, 4, 5, 6}
    for answer in (1, 3, 4, 5, 6):
        assert abs(drawn.count(answer) / count - 0.2) < 0.04
    # A decision whose answers are all one leaves the drawn answer.
    alike = arrays([IDLE], [0], [[5, 5]])
    assert floor.forced(np.array([[1.0, 2.0]]), alike, np.array([0]), [1]) == {}


def test_a_forced_answer_is_kept_with_the_chance_the_network_gave_it_and_its_weight():
    import torch

    given = arrays([CHAIN, IDLE], [0, 0], [[0, 3], [1, 2]])
    scores = torch.tensor([[2.0, -1.0]])
    drawn = torch.tensor([0, 1])
    log_probs = torch.tensor([-0.05, -0.3])
    kept = floor.applied(drawn, log_probs, scores, np.array([0]), given, [5, 6], 1.0, 0.03)
    assert list(kept) == [0] and drawn.tolist() == [1, 1]
    expected = torch.log_softmax(scores[0], dim=-1)[1]
    assert torch.isclose(log_probs[0], expected) and log_probs[1].item() == pytest.approx(-0.3)
    chance, weight = kept[0]
    assert chance == pytest.approx(math.exp(float(expected)))
    # Drawn among one answer: played at 0.97 of its chance and 0.03 besides.
    assert weight == pytest.approx(chance / (0.97 * chance + 0.03))


def test_a_losers_weight_is_its_chance_over_the_chance_it_was_played_with_at_most_one():
    # An answer the network gives 1 in 1,000, forced at 3% among five: played at
    # 0.97 x 0.001 + 0.03 / 5, so learned from at a seventh of a drawn answer's weight.
    assert floor.weight(0.001, 0.03, 5) == pytest.approx(0.001 / (0.00097 + 0.006))
    assert floor.weight(0.001, 0.01, 5) == pytest.approx(0.001 / (0.00099 + 0.002))
    # An answer likelier than one in `among` would weigh over 1: it weighs 1.
    assert floor.weight(0.3, 0.03, 5) == 1.0
    assert floor.weight(0.0, 0.03, 5) == 0.0


def _joint(advantages, old, forced=None, weights=None):
    """The joint PPO loss of transactions of one decision each, all at the same scores, of
    the given advantages and old chances; nothing but the policy's term counted."""
    import torch

    from ygo_training.ppo import PpoConfig, joint_ppo_loss_components

    count = len(advantages)
    logits = torch.zeros(count, 2)
    return joint_ppo_loss_components(
        logits,
        torch.zeros(count, dtype=torch.long),
        torch.tensor(old),
        torch.arange(count),
        torch.arange(count),
        torch.tensor(advantages),
        torch.zeros(count),
        torch.zeros(count),
        PpoConfig(entropy_coefficient=0.0, value_coefficient=0.0),
        forced=None if forced is None else torch.tensor(forced),
        forced_weights=None if weights is None else torch.tensor(weights),
    )


def test_a_forced_transaction_that_wins_is_learned_from_as_the_recipe_learns_from_it():
    import torch

    # Each answer has a chance of one half now; drawn at 0.5, 0.1 and 0.01.
    old = [math.log(0.5), math.log(0.1), math.log(0.01)]
    recipe = _joint([1.0, 0.5, 2.0], old)
    floored = _joint([1.0, 0.5, 2.0], old, [True, True, False], [0.2, 0.4, 1.0])
    assert torch.equal(floored["policy"], recipe["policy"])
    assert floored["floor_lost"].item() == 0 and floored["floor_dual_clipped"].item() == 0


def test_a_forced_transaction_that_loses_is_weighted_and_held_by_the_dual_clip():
    # Ratios of 1 (drawn at a half), 2.5 (at 0.2) and 50 (at 0.01): the last past the bound
    # of three times its advantage, which holds it.
    old = [math.log(0.5), math.log(0.2), math.log(0.01)]
    advantages = [-1.0, -0.5, -2.0]
    recipe = _joint(advantages, old)
    # The recipe's own terms: the ratio times the advantage, unbounded from below.
    assert recipe["policy"].item() == pytest.approx(-(-1.0 - 1.25 - 100.0) / 3)
    floored = _joint(advantages, old, [True, True, True], [0.2, 0.4, 0.5])
    assert floored["policy"].item() == pytest.approx(
        -(0.2 * -1.0 + 0.4 * -1.25 + 0.5 * (3 * -2.0)) / 3
    )
    assert floored["floor_lost"].item() == 3
    assert floored["floor_weight_sum"].item() == pytest.approx(1.1)
    assert floored["floor_dual_clipped"].item() == 1
    # A transaction the floor did not force keeps the recipe's term, its ratio of 50 too.
    mixed = _joint(advantages, old, [True, True, False], [0.2, 0.4, 0.0])
    assert mixed["policy"].item() == pytest.approx(-(0.2 * -1.0 + 0.4 * -1.25 - 100.0) / 3)
    assert mixed["floor_lost"].item() == 2 and mixed["floor_dual_clipped"].item() == 0


def test_a_loss_gone_non_finite_stops_the_update_before_its_checkpoint(monkeypatch):
    import torch

    from tests.views import SHOWN, step
    from ygo_training.config import TrainerConfig
    from ygo_training.model import PolicyValueNet
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.rewards import OutcomeRewardModel

    torch.manual_seed(0)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    optimizer = PpoOptimizer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-3),
        TrainerConfig(ppo_epochs=1, minibatch=64),
        OutcomeRewardModel(),
        "cpu",
    )
    optimizer.kept = SHOWN
    game = {
        "terminal": True,
        "learner_player": 0,
        "winner": 0,
        "steps": [step(chosen=index % 2) for index in range(4)],
    }
    assert math.isfinite(optimizer.update([game])["gradient_norm"])
    # The value head's answers gone NaN: the scores are finite, the loss is not.
    attached = next(model.parameters()).sum() * 0.0

    def forward_steps(_model, chunk):
        return (
            torch.zeros(len(chunk), 2) + attached,
            torch.full((len(chunk),), float("nan")) + attached,
        )

    monkeypatch.setattr(optimizer, "forward_steps", forward_steps)
    with pytest.raises(FloatingPointError, match="non-finite"):
        optimizer.update([game])


def test_the_transactions_trained_on_are_told_by_the_kind_of_their_first_decision():
    from ygo_training.optimization import PreparedSample, decision_kind_metrics

    def sample(prompt: str, answer: str = "Activate", **fields) -> PreparedSample:
        return PreparedSample({"prompt_type": prompt, "action_kind": answer, **fields}, 0.0, 0.0)

    samples = [
        sample("Idle"),
        sample("SelectCards", "Cards"),
        sample("Chain", floor_chance=0.1, floor_weight=0.4),
        sample("Chain", "Pass"),
        sample("Chain", "Pass", floor_chance=0.3, floor_weight=1.0),
        sample("YesNo", "Yes", floor_chance=0.2, floor_weight=0.5),
        sample("Position", "PositionFaceUpAttack"),
    ]
    # The second sample is a later decision of the first one's transaction.
    roots = [0, 2, 3, 4, 5, 6]
    advantages = [0.5, -1.0, 0.2, 2.0, -0.5, 1.0]
    told = decision_kind_metrics(samples, roots, advantages, floor=True)
    assert told["kind_idle_decisions"] == 1 and told["kind_chain_decisions"] == 3
    assert told["kind_battle_decisions"] == 0 and told["kind_yes_no_decisions"] == 1
    assert told["floor_chain_trained"] == 2 and told["floor_chain_lost"] == 1
    assert told["floor_chain_weight_sum"] == pytest.approx(0.4)
    # A loser counts at its weight in the push, a winner whole.
    assert told["floor_chain_advantage"] == pytest.approx(1.0)
    assert told["floor_chain_push"] == pytest.approx(0.4 * -1.0 + 2.0)
    assert told["floor_chain_chance_sum"] == pytest.approx(0.4)
    assert told["floor_chain_activations"] == 1
    assert told["floor_yes_no_push"] == pytest.approx(-0.25)
    assert told["floor_idle_trained"] == 0 and told["floor_battle_push"] == 0
    # Without a floor only the kinds are told.
    plain = decision_kind_metrics(samples, roots, advantages, floor=False)
    assert set(plain) == {
        f"kind_{name}_decisions" for name in ("idle", "battle", "chain", "yes_no")
    }


def test_the_entropy_by_kind_is_of_each_transactions_first_decision():
    import torch

    from ygo_training.optimization import kind_entropy

    steps = [
        {"_transaction_key": "a", "prompt_type": "Idle"},
        {"_transaction_key": "a", "prompt_type": "SelectCards"},
        {"_transaction_key": "b", "prompt_type": "Chain"},
        {"_transaction_key": "c", "prompt_type": "Chain"},
        {"_transaction_key": "d", "prompt_type": "Position"},
    ]
    gone = float("-inf")
    logits = torch.tensor(
        [
            [0.0, 0.0, gone],
            [5.0, 0.0, 0.0],
            [0.0, gone, gone],
            [math.log(3.0), 0.0, gone],
            [0.0, 0.0, 0.0],
        ]
    )
    told = kind_entropy(steps, logits, 1.0)
    assert set(told) == {"idle", "chain"}
    assert told["idle"][1] == 1 and told["idle"][0].item() == pytest.approx(math.log(2.0))
    # A single answer has none; chances of three quarters and a quarter, this.
    quarter = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    assert told["chain"][1] == 2 and told["chain"][0].item() == pytest.approx(quarter)
    # At the rollouts' temperature: at 2 the chances are flatter.
    assert kind_entropy(steps, logits, 2.0)["chain"][0].item() > quarter


def test_an_update_tells_its_transactions_by_kind_and_a_floors_add_up_to_its_totals():
    import torch

    from tests.views import SHOWN, step
    from ygo_training.config import TrainerConfig
    from ygo_training.model import PolicyValueNet
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.rewards import OutcomeRewardModel

    torch.manual_seed(0)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    optimizer = PpoOptimizer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-3),
        TrainerConfig(ppo_epochs=1, minibatch=64, floor=0.03),
        OutcomeRewardModel(),
        "cpu",
    )
    optimizer.kept = SHOWN
    kinds = [
        ("Idle", "Activate"),
        ("Chain", "Activate"),
        ("Chain", "Pass"),
        ("YesNo", "Yes"),
        ("Battle", "Attack"),
        ("SelectCards", "Cards"),
    ]
    steps = []
    for index, (prompt, answer) in enumerate(kinds * 2):
        fields = {"prompt_type": prompt, "action_kind": answer}
        if index in (1, 3, 7):
            fields |= {"floor_chance": 0.1, "floor_weight": 0.5}
        steps.append(step(chosen=index % 2, **fields))
    game = {"terminal": True, "learner_player": 0, "winner": 0, "steps": steps}
    told = optimizer.update([game])
    assert told["kind_chain_decisions"] == 4 and told["kind_idle_decisions"] == 2
    assert told["kind_battle_decisions"] == 2 and told["kind_yes_no_decisions"] == 2
    names = ("idle", "battle", "chain", "yes_no")
    assert sum(told[f"floor_{name}_trained"] for name in names) == told["floor_trained"] == 3
    assert sum(told[f"floor_{name}_lost"] for name in names) == told["floor_lost"]
    assert told["floor_chain_trained"] == 2 and told["floor_chain_activations"] == 2
    for name in names:
        # Decisions of two answers: an entropy over zero, at most that of an even pair.
        assert 0.0 < told[f"kind_{name}_entropy"] <= math.log(2.0) + 1e-6


def test_a_score_gone_non_finite_stops_the_draw():
    import torch

    from ygo_training.pool import _drawn_from_finite

    _drawn_from_finite(torch.tensor([-0.1, -2.3]))
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(FloatingPointError, match="not finite"):
            _drawn_from_finite(torch.tensor([-0.1, bad]))


def _built() -> bool:
    from ygo_training.environment import library_path

    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
def test_through_the_pool_no_floor_plays_as_before_and_a_floor_forces_its_share(monkeypatch):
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
        # Each forced answer is kept with that chance and its weight where it loses, at most 1;
        # no other step has them.
        kept = [s for t in floored for s in t["steps"] if "floor_weight" in s]
        assert len(kept) == asked_floor["floor_forced"]
        for kept_step in kept:
            assert kept_step["floor_chance"] == pytest.approx(
                math.exp(kept_step["log_prob"]), rel=1e-4
            )
            assert 0.0 < kept_step["floor_weight"] <= 1.0
        assert not any("floor_weight" in s for t in before for s in t["steps"])

        # Scores gone NaN stop the games: PyTorch's check of the distribution the chance is read
        # from first, and where it is not made, the pool's own.
        from ygo_training import apart

        answered = apart.answered

        def broken(model, given, device):
            logits, values = answered(model, given, device)
            return torch.full_like(logits, float("nan")), values

        monkeypatch.setattr(apart, "answered", broken)
        with pytest.raises((ValueError, FloatingPointError)):
            played(None)
        torch.distributions.Distribution.set_default_validate_args(False)
        try:
            with pytest.raises(FloatingPointError, match="not finite"):
                played(None)
        finally:
            torch.distributions.Distribution.set_default_validate_args(True)

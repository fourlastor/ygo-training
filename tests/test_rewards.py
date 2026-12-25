import pytest

from ygo_training.rewards import OutcomeRewardModel, terminal_outcome_reward


def test_terminal_rewards_depend_only_on_outcome():
    assert terminal_outcome_reward(None, 0) == -0.5
    assert terminal_outcome_reward(1, 0) == -1.0
    assert terminal_outcome_reward(0, 0) == 1.0
    assert OutcomeRewardModel().terminal(0, 0) == 1.0
    assert OutcomeRewardModel().cutoff() == -1.0


def test_a_margin_is_a_share_of_the_reward_and_the_same_to_both_seats():
    reward = OutcomeRewardModel(margin=0.2)
    assert reward.terminal(0, 0, [5, 2]) == pytest.approx(0.8 + 0.2 * 0.3)
    assert reward.terminal(0, 1, [5, 2]) == -reward.terminal(0, 0, [5, 2])
    # A win come by with fewer cards is worth less, and more than any loss.
    assert reward.terminal(0, 0, [2, 5]) == pytest.approx(0.8 - 0.2 * 0.3)
    assert reward.terminal(0, 0, [0, 30]) > reward.terminal(1, 0, [30, 0])
    # So many cards are the whole margin.
    assert reward.terminal(1, 1, [0, 30]) == pytest.approx(1.0)
    assert reward.terminal(None, 0, [3, 1]) == pytest.approx(-0.4 + 0.2 * 0.2)
    assert reward.cutoff() == -1.0


def test_a_margin_needs_the_cards_left_and_leaves_the_result_the_most_of_the_reward():
    assert OutcomeRewardModel().terminal(1, 0, [9, 1]) == -1.0
    with pytest.raises(ValueError, match="cards each player had left"):
        OutcomeRewardModel(margin=0.2).terminal(0, 0)
    for share in (-0.1, 0.5):
        with pytest.raises(ValueError, match="under a half"):
            OutcomeRewardModel(margin=share)

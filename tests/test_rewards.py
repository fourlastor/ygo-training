import pytest

from ygo_training.rewards import OutcomeRewardModel, reserve_of, terminal_outcome_reward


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


# Three turns ended: seat 0's with four cards in hand and two more on the field against five, seat
# 1's with one and no field against six, seat 0's empty-handed and four cards behind.
ENDS = [(0, [4, 5], [6, 5]), (1, [4, 1], [6, 1]), (0, [0, 2], [0, 4])]


def test_a_reserve_is_the_mean_of_a_seats_own_turns_up_to_its_cards():
    # Of the hand: 4 counts as 3, a whole one, and none the opposite.
    assert reserve_of(ENDS, 0, "hand", 3) == pytest.approx(0.0)
    assert reserve_of(ENDS, 1, "hand", 3) == pytest.approx(2 / 3 - 1)
    # Of the lead: one ahead of three, then four behind, no more than three.
    assert reserve_of(ENDS, 0, "lead", 3) == pytest.approx((1 / 3 - 1) / 2)
    assert reserve_of(ENDS, 1, "lead", 3) == pytest.approx(-1.0)
    # More cards than so many are no better, nor is a longer duel of as many a turn.
    assert reserve_of([(0, [9, 0], [9, 0])], 0, "hand", 3) == 1.0
    assert reserve_of([(0, [2, 0], [2, 0])] * 9, 0, "hand", 3) == pytest.approx(1 / 3)
    # A seat that ended no turn has none.
    assert reserve_of(ENDS[:1], 1, "hand", 3) == 0.0


def test_a_reserve_is_a_share_of_the_reward_and_no_reserve_is_worth_a_result():
    reward = OutcomeRewardModel(reserve=0.2)
    assert reward.terminal(0, 0, None, ENDS) == pytest.approx(0.8)
    assert reward.terminal(0, 1, None, ENDS) == pytest.approx(-0.8 - 0.2 / 3)
    full, none = [(0, [9, 9], [9, 9])], [(0, [0, 9], [0, 9])]
    assert reward.terminal(0, 0, None, none) > reward.terminal(1, 0, None, full)
    assert reward.terminal(None, 0, None, full) == pytest.approx(-0.4 + 0.2)
    assert reward.cutoff() == -1.0
    both = OutcomeRewardModel(margin=0.1, reserve=0.2, of="lead")
    assert both.terminal(0, 0, [5, 2], full) == pytest.approx(0.7 + 0.1 * 0.3)
    with pytest.raises(ValueError, match="as each turn left them"):
        reward.terminal(0, 0, [5, 2])
    for wrong in ({"reserve": -0.1}, {"reserve": 0.5}, {"margin": 0.3, "reserve": 0.2}):
        with pytest.raises(ValueError, match="under a half"):
            OutcomeRewardModel(**wrong)
    for wrong in ({"of": "deck"}, {"cards": 0}):
        with pytest.raises(ValueError, match="of the hand or of the lead"):
            OutcomeRewardModel(reserve=0.2, **wrong)

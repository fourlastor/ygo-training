"""Outcome rewards independent from rollout collection and PPO math."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

# So many cards more than the other player are the whole margin of a duel (`OutcomeRewardModel`).
MARGIN_CARDS = 10

# What a duel's reserve is made of (`OutcomeRewardModel`): the cards in the hand, or how many more
# than the other player a seat has in the hand and on the field.
RESERVES = ("hand", "lead")


def terminal_outcome_reward(winner: int | None, player: int) -> float:
    """Return the deck-agnostic duel objective from one player's perspective."""
    if winner not in (0, 1):
        return -0.5
    return 1.0 if player == winner else -1.0


# The cards a turn that ended left: whose turn it was, each player's in the hand, and in the hand
# and on the field together, tokens not among them (`TurnEnd` in crates/ygo-env/src/episode.rs).
TurnEnd = tuple[int, Sequence[int], Sequence[int]]


def reserve_of(ends: Sequence[TurnEnd], player: int, of: str, cards: int) -> float:
    """What ``player`` kept through a duel, from -1 to 1: over the ends of its own turns, the mean
    of its hand, ``cards`` of them or more a whole one and none the opposite, or of its lead in
    cards, so many or more ahead a whole one and so many behind the opposite. A seat that ended no
    turn has neither."""
    own = [(hands, held) for whose, hands, held in ends if whose == player]
    if not own:
        return 0.0
    if of == "hand":
        kept = [2.0 * min(cards, int(hands[player])) / cards - 1.0 for hands, _ in own]
    else:
        kept = [
            max(-cards, min(cards, int(held[player]) - int(held[1 - player]))) / cards
            for _, held in own
        ]
    return sum(kept) / len(kept)


class RewardModel(ABC):
    """Maps duel outcomes and progress signals to learner rewards."""

    @abstractmethod
    def terminal(
        self,
        winner: int | None,
        player: int,
        left: Sequence[int] | None = None,
        ends: Sequence[TurnEnd] | None = None,
    ) -> float:
        """Reward a terminal outcome from one player's perspective, the cards each player had
        ``left`` in the hand and on the field, and those the ``ends`` of the turns left them,
        where they are told."""

    @abstractmethod
    def cutoff(self) -> float:
        """Reward a learner-side decision-limit cutoff."""


class OutcomeRewardModel(RewardModel):
    """Optimize only duel outcomes; avoid deck-specific proxy objectives.

    With a ``margin`` that share of the objective is not the result but how it was come by, as a
    program that plays Go is taught to win by more points as well as to win: how many more cards
    than the other player a seat has left in the hand and on the field when the duel ends, a tenth
    of the margin each, up to ten (experiments/2026-12-25-what-changes-the-play.md). A card spent
    for nothing then costs something where it changes no result, and a duel all but decided still
    has something to play for. Under a half, so that no margin is worth a result.

    With a ``reserve`` that share is what a seat kept through the duel, not at its end alone
    (`reserve_of`): the mean over its own turns of its hand as the turn ended, or of its lead, up
    to ``cards`` of them (experiments/2026-12-29-a-credit-for-cards-kept.md). A mean and no sum, or
    a duel won would be drawn out for more of it; and capped, or no card would be played."""

    def __init__(self, margin: float = 0.0, reserve: float = 0.0, of: str = "hand", cards: int = 3):
        if not 0.0 <= margin < 0.5:
            raise ValueError("the margin is a share of the reward, from 0 to under a half")
        if reserve < 0.0 or not margin + reserve < 0.5:
            raise ValueError("the reserve and the margin together are under a half of the reward")
        if of not in RESERVES or cards < 1:
            raise ValueError("a reserve is of the hand or of the lead, up to a card or more")
        self.margin = float(margin)
        self.reserve = float(reserve)
        self.of = of
        self.cards = int(cards)

    def terminal(
        self,
        winner: int | None,
        player: int,
        left: Sequence[int] | None = None,
        ends: Sequence[TurnEnd] | None = None,
    ) -> float:
        reward = (1.0 - self.margin - self.reserve) * terminal_outcome_reward(winner, player)
        if self.margin > 0.0:
            if left is None:
                raise ValueError("a margin needs the cards each player had left")
            more = max(-MARGIN_CARDS, min(MARGIN_CARDS, int(left[player]) - int(left[1 - player])))
            reward += self.margin * more / MARGIN_CARDS
        if self.reserve > 0.0:
            if ends is None:
                raise ValueError("a reserve needs the cards as each turn left them")
            reward += self.reserve * reserve_of(ends, player, self.of, self.cards)
        return reward

    def cutoff(self) -> float:
        return -1.0

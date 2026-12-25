"""Outcome rewards independent from rollout collection and PPO math."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

# So many cards more than the other player are the whole margin of a duel (`OutcomeRewardModel`).
MARGIN_CARDS = 10


def terminal_outcome_reward(winner: int | None, player: int) -> float:
    """Return the deck-agnostic duel objective from one player's perspective."""
    if winner not in (0, 1):
        return -0.5
    return 1.0 if player == winner else -1.0


class RewardModel(ABC):
    """Maps duel outcomes and progress signals to learner rewards."""

    @abstractmethod
    def terminal(self, winner: int | None, player: int, left: Sequence[int] | None = None) -> float:
        """Reward a terminal outcome from one player's perspective, the cards each player had
        ``left`` in the hand and on the field where they are told."""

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
    has something to play for. Under a half, so that no margin is worth a result."""

    def __init__(self, margin: float = 0.0):
        if not 0.0 <= margin < 0.5:
            raise ValueError("the margin is a share of the reward, from 0 to under a half")
        self.margin = float(margin)

    def terminal(self, winner: int | None, player: int, left: Sequence[int] | None = None) -> float:
        outcome = terminal_outcome_reward(winner, player)
        if self.margin == 0.0:
            return outcome
        if left is None:
            raise ValueError("a margin needs the cards each player had left")
        more = max(-MARGIN_CARDS, min(MARGIN_CARDS, int(left[player]) - int(left[1 - player])))
        return (1.0 - self.margin) * outcome + self.margin * more / MARGIN_CARDS

    def cutoff(self) -> float:
        return -1.0

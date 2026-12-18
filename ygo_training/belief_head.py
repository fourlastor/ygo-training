"""A head that guesses the other player's hidden cards, in training only
(experiments/2026-12-17-kept-cards-and-belief-head.md, the arm `belief`).

From the policy network's state at a decision it gives, for each of the
other player's three groups of hidden cards (their hand, their face-down
monsters, their face-down Spells and Traps), one distribution over the
cards of the run's decks, and an entry for any other. Its targets are the
cards the decision does not show its seat, with their identities from the
duel with nothing hidden (`crates/ygo-env`'s `Setup::hidden`,
`DuelPool.hidden`): the input tells no card's order or zone, so the hidden
cards of a group are alike to the network, and each is a draw of its
group's distribution, its loss that draw's cross-entropy, summed over the
decision's hidden cards. Its gradient reaches the network at a fixed weight
(`card_head.scaled`): what it is for is to shape what the network learns of
the cards it does not see. It is never what plays: it is kept beside a
checkpoint, and nothing that plays reads it.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from .model import PolicyValueNet

# The groups of a decision's hidden cards (`HIDDEN_HAND` and on in
# crates/ygo-env), in the head's order.
GROUPS = ("hand", "monsters", "spells")
# What `DuelPool.hidden` gives, under these names in a minibatch.
TARGETS = ("hidden_code", "hidden_group")
PREFIX = "belief_"


class BeliefHead(nn.Module):
    """Of a decision's state, a distribution for each group of the other
    player's hidden cards over ``codes`` and one entry beside them for any
    other card."""

    def __init__(self, policy: PolicyValueNet, codes: list[int]):
        super().__init__()
        hidden = policy.hidden_dim
        known = sorted({int(code) for code in codes})
        # The cards it guesses among, in the order of their codes: kept with it.
        self.register_buffer("codes", torch.tensor(known, dtype=torch.int64))
        self.guess = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, len(GROUPS) * (len(known) + 1)),
        )

    @property
    def cards(self) -> int:
        """The entries of each group's distribution: the cards, and any other."""
        return int(self.codes.numel()) + 1

    def forward(self, state: Tensor) -> Tensor:
        """Each group's log-probabilities, (decisions, groups, cards)."""
        logits = self.guess(state).view(state.shape[0], len(GROUPS), self.cards)
        return torch.log_softmax(logits.float(), dim=-1)

    def entries(self, code: Tensor) -> Tensor:
        """Where each code is among the head's cards; the last entry for any
        other card."""
        place = torch.searchsorted(self.codes, code.clamp(min=0))
        found = place < self.codes.numel()
        known = found & (self.codes[place.clamp(max=self.codes.numel() - 1)] == code)
        return torch.where(known, place, torch.full_like(place, self.codes.numel()))


def belief_loss(
    head: BeliefHead, state: Tensor, targets: dict[str, Tensor]
) -> tuple[Tensor, dict[str, float]]:
    """The head's loss: of each decision, the cross-entropy of each hidden
    card under its group's distribution, summed over the decision's hidden
    cards; the mean over the decisions. With what it came to: the
    cross-entropy for each hidden card of each group, and the hidden cards a
    decision."""
    code = targets["hidden_code"].to(state.device)
    group = targets["hidden_group"].to(state.device)
    told = group > 0
    guessed = head(state)
    # Each hidden card's group's row, and its entry in it.
    rows = guessed.gather(1, (group.clamp(min=1) - 1).unsqueeze(-1).expand(-1, -1, head.cards))
    picked = rows.gather(2, head.entries(code).unsqueeze(-1)).squeeze(-1)
    losses = torch.where(told, -picked, torch.zeros_like(picked))
    total = losses.sum(dim=1).mean()
    parts: dict[str, float] = {"belief_head_cards": float(told.sum()) / max(int(code.shape[0]), 1)}
    for index, name in enumerate(GROUPS, start=1):
        mine = group == index
        if bool(mine.any()):
            parts[f"belief_head_{name}_loss"] = float(losses[mine].mean().detach())
    return total, parts


def targets_of(batch: dict[str, Any]) -> dict[str, Tensor] | None:
    """The hidden cards a minibatch carries beside the model's input, if any."""
    if f"{PREFIX}hidden_code" not in batch:
        return None
    return {name: batch[f"{PREFIX}{name}"] for name in TARGETS}

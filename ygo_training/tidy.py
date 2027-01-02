"""Of two answers the one that wastes less, told by what each leaves as the turn ends (`train
--tidy-share`; experiments/2026-12-30-a-correction-for-waste.md).

At a share of the first decisions of the transactions of the seats the learner plays and is trained
on, of the four kinds a search judges and with two answers or more, the decision is saved in its own
duel (`pool.DuelPool.save`) and its likeliest answers are each played on to the end of the turn, both
seats at their first choices. An answer wastes less than another where it leaves the same table and
Life Points and something more: a card, damage, one of the other player's cards gone, the duel won
(`End::stands` in crates/ygo-env/src/board.rs, the rule by which a network that looks ahead takes the
tidier of two answers). Where an answer the network is not already sure to leave aside is found to
waste something, the two are played again in other worlds, what the seat cannot see dealt again: the
pair is sure only where the one leaves more in every world, or, where a run asks for less (`train
--tidy-apart`, experiments/2027-01-01-waste-in-most-worlds.md), in all but so many and less in none.
What a card is worth later no table
tells (one wanted in the Graveyard, a field better empty): so the pair is let go where the network's
value, read as each play's next turn begins, stands lower on the whole for the answer that leaves
more. Then the duel goes on by the answer it drew: its own play and its reward are those of a duel
with no checks.

At a share of its own the first card of a pick is checked in the same way, an effect's target or a
card taken from a Deck (`train --tidy-picks`; experiments/2027-01-02-the-right-card-taught.md): not
one that offers a card the seat cannot see, whose place a world dealt there would take from it.

The update (`tidy_term`): minus the logarithm of the chance the network would give the better
answer of the two were there no others. It is nearly nought once that is so, and it moves no other
answer. A play that leaves more is taught as well where it spends a card as where it keeps one.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import Any

from .branches import WORLD_DRAWS, _mixed

# The answers of a decision played on, at most, and the other worlds a pair is played again in.
MOST = 4
WORLDS = 4
# A pair of which the network gives the better answer so much already, of the two, is not taught.
SETTLED = 0.9
# How an end of a turn stands to another of the same turn (`pool.DuelPool.stands`).
SAME, BETTER, WORSE, APART = range(4)
# A question that asks for cards, and the answer that takes one, as the input numbers them.
PICKS, PICK = 7, 21


def pick_seen(arrays: dict[str, Any], row: int) -> bool:
    """Whether the seat that is asked for a card at ``row`` of a round's ``arrays`` sees each of
    those it is offered."""
    offered = arrays["action_mask"][row].astype(bool) & (arrays["action_kind"][row] == PICK)
    if "action_place" not in arrays:
        return bool(offered.any() and (arrays["action_card"][row][offered] != 0).all())
    # An answer's card named by its row among the decision's cards, from 1; 0 is none of them.
    places = arrays["action_place"][row][offered]
    return bool(
        offered.any() and (places != 0).all() and (arrays["state_card"][row][places - 1] != 0).all()
    )


def world_of(root: int, world: int) -> int:
    """The seed of the ``world``-th other world, from 1, of the decision whose own draw is seeded
    by ``root``."""
    return _mixed(_mixed(int(root) ^ WORLD_DRAWS) + int(world)) & 0x7FFF_FFFF_FFFF_FFFF


class Check:
    """The check of one decision: ``answers`` to play on, the likeliest first, with the logarithm
    of the ``chances`` the network gives them, for the seat ``player``, its worlds seeded by
    ``root``; ``stands(one, other, player)`` tells how one end of a turn stands to another. In
    ``apart`` of its worlds the better answer may leave something else, and in none less.
    `next` names the next play, and `told` what it came to; once there is none, ``pair`` is the
    better answer and the worse one, or None, and ``came_to`` why."""

    def __init__(
        self,
        answers: list[int],
        chances: list[float],
        player: int,
        root: int,
        worlds: int,
        stands: Callable[[Any, Any, int], int],
        apart: int = 0,
    ) -> None:
        self.answers, self.chances = answers, chances
        self.player, self.root, self.worlds = player, root, worlds
        self.stands = stands
        self.apart = apart
        self.plays: deque[tuple[int, int]] = deque((place, 0) for place in range(len(answers)))
        self.under: tuple[int, int] | None = None
        # How the turn ended and what the value was, by the answer's place and the world.
        self.ends: dict[tuple[int, int], Any] = {}
        self.values: dict[tuple[int, int], float | None] = {}
        self.found: tuple[int, int] | None = None
        self.pair: tuple[int, int] | None = None
        self.came_to = "alike"
        self.played = 0

    def next(self) -> tuple[int, int | None] | None:
        """The next answer to play on and the seed of the world to deal first, None for the
        duel's own; None once there is nothing more to play."""
        if not self.plays:
            return None
        self.under = self.plays.popleft()
        self.played += 1
        place, world = self.under
        return self.answers[place], world_of(self.root, world) if world else None

    def told(self, end: Any, value: float | None) -> None:
        """How the turn ``end``ed in the play under way, None where the play stopped before it
        did, and the network's ``value`` for the seat at the first decision after."""
        assert self.under is not None
        _, world = self.under
        self.ends[self.under], self.values[self.under] = end, value
        self.under = None
        if self.plays:
            return
        if world == 0:
            self.found = self._wasteful()
            if self.found is None:
                return
        else:
            assert self.found is not None
            stood = self._stood(*self.found, world)
            self.apart -= stood != BETTER
            if stood == WORSE or self.apart < 0:
                self.came_to = "one world"
                return
        if world < self.worlds:
            self.plays.extend((place, world + 1) for place in self.found)
            return
        better, worse = self.found
        if self._lead(better, worse) < 0.0:
            self.came_to = "behind"
            return
        self.came_to, self.pair = "sure", (self.answers[better], self.answers[worse])

    def _stood(self, one: int, other: int, world: int) -> int:
        ends = self.ends.get((one, world)), self.ends.get((other, world))
        return APART if None in ends else self.stands(*ends, self.player)

    def _wasteful(self) -> tuple[int, int] | None:
        """Of the answers played, one that another leaves more than, the likeliest there is, and
        the likeliest of those that leave the most: none where the network is `SETTLED` on it."""
        places = range(len(self.answers))
        more = {
            (one, other)
            for one in places
            for other in places
            if one != other and self._stood(one, other, 0) == BETTER
        }
        pairs = [
            (self.chances[worse], self.chances[better], better, worse)
            for better, worse in more
            if not any((above, better) in more for above in places)
        ]
        open_ = [pair for pair in pairs if pair[1] - pair[0] < math.log(SETTLED / (1.0 - SETTLED))]
        if not open_:
            self.came_to = "settled" if pairs else "alike"
            return None
        _, _, better, worse = max(open_)
        return better, worse

    def _lead(self, better: int, worse: int) -> float:
        """The mean lead of the better answer's value over the worse one's, over the worlds both
        were read in."""
        gaps = [
            self.values[better, world] - self.values[worse, world]  # type: ignore[operator]
            for world in range(self.worlds + 1)
            if self.values[better, world] is not None and self.values[worse, world] is not None
        ]
        return sum(gaps) / len(gaps) if gaps else 0.0


def tidy_term(
    logits: Any, steps: list[dict[str, Any]], temperature: float
) -> tuple[Any, dict[str, Any]] | None:
    """The term of a minibatch's sure pairs (a step's ``tidied``, its better answer and its worse),
    summed: minus the logarithm of the better one's chance of the two; and how many there were,
    and that chance summed. None where there are none."""
    import torch

    found = [(row, *step["tidied"]) for row, step in enumerate(steps) if "tidied" in step]
    if not found:
        return None
    rows, better, worse = torch.tensor(found, dtype=torch.long, device=logits.device).unbind(1)
    gaps = (logits[rows, better] - logits[rows, worse]) / temperature
    return (
        torch.nn.functional.softplus(-gaps).sum(),
        {
            "tidy_pairs": float(len(found)),
            "tidy_chance": torch.sigmoid(gaps.detach()).sum(),
        },
    )

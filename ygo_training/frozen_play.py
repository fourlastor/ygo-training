"""A distillation's duels played by the networks their decisions are held to
(`train --frozen-play`), in place of the student.

At a decision of a duel the run distils, the network the decision is held to
gives the answer played: the teacher of the deck the seat plays
(`TrainerConfig.distill_teachers`), or else the network the duel is held to
(the reference, or the second where the duel is between two of its decks), as
`optimization.PpoOptimizer` holds the decision (`_held_to`, `_taught_seats`).
It answers at its first choice (``first``) or draws its answer at the run's
temperature by the decision's own seed (``drawn``), as the student would draw
it there. The student is still asked at every decision: its chance of the
answer played and its value are kept, as a run keeps them, and every decision
is learned from as the run's are. A duel the run does not distil, and a
decision a held checkpoint answers, are played as before.

So the duels follow from the frozen networks and the deals alone, as a record
of the teachers' games would hold them: whether a student taught on such duels
keeps as much of its teachers' gains as one taught on its own was set to be
read on 2026-12-01 (experiments/2026-12-01-teacher-driven-distillation.md).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

# How the networks a distillation's decisions are held to answer, where they play.
PLAYS = ("first", "drawn")


@contextmanager
def on_card(network: torch.nn.Module, device: Any) -> Iterator[None]:
    """``network`` on ``device`` while it answers, where it is kept off it (a
    run's teachers past `TrainerConfig.resident_teachers`); given back after, to
    where it was. A module's move changes its parameters in place, so where it
    was is read before it moves."""
    first = next(network.parameters(), None)
    home = None if first is None else first.device
    kept = home is not None and home != torch.device(device)
    if kept:
        network.to(device)
    try:
        yield
    finally:
        if kept:
            network.to(home)


@dataclass(frozen=True)
class FrozenPlay:
    """The frozen networks of a distillation and the decks held to each: who
    answers a decision of a duel the run distils, and how."""

    how: str
    reference: torch.nn.Module
    decks: frozenset[str]
    second: torch.nn.Module | None = None
    second_decks: frozenset[str] = frozenset()
    teachers: tuple[torch.nn.Module, ...] = ()
    teacher_decks: tuple[frozenset[str], ...] = ()

    def __post_init__(self) -> None:
        if self.how not in PLAYS:
            raise ValueError(f"frozen networks play by one of {PLAYS}, not {self.how!r}")
        if len(self.teachers) != len(self.teacher_decks):
            raise ValueError("a teacher for each set of decks it teaches")

    @classmethod
    def of(
        cls,
        how: str,
        reference: torch.nn.Module,
        decks: list[str],
        second: torch.nn.Module | None = None,
        second_decks: list[str] | None = None,
        teachers: list[torch.nn.Module] | None = None,
        teacher_decks: list[list[str]] | None = None,
    ) -> FrozenPlay:
        """A run's frozen networks as its config names their decks."""
        return cls(
            how=how,
            reference=reference,
            decks=frozenset(decks),
            second=second,
            second_decks=frozenset(second_decks or ()),
            teachers=tuple(teachers or ()),
            teacher_decks=tuple(frozenset(taught) for taught in teacher_decks or ()),
        )

    def held_to(self, learner: str, opponent: str, learner_player: int, player: int) -> int | None:
        """The frozen network a decision of ``player``'s seat is held to, by its
        place among them as the optimizer counts them: 0 the reference, 1 the
        second, 2 and on the teachers; none in a duel the run does not distil."""
        if (
            self.second is not None
            and learner in self.second_decks
            and opponent in self.second_decks
        ):
            duel = 1
        elif learner in self.decks and opponent in self.decks:
            duel = 0
        else:
            return None
        deck = learner if player == learner_player else opponent
        for index, taught in enumerate(self.teacher_decks):
            if deck in taught:
                return 2 + index
        return duel

    def network(self, index: int) -> torch.nn.Module:
        """The frozen network of a place among them, as `held_to` gives it."""
        if index == 0:
            return self.reference
        if index == 1:
            assert self.second is not None
            return self.second
        return self.teachers[index - 2]

    def groups(
        self, games: list[dict[str, Any]], players: list[int], learner: str
    ) -> dict[int, np.ndarray]:
        """The decisions of a round, each of ``games`` and asked by the seat of
        ``players``, by the frozen network they are held to: their places in
        the round, those held to none left out."""
        found: dict[int, list[int]] = defaultdict(list)
        for place, (game, player) in enumerate(zip(games, players, strict=True)):
            index = self.held_to(
                str(game.get("learner", learner)),
                str(game["opponent"]),
                int(game["learner_player"]),
                int(player),
            )
            if index is not None:
                found[index].append(place)
        return {
            index: np.asarray(places, dtype=np.int64) for index, places in sorted(found.items())
        }


def kept_chances(
    drawn: torch.Tensor,
    log_probs: torch.Tensor,
    scores: torch.Tensor,
    places: np.ndarray,
    played: torch.Tensor,
    temperature: float,
) -> None:
    """The answers ``played`` by the frozen networks at ``places`` of a round,
    in place of the student's own draws, and the student's chance of each kept
    beside it from its ``scores`` there (at those places, in that order), as a
    drawn answer's is kept. In place, on the processor."""
    if not len(places):
        return
    at = torch.from_numpy(places)
    drawn[at] = played.to(drawn.dtype)
    chances = torch.log_softmax(scores.float() / temperature, dim=-1)
    taken = chances[torch.arange(len(places)), played.long()]
    log_probs[at] = taken.to(log_probs.dtype)

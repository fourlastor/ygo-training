"""A distillation's duels recorded once by the networks their decisions are held to
(`tools/distill_record.py`), and played again from the record (`train --distill-record`).

Each decision of a recorded duel is answered as it was recorded, and keeps beside its
step the scores its network gave the decision's answers (``frozen_scores``): what the
update holds the decision to, in place of asking that network
(`optimization.PpoOptimizer._frozen_answers`). The student is asked at every decision all
the same, its chance of the answer played and its value kept, as in `frozen_play`. A duel
counts only where it ends with the digest it was recorded with, after as many decisions:
another engine, other scripts, cards or pilots play other duels.

A joined record (`tools/distill_record.py join`) is a folder `joined`: `games.npz`, each
recorded game by its deal (``seed``, sorted) with its digest, its decisions and where they
start; and `answers.npy`, `widths.npy` and `scores.npy`, every decision's answer, how many
answers it offered and their scores, read from the disk as they are asked for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# The folder of a record's games joined, by their deals.
JOINED = "joined"


class RecordError(RuntimeError):
    """A duel played again that is not the one recorded."""


@dataclass(frozen=True)
class RecordedGame:
    """A recorded game: its digest, and each decision's answer and scores."""

    seed: int
    digest: str
    answers: np.ndarray
    # Where each decision's scores start among the game's, and where the last ends.
    offsets: np.ndarray
    scores: np.ndarray

    @property
    def decisions(self) -> int:
        return len(self.answers)

    def scored(self, decision: int) -> torch.Tensor:
        """The scores the network gave the answers of the game's ``decision``-th."""
        start, end = int(self.offsets[decision]), int(self.offsets[decision + 1])
        return torch.from_numpy(np.array(self.scores[start:end], dtype=np.float32))


class DistillRecord:
    """A joined record, each game by its deal."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        joined = self.folder / JOINED
        if not (joined / "games.npz").is_file():
            raise ValueError(
                f"No joined record in {self.folder}: tools/distill_record.py join makes it"
            )
        with np.load(joined / "games.npz") as found:
            self.seeds = found["seed"]
            self.digests = found["digest"]
            self.decisions = found["decisions"]
            self.step_start = found["step_start"]
            self.score_start = found["score_start"]
        if len(self.seeds) > 1 and not bool(np.all(self.seeds[1:] > self.seeds[:-1])):
            raise ValueError(f"{joined}: the games are not in the order of their deals, once each")
        self.answers = np.load(joined / "answers.npy", mmap_mode="r")
        self.widths = np.load(joined / "widths.npy", mmap_mode="r")
        self.scores = np.load(joined / "scores.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.seeds)

    def game(self, seed: int) -> RecordedGame:
        """The game recorded on the deal ``seed``."""
        at = int(np.searchsorted(self.seeds, seed))
        if at == len(self.seeds) or int(self.seeds[at]) != int(seed):
            raise RecordError(f"the record holds no game of the deal {seed}")
        start, count = int(self.step_start[at]), int(self.decisions[at])
        offsets = np.zeros(count + 1, dtype=np.int64)
        np.cumsum(self.widths[start : start + count], out=offsets[1:])
        first = int(self.score_start[at])
        return RecordedGame(
            seed=int(seed),
            digest=f"{int(self.digests[at]):016x}",
            answers=np.array(self.answers[start : start + count], dtype=np.int64),
            offsets=offsets,
            scores=self.scores[first : first + int(offsets[-1])],
        )


class RecordedPlay:
    """The networks a distillation's decisions are held to, playing its duels from a
    record (`frozen_play.FrozenPlay`'s place in the pool): every decision of a recorded
    duel answered as it was recorded, in its order."""

    how = "recorded"

    def __init__(self, record: DistillRecord) -> None:
        self.record = record
        # Each duel under way by its deal: its recorded game and its next decision.
        self.playing: dict[int, tuple[RecordedGame, int]] = {}

    def answered(
        self, games: list[dict[str, Any]], players: list[int], learner: str
    ) -> tuple[np.ndarray, torch.Tensor, list[torch.Tensor]]:
        """The decisions of a round, each of ``games`` and asked by the seat of
        ``players``: their places, every one of them, the answers recorded there, and the
        scores recorded beside each. A duel waits on one seat at a time, so a duel's
        decisions come in its order, each once."""
        del players, learner
        answers, scores = [], []
        for game in games:
            seed = int(game["seed"])
            recorded, at = self.playing.get(seed) or (self.record.game(seed), 0)
            if at >= recorded.decisions:
                raise RecordError(
                    f"the recorded game of the deal {seed} ends after {recorded.decisions} "
                    "decisions, and its duel goes on"
                )
            answers.append(int(recorded.answers[at]))
            scores.append(recorded.scored(at))
            self.playing[seed] = (recorded, at + 1)
        return (
            np.arange(len(games), dtype=np.int64),
            torch.tensor(answers, dtype=torch.long),
            scores,
        )

    def ended(self, game: dict[str, Any], digest: str, decisions: int) -> None:
        """A duel ended: it is the game recorded where it ends with its digest, after
        the decisions recorded."""
        seed = int(game["seed"])
        recorded, at = self.playing.pop(seed, None) or (self.record.game(seed), 0)
        if not (str(digest) == recorded.digest and at == decisions == recorded.decisions):
            raise RecordError(
                f"the duel of the deal {seed} ends with digest {digest} after {decisions} "
                f"decisions, where its recorded game ends with {recorded.digest} after "
                f"{recorded.decisions}: it was recorded with another engine, other scripts, "
                "cards, pilots or networks, or in seats whose cards are placed otherwise "
                "(--seat-view full)"
            )


class Unasked(torch.nn.Module):
    """A teacher a run taught from a record holds decisions to and never asks: its
    scores are the record's."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError(
            "a teacher of a recorded distillation was asked: its scores are recorded"
        )

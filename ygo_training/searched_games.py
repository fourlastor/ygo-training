"""The searched games an imitation is taught beside its teacher's own
(experiments/2026-12-19-search-taught-start.md).

A search of the teacher against itself (`tools/network_search.py play`, OUT.json) names each
game's lists, its searched seat and its deal, and each decision it searched: its place among the
game's answers (`before`), the network's first choice there, the answer the search took
(`chosen`) and how far that answer leads the first choice in the fresh worlds it was judged in
(`judged`). Its records (OUT.records.jsonl beside it) keep each game's answers, both seats', and
the digest they come to. A game is played again from its deal by those answers (the
`played` of `pool.taught_games`), and held to that digest; a game the search could not play
again to its digest has no record there and is left out.

A searched decision is a correction where the search left the first choice and its fresh worlds
hold the lead by the least lead asked or more: there the search's answer is a share of the
target (`TrainerConfig.searched_weight`), the rest the teacher's distribution, as it is at every
other decision of the searched seat. The other seat's play, the teacher's own at its first
choice, is not taught (`PpoTrainer._searched_games`). With a least lead above 1, the most a
chance can lead by, no decision is a correction: the same games, the same seat, uncorrected.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SearchedGame:
    """One searched game as an imitation plays it again: the list of its searched seat and of
    the other, the searched seat, its deal, both seats' answers in order and the digest they come
    to, and the corrections, the search's answer by its place among the answers."""

    learner: str
    opponent: str
    learner_player: int
    seed: int
    answers: tuple[int, ...]
    digest: str
    corrections: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Searched:
    """The searched games of the outputs named, those of each in their order, and how many
    were left out, with no record that comes to their digest."""

    games: tuple[SearchedGame, ...]
    paths: tuple[str, ...]
    lead: float
    unrecorded: int
    checkpoints: tuple[str, ...]

    @property
    def corrections(self) -> int:
        return sum(len(game.corrections) for game in self.games)

    def of_update(self, update: int, duels: int, passes: int = 1) -> list[SearchedGame]:
        """The games of the run's update ``update`` (from 0), ``duels`` of them an update in
        their order, gone through ``passes`` times, each time in the same order: fewer, or
        none, once they are spent. An update may end one pass and begin the next."""
        spent = len(self.games) * passes
        first, last = update * duels, min((update + 1) * duels, spent)
        return [self.games[place % len(self.games)] for place in range(first, last)]

    def described(self) -> dict[str, Any]:
        """What a run says of them."""
        return {
            "paths": list(self.paths),
            "checkpoints": list(self.checkpoints),
            "games": len(self.games),
            "corrections": self.corrections,
            "unrecorded": self.unrecorded,
            "lead": self.lead,
        }


def searched(paths: list[str], lead: float) -> Searched:
    """The searched games of each output of ``paths`` in turn. A decision is a correction where
    the search left the first choice and the lead it was judged to hold is ``lead`` or more."""
    games: list[SearchedGame] = []
    unrecorded = 0
    checkpoints = []
    for named in paths:
        path = Path(named)
        found = json.loads(path.read_text(encoding="utf8"))
        checkpoints.append(str(found.get("checkpoint")))
        records = path.with_suffix(".records.jsonl")
        rows: dict[int, dict[str, Any]] = {}
        for line in records.read_text(encoding="utf8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[int(row["index"])] = row
        corrected: dict[int, dict[int, int]] = {}
        for decision in found["decisions"]:
            judged = decision.get("judged") or {}
            if int(decision["chosen"]) == int(decision["first"]):
                continue
            if float(judged.get("lead", 0.0)) >= lead:
                corrected.setdefault(int(decision["game"]), {})[int(decision["before"])] = int(
                    decision["chosen"]
                )
        for game in sorted(found["games"], key=lambda game: int(game["index"])):
            index = int(game["index"])
            row = rows.get(index)
            if row is None:
                raise ValueError(f"{records}: no record of game {index}")
            search = row["search"]
            if search["record"] is None:
                unrecorded += 1
                continue
            answers = tuple(int(answer) for answer in search["answers"])
            corrections = corrected.get(index, {})
            for place, answer in corrections.items():
                if not 0 <= place < len(answers) or answers[place] != answer:
                    raise ValueError(
                        f"{path}: game {index}'s searched decision at {place} is not the answer "
                        "its record played there"
                    )
            games.append(
                SearchedGame(
                    learner=str(row["a"]),
                    opponent=str(row["b"]),
                    learner_player=int(row["seat"]),
                    seed=int(row["seed"]),
                    answers=answers,
                    digest=str(search["digest"]),
                    corrections=dict(sorted(corrections.items())),
                )
            )
    return Searched(
        games=tuple(games),
        paths=tuple(str(Path(named).resolve()) for named in paths),
        lead=float(lead),
        unrecorded=unrecorded,
        checkpoints=tuple(checkpoints),
    )

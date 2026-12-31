"""The games of an update: which are played, who sits where, what is told."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from .champion_records import Recordings
from .config import TrainerConfig
from .rewards import RewardModel
from .schedules import (
    TrainingSchedule,
    allocate_balanced_matchups,
    allocate_balanced_opponents,
    allocate_matchup_seats,
    allocate_other_seats,
    early_pilot_duels,
    learner_update,
    rollout_games,
    seat_pilots,
)

# Who plays an update's games, given them: the pilot, or a network that is
# imitated (its trajectories and how it was asked), or the model, drawing
# its answers (given also the rollout's seed and whether the pilot's answers
# are kept beside its own).
Played = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
Asked = Callable[[list[dict[str, Any]]], tuple[list[dict[str, Any]], dict[str, float]]]
Drawn = Callable[[list[dict[str, Any]], int, bool], tuple[list[dict[str, Any]], dict[str, float]]]
# Or the model, drawing its answers in duels kept in flight from one update
# to the next (`pool.Stream`): given what gives the games of a rollout and
# its seed, the rollout of the update, and whether the pilot's answers are
# kept beside its own.
Blocks = Callable[[int], tuple[list[dict[str, Any]], int]]
Streamed = Callable[[Blocks, int, bool], tuple[list[dict[str, Any]], dict[str, float]]]

# How the figures begin that a rollout's games tell of themselves.
TOLD_OF_GAMES = (
    "pool_", "stream_", "floor_", "frozen_", "branched_", "tidy_", "odd_", "usual_",
)  # fmt: skip


def evaluation_assignments(
    opponents: list[str], games_per_opponent: int, seed: int, seat: int | None = None
) -> list[dict[str, Any]]:
    """The games of an evaluation: against each opponent as many, the seats
    in turn or the learner's always ``seat``, each opponent on seeds of its
    own."""
    assignments: list[dict[str, Any]] = []
    for opponent_index, opponent in enumerate(opponents):
        for game in range(games_per_opponent):
            assignments.append(
                {
                    "index": len(assignments),
                    "opponent": opponent,
                    "learner_player": game % 2 if seat is None else seat,
                    "seed": seed + opponent_index * 10_000 + game,
                }
            )
    return assignments


def summed_asks(first: dict[str, float], second: dict[str, float]) -> dict[str, float]:
    """Two accounts of how an update's games were asked (``asked``), as one: each count and
    time added, the largest batch the larger of the two."""
    summed = dict(first)
    for name, value in second.items():
        if name == "max_batch":
            summed[name] = max(float(summed.get(name, 0.0)), float(value))
        else:
            summed[name] = float(summed.get(name, 0.0)) + float(value)
    return summed


class Coordinator:
    """The games of each update: which deals, which decks, who sits in the
    other seat, and what is told of them.

    It plays nothing itself: what it is given does, through the library's
    pool, and it owns no model optimization.
    """

    def __init__(
        self,
        *,
        config: TrainerConfig,
        reward_model: RewardModel,
        opponents: list[str],
        pilot_games: Played,
        learner_games: Drawn,
        teacher_games: Asked | None = None,
        learner_stream: Streamed | None = None,
        copy_records: Recordings | None = None,
        recorded_copy_games: Asked | None = None,
        past_selves: Any = None,
        searched: Any = None,
        searched_games: Any = None,
    ) -> None:
        self.config = config
        # The decks the learner plays: one, or several in equal shares.
        self.learners = config.learners
        # The decks the learner meets in rollouts, in equal shares.
        self.opponents = list(opponents)
        self.reward_model = reward_model
        self.schedule = TrainingSchedule(seed=config.seed, duels=config.duels)
        # The games of an imitation-only update that the pilot plays now
        # (``schedules.rollout_games``), or a network in the pilot's place,
        # the one imitated; and the games of every other update, with the
        # model in the learner's seat.
        self.pilot_games = pilot_games
        self.teacher_games = teacher_games
        self.learner_games = learner_games
        # Where duels are kept in flight from one update to the next, what
        # the model's updates are played with.
        self.learner_stream = learner_stream
        # The champions' recordings a copy plays its games again from, and
        # what plays them; the updates whose games are dealt from them so far.
        self.copy_records = copy_records
        self.recorded_copy_games = recorded_copy_games
        # The searched games a branch of an imitation is taught beside the
        # teacher's own (`searched_games.Searched`), so many of each update's
        # duels from the run's first update, and what plays them again.
        self.searched = searched
        self.searched_games = searched_games
        self._dealt = 0
        # The learner's past selves a share of its duels against itself meets
        # (`past_selves.PastSelves`), where the run has them.
        self.past_selves = past_selves
        # Whether an update's metrics have told the weights of the duels
        # against itself, which only the first it plays does.
        self._weights_told = False

    def set_rollout_index(self, index: int) -> None:
        self.schedule.set_rollout_index(index)

    def set_training_schedule_index(self, index: int) -> None:
        self.schedule.set_update_index(index)

    def collect(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rollout_index, rollout_seed, imitation_weight, imitation_only = self.schedule.next(
            teacher_weight=self.config.teacher_imitation_weight,
            teacher_decay_updates=self.config.teacher_imitation_decay_updates,
            warmup_updates=self.config.imitation_only_updates,
        )
        started = time.perf_counter()
        asked = {"prompts": 0.0, "batches": 0.0, "max_batch": 0.0, "inference_seconds": 0.0}
        if not imitation_only and self.learner_stream is not None:
            labels = imitation_weight > 0.0

            def blocks(index: int) -> tuple[list[dict[str, Any]], int]:
                seed = self.schedule.rollout_seed(index)
                return self._games(seed, imitation_only=False), seed

            trajectories, asked = self.learner_stream(blocks, rollout_index, labels)
        else:
            games = self._games(rollout_seed, imitation_only=imitation_only)
            if imitation_only and self.copy_records is not None:
                if self.recorded_copy_games is None:
                    raise ValueError("recordings are given and nothing plays them again")
                self._records_caught_up(self.schedule.update_index - 1, rollout_index)
                trajectories, asked = self.recorded_copy_games(self.copy_records.dealt(games))
                self._dealt += 1
            elif imitation_only and self.teacher_games is not None:
                found = (
                    []
                    if self.searched is None
                    else self.searched.of_update(
                        self.schedule.update_index - 1,
                        self.config.searched_duels,
                        self.config.searched_passes,
                    )
                )
                if found:
                    # The searched games in place of the last of the teacher's,
                    # played after them and kept with them.
                    kept = len(games) - len(found)
                    trajectories, asked = self.teacher_games(games[:kept])
                    assert self.searched_games is not None
                    more, asked_more = self.searched_games(games[kept:], found)
                    trajectories = trajectories + more
                    asked = summed_asks(asked, asked_more)
                else:
                    trajectories, asked = self.teacher_games(games)
            elif imitation_only:
                trajectories = self.pilot_games(games)
            else:
                labels = imitation_weight > 0.0
                trajectories, asked = self.learner_games(games, rollout_seed, labels)
        metrics = self._rollout_metrics(
            trajectories,
            int(asked["prompts"]),
            int(asked["batches"]),
            int(asked["max_batch"]),
            asked["inference_seconds"],
            time.perf_counter() - started,
            imitation_weight,
            self.schedule.update_index - 1,
        )
        # Where the time of the games went, beside the model's, how many
        # decisions a held checkpoint answered, how many a floor on the
        # network's confidence covered and forced (`floor.py`), how many
        # the networks a distillation holds them to played (`frozen_play.py`),
        # and the decisions branched and their answers' plays (`branches`), or
        # those checked for waste (`tidy`), or the turns played several times (`usual`).
        metrics.update(
            {
                name: value
                for name, value in asked.items()
                if name.startswith(TOLD_OF_GAMES) or name == "held_decisions"
            }
        )
        if self.past_selves is not None and not imitation_only:
            # The learner's results against its past selves, which the next
            # blocks' draws of them follow.
            self.past_selves.record(trajectories)
            metrics.update(self.past_selves.metrics(trajectories, self.schedule.update_index))
        weighted = self.config.self_play_weights is not None and not imitation_only
        if weighted and not self._weights_told:
            # The weights the duels against itself are shared out by, the same
            # for every update after: told at each, they were nearly all of a
            # run's metrics (794 KB an update at 133 decks).
            metrics["self_play_weights"] = dict(self.config.self_play_weights)
            self._weights_told = True
        return trajectories, metrics

    def _records_caught_up(self, update: int, rollout_index: int) -> None:
        """The recordings gone through as far as the copy's earlier updates
        went: where a copy goes on from where it stood, each of its updates
        before is dealt again from its own rollout's seed, one a rollout as a
        copy's are, and passed."""
        assert self.copy_records is not None
        origin = rollout_index - update
        while self._dealt < update:
            if self._dealt < self.config.imitation_only_updates:
                seed = self.schedule.rollout_seed(origin + self._dealt)
                self.copy_records.passed(self._games(seed, imitation_only=True))
            self._dealt += 1

    def _games(self, rollout_seed: int, *, imitation_only: bool) -> list[dict[str, Any]]:
        """The games of the rollout of ``rollout_seed``: which deals, which
        decks, who sits in the other seat."""
        # The deck the learner plays in each game, where it plays several,
        # and who sits in the other seat, where a network does in some.
        learner_assignments: list[str] | None = None
        other_seats: list[str] | None = None
        # Duels against itself and against a held checkpoint are of the
        # updates whose games the model plays; and against itself of those
        # a network teaches, which then plays both seats.
        taught = imitation_only and (
            self.teacher_games is not None or self.copy_records is not None
        )
        itself = self.config.self_play_duels if taught or not imitation_only else 0
        held = 0 if imitation_only else self.config.opponent_checkpoint_duels
        if itself and len(self.learners) > 1:
            # A learner of several decks against itself: any two of its
            # decks, one in each seat.
            learner_assignments, opponent_assignments, other_seats = allocate_matchup_seats(
                self.learners,
                self.opponents,
                self.config.duels,
                itself=itself,
                seed=rollout_seed ^ 0x4F50504F,
                pairs=self.config.self_play_pairs,
                weights=self.config.pair_weights,
            )
            if self.config.self_play_held and not imitation_only:
                # The same duels, the network held in the other seat of each
                # that was the learner's own: only its own seat is learnt.
                other_seats = ["checkpoint" if seat == "self" else seat for seat in other_seats]
        elif itself or held:
            opponent_assignments, other_seats = allocate_other_seats(
                allocate_balanced_opponents(
                    self.opponents,
                    self.config.duels - itself - held,
                    seed=rollout_seed ^ 0x4F50504F,
                ),
                self.config.learner_deck,
                itself=itself,
                checkpoint=held,
                seed=rollout_seed ^ 0x4F50504F,
            )
        elif len(self.learners) > 1:
            matchups = allocate_balanced_matchups(
                self.learners,
                self.opponents,
                self.config.duels,
                seed=rollout_seed ^ 0x4F50504F,
            )
            learner_assignments = [learner for learner, _ in matchups]
            opponent_assignments = [opponent for _, opponent in matchups]
        else:
            opponent_assignments = allocate_balanced_opponents(
                self.opponents,
                self.config.duels,
                seed=rollout_seed ^ 0x4F50504F,
            )
        games = rollout_games(
            rollout_seed,
            self.config.workers,
            opponent_assignments,
            learner_assignments,
            other_seats,
            stride=self.schedule.stride,
            seat=self.config.learner_seat,
        )
        if self.past_selves is not None and not imitation_only:
            # A share of the duels against itself against one of its past
            # selves, as far as the learner's updates are surely kept at the
            # update being made.
            games = self.past_selves.seated(games, rollout_seed, self.schedule.update_index)
        if self.config.early_pilots is not None and not imitation_only:
            # While the learner is young, pilots in the network's place in some of the duels
            # still against itself.
            made = learner_update(
                self.schedule.update_index,
                of=self.config.ring_of,
                place=self.config.ring_replica,
            )
            games = seat_pilots(
                games, rollout_seed, early_pilot_duels(self.config.early_pilots, made)
            )
        return games

    def _rollout_metrics(
        self,
        trajectories: list[dict[str, Any]],
        prompt_count: int,
        inference_batches: int,
        max_batch: int,
        inference_seconds: float,
        elapsed: float,
        imitation_weight: float,
        update_index: int,
    ) -> dict[str, Any]:
        finished = [item for item in trajectories if item["terminal"]]
        won = [item for item in finished if item["winner"] == item["learner_player"]]
        deckout_losses = sum(
            item["win_reason"] == 2 and item["winner"] != item["learner_player"]
            for item in finished
        )
        deckout_wins = sum(
            item["win_reason"] == 2 and item["winner"] == item["learner_player"]
            for item in finished
        )
        deckout_draws = sum(
            item["win_reason"] == 2 and item["winner"] not in (0, 1) for item in finished
        )
        rewards = [
            self.reward_model.terminal(
                trajectory["winner"],
                int(trajectory["learner_player"]),
                trajectory.get("left"),
                trajectory.get("ends"),
            )
            if trajectory["terminal"]
            else self.reward_model.cutoff()
            for trajectory in trajectories
        ]
        # What each seat had in its hand as its own turns ended.
        hands = [
            int(kept[whose])
            for trajectory in trajectories
            for whose, kept, _ in trajectory.get("ends") or ()
        ]
        metrics = {
            "duels": float(len(trajectories)),
            "hand_at_turn_end": sum(hands) / max(1, len(hands)),
            "empty_hand_at_turn_end": sum(not hand for hand in hands) / max(1, len(hands)),
            "decisions": float(prompt_count),
            "seconds": elapsed,
            "duels_per_second": len(trajectories) / max(elapsed, 1e-9),
            "decisions_per_second": prompt_count / max(elapsed, 1e-9),
            "inference_batches": float(inference_batches),
            "mean_inference_batch": (prompt_count / max(inference_batches, 1)),
            "max_inference_batch": float(max_batch),
            "inference_seconds": inference_seconds,
            "learner_finished_duels": float(len(finished)),
            "learner_win_rate": (len(won) / max(len(finished), 1)),
            "learner_deckout_losses": float(deckout_losses),
            "learner_deckout_wins": float(deckout_wins),
            "learner_deckout_draws": float(deckout_draws),
            "mean_terminal_turns": (
                sum(item["turns"] for item in finished) / max(len(finished), 1)
            ),
            "mean_learner_win_turns": (sum(item["turns"] for item in won) / max(len(won), 1)),
            "learner_total_reward": sum(rewards),
            "learner_mean_reward": (sum(rewards) / max(len(rewards), 1)),
            "rewarded_learner_duels": float(len(rewards)),
            "teacher_imitation_weight": imitation_weight,
            "training_schedule_update": float(update_index),
            # The learner's chain windows the run's levers answered, not asked.
            "chain_passed": float(sum(item.get("chain_passed", 0) for item in trajectories)),
            "chain_ordered": float(sum(item.get("chain_ordered", 0) for item in trajectories)),
        }
        opponent_counts = Counter(str(item["opponent_deck"]) for item in trajectories)
        metrics["opponent_deck_duels"] = {
            opponent: float(opponent_counts[opponent]) for opponent in sorted(opponent_counts)
        }
        # By who sat in the other seat, where a network did in some duels.
        # Against itself the learner's seat is one of its two, and says
        # nothing: what is told there is how often the seat that opens wins.
        if any("other" in item for item in trajectories):
            seated = Counter(str(item.get("other", "pilot")) for item in trajectories)
            ended_by = Counter(str(item.get("other", "pilot")) for item in finished)
            won_by = Counter(str(item.get("other", "pilot")) for item in won)
            metrics["other_seat_duels"] = {kind: float(seated[kind]) for kind in sorted(seated)}
            metrics["other_seat_win_rate"] = {
                kind: won_by[kind] / max(ended_by[kind], 1) for kind in sorted(seated)
            }
            mirrors = [item for item in finished if item.get("other") == "self"]
            if mirrors:
                metrics["self_play_first_seat_win_rate"] = sum(
                    item["winner"] == 0 for item in mirrors
                ) / len(mirrors)
                metrics["self_play_mean_turns"] = sum(item["turns"] for item in mirrors) / len(
                    mirrors
                )
        # Deck by deck, where the learner plays several.  Of the duels
        # against a pilot: in a duel against itself the learner's seat is
        # one of its two, and says nothing of the deck there.
        decks = {str(item.get("learner_deck")) for item in trajectories}
        if len(decks) > 1:

            def piloted(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
                return [item for item in items if item.get("other", "pilot") != "self"]

            played = Counter(str(item.get("learner_deck")) for item in piloted(trajectories))
            ended = Counter(str(item.get("learner_deck")) for item in piloted(finished))
            taken = Counter(str(item.get("learner_deck")) for item in piloted(won))
            metrics["learner_deck_duels"] = {deck: float(played[deck]) for deck in sorted(decks)}
            metrics["learner_deck_win_rate"] = {
                deck: taken[deck] / max(ended[deck], 1) for deck in sorted(decks)
            }
            # Against itself each duel has two of the learner's decks, one a
            # seat: the seats a deck took, and how many of them won.
            against_itself = [item for item in finished if item.get("other") == "self"]
            if against_itself:
                seats: Counter[str] = Counter()
                wins: Counter[str] = Counter()
                for item in against_itself:
                    own, other = str(item["learner_deck"]), str(item["opponent_deck"])
                    seats[own] += 1
                    seats[other] += 1
                    if item["winner"] in (0, 1):
                        wins[own if item["winner"] == item["learner_player"] else other] += 1
                metrics["self_play_deck_seats"] = {
                    deck: float(seats[deck]) for deck in sorted(seats)
                }
                metrics["self_play_deck_win_rate"] = {
                    deck: wins[deck] / seats[deck] for deck in sorted(seats)
                }
        return metrics

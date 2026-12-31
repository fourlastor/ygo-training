"""PyTorch optimization services for PPO and imitation."""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch

from . import apart, branches, copies
from .belief_head import belief_loss, targets_of
from .branches import below_floor, branch_term
from .card_head import card_loss, chosen_answers, labels_of, scaled
from .card_rows import clip_grad_norm_
from .compiled import python_headers, training_call
from .config import GAE_UNIT, TrainerConfig
from .ppo import (
    PpoConfig,
    joint_ppo_loss_components,
    open_still,
    transaction_advantages,
    transaction_upgo_advantages,
)
from .profiling import span
from .rewards import RewardModel
from .rotation import in_turns
from .schedules import (
    decayed_distill_weight,
    decayed_entropy_coefficient,
    decayed_learning_rate,
    decayed_logits_threshold,
    learner_update,
)
from .tidy import tidy_term
from .usual import cuts


class PreparedSample(NamedTuple):
    step: dict[str, Any]
    advantage: float
    return_: float
    terminal_return: float = 0.0
    cutoff: bool = False


class Thinned(NamedTuple):
    """What an epoch trains on where the surest transactions are thinned
    (`PpoOptimizer._thinned`): the samples, and how many times each of their
    transactions counts, over their mean: by its first sample one that stands
    for others left out, and ``once`` every other."""

    indices: list[int]
    counted: dict[int, float]
    once: float


class ObjectiveBatch(NamedTuple):
    """One canonical evaluation of the production optimization objective."""

    components: dict[str, torch.Tensor]
    imitation_loss: torch.Tensor | None
    imitation_count: int
    logits: torch.Tensor
    values: torch.Tensor
    steps: list[dict[str, Any]]
    # The loss of the head that learns how cards work, where there is one
    # and the minibatch has labels, and what its parts came to.
    card_loss: torch.Tensor | None = None
    card_parts: dict[str, float] | None = None
    # The divergence from the frozen reference at the minibatch's distilled
    # decisions, as it is added to the loss, and each decision's own.
    distill_loss: torch.Tensor | None = None
    distill_divergences: torch.Tensor | None = None
    # Of those, the decisions held to the second network, where there is one.
    distill_second_divergences: torch.Tensor | None = None
    # Each frozen network's own decisions' divergences, by its index: the
    # reference 0, the second 1, the teachers held to seat by seat from 2.
    distill_by_network: dict[int, torch.Tensor] | None = None
    # The loss of the head that guesses the other player's hidden cards,
    # where there is one, as its gradient reaches the network at the head's
    # weight; what its parts came to; and the network's state it read and the
    # cards it was taught, for the size of the gradient it would give the
    # network unweighted (`_belief_gradients`).
    belief_loss: torch.Tensor | None = None
    belief_parts: dict[str, float] | None = None
    belief_state: torch.Tensor | None = None
    belief_targets: dict[str, torch.Tensor] | None = None
    # How many times each transaction counts, in the order of their first
    # decisions, where the surest are thinned (`Thinned`).
    counted: list[float] | None = None


# The parameters of the three heads: all others are read by every one of them.
HEAD_PARAMETERS = ("score.", "value.", "lead.")

# What the loss tells of the floor's forced transactions under zero, summed over an update
# (`ppo.joint_ppo_loss_components`).
FLOOR_SUMS = ("floor_lost", "floor_weight_sum", "floor_dual_clipped")

# Rollout step metadata used only by ``decision_advantage_metrics``.
DIAGNOSTIC_STEP_KEYS = frozenset({"prompt_type", "action_kind"})

# (question, answer) of the rollout decisions whose credit is reported every
# update, in the duel environment's names.
DIAGNOSTIC_DECISIONS = {
    "chain_pass": ("Chain", "Pass"),
    "chain_activate": ("Chain", "Activate"),
}

# The kinds of decision a floor covers (`floor.FLOORED`), in the duel environment's names, and
# the names their metrics are told under (`decision_kind_metrics`, `kind_entropy`;
# experiments/2026-12-03-floor-by-chance.md, What is told).
DECISION_KINDS = {"Idle": "idle", "Battle": "battle", "Chain": "chain", "YesNo": "yes_no"}
# What a floor's forced transactions tell by kind, summed over an update.
FLOOR_KIND_SUMS = ("trained", "lost", "weight_sum", "advantage", "push", "chance_sum")
# What the term of the branched decisions tells, summed over an update (`branches.branch_term`).
BRANCH_SUMS = (
    "branch_term",
    "policy_ppo",
    "branch_answers",
    "branch_large",
    "branch_up",
    "branch_down",
    "branch_floored",
    "branch_push",
    "branch_push_up",
    "branch_push_down",
)
# And what the term of the pairs told apart by their waste does (`tidy.tidy_term`).
TIDY_SUMS = ("tidy_term", "tidy_pairs", "tidy_chance")


def decision_kind_metrics(
    samples: list[PreparedSample], roots: list[int], advantages: list[float], floor: bool
) -> dict[str, float]:
    """The transactions trained on by the kind of their first decision, where it is one a floor
    covers (`DECISION_KINDS`): how many (``kind_NAME_decisions``).

    With a ``floor``, of them those whose first answer it forced: how many
    (``floor_NAME_trained``); how many were under zero (``floor_NAME_lost``) and their weights
    summed (``floor_NAME_weight_sum``); their advantages summed as they are
    (``floor_NAME_advantage``) and with the losers' weighted as the loss weighs them
    (``floor_NAME_push``), over zero where the update raises them on balance; and the network's
    chances of their answers summed (``floor_NAME_chance_sum``). At chain windows, how many of
    the forced answers were activations (``floor_chain_activations``). ``roots`` are the
    transactions' first samples, ``advantages`` theirs as the loss reads them."""
    metrics: dict[str, float] = {}
    for name in DECISION_KINDS.values():
        metrics[f"kind_{name}_decisions"] = 0.0
        if floor:
            for part in FLOOR_KIND_SUMS:
                metrics[f"floor_{name}_{part}"] = 0.0
    if floor:
        metrics["floor_chain_activations"] = 0.0
    for index, advantage in zip(roots, advantages, strict=True):
        step = samples[index].step
        name = DECISION_KINDS.get(step.get("prompt_type"))
        if name is None:
            continue
        metrics[f"kind_{name}_decisions"] += 1.0
        if not floor or "floor_weight" not in step:
            continue
        metrics[f"floor_{name}_trained"] += 1.0
        metrics[f"floor_{name}_chance_sum"] += float(step["floor_chance"])
        metrics[f"floor_{name}_advantage"] += advantage
        if advantage < 0.0:
            weight = float(step["floor_weight"])
            metrics[f"floor_{name}_lost"] += 1.0
            metrics[f"floor_{name}_weight_sum"] += weight
            metrics[f"floor_{name}_push"] += weight * advantage
        else:
            metrics[f"floor_{name}_push"] += advantage
        if name == "chain" and step.get("action_kind") == "Activate":
            metrics["floor_chain_activations"] += 1.0
    return metrics


def kind_entropy(
    steps: list[dict[str, Any]],
    logits: torch.Tensor,
    temperature: float,
    counted: list[float] | None = None,
) -> dict[str, tuple[torch.Tensor, float]]:
    """The entropy of the network's chances at the first decision of each transaction among a
    minibatch's ``steps`` (whose scores are ``logits``, at the rollouts' ``temperature``) that
    is of a kind a floor covers (`DECISION_KINDS`): summed by kind where it is worked out, on
    the card, with how many. ``counted`` says how many times each transaction counts, in their
    order, where not each once (`Thinned`). Nothing is waited for."""
    places: dict[str, list[int]] = {}
    times: dict[int, float] = {}
    opened: set[object] = set()
    for position, step in enumerate(steps):
        key = step["_transaction_key"]
        if key in opened:
            continue
        if counted is not None:
            times[position] = counted[len(opened)]
        opened.add(key)
        name = DECISION_KINDS.get(step.get("prompt_type"))
        if name is not None:
            places.setdefault(name, []).append(position)
    if not places:
        return {}
    ordered = [position for found in places.values() for position in found]
    with torch.no_grad():
        chosen = logits[copies.tensor(ordered, logits.device, torch.long)].float()
        entropy = torch.distributions.Categorical(
            logits=chosen / temperature, validate_args=False
        ).entropy()
        if counted is not None:
            entropy = entropy * copies.tensor(
                [times[position] for position in ordered], logits.device
            )
    told: dict[str, tuple[torch.Tensor, float]] = {}
    at = 0
    for name, found in places.items():
        many = len(found) if counted is None else sum(times[position] for position in found)
        told[name] = (entropy[at : at + len(found)].sum(), many)
        at += len(found)
    return told


def kind_held(
    steps: list[dict[str, Any]], held: torch.Tensor
) -> dict[str, tuple[torch.Tensor, int]]:
    """How many of the first decisions of a minibatch's transactions that are of a kind a floor
    covers (`DECISION_KINDS`) ACH's threshold held (``held``, a mask of the ``steps``,
    `ppo.joint_ppo_loss_components`), by kind, with how many there were. Nothing is waited
    for."""
    places: dict[str, list[int]] = {}
    opened: set[object] = set()
    for position, step in enumerate(steps):
        key = step["_transaction_key"]
        if key in opened:
            continue
        opened.add(key)
        name = DECISION_KINDS.get(step.get("prompt_type"))
        if name is not None:
            places.setdefault(name, []).append(position)
    told: dict[str, tuple[torch.Tensor, int]] = {}
    for name, found in places.items():
        chosen = held[copies.tensor(found, held.device, torch.long)]
        told[name] = (chosen.sum(), len(found))
    return told


def seat_deck(trajectory: dict[str, Any], step: dict[str, Any], learner: str) -> str:
    """The deck of the seat a step's decision was asked of: the learner's,
    ``learner`` in a game that names none, or the other seat's where the
    game has a network in both."""
    if "opponent_deck" in trajectory and int(step["player"]) != int(trajectory["learner_player"]):
        return str(trajectory["opponent_deck"])
    return str(trajectory.get("learner_deck", learner))


def decision_advantage_metrics(
    samples: list[PreparedSample], raw: torch.Tensor, normalized: torch.Tensor
) -> dict[str, float]:
    """Credit PPO assigns to each diagnostic decision group in one update.

    ``normalized_advantage_sum`` is the net push on that choice's
    probability; ``terminal_return_mean`` against ``value_mean`` shows
    whether the choice appears in games that end better than the critic
    expected, which the advantage then credits to it.
    """
    metrics: dict[str, float] = {}
    for name, (prompt, kind) in DIAGNOSTIC_DECISIONS.items():
        indices = [
            index
            for index, sample in enumerate(samples)
            if sample.step.get("prompt_type") == prompt and sample.step.get("action_kind") == kind
        ]
        metrics[f"{name}_samples"] = float(len(indices))
        if not indices:
            continue
        steps = [samples[index] for index in indices]
        metrics[f"{name}_raw_advantage_mean"] = float(raw[indices].mean())
        metrics[f"{name}_normalized_advantage_mean"] = float(normalized[indices].mean())
        metrics[f"{name}_normalized_advantage_sum"] = float(normalized[indices].sum())
        metrics[f"{name}_positive_advantage_fraction"] = float((raw[indices] > 0).float().mean())
        metrics[f"{name}_value_mean"] = sum(float(s.step["value"]) for s in steps) / len(steps)
        metrics[f"{name}_return_mean"] = sum(s.return_ for s in steps) / len(steps)
        metrics[f"{name}_terminal_return_mean"] = sum(s.terminal_return for s in steps) / len(steps)
        metrics[f"{name}_probability_mean"] = sum(
            math.exp(float(s.step["log_prob"])) for s in steps
        ) / len(steps)
    return metrics


# The decisions a frozen network is asked at a time, before an update's minibatches.
FROZEN_BATCH = 1024


@dataclass
class FrozenAnswers:
    """The answers frozen networks gave an update's decisions held to them, one flat
    run of scores, each decision's at its offset (``-1`` where none) for as many as
    it offers."""

    flat: torch.Tensor
    offsets: torch.Tensor
    lengths: torch.Tensor
    calls: int
    # The three on the card the update's minibatches are on, where they are
    # (`kept_on`): a minibatch's answers are gathered there.
    card: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def kept_on(self, device: Any) -> None:
        """Keep the answers on ``device`` too, a card, copied there once for the
        update: gathered on the processor, each minibatch's were some 6% of a
        student's pass (2026-12-07)."""
        if copies.on_card(device):
            flat, offsets, lengths = (
                copies.moved(value, device) for value in (self.flat, self.offsets, self.lengths)
            )
            self.card = (flat, offsets, lengths)

    def gathered(self, indices: list[int], width: int) -> torch.Tensor:
        """The answers of the decisions ``indices`` as a minibatch pads them, to
        ``width`` answers, minus infinity past each one's own: on the card they
        are kept on (`kept_on`), the same numbers."""
        index = torch.as_tensor(indices, dtype=torch.long)
        if bool((self.offsets[index] < 0).any()):
            raise RuntimeError("a decision held to no network was asked its answers")
        flat, offsets, lengths = self.flat, self.offsets, self.lengths
        if self.card is not None:
            flat, offsets, lengths = self.card
            index = copies.moved(index, flat.device)
        offsets, lengths = offsets[index], lengths[index]
        columns = torch.arange(width, device=flat.device)
        within = columns[None, :] < lengths[:, None]
        places = (offsets[:, None] + columns[None, :]).clamp(0, len(flat) - 1)
        return torch.where(within, flat[places], float("-inf"))


# The most decks of a learner of several whose agreement and samples an
# imitation's update tells one by one: of the 613 lists they would be most of
# each update's metrics.
DECK_METRICS_AT_MOST = 100


class PpoOptimizer:
    """Own all gradient-producing work for a policy model."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        config: TrainerConfig,
        reward_model: RewardModel,
        device: str,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.reward_model = reward_model
        self.device = device
        self._shuffle_update = 0
        # The entropy bonus of the pass under way (`begin_update`): the run's, or where it
        # decays (`TrainerConfig.entropy_decay`) what it has come to at the learner's update.
        self._entropy_coefficient = float(config.entropy_coefficient)
        # The learning rate of the pass under way where it is lowered over the run
        # (`TrainerConfig.learning_rate_decay`).
        self._learning_rate = float(config.learning_rate)
        # The weight of the divergence from the frozen reference, where it is lowered over the
        # run (`TrainerConfig.distill_decay`).
        self._distill_weight = float(config.distill_weight)
        # ACH's threshold of the pass under way, moved as the bonus is where it decays
        # (`TrainerConfig.logits_threshold_decay`).
        self._logits_threshold = config.logits_threshold
        self._shuffle_sequence = 0
        # The model's input for decisions kept elsewhere (``pool.DuelPool``),
        # by their rows: what a step's ``row`` is read with.
        self.kept: Callable[[list[int]], dict[str, torch.Tensor]] | None = None
        # How many answers the decision of each of those rows offers: one far
        # wider than the others (a card to name) is a minibatch of its own,
        # since a batch pads every decision to its widest (``apart``).
        self.widths: Callable[[list[int]], Any] | None = None
        # During a pass over such decisions: the minibatches another thread
        # is building or has built, by their rows, and that thread.
        self._ahead: dict[tuple[int, ...], Future] = {}
        self._builder: ThreadPoolExecutor | None = None
        # How long the pass waited for its minibatches to be built, in the last update.
        self.waited_for_minibatches = 0.0
        # The frozen networks' answers for the update under way (`_frozen_answers`).
        self._answers: FrozenAnswers | None = None
        # An update's samples and those answers worked out ahead of its pass
        # (`prepare`), with the games they are of.
        self._prepared: tuple[Any, ...] | None = None
        # The networks the imitation-only updates imitate, by the deck each
        # teaches, when their games are theirs and not a pilot's: each is
        # asked again at the decisions of its deck's seats, for what it gives
        # every answer.
        self.teachers: dict[str, torch.nn.Module] = {}
        # The frozen network the old decks keep their answers to, where the
        # run distils them (`TrainerConfig.distill_reference`), and a second
        # one for a narrower set of them (`distill_second_reference`).
        self.reference: torch.nn.Module | None = None
        self.second_reference: torch.nn.Module | None = None
        # Teachers a decision is held to by the deck of its seat, instead of
        # the reference (`TrainerConfig.distill_teachers`).
        self.distill_teachers: list[torch.nn.Module] = []
        # The head that learns how cards work (`card_head.py`), its own
        # optimizer, and the weight of the gradient it gives the network
        # beside PPO's: where there is one, a minibatch's decisions come with
        # their labels.
        self.card_head: torch.nn.Module | None = None
        self.card_head_optimizer: torch.optim.Optimizer | None = None
        self.card_head_weight = 0.0
        # The head that guesses the other player's hidden cards
        # (`belief_head.py`), its own optimizer and the weight of the
        # gradient it gives the network beside PPO's: where there is one, a
        # minibatch's decisions come with the cards they do not show.
        self.belief_head: Any = None
        self.belief_head_optimizer: torch.optim.Optimizer | None = None
        self.belief_head_weight = 0.0
        # The learner's call compiled for the passes that take a gradient, and
        # the model it was compiled from (`learner`).
        self._compiled: tuple[torch.nn.Module, torch.nn.Module] | None = None
        if config.compile:
            # Before the first game: a Python without its headers stops here.
            python_headers()

    @property
    def learner(self) -> torch.nn.Module:
        """The learner's call in a pass that takes a gradient: the model, or
        with `TrainerConfig.compile` the model compiled (`compiled`), which
        holds its weights.  The passes without a gradient call the model."""
        if not self.config.compile:
            return self.model
        if self._compiled is None or self._compiled[0] is not self.model:
            self._compiled = (self.model, training_call(self.model))
        return self._compiled[1]

    @staticmethod
    def _transaction_key(trajectory_index: int, step_index: int, step: dict[str, Any]) -> object:
        """What a step is optimized with: the other steps of its transaction."""
        if "transaction" in step:
            return (trajectory_index, int(step["player"]), int(step["transaction"]))
        return (trajectory_index, "step", step_index)

    def _distilled(self, trajectory: dict[str, Any]) -> bool:
        """Whether a duel's decisions are held to a reference's answers: a
        duel between two of the decks the run distils."""
        return self._held_to(trajectory) is not None

    def _held_to(self, trajectory: dict[str, Any]) -> int | None:
        """Which frozen network a duel's decisions are held to: the second (1)
        in a duel between two of `distill_second_decks`, the first (0) in one
        between two of `distill_decks`, none otherwise, nor once the weight has
        fallen to 0 (`distill_decay`)."""
        decks = self.config.distill_decks
        if not decks or self.reference is None or not self._distill_weight:
            return None
        seats = (
            str(trajectory.get("learner_deck", self.config.learner_deck)),
            str(trajectory.get("opponent_deck", "")),
        )
        narrower = self.config.distill_second_decks
        if narrower and self.second_reference is not None and all(s in narrower for s in seats):
            return 1
        return 0 if all(seat in decks for seat in seats) else None

    def _taught_seats(self, trajectory: dict[str, Any]) -> dict[int, int]:
        """The seats of a duel held to a teacher by the deck they play
        (`distill_teacher_decks`), each with its teacher's index among the
        frozen networks: from 2, after the reference and the second."""
        decks = self.config.distill_teacher_decks
        if not decks or not self.distill_teachers:
            return {}
        learner = int(trajectory.get("learner_player", 0))
        seats = {
            learner: str(trajectory.get("learner_deck", self.config.learner_deck)),
            1 - learner: str(trajectory.get("opponent_deck", "")),
        }
        return {
            seat: 2 + index
            for seat, deck in seats.items()
            for index, taught in enumerate(decks)
            if deck in taught
        }

    def begin_update(self, step: int) -> None:
        """Reset deterministic minibatch shuffling for one global update."""
        self._shuffle_update = int(step)
        self._shuffle_sequence = 0
        if self.config.entropy_decay is not None:
            self._entropy_coefficient = decayed_entropy_coefficient(
                self.config.entropy_coefficient,
                self.config.entropy_decay,
                learner_update(step, of=self.config.ring_of, place=self.config.ring_replica),
            )
        if self.config.distill_decay is not None:
            self._distill_weight = decayed_distill_weight(
                self.config.distill_weight,
                self.config.distill_decay,
                learner_update(step, of=self.config.ring_of, place=self.config.ring_replica),
            )
        if self.config.learning_rate_decay is not None:
            self._learning_rate = decayed_learning_rate(
                self.config.learning_rate,
                self.config.learning_rate_decay,
                learner_update(step, of=self.config.ring_of, place=self.config.ring_replica),
            )
            for group in self.optimizer.param_groups:
                group["lr"] = self._learning_rate * group.get("lr_scale", 1.0)
        if self.config.logits_threshold_decay is not None:
            assert self.config.logits_threshold is not None
            self._logits_threshold = decayed_logits_threshold(
                self.config.logits_threshold,
                self.config.logits_threshold_decay,
                learner_update(step, of=self.config.ring_of, place=self.config.ring_replica),
            )

    def _carrying(self, steps: list[dict[str, Any]], starts: list[int], positions: int) -> set[int]:
        """Of the transactions that start at ``starts`` among ``steps``, those
        that carry the value head's target in this update: all of them, or
        ``positions`` of each seat's in a duel, drawn for the update.

        A duel has one outcome, and every transaction more that is taught it
        tells the duel again where it should tell a position. A searched
        game's never does: its searched seat wins more than the network does.
        """
        starts = [index for index in starts if not steps[index].get("searched")]
        if not positions:
            return set(starts)
        by_seat: dict[tuple[object, int], list[int]] = {}
        for index in starts:
            step = steps[index]
            by_seat.setdefault((step["_transaction_key"][0], int(step["player"])), []).append(index)
        drawn = random.Random(
            (int(self.config.seed) * 1_000_003 + self._shuffle_update * 10_007) ^ 0x56414C55
        )
        return {
            index
            for found in by_seat.values()
            for index in (found if len(found) <= positions else drawn.sample(found, positions))
        }

    def update(
        self, trajectories: list[dict[str, Any]], teacher_imitation_weight: float = 0.0
    ) -> dict[str, float | str]:
        self.model.train()
        prepared, self._prepared = self._prepared, None
        ahead = prepared is not None and prepared[0] is trajectories
        if ahead:
            _, samples, advantages, metrics, answers = prepared
        else:
            samples, advantages, metrics = self.prepare_samples(trajectories)
        # The transactions the value head is taught at: every one, or so many
        # of each seat's in a duel.  Their advantages are all used as they are.
        positions = int(self.config.ppo_value_positions)
        value_carrying: set[int] | None = None
        starts: list[int] = []
        opened: set[object] = set()
        for index, sample in enumerate(samples):
            if sample.step["_transaction_key"] not in opened:
                opened.add(sample.step["_transaction_key"])
                starts.append(index)
        if positions:
            value_carrying = self._carrying([sample.step for sample in samples], starts, positions)
        metrics["ppo_value_positions"] = float(positions)
        if self.config.entropy_decay is not None:
            metrics["entropy_coefficient"] = self._entropy_coefficient
        if self.config.distill_decay is not None:
            metrics["distill_weight"] = self._distill_weight
        if self.config.learning_rate_decay is not None:
            metrics["learning_rate"] = self._learning_rate
        if self.config.logits_threshold_decay is not None:
            metrics["logits_threshold"] = self._logits_threshold
        metrics["ppo_value_target"] = self.config.ppo_value_target
        metrics["ppo_value_targets"] = float(
            len(starts) if value_carrying is None else len(value_carrying)
        )
        # The decisions far wider than the others, a card to name, each
        # batched apart (``apart``).
        metrics["wide_decisions"] = float(len(self._broad([sample.step for sample in samples])))
        # What the steps come to is kept where it is worked out, on the card,
        # and read back once the update is made (`copies.floats`): read at
        # each step it made the card run dry twice a step. The floats, and the
        # sums of them below, are the same.
        observed: dict[str, list[Any]] = defaultdict(list)
        imitation_samples = 0
        distill_sums: list[Any] = []
        distill_decisions = 0
        # Of those, the decisions held to the second network.
        second_sums: list[Any] = []
        second_decisions = 0
        # And for each frozen network by its index, where the run has teachers:
        # each minibatch's divergences with how many of them are each network's,
        # in order, summed once the update's steps are made. Summed at each
        # minibatch they were a sum on the card for each of hundreds of networks.
        network_rows: list[tuple[torch.Tensor, list[tuple[int, int]]]] = []
        network_decisions: dict[int, int] = defaultdict(int)
        # The floor's forced transactions under zero, their weights and their dual clips, summed
        # over the update's steps (`ppo.joint_ppo_loss_components`).
        floor_sums: dict[str, list[Any]] = {name: [] for name in FLOOR_SUMS}
        # The entropy of the network's chances at the first decisions of the kinds a floor
        # covers, summed by kind over the update's steps, and at how many (`kind_entropy`).
        kind_sums: dict[str, list[Any]] = defaultdict(list)
        kind_counts: dict[str, float] = defaultdict(float)
        # The decisions ACH's threshold held, summed over the update's steps, of how many
        # trained on; and among the first decisions of the kinds a floor covers, by kind
        # (`kind_held`, `ppo.joint_ppo_loss_components`).
        held_sums: list[Any] = []
        held_steps = 0
        # Every answer of the branched decisions pushed by its lead (`branches`): the term's
        # numbers summed over the update's steps, and its gradient's size beside PPO's, read
        # at the first minibatch that has one.
        branch_sums: dict[str, list[Any]] = defaultdict(list)
        branch_decisions = 0
        tidy_sums: dict[str, list[Any]] = {name: [] for name in TIDY_SUMS}
        floor_decisions = 0
        gradients: dict[str, Any] = {}
        # The size of the gradient the head that guesses the hidden cards would give the
        # network unweighted, beside the policy loss's, at the update's first minibatch.
        belief_gradients: dict[str, Any] = {}
        # The gaps of the branched decisions' answers, and of others', before the update.
        probe = self._branch_probe(samples) if self.config.branched else None
        kind_held_sums: dict[str, list[Any]] = defaultdict(list)
        kind_held_counts: dict[str, int] = defaultdict(int)
        # KL-targeted early stopping: each minibatch's approximate KL against
        # the rollout policy is measured before its step; the update ends
        # before stepping once it exceeds 1.5 x the target.
        target_kl = self.config.target_kl
        stopped = False
        optimizer_steps = 0
        completed_epochs = 0.0
        epoch_kls: list[Any] = []

        # What each frozen network answers at the decisions held to it, asked once
        # for the update, before its minibatches (`_frozen_answers`).
        self._answers = answers if ahead else self._frozen_answers(samples)
        if self._answers is not None:
            self._answers.kept_on(self.device)
        metrics["distill_frozen_calls"] = float(0 if self._answers is None else self._answers.calls)

        # Where the pool keeps the decisions, other threads build the next
        # minibatches, each a whole one, and send them to the card while the
        # card works on this one: the same minibatches in the same order.  A
        # minibatch is read from what the pool keeps, which nothing changes in
        # a pass: they ask it at the same time, and nothing else asks it.
        builder = None
        builders = int(self.config.minibatch_builders)
        self.waited_for_minibatches = 0.0
        if self.kept is not None and samples and "row" in samples[0].step:
            builder = ThreadPoolExecutor(max_workers=builders, thread_name_prefix="minibatch")
        self._builder = builder
        try:
            for epoch in range(self.config.ppo_epochs):
                epoch_kls = []
                # The surest transactions thinned, each epoch's drawn afresh.
                thinned = self._thinned(samples, epoch)
                trained = list(range(len(samples))) if thinned is None else thinned.indices
                if thinned is not None:
                    observed["thinned_decisions"].append(float(len(samples) - len(trained)))
                    observed["thinned_times"].append(
                        max(thinned.counted.values(), default=thinned.once) / thinned.once
                    )
                chunks = self._chunks(samples, trained, self.config.minibatch)
                rows = (
                    [tuple(int(samples[index].step["row"]) for index in chunk) for chunk in chunks]
                    if builder is not None
                    else []
                )
                for position, indices in enumerate(chunks):
                    # This minibatch, where a pass has only begun, and the next: one a thread.
                    for coming in rows[position : position + 1 + builders]:
                        if coming not in self._ahead:
                            self._ahead[coming] = builder.submit(self.kept, list(coming))
                    objective = self.objective(
                        samples,
                        advantages,
                        indices,
                        teacher_imitation_weight=teacher_imitation_weight,
                        value_carrying=value_carrying,
                        thinned=thinned,
                    )
                    components = objective.components
                    total_loss = torch.zeros((), device=self.device) + components["total"]
                    if objective.card_loss is not None:
                        # Its weight is that of the gradient it gives the
                        # network (`card_head.scaled`).
                        total_loss = total_loss + objective.card_loss
                        for name, value in (objective.card_parts or {}).items():
                            observed[name].append(value)
                    if objective.belief_loss is not None:
                        # Its weight is that of the gradient it gives the
                        # network (`card_head.scaled`).
                        if not belief_gradients:
                            belief_gradients = self._belief_gradients(components, objective)
                        total_loss = total_loss + objective.belief_loss
                        observed["belief_head_loss"].append(objective.belief_loss.detach())
                        for name, value in (objective.belief_parts or {}).items():
                            observed[name].append(value)
                    if objective.distill_loss is not None:
                        total_loss = total_loss + self._distill_weight * objective.distill_loss
                        observed["distill_loss"].append(objective.distill_loss.detach())
                        distill_sums.append(objective.distill_divergences.sum())
                        distill_decisions += len(objective.distill_divergences)
                        if objective.distill_second_divergences is not None:
                            second = objective.distill_second_divergences
                            second_sums.append(second.sum())
                            second_decisions += len(second)
                        counts = [
                            (index, len(part))
                            for index, part in (objective.distill_by_network or {}).items()
                        ]
                        if counts:
                            network_rows.append((objective.distill_divergences, counts))
                        for index, count in counts:
                            network_decisions[index] += count
                    if objective.imitation_loss is not None:
                        total_loss = (
                            total_loss + teacher_imitation_weight * objective.imitation_loss
                        )
                        observed["teacher_imitation_loss"].append(objective.imitation_loss.detach())
                        imitation_samples += objective.imitation_count
                    for name in (
                        "policy",
                        "value",
                        "entropy",
                        "approximate_kl",
                        "clip_fraction",
                        "total",
                    ):
                        observed[f"duel_{name}"].append(components[name].detach())
                    for name in ("rare_mean", "duel_open"):
                        if name in components:
                            observed[name].append(components[name])
                    for name, (summed, counted) in kind_entropy(
                        objective.steps,
                        objective.logits,
                        self.config.rollout_temperature,
                        objective.counted,
                    ).items():
                        kind_sums[name].append(summed)
                        kind_counts[name] += counted
                    for name in FLOOR_SUMS:
                        if name in components:
                            floor_sums[name].append(components[name].detach())
                    if "branch_term" in components:
                        for name in BRANCH_SUMS:
                            value = components[name]
                            branch_sums[name].append(
                                value.detach() if isinstance(value, torch.Tensor) else value
                            )
                        branch_decisions += int(components["branch_decisions"])
                        if not gradients:
                            gradients = self._branch_gradients(components)
                    if "tidy_term" in components:
                        for name in TIDY_SUMS:
                            value = components[name]
                            tidy_sums[name].append(
                                value.detach() if isinstance(value, torch.Tensor) else value
                            )
                        if not gradients:
                            gradients = self._branch_gradients(components, "tidy")
                    if "below_floor" in components:
                        branch_sums["below_floor"].append(components["below_floor"])
                        floor_decisions += int(components["below_floor_decisions"])
                    if "logits_held" in components:
                        held = components["logits_held"]
                        held_sums.append(components["logits_held_count"])
                        held_steps += int(held.numel())
                        for name, (summed, counted) in kind_held(objective.steps, held).items():
                            kind_held_sums[name].append(summed)
                            kind_held_counts[name] += counted
                    if target_kl is not None:
                        # Read at each step where it can stop the update.
                        kl = float(components["approximate_kl"].detach())
                        epoch_kls.append(kl)
                        if kl > 1.5 * target_kl:
                            stopped = True
                            completed_epochs += position / len(chunks)
                            break
                    else:
                        epoch_kls.append(components["approximate_kl"].detach())
                    observed["gradient_norm"].append(self._step(total_loss).detach())
                    optimizer_steps += 1
                    observed["optimization_loss"].append(total_loss.detach())
                if stopped:
                    break
                completed_epochs += 1.0
        finally:
            # A minibatch built for a step that was not made is dropped.
            if builder is not None:
                builder.shutdown(wait=True)
            self._builder = None
            self._ahead = {}
            self._answers = None

        # Every number the steps left on the card, read in one wait.
        lists = [
            *observed.values(),
            epoch_kls,
            distill_sums,
            second_sums,
            *floor_sums.values(),
            *kind_sums.values(),
            held_sums,
            *kind_held_sums.values(),
            *branch_sums.values(),
            *tidy_sums.values(),
            list(gradients.values()),
            list(belief_gradients.values()),
        ]
        with span("the last read"):
            read = iter(copies.floats([value for values in lists for value in values]))
        for values in lists:
            values[:] = [next(read) for _ in values]
        # A loss or a gradient gone non-finite stops the run here, before the trainer keeps
        # this update's checkpoint or the network plays again
        # (experiments/2026-12-03-floor-by-chance.md). It is read with the other numbers, once
        # the update's steps are made: read at each step, it would be a wait for the card at
        # each of them.
        unfinished = [
            name
            for name in ("optimization_loss", "gradient_norm")
            if not all(math.isfinite(value) for value in observed.get(name, []))
        ]
        if unfinished:
            raise FloatingPointError(
                f"An update's {' and '.join(unfinished)} went non-finite: the run stops before "
                "its checkpoint"
            )
        distill_divergence = 0.0
        for value in distill_sums:
            distill_divergence += value
        second_divergence = 0.0
        for value in second_sums:
            second_divergence += value
        network_divergence: dict[int, float] = defaultdict(float)
        if network_rows:
            # Read after the card has finished the update's steps (above).
            rows = torch.cat([divergences for divergences, _ in network_rows]).tolist()
            at = 0
            for _, counts in network_rows:
                for index, count in counts:
                    for value in rows[at : at + count]:
                        network_divergence[index] += value
                    at += count

        for name, values in observed.items():
            metrics[name] = sum(values) / max(1, len(values))
        if belief_gradients:
            metrics.update(dict(zip(belief_gradients, lists[-1], strict=True)))
            metrics["belief_head_gradient_ratio"] = metrics["belief_head_gradient_norm"] / max(
                metrics["belief_head_policy_gradient_norm"], 1e-12
            )
        if self.config.branched:
            metrics.update(
                self._branch_metrics(
                    branch_sums, branch_decisions, floor_decisions, gradients, probe
                )
            )
        if self.config.tidy_share:
            metrics["tidy_trained"] = float(sum(tidy_sums["tidy_pairs"]))
            metrics["tidy_chance"] = float(sum(tidy_sums["tidy_chance"])) / max(
                1.0, metrics["tidy_trained"]
            )
            metrics["tidy_term"] = float(sum(tidy_sums["tidy_term"])) / max(
                1, len(tidy_sums["tidy_term"])
            )
            metrics.update({name: float(value) for name, value in gradients.items()})
        # The mean over the last (possibly partial) epoch is the closest
        # available measure of how far this update moved the policy.
        metrics["duel_final_approximate_kl"] = sum(epoch_kls) / max(1, len(epoch_kls))
        metrics["ppo_target_kl"] = 0.0 if target_kl is None else float(target_kl)
        metrics["ppo_early_stopped"] = float(stopped)
        metrics["ppo_optimizer_steps"] = float(optimizer_steps)
        metrics["ppo_epochs_completed"] = completed_epochs
        totals = observed.get("duel_total", [])
        metrics["ppo_loss"] = sum(totals) / max(1, len(totals))
        for name in DECISION_KINDS.values():
            counted = kind_counts.get(name, 0)
            metrics[f"kind_{name}_entropy"] = (
                sum(kind_sums.get(name, [])) / counted if counted else 0.0
            )
        if self.config.logits_threshold is not None:
            # The share of the decisions trained on whose push ACH's threshold held, and of the
            # first decisions of each kind a floor covers.
            metrics["logits_held"] = sum(held_sums) / max(1, held_steps)
            for name in DECISION_KINDS.values():
                counted = kind_held_counts.get(name, 0)
                metrics[f"kind_{name}_held"] = (
                    sum(kind_held_sums.get(name, [])) / counted if counted else 0.0
                )
        if self.config.floor > 0.0:
            # The transactions the floor forced among those trained on, the network's mean
            # chance of their answers when it was forced, and of them those under zero: how
            # many, their mean weight and at how many the dual clip held the term.
            forced_chances = [
                float(samples[index].step["floor_chance"])
                for index in starts
                if "floor_chance" in samples[index].step
            ]
            lost = sum(floor_sums["floor_lost"])
            metrics["floor_trained"] = float(len(forced_chances))
            metrics["floor_chance"] = sum(forced_chances) / max(1, len(forced_chances))
            metrics["floor_lost"] = float(lost)
            metrics["floor_weight"] = sum(floor_sums["floor_weight_sum"]) / lost if lost else 0.0
            metrics["floor_dual_clipped"] = float(sum(floor_sums["floor_dual_clipped"]))
        if self.config.odd_share > 0.0:
            # The odd turns' transactions under zero, over the update's passes, and at how many
            # the dual clip held the term.
            metrics["odd_lost"] = float(sum(floor_sums["floor_lost"]))
            metrics["odd_dual_clipped"] = float(sum(floor_sums["floor_dual_clipped"]))
        metrics.setdefault("optimization_loss", 0.0)
        metrics.setdefault("teacher_imitation_loss", 0.0)
        metrics["teacher_imitation_samples"] = float(imitation_samples)
        if self.reference is not None:
            metrics.setdefault("distill_loss", 0.0)
            # The mean divergence from the reference's answers, a decision, and
            # at how many decisions of the pass.
            metrics["distill_divergence"] = distill_divergence / max(1, distill_decisions)
            metrics["distill_decisions"] = float(distill_decisions)
            if self.second_reference is not None:
                # Of those, the decisions held to the second network.
                metrics["distill_second_divergence"] = second_divergence / max(1, second_decisions)
                metrics["distill_second_decisions"] = float(second_decisions)
            if self.distill_teachers:
                # The divergence from the reference and from each teacher, a
                # decision, each at its own decisions.
                metrics["distill_reference_divergence"] = network_divergence[0] / max(
                    1, network_decisions[0]
                )
                metrics["distill_reference_decisions"] = float(network_decisions[0])
                for index in range(len(self.distill_teachers)):
                    held = network_decisions[2 + index]
                    metrics[f"distill_teacher_{index}_divergence"] = network_divergence[
                        2 + index
                    ] / max(1, held)
                    metrics[f"distill_teacher_{index}_decisions"] = float(held)
        return metrics

    def prepare(self, trajectories: list[dict[str, Any]]) -> None:
        """An update's samples, and what its frozen networks answer at them,
        worked out before its pass: neither depends on the model's weights, so
        a run of a ring (`ring.py`) works them out while it waits its turn,
        and the turn the other runs wait for is the model's own steps.
        `update` on the same games takes them up; on any others it works them
        out itself."""
        samples, advantages, metrics = self.prepare_samples(trajectories)
        self._prepared = (
            trajectories,
            samples,
            advantages,
            metrics,
            self._frozen_answers(samples),
        )

    def recompute_rollout_estimates(self, trajectories: list[dict[str, Any]]) -> int:
        """Canonicalize PPO baselines after timing-dependent rollout batching."""
        steps = [
            step
            for trajectory in trajectories
            for step in trajectory["steps"]
            if "log_prob" in step and "value" in step
        ]
        if not steps:
            return 0
        self.model.eval()
        with torch.no_grad():
            for places in self._minibatches(steps):
                chunk = [steps[place] for place in places]
                logits, values = self.forward_steps(self.model, chunk)
                chosen = torch.tensor(
                    [int(step["chosen"]) for step in chunk],
                    dtype=torch.long,
                    device=self.device,
                )
                distribution = torch.distributions.Categorical(
                    logits=logits / self.config.rollout_temperature
                )
                log_probs = distribution.log_prob(chosen)
                # Read together: a number at a time is a wait for the card each.
                for step, log_prob, value in zip(
                    chunk, log_probs.tolist(), values.tolist(), strict=True
                ):
                    step["log_prob"] = log_prob
                    step["value"] = value
        return len(steps)

    def teacher_label_metrics(self, trajectories: list[dict[str, Any]]) -> dict[str, float]:
        """How teacher labels of the learner's own states compare with its choices.

        Argmax agreement is measured with the rollout model, before the update.
        """
        learner_steps = [
            step
            for trajectory in trajectories
            for step in trajectory["steps"]
            if "log_prob" in step and "value" in step
        ]
        labeled = [step for step in learner_steps if "teacher_chosen" in step]
        if not labeled:
            return {}
        matches = 0
        self.model.eval()
        with torch.no_grad():
            for places in self._minibatches(labeled):
                chunk = [labeled[place] for place in places]
                logits, _ = self.forward_steps(self.model, chunk)
                teacher = torch.tensor(
                    [int(step["teacher_chosen"]) for step in chunk], device=self.device
                )
                matches += int((logits.argmax(dim=-1) == teacher).sum())
        return {
            "teacher_label_coverage": len(labeled) / len(learner_steps),
            "teacher_sampled_agreement": sum(
                int(step["chosen"]) == int(step["teacher_chosen"]) for step in labeled
            )
            / len(labeled),
            "teacher_argmax_agreement": matches / len(labeled),
        }

    @staticmethod
    def _units(steps: list[dict[str, Any]], player: int) -> list[list[tuple[int, dict[str, Any]]]]:
        """The transactions of ``player`` in a duel, in their order, each its steps with their
        places in the duel."""
        by_key: dict[object, list[tuple[int, dict[str, Any]]]] = {}
        for index, step in enumerate(steps):
            if step["player"] == player:
                by_key.setdefault(step["_transaction_key"], []).append((index, step))
        return list(by_key.values())

    def prepare_samples(
        self, trajectories: list[dict[str, Any]]
    ) -> tuple[list[PreparedSample], torch.Tensor, dict[str, float | str]]:
        """Build returns and normalized advantages used by ``update``."""
        samples: list[PreparedSample] = []
        cutoff_losses = cutoff_loss_steps = 0
        win_rewards: list[float] = []
        # What UPGO added to each transaction's advantage, where it is on.
        upgo_parts: list[float] = []
        all_returns: list[float] = []
        all_values: list[float] = []
        all_outcomes: list[float] = []
        transaction_lengths: list[int] = []
        # The advantage of each odd turn's first command (`usual`), before the normalising.
        odd_advantages: list[float] = []
        for trajectory_index, trajectory in enumerate(trajectories):
            cutoff = False
            if not trajectory["terminal"]:
                cutoff = True
                cutoff_losses += 1
            # Transaction keys are optimizer-local annotations.  Copy each
            # step so repeated fixture objects or shared rollout views cannot
            # overwrite another trajectory's grouping key.
            steps = [dict(step) for step in trajectory["steps"]]
            for step_index, step in enumerate(steps):
                step["_transaction_key"] = self._transaction_key(trajectory_index, step_index, step)
            held_to = self._held_to(trajectory)
            if held_to is not None:
                # A seat playing a teacher's deck is held to its teacher.
                taught = self._taught_seats(trajectory)
                for step in steps:
                    step["_distilled"] = True
                    step["_held_to"] = taught.get(int(step.get("player", -1)), held_to)
            grouped: dict[object, int] = defaultdict(int)
            for step in steps:
                grouped[step["_transaction_key"]] += 1
            transaction_lengths.extend(grouped.values())
            winner = trajectory["winner"]
            targets: dict[int, tuple[float, float, float, bool]] = {}
            # A duel cut short is the learner's seat's to answer for: both
            # seats', where it played against itself.
            both = not cutoff or trajectory.get("other") == "self"
            players = (0, 1) if both else (int(trajectory["learner_player"]),)
            units_of = {player: self._units(steps, player) for player in (0, 1)}
            # Where the credit of what came before an odd turn ends, and at what (`usual.cuts`).
            cut_at: dict[int, dict[int, float]] = {0: {}, 1: {}}
            if any(step.get("odd") == "first" for step in steps):
                for player, place, value in cuts(units_of):
                    cut_at[player][place] = value
            for player in players:
                units = units_of[player]
                if not units:
                    continue
                terminal_reward = (
                    self.reward_model.cutoff()
                    if cutoff
                    else self.reward_model.terminal(
                        winner, player, trajectory.get("left"), trajectory.get("ends")
                    )
                )
                # The seat's transactions: no reward but the last one's, which
                # ends the duel for it.
                rewards = [0.0] * len(units)
                rewards[-1] += terminal_reward
                if not cutoff and player == winner:
                    win_rewards.append(terminal_reward)
                dones = [0.0] * len(units)
                dones[-1] = 1.0
                for place, value in cut_at[player].items():
                    rewards[place], dones[place] = value, 1.0
                estimates = [members[0][1]["value"] for members in units]
                computed_advantages, returns = transaction_advantages(
                    rewards,
                    estimates,
                    dones,
                    gae_lambda=self.config.duel_gae_lambda,
                )
                # Where a critic gives the credit (`TrainerConfig.critic`),
                # the advantages are measured against its values; the head is
                # still taught its own return.
                if "critic_value" in units[0][0][1]:
                    estimates = [members[0][1]["critic_value"] for members in units]
                    computed_advantages, _ = transaction_advantages(
                        rewards,
                        estimates,
                        dones,
                        gae_lambda=self.config.duel_gae_lambda,
                    )
                if self.config.upgo:
                    with_upgo = transaction_upgo_advantages(
                        computed_advantages, rewards, estimates, dones
                    )
                    upgo_parts.extend(
                        ours - theirs
                        for ours, theirs in zip(with_upgo, computed_advantages, strict=True)
                    )
                    computed_advantages = with_upgo
                for place, members in enumerate(units):
                    begun = members[0][1]
                    if "odd" in begun:
                        # No return of a turn the network would not have played is its value's.
                        returns[place] = float(begun["value"])
                        if begun["odd"] == "first":
                            odd_advantages.append(computed_advantages[place])
                    if "usual" in begun:
                        # What its turn's end earned beside the ordinary ones, its own turn's
                        # alone: neither the value nor what came before is told of it.
                        computed_advantages[place] += float(begun["usual"])
                for members, advantage, ret in zip(
                    units, computed_advantages, returns, strict=True
                ):
                    target = (advantage, ret, float(terminal_reward), cutoff)
                    for index, _ in members:
                        targets[index] = target
                    all_returns.append(ret)
                    all_values.append(float(members[0][1]["value"]))
                    all_outcomes.append(float(terminal_reward))
            for index, step in enumerate(steps):
                if index not in targets:
                    continue
                advantage, ret, terminal_return, sample_cutoff = targets[index]
                samples.append(PreparedSample(step, advantage, ret, terminal_return, sample_cutoff))
                if cutoff:
                    cutoff_loss_steps += 1
        if not samples:
            raise RuntimeError(
                "No terminal trajectories were collected; increase rollout "
                "limit or use a terminal deck pool."
            )

        advantages = torch.tensor([sample.advantage for sample in samples], device=self.device)
        # One advantage per transaction: its members share it.
        members_by_key: dict[object, list[int]] = defaultdict(list)
        for index, sample in enumerate(samples):
            members_by_key[sample.step["_transaction_key"]].append(index)
        root_indices = [members[0] for members in members_by_key.values()]
        raw_advantages = advantages.clone()
        normalized = self._normalize_advantages(advantages[root_indices])
        # Every member of a transaction gets its normalised advantage, in one
        # read by each decision's place among the transactions: an assignment
        # for every transaction is a small job on the card for each of them.
        place = {key: index for index, key in enumerate(members_by_key)}
        advantages = normalized[
            torch.tensor(
                [place[sample.step["_transaction_key"]] for sample in samples],
                dtype=torch.long,
                device=self.device,
            )
        ]

        raw = raw_advantages[root_indices]
        normalized = advantages[root_indices]
        metrics: dict[str, float | str] = {
            "samples": float(len(samples)),
            "duel_samples": float(len(samples)),
            "cutoff_loss_trajectories": float(cutoff_losses),
            "cutoff_loss_steps": float(cutoff_loss_steps),
            "duel_gae_lambda": self.config.duel_gae_lambda,
            "gae_unit": GAE_UNIT,
            "policy_transactions": float(len(transaction_lengths)),
            "multi_step_policy_transactions": float(
                sum(length > 1 for length in transaction_lengths)
            ),
            "max_transaction_length": float(max(transaction_lengths, default=0)),
            "policy_loss_weight": self.config.policy_loss_weight,
            "mean_win_reward": sum(win_rewards) / max(len(win_rewards), 1),
            "duel_raw_advantage_mean": float(raw.mean()),
            "duel_raw_advantage_std": float(raw.std(unbiased=False)),
            "duel_normalized_advantage_mean": float(normalized.mean()),
            "duel_normalized_advantage_std": float(normalized.std(unbiased=False)),
            "duel_normalized_advantage_positive_rate": float(
                (normalized > 0.0).to(dtype=torch.float32).mean()
            ),
            "duel_explained_variance": self._explained_variance(all_returns, all_values),
            # The head against how its seat's duel ended, at every
            # transaction of games it has not trained on: what the returns
            # above are only when nothing of them is the head's own estimate.
            "duel_outcome_explained_variance": self._explained_variance(all_outcomes, all_values),
            "duel_outcome_correlation": self._correlation(all_outcomes, all_values),
        }
        if self.config.upgo:
            # What UPGO added, by transaction, before the advantages are
            # normalised: a run without it reports nothing of it.
            counted = max(len(upgo_parts), 1)
            metrics["upgo_advantage_mean"] = sum(upgo_parts) / counted
            positive = sum(part > 0.0 for part in upgo_parts)
            metrics["upgo_advantage_positive_rate"] = positive / counted
        if odd_advantages:
            metrics["odd_advantage_mean"] = sum(odd_advantages) / len(odd_advantages)
            metrics["odd_advantage_positive_rate"] = sum(
                advantage > 0.0 for advantage in odd_advantages
            ) / len(odd_advantages)
        metrics.update(decision_advantage_metrics(samples, raw_advantages, advantages))
        metrics.update(
            decision_kind_metrics(
                samples, root_indices, normalized.tolist(), self.config.floor > 0.0
            )
        )
        return samples, advantages, metrics

    def imitation_update(self, trajectories: list[dict[str, Any]]) -> dict[str, Any]:
        samples = []
        # Terminal payoff from each labelled step's own seat. With undiscounted,
        # terminal-only rewards this is the Monte Carlo return PPO bootstraps.
        value_targets: list[float] = []
        # The deck of the seat each step's decision was asked of.
        decks: list[str] = []
        for trajectory_index, trajectory in enumerate(trajectories):
            for step_index, step in enumerate(trajectory["steps"]):
                if not step.get("teacher"):
                    continue
                step["_transaction_key"] = self._transaction_key(trajectory_index, step_index, step)
                samples.append(step)
                decks.append(seat_deck(trajectory, step, self.config.learner_deck))
                value_targets.append(
                    self.reward_model.terminal(
                        trajectory.get("winner"),
                        int(step["player"]),
                        trajectory.get("left"),
                        trajectory.get("ends"),
                    )
                    if trajectory.get("terminal")
                    else self.reward_model.cutoff()
                )
        if not samples:
            raise RuntimeError("The imitation-only update collected no teacher actions.")
        # The first step of every transaction: where the value head has a
        # target, here as in PPO, and so where it is measured.
        starts: list[int] = []
        opened: set[object] = set()
        for index, step in enumerate(samples):
            if step["_transaction_key"] not in opened:
                opened.add(step["_transaction_key"])
                starts.append(index)
        value_weight = float(self.config.imitation_value_weight)
        # The transactions whose first step carries the duel's outcome as the
        # head's target: all of them, or so many of each seat's in a duel. A
        # duel has one outcome, and every transaction more tells the duel
        # again where it should tell a position.
        positions = int(self.config.imitation_value_positions)
        carrying = self._carrying(samples, starts, positions)
        # The searched games' steps, beside the teacher's own: none of them
        # carries the value's target (`_carrying`).
        searched_any = any(step.get("searched") for step in samples)
        detach_value = bool(self.config.imitation_value_detach)
        # A teacher that is a network: what it gives every answer is told
        # beside the model's, and is the target when the model is to learn
        # its distribution and not its choice alone.
        teachers = self.teachers
        soft = bool(teachers) and self.config.imitation_teacher_targets == "distribution"

        def forward(
            chunk: list[dict[str, Any]], places: list[int], asked: bool = True
        ) -> tuple[torch.Tensor, torch.Tensor, Any]:
            # The learner's call where a gradient is taken (`learner`).
            model = self.learner if torch.is_grad_enabled() else self.model
            if teachers:
                # One batch for the networks: the teachers' where what they
                # give the answers is asked for.
                given = self._input(chunk)
                taught = None
                if asked:
                    with torch.no_grad():
                        taught = self._taught(given, [decks[place] for place in places])
                logits, values = apart.called(
                    lambda part: model(part, detach_value=detach_value),
                    given,
                    apart.SCORES,
                    there=True,
                )
                return logits, values, taught
            if detach_value:
                return (*self.forward_steps(model, chunk, detach_value=True), None)
            return (*self.forward_steps(model, chunk), None)

        self.model.eval()
        agreed: list[bool] = []
        # Where the game imitated left its pilot's answer, a recorded duel
        # or a teacher's own: how many decisions, and at how many the
        # model's first choice is the answer the game played or still the
        # pilot's.
        recorded = any("pilot_chosen" in step for step in samples)
        departures = departures_followed = departures_refused = 0
        predicted_values: list[float] = [0.0] * len(samples)
        # How far the model's answers are from the teacher's, a decision,
        # and how far the teacher is from sure of its own.
        divergences: list[float] = []
        entropies: list[float] = []
        # At the searched games' corrections: whether the model's first choice
        # is the search's answer, and the chance it gives it.
        searched_agreed: list[bool] = []
        searched_chances: list[float] = []
        with torch.no_grad():
            for places in self._minibatches(samples):
                chunk = [samples[place] for place in places]
                logits, values, taught = forward(chunk, places)
                if taught is not None:
                    own = self._teacher_cross_entropy(taught, taught)
                    entropies.extend(own.tolist())
                    divergences.extend((self._teacher_cross_entropy(logits, taught) - own).tolist())
                for predicted, step in zip(logits.argmax(dim=-1).tolist(), chunk):
                    agreed.append(int(predicted) == int(step["chosen"]))
                    played = int(step.get("executed_chosen", step["chosen"]))
                    pilot = step.get("pilot_chosen", played)
                    if pilot != played:
                        departures += 1
                        departures_followed += int(predicted) == played
                        departures_refused += int(predicted) == pilot
                corrected = self._corrections(chunk)
                if corrected is not None:
                    rows, answers, _ = corrected
                    chances = torch.softmax(logits[rows].float(), dim=-1)
                    searched_chances.extend(chances.gather(1, answers[:, None]).squeeze(1).tolist())
                    searched_agreed.extend((logits[rows].argmax(dim=-1) == answers).tolist())
                for place, value in zip(places, values.tolist(), strict=True):
                    predicted_values[place] = value
        self.model.train()
        losses: list[float] = []
        value_losses: list[float] = []
        for _ in range(self.config.ppo_epochs):
            for indices in self._chunks(
                [
                    PreparedSample(step, 0.0, target, target, False)
                    for step, target in zip(samples, value_targets, strict=True)
                ],
                list(range(len(samples))),
                self.config.minibatch,
            ):
                chunk = [samples[index] for index in indices]
                # What the teachers give the answers is the target of a
                # distribution alone: a choice is the one the game played.
                logits, values, taught = forward(chunk, indices, asked=soft)
                if soft:
                    loss = self._by_transaction(
                        self._teacher_cross_entropy(logits, taught, self._corrections(chunk)),
                        chunk,
                    )
                else:
                    chosen = torch.tensor([step["chosen"] for step in chunk], device=self.device)
                    loss = self._joint_imitation_loss(logits, chosen, chunk)
                losses.append(float(loss.detach()))
                if value_weight > 0.0:
                    # One value target per causal transaction, as in PPO.
                    _, roots, root_indices = self._joint_groups(
                        [
                            {"_transaction_key": step.get("_transaction_key", ("step", index))}
                            for step, index in zip(chunk, indices, strict=True)
                        ],
                        indices,
                    )
                    if positions or searched_any:
                        roots = roots[
                            torch.tensor(
                                [index in carrying for index in root_indices.tolist()],
                                dtype=torch.bool,
                            )
                        ]
                    roots = roots.to(self.device)
                    targets = torch.tensor(
                        [value_targets[index] for index in indices],
                        dtype=values.dtype,
                        device=self.device,
                    )
                    # A batch may hold none of the transactions that carry it.
                    if len(roots):
                        value_loss = torch.nn.functional.mse_loss(values[roots], targets[roots])
                        value_losses.append(float(value_loss.detach()))
                        loss = loss + value_weight * value_loss
                # Its losses are read at each step already: one gone non-finite stops the
                # run before the step (experiments/2026-12-03-floor-by-chance.md).
                if not math.isfinite(losses[-1]) or not all(
                    math.isfinite(value) for value in value_losses[-1:]
                ):
                    raise FloatingPointError(
                        "An imitation update's loss went non-finite: the run stops before its step"
                    )
                self._step(loss)
        departure_metrics: dict[str, float] = {}
        if recorded:
            departure_metrics["imitation_departures"] = float(departures)
        if departures:
            # Measured before this update's optimization, like agreement.
            departure_metrics["imitation_model_departure_agreement"] = (
                departures_followed / departures
            )
            departure_metrics["imitation_model_departure_pilot_agreement"] = (
                departures_refused / departures
            )
        # Deck by deck, where the learner's seat plays several: the same
        # agreement, measured before this update's optimization.
        deck_metrics: dict[str, Any] = {}
        if 1 < len(set(decks)) <= DECK_METRICS_AT_MOST:
            by_deck: dict[str, list[bool]] = defaultdict(list)
            for deck, same in zip(decks, agreed, strict=True):
                by_deck[str(deck)].append(same)
            deck_metrics["imitation_model_teacher_agreement_by_deck"] = {
                deck: sum(found) / len(found) for deck, found in sorted(by_deck.items())
            }
            deck_metrics["imitation_samples_by_deck"] = {
                deck: float(len(found)) for deck, found in sorted(by_deck.items())
            }
        # The searched games' decisions apart from the teacher's own: the
        # model's agreement is told of the teacher's games alone.
        live = [
            same for same, step in zip(agreed, samples, strict=True) if not step.get("searched")
        ]
        searched_metrics: dict[str, float] = {}
        if searched_any:
            searched_metrics = {
                "imitation_searched_samples": float(len(samples) - len(live)),
                "imitation_searched_corrections": float(len(searched_agreed)),
                # Measured before this update's optimization, like agreement.
                "imitation_model_searched_agreement": (
                    sum(searched_agreed) / len(searched_agreed) if searched_agreed else 0.0
                ),
                "imitation_model_searched_chance": (
                    sum(searched_chances) / len(searched_chances) if searched_chances else 0.0
                ),
            }
        teacher_metrics: dict[str, float] = {}
        if teachers:
            # Measured before this update's optimization, like agreement: in
            # nats a decision, the divergence of the teacher's answers from
            # the model's, and the entropy of the teacher's own.
            teacher_metrics = {
                "imitation_teacher_divergence": sum(divergences) / len(divergences),
                "imitation_teacher_entropy": sum(entropies) / len(entropies),
            }
        return {
            **departure_metrics,
            **teacher_metrics,
            "samples": float(len(samples)),
            "imitation_loss": sum(losses) / max(1, len(losses)),
            "imitation_value_weight": value_weight,
            "imitation_value_loss": sum(value_losses) / max(1, len(value_losses)),
            "imitation_transactions": float(len(starts)),
            # The transactions that carried the outcome as the head's target.
            "imitation_value_targets": float(len(carrying)) if value_weight > 0.0 else 0.0,
            # Beside the explained variance below, which a head too sure of
            # itself loses though it ranks the positions rightly.
            "imitation_value_correlation": self._correlation(
                [value_targets[index] for index in starts],
                [predicted_values[index] for index in starts],
            ),
            # Measured before this update's optimization, like agreement, and
            # at the transactions' first steps: the head is trained on no other.
            "imitation_value_explained_variance": self._explained_variance(
                [value_targets[index] for index in starts],
                [predicted_values[index] for index in starts],
            ),
            "imitation_teacher_agreement": (
                sum(
                    int(int(step.get("executed_chosen", step["chosen"])) == int(step["chosen"]))
                    for step in samples
                )
                / len(samples)
            ),
            "imitation_model_teacher_agreement": sum(live) / max(1, len(live)),
            **searched_metrics,
            **deck_metrics,
            "warmup": 1.0,
        }

    def objective(
        self,
        samples: list[PreparedSample],
        advantages: torch.Tensor,
        indices: list[int],
        *,
        teacher_imitation_weight: float = 0.0,
        value_carrying: set[int] | None = None,
        thinned: Thinned | None = None,
    ) -> ObjectiveBatch:
        """Evaluate exactly the objective used by production and diagnostics.

        ``value_carrying`` holds the samples at which the value head is
        taught, among the first of every transaction: all of them when left
        out (``ppo_value_positions``).  ``thinned`` says how many times each
        transaction counts, where the surest are thinned (`_thinned`).
        """
        chunk = [samples[index].step for index in indices]
        card = None
        belief = None
        state = targets = None
        distilled = [place for place, step in enumerate(chunk) if step.get("_distilled")]
        batch = None
        if self.card_head is None and self.belief_head is None:
            if distilled:
                batch = self._input(chunk)
                logits, values = apart.called(self.learner, batch, apart.SCORES, there=True)
            else:
                with span("forward"):
                    logits, values = self.forward_steps(self.learner, chunk)
            actions = copies.tensor([step["chosen"] for step in chunk], self.device)
        else:
            # The network's own parts, which the head that learns how cards
            # work reads, from the same pass.
            batch = self._input(chunk)
            logits, values, state, tokens, action = apart.called(
                self.model.parts, batch, apart.PARTS
            )
            actions = copies.tensor([step["chosen"] for step in chunk], self.device)
            labels = labels_of(batch) if self.card_head is not None else None
            if labels is not None:
                weight = self.card_head_weight
                answers = scaled(chosen_answers(action, actions), weight)
                card = card_loss(
                    self.card_head, scaled(state, weight), scaled(tokens, weight), answers, labels
                )
            targets = targets_of(batch) if self.belief_head is not None else None
            if targets is not None:
                belief = belief_loss(
                    self.belief_head, scaled(state, self.belief_head_weight), targets
                )
        # Each of the step's numbers to the card without waiting for it
        # (`copies`).
        old = copies.tensor([step["log_prob"] for step in chunk], self.device)
        # What the value head is taught: PPO's return, or the duel's result.
        result = self.config.ppo_value_target == "result"
        returns = copies.tensor(
            [
                samples[index].terminal_return if result else samples[index].return_
                for index in indices
            ],
            self.device,
        )
        ppo_config = PpoConfig(
            clip_epsilon=self.config.clip_epsilon,
            entropy_coefficient=self._entropy_coefficient,
            value_coefficient=self.config.value_coefficient,
            rollout_temperature=self.config.rollout_temperature,
            logits_threshold=self._logits_threshold,
            rare_weight=self.config.rare_weight,
        )
        group_ids, root_positions, root_indices = self._joint_groups(chunk, indices)
        value_roots = None
        if value_carrying is not None:
            value_roots = copies.tensor(
                [
                    place
                    for place, index in enumerate(root_indices.tolist())
                    if index in value_carrying
                ],
                self.device,
                torch.long,
            )
        forced = forced_weights = None
        if self.config.floor > 0.0:
            # The transactions whose first answer the floor forced, and what each is learned
            # from where its advantage is under zero (`floor`); -1 marks the others.
            weights = [
                float(chunk[root].get("floor_weight", -1.0)) for root in root_positions.tolist()
            ]
            forced = copies.tensor([weight >= 0.0 for weight in weights], self.device, torch.bool)
            forced_weights = copies.tensor([max(weight, 0.0) for weight in weights], self.device)
        elif self.config.odd_share > 0.0:
            # Those of the odd turns: bounded where their advantage is under zero as a floor's
            # are, and learned from in full (`usual`).
            forced = copies.tensor(
                ["odd" in chunk[root] for root in root_positions.tolist()], self.device, torch.bool
            )
            forced_weights = torch.ones(len(forced), device=self.device)
        counted = None
        if thinned is not None:
            counted = [thinned.counted.get(index, thinned.once) for index in root_indices.tolist()]
        openness = None
        if self.config.decided_entropy is not None:
            # By what the seat put the duel's end at when it answered, at the transaction's first
            # decision: the value is taught at no other (`ppo.open_still`).
            openness = copies.tensor(
                [
                    open_still(float(samples[index].step["value"]), self.config.decided_entropy)
                    for index in root_indices.tolist()
                ],
                self.device,
            )
        group_ids = copies.moved(group_ids, self.device)
        root_positions = copies.moved(root_positions, self.device)
        root_indices = copies.moved(root_indices, self.device)
        components = joint_ppo_loss_components(
            logits,
            actions,
            old,
            group_ids,
            root_positions,
            advantages[root_indices],
            returns[root_positions],
            values,
            ppo_config,
            value_roots=value_roots,
            forced=forced,
            forced_weights=forced_weights,
            counted=None if counted is None else copies.tensor(counted, self.device),
            openness=openness,
        )
        if openness is not None:
            components["duel_open"] = openness.mean()
        if self.config.branched:
            # Every answer of a branched decision pushed by its lead a turn on (`branches`),
            # added to the policy loss as a transaction's term.
            found = branch_term(
                logits,
                chunk,
                self.config.rollout_temperature,
                self.config.branch_points,
                self.config.branch_pairs,
            )
            if found is not None:
                term, told = found
                # A branched decision's transaction is never thinned: it counts once.
                once = 1.0 if thinned is None else thinned.once
                transactions = max(1, int(root_positions.numel()))
                weighted = self.config.branch_weight * once * term / transactions
                components["policy_ppo"] = components["policy"]
                components["branch_term"] = weighted
                components["policy"] = components["policy"] + weighted
                components["total"] = components["total"] + weighted
                components.update(told)
            components["below_floor"], components["below_floor_decisions"] = below_floor(
                logits, chunk, self.config.rollout_temperature
            )
        if self.config.tidy_share:
            # Each pair told apart by its waste (`tidy`), as so many transactions' terms.
            taught = tidy_term(logits, chunk, self.config.rollout_temperature)
            if taught is not None:
                term, told = taught
                once = 1.0 if thinned is None else thinned.once
                transactions = max(1, int(root_positions.numel()))
                weighted = self.config.tidy_weight * once * term / transactions
                components["policy_ppo"] = components["policy"]
                components["tidy_term"] = weighted
                components["policy"] = components["policy"] + weighted
                components["total"] = components["total"] + weighted
                components.update(told)
        if self.config.policy_loss_weight != 1.0:
            components["total"] = (
                self.config.policy_loss_weight * components["policy"]
                + components["weighted_value"]
                + components["weighted_entropy"]
            )
        teacher_targets = [
            (position, step["teacher_chosen"])
            for position, step in enumerate(chunk)
            if "teacher_chosen" in step
        ]
        imitation_loss = None
        if teacher_targets and teacher_imitation_weight > 0.0:
            positions = copies.tensor([item[0] for item in teacher_targets], self.device)
            targets = copies.tensor([item[1] for item in teacher_targets], self.device)
            teacher_steps = [chunk[item[0]] for item in teacher_targets]
            imitation_loss = self._joint_imitation_loss(logits[positions], targets, teacher_steps)
        distill_loss = divergences = second = None
        by_network: dict[int, torch.Tensor] | None = None
        if distilled and self.reference is not None:
            # The model's answers against a frozen network's at those decisions:
            # each one's divergence, summed, over the minibatch's transactions,
            # as PPO weighs a transaction. A decision is asked of the network
            # its duel is held to (`_held_to`).
            networks = {0: self.reference, 1: self.second_reference}
            networks.update(
                {2 + index: teacher for index, teacher in enumerate(self.distill_teachers)}
            )
            # The decisions by the network each is held to, in the networks'
            # order, found in one pass over them: a minibatch holds decisions
            # of hundreds of teachers, and a pass, a copy, a gather and a
            # dozen small operations for each took half of the pass of a
            # student of 256 (2026-12-07). Each decision's divergence is its
            # own row's, worked out in one call for all of them, and each
            # network's sum is that of its own rows, as before.
            by_network = {}
            groups: dict[int, list[int]] = defaultdict(list)
            for place in distilled:
                groups[int(chunk[place].get("_held_to", 0))].append(place)
            held = [
                (held_to, places)
                for held_to, places in sorted(groups.items())
                if networks.get(held_to) is not None
            ]
            if held:
                order = [place for _, places in held for place in places]
                spans: list[tuple[int, int, int]] = []
                for held_to, places in held:
                    start = spans[-1][2] if spans else 0
                    spans.append((held_to, start, start + len(places)))
                rows = copies.tensor(order, self.device)
                with torch.no_grad():
                    if self._answers is not None:
                        # Asked before the update's minibatches (`_frozen_answers`).
                        taught = copies.moved(
                            self._answers.gathered(
                                [indices[place] for place in order], logits.shape[1]
                            ),
                            self.device,
                        )
                    else:
                        # Each network is asked its decisions alone: each array
                        # of the input has a decision in each of its rows.
                        taught = torch.cat(
                            [
                                apart.called(
                                    networks[held_to],
                                    {
                                        key: value[rows[start:end]]
                                        if value.shape[:1] == (len(chunk),)
                                        else value
                                        for key, value in batch.items()
                                    },
                                    apart.SCORES,
                                )[0]
                                for held_to, start, end in spans
                            ]
                        )
                    own = self._teacher_cross_entropy(taught, taught)
                crossed = self._teacher_cross_entropy(logits[rows], taught)
                divergences = (crossed - own).detach()
                by_network = {held_to: divergences[start:end] for held_to, start, end in spans}
                second = by_network.get(1)
                transactions = len({step["_transaction_key"] for step in chunk})
                # One sum of every network's rows. Each network's sum added up
                # was a slice, a sum and an addition for each of hundreds, in
                # the pass and again in the gradient (6% of a student's pass on
                # 2026-12-07): the gradient is the same to the bit, the loss's
                # value the same to its last digits.
                distill_loss = crossed.sum() / transactions
        return ObjectiveBatch(
            components,
            imitation_loss,
            len(teacher_targets),
            logits,
            values,
            chunk,
            None if card is None else card[0],
            None if card is None else card[1],
            distill_loss,
            divergences,
            second,
            distill_by_network=by_network,
            belief_loss=None if belief is None else belief[0],
            belief_parts=None if belief is None else belief[1],
            belief_state=None if belief is None else state,
            belief_targets=None if belief is None else targets,
            counted=counted,
        )

    def forward_steps(
        self,
        model: torch.nn.Module,
        steps: list[dict[str, Any]],
        *,
        detach_value: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The model's answers to ``steps``, read where their decisions are kept,
        a minibatch padded far past what its decisions hold given apart (`apart`);
        with ``detach_value`` its value head reads the state and no gradient of
        its own reaches it."""
        call = (lambda given: model(given, detach_value=True)) if detach_value else model
        # What the minibatch holds is laid out as the learner reads it.
        own = model is self.model or model is self.learner
        return apart.called(call, self._input(steps), apart.SCORES, there=own)

    def _input(self, steps: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """The batch the model is given for ``steps``, built where their
        decisions are kept."""
        if self.kept is None:
            raise RuntimeError("these decisions are kept in a pool the optimizer was not given")
        rows = [int(step["row"]) for step in steps]
        ahead = self._ahead.pop(tuple(rows), None)
        if ahead is None and self._builder is not None:
            # In a pass the pool is asked by the threads that build ahead.
            ahead = self._builder.submit(self.kept, rows)
        if ahead is None:
            return self.kept(rows)
        asked = time.perf_counter()
        with span("the minibatch"):
            batch = ahead.result()
        self.waited_for_minibatches += time.perf_counter() - asked
        return batch

    @staticmethod
    def _joint_groups(
        chunk: list[dict[str, Any]], indices: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        keys: dict[object, int] = {}
        group_ids: list[int] = []
        roots: list[int] = []
        root_indices: list[int] = []
        for position, (step, sample_index) in enumerate(zip(chunk, indices)):
            key = step["_transaction_key"]
            group = keys.get(key)
            if group is None:
                group = len(keys)
                keys[key] = group
                roots.append(position)
                root_indices.append(sample_index)
            group_ids.append(group)
        return (
            torch.tensor(group_ids, dtype=torch.long),
            torch.tensor(roots, dtype=torch.long),
            torch.tensor(root_indices, dtype=torch.long),
        )

    @staticmethod
    def _joint_imitation_loss(
        logits: torch.Tensor, chosen: torch.Tensor, steps: list[dict[str, Any]]
    ) -> torch.Tensor:
        losses = torch.nn.functional.cross_entropy(logits, chosen, reduction="none")
        return PpoOptimizer._by_transaction(losses, steps)

    def _taught(self, given: dict[str, torch.Tensor], decks: list[str]) -> torch.Tensor:
        """What the teacher of each decision's deck gives its answers: a batch
        of one teacher's decisions is given to it whole, whichever decks it
        teaches (one network teaches the 613 lists)."""
        by_teacher: dict[int, list[int]] = {}
        teachers: dict[int, torch.nn.Module] = {}
        for row, deck in enumerate(decks):
            teacher = self._teacher_of(deck)
            teachers[id(teacher)] = teacher
            by_teacher.setdefault(id(teacher), []).append(row)
        if len(by_teacher) == 1:
            taught, _ = apart.called(next(iter(teachers.values())), given, apart.SCORES)
            return taught
        found: torch.Tensor | None = None
        for key, held in by_teacher.items():
            rows = torch.tensor(held, device=self.device)
            part, _ = apart.called(
                teachers[key],
                {name: value[rows] for name, value in given.items()},
                apart.SCORES,
            )
            if found is None:
                found = part.new_empty((len(decks), *part.shape[1:]))
            found[rows] = part
        assert found is not None
        return found

    def _frozen_answers(self, samples: list[PreparedSample]) -> FrozenAnswers | None:
        """What each frozen network, the reference, the second and every teacher,
        answers at the decisions held to it, asked once for the update in calls of
        `FROZEN_BATCH` decisions, where a minibatch would ask each network it holds
        a decision of: with a teacher for each of hundreds of decks, a minibatch
        holds decisions of hundreds of them. A network kept off the card
        (`TrainerConfig.resident_teachers`) is brought to it for its decisions, the
        next one's copy made while the one before answers (`rotation.in_turns`). The
        answers are what a call on a minibatch would give, but for the last digits
        of a batch of other decisions; none where the run holds nothing. Where the
        duels are played again from a record (`distill_records`), the scores recorded
        beside each answer, no network asked."""
        if self.reference is None:
            return None
        held: dict[int, list[int]] = defaultdict(list)
        for index, sample in enumerate(samples):
            if sample.step.get("_distilled"):
                held[int(sample.step.get("_held_to", 0))].append(index)
        if not held:
            return None
        recorded = [
            index
            for indices in held.values()
            for index in indices
            if "frozen_scores" in samples[index].step
        ]
        if recorded:
            # Played again from a record (`distill_records`): the scores recorded
            # beside each answer, no network asked.
            if len(recorded) != sum(len(indices) for indices in held.values()):
                raise RuntimeError("an update holds decisions with recorded scores and without")
            # Each decision's place and length written into a list, not into a
            # tensor a decision at a time.
            places = [-1] * len(samples)
            counts = [0] * len(samples)
            parts = []
            filled = 0
            for index in sorted(recorded):
                scores = samples[index].step["frozen_scores"]
                parts.append(scores)
                places[index] = filled
                counts[index] = len(scores)
                filled += len(scores)
            return FrozenAnswers(
                torch.cat(parts).float(),
                torch.tensor(places, dtype=torch.long),
                torch.tensor(counts, dtype=torch.long),
                0,
            )
        networks = {0: self.reference, 1: self.second_reference}
        networks.update({2 + index: teacher for index, teacher in enumerate(self.distill_teachers)})
        asked = [
            (networks[held_to], indices)
            for held_to, indices in sorted(held.items())
            if networks.get(held_to) is not None
        ]
        parts: list[torch.Tensor] = []
        offsets = torch.full((len(samples),), -1, dtype=torch.long)
        lengths = torch.zeros(len(samples), dtype=torch.long)
        filled = calls = 0
        # Each network in its turn, the next one kept off the card brought to it
        # while this one answers (`rotation.in_turns`).
        turns = in_turns([network for network, _ in asked], self.device)
        for network, (_, indices) in zip(turns, asked, strict=True):
            with torch.no_grad():
                for start in range(0, len(indices), FROZEN_BATCH):
                    part = indices[start : start + FROZEN_BATCH]
                    given = self._input([samples[index].step for index in part])
                    scores = apart.called(network, given, apart.SCORES)[0].float().cpu()
                    offered = given["action_mask"].sum(1).cpu()
                    calls += 1
                    for row, index in enumerate(part):
                        width = max(1, int(offered[row]))
                        parts.append(scores[row, :width])
                        offsets[index] = filled
                        lengths[index] = width
                        filled += width
        if not parts:
            return None
        return FrozenAnswers(torch.cat(parts), offsets, lengths, calls)

    def _teacher_of(self, deck: str) -> torch.nn.Module:
        if deck not in self.teachers:
            raise RuntimeError(f"No teacher plays {deck}")
        return self.teachers[deck]

    @staticmethod
    def _teacher_cross_entropy(
        logits: torch.Tensor,
        taught: torch.Tensor,
        corrections: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    ) -> torch.Tensor:
        """A decision's cross-entropy of the answers ``logits`` gives against
        the probabilities a teacher's ``taught`` gives them: its entropy when
        the two are the same, and more than it by their divergence. With
        ``corrections`` (rows, answers, a weight: `_corrections`), the target
        of each row named is that weight on its answer and the rest the
        teacher's distribution."""
        offered = torch.isfinite(taught)
        log_probabilities = torch.log_softmax(logits, dim=-1).masked_fill(~offered, 0.0)
        target = torch.softmax(taught, dim=-1)
        if corrections is not None:
            rows, answers, weight = corrections
            if not bool(offered[rows, answers].all()):
                raise ValueError("a searched answer is not among the answers its decision offers")
            target = target.clone()
            target[rows] = target[rows] * (1.0 - weight)
            target[rows, answers] += weight
        return -(target * log_probabilities).sum(dim=-1)

    def _corrections(
        self, chunk: list[dict[str, Any]]
    ) -> tuple[torch.Tensor, torch.Tensor, float] | None:
        """The rows of ``chunk`` that a searched game corrects (`searched_answer`), the
        search's answer at each and the share of the target it has: none where it holds none."""
        rows = [place for place, step in enumerate(chunk) if "searched_answer" in step]
        if not rows:
            return None
        answers = [int(chunk[place]["searched_answer"]) for place in rows]
        return (
            torch.tensor(rows, device=self.device),
            torch.tensor(answers, device=self.device),
            float(self.config.searched_weight),
        )

    @staticmethod
    def _by_transaction(losses: torch.Tensor, steps: list[dict[str, Any]]) -> torch.Tensor:
        """One loss for the steps of a batch: a transaction's is the sum of
        its steps', and the batch's the mean of its transactions'."""
        keys: dict[object, int] = {}
        group_ids: list[int] = []
        for index, step in enumerate(steps):
            key = step.get("_transaction_key", ("step", index))
            group_ids.append(keys.setdefault(key, len(keys)))
        ids = torch.tensor(group_ids, dtype=torch.long, device=losses.device)
        grouped = torch.zeros(len(keys), dtype=losses.dtype, device=losses.device)
        grouped.index_add_(0, ids, losses)
        return grouped.mean()

    def _broad(self, steps: list[dict[str, Any]]) -> set[int]:
        """The places among ``steps`` of decisions far wider than the others
        (``apart.WIDE`` answers, a card to name), where the pool tells."""
        if self.widths is None:
            return set()
        placed = [(place, int(step["row"])) for place, step in enumerate(steps) if "row" in step]
        if not placed:
            return set()
        widths = self.widths([row for _, row in placed])
        return {
            place for (place, _), broad in zip(placed, apart.wide(widths), strict=True) if broad
        }

    def _minibatches(self, steps: list[dict[str, Any]]) -> list[list[int]]:
        """The places of ``steps`` in minibatches of the configured size, in
        their order, the decisions far wider than the others each in a
        minibatch of its own after them: a batch pads every decision to its
        widest. Without such decisions, the minibatches are as ever."""
        broad = self._broad(steps)
        size = self.config.minibatch
        ordinary = [place for place in range(len(steps)) if place not in broad]
        chunks = [ordinary[start : start + size] for start in range(0, len(ordinary), size)]
        return chunks + [[place] for place in sorted(broad)]

    def _thinned(self, samples: list[PreparedSample], epoch: int) -> Thinned | None:
        """What an epoch trains on where the surest transactions are thinned
        (`TrainerConfig.thin_sure`), or none where they are not.

        A transaction whose answers were drawn at the chance asked for or
        over, all of them together, moves the answers next to nothing: the
        push on a score is what its answer's chance leaves of 1. Of these one
        in so many is trained on, drawn at random, and counts for as many in
        the policy's loss and the entropy bonus, so that both are in
        expectation what they are with every one; one drawn at less is always
        trained on, a rare answer at a decision the network is sure of among
        them. The value is taught at those trained on, each once: another mix
        of decisions, each taught what it was. One that is branched
        (`branches`), told apart by its waste (`tidy`) or whose answer a
        floor forced is never thinned."""
        if self.config.thin_sure is None:
            return None
        chance, one_in = self.config.thin_sure
        units: dict[object, list[int]] = {}
        for index, sample in enumerate(samples):
            units.setdefault(sample.step["_transaction_key"], []).append(index)
        least = math.log(chance)
        sure = [
            members
            for members in units.values()
            if sum(samples[index].step["log_prob"] for index in members) >= least
            and not any(
                any(name in samples[index].step for name in ("branch", "tidied", "floor_weight"))
                for index in members
            )
        ]
        kept = -(-len(sure) // one_in)
        if kept == len(sure):
            return Thinned(list(range(len(samples))), {}, 1.0)
        seed = int(self.config.seed) * 1_000_003 + self._shuffle_update * 10_007 + epoch
        taken = set(random.Random(seed ^ 0x54484E44).sample(range(len(sure)), kept))
        out: set[int] = set()
        stands: list[int] = []
        for place, members in enumerate(sure):
            if place in taken:
                stands.append(members[0])
            else:
                out.update(members)
        # The mean over those trained on of how many transactions each stands for.
        mean = len(units) / (len(units) - len(sure) + kept)
        return Thinned(
            [index for index in range(len(samples)) if index not in out],
            dict.fromkeys(stands, len(sure) / kept / mean),
            1.0 / mean,
        )

    def _chunks(
        self, samples: list[PreparedSample], indices: list[int], size: int
    ) -> list[list[int]]:
        units: dict[object, list[int]] = {}
        for index in indices:
            key = samples[index].step.get("_transaction_key", ("sample", index))
            units.setdefault(key, []).append(index)
        # A transaction with a decision far wider than the others is a
        # minibatch of its own, after the others: its decisions are one action
        # to the optimizer and stay together, and a batch pads every decision
        # to its widest.
        broad = {
            indices[place] for place in self._broad([samples[index].step for index in indices])
        }
        unit_values = list(units.values())
        generator = torch.Generator(device="cpu")
        shuffle_seed = (
            int(self.config.seed) * 1_000_003
            + self._shuffle_update * 10_007
            + self._shuffle_sequence
        ) % (2**63 - 1)
        self._shuffle_sequence += 1
        generator.manual_seed(shuffle_seed)
        order = torch.randperm(len(unit_values), generator=generator).tolist()
        shuffled = [unit_values[position] for position in order]
        chunks: list[list[int]] = []
        apart_: list[list[int]] = []
        current: list[int] = []
        for unit in shuffled:
            if broad and any(index in broad for index in unit):
                apart_.append(unit)
                continue
            if current and len(current) + len(unit) > size:
                chunks.append(current)
                current = []
            current.extend(unit)
        if current:
            chunks.append(current)
        return chunks + apart_

    @staticmethod
    def _normalize_advantages(values: torch.Tensor) -> torch.Tensor:
        return (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-8)

    @staticmethod
    def _explained_variance(returns: list[float], values: list[float]) -> float:
        if len(returns) < 2:
            return 0.0
        targets = torch.tensor(returns)
        predictions = torch.tensor(values)
        variance = targets.var(unbiased=False)
        if float(variance) <= 1e-12:
            return 0.0
        return float(1.0 - (targets - predictions).var(unbiased=False) / variance)

    @staticmethod
    def _correlation(returns: list[float], values: list[float]) -> float:
        if len(returns) < 2:
            return 0.0
        targets = torch.tensor(returns)
        predictions = torch.tensor(values)
        spread = targets.std(unbiased=False) * predictions.std(unbiased=False)
        if float(spread) <= 1e-12:
            return 0.0
        centred = (targets - targets.mean()) * (predictions - predictions.mean())
        return float(centred.mean() / spread)

    def _branch_probe(self, samples: list[PreparedSample]) -> dict[str, Any] | None:
        """The gaps between the answers of the update's branched decisions and their first
        choices, and between every answer and the first choice at as many first decisions of
        the kinds branched that were not, read before the update's steps (`branches.moved`):
        what the update moves them by is read after them. None where no decision of the update
        was branched."""
        steps = [sample.step for sample in samples]
        branched, others = branches.probed(steps)
        if not branched:
            return None
        chosen = [steps[place] for place in [*branched, *others]]
        logits = self._probe_logits(chosen)
        pairs = branches.pairs_of(logits, chosen, len(branched), self.config.branch_points)
        return {
            "steps": chosen,
            "pairs": pairs,
            "before": branches.gaps(logits, pairs, self.config.rollout_temperature),
        }

    def _probe_logits(self, steps: list[dict[str, Any]]) -> torch.Tensor:
        """The network's scores at ``steps``, a minibatch at a time, nothing learned from them."""
        found = []
        with torch.no_grad():
            for start in range(0, len(steps), self.config.minibatch):
                logits, _ = self.forward_steps(
                    self.learner, steps[start : start + self.config.minibatch]
                )
                found.append(logits.float())
        width = max(part.shape[1] for part in found)
        return torch.cat(
            [
                torch.nn.functional.pad(part, (0, width - part.shape[1]), value=-torch.inf)
                for part in found
            ]
        )

    def _belief_gradients(
        self, components: dict[str, Any], objective: ObjectiveBatch
    ) -> dict[str, Any]:
        """The size of the gradient the head that guesses the hidden cards would give the
        network at a weight of 1, beside the size of the policy loss's as the total takes it,
        and how alike their directions are, at one minibatch: what its weight is fixed by
        (experiments/2026-12-17-kept-cards-and-belief-head.md)."""
        assert objective.belief_state is not None and objective.belief_targets is not None
        weights = [weight for weight in self.model.parameters() if weight.requires_grad]
        unweighted, _ = belief_loss(
            self.belief_head, objective.belief_state, objective.belief_targets
        )
        head = torch.autograd.grad(unweighted, weights, retain_graph=True, allow_unused=True)
        policy = torch.autograd.grad(
            self.config.policy_loss_weight * components["policy"],
            weights,
            retain_graph=True,
            allow_unused=True,
        )
        pairs = [
            (
                torch.zeros_like(weight) if one is None else one,
                torch.zeros_like(weight) if two is None else two,
            )
            for weight, one, two in zip(weights, policy, head, strict=True)
        ]
        dot = sum((one.float() * two.float()).sum() for one, two in pairs)
        policy_norm = torch.sqrt(sum(one.float().pow(2).sum() for one, _ in pairs))
        head_norm = torch.sqrt(sum(two.float().pow(2).sum() for _, two in pairs))
        return {
            "belief_head_gradient_norm": head_norm,
            "belief_head_policy_gradient_norm": policy_norm,
            "belief_head_gradient_cosine": dot / (policy_norm * head_norm).clamp_min(1e-12),
        }

    def _branch_gradients(self, components: dict[str, Any], of: str = "branch") -> dict[str, Any]:
        """The size of the gradient the branched decisions' term (or that of the pairs told apart
        by their waste, ``of`` "tidy") gives the network, beside the size of PPO's policy loss's,
        and how alike their directions are, at one minibatch."""
        weights = [weight for weight in self.model.parameters() if weight.requires_grad]
        ppo = torch.autograd.grad(
            components["policy_ppo"], weights, retain_graph=True, allow_unused=True
        )
        term = torch.autograd.grad(
            components[f"{of}_term"], weights, retain_graph=True, allow_unused=True
        )
        pairs = [
            (
                torch.zeros_like(weight) if one is None else one,
                torch.zeros_like(weight) if two is None else two,
            )
            for weight, one, two in zip(weights, ppo, term, strict=True)
        ]
        dot = sum((one.float() * two.float()).sum() for one, two in pairs)
        ppo_norm = torch.sqrt(sum(one.float().pow(2).sum() for one, _ in pairs))
        term_norm = torch.sqrt(sum(two.float().pow(2).sum() for _, two in pairs))
        return {
            f"{of}_gradient_norm": term_norm,
            "policy_ppo_gradient_norm": ppo_norm,
            f"{of}_gradient_cosine": dot / (ppo_norm * term_norm).clamp_min(1e-12),
        }

    def _branch_metrics(
        self,
        sums: dict[str, list[Any]],
        decisions: int,
        floor_decisions: int,
        gradients: dict[str, Any],
        probe: dict[str, Any] | None,
    ) -> dict[str, float]:
        """What the branched decisions' term did over an update (`branches`)."""
        found: dict[str, float] = {"branch_trained": float(decisions)}
        for name in (
            "branch_answers",
            "branch_large",
            "branch_up",
            "branch_down",
            "branch_floored",
            "branch_push",
            "branch_push_up",
            "branch_push_down",
        ):
            found[name] = float(sum(sums.get(name, [])))
        steps = max(1, len(sums.get("branch_term", [])))
        found["branch_term"] = float(sum(sums.get("branch_term", []))) / steps
        found["policy_ppo"] = float(sum(sums.get("policy_ppo", []))) / steps
        found["below_floor"] = float(sum(sums.get("below_floor", []))) / max(1, floor_decisions)
        found.update({name: float(value) for name, value in gradients.items()})
        if probe is not None:
            after = branches.gaps(
                self._probe_logits(probe["steps"]), probe["pairs"], self.config.rollout_temperature
            )
            found.update(branches.moved(probe["before"], after, probe["pairs"][3]))
        return found

    def _step(self, loss: torch.Tensor) -> torch.Tensor:
        """One step of the optimizer on ``loss``; the norm of the network's gradient before
        it was clipped, where it was worked out (not waited for)."""
        self.optimizer.zero_grad()
        if self.card_head_optimizer is not None:
            self.card_head_optimizer.zero_grad()
        if self.belief_head_optimizer is not None:
            self.belief_head_optimizer.zero_grad()
        with span("backward"):
            loss.backward()
        # Clipped to the run's norm (`TrainerConfig.max_grad_norm`), none at 0.
        with span("clip"):
            norm = clip_grad_norm_(self.model, self.config.max_grad_norm or math.inf)
        with span("optimizer"):
            self.optimizer.step()
        # The head's own parameters, where a minibatch taught it.
        if self.card_head_optimizer is not None and self.card_head is not None:
            taught = [p for p in self.card_head.parameters() if p.grad is not None]
            if taught:
                torch.nn.utils.clip_grad_norm_(taught, 1.0)
                self.card_head_optimizer.step()
        if self.belief_head_optimizer is not None and self.belief_head is not None:
            taught = [p for p in self.belief_head.parameters() if p.grad is not None]
            if taught:
                torch.nn.utils.clip_grad_norm_(taught, 1.0)
                self.belief_head_optimizer.step()
        return norm

"""Training, evaluation and progress-report CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from . import branches, managed
from .checkpoints import (
    ANSWER_READING,
    card_options,
    discard,
    finish,
    folded_pairing,
    load,
    saved_answer_layers,
    saved_answer_reading,
    saved_card_options,
    saved_card_rows,
    saved_layer_norm,
    saved_network_widths,
    saved_seat_view,
)
from .cli_parser import build_parser
from .config import (
    GAE_UNIT,
    GOLDEN_TRAINING_PROTOCOL,
    GROUPS_OVER,
    IN_FLIGHT_MINIBATCH,
    IN_FLIGHT_UPDATES,
    TrainerConfig,
)
from .edopro import play as play_at_a_table
from .edopro_review import review as review_a_duel
from .evaluation import summarize_results
from .evaluation_suite import (
    against_checkpoint,
    joined_evaluation_suites,
    load_evaluation_suite,
)
from .exploiters import read as read_exploiters
from .metrics import (
    evaluation_for,
    format_evaluation_suite_status,
    format_optimization_status,
    format_status,
    print_evaluation_suite_status,
    print_optimization_status,
    print_rich_status,
    read,
)
from .ppo_trainer import PpoTrainer
from .profiling import Watch, places, stretches
from .revisions import duel_revisions, trainer_revision
from .ring import RingStopped
from .rules import match as match_with_rules
from .run_repository import RunRepository, checkpoint_version
from .training_logging import CompositeLogger, JsonlLogger, StdoutLogger

DEFAULT_LEARNER = "blackwing"
EVALUATION_SUITES = Path("eval_suites")


def _latest_checkpoint(checkpoint_dir: Path) -> Path:
    """Return the latest numbered model checkpoint in one run directory."""
    return RunRepository(checkpoint_dir.parent).latest_checkpoint()


def _checkpoint_version(path: Path) -> int:
    return checkpoint_version(path)


def _resume_path(args: argparse.Namespace, checkpoint_dir: Path) -> Path | None:
    if args.continue_run:
        latest = _latest_checkpoint(checkpoint_dir)
        ring_learner = getattr(args, "ring_learner", None)
        if ring_learner is not None:
            # Every run of a ring goes on from the learner, the ring's last
            # run, which stands where each of them does (`ring.py`).
            learner = RunRepository(ring_learner).latest_checkpoint()
            if _checkpoint_version(learner) != _checkpoint_version(latest):
                raise ValueError(
                    f"The runs of a ring stand at different updates: {latest} and the "
                    f"learner's {learner}"
                )
            return learner
        return latest
    return args.resume


def _decks(trainer: PpoTrainer, identifiers: str) -> list[str]:
    """The decks a comma-separated list names, each checked against the pool."""
    names = [name.strip() for name in identifiers.split(",") if name.strip()]
    missing = sorted(set(names) - set(trainer.decks))
    if missing:
        raise ValueError(f"Unknown deck(s): {', '.join(missing)}")
    return names


def _suite_path(root: Path, requested: Path | None, learner: str) -> Path:
    """The requested suite, or the screen of the learner's deck."""
    if requested is not None:
        return requested.resolve()
    return (root.resolve() / EVALUATION_SUITES / f"ygo-policies-{learner}-screen.json").resolve()


def _training_suite(
    root: Path, requested: Path | None, learners: list[str]
) -> tuple[dict[str, Any], str]:
    """The suite a run is evaluated on, and where it is from: the requested
    one, or the screen of the learner's deck.  For a learner of several decks
    it is the screens of them all, each deck's games the ones its own screen
    deals."""
    if requested is not None or len(learners) == 1:
        path = _suite_path(root, requested, learners[0])
        return load_evaluation_suite(path), str(path)
    paths = [_suite_path(root, None, learner) for learner in learners]
    joined = joined_evaluation_suites([load_evaluation_suite(path) for path in paths])
    return joined, ", ".join(str(path) for path in paths)


# The games of the cases a suite plays together, at most (`evaluate-suite --together`).
TOGETHER = 16_384


def _case_asked(
    trainer: PpoTrainer, case: dict[str, Any], index: int, seed: int
) -> tuple[str, list[str], int, int, bool]:
    """What a suite's case, its ``index``-th, asks the trainer to play: the learner's deck, its
    opponents, the games against each, the seed they are dealt from and whether the checkpoint
    held is in the other seat (`PpoTrainer.evaluate_pool`)."""
    learner = _decks(trainer, str(case["learner"]))
    opponents = _decks(trainer, str(case["opponent"]))
    if len(learner) != 1 or not opponents:
        raise ValueError(f"Evaluation case {case['name']!r} needs one learner and an opponent")
    return (
        learner[0],
        opponents,
        int(case["games"]),
        seed + int(case.get("seed_index", index)) * 10_000_000,
        against_checkpoint(case),
    )


def _played_together(
    trainer: PpoTrainer,
    cases: list[tuple[str, tuple[str, list[str], int, int, bool]]],
    *,
    pilot: bool,
    learner_list: str | None,
) -> dict[str, list[dict]]:
    """The games of a suite's cases, each by its name with what it asks (`_case_asked`), played
    several cases at once, up to `TOGETHER` games. Where something fails the cases played with it
    are left out: played one by one, the one that fails is named."""
    found: dict[str, list[dict]] = {}
    waiting = list(cases)
    while waiting:
        taken, games = [], 0
        while waiting and (not taken or games < TOGETHER):
            taken.append(waiting.pop(0))
            _, (_, opponents, each, _, _) = taken[-1]
            games += len(opponents) * each
        try:
            played = trainer.evaluate_together(
                [asked for _, asked in taken], pilot=pilot, learner_list=learner_list
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"{len(taken)} cases together failed, to be played one by one: {exc}", flush=True)
            continue
        found.update({name: results for (name, _), results in zip(taken, played, strict=True)})
    return found


def _run_evaluation_suite(
    trainer: PpoTrainer,
    suite: dict[str, Any],
    *,
    seed: int,
    pilot: bool = False,
    continue_on_case_error: bool = False,
    outcomes: bool = False,
    learner_list: str | None = None,
    together: bool = False,
) -> dict[str, dict[str, Any]]:
    """Play every case of a suite: the live model's games, or its deck's
    pilot's, against the pilot of the opponent's deck or, where the case says
    so, against the checkpoint the trainer holds.  A case may name several
    opponent decks: its games are so many against each, on seeds of their
    own, and all of them are played at once.  With ``outcomes`` a case also
    tells how each of its games ended.  With ``learner_list`` the learner's
    seat plays the deck list of that file in place of its deck's own.  With
    ``together`` the games of several cases are under way at once
    (`PpoTrainer.evaluate_together`): they are the same games, but where two
    answers of a decision score the same to their last digits."""
    if trainer.held is None and any(against_checkpoint(case) for case in suite["cases"]):
        raise ValueError(
            "The suite has a case against a checkpoint: name it with --opponent-checkpoint."
        )
    evaluations: dict[str, dict[str, Any]] = {}
    played: dict[str, list[dict]] = {}
    if together:
        played = _played_together(
            trainer,
            [
                (str(case["name"]), _case_asked(trainer, case, index, seed))
                for index, case in enumerate(suite["cases"])
            ],
            pilot=pilot,
            learner_list=learner_list,
        )
    for index, case in enumerate(suite["cases"]):
        name = str(case["name"])
        if name in played:
            evaluations[name] = summarize_results(played[name], outcomes=outcomes)
            continue
        learner, opponents, games, dealt_from, checkpoint = _case_asked(trainer, case, index, seed)
        try:
            results = trainer.evaluate_pool(
                learner,
                opponents,
                games,
                dealt_from,
                pilot=pilot,
                checkpoint=checkpoint,
                learner_list=learner_list,
            )
        except Exception as exc:
            if not continue_on_case_error:
                raise RuntimeError(f"Evaluation case {name!r} failed") from exc
            evaluations[name] = {
                "error": str(exc),
                "error_type": type(exc).__name__,
                "games_requested": int(case["games"]),
            }
            continue
        evaluations[name] = summarize_results(results, outcomes=outcomes)
    return evaluations


def _deck_list(identifiers: str | None) -> list[str] | None:
    if not identifiers:
        return None
    return [name.strip() for name in identifiers.split(",") if name.strip()]


def _distill_teachers(path: Path | None) -> tuple[list[str] | None, list[list[str]] | None]:
    """`--distill-teachers`: each teacher's checkpoint and the decks it teaches."""
    if path is None:
        return None, None
    teachers = json.loads(Path(path).read_text(encoding="utf8"))
    return (
        [str(teacher["checkpoint"]) for teacher in teachers],
        [[str(deck) for deck in teacher["decks"]] for teacher in teachers],
    )


def measured_as_ever(args: argparse.Namespace) -> dict[str, int]:
    """How a measuring command asks its model, whatever a run takes on a
    card: every duel together and every call as it is, unless it names
    another way itself.  Groups it names go on together from `GROUPS_OVER`
    decisions, as a run's do, unless it names that too."""
    groups = args.pool_groups or 1
    over = args.pool_groups_over
    if over is None:
        over = GROUPS_OVER if groups > 1 else 0
    return {
        "pool_groups": groups,
        "pool_groups_over": over,
        "inference_graphs": args.inference_graphs or 0,
    }


def _teachers(named: list[str] | None) -> dict[str, Any]:
    """What `--imitation-teacher` names: one checkpoint, for every deck the
    learner plays, or DECK=CHECKPOINT for each deck of a learner of several."""
    if not named:
        return {"imitation_teacher": None}
    split = [item.partition("=") for item in named]
    if not any(sign for _, sign, _ in split):
        if len(named) > 1:
            raise SystemExit("--imitation-teacher names one checkpoint, or one for each deck")
        return {"imitation_teacher": named[0]}
    teachers = {deck: checkpoint for deck, sign, checkpoint in split if sign}
    if len(teachers) != len(named):
        raise SystemExit("--imitation-teacher names a deck for each checkpoint, each deck once")
    return {"imitation_teachers": teachers}


def _keeps_duels_in_flight(args: argparse.Namespace) -> bool:
    """Whether a run's updates can keep duels in flight (`TrainerConfig`) as
    `fast` did: they are of PPO from the run's start, it is not evaluated as
    it goes, its estimates are kept, and its duels have no card head, held
    checkpoint or teacher. A copy keeps the protocol's settings."""
    return (
        not args.imitation_only_updates
        and not args.eval_every
        and args.rollout_estimates == "kept"
        and not args.card_head
        and not args.opponent_checkpoint_duels
        and not args.teacher_imitation_weight
    )


def _hold_in_flight(args: argparse.Namespace) -> None:
    """The pool's slots raised to hold the duels in flight, in its two groups."""
    groups = args.pool_groups or 2
    slots = -(-args.duels_in_flight // args.pool_threads)
    args.pool_slots = max(args.pool_slots, -(-slots // groups) * groups)


def run_defaults(args: argparse.Namespace, described: dict[str, Any] | None = None) -> None:
    """Fill in what a ``train`` command line leaves to the run. A run that
    goes on (``described``, its ``run.json``) keeps the duels in flight and
    the minibatches it began with, the pool's slots raised to hold them as
    they were at its start. A new one on a card keeps
    ``IN_FLIGHT_UPDATES`` updates' duels in flight where its updates can,
    the pool's slots raised to hold them, in minibatches of
    ``IN_FLIGHT_MINIBATCH``; otherwise none, in minibatches of the protocol's.
    Duels in flight on a card have their model's calls answered as they are,
    in two groups: the settings of the run `fast`
    (experiments/2026-10-23-duels-in-flight.md)."""
    card = str(args.device).startswith("cuda")
    if args.duels_in_flight is None:
        if described:
            args.duels_in_flight = int(described.get("duels_in_flight", 0))
            if card and args.duels_in_flight:
                _hold_in_flight(args)
        elif card and _keeps_duels_in_flight(args):
            args.duels_in_flight = IN_FLIGHT_UPDATES * args.duels
            _hold_in_flight(args)
        else:
            args.duels_in_flight = 0
    if args.minibatch is None:
        if described:
            args.minibatch = int(described["minibatch"])
        elif args.duels_in_flight:
            args.minibatch = IN_FLIGHT_MINIBATCH
        else:
            args.minibatch = GOLDEN_TRAINING_PROTOCOL.minibatch
    if args.duels_in_flight and card:
        if args.inference_graphs is None:
            args.inference_graphs = 0
        if args.pool_groups is None:
            args.pool_groups = 2


def trainer_config(args: argparse.Namespace) -> TrainerConfig:
    """The trainer configuration of a parsed ``train`` command line, what it
    leaves to the run filled in as for a new run (`run_defaults`)."""
    run_defaults(args)
    # One deck, or several the learner plays in equal shares.
    learners = _deck_list(args.learner) or [args.learner]
    return TrainerConfig(
        workers=args.workers,
        duels=args.duels,
        pool_threads=args.pool_threads,
        pool_slots=args.pool_slots,
        pool_groups=args.pool_groups,
        pool_groups_over=args.pool_groups_over,
        inference_graphs=args.inference_graphs,
        minibatch_builders=args.minibatch_builders,
        pool_yields=args.pool_yields,
        pool_cores=args.pool_cores,
        network_cores=args.network_cores,
        ppo_epochs=args.ppo_epochs,
        minibatch=args.minibatch,
        limit=args.limit,
        learning_rate=(
            args.resume_learning_rate
            if args.resume_learning_rate is not None
            else args.learning_rate
        ),
        identity_learning_rate_scale=args.identity_learning_rate_scale,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        muon_size=args.muon_size,
        value_coefficient=args.value_coefficient,
        max_grad_norm=args.max_grad_norm,
        distill_reference=str(args.distill_reference) if args.distill_reference else None,
        distill_weight=args.distill_weight,
        distill_decay=None if args.distill_decay is None else tuple(args.distill_decay),
        distill_decks=_deck_list(args.distill_decks),
        distill_second_reference=(
            str(args.distill_second_reference) if args.distill_second_reference else None
        ),
        distill_second_decks=_deck_list(args.distill_second_decks),
        distill_teachers=_distill_teachers(args.distill_teachers)[0],
        distill_teacher_decks=_distill_teachers(args.distill_teachers)[1],
        seed=args.seed if args.training_seed is None else args.training_seed,
        device=args.device,
        learner_deck=learners[0],
        learner_decks=learners if len(learners) > 1 else None,
        opponent_decks=_deck_list(args.opponents),
        imitation_only_updates=args.imitation_only_updates,
        copy_records=None if args.copy_records is None else str(args.copy_records),
        **_teachers(args.imitation_teacher),
        imitation_teacher_targets=args.imitation_teacher_targets,
        searched_games=None
        if args.searched_games is None
        else [str(path) for path in args.searched_games],
        searched_duels=args.searched_duels,
        searched_weight=args.searched_weight,
        searched_lead=args.searched_lead,
        searched_passes=args.searched_passes,
        teacher_imitation_weight=args.teacher_imitation_weight,
        teacher_imitation_decay_updates=args.teacher_imitation_decay_updates,
        policy_loss_weight=args.policy_loss_weight,
        teacher_label_fraction=args.teacher_label_fraction,
        imitation_value_weight=args.imitation_value_weight,
        imitation_value_positions=args.imitation_value_positions,
        ppo_value_positions=args.ppo_value_positions,
        ppo_value_target=args.ppo_value_target,
        imitation_value_detach=args.imitation_value_detach,
        target_kl=args.target_kl,
        entropy_coefficient=args.entropy_coefficient,
        entropy_decay=None if args.entropy_decay is None else tuple(args.entropy_decay),
        learning_rate_decay=(
            None if args.learning_rate_decay is None else tuple(args.learning_rate_decay)
        ),
        logits_threshold=args.logits_threshold,
        branch_share=args.branch_share,
        branch_weight=args.branch_weight,
        branch_most=args.branch_most,
        branch_points=args.branch_points,
        branch_aimed=args.branch_aimed,
        branch_kinds=None if args.branch_kinds is None else tuple(args.branch_kinds),
        branch_either=args.branch_either,
        branch_pairs=args.branch_pairs,
        tidy_share=args.tidy_share,
        tidy_weight=args.tidy_weight,
        tidy_most=args.tidy_most,
        tidy_worlds=args.tidy_worlds,
        tidy_apart=args.tidy_apart,
        tidy_picks=args.tidy_picks,
        odd_share=args.odd_share,
        odd_runs=args.odd_runs,
        odd_temperature=args.odd_temperature,
        odd_points=args.odd_points,
        odd_least=args.odd_least,
        usual_penalty=args.usual_penalty,
        usual_share=args.usual_share,
        usual_plays=args.usual_plays,
        usual_start=None if args.usual_start is None else str(args.usual_start.resolve()),
        usual_every=args.usual_every,
        usual_duels=args.usual_duels,
        usual_floor=args.usual_floor,
        margin_weight=args.margin_weight,
        reserve_weight=args.reserve_weight,
        reserve_of=args.reserve_of,
        reserve_cards=args.reserve_cards,
        rare_weight=args.rare_weight,
        decided_entropy=args.decided_entropy,
        thin_sure=(
            None if args.thin_sure is None else (args.thin_sure[0], round(args.thin_sure[1]))
        ),
        logits_threshold_decay=(
            None if args.logits_threshold_decay is None else tuple(args.logits_threshold_decay)
        ),
        clip_epsilon=args.clip,
        upgo=args.upgo,
        rollout_temperature=args.rollout_temperature,
        floor=args.floor,
        chain_pass=args.chain_pass,
        chain_order=args.chain_order,
        frozen_play=args.frozen_play,
        distill_record=args.distill_record,
        resident_teachers=args.resident_teachers,
        duel_gae_lambda=args.duel_gae_lambda,
        board_representation=args.board_representation,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        card_rows=args.card_rows,
        identity_codes=getattr(args, "identity_codes", None),
        member_values=args.member_values,
        effect_index=args.effect_index,
        seat_view=args.seat_view,
        layer_norm=args.layer_norm,
        answer_layers=args.answer_layers,
        leave_out=args.leave_out,
        card_table=None if args.card_table is None else str(args.card_table),
        card_descriptions=args.card_descriptions,
        hide_identities=args.hide_identities,
        rollout_estimates=args.rollout_estimates,
        duels_in_flight=args.duels_in_flight,
        managed_memory=args.managed_memory,
        whole_card_tables=args.whole_card_tables,
        padded_minibatches=args.padded_minibatches,
        compile=args.compile,
        overlap=args.overlap,
        self_play_duels=args.self_play_duels,
        self_play_weights=(
            None
            if args.self_play_weights is None
            else json.loads(args.self_play_weights.read_text(encoding="utf8"))
        ),
        self_play_pairs=args.self_play_pairs,
        self_play_held=args.self_play_held,
        deck_champions=(
            None if args.deck_champions is None else str(args.deck_champions.resolve())
        ),
        champions_met=args.champions_met,
        past_selves=None if args.past_selves is None else str(args.past_selves.resolve()),
        past_self_duels=args.past_self_duels,
        past_self_every=args.past_self_every,
        past_self_first=args.past_self_first,
        past_self_uniform=args.past_self_uniform,
        past_self_temperature=args.past_self_temperature,
        exploiters=None if args.exploiters is None else str(args.exploiters.resolve()),
        exploiter_duels=args.exploiter_duels,
        early_pilots=None if args.early_pilots is None else tuple(args.early_pilots),
        learner_seat=args.learner_seat,
        opponent_checkpoint=(
            None if args.opponent_checkpoint is None else str(args.opponent_checkpoint)
        ),
        opponent_checkpoint_duels=args.opponent_checkpoint_duels,
        critic=args.critic,
        critic_deck=args.critic_deck,
        critic_positions=args.critic_positions,
        critic_learning_rate=args.critic_learning_rate,
        card_head=args.card_head,
        card_head_weight=args.card_head_weight,
        card_head_begun=None if args.card_head_begun is None else str(args.card_head_begun),
        belief_head=args.belief_head,
        belief_head_weight=args.belief_head_weight,
        ring_of=args.ring_of,
        ring_replica=args.ring_replica,
        ring_dir=args.ring_dir,
        ring_ahead=args.ring_ahead,
        ring_wait=args.ring_wait,
        init_seed=args.init_seed,
    )


def train(args: argparse.Namespace) -> None:
    repository = RunRepository(args.run)
    checkpoint_dir = repository.checkpoint_dir
    metrics_path = repository.metrics_path
    learning_rate = (
        args.resume_learning_rate if args.resume_learning_rate is not None else args.learning_rate
    )
    # What the run is described as, where it goes on: what it began with
    # stands for what its command line leaves out.
    described = (
        json.loads(repository.config_path.read_text(encoding="utf8"))
        if args.continue_run and repository.config_path.exists()
        else {}
    )
    run_defaults(args, described)
    # A learner of a row for each card goes on with the cards of the checkpoint
    # it goes on from, whatever databases this run reads.
    if args.card_rows == "cards":
        begun = _resume_path(args, checkpoint_dir)
        args.identity_codes = None if begun is None else str(begun)
    config = trainer_config(args)
    if config.managed_memory:
        # Before anything asks the card for memory: the trainer's network first.
        managed.install()
    if config.duels_in_flight and args.eval_every:
        raise ValueError(
            "a run with duels in flight is not evaluated as it goes (--eval-every 0): "
            "its duels hold the pool"
        )
    trainer = PpoTrainer(args.root, config)
    learner = config.learner_deck
    evaluation_suite: dict[str, Any] | None = None
    evaluation_suite_path: str | None = None
    if args.eval_every:
        evaluation_suite, evaluation_suite_path = _training_suite(
            args.root, args.eval_suite, config.learners
        )
        for case in evaluation_suite["cases"]:
            _decks(trainer, str(case["learner"]))
            _decks(trainer, str(case["opponent"]))
            if against_checkpoint(case) and trainer.held is None:
                raise ValueError(
                    f"Evaluation case {case['name']!r} is against a checkpoint: "
                    "name it with --opponent-checkpoint."
                )
    start = 0
    # The version the run's imitation-only and imitation-decay schedule counts from.
    schedule_origin = 0
    resume = _resume_path(args, checkpoint_dir)
    if args.resume_learning_rate is not None and resume is None:
        raise ValueError("--resume-learning-rate requires --resume or --continue.")
    if resume:
        start = int(
            load(
                resume,
                trainer.model,
                trainer.optimizer,
                map_location=trainer.device,
                expected_board_representation=config.board_representation,
                expected_leave_out=config.leave_out,
            )["step"]
        )
        # The optimizer state carries its saved LR.  A branch can deliberately
        # override it without changing the established --continue behavior.
        if args.resume_learning_rate is not None:
            for group in trainer.optimizer.param_groups:
                group["lr"] = learning_rate * group.get("lr_scale", 1.0)
        # A checkpoint step equals the number of completed rollout batches.
        # Preserve that offset so `--continue` does not replay initial deck /
        # shuffle seeds from update zero.
        trainer.set_rollout_index(start)
        # A new --resume branch starts its imitation-only and imitation-decay
        # schedule at the resumed checkpoint. A continuation goes on from
        # wherever its run began, which for a branch is not version zero.
        schedule_origin = repository.schedule_origin() if args.continue_run else start
        if args.continue_run:
            trainer.set_training_schedule_index(start - schedule_origin)
    kept_at = None
    if args.keep_checkpoints_at:
        if args.keep_checkpoints != 1 or args.keep_checkpoints_from or config.past_selves:
            raise ValueError(
                "--keep-checkpoints-at names the checkpoints a run keeps: it does not go with "
                "--keep-checkpoints, --keep-checkpoints-from or the learner's past selves"
            )
        kept_at = {schedule_origin + updates - 1 for updates in args.keep_checkpoints_at}
    # A run's critic, where it has one: begun as the value head of the model
    # as it now is, or as it was kept beside the checkpoint a run goes on from.
    trainer.begin_critic(resume if args.continue_run else None)
    trainer.begin_card_head(resume if args.continue_run else None)
    trainer.begin_belief_head(resume if args.continue_run else None)
    if config.past_selves:
        # The learner's past selves are its checkpoints that its thinning
        # keeps, each from the first on: the learner is this run, or a ring's
        # last run, which says so of itself.
        of = max(1, config.ring_of)
        if not config.ring_of or config.ring_replica == config.ring_of - 1:
            if Path(config.past_selves).resolve() != repository.run_dir.resolve():
                raise ValueError(
                    f"the past selves are the learner's checkpoints, this run's: "
                    f"{repository.run_dir}, not {config.past_selves}"
                )
            kept = args.keep_checkpoints
            if (
                (schedule_origin + config.past_self_first // of) % kept
                or (config.past_self_every // of) % kept
                or schedule_origin + config.past_self_first // of - 1 < args.keep_checkpoints_from
            ):
                raise ValueError(
                    f"the past selves, every {config.past_self_every} of the learner's "
                    f"updates from {config.past_self_first}, are not all among the "
                    f"checkpoints kept (--keep-checkpoints {kept}, --keep-checkpoints-from "
                    f"{args.keep_checkpoints_from}, ring of {of})"
                )
            if config.usual_penalty and (
                (config.usual_every // of) % kept
                or schedule_origin % kept
                or schedule_origin + config.usual_every // of - 1 < args.keep_checkpoints_from
            ):
                raise ValueError(
                    f"the learner's own past selves that play its usual turns, every "
                    f"{config.usual_every} of its updates, are not all among the checkpoints "
                    f"kept (--keep-checkpoints {kept}, --keep-checkpoints-from "
                    f"{args.keep_checkpoints_from}, ring of {of})"
                )
        # A run that goes on takes up what its own last checkpoint kept, a
        # ring's run its own and not the learner's.
        trainer.begin_past_selves(
            schedule_origin,
            _latest_checkpoint(checkpoint_dir) if args.continue_run else None,
        )
    repository.ensure_versions_available(
        range(start, start + args.updates),
        allow_overwrite=args.allow_overwrite,
    )
    # The rate a run that lowers it began with: what a checkpoint of it carries is what it had
    # come to.
    effective_learning_rate = (
        float(trainer.optimizer.param_groups[0]["lr"])
        if config.learning_rate_decay is None
        else config.learning_rate
    )
    run_config = {
        "device": trainer.device,
        "workers": args.workers,
        "duels": args.duels,
        "decision_limit": args.limit,
        "ppo_epochs": args.ppo_epochs,
        "minibatch": args.minibatch,
        # How the model is asked in an update's games: the groups a thread's
        # duels are shared out among, and the calls answered at fixed sizes
        # from graphs, which move a decision's scores in their last digits.
        "model_calls": {
            "pool_groups": trainer.calls.groups,
            "pool_groups_over": trainer.calls.groups_over,
            "inference_graphs": trainer.calls.graphs,
        },
        "entropy_coefficient": config.entropy_coefficient,
        # Kept with every run, none where the bonus stays: a run goes on with the decay it
        # began with, or none (`RunRepository.initialize`).
        "entropy_decay": (
            None
            if config.entropy_decay is None
            else dict(zip(("final", "from", "to"), config.entropy_decay, strict=True))
        ),
        "distill_decay": (
            None
            if config.distill_decay is None
            else dict(zip(("final", "from", "to"), config.distill_decay, strict=True))
        ),
        "learning_rate_decay": (
            None
            if config.learning_rate_decay is None
            else dict(zip(("final", "from", "to"), config.learning_rate_decay, strict=True))
        ),
        "logits_threshold": config.logits_threshold,
        # As the bonus's decay: none where the threshold stays.
        "logits_threshold_decay": (
            None
            if config.logits_threshold_decay is None
            else dict(zip(("final", "from", "to"), config.logits_threshold_decay, strict=True))
        ),
        "clip_epsilon": config.clip_epsilon,
        "upgo": config.upgo,
        "learner": learner,
        # Every deck the learner plays: more than that one where it plays several.
        "learners": config.learners,
        "opponents": trainer.opponents,
        "imitation_only_updates": args.imitation_only_updates,
        # The champions' recordings those updates play again, when they do,
        # and the champion each deck's was recorded with.
        "copy_records": None
        if trainer.copy_records is None
        else {
            "path": str(args.copy_records.resolve()),
            "teachers": trainer.copy_records.teachers(config.learners),
        },
        # The checkpoint those updates imitate, when it is not the pilot.
        "imitation_teacher": trainer.teacher_description,
        # Who sits in the other seat where it is not a pilot: the learner
        # itself in so many of an update's duels, and a checkpoint held as
        # it is, in so many more and in the suite's cases against it.
        "self_play_duels": config.self_play_duels,
        "self_play_pairs": config.self_play_pairs,
        # The file the weights of those duels are read from, which a run may
        # be given again changed as it goes on: the metrics of the first
        # update each invocation plays say the weights it and those after it
        # were played with.
        "self_play_weights": None
        if args.self_play_weights is None
        else str(args.self_play_weights.resolve()),
        "opponent_checkpoint": trainer.held_description,
        "opponent_checkpoint_duels": config.opponent_checkpoint_duels,
        # Whether that checkpoint sits in the other seat of the duels against
        # itself, the learner's own seat alone learned from.
        "self_play_held": config.self_play_held,
        # Champions in its place where the other seat is dealt a deck of theirs
        # (`deck_champions.py`).
        "deck_champions": None
        if config.deck_champions is None
        else {
            "file": config.deck_champions,
            "met_an_update": config.champions_met,
            "met": trainer.past_selves.described,
        },
        # The learner's past selves in a share of those duels (`past_selves.py`).
        "past_selves": None
        if config.past_selves is None
        else {
            "learner": config.past_selves,
            "duels": config.past_self_duels,
            "every": config.past_self_every,
            "first": config.past_self_first,
            "uniform": config.past_self_uniform,
            "temperature": config.past_self_temperature,
        },
        # Exploiters in the past selves' place in a share of those duels (`exploiters.py`).
        "exploiters": None
        if config.exploiters is None
        else {
            "file": config.exploiters,
            "duels": config.exploiter_duels,
            "met": read_exploiters(Path(config.exploiters)),
        },
        # Pilots in the network's place in some of those duels while the learner is young.
        "early_pilots": None
        if config.early_pilots is None
        else dict(zip(("duels", "enter", "leave", "gone"), config.early_pilots, strict=True)),
        "teacher_imitation_weight": args.teacher_imitation_weight,
        "teacher_imitation_decay_updates": args.teacher_imitation_decay_updates,
        "policy_loss_weight": args.policy_loss_weight,
        "teacher_label_fraction": args.teacher_label_fraction,
        "imitation_value_weight": args.imitation_value_weight,
        "imitation_value_positions": config.imitation_value_positions,
        "ppo_value_positions": config.ppo_value_positions,
        "ppo_value_target": config.ppo_value_target,
        "imitation_value_detach": config.imitation_value_detach,
        "target_kl": args.target_kl,
        "rollout_temperature": args.rollout_temperature,
        "duel_gae_lambda": args.duel_gae_lambda,
        "board_representation": config.board_representation,
        "embedding_dim": config.embedding_dim,
        "hidden_dim": config.hidden_dim,
        "card_rows": config.card_rows,
        "member_values": config.member_values,
        "effect_index": config.effect_index,
        "seat_view": config.seat_view,
        "layer_norm": config.layer_norm,
        "answer_layers": config.answer_layers,
        "leave_out": list(config.leave_out),
        # What the model is told of a card beside its input (format 16).
        "card_table": None
        if config.card_table is None
        else {"path": config.card_table, "fingerprint": card_options(trainer.model)["card_table"]},
        "card_descriptions": config.card_descriptions,
        "hide_identities": config.hide_identities,
        # What PPO trains with at a decision, and whether duels are kept in
        # flight from one update to the next.
        "rollout_estimates": config.rollout_estimates,
        "duels_in_flight": config.duels_in_flight,
        # Whether the next update's games are played beside the pass.
        "overlap": config.overlap,
        # EDOPro's chain levers the learner's seats are given: the windows
        # they answer are never shown to the network.
        "chain_pass": config.chain_pass,
        "chain_order": config.chain_order,
        # The critic that sees the hidden cards and gives the credit, where
        # there is one.
        "critic": trainer.critic_description,
        # The head that learns how cards work, where there is one.
        "card_head": trainer.card_head_description,
        # The head that guesses the other player's hidden cards, where there is one.
        "belief_head": trainer.belief_head_description,
        "initial_model_fingerprint": trainer.initial_model_fingerprint,
        "gae_unit": GAE_UNIT,
        "learning_rate": effective_learning_rate,
        "updates_per_invocation": args.updates,
        "evaluation_suite": None
        if evaluation_suite is None
        else {
            "path": evaluation_suite_path,
            "name": evaluation_suite.get("name"),
            "primary": evaluation_suite["primary"],
            "cases": evaluation_suite["cases"],
            "seed": args.seed,
            "every_updates": args.eval_every,
        },
        "seed": args.seed,
        "training_seed": config.seed,
        "schedule_origin": schedule_origin,
        # The pilots, the engine, the scripts and the cards the duels run
        # on: a run is not continued across a change of them.
        "duel_revisions": duel_revisions(args.root),
        "trainer_revision": trainer_revision(args.root),
    }
    if config.identity_learning_rate_scale != 1.0:
        run_config["identity_learning_rate_scale"] = config.identity_learning_rate_scale
    # The optimizer's decay and the gradient's clip, where they are not every
    # run's before them (Adam, a norm of 1).
    if config.weight_decay:
        run_config["weight_decay"] = config.weight_decay
    if config.optimizer != "adam":
        run_config["optimizer"] = config.optimizer
        run_config["muon_size"] = config.muon_size
    if config.value_coefficient != 0.5:
        run_config["value_coefficient"] = config.value_coefficient
    if config.max_grad_norm != 1.0:
        run_config["max_grad_norm"] = config.max_grad_norm
    if config.whole_card_tables:
        run_config["whole_card_tables"] = True
    if config.padded_minibatches:
        run_config["padded_minibatches"] = True
    if config.compile:
        run_config["compile"] = True
    if config.floor > 0.0:
        run_config["floor"] = config.floor
    searched_games = getattr(trainer, "searched", None)
    if searched_games is not None:
        # Kept with a run taught searched games alone, as a branch's share is: a run of an
        # imitation goes on as a branch taught them (`RunRepository.initialize`).
        run_config["searched_games"] = {
            **searched_games.described(),
            "duels": config.searched_duels,
            "weight": config.searched_weight,
            "passes": config.searched_passes,
        }
    if config.branched:
        # Kept with a run that branches alone: a run goes on with the share it began with
        # (`RunRepository.initialize`), one begun without it goes on with one.
        run_config["branch_share"] = config.branch_share
        run_config["branch_weight"] = config.branch_weight
        # As they were for every run before they could be named.
        if config.branch_most != branches.MOST:
            run_config["branch_most"] = config.branch_most
        if config.branch_points != branches.POINTS:
            run_config["branch_points"] = config.branch_points
        if config.branch_aimed is not None:
            run_config["branch_aimed"] = {
                "reader": config.branch_aimed,
                "sha256": hashlib.sha256(Path(config.branch_aimed).read_bytes()).hexdigest(),
            }
        if config.branch_kinds is not None:
            run_config["branch_kinds"] = list(config.branch_kinds)
        if config.branch_either:
            run_config["branch_either"] = True
        if config.branch_pairs:
            run_config["branch_pairs"] = True
    if config.tidy_share > 0.0:
        # Kept with a run that checks for waste alone, as a branched run's share is.
        run_config["tidy"] = {
            "share": config.tidy_share,
            "weight": config.tidy_weight,
            "most": config.tidy_most,
            "worlds": config.tidy_worlds,
        }
        # As it was for every run before it could be named.
        if config.tidy_apart:
            run_config["tidy"]["apart"] = config.tidy_apart
        if config.tidy_picks:
            run_config["tidy"]["picks"] = config.tidy_picks
    if config.odd_share > 0.0:
        # And one that tries unusual turns, or prices the usual end.
        run_config["odd"] = {
            "share": config.odd_share,
            "runs": config.odd_runs,
            "temperature": config.odd_temperature,
            "points": config.odd_points,
            "least": config.odd_least,
        }
    if config.usual_penalty > 0.0:
        run_config["usual"] = {
            "penalty": config.usual_penalty,
            "share": config.usual_share,
            "plays": config.usual_plays,
            "start": config.usual_start,
            "every": config.usual_every,
            "duels": config.usual_duels,
            "floor": config.usual_floor,
        }
    if config.margin_weight > 0.0:
        # Kept with a run of a margin alone: it goes on with the reward it began with.
        run_config["margin_weight"] = config.margin_weight
    if config.reserve_weight > 0.0:
        # And one of a reserve.
        run_config["reserve"] = [config.reserve_weight, config.reserve_of, config.reserve_cards]
    if config.rare_weight is not None:
        # Kept with a run that has it alone, as the margin.
        run_config["rare_weight"] = config.rare_weight
    if config.decided_entropy is not None:
        run_config["decided_entropy"] = config.decided_entropy
    if config.thin_sure is not None:
        run_config["thin_sure"] = list(config.thin_sure)
    ring = getattr(trainer, "ring", None)
    if ring is not None:
        # Its place in a ring: not the folder the ring shares, the launch's.
        run_config["ring"] = ring.describe()
    if config.init_seed is not None:
        run_config["init_seed"] = config.init_seed
    if config.learner_seat is not None:
        run_config["learner_seat"] = config.learner_seat
    if config.frozen_play is not None:
        run_config["frozen_play"] = config.frozen_play
    if config.distill_record is not None:
        run_config["distill_record"] = str(Path(config.distill_record).resolve())
    if trainer.reference_description is not None:
        run_config["distill"] = trainer.reference_description
    # A run goes on with the model asked another way than it began with: it
    # is the same model that plays, and the description says the last way.
    mutable = {
        "updates_per_invocation",
        "trainer_revision",
        "model_calls",
        "whole_card_tables",
        "padded_minibatches",
        "compile",
        # A champion goes on against the other decks' champions once there are
        # some: each update tells how many of its duels met one.
        "deck_champions",
        "champions_met",
    }
    if args.resume_learning_rate is not None:
        mutable.add("learning_rate")
    # A run that has only imitated so far may go on imitating for longer
    # than it set out to.
    if args.continue_run and repository.may_imitate_longer(
        start - schedule_origin, args.imitation_only_updates
    ):
        mutable.add("imitation_only_updates")
    # A run's folder copied to another machine is named there by another path.
    # The learner its past selves are taken from is the same where the path the
    # run recorded leads, on this machine, to the folder named now, and the run
    # keeps the path it recorded.
    recorded = (described.get("past_selves") or {}).get("learner")
    if (
        recorded
        and run_config["past_selves"]
        and Path(recorded).resolve() == Path(run_config["past_selves"]["learner"]).resolve()
    ):
        run_config["past_selves"]["learner"] = recorded
    # A run goes on across a move of the pins only when told to, for a move
    # whose duels are the old ones; the moves are kept with the run.
    run_config["pin_moves"] = list(described.get("pin_moves", []))
    if args.new_pins:
        if not args.continue_run:
            raise ValueError("--new-pins goes with --continue.")
        before = described.get("duel_revisions")
        if before != run_config["duel_revisions"]:
            run_config["pin_moves"].append(
                {"version": start, "from": before, "to": run_config["duel_revisions"]}
            )
            mutable |= {"duel_revisions", "pin_moves"}
    # A run goes on with its bonus lowered, or ACH's threshold moved, from here, where it had
    # none: the decay leaves every update it has made as it was made when it begins at the
    # learner's update the run goes on from or later. Where it was given is kept with the run.
    for key, flag in (
        ("entropy_decay", "--entropy-decay"),
        ("learning_rate_decay", "--learning-rate-decay"),
        ("distill_decay", "--distill-decay"),
        ("logits_threshold_decay", "--logits-threshold-decay"),
    ):
        decay = getattr(config, key)
        if not args.continue_run or decay is None or described.get(key):
            continue
        made = start * max(1, config.ring_of)
        if decay[1] < made:
            raise ValueError(
                f"{flag} given to a run that goes on begins at the learner's update "
                f"{made} or later, where it goes on from, not {decay[1]}"
            )
        run_config[f"{key}_given"] = start
        mutable |= {key}
    # A run taught searched games goes on taught them, and one that branches goes on
    # branching: --continue without them would go on without them while the run's record
    # still named them.
    repository.initialize(
        run_config,
        continue_run=args.continue_run,
        mutable_keys=mutable,
        given_again={
            "searched_games",
            "branch_share",
            "branch_most",
            "branch_points",
            "branch_aimed",
            "branch_kinds",
            "branch_either",
            "branch_pairs",
            "margin_weight",
            "reserve",
            "rare_weight",
            "decided_entropy",
            "thin_sure",
        },
    )
    logger = CompositeLogger((JsonlLogger(metrics_path), StdoutLogger()))
    interrupted = False
    # What an update's games are played with: the checkpoint the run goes on
    # from, then each one an update leaves.
    played_with = resume
    # The updates PyTorch's profiler watches, by their place among those this
    # process makes (`profiling.Watch`).
    watch = Watch(
        places(getattr(args, "profile_updates", None)),
        getattr(args, "profile_output", None) or repository.run_dir / "profile",
        card=stretches(getattr(args, "profile_card", None)),
        clock=stretches(getattr(args, "profile_clock", None)),
    )
    try:
        for place, version in enumerate(range(start, start + args.updates), start=1):
            wall_started = time.perf_counter()
            checkpoint = repository.ensure_checkpoint_available(
                version, allow_overwrite=args.allow_overwrite
            )
            # The checkpoint is written as the update leaves the model, and
            # takes its name when the update is evaluated and about to be
            # logged. A run stopped before that goes on from the checkpoint
            # before and makes the update again: none is there without its
            # row and the evaluation due to it.
            # A run asked to stop does not begin the next update's games.
            try:
                with watch.update(place, version, trainer):
                    metrics = trainer.train_update(
                        checkpoint,
                        version + 1,
                        finish=False,
                        ahead=version + 1 < start + args.updates and not _stop_asked(args),
                    )
            except RingStopped as stopped:
                print(
                    f"{stopped}: update {version} is not made, --continue goes on from the "
                    "checkpoint before it",
                    file=sys.stderr,
                    flush=True,
                )
                break
            failed = [
                {**report, "played_with": None if played_with is None else str(played_with)}
                for report in trainer.failed_duels()
            ]
            record = {
                "version": version,
                "checkpoint": str(checkpoint),
                "learner": learner,
                **metrics,
            }
            if evaluation_suite is not None and (version + 1) % args.eval_every == 0:
                # Evaluation must be held constant between checkpoints: changing
                # evaluation seeds would make a win-rate curve incomparable.
                record["evaluation_seed"] = args.seed
                evaluation_started = time.perf_counter()
                try:
                    evaluations = _run_evaluation_suite(trainer, evaluation_suite, seed=args.seed)
                except BaseException:
                    discard(checkpoint)
                    raise
                record["evaluation_suite"] = evaluations
                record["evaluation_suite_name"] = evaluation_suite.get("name")
                record["evaluation"] = evaluations[evaluation_suite["primary"]]
                record["evaluation_seconds"] = time.perf_counter() - evaluation_started
                failed += [
                    {**report, "evaluated": True, "played_with": str(checkpoint)}
                    for report in trainer.failed_duels()
                ]
            record["failed_duels"] = len(failed)
            _note_failed_duels(repository.run_dir / FAILED_DUELS, version, failed)
            record["wall_seconds"] = time.perf_counter() - wall_started
            finish(checkpoint)
            # The updates this process has made, for a start again (`started_again`).
            args.updates_made = place
            logger.log(record)
            repository.thin(
                version,
                every=args.keep_checkpoints,
                first=start,
                kept_from=args.keep_checkpoints_from,
                at=kept_at,
            )
            played_with = checkpoint
            if _stops(args, trainer) and version + 1 < start + args.updates:
                print(
                    f"Stopped as asked ({args.stop_file}) after update {version}, its "
                    "checkpoint written: --continue goes on from it",
                    file=sys.stderr,
                    flush=True,
                )
                break
    except KeyboardInterrupt:
        interrupted = True
        trainer.close(force=True)
        raise
    finally:
        try:
            trainer.close(force=interrupted)
        finally:
            logger.finish()


# Where a run keeps the duels the engine stopped, one line each.
FAILED_DUELS = "failed-duels.jsonl"


def _stop_asked(args: argparse.Namespace) -> bool:
    """Whether the run is asked to stop once the update going on is made: its
    `--stop-file` is there."""
    stop = getattr(args, "stop_file", None)
    return stop is not None and Path(stop).exists()


def _stops(args: argparse.Namespace, trainer: PpoTrainer) -> bool:
    """Whether the run stops after the update it has just made: where it is
    asked to, or, in a ring, where its first run was (`Ring.stops`), so that
    every run of the ring stops after the same round."""
    ring = getattr(trainer, "ring", None)
    if ring is None:
        return _stop_asked(args)
    return ring.stops(_stop_asked(args))


def _note_failed_duels(path: Path, version: int, failed: list[dict[str, Any]]) -> None:
    """Keep the duels the engine stopped in an update (``DuelPool.failed``),
    and say so: each with the update, the checkpoint it was played with
    (``played_with``), what it was submitted as (the game, its deal and
    rollout seeds) and its record so far, which ``policy-bench replay
    --input`` plays again once written to a file of its own.  Each was ended
    as one the limit stops."""
    if not failed:
        return
    with path.open("a", encoding="utf8") as kept:
        for report in failed:
            kept.write(json.dumps({"version": version, **report}, default=str) + "\n")
            print(
                f"update {version}: the engine stopped duel {report['duel']} "
                f"({report['failure'].splitlines()[0]}); kept in {path}",
                file=sys.stderr,
                flush=True,
            )


def _with_failed_duels(record: dict[str, Any], failed: list[dict[str, Any]]) -> dict[str, Any]:
    """A suite's record, with the duels the engine stopped in it where it
    stopped any (``DuelPool.failed``), each said on standard error too: each
    ended as one the limit stops, and is told with its game and its record."""
    for report in failed:
        print(
            f"{record['checkpoint_label']}: the engine stopped duel {report['duel']} "
            f"({report['failure'].splitlines()[0]})",
            file=sys.stderr,
            flush=True,
        )
    return {**record, "failed_duels": failed} if failed else record


def _told_as(checkpoints: list[Path]) -> dict[str, Any]:
    """The trainer's model built as the checkpoints' were, for them to load
    into it: as wide as the first one's, reading its board as it does, and
    told of a card what it was (from format 16), its table the one that
    checkpoint carries.  Checkpoints measured together are built the same:
    `checkpoints.load` refuses one that is not."""
    if not checkpoints or not checkpoints[0].is_file():
        return {}
    payload = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
    metadata = payload.get("metadata", {})
    built: dict[str, Any] = saved_network_widths(metadata)
    built["board_representation"] = str(metadata.get("board_representation", "mean-pool"))
    if saved_card_rows(metadata) == "cards":
        built.update({"card_rows": "cards", "identity_codes": str(checkpoints[0])})
    # And one that reads an answer's members or effect as no network did before
    # format 18 (`checkpoints.saved_answer_reading`).
    reading = saved_answer_reading(metadata)
    if reading != ANSWER_READING:
        built.update(reading)
    # And one shown more than a pilot is plays with it: what its seat keeps of
    # the other player's cards (format 20), or all a player can tell (format 21).
    if saved_seat_view(metadata) != "shown":
        built["seat_view"] = saved_seat_view(metadata)
    # And one whose layers are normalised (format 22).
    if saved_layer_norm(metadata):
        built["layer_norm"] = True
    # And one whose answers read the cards and each other (format 23).
    if saved_answer_layers(metadata):
        built["answer_layers"] = saved_answer_layers(metadata)
    told = saved_card_options(metadata)
    if told["card_descriptions"] or told["hide_identities"]:
        built.update(
            {
                "card_table": str(checkpoints[0]),
                "card_descriptions": told["card_descriptions"],
                "hide_identities": told["hide_identities"],
            }
        )
    return built


def evaluate_suite_checkpoints(args: argparse.Namespace) -> None:
    """Play a suite with each checkpoint, or with the decks' own pilots."""
    if args.pilot == bool(args.checkpoints):
        raise ValueError(
            "Give checkpoints to evaluate, or --pilot for the reference: one of the two."
        )
    suite_path = args.suite.resolve()
    suite = load_evaluation_suite(suite_path)
    first_case = suite["cases"][0]
    learner_list = None
    if args.learner_list is not None:
        learner_list = args.learner_list.resolve()
        if not learner_list.is_file():
            raise FileNotFoundError(f"No deck list at {learner_list}")
    played_list = None if learner_list is None else str(learner_list)
    told = _told_as(args.checkpoints)
    # The board read as the first checkpoint's network reads it, where the
    # measure names none; one it names that is not is refused by
    # `checkpoints.load`, as is a later checkpoint that reads it otherwise.
    board = told.pop("board_representation", "mean-pool")
    if args.board_representation is not None:
        board = args.board_representation
    config = TrainerConfig(
        workers=args.workers,
        duels=args.workers,
        pool_threads=args.pool_threads,
        pool_slots=args.pool_slots,
        **measured_as_ever(args),
        limit=args.limit,
        seed=args.seed,
        device=args.device,
        learner_deck=str(first_case["learner"]),
        opponent_decks=_deck_list(str(first_case["opponent"])),
        board_representation=board,
        opponent_checkpoint=(
            None if args.opponent_checkpoint is None else str(args.opponent_checkpoint)
        ),
        opponent_temperature=args.opponent_temperature,
        evaluation_temperature=args.temperature,
        learner_seat=args.learner_seat,
        chain_pass=args.chain_pass,
        chain_order=args.chain_order,
        count_kept=args.count_kept,
        **told,
    )
    if args.opponent_champions is not None and (
        args.opponent_checkpoint is None or args.opponent_temperature is not None
    ):
        raise ValueError(
            "--opponent-champions sit in the place of --opponent-checkpoint, which plays the decks "
            "that have none, and play their first choice, with no --opponent-temperature."
        )
    if args.opponent_checkpoint is None and any(
        against_checkpoint(case) for case in suite["cases"]
    ):
        raise ValueError(
            "The suite has a case against a checkpoint: name it with --opponent-checkpoint."
        )
    # The decks of the learner's seat and of the other, in every case: a
    # checkpoint folded for one pairing plays only that one, and with its
    # deck's own list.
    played_pairings = (
        None
        if learner_list is not None
        else {
            (str(case["learner"]), opponent)
            for case in suite["cases"]
            for opponent in _deck_list(str(case["opponent"])) or []
        }
    )
    started = time.perf_counter()
    records: list[dict[str, Any]] = []
    held: dict[str, Any] | None = None
    champions: dict[str, Any] | None = None
    with PpoTrainer(args.root, config) as trainer:
        held = trainer.held_description
        if args.opponent_champions is not None:
            opposite = {
                opponent
                for case in suite["cases"]
                if against_checkpoint(case)
                for opponent in _deck_list(str(case["opponent"])) or []
            }
            seated = trainer.seat_champions(args.opponent_champions.resolve(), opposite)
            champions = {
                "file": str(args.opponent_champions.resolve()),
                "met": seated.described,
                # The decks the checkpoint held plays still, which have no champion.
                "without": sorted(opposite.difference(seated.owner)),
            }
        folded = None if held is None else folded_pairing(held)
        if folded is not None and {
            (opponent, str(case["learner"]))
            for case in suite["cases"]
            if against_checkpoint(case)
            for opponent in _deck_list(str(case["opponent"])) or []
        } != {folded}:
            raise ValueError(
                f"The checkpoint held was folded for {folded[0]} against {folded[1]} "
                "(tools/fold_deck_lists.py): the suite's cases against it play other decks"
            )
        if args.pilot:
            evaluations = _run_evaluation_suite(
                trainer,
                suite,
                seed=args.seed,
                pilot=True,
                outcomes=True,
                learner_list=played_list,
                together=args.together,
            )
            records.append(
                _with_failed_duels(
                    {
                        "checkpoint_label": "pilot",
                        "evaluation_suite_name": suite.get("name"),
                        "evaluation_suite": evaluations,
                        "evaluation": evaluations[suite["primary"]],
                    },
                    trainer.failed_duels(),
                )
            )
        for checkpoint in args.checkpoints:
            if checkpoint.suffix != ".pt":
                raise ValueError(f"Evaluation checkpoint must use the .pt extension: {checkpoint}")
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Evaluation checkpoint not found: {checkpoint}")
        for checkpoint in args.checkpoints:
            payload = load(
                checkpoint,
                trainer.model,
                map_location=trainer.device,
                expected_board_representation=config.board_representation,
                pairings=played_pairings,
            )
            trainer.model.eval()
            try:
                version = _checkpoint_version(checkpoint)
            except ValueError:
                version = None
            evaluations = _run_evaluation_suite(
                trainer,
                suite,
                seed=args.seed,
                continue_on_case_error=True,
                outcomes=True,
                learner_list=played_list,
                together=args.together,
            )
            records.append(
                _with_failed_duels(
                    {
                        "checkpoint": str(checkpoint.resolve()),
                        "checkpoint_label": checkpoint.stem,
                        "checkpoint_step": payload.get("step"),
                        "version": version,
                        "evaluation_suite_name": suite.get("name"),
                        "evaluation_suite": evaluations,
                        "evaluation": evaluations[suite["primary"]],
                    },
                    trainer.failed_duels(),
                )
            )
    result = {
        "suite": str(suite_path),
        "seed": args.seed,
        "duel_revisions": duel_revisions(args.root),
        "records": records,
        "seconds": time.perf_counter() - started,
    }
    # The checkpoint in the other seat of the cases against one.
    if held is not None:
        result["opponent_checkpoint"] = held
    # The champions in its place, each with its own decks.
    if champions is not None:
        result["opponent_champions"] = champions
    # Where a seat's network drew its answers, at what temperature.
    if config.evaluation_temperature is not None:
        result["temperature"] = config.evaluation_temperature
    if config.opponent_temperature is not None:
        result["opponent_temperature"] = config.opponent_temperature
    if config.learner_seat is not None:
        result["learner_seat"] = config.learner_seat
    # The list the learner's seat played in place of its deck's own.
    if learner_list is not None:
        result["learner_list"] = {
            "path": str(learner_list),
            "sha256": hashlib.sha256(learner_list.read_bytes()).hexdigest(),
        }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf8")
    print(json.dumps(result, sort_keys=True), flush=True)


def status(args: argparse.Namespace) -> None:
    records = read(args.metrics)
    if args.eval_only:
        records = [
            record for record in records if evaluation_for(record) or record.get("evaluation_suite")
        ]
    if args.optimization and sys.stdout.isatty():
        print_optimization_status(records)
    elif args.optimization:
        print(format_optimization_status(records))
    elif args.evaluation_suite and sys.stdout.isatty():
        print_evaluation_suite_status(records)
    elif args.evaluation_suite:
        print(format_evaluation_suite_status(records))
    elif sys.stdout.isatty():
        print_rich_status(records, verbose=args.verbose)
    else:
        print(format_status(records, verbose=args.verbose))


# A training or a suite the card ran out of memory for, its memory taken by
# something beside it (another run, another program), is started again in a
# process of its own after a wait, so many times at most: TRIED counts them
# across the starts.
CARD_MEMORY_TRIES = 3
CARD_MEMORY_WAIT = 120.0
TRIED = "YGO_CARD_MEMORY_TRIED"
_CARD_MEMORY_TOLD = (
    "CUDA out of memory",
    "CUDA error: out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
)


def out_of_card_memory(error: BaseException | None) -> bool:
    """Whether ``error`` is the card without the memory a process asked of it,
    or came of that (raised as what the card's error left was closed)."""
    seen = 0
    while error is not None and seen < 8:
        if isinstance(error, torch.OutOfMemoryError) or (
            isinstance(error, RuntimeError)
            and any(told in str(error) for told in _CARD_MEMORY_TOLD)
        ):
            return True
        if error.__cause__ is not None or error.__suppress_context__:
            error = error.__cause__
        else:
            error = error.__context__
        seen += 1
    return False


def started_again(argv: list[str], args: argparse.Namespace) -> list[str]:
    """The command line a command the card ran out of memory for is started
    again with: a training that has made updates goes on from its latest
    checkpoint (`--continue`) for the updates it had left, its learning rate
    the one that checkpoint's optimizer keeps; anything else as it was."""
    made = getattr(args, "updates_made", 0)
    if args.func is not train or not made:
        return list(argv)
    dropped = {"--updates"} | (
        set() if args.continue_run else {"--resume", "--resume-learning-rate"}
    )
    again: list[str] = []
    words = iter(argv)
    for word in words:
        name = word.split("=", 1)[0]
        if name in dropped:
            if "=" not in word:
                next(words, None)
            continue
        again.append(word)
    if not args.continue_run:
        again.append("--continue")
    return [*again, "--updates", str(args.updates - made)]


def start_again(error: BaseException, args: argparse.Namespace, argv: list[str]) -> None:
    """A training or a suite the card ran out of memory for, started again in
    this process's place after CARD_MEMORY_WAIT seconds, CARD_MEMORY_TRIES
    times at most, the error told first; anything else, past them, or where a
    stop is asked before it starts again (`--stop-file`), raises ``error`` as
    it was."""
    tried = int(os.environ.get(TRIED, "0"))
    if (
        args.func not in (train, evaluate_suite_checkpoints)
        # A run of a ring started again alone would not find its place in it:
        # the ring is launched again, every run from the learner (`ring.py`).
        or getattr(args, "ring_of", 0)
        or not out_of_card_memory(error)
        or tried >= CARD_MEMORY_TRIES
        or _stop_asked(args)
    ):
        raise error
    again = started_again(argv, args)
    # What ran out, and where, as an error ending the process would tell it.
    traceback.print_exception(error, file=sys.stderr)
    print(
        f"The card ran out of memory: started again in {CARD_MEMORY_WAIT:g} s "
        f"({tried + 1} of {CARD_MEMORY_TRIES}): {shlex.join(again)}",
        file=sys.stderr,
        flush=True,
    )
    time.sleep(CARD_MEMORY_WAIT)
    if _stop_asked(args):
        print("A stop was asked meanwhile: not started again.", file=sys.stderr, flush=True)
        raise error
    os.environ[TRIED] = str(tried + 1)
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, "-m", "ygo_training", *again])


def main() -> None:
    parser = build_parser(
        handlers={
            "train": train,
            "status": status,
            "evaluate-suite": evaluate_suite_checkpoints,
            "edopro": play_at_a_table,
            "edopro-review": review_a_duel,
            "rules": match_with_rules,
        },
        default_learner=DEFAULT_LEARNER,
    )
    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted; training stopped.", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as error:  # noqa: BLE001 - raised again unless the card ran out of memory
        start_again(error, args, sys.argv[1:])


if __name__ == "__main__":
    main()

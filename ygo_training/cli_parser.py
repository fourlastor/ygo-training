"""Argument parser construction, separate from command execution."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import (
    BOARD_REPRESENTATIONS,
    CARD_ROWS,
    EFFECT_INDEXES,
    GOLDEN_TRAINING_PROTOCOL,
    GROUPS_OVER,
    IN_FLIGHT_MINIBATCH,
    IN_FLIGHT_UPDATES,
    LEAVE_OUT,
    MEMBER_VALUES,
    OPTIMIZERS,
    OVERLAPS,
    PPO_VALUE_TARGETS,
    ROLLOUT_ESTIMATES,
    SEAT_VIEWS,
    SELF_PLAY_PAIRS,
    TEACHER_TARGETS,
    left_out,
)
from .rewards import RESERVES

Command = Callable[[argparse.Namespace], None]


def _runtime_arguments(
    parser: argparse.ArgumentParser,
    *,
    workers_default: int = 4,
    board_default: str | None = "mean-pool",
) -> None:
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--workers",
        type=int,
        default=workers_default,
        help="the shares an update's duels are dealt in, each drawing the learner's seat in its "
        "duels from a generator of its own, as the worker processes that once played them did: "
        "the duels follow from it",
    )
    parser.add_argument(
        "--pool-threads",
        type=int,
        default=4,
        help="threads of the library's pool, which plays every game",
    )
    parser.add_argument(
        "--pool-slots", type=int, default=16, help="duels in flight on each of those threads"
    )
    parser.add_argument(
        "--pool-groups",
        type=int,
        default=None,
        help="groups a thread's duels are shared out among where the model plays an update's "
        "games: one group's engines run while the model answers another's decisions; where it "
        "is not given, two on a card whose calls are answered from graphs or that keeps duels "
        "in flight, and one otherwise. A measure's games (evaluate-suite, a run's evaluations) "
        "go by groups only where it is named",
    )
    parser.add_argument(
        "--pool-groups-over",
        type=int,
        default=None,
        help="the groups go on together once their rounds hold this many decisions or fewer "
        f"between them; 0: by groups to the last duel; where it is not given, {GROUPS_OVER} for "
        "more groups than one",
    )
    parser.add_argument(
        "--inference-graphs",
        type=int,
        default=None,
        help="calls of the model of up to this many decisions, in an update's games, are answered "
        "at sizes fixed in advance, from CUDA graphs on a card; 0: none; where it is not given, "
        "half the pool's duels on a card that keeps no duels in flight, and none otherwise. "
        "Where it is named, a measure's calls too (evaluate-suite, a run's evaluations), the "
        "held checkpoint's with the model's",
    )
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=GOLDEN_TRAINING_PROTOCOL.seed)
    parser.add_argument(
        "--board-representation",
        choices=BOARD_REPRESENTATIONS,
        default=board_default,
        help="how the network reads the state's cards: their mean (mean-pool); their mean, "
        "and each answer attending to the cards on the field (individual-tokens); or the mean "
        "of the cards once each has read the others, two layers of four heads (attended-mean, "
        "format 19)"
        + (
            ""
            if board_default is not None
            else "; where it is not given, as the first checkpoint's network reads it, "
            "mean-pool with --pilot"
        ),
    )


def _opponent_checkpoint_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--opponent-checkpoint",
        type=Path,
        help=(
            "a checkpoint held as it is, which plays the learner's deck from the other "
            "seat by its first choice, in the cases of the suite whose opponent_policy is "
            "`checkpoint`"
        ),
    )


def _learner_seat_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--learner-seat",
        type=int,
        choices=(0, 1),
        help=(
            "the seat the learner's deck sits in, 0 going first, in every duel and game, "
            "where it is drawn for each otherwise"
        ),
    )


def _resume_arguments(parser: argparse.ArgumentParser) -> None:
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", type=Path)
    resume.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="resume the latest model-*.pt under --run/checkpoints",
    )
    parser.add_argument(
        "--new-pins",
        action="store_true",
        help="with --continue: go on although the policies' pins (duel_revisions) moved "
        "since the run was last made, the move noted in run.json (pin_moves); for a move "
        "whose duels are the old ones (docs/commands.md, 'Moving the pin')",
    )
    parser.add_argument("--allow-overwrite", action="store_true")


def _parts_left_out(given: str) -> tuple[str, ...]:
    parts = tuple(part.strip() for part in given.split(",") if part.strip())
    unknown = [part for part in parts if part not in LEAVE_OUT]
    if unknown or len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError(
            f"name each of {', '.join(LEAVE_OUT)} once at most, not {given!r}"
        )
    return left_out(parts)


def _train_parser(commands: Any, command: Command, default_learner: str) -> None:
    parser = commands.add_parser("train", help="train one learner deck against opponent decks")
    _runtime_arguments(parser, workers_default=GOLDEN_TRAINING_PROTOCOL.workers)
    parser.add_argument(
        "--training-seed",
        type=int,
        help=(
            "seed for training randomness only (rollout duels, sampling, minibatches); "
            "--seed still sets the evaluation games (default: --seed)"
        ),
    )
    parser.add_argument("--run", type=Path, default=Path("runs/training"))
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=96,
        help=(
            "how wide a card's identity and what each answer is told of a card are; a "
            "checkpoint keeps it, and what plays one builds the network it says (default: 96)"
        ),
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=192,
        help="how wide what the network carries of a decision is; a checkpoint keeps it (default: 192)",
    )
    parser.add_argument(
        "--card-rows",
        choices=CARD_ROWS,
        default="halves",
        help=(
            "how the network reads a card's identity: two halves whose rows cards share by the "
            "bits of their codes, or a row of its own for each card of the databases the run "
            "reads, kept in its checkpoints (format 17); a checkpoint keeps it (default: halves)"
        ),
    )
    parser.add_argument(
        "--seat-view",
        choices=SEAT_VIEWS,
        default="shown",
        help=(
            "what the network's seat is shown of a duel: what a pilot is shown; what the seat "
            "keeps of the other player's cards as well, those it was shown and can still tell "
            "apart (format 20, experiments/2026-12-17-kept-cards-and-belief-head.md); all a "
            "player can tell, with no pilot beside the seat, which draws the zones of its cards "
            "(format 21, docs/gen-3-candidates.md, 22); or, for an opponent that cheats and never "
            "plays where people do, the hidden cards too (sighted, format 24); a checkpoint keeps "
            "it (default: shown)"
        ),
    )
    parser.add_argument(
        "--member-values",
        choices=MEMBER_VALUES,
        default="whole",
        help=(
            "how the network reads the value of each member of an answer (a card's level in a "
            "sum, its worth as a tribute, the counters a split takes from it): divided by 65,535, "
            "or each half capped at 16 and divided by 16, as the input gives the answer's own "
            "(format 18); a checkpoint keeps it (default: whole)"
        ),
    )
    parser.add_argument(
        "--effect-index",
        choices=EFFECT_INDEXES,
        default="number",
        help=(
            "how the network reads the effect an answer names, in the answers and the history: "
            "as the input's number, or as one of sixteen, each a row of a table of its own "
            "(format 18); a checkpoint keeps it (default: number)"
        ),
    )
    parser.add_argument(
        "--layer-norm",
        action="store_true",
        help=(
            "normalise what each of the network's layers gives before anything reads it "
            "(LayerNorm; format 22); a checkpoint keeps it (default: not)"
        ),
    )
    parser.add_argument(
        "--answer-layers",
        type=int,
        default=0,
        help=(
            "each answer reads every card of the state and every other answer before it is "
            "scored, in this many layers of attention (format 23); a checkpoint keeps it "
            "(default: 0, its own cards and the state alone)"
        ),
    )
    parser.add_argument(
        "--leave-out",
        type=_parts_left_out,
        default=(),
        help=(
            f"parts of its input the model does not read, comma-separated, of {', '.join(LEAVE_OUT)}: "
            "each is given nothing where it was, the network the same; its checkpoints keep it"
        ),
    )
    parser.add_argument(
        "--card-table",
        type=Path,
        help=(
            "the cards' codes and descriptions the model reads, from checkpoint format 16 "
            "(data/card-descriptions.npz): for --card-descriptions and --hide-identities"
        ),
    )
    parser.add_argument(
        "--card-descriptions",
        action="store_true",
        help="the model reads each card's description, looked up by its code, beside its identity",
    )
    parser.add_argument(
        "--hide-identities",
        type=float,
        default=0.0,
        help=(
            "the share of the cards whose identities the model is not shown in each update, "
            "drawn again each update, the same in its games and its training; at play the "
            "identities of the cards it never trained on are hidden (default: 0)"
        ),
    )
    parser.add_argument(
        "--learner",
        default=default_learner,
        help=(
            "the deck the learner plays; or several, comma-separated, each against every "
            "opponent in equal shares of an update's games (needs --opponents)"
        ),
    )
    parser.add_argument(
        "--opponents",
        help="comma-separated deck IDs (default: every deck of the pool but the learner's)",
    )
    parser.add_argument(
        "--duels",
        type=int,
        default=GOLDEN_TRAINING_PROTOCOL.duels,
        help="total complete duels per update, distributed evenly across workers",
    )
    parser.add_argument(
        "--rollout-temperature",
        type=float,
        default=GOLDEN_TRAINING_PROTOCOL.rollout_temperature,
        help="PPO rollout sampling temperature",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=0.0,
        help=(
            "a floor on the network's confidence: at this share of the learner's Main and "
            "Battle Phase commands, chain windows and yes-or-no questions, an answer drawn "
            "uniformly from its second to sixth likeliest, learned from as a drawn one is "
            "(experiments/2026-11-30-confidence-floor.md); 0, the default: none"
        ),
    )
    parser.add_argument(
        "--chain-pass",
        action="store_true",
        help=(
            "the learner's seats pass, without asking the network, a chain window that holds "
            "no answer the engine counts as special, as EDOPro's automatic chaining does; the "
            "run's evaluations too"
        ),
    )
    parser.add_argument(
        "--chain-order",
        action="store_true",
        help=(
            "the learner's seats take, without asking the network, the first effect of a "
            "forced chain window of two or more, as EDOPro's automatic chain order does; the "
            "run's evaluations too"
        ),
    )
    parser.add_argument(
        "--resident-teachers",
        type=int,
        default=32,
        help=(
            "how many teachers a distillation keeps on the card; the rest are kept in the "
            "machine's memory, pinned, and each is brought to the card in its turn while an "
            "update asks it, the next one's copy made while the one before answers: the "
            "same answers for less of the card. 32, the default"
        ),
    )
    parser.add_argument(
        "--distill-record",
        default=None,
        help=(
            "a record of a distillation's duels to play them again from "
            "(tools/distill_record.py, joined): each decision answered as recorded and held "
            "to the scores recorded beside it, no teacher loaded; each duel ends with its "
            "recorded digest or the run stops. Unset, the default: the duels are played"
        ),
    )
    parser.add_argument(
        "--frozen-play",
        choices=("first", "drawn"),
        default=None,
        help=(
            "who plays a distillation's duels: the networks its decisions are held to "
            "(each seat's teacher, or the reference), at their first choice or drawing at "
            "--rollout-temperature by each decision's own seed, the student's chances and "
            "values kept beside (experiments/2026-12-01-teacher-driven-distillation.md); "
            "unset, the default: the student"
        ),
    )
    parser.add_argument(
        "--updates",
        type=int,
        default=100,
        help=(
            "number of optimizer updates to perform in this invocation; when resuming, "
            "these are additional updates rather than a target checkpoint version"
        ),
    )
    parser.add_argument("--ppo-epochs", type=int, default=GOLDEN_TRAINING_PROTOCOL.ppo_epochs)
    parser.add_argument(
        "--minibatch",
        type=int,
        default=None,
        help=(
            f"decisions a minibatch of PPO takes; where it is not given, {IN_FLIGHT_MINIBATCH} "
            f"with duels kept in flight and {GOLDEN_TRAINING_PROTOCOL.minibatch} otherwise, or "
            "what a run that goes on began with"
        ),
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=GOLDEN_TRAINING_PROTOCOL.learning_rate,
    )
    parser.add_argument(
        "--learning-rate-decay",
        type=float,
        nargs=3,
        default=None,
        metavar=("FINAL", "FROM", "TO"),
        help=(
            "the learning rate lowered over the run as --entropy-decay lowers the bonus: "
            "--learning-rate to the learner's update FROM, FINAL from its update TO on, on a "
            "straight line between"
        ),
    )
    parser.add_argument(
        "--identity-learning-rate-scale",
        type=float,
        default=1.0,
        help="the cards' identity tables learn at this many times the learning rate",
    )
    parser.add_argument(
        "--optimizer",
        choices=OPTIMIZERS,
        default="adam",
        help=(
            "what steps the network's weights: Adam, or muon, by which each matrix of its layers "
            "moves as far along the directions few decisions ask for as along the common ones, by "
            "steps of the size Adam's have; its tables and biases stay Adam's (default: adam)"
        ),
    )
    parser.add_argument(
        "--muon-size",
        type=float,
        default=0.2,
        help=(
            "with --optimizer muon, how large its step of a matrix is, the root mean square of "
            "the step's numbers in the learning rate (default: 0.2, about Adam's own)"
        ),
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help=(
            "over 0, the optimizer is AdamW of this decay: each step pulls every weight of two "
            "dimensions or more toward 0 by the learning rate times it; the biases are not "
            "(default: 0, Adam)"
        ),
    )
    parser.add_argument(
        "--value-coefficient",
        type=float,
        default=0.5,
        help="the value's part in the loss beside the policy's (default: 0.5)",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="the norm each step's gradient of the network is clipped to; 0 clips none (default: 1)",
    )
    parser.add_argument(
        "--distill-reference",
        type=Path,
        help=(
            "a frozen network the --distill-decks keep their answers to: at each "
            "decision of their seats in a duel between two of them, the divergence "
            "from its answers is added to PPO's loss"
        ),
    )
    parser.add_argument(
        "--distill-weight",
        type=float,
        default=0.0,
        help="weight of that divergence, as a multiple of the weight PPO gives a transaction",
    )
    parser.add_argument(
        "--distill-decay",
        type=float,
        nargs=3,
        default=None,
        metavar=("FINAL", "FROM", "TO"),
        help=(
            "that weight lowered over the run as --entropy-decay lowers the bonus: "
            "--distill-weight to the learner's update FROM, FINAL from its update TO on, on a "
            "straight line between; at 0 the frozen network is not asked"
        ),
    )
    parser.add_argument("--distill-decks", help="the decks held so, comma-separated")
    parser.add_argument(
        "--distill-second-reference",
        type=Path,
        help=(
            "a second frozen network, for a duel between two of the "
            "--distill-second-decks: their decisions are held to its answers "
            "instead of the --distill-reference's"
        ),
    )
    parser.add_argument(
        "--distill-second-decks",
        help="the decks held to the second network, comma-separated, among the --distill-decks",
    )
    parser.add_argument(
        "--distill-teachers",
        type=Path,
        help=(
            'a JSON list of teachers, each {"checkpoint": PATH, "decks": [DECK, ...]}: '
            "a decision of a seat playing one of a teacher's decks, in a duel the run "
            "distils, is held to that teacher's answers instead of the "
            "--distill-reference's"
        ),
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=GOLDEN_TRAINING_PROTOCOL.eval_every,
        help="run held-out evaluation every N updates; 0 disables it",
    )
    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=1,
        help=(
            "keep the checkpoint of every Nth update and the latest, removing "
            "the others of this invocation as it goes (default 1: keep all)"
        ),
    )
    parser.add_argument(
        "--keep-checkpoints-from",
        type=int,
        default=0,
        metavar="VERSION",
        help=(
            "keep those --keep-checkpoints keeps only from checkpoint VERSION on: "
            "before it, only the latest, to go on from (default 0: from the first)"
        ),
    )
    parser.add_argument(
        "--keep-checkpoints-at",
        type=int,
        nargs="+",
        metavar="UPDATES",
        help=(
            "keep the checkpoints after these numbers of the run's own updates, and "
            "the latest, in place of --keep-checkpoints: those a run is read at"
        ),
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        help=(
            "a file whose being there ends the run once the update going on is made, "
            "its checkpoint and row written: --continue goes on from it"
        ),
    )
    parser.add_argument(
        "--profile-updates",
        metavar="PLACES",
        help=(
            "updates PyTorch's profiler watches, by their place among those this process "
            "makes (1 its first), by commas, a range as FIRST-LAST: where their time goes "
            "on the card and the processor, kept in --profile-output for "
            "tools/card_profile_report.py (ygo_training/profiling.py)"
        ),
    )
    parser.add_argument(
        "--profile-card",
        metavar="PLACES",
        help=(
            "stretches of updates, named as --profile-updates names them, watched with the "
            "card's work and the calls that hand it over alone, on a clock every run of a ring "
            "shares: for tools/ring_profile_report.py (ygo_training/profiling.py)"
        ),
    )
    parser.add_argument(
        "--profile-clock",
        metavar="PLACES",
        help=(
            "stretches of updates whose parts are timed by the processor's clock alone, with "
            "what each thread ran and waited for a processor: it slows next to nothing"
        ),
    )
    parser.add_argument(
        "--profile-output",
        type=Path,
        help="where the watched updates are kept (default: RUN/profile)",
    )
    parser.add_argument(
        "--eval-suite",
        type=Path,
        help="held-out evaluation suite JSON (default: the learner deck's screen)",
    )
    parser.add_argument(
        "--imitation-only-updates",
        type=int,
        default=0,
        help=(
            "number of initial updates in which the deck's pilot plays the "
            "learner's seat and the learner imitates it"
        ),
    )
    parser.add_argument(
        "--copy-records",
        type=Path,
        help=(
            "the decks' champions' recordings (tools/record_champion.py): the "
            "imitation-only updates deal their games as a copy of the champions plays "
            "them, and play each again from its deck's recording, with no network asked"
        ),
    )
    parser.add_argument(
        "--imitation-teacher",
        action="append",
        metavar="[DECK=]CHECKPOINT",
        help=(
            "a checkpoint the imitation-only updates imitate in the pilot's place: it "
            "plays the learner's seat by its first choice and its answers are the ones "
            "imitated, of every deck the learner plays; or, for a learner of several decks, "
            "DECK=CHECKPOINT once for each, each playing the seats of its deck"
        ),
    )
    parser.add_argument(
        "--imitation-teacher-targets",
        choices=TEACHER_TARGETS,
        default="choice",
        help=(
            "what of --imitation-teacher is imitated: its choice at each decision, as a "
            "pilot's answer is (default), or its distribution over the answers"
        ),
    )
    parser.add_argument(
        "--searched-games",
        nargs="+",
        metavar="SEARCH",
        help=(
            "the outputs of the network's search of the teacher against itself "
            "(tools/network_search.py play, OUT.json with OUT.records.jsonl beside it): the "
            "imitation-only updates play --searched-duels of their duels again from their "
            "games, in their order, from the run's first update, in place of the teacher's "
            "own, their searched seat alone taught; at a decision where the search left the "
            "first choice and its fresh worlds hold the lead by --searched-lead or more, "
            "--searched-weight of the target is the search's answer (none with a lead above 1, "
            "the most a chance can lead by: the same games uncorrected) "
            "(experiments/2026-12-19-search-taught-start.md)"
        ),
    )
    parser.add_argument(
        "--searched-duels",
        type=int,
        default=0,
        help="of each imitation-only update's duels, how many are --searched-games' games",
    )
    parser.add_argument(
        "--searched-weight",
        type=float,
        default=0.5,
        help="the share of a corrected decision's target on the search's answer (default 0.5)",
    )
    parser.add_argument(
        "--searched-lead",
        type=float,
        default=0.02,
        help=(
            "the least lead, in chance, the fresh worlds of a searched decision hold for it to "
            "be taught as a correction (default 0.02: 2 points)"
        ),
    )
    parser.add_argument(
        "--searched-passes",
        type=int,
        default=1,
        help=(
            "how many times the updates go through --searched-games' games, in their order "
            "each time (default 1: each game taught once)"
        ),
    )
    parser.add_argument(
        "--teacher-imitation-weight",
        type=float,
        default=0.0,
        help=(
            "weight of the pilot's answers to the learner's own decisions, "
            "added to the PPO objective"
        ),
    )
    parser.add_argument(
        "--entropy-coefficient",
        type=float,
        default=0.01,
        help="weight of the PPO entropy bonus (default: 0.01)",
    )
    parser.add_argument(
        "--entropy-decay",
        type=float,
        nargs=3,
        default=None,
        metavar=("FINAL", "FROM", "TO"),
        help=(
            "the entropy bonus lowered over the run: --entropy-coefficient to the learner's "
            "update FROM, FINAL from its update TO on, on a straight line between (FROM and TO "
            "the same, a step there); the learner's updates counted as its checkpoints count "
            "them, a ring's every run's passes"
        ),
    )
    parser.add_argument(
        "--logits-threshold",
        type=float,
        default=None,
        help=(
            "ACH's threshold: a decision whose answer already scores this far above the mean "
            "of its legal answers' scores is not pushed higher where its transaction won, nor "
            "one as far below pushed lower where it lost; only the loss is held "
            "(experiments/2026-12-12-sureness-dials-from-nothing.md; default: none)"
        ),
    )
    parser.add_argument(
        "--branch-share",
        type=float,
        default=0.0,
        help=(
            "the share of the learner's first decisions of a transaction, of the kinds a "
            "search judges, whose every answer is played on a turn in the duel's own world, "
            "each answer's score then moved by its lead over the first choice there "
            "(experiments/2026-12-17-every-answer-a-turn-on.md; duels in flight only; "
            "default: 0, none)"
        ),
    )
    parser.add_argument(
        "--branch-weight",
        type=float,
        default=1.0,
        help=(
            "the weight of the branched decisions' term beside PPO's policy loss, as a "
            "transaction's (default: 1)"
        ),
    )
    parser.add_argument(
        "--branch-most",
        type=int,
        default=8,
        help="how many answers of a branched decision are played on, at most (default: 8)",
    )
    parser.add_argument(
        "--branch-points",
        type=float,
        default=10.0,
        help="the lead, in points, over which an answer's push is a whole one (default: 10)",
    )
    parser.add_argument(
        "--branch-aimed",
        default=None,
        metavar="READER",
        help=(
            "a file of tools/risky_decisions.py teach: --branch-share is then the share of the "
            "first decisions of the learner's own seat, those the reader scores likeliest to be "
            "a large mistake, their likeliest answers played on with both seats at their first "
            "choice (experiments/2026-12-25-what-changes-the-play.md)"
        ),
    )
    parser.add_argument(
        "--branch-kinds",
        type=float,
        nargs=4,
        default=None,
        metavar=("MAIN", "BATTLE", "WINDOWS", "YES_NO"),
        help=(
            "in --branch-share's place, the share of each kind of decision's own that "
            "--branch-aimed's reader scores likeliest a large mistake: the Main Phase's "
            "commands, the Battle Phase's, the chain windows, yes or no. The surest of all kinds "
            "together are nearly all of the Main Phase (a reader taught with --facts)"
        ),
    )
    parser.add_argument(
        "--branch-either",
        action="store_true",
        help=(
            "read a branched decision's answer at whichever player's first decision a turn on "
            "comes first, the other's value turned round (default: at its own seat's alone)"
        ),
    )
    parser.add_argument(
        "--branch-pairs",
        action="store_true",
        help=(
            "a branched answer's push moves its score and the first choice's alone, half each; "
            "without it the answers of the decision that were not played move the other way "
            "(experiments/2026-12-25-what-changes-the-play.md)"
        ),
    )
    parser.add_argument(
        "--tidy-share",
        type=float,
        default=0.0,
        help=(
            "the share of the learner's first decisions of a transaction, of the kinds a "
            "search judges, whose likeliest answers are each played on to the end of the turn: "
            "where one leaves the same and more than another in every world, the first is taught "
            "over the second (experiments/2026-12-30-a-correction-for-waste.md; duels in flight "
            "only; default: 0, none)"
        ),
    )
    parser.add_argument(
        "--tidy-weight",
        type=float,
        default=1.0,
        help=(
            "the weight of a pair taught by --tidy-share beside PPO's policy loss, as so many "
            "transactions' (default: 1)"
        ),
    )
    parser.add_argument(
        "--tidy-most",
        type=int,
        default=4,
        help="how many answers of a decision checked for waste are played on, at most (default: 4)",
    )
    parser.add_argument(
        "--tidy-worlds",
        type=int,
        default=4,
        help=(
            "in how many other worlds, what the seat cannot see dealt again, one answer has to "
            "leave more than another to be taught over it (default: 4)"
        ),
    )
    parser.add_argument(
        "--tidy-apart",
        type=int,
        default=0,
        help=(
            "in how many of those worlds the better answer may leave something else than the "
            "other, if not less (experiments/2027-01-01-waste-in-most-worlds.md; default: 0)"
        ),
    )
    parser.add_argument(
        "--tidy-picks",
        type=float,
        default=0.0,
        help=(
            "beside --tidy-share, the share of the picks of a card, an effect's target or one taken "
            "from a Deck, whose first card is checked in the same way, where the seat sees all it "
            "is offered (experiments/2027-01-02-the-right-card-taught.md; default: 0, none)"
        ),
    )
    parser.add_argument(
        "--odd-share",
        type=float,
        default=0.0,
        help=(
            "the share of the learner's own turns run through several times from the first command, "
            "in another world, for one that ends unlike the others: it is played in the duel in "
            "place of the usual one and learned from by the duel's result alone "
            "(experiments/2026-12-31-pushed-from-its-usual-turns.md; duels in flight only; "
            "default: 0, none)"
        ),
    )
    parser.add_argument(
        "--odd-runs",
        type=int,
        default=8,
        help="how many runs through a turn of --odd-share, the first the usual turn (default: 8)",
    )
    parser.add_argument(
        "--odd-temperature",
        type=float,
        default=1.0,
        help="the temperature the other runs' answers are drawn at (default: 1, as it plays)",
    )
    parser.add_argument(
        "--odd-points",
        type=float,
        default=5.0,
        help=(
            "how many points of winning chance the turn tried may lie under the usual one, by the "
            "network's value as the next turn begins (default: 5)"
        ),
    )
    parser.add_argument(
        "--odd-least",
        type=float,
        default=0.001,
        help=(
            "the least chance of an answer the other runs may draw, as the network plays: one "
            "under it is neither drawn nor followed in the duel (default: 0.001)"
        ),
    )
    parser.add_argument(
        "--usual-penalty",
        type=float,
        default=0.0,
        help=(
            "what a turn that ends wholly unlike an ordinary network's earns its decisions, in "
            "values (0.2 is 10 points of winning chance), less where it ends as one: beside the "
            "same turn played by --usual-start and by the learner's own past self "
            "(experiments/2026-12-31-pushed-from-its-usual-turns.md; duels in flight only; "
            "default: 0, nothing)"
        ),
    )
    parser.add_argument(
        "--usual-share",
        type=float,
        default=0.125,
        help="the share of the learner's own turns priced by --usual-penalty (default: 0.125)",
    )
    parser.add_argument(
        "--usual-plays",
        type=int,
        default=4,
        help="how many ordinary plays a priced turn is told beside, an even number (default: 4)",
    )
    parser.add_argument(
        "--usual-start",
        type=Path,
        help="the checkpoint of the network the run begins from, for --usual-penalty",
    )
    parser.add_argument(
        "--usual-every",
        type=int,
        default=500,
        help=(
            "the learner's own past self that plays its usual turns is the latest kept every so "
            "many of its updates, among its kept checkpoints (default: 500)"
        ),
    )
    parser.add_argument(
        "--usual-duels",
        type=int,
        default=26,
        help=(
            "of each rollout's duels against itself, how many meet --usual-start, which says how "
            "strong the learner stands (default: 26)"
        ),
    )
    parser.add_argument(
        "--usual-floor",
        type=float,
        default=0.48,
        help=(
            "the learner's share of the points against --usual-start under which --usual-penalty "
            "is off (default: 0.48)"
        ),
    )
    parser.add_argument(
        "--margin-weight",
        type=float,
        default=0.0,
        help=(
            "how much of a duel's reward is not its result but how many more cards than the "
            "other player a seat has left in the hand and on the field at its end, a tenth of it "
            "each, up to ten (rewards.OutcomeRewardModel); a share under a half (default 0: the "
            "result alone)"
        ),
    )
    parser.add_argument(
        "--reserve-weight",
        type=float,
        default=0.0,
        help=(
            "how much of a duel's reward is not its result but what a seat kept through it: the "
            "mean over its own turns of what --reserve-of names as each ended, up to "
            "--reserve-cards (rewards.reserve_of); with --margin-weight a share under a half "
            "(default 0: the result alone)"
        ),
    )
    parser.add_argument(
        "--reserve-of",
        choices=RESERVES,
        default="hand",
        help=(
            "what a reserve counts: the cards in the hand, or how many more than the other "
            "player in the hand and on the field (default hand)"
        ),
    )
    parser.add_argument(
        "--reserve-cards",
        type=int,
        default=3,
        metavar="CARDS",
        help="how many cards are a whole reserve, more no better (default 3)",
    )
    parser.add_argument(
        "--rare-weight",
        type=float,
        default=None,
        metavar="MOST",
        help=(
            "an answer's push counts one over the chance it was drawn at, MOST times at most, "
            "over the minibatch's mean, and the entropy bonus's push on each answer the same: "
            "what a rarely drawn answer earns moves it as fast as another's, and the chances "
            "rest where they did (ppo.joint_ppo_loss_components; default: none)"
        ),
    )
    parser.add_argument(
        "--decided-entropy",
        type=float,
        default=None,
        metavar="LEAST",
        help=(
            "the entropy bonus of a decision counts 1 less the square of what its seat puts the "
            "duel's end at, between -1 and 1, LEAST at the least: whole in an even duel, next to "
            "nothing in one all but won or lost, where it leaves the play near random "
            "(ppo.open_still; default: whole everywhere)"
        ),
    )
    parser.add_argument(
        "--thin-sure",
        type=float,
        nargs=2,
        default=None,
        metavar=("CHANCE", "ONE_IN"),
        help=(
            "of the transactions whose answers were drawn at a chance of CHANCE or over together, "
            "train on one in ONE_IN, drawn afresh at each epoch, its part in the policy's loss "
            "and the entropy bonus counted for all of them: they hold next to nothing of what "
            "moves the answers, and half of an epoch's decisions "
            "(optimization.PpoOptimizer._thinned; default: none)"
        ),
    )
    parser.add_argument(
        "--logits-threshold-decay",
        type=float,
        nargs=3,
        default=None,
        metavar=("FINAL", "FROM", "TO"),
        help=(
            "ACH's threshold moved over the run as --entropy-decay lowers the bonus: "
            "--logits-threshold to the learner's update FROM, FINAL from its update TO on, on "
            "a straight line between (FROM and TO the same, a step there); a FINAL above it "
            "holds fewer decisions back"
        ),
    )
    parser.add_argument(
        "--clip",
        type=float,
        default=0.2,
        help="PPO's clip on the ratio of an answer's chances to the rollout's (default: 0.2)",
    )
    parser.add_argument(
        "--upgo",
        action="store_true",
        help=(
            "add UPGO to each transaction's advantage, as ygo-agent's trainer does: the "
            "seat's return followed on while the play after it went at least as well as "
            "the value head expected, less the head's estimate"
        ),
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=None,
        help=(
            "stop an update's remaining PPO epochs once a minibatch's approximate "
            "KL to the rollout policy exceeds 1.5x this value (default: off)"
        ),
    )
    parser.add_argument(
        "--imitation-value-weight",
        type=float,
        default=0.0,
        help=(
            "value-head regression toward duel outcomes during imitation-only "
            "updates (default 0: the policy alone is trained)"
        ),
    )
    parser.add_argument(
        "--imitation-value-positions",
        type=int,
        default=0,
        help=(
            "how many of a duel's transactions, drawn at random, carry its "
            "outcome as the value head's target in an imitation-only update "
            "(default 0: every one)"
        ),
    )
    parser.add_argument(
        "--ppo-value-positions",
        type=int,
        default=0,
        help=(
            "how many transactions of each seat of a duel, drawn at random, carry "
            "the value head's target in an update whose games the model plays "
            "(default 0: every one)"
        ),
    )
    parser.add_argument(
        "--ppo-value-target",
        choices=PPO_VALUE_TARGETS,
        default="return",
        help=(
            "what the value head is taught in those updates: `return`, the advantage "
            "added back to its estimate (the default), or `result`, how the seat's duel "
            "ended, whatever --duel-gae-lambda the advantages use"
        ),
    )
    parser.add_argument(
        "--imitation-value-detach",
        action="store_true",
        help=(
            "in imitation-only updates the value head reads the shared state "
            "and sends no gradient of its own into it"
        ),
    )
    parser.add_argument("--teacher-imitation-decay-updates", type=int, default=0)
    parser.add_argument(
        "--duel-gae-lambda",
        type=float,
        default=GOLDEN_TRAINING_PROTOCOL.duel_gae_lambda,
        help="GAE trace decay",
    )
    parser.add_argument(
        "--policy-loss-weight",
        type=float,
        default=1.0,
        help=(
            "weight of the PPO policy term; 0 with --teacher-imitation-weight "
            "trains on teacher labels of the learner's own states alone (DAgger)"
        ),
    )
    parser.add_argument(
        "--teacher-label-fraction",
        type=float,
        default=1.0,
        help=(
            "share of the learner's decisions that keep their teacher label for "
            "--teacher-imitation-weight (default 1: all of them); the games are "
            "the same whatever the share"
        ),
    )
    parser.add_argument(
        "--rollout-estimates",
        choices=ROLLOUT_ESTIMATES,
        default="kept",
        help=(
            "what an update of PPO trains with at each decision: the chances and value its game "
            "was answered with (kept, the default), or those worked out again over the update's "
            "decisions at once (recomputed, the trainer as it was before 2026-10-20)"
        ),
    )
    parser.add_argument(
        "--duels-in-flight",
        type=int,
        default=None,
        help=(
            "duels kept in flight from one update of PPO to the next, a multiple of --duels: "
            "the games of the updates ahead under way while an update's are, an update made of "
            "the next --duels to end, each trained on once (needs --rollout-estimates kept); "
            "0 plays every update's games to their end. Where it is not given: on a card, "
            f"{IN_FLIGHT_UPDATES} times --duels for a run whose updates can keep them (of PPO "
            "from its start, not evaluated as it goes, --eval-every 0, with no card head, "
            "held checkpoint's duels or teacher), the pool's slots raised to hold them "
            "where they do not; 0 "
            "otherwise; or what a run that goes on began with"
        ),
    )
    parser.add_argument(
        "--whole-card-tables",
        action="store_true",
        help=(
            "keep the cards' identity tables of the learner and of every network the run "
            "holds whole, 65,536 rows each, instead of the rows of the cards the duels can "
            "show (ygo_training/card_rows.py): the same answers and the same learning, for more "
            "of the card and more time"
        ),
    )
    parser.add_argument(
        "--padded-minibatches",
        action="store_true",
        help=(
            "take the learner's gradient over every place a minibatch is padded with, "
            "instead of over the cards, answers and notes it holds: the same learning but "
            "for its last digits, for more of the card's time"
        ),
    )
    parser.add_argument(
        "--pool-yields",
        action="store_true",
        help=(
            "run the duels' threads only where no other thread wants the processor (Linux's "
            "SCHED_IDLE): the network's calls and passes, other runs' among them, go before "
            "the duels, which may then have more threads than the machine; the same duels"
        ),
    )
    parser.add_argument(
        "--pool-cores",
        metavar="LIST",
        help=(
            "the processors the duels' threads run on, as taskset lists them (8-23), and the "
            "rest of the run on the others: on a machine with large cores and small ones the "
            "network's calls and passes so keep to the large; the same duels and updates "
            "(default: every thread where the system puts it)"
        ),
    )
    parser.add_argument(
        "--network-cores",
        metavar="LIST",
        help=(
            "the processors the rest of the run runs on, listed the same: alone, the duels' "
            "threads run anywhere (default: those --pool-cores leaves)"
        ),
    )
    parser.add_argument(
        "--minibatch-builders",
        type=int,
        default=1,
        metavar="THREADS",
        help=(
            "threads that build a pass's coming minibatches from the decisions the pool keeps, "
            "each a whole one, while the card works on this one: the same minibatches in the "
            "same order (default: 1)"
        ),
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help=(
            "compile the learner's call in the passes that take a gradient (torch.compile, "
            "ygo_training/compiled.py): the same weights and learning but for the last digits, "
            "a shorter step on a card, some 30 to 60 s of compiling at the start of a process; "
            "the games, the teachers and the passes without a gradient call the plain network"
        ),
    )
    parser.add_argument(
        "--managed-memory",
        action="store_true",
        help=(
            "the run's tensors in CUDA's managed memory, RMM's pool in the place of PyTorch's "
            "allocator, which the driver pages out to the machine's RAM where the card's "
            "memory does not hold them (ygo_training/managed.py; uv run --group managed; on a "
            "card, with --inference-graphs 0)"
        ),
    )
    parser.add_argument(
        "--overlap",
        choices=OVERLAPS,
        default="",
        help=(
            "play the next update's games beside an update's pass, with the weights from "
            "before it, a duel's answers one update older (needs duels in flight; "
            "experiments/2026-10-23-overlap.md): by a second thread, or, the same updates, "
            "in turn by one thread before the pass, what the second thread is held to"
        ),
    )
    parser.add_argument(
        "--ring-of",
        type=int,
        default=0,
        help=(
            "the run as one of so many runs of one recipe, launched together, that make their "
            "passes in turn, one learner among them (ygo_training/ring.py; "
            "experiments/commands/ring.sh launches them): 0, a run alone"
        ),
    )
    parser.add_argument(
        "--ring-replica",
        type=int,
        default=0,
        help="the run's place in its ring, from 0; the last run's checkpoints are the learner's",
    )
    parser.add_argument(
        "--ring-dir",
        default="",
        help="the folder the runs of a ring share, a new one each launch (in /dev/shm: no disk)",
    )
    parser.add_argument(
        "--ring-learner",
        type=Path,
        default=None,
        help=(
            "the run folder of the ring's last run, whose checkpoints are the learner's: with "
            "--continue, every run of the ring goes on from its latest checkpoint"
        ),
    )
    parser.add_argument(
        "--ring-ahead",
        action="store_true",
        help=(
            "in a ring, an update's samples and what its frozen networks answer worked out "
            "before the run's turn, so that the turn is the model's own steps"
        ),
    )
    parser.add_argument(
        "--init-seed",
        type=int,
        default=None,
        help=(
            "the seed of the network a run begins with where it begins from none, beside the "
            "training's: one for every run of a ring"
        ),
    )
    parser.add_argument(
        "--ring-wait",
        type=float,
        default=900.0,
        help="seconds a run of a ring waits for the pass before its own before it fails",
    )
    parser.add_argument(
        "--self-play-duels",
        type=int,
        default=0,
        help=(
            "of an update's duels, how many the learner plays against itself: its own "
            "network in both seats with the learner's deck, every decision of the duel "
            "learned from; the others are against the pilots. In updates that imitate "
            "--imitation-teacher, the teacher plays both seats and both are imitated"
        ),
    )
    parser.add_argument(
        "--self-play-pairs",
        choices=SELF_PLAY_PAIRS,
        default="all",
        help=(
            "which of a learner's decks meet in its duels against itself: any two of them, "
            "one in each seat (all), each deck against itself alone (mirrors), or two "
            "different decks alone (cross)"
        ),
    )
    parser.add_argument(
        "--self-play-held",
        action="store_true",
        help=(
            "in those duels, --opponent-checkpoint in the other seat at its first choice in "
            "place of the learner's own network, each pair of decks as ever: only the "
            "learner's own seat is learned from"
        ),
    )
    parser.add_argument(
        "--deck-champions",
        type=Path,
        help=(
            "a file of champions, [{checkpoint, plays: [deck, ...]}, ...]: in those duels, "
            "where the other seat is dealt a deck of theirs, that champion sits there at its "
            "first choice in place of --opponent-checkpoint, which plays the other decks "
            "(ygo_training/deck_champions.py)"
        ),
    )
    parser.add_argument(
        "--champions-met",
        type=int,
        default=0,
        metavar="N",
        help=(
            "of --deck-champions, how many an update's duels meet, with as many duels each, the "
            "next update's the next ones and all of them before any again; the card holds three "
            "updates' and the rest wait in the machine's memory (0, the default: all of them)"
        ),
    )
    parser.add_argument(
        "--past-selves",
        type=Path,
        help=(
            "the run whose checkpoints are the learner's, this one or a ring's last run: in "
            "--past-self-duels of each rollout's duels against itself one of them sits in the "
            "other seat, drawing its answers, and only the learner's own seat is learned from "
            "(ygo_training/past_selves.py)"
        ),
    )
    parser.add_argument(
        "--past-self-duels",
        type=int,
        default=104,
        help="of each rollout's duels against itself, how many meet a past self",
    )
    parser.add_argument(
        "--past-self-every",
        type=int,
        default=2000,
        help=(
            "a past self is kept every so many of the learner's updates, among its kept "
            "checkpoints (--keep-checkpoints)"
        ),
    )
    parser.add_argument(
        "--past-self-first",
        type=int,
        default=2000,
        help="the learner's update of its first past self",
    )
    parser.add_argument(
        "--past-self-uniform",
        type=float,
        default=0.1,
        help=(
            "the share of rollouts whose past self is drawn alike; the rest draw each by "
            "(1 - x)^2, x the learner's recent share of points against it"
        ),
    )
    parser.add_argument(
        "--past-self-temperature",
        type=float,
        default=1.0,
        help="the temperature a past self draws its answers at; 0, its first choice",
    )
    parser.add_argument(
        "--exploiters",
        type=Path,
        help=(
            "a file of networks made to exploit the learner, [{checkpoint, plays}, ...]: in "
            "--exploiter-duels of each rollout's duels against itself one of them, each in as "
            "many, sits in the other seat with the deck it plays, drawing its answers, and only "
            "the learner's own seat is learned from; in the past selves' place "
            "(ygo_training/exploiters.py)"
        ),
    )
    parser.add_argument(
        "--exploiter-duels",
        type=int,
        default=104,
        help="of each rollout's duels against itself, how many meet an exploiter",
    )
    parser.add_argument(
        "--early-pilots",
        type=int,
        nargs=4,
        default=None,
        metavar=("DUELS", "ENTER", "LEAVE", "GONE"),
        help=(
            "pilots opposite while the learner is young: in DUELS of each rollout's duels against "
            "itself the pilot of the deck in the other seat plays it in the network's place, from "
            "the learner's update ENTER of this run (0, its first) to its update LEAVE, then in "
            "fewer on a straight line, in none from its update GONE on (LEAVE and GONE the same, "
            "a step there); the deals and the decks stay the same, only the learner's own seat is "
            "learned from, and the pilots are never imitated"
        ),
    )
    _learner_seat_argument(parser)
    parser.add_argument(
        "--self-play-weights",
        type=Path,
        help=(
            "a JSON file of a weight for each ordered pair of a learner's decks, "
            '{"OWN>OTHER": weight}: its duels against itself shared out by them, read '
            "when the run starts or goes on"
        ),
    )
    parser.add_argument(
        "--critic",
        action="store_true",
        help=(
            "measure the advantages of an update of PPO against a critic that sees the hidden "
            "cards, in training only (ygo_training/critic.py), begun as the value head and kept "
            "beside each checkpoint, handed on with the network in a ring; the head is still "
            "taught its own return, and nothing that plays holds the critic"
        ),
    )
    parser.add_argument(
        "--critic-deck",
        type=int,
        default=0,
        help="how many of the next cards of each Deck the critic sees as well (default 0)",
    )
    parser.add_argument(
        "--critic-positions",
        type=int,
        default=8,
        help=(
            "of each seat's transactions in a duel, how many the critic is taught the result "
            "of after an update's games, drawn at random (default 8)"
        ),
    )
    parser.add_argument(
        "--critic-learning-rate",
        type=float,
        default=3e-4,
        help="the critic's own learning rate (default 3e-4)",
    )
    parser.add_argument(
        "--card-head",
        action="store_true",
        help=(
            "teach a head that learns how cards work beside PPO (ygo_training/card_head.py): "
            "where the cards of each transaction are at its horizon and what changed, its "
            "gradient reaching the network; kept beside each checkpoint, read by nothing that "
            "plays"
        ),
    )
    parser.add_argument(
        "--card-head-weight",
        type=float,
        default=1.0,
        help=(
            "the weight of the gradient the head gives the network beside PPO's; the head "
            "itself learns as much whatever it is (default 1)"
        ),
    )
    parser.add_argument(
        "--card-head-begun",
        type=Path,
        help="the head a run begins with, as a probe left it (tools/card_head.py); anew if none",
    )
    parser.add_argument(
        "--belief-head",
        action="store_true",
        help=(
            "teach a head that guesses the other player's hidden cards beside PPO "
            "(ygo_training/belief_head.py): their hand, face-down monsters and face-down Spells "
            "and Traps, from the duel with nothing hidden, its gradient reaching the network; "
            "kept beside each checkpoint, read by nothing that plays"
        ),
    )
    parser.add_argument(
        "--belief-head-weight",
        type=float,
        default=1.0,
        help=(
            "the weight of the gradient the belief head gives the network beside PPO's; the "
            "head itself learns as much whatever it is, and at 0 the network as without it "
            "(default 1)"
        ),
    )
    _opponent_checkpoint_argument(parser)
    parser.add_argument(
        "--opponent-checkpoint-duels",
        type=int,
        default=0,
        help=(
            "of an update's duels, how many are against --opponent-checkpoint, of which "
            "only the learner's own decisions are learned from"
        ),
    )
    _resume_arguments(parser)
    parser.add_argument("--resume-learning-rate", type=float)
    parser.set_defaults(func=command)


def _status_parser(commands: Any, command: Command) -> None:
    parser = commands.add_parser("status", help="print training progress")
    parser.add_argument(
        "metrics", type=Path, nargs="?", default=Path("runs/training/metrics.jsonl")
    )
    parser.add_argument("--eval-only", action="store_true")
    view = parser.add_mutually_exclusive_group()
    view.add_argument(
        "--optimization",
        "--ppo",
        dest="optimization",
        action="store_true",
        help=(
            "show per-update optimization health: value explained variance, "
            "approximate KL, clip fraction, entropy, and imitation fit"
        ),
    )
    view.add_argument(
        "--evaluation-suite",
        "--eval-suite",
        dest="evaluation_suite",
        action="store_true",
        help="show pooled and per-matchup evaluation-suite win rates",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.set_defaults(func=command)


def _evaluate_suite_parser(commands: Any, command: Command) -> None:
    parser = commands.add_parser(
        "evaluate-suite",
        help="run a held-out evaluation suite for checkpoints, or for the decks' pilots",
    )
    _runtime_arguments(parser, board_default=None)
    parser.add_argument("checkpoints", type=Path, nargs="*")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=(
            "instead of checkpoints, let the pilot of each learner deck play its "
            "seat: the reference a model is measured against, on the same deals"
        ),
    )
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument(
        "--count-kept",
        action="store_true",
        help=(
            "count, at each of the network's decisions, the other player's cards its seat's kept "
            "view would name beyond what it is shown, summed in each case's summary (`kept`); it "
            "shows the network nothing (experiments/2026-12-17-kept-cards-and-belief-head.md)"
        ),
    )
    parser.add_argument(
        "--learner-list",
        type=Path,
        help=(
            "play the learner's seat with the deck list of this .ydk file in place "
            "of its deck's own: a list no pilot was written for, which the pilot of "
            "the learner's deck plays with --pilot"
        ),
    )
    _opponent_checkpoint_argument(parser)
    _learner_seat_argument(parser)
    parser.add_argument(
        "--together",
        action="store_true",
        help=(
            "keep the games of several cases under way at once, in place of one case after "
            "another: the same games, and many times sooner where the cases are of few games each"
        ),
    )
    parser.add_argument(
        "--opponent-champions",
        type=Path,
        help=(
            "a file of champions, [{checkpoint, plays: [deck, ...]}, ...]: in the cases against "
            "a checkpoint, where the opponent's deck is one of theirs, that champion plays it in "
            "--opponent-checkpoint's place, by its first choice (ygo_training/deck_champions.py)"
        ),
    )
    parser.add_argument(
        "--opponent-temperature",
        type=float,
        help=(
            "the checkpoint in the other seat draws its answers at this temperature, each "
            "by a seed of its game and its place there, in place of its first choice"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help=(
            "the checkpoint measured draws its answers at this temperature, each by a seed "
            "of its game and its place among its seat's decisions, in place of its first "
            "choice"
        ),
    )
    parser.add_argument(
        "--chain-pass",
        action="store_true",
        help=(
            "the learner passes, without asking the network, a chain window that holds no "
            "answer the engine counts as special, as EDOPro's automatic chaining does"
        ),
    )
    parser.add_argument(
        "--chain-order",
        action="store_true",
        help=(
            "the learner takes, without asking the network, the first effect of a forced "
            "chain window of two or more, as EDOPro's automatic chain order does"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.set_defaults(func=command)


def _edopro_parser(commands: Any, command: Command, default_learner: str) -> None:
    parser = commands.add_parser(
        "edopro",
        help="seat a checkpoint in a room hosted in EDOPro (LAN mode), against a player",
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--learner", default=default_learner, help="the deck the checkpoint plays, as it trained"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7911)
    parser.add_argument("--password", default="")
    parser.add_argument("--room-id", type=int, default=0)
    parser.add_argument(
        "--name", help='the player\'s name in the room (default "[AI] <learner> model")'
    )
    parser.add_argument(
        "--version", help="EDOPro's ClientVersion in hex (default: client 41.0, core 11.0)"
    )
    parser.add_argument(
        "--duels", type=int, default=1, help="duels to play, joining the room again for each"
    )
    parser.add_argument(
        "--go-second",
        action="store_true",
        help="take the second turn when the bot wins rock-paper-scissors",
    )
    parser.add_argument(
        "--wait", type=int, default=60, help="seconds to keep trying to reach the room"
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("edopro-logs"),
        help="where each duel's .log (the duel in words) and .trace (its messages) are written",
    )
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument(
        "--replay",
        type=Path,
        help="join nothing: feed a .trace to the seat again and ask the model what it was asked",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="say each decision: the answer, how sure, and the pilot's where it differs",
    )
    parser.add_argument(
        "--rules", type=Path, help="a file of rules over the checkpoint's choices (docs/rules.md)"
    )
    parser.set_defaults(func=command)


def _rules_parser(commands: Any, command: Command, default_learner: str) -> None:
    parser = commands.add_parser(
        "rules",
        help="play a network with a file's rules over it against the network without them",
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("rules", type=Path, help="the file of rules (docs/rules.md)")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--deck",
        action="append",
        help=f"a deck the rules play, as many as are given (default: {default_learner})",
    )
    parser.add_argument(
        "--against",
        action="append",
        default=[],
        help="a deck opposite, as many as are given (default: the rules' own)",
    )
    parser.add_argument(
        "--games", type=int, default=200, help="duels, each deal from both seats (default: 200)"
    )
    parser.add_argument("--seed", type=int, default=2030)
    parser.add_argument(
        "--show", type=int, default=3, help="how many of each rule's changes to tell (default: 3)"
    )
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--slots", type=int, default=64)
    parser.set_defaults(func=command, default_deck=default_learner)


def _edopro_review_parser(commands: Any, command: Command, default_learner: str) -> None:
    parser = commands.add_parser(
        "edopro-review",
        help=(
            "read a duel EDOPro kept again: each player's moves beside the pilot's of "
            "their deck, and beside a checkpoint's"
        ),
    )
    parser.add_argument(
        "replay",
        type=Path,
        help="replay/_LastReplay.yrp of EDOPro's folder, or a replay it saved (.yrpX)",
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="a checkpoint to ask as well, at the moves of whoever played its deck",
    )
    parser.add_argument(
        "--learner", default=default_learner, help="the deck the checkpoint plays, as it trained"
    )
    parser.add_argument(
        "--player",
        help=(
            "whose moves are listed, by a part of their name (default: the player whose "
            "name does not begin with [AI])"
        ),
    )
    parser.add_argument(
        "--decks",
        help=(
            "the deck of the player who went first, then the other's, by their ids in the "
            "pool (default: told from the cards each played)"
        ),
    )
    parser.add_argument(
        "--trace",
        type=Path,
        help=(
            "the bot's own trace of the duel (edopro-logs/*.trace): its decisions as the room "
            "showed them are set beside the same decisions of the duel played again here"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/edopro"),
        help="where the review, the duel as a record and its decisions are written",
    )
    parser.set_defaults(func=command)


def build_parser(
    *,
    handlers: dict[str, Command],
    default_learner: str,
) -> argparse.ArgumentParser:
    """Build the public CLI without importing command implementations."""
    parser = argparse.ArgumentParser(
        prog="python -m ygo_training", description="Training on OCGCore duels"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    _train_parser(commands, handlers["train"], default_learner)
    _status_parser(commands, handlers["status"])
    if "evaluate-suite" in handlers:
        _evaluate_suite_parser(commands, handlers["evaluate-suite"])
    if "edopro" in handlers:
        _edopro_parser(commands, handlers["edopro"], default_learner)
    if "rules" in handlers:
        _rules_parser(commands, handlers["rules"], default_learner)
    if "edopro-review" in handlers:
        _edopro_review_parser(commands, handlers["edopro-review"], default_learner)
    return parser

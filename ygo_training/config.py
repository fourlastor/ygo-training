"""Configuration objects shared by rollout and optimization components."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .deck_champions import read as read_deck_champions
from .exploiters import read as read_exploiters
from .rewards import RESERVES
from .schedules import MAX_EPISODES_PER_ROLLOUT, MAX_SEEDED_WORKERS, SELF_PLAY_PAIRS


@dataclass(frozen=True)
class TrainingProtocolDefaults:
    """Defaults of the training CLI."""

    workers: int = 16
    duels: int = 512
    # One pass over an update's games: in four, PPO undoes a copy of the
    # pilot, and a value head taught results learns them by heart.
    ppo_epochs: int = 1
    minibatch: int = 256
    learning_rate: float = 3e-4
    rollout_temperature: float = 1.0
    duel_gae_lambda: float = 0.95
    eval_every: int = 5
    seed: int = 2011


GOLDEN_TRAINING_PROTOCOL = TrainingProtocolDefaults()
BOARD_REPRESENTATIONS = ("mean-pool", "individual-tokens", "attended-mean")
# How a network reads a card's identity (`TrainerConfig.card_rows`).
CARD_ROWS = ("halves", "cards")
# How a network reads the value of each member of an answer
# (`TrainerConfig.member_values`), and the effect an answer names
# (`TrainerConfig.effect_index`).
MEMBER_VALUES = ("whole", "levels")
EFFECT_INDEXES = ("number", "kinds")
# What steps the network's weights (`TrainerConfig.optimizer`).
OPTIMIZERS = ("adam", "muon")
# What a network's seat is shown of a duel (`TrainerConfig.seat_view`).
SEAT_VIEWS = ("shown", "kept", "full", "sighted")
# What an update of PPO trains with at each decision of its games
# (`TrainerConfig.rollout_estimates`).
ROLLOUT_ESTIMATES = ("recomputed", "kept")
# Parts of its input a model may leave out (`TrainerConfig.leave_out`): the
# seat's own earlier answers.  The two deck lists were parts too, until the
# input dropped them (format 15).
LEAVE_OUT = ("history",)


def left_out(parts: Iterable[str]) -> tuple[str, ...]:
    """Parts of LEAVE_OUT, in its order: one way of naming them for each set."""
    named = set(parts)
    return tuple(part for part in LEAVE_OUT if part in named)


# What a PPO update teaches the value head: see `ppo_value_target`.
PPO_VALUE_TARGETS = ("return", "result")
# What of a checkpoint that is imitated is the target: see `imitation_teacher`.
TEACHER_TARGETS = ("choice", "distribution")
# What an advantage belongs to: a command and the selections it leads to.
GAE_UNIT = "transactions"


# The decisions two groups of duels go on together from, where it is not
# named: what was measured with calls from graphs (`TrainerConfig.calls`).
GROUPS_OVER = 64
# What a run on a card keeps where its command line does not say, decided on
# 2026-10-23 after the run `fast`
# (experiments/2026-10-23-duels-in-flight.md) learned as `all71` did and
# played 1.46 times the duels an hour: so many updates' duels in flight, in
# minibatches of so many decisions.
IN_FLIGHT_UPDATES = 2
IN_FLIGHT_MINIBATCH = 512
# Who plays the next update's games beside an update's pass
# (`TrainerConfig.overlap`).
OVERLAPS = ("thread", "in-turn")


@dataclass(frozen=True)
class Calls:
    """How the model is asked in an update's games: the groups a thread's
    duels are shared out among, the decisions their rounds hold between them
    from which they go on together, and the decisions up to which a call is
    answered from a graph of fixed sizes (`TrainerConfig`)."""

    groups: int = 1
    groups_over: int = 0
    graphs: int = 0


@dataclass
class TrainerConfig:
    """Runtime configuration for :class:`PpoTrainer`.

    Keeping this data object separate means frontends and experiments can
    construct trainers without importing the implementation.
    """

    # The shares an update's duels are dealt in, each drawing the learner's
    # seat in its duels from a generator of its own (`schedules.rollout_games`),
    # as the worker processes that once played them did: the duels follow
    # from it.
    workers: int = 1
    duels: int = 2
    ppo_epochs: int = 2
    minibatch: int = 64
    limit: int = 4096
    # Threads of the library's pool that play every game, each with up to
    # `pool_slots` duels in flight.
    pool_threads: int = 1
    pool_slots: int = 16
    # Whether the pool's threads draw their duels from one queue, each taking
    # the next as a slot comes free, where a duel is otherwise dealt to the
    # thread of its number in advance.
    pool_shared: bool = False
    # How the model is asked in an update's games.  The three that follow are
    # worked out for the device the games are answered on where they are not
    # named (`calls`): on a card the way measured fastest there, on a
    # processor one group and every call as it is.
    #
    # Among how many groups a thread's duels are shared out, where the model
    # plays an update's games: the groups are taken forward one at a time,
    # the engines of one running while the model answers another's
    # decisions.  One group is every duel answered in one call a round.
    pool_groups: int | None = None
    # The groups go on together, every duel answered in one call a round,
    # once their last rounds hold this many decisions or fewer between them:
    # a call costs much the same whatever it holds, and a round split in two
    # pays only while it is large.  0: by groups to an update's last duel.
    pool_groups_over: int | None = None
    # Calls of the model of up to this many decisions, in an update's games,
    # are filled out to sizes fixed in advance and answered from CUDA graphs
    # on a card (graphs.Graphs): a call costs about the same whatever it
    # holds, and replayed from a graph a small one takes a third of it.  A
    # decision's scores then differ in their last digits from those of its
    # own batch.  0: every call as it is.
    inference_graphs: int | None = None
    # The pool's threads run only where no other thread wants the processor
    # (`pool._give_way`): the network's calls and passes go before the duels.
    pool_yields: bool = False
    # The processors the pool's threads run on, a list as `taskset -c` takes it: the
    # rest of the run then runs on the others (`pool._keep_apart`).  A machine with
    # large cores and small ones so keeps its network's threads on the large.
    # None: every thread runs where the system puts it.
    pool_cores: str | None = None
    # The processors the rest of the run runs on, listed the same: with these alone the
    # pool's threads run anywhere.  None: those `pool_cores` leaves.
    network_cores: str | None = None
    # The threads that build a pass's coming minibatches where the pool keeps the
    # decisions, each a whole one, while the card works on this one: the same
    # minibatches in the same order.  Some 40 microseconds a decision, one thread
    # builds a minibatch no sooner than the card is done with the one before.
    minibatch_builders: int = 1
    # The run's tensors in CUDA's managed memory, which the driver pages out to
    # the machine's RAM where the card's memory does not hold them
    # (ygo_training/managed.py): RMM's pool in the place of PyTorch's
    # allocator, on a card and with no calls from graphs, which need PyTorch's.
    managed_memory: bool = False
    # The cards' identity tables of the learner and of every network the run
    # holds kept whole, 65,536 rows each, instead of to the rows of the cards
    # the duels can show (`card_rows`): the same answers and the same learning,
    # for more of the card and more time.
    whole_card_tables: bool = False
    # The learner's passes that take a gradient over every place a minibatch is
    # padded with, instead of over what it holds alone (ygo_training/there.py):
    # the same learning but for the last digits, for more of the card's time.
    padded_minibatches: bool = False
    # The learner's call in the passes that take a gradient compiled by
    # `torch.compile` (ygo_training/compiled.py): the same weights, the same
    # learning but for the last digits, a shorter step on a card.  The games,
    # the teachers and the passes without a gradient call the plain network.
    compile: bool = False
    seed: int = 2011
    device: str = "cpu"
    learning_rate: float = 3e-4
    # The cards' identity tables learn at this many times the learning rate,
    # in a group of the optimizer of their own where it is not 1: a row moves
    # only in the updates whose games show its card
    # (experiments/2026-11-03-card-identities.md).
    identity_learning_rate_scale: float = 1.0
    # The decay of AdamW (docs/gen-3-candidates.md, 17): where it is over 0
    # the optimizer is AdamW, every weight of two dimensions or more (the
    # layers' matrices and the tables) pulled toward 0 at each step by
    # `learning_rate` times it, whatever its gradient; the biases are not.
    # At 0, Adam as every run before it.
    weight_decay: float = 0.0
    # What steps the network's weights (`OPTIMIZERS`): Adam, or with "muon" Muon the matrices of
    # its layers and Adam the rest (`ygo_training/muon.py`).
    optimizer: str = "adam"
    # How large Muon's step of a matrix is, the root mean square of its numbers in the learning
    # rate: Adam's own steps come to about 0.2 of it.
    muon_size: float = 0.2
    # The value's part in the loss beside the policy's. The value's head steps as far whatever it is,
    # an optimizer as Adam sizing its steps itself; what it settles is how much of what moves the
    # layers both read is the value's (experiments/2026-12-26-what-learns-faster.md).
    value_coefficient: float = 0.5
    # The norm every step's gradient of the network is clipped to (docs/gen-
    # 3-candidates.md, 16); at 0, none is, the norm still read.
    max_grad_norm: float = 1.0
    # A frozen network whose answers the old decks keep: at each decision of a
    # seat of one of `distill_decks` in a duel between two of them, the
    # divergence of the model's answers from the reference's is added to
    # PPO's loss, at `distill_weight` times the weight PPO gives a transaction
    # (experiments/2026-11-02-expanded-pool.md, the batch again in two arms).
    distill_reference: str | None = None
    distill_weight: float = 0.0
    distill_decks: list[str] | None = None
    # That weight lowered over the run (`--distill-decay`): FINAL, FROM and TO, as
    # `entropy_decay` lowers the bonus (`schedules.decayed_distill_weight`). A network begun
    # from a copy is held to it at first and let go by degrees; while the weight is 0 the
    # reference is not asked. None, constant.
    distill_decay: tuple[float, int, int] | None = None
    # A second frozen network for a narrower set of those decks: in a duel
    # between two of `distill_second_decks`, the divergence is from its answers
    # instead of the first's, at the same weight (experiments/2026-11-02-
    # expanded-pool.md, batch four: the seventy-one held to
    # seventy-one-champions while the other old decks are held to the start).
    distill_second_reference: str | None = None
    distill_second_decks: list[str] | None = None
    # Teachers a decision is held to by the deck of its seat
    # (experiments/2026-11-17-champions-distilled.md): at each decision of a
    # seat playing one of `distill_teacher_decks[k]`, in a duel the run
    # distils, the divergence is from `distill_teachers[k]`'s answers instead
    # of the reference's, at the same weight.
    distill_teachers: list[str] | None = None
    distill_teacher_decks: list[list[str]] | None = None
    # How many teachers a run keeps on the card, the first of them. The rest are
    # kept in the machine's memory, pinned, each brought to the card in its turn
    # while an update asks it and given back after (`rotation`; a 7M network is
    # 6.3 MiB kept to the rows of the cards duels show, `card_rows`, and 27.6 MiB
    # whole: 32 are under 1 GB either way). The answers are the same either way;
    # only the card's memory and the time to bring them differ.
    resident_teachers: int = 32
    # The deck the learner plays, and the decks it meets: every other deck of
    # the pool when none is named.
    learner_deck: str = "blackwing"
    opponent_decks: list[str] | None = None
    # The decks the learner plays when it plays several: each against every
    # opponent, in equal shares of an update's games, which then go through
    # the library's pool.  `learner_deck` is the first of them.
    learner_decks: list[str] | None = None
    entropy_coefficient: float = 0.01
    # The entropy bonus lowered over the run (`--entropy-decay`): FINAL, FROM and TO, the bonus
    # `entropy_coefficient` to the learner's update FROM, FINAL from its update TO on, on a
    # straight line between (`schedules.decayed_entropy_coefficient`). The learner's updates
    # are counted as its checkpoints count them, a ring's every run's passes; none, constant.
    entropy_decay: tuple[float, int, int] | None = None
    # The learning rate lowered over the run (`--learning-rate-decay`): FINAL, FROM and TO, as
    # `entropy_decay` lowers the bonus (`schedules.decayed_learning_rate`). While a network is far
    # from where it is going a large rate takes it there in fewer duels; where it has come, what
    # its steps still move is mostly chance, and a small one leaves less of it
    # (experiments/2026-12-26-what-learns-faster.md). None, constant.
    learning_rate_decay: tuple[float, int, int] | None = None
    # ACH's threshold (`--logits-threshold`, `ppo.joint_ppo_loss_components`): a decision whose
    # answer already scores this far above the mean of its legal answers is not pushed higher
    # when it won, nor one as far below pushed lower when it lost. None holds none.
    logits_threshold: float | None = None
    # ACH's threshold moved over the run (`--logits-threshold-decay`): FINAL, FROM and TO,
    # `logits_threshold` to the learner's update FROM, FINAL from its update TO on, on a
    # straight line between (`schedules.decayed_logits_threshold`), the learner's updates
    # counted as for `entropy_decay`; none, constant.
    logits_threshold_decay: tuple[float, int, int] | None = None
    # How many times as much an answer's push may count for being rarely drawn
    # (`--rare-weight`, `ppo.joint_ppo_loss_components`): one over its chance, this at most,
    # over the minibatch's mean. None counts every push as its answer was drawn.
    rare_weight: float | None = None
    # The entropy bonus of a transaction counted by how open its duel still is
    # (`--decided-entropy`, `ppo.open_still`): 1 less the square of what its seat put the duel's
    # end at when it answered, this at the least. None counts every one whole.
    decided_entropy: float | None = None
    # The surest transactions thinned (`--thin-sure`, `optimization.PpoOptimizer._thinned`): CHANCE
    # and ONE_IN, of the transactions whose answers were drawn at CHANCE or over together one in
    # ONE_IN trained on, each counted for all of them. None trains on every one.
    thin_sure: tuple[float, int] | None = None
    # PPO's clip on the ratio of an answer's chances to the rollout's.
    clip_epsilon: float = 0.2
    # UPGO, as ygo-agent's trainer adds it (`--upgo`): each transaction's
    # advantage gains the seat's return followed on for as long as the play
    # after it went at least as well as the head expected, less the head's
    # estimate there.  The head's target is the same either way.
    upgo: bool = False
    # Initial updates in which the deck's pilot plays and the learner imitates it.
    imitation_only_updates: int = 0
    # The folder of the decks' champions' recordings (`champion_records`):
    # those updates deal their games as a copy of the teachers would play
    # them, and play each again from its deck's recording.
    copy_records: str | None = None
    # A checkpoint those updates imitate in the pilot's place: it plays the
    # learner's seat by its first choice, through the library's pool, and its
    # answers are the ones imitated.  What of it is the target: its `choice`
    # at a decision, as a pilot's answer is, or its `distribution` over the
    # answers, which also tells what it nearly chose.
    imitation_teacher: str | None = None
    # For a learner of several decks, the one checkpoint teaches every deck
    # (experiments/2026-12-19-search-taught-start.md: a network of the 613
    # lists).  Or a checkpoint for each of its decks in its place, by deck:
    # each plays the seats of its deck, and its answers there are the ones
    # imitated (decided on 2026-10-24,
    # experiments/2026-10-24-specialist-distillation.md).
    imitation_teachers: dict[str, str] | None = None
    imitation_teacher_targets: str = "choice"
    # The searched games those updates are taught beside the teacher's own
    # (experiments/2026-12-19-search-taught-start.md): the outputs of the
    # network's search of the teacher against itself
    # (`tools/network_search.py play`, OUT.json with OUT.records.jsonl beside
    # it), their games taken in their order, `searched_duels` of each
    # update's duels in place of as many of the teacher's, from the run's
    # first update (`searched_games.py`).  Each is played again from its deal
    # by the answers the search played, to the digest it came to, and its
    # searched seat alone is taught: the other's play is the teacher's own.
    # At a decision where the search left the first choice and the fresh
    # worlds it was judged in hold its lead by `searched_lead` or more (in
    # chance: 0.02 is 2 points), `searched_weight` of the target is on the
    # search's answer and the rest is the teacher's distribution.  No value
    # is taught on them: the searched seat wins more than the network does.
    # They are gone through `searched_passes` times, in their order each time
    # (an imitation from nothing on the searched games, taught each more than
    # once: experiments/2026-12-21-search-imitation-from-nothing.md).
    searched_games: list[str] | None = None
    searched_duels: int = 0
    searched_weight: float = 0.5
    searched_lead: float = 0.02
    searched_passes: int = 1
    # Weight of the pilot's labels on the learner's own decisions in PPO updates.
    teacher_imitation_weight: float = 0.0
    teacher_imitation_decay_updates: int = 0
    # Weight of the PPO policy term. Zero with teacher imitation trains the
    # policy on teacher labels of the learner's own states alone (DAgger).
    policy_loss_weight: float = 1.0
    teacher_label_fraction: float = 1.0
    rollout_temperature: float = 1.0
    # A floor on the network's confidence (`floor.py`): at this share of the
    # learner's decisions of the kinds the network search searches, another
    # answer than the one drawn, learned from as a drawn one is.  0: none.
    floor: float = 0.0
    # Who plays a distillation's duels (`frozen_play.py`): the networks its
    # decisions are held to, at their first choice (`first`) or drawing at
    # the rollout's temperature (`drawn`), the student's chances and values
    # kept beside; none, the student.
    frozen_play: str | None = None
    # The record a distillation's duels are played again from
    # (`distill_records.py`, `tools/distill_record.py`): each decision answered as
    # the network it is held to answered it, held to the scores recorded beside
    # it, no teacher loaded; none, the duels are played as they are.
    distill_record: str | None = None
    duel_gae_lambda: float = 1.0
    board_representation: str = "mean-pool"
    # How wide the network is: a card's identity and what its answers are told
    # of a card (`embedding_dim`), and what it carries of a decision
    # (`hidden_dim`). A checkpoint of other widths than these keeps its own
    # (`checkpoints.saved_network_widths`).
    embedding_dim: int = 96
    hidden_dim: int = 192
    # How a card's identity is read (`PolicyValueNet.card_rows`): two halves
    # whose rows cards share by the bits of their codes, or from format 17 a
    # row of its own for each card (`cards`), of those of the checkpoint
    # `identity_codes` names, or where it names none, of the databases the run
    # reads (`card_rows.database_codes`).
    card_rows: str = "halves"
    identity_codes: str | None = None
    # What the network reads of an answer's members and of the effect it
    # names (`PolicyValueNet.member_values`, `PolicyValueNet.effect_index`,
    # docs/gen-3-candidates.md, 18): a member's value as the engine gives it
    # divided by 65,535 (`whole`), or each of its halves capped at 16 and
    # divided by 16 (`levels`), as the input gives the answer's own; the
    # effect as the input's number (`number`), or as one of sixteen, each a
    # row of a table of its own in the answers and the history (`kinds`).
    # Either other than the first is a network of checkpoint format 18.
    member_values: str = "whole"
    effect_index: str = "number"
    # What the network's seat is shown of a duel (`PolicyValueNet.seat_view`):
    # what a pilot is shown (`shown`); from format 20 what the seat keeps of
    # the other player's cards as well, those it was shown and can still tell
    # apart (`kept`, `SeatSetup::kept` in crates/ygo-env,
    # experiments/2026-12-17-kept-cards-and-belief-head.md), in the same
    # arrays; or from format 21 all a player can tell, in arrays of its own
    # beside those (`full`, `SeatSetup::full`, docs/gen-3-candidates.md, 22).
    # No pilot sits beside a seat shown all of it, which draws the zones its
    # cards go to. Or, in format 24, the duel with nothing hidden but the
    # Decks' order, in the arrays of the first (`sighted`, `SeatSetup::sighted`):
    # a network that cheats, an opponent to train and to measure against and
    # nothing else. It never plays where people do
    # (experiments/2026-12-30-an-opponent-that-sees-the-cards.md).
    seat_view: str = "shown"
    # Whether what the network's layers give is normalised, each layer's own
    # (`PolicyValueNet.layer_norm`, `model.NormedLinear`): a network of
    # checkpoint format 22.
    layer_norm: bool = False
    # In how many layers of attention each answer reads every card of the
    # state and every other answer before it is scored; 0, as before: its own
    # cards and the state (`PolicyValueNet.answer_layers`,
    # `model.ReadingAnswers`): a network of checkpoint format 23.
    answer_layers: int = 0
    # A measure's count (`evaluate-suite --count-kept`): at each of the
    # learner's decisions, what its kept view would name of the other
    # player's cards beyond what it is shown (`SeatSetup::count_kept` in
    # crates/ygo-env), summed in each case's summary. It shows the network
    # nothing.
    count_kept: bool = False
    # Parts of LEAVE_OUT the model does not read: each is given nothing where
    # it was, and the network keeps every weight it has, so that models that
    # read less begin as the same network under the same seed.  A checkpoint
    # keeps what its model left out.
    leave_out: tuple[str, ...] = ()
    # What the model is told of a card beside its input, from checkpoint
    # format 16 (`card_table`): the table of the cards' codes and
    # descriptions it reads (`data/card-descriptions.npz`, or a checkpoint
    # that carries one); whether it reads their descriptions; and the share
    # of the cards whose identities it hides in each update, the same cards
    # in its games and its training.  At play it hides the identities of the
    # cards it never trained on.
    card_table: str | None = None
    card_descriptions: bool = False
    hide_identities: float = 0.0
    # Value-head regression toward duel outcomes during imitation-only updates.
    imitation_value_weight: float = 0.0
    # Of a duel's transactions, how many carry its outcome as the head's
    # target there, drawn at random: every one of them when zero.  A duel has
    # one outcome and some seventy transactions to tell it by.
    imitation_value_positions: int = 0
    # Whether the head only reads the shared state in those updates, with no
    # gradient of its own into it.
    imitation_value_detach: bool = False
    # The same choice for the updates whose games the model plays: of each
    # seat's transactions in a duel, how many carry the value head's target,
    # drawn at random; every one of them when zero.  Every transaction still
    # has its advantage, measured against the head.
    ppo_value_positions: int = 0
    # What the head is taught in those updates.  `return` is PPO's own
    # target: the advantage added back to the head's estimate, which holds
    # the head's later estimates of the same duel whenever the advantages
    # are shortened (duel_gae_lambda under 1).  `result` is how the seat's
    # duel ended, as the imitating updates teach it; the advantages are
    # then still measured against the head, shortened or not.
    ppo_value_target: str = "return"
    # Stop an update's PPO epochs once minibatch approximate KL exceeds 1.5x this.
    target_kl: float | None = None
    # Of the duels of an update whose games the model plays, how many it
    # plays against itself: its own network in both seats, the learner's deck
    # on both sides, and every decision of the duel one it learns from.  The
    # others are against the pilots, as all of them are at zero.  In an
    # update that imitates a network (`imitation_teacher`) the network plays
    # both seats of them, and both are imitated.
    self_play_duels: int = 0
    # Which of a learner's decks meet in those duels where it has several:
    # any two of them, one in each seat (`all`), each deck against itself
    # alone (`mirrors`, decided on 2026-10-24,
    # experiments/2026-10-24-two-decks.md), or two different decks alone
    # (`cross`, decided the same day,
    # experiments/2026-10-24-specialist-distillation.md).  A learner of one
    # deck plays its mirror, and has no `cross`.
    self_play_pairs: str = "all"
    # Those duels shared out by a weight for each ordered pair of a learner's
    # decks, "OWN>OTHER" (`schedules.allocate_weighted_pairs`), in place of
    # every pair as often as any other: the weights a run is given, decided
    # on 2026-10-25 (experiments/2026-10-24-four-decks.md).
    self_play_weights: dict[str, float] | None = None
    # A checkpoint held as it is, which plays the learner's deck from the
    # other seat by its first choice: in so many of those duels, where only
    # the learner's own decisions are learned from, and in the cases of an
    # evaluation suite that ask for it.
    opponent_checkpoint: str | None = None
    opponent_checkpoint_duels: int = 0
    # The duels against itself of a learner of several decks, each pair of
    # its decks as ever, with that checkpoint in the other seat at its first
    # choice in place of its own network, and only the learner's own seat
    # learned from (`train --self-play-held`, experiments/2026-11-26-champion-other-seat.md).
    self_play_held: bool = False
    # Champions in that checkpoint's place where the other seat is dealt a deck of theirs
    # (`ygo_training/deck_champions.py`): the file that names them, each a checkpoint and the
    # decks it plays, at its first choice (`train --deck-champions`).
    deck_champions: str | None = None
    # How many of them an update's duels meet, the next update's the next ones
    # (`train --champions-met`): 0, all of them.
    champions_met: int = 0
    # The learner's past selves (`ygo_training/past_selves.py`): the folder of
    # the run whose checkpoints are the learner's, its own or a ring's last
    # run's; in `past_self_duels` of each rollout's duels against itself one of
    # the learner's checkpoints kept every `past_self_every` of its updates
    # from `past_self_first`, drawn as the learner still loses to it (a share
    # `past_self_uniform` of the rollouts alike), sits in the other seat,
    # drawing its answers at `past_self_temperature` (0: at its first choice),
    # and only the learner's own seat is learned from.  Agreed on 2026-12-11
    # for the run from nothing.
    past_selves: str | None = None
    past_self_duels: int = 104
    past_self_every: int = 2000
    past_self_first: int = 2000
    past_self_uniform: float = 0.1
    past_self_temperature: float = 1.0
    # Exploiters opposite, in the past selves' place (`ygo_training/exploiters.py`): the file that
    # names them, each a checkpoint and the deck it plays; in `exploiter_duels` of each rollout's
    # duels against itself one of them, each in as many, sits in the other seat with its own
    # deck, drawing its answers, and only the learner's own seat is learned from.
    exploiters: str | None = None
    exploiter_duels: int = 104
    # Pilots opposite while the learner is young (`--early-pilots`): DUELS, ENTER, LEAVE and
    # GONE, in so many of each rollout's duels against itself the pilot of the deck in the other
    # seat in the network's place from the learner's update ENTER of the run to its update
    # LEAVE, none from its update GONE on, on a straight line between
    # (`schedules.early_pilot_duels`).  Nothing else of those duels changes, and only the
    # learner's own seat is learned from; the pilots' answers are never imitated.  None, no
    # pilot.
    early_pilots: tuple[int, int, int, int] | None = None
    # The seat the learner's deck sits in, 0 going first, in every duel it
    # trains on and every game of an evaluation, where it is drawn for each
    # otherwise (`train --learner-seat`): a deck that only ever plays from
    # one seat, as a game's opponent may.
    learner_seat: int | None = None
    # Where named, that checkpoint in the other seat of an evaluation's games
    # draws its answers at this temperature, each by a seed of its duel and of
    # its place among that seat's decisions, in place of its first choice
    # (`evaluate-suite --opponent-temperature`): how strong it plays drawing its
    # answers, as a network does in the games it trains on.
    opponent_temperature: float | None = None
    # Where named, the network measured draws its answers at this temperature
    # in an evaluation's games, each by a seed of its duel and of its place
    # among its seat's decisions, in place of its first choice
    # (`evaluate-suite --temperature`): how the policy plays as it is, a
    # mixture, where its first choice is a player of its own.
    evaluation_temperature: float | None = None
    # The learner's chain windows that EDOPro's automatic chaining answers are
    # answered so, without asking the network, in the games it trains on and in
    # its evaluations (`train` and `evaluate-suite`, `--chain-pass` and
    # `--chain-order`): one that may be passed with no answer the engine counts
    # as special is passed; a forced one of two effects or more takes the first
    # in the engine's order.
    chain_pass: bool = False
    chain_order: bool = False
    # What an update of PPO trains with at each decision of its games: those
    # the game was answered with (`kept`, the default since 2026-10-20); or
    # the chances and the value the model gives it when worked out again
    # over the update's decisions at once (`recomputed`, the trainer as it
    # was), which differ from a game's, answered in calls of other sizes, in
    # their last digits.
    rollout_estimates: str = "kept"
    # Duels kept in flight from one update of PPO to the next
    # (`pool.Stream`): so many at once, the games of the updates ahead under
    # way while an update's are, and an update made of the next `duels` to
    # end, each trained on once, whole.  0: every update's games played to
    # their end.
    duels_in_flight: int = 0
    # Every answer of a share of the learner's first decisions of the kinds a search judges
    # played on a turn in the duel's own world, and each answer's score moved by its lead over
    # the first choice there (`--branch-share`, `branches`,
    # experiments/2026-12-17-every-answer-a-turn-on.md): the share, 0 for none, and the weight
    # of the term beside PPO's policy loss (`--branch-weight`).
    branch_share: float = 0.0
    branch_weight: float = 1.0
    # How many answers of a branched decision are played on, at most, and the lead whose push is
    # a whole one, in points (`--branch-most`, `--branch-points`); and the file of the reader
    # that picks the decisions (`--branch-aimed`, `branches.RiskReader`), in which case the share
    # is of the first decisions of the learner's own seat, those it scores likeliest to be a
    # large mistake, and both seats take their first choice in their answers' plays.
    branch_most: int = 8
    branch_points: float = 10.0
    branch_aimed: str | None = None
    # In place of one share of every kind of decision together, the share of each kind's own that
    # the reader scores likeliest, of the Main Phase's commands, the Battle Phase's, the chain
    # windows and the yes or no (`--branch-kinds`): the surest of all together are nearly all of
    # the Main Phase.
    branch_kinds: tuple[float, float, float, float] | None = None
    # Whether an answer's play is read at whichever player's first decision a turn on comes first
    # (`--branch-either`), and not at its own seat's alone.
    branch_either: bool = False
    # Whether an answer's push moves its score and the first choice's alone (`--branch-pairs`),
    # and not every legal answer's of its decision.
    branch_pairs: bool = False
    # The share of the same decisions whose likeliest answers are played on to the end of the
    # turn, to tell which wastes less (`--tidy-share`, `tidy`,
    # experiments/2026-12-30-a-correction-for-waste.md), 0 for none; the weight of a sure pair's
    # term beside PPO's policy loss, as so many transactions' (`--tidy-weight`); how many answers
    # are played on, at most, and in how many other worlds a pair is played again (`--tidy-most`,
    # `--tidy-worlds`), in how many of which the better may leave something else, but not less
    # (`--tidy-apart`); and the share of the picks of a card checked beside them (`--tidy-picks`,
    # experiments/2027-01-02-the-right-card-taught.md).
    tidy_share: float = 0.0
    tidy_weight: float = 1.0
    tidy_most: int = 4
    tidy_worlds: int = 4
    tidy_apart: int = 0
    tidy_picks: float = 0.0
    # The share of the learner's own turns run through several times from the first command for one
    # that ends unlike the others, played in the duel in place of the usual one and learned from by
    # its result (`--odd-share`, `usual`, experiments/2026-12-31-pushed-from-its-usual-turns.md), 0
    # for none; how many runs, the first the usual turn (`--odd-runs`); at what temperature the
    # others are drawn (`--odd-temperature`), among answers of what least chance (`--odd-least`);
    # and how many points of winning chance the one tried may lie under the usual turn by the
    # network's value (`--odd-points`).
    odd_share: float = 0.0
    odd_runs: int = 8
    odd_temperature: float = 1.0
    odd_points: float = 5.0
    odd_least: float = 0.001
    # What a turn that ends wholly unlike the ordinary network's earns its decisions
    # (`--usual-penalty`, `usual`, the same record), 0 for nothing; in what share of the learner's
    # own turns (`--usual-share`), beside how many ordinary plays of the turn (`--usual-plays`), by
    # the network the run began from (`--usual-start`, a checkpoint) and by the learner's own
    # latest past self kept every so many of its updates (`--usual-every`); and the share of its
    # points against that first network, met in so many of each rollout's duels (`--usual-duels`),
    # under which it earns nothing (`--usual-floor`).
    usual_penalty: float = 0.0
    usual_share: float = 0.125
    usual_plays: int = 4
    usual_start: str | None = None
    usual_every: int = 500
    usual_duels: int = 26
    usual_floor: float = 0.48
    # How much of the reward is not the duel's result but by how many cards it was won or lost
    # (`--margin-weight`, `rewards.OutcomeRewardModel`): a share under a half, 0 the result alone.
    margin_weight: float = 0.0
    # How much of it is what a seat kept through the duel (`--reserve-weight`,
    # `rewards.reserve_of`): its hand as its own turns ended, or its lead in cards, up to so many.
    reserve_weight: float = 0.0
    reserve_of: str = "hand"
    reserve_cards: int = 3
    # The next update's games played beside an update's pass, with the
    # weights from before it (experiments/2026-10-23-overlap.md): by a
    # second thread (`thread`), or by the same one before the pass
    # (`in-turn`), which gives the same updates and is what the first is
    # held to.  "": each update's games after the pass before it.
    overlap: str = ""
    # A critic that sees the hidden cards, in training only
    # (`ygo_training/critic.py`, experiments/2026-10-22-privileged-critic.md):
    # where it is on, the advantages of an update of PPO are measured
    # against its values in the value head's place, and the head is still
    # taught its own return.  It sees the next `critic_deck` cards of each
    # Deck as well.  After each update's games it is taught the results of
    # `critic_positions` of each seat's transactions a duel, drawn at random,
    # in one pass of minibatches at `critic_learning_rate`.  With duels in
    # flight, a duel's decisions are kept whole beside until it ends; in a
    # ring, the critic is handed on with the network and taught in a run's
    # turn (experiments/2026-12-21-attention-with-sighted-critic.md).
    critic: bool = False
    critic_deck: int = 0
    critic_positions: int = 8
    critic_learning_rate: float = 3e-4
    # A head that learns how cards work, in training only
    # (`ygo_training/card_head.py`, experiments/2026-09-08-engine-transition-
    # prediction.md): where it is on, the cards of the transactions of an
    # update's games are followed to their horizon, and the head is taught
    # in PPO's own minibatches, the gradient it gives the network at
    # `card_head_weight` beside PPO's (the head itself learns as much
    # whatever the weight).
    card_head: bool = False
    card_head_weight: float = 1.0
    # The head as a probe left it (`tools/card_head.py probe`), for a run
    # that begins one: anew where none is named.
    card_head_begun: str | None = None
    # A head that guesses the other player's hidden cards, in training only
    # (`ygo_training/belief_head.py`, experiments/2026-12-17-kept-cards-and-
    # belief-head.md): where it is on, the other player's cards each decision
    # kept does not show are told beside it, and the head is taught in PPO's
    # own minibatches, the gradient it gives the network at
    # `belief_head_weight` beside PPO's (the head itself learns as much
    # whatever the weight; at 0 the network learns as without it).
    belief_head: bool = False
    belief_head_weight: float = 1.0
    # The run as one of `ring_of` runs of one recipe that make their passes
    # in turn, one learner among them (`ygo_training/ring.py`): its place
    # `ring_replica`, the folder they share `ring_dir`, a new one each
    # launch.  `ring_ahead`: an update's samples, and what its frozen
    # networks answer, worked out before the run's turn.  0: a run alone.
    ring_of: int = 0
    ring_replica: int = 0
    ring_dir: str = ""
    ring_ahead: bool = False
    # How long a run of a ring waits for the pass before its own, in seconds.
    ring_wait: float = 900.0
    # The seed of the network a run begins with where it begins from none:
    # the run's own (`seed`) unless told.  The runs of a ring begin from one
    # network, each playing duels of its own seed.
    init_seed: int | None = None

    @property
    def branched(self) -> bool:
        """Whether some of the learner's decisions have their answers played on (`branches`)."""
        return self.branch_share > 0.0 or self.branch_kinds is not None

    @property
    def learners(self) -> list[str]:
        """The decks the learner plays: one, unless several are named."""
        return list(self.learner_decks or [self.learner_deck])

    @property
    def pair_weights(self) -> dict[tuple[str, str], float] | None:
        """The weights of the duels against itself, by ordered pair of decks."""
        if self.self_play_weights is None:
            return None
        return {
            tuple(pair.split(">", 1)): float(weight)  # type: ignore[misc]
            for pair, weight in self.self_play_weights.items()
        }

    @property
    def teachers(self) -> dict[str, str]:
        """The checkpoint that teaches each of the learner's decks, by deck,
        where a network is imitated in the pilot's place."""
        if self.imitation_teacher:
            return {deck: self.imitation_teacher for deck in self.learners}
        return dict(self.imitation_teachers or {})

    def calls(self, device: str) -> Calls:
        """How the model is asked in an update's games answered on
        ``device``: what was named, and for the rest the way of that device.

        On a card with a pool: calls of up to half the pool's duels from
        CUDA graphs, and with them two groups of duels that go on together
        from `GROUPS_OVER` decisions, where a thread's duels share out in
        two.  That is the way measured fastest on the card
        (docs/commands.md, its section on calls from CUDA graphs): half the
        pool's duels is the most a group of two asks at once.  On a
        processor, and where one group and every call as it is.
        """
        fast = str(device).startswith("cuda")
        graphs = self.inference_graphs
        if graphs is None:
            graphs = max(1, self.pool_threads * self.pool_slots // 2) if fast else 0
        groups = self.pool_groups
        if groups is None:
            halved = fast and graphs > 0 and not self.pool_shared and self.pool_slots % 2 == 0
            groups = 2 if halved else 1
        over = self.pool_groups_over
        if over is None:
            over = GROUPS_OVER if groups > 1 else 0
        return Calls(groups=groups, groups_over=over, graphs=graphs)

    def _check_turns(self) -> None:
        """The learner's turns played several times (`usual`) are what they can be."""
        if not 0.0 <= self.odd_share <= 1.0 or not 0.0 < self.usual_share <= 1.0:
            raise ValueError("odd_share and usual_share are shares of the learner's own turns")
        if self.odd_runs < 2 or not self.odd_temperature > 0.0 or not self.odd_points >= 0.0:
            raise ValueError(
                "odd_runs is two or more, odd_temperature over 0 and odd_points 0 or more"
            )
        if not 0.0 <= self.odd_least < 1.0:
            raise ValueError("odd_least is a chance")
        if not 0.0 <= self.usual_penalty or not 0.0 <= self.usual_floor <= 1.0:
            raise ValueError("usual_penalty is 0 or more, and usual_floor a share of points")
        if not self.odd_share and not self.usual_penalty:
            if self.usual_start is not None:
                raise ValueError("usual_start plays the turns that usual_penalty prices")
            return
        if self.odd_share and self.usual_penalty:
            raise ValueError("a turn is played several times for one thing at a time")
        if self.branched or self.tidy_share:
            raise ValueError("a decision's answers are played on for one thing at a time")
        if not self.duels_in_flight:
            raise ValueError("a turn is played several times in duels kept in flight alone")
        if self.floor > 0.0 or self.frozen_play is not None:
            raise ValueError("a floor or a frozen network plays beside no turn played again")
        if self.odd_share:
            if self.critic:
                raise ValueError("an odd turn's credit is cut at the network's own value")
            return
        if self.usual_start is None or self.past_selves is None:
            raise ValueError(
                "usual_penalty prices a turn beside the plays of usual_start, the network the run "
                "begins from, and of the learner's own past selves: it requires both"
            )
        if self.usual_plays < 2 or self.usual_plays % 2:
            raise ValueError("usual_plays is even, half of them by each of the two")
        if self.usual_every <= 0 or self.usual_every % max(1, self.ring_of):
            raise ValueError(
                "usual_every is a number of the learner's updates kept whole: a multiple of ring_of"
            )
        if (
            not 0 < self.usual_duels
            or self.usual_duels + self.past_self_duels > self.self_play_duels
        ):
            raise ValueError("usual_duels are of the duels against itself, beside the past selves'")

    def __post_init__(self) -> None:
        positive_integers = {
            "workers": self.workers,
            "duels": self.duels,
            "ppo_epochs": self.ppo_epochs,
            "minibatch": self.minibatch,
            "limit": self.limit,
            "pool_threads": self.pool_threads,
            "pool_slots": self.pool_slots,
        }
        invalid = [name for name, value in positive_integers.items() if value < 1]
        if invalid:
            raise ValueError(f"{invalid[0]} must be at least 1")
        if self.pool_groups is not None:
            if self.pool_groups < 1 or self.pool_slots % self.pool_groups:
                raise ValueError("pool_groups must share pool_slots out evenly")
            if self.pool_groups > 1 and self.pool_shared:
                raise ValueError("pool_groups and pool_shared do not go together")
        if self.pool_groups_over is not None and self.pool_groups_over < 0:
            raise ValueError("pool_groups_over must be non-negative")
        if self.inference_graphs is not None and self.inference_graphs < 0:
            raise ValueError("inference_graphs must be non-negative")
        if self.minibatch_builders < 1:
            raise ValueError("minibatch_builders must be at least 1")
        if self.managed_memory and not str(self.device).startswith("cuda"):
            raise ValueError("managed_memory is the card's memory: a run on a card")
        if self.managed_memory and self.inference_graphs != 0:
            raise ValueError(
                "calls from graphs need PyTorch's allocator: managed_memory with inference_graphs 0"
            )
        if self.duels < self.workers:
            raise ValueError("duels must be at least workers")
        if self.workers > MAX_SEEDED_WORKERS:
            raise ValueError(f"workers must be at most {MAX_SEEDED_WORKERS}")
        if self.duels > MAX_EPISODES_PER_ROLLOUT:
            raise ValueError(f"duels must be at most {MAX_EPISODES_PER_ROLLOUT}")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.identity_learning_rate_scale <= 0.0:
            raise ValueError("identity_learning_rate_scale must be positive")
        if self.distill_weight < 0.0:
            raise ValueError("distill_weight must be non-negative")
        if bool(self.distill_weight) != bool(self.distill_reference) or bool(
            self.distill_weight
        ) != bool(self.distill_decks):
            raise ValueError("distill_weight, distill_reference and distill_decks go together")
        if self.distill_decay is not None and not self.distill_reference:
            raise ValueError("distill_decay lowers distill_weight: it needs distill_reference")
        if self.distill_decks and not set(self.distill_decks) <= set(self.learners):
            raise ValueError("distill_decks are among the learner's decks")
        if bool(self.distill_second_reference) != bool(self.distill_second_decks):
            raise ValueError("distill_second_reference and distill_second_decks go together")
        if self.distill_second_decks and not set(self.distill_second_decks) <= set(
            self.distill_decks or []
        ):
            raise ValueError("distill_second_decks are among the distill_decks")
        if len(self.distill_teachers or []) != len(self.distill_teacher_decks or []):
            raise ValueError("distill_teachers and distill_teacher_decks go together")
        if self.resident_teachers < 0:
            raise ValueError("resident_teachers is a count of teachers: at least 0")
        if self.distill_teachers:
            if not self.distill_reference:
                raise ValueError("distill_teachers hold decisions of duels the run distils")
            if self.distill_second_reference:
                raise ValueError("distill_teachers and distill_second_reference do not go together")
            taught = [deck for decks in self.distill_teacher_decks or [] for deck in decks]
            if len(taught) != len(set(taught)):
                raise ValueError("a deck is taught by one teacher at most")
            if not set(taught) <= set(self.distill_decks or []):
                raise ValueError("distill_teacher_decks are among the distill_decks")
        if self.rollout_temperature <= 0.0:
            raise ValueError("rollout_temperature must be positive")
        if not 0.0 <= self.floor < 1.0:
            raise ValueError("floor is a share of decisions: at least 0 and under 1")
        if self.distill_record is not None:
            if not self.distill_reference:
                raise ValueError(
                    "distill_record plays a distillation's duels: it needs distill_reference"
                )
            if self.frozen_play is not None:
                raise ValueError("distill_record and frozen_play are one or the other")
            if self.floor > 0.0:
                raise ValueError(
                    "distill_record and floor do not go together: the student plays no answer"
                )
        if self.frozen_play is not None:
            from .frozen_play import PLAYS

            if self.frozen_play not in PLAYS:
                raise ValueError(f"frozen_play must be one of {PLAYS}")
            if not self.distill_reference:
                raise ValueError(
                    "frozen_play plays a distillation's duels: it needs distill_reference"
                )
            if self.floor > 0.0:
                raise ValueError(
                    "frozen_play and floor do not go together: the student plays no answer"
                )
            if (
                self.overlap == "thread"
                and len(self.distill_teachers or []) > self.resident_teachers
            ):
                # The duels beside the pass ask the teachers too: each would bring a
                # teacher kept off the card to it, and give it back, under the other.
                raise ValueError(
                    "frozen_play beside the pass (overlap thread) keeps every teacher on the "
                    "card, resident_teachers at their count: two threads would bring one kept "
                    "off it at once"
                )
        if self.opponent_temperature is not None and self.opponent_temperature <= 0.0:
            raise ValueError("opponent_temperature must be positive")
        if self.evaluation_temperature is not None and self.evaluation_temperature <= 0.0:
            raise ValueError("evaluation_temperature must be positive")
        if self.self_play_held and (not self.opponent_checkpoint or not self.self_play_duels):
            raise ValueError(
                "self_play_held puts opponent_checkpoint in the other seat of the duels "
                "against itself: it needs both"
            )
        if self.deck_champions:
            if not self.self_play_held:
                raise ValueError(
                    "deck_champions sit in the place of the checkpoint held in the duels against "
                    "itself, where theirs is the deck: they need self_play_held"
                )
            # A champion none of whose decks is dealt would never play: a file of other decks.
            for one in read_deck_champions(Path(self.deck_champions)):
                if not set(one["plays"]).intersection(self.learners):
                    raise ValueError(
                        f"{self.deck_champions}: the run names none of the decks that "
                        f"{one['checkpoint']} plays"
                    )
        if self.champions_met < 0 or (self.champions_met and not self.deck_champions):
            raise ValueError("champions_met is a count of deck_champions: it needs them")
        if self.learner_seat not in (None, 0, 1):
            raise ValueError("learner_seat is 0 or 1")
        if not self.learner_deck:
            raise ValueError("learner_deck must name a deck")
        if self.opponent_decks is not None and not self.opponent_decks:
            raise ValueError("opponent_decks must not be empty")
        if self.learner_decks is not None:
            if not self.learner_decks or len(set(self.learner_decks)) != len(self.learner_decks):
                raise ValueError("learner_decks must name decks, each once")
            if self.learner_decks[0] != self.learner_deck:
                raise ValueError("learner_deck must be the first of learner_decks")
        if len(self.learners) > 1 and self.opponent_decks is None:
            raise ValueError("several learner decks require opponent_decks to be named")
        for name, value in {
            "teacher_imitation_weight": self.teacher_imitation_weight,
            "policy_loss_weight": self.policy_loss_weight,
        }.items():
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.teacher_imitation_decay_updates < 0:
            raise ValueError("teacher_imitation_decay_updates must be non-negative")
        # With no policy loss the answers are taught only by a teacher: the copy's
        # labels, or the divergence from frozen networks of a run that distils
        # (experiments/2026-11-17-champions-distilled.md, distillation alone).
        if (
            self.policy_loss_weight == 0.0
            and not self.teacher_imitation_weight
            and not self.distill_weight
        ):
            raise ValueError("a zero policy_loss_weight requires teacher imitation or distillation")
        if not 0.0 < self.teacher_label_fraction <= 1.0:
            raise ValueError("teacher_label_fraction must be above 0 and at most 1")
        if self.teacher_label_fraction < 1.0 and not self.teacher_imitation_weight:
            raise ValueError("a teacher_label_fraction below 1 requires teacher imitation")
        if self.imitation_only_updates < 0:
            raise ValueError("imitation_only_updates must be non-negative")
        if self.imitation_only_updates and self.teacher_imitation_weight:
            raise ValueError("imitation-only updates and teacher imitation are mutually exclusive")
        if self.copy_records and not self.imitation_only_updates:
            raise ValueError("copy_records requires imitation-only updates")
        if self.copy_records and self.teachers:
            raise ValueError("copy_records are played in place of teachers: one or the other")
        if self.imitation_teachers is not None:
            if self.imitation_teacher:
                raise ValueError("imitation_teacher and imitation_teachers are mutually exclusive")
            if sorted(self.imitation_teachers) != sorted(self.learners) or not all(
                self.imitation_teachers.values()
            ):
                raise ValueError("imitation_teachers name a checkpoint for each learner deck")
        if self.teachers and not self.imitation_only_updates:
            raise ValueError("imitation_teacher requires imitation-only updates")
        if self.imitation_teacher_targets not in TEACHER_TARGETS:
            raise ValueError(f"imitation_teacher_targets must be one of {TEACHER_TARGETS}")
        if self.imitation_teacher_targets != "choice" and not self.teachers:
            raise ValueError("imitation_teacher_targets requires an imitation_teacher")
        if self.searched_games is not None:
            if not self.searched_games:
                raise ValueError("searched_games names the search's outputs")
            if self.imitation_teacher_targets != "distribution":
                raise ValueError(
                    "searched_games are taught a teacher's distribution: "
                    "imitation_teacher_targets distribution"
                )
            if not 0 < self.searched_duels < self.duels:
                raise ValueError("searched_duels are some of an update's duels, not all")
            if self.self_play_duels != self.duels:
                raise ValueError(
                    "searched_games take the place of duels against itself: every duel is one"
                )
            if not 0.0 < self.searched_weight <= 1.0:
                raise ValueError("searched_weight must be above 0 and at most 1")
            if self.searched_lead < 0.0:
                raise ValueError("searched_lead must be non-negative")
            if self.searched_passes < 1:
                raise ValueError("searched_passes must be 1 or more")
        elif self.searched_duels:
            raise ValueError("searched_duels requires searched_games")
        elif self.searched_passes != 1:
            raise ValueError("searched_passes requires searched_games")
        if not 0.0 <= self.duel_gae_lambda <= 1.0:
            raise ValueError("duel_gae_lambda must be between 0 and 1")
        if self.board_representation not in BOARD_REPRESENTATIONS:
            raise ValueError(f"board_representation is one of {', '.join(BOARD_REPRESENTATIONS)}")
        # A card's identity is two halves of embedding_dim (`CardIdentityEmbedding`).
        if self.embedding_dim < 2 or self.hidden_dim < 1:
            raise ValueError("embedding_dim is 2 at least and hidden_dim 1 at least")
        if self.card_rows not in CARD_ROWS:
            raise ValueError(f"card_rows is one of {', '.join(CARD_ROWS)}, not {self.card_rows!r}")
        if self.seat_view not in SEAT_VIEWS:
            raise ValueError(f"seat_view is one of {', '.join(SEAT_VIEWS)}, not {self.seat_view!r}")
        of_pilots = self.imitation_only_updates and not (self.teachers or self.copy_records)
        if of_pilots and self.seat_view != "shown":
            raise ValueError(
                "a pilot's games teach a network shown what a pilot is, not seat_view "
                f"{self.seat_view}"
            )
        if self.seat_view == "full" and self.teacher_imitation_weight:
            raise ValueError(
                "no pilot sits beside a seat_view full, for its answers to be imitated"
            )
        if self.identity_codes is not None and self.card_rows != "cards":
            raise ValueError("identity_codes names the cards of a network of a row for each card")
        if self.member_values not in MEMBER_VALUES:
            raise ValueError(
                f"member_values is one of {', '.join(MEMBER_VALUES)}, not {self.member_values!r}"
            )
        if self.effect_index not in EFFECT_INDEXES:
            raise ValueError(
                f"effect_index is one of {', '.join(EFFECT_INDEXES)}, not {self.effect_index!r}"
            )
        if self.layer_norm and (self.critic or self.card_head):
            raise ValueError("a critic or a card head begins as a network without layer_norm")
        if self.answer_layers < 0:
            raise ValueError("answer_layers is 0 or more")
        if self.answer_layers and (self.critic or self.card_head):
            raise ValueError("a critic or a card head begins as a network without answer_layers")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise ValueError("weight_decay is 0 or more")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer is one of {', '.join(OPTIMIZERS)}, not {self.optimizer!r}")
        if self.weight_decay and self.optimizer != "adam":
            raise ValueError("weight_decay is AdamW's: Muon has none")
        if not (math.isfinite(self.muon_size) and self.muon_size > 0.0):
            raise ValueError("muon_size is more than 0")
        if self.muon_size != 0.2 and self.optimizer != "muon":
            raise ValueError("muon_size is the size of Muon's steps: Adam sizes its own")
        if not (math.isfinite(self.value_coefficient) and self.value_coefficient >= 0.0):
            raise ValueError("value_coefficient is 0 or more")
        if not (math.isfinite(self.max_grad_norm) and self.max_grad_norm >= 0.0):
            raise ValueError("max_grad_norm is 0, for none, or more")
        if any(part not in LEAVE_OUT for part in self.leave_out) or len(set(self.leave_out)) != len(
            self.leave_out
        ):
            raise ValueError(f"leave_out names each of {', '.join(LEAVE_OUT)} once at most")
        self.leave_out = left_out(self.leave_out)
        if not 0.0 <= self.hide_identities <= 1.0:
            raise ValueError("hide_identities is a share of the cards, from 0 to 1")
        if (self.card_descriptions or self.hide_identities) and not self.card_table:
            raise ValueError("card_descriptions and hide_identities read a card_table")
        if self.card_table and not (self.card_descriptions or self.hide_identities):
            raise ValueError("a card_table is read for card_descriptions or hide_identities")
        if self.entropy_coefficient < 0.0:
            raise ValueError("entropy_coefficient must be non-negative")
        for name in ("entropy_decay", "learning_rate_decay", "distill_decay"):
            if getattr(self, name) is None:
                continue
            final, begin, end = getattr(self, name)
            if final < 0.0:
                raise ValueError(f"{name}'s final value must be non-negative")
            if int(begin) != begin or int(end) != end or not 0 <= begin <= end:
                raise ValueError(
                    f"{name} runs from a learner's update to one not before it, "
                    "both whole numbers from 0"
                )
            setattr(self, name, (float(final), int(begin), int(end)))
        if self.logits_threshold is not None and not self.logits_threshold > 0.0:
            raise ValueError("logits_threshold must be positive where given")
        if self.logits_threshold_decay is not None:
            final, begin, end = self.logits_threshold_decay
            if self.logits_threshold is None:
                raise ValueError("logits_threshold_decay moves a logits_threshold: give one")
            if not 0.0 < final < math.inf:
                raise ValueError("logits_threshold_decay's final threshold must be positive")
            if int(begin) != begin or int(end) != end or not 0 <= begin <= end:
                raise ValueError(
                    "logits_threshold_decay runs from a learner's update to one not before "
                    "it, both whole numbers from 0"
                )
            self.logits_threshold_decay = (float(final), int(begin), int(end))
        if not 0.0 < self.clip_epsilon < 1.0:
            raise ValueError("clip_epsilon must be between 0 and 1")
        if self.target_kl is not None and not self.target_kl > 0.0:
            raise ValueError("target_kl must be positive")
        if self.imitation_value_weight < 0.0:
            raise ValueError("imitation_value_weight must be non-negative")
        if self.imitation_value_weight and not self.imitation_only_updates:
            raise ValueError("imitation_value_weight requires imitation-only updates")
        if self.imitation_value_positions < 0:
            raise ValueError("imitation_value_positions must be non-negative")
        if self.imitation_value_positions and not self.imitation_value_weight:
            raise ValueError("imitation_value_positions requires an imitation_value_weight")
        if self.ppo_value_positions < 0:
            raise ValueError("ppo_value_positions must be non-negative")
        if self.ppo_value_target not in PPO_VALUE_TARGETS:
            raise ValueError(f"ppo_value_target must be one of {PPO_VALUE_TARGETS}")
        if self.imitation_value_detach and not self.imitation_value_weight:
            raise ValueError("imitation_value_detach requires an imitation_value_weight")
        if self.self_play_duels < 0 or self.opponent_checkpoint_duels < 0:
            raise ValueError("the duels against a network must not be negative")
        if self.self_play_duels + self.opponent_checkpoint_duels > self.duels:
            raise ValueError("the duels against a network are of the update's duels: at most duels")
        if self.opponent_checkpoint_duels and not self.opponent_checkpoint:
            raise ValueError("opponent_checkpoint_duels requires an opponent_checkpoint")
        if self.self_play_pairs not in SELF_PLAY_PAIRS:
            raise ValueError(f"self_play_pairs must be one of {SELF_PLAY_PAIRS}")
        if self.self_play_pairs != "all" and not self.self_play_duels:
            raise ValueError(
                "self_play_pairs names the decks of duels against itself: self_play_duels"
            )
        if self.self_play_pairs == "cross" and len(self.learners) < 2:
            raise ValueError("self_play_pairs cross meets two different decks of the learner's")
        if self.self_play_weights is not None:
            if not self.self_play_duels or len(self.learners) < 2:
                raise ValueError(
                    "self_play_weights share out the duels against itself of several decks"
                )
            if self.self_play_pairs != "all":
                raise ValueError("self_play_weights and self_play_pairs are one or the other")
            for pair, weight in self.self_play_weights.items():
                own, sign, other = pair.partition(">")
                if not sign or own not in self.learners or other not in self.learners:
                    raise ValueError(
                        f"self_play_weights names pairs of the learner's decks: {pair}"
                    )
                if float(weight) < 0:
                    raise ValueError("self_play_weights are not below zero")
            if not any(float(weight) > 0 for weight in self.self_play_weights.values()):
                raise ValueError("self_play_weights are not all zero")
        # Against itself a learner of several decks plays any two of them; a
        # checkpoint held in the other seat plays one deck, but in those duels
        # (self_play_held), where it plays any deck the pairs put there.
        if self.opponent_checkpoint and len(self.learners) > 1 and not self.self_play_held:
            raise ValueError("a checkpoint in the other seat plays one learner deck")
        if self.self_play_held and self.opponent_checkpoint_duels:
            raise ValueError(
                "self_play_held seats the checkpoint in the duels against itself, not in "
                "duels of their own"
            )
        if self.rollout_estimates not in ROLLOUT_ESTIMATES:
            raise ValueError(f"rollout_estimates must be one of {ROLLOUT_ESTIMATES}")
        if self.duels_in_flight:
            if self.duels_in_flight % self.duels or self.duels_in_flight < 2 * self.duels:
                raise ValueError(
                    "duels_in_flight is a multiple of duels, twice them at least: "
                    "an update's games and those of the updates ahead"
                )
            if self.rollout_estimates != "kept":
                raise ValueError(
                    "duels in flight are trained with what their games were answered with: "
                    "rollout_estimates kept"
                )
            if self.pool_threads * self.pool_slots < self.duels_in_flight:
                raise ValueError("duels_in_flight needs as many slots in the pool")
            if self.opponent_checkpoint_duels or self.teacher_imitation_weight:
                raise ValueError(
                    "duels in flight are played against the pilots and the model itself alone, "
                    "or with a checkpoint held in its seat (self_play_held)"
                )
        if self.rare_weight is not None and not 1.0 < self.rare_weight < math.inf:
            raise ValueError("rare_weight is how many times as much at most: over 1, or none")
        if self.decided_entropy is not None and not 0.0 <= self.decided_entropy < 1.0:
            raise ValueError("decided_entropy is the least a bonus counts: from 0 to under 1")
        if self.thin_sure is not None:
            chance, one_in = self.thin_sure
            if not (0.0 < chance < 1.0 and one_in >= 2):
                raise ValueError("thin_sure is a chance under 1 and one in how many, 2 or more")
            if self.distill_reference or self.teacher_imitation_weight:
                raise ValueError("thin_sure leaves out decisions a distillation teaches")
        if not 0.0 <= self.margin_weight < 0.5:
            raise ValueError("margin_weight is a share of the reward, from 0 to under a half")
        if self.reserve_weight < 0.0 or not self.margin_weight + self.reserve_weight < 0.5:
            raise ValueError("reserve_weight and margin_weight together are under a half")
        if self.reserve_of not in RESERVES or self.reserve_cards < 1:
            raise ValueError("reserve_of is hand or lead, and reserve_cards 1 or more")
        if not 0.0 <= self.branch_share <= 1.0:
            raise ValueError("branch_share is a share of decisions, from 0 to 1")
        if not self.branch_weight >= 0.0:
            raise ValueError("branch_weight must be non-negative")
        if self.branch_most < 2 or not self.branch_points > 0.0:
            raise ValueError(
                "branch_most is two answers or more, and branch_points a lead over nought"
            )
        if self.branch_kinds is not None:
            if self.branch_share > 0.0:
                raise ValueError("branch_kinds gives each kind its share in branch_share's place")
            if self.branch_aimed is None:
                raise ValueError("branch_kinds shares out what a reader picks: name branch_aimed")
            if len(self.branch_kinds) != 4 or not all(0 <= each <= 1 for each in self.branch_kinds):
                raise ValueError("branch_kinds is a share, from 0 to 1, of each of four kinds")
            if not any(self.branch_kinds):
                raise ValueError("branch_kinds names a share of one kind at the least")
        if self.branch_aimed is not None and not self.branched:
            raise ValueError("branch_aimed picks what branch_share branches: name a share")
        if self.branch_either and not self.branched:
            raise ValueError("branch_either reads what branch_share branches: name a share")
        if self.branch_pairs and not self.branched:
            raise ValueError("branch_pairs pushes what branch_share branches: name a share")
        if self.branched:
            if not self.duels_in_flight:
                raise ValueError("decisions are branched in duels kept in flight alone")
            if self.floor > 0.0 or self.frozen_play is not None:
                raise ValueError(
                    "a branched decision's answers are drawn by the model and its opponent: "
                    "no floor forces them and no frozen network plays them"
                )
        if not 0.0 <= self.tidy_share <= 1.0:
            raise ValueError("tidy_share is a share of decisions, from 0 to 1")
        if not self.tidy_weight >= 0.0 or self.tidy_most < 2 or self.tidy_worlds < 0:
            raise ValueError(
                "tidy_weight and tidy_worlds are 0 or more, and tidy_most two answers or more"
            )
        if not 0 <= self.tidy_apart <= self.tidy_worlds:
            raise ValueError("tidy_apart is a number of the tidy_worlds")
        if not 0.0 <= self.tidy_picks <= 1.0 or (self.tidy_picks and not self.tidy_share):
            raise ValueError("tidy_picks is a share of picks, from 0 to 1, beside a tidy_share")
        if self.tidy_share > 0.0:
            if self.branched:
                raise ValueError("a decision's answers are played on for one thing at a time")
            if not self.duels_in_flight:
                raise ValueError("decisions are checked for waste in duels kept in flight alone")
            if self.floor > 0.0 or self.frozen_play is not None:
                raise ValueError("a floor or a frozen network plays beside no check for waste")
        self._check_turns()
        if self.overlap:
            if self.overlap not in OVERLAPS:
                raise ValueError(f"overlap must be one of {OVERLAPS}")
            if not self.duels_in_flight:
                raise ValueError("the next update's games beside the pass are duels in flight")
            if self.imitation_only_updates or self.hide_identities:
                raise ValueError(
                    "the next update's games beside the pass are of updates of PPO, by a model "
                    "that hides nothing"
                )
            if self.inference_graphs:
                raise ValueError(
                    "the games beside the pass are answered by a copy of the model, as it is"
                )
        if self.critic_deck < 0 or self.critic_positions < 1:
            raise ValueError("critic_deck must be non-negative, and critic_positions at least 1")
        if self.critic_learning_rate <= 0.0:
            raise ValueError("critic_learning_rate must be positive")
        if self.critic_deck and not self.critic:
            raise ValueError("critic_deck is what a critic sees: it requires the critic")
        if self.critic:
            # The cards it reads count for nothing a model hides.  Duels in
            # flight are each handed over whole once ended, their decisions
            # kept whole beside until then (`pool.Stream`).
            if self.imitation_only_updates or self.teacher_imitation_weight:
                raise ValueError("a critic gives the credit of updates of PPO alone")
            if self.hide_identities:
                raise ValueError("a critic does not go with a model that hides identities")
        if self.past_selves:
            if not 0 < self.past_self_duels <= self.self_play_duels:
                raise ValueError(
                    "past_self_duels are of the duels against itself: from 1 to self_play_duels"
                )
            if self.self_play_held:
                raise ValueError(
                    "self_play_held holds a checkpoint in every duel against itself: "
                    "no past self sits there"
                )
            if self.past_self_every <= 0 or self.past_self_every % max(1, self.ring_of):
                raise ValueError(
                    "past_self_every is a number of the learner's updates kept whole: "
                    "a multiple of ring_of"
                )
            if self.past_self_first <= 0 or self.past_self_first % self.past_self_every:
                raise ValueError("past_self_first is a multiple of past_self_every")
            if not 0.0 <= self.past_self_uniform <= 1.0:
                raise ValueError("past_self_uniform is a share, from 0 to 1")
            if self.past_self_temperature < 0.0:
                raise ValueError("past_self_temperature is 0 (the first choice) or more")
        if self.exploiters:
            if self.past_selves:
                raise ValueError("the exploiters sit in the past selves' place: name one of them")
            if self.self_play_held:
                raise ValueError(
                    "self_play_held holds a checkpoint in every duel against itself: "
                    "no exploiter sits there"
                )
            if not 0 < self.exploiter_duels <= self.self_play_duels:
                raise ValueError(
                    "exploiter_duels are of the duels against itself: from 1 to self_play_duels"
                )
            played = {one["plays"] for one in read_exploiters(Path(self.exploiters))}
            missing = sorted(played.difference(self.learners))
            if missing:
                raise ValueError(
                    f"the exploiters play decks the run does not name: {', '.join(missing)}"
                )
        if self.early_pilots is not None:
            duels, enter, leave, gone = (int(given) for given in self.early_pilots)
            if not 0 < duels <= self.self_play_duels:
                raise ValueError(
                    "early_pilots are of the duels against itself: from 1 to self_play_duels"
                )
            if not 0 <= enter <= leave <= gone or enter == gone:
                raise ValueError(
                    "early_pilots enter at a learner's update, 0 or later, leave at that one or "
                    "a later one, and are gone no earlier, one update after they enter at least"
                )
            if self.self_play_held:
                raise ValueError(
                    "self_play_held holds a checkpoint in every duel against itself: "
                    "no pilot sits there"
                )
            self.early_pilots = (duels, enter, leave, gone)
        if self.ring_of:
            if self.ring_of < 2:
                raise ValueError("a ring is of two runs at least (ring_of 0: a run alone)")
            if not 0 <= self.ring_replica < self.ring_of:
                raise ValueError("ring_replica is from 0 to ring_of less 1")
            if not self.ring_dir:
                raise ValueError("the runs of a ring share a folder: ring_dir")
            if self.ring_wait <= 0.0:
                raise ValueError("ring_wait must be positive")
            # What else learns has an optimizer of its own, which no run hands
            # on: but the critic that sees the hidden cards and the head that
            # guesses them (`Ring.after`).
            if self.card_head:
                raise ValueError(
                    "a ring hands on the network, its critic and its belief head: no card head"
                )
        elif self.ring_replica or self.ring_dir or self.ring_ahead:
            raise ValueError("ring_replica, ring_dir and ring_ahead are of a ring: ring_of")
        if self.card_head_weight < 0.0:
            raise ValueError("card_head_weight must be non-negative")
        if self.card_head_begun and not self.card_head:
            raise ValueError("card_head_begun is the head a run begins with: it requires the head")
        if self.card_head:
            if self.duels_in_flight:
                raise ValueError("the head's labels come of an update's games played to their end")
            if self.imitation_only_updates or self.teacher_imitation_weight:
                raise ValueError("the head that learns how cards work is taught in updates of PPO")
        if self.belief_head_weight < 0.0:
            raise ValueError("belief_head_weight must be non-negative")
        if self.belief_head:
            if self.card_head:
                raise ValueError(
                    "a run teaches one head beside the network: the card head or the belief head"
                )
            if self.imitation_only_updates or self.teacher_imitation_weight:
                raise ValueError(
                    "the head that guesses the hidden cards is taught in updates of PPO"
                )

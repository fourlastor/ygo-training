"""The PPO trainer's composition root."""

from __future__ import annotations

import atexit
import copy
import json
import os
import random
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from torch.profiler import record_function

from . import copies, managed, there
from .belief_head import PREFIX as BELIEF_PREFIX
from .belief_head import BeliefHead
from .branches import RiskReader
from .card_head import PREFIX, CardHead
from .card_rows import CardRows, database_codes, database_rows, parameter_count, whole_optimizer
from .card_table import CardTable
from .champion_records import Recordings
from .checkpoints import (
    load_beside,
    load_inference_model,
    records_fingerprint,
    save,
    saved_identity_codes,
    value_fingerprint,
    write,
    write_beside,
)
from .config import TrainerConfig
from .critic import SightedCritic, drawn, transaction_roots
from .deck_champions import DeckChampions
from .deck_champions import read as read_deck_champions
from .distill_records import DistillRecord, RecordedPlay, Unasked
from .environment import Environment, listed, pool
from .exploiters import Exploiters
from .exploiters import read as read_exploiters
from .frozen_play import FrozenPlay
from .graphs import Graphs
from .model import PolicyValueNet
from .muon import Muon, matrices
from .optimization import DIAGNOSTIC_STEP_KEYS, PpoOptimizer
from .orchestration import Coordinator, evaluation_assignments
from .past_selves import START, PastSelves
from .pool import SHOWN, DuelPool, Locked, Stream, imitation_games, sampled_games, taught_games
from .pool import evaluate_games as pooled_games
from .profiling import GAMES, PASS, span
from .rewards import OutcomeRewardModel
from .ring import Ring
from .rotation import kept_off_card
from .searched_games import Searched, SearchedGame, searched
from .trainer import Trainer
from .usual import Priced, Tried


def teachers_places(count: int, device: str, resident: int) -> list[str]:
    """Where each of a run's ``count`` teachers is kept, in their order: the first
    ``resident`` (`TrainerConfig.resident_teachers`) on its device, the rest in the
    machine's memory, each brought to the card in its turn while an update asks it
    (`rotation`)."""
    kept = min(count, resident)
    return [device] * kept + ["cpu"] * (count - kept)


# The arrays of the model's input that hold cards by their codes: those of
# every decision, or of the one or the other way a decision names its cards
# (`schema.TOLD_ARRAY_SCHEMA`).
CARD_ARRAYS = (
    "state_card",
    "context_card",
    "action_card",
    "action_member_card",
    "history_card",
    "named_card",
    "note_card",
)
# How many decisions the critic values at once, without a gradient.
CRITIC_CHUNK = 1024
# The head that learns how cards work begins anew, and learns at the rate
# the critic does, whatever the network's.
CARD_HEAD_LEARNING_RATE = 3e-4
# So does the head that guesses the other player's hidden cards.
BELIEF_HEAD_LEARNING_RATE = 3e-4


def parameter_groups(
    model: torch.nn.Module,
    learning_rate: float,
    identity_scale: float,
    weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """The model's weights as the optimizer takes them: one group, or the
    cards' identity tables in a second at ``identity_scale`` times the rate,
    which a resumed rate keeps (`lr_scale`). With ``weight_decay`` each is
    two: its weights of two dimensions or more, the layers' matrices and the
    tables, which decay (`decays`), and the others, the biases, which do
    not."""
    if identity_scale == 1.0:
        groups = [{"params": list(model.parameters())}]
    else:
        named = list(model.named_parameters())
        identity = [value for name, value in named if name.startswith("card_identity.")]
        if not identity:
            raise ValueError("the model has no card identity tables to set apart")
        rest = [value for name, value in named if not name.startswith("card_identity.")]
        groups = [
            {"params": rest, "lr_scale": 1.0},
            {"params": identity, "lr": learning_rate * identity_scale, "lr_scale": identity_scale},
        ]
    if weight_decay == 0.0:
        return groups
    return [
        {
            **group,
            "params": params,
            "weight_decay": weight_decay if decays else 0.0,
            "decays": decays,
        }
        for group in groups
        for decays in (True, False)
        for params in [[value for value in group["params"] if (value.ndim >= 2) == decays]]
        if params
    ]


def optimizer_of(model: torch.nn.Module, config: TrainerConfig) -> torch.optim.Optimizer:
    """The learner's optimizer: Adam, or with a decay (`TrainerConfig.
    weight_decay`) AdamW, its decay on the weights `parameter_groups` sets
    apart for it, or Muon for the layers' matrices and Adam for the rest
    (`TrainerConfig.optimizer`)."""
    groups = parameter_groups(
        model, config.learning_rate, config.identity_learning_rate_scale, config.weight_decay
    )
    if config.weight_decay > 0.0:
        return torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=config.weight_decay)
    if config.optimizer == "muon":
        return Muon(groups, matrices(model), config.muon_size, lr=config.learning_rate)
    return torch.optim.Adam(groups, lr=config.learning_rate)


def configure_reproducible_torch(requested_device: str) -> None:
    """Require deterministic optimization kernels for reproducible branches."""
    if requested_device == "cuda":
        # CUDA reads this when creating cuBLAS handles. Set it before the first
        # model or optimizer tensor reaches the device.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    # Without filling the memory they hand out, which deterministic algorithms
    # do unless told, so that an operation reading memory it never wrote would
    # give the same numbers twice. None of training's does: six champions'
    # sixteen updates at once leave the weights and the optimizer the same to
    # the bit either way. The filling was over a third of the pieces of the
    # card's work, and six champions at once make 8.7% more updates an hour
    # without it (docs/commands.md, a watched update).
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class PpoTrainer(Trainer):
    """Compose the library's pool of duels, the games of each update and PPO
    optimization.  Every game, an update's and an evaluation's, is played
    through the pool."""

    def __init__(self, root: Path, config: TrainerConfig):
        self.root = root.resolve()
        self.config = config
        configure_reproducible_torch(config.device)
        self.device = (
            config.device if config.device == "cpu" or torch.cuda.is_available() else "cpu"
        )
        random.seed(config.seed)
        # The network a run begins with where it begins from none: of its own
        # seed, or of `init_seed`, one for every run of a ring.
        torch.manual_seed(config.seed if config.init_seed is None else config.init_seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        self.model = PolicyValueNet(
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            board_representation=config.board_representation,
            leave_out=config.leave_out,
            cards=None if config.card_table is None else CardTable.read(config.card_table),
            descriptions=config.card_descriptions,
            hide_identities=config.hide_identities,
            identity_codes=self._identity_codes(),
            member_values=config.member_values,
            effect_index=config.effect_index,
            seat_view=config.seat_view,
            layer_norm=config.layer_norm,
            answer_layers=config.answer_layers,
        ).to(self.device)
        if config.init_seed is not None:
            # What follows draws from the run's own seed, as it would.
            torch.manual_seed(config.seed)
        # The rows of the cards' identity tables that duels read, to which the
        # learner and every network the run holds are kept (`card_rows`): the
        # same answers and the same learning, for a ninth of the tables. A run
        # may keep them whole, and one with a critic or a card head, which
        # learn from copies of the learner beside it, keeps the learner's.
        self.card_rows: CardRows | None = None
        if not config.whole_card_tables:
            self.card_rows = database_rows(self.root)
            self.card_rows.places(self.device)
            if not (config.critic or config.card_head):
                self.model.card_identity.keep(self.card_rows, learns=True)
        # Of a model that hides identities, in the update under way: the
        # cards of its table hidden, and those it has been trained on.
        self._hidden: np.ndarray | None = None
        self._trained: np.ndarray | None = None
        self._codes: np.ndarray | None = None
        if self.model.hides_identities:
            self._codes = self.model.card_codes.cpu().numpy()
        self.initial_model_fingerprint = value_fingerprint(self.model.state_dict())
        # How the model is asked in an update's games: what the run named,
        # and for the rest the way of the device the games are answered on.
        self.calls = config.calls(self.device)
        # The calls of them that are answered at sizes fixed in advance, from
        # CUDA graphs on a card.
        self.graphs: Graphs | None = None
        self._graphs_failure_told = False
        if self.calls.graphs:
            self.graphs = Graphs(self.model, self.device, largest=self.calls.graphs)
        # The checkpoints the imitation-only updates imitate in the pilot's
        # place, when they are named, one for each of the learner's decks,
        # and what a run says of them: of a learner of one deck, its
        # teacher's alone.
        self.teachers: dict[str, PolicyValueNet] = {}
        self.teacher_description: dict[str, Any] | None = None
        if config.teachers:
            # A network draws its first parameters when it is built: the
            # generator is left where the learner's left it, and the run goes
            # on as one without a teacher would.
            drawn = torch.get_rng_state()
            described: dict[str, dict[str, Any]] = {}
            # A checkpoint that teaches several decks is loaded once, and is
            # the one network of all of them: one teacher of the 613 lists.
            loaded: dict[Path, tuple[PolicyValueNet, dict[str, Any]]] = {}
            for deck, named in config.teachers.items():
                path = Path(named).resolve()
                if path not in loaded:
                    teacher, saved = load_inference_model(path, device=self.device)
                    self._shown_alike(teacher, path)
                    teacher.requires_grad_(False)
                    # Its fingerprint is of its tables whole, taken before
                    # they are kept to the rows duels read.
                    loaded[path] = (
                        teacher,
                        {
                            "path": str(path),
                            "step": saved.get("step"),
                            "fingerprint": value_fingerprint(teacher.state_dict()),
                            "board_representation": teacher.board_representation,
                            "targets": config.imitation_teacher_targets,
                        },
                    )
                    if self.card_rows is not None:
                        teacher.card_identity.keep(self.card_rows)
                self.teachers[deck], told = loaded[path]
                described[deck] = dict(told)
            torch.set_rng_state(drawn)
            self.teacher_description = (
                described[config.learner_deck] if config.imitation_teacher else described
            )
        # The teachers' calls answered from CUDA graphs, and their duels taken
        # forward by the pool's groups, where the run names its graphs and its
        # groups: a copy keeps its earlier calls otherwise, as the teachers'
        # first choices can then go another way where two answers score the
        # same to their last digits.
        self.teacher_graphs: dict[str, Graphs] = {}
        if self.teachers and config.inference_graphs:
            # One graph of each network, whichever decks it teaches.
            made: dict[int, Graphs] = {}
            for deck, teacher in self.teachers.items():
                if id(teacher) not in made:
                    made[id(teacher)] = Graphs(
                        teacher, self.device, largest=config.inference_graphs
                    )
                self.teacher_graphs[deck] = made[id(teacher)]
        self._teacher_graphs_failure_told = False
        # The checkpoint held as it is for the other seat, when one is named:
        # in duels of an update and in the cases of a suite that ask for it.
        self.held: PolicyValueNet | None = None
        self.held_description: dict[str, Any] | None = None
        if config.opponent_checkpoint:
            # As with a teacher: the generator is left where the learner's
            # left it.
            drawn = torch.get_rng_state()
            path = Path(config.opponent_checkpoint).resolve()
            # It plays the other seat: its decks are the opponents', the
            # other seat's the learner's.
            pairings = (
                None
                if config.opponent_decks is None
                else {
                    (theirs, ours) for theirs in config.opponent_decks for ours in config.learners
                }
            )
            self.held, saved = load_inference_model(path, device=self.device, pairings=pairings)
            torch.set_rng_state(drawn)
            self.held.requires_grad_(False)
            self.held_description = {
                "path": str(path),
                "step": saved.get("step"),
                "fingerprint": value_fingerprint(self.held.state_dict()),
                "board_representation": self.held.board_representation,
            }
            if self.card_rows is not None:
                self.held.card_identity.keep(self.card_rows)
            folded = saved.get("metadata", {}).get("folded_deck_lists")
            if folded is not None:
                self.held_description["folded_deck_lists"] = folded
        # The champions a measure seats in its place, each with its own decks
        # (`seat_champions`).
        self.opponent_champions: DeckChampions | None = None
        # Its calls in a measure's games answered from CUDA graphs, where the
        # run names its graphs, as the model's are there (`evaluate_games`).
        self.held_graphs: Graphs | None = None
        if self.held is not None and config.inference_graphs:
            self.held_graphs = Graphs(self.held, self.device, largest=config.inference_graphs)
        # The frozen network the old decks keep their answers to, where the run
        # distils them: asked again in each update's pass at the decisions of
        # their seats in duels between two of them.  As with a teacher, the
        # generator is left where the learner's left it.
        # A second one, where a narrower set of those decks is held to another
        # network in duels between two of them.
        self.reference: PolicyValueNet | None = None
        self.second_reference: PolicyValueNet | None = None
        self.reference_description: dict[str, Any] | None = None
        if config.distill_reference:
            self.reference, described = self._frozen(config.distill_reference)
            self.reference_description = {
                **described,
                "weight": config.distill_weight,
                "decks": list(config.distill_decks or []),
            }
            if config.distill_second_reference:
                self.second_reference, described = self._frozen(config.distill_second_reference)
                self.reference_description["second"] = {
                    **described,
                    "decks": list(config.distill_second_decks or []),
                }
        # Teachers held to seat by seat, by the deck the seat plays: as many as the
        # run keeps on the card, the rest in the machine's memory, each brought to
        # the card in its turn for its decisions of an update
        # (`optimization.PpoOptimizer._frozen_answers`, `rotation`).
        # Taught from a record, a teacher is never asked, nor loaded: its scores are
        # the record's (`distill_records`).
        self.distill_teachers: list[torch.nn.Module] = []
        if config.distill_teachers:
            assert self.reference_description is not None
            self.reference_description["teachers"] = []
            places = teachers_places(
                len(config.distill_teachers), self.device, config.resident_teachers
            )
            for named, decks, kept in zip(
                config.distill_teachers, config.distill_teacher_decks or [], places, strict=True
            ):
                if config.distill_record is not None:
                    network: torch.nn.Module = Unasked()
                    described = {"path": str(Path(named).resolve()), "recorded": True}
                else:
                    network, described = self._frozen(named, kept)
                self.distill_teachers.append(network)
                self.reference_description["teachers"].append({**described, "decks": list(decks)})
        # Where the networks a distillation's decisions are held to play its
        # duels in the student's place (`frozen_play`).
        self.frozen_play: FrozenPlay | RecordedPlay | None = None
        if config.distill_record is not None:
            self.frozen_play = RecordedPlay(DistillRecord(Path(config.distill_record)))
        if config.frozen_play is not None:
            assert self.reference is not None
            self.frozen_play = FrozenPlay.of(
                config.frozen_play,
                self.reference,
                list(config.distill_decks or []),
                second=self.second_reference,
                second_decks=config.distill_second_decks,
                teachers=self.distill_teachers,
                teacher_decks=config.distill_teacher_decks,
            )
        self.optimizer = optimizer_of(self.model, config)
        # Its moments of tables kept to rows written and read whole.
        whole_optimizer(self.optimizer, self.model)
        self.reward_model = OutcomeRewardModel(
            self.config.margin_weight,
            self.config.reserve_weight,
            self.config.reserve_of,
            self.config.reserve_cards,
        )
        self.policy_optimizer = PpoOptimizer(
            self.model,
            self.optimizer,
            config,
            self.reward_model,
            self.device,
        )
        # Policy id -> name of its deck list.
        self.decks = {**pool(self.root), **{name: name for name in listed(self.root)}}
        for name in [*config.learners, *(config.opponent_decks or [])]:
            if name not in self.decks:
                raise ValueError(f"Unknown deck: {name}")
        # The decks the learner meets in rollouts: every other one unless told.
        self.opponents = config.opponent_decks or sorted(
            name for name in pool(self.root) if name != config.learner_deck
        )
        # The champions' recordings a copy plays its games again from, where
        # it does: every deck the learner plays has one.
        self.copy_records: Recordings | None = None
        if config.copy_records:
            self.copy_records = Recordings(Path(config.copy_records))
            self.copy_records.teachers(config.learners)
        # The searched games a branch of an imitation is taught beside its
        # teacher's own, where it names them (`searched_games.py`).
        self.searched: Searched | None = None
        if config.searched_games:
            self.searched = searched(config.searched_games, config.searched_lead)
            if not self.searched.games:
                raise ValueError(f"no searched game in {', '.join(config.searched_games)}")
        # The learner's past selves a share of its duels against itself meets,
        # where the run names its learner's checkpoints (`past_selves.py`).
        # Its updates are counted from version 0 until the run says where it
        # began (`begin_past_selves`).
        self.past_selves: PastSelves | Exploiters | DeckChampions | None = None
        if config.past_selves:
            self.past_selves = PastSelves(
                Path(config.past_selves),
                of=max(1, config.ring_of),
                every=config.past_self_every,
                first=config.past_self_first,
                duels=config.past_self_duels,
                uniform=config.past_self_uniform,
                temperature=config.past_self_temperature,
                device=self.device,
                keep=self.card_rows,
                start=Path(config.usual_start) if config.usual_penalty else None,  # type: ignore[arg-type]
                start_duels=config.usual_duels if config.usual_penalty else 0,
            )
            if config.usual_penalty:
                # The network the run began from sits among them and plays its usual turns:
                # loaded before anything is played, one that cannot stops the run at once.
                begun = self.past_selves.network(START)
                if begun.seat_view != config.seat_view:
                    raise ValueError(
                        f"{config.usual_start} was trained on the view `{begun.seat_view}`, and "
                        f"the learner is shown `{config.seat_view}`"
                    )
        elif config.exploiters:
            # A round of exploiters in their place, all loaded before anything is played: one
            # that cannot sit there stops the run at once.
            self.past_selves = Exploiters(
                read_exploiters(Path(config.exploiters)),
                duels=config.exploiter_duels,
                seat_view=config.seat_view,
                device=self.device,
                keep=self.card_rows,
            )
            for place in range(len(self.past_selves.named)):
                self.past_selves.network(place)
        elif config.deck_champions:
            # The other decks' champions in the held network's place, where the other seat is
            # dealt a deck of theirs: loaded before anything is played, as the exploiters.
            self.past_selves = DeckChampions(
                read_deck_champions(Path(config.deck_champions)),
                decks=set(config.learners),
                seat_view=config.seat_view,
                device=self.device,
                keep=self.card_rows,
                met=config.champions_met,
                of=config.ring_of,
                ring_place=config.ring_replica,
            )
            self.past_selves.load()
        self.coordinator = Coordinator(
            config=config,
            reward_model=self.reward_model,
            opponents=self.opponents,
            pilot_games=self._pilot_games,
            learner_games=self._learner_games,
            teacher_games=self._teacher_games if self.teachers else None,
            searched=self.searched,
            searched_games=None if self.searched is None else self._searched_games,
            learner_stream=self._streamed_games if config.duels_in_flight else None,
            copy_records=self.copy_records,
            recorded_copy_games=None if self.copy_records is None else self._recorded_copy_games,
            past_selves=self.past_selves,
        )
        # The duels kept in flight from one update to the next, once the
        # model plays an update's games.
        self._stream: Stream | None = None
        self._rollout_index = 0
        self._schedule_index = 0
        self._closed = False
        # The library's pool, opened when games first go through it: its
        # calls made one at a time where the next update's games are played
        # beside the pass.
        self._duel_pool: DuelPool | Locked | None = None
        # The duels the engine stopped in a pool closed since they were last
        # asked for (`failed_duels`).
        self._failed_before: list[dict[str, Any]] = []
        # The next update's games, played beside an update's pass where the
        # run says so (`TrainerConfig.overlap`): under way or played; the
        # copy of the model that plays them, with the weights from before
        # the pass, and the model the games being played are answered by;
        # the thread that plays them beside the pass, and on a card the
        # stream its calls go on; and when the last pass began and ended.
        self._ahead: Future[tuple[list[dict], dict[str, float], tuple[float, float]]] | None = None
        self._player: PolicyValueNet | None = None
        self._playing_with: PolicyValueNet | None = None
        self._beside = ThreadPoolExecutor(max_workers=1) if config.overlap == "thread" else None
        self._player_stream: torch.cuda.Stream | None = None
        self._last_pass: tuple[float, float] | None = None
        # How long an update's minibatches took to come from the pool, where
        # its decisions are kept.
        self._kept_seconds = 0.0
        self._kept_lock = threading.Lock()
        # The run's place in a ring of runs that make their passes in turn,
        # one learner among them (`ring.py`); none for a run alone.
        self.ring = (
            Ring(
                Path(config.ring_dir),
                config.ring_replica,
                config.ring_of,
                wait=config.ring_wait,
                ahead=config.ring_ahead,
            )
            if config.ring_of
            else None
        )
        # Told of every minibatch's arrays as the pool gives them, while an
        # update is watched by the profiler (`profiling.Watch`).
        self.batches_seen: Callable[[dict[str, np.ndarray]], None] | None = None
        self.policy_optimizer.kept = self._kept
        self.policy_optimizer.widths = lambda rows: self._pool().widths(rows)
        self.policy_optimizer.teachers = self.teachers
        self.policy_optimizer.reference = self.reference
        self.policy_optimizer.second_reference = self.second_reference
        self.policy_optimizer.distill_teachers = self.distill_teachers
        # The critic that sees the hidden cards, where the run has one: made
        # once the model is as the run begins (`begin_critic`).
        self.critic: SightedCritic | None = None
        self.critic_optimizer: torch.optim.Optimizer | None = None
        self.critic_description: dict[str, Any] | None = None
        if config.critic:
            self.critic_description = {
                "deck": config.critic_deck,
                "positions": config.critic_positions,
                "learning_rate": config.critic_learning_rate,
                "minibatch": config.minibatch,
                "begun_as": "the value head",
            }
        # The head that learns how cards work, where the run has one: made
        # once the model is as the run begins (`begin_card_head`).
        self.card_head: CardHead | None = None
        self.card_head_description: dict[str, Any] | None = None
        if config.card_head:
            self.card_head_description = {
                "weight": config.card_head_weight,
                "learning_rate": CARD_HEAD_LEARNING_RATE,
                "begun": config.card_head_begun,
            }
        # The head that guesses the other player's hidden cards, where the
        # run has one: made once the model is as the run begins
        # (`begin_belief_head`).
        self.belief_head: BeliefHead | None = None
        self.belief_head_optimizer: torch.optim.Optimizer | None = None
        self.belief_head_description: dict[str, Any] | None = None
        if config.belief_head:
            self.belief_head_description = {
                "weight": config.belief_head_weight,
                "learning_rate": BELIEF_HEAD_LEARNING_RATE,
            }
        atexit.register(self.close)

    def _identity_codes(self) -> torch.Tensor | None:
        """The cards the learner has a row each of, where it reads a card's
        identity so (`TrainerConfig.card_rows`): the checkpoint's it goes on
        from, or the databases' it begins with. None for halves."""
        if self.config.card_rows != "cards":
            return None
        if self.config.identity_codes is not None:
            saved = torch.load(self.config.identity_codes, map_location="cpu", weights_only=False)
            codes = saved_identity_codes(saved["model"])
            if codes is None:
                raise ValueError(
                    f"{self.config.identity_codes}: its network reads a card's identity as halves, "
                    "not as a row for each card"
                )
            return codes
        return database_codes(self.root)

    def _shown_alike(self, network: PolicyValueNet, path: Path) -> None:
        """Refuse a network asked at the learner's own decisions, or whose
        decisions the learner learns, that was trained on another view of
        them than the learner is shown: a decision is kept as one seat saw it."""
        if network.seat_view != self.config.seat_view:
            raise ValueError(
                f"{path} was trained on its seat shown {network.seat_view!r}, and the learner is "
                f"shown {self.config.seat_view!r}: one does not learn from the other"
            )

    def _frozen(
        self, named: str, device: str | None = None
    ) -> tuple[PolicyValueNet, dict[str, Any]]:
        """A frozen network the run holds decks to, and what tells it apart, on
        ``device`` (the run's where not given); kept to the rows of its card
        identity that duels read, where the run keeps them (`card_rows`); and
        kept in pinned memory where that is the machine's and the run's is a
        card, to be brought to it in turns (`rotation.kept_off_card`). As
        with a teacher, the generator is left where the learner's left it."""
        drawn = torch.get_rng_state()
        path = Path(named).resolve()
        where = device or self.device
        network, saved = load_inference_model(path, device=where)
        self._shown_alike(network, path)
        torch.set_rng_state(drawn)
        network.requires_grad_(False)
        described = {
            "path": str(path),
            "step": saved.get("step"),
            "fingerprint": value_fingerprint(network.state_dict()),
        }
        if self.card_rows is not None:
            network.card_identity.keep(self.card_rows)
        if torch.device(where).type == "cpu" and copies.on_card(self.device):
            kept_off_card(network)
        return network, described

    def close(self, force: bool = False) -> None:
        """Close the pool; ``force`` is kept for callers that stop on an
        interruption, which ends its duels all the same."""
        if self._closed:
            return
        # The next update's games, where they are under way, end before
        # their pool does.
        if self._ahead is not None:
            # Waited for, not taken: what they leave, games or the error that
            # stopped them, goes with the pool.
            self._ahead.exception()
            self._ahead = None
        if self._beside is not None:
            self._beside.shutdown(wait=True)
        self._closed = True
        if self._duel_pool is not None:
            self._duel_pool.close()
            self._duel_pool = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        _exception: BaseException | None,
        _traceback: object,
    ) -> None:
        self.close(force=exception_type is KeyboardInterrupt)

    def begin_critic(self, beside: Path | None = None) -> None:
        """Make the run's critic, where it has one (`TrainerConfig.critic`):
        begun as the model's value head as the model now is, or, for a run
        that goes on, as it was kept beside the checkpoint ``beside``."""
        if not self.config.critic:
            return
        # As with a teacher: building it draws parameters, and the generator
        # is left where the learner's left it.
        drawn_state = torch.get_rng_state()
        critic = SightedCritic.from_policy(self.model, warm=True).to(self.device)
        torch.set_rng_state(drawn_state)
        optimizer = torch.optim.Adam(critic.parameters(), lr=self.config.critic_learning_rate)
        if beside is not None:
            load_beside(beside, "critic", critic, optimizer, map_location=self.device)
        self.critic, self.critic_optimizer = critic, optimizer

    def begin_card_head(self, beside: Path | None = None) -> None:
        """Make the run's head that learns how cards work, where it has one
        (`TrainerConfig.card_head`): begun anew or as a probe left it
        (`card_head_begun`), or, for a run that goes on, as it was kept
        beside the checkpoint ``beside``.  From here an update's minibatches
        come with their labels."""
        if not self.config.card_head:
            return
        # Building it draws parameters: the generator is left where the
        # learner's left it.
        drawn_state = torch.get_rng_state()
        head = CardHead(self.model).to(self.device)
        torch.set_rng_state(drawn_state)
        optimizer = torch.optim.Adam(head.parameters(), lr=CARD_HEAD_LEARNING_RATE)
        if beside is not None:
            load_beside(beside, "card-head", head, optimizer, map_location=self.device)
        elif self.config.card_head_begun:
            begun = torch.load(
                self.config.card_head_begun, map_location=self.device, weights_only=False
            )
            head.load_state_dict(begun["card-head"])
        self.card_head = head
        self.policy_optimizer.card_head = head
        self.policy_optimizer.card_head_optimizer = optimizer
        self.policy_optimizer.card_head_weight = self.config.card_head_weight
        self.policy_optimizer.kept = self._kept_taught

    def begin_belief_head(self, beside: Path | None = None) -> None:
        """Make the run's head that guesses the other player's hidden cards,
        where it has one (`TrainerConfig.belief_head`): begun anew, among the
        cards of every list the run plays (`belief_cards`), or, for a run that
        goes on, as it was kept beside the checkpoint ``beside``.  From here
        an update's minibatches come with the hidden cards of their
        decisions, and a ring hands the head on with the network."""
        if not self.config.belief_head:
            return
        cards = self.belief_cards()
        # Building it draws parameters: the generator is left where the
        # learner's left it.
        drawn_state = torch.get_rng_state()
        head = BeliefHead(self.model, cards).to(self.device)
        torch.set_rng_state(drawn_state)
        optimizer = torch.optim.Adam(head.parameters(), lr=BELIEF_HEAD_LEARNING_RATE)
        if beside is not None:
            load_beside(beside, "belief-head", head, optimizer, map_location=self.device)
        self.belief_head, self.belief_head_optimizer = head, optimizer
        assert self.belief_head_description is not None
        self.belief_head_description["cards"] = len(cards)
        self.policy_optimizer.belief_head = head
        self.policy_optimizer.belief_head_optimizer = optimizer
        self.policy_optimizer.belief_head_weight = self.config.belief_head_weight
        self.policy_optimizer.kept = self._kept_taught

    def belief_cards(self) -> list[int]:
        """The cards the head that guesses the hidden cards guesses among:
        those of every list the run plays, the learner's and, where some of
        its duels are against them, its opponents', in the order of their
        codes.  Any other is one card to it."""
        config = self.config
        against = config.duels > config.self_play_duels
        names = sorted({*config.learners, *(self.opponents if against else [])})
        with Environment(self.root) as environment:
            return sorted({code for name in names for code in environment.decklist(name)})

    def _beside_ring(self) -> list[tuple[str, torch.nn.Module, torch.optim.Optimizer]]:
        """What a ring hands on beside the network (`ring.Beside`): the
        critic that sees the hidden cards and the head that guesses them,
        where the run has them."""
        beside: list[tuple[str, torch.nn.Module, torch.optim.Optimizer]] = []
        if self.critic is not None and self.critic_optimizer is not None:
            beside.append(("critic", self.critic, self.critic_optimizer))
        if self.belief_head is not None and self.belief_head_optimizer is not None:
            beside.append(("belief-head", self.belief_head, self.belief_head_optimizer))
        return beside

    def _kept_taught(self, rows: list[int]) -> dict[str, torch.Tensor]:
        """Decisions kept in the pool as `_kept` gives them, with what a head
        beside the network is taught: what became of their cards under
        `card_head.PREFIX`, or the other player's cards they do not show under
        `belief_head.PREFIX`.  Never what the network reads."""
        batch = self._kept(rows)
        started = time.perf_counter()
        labels: dict[str, torch.Tensor] = {}
        if self.card_head is not None:
            labels.update(
                {
                    f"{PREFIX}{name}": torch.from_numpy(array)
                    for name, array in self._pool().labels(rows).items()
                }
            )
        if self.belief_head is not None:
            labels.update(
                {
                    f"{BELIEF_PREFIX}{name}": torch.from_numpy(array)
                    for name, array in self._pool().hidden(rows).items()
                }
            )
        self._built(started)
        if self.device != "cpu":
            labels = {name: copies.moved(value, self.device) for name, value in labels.items()}
        return {**batch, **labels}

    def _credit(self, trajectories: list[dict[str, Any]], step: int) -> dict[str, float]:
        """The critic's part of an update: its value at the first decision of
        every transaction the update trains on, told before it is taught
        these games, which the advantages are measured against in the value
        head's place (``critic_value``); then it is taught the results of so
        many of each seat's transactions a duel, drawn for the update, in one
        pass of minibatches (`_teach_critic`)."""
        told, found = self._critic_values(trajectories)
        taught = self._teach_critic(found, step)
        told["critic_seconds"] += taught.pop("seconds")
        return {**told, **taught}

    def _critic_values(
        self, trajectories: list[dict[str, Any]]
    ) -> tuple[dict[str, float], list[Any]]:
        """The critic's value at the first decision of every transaction the
        update trains on (``critic_value``), by the critic as the run holds
        it: in a ring, as this run last handed it on, as its duels were
        played by the network as this run last handed it on.  With what each
        explains of the results, the critic and the value head, before the
        critic is taught them."""
        assert self.critic is not None
        started = time.perf_counter()
        found = transaction_roots(trajectories, self.reward_model)
        self.critic.eval()
        values: list[float] = []
        with torch.no_grad():
            for start in range(0, len(found), CRITIC_CHUNK):
                rows = [int(root.step["row"]) for root in found[start : start + CRITIC_CHUNK]]
                values += self.critic(self._kept(rows), self._kept_whole(rows)).tolist()
        for root, value in zip(found, values, strict=True):
            root.step["critic_value"] = value
        results = [root.result for root in found]
        heads = [float(root.step["value"]) for root in found]
        explained = self.policy_optimizer._explained_variance
        return {
            "critic_transactions": float(len(found)),
            # Of the update's games before the critic is taught them, what
            # each explains of the results: the critic, and the value head
            # at the same decisions.
            "critic_outcome_explained_variance": explained(results, values),
            "critic_head_outcome_explained_variance": explained(results, heads),
            "critic_seconds": time.perf_counter() - started,
        }, found

    def _teach_critic(self, found: list[Any], step: int) -> dict[str, float]:
        """The critic taught the results of so many of each seat's
        transactions a duel among ``found``, drawn for the update ``step``, in
        one pass of minibatches: in a ring, the learner's critic, which the
        pass before this run's handed on, in this run's turn."""
        assert self.critic is not None and self.critic_optimizer is not None
        started = time.perf_counter()
        generator = random.Random(
            (int(self.config.seed) * 1_000_003 + int(step) * 10_007) ^ 0x43524954
        )
        taught = drawn(found, self.config.critic_positions, generator)
        self.critic.train()
        losses: list[torch.Tensor] = []
        for start in range(0, len(taught), self.config.minibatch):
            part = taught[start : start + self.config.minibatch]
            rows = [int(root.step["row"]) for root in part]
            value = self.critic(self._kept(rows), self._kept_whole(rows))
            target = torch.tensor(
                [root.result for root in part], dtype=value.dtype, device=value.device
            )
            loss = torch.nn.functional.mse_loss(value, target)
            self.critic_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.critic_optimizer.step()
            losses.append(loss.detach())
        return {
            "critic_positions": float(len(taught)),
            "critic_loss": float(torch.stack(losses).mean()) if losses else 0.0,
            "seconds": time.perf_counter() - started,
        }

    def _pool(self) -> DuelPool:
        if self._duel_pool is None:
            duels = DuelPool(
                self.root,
                threads=self.config.pool_threads,
                slots=self.config.pool_slots,
                shared=self.config.pool_shared,
                groups=self.calls.groups,
                yields=self.config.pool_yields,
                cores=self.config.pool_cores,
                network_cores=self.config.network_cores,
            )
            self._duel_pool = Locked(duels) if self.config.overlap else duels
        return self._duel_pool  # type: ignore[return-value]

    def failed_duels(self) -> list[dict[str, Any]]:
        """The duels the engine stopped since this was last asked
        (``DuelPool.failed``), in a pool closed since too: none where no duel
        has been played."""
        failed, self._failed_before = self._failed_before, []
        return failed if self._duel_pool is None else failed + self._duel_pool.failed()

    def _close_pool(self) -> None:
        """Close the pool, with the duels in flight in it, keeping what it
        tells of the duels the engine stopped: the next games open another."""
        if self._duel_pool is not None:
            self._failed_before += self._duel_pool.failed()
            self._duel_pool.close()
            self._duel_pool = None

    def _pilot_games(self, games: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """An update's games with the pilot in the learner's seat, their
        decisions kept in the pool until the next update's."""
        duels = self._pool()
        duels.forget()
        return imitation_games(
            duels, learner=self.config.learner_deck, games=games, limit=self.config.limit
        )

    def _teacher_games(
        self, games: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """An update's games with the teachers in the learner's seat, each in
        its deck's, taking their first choices, their decisions kept in the
        pool until the next update's."""
        duels = self._pool()
        duels.forget()
        for graphs in {id(graphs): graphs for graphs in self.teacher_graphs.values()}.values():
            graphs.begin_update()
        played = taught_games(
            duels,
            self.teachers,
            self.device,
            learner=self.config.learner_deck,
            games=games,
            limit=self.config.limit,
            groups_over=self.calls.groups_over,
            grouped=self.config.pool_groups is not None,
            graphs=self.teacher_graphs,
            view=self.config.seat_view,
        )
        failed = [graphs.failed for graphs in self.teacher_graphs.values() if graphs.failed]
        if self.teacher_graphs:
            played[1]["pool_graph_failed"] = float(bool(failed))
            if failed and not self._teacher_graphs_failure_told:
                self._teacher_graphs_failure_told = True
                print(
                    f"A teacher's calls are answered as they are from here: {failed[0]}",
                    file=sys.stderr,
                    flush=True,
                )
        return played

    def _searched_games(
        self, games: list[dict[str, Any]], found: list[SearchedGame]
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """The searched games ``found`` in place of the teacher's ``games``, the last of an
        update's, played after them in the same pool and kept with them: each from its deal by
        the answers the search played, both seats', held to the digest it came to. Every step
        is marked a searched game's (`searched`), whose value is not taught, and at a
        correction it keeps the search's answer (`searched_answer`), a share of its target.
        Only the searched seat is taught: the other seat's play is the teacher's own at its
        first choice, and taught, its answers at positions like those corrected would outvote
        the corrections (experiments/2026-12-19-search-taught-start.md)."""
        duels = self._pool()
        replayed = [
            {
                **game,
                "learner": game_found.learner,
                "opponent": game_found.opponent,
                "learner_player": game_found.learner_player,
                "seed": game_found.seed,
                "other": "self",
            }
            for game, game_found in zip(games, found, strict=True)
        ]
        trajectories, asked = taught_games(
            duels,
            {},
            self.device,
            learner=self.config.learner_deck,
            games=replayed,
            limit=self.config.limit,
            groups_over=self.calls.groups_over,
            grouped=self.config.pool_groups is not None,
            played=[list(game_found.answers) for game_found in found],
            view=self.config.seat_view,
        )
        for game_found, trajectory in zip(found, trajectories, strict=True):
            named = (
                f"the searched game of seed {game_found.seed} ({game_found.learner} against "
                f"{game_found.opponent})"
            )
            if trajectory["digest"] != game_found.digest:
                raise ValueError(
                    f"{named} plays again with digest {trajectory['digest']}, not "
                    f"{game_found.digest}: it was searched with another engine, other scripts, "
                    "cards or pilots, or in seats whose cards are placed otherwise (--seat-view full)"
                )
            steps = trajectory["steps"]
            if [int(step["chosen"]) for step in steps] != list(game_found.answers):
                raise ValueError(f"{named}: its steps are not the answers it was played by")
            for step in steps:
                step["searched"] = True
                if int(step["player"]) != game_found.learner_player:
                    step["teacher"] = False
            for place, answer in game_found.corrections.items():
                if int(steps[place]["player"]) != game_found.learner_player:
                    raise ValueError(
                        f"{named}: its correction at {place} is not its searched seat's"
                    )
                steps[place]["searched_answer"] = int(answer)
            trajectory["searched"] = True
        return trajectories, asked

    def _recorded_copy_games(
        self, games: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """An update's games of a copy played again from the champions'
        recordings (``champion_records``): the answers recorded in the
        teachers' place, each game held to the digest it was recorded with."""
        duels = self._pool()
        duels.forget()
        trajectories, asked = taught_games(
            duels,
            {},
            self.device,
            learner=self.config.learner_deck,
            games=games,
            limit=self.config.limit,
            groups_over=self.calls.groups_over,
            grouped=self.config.pool_groups is not None,
            played=[game["answers"] for game in games],
            view=self.config.seat_view,
        )
        for game, trajectory in zip(games, trajectories, strict=True):
            if trajectory["digest"] != game["digest"]:
                raise ValueError(
                    f"the recorded game of seed {game['seed']} ({game['learner']} against "
                    f"{game['opponent']}) plays again with digest {trajectory['digest']}, not "
                    f"{game['digest']}: it was recorded with another engine, other scripts, "
                    "cards or pilots, or in seats whose cards are placed otherwise (--seat-view full)"
                )
        return trajectories, asked

    def _learner_games(
        self,
        games: list[dict[str, Any]],
        rollout_seed: int,
        labels: bool,
        whole: bool | None = None,
        whole_deck: int = 0,
        follow: bool | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """An update's games with the model in the learner's seat, drawing
        its answers, their decisions kept in the pool until the next update's.
        In the other seat of a game sits who the game says: a pilot, the
        model again, or the checkpoint that is held.  With ``whole`` each of
        the model's decisions is kept with nothing hidden as well
        (``_kept_whole``), for a critic that sees the hidden cards, and the
        next ``whole_deck`` cards of each Deck with it: unless told, as the
        run's critic sees them, where it has one.  With ``follow`` the cards
        of each transaction are followed to its horizon (`DuelPool.labels`):
        unless told, where the run has a head that learns how cards work."""
        if whole is None:
            whole, whole_deck = self.config.critic, self.config.critic_deck
        if follow is None:
            follow = self.config.card_head
        duels = self._pool()
        duels.forget()
        if self.graphs is not None:
            self.graphs.begin_update()
        return self._graphed(
            sampled_games(
                duels,
                self.model,
                self.device,
                learner=self.config.learner_deck,
                games=games,
                limit=self.config.limit,
                rollout_seed=rollout_seed,
                temperature=self.config.rollout_temperature,
                floor=self.config.floor,
                frozen=self.frozen_play,
                labels=labels,
                label_fraction=self.config.teacher_label_fraction,
                held=self.held,
                groups_over=self.calls.groups_over,
                graphs=self.graphs,
                whole=whole,
                whole_deck=whole_deck,
                follow=follow,
                seat=self._learner_seat(),
                past_selves=self.past_selves,
                hidden=self.config.belief_head,
            )
        )

    def _learner_seat(self) -> dict[str, Any]:
        """The learner's seat's settings beyond the network that answers it:
        the chain levers the run turns on, and what the seat is shown of the
        duel, as the network is trained on it."""
        seat = {name: True for name in ("chain_pass", "chain_order") if getattr(self.config, name)}
        return {**seat, **SHOWN[self.config.seat_view]}

    def _streamed_games(
        self, blocks: Any, index: int, labels: bool
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """An update's games with the model in the learner's seat, from duels
        kept in flight from one update to the next (``pool.Stream``): the next
        ``duels`` of them to end."""
        if labels:
            raise ValueError("duels in flight keep no pilot's answer beside the model's")
        if self._stream is None:
            duels = self._pool()
            duels.forget()
            self._stream = Stream(
                duels,
                self.device,
                learner=self.config.learner_deck,
                limit=self.config.limit,
                temperature=self.config.rollout_temperature,
                graphs=self.graphs,
                opponent=self.held,
                floor=self.config.floor,
                frozen=self.frozen_play,
                seat=self._learner_seat(),
                past_selves=self.past_selves,
                branch_share=self.config.branch_share,
                branch_most=self.config.branch_most,
                branch_aimed=(
                    None
                    if self.config.branch_aimed is None
                    else RiskReader(self.config.branch_aimed)
                ),
                branch_kinds=self.config.branch_kinds,
                branch_either=self.config.branch_either,
                tidy_share=self.config.tidy_share,
                tidy_most=self.config.tidy_most,
                tidy_worlds=self.config.tidy_worlds,
                tidy_apart=self.config.tidy_apart,
                tidy_picks=self.config.tidy_picks,
                odd=(
                    None
                    if not self.config.odd_share
                    else Tried(
                        self.config.odd_share,
                        self.config.odd_runs,
                        self.config.odd_temperature,
                        self.config.odd_points,
                        self.config.odd_least,
                    )
                ),
                usual_end=(
                    None
                    if not self.config.usual_penalty
                    else Priced(
                        self.config.usual_share,
                        self.config.usual_penalty,
                        self.config.usual_plays,
                        self.config.usual_every,
                        self.config.usual_floor,
                    )
                ),
                hidden=self.config.belief_head,
                whole=self.config.critic,
                whole_deck=self.config.critic_deck,
            )
        ahead = self.config.duels_in_flight // self.config.duels - 1
        model = self.model if self._playing_with is None else self._playing_with
        return self._graphed(self._stream.play(model, blocks, index, ahead, self.config.duels))

    def _graphed(
        self, played: tuple[list[dict[str, Any]], dict[str, float]]
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """An update's games, with whether the graphs their calls were to be
        answered from failed: told once where it happens, and in every
        update's figures from then on."""
        if self.graphs is not None:
            played[1]["pool_graph_failed"] = float(self.graphs.failed is not None)
            if self.graphs.failed is not None and not self._graphs_failure_told:
                self._graphs_failure_told = True
                print(
                    f"The calls are answered as they are from here: {self.graphs.failed}",
                    file=sys.stderr,
                    flush=True,
                )
        return played

    def _built(self, started: float) -> None:
        """Counts what building a minibatch took, on whichever of the threads that build
        them (`minibatch_builders`)."""
        took = time.perf_counter() - started
        with self._kept_lock:
            self._kept_seconds += took

    def _kept(self, rows: list[int]) -> dict[str, torch.Tensor]:
        """Decisions kept in the pool as the batch the model is given: what
        an update trains on, the cards in it shown with their identities kept
        among those trained on, and with where what it holds lies (`there`)
        unless the learner is to be given every place it is padded with.
        Several threads may ask at once."""
        started = time.perf_counter()
        arrays = self._pool().batch(rows)
        if self.batches_seen is not None:
            with self._kept_lock:
                self.batches_seen(arrays)
        if self._hidden is not None:
            self._shown(arrays)
        found = self.model.places(arrays) if self._gives_places else None
        if found is not None:
            batch: dict[str, torch.Tensor] = there.sent(arrays, found, self.device)
        elif self.device == "cpu":
            batch = {name: torch.from_numpy(array) for name, array in arrays.items()}
        else:
            # In one copy from pinned memory, not waited for (`copies`).
            batch = copies.sent(arrays, self.device)
        self._built(started)
        return batch

    @property
    def _gives_places(self) -> bool:
        """Whether the learner is given what a minibatch holds alone: not
        compiled, which is for one shape after another, nor with a head beside
        it, which reads the cards and the answers in their places."""
        return not (
            self.config.padded_minibatches
            or self.config.compile
            or self.card_head is not None
            or self.belief_head is not None
        )

    def _kept_whole(self, rows: list[int]) -> dict[str, torch.Tensor]:
        """The same decisions with nothing hidden, as `_kept` gives them:
        what a critic that sees the hidden cards reads, never the policy."""
        started = time.perf_counter()
        arrays = self._pool().batch(rows, whole=True)
        if self._hidden is not None:
            self._shown(arrays)
        if self.device == "cpu":
            batch = {name: torch.from_numpy(array) for name, array in arrays.items()}
        else:
            # In one copy from pinned memory, not waited for (`copies`).
            batch = copies.sent(arrays, self.device)
        self._built(started)
        return batch

    def _hide(self, step: int) -> dict[str, float]:
        """Hide the identities of a share of the table's cards for update
        ``step``, drawn from the run's seed and the update, the same cards in
        its games and its training."""
        if self._codes is None:
            return {}
        count = len(self._codes)
        drawn = np.random.default_rng([int(self.config.seed), int(step)]).choice(
            count, size=round(self.model.hide_identities * count), replace=False
        )
        hidden = np.zeros(count, dtype=bool)
        hidden[drawn] = True
        self._hidden = hidden
        self._trained = self.model.card_trained.cpu().numpy().copy()
        self.model.hide(torch.from_numpy(hidden))
        return {"cards_hidden": float(hidden.sum())}

    def _shown(self, arrays: dict[str, np.ndarray]) -> None:
        """Keep the cards of the table these decisions show with their
        identities among those trained on."""
        assert self._codes is not None and self._hidden is not None and self._trained is not None
        named = [arrays[name].ravel() for name in CARD_ARRAYS if name in arrays]
        codes = np.unique(np.concatenate(named))
        place = np.searchsorted(self._codes, codes).clip(max=len(self._codes) - 1)
        place = place[self._codes[place] == codes]
        self._trained[place[~self._hidden[place]]] = True

    @contextmanager
    def _playing(self) -> Iterator[None]:
        """The model as it plays, for games outside an update: hiding the
        identities of the cards it was not trained on, then what it hid."""
        if not self.model.hides_identities:
            yield
            return
        hidden = self.model.card_hidden.clone()
        unknown = self.model.hides_unknown.clone()
        self.model.play()
        try:
            yield
        finally:
            self.model.card_hidden.copy_(hidden)
            self.model.hides_unknown.copy_(unknown)

    def set_rollout_index(self, index: int) -> None:
        self._rollout_index = index
        if hasattr(self, "coordinator"):
            self.coordinator.set_rollout_index(index)

    def set_training_schedule_index(self, index: int) -> None:
        self._schedule_index = index
        if hasattr(self, "coordinator"):
            self.coordinator.set_training_schedule_index(index)

    def collect(self) -> tuple[list[dict], dict[str, float]]:
        if self._closed:
            raise RuntimeError("This trainer has been closed.")
        return self.coordinator.collect()

    def _begin_ahead(self) -> dict[str, float]:
        """The next update's games begun, by a copy of the model with the
        weights from before this update's pass: beside the pass by the
        second thread, or in turn, played at once."""
        started = time.perf_counter()
        if self._player is None:
            self._player = copy.deepcopy(self.model)
            # A copied LSTM's weights are no longer one run of memory, and
            # cuDNN then packs them again at every call; loading weights into
            # them later keeps them apart. Put them back in one.
            for module in self._player.modules():
                if isinstance(module, torch.nn.RNNBase):
                    module.flatten_parameters()
            if self.device == "cuda":
                self._player_stream = torch.cuda.Stream()
        else:
            self._player.load_state_dict(self.model.state_dict())
        if self._player_stream is not None:
            # Its calls wait for the weights it was given.
            self._player_stream.wait_stream(torch.cuda.current_stream())
        self._playing_with = self._player
        copied = time.perf_counter() - started
        if self._beside is None:
            self._ahead = Future()
            self._ahead.set_result(self._played_ahead())
        else:
            self._ahead = self._beside.submit(self._played_ahead)
        return {"overlap_copy_seconds": copied}

    def _played_ahead(self) -> tuple[list[dict], dict[str, float], tuple[float, float]]:
        """The next update's games as `collect` plays them, by the copy of
        the model, its calls on a stream of their own on a card; and when
        they began and ended."""
        begun = time.perf_counter()
        if self._player_stream is None:
            trajectories, metrics = self.collect()
        else:
            with torch.cuda.stream(self._player_stream):
                trajectories, metrics = self.collect()
        pool = self._duel_pool
        metrics["overlap_games_lock_seconds"] = (
            pool.take_waited() if isinstance(pool, Locked) else 0.0
        )
        return trajectories, metrics, (begun, time.perf_counter())

    def evaluate_pool(
        self,
        learner: str,
        opponents: list[str],
        games_per_opponent: int,
        seed: int,
        *,
        pilot: bool = False,
        checkpoint: bool = False,
        learner_list: str | None = None,
    ) -> list[dict]:
        """Games of ``learner`` against each opponent deck's pilot, or with
        ``checkpoint`` against the checkpoint that is held, playing that deck.

        The live model plays the learner's seat by its first choice, or with
        ``pilot`` the pilot of the learner's deck plays it; with
        ``learner_list`` that seat plays the deck list of that file.
        """
        return self.evaluate_games(
            learner,
            self._case_games(learner, opponents, games_per_opponent, seed, checkpoint),
            pilot=pilot,
            learner_list=learner_list,
        )

    def evaluate_together(
        self,
        cases: list[tuple[str, list[str], int, int, bool]],
        *,
        pilot: bool = False,
        learner_list: str | None = None,
    ) -> list[list[dict]]:
        """`evaluate_pool`'s games for each of ``cases`` (its learner, opponents, games an
        opponent, seed and whether the checkpoint held is in the other seat), the games of them
        all under way at once: a case's, in the cases' order, as it gives them alone. Many cases
        of few games, one after another, leave the networks few decisions to answer in a call,
        and each waits for its longest duel."""
        listed: list[dict[str, Any]] = []
        begins = [0]
        for case in cases:
            learner = case[0]
            listed.extend(
                {**game, "learner": learner, "index": begins[-1] + int(game["index"])}
                for game in self._case_games(*case)
            )
            begins.append(len(listed))
        played = self.evaluate_games(cases[0][0], listed, pilot=pilot, learner_list=learner_list)
        return [
            [{**game, "index": int(game["index"]) - begin} for game in played[begin:end]]
            for begin, end in pairwise(begins)
        ]

    def _case_games(
        self,
        learner: str,
        opponents: list[str],
        games_per_opponent: int,
        seed: int,
        checkpoint: bool,
    ) -> list[dict[str, Any]]:
        """The games of `evaluate_pool`, as `evaluate_games` takes them."""
        if self._closed:
            raise RuntimeError("This trainer has been closed.")
        for name in [learner, *opponents]:
            if name not in self.decks:
                raise ValueError(f"Unknown deck: {name}")
        if checkpoint and self.held is None:
            raise ValueError("No checkpoint is held for the other seat: name one.")
        games = evaluation_assignments(
            opponents, games_per_opponent, seed, self.config.learner_seat
        )
        return [{**game, "other": "checkpoint"} for game in games] if checkpoint else games

    def seat_champions(self, file: Path, decks: Collection[str]) -> DeckChampions:
        """The champions ``file`` names seated in a measure's games against the
        checkpoint held, each with its own decks, of the ``decks`` it deals
        there; the checkpoint plays the others."""
        if self.held is None:
            raise ValueError("champions sit in the place of a checkpoint held: name one too")
        champions = DeckChampions(
            read_deck_champions(file),
            decks=decks,
            seat_view=None,
            device=self.device,
            keep=self.card_rows,
        )
        champions.load()
        self.opponent_champions = champions
        return champions

    def evaluate_games(
        self,
        learner: str,
        assignments: list[dict[str, Any]],
        *,
        pilot: bool = False,
        learner_list: str | None = None,
    ) -> list[dict]:
        """The listed games of ``learner``, or of the ``learner`` a game names,
        each with its opponent, seat and seed, by their index.  With
        ``learner_list`` the learner's seat plays the deck list of that
        ``.ydk`` file (``pool.evaluate_games``).
        """
        if self._closed:
            raise RuntimeError("This trainer has been closed.")
        if self._stream is not None:
            raise ValueError(
                "a run's duels in flight hold its pool: it is not evaluated as it goes"
            )
        named = [
            str(item[seat])
            for item in assignments
            for seat in ("learner", "opponent")
            if seat in item
        ]
        for name in [learner, *named]:
            if name not in self.decks:
                raise ValueError(f"Unknown deck: {name}")
        with self._playing():
            try:
                return pooled_games(
                    self._pool(),
                    self.model,
                    self.device,
                    learner=learner,
                    assignments=assignments,
                    limit=self.config.limit,
                    pilot=pilot,
                    held=self.held,
                    held_temperature=self.config.opponent_temperature,
                    temperature=None if pilot else self.config.evaluation_temperature,
                    learner_list=learner_list,
                    chain_pass=self.config.chain_pass,
                    chain_order=self.config.chain_order,
                    count_kept=self.config.count_kept,
                    # By the pool's groups and from graphs where the run names
                    # them, as the teachers' games are; every duel together
                    # and every call as it is otherwise.
                    grouped=self.config.pool_groups is not None,
                    groups_over=self.calls.groups_over,
                    graphs=self.graphs if self.config.inference_graphs else None,
                    held_graphs=self.held_graphs,
                    champions=self.opponent_champions,
                )
            except Exception:
                # Games that fail where they stand leave their duels in
                # flight, waiting for answers, and those go with the pool: the
                # next games, an evaluation suite's next case, open another
                # (the card's memory run out at a call, 2026-11-04).
                self._close_pool()
                raise

    def update(
        self,
        trajectories: list[dict],
        teacher_imitation_weight: float = 0.0,
    ) -> dict[str, float]:
        return self.policy_optimizer.update(trajectories, teacher_imitation_weight)

    def imitation_update(
        self,
        trajectories: list[dict],
    ) -> dict[str, Any]:
        return self.policy_optimizer.imitation_update(trajectories)

    def save_checkpoint(
        self,
        checkpoint: Path,
        step: int,
        metrics: dict[str, Any],
        *,
        finish: bool = True,
    ) -> None:
        """Save the current live model and optimizer with canonical metadata.

        Unfinished, the checkpoint is written and has yet to take its name,
        which ``checkpoints.finish`` gives it.  A run's critic is written
        beside it, and takes its name with it.
        """
        if self.critic is not None and self.critic_optimizer is not None:
            write_beside(checkpoint, "critic", self.critic, self.critic_optimizer, step)
        optimizer = self.policy_optimizer.card_head_optimizer
        if self.card_head is not None and optimizer is not None:
            write_beside(checkpoint, "card-head", self.card_head, optimizer, step)
        if self.belief_head is not None and self.belief_head_optimizer is not None:
            write_beside(
                checkpoint, "belief-head", self.belief_head, self.belief_head_optimizer, step
            )
        (save if finish else write)(
            checkpoint,
            self.model,
            self.optimizer,
            step,
            {
                **metrics,
                "device": self.device,
                "board_representation": self.config.board_representation,
                # The learner's recent results against its past selves, for a
                # run that goes on from here (`begin_past_selves`).
                **(
                    {"past_selves": self.past_selves.state()}
                    if isinstance(self.past_selves, PastSelves)
                    else {}
                ),
            },
        )

    def begin_past_selves(self, origin: int, kept: Path | None) -> None:
        """Where the run's updates are counted from (`PastSelves.origin`), and
        what the checkpoint ``kept`` kept of its past selves, the run's own
        last where it goes on."""
        if not isinstance(self.past_selves, PastSelves):
            return
        self.past_selves.origin = origin
        if kept is not None:
            described = json.loads(Path(f"{kept}.json").read_text())
            self.past_selves.restore(described.get("past_selves"))

    def _let_go(self) -> None:
        """The card's memory the run holds and no longer uses given back, after
        its games and after its pass: several runs share the card (MPS), and a
        run's cache would otherwise keep the most it ever held from the others.
        In managed memory the pool keeps it, and the driver pages what is idle."""
        if self.device == "cuda" and not managed.installed():
            torch.cuda.empty_cache()

    def train_update(
        self,
        checkpoint: Path | None = None,
        step: int = 1,
        *,
        finish: bool = True,
        ahead: bool = False,
    ) -> dict[str, float]:
        """An update: its games, then its pass. With ``ahead``, an update
        follows it, and where the run plays the next update's games beside
        the pass (`TrainerConfig.overlap`) they are begun before it."""
        if self.device == "cuda" and not managed.installed():
            torch.cuda.reset_peak_memory_stats()
        self._kept_seconds = 0.0
        hidden = self._hide(step)
        if self._ahead is not None:
            # Played beside the pass before, with the weights from before it.
            waited = time.perf_counter()
            trajectories, metrics, played = self._ahead.result()
            self._ahead = None
            metrics["overlap_wait_seconds"] = time.perf_counter() - waited
            metrics["overlap_lag"] = 1.0
            if self._last_pass is not None:
                begun, ended = self._last_pass
                metrics["overlap_beside_seconds"] = max(
                    0.0, min(ended, played[1]) - max(begun, played[0])
                )
        else:
            self._playing_with = None
            with record_function(GAMES), span("games", threads=True):
                trajectories, metrics = self.collect()
        self._let_go()
        metrics.update(hidden)
        metrics["recomputed_rollout_estimates"] = float(
            self.policy_optimizer.recompute_rollout_estimates(trajectories)
            if self.config.rollout_estimates == "recomputed"
            else 0
        )
        metrics.update(self.policy_optimizer.teacher_label_metrics(trajectories))
        decision_records = [
            {
                "episode_index": trajectory.get("episode_index"),
                "winner": trajectory.get("winner"),
                "terminal": trajectory.get("terminal"),
                "learner_player": trajectory.get("learner_player"),
                "steps": [
                    {
                        key: step.get(key)
                        for key in ("player", "chosen", "teacher_chosen", "transaction")
                        if key in step
                    }
                    for step in trajectory["steps"]
                ],
            }
            for trajectory in trajectories
        ]
        training_records = [
            {
                "episode_index": trajectory.get("episode_index"),
                "winner": trajectory.get("winner"),
                "terminal": trajectory.get("terminal"),
                "learner_player": trajectory.get("learner_player"),
                "steps": [
                    {
                        key: value
                        for key, value in step.items()
                        # Where a decision's input is held says nothing of it.
                        if key != "row" and key not in DIAGNOSTIC_STEP_KEYS
                    }
                    for step in trajectory["steps"]
                ],
            }
            for trajectory in trajectories
        ]
        metrics["rollout_decision_fingerprint"] = records_fingerprint(decision_records)
        metrics["rollout_training_fingerprint"] = records_fingerprint(training_records)
        has_teacher_steps = any(
            sample.get("teacher") for trajectory in trajectories for sample in trajectory["steps"]
        )
        # In a ring the critic's values are told before the run's turn and it
        # is taught in it, the learner's critic, as the network is.
        critic_found: list[Any] | None = None
        if self.critic is not None and not has_teacher_steps:
            if self.ring is None:
                metrics.update(self._credit(trajectories, step))
            else:
                told, critic_found = self._critic_values(trajectories)
                metrics.update(told)
        if ahead and self.config.overlap:
            metrics.update(self._begin_ahead())
        if self.ring is not None:
            if self.ring.ahead and not has_teacher_steps:
                # What the pass needs that the weights do not change, before the turn.
                prepare_started = time.perf_counter()
                with span("prepare", threads=True):
                    self.policy_optimizer.prepare(trajectories)
                metrics["ring_prepare_seconds"] = time.perf_counter() - prepare_started
            # The pass begins where the learner's last one ended, another run's.
            with span("its turn", threads=True):
                metrics.update(self.ring.before(self.model, self.optimizer, self._beside_ring()))
            if critic_found is not None:
                taught = self._teach_critic(critic_found, step)
                metrics["critic_seconds"] += taught.pop("seconds")
                metrics.update(taught)
        update_started = time.perf_counter()
        self.policy_optimizer.begin_update(step)
        with record_function(PASS), span("pass", threads=True):
            if has_teacher_steps:
                metrics.update(self.imitation_update(trajectories))
            else:
                metrics.update(self.update(trajectories, metrics["teacher_imitation_weight"]))
        if self._trained is not None:
            self.model.trained_on(torch.from_numpy(self._trained))
            metrics["cards_trained"] = float(self._trained.sum())
        if self.ring is not None:
            # Handed on as soon as the pass is made, the cards it was trained on
            # with it: the next run's pass waits for it.
            with span("handing on", threads=True):
                metrics.update(self.ring.after(self.model, self.optimizer, self._beside_ring()))
        metrics["board_representation"] = self.config.board_representation
        if self.config.leave_out:
            metrics["leave_out"] = list(self.config.leave_out)
        metrics["initial_model_fingerprint"] = self.initial_model_fingerprint
        metrics["model_parameter_count"] = float(parameter_count(self.model))
        metrics["board_attention_parameter_count"] = float(
            sum(
                parameter.numel()
                for name, parameter in self.model.named_parameters()
                if name.startswith("board_")
            )
        )
        if managed.installed():
            # PyTorch counts none of it: RMM's count, at most since the run began.
            held = managed.held()
            metrics["managed_memory_bytes"] = held["now"]
            metrics["peak_managed_memory_bytes"] = held["most"]
        else:
            metrics["peak_accelerator_memory_bytes"] = float(
                torch.cuda.max_memory_allocated() if self.device == "cuda" else 0
            )
            # What the card held for the run at most, its cache beside what it used.
            metrics["peak_accelerator_reserved_bytes"] = float(
                torch.cuda.max_memory_reserved() if self.device == "cuda" else 0
            )
        self._let_go()
        self._last_pass = (update_started, time.perf_counter())
        metrics["ppo_update_seconds"] = self._last_pass[1] - update_started
        if self._stream is not None:
            self._stream.trained()
        if isinstance(self._duel_pool, Locked):
            metrics["overlap_pass_lock_seconds"] = self._duel_pool.take_waited()
        # Of the update and of what precedes it: the building of the
        # minibatches where the decisions are kept, on every thread that builds
        # them; and how long the pass waited for them.
        metrics["pool_minibatch_seconds"] = self._kept_seconds
        metrics["pool_minibatch_wait_seconds"] = self.policy_optimizer.waited_for_minibatches
        if checkpoint:
            self.save_checkpoint(checkpoint, step, metrics, finish=finish)
        return metrics

"""Many duels at once: the library's pool, and every game played through it.

The library's pool (``crates/ygo-env``, ``pool.rs``) holds many duels on its
own threads and takes them forward in rounds: every duel that waits is
answered, each runs to its next decision or to its end, and the decisions
come back together as the batch the model reads, built by the library
(``native/ygo-model-input``).

A round is the same whatever the threads' pace: its decisions are in the
order of their duels, and a duel's course depends on its setup and its
answers alone.

Training reads a decision again after its duel.  The decisions of duels
submitted to be kept stay in the library, each under a row, and any of them
come back as a batch (``DuelPool.batch``) until they are forgotten: the
update's minibatches are built there, from decisions Python never held.
What is read of a decision beside the model's input is read from its view,
which a duel submitted to show its decisions hands over with them.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Self

import numpy as np

from . import apart, branches, copies, tidy, usual
from .deck_champions import DeckChampions
from .environment import (
    DuelError,
    Environment,
    _load,
    card_paths,
    deck_folders,
    library_path,
)
from .past_selves import START
from .profiling import span
from .schedules import OTHER_SEATS, duel_sample_seed, keeps_label

# What tells the decisions of a round apart, beside the model's input, and
# what is told of the decisions of observed seats.
META = "meta_"
SAMPLE = "sample_"


def _named(deck: str | None) -> bytes | None:
    """A deck's name as the library reads it, null for none."""
    return None if deck is None else deck.encode()


@dataclass
class Round:
    """What a round leaves."""

    # The waiting decisions as the model's input, in the order of their duels.
    arrays: dict[str, np.ndarray]
    # For each of them: its duel, the answer to imitate among its choices (-1
    # when there is none), the seat, the transaction and the place of the
    # decision among the duel's engine answers.
    duel: np.ndarray
    label: np.ndarray
    player: np.ndarray
    transaction: np.ndarray
    answer: np.ndarray
    # The row each is kept under, -1 where its duel is not kept.
    row: np.ndarray
    # The decisions of observed seats answered in the round, of the duels
    # that are kept, in the order of their duels and of play: under ``row``,
    # ``duel``, ``label``, ``pilot`` (the accompanying pilot's own answer),
    # ``chosen`` (the answer played), ``player``, ``transaction`` and
    # ``answer``, a number for each.
    samples: dict[str, np.ndarray]
    # The views the waiting decisions and the observed ones were packed
    # from, in the same orders, where their duels show them (``show``), and
    # None for the others.
    views: list[dict[str, Any] | None]
    sample_views: list[dict[str, Any] | None]
    # The duels that ended, each with its number and how it ended.
    finished: list[dict[str, Any]]
    # How the turn of a decision saved ended in the plays that are watched
    # (`DuelPool.watch`), as `DuelPool.stands` reads it, by the duel.
    ends: dict[int, bytes]
    # Duels submitted and not yet ended.
    in_flight: int
    # How long the round took: the library's ``threads`` (the engines, the
    # pilots and the packing of each decision), its building of the
    # ``batch``, and the ``copy`` of the arrays to this side.
    seconds: dict[str, float]

    def __len__(self) -> int:
        return len(self.duel)


def _threads() -> set[int]:
    """This process's threads, by the numbers the system knows them by."""
    return {int(name) for name in os.listdir("/proc/self/task")}


def _give_way(others: set[int]) -> None:
    """Has the threads started since OTHERS were counted run only where no thread of the
    usual kind wants the processor (Linux's SCHED_IDLE): the network's calls, its passes
    and the building of their minibatches go before the duels, a machine's other runs'
    among them. Which duels are played, and how, does not change."""
    for thread in _threads() - others:
        os.sched_setscheduler(thread, os.SCHED_IDLE, os.sched_param(0))


def processors(listed: str) -> set[int]:
    """The processors a list as `taskset -c` takes it names: ``8-23`` or ``0,2,8-23``."""
    found: set[int] = set()
    for part in listed.split(","):
        named = re.fullmatch(r"\s*(\d+)(?:-(\d+))?\s*", part)
        if named is None:
            raise ValueError(f"Not a list of processors: {listed!r}")
        first, last = named.groups()
        found.update(range(int(first), int(last or first) + 1))
    return found


@cache
def _allowed() -> frozenset[int]:
    """The processors this process might use before :func:`_keep_apart` first shared them out."""
    return frozenset(os.sched_getaffinity(0))


def _shares(cores: str | None, network: str | None) -> tuple[set[int], set[int]]:
    """The processors of the duels' threads and those of the process's others, by the lists
    CORES and NETWORK: the duels anywhere where CORES is none, the others where the duels are
    not where NETWORK is none."""
    may = _allowed()
    duels = processors(cores) if cores else set(may)
    rest = processors(network) if network else may - duels
    if not rest or not duels | rest <= may:
        raise ValueError(
            "The duels' processors and the network's must be some the run may use, and leave "
            f"the network some: {sorted(duels)} and {sorted(rest)} of {sorted(may)}"
        )
    return duels, set(rest)


def _keep_apart(others: set[int], duels: set[int], rest: set[int]) -> None:
    """Has the threads started since OTHERS were counted run on the processors DUELS alone, and
    the process's other threads, with every thread those start later, on REST: the thread that
    makes the network's calls and passes, and the one its gradients are worked out by, which a
    scheduler leaves on a small core as readily as on a large one. Which duels are played, and
    how, does not change."""
    for thread in _threads():
        try:
            os.sched_setaffinity(thread, rest if thread in others else duels)
        except ProcessLookupError:  # It ended meanwhile.
            continue


class DuelPool:
    """Duels spread over the library's threads and taken forward together."""

    def __init__(
        self,
        root: str | Path = ".",
        *,
        threads: int,
        slots: int,
        shared: bool = False,
        groups: int = 1,
        yields: bool = False,
        cores: str | None = None,
        network_cores: str | None = None,
    ):
        """``shared``: the threads draw their duels from one queue, each
        taking the next as a slot of its own comes free, where a duel is
        otherwise dealt to the thread of its number in advance.

        ``groups``: every thread's duels are shared out evenly among so many
        groups, which :meth:`begin` and :meth:`finish` take forward one at a
        time, so that the engines of one run while the decisions of another
        are answered.  :meth:`step` takes all of them forward together, as
        it does a pool of one group.

        ``yields``: the duels' threads run where no other thread wants the
        processor (:func:`_give_way`).

        ``cores``: the duels' threads run on these processors alone, and the
        rest of the process on the others, or on ``network_cores``; with
        those alone the duels run anywhere (:func:`_keep_apart`)."""
        root = Path(root).resolve()
        self._lib = _load(str(library_path(root)))
        shares = _shares(cores, network_cores) if cores or network_cores else None
        others = _threads() if yields or shares else set()
        self._handle = self._lib.ygo_pool_open(
            *card_paths(root),
            deck_folders(root),
            int(threads),
            int(slots),
            int(shared),
            int(groups),
        )
        if not self._handle:
            raise self._error("cannot open the pool")
        if yields:
            _give_way(others)
        if shares:
            _keep_apart(others, *shares)
        self.capacity = int(threads) * int(slots)
        self.groups = int(groups)
        # What each duel in flight was submitted as, for a report of it if
        # the engine stops it, and the reports not yet taken (`failed`).
        self._about: dict[int, dict[str, Any]] = {}
        self._failed: list[dict[str, Any]] = []
        # The names behind the numbers of a decision, for reports.
        with Environment(root) as environment:
            vocabulary = environment.vocabulary
        self.decision_names = {number: name for name, number in vocabulary["decision"].items()}
        self.choice_names = {number: name for name, number in vocabulary["choice"].items()}

    def _error(self, what: str) -> DuelError:
        message = self._lib.ygo_env_last_error()
        return DuelError(f"{what}: {message.decode() if message else 'unknown error'}")

    def submit(
        self,
        setups: list[dict[str, Any]],
        *,
        keep: bool = False,
        show: bool = False,
        about: list[dict[str, Any]] | None = None,
    ) -> int:
        """Queue duels (see ``Setup`` in ``crates/ygo-env``): the number of the
        first, the others following it.  They start as slots are free.  With
        ``keep`` their decisions stay in the library, for :meth:`batch`; with
        ``show`` each comes in its round with the view it was packed from
        (``Round.views``).  ``about`` says of each duel what the report of
        it says if the engine stops it (:meth:`failed`): the game it is, and
        the seeds that play it again."""
        first = self._lib.ygo_pool_submit(
            self._handle, json.dumps(setups).encode(), int(keep), int(show)
        )
        if first < 0:
            raise self._error("cannot queue the duels")
        for offset, setup in enumerate(setups):
            told = {} if about is None else dict(about[offset])
            # A recorded duel's record is in the report, as played so far.
            told["setup"] = {name: value for name, value in setup.items() if name != "record"}
            self._about[int(first) + offset] = told
        return int(first)

    def failed(self) -> list[dict[str, Any]]:
        """The duels the engine stopped since this was last asked, a card's
        script failing in them or their arena found full, or a selection the
        seat's rules leave no answer: each ended as one
        the limit stops, and is reported with what it was submitted as
        (``about``, ``setup``), its number, what the engine said
        (``failure``), its answers and turns, and its record so far, which
        ``policy-bench replay`` plays again."""
        failed, self._failed = self._failed, []
        return failed

    def _arrays(self, layout: list[dict[str, Any]], read: Any) -> dict[str, np.ndarray]:
        """The arrays of a layout, copied: the library keeps the numbers only
        as long as what ``read`` reads from."""
        arrays: dict[str, np.ndarray] = {}
        for index, entry in enumerate(layout):
            kind = np.dtype(entry["dtype"])
            count = int(np.prod(entry["shape"], dtype=np.int64))
            if count:
                data = read(index)
                if not data:
                    raise self._error(f"cannot read {entry['name']}")
                borrowed = (ctypes.c_char * (count * kind.itemsize)).from_address(data)
                flat = np.frombuffer(borrowed, dtype=kind).copy()
            else:
                flat = np.zeros(0, dtype=kind)
            arrays[entry["name"]] = flat.reshape(entry["shape"])
        return arrays

    def batch(self, rows: Any, *, whole: bool = False) -> dict[str, np.ndarray]:
        """The kept decisions of ``rows`` as the batch the model is given, in
        that order.  With ``whole``, the same decisions with nothing hidden
        but the Decks' order, of duels submitted to keep them (``_setups``):
        what a critic that sees the hidden cards reads in training, never a
        seat that plays."""
        wanted = np.ascontiguousarray(rows, dtype=np.uint64)
        read = self._lib.ygo_pool_batch_whole if whole else self._lib.ygo_pool_batch
        batch = read(
            self._handle, wanted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), len(wanted)
        )
        if not batch:
            raise self._error("cannot build the batch")
        try:
            layout = json.loads(self._lib.ygo_env_batch_layout(batch))
            return self._arrays(layout, lambda index: self._lib.ygo_env_batch_data(batch, index))
        finally:
            self._lib.ygo_env_batch_free(batch)

    def hidden(self, rows: Any) -> dict[str, np.ndarray]:
        """The other player's cards the kept decisions of ``rows`` do not
        show their seat, in that order (``Pool::batch_hidden``): of duels
        submitted to tell them (``_setups``), each card's identity
        (``hidden_code``) and its group (``hidden_group``, 1 the hand, 2
        face-down monsters, 3 face-down Spells and Traps), 0 past a
        decision's cards.  The targets of a head that guesses them, never
        what the network reads."""
        wanted = np.ascontiguousarray(rows, dtype=np.uint64)
        batch = self._lib.ygo_pool_batch_hidden(
            self._handle, wanted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), len(wanted)
        )
        if not batch:
            raise self._error("cannot build the hidden cards")
        try:
            layout = json.loads(self._lib.ygo_env_batch_layout(batch))
            return self._arrays(layout, lambda index: self._lib.ygo_env_batch_data(batch, index))
        finally:
            self._lib.ygo_env_batch_free(batch)

    def labels(self, rows: Any) -> dict[str, np.ndarray]:
        """What became of the cards of the kept decisions of ``rows`` by their
        horizons, in that order (``Pool::batch_labels``): of duels submitted
        to follow them (``_setups``), and of each transaction its last
        decision; ``labelled`` is false for the others.  The targets of a head
        that learns how cards work, never what the network reads."""
        wanted = np.ascontiguousarray(rows, dtype=np.uint64)
        batch = self._lib.ygo_pool_batch_labels(
            self._handle, wanted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), len(wanted)
        )
        if not batch:
            raise self._error("cannot build the labels")
        try:
            layout = json.loads(self._lib.ygo_env_batch_layout(batch))
            return self._arrays(layout, lambda index: self._lib.ygo_env_batch_data(batch, index))
        finally:
            self._lib.ygo_env_batch_free(batch)

    def widths(self, rows: Any) -> np.ndarray:
        """How many answers the kept decision of each of ``rows`` offers, in
        that order: a batch pads every decision to its widest, and a decision
        far wider than the others is batched apart (``apart``)."""
        wanted = np.ascontiguousarray(rows, dtype=np.uint64)
        found = np.zeros(len(wanted), dtype=np.uint32)
        if (
            self._lib.ygo_pool_widths(
                self._handle,
                wanted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                len(wanted),
                found.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
            != 0
        ):
            raise self._error("cannot tell how wide those decisions are")
        return found.astype(np.int64)

    @property
    def kept(self) -> int:
        """How many decisions are kept."""
        return int(self._lib.ygo_pool_kept(self._handle))

    def forget(self) -> None:
        """Let go of the decisions kept.  Their rows are not given again."""
        if self._lib.ygo_pool_forget(self._handle) != 0:
            raise self._error("cannot forget the decisions")

    def forget_rows(self, rows: Any) -> None:
        """Let go of the decisions kept under ``rows``, each kept and named
        once, while duels are in flight or not: all of them, or none."""
        wanted = np.ascontiguousarray(rows, dtype=np.uint64)
        if (
            self._lib.ygo_pool_forget_rows(
                self._handle, wanted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), len(wanted)
            )
            != 0
        ):
            raise self._error("cannot forget those decisions")

    def deal(self, duel: int, seed: int, deck: str | None = None) -> None:
        """Deal a world of the decision ``duel`` waits on, from ``seed``, before the next
        round gives it its answer (``Pool::deal`` in ``crates/ygo-env``): what its seat cannot
        see dealt again, to play on in another world.  With ``deck`` the other player's cards
        are dealt from that deck's list in place of their own (``Episode::deal_from``).  A duel
        the world cannot be dealt for ends there unanswered, as one the engine stops (its
        ``failure`` says why)."""
        seed = int(seed) & 0xFFFF_FFFF_FFFF_FFFF
        if self._lib.ygo_pool_deal(self._handle, int(duel), seed, _named(deck)) != 0:
            raise self._error(f"cannot deal a world for duel {duel}")

    def save(self, duel: int) -> None:
        """Save the decision ``duel`` waits on before the next round gives it its answer
        (``Pool::save`` in ``crates/ygo-env``), to play on from it again with :meth:`resume`:
        a search plays a decision's answers one after another in the one duel, none of them a
        duel played again from its deal. The duel is then kept at its end, its slot its own, and
        comes in its round's ``finished`` as ``parked``; until its save point goes its decisions
        are not shown."""
        if self._lib.ygo_pool_save(self._handle, int(duel)) != 0:
            raise self._error(f"cannot save the decision of duel {duel}")

    def watch(self, duel: int) -> None:
        """Watch how the turn ends in each play from the decision ``duel`` saves in the next
        round, once :meth:`save` was called (``Pool::watch`` in ``crates/ygo-env``): the round it
        ends in tells it (``Round.ends``), once a play."""
        if self._lib.ygo_pool_watch(self._handle, int(duel)) != 0:
            raise self._error(f"cannot watch the plays of duel {duel}")

    def stands(self, one: bytes, other: bytes, player: int) -> int:
        """How the end ``one`` of a turn stands to its end ``other`` for ``player`` (``End::stands``
        in ``crates/ygo-env``): 0 the same, 1 with all the other has and more, 2 with less, 3 each
        with something the other lacks."""
        found = int(self._lib.ygo_turn_stands(one, other, int(player)))
        if found < 0:
            raise self._error("cannot compare the ends of a turn")
        return found

    def resume(
        self,
        duel: int,
        answer: int,
        world: int | None = None,
        release: bool = False,
        deck: str | None = None,
        watched: bool = False,
    ) -> None:
        """Take ``duel``, kept at its end, back to the decision it saved at the next round of
        its group and give it ``answer`` there, in a world dealt from ``world`` where there is
        one (as :meth:`deal`, from ``deck``'s list where one is named); it comes in that round
        as a duel that was answered does. With
        ``release`` its save point goes, and it plays on from there as any other duel; and with
        ``watched`` besides, in its own world, how its turn ends is told once more (:meth:`watch`)."""
        if watched and not release:
            raise ValueError("a duel's own turn is watched once its save point goes")
        dealt = world is not None
        seed = int(world) & 0xFFFF_FFFF_FFFF_FFFF if dealt else 0
        if (
            self._lib.ygo_pool_resume(
                self._handle,
                int(duel),
                int(answer),
                int(dealt),
                seed,
                2 if watched else int(bool(release)),
                _named(deck),
            )
            != 0
        ):
            raise self._error(f"cannot take duel {duel} back to its decision")

    def stop(self, duel: int) -> None:
        """Drop the play of ``duel``, which has a decision saved and waits on another from the
        last round of its group, where it waits (``Pool::stop`` in ``crates/ygo-env``): that
        round's answer to it is not given, and from here it is kept as at its end, to be taken
        back to its decision with :meth:`resume`, at once or later, or let go of with
        :meth:`release`; it comes in no round's ``finished``. A search plays on only as far as
        it reads."""
        if self._lib.ygo_pool_stop(self._handle, int(duel)) != 0:
            raise self._error(f"cannot stop duel {duel} where it waits")

    def release(self, duel: int) -> None:
        """Let go of ``duel``, kept at its end, at the next round of its group: it ends there
        for good."""
        if self._lib.ygo_pool_release(self._handle, int(duel)) != 0:
            raise self._error(f"cannot let go of duel {duel}")

    def step(self, answers: Any = ()) -> Round:
        """Answer the last round's decisions, each with one of its choices and
        in the order of that round, and take every duel to its next decision
        or to its end."""
        given = np.ascontiguousarray(answers, dtype=np.uint32)
        started = time.perf_counter()
        stepped = self._lib.ygo_pool_step(
            self._handle, given.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(given)
        )
        return self._round(stepped, started)

    def begin(self, group: int, answers: Any = ()) -> None:
        """Answer the decisions of the last round of ``group``, in the order
        of that round, and set its duels on their way.  It does not wait for
        them: :meth:`finish` does, and other groups can be begun and finished
        meanwhile."""
        given = np.ascontiguousarray(answers, dtype=np.uint32)
        begun = self._lib.ygo_pool_begin(
            self._handle,
            int(group),
            given.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            len(given),
        )
        if begun != 0:
            raise self._error(f"group {group} could not be begun")

    def finish(self, group: int) -> Round:
        """Wait for the duels of ``group``, which was begun: its round, as
        :meth:`step` gives the round of all the duels.  Its ``threads``
        seconds are those the slowest thread took over it, and ``wait`` those
        this call stood waiting for the threads."""
        started = time.perf_counter()
        return self._round(self._lib.ygo_pool_finish(self._handle, int(group)), started, True)

    def _round(self, stepped: Any, started: float, grouped: bool = False) -> Round:
        """What the library hands over of a round, copied to this side."""
        if not stepped:
            raise self._error("the round failed")
        returned = time.perf_counter()
        try:
            layout = json.loads(self._lib.ygo_pool_round_layout(stepped))
            arrays = self._arrays(
                layout["arrays"], lambda index: self._lib.ygo_pool_round_data(stepped, index)
            )
        finally:
            self._lib.ygo_pool_round_free(stepped)
        for over in layout["finished"]:
            # A duel kept at its end for a decision it saved goes on from there.
            parked = bool(over.get("parked"))
            about = (self._about.get if parked else self._about.pop)(int(over["duel"]), {})
            if over.get("failure") is not None:
                self._failed.append(
                    {
                        **about,
                        "duel": int(over["duel"]),
                        "failure": over["failure"],
                        "decisions": int(over["decisions"]),
                        "turns": int(over["turns"]),
                        "record": over["record"],
                    }
                )
        none = np.zeros(0, dtype=np.int64)
        seconds = {name: float(value) for name, value in layout["seconds"].items()}
        if grouped:
            # The threads ran while something else was done here: what this
            # side stood waiting for them, and its own copy.
            seconds["copy"] = time.perf_counter() - returned
            seconds["wait"] = max(0.0, returned - started - seconds["batch"])
        else:
            seconds["copy"] = time.perf_counter() - started - sum(seconds.values())
        return Round(
            arrays={
                name: array for name, array in arrays.items() if not name.startswith((META, SAMPLE))
            },
            duel=arrays.get(f"{META}duel", none),
            label=arrays.get(f"{META}label", none),
            player=arrays.get(f"{META}player", none),
            transaction=arrays.get(f"{META}transaction", none),
            answer=arrays.get(f"{META}answer", none),
            row=arrays.get(f"{META}row", none),
            samples={
                name.removeprefix(SAMPLE): array
                for name, array in arrays.items()
                if name.startswith(SAMPLE)
            },
            views=layout["views"],
            sample_views=layout["sample_views"],
            finished=layout["finished"],
            ends={int(duel): end.encode() for duel, end in layout.get("ends", ())},
            in_flight=int(layout["in_flight"]),
            seconds=seconds,
        )

    def close(self) -> None:
        if self._handle is not None:
            self._lib.ygo_pool_close(self._handle)
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self.close()


def _other_seat(game: dict[str, Any]) -> dict[str, Any]:
    """The seat the learner does not take in ``game``: the pilot of the deck
    there, or one that is asked, where a network sits in it
    (``schedules.OTHER_SEATS``)."""
    other = str(game.get("other", "pilot"))
    if other not in OTHER_SEATS:
        raise ValueError(f"Unknown other seat: {other}")
    return {"control": "pilot" if other == "pilot" else "caller"}


def _levers(seat: dict[str, Any]) -> dict[str, Any]:
    """The chain levers a seat's settings turn on (`chain_pass`, `chain_order`)."""
    return {name: True for name in ("chain_pass", "chain_order") if seat.get(name)}


# How a caller's seat is set up to be shown each view a network is trained on
# (`TrainerConfig.seat_view`, `SeatSetup` in crates/ygo-env): what a pilot is
# shown; what the seat keeps of the other player's cards; or all a player can
# tell, with no pilot beside the seat, which then draws the zones of its cards;
# or, for a network that cheats in training and its measures alone, the duel with
# nothing hidden but the Decks' order.
SHOWN: dict[str, dict[str, Any]] = {
    "shown": {},
    "kept": {"kept": True},
    "full": {"full": True},
    "sighted": {"sighted": True},
}


def view_of(network: Any) -> str:
    """The view a network was trained on, and plays with
    (`PolicyValueNet.seat_view`): what a pilot is shown, by default."""
    return str(getattr(network, "seat_view", "shown"))


def views_of(*networks: Any) -> tuple[str, ...]:
    """The view each network plays with (`view_of`): those of a duel's seats,
    for what sets it up without the networks at hand."""
    return tuple(view_of(network) for network in networks)


def one_view(*networks: Any) -> str:
    """The view of networks that are asked at the same decisions, which has to
    be one: a decision is shown as one seat is shown it."""
    views = sorted(set(views_of(*networks)))
    if len(views) != 1:
        raise ValueError(
            f"networks trained on different views ({', '.join(views)}) are asked at one decision"
        )
    return views[0]


def seat_of(network: Any) -> dict[str, Any]:
    """The seat of a duel that ``network`` answers, shown what it was trained
    on."""
    return {"control": "caller", **SHOWN[view_of(network)]}


def _held_rows(games: list[dict[str, Any]], places: list[int], players: list[int]) -> np.ndarray:
    """Which decisions of a round are a held checkpoint's to answer: those of
    the seat that is not the learner's, in the duels it sits in."""
    return np.fromiter(
        (
            games[place].get("other") == "checkpoint"
            and player != int(games[place]["learner_player"])
            for place, player in zip(places, players, strict=True)
        ),
        dtype=bool,
        count=len(places),
    )


def _seat_decks(
    games: list[dict[str, Any]], places: list[int], players: list[int], learner: str
) -> list[str]:
    """The deck of the seat that asks each decision of a round: the
    learner's, or the other seat's where a network sits in both."""
    return [
        str(games[place].get("learner", learner))
        if player == int(games[place]["learner_player"])
        else str(games[place]["opponent"])
        for place, player in zip(places, players, strict=True)
    ]


def _first_choices(
    network: Any,
    arrays: dict[str, np.ndarray],
    rows: np.ndarray,
    device: str,
    graphs: Any = None,
) -> Any:
    """The first choice of ``network`` at the decisions of ``rows`` of a
    round's arrays, on the network's device and not waited for: read with the
    round's other answers, in one wait (`copies.fetched`).  With ``graphs``
    (``graphs.Graphs`` of the network) a call they fit is answered from them."""
    import torch

    if network is None:
        raise DuelError("a duel has a checkpoint in the other seat, and none is held")
    with torch.no_grad():
        logits, _ = _called(
            network, {name: array[rows] for name, array in arrays.items()}, device, graphs
        )
    return logits.argmax(-1)


def _called(network: Any, given: dict[str, np.ndarray], device: str, graphs: Any) -> Any:
    """The logits and the values of ``network`` at the decisions ``given``:
    from ``graphs`` where they answer the call, the network's own otherwise.
    What a graph answers is read before its next call, which is written over
    it."""
    made = None if graphs is None else graphs.answer(given)
    return apart.answered(network, given, device) if made is None else made


def _frozen_found(
    frozen: Any,
    games: list[dict[str, Any]],
    players: list[int],
    learner: str,
    given: dict[str, np.ndarray],
    seeds: list[int],
    temperature: float,
    device: str,
) -> tuple[tuple[np.ndarray, Any] | None, dict[int, Any] | None]:
    """What `_frozen_answers` gives, and where the play is a record's
    (`distill_records.RecordedPlay`) the scores recorded beside each answer, by
    its place among ``given``'s decisions: every one of them is recorded."""
    if frozen.how == "recorded":
        places, played, scores = frozen.answered(games, players, learner)
        return (places, played), dict(zip(places.tolist(), scores, strict=True))
    found = _frozen_answers(frozen, games, players, learner, given, seeds, temperature, device)
    return found, None


def _frozen_answers(
    frozen: Any,
    games: list[dict[str, Any]],
    players: list[int],
    learner: str,
    given: dict[str, np.ndarray],
    seeds: list[int],
    temperature: float,
    device: str,
) -> tuple[np.ndarray, Any] | None:
    """The answers played by the networks a round's decisions are held to
    (`frozen_play`), each decision of ``given`` a game of ``games`` asked by
    the seat of ``players``: their places among ``given``'s decisions and the
    answers there, in that order, on the processor; none where no decision is
    held to one. A network answers at its first choice, or draws by the
    decision's own seed (``seeds``) at ``temperature``, as its play says."""
    import torch

    from . import copies
    from .rotation import in_turns

    groups = frozen.groups(games, players, learner)
    if not groups:
        return None
    listed = list(groups.items())
    places, answers = [], []
    # A network kept off the card is brought to it in its turn, the next one's
    # copy made while this one answers, and given back once its answers are
    # read (`rotation.in_turns`).
    turns = in_turns([frozen.network(index) for index, _ in listed], device)
    for network, (_, rows) in zip(turns, listed, strict=True):
        if frozen.how == "first":
            made = _first_choices(network, given, rows, device)
        else:
            made = _drawn_choices(
                network, given, rows, device, [seeds[row] for row in rows.tolist()], temperature
            )
        (made,) = copies.fetched(made)
        places.append(rows)
        answers.append(made)
    return np.concatenate(places), torch.cat(answers)


# What sets a held seat's draws apart from every other draw of its game.
HELD_DRAWS = 0x48454C44


def held_draw_seed(seed: int, decision: int) -> int:
    """The seed of the answer a held seat draws at its ``decision``-th decision
    of the game dealt by ``seed``: of the game alone, whatever is played
    beside it and however its calls are batched."""
    return ((int(seed) << 24) ^ (int(decision) << 4) ^ HELD_DRAWS) & 0xFFFF_FFFF_FFFF_FFFF


# What sets the measured seat's draws apart from the held seat's in its game.
MEASURED_DRAWS = 0x4D454153


def measured_draw_seed(seed: int, decision: int) -> int:
    """The seed of the answer the measured network draws at its
    ``decision``-th decision of the game dealt by ``seed``, as
    `held_draw_seed` seeds the held seat's."""
    return ((int(seed) << 24) ^ (int(decision) << 4) ^ MEASURED_DRAWS) & 0xFFFF_FFFF_FFFF_FFFF


def _drawn_choices(
    network: Any,
    arrays: dict[str, np.ndarray],
    rows: np.ndarray,
    device: str,
    seeds: list[int],
    temperature: float,
    graphs: Any = None,
    firsts: np.ndarray | None = None,
) -> Any:
    """The answers ``network`` draws at ``temperature`` at the decisions of
    ``rows`` of a round's arrays, each by its seed, not waited for, as
    `_first_choices` gives them, from ``graphs`` too; its first choice at those
    of ``firsts``, a mask over them."""
    import torch

    from .inference import _sample_with_seeds

    if network is None:
        raise DuelError("a duel has a checkpoint in the other seat, and none is held")
    with torch.no_grad():
        logits, _ = _called(
            network, {name: array[rows] for name, array in arrays.items()}, device, graphs
        )
        return _at_first(_sample_with_seeds(logits, seeds, temperature), logits, firsts)


def _at_first(drawn: Any, logits: Any, firsts: np.ndarray | None) -> Any:
    """Answers DRAWN, those of the rows of the mask ``firsts`` the first choices instead."""
    import torch

    if firsts is None or not firsts.any():
        return drawn
    return torch.where(
        copies.moved(torch.from_numpy(firsts), logits.device), logits.argmax(-1), drawn
    )


def _held_answers(
    held: Any,
    past_selves: Any,
    arrays: dict[str, np.ndarray],
    rows: np.ndarray,
    games: list[dict[str, Any]],
    keys: list[int],
    counts: dict[int, int],
    device: str,
    fixed: dict[int, int] | None = None,
    fixed_first: bool = False,
) -> Any:
    """The answers of the held seats at the decisions of ``rows`` of a round,
    in their order, not waited for: ``held``'s first choices, and where a
    duel's game names a past self (``past_self``, `past_selves.PastSelves`)
    the answers that past self draws, or at a temperature of 0 its first
    choices. ``games`` and ``keys`` are each decision's game and its duel;
    ``counts`` keeps each duel's count of a past self's decisions, by which its
    draw there is seeded (`held_draw_seed`), as a measure's held seat draws;
    a decision of ``fixed``, by its place in the round, is drawn by the seed
    given there instead, or with ``fixed_first`` is its first choice, and not
    counted (`branches`)."""
    import torch

    places = np.flatnonzero(rows)
    selves = [games[place].get("past_self") for place in places.tolist()]
    if all(self_ is None for self_ in selves):
        return _first_choices(held, arrays, rows, device)
    if isinstance(past_selves, DeckChampions):
        return _champions_choices(held, past_selves, arrays, places, selves, device)
    answers = None
    for self_ in sorted(set(selves), key=lambda kept: -1 if kept is None else int(kept)):
        at = np.array([index for index, kept in enumerate(selves) if kept == self_], dtype=np.int64)
        asked = np.zeros(len(rows), dtype=bool)
        asked[places[at]] = True
        if self_ is None:
            made = _first_choices(held, arrays, asked, device)
        elif past_selves.temperature == 0.0:
            made = _first_choices(past_selves.network(int(self_)), arrays, asked, device)
        else:
            seeds = []
            for place in places[at].tolist():
                if fixed and place in fixed:
                    seeds.append(fixed[place])
                    continue
                drawn = counts.get(keys[place], 0)
                seeds.append(held_draw_seed(int(games[place]["seed"]), drawn))
                counts[keys[place]] = drawn + 1
            made = _drawn_choices(
                past_selves.network(int(self_)),
                arrays,
                asked,
                device,
                seeds,
                past_selves.temperature,
                firsts=(
                    np.array([place in fixed for place in places[at].tolist()], dtype=bool)
                    if fixed and fixed_first
                    else None
                ),
            )
        if answers is None:
            answers = torch.zeros(len(places), dtype=made.dtype, device=made.device)
        answers[torch.from_numpy(at).to(answers.device)] = made.to(answers.device)
    return answers


def _champions_choices(
    held: Any,
    champions: DeckChampions,
    arrays: dict[str, np.ndarray],
    places: np.ndarray,
    selves: list[Any],
    device: str,
    held_graphs: Any = None,
) -> Any:
    """The first choices at the decisions of ``places`` of a round, in their
    order, not waited for: those of a deck with a champion by it (``selves``,
    its place among ``champions``), all of them in one call, and the others by
    ``held``, from ``held_graphs`` where they fit."""
    import torch

    named = np.array([-1 if self_ is None else int(self_) for self_ in selves], dtype=np.int64)
    answers = torch.zeros(len(places), dtype=torch.int64, device=device)
    theirs = named >= 0
    for some in (theirs, ~theirs):
        if not some.any():
            continue
        rows = places[some]
        if some is theirs:
            made = champions.first_choices(
                {name: array[rows] for name, array in arrays.items()}, named[some]
            )
        else:
            made = _first_choices(held, arrays, rows, device, held_graphs)
        answers[copies.moved(torch.from_numpy(np.flatnonzero(some)), answers.device)] = made
    return answers


def _turn_of(round_: Round, row: int) -> int:
    """The turn of the decision at ``row`` of a round, as its input gives it."""
    from .schema import SCALARS

    return int(np.rint(float(round_.arrays["scalars"][row, SCALARS.index("turn")]) * 100))


def _drawn_from_finite(log_probs: Any) -> None:
    """A run stops where a score the network draws from is not finite: the draw
    (`inference._sample_with_seeds`) would take the first answer of such a decision and go
    on (experiments/2026-12-03-floor-by-chance.md). The chance kept with a drawn answer is
    that of a distribution which checks its scores and stops the run first, wherever PyTorch
    checks a distribution's arguments, as it does unless Python is told to optimize; this
    stops it where PyTorch does not. ``log_probs`` are on the processor, read with the
    answers."""
    import torch

    if not bool(torch.isfinite(log_probs).all()):
        raise FloatingPointError(
            "A score the network draws from is not finite: the run stops rather than draw from it"
        )


def _setups(
    learner: str,
    games: list[dict[str, Any]],
    seat: dict[str, Any],
    limit: int,
    *,
    whole: bool = False,
    whole_deck: int = 0,
    follow: bool = False,
    held: Any = None,
    hidden: bool = False,
) -> list[dict[str, Any]]:
    """The duels of ``games``: ``seat`` for the learner and, for the other,
    a pilot, or a seat that is asked where the game has a network there: a
    past self's seat shown what the learner's is, a held network's
    (``held``) what it was trained on.  The
    learner plays ``learner`` in a game that names no deck for it.  With
    ``whole`` the pool keeps beside each of the network's decisions the same
    decision with nothing hidden (``DuelPool.batch(whole=True)``), and the
    next ``whole_deck`` cards of each Deck as well.  With ``follow`` it keeps
    beside each transaction's last decision what became of its cards by its
    horizon (``DuelPool.labels``).  With ``hidden`` it keeps beside each of
    them the other player's cards it does not show (``DuelPool.hidden``)."""
    setups = []
    for game in games:
        # The deck the learner plays in this game, where it plays several.
        own = str(game.get("learner", learner))
        opponent = str(game["opponent"])
        player = int(game["learner_player"])
        seats: list[dict[str, Any]] = [_other_seat(game), _other_seat(game)]
        if str(game.get("other", "pilot")) == "self" and seat.get("control") == "caller":
            # Against itself the learner sits in both seats, each set as its own.
            seats[1 - player] = dict(seat)
        elif game.get("past_self") is not None:
            # A past self is the learner's network as it was, made with the
            # learner's chain levers: the windows they answer were never its
            # to answer, and are not in its seat either. It is shown what
            # the learner's seat is.
            shown = {name: True for name in ("kept", "full") if seat.get(name)}
            seats[1 - player] = {**seats[1 - player], **_levers(seat), **shown}
        elif str(game.get("other", "pilot")) == "checkpoint":
            seats[1 - player] = seat_of(held)
        seats[player] = seat
        setups.append(
            {
                "seed": int(game["seed"]),
                "decks": [own, opponent] if player == 0 else [opponent, own],
                "seats": seats,
                "limit": limit,
                **({"whole": True, "whole_deck": int(whole_deck)} if whole else {}),
                **({"follow": True} if follow else {}),
                **({"hidden": True} if hidden else {}),
            }
        )
    return setups


def _trajectories(
    learner: str,
    games: list[dict[str, Any]],
    steps: list[list[dict[str, Any]]],
    ended: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """What ``workers.collect_worker`` sends of each game, in the order given."""
    trajectories = []
    for place, game in enumerate(games):
        over = ended[place]
        trajectory = {
            "kind": "trajectory",
            "worker": int(game["worker"]),
            "winner": over["winner"],
            "steps": steps[place],
            "terminal": not over["limit"],
            "learner_player": int(game["learner_player"]),
            "win_reason": over["reason"],
            "turns": over["turns"],
            # The cards each player had left, what a margin is of (`rewards.OutcomeRewardModel`).
            "left": over["left"],
            # And as each turn left them, what a reserve is of.
            "ends": over.get("ends"),
            "learner_deck": str(game.get("learner", learner)),
            "opponent_deck": str(game["opponent"]),
            "episode_index": int(game["episode_index"]),
        }
        # Who sat in the other seat, where it is not the pilot in every game.
        if "other" in game:
            trajectory["other"] = str(game["other"])
        if game.get("past_self") is not None:
            trajectory["past_self"] = int(game["past_self"])
        # The learner's chain windows its levers answered, in each of its seats.
        player = int(game["learner_player"])
        seats = (0, 1) if str(game.get("other", "pilot")) == "self" else (player,)
        levers = over.get("levers")
        if levers is not None:
            trajectory["chain_passed"] = sum(int(levers[seat]["passed"]) for seat in seats)
            trajectory["chain_ordered"] = sum(int(levers[seat]["ordered"]) for seat in seats)
        trajectories.append(trajectory)
    return trajectories


def sampled_games(
    pool: DuelPool,
    model: Any,
    device: str,
    *,
    learner: str,
    games: list[dict[str, Any]],
    limit: int,
    rollout_seed: int,
    temperature: float,
    labels: bool = False,
    label_fraction: float = 1.0,
    held: Any = None,
    groups_over: int = 0,
    graphs: Any = None,
    whole: bool = False,
    whole_deck: int = 0,
    follow: bool = False,
    floor: float = 0.0,
    frozen: Any = None,
    seat: dict[str, Any] | None = None,
    past_selves: Any = None,
    hidden: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """The listed games (``schedules.rollout_games``) with the model in the
    learner's seat, an answer drawn at each of its decisions: the
    trajectories ``workers.collect_worker`` sends for them, in the order
    given, and how the model was asked (``prompts``, ``batches``,
    ``max_batch``, ``inference_seconds``) with where the pool's own time
    went (``pool_threads_seconds``, ``pool_batch_seconds``,
    ``pool_copy_seconds``: see ``Round.seconds``).

    A pool of several groups (``DuelPool(groups=...)``) is taken forward a
    group at a time: the engines of one group run while the model answers
    the decisions of another.  The duels and their draws are the same, and
    the batches the model answers in are other batches; what the threads
    took is then their own time over a group's round, and
    ``pool_wait_seconds`` what this side stood waiting for them.  A call of
    the model costs much the same whatever it holds, so that a round split
    in two pays only while it is large: once the groups' last rounds hold
    ``groups_over`` decisions or fewer between them, every duel is taken
    forward together for the rest of the games.  0: by groups to the last
    duel.  ``pool_grouped_batches`` says how many of the calls answered a
    group.

    With ``graphs`` (``graphs.Graphs``) the calls it takes are answered at
    sizes fixed in advance, from CUDA graphs on a card, and the others as
    they are; ``pool_graph_batches`` says how many it took.  A decision's
    scores then differ in their last digits from those of its own batch.

    A game says who sits in the other seat (``other``) where that is not the
    pilot of the deck there.  Against ``self`` the model answers both seats,
    drawing at each, and the steps of the game are those of both.  Against
    ``checkpoint`` the network ``held`` answers the other seat by its first
    choice: those decisions are no steps, and are counted
    (``held_decisions``).  Where the game names a past self (``past_self``,
    `past_selves.PastSelves`), that past self answers there instead, drawing
    as a measure's held seat draws (`_held_answers`).

    A step holds the row its decision is kept under in ``pool`` where a
    worker's holds the decision's arrays.  The draw at a decision is seeded
    by its duel and its place in it (``schedules.duel_sample_seed``), not by
    a worker's count of requests: the same deals as the workers play, and
    other draws.  With ``labels`` the pilot's answer is kept beside the
    model's, at the fraction of the decisions ``label_fraction`` says.  With
    ``whole``, ``follow`` and ``hidden`` the pool keeps what ``_setups`` says
    beside the model's decisions; none of them changes the games.  A ``floor`` over 0 forces
    another answer at that share of the model's decisions of the kinds the
    network search searches (`floor`), told as ``floor_covered`` and
    ``floor_forced``.  With ``frozen`` (`frozen_play.FrozenPlay`) each of the
    model's decisions in a duel the run distils is answered by the network it
    is held to, the model's chance of that answer and its value kept beside,
    told as ``frozen_played``.
    """
    import torch

    from . import copies
    from .inference import _sample_with_seeds

    first = pool.submit(
        _setups(
            learner,
            games,
            # The learner's seat, with the settings a run gives it (`seat`).
            {"control": "caller", **(seat or {})},
            limit,
            whole=whole,
            whole_deck=whole_deck,
            follow=follow,
            held=held,
            hidden=hidden,
        ),
        keep=True,
        about=[{**game, "rollout_seed": rollout_seed} for game in games],
    )
    steps: list[list[dict[str, Any]]] = [[] for _ in games]
    ended: dict[int, dict[str, Any]] = {}
    asked = {"prompts": 0.0, "batches": 0.0, "max_batch": 0.0, "inference_seconds": 0.0}
    asked.update({f"pool_{part}_seconds": 0.0 for part in ("threads", "batch", "copy")})
    if graphs is not None:
        asked["pool_graph_batches"] = 0.0
    # Each duel's count of a past self's decisions (`_held_answers`).
    drawn_by: dict[int, int] = {}

    def noted(round_: Round) -> Round:
        """What a round took and which duels ended in it: a recorded duel ends as
        it was recorded."""
        for part, seconds in round_.seconds.items():
            asked[f"pool_{part}_seconds"] = asked.get(f"pool_{part}_seconds", 0.0) + seconds
        for over in round_.finished:
            place = int(over["duel"]) - first
            ended[place] = over
            if frozen is not None and frozen.how == "recorded":
                frozen.ended(games[place], over["digest"], len(steps[place]))
        return round_

    def answered(round_: Round) -> Any:
        """The answers to a round's decisions, and their steps kept."""
        count = len(round_)
        started = time.perf_counter()
        places = (round_.duel - first).tolist()
        # The decisions a held checkpoint answers, and the model's own.
        theirs = _held_rows(games, places, round_.player.tolist())
        mine = np.flatnonzero(~theirs)
        chosen = np.zeros(count, dtype=np.int64)
        # The checkpoint's answers, read with the model's in one wait.
        held_chosen = None
        if len(mine) < count:
            held_chosen = _held_answers(
                held,
                past_selves,
                round_.arrays,
                theirs,
                [games[place] for place in places],
                places,
                drawn_by,
                device,
            )
            asked["held_decisions"] = asked.get("held_decisions", 0.0) + float(count - len(mine))
        if not len(mine):
            (held_chosen,) = copies.fetched(held_chosen)
            chosen[theirs] = held_chosen.numpy()
            asked["inference_seconds"] += time.perf_counter() - started
            return chosen
        seeds = [
            duel_sample_seed(
                rollout_seed, int(games[places[row]]["episode_index"]), len(steps[places[row]])
            )
            for row in mine.tolist()
        ]
        # A round with none of a checkpoint's decisions is given whole.
        given = (
            round_.arrays
            if len(mine) == count
            else {name: array[mine] for name, array in round_.arrays.items()}
        )
        # The decisions a floor on the network's confidence may force (`floor`).
        floored = None
        if floor > 0.0:
            from . import floor as floors

            floored, covered = floors.coins(given, seeds, floor)
            asked["floor_covered"] = asked.get("floor_covered", 0.0) + covered
        # The answers the networks the decisions are held to play (`frozen_play`),
        # or their record's, with the scores recorded beside them.
        frozen_found = recorded = None
        if frozen is not None:
            frozen_found, recorded = _frozen_found(
                frozen,
                [games[place] for place in np.asarray(places)[mine].tolist()],
                round_.player[mine].tolist(),
                learner,
                given,
                seeds,
                temperature,
                device,
            )
        # From a graph of fixed sizes where the call is one of those: the
        # answer is read before the next call, which is written over it.
        made = None if graphs is None else graphs.answer(given)
        with torch.no_grad():
            if made is None:
                with span("a call of the games"):
                    logits, values = apart.answered(model, given, device)
            else:
                logits, values = made
            drawn = _sample_with_seeds(logits, seeds, temperature)
            log_probs = torch.distributions.Categorical(logits=logits / temperature).log_prob(drawn)
            beside = []
            if floored is not None and len(floored):
                beside.append(logits[copies.moved(torch.from_numpy(floored), logits.device)])
            if frozen_found is not None:
                beside.append(
                    logits[copies.moved(torch.from_numpy(frozen_found[0]), logits.device)]
                )
        # The answers, their chances and the values, read in one wait, the
        # checkpoint's with them, and the scores of the decisions a floor may
        # force or the frozen networks play.
        if held_chosen is None:
            drawn, log_probs, values, *beside = copies.fetched(drawn, log_probs, values, *beside)
        else:
            held_chosen, drawn, log_probs, values, *beside = copies.fetched(
                held_chosen, drawn, log_probs, values, *beside
            )
            chosen[theirs] = held_chosen.numpy()
        _drawn_from_finite(log_probs)
        scores = iter(beside)
        # The answers the floor forced, by their place among the model's decisions: the
        # network's chance of each and its weight (`floor.applied`).
        floored_kept: dict[int, tuple[float, float]] = {}
        if floored is not None and len(floored):
            floored_kept = floors.applied(
                drawn, log_probs, next(scores), floored, given, seeds, temperature, floor
            )
            asked["floor_forced"] = asked.get("floor_forced", 0.0) + len(floored_kept)
        if frozen_found is not None:
            from .frozen_play import kept_chances

            kept_chances(drawn, log_probs, next(scores), *frozen_found, temperature)
            asked["frozen_played"] = asked.get("frozen_played", 0.0) + float(len(frozen_found[0]))
        chosen[mine] = drawn.numpy()
        asked["inference_seconds"] += time.perf_counter() - started
        asked["prompts"] += len(mine)
        asked["batches"] += 1
        asked["max_batch"] = max(asked["max_batch"], float(len(mine)))
        if graphs is not None:
            asked["pool_graph_batches"] += float(made is not None)
        kinds = round_.arrays["action_kind"][mine, chosen[mine]]
        for at, (
            place,
            row,
            answer,
            log_prob,
            value,
            player,
            transaction,
            label,
            question,
            kind,
        ) in enumerate(
            zip(
                np.asarray(places)[mine].tolist(),
                round_.row[mine].tolist(),
                chosen[mine].tolist(),
                log_probs.tolist(),
                values.tolist(),
                round_.player[mine].tolist(),
                round_.transaction[mine].tolist(),
                round_.label[mine].tolist(),
                round_.arrays["decision_kind"][mine].tolist(),
                kinds.tolist(),
                strict=True,
            )
        ):
            taken = steps[place]
            step = {
                "row": row,
                "chosen": answer,
                "log_prob": log_prob,
                "value": value,
                "player": player,
                "transaction": transaction,
                # DIAGNOSTIC_STEP_KEYS: never tensorized, trained on or
                # fingerprinted.
                "prompt_type": pool.decision_names[question],
                "action_kind": pool.choice_names[kind],
            }
            if (
                labels
                and label >= 0
                and keeps_label(int(games[place]["seed"]), len(taken), label_fraction)
            ):
                step["teacher_chosen"] = label
            if recorded is not None:
                # What the update holds the decision to (`distill_records`).
                step["frozen_scores"] = recorded[at]
            if at in floored_kept:
                # An answer the floor forced: the network's chance of it, and what its
                # transaction is learned from where its advantage is under zero (`floor`).
                step["floor_chance"], step["floor_weight"] = floored_kept[at]
            taken.append(step)
        return chosen

    left = _played(pool, answered, noted, asked, groups_over)
    if left:
        raise DuelError(f"{left} duels neither ended nor asked")
    return _trajectories(learner, games, steps, ended), asked


def _played(
    pool: DuelPool,
    answered: Callable[[Round], Any],
    noted: Callable[[Round], Round],
    asked: dict[str, float],
    groups_over: int,
    grouped: bool = True,
) -> int:
    """Every duel of ``pool`` taken to its end, the decisions of each round
    answered by ``answered`` and each round told to ``noted``: how many are
    left when none asks any more.  A pool of several groups is taken forward
    a group at a time, the engines of one running while another's decisions
    are answered, until the groups' last rounds hold ``groups_over``
    decisions or fewer between them (see :func:`sampled_games`); all of them
    together, as one group, where not ``grouped``."""

    def together(answers: Any) -> int:
        """Every duel taken forward a round at a time, to the last: how many
        are left when none asks any more."""
        while True:
            round_ = noted(pool.step(answers))
            if not len(round_):
                return round_.in_flight
            answers = answered(round_)

    def in_turn() -> int:
        """Every group is set on its way; then each in turn is waited for and
        answered, the others' engines running meanwhile.  A group whose round
        comes back empty has no duel left to play or to start.  Once the
        groups' last rounds hold ``groups_over`` decisions or fewer between
        them, the others are waited for and all go on together."""
        left = 0
        going = list(range(pool.groups))
        for group in going:
            pool.begin(group)
        sizes: dict[int, int] = {}
        while going:
            for group in list(going):
                round_ = noted(pool.finish(group))
                if not len(round_):
                    going.remove(group)
                    sizes.pop(group, None)
                    left = round_.in_flight
                    continue
                waiting = {group: answered(round_)}
                sizes[group] = len(round_)
                if len(sizes) < len(going) or sum(sizes.values()) > groups_over:
                    pool.begin(group, waiting[group])
                    continue
                for other in going:
                    if other != group:
                        round_ = noted(pool.finish(other))
                        if len(round_):
                            waiting[other] = answered(round_)
                asked["pool_grouped_batches"] = asked["batches"]
                return together(np.concatenate([waiting[key] for key in sorted(waiting)]))
        asked["pool_grouped_batches"] = asked["batches"]
        return left

    return together(()) if pool.groups == 1 or not grouped else in_turn()


class Locked:
    """A pool whose calls are made one at a time, whichever thread makes
    them: the next update's games played beside an update's pass (`train
    --overlap`), which takes its minibatches from the same pool.  The
    library's calls let go of Python's lock, not of this one."""

    def __init__(self, pool: DuelPool) -> None:
        self._pool = pool
        self._lock = threading.Lock()
        # How long each thread waited for the other's calls, since it last
        # asked (`take_waited`).
        self._waited: dict[int, float] = {}

    def __getattr__(self, name: str) -> Any:
        found = getattr(self._pool, name)
        if not callable(found):
            return found

        def locked(*args: Any, **kwargs: Any) -> Any:
            asked = time.perf_counter()
            with self._lock:
                thread = threading.get_ident()
                self._waited[thread] = self._waited.get(thread, 0.0) + time.perf_counter() - asked
                return found(*args, **kwargs)

        return locked

    def take_waited(self) -> float:
        """How long the calling thread waited for the other's calls since it
        last asked."""
        return self._waited.pop(threading.get_ident(), 0.0)


@dataclass
class _Ordinary:
    """What ordinary networks answer in the learner's seat in a round (`Stream._ordinary_answers`):
    the decisions that are theirs or nobody's, a mask over the round's; and for each network its
    number, the rows it answers, the turns it begins and its answers, not waited for: one a row,
    then ``each`` a turn."""

    answered: np.ndarray
    waiting: list[tuple[int, list[int], list[int], Any]]
    each: int

    def read(self, chosen: np.ndarray) -> dict[int, list[tuple[int, int]]]:
        """The answers put into ``chosen``; and for each turn begun, by its row, the first answer
        of each of its plays with who plays it."""
        begun: dict[int, list[tuple[int, int]]] = {}
        if not self.waiting:
            return begun
        found = copies.fetched(*(answers for *_, answers in self.waiting))
        for (who, rows, firsts, _), made in zip(self.waiting, found, strict=True):
            answers = made.tolist()
            for row, answer in zip(rows, answers[: len(rows)], strict=True):
                chosen[row] = answer
            for at, row in enumerate(firsts):
                start = len(rows) + at * self.each
                begun.setdefault(row, []).extend(
                    (answer, who) for answer in answers[start : start + self.each]
                )
        return begun


class Stream:
    """Duels kept in flight from one update to the next (`train
    --duels-in-flight`).

    The games of the updates ahead are under way while an update's are, so
    that the model's calls stay full, where a pool that plays an update's
    games to their end answers fewer and fewer decisions a call as its duels
    end (the tail of an update).  An update is made of the next duels to
    end, each of them trained on once, whole, when it has ended: a duel is
    answered by the weights the model has when it asks, and what the model
    gave at each of its decisions, its chances and its value, is what the
    update trains with.  Between two updates every group of the pool waits,
    its last round held to be answered by the next weights.

    The duels end in the same order however fast the threads are, so that
    an update is the same duels played the same way.  A duel's draws are
    seeded by its own game, as in `sampled_games`; the duels of an update,
    and the weights each decision is answered by, are others than those of
    updates played to their end.  A network held in the other seat of a duel
    that names it (``other`` is ``checkpoint``, `train --self-play-held`)
    answers there by its first choice, ``opponent``, or a past self that
    the game names draws there (``past_selves``): those decisions are no
    steps, as in `sampled_games`.  The pilot's answers kept beside the
    model's are not taken.  A ``floor`` over 0 forces answers as it does in
    `sampled_games`, and ``frozen`` has the networks a duel's decisions are
    held to play them as it does there.  With ``hidden`` the other player's
    cards each decision kept does not show are told beside it
    (`DuelPool.hidden`), and with ``whole`` each is kept with nothing hidden
    as well, the next ``whole_deck`` cards of each Deck with it
    (`DuelPool.batch(whole=True)`, for a critic that sees the hidden cards):
    neither changes the duels.
    """

    def __init__(
        self,
        pool: DuelPool,
        device: str,
        *,
        learner: str,
        limit: int,
        temperature: float,
        graphs: Any = None,
        opponent: Any = None,
        floor: float = 0.0,
        frozen: Any = None,
        seat: dict[str, Any] | None = None,
        past_selves: Any = None,
        branch_share: float = 0.0,
        branch_most: int = branches.MOST,
        branch_aimed: Any = None,
        branch_kinds: tuple[float, ...] | None = None,
        branch_either: bool = False,
        tidy_share: float = 0.0,
        tidy_most: int = tidy.MOST,
        tidy_worlds: int = tidy.WORLDS,
        tidy_apart: int = 0,
        tidy_picks: float = 0.0,
        odd: usual.Tried | None = None,
        usual_end: usual.Priced | None = None,
        hidden: bool = False,
        whole: bool = False,
        whole_deck: int = 0,
    ) -> None:
        branched = branch_share > 0.0 or branch_kinds is not None
        turning = odd is not None or usual_end is not None
        if (branched or tidy_share > 0.0 or turning) and (floor > 0.0 or frozen is not None):
            raise ValueError("a branched decision's answers are drawn by the networks seated")
        if (branched, tidy_share > 0.0, odd is not None, usual_end is not None).count(True) > 1:
            raise ValueError("a decision's answers are played on for one thing at a time")
        self.pool = pool
        # The learner's seat, with the settings a run gives it (`sampled_games`).
        self.seat = {"control": "caller", **(seat or {})}
        self.device = device
        self.learner = learner
        self.limit = limit
        self.temperature = temperature
        self.graphs = graphs
        self.opponent = opponent
        self.past_selves = past_selves
        # The other player's cards each decision kept does not show, told
        # beside it (`DuelPool.hidden`); and each decision with nothing
        # hidden, the next cards of each Deck with it (`DuelPool.batch`).
        self.hidden = hidden
        self.whole = whole
        self.whole_deck = whole_deck
        self.floor = floor
        self.frozen = frozen
        # Each duel's count of a past self's decisions (`_held_answers`).
        self.drawn_by: dict[int, int] = {}
        # Each duel in flight, or ended and not yet handed over: its game,
        # with the seed of its rollout and the update it began in, its steps,
        # and every row it is kept under.
        self.games: dict[int, dict[str, Any]] = {}
        self.steps: dict[int, list[dict[str, Any]]] = {}
        self.rows: dict[int, list[int]] = {}
        # The duels that ended and are not yet handed over, as they ended.
        self.ended: list[tuple[int, dict[str, Any]]] = []
        # Each group's last round, held over an update; and the rows of the
        # duels handed over, an update's at a time, each let go of once
        # trained on: with the next update's games played beside the pass,
        # those are handed over before these are trained on.
        self.held: dict[int, Round] = {}
        self.handed: deque[list[int]] = deque()
        # The last rollout whose games are submitted, and the updates played.
        self.until: int | None = None
        self.update = 0
        # The share of the learner's first decisions of a transaction, of the kinds a search
        # judges, whose every answer is played on a turn (`branches`); each duel's last
        # transaction of each seat that has a step, by which a transaction's first decision
        # is known; and each duel whose decision is branched, with its branch's state.
        self.branch_share = branch_share
        self.branched = branched
        # How many answers of a branched decision are played on, at most.
        self.branch_most = branch_most
        # With a reader of how likely a decision is to be a large mistake (`branches.RiskReader`)
        # the decisions branched are the learner's own seat's that score over a cut, which leaves
        # the share asked for over it: the reader's own to begin with, then by the scores of the
        # decisions seen since it was last set (`play`). One share and one cut for every kind
        # together (0), or with ``branch_kinds`` each kind's own, in the order of their numbers.
        self.branch_aimed = branch_aimed
        self.branch_kinds = branch_kinds
        self.risk_shares = (
            {0: branch_share}
            if branch_kinds is None
            else dict(zip(sorted(branches.KINDS), branch_kinds, strict=True))
        )
        self.risk_cuts = {
            kind: 0.0 if branch_aimed is None else branch_aimed.cut(share, kind or None)
            for kind, share in self.risk_shares.items()
        }
        # Whether an answer's play is read at whichever seat's first decision a turn on comes
        # first, of those the model answers, and not at the branched decision's alone.
        self.branch_either = branch_either
        self.risks: dict[int, list[float]] = {kind: [] for kind in self.risk_shares}
        self.transactions: dict[int, dict[int, int]] = {}
        self.branching: dict[int, dict[str, Any]] = {}
        # The share of the same decisions of which the answers are played on to the end of the
        # turn, to tell which wastes less (`tidy`), at most so many of them, and the other worlds
        # a pair is played again in, in how many of which the two may stand apart; and the share of
        # the picks of a card checked beside them, with the question each duel's learner was last
        # seen at, by which the first card of a pick is known.
        self.tidy_share = tidy_share
        self.tidy_most = tidy_most
        self.tidy_worlds = tidy_worlds
        self.tidy_apart = tidy_apart
        self.tidy_picks = tidy_picks
        self.questions: dict[int, tuple[int, int]] = {}
        # The learner's turns run through for an unusual one to try, or played by ordinary
        # networks to price their usual end (`usual`): each seat's turn whose first command was
        # last seen; and the duels whose odd turn is under way, with its line, or whose own turn
        # is, with the plays it is told beside, the seat's first step of it and its value.
        self.odd = odd
        self.usual_end = usual_end
        self.turning = turning
        self.commanded: dict[int, dict[int, int]] = {}
        self.lines: dict[int, usual.Line] = {}
        self.priced: dict[int, tuple[usual.Plays, int]] = {}
        # Whether decisions have their answers played on at all, and whether by first choices.
        self.saving = branched or tidy_share > 0.0
        self.playing_first = branch_aimed is not None or tidy_share > 0.0 or odd is not None

    def play(
        self,
        model: Any,
        blocks: Any,
        index: int,
        ahead: int,
        duels: int,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """The duels of the next update: the games of rollout ``index`` and
        of the ``ahead`` after it under way (``blocks`` gives a rollout's
        games and its seed), and the duels taken forward, ``model``
        answering, until ``duels`` have ended since the last update; those
        of them, as `sampled_games` gives an update's games, in the order
        they ended, and how the model was asked."""
        self.update += 1
        if self.graphs is not None:
            self.graphs.begin_update()
        for kind, risks in self.risks.items():
            if len(risks) >= branches.RISKS_LEAST:
                self.risk_cuts[kind] = float(np.quantile(risks, 1.0 - self.risk_shares[kind]))
                risks.clear()
        first = index if self.until is None else self.until + 1
        for block in range(first, index + ahead + 1):
            games, rollout_seed = blocks(block)
            start = self.pool.submit(
                _setups(
                    self.learner,
                    games,
                    self.seat,
                    self.limit,
                    held=self.opponent,
                    hidden=self.hidden,
                    whole=self.whole,
                    whole_deck=self.whole_deck,
                ),
                keep=True,
                about=[
                    {**game, "rollout_seed": rollout_seed, "begun_in": self.update}
                    for game in games
                ],
            )
            for offset, game in enumerate(games):
                duel = start + offset
                self.games[duel] = {**game, "rollout_seed": rollout_seed, "begun_in": self.update}
                self.steps[duel] = []
                self.rows[duel] = []
                self.transactions[duel] = {}
                self.commanded[duel] = {}
            self.until = block
        asked = {"prompts": 0.0, "batches": 0.0, "max_batch": 0.0, "inference_seconds": 0.0}
        asked.update({f"pool_{part}_seconds": 0.0 for part in ("threads", "batch", "copy", "wait")})
        if self.graphs is not None:
            asked["pool_graph_batches"] = 0.0
        groups = self.pool.groups
        # Every group on its way: what it held over the last update is
        # answered by the weights the model has now.
        for group in range(groups):
            held = self.held.pop(group, None)
            self.pool.begin(group, () if held is None else self._answered(held, model, asked))
        sizes: dict[int, int] = {}
        while True:
            for group in range(groups):
                round_ = self._noted(self.pool.finish(group), asked)
                sizes[group] = len(round_)
                spent = not any(sizes.values()) and len(sizes) == groups and not round_.in_flight
                if len(self.ended) < duels and not spent:
                    self.pool.begin(group, self._answered(round_, model, asked))
                    continue
                # Enough have ended: every group waits, its round held.
                self.held[group] = round_
                for other in [*range(group + 1, groups), *range(group)]:
                    self.held[other] = round_ = self._noted(self.pool.finish(other), asked)
                asked["pool_grouped_batches"] = asked["batches"]
                asked["stream_in_flight"] = float(round_.in_flight)
                trajectories, ages = self._handed(duels)
                asked["stream_carried"] = float(len(self.ended))
                asked["stream_oldest"] = float(max(ages, default=0))
                asked["stream_age"] = sum(ages) / max(1, len(ages))
                return trajectories, asked

    def trained(self) -> None:
        """Let go of the decisions of the duels of the first update handed
        over and not yet trained on: the update has trained on them."""
        if self.handed:
            rows = self.handed.popleft()
            if rows:
                self.pool.forget_rows(rows)

    def _noted(self, round_: Round, asked: dict[str, float]) -> Round:
        """What a round took, which duels ended in it, and the rows its
        decisions are kept under, the observed seats' and those that wait,
        let go of with their duel."""
        for part, seconds in round_.seconds.items():
            asked[f"pool_{part}_seconds"] = asked.get(f"pool_{part}_seconds", 0.0) + seconds
        for duel, end in round_.ends.items():
            if duel in self.priced:
                self._turn_priced(duel, end, asked)
            else:
                self.branching[duel]["end"] = end
        for over in round_.finished:
            duel = int(over["duel"])
            if over.get("parked"):
                # A play of a branched decision's answer that ended before its turn came.
                branch = self.branching[duel]
                if "check" in branch:
                    if over.get("failure") is not None:
                        asked["tidy_stopped"] = asked.get("tidy_stopped", 0.0) + 1.0
                    self._check_told(duel, branches.result_value(over, branch["player"]), asked)
                    continue
                if "turn" in branch and self.turning:
                    self._turn_told(duel, branches.result_value(over, branch["player"]), asked)
                    continue
                asked["branched_ended"] = asked.get("branched_ended", 0.0) + 1.0
                if over.get("failure") is not None:
                    asked["branched_failed"] = asked.get("branched_failed", 0.0) + 1.0
                self._branch_told(duel, branches.result_value(over, branch["player"]), asked)
                continue
            self.ended.append((duel, over))
            self.lines.pop(duel, None)
            self.priced.pop(duel, None)
            if self.frozen is not None and self.frozen.how == "recorded":
                # A recorded duel ends as it was recorded (`distill_records`).
                self.frozen.ended(self.games[duel], over["digest"], len(self.steps[duel]))
        kept = [(round_.samples.get("duel"), round_.samples.get("row")), (round_.duel, round_.row)]
        for duels, rows in kept:
            if rows is not None:
                for duel, row in zip(duels.tolist(), rows.tolist(), strict=True):
                    if row >= 0:
                        self.rows[duel].append(row)
        return round_

    def _answered(self, round_: Round, model: Any, asked: dict[str, float]) -> Any:
        """The answers to a round's decisions, drawn as `sampled_games`
        draws them, and their steps kept; those of a network held in the
        other seat its first choices, no steps."""
        import torch

        from . import copies
        from .inference import _sample_with_seeds

        count = len(round_)
        if not count:
            return np.zeros(0, dtype=np.int64)
        started = time.perf_counter()
        duels = round_.duel.tolist()
        # The decisions of the plays of a branched decision's answers (`branches`), each drawn
        # by the seed of its place in its play, whichever answer the play began with.
        playing: dict[int, int] = {}
        for row, duel in enumerate(duels):
            branch = self.branching.get(duel)
            if branch is not None:
                root = branch["turn"].seed if self.turning else branch["root"]
                playing[row] = branches.branch_seed(root, branch["decision"])
                branch["decision"] += 1
        # The decisions the network held in the other seat answers, and the
        # model's own.
        theirs = np.fromiter(
            (
                self.games[duel].get("other") == "checkpoint"
                and player != int(self.games[duel]["learner_player"])
                for duel, player in zip(duels, round_.player.tolist(), strict=True)
            ),
            dtype=bool,
            count=count,
        )
        chosen = np.zeros(count, dtype=np.int64)
        # The turns whose first command waits here and is drawn to be played several times, and
        # the decisions that ordinary networks answer in the learner's seat (`usual`).
        begun = self._turns_begun(round_, duels, theirs, playing) if self.turning else {}
        ordinary = None
        if self.usual_end is not None:
            ordinary = self._ordinary_answers(round_, duels, playing, begun, asked)
            theirs &= ~ordinary.answered
        # The held network's answers, read with the model's in one wait.
        held_chosen = None
        if theirs.any():
            held_chosen = _held_answers(
                self.opponent,
                self.past_selves,
                round_.arrays,
                theirs,
                [self.games[duel] for duel in duels],
                duels,
                self.drawn_by,
                self.device,
                playing,
                self.playing_first,
            )
            played = sum(1 for row in np.flatnonzero(theirs).tolist() if row in playing)
            asked["held_decisions"] = asked.get("held_decisions", 0.0) + float(
                theirs.sum() - played
            )
            if played and self.branched:
                asked["branched_held"] = asked.get("branched_held", 0.0) + float(played)
        mine = np.flatnonzero(~theirs if ordinary is None else ~(theirs | ordinary.answered))
        if not len(mine):
            if held_chosen is not None:
                (held_chosen,) = copies.fetched(held_chosen)
                chosen[theirs] = held_chosen.numpy()
            if ordinary is not None:
                ordinary.read(chosen)
            asked["inference_seconds"] += time.perf_counter() - started
            return chosen
        given = (
            round_.arrays
            if len(mine) == count
            else {name: array[mine] for name, array in round_.arrays.items()}
        )
        seeds = [
            playing[row]
            if row in playing
            else duel_sample_seed(
                int(self.games[duels[row]]["rollout_seed"]),
                int(self.games[duels[row]]["episode_index"]),
                len(self.steps[duels[row]]),
            )
            for row in mine.tolist()
        ]
        # The decisions a floor on the network's confidence may force (`floor`).
        floored = None
        if self.floor > 0.0:
            from . import floor as floors

            floored, covered = floors.coins(given, seeds, self.floor)
            asked["floor_covered"] = asked.get("floor_covered", 0.0) + covered
        # The answers the networks the decisions are held to play (`frozen_play`),
        # or their record's, with the scores recorded beside them.
        frozen_found = recorded = None
        if self.frozen is not None:
            frozen_found, recorded = _frozen_found(
                self.frozen,
                [self.games[duels[row]] for row in mine.tolist()],
                round_.player[mine].tolist(),
                self.learner,
                given,
                seeds,
                self.temperature,
                self.device,
            )
        # The answers of odd turns under way, as their lines have them.
        lined = self._lined(round_, mine, playing) if self.lines else None
        made = None if self.graphs is None else self.graphs.answer(given)
        with torch.no_grad():
            if made is None:
                logits, values = apart.answered(model, given, self.device)
            else:
                logits, values = made
            drawn = _sample_with_seeds(logits, seeds, self.temperature)
            if self.odd is not None:
                drawn = self._odd_drawn(drawn, logits, round_, mine, playing, seeds, lined)
            elif self.playing_first and playing:
                at_first = np.array([row in playing for row in mine.tolist()], dtype=bool)
                drawn = _at_first(drawn, logits, at_first)
            log_probs = torch.distributions.Categorical(logits=logits / self.temperature).log_prob(
                drawn
            )
            # The first choices, where decisions may be branched; aimed, how likely each is a
            # large mistake and its likeliest answers besides.
            beside = [logits.argmax(-1)] if self.branched else []
            if self.branch_aimed is not None:
                read = branches.risk_of(logits, values, given, self.branch_aimed.facts)
                beside.append(self.branch_aimed.scores(read))
                beside.extend(logits.topk(min(branches.LOOKED, logits.shape[1]), dim=1))
            if self.tidy_share:
                chances = torch.log_softmax(logits.float() / self.temperature, dim=-1)
                beside.extend(chances.topk(min(branches.LOOKED, logits.shape[1]), dim=1))
            if self.odd is not None and begun:
                beside.extend(self._odd_firsts(logits, mine, begun))
            if floored is not None and len(floored):
                beside.append(logits[copies.moved(torch.from_numpy(floored), logits.device)])
            if frozen_found is not None:
                beside.append(
                    logits[copies.moved(torch.from_numpy(frozen_found[0]), logits.device)]
                )
        # The answers, their chances and the values, read in one wait, the
        # held network's with them, and the scores of the decisions a floor may
        # force or the frozen networks play.
        if held_chosen is None:
            drawn, log_probs, values, *beside = copies.fetched(drawn, log_probs, values, *beside)
        else:
            held_chosen, drawn, log_probs, values, *beside = copies.fetched(
                held_chosen, drawn, log_probs, values, *beside
            )
            chosen[theirs] = held_chosen.numpy()
        _drawn_from_finite(log_probs)
        scores = iter(beside)
        firsts = next(scores).tolist() if self.branched else None
        aims = None
        if self.branch_aimed is not None:
            risks, best, places = (next(scores).tolist() for _ in range(3))
            aims = list(zip(risks, places, best, strict=True))
        # The answers the floor forced, as in `sampled_games`.
        floored_kept: dict[int, tuple[float, float]] = {}
        if floored is not None and len(floored):
            floored_kept = floors.applied(
                drawn, log_probs, next(scores), floored, given, seeds, self.temperature, self.floor
            )
            asked["floor_forced"] = asked.get("floor_forced", 0.0) + len(floored_kept)
        if frozen_found is not None:
            from .frozen_play import kept_chances

            kept_chances(drawn, log_probs, next(scores), *frozen_found, self.temperature)
            asked["frozen_played"] = asked.get("frozen_played", 0.0) + float(len(frozen_found[0]))
        chosen[mine] = drawn.numpy()
        asked["inference_seconds"] += time.perf_counter() - started
        asked["prompts"] += len(mine)
        asked["batches"] += 1
        asked["max_batch"] = max(asked["max_batch"], float(len(mine)))
        if self.graphs is not None:
            asked["pool_graph_batches"] += float(made is not None)
        kinds = round_.arrays["action_kind"][mine, chosen[mine]]
        branching = self.saving
        likely = None
        if self.tidy_share:
            best, places = (next(scores).tolist() for _ in range(2))
            likely = list(zip(places, best, strict=True))
        firsts_of: dict[int, Any] = {}
        if self.odd is not None and begun:
            answers, told = (next(scores).tolist() for _ in range(2))
            firsts_of = dict(zip(sorted(begun), zip(answers, told, strict=True), strict=True))
        if ordinary is not None:
            firsts_of = ordinary.read(chosen)
        if playing and self.turning:
            self._turns_read(round_, mine, playing, values, log_probs, chosen, asked)
        elif playing:
            self._branches_read(round_, mine, playing, values, asked)
        for at, (
            duel,
            row,
            answer,
            log_prob,
            value,
            player,
            transaction,
            question,
            kind,
        ) in enumerate(
            zip(
                [duels[row] for row in mine.tolist()],
                round_.row[mine].tolist(),
                chosen[mine].tolist(),
                log_probs.tolist(),
                values.tolist(),
                round_.player[mine].tolist(),
                round_.transaction[mine].tolist(),
                round_.arrays["decision_kind"][mine].tolist(),
                kinds.tolist(),
                strict=True,
            )
        ):
            if (branching or self.turning) and int(mine[at]) in playing:
                # A play of a branched decision's answer: no step.
                continue
            step = {
                "row": row,
                "chosen": answer,
                "log_prob": log_prob,
                "value": value,
                "player": player,
                "transaction": transaction,
                # DIAGNOSTIC_STEP_KEYS, as in `sampled_games`.
                "prompt_type": self.pool.decision_names[question],
                "action_kind": self.pool.choice_names[kind],
            }
            if recorded is not None:
                # What the update holds the decision to (`distill_records`).
                step["frozen_scores"] = recorded[at]
            if at in floored_kept:
                # An answer the floor forced, as in `sampled_games`.
                step["floor_chance"], step["floor_weight"] = floored_kept[at]
            if duel in self.lines:
                # A decision of an odd turn after its first, whichever seat's.
                step["odd"] = "on"
            self.steps[duel].append(step)
            if self.turning:
                if int(mine[at]) in begun:
                    row_ = int(mine[at])
                    self._turn_begun(
                        round_, row_, step, begun[row_], firsts_of[row_], chosen, asked
                    )
            elif likely is not None:
                self._check_begun(
                    round_, int(mine[at]), step, *likely[at], seeds[at], chosen, asked
                )
            elif branching:
                begun = self._branch_begun(
                    round_,
                    int(mine[at]),
                    step,
                    int(firsts[at]),
                    seeds[at],
                    chosen,
                    None if aims is None else aims[at],
                )
                if begun:
                    asked["branched_decisions"] = asked.get("branched_decisions", 0.0) + 1.0
                    asked["branched_answers"] = asked.get("branched_answers", 0.0) + float(begun)
                    if aims is not None:
                        told = branches.KINDS_TOLD[self.branching[duel]["kind"]]
                        name = f"branched_decisions_{told}"
                        asked[name] = asked.get(name, 0.0) + 1.0
        if self.turning and playing:
            name = "odd_prompts" if self.odd is not None else "usual_prompts"
            asked[name] = asked.get(name, 0.0) + float(len(playing))
        if branching:
            name = "tidy_prompts" if self.tidy_share else "branched_prompts"
            asked[name] = asked.get(name, 0.0) + float(len(playing))
        if self.branch_aimed is not None:
            for kind, cut in self.risk_cuts.items():
                if self.risk_shares[kind]:
                    of_kind = f"_{branches.KINDS_TOLD[kind]}" if kind else ""
                    asked[f"branched_risk_cut{of_kind}"] = cut
        return chosen

    def _opens(self, duel: int, step: dict[str, Any]) -> bool:
        """Whether ``step`` is the first decision of its seat's transaction, told as it is taken."""
        last, player = self.transactions[duel], int(step["player"])
        opens = last.get(player) != int(step["transaction"])
        last[player] = int(step["transaction"])
        return opens

    def _check_begun(
        self,
        round_: Round,
        row: int,
        step: dict[str, Any],
        order: list[int],
        chances: list[float],
        seed: int,
        chosen: np.ndarray,
        asked: dict[str, float],
    ) -> None:
        """Where the learner's decision at ``row`` of a round, kept as ``step``, opens a
        transaction, is of a kind a search judges, offers two answers or more and is drawn by
        ``seed`` to be checked, or is the first card of a pick, drawn at a share of its own, of
        cards its seat sees: its decision saved, and the first of its likeliest answers, from
        their places in ``order`` with the logarithm of their ``chances``, given in ``chosen`` in
        place of its own (`tidy.Check`), which the duel is given once the check is over."""
        duel = int(round_.duel[row])
        offered = round_.arrays["action_mask"][row]
        kind = int(round_.arrays["decision_kind"][row])
        opens = self._opens(duel, step)
        question = int(step["player"]), int(round_.answer[row])
        begins = self.questions.get(duel) != question
        self.questions[duel] = question
        picks = bool(
            self.tidy_picks and kind == tidy.PICKS and begins and tidy.pick_seen(round_.arrays, row)
        )
        if not (opens and kind in branches.KINDS or picks) or int(offered.sum()) < 2:
            return
        if not branches.branched(seed, self.tidy_picks if picks else self.tidy_share):
            return
        answers = branches.likeliest(order, chances, order[0], offered, self.tidy_most)
        if len(answers) < 2:
            return
        chance = dict(zip(order, chances, strict=True))
        player = int(step["player"])
        check = tidy.Check(
            answers,
            [chance[answer] for answer in answers],
            player,
            seed,
            self.tidy_worlds,
            self.pool.stands,
            self.tidy_apart,
        )
        self.branching[duel] = {
            "check": check,
            "own": int(step["chosen"]),
            "player": player,
            "kind": kind,
            "root": seed,
            "decision": 0,
            "step": step,
        }
        self.pool.save(duel)
        self.pool.watch(duel)
        play = check.next()
        assert play is not None
        chosen[row] = play[0]
        asked["tidy_checked"] = asked.get("tidy_checked", 0.0) + 1.0
        if picks:
            asked["tidy_checked_picks"] = asked.get("tidy_checked_picks", 0.0) + 1.0

    def _check_told(self, duel: int, value: float | None, asked: dict[str, float]) -> None:
        """What the play under way of a decision's check came to, how its turn ended (kept as the
        round told it) and ``value``, handed to the check, and the duel, kept at its end, taken
        back to the decision with the next play; or, the check over, given its own answer, and
        the pair that is sure kept with the decision's step (`tidy.tidy_term`)."""
        branch = self.branching[duel]
        check = branch["check"]
        check.told(branch.pop("end", None), value)
        play = check.next()
        if play is not None:
            branch["decision"] = 0
            self.pool.resume(duel, play[0], world=play[1])
            return
        del self.branching[duel]
        told = [f"tidy_{check.came_to.replace(' ', '_')}"]
        if check.pair is not None:
            branch["step"]["tidied"] = check.pair
            told.append(f"tidy_sure_{branches.KINDS_TOLD[branch['kind']]}")
            if check.pair[1] == check.answers[0]:
                told.append("tidy_sure_of_first")
                if branch["kind"] == tidy.PICKS:
                    told.append("tidy_sure_picks_of_first")
        for name in told:
            asked[name] = asked.get(name, 0.0) + 1.0
        asked["tidy_plays"] = asked.get("tidy_plays", 0.0) + float(check.played)
        self.pool.resume(duel, branch["own"], release=True)

    def _branch_begun(
        self,
        round_: Round,
        row: int,
        step: dict[str, Any],
        first: int,
        seed: int,
        chosen: np.ndarray,
        aimed: tuple[float, list[int], list[float]] | None = None,
    ) -> int:
        """Where the learner's decision at ``row`` of a round, kept as ``step``, is the first of
        its seat's transaction, of a kind a search judges, with two answers or more, and drawn by
        ``seed`` to be branched (`branches.branched`): its decision saved, and its first answer
        to play on given in ``chosen`` in place of its own, which the duel is given once every
        answer is played. With ``aimed``, how likely it is a large mistake and its likeliest
        answers, in order, with their scores, it is branched where it is the learner's own
        seat's and over the cut, and not drawn. How many answers are to be played, 0 where it
        is not branched."""
        duel = int(round_.duel[row])
        player = int(step["player"])
        offered = round_.arrays["action_mask"][row]
        kind = int(round_.arrays["decision_kind"][row])
        if not self._opens(duel, step) or kind not in branches.KINDS or int(offered.sum()) < 2:
            return 0
        if aimed is None:
            if not branches.branched(seed, self.branch_share):
                return 0
            answers = branches.answers_of(offered, first, seed, self.branch_most)
        else:
            if player != int(self.games[duel]["learner_player"]):
                return 0
            risk, order, scores = aimed
            together = kind if self.branch_kinds is not None else 0
            if not self.risk_shares[together]:
                return 0
            self.risks[together].append(risk)
            if risk < self.risk_cuts[together]:
                return 0
            answers = branches.likeliest(order, scores, first, offered, self.branch_most)
            if len(answers) < 2:
                return 0
        self.branching[duel] = {
            "answers": answers,
            "values": [],
            "first": first,
            "own": int(step["chosen"]),
            "player": player,
            "kind": kind,
            "turn": _turn_of(round_, row),
            "root": seed,
            "decision": 0,
            "step": step,
        }
        self.pool.save(duel)
        chosen[row] = answers[0]
        return len(answers)

    def _branches_read(
        self,
        round_: Round,
        mine: np.ndarray,
        playing: dict[int, int],
        values: Any,
        asked: dict[str, float],
    ) -> None:
        """The plays of branched decisions' answers come to their reading: at their seat's first
        decision a turn on, the model's value there kept and the play dropped where it waits,
        its duel given the next answer to play, or once every one is played its own
        (`_branch_told`). With ``branch_either`` the other seat's first decision a turn on is one
        too, its value turned round, where the model answers for it: a past self's is not."""
        found = values.tolist()
        for at, row in enumerate(mine.tolist()):
            if row not in playing:
                continue
            duel = int(round_.duel[row])
            branch = self.branching[duel]
            own = int(round_.player[row]) == branch["player"]
            if "check" in branch:
                if "end" in branch:
                    # Its turn has ended: the value of what it left.
                    self.pool.stop(duel)
                    self._check_told(duel, float(found[at]) * (1.0 if own else -1.0), asked)
                continue
            if not own and not self.branch_either:
                continue
            if _turn_of(round_, row) < branch["turn"] + branches.TURNS:
                continue
            asked["branched_read"] = asked.get("branched_read", 0.0) + 1.0
            self.pool.stop(duel)
            self._branch_told(duel, float(found[at]) if own else -float(found[at]), asked)

    def _branch_told(self, duel: int, value: float | None, asked: dict[str, float]) -> None:
        """What the play under way of a branched decision's answer came to, ``value``, kept, and
        the duel, kept at its end, taken back to the decision with the next to play. Every one
        played, it is given its own answer, its save point let go of and the values kept with the
        decision's step (`branches.pushes`)."""
        branch = self.branching[duel]
        branch["values"].append(value)
        played = len(branch["values"])
        if played < len(branch["answers"]):
            branch["decision"] = 0
            self.pool.resume(duel, branch["answers"][played])
            return
        del self.branching[duel]
        branch["step"]["branch"] = {name: branch[name] for name in ("answers", "values", "first")}
        self.pool.resume(duel, branch["own"], release=True)

    def _turns_begun(
        self, round_: Round, duels: list[int], theirs: np.ndarray, playing: dict[int, int]
    ) -> dict[int, int]:
        """The turns of the learner's seats whose first command waits in a round and is drawn to
        be played several times (`usual.turn_drawn`), by the seed of its own answer there: the
        row of each, with that seed."""
        from .schema import SCALARS

        first = (
            (round_.arrays["decision_kind"] == usual.MAIN)
            & (round_.arrays["scalars"][:, SCALARS.index("turn_player")] > 0.5)
            & ~theirs
        )
        share = self.odd.share if self.odd is not None else self.usual_end.share  # type: ignore[union-attr]
        begun: dict[int, int] = {}
        for row in np.flatnonzero(first).tolist():
            if row in playing:
                continue
            duel, player = duels[row], int(round_.player[row])
            turn, seen = _turn_of(round_, row), self.commanded[duel]
            if seen.get(player) == turn:
                continue
            seen[player] = turn
            seed = duel_sample_seed(
                int(self.games[duel]["rollout_seed"]),
                int(self.games[duel]["episode_index"]),
                len(self.steps[duel]),
            )
            if (
                usual.turn_drawn(seed, share)
                and self._opening(duel, player, int(round_.transaction[row]))
                and int(round_.arrays["action_mask"][row].sum()) > 1
            ):
                begun[row] = seed
        return begun

    def _opening(self, duel: int, player: int, transaction: int) -> bool:
        """Whether a decision of ``transaction`` is the first of it that ``player`` has a step of."""
        last = next((s for s in reversed(self.steps[duel]) if int(s["player"]) == player), None)
        return last is None or int(last["transaction"]) != transaction

    def _turn_begun(
        self,
        round_: Round,
        row: int,
        step: dict[str, Any],
        root: int,
        firsts: tuple[list[int], list[float]] | list[tuple[int, int]],
        chosen: np.ndarray,
        asked: dict[str, float],
    ) -> None:
        """The turn whose first command is at ``row`` of a round, kept as ``step``, played from
        here by each of its ``firsts``, unless the duel is as good as decided: its decision saved,
        and the first of them given in ``chosen`` in place of its own answer. The runs that look
        for an unusual turn lie in another world; the ordinary plays in the duel's own."""
        name = "odd" if self.odd is not None else "usual"
        if abs(float(step["value"])) > usual.DECIDED:
            asked[f"{name}_decided"] = asked.get(f"{name}_decided", 0.0) + 1.0
            return
        duel, player = int(round_.duel[row]), int(step["player"])
        turn: usual.Runs | usual.Plays
        if self.odd is not None:
            kinds = round_.arrays["action_kind"][row]
            answers = [
                (answer, chance, int(kinds[answer]))
                for answer, chance in zip(*firsts, strict=True)  # type: ignore[call-overload]
            ]
            turn = usual.Runs(answers, player, root, self.odd.points)
        else:
            turn = usual.Plays(list(firsts), player, root)  # type: ignore[arg-type]
        self.branching[duel] = {
            "turn": turn,
            "own": int(step["chosen"]),
            "player": player,
            "decision": 0,
            "step": step,
            "at": len(self.steps[duel]) - 1,
            "number": _turn_of(round_, row),
        }
        self.pool.save(duel)
        self.pool.watch(duel)
        if isinstance(turn, usual.Runs):
            self.pool.deal(duel, turn.world)
        chosen[row] = turn.firsts[0][0]
        asked[f"{name}_turns"] = asked.get(f"{name}_turns", 0.0) + 1.0

    def _turns_read(
        self,
        round_: Round,
        mine: np.ndarray,
        playing: dict[int, int],
        values: Any,
        log_probs: Any,
        chosen: np.ndarray,
        asked: dict[str, float],
    ) -> None:
        """The runs through a turn come to their ends: at the first decision after it that the
        model answers, its value there read, and the run dropped where it waits; an answer of the
        turn's seat before that is kept with the run. The ordinary plays are read before the
        networks are asked (`_ordinary_answers`)."""
        if self.odd is None:
            return
        found, chances = values.tolist(), log_probs.tolist()
        for at, row in enumerate(mine.tolist()):
            if row not in playing:
                continue
            duel = int(round_.duel[row])
            branch = self.branching[duel]
            own = int(round_.player[row]) == branch["player"]
            if "end" in branch:
                self.pool.stop(duel)
                self._turn_told(duel, float(found[at]) * (1.0 if own else -1.0), asked)
            elif own:
                kind = int(round_.arrays["decision_kind"][row])
                answer = usual.answer_as(round_.arrays, row, int(chosen[row]))
                branch["turn"].answered(kind, answer, chances[at])

    def _turn_told(self, duel: int, value: float | None, asked: dict[str, float]) -> None:
        """What the play under way of a turn came to: the duel, kept at its end, taken back to the
        turn's first command with the next of them; or, after the last, let go on in its own
        world: by the unusual turn, where one is to be tried, by its own answer otherwise, its end
        told once more where that is priced."""
        branch = self.branching[duel]
        turn, end = branch["turn"], branch.pop("end", None)
        branch["decision"] = 0
        if isinstance(turn, usual.Runs):
            answer = turn.told(end, value)
            if answer is not None:
                self.pool.resume(duel, answer, world=turn.world)
                return
            del self.branching[duel]
            asked[f"odd_{turn.came_to}"] = asked.get(f"odd_{turn.came_to}", 0.0) + 1.0
            if turn.chosen is None:
                self.pool.resume(duel, branch["own"], release=True)
                return
            answer, chance, kind = turn.firsts[turn.chosen]
            branch["step"].update(
                chosen=answer,
                log_prob=chance,
                odd="first",
                action_kind=self.pool.choice_names[kind],
            )
            self.lines[duel] = usual.Line(
                turn.lines[turn.chosen], branch["player"], branch["number"]
            )
            for name, told in (
                ("odd_chance", turn.chances[turn.chosen]),
                ("odd_usual_chance", turn.chances[0]),
                ("odd_apart", usual.apart(turn.tables[turn.chosen], turn.tables[0])),
                ("odd_value_under", turn.values[0] - turn.values[turn.chosen]),
            ):
                asked[name] = asked.get(name, 0.0) + told
            self.pool.resume(duel, answer, release=True)
            return
        answer = turn.told(end)
        if answer is not None:
            self.pool.resume(duel, answer)
            return
        del self.branching[duel]
        self.priced[duel] = (turn, branch["at"])
        self.pool.resume(duel, branch["own"], release=True, watched=True)

    def _turn_priced(self, duel: int, end: bytes, asked: dict[str, float]) -> None:
        """The learner's own turn has ended, as ``end``: every step of its seat in it is credited
        with how new that is beside the ordinary turns, less how new those are beside each other,
        at the price (`usual.Plays.credit`), which is nought while the learner loses too often to
        the network the run began from."""
        plays, begun = self.priced.pop(duel)
        priced = self.usual_end
        assert priced is not None
        told = plays.credit(end)
        if told is None:
            asked["usual_over"] = asked.get("usual_over", 0.0) + 1.0
            return
        new, among = told
        price = priced.price if self.past_selves.rate(START) >= priced.floor else 0.0
        for step in self.steps[duel][begun:]:
            if int(step["player"]) == plays.player:
                step["usual"] = price * (new - among)
        for name, amount in (
            ("usual_priced", 1.0),
            ("usual_new", new),
            ("usual_among", among),
            ("usual_as_one", float(new == 0.0)),
            ("usual_price_on", float(price > 0.0)),
        ):
            asked[name] = asked.get(name, 0.0) + amount

    def _lined(self, round_: Round, mine: np.ndarray, playing: dict[int, int]) -> dict[int, int]:
        """The answers of odd turns under way that their lines have (`usual.Line`), by the
        decisions' places among the model's; a line whose turn is over let go of."""
        found: dict[int, int] = {}
        for at, row in enumerate(mine.tolist()):
            duel = int(round_.duel[row])
            line = self.lines.get(duel)
            if line is None or row in playing:
                continue
            if _turn_of(round_, row) != line.turn:
                del self.lines[duel]
                continue
            if int(round_.player[row]) != line.player:
                continue
            answer = line.next(
                int(round_.arrays["decision_kind"][row]),
                lambda wanted, row=row: usual.offered_as(round_.arrays, row, wanted),
            )
            if answer is not None:
                found[at] = answer
        return found

    def _odd_drawn(
        self,
        drawn: Any,
        logits: Any,
        round_: Round,
        mine: np.ndarray,
        playing: dict[int, int],
        seeds: list[int],
        lined: dict[int, int] | None,
    ) -> Any:
        """The model's answers DRAWN with those of the runs through a turn as they are played: the
        usual turn's and the other seat's its first choices, the turn's seat's in the others drawn
        at the runs' own temperature among the answers likely enough (`usual.likely`); and with
        those an odd turn's line has (``lined``), but for one that is not so likely here."""
        import torch

        from .inference import _sample_with_seeds

        assert self.odd is not None
        firsts = np.zeros(len(mine), dtype=bool)
        warm = []
        for at, row in enumerate(mine.tolist()):
            if row not in playing:
                continue
            branch = self.branching[int(round_.duel[row])]
            if branch["turn"].run and int(round_.player[row]) == branch["player"]:
                warm.append(at)
            else:
                firsts[at] = True
        if warm:
            rows = copies.moved(torch.tensor(warm), logits.device)
            open_ = usual.likely(logits[rows], self.temperature, self.odd.least)
            drawn = drawn.index_copy(
                0,
                rows,
                _sample_with_seeds(open_, [seeds[at] for at in warm], self.odd.temperature),
            )
        drawn = _at_first(drawn, logits, firsts)
        if lined:
            rows = copies.moved(torch.tensor(list(lined)), logits.device)
            answers = copies.moved(torch.tensor(list(lined.values())), logits.device)
            open_ = usual.likely(logits[rows], self.temperature, self.odd.least)
            follow = torch.isfinite(open_.gather(1, answers.unsqueeze(1)).squeeze(1))
            answers = torch.where(follow, answers.to(drawn.dtype), drawn[rows])
            drawn = drawn.index_copy(0, rows, answers)
        return drawn

    def _odd_firsts(self, logits: Any, mine: np.ndarray, begun: dict[int, int]) -> tuple[Any, Any]:
        """The first answers of the runs through each turn ``begun`` in a round, in the order of
        their rows: the network's first choice, then one drawn for each other run among those
        likely enough (`usual.likely`); and the logarithm of the chance the network gives each at
        the temperature it plays at."""
        import torch

        from .inference import _sample_with_seeds

        assert self.odd is not None
        listed = sorted(begun)
        place = {row: at for at, row in enumerate(mine.tolist())}
        rows = copies.moved(torch.tensor([place[row] for row in listed]), logits.device)
        others = self.odd.runs - 1
        seeds = [
            branches.chosen_seed(usual.run_seed(begun[row], run))
            for row in listed
            for run in range(1, others + 1)
        ]
        of_turns = logits[rows]
        open_ = usual.likely(of_turns, self.temperature, self.odd.least)
        tried = _sample_with_seeds(
            open_.repeat_interleave(others, dim=0), seeds, self.odd.temperature
        ).view(len(listed), others)
        answers = torch.cat((of_turns.argmax(-1, keepdim=True), tried), dim=1)
        chances = torch.log_softmax(of_turns.float() / self.temperature, dim=-1)
        return answers, chances.gather(1, answers)

    def _ordinary_answers(
        self,
        round_: Round,
        duels: list[int],
        playing: dict[int, int],
        begun: dict[int, int],
        asked: dict[str, float],
    ) -> _Ordinary:
        """The answers of the ordinary networks to a round's decisions: those of the learner's
        seat in the plays of a turn, and the first of each play of the turns ``begun`` there. The
        plays whose turn has ended are told so first, and dropped where they wait."""
        import torch

        from .inference import _sample_with_seeds

        answered = np.zeros(len(duels), dtype=bool)
        rows_of: dict[int, list[int]] = {}
        for row in playing:
            duel = duels[row]
            branch = self.branching.get(duel)
            assert branch is not None
            if "end" in branch:
                answered[row] = True
                self.pool.stop(duel)
                self._turn_told(duel, None, asked)
            elif int(round_.player[row]) == branch["player"]:
                answered[row] = True
                rows_of.setdefault(branch["turn"].who, []).append(row)
        assert self.usual_end is not None
        players = self.past_selves.ordinary(self.usual_end.every)
        each = self.usual_end.plays // len(players)
        listed = sorted(begun)
        waiting = []
        for who in sorted({*rows_of, *(players if listed else ())}):
            rows = rows_of.get(who, [])
            firsts = listed if who in players else []
            at = np.array([*rows, *firsts], dtype=np.int64)
            with torch.no_grad():
                logits, _ = apart.answered(
                    self.past_selves.network(who),
                    {name: array[at] for name, array in round_.arrays.items()},
                    self.device,
                )
                made = []
                if rows:
                    seeds = [playing[row] for row in rows]
                    made.append(_sample_with_seeds(logits[: len(rows)], seeds, self.temperature))
                if firsts:
                    before = players.index(who) * each
                    seeds = [
                        branches.chosen_seed(usual.run_seed(begun[row], before + play))
                        for row in firsts
                        for play in range(each)
                    ]
                    of_turns = logits[len(rows) :].repeat_interleave(each, dim=0)
                    made.append(_sample_with_seeds(of_turns, seeds, self.temperature))
            waiting.append((who, rows, firsts, torch.cat(made)))
            asked["usual_calls"] = asked.get("usual_calls", 0.0) + 1.0
        return _Ordinary(answered, waiting, each)

    def _handed(self, duels: int) -> tuple[list[dict[str, Any]], list[int]]:
        """The first ``duels`` of those that ended, as trajectories, and how
        many updates ago each began; their rows are let go of once trained
        on (`trained`)."""
        taken, self.ended = self.ended[:duels], self.ended[duels:]
        games = [self.games.pop(duel) for duel, _ in taken]
        steps = [self.steps.pop(duel) for duel, _ in taken]
        for duel, _ in taken:
            self.drawn_by.pop(duel, None)
            self.transactions.pop(duel, None)
            self.questions.pop(duel, None)
            self.commanded.pop(duel, None)
        self.handed.append([row for duel, _ in taken for row in self.rows.pop(duel)])
        ended = {place: over for place, (_, over) in enumerate(taken)}
        ages = [self.update - int(game["begun_in"]) for game in games]
        return _trajectories(self.learner, games, steps, ended), ages


def imitation_games(
    pool: DuelPool, *, learner: str, games: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """The listed games (``schedules.rollout_games``) with the pilot of
    ``learner`` in its seat, watched: the trajectories
    ``workers.collect_worker`` sends for them, in the order given.

    A step holds the row its decision is kept under in ``pool`` where a
    worker's holds the decision's arrays.
    """
    watched = {"control": "pilot", "observe": True}
    first = pool.submit(_setups(learner, games, watched, limit), keep=True, about=games)
    # No seat is the caller's: one round takes every duel to its end.
    played = pool.step()
    if len(played) or played.in_flight:
        raise DuelError(f"{played.in_flight} duels the pilots play did not end")
    steps: list[list[dict[str, Any]]] = [[] for _ in games]
    told = played.samples
    if told:
        for row, duel, label, chosen, player, transaction in zip(
            told["row"].tolist(),
            told["duel"].tolist(),
            told["label"].tolist(),
            told["chosen"].tolist(),
            told["player"].tolist(),
            told["transaction"].tolist(),
            strict=True,
        ):
            steps[duel - first].append(
                {
                    "row": row,
                    "chosen": label,
                    "executed_chosen": chosen,
                    "player": player,
                    "teacher": True,
                    "transaction": transaction,
                }
            )
    ended = {int(over["duel"]) - first: over for over in played.finished}
    return _trajectories(learner, games, steps, ended)


def taught_games(
    pool: DuelPool,
    teachers: dict[str, Any],
    device: str,
    *,
    learner: str,
    games: list[dict[str, Any]],
    limit: int,
    groups_over: int = 0,
    grouped: bool = True,
    graphs: dict[str, Any] | None = None,
    stacked: Any = None,
    played: list[list[int]] | None = None,
    scored: bool = False,
    view: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """The listed games (``schedules.rollout_games``) with a teacher, a
    network, in the learner's seat, the one of the deck it plays there
    (``teachers``, by deck), taking its first choice at every decision: the
    trajectories :func:`imitation_games` returns for the pilot's games, in
    the order given, and how the networks were asked, as
    :func:`sampled_games` tells it.  Against ``self`` the teacher of the
    other seat's deck plays that seat too, and the steps of the game are
    those of both.

    Where ``grouped``, a pool of several groups is taken forward a group at
    a time, the engines of one running while the teachers answer another's
    decisions, as :func:`sampled_games` takes it, to ``groups_over``; and a
    teacher with ``graphs`` (``graphs.Graphs``, by deck) answers the calls
    they take from them.  Either gives the teachers other batches, and a
    first choice between two answers that score the same to their last
    digits can go the other way.  Without either, each network answers a
    round's decisions in one call, whichever decks it plays.  With
    ``stacked`` (``stacked.Stacked``) the teachers answer a round's decisions
    in one call for all of them, in place of a call for each network.

    A step is labelled with the teacher's answer, as a step of the pilot's
    game is with the pilot's.  The deck's pilot is asked alongside, and its
    own answer is held beside the teacher's (``pilot_chosen``): where the
    two differ is what the teacher has that its pilot has not.

    With ``played``, each game's answers as its teachers gave them, in the
    order its decisions came (``champion_records``), the games are played
    again with those answers in the teachers' place: the same decisions,
    labelled the same, with no network asked.  A game's trajectory holds its
    duel's digest of every question and answer (``digest``), which tells a
    game played again from the one recorded.

    With ``scored`` each step keeps beside its answer the scores its teacher
    gave the decision's answers (``scores``, as many as it offers, on the
    processor): what a distillation holds the decision to
    (`tools/distill_record.py`).

    The seats are shown ``view`` (`SHOWN`), what the network that learns from
    the steps is shown: what the teachers were trained on, which is all they
    can be shown, or with none of them what a pilot is, unless told.  Games
    whose seats drew the zones of their cards play again only in such seats,
    and those whose pilots placed them only beside a pilot.
    """
    import torch

    if scored and played is not None:
        raise ValueError("answers played again were scored when they were recorded")
    views = {view_of(teacher) for teacher in teachers.values()}
    if view is None:
        view = min(views, default="shown")
    if views - {view}:
        raise ValueError(
            f"seats shown {view!r} are played by teachers trained on {', '.join(sorted(views))}"
        )

    seat = {"control": "caller", **SHOWN[view]}
    first = pool.submit(_setups(learner, games, seat, limit), keep=True, about=games)
    steps: list[list[dict[str, Any]]] = [[] for _ in games]
    ended: dict[int, dict[str, Any]] = {}
    asked = {"prompts": 0.0, "batches": 0.0, "max_batch": 0.0, "inference_seconds": 0.0}
    asked.update({f"pool_{part}_seconds": 0.0 for part in ("threads", "batch", "copy")})
    graphs = graphs or {}
    if graphs:
        asked["pool_graph_batches"] = 0.0

    def noted(round_: Round) -> Round:
        """What a round took and which duels ended in it."""
        for part, seconds in round_.seconds.items():
            asked[f"pool_{part}_seconds"] = asked.get(f"pool_{part}_seconds", 0.0) + seconds
        for over in round_.finished:
            ended[int(over["duel"]) - first] = over
        return round_

    def answered(round_: Round) -> Any:
        """The teachers' answers to a round's decisions, and their steps
        kept."""
        count = len(round_)
        started = time.perf_counter()
        decks = np.asarray(
            _seat_decks(games, (round_.duel - first).tolist(), round_.player.tolist(), learner)
        )
        chosen = np.zeros(count, dtype=np.int64)
        # Each decision's scores, where they are kept.
        scores: list[Any] = [None] * count if scored else []
        if played is not None:
            asked["batches"] += 1
            asked["max_batch"] = max(asked["max_batch"], float(count))
            for place, duel in enumerate((round_.duel - first).tolist()):
                answer = next(answers[duel], None)
                if answer is None:
                    raise DuelError(f"the answers given to game {duel} end before its duel does")
                chosen[place] = answer
        elif stacked is not None:
            asked["batches"] += 1
            asked["max_batch"] = max(asked["max_batch"], float(count))
            made_scores = stacked.answer(round_.arrays, decks)
            chosen = made_scores.argmax(-1).cpu().numpy()
            if scored:
                scores = list(made_scores.float().cpu().numpy())
        else:
            # A network's decisions are given in one call, whichever decks it
            # plays (the reference of a distillation's record plays hundreds),
            # from its graphs where it has them.
            calls: dict[Any, list[str]] = {}
            for deck in sorted(set(decks.tolist())):
                if deck not in teachers:
                    raise DuelError(f"no teacher plays {deck}")
                calls.setdefault(
                    id(graphs[deck]) if deck in graphs else id(teachers[deck]), []
                ).append(deck)
            for named in calls.values():
                deck = named[0]
                rows = np.flatnonzero(np.isin(decks, named))
                asked["batches"] += 1
                asked["max_batch"] = max(asked["max_batch"], float(len(rows)))
                # A round of one network's decisions is given whole.
                given = (
                    round_.arrays
                    if len(rows) == count
                    else {name: array[rows] for name, array in round_.arrays.items()}
                )
                # From a graph of fixed sizes where the call is one of those: the
                # answer is read before the next call, which is written over it.
                made = graphs[deck].answer(given) if deck in graphs else None
                if made is None:
                    with torch.no_grad():
                        made = apart.answered(teachers[deck], given, device)
                else:
                    asked["pool_graph_batches"] += 1
                chosen[rows] = made[0].argmax(-1).cpu().numpy()
                if scored:
                    for at, scored_row in zip(rows.tolist(), made[0].float().cpu().numpy()):
                        scores[at] = scored_row
        asked["inference_seconds"] += time.perf_counter() - started
        offered = round_.arrays["action_mask"].sum(1) if scored else None
        asked["prompts"] += count
        for place, (duel, row, answer, player, transaction, label) in enumerate(
            zip(
                round_.duel.tolist(),
                round_.row.tolist(),
                chosen.tolist(),
                round_.player.tolist(),
                round_.transaction.tolist(),
                round_.label.tolist(),
                strict=True,
            )
        ):
            step = {
                "row": row,
                "chosen": answer,
                "executed_chosen": answer,
                "player": player,
                "teacher": True,
                "transaction": transaction,
            }
            if label >= 0:
                step["pilot_chosen"] = label
            if offered is not None:
                step["scores"] = scores[place][: max(1, int(offered[place]))]
            steps[duel - first].append(step)
        return chosen

    answers = [iter(given) for given in played or []]
    left = _played(pool, answered, noted, asked, groups_over, grouped)
    if left:
        raise DuelError(f"{left} duels neither ended nor asked")
    for place, given in enumerate(answers):
        if next(given, None) is not None:
            raise DuelError(f"game {place} ended with answers given to it left over")
    trajectories = _trajectories(learner, games, steps, ended)
    for place, trajectory in enumerate(trajectories):
        trajectory["digest"] = ended[place]["digest"]
    return trajectories, asked


def evaluate_games(
    pool: DuelPool,
    model: Any,
    device: str,
    *,
    learner: str,
    assignments: list[dict[str, Any]],
    limit: int,
    pilot: bool = False,
    held: Any = None,
    held_temperature: float | None = None,
    temperature: float | None = None,
    learner_list: str | None = None,
    observe: Callable[[Round, np.ndarray, np.ndarray], None] | None = None,
    forbid: Callable[[Round, np.ndarray], np.ndarray] | None = None,
    chain_pass: bool = False,
    chain_order: bool = False,
    chain_withhold: int = 0,
    count_kept: bool = False,
    grouped: bool = False,
    groups_over: int = 0,
    graphs: Any = None,
    held_graphs: Any = None,
    champions: DeckChampions | None = None,
) -> list[dict[str, Any]]:
    """The listed games of ``learner``, each with its opponent, seat and seed,
    by their index, played through ``pool``.

    The learner's seat takes the model's first choice at every decision, or
    with ``temperature`` the answer it draws at that temperature, each draw
    seeded by the game's seed and its place among that seat's decisions
    (`measured_draw_seed`), or with ``pilot`` is played by the pilot of its
    deck.  A network's seat is shown what it was trained on (`seat_of`).  The
    other seat is the pilot of the deck there, or in a game that says so
    (``other`` is
    ``checkpoint``) the network ``held``, by its first choice too, or with
    ``held_temperature`` by the answer it draws at that temperature, each
    draw seeded by the game's seed and its place among that seat's decisions
    (`held_draw_seed`): what is told of a game's decisions is of the
    learner's seat alone.  With ``champions`` (`deck_champions.DeckChampions`)
    a game against ``held`` whose opponent's deck is one of theirs is played
    by that deck's champion in its place, by its first choice.  With
    ``learner_list`` the learner's seat plays the deck list of that ``.ydk``
    file in place of its deck's own, and its deck's pilot is the one that
    plays it or is asked alongside.  ``observe`` is shown each round once it
    is answered: the round, the rows of the learner's seat, and the answer
    of every row.  ``forbid`` bars the model from answers: given the round
    and the rows of the learner's seat, it tells which answers of each row
    the model may not take (where a row offers nothing else, the row is
    left whole), and ``barred`` says how often that changed its answer.
    A game that names a ``record`` (the JSON form of a policies
    ``Recorded``, its answers empty) is dealt as it says, its Decks in the
    record's order and the engine's seed its own, in place of its seed's
    deal; one that asks ``keep_record`` is told with its duel's record.
    A game may name the ``learner`` deck of its own seat, in place of
    ``learner``. One that is ``alone`` has no pilot at either seat, both
    of them networks: the zones the cards go to are theirs too, as the web
    client's challenges seat the network.

    Where ``grouped``, a pool of several groups is taken forward a group at
    a time, as :func:`sampled_games` takes it to ``groups_over``: the engines
    of one group run while the networks answer the decisions of another.
    Otherwise every duel goes forward together, as one group.  With
    ``graphs`` (``graphs.Graphs`` of the model) and ``held_graphs`` (of
    ``held``) the calls they fit are answered at sizes fixed in advance,
    from CUDA graphs on a card.  Neither changes the games but where two
    answers of a decision score the same to their last digits: those
    digits change with what shares a call.
    """
    import torch

    from . import copies

    if champions is not None and held_temperature is not None:
        raise ValueError("the other decks' champions play their first choice: no temperature")
    games = []
    setups = []
    # The champion that plays the other seat of each game, by its place among them.
    whose: list[int | None] = []
    for assignment in assignments:
        opponent = str(assignment["opponent"])
        seat = int(assignment["learner_player"])
        whose.append(
            champions.owner.get(opponent)
            if champions is not None and assignment.get("other") == "checkpoint"
            else None
        )
        if str(assignment.get("other", "pilot")) not in ("pilot", "checkpoint"):
            raise ValueError(f"A game is measured against a pilot or a checkpoint: {assignment}")
        seats: list[dict[str, Any]] = [_other_seat(assignment), _other_seat(assignment)]
        seats[seat] = (
            {"control": "pilot"}
            if pilot
            else {**seat_of(model), "chain_pass": chain_pass, "chain_order": chain_order}
        )
        if chain_withhold and not pilot:
            # The chain windows of the moments named, withheld from the learner's seat
            # (`SeatSetup::chain_withhold` in crates/ygo-env): a rule of ours, read at play.
            seats[seat]["chain_withhold"] = int(chain_withhold)
        if count_kept and not pilot:
            # What its kept view would name beyond what it is shown: a count.
            seats[seat]["count_kept"] = True
        if str(assignment.get("other", "pilot")) == "checkpoint":
            seats[1 - seat].update(seat_of(held if whose[-1] is None else champions))
        own = str(assignment.get("learner", learner))
        setup = {
            "seed": int(assignment["seed"]),
            "decks": [own, opponent] if seat == 0 else [opponent, own],
            "seats": seats,
            "limit": limit,
        }
        if assignment.get("alone"):
            if any(found["control"] == "pilot" for found in seats):
                raise ValueError(f"A game alone has networks at both seats: {assignment}")
            for found in seats:
                found["alone"] = True
            setup["options"] = {"delegate_placement": False}
        if learner_list is not None:
            setup["lists"] = [learner_list, None] if seat == 0 else [None, learner_list]
        if "record" in assignment:
            setup["record"] = assignment["record"]
        if assignment.get("keep_record"):
            setup["keep_record"] = True
        setups.append(setup)
        games.append(
            {
                "decisions": 0,
                "labelled": 0,
                "agreed": 0,
                "answers": Counter(),
                "barred": 0,
                "over": None,
            }
        )
    first = pool.submit(
        setups, about=[{"learner": learner, **assignment} for assignment in assignments]
    )
    # How many answers the held seat of each game has drawn, and the learner's.
    drawn = [0] * len(assignments)
    own_drawn = [0] * len(assignments)
    for found in (graphs, held_graphs):
        if found is not None:
            # Each of its graphs held against its network again at its first call.
            found.begin_update()
    asked = {"batches": 0.0}

    def noted(round_: Round) -> Round:
        """Which duels ended in a round."""
        for ended in round_.finished:
            games[int(ended["duel"]) - first]["over"] = ended
        return round_

    def answered(round_: Round) -> Any:
        """The answers to a round's decisions, the learner's counted."""
        count = len(round_)
        places = (round_.duel - first).tolist()
        # The decisions a held checkpoint answers, and the model's own.
        theirs = _held_rows(assignments, places, round_.player.tolist())
        mine = np.flatnonzero(~theirs)
        chosen = np.zeros(count, dtype=np.int64)
        # The answers of the round, each seat's where it is worked out, read in
        # one wait: the held checkpoint's, then the model's.
        pending: list[tuple[Any, Any]] = []
        if len(mine) < count and champions is not None:
            asked_at = np.flatnonzero(theirs)
            pending.append(
                (
                    theirs,
                    _champions_choices(
                        held,
                        champions,
                        round_.arrays,
                        asked_at,
                        [whose[places[row]] for row in asked_at.tolist()],
                        device,
                        held_graphs,
                    ),
                )
            )
        elif len(mine) < count and held_temperature is None:
            pending.append(
                (theirs, _first_choices(held, round_.arrays, theirs, device, held_graphs))
            )
        elif len(mine) < count:
            seeds = []
            for row in np.flatnonzero(theirs).tolist():
                place = places[row]
                seeds.append(held_draw_seed(int(assignments[place]["seed"]), drawn[place]))
                drawn[place] += 1
            pending.append(
                (
                    theirs,
                    _drawn_choices(
                        held, round_.arrays, theirs, device, seeds, held_temperature, held_graphs
                    ),
                )
            )
        if len(mine):
            # A round with none of a checkpoint's decisions is given whole.
            given = (
                round_.arrays
                if len(mine) == count
                else {name: array[mine] for name, array in round_.arrays.items()}
            )
            with torch.no_grad():
                logits, _ = _called(model, given, device, graphs)
                if forbid is not None:
                    first_choices = logits.argmax(-1)
                    offered = torch.from_numpy(given["action_mask"]).to(logits.device)
                    logits = _barred(logits, offered, forbid(round_, mine))
                    changed = (logits.argmax(-1) != first_choices).cpu().numpy()
                    for place, row in enumerate(mine.tolist()):
                        games[places[row]]["barred"] += int(changed[place])
                if temperature is None:
                    pending.append((mine, logits.argmax(-1)))
                else:
                    from .inference import _sample_with_seeds

                    seeds = []
                    for row in mine.tolist():
                        place = places[row]
                        seeds.append(
                            measured_draw_seed(int(assignments[place]["seed"]), own_drawn[place])
                        )
                        own_drawn[place] += 1
                    pending.append((mine, _sample_with_seeds(logits, seeds, temperature)))
        for (rows, _), read in zip(
            pending, copies.fetched(*(given_back for _, given_back in pending)), strict=True
        ):
            chosen[rows] = read.numpy()
        asked["batches"] += 1
        kinds = round_.arrays["action_kind"][mine, chosen[mine]]
        for kind, row in zip(kinds.tolist(), mine.tolist(), strict=True):
            game = games[places[row]]
            game["decisions"] += 1
            question = pool.decision_names[int(round_.arrays["decision_kind"][row])]
            game["answers"][f"{question}:{pool.choice_names[int(kind)]}"] += 1
            if round_.label[row] >= 0:
                game["labelled"] += 1
                game["agreed"] += int(chosen[row] == round_.label[row])
        if observe is not None:
            observe(round_, mine, chosen)
        return chosen

    left = _played(pool, answered, noted, asked, groups_over, grouped)
    if left:
        raise DuelError(f"{left} duels neither ended nor asked")
    results = []
    for assignment, game in zip(assignments, games, strict=True):
        over = game["over"]
        seat = int(assignment["learner_player"])
        winner = over["winner"]
        results.append(
            {
                "index": int(assignment["index"]),
                "seed": int(assignment["seed"]),
                "opponent": str(assignment["opponent"]),
                "learner_player": seat,
                "outcome": "win" if winner == seat else "loss" if winner == 1 - seat else "draw",
                "terminal": not over["limit"],
                "win_reason": over["reason"],
                "turns": over["turns"],
                "decisions": game["decisions"],
                "pilot_labels": game["labelled"],
                "pilot_agreements": game["agreed"],
                "learner_answers": dict(game["answers"]),
                # The learner's chain windows that EDOPro's levers answer:
                # answered by those its seat turns on, the others shown to it.
                "levers": dict(over["levers"][seat]),
                # Every question and answer of the duel: two games of one deal
                # told apart where they parted.
                "digest": over["digest"],
            }
        )
        if forbid is not None:
            results[-1]["barred"] = game["barred"]
        if assignment.get("keep_record"):
            results[-1]["record"] = over.get("record")
        if (over.get("kept") or [None, None])[seat] is not None:
            results[-1]["kept"] = over["kept"][seat]
    return sorted(results, key=lambda result: int(result["index"]))


def _barred(logits: Any, offered: Any, barred: np.ndarray) -> Any:
    """The scores of the answers ``barred`` put out of reach, but in a row
    that offers nothing else."""
    import torch

    barred_ = torch.from_numpy(barred).to(logits.device) & offered
    left = (offered & ~barred_).any(-1, keepdim=True)
    return logits.masked_fill(barred_ & left, float("-inf"))

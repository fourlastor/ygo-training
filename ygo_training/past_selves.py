"""Past selves in the other seat of a share of the duels against itself.

A run of self-play alone can go round in circles: in a game of hidden
information a network that only ever meets itself may trade one strategy
for another and back, and not grow stronger. So a share of each update's
duels against itself (``duels`` of a block's) is played against one of the
learner's earlier checkpoints, a past self, and only the learner's seat of
those is learnt (agreed on 2026-12-12 for the run from nothing,
experiments/2026-12-11-from-nothing-tournament-lists.md).

- **The snapshots** are the learner's own kept checkpoints, one every
  ``every`` of its updates from ``first`` on: nothing is written for them.
  The learner is the run itself, or a ring's last run (`ring.py`), whose
  checkpoint of version V holds the learner's update ``(V + 1 - origin) x of``.
- **Which**: each block of games (`orchestration.Coordinator._games`, a
  rollout's) draws one, by its seed. A tenth of the blocks (``uniform``) draw
  any of them alike; the rest draw each by (1 - x)^2, x the learner's recent
  share of points against it (a win 1, a draw a half), so that the duels go
  where it still loses. A snapshot not yet met stands at a half.
- **When**: a snapshot is drawn only once it is surely written, whatever the
  runs of a ring have made meanwhile: at the run's Nth update, those of the
  learner's updates up to (N - 3) x ``of``. Run I of a ring makes its Nth
  pass after the last run's (N - 2)th; that run's checkpoint before it took
  its name before that pass began.
- **How they play**: a past self draws its answers at ``temperature``, each
  by its game's seed and its count of the held seat's decisions
  (`pool.held_draw_seed`), as a measure's held seat does, so that a duel is
  the same however it is batched. Its first choice would be a fixed player,
  which the learner could learn to beat by rote. At a ``temperature`` of 0 it
  plays its first choice all the same, as persons and every reading's
  opponents meet the network: a past self drawing its answers errs more than
  at its first choice, and the more so as a run keeps its policy less sure
  (agreed on 2026-12-15, experiments/2026-12-15-past-selves-first-choice.md).

What it keeps, the learner's recent share against each snapshot, is saved
in each checkpoint's metadata (``past_selves``) and taken up again from the
run's own last checkpoint when it goes on.
"""

from __future__ import annotations

import random
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

# What sets a block's draws of its past self apart from its other draws.
CHOSEN = 0x50415354
SEATED = 0x53454154 ^ CHOSEN
# The weight of a result against a snapshot falls by this share at each
# later result against it: some 128 results make its recent share.
DECAY = 1.0 / 128.0
# What a snapshot not yet met stands at: a half, as one result's weight.
UNMET = (0.5, 1.0)
# The networks kept loaded, and past them every one that the last RECENT blocks
# drew: a block's duels are in flight for up to 11 updates, and at every call in
# which one of them asks, its past self answers.  With four kept and no more, a
# ring past 10,000 updates, its blocks in flight against five or six, read the
# checkpoint of each again at every such call, and an update's answers took
# three to six times as long (2026-12-24).
CACHED = 4
RECENT = 16
# The network the run began from, where it sits among them (`PastSelves.start`): a snapshot of
# number 0, told apart from the learner's by more results, some thousand, than a past self is met
# in: a run reads its own strength by it (`train --usual-penalty`).
START = 0
START_DECAY = 1.0 / 1024.0
START_UNMET = (512.0, 1024.0)


def loaded(
    path: Path, *, device: Any = "cpu", pairings: Any = None, keep: Any = None
) -> tuple[Any, dict[str, Any]]:
    """The network of ``path`` for the other seat, and what its checkpoint
    says, the generators left where the learner's left them; ``keep`` what it
    keeps of the card tables (`card_identity.keep`)."""
    import torch

    from .checkpoints import load_inference_model

    drawn = torch.get_rng_state()
    cards = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        network, saved = load_inference_model(path, device=device, pairings=pairings)
    finally:
        torch.set_rng_state(drawn)
        if cards is not None:
            torch.cuda.set_rng_state_all(cards)
    network.requires_grad_(False)
    if keep is not None:
        network.card_identity.keep(keep)
    return network, saved


class PastSelves:
    """The learner's past selves: which one a block's duels meet, the network
    that plays them, and the learner's results against each."""

    def __init__(
        self,
        learner: Path,
        *,
        of: int = 1,
        origin: int = 0,
        every: int,
        first: int,
        duels: int,
        uniform: float,
        temperature: float,
        device: Any = "cpu",
        pairings: Any = None,
        keep: Any = None,
        start: Path | None = None,
        start_duels: int = 0,
    ) -> None:
        if every <= 0 or every % of:
            raise ValueError(f"past selves every {every} updates: not a whole round of {of}")
        if first <= 0 or first % every:
            raise ValueError(f"past selves from {first}: not a multiple of {every}")
        if not 0.0 <= uniform <= 1.0:
            raise ValueError(f"a share of {uniform} drawn alike")
        if temperature < 0.0:
            raise ValueError(f"past selves drawn at {temperature}")
        self.learner = Path(learner)
        self.of = of
        self.origin = origin
        self.every = every
        self.first = first
        self.duels = duels
        self.uniform = uniform
        self.temperature = temperature
        self.device = device
        self.pairings = pairings
        # What a network loaded keeps of the card tables (`card_identity.keep`).
        self.keep = keep
        # Each snapshot met: the learner's points against it and their weight.
        self.rates: dict[int, tuple[float, float]] = {}
        self.networks: OrderedDict[int, Any] = OrderedDict()
        # The snapshots the blocks dealt since the last update's metrics drew,
        # and those of the last RECENT blocks.
        self.dealt: list[int] = []
        self.recent: deque[int] = deque(maxlen=RECENT)
        # The network the run began from, where it is met beside them, in how many duels of a
        # block; the networks kept loaded whatever the blocks draw; and the run's update the last
        # block was dealt at (`latest`).
        self.start = start
        self.start_duels = start_duels
        self.staying: tuple[int, ...] = ()
        self.update = 0

    def available(self, update: int) -> list[int]:
        """The snapshots surely written at the run's ``update``-th update."""
        bound = (update - 3) * self.of
        return list(range(self.first, bound + 1, self.every))

    def latest(self, every: int) -> int | None:
        """The latest of the learner's updates, every so many, whose checkpoint is surely written at
        the update the last block was dealt at; none before the first."""
        return max(0, (self.update - 3) * self.of) // every * every or None

    def ordinary(self, every: int) -> tuple[int, ...]:
        """Who plays a turn as an ordinary network would: the one the run began from, and the
        learner's own latest kept (`latest`), once there is one. Both stay loaded, and the one
        before the latest with them, whose plays may still be under way."""
        latest = self.latest(every)
        if latest is None:
            self.staying = (START,)
            return (START,)
        self.staying = (START, latest, latest - every)
        return (START, latest)

    def rate(self, snapshot: int) -> float:
        """The learner's recent share of points against ``snapshot``."""
        points, weight = self.rates.get(snapshot, START_UNMET if snapshot == START else UNMET)
        return points / weight

    def choose(self, seed: int, update: int) -> int | None:
        """The past self the block of ``seed`` meets, dealt at the run's
        ``update``-th update; none before the first is written."""
        snapshots = self.available(update)
        if not snapshots:
            return None
        drawn = random.Random(seed ^ CHOSEN)
        if drawn.random() < self.uniform:
            return snapshots[drawn.randrange(len(snapshots))]
        weights = [(1.0 - self.rate(snapshot)) ** 2 for snapshot in snapshots]
        if sum(weights) <= 0.0:
            return snapshots[drawn.randrange(len(snapshots))]
        return drawn.choices(snapshots, weights=weights)[0]

    def seated(self, games: list[dict[str, Any]], seed: int, update: int) -> list[dict[str, Any]]:
        """The block's games with ``duels`` of those against itself, drawn by
        ``seed``, played against its past self: the learner's seat as it was,
        the other a held one (``other`` is ``checkpoint``), ``past_self`` the
        learner's update it was kept at."""
        self.update = update
        games = self._with_start(games, seed)
        snapshot = self.choose(seed, update)
        if snapshot is None:
            return games
        itself = [place for place, game in enumerate(games) if game.get("other") == "self"]
        if not itself:
            return games
        taken = set(random.Random(seed ^ SEATED).sample(itself, min(self.duels, len(itself))))
        self.dealt.append(snapshot)
        self.recent.append(snapshot)
        return [
            {**game, "other": "checkpoint", "past_self": snapshot} if place in taken else game
            for place, game in enumerate(games)
        ]

    def _with_start(self, games: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
        """The block's games with ``start_duels`` of those against itself, drawn by ``seed``,
        played against the network the run began from: none without one."""
        if self.start is None or not self.start_duels:
            return games
        itself = [place for place, game in enumerate(games) if game.get("other") == "self"]
        drawn = random.Random(seed ^ SEATED ^ CHOSEN).sample(
            itself, min(self.start_duels, len(itself))
        )
        taken = set(drawn)
        return [
            {**game, "other": "checkpoint", "past_self": START} if place in taken else game
            for place, game in enumerate(games)
        ]

    def path(self, snapshot: int) -> Path:
        """The learner's checkpoint that holds its ``snapshot``-th update."""
        version = self.origin + snapshot // self.of - 1
        return self.learner / "checkpoints" / f"model-{version:05d}.pt"

    def network(self, snapshot: int) -> Any:
        """The past self of ``snapshot``, loaded where it is not, the
        generators left where the learner's left them."""
        if snapshot in self.networks:
            self.networks.move_to_end(snapshot)
            return self.networks[snapshot]
        if snapshot == START and self.start is not None:
            network, _ = loaded(
                self.start, device=self.device, pairings=self.pairings, keep=self.keep
            )
            self.networks[START] = network
            return network
        path = self.path(snapshot)
        network, saved = loaded(path, device=self.device, pairings=self.pairings, keep=self.keep)
        step = int(saved.get("step", -1))
        if step != self.origin + snapshot // self.of:
            raise ValueError(
                f"{path} is the learner's step {step}, not the {snapshot}th update's "
                f"({self.origin + snapshot // self.of})"
            )
        # Those not met of late are let go, the longest unasked first.
        for kept in list(self.networks):
            if len(self.networks) < CACHED:
                break
            if kept not in self.recent and kept not in self.staying:
                del self.networks[kept]
        self.networks[snapshot] = network
        return network

    def record(self, trajectories: list[dict[str, Any]]) -> None:
        """The learner's results against its past selves, in the order the
        duels are handed over: those that ended."""
        for trajectory in trajectories:
            snapshot = trajectory.get("past_self")
            if snapshot is None or not trajectory["terminal"]:
                continue
            winner, player = trajectory["winner"], int(trajectory["learner_player"])
            score = 1.0 if winner == player else 0.0 if winner in (0, 1) else 0.5
            begun = int(snapshot) == START
            points, weight = self.rates.get(int(snapshot), START_UNMET if begun else UNMET)
            kept = 1.0 - (START_DECAY if begun else DECAY)
            self.rates[int(snapshot)] = (points * kept + score, weight * kept + 1.0)

    def metrics(self, trajectories: list[dict[str, Any]], update: int) -> dict[str, Any]:
        """What an update tells of its past selves: the duels against them, by
        snapshot those that ended and those the learner won, the snapshots
        written and those its blocks drew."""
        played = [item for item in trajectories if item.get("past_self") is not None]
        ended: dict[str, float] = {}
        won: dict[str, float] = {}
        for item in played:
            if not item["terminal"]:
                continue
            key = str(int(item["past_self"]))
            ended[key] = ended.get(key, 0.0) + 1.0
            won[key] = won.get(key, 0.0) + float(item["winner"] == item["learner_player"])
        told: dict[str, Any] = {
            "past_self_duels": float(len(played)),
            "past_self_snapshots": float(len(self.available(update))),
        }
        if ended:
            told["past_self_ended"] = ended
            told["past_self_won"] = won
        if self.dealt:
            told["past_self_dealt"] = [float(snapshot) for snapshot in self.dealt]
            self.dealt = []
        return told

    def state(self) -> dict[str, Any]:
        """What a checkpoint keeps for the run to go on as it would have."""
        return {str(snapshot): list(kept) for snapshot, kept in sorted(self.rates.items())}

    def restore(self, state: dict[str, Any] | None) -> None:
        """Take up what a checkpoint kept (`state`)."""
        self.rates = {
            int(snapshot): (float(kept[0]), float(kept[1]))
            for snapshot, kept in (state or {}).items()
        }

"""Champions in the other seat of a champion's duels, each with its own decks.

A champion made against one network of many decks, held as it is
(`train --self-play-held`), meets every other deck as that network plays it:
well where the network learned the deck, and hardly at all where it never met
it. Where those decks have champions of their own, made before the run, each
may play its decks here instead
(experiments/2027-01-02-champions-as-opponents.md).

- **Which**: a file names them (`read`), each a checkpoint and the decks it
  plays, a deck by one of them alone. In every duel whose other seat is held
  and dealt one of those decks, the champion of that deck sits there; the
  other decks are still played by the network held. Nothing else of a duel
  changes: its decks, its seats and its deal's seed are what they were.
- **How they play**: at their first choice, as the network held does, and
  held as they are for the whole run. Only the learner's own seat is learned
  from.
- **At once**: a round's decisions go to all its champions in one call, their
  weights stacked (`stacked.Stacked`), since a call for each of some hundred
  networks would take many times as long as the round. Their answers are then
  each network's own but for the scores' last digits.

They take the place of the past selves, whose seat in the pool is theirs: a
game's ``past_self`` is the champion's place in the file.

A measure seats them the same way (`evaluate-suite --opponent-champions`), so
that a network is read against every deck as its own champion plays it.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np

from .past_selves import loaded


def read(file: Path) -> list[dict[str, Any]]:
    """The champions ``file`` names, in its order: each a ``checkpoint``, its
    path from where the run is started, and the decks it ``plays``."""
    named = json.loads(Path(file).read_text(encoding="utf8"))
    if not isinstance(named, list) or not named:
        raise ValueError(f"{file} names no champion: a list of checkpoint and plays")
    found: list[dict[str, Any]] = []
    owned: dict[str, str] = {}
    for one in named:
        if (
            not isinstance(one, dict)
            or set(one) != {"checkpoint", "plays"}
            or not isinstance(one["plays"], list)
            or not one["plays"]
        ):
            raise ValueError(f"{file}: a champion is a checkpoint and the decks it plays: {one}")
        checkpoint, plays = str(one["checkpoint"]), [str(deck) for deck in one["plays"]]
        for deck in plays:
            if deck in owned:
                raise ValueError(
                    f"{file}: one champion plays a deck, and {deck} is given to "
                    f"{owned[deck]} and to {checkpoint}"
                )
            owned[deck] = checkpoint
        found.append({"checkpoint": checkpoint, "plays": plays})
    return found


class DeckChampions:
    """The champions a run's learner meets, each with its own decks, the
    networks that play them, and the learner's results against them. It
    answers what the pool and a rollout ask of `past_selves.PastSelves`."""

    # They play their first choice, as the network held beside them does.
    temperature = 0.0

    def __init__(
        self,
        named: list[dict[str, Any]],
        *,
        decks: Collection[str],
        seat_view: str | None = "shown",
        device: Any = "cpu",
        keep: Any = None,
    ) -> None:
        """The champions ``named`` of a run that deals ``decks``. Each was
        trained on ``seat_view``, what the learner's seat is shown, or, for a
        measure (None), on one view between them, whatever it is."""
        if not named:
            raise ValueError("no champion is named")
        self.named = named
        # Of the decks the run deals, each one's champion by its place.
        self.owner = {
            deck: place for place, one in enumerate(named) for deck in one["plays"] if deck in decks
        }
        self.seat_view = seat_view
        self.device = device
        # What a network loaded keeps of the card tables (`card_identity.keep`).
        self.keep = keep
        self.stacked: Any = None
        # Each champion loaded, as a run and a measure tell of it.
        self.described: list[dict[str, Any]] = []

    def load(self) -> None:
        """The champions whose decks the run deals, stacked on the run's
        device; the others are not read."""
        from .checkpoints import value_fingerprint
        from .stacked import Stacked

        if not self.owner:
            raise ValueError("no champion named plays a deck that is dealt")
        networks = {}
        self.described = []
        for place in sorted(set(self.owner.values())):
            path = Path(self.named[place]["checkpoint"])
            # In the machine's memory first, so that the card holds them once.
            network, saved = loaded(path, device="cpu")
            if self.seat_view is None:
                self.seat_view = network.seat_view
            if network.seat_view != self.seat_view:
                raise ValueError(
                    f"{path} was trained on the view `{network.seat_view}`, and sits where "
                    f"`{self.seat_view}` is shown"
                )
            # Of its whole card tables, which a network kept to some rows has no more.
            fingerprint = value_fingerprint(network.state_dict())
            if self.keep is not None:
                network.card_identity.keep(self.keep)
            networks[place] = network.eval()
            self.described.append(
                {
                    "path": str(path.resolve()),
                    "step": saved.get("step"),
                    "fingerprint": fingerprint,
                    "plays": [deck for deck in self.named[place]["plays"] if deck in self.owner],
                }
            )
        # Spread out by what each is asked where each card has a row of its own; older networks,
        # whose cards share their rows, are each asked as many as the one asked the most.
        spread = all(network.card_rows == "cards" for network in networks.values())
        self.stacked = Stacked(networks, self.device, spread=spread)

    def seated(self, games: list[dict[str, Any]], seed: int, update: int) -> list[dict[str, Any]]:
        """The rollout's games, each one whose other seat is held and dealt a
        champion's deck played by that champion."""
        return [
            {**game, "past_self": self.owner[str(game["opponent"])]}
            if game.get("other") == "checkpoint" and str(game["opponent"]) in self.owner
            else game
            for game in games
        ]

    def first_choices(self, arrays: dict[str, np.ndarray], champions: np.ndarray) -> Any:
        """The first choice at each decision of ``arrays`` of the champion at
        its place of the file (``champions``), all asked at once; not waited
        for."""
        if self.stacked is None:
            self.load()
        return self.stacked.answer(arrays, champions).argmax(-1)

    def record(self, trajectories: list[dict[str, Any]]) -> None:
        """Nothing is drawn by the learner's results against them."""

    def metrics(self, trajectories: list[dict[str, Any]], update: int) -> dict[str, Any]:
        """What an update tells of its champions: the duels against them, those
        that ended and those the learner won, and the same of the network held
        beside them."""
        told: dict[str, Any] = {}
        for name, theirs in (("champion", True), ("held", False)):
            played = [
                item
                for item in trajectories
                if item.get("other") == "checkpoint"
                and (item.get("past_self") is not None) == theirs
            ]
            ended = [item for item in played if item["terminal"]]
            won = sum(item["winner"] == item["learner_player"] for item in ended)
            told[f"{name}_duels"] = float(len(played))
            told[f"{name}_ended"] = float(len(ended))
            told[f"{name}_won"] = float(won)
        return told

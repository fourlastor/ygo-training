"""Pilots opposite while the learner is young (`train --early-pilots DUELS
ENTER LEAVE GONE`): in how many
duels at each of the learner's updates, a ring's counted as its checkpoints count them; which
duels, dealt as they are without pilots; and that the learner learns from its own seat alone
there, and trains as the run without them once they are gone."""

from __future__ import annotations

import dataclasses
from collections import Counter
from pathlib import Path

import pytest

from tests.test_orchestration import NOT_ASKED, coordinator, ended
from ygo_training.config import TrainerConfig
from ygo_training.environment import library_path
from ygo_training.schedules import early_pilot_duels, seat_pilots

ROOT = Path(__file__).resolve().parents[1]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


def duels(count: int, other: str = "self") -> list[dict]:
    return [
        {"episode_index": place, "seed": 7 + place, "learner": "monarch", "other": other}
        for place in range(count)
    ]


def test_the_pilots_enter_at_an_update_and_leave_on_a_straight_line_or_at_a_step():
    assert early_pilot_duels(None, 0) == 0
    line = (260, 0, 1000, 2000)
    assert [early_pilot_duels(line, made) for made in (0, 1000, 1250, 1500, 1999, 2000, 9000)] == [
        260,
        260,
        195,
        130,
        0,
        0,
        0,
    ]
    step = (260, 0, 2000, 2000)
    assert [early_pilot_duels(step, made) for made in (0, 1999, 2000)] == [260, 260, 0]
    later = (260, 200, 1000, 2000)
    assert [early_pilot_duels(later, made) for made in (0, 199, 200, 1000, 1500, 2000)] == [
        0,
        0,
        260,
        260,
        130,
        0,
    ]


def test_a_pilot_takes_the_networks_place_and_nothing_else_of_the_duel_moves():
    """Drawn by the rollout's seed among the duels against itself alone: a past self's duel
    stays its own, and where fewer are left than asked for, all of them are the pilots'."""
    games = duels(20) + duels(5, "checkpoint")
    piloted = seat_pilots(games, 40, 8)
    assert Counter(game["other"] for game in piloted) == {"self": 12, "pilot": 8, "checkpoint": 5}
    assert piloted == seat_pilots(games, 40, 8) != seat_pilots(games, 41, 8)
    for before, after in zip(games, piloted, strict=True):
        assert {**after, "other": before["other"]} == before
        assert before["other"] == "self" or after == before
    assert seat_pilots(games, 40, 0) == games
    assert Counter(game["other"] for game in seat_pilots(games, 40, 99)) == {
        "pilot": 20,
        "checkpoint": 5,
    }


def config(**more) -> TrainerConfig:
    settings = {
        "workers": 2,
        "duels": 12,
        "seed": 3,
        "self_play_duels": 12,
        "pool_threads": 1,
        "learner_decks": ["blackwing", "monarch"],
        "opponent_decks": ["burn"],
    }
    return TrainerConfig(**{**settings, **more})


def test_a_run_is_told_where_its_pilots_leave():
    assert config().early_pilots is None
    assert config(early_pilots=[6, 0, 4, 4]).early_pilots == (6, 0, 4, 4)
    for wrong in (
        (0, 0, 4, 4),
        (13, 0, 4, 4),
        (6, 0, 5, 4),
        (6, 5, 4, 8),
        (6, -1, 4, 4),
        (6, 0, 0, 0),
        (6, 4, 4, 4),
    ):
        with pytest.raises(ValueError, match="early_pilots"):
            config(early_pilots=wrong)
    with pytest.raises(ValueError, match="early_pilots"):
        config(self_play_duels=0, early_pilots=(6, 0, 4, 4))
    with pytest.raises(ValueError, match="no pilot sits there"):
        config(early_pilots=(6, 0, 4, 4), self_play_held=True, opponent_checkpoint="held.pt")


def test_the_command_line_and_a_run_that_goes_on(tmp_path):
    from tests.test_cli import parser
    from ygo_training.run_repository import RunRepository

    assert parser().parse_args(["train"]).early_pilots is None
    given = parser().parse_args(["train", "--early-pilots", "260", "200", "2000", "2000"])
    assert given.early_pilots == [260, 200, 2000, 2000]
    repository = RunRepository(tmp_path / "run")
    kept = {"duels": 260, "enter": 200, "leave": 2000, "gone": 2000}
    repository.initialize({"early_pilots": kept})
    repository.initialize({"early_pilots": kept}, continue_run=True)
    for other in (None, {**kept, "enter": 0}, {**kept, "gone": 4000}):
        with pytest.raises(ValueError, match="early_pilots"):
            repository.initialize({"early_pilots": other}, continue_run=True)
    # A run from before they were built goes on, and is kept with none.
    before = RunRepository(tmp_path / "before")
    before.initialize({"duels": 12})
    before.initialize({"duels": 12, "early_pilots": None}, continue_run=True)


@pytest.mark.parametrize(
    ("ring", "place", "first", "last"), [(0, 0, 5, 8), (4, 0, 2, 2), (4, 3, 2, 2)]
)
def test_the_pilots_come_and_go_at_the_learners_updates_whatever_its_ring(ring, place, first, last):
    """The learner's fifth to eighth update with pilots: a run alone's own, the second of each
    of a ring of four. Every other duel is the run's without pilots, in its place."""
    of = {"ring_of": ring, "ring_replica": place, "ring_dir": "ring"} if ring else {}
    dealt: list[list[dict]] = []

    def played(games, seed, labels):
        dealt.append(games)
        return ended(games), NOT_ASKED

    with_pilots = coordinator(config(early_pilots=(5, 4, 8, 8), **of), learner_games=played)
    without = coordinator(config(**of), learner_games=played)
    for update in range(1, last + 3):
        with_pilots.collect()
        without.collect()
        ours, theirs = dealt[-2:]
        pilots = [game for game in ours if game["other"] == "pilot"]
        assert len(pilots) == (5 if first <= update <= last else 0), update
        assert [{**game, "other": "self"} for game in ours] == theirs


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
@pytest.mark.parametrize(("in_flight", "share"), [(0, 4), (24, 4), (0, 12), (24, 12)])
def test_an_update_with_pilots_learns_from_its_own_seat_and_trains_on_without_them(
    in_flight, share
):
    import torch

    from ygo_training.ppo_trainer import PpoTrainer

    torch.set_num_threads(2)
    flight = (
        {"duels_in_flight": in_flight, "rollout_estimates": "kept", "pool_slots": 12}
        if in_flight
        else {"pool_slots": 6}
    )
    plain = config(
        workers=3, device="cpu", seed=33, ppo_epochs=1, minibatch=64, pool_threads=2, **flight
    )
    piloted = dataclasses.replace(plain, early_pilots=(share, 0, 2, 2))

    def duel(game: dict) -> tuple:
        return (
            game["episode_index"],
            game["learner_deck"],
            game["opponent_deck"],
            game["learner_player"],
            game["winner"],
            game["turns"],
            tuple(step["chosen"] for step in game["steps"]),
        )

    with PpoTrainer(ROOT, piloted) as ours, PpoTrainer(ROOT, plain) as theirs:
        with_pilots, told = ours.collect()
        without, plainly = theirs.collect()
        seated = Counter(game["other"] for game in with_pilots)
        assert set(seated) == ({"self", "pilot"} if share < 12 else {"pilot"})
        assert set(plainly["other_seat_duels"]) == {"self"}
        assert told["other_seat_duels"] == {kind: float(seated[kind]) for kind in sorted(seated)}
        for game in with_pilots:
            seats = {step["player"] for step in game["steps"]}
            if game["other"] == "pilot":
                assert seats <= {game["learner_player"]}
        if not in_flight:
            assert seated["pilot"] == share and seated["self"] == 12 - share
            # The duels no pilot sits in are those of the run without them; those it does sit
            # in have the same decks in the same seats.
            by_place = {game["episode_index"]: game for game in without}
            for game in with_pilots:
                twin = by_place[game["episode_index"]]
                if game["other"] == "self":
                    assert duel(game) == duel(twin)
                assert duel(game)[:4] == duel(twin)[:4]
        # The second update too is dealt with pilots, and passed over; the third has none.
        trained = ours.train_update()
        assert trained["other_seat_duels"]["pilot"] > 0.0
        if not in_flight:
            later, _ = ours.collect()
            assert {game["other"] for game in later} == {"self"}

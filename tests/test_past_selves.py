"""The learner's past selves in a share of its duels against itself
(`ygo_training/past_selves.py`): which snapshot a block meets and when it is
surely written, which of its duels meet it, the learner's results against
it, and the duels they play, the same however they are batched."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from ygo_training.config import TrainerConfig
from ygo_training.environment import library_path
from ygo_training.past_selves import RECENT, PastSelves
from ygo_training.schedules import rollout_games

ROOT = Path(__file__).resolve().parents[1]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


def selves(learner: Path = Path("learner"), **more) -> PastSelves:
    settings = {"of": 4, "every": 2000, "first": 2000, "duels": 104, "uniform": 0.1}
    settings.update(more)
    return PastSelves(learner, temperature=1.0, **settings)


def ended(snapshot: int, winner: int, player: int = 0, terminal: bool = True) -> dict:
    return {
        "past_self": snapshot,
        "winner": winner,
        "learner_player": player,
        "terminal": terminal,
    }


def test_a_snapshot_is_met_once_the_learner_surely_kept_it():
    """At a ring's Nth update the learner's updates to (N - 3) x 4: the last run's
    checkpoint of its (N - 3)th pass took its name before the pass the run's own
    Nth follows. Its file is the learner's version origin + update / 4 - 1."""
    ring = selves()
    assert ring.available(502) == []
    assert ring.available(503) == [2000]
    assert ring.available(1002) == [2000]
    assert ring.available(1003) == [2000, 4000]
    assert ring.path(2000) == Path("learner/checkpoints/model-00499.pt")
    assert selves(origin=10).path(4000) == Path("learner/checkpoints/model-01009.pt")
    alone = selves(of=1, every=500, first=500)
    assert alone.available(502) == []
    assert alone.available(503) == [500]
    assert alone.path(500) == Path("learner/checkpoints/model-00499.pt")
    with pytest.raises(ValueError, match="whole round"):
        selves(every=2002)
    with pytest.raises(ValueError, match="multiple"):
        selves(first=3000)


def test_a_block_draws_where_the_learner_still_loses():
    """Each block draws one snapshot by its seed: by (1 - x)^2 of the learner's
    recent share against each, a tenth of them alike."""
    past = selves(uniform=0.0)
    update = 3003  # snapshots 2000 to 12000
    snapshots = past.available(update)
    assert snapshots == [2000, 4000, 6000, 8000, 10000, 12000]
    # Unmet, every snapshot stands at a half: drawn alike.
    drawn = Counter(past.choose(seed * 1024, update) for seed in range(3000))
    assert set(drawn) == set(snapshots)
    assert min(drawn.values()) > 400
    # The learner beats 2000 every time, and loses to 12000 every time.
    past.record([ended(2000, 0) for _ in range(400)] + [ended(12000, 1) for _ in range(400)])
    assert past.rate(2000) > 0.95 and past.rate(12000) < 0.05 and past.rate(4000) == 0.5
    drawn = Counter(past.choose(seed * 1024, update) for seed in range(3000))
    assert drawn[2000] < 10 and drawn[12000] > 2.5 * drawn[4000]
    # The same seed draws the same, and a tenth alike reaches what the learner beats.
    assert [past.choose(seed, update) for seed in range(50)] == [
        past.choose(seed, update) for seed in range(50)
    ]
    alike = selves(uniform=1.0)
    alike.record([ended(2000, 0) for _ in range(400)])
    drawn = Counter(alike.choose(seed * 1024, update) for seed in range(3000))
    assert drawn[2000] > 400
    assert selves().choose(1, 502) is None


def test_the_learners_results_and_what_a_checkpoint_keeps():
    """A win counts 1, a draw a half, a loss 0, each weighed down as later ones
    come; a duel cut short counts nothing. A checkpoint keeps them all."""
    past = selves()
    past.record(
        [ended(2000, 1, player=1), ended(2000, 2), ended(2000, 1), ended(4000, 0, terminal=False)]
    )
    points, weight = past.rates[2000]
    kept = 1 - 1 / 128
    assert weight == pytest.approx(((1 * kept + 1) * kept + 1) * kept + 1)
    assert points == pytest.approx(((0.5 * kept + 1) * kept + 0.5) * kept + 0)
    assert 4000 not in past.rates
    again = selves()
    again.restore(json.loads(json.dumps(past.state())))
    assert again.rates == past.rates
    told = past.metrics(
        [ended(2000, 1, player=1), ended(4000, 0, terminal=False), {"terminal": True}], 1003
    )
    assert told == {
        "past_self_duels": 2.0,
        "past_self_snapshots": 2.0,
        "past_self_ended": {"2000": 1.0},
        "past_self_won": {"2000": 1.0},
    }


def test_a_share_of_the_duels_against_itself_meets_the_past_self():
    """Of a block's duels against itself, `duels` drawn by its seed sit opposite
    the past self; the rest of the block is as it was."""
    games = rollout_games(
        9 * 1024,
        3,
        ["monarch"] * 12,
        ["blackwing"] * 12,
        ["self"] * 8 + ["pilot"] * 4,
        stride=1024,
    )
    past = selves(duels=5)
    assert past.seated(games, 9 * 1024, 502) == games
    seated = past.seated(games, 9 * 1024, 503)
    assert past.dealt == [2000]
    met = [game for game in seated if game.get("past_self") is not None]
    assert len(met) == 5 and {game["other"] for game in met} == {"checkpoint"}
    assert {game["past_self"] for game in met} == {2000}
    for game, was in zip(seated, games, strict=True):
        if game.get("past_self") is None:
            assert game == was
        else:
            assert was["other"] == "self"
            assert {**game, "other": "self"} == {**was, "past_self": 2000}
    assert past.seated(games, 9 * 1024, 503) == seated
    assert past.seated(games, 10 * 1024, 503) != seated


def test_a_past_self_sits_with_the_learners_levers():
    """A past self was made with the learner's chain levers, so its seat has them
    too (`pool._setups`); a held network of another run, a pilot and the
    learner's own seats keep theirs."""
    from ygo_training.pool import _setups

    seat = {"control": "caller", "chain_pass": True}
    base = {"seed": 7, "opponent": "blackwing", "learner_player": 0}
    games = [
        {**base, "other": "checkpoint", "past_self": 2000},
        {**base, "other": "checkpoint"},
        {**base, "other": "pilot", "learner_player": 1},
        {**base, "other": "self"},
    ]
    seats = [setup["seats"] for setup in _setups("monarch", games, seat, 4096)]
    assert seats[0] == [seat, {"control": "caller", "chain_pass": True}]
    assert seats[1] == [seat, {"control": "caller"}]
    assert seats[2] == [{"control": "pilot"}, seat]
    assert seats[3] == [seat, seat]
    plain = [setup["seats"] for setup in _setups("monarch", games[:1], {"control": "caller"}, 4096)]
    assert plain == [[{"control": "caller"}, {"control": "caller"}]]


def test_a_run_of_past_selves_is_told_its_settings():
    shared = {
        "workers": 2,
        "duels": 8,
        "seed": 3,
        "self_play_duels": 8,
        "pool_threads": 1,
        "learner_decks": ["blackwing", "cyber", "monarch"],
        "opponent_decks": ["monarch"],
    }
    TrainerConfig(past_selves="learner", past_self_duels=8, **shared)
    with pytest.raises(ValueError, match="past_self_duels"):
        TrainerConfig(past_selves="learner", past_self_duels=9, **shared)
    with pytest.raises(ValueError, match="multiple of ring_of"):
        TrainerConfig(
            past_selves="learner",
            past_self_duels=8,
            past_self_every=2002,
            ring_of=4,
            ring_dir="ring/",
            **shared,
        )
    with pytest.raises(ValueError, match="self_play_held"):
        TrainerConfig(
            past_selves="learner",
            past_self_duels=8,
            self_play_held=True,
            opponent_checkpoint="held.pt",
            **shared,
        )
    # At 0 a past self plays its first choice; under it, nothing.
    TrainerConfig(past_selves="learner", past_self_duels=8, past_self_temperature=0.0, **shared)
    with pytest.raises(ValueError, match="past_self_temperature"):
        TrainerConfig(
            past_selves="learner", past_self_duels=8, past_self_temperature=-0.5, **shared
        )
    assert selves().temperature == 1.0
    settings = {"of": 4, "every": 2000, "first": 2000, "duels": 104, "uniform": 0.1}
    assert PastSelves(Path("learner"), temperature=0.0, **settings).temperature == 0.0
    with pytest.raises(ValueError, match="drawn at"):
        PastSelves(Path("learner"), temperature=-0.5, **settings)


def test_the_past_selves_in_flight_stay_loaded(monkeypatch):
    """Each past self the last blocks drew is read once, however many they are:
    their duels are in flight for several updates, and it answers at every call
    in which one of them asks. Those no block drew of late are let go."""
    import torch

    from ygo_training import checkpoints

    read = []

    def load(path, device, pairings):
        version = int(path.stem.removeprefix("model-"))
        read.append((version + 1) * 4)
        return torch.nn.Linear(1, 1), {"step": version + 1}

    monkeypatch.setattr(checkpoints, "load_inference_model", load)
    past = selves()
    monkeypatch.setattr(past, "choose", lambda seed, update: seed)
    drawn = list(range(2000, 14001, 2000))
    for snapshot in drawn:
        past.seated([{"other": "self"}], snapshot, 0)
    for _ in range(3):
        for snapshot in drawn:
            past.network(snapshot)
    assert read == drawn
    # Of the last blocks one drew a new one, the others the first.
    for snapshot in [2000] * (RECENT - 1) + [16000]:
        past.seated([{"other": "self"}], snapshot, 0)
    past.network(2000)
    past.network(16000)
    assert read == [*drawn, 16000]
    assert list(past.networks) == [12000, 14000, 2000, 16000]


def test_loading_a_past_self_draws_nothing_the_run_would_have_drawn(tmp_path):
    import torch

    from ygo_training.checkpoints import save
    from ygo_training.model import PolicyValueNet

    torch.manual_seed(5)
    network = PolicyValueNet()
    save(
        tmp_path / "checkpoints" / "model-00001.pt",
        network,
        torch.optim.Adam(network.parameters()),
        2,
        {},
    )
    past = selves(tmp_path, of=1, every=2, first=2)
    torch.manual_seed(6)
    before = torch.get_rng_state()
    loaded = past.network(2)
    assert torch.equal(torch.get_rng_state(), before)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    assert past.network(2) is loaded
    # A file that is not the learner's update it is named for is not played.
    save(
        tmp_path / "checkpoints" / "model-00003.pt",
        network,
        torch.optim.Adam(network.parameters()),
        9,
        {},
    )
    with pytest.raises(ValueError, match="step 9"):
        past.network(4)


def test_the_held_seats_answers_are_each_their_networks_in_the_rows_order(monkeypatch):
    """A round's held decisions answered by the checkpoint held and by each
    past self its game names, each in its own call, put back in the rows'
    order; a past self's draws seeded by its game and its count of them."""
    import numpy as np
    import torch

    import ygo_training.pool as pools

    asked = []

    def first_choices(network, arrays, rows, device, graphs=None):
        asked.append((network, np.flatnonzero(rows).tolist(), None))
        return torch.as_tensor(arrays["row"][rows] * 10 + 1)

    def drawn_choices(network, arrays, rows, device, seeds, temperature, graphs=None, firsts=None):
        asked.append((network, np.flatnonzero(rows).tolist(), list(seeds)))
        if firsts is not None:
            asked[-1] += (firsts.tolist(),)
        return torch.as_tensor(arrays["row"][rows] * 10 + network)

    monkeypatch.setattr(pools, "_first_choices", first_choices)
    monkeypatch.setattr(pools, "_drawn_choices", drawn_choices)
    games = [
        {"seed": 7, "past_self": 4},
        {"seed": 8},
        {"seed": 9, "past_self": 2},
        {"seed": 10, "past_self": 4},
        {"seed": 11, "past_self": 2},
    ]
    rows = np.array([True, True, False, True, True, True])
    games_by_row = [games[0], games[1], games[2], games[2], games[3], games[4]]
    keys = [70, 80, 90, 90, 100, 110]
    counts = {100: 3}
    answers = pools._held_answers(
        "held",
        Held({2: 2, 4: 4}),
        {"row": np.arange(6)},
        rows,
        games_by_row,
        keys,
        counts,
        "cpu",
    )
    assert answers.tolist() == [4, 11, 32, 44, 52]
    assert asked == [
        ("held", [1], None),
        (2, [3, 5], [pools.held_draw_seed(9, 0), pools.held_draw_seed(11, 0)]),
        (4, [0, 4], [pools.held_draw_seed(7, 0), pools.held_draw_seed(10, 3)]),
    ]
    assert counts == {100: 4, 90: 1, 110: 1, 70: 1}
    asked.clear()
    alone = pools._held_answers(
        "held", None, {"row": np.arange(6)}, np.array([True, False] * 3), [{}] * 6, keys, {}, "cpu"
    )
    assert alone.tolist() == [1, 21, 41] and asked == [("held", [0, 2, 4], None)]
    # At a temperature of 0 each past self answers at its first choice, in its own call, and
    # draws nothing: no duel's count of its draws moves.
    asked.clear()
    counts = {100: 3}
    first = pools._held_answers(
        "held",
        Held({2: 2, 4: 4}, temperature=0.0),
        {"row": np.arange(6)},
        rows,
        games_by_row,
        keys,
        counts,
        "cpu",
    )
    assert first.tolist() == [1, 11, 31, 41, 51]
    assert asked == [("held", [1], None), (2, [3, 5], None), (4, [0, 4], None)]
    assert counts == {100: 3}
    # In the play of a branched decision's answer (`branches`), at its place in the round, by the
    # seed given there, which is not counted; where the decision was aimed at, its first choice.
    for aimed, marks in ((False, ()), (True, ([True, False],))):
        asked.clear()
        counts = {}
        pools._held_answers(
            "held",
            Held({2: 2, 4: 4}),
            {"row": np.arange(6)},
            rows,
            games_by_row,
            keys,
            counts,
            "cpu",
            {3: 99},
            aimed,
        )
        assert (2, [3, 5], [99, pools.held_draw_seed(11, 0)], *marks) in asked
        assert counts == {110: 1, 70: 1, 100: 1}


class Held:
    """Past selves that are given networks: as `PastSelves` plays them."""

    def __init__(self, networks: dict, temperature: float = 1.0) -> None:
        self.networks = networks
        self.temperature = temperature

    def network(self, snapshot: int):
        return self.networks[snapshot]


OPPONENTS = ["monarch", "heroes", "burn", "gladiator", "lightsworn", "blackwing"]
GAMES = 6


def met(index: int) -> tuple[list[dict], int]:
    """A rollout's games: two against each of two past selves, two against the
    checkpoint held at its first choice."""
    seed = (40 + index) * 1024
    games = rollout_games(seed, 2, [OPPONENTS[(game + index) % 6] for game in range(GAMES)])
    selves_ = [2, 2, 4, 4, None, None]
    return [
        {**game, "other": "checkpoint", **({} if past is None else {"past_self": past})}
        for game, past in zip(games, selves_, strict=True)
    ], seed


def played(trajectory: dict) -> tuple:
    return (
        trajectory["episode_index"],
        trajectory["worker"],
        trajectory["winner"],
        trajectory["turns"],
        tuple(step["chosen"] for step in trajectory["steps"]),
    )


@pytest.fixture(scope="module")
def networks():
    import torch

    from ygo_training.model import PolicyValueNet

    torch.set_num_threads(2)
    made = []
    for seed in (45, 46, 47, 48):
        torch.manual_seed(seed)
        made.append(PolicyValueNet().eval())
    return made


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
def test_past_selves_draw_the_same_duels_in_flight_and_played_to_their_end(networks, monkeypatch):
    """Each past self draws by its duel's seed and its count of the held seat's
    decisions, so a duel in flight is the duel played to its end; a duel of the
    checkpoint held is answered at its first choice beside them; none of the
    held seats' decisions is a step."""
    from ygo_training.pool import DuelPool, Stream, sampled_games

    model, held, two, four = networks
    past = Held({2: two, 4: four})
    handed = []
    with DuelPool(ROOT, threads=2, slots=6, groups=2) as pool:
        stream = Stream(
            pool,
            "cpu",
            learner="blackwing",
            limit=4096,
            temperature=1.0,
            opponent=held,
            past_selves=past,
        )
        for index in range(2):
            trajectories, told = stream.play(model, met, index, 1, GAMES)
            handed.append(trajectories)
            assert told["held_decisions"] > 0
            stream.trained()
        assert not stream.drawn_by.keys() - set(stream.games)
    for trajectories in handed:
        for trajectory in trajectories:
            assert trajectory["steps"]
            assert {step["player"] for step in trajectory["steps"]} == {
                trajectory["learner_player"]
            }
    met_ = Counter(t.get("past_self") for ts in handed for t in ts)
    assert set(met_) <= {2, 4, None} and met_[2] + met_[4] > 0

    def alone(past_selves: Held) -> list[tuple]:
        duels = []
        for index in range(3):
            games, seed = met(index)
            with DuelPool(ROOT, threads=2, slots=6) as pool:
                trajectories, _ = sampled_games(
                    pool,
                    model,
                    "cpu",
                    learner="blackwing",
                    games=games,
                    limit=4096,
                    rollout_seed=seed,
                    temperature=1.0,
                    held=held,
                    past_selves=past_selves,
                )
            duels.extend(played(trajectory) for trajectory in trajectories)
        return duels

    ours = [played(trajectory) for trajectories in handed for trajectory in trajectories]
    drawn = alone(past)
    assert len(set(ours)) == len(ours) == 2 * GAMES
    assert sum(duel not in drawn for duel in ours) <= 2
    # Drawn at a temperature near nothing, a past self plays its first choice,
    # or a copy of it that lies alike and ties with it: nearly the duels of the
    # same network held at its first choice. Drawn at 1, fewer of them.
    first = []
    for index in range(3):
        games, seed = met(index)
        with DuelPool(ROOT, threads=2, slots=6) as pool:
            trajectories, _ = sampled_games(
                pool,
                model,
                "cpu",
                learner="blackwing",
                games=[{k: v for k, v in game.items() if k != "past_self"} for game in games],
                limit=4096,
                rollout_seed=seed,
                temperature=1.0,
                held=held,
            )
        first.extend(played(trajectory) for trajectory in trajectories)
    import torch

    import ygo_training.pool as pools

    drawn_at = pools._drawn_choices
    gaps = []

    def watched(network, arrays, rows, device, seeds, temperature, graphs=None, firsts=None):
        answers = drawn_at(network, arrays, rows, device, seeds, temperature, graphs, firsts)
        with torch.no_grad():
            logits, _ = pools._called(
                network, {name: array[rows] for name, array in arrays.items()}, device, graphs
            )
        gaps.extend((logits.max(-1).values - logits.gather(-1, answers[:, None])[:, 0]).tolist())
        return answers

    monkeypatch.setattr(pools, "_drawn_choices", watched)
    near = alone(Held({2: held, 4: held}, temperature=1e-6))
    assert len(gaps) > 100 and max(gaps) < 1e-6
    monkeypatch.setattr(pools, "_drawn_choices", drawn_at)
    drawn_at_one = alone(Held({2: held, 4: held}))
    alike = sum(a == b for a, b in zip(near, first, strict=True))
    assert alike > sum(a == b for a, b in zip(drawn_at_one, first, strict=True))
    # At a temperature of 0 a past self is the same network held at its first choice, duel for
    # duel.
    assert alone(Held({2: held, 4: held}, temperature=0.0)) == first


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
@pytest.mark.parametrize("in_flight", [0, 24], ids=["played-to-their-end", "in-flight"])
def test_an_update_of_a_run_with_past_selves(tmp_path, in_flight):
    """A run meets its past self once the learner surely kept it: in a share of
    its duels against itself, its own seat alone learned from, the update the
    same from one run to the next; its results against it are kept with the
    checkpoint and taken up again by a run that goes on."""
    import torch

    from ygo_training.checkpoints import save, value_fingerprint
    from ygo_training.model import PolicyValueNet
    from ygo_training.ppo_trainer import PpoTrainer

    torch.set_num_threads(2)
    learner = tmp_path / "learner"
    torch.manual_seed(5)
    network = PolicyValueNet()
    save(
        learner / "checkpoints" / "model-00001.pt",
        network,
        torch.optim.Adam(network.parameters()),
        2,
        {},
    )
    flight = (
        {"duels_in_flight": in_flight, "rollout_estimates": "kept", "pool_slots": 12}
        if in_flight
        else {"pool_slots": 6}
    )
    config = TrainerConfig(
        workers=3,
        duels=12,
        device="cpu",
        seed=33,
        learner_decks=["blackwing", "monarch"],
        opponent_decks=OPPONENTS[:2],
        self_play_duels=12,
        past_selves=str(learner),
        past_self_duels=4,
        past_self_every=2,
        past_self_first=2,
        ppo_epochs=1,
        minibatch=64,
        pool_threads=2,
        **flight,
    )
    with PpoTrainer(ROOT, config) as one, PpoTrainer(ROOT, config) as other:
        for trainer in (one, other):
            trainer.begin_past_selves(0, None)
            # The fifth update: the learner's second surely kept.
            trainer.set_training_schedule_index(4)
        ours, rolled = one.collect()
        theirs, _ = other.collect()
        assert [played(game) for game in ours] == [played(game) for game in theirs]
        seated = [game for game in ours if game.get("past_self") is not None]
        assert {game["past_self"] for game in seated} == {2}
        assert {game["other"] for game in seated} == {"checkpoint"}
        assert {game["other"] for game in ours if game not in seated} == {"self"}
        if not in_flight:
            assert len(seated) == 4 and rolled["past_self_dealt"] == [2.0]
        else:
            assert rolled["past_self_dealt"] == [2.0, 2.0]
        assert rolled["past_self_duels"] == float(len(seated)) and rolled["held_decisions"] > 0
        assert rolled["past_self_snapshots"] == 1.0
        for game in seated:
            assert {step["player"] for step in game["steps"]} == {game["learner_player"]}
        first = measured(one.train_update())
        assert measured(other.train_update()) == first
        assert value_fingerprint(one.model.state_dict()) == value_fingerprint(
            other.model.state_dict()
        )
        assert one.past_selves.rates and one.past_selves.rates == other.past_selves.rates
        checkpoint = tmp_path / "run" / "checkpoints" / "model-00005.pt"
        one.save_checkpoint(checkpoint, 6, {})
        described = json.loads(Path(f"{checkpoint}.json").read_text())
        assert described["past_selves"] == one.past_selves.state()
    with PpoTrainer(ROOT, config) as again:
        again.begin_past_selves(0, checkpoint)
        assert again.past_selves.rates == {
            int(snapshot): tuple(kept) for snapshot, kept in described["past_selves"].items()
        }


def measured(metrics: dict) -> dict:
    """What an update reports, but for how long it took."""
    return {name: value for name, value in metrics.items() if "second" not in name}

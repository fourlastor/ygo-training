"""The other decks' champions in the held seat of a champion's duels
(`ygo_training/deck_champions.py`): what the file that names them holds, which
duels meet which of them, what a run refuses, that all of them asked at once
answer as each does alone, and the duels they play."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ygo_training.config import TrainerConfig
from ygo_training.deck_champions import DeckChampions, read
from ygo_training.environment import library_path
from ygo_training.schedules import rollout_games
from ygo_training.stacked import _each

ROOT = Path(__file__).resolve().parents[1]
NAMED = [
    {"checkpoint": "monarch.pt", "plays": ["monarch", "heroes"]},
    {"checkpoint": "burn.pt", "plays": ["burn"]},
]
# How the networks of gen 3 read their input and score their answers.
READS = {
    "board_representation": "mean-pool",
    "member_values": "levels",
    "effect_index": "kinds",
    "answer_layers": 1,
}


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


built = pytest.mark.skipif(
    not _built(), reason="the environment is not built: cargo build --release"
)


def written(folder: Path, named: list) -> Path:
    file = folder / "champions.json"
    file.write_text(json.dumps(named))
    return file


def network(seed: int, view: str = "shown", **more):
    """A network of gen 3's shape, a row for each card, its weights drawn by ``seed``."""
    import torch

    from ygo_training.model import CardRowEmbedding, PolicyValueNet

    torch.manual_seed(seed)
    made = PolicyValueNet(**READS, **more, seat_view=view)
    codes = torch.cat((torch.zeros(1, dtype=torch.int64), torch.arange(1_000, 9_000, 7)))
    made.card_identity = CardRowEmbedding.of_halves(made.card_identity, codes)
    with torch.no_grad():
        made.card_identity.table.weight[:-1] += torch.randn(len(codes), made.embedding_dim)
    return made.eval()


def test_a_file_names_each_champion_and_the_decks_it_plays(tmp_path):
    assert read(written(tmp_path, NAMED)) == NAMED
    for wrong in (
        [],
        ["a.pt"],
        [{"checkpoint": "a.pt"}],
        [{"checkpoint": "a.pt", "plays": "burn"}],
        [{"checkpoint": "a.pt", "plays": []}],
        [{**NAMED[1], "against": "cyber"}],
    ):
        with pytest.raises(ValueError, match="champion"):
            read(written(tmp_path, wrong))
    with pytest.raises(ValueError, match="burn is given to burn.pt and to other.pt"):
        read(written(tmp_path, [*NAMED, {"checkpoint": "other.pt", "plays": ["burn"]}]))


def test_a_champion_sits_where_the_held_seat_has_a_deck_of_its_own():
    """And nothing else of any duel changes, nor any duel whose other seat is not held."""
    decks = ["monarch", "heroes", "burn", "cyber"] * 6
    others = ["checkpoint"] * 16 + ["self"] * 4 + ["pilot"] * 4
    games = rollout_games(2048, 3, decks, ["blackwing"] * 24, others)
    champions = DeckChampions(NAMED, decks={"blackwing", "monarch", "heroes", "burn", "cyber"})
    seated = champions.seated(games, 2048, 5)
    assert [{k: v for k, v in game.items() if k != "past_self"} for game in seated] == games
    whose = {"monarch": 0, "heroes": 0, "burn": 1}
    for game in seated:
        expected = whose.get(game["opponent"]) if game["other"] == "checkpoint" else None
        assert game.get("past_self") == expected
    assert Counter(game.get("past_self") for game in seated) == {0: 8, 1: 4, None: 12}
    # A deck the run does not deal has no champion to be loaded for it.
    assert DeckChampions(NAMED, decks={"burn"}).owner == {"burn": 1}


def test_an_update_tells_the_learners_results_against_champions_and_the_held():
    def ended(place: int | None, winner: int, terminal: bool = True, other="checkpoint") -> dict:
        met = {} if place is None else {"past_self": place}
        return {
            **met,
            "other": other,
            "winner": winner,
            "learner_player": 1,
            "terminal": terminal,
        }

    played = [ended(0, 1), ended(1, 0), ended(1, 1, False), ended(None, 1), ended(None, 0)]
    told = DeckChampions(NAMED, decks={"burn"}).metrics([*played, ended(None, 1, other="self")], 3)
    assert told == {
        "champion_duels": 3.0,
        "champion_ended": 2.0,
        "champion_won": 1.0,
        "held_duels": 2.0,
        "held_ended": 2.0,
        "held_won": 1.0,
    }


def test_a_run_refuses_champions_that_cannot_sit_there(tmp_path):
    shared = {
        "workers": 2,
        "duels": 8,
        "seed": 3,
        "self_play_duels": 8,
        "pool_threads": 1,
        "learner_decks": ["blackwing", "cyber", "monarch"],
        "opponent_decks": ["monarch"],
    }
    held = {"self_play_held": True, "opponent_checkpoint": "held.pt"}
    file = str(written(tmp_path, NAMED[:1]))
    TrainerConfig(deck_champions=file, **held, **shared)
    with pytest.raises(ValueError, match="they need self_play_held"):
        TrainerConfig(deck_champions=file, **shared)
    with pytest.raises(ValueError, match="names none of the decks that burn.pt plays"):
        TrainerConfig(deck_champions=str(written(tmp_path, NAMED)), **held, **shared)


def test_a_champion_of_another_view_is_refused(tmp_path):
    import torch

    from ygo_training.checkpoints import save

    made = network(1)
    path = tmp_path / "champion.pt"
    save(path, made, torch.optim.Adam(made.parameters()), 2, {})
    named = [{"checkpoint": str(path), "plays": ["burn"]}]
    before = torch.get_rng_state()
    DeckChampions(named, decks={"burn"}).load()
    assert torch.equal(torch.get_rng_state(), before)
    with pytest.raises(ValueError, match="trained on the view `shown`"):
        DeckChampions(named, decks={"burn"}, seat_view="full").load()


def test_a_place_holds_as_many_decisions_as_cost_the_least():
    assert _each([1] * 100) == 1
    assert _each([8] * 5) == 8
    # One network asked far more than the others is taken again for the rest.
    assert _each([30] + [3] * 40) == 3
    assert _each([7]) == 7


@built
def test_networks_shown_all_a_player_can_tell_are_spread_out_too():
    import torch

    from tests.test_full_view import CHANGES, library, telling
    from ygo_training.stacked import Stacked

    arrays = library().batch([telling(**changed) for changed in CHANGES.values()])
    given = {name: torch.from_numpy(array) for name, array in arrays.items()}
    networks = {
        place: network(place + 1, "full", embedding_dim=16, hidden_dim=32) for place in range(3)
    }
    with torch.no_grad():
        for made in networks.values():
            # What a network is told besides begins at 0: drawn, it reaches the answers.
            for weight in made.parameters():
                if not weight.any():
                    weight.normal_(std=0.1)
    count = len(given["action_mask"])
    champions = np.array([2, 0, 2, 2, 1, 2] * count)[:count]
    with torch.no_grad():
        ours = Stacked(networks, "cpu", spread=True).answer(arrays, champions)
        for place, made in networks.items():
            own = made(given)[0]
            mine = torch.from_numpy(champions == place)
            finite = torch.isfinite(own[mine])
            assert torch.allclose(ours[mine][finite], own[mine][finite], atol=1e-4)


@pytest.mark.integration
@built
def test_networks_spread_out_answer_as_each_does_alone():
    """Whichever of them are asked, and however often."""
    import torch

    from ygo_training.pool import DuelPool, taught_games
    from ygo_training.stacked import Stacked

    torch.set_num_threads(2)
    networks = {place: network(place + 1) for place in range(5)}
    games = rollout_games(11 * 1024, 3, ["monarch", "heroes", "burn", "lightsworn"])
    with DuelPool(ROOT, threads=1, slots=1) as pool:
        trajectories, _ = taught_games(
            pool,
            {"blackwing": networks[0]},
            "cpu",
            learner="blackwing",
            games=games,
            limit=4096,
        )
        rows = [step["row"] for trajectory in trajectories for step in trajectory["steps"]][:60]
        arrays = pool.batch(rows)
    stacked = Stacked(networks, "cpu", spread=True)
    with pytest.raises(ValueError, match="no fixed sizes"):
        Stacked(networks, "cpu", spread=True, largest=8)
    drawn = np.random.default_rng(3)
    asked = (
        np.arange(len(rows)) % 5,
        np.full(len(rows), 3),
        np.sort(drawn.choice([1, 4], len(rows), p=[0.05, 0.95])),
        drawn.choice(5, len(rows), p=[0.8, 0.05, 0.05, 0.05, 0.05]),
    )
    for champions in asked:
        ours = stacked.answer(arrays, champions)
        for place in np.unique(champions):
            mine = np.flatnonzero(champions == place)
            given = {name: torch.from_numpy(array[mine]) for name, array in arrays.items()}
            with torch.no_grad():
                own = networks[int(place)](given)[0]
            finite = torch.isfinite(own)
            assert torch.equal(torch.isfinite(ours[torch.from_numpy(mine)]), finite)
            assert torch.allclose(ours[torch.from_numpy(mine)][finite], own[finite], atol=1e-4)
            # The networks are far enough apart for another's answers to be told.
            other = networks[(int(place) + 1) % 5](given)[0]
            assert not torch.allclose(other[finite], own[finite], atol=1e-2)
    with pytest.raises(ValueError, match="No network stacked plays 9"):
        stacked.answer(arrays, np.full(len(rows), 9))


def played(trajectory: dict) -> tuple:
    return (
        trajectory["episode_index"],
        trajectory["learner_deck"],
        trajectory["opponent_deck"],
        trajectory["winner"],
        trajectory["turns"],
        tuple(step["chosen"] for step in trajectory["steps"]),
    )


@pytest.mark.integration
@built
@pytest.mark.parametrize("in_flight", [0, 24], ids=["played-to-their-end", "in-flight"])
def test_an_update_of_a_run_that_meets_champions(tmp_path, in_flight):
    """Each duel whose other seat has a champion's deck is played as it is with
    that champion held for every deck, the others as with the network held."""
    import torch

    from ygo_training.checkpoints import save
    from ygo_training.ppo_trainer import PpoTrainer

    torch.set_num_threads(2)
    paths = {}
    for seed, name in ((5, "held"), (6, "first"), (7, "second")):
        made = network(seed)
        paths[name] = str(tmp_path / f"{name}.pt")
        save(Path(paths[name]), made, torch.optim.Adam(made.parameters()), 2, {})
    file = written(
        tmp_path,
        [
            {"checkpoint": paths["first"], "plays": ["monarch", "burn"]},
            {"checkpoint": paths["second"], "plays": ["heroes"]},
        ],
    )
    flight = (
        {"duels_in_flight": in_flight, "rollout_estimates": "kept", "pool_slots": 12}
        if in_flight
        else {"pool_slots": 6}
    )
    shared = {
        "workers": 3,
        "duels": 12,
        "device": "cpu",
        "seed": 33,
        "learner_decks": ["blackwing", "monarch", "heroes", "burn"],
        "opponent_decks": ["monarch", "heroes"],
        "self_play_duels": 12,
        "self_play_held": True,
        "ppo_epochs": 1,
        "minibatch": 64,
        "pool_threads": 2,
        **flight,
    }

    with PpoTrainer(
        ROOT,
        TrainerConfig(opponent_checkpoint=paths["held"], deck_champions=str(file), **shared),
    ) as trainer:
        ours, told = trainer.collect()
        trainer.train_update()
    alone = {}
    for name, path in paths.items():
        with PpoTrainer(ROOT, TrainerConfig(opponent_checkpoint=path, **shared)) as trainer:
            # In flight the first duels to end are others: two updates' hold them all.
            updates = [trainer.collect()[0] for _ in range(2 if in_flight else 1)]
        alone[name] = {played(game) for games in updates for game in games}
    whose = {"monarch": "first", "burn": "first", "heroes": "second", "blackwing": "held"}
    places = {"first": 0, "second": 1, "held": None}
    met = Counter()
    for game in ours:
        sits = whose[game["opponent_deck"]]
        assert game["other"] == "checkpoint" and game.get("past_self") == places[sits]
        assert {step["player"] for step in game["steps"]} == {game["learner_player"]}
        met[sits] += 1
        assert played(game) in alone[sits]
    assert len(met) == 3
    assert told["champion_duels"] == float(met["first"] + met["second"])
    assert told["held_duels"] == float(met["held"]) and told["held_decisions"] > 0

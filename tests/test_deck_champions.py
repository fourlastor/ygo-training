"""The other decks' champions in the held seat of a champion's duels
(`ygo_training/deck_champions.py`): what the file that names them holds, which
duels meet which of them, what a run refuses, that all of them asked at once
answer as each does alone, the duels they play, and the same seats in a measure."""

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


def test_champions_met_in_groups_all_have_their_turn():
    """Each of a ring's updates deals its group's decks alone, as many duels to each champion,
    and all of them once before any again; a deck without a champion is left as it was dealt."""
    named = [{"checkpoint": f"{n}.pt", "plays": [f"deck-{n}", f"other-{n}"]} for n in range(10)]
    dealt = {deck for one in named for deck in one["plays"]} | {"cyber", "blackwing"}
    decks = [deck for one in named for deck in one["plays"]] * 2 + ["cyber"] * 8
    others = ["checkpoint"] * 44 + ["self"] * 4
    games = rollout_games(2048, 3, decks, ["blackwing"] * 48, others)
    ring = [DeckChampions(named, decks=dealt, met=3, of=2, ring_place=place) for place in range(2)]
    rounds = []
    for update in range(1, 5):
        for run, champions in enumerate(ring):
            seated = champions.seated(games, 2048 * update + run, update)
            met = Counter(game.get("past_self") for game in seated)
            group = champions.group(2 * (update - 1) + run)
            assert set(met) == {None, *group} and len(group) in (2, 3)
            assert met.pop(None) == 8
            assert max(met.values()) - min(met.values()) <= 1
            for game, was in zip(seated, games, strict=True):
                if game.get("past_self") is None:
                    assert game == was
                else:
                    assert game["opponent"] in named[game["past_self"]]["plays"]
                    kept = {k: v for k, v in game.items() if k not in ("past_self", "opponent")}
                    assert kept == {k: v for k, v in was.items() if k != "opponent"}
            rounds.append(sorted(met))
    for start in (0, 4):
        assert sorted(place for met in rounds[start : start + 4] for place in met) == [*range(10)]
    assert rounds[:4] != rounds[4:]
    # As many as there are, or more: no groups.
    for count in (0, 10, 12):
        every = DeckChampions(named, decks=dealt, met=count)
        assert not every.met and every.group(3) == list(range(10))


@built
@pytest.mark.parametrize("met", [1, 2])
def test_champions_brought_to_the_card_in_turns_answer_as_each_does_alone(tmp_path, met):
    """Also where a round asks more of them than the card has places for."""
    import torch

    from tests.test_full_view import CHANGES, library, telling
    from ygo_training.checkpoints import save

    arrays = library().batch([telling(**changed) for changed in CHANGES.values()])
    count = len(arrays["action_mask"])
    arrays = {name: np.concatenate([array] * 4) for name, array in arrays.items()}
    given = {name: torch.from_numpy(array) for name, array in arrays.items()}
    named, own = [], {}
    for place in range(8):
        made = network(place + 1, "full", embedding_dim=16, hidden_dim=32)
        with torch.no_grad():
            for weight in made.parameters():
                weight.normal_(std=0.5)
        path = tmp_path / f"{place}.pt"
        save(path, made, torch.optim.Adam(made.parameters()), 2, {})
        named.append({"checkpoint": str(path), "plays": [f"deck-{place}"]})
        with torch.no_grad():
            own[place] = made(given)[0].argmax(-1)
    # Far enough apart for another's answers to be told.
    assert len({tuple(chosen.tolist()) for chosen in own.values()}) == 8
    champions = DeckChampions(
        named, decks={f"deck-{place}" for place in range(8)}, seat_view="full", met=met
    )
    drawn = np.random.default_rng(3)
    for asked in ([5], [6, 7], [0, 5], list(range(8)), [3], [1, 2, 3, 4, 5]):
        which = drawn.choice(asked, 4 * count)
        chosen = champions.first_choices(arrays, which)
        assert len(champions.stacked.place) == 3 * met
        expected = [int(own[place][row]) for row, place in enumerate(which.tolist())]
        assert chosen.tolist() == expected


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
    with pytest.raises(ValueError, match="champions_met is a count of deck_champions"):
        TrainerConfig(champions_met=4, **held, **shared)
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


def test_a_champion_kept_to_some_cards_is_told_by_its_whole_checkpoint(tmp_path):
    import torch

    from ygo_training.card_rows import CardRows
    from ygo_training.checkpoints import save, value_fingerprint

    made = network(1)
    path = tmp_path / "champion.pt"
    save(path, made, torch.optim.Adam(made.parameters()), 2, {})
    named = [{"checkpoint": str(path), "plays": ["burn"]}]
    champions = DeckChampions(named, decks={"burn"}, keep=CardRows.of_codes([1, 2, 3]))
    champions.load()
    assert champions.described[0]["fingerprint"] == value_fingerprint(made.state_dict())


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


@pytest.mark.integration
@built
def test_a_run_meets_its_champions_in_groups(tmp_path):
    """One of two an update, with a deck of its own, its duels in flight going on against it."""
    import torch

    from ygo_training.checkpoints import save
    from ygo_training.ppo_trainer import PpoTrainer

    torch.set_num_threads(2)
    paths = []
    for seed in (5, 6, 7):
        made = network(seed)
        paths.append(str(tmp_path / f"{seed}.pt"))
        save(Path(paths[-1]), made, torch.optim.Adam(made.parameters()), 2, {})
    plays = [["monarch", "burn"], ["heroes"]]
    file = written(
        tmp_path,
        [
            {"checkpoint": path, "plays": decks}
            for path, decks in zip(paths[1:], plays, strict=True)
        ],
    )
    config = TrainerConfig(
        opponent_checkpoint=paths[0],
        deck_champions=str(file),
        champions_met=1,
        workers=3,
        duels=8,
        device="cpu",
        seed=33,
        learner_decks=["blackwing", "monarch", "heroes", "burn"],
        opponent_decks=["monarch", "heroes"],
        self_play_duels=8,
        self_play_held=True,
        ppo_epochs=1,
        minibatch=64,
        pool_threads=2,
        duels_in_flight=16,
        rollout_estimates="kept",
        pool_slots=8,
    )
    met = Counter()
    with PpoTrainer(ROOT, config) as trainer:
        for _ in range(4):
            games, told = trainer.collect()
            assert told["champion_duels"] + told["held_duels"] == float(len(games))
            for game in games:
                place = game.get("past_self")
                met[place] += 1
                if place is None:
                    assert game["opponent_deck"] == "blackwing"
                else:
                    assert game["opponent_deck"] in plays[place]
    assert met[0] and met[1]


def asking(*asked: str) -> None:
    """`evaluate-suite` with ``asked``, as the command line gives it."""
    from ygo_training.__main__ import evaluate_suite_checkpoints
    from ygo_training.cli_parser import build_parser

    commands = ("train", "status", "evaluate-suite", "edopro", "edopro-review", "rules")
    parser = build_parser(
        handlers=dict.fromkeys(commands, evaluate_suite_checkpoints), default_learner="burn"
    )
    evaluate_suite_checkpoints(parser.parse_args(["evaluate-suite", *asked]))


def test_a_measure_refuses_champions_without_a_network_for_the_other_decks(tmp_path):
    suite = tmp_path / "suite.json"
    case = {"name": "a", "learner": "burn", "opponent": "monarch", "games": 2}
    suite.write_text(
        json.dumps(
            {"name": "s", "primary": "a", "cases": [{**case, "opponent_policy": "checkpoint"}]}
        )
    )
    asked = ["a.pt", "--suite", str(suite), "--opponent-champions", "c.json"]
    for more in ([], ["--opponent-checkpoint", "b.pt", "--opponent-temperature", "1"]):
        with pytest.raises(ValueError, match="sit in the place of --opponent-checkpoint"):
            asking(*asked, *more)


@pytest.mark.integration
@built
@pytest.mark.parametrize("older", [False, True], ids=["a-row-a-card", "halves"])
def test_a_measure_against_each_decks_own_champion(tmp_path, capsys, older):
    """Each game is the one that deck's champion plays when it is held for
    every deck; the network held plays the decks that have none. The champions
    may be shown another view than the network that is measured, and be of the
    generations whose cards share their rows."""
    import torch

    from ygo_training.checkpoints import save
    from ygo_training.model import PolicyValueNet

    torch.set_num_threads(2)
    views = {"measured": "shown", "held": "shown", "first": "full", "second": "full"}
    paths = {}
    for seed, (name, view) in enumerate(views.items()):
        made = network(seed, view)
        if older and name in ("first", "second"):
            torch.manual_seed(seed)
            made = PolicyValueNet(seat_view=view)
        paths[name] = str(tmp_path / f"{name}.pt")
        save(Path(paths[name]), made, torch.optim.Adam(made.parameters()), 2, {})
    whose = {"monarch": "first", "burn": "first", "heroes": "second", "cyber": "held"}
    cases = [
        {
            "name": deck,
            "learner": "blackwing",
            "opponent": deck,
            "opponent_policy": "checkpoint",
            "games": 2,
        }
        for deck in whose
    ]
    # A champion's decks beside the others' in one case, and a deck no game deals.
    mixed = {**cases[0], "name": "mixed", "opponent": "monarch,heroes,cyber"}
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"name": "s", "primary": "monarch", "cases": [*cases, mixed]}))
    champions = written(
        tmp_path,
        [
            {"checkpoint": paths["first"], "plays": ["monarch", "burn", "gladiator"]},
            {"checkpoint": paths["second"], "plays": ["heroes"]},
            {"checkpoint": "never-read.pt", "plays": ["crystal"]},
        ],
    )

    def measured(held: str, *more: str) -> dict:
        out = tmp_path / "out.json"
        asked = [paths["measured"], "--suite", str(suite), "--device", "cpu"]
        asked += ["--workers", "2", "--pool-threads", "2", "--pool-slots", "8", "--together"]
        asked += ["--opponent-checkpoint", paths[held], "--output", str(out), *more]
        asking(*asked)
        capsys.readouterr()
        return json.loads(out.read_text())

    ours = measured("held", "--opponent-champions", str(champions))
    alone = {name: measured(name) for name in ("held", "first", "second")}

    def told(result: dict, case: str) -> dict:
        found = result["records"][0]["evaluation_suite"][case]
        return {name: value for name, value in found.items() if "seconds" not in name}

    for deck, name in whose.items():
        assert told(ours, deck) == told(alone[name], deck)
        assert told(ours, deck)["games"] == 2
    assert any(told(alone["held"], deck) != told(ours, deck) for deck in ("monarch", "burn"))
    assert told(ours, "mixed")["games"] == 6
    met = ours["opponent_champions"]
    assert [one["plays"] for one in met["met"]] == [["monarch", "burn"], ["heroes"]]
    assert [one["path"] for one in met["met"]] == [paths["first"], paths["second"]]
    assert met["without"] == ["cyber"] and ours["opponent_checkpoint"]["path"] == paths["held"]
    assert "opponent_champions" not in alone["held"]

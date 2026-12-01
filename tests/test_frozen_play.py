"""A distillation's duels played by the networks their decisions are held to
(`ygo_training/frozen_play.py`, `train --frozen-play`): which network answers a
seat, the student's chances kept beside the answer played; through the pool,
games played to their end and duels kept in flight, that unset it plays as
before, and set each answer played is the held-to network's first choice or its
draw by the decision's own seed, the student's chance of it and its value kept."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ygo_training.config import TrainerConfig
from ygo_training.environment import library_path
from ygo_training.frozen_play import FrozenPlay, kept_chances

ROOT = Path(__file__).resolve().parents[1]

OPPONENTS = ["monarch", "heroes", "burn", "gladiator", "lightsworn", "blackwing"]
GAMES = 6
# Answers whose scores, or a draw whose uniform, lie this near another's are
# near ties: a batch of other decisions can move them by their last digits.
TIE = 1e-4


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


def stand_ins() -> FrozenPlay:
    reference, second, taught, other = (torch.nn.Linear(1, 1) for _ in range(4))
    return FrozenPlay.of(
        "first",
        reference,
        ["blackwing", "monarch", "heroes", "burn"],
        second=second,
        second_decks=["heroes", "burn"],
        teachers=[taught, other],
        teacher_decks=[["blackwing"], ["burn"]],
    )


def test_a_seat_is_held_to_its_decks_teacher_and_else_to_the_duels_network():
    frozen = stand_ins()
    # The learner's seat (player 1) plays blackwing, taught by the first teacher; the
    # other seat plays monarch, held to the reference the duel is held to.
    assert frozen.held_to("blackwing", "monarch", 1, 1) == 2
    assert frozen.held_to("blackwing", "monarch", 1, 0) == 0
    # Between two of the second's decks, a seat no teacher teaches is held to the second.
    assert frozen.held_to("heroes", "burn", 0, 0) == 1
    assert frozen.held_to("heroes", "burn", 0, 1) == 3
    # A duel with a deck the run does not distil is played by the student.
    assert frozen.held_to("blackwing", "gladiator", 0, 0) is None
    assert frozen.network(0) is frozen.reference and frozen.network(3) is frozen.teachers[1]


def test_a_rounds_decisions_are_grouped_by_the_network_they_are_held_to():
    frozen = stand_ins()
    games = [
        {"learner": "blackwing", "opponent": "monarch", "learner_player": 0},
        {"learner": "blackwing", "opponent": "gladiator", "learner_player": 0},
        {"opponent": "monarch", "learner_player": 1},
    ]
    groups = frozen.groups(games, [0, 0, 0], "blackwing")
    assert {index: rows.tolist() for index, rows in groups.items()} == {0: [2], 2: [0]}


def test_an_answer_played_keeps_the_students_chance_of_it():
    drawn = torch.tensor([0, 1, 2])
    log_probs = torch.tensor([-0.1, -0.2, -0.3])
    scores = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, -1.0]])
    kept_chances(drawn, log_probs, scores, np.array([2, 0]), torch.tensor([1, 0]), 1.0)
    assert drawn.tolist() == [0, 1, 1]
    assert log_probs[1].item() == pytest.approx(-0.2)
    assert log_probs[2].item() == pytest.approx(torch.log_softmax(scores[0], -1)[1].item())
    assert log_probs[0].item() == pytest.approx(torch.log_softmax(scores[1], -1)[0].item())


def test_frozen_play_needs_a_distillation_and_no_floor():
    with pytest.raises(ValueError, match="distill_reference"):
        TrainerConfig(workers=2, duels=2, device="cpu", seed=45, frozen_play="first")
    with pytest.raises(ValueError, match="frozen_play must be one of"):
        TrainerConfig(workers=2, duels=2, device="cpu", seed=45, frozen_play="greedy")


@pytest.fixture(scope="module")
def networks():
    from ygo_training.model import PolicyValueNet

    torch.set_num_threads(2)
    made = []
    for seed in (45, 46, 47):
        torch.manual_seed(seed)
        made.append(PolicyValueNet().eval())
    return made


def block(index: int) -> tuple[list[dict], int]:
    """Six games against itself, blackwing in the learner's seat."""
    from ygo_training.schedules import rollout_games

    seed = (40 + index) * 1024
    opponents = [OPPONENTS[(game + index) % 6] for game in range(GAMES)]
    return rollout_games(seed, 2, opponents, others=["self"] * GAMES), seed


def frozen_of(networks, how: str) -> FrozenPlay:
    _, reference, teacher = networks
    return FrozenPlay.of(
        how, reference, OPPONENTS, teachers=[teacher], teacher_decks=[["blackwing"]]
    )


def steps_of(trajectories: list[dict]) -> list[tuple]:
    return [
        (step["chosen"], step["player"], round(step["log_prob"], 5), round(step["value"], 5))
        for trajectory in trajectories
        for step in trajectory["steps"]
    ]


def checked(pool, trajectories: list[dict], frozen: FrozenPlay, student, seed: int | None) -> int:
    """That each step's answer is its held-to network's (its first choice, or its
    draw by the decision's own seed where ``seed`` is the rollout's), and its
    chance and value the student's: how many steps were checked."""
    from ygo_training import apart
    from ygo_training.inference import _sample_with_seeds, _seed_uniform
    from ygo_training.schedules import duel_sample_seed

    told = 0
    for trajectory in trajectories:
        steps = trajectory["steps"]
        arrays = pool.batch([step["row"] for step in steps])
        with torch.no_grad():
            scores, values = apart.answered(student, arrays, "cpu")
        for place, step in enumerate(steps):
            index = frozen.held_to(
                trajectory["learner_deck"],
                trajectory["opponent_deck"],
                trajectory["learner_player"],
                step["player"],
            )
            assert index is not None
            one = {name: array[place : place + 1] for name, array in arrays.items()}
            with torch.no_grad():
                theirs, _ = apart.answered(frozen.network(index), one, "cpu")
            row = theirs[0]
            offered = int(one["action_mask"].sum())
            if frozen.how == "first":
                # Copies of a card that lie alike score the same but for the last
                # digits their batch gives them: which of them is first is the batch's.
                top = torch.topk(row[:offered], min(2, offered)).values
                if offered > 1 and float(top[0] - top[1]) < TIE:
                    continue
                expected = int(row.argmax())
            else:
                assert seed is not None
                drawn_seed = duel_sample_seed(seed, trajectory["episode_index"], place)
                uniform = _seed_uniform(drawn_seed)
                gaps = (torch.softmax(row, -1).cumsum(-1) - uniform).abs()
                if float(gaps.min()) < TIE:
                    continue
                expected = int(_sample_with_seeds(theirs, [drawn_seed], 1.0)[0])
            assert step["chosen"] == expected
            kept = torch.log_softmax(scores[place], -1)[step["chosen"]]
            assert step["log_prob"] == pytest.approx(float(kept), abs=TIE)
            assert step["value"] == pytest.approx(float(values[place]), abs=TIE)
            told += 1
    return told


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
@pytest.mark.parametrize("how", ["first", "drawn"])
def test_games_played_to_their_end_are_played_by_the_held_to_networks(networks, how):
    from ygo_training.pool import DuelPool, sampled_games

    student = networks[0]
    games, seed = block(0)

    def played(**settings):
        with DuelPool(ROOT, threads=3, slots=4) as pool:
            trajectories, asked = sampled_games(
                pool,
                student,
                "cpu",
                learner="blackwing",
                games=games,
                limit=4096,
                rollout_seed=seed,
                temperature=1.0,
                **settings,
            )
            told = (
                checked(pool, trajectories, settings["frozen"], student, seed)
                if settings.get("frozen")
                else 0
            )
        return trajectories, asked, told

    before, asked_before, _ = played()
    unset, asked_unset, _ = played(frozen=None)
    assert steps_of(unset) == steps_of(before)
    assert "frozen_played" not in asked_before and "frozen_played" not in asked_unset
    frozen = frozen_of(networks, how)
    trajectories, asked, told = played(frozen=frozen)
    every = sum(len(trajectory["steps"]) for trajectory in trajectories)
    assert asked["frozen_played"] == every
    # Near ties aside, every answer was checked; the teachers' play is not the student's.
    assert told > 0.95 * every
    assert steps_of(trajectories) != steps_of(before)


@pytest.mark.integration
@pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release")
def test_duels_in_flight_are_played_by_the_held_to_networks(networks):
    from ygo_training.pool import DuelPool, Stream

    student = networks[0]

    def streamed(frozen, check: bool):
        handed, asked, told = [], [], 0
        with DuelPool(ROOT, threads=2, slots=6, groups=2) as pool:
            settings = {} if frozen == "unset" else {"frozen": frozen}
            stream = Stream(
                pool, "cpu", learner="blackwing", limit=4096, temperature=1.0, **settings
            )
            for index in range(2):
                trajectories, said = stream.play(student, block, index, 1, GAMES)
                if check:
                    told += checked(pool, trajectories, frozen, student, None)
                handed.append(trajectories)
                asked.append(said)
                stream.trained()
        return handed, asked, told

    before, _, _ = streamed("unset", False)
    unset, _, _ = streamed(None, False)
    assert [steps_of(update) for update in unset] == [steps_of(update) for update in before]
    frozen = frozen_of(networks, "first")
    handed, asked, told = streamed(frozen, True)
    every = sum(len(trajectory["steps"]) for update in handed for trajectory in update)
    assert sum(said["frozen_played"] for said in asked) >= every
    assert told > 0.95 * every


class _Placed:
    """A parameter that tells where its network is: a module's move changes its
    parameters in place, so one read before a move reads the new place after it."""

    def __init__(self, network: _Moved) -> None:
        self.network = network

    @property
    def device(self) -> torch.device:
        return self.network.where


class _Moved:
    """A network that tells where it is moved, on a machine with no card."""

    def __init__(self, where: str) -> None:
        self.where = torch.device(where)
        self.moves: list[torch.device] = []

    def parameters(self):
        yield _Placed(self)

    def to(self, device: str | torch.device) -> _Moved:
        self.where = torch.device(device)
        self.moves.append(self.where)
        return self


def test_a_network_is_given_back_where_it_was_before_it_moved():
    """Both the duels' frozen networks (`pool.py`) and an update's
    (`optimization.PpoOptimizer._frozen_answers`) bring them to the card by
    `on_card`: one read where it was after moving it gave it back to the card."""
    from ygo_training import optimization
    from ygo_training.frozen_play import on_card

    assert optimization.on_card is on_card
    kept = _Moved("cpu")
    with on_card(kept, "cuda"):
        assert kept.where == torch.device("cuda")
    assert kept.moves == [torch.device("cuda"), torch.device("cpu")]
    resident = _Moved("cuda")
    with on_card(resident, "cuda"):
        assert resident.where == torch.device("cuda")
    assert resident.moves == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="a network is brought to a card")
def test_a_network_kept_off_the_card_is_given_back_after_it_answers():
    from ygo_training.frozen_play import on_card

    network = torch.nn.Linear(4, 4)
    with on_card(network, "cuda"):
        assert next(network.parameters()).device.type == "cuda"
    assert next(network.parameters()).device.type == "cpu"

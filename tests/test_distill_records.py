"""A distillation's duels recorded by the networks their decisions are held to and played
again from the record (`ygo_training/distill_records.py`, `train --distill-record`), duels
kept in flight as a run keeps them: each the recorded duel, decision by decision, ended
with its digest; the student's chances and values its own; each decision holding the
scores its network gives it; and a record that is not the duels' stops the play."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_frozen_play import GAMES, OPPONENTS, TIE, _built, block, frozen_of
from ygo_training.distill_records import JOINED, DistillRecord, RecordedPlay, RecordError

ROOT = Path(__file__).resolve().parents[1]
UPDATES = 2

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release"),
]


@pytest.fixture(scope="module")
def networks():
    """The student, the reference and blackwing's teacher, as `test_frozen_play`'s."""
    from ygo_training.model import PolicyValueNet

    torch.set_num_threads(2)
    made = []
    for seed in (45, 46, 47):
        torch.manual_seed(seed)
        made.append(PolicyValueNet().eval())
    return made


def joined(folder: Path, games: list[dict], trajectories: list[dict]) -> None:
    """The games recorded, as `tools/distill_record.py join` puts them together."""
    out = folder / JOINED
    out.mkdir(parents=True)
    answers, widths, scores = [], [], []
    starts, score_starts = [], []
    for trajectory in trajectories:
        starts.append(len(answers))
        score_starts.append(sum(widths))
        for step in trajectory["steps"]:
            answers.append(int(step["chosen"]))
            widths.append(len(step["scores"]))
            scores.extend(float(score) for score in step["scores"])
    seeds = np.asarray([game["seed"] for game in games], dtype=np.int64)
    order = np.argsort(seeds)
    np.savez(
        out / "games.npz",
        seed=seeds[order],
        digest=np.asarray(
            [int(trajectory["digest"], 16) for trajectory in trajectories], dtype=np.uint64
        )[order],
        decisions=np.asarray([len(t["steps"]) for t in trajectories], dtype=np.int32)[order],
        step_start=np.asarray(starts, dtype=np.int64)[order],
        score_start=np.asarray(score_starts, dtype=np.int64)[order],
    )
    np.save(out / "answers.npy", np.asarray(answers, dtype=np.int16))
    np.save(out / "widths.npy", np.asarray(widths, dtype=np.int16))
    np.save(out / "scores.npy", np.asarray(scores, dtype=np.float32))


@pytest.fixture(scope="module")
def recorded(networks, tmp_path_factory):
    """Every game the stream deals in its updates, one rollout ahead, recorded by the
    network of each seat's deck: blackwing's teacher, the reference elsewhere."""
    from ygo_training.pool import DuelPool, taught_games

    _, reference, teacher = networks
    dealt = [game for index in range(UPDATES + 1) for game in block(index)[0]]
    teachers = {deck: teacher if deck == "blackwing" else reference for deck in OPPONENTS}
    with DuelPool(ROOT, threads=2, slots=6) as pool:
        trajectories, _ = taught_games(
            pool,
            teachers,
            "cpu",
            learner="blackwing",
            games=dealt,
            limit=4096,
            grouped=False,
            scored=True,
        )
    folder = tmp_path_factory.mktemp("record")
    joined(folder, dealt, trajectories)
    # A trajectory tells no deal: in these rollouts its episode and opponent tell it apart.
    return folder, {
        (int(game["episode_index"]), str(game["opponent"])): trajectory
        for game, trajectory in zip(dealt, trajectories, strict=True)
    }


def streamed(student, play):
    """Each update's trajectories, what was told of them, and their decisions' arrays."""
    from ygo_training.pool import DuelPool, Stream

    handed = []
    with DuelPool(ROOT, threads=2, slots=6, groups=2) as pool:
        stream = Stream(pool, "cpu", learner="blackwing", limit=4096, temperature=1.0, frozen=play)
        for index in range(UPDATES):
            trajectories, said = stream.play(student, block, index, 1, GAMES)
            arrays = [pool.batch([step["row"] for step in t["steps"]]) for t in trajectories]
            handed.append((trajectories, said, arrays))
            stream.trained()
    return handed


def test_duels_played_again_from_their_record_are_the_duels_recorded(networks, recorded):
    from ygo_training import apart

    student = networks[0]
    folder, by_game = recorded
    frozen = frozen_of(networks, "first")
    handed = streamed(student, RecordedPlay(DistillRecord(folder)))
    # An update answers the decisions of duels still in flight too: every one
    # handed over was answered from the record.
    every = sum(len(t["steps"]) for trajectories, _, _ in handed for t in trajectories)
    assert sum(said["frozen_played"] for _, said, _ in handed) >= every
    told = 0
    for trajectories, _, arrays in handed:
        for trajectory, given in zip(trajectories, arrays, strict=True):
            original = by_game[(trajectory["episode_index"], trajectory["opponent_deck"])]
            assert [step["chosen"] for step in trajectory["steps"]] == [
                step["chosen"] for step in original["steps"]
            ]
            with torch.no_grad():
                scores, values = apart.answered(student, given, "cpu")
            for place, step in enumerate(trajectory["steps"]):
                one = {name: array[place : place + 1] for name, array in given.items()}
                index = frozen.held_to(
                    trajectory["learner_deck"],
                    trajectory["opponent_deck"],
                    trajectory["learner_player"],
                    step["player"],
                )
                with torch.no_grad():
                    theirs, _ = apart.answered(frozen.network(index), one, "cpu")
                offered = int(one["action_mask"].sum())
                kept = step["frozen_scores"]
                assert len(kept) == offered
                assert torch.allclose(kept, theirs[0, :offered], atol=TIE)
                chance = torch.log_softmax(scores[place], -1)[step["chosen"]]
                assert step["log_prob"] == pytest.approx(float(chance), abs=TIE)
                assert step["value"] == pytest.approx(float(values[place]), abs=TIE)
                told += 1
    assert told > 0


def test_a_record_that_is_not_the_duels_stops_their_play(networks, recorded, tmp_path):
    folder, _ = recorded
    tampered = tmp_path / "tampered"
    (tampered / JOINED).mkdir(parents=True)
    for name in ("games.npz", "widths.npy", "scores.npy"):
        (tampered / JOINED / name).write_bytes((folder / JOINED / name).read_bytes())
    answers = np.load(folder / JOINED / "answers.npy")
    with np.load(folder / JOINED / "games.npz") as found:
        first = int(found["step_start"][0])
        widths = np.load(folder / JOINED / "widths.npy")
        # The first game's first decision answered otherwise, among its answers.
        answers[first] = (int(answers[first]) + 1) % int(widths[first])
    np.save(tampered / JOINED / "answers.npy", answers)
    with pytest.raises(RecordError):
        streamed(networks[0], RecordedPlay(DistillRecord(tampered)))

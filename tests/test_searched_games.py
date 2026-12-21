"""The searched games a branch of an imitation is taught beside its teacher's own
(experiments/2026-12-19-search-taught-start.md, `ygo_training/searched_games.py`), and the one
teacher of every deck of a learner of several it is taught by."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ygo_training.config import TrainerConfig
from ygo_training.environment import library_path
from ygo_training.searched_games import SearchedGame, searched

ROOT = Path(__file__).resolve().parents[1]


def _built() -> bool:
    try:
        library_path(ROOT)
    except Exception:  # noqa: BLE001 - not built
        return False
    return True


built = pytest.mark.skipif(
    not _built(), reason="the environment is not built: cargo build --release"
)


def written(folder: Path, found: dict, rows: list[dict]) -> Path:
    """A search's output and its records beside it, as `tools/network_search.py play` writes
    them."""
    output = folder / "chunk-0.json"
    output.write_text(json.dumps(found), encoding="utf8")
    output.with_suffix(".records.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8"
    )
    return output


def test_a_searchs_corrections_are_its_left_first_choices_whose_fresh_worlds_hold_the_lead(
    tmp_path,
):
    """A decision the search left the first choice at is taught where its fresh worlds hold the
    lead asked for; one it kept, or one whose lead they do not hold, is not. A game with no
    record that comes to its digest is left out, and the games go in their order."""
    found = {
        "checkpoint": "teacher.pt",
        "games": [{"index": index} for index in (2, 0, 1)],
        "decisions": [
            {"game": 0, "before": 1, "first": 0, "chosen": 1, "judged": {"lead": 0.05}},
            {"game": 0, "before": 3, "first": 2, "chosen": 2, "judged": None},
            {"game": 0, "before": 4, "first": 1, "chosen": 0, "judged": {"lead": 0.01}},
            {"game": 1, "before": 0, "first": 1, "chosen": 0, "judged": {"lead": 0.3}},
            {"game": 2, "before": 2, "first": 0, "chosen": 1, "judged": {"lead": 0.5}},
        ],
    }

    def row(index: int, answers: list[int], recorded: bool = True) -> dict:
        return {
            "index": index,
            "a": f"tl-{index}",
            "b": "tl-9",
            "seat": index % 2,
            "seed": 7100 + 10_000 * index,
            "search": {
                "record": {} if recorded else None,
                "answers": answers,
                "digest": f"d{index}",
            },
        }

    output = written(
        tmp_path,
        found,
        [row(0, [3, 1, 0, 2, 0]), row(1, [0, 1]), row(2, [0, 0, 1], recorded=False)],
    )
    games = searched([str(output)], 0.02)
    assert games.games == (
        SearchedGame("tl-0", "tl-9", 0, 7100, (3, 1, 0, 2, 0), "d0", {1: 1}),
        SearchedGame("tl-1", "tl-9", 1, 17100, (0, 1), "d1", {0: 0}),
    )
    assert (games.corrections, games.unrecorded) == (2, 1)
    assert games.described() == {
        "paths": [str(output.resolve())],
        "checkpoints": ["teacher.pt"],
        "games": 2,
        "corrections": 2,
        "unrecorded": 1,
        "lead": 0.02,
    }
    # So many an update, in their order, until they are spent.
    assert games.of_update(0, 1) == [games.games[0]]
    assert games.of_update(1, 1) == [games.games[1]]
    assert games.of_update(1, 2) == []
    # Gone through again in the same order, pass after pass, an update ending one pass and
    # beginning the next, until every pass is spent.
    first, second = games.games
    assert games.of_update(0, 3, passes=2) == [first, second, first]
    assert games.of_update(1, 3, passes=2) == [second]
    assert games.of_update(2, 3, passes=2) == []
    assert [games.of_update(update, 1, passes=3) for update in range(7)] == [
        [first], [second], [first], [second], [first], [second], []
    ]
    assert games.of_update(0, 2, passes=1) == games.of_update(0, 2)
    # A lead asked for that no fresh worlds hold: no correction.
    assert searched([str(output)], 0.6).corrections == 0
    # A searched decision whose answer is not the one the record played there.
    found["decisions"][0]["chosen"] = 2
    with pytest.raises(ValueError, match="not the answer its record played"):
        searched([str(written(tmp_path, found, [row(0, [3, 1, 0, 2, 0]), row(1, [0, 1])]))], 0.02)


def teacher_of(folder: Path, seed: int) -> Path:
    """A checkpoint of a network as it is first drawn: a teacher that plays, however badly."""
    import torch

    from ygo_training.checkpoints import save
    from ygo_training.model import PolicyValueNet

    torch.manual_seed(seed)
    model = PolicyValueNet()
    path = folder / f"teacher-{seed}" / "model-00006.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 7, {})
    return path


def taught(teacher: Path, **more) -> TrainerConfig:
    """A learner of two decks taught by the one teacher, every duel against itself."""
    return TrainerConfig(
        workers=3,
        duels=6,
        device="cpu",
        seed=71,
        learner_decks=["blackwing", "monarch"],
        opponent_decks=["heroes", "burn"],
        pool_threads=3,
        pool_slots=2,
        ppo_epochs=1,
        minibatch=64,
        imitation_only_updates=3,
        imitation_value_weight=0.5,
        imitation_value_positions=4,
        self_play_duels=6,
        self_play_pairs="all",
        imitation_teacher=str(teacher),
        imitation_teacher_targets="distribution",
        **more,
    )


@built
@pytest.mark.integration
def test_one_teacher_teaches_every_deck_of_a_learner_of_several(tmp_path):
    """One checkpoint is the one network of every deck, loaded once, and plays both seats of
    every duel, each of them imitated."""
    import torch

    from ygo_training.ppo_trainer import PpoTrainer

    torch.set_num_threads(2)
    teacher = teacher_of(tmp_path, 5)
    with PpoTrainer(ROOT, taught(teacher)) as trainer:
        assert set(trainer.teachers) == {"blackwing", "monarch"}
        assert trainer.teachers["blackwing"] is trainer.teachers["monarch"]
        assert trainer.teacher_description["path"] == str(teacher.resolve())
        ours, _ = trainer.collect()
        assert len(ours) == 6 and all(game["other"] == "self" for game in ours)
        assert all({step["player"] for step in game["steps"]} == {0, 1} for game in ours)
        assert {game["learner_deck"] for game in ours} | {
            game["opponent_deck"] for game in ours
        } == {"blackwing", "monarch"}
        metrics = trainer.train_update()
        assert metrics["imitation_teacher_agreement"] == 1.0
        assert "imitation_searched_samples" not in metrics


def searched_output(
    folder: Path, teacher: Path, *, unrecorded: bool = False, other_seat: bool = False
) -> tuple[Path, list]:
    """Three games of the teacher against itself, as a search of it writes them: each played by
    its first choices, and at the first decision of its searched seat with two answers or more, a
    correction whose fresh worlds hold the lead; at the next such, a first choice left whose lead
    they do not hold. The third game has no record. With ``unrecorded`` the first has a wrong
    digest; with ``other_seat`` the first's decisions are the other seat's."""
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, taught_games
    from ygo_training.schedules import rollout_games

    network, _ = load_inference_model(teacher.resolve(), device="cpu")
    games = rollout_games(
        5 * 1024,
        1,
        ["monarch", "blackwing", "blackwing"],
        ["blackwing", "monarch", "blackwing"],
        ["self", "self", "self"],
    )
    decisions = []
    rows = []
    corrected = []
    with DuelPool(ROOT, threads=1, slots=1) as pool, torch.no_grad():
        played, _ = taught_games(
            pool,
            {"blackwing": network, "monarch": network},
            "cpu",
            learner="blackwing",
            games=games,
            limit=4096,
            grouped=False,
        )
        for index, (game, trajectory) in enumerate(zip(games, played, strict=True)):
            steps = trajectory["steps"]
            offered = pool.batch([step["row"] for step in steps])["action_mask"].sum(1).tolist()
            seat = int(game["learner_player"])
            several = [
                place
                for place, count in enumerate(offered)
                if count >= 2 and (int(steps[place]["player"]) == seat) != (other_seat and index == 0)
            ]
            answers = [int(step["chosen"]) for step in steps]
            first, second = several[0], several[1]
            other = (answers[first] + 1) % int(offered[first])
            decisions.append(
                {
                    "game": index,
                    "before": first,
                    "first": other,
                    "chosen": answers[first],
                    "judged": {"lead": 0.1},
                }
            )
            decisions.append(
                {
                    "game": index,
                    "before": second,
                    "first": (answers[second] + 1) % int(offered[second]),
                    "chosen": answers[second],
                    "judged": {"lead": 0.0},
                }
            )
            corrected.append((first, answers[first]))
            digest = str(trajectory["digest"])
            if unrecorded and index == 0:
                digest = "0" * len(digest)
            rows.append(
                {
                    "index": index,
                    "a": str(game["learner"]),
                    "b": str(game["opponent"]),
                    "seat": seat,
                    "seed": int(game["seed"]),
                    "search": {
                        "record": None if index == 2 else {},
                        "answers": answers,
                        "digest": digest,
                    },
                }
            )
    found = {
        "checkpoint": str(teacher),
        "games": [{"index": index} for index in range(3)],
        "decisions": decisions,
    }
    return written(folder, found, rows), corrected


@built
@pytest.mark.integration
def test_searched_games_are_played_again_to_their_digests_and_teach_their_corrections(tmp_path):
    """An update's searched games take the place of the last of the teacher's own: each played
    again from its deal by its answers, to its digest, every step of it marked, its correction
    keeping the search's answer, which takes a share of the target. Only the searched seat is
    taught; their transactions carry no value target; the agreement told is the teacher's
    games'. Once they are spent, the updates are the teacher's alone, and a game that plays again
    to another digest, or corrected at the other seat, stops the run."""
    import torch

    from ygo_training.ppo_trainer import PpoTrainer

    torch.set_num_threads(2)
    teacher = teacher_of(tmp_path, 5)
    output, corrected = searched_output(tmp_path, teacher)
    given = {"searched_games": [str(output)], "searched_duels": 2}
    with (
        PpoTrainer(ROOT, taught(teacher, **given)) as one,
        PpoTrainer(ROOT, taught(teacher, **given)) as trained,
        PpoTrainer(ROOT, taught(teacher, **given, searched_lead=0.5)) as uncorrected,
        PpoTrainer(ROOT, taught(teacher)) as plain,
    ):
        assert [game.seed for game in one.searched.games] == [
            int(json.loads(line)["seed"])
            for line in output.with_suffix(".records.jsonl").read_text().splitlines()[:2]
        ]
        assert one.searched.corrections == 2 and uncorrected.searched.corrections == 0
        ours, _ = one.collect()
        theirs, _ = plain.collect()
        # The teacher's own games are the plain run's first four, the searched two after them.
        assert [game["episode_index"] for game in ours] == [
            game["episode_index"] for game in theirs
        ]
        assert [game.get("searched", False) for game in ours] == [False] * 4 + [True] * 2
        for game, found, (place, answer) in zip(ours[4:], one.searched.games, corrected):
            assert game["digest"] == found.digest
            assert (game["learner_deck"], game["opponent_deck"]) == (found.learner, found.opponent)
            assert all(step["searched"] for step in game["steps"])
            # The searched seat's steps are taught, the other seat's are not.
            assert [step["teacher"] for step in game["steps"]] == [
                int(step["player"]) == found.learner_player for step in game["steps"]
            ]
            assert {int(step["player"]) for step in game["steps"]} == {0, 1}
            assert [
                position for position, step in enumerate(game["steps"]) if "searched_answer" in step
            ] == [place]
            assert game["steps"][place]["searched_answer"] == answer
        # An update of each, its games those of the run's first update.
        metrics = trained.train_update()
        unmarked = uncorrected.train_update()
        assert metrics["imitation_searched_corrections"] == 2.0
        assert unmarked["imitation_searched_corrections"] == 0.0
        assert metrics["imitation_searched_samples"] == sum(
            int(step["player"]) == found.learner_player
            for game, found in zip(ours[4:], one.searched.games, strict=True)
            for step in game["steps"]
        )
        assert 0.0 <= metrics["imitation_model_searched_agreement"] <= 1.0
        assert 0.0 < metrics["imitation_model_searched_chance"] < 1.0
        # The same games, the same teacher: the corrections alone tell the two lessons apart.
        assert metrics["rollout_decision_fingerprint"] == unmarked["rollout_decision_fingerprint"]
        assert metrics["imitation_loss"] != unmarked["imitation_loss"]
        # The value is taught at four transactions of each seat of the teacher's games alone.
        carried = 0
        for game in ours[:4]:
            for seat in (0, 1):
                keys = {step["transaction"] for step in game["steps"] if step["player"] == seat}
                carried += min(4, len(keys))
        assert metrics["imitation_value_targets"] == carried
        # Spent: the next update is the teacher's alone.
        after, _ = one.collect()
        assert not any(game.get("searched") for game in after)
    with PpoTrainer(ROOT, taught(teacher, **given, searched_passes=2)) as twice:
        # Gone through twice: the same games again, to the same digests, then spent.
        first, _ = twice.collect()
        again, _ = twice.collect()
        spent, _ = twice.collect()
        digests = [found.digest for found in twice.searched.games]
        assert [game["digest"] for game in first if game.get("searched")] == digests
        assert [game["digest"] for game in again if game.get("searched")] == digests
        assert not any(game.get("searched") for game in spent)
    tampered, _ = searched_output(tmp_path, teacher, unrecorded=True)
    with (
        PpoTrainer(
            ROOT, taught(teacher, searched_games=[str(tampered)], searched_duels=2)
        ) as broken,
        pytest.raises(ValueError, match="plays again with digest"),
    ):
        broken.collect()
    elsewhere, _ = searched_output(tmp_path, teacher, other_seat=True)
    with (
        PpoTrainer(
            ROOT, taught(teacher, searched_games=[str(elsewhere)], searched_duels=2)
        ) as misplaced,
        pytest.raises(ValueError, match="is not its searched seat's"),
    ):
        misplaced.collect()

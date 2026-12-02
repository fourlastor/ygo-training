"""The duels of a distillation's updates, listed and split for their record
(`tools/distill_record.py`): the listing is the run's own dealing, every game is in one
part, and a part needs few networks."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import distill_record

LEARNERS = ["blackwing", "burn", "heroes"]
MET = ["blackwing", "burn", "heroes", "monarch", "lightsworn"]


def arguments(tmp_path: Path) -> list[str]:
    weights = tmp_path / "weights.json"
    weights.write_text(
        json.dumps({f"{one}>{other}": 1.0 for one in LEARNERS for other in MET if other != one}),
        encoding="utf8",
    )
    return [
        "--device",
        "cpu",
        "--workers",
        "3",
        "--learner",
        ",".join(MET),
        "--opponents",
        "monarch",
        "--duels",
        "8",
        "--self-play-duels",
        "8",
        "--self-play-weights",
        str(weights),
        "--duels-in-flight",
        "16",
        "--seed",
        "2012",
        "--distill-reference",
        "frozen.pt",
        "--distill-weight",
        "1",
        "--distill-decks",
        ",".join(MET),
    ]


def test_the_listing_is_the_runs_own_dealing(tmp_path):
    from ygo_training.environment import pool as policy_decks
    from ygo_training.orchestration import Coordinator

    given = arguments(tmp_path)
    (tmp_path / "arguments.json").write_text(json.dumps(given), encoding="utf8")
    out = tmp_path / "record"
    distill_record.deals(
        argparse.Namespace(
            arguments=tmp_path / "arguments.json", out=out, start=500, updates=3, ahead=1
        )
    )
    arrays, about = distill_record.read_deals(out)
    # Three updates, one rollout ahead in flight, and one more.
    assert about["blocks"] == 5 and about["games"] == 40
    config = distill_record.config_of(given)
    coordinator = Coordinator(
        config=config,
        reward_model=None,
        opponents=config.opponent_decks
        or sorted(name for name in policy_decks(ROOT) if name != config.learner_deck),
        pilot_games=None,
        learner_games=None,
    )
    decks = about["decks"]
    for block in range(500, 505):
        games = coordinator._games(coordinator.schedule.rollout_seed(block), imitation_only=False)
        rows = np.flatnonzero(arrays["block"] == block)
        assert [int(arrays["seed"][row]) for row in rows] == [game["seed"] for game in games]
        assert [decks[arrays["learner"][row]] for row in rows] == [g["learner"] for g in games]
        assert [decks[arrays["opponent"][row]] for row in rows] == [g["opponent"] for g in games]
        assert [int(arrays["learner_player"][row]) for row in rows] == [
            game["learner_player"] for game in games
        ]
        assert {game["other"] for game in games} == {"self"}


def test_every_game_is_in_one_part_and_a_part_needs_few_networks(tmp_path):
    out = tmp_path / "record"
    out.mkdir()
    rng = np.random.default_rng(7)
    decks = [f"deck-{index:02d}" for index in range(20)]
    champions = decks[:12]
    learner = rng.integers(0, 12, size=500)
    opponent = rng.integers(0, 20, size=500)
    np.savez(
        out / "deals.npz",
        block=np.arange(500) // 10,
        slot=np.arange(500) % 10,
        seed=np.arange(500) * 7,
        learner=learner,
        opponent=opponent,
        learner_player=rng.integers(0, 2, size=500),
    )
    (out / "deals.json").write_text(json.dumps({"decks": decks, "limit": 4096}), encoding="utf8")
    teachers = tmp_path / "teachers.json"
    teachers.write_text(
        json.dumps([{"checkpoint": f"{deck}.pt", "decks": [deck]} for deck in champions]),
        encoding="utf8",
    )
    distill_record.parts(argparse.Namespace(out=out, teachers=teachers, group=4))
    planned = json.loads((out / "parts.json").read_text(encoding="utf8"))["parts"]
    covered = sorted(index for part in planned for index in part["games"])
    assert covered == list(range(500))
    for part in planned:
        assert len(part["champions"]) <= 8
        for index in part["games"]:
            assert decks[learner[index]] in part["champions"]
            other = decks[opponent[index]]
            if other in champions:
                assert other in part["champions"] and not part["reference"]
            else:
                assert part["reference"]


def test_workers_share_the_parts_so_that_each_has_about_as_many_games():
    sizes = [31_000, 900, 4_000, 31_000, 1_200, 800, 31_000, 2_500, 1_100, 3_000]
    parts = [{"part": index, "games": list(range(size))} for index, size in enumerate(sizes)]
    for workers in (1, 2, 3, 4):
        held = distill_record.shares(parts, workers)
        assert sorted(part["part"] for mine in held for part in mine) == list(range(len(sizes)))
        loads = [sum(len(part["games"]) for part in mine) for mine in held]
        assert max(loads) - min(loads) <= max(sizes)
    # The same shares each time it is asked, whichever worker asks.
    assert distill_record.shares(parts, 3) == distill_record.shares(parts, 3)


def test_a_recording_goes_on_at_another_checkout_only_where_the_duels_are_the_same(
    tmp_path, monkeypatch
):
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (tmp_path / "crates").mkdir()
    (tmp_path / "crates" / "lib.rs").write_text("one", encoding="utf8")
    (tmp_path / "pool.py").write_text("one", encoding="utf8")
    git("add", ".")
    git("commit", "-qm", "first")
    first = git("rev-parse", "HEAD")
    (tmp_path / "pool.py").write_text("two", encoding="utf8")
    git("commit", "-qam", "how the networks are asked")
    asked = git("rev-parse", "HEAD")
    (tmp_path / "crates" / "lib.rs").write_text("two", encoding="utf8")
    git("commit", "-qam", "the duels' library")
    library = git("rev-parse", "HEAD")
    monkeypatch.setattr(distill_record, "ROOT", tmp_path)
    pins = {"native/ygo-policies": "a"}
    same = distill_record.same_duels
    assert same({"checkout": first, **pins}, {"checkout": first, **pins})
    assert same({"checkout": first, **pins}, {"checkout": asked, **pins})
    assert not same({"checkout": asked, **pins}, {"checkout": library, **pins})
    assert not same({"checkout": first, **pins}, {"checkout": first, "native/ygo-policies": "b"})
    # A checkout the repository does not hold is not taken for the same.
    assert not same({"checkout": "0" * 40, **pins}, {"checkout": first, **pins})

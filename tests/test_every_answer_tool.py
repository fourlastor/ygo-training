"""The start of the every-answer arms (`tools/every_answer.py start`): a ring as it stood at a
checkpoint, made in another folder by hard links, its past selves its own learner's."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ring(tmp_path: Path) -> Path:
    made = tmp_path / "entropy"
    for place in range(3):
        run = made / f"r{place}"
        (run / "checkpoints").mkdir(parents=True)
        versions = [3, 7, 9] if place == 2 else [7, 9]
        for version in versions:
            (run / "checkpoints" / f"model-{version:05d}.pt").write_bytes(bytes([version]))
        for version in range(10):
            (run / "checkpoints" / f"model-{version:05d}.pt.json").write_text("{}")
        (run / "metrics.jsonl").write_text(
            "".join(
                json.dumps({"version": version, "wall_seconds": 20.0}) + "\n"
                for version in range(10)
            )
        )
        (run / "run.json").write_text(
            json.dumps(
                {"schedule_origin": 0, "past_selves": {"learner": str(made / "r2"), "every": 4}}
            )
        )
    return made


def test_a_ring_is_started_where_another_stood(tmp_path):
    source = ring(tmp_path)
    target = tmp_path / "branches"
    tool = [sys.executable, str(ROOT / "tools" / "every_answer.py")]
    subprocess.run([*tool, "start", str(source), str(target), "7"], check=True, capture_output=True)
    learner = target / "r2"
    # The learner's every checkpoint to 7, the others' at 7; every description to 7.
    assert sorted(path.name for path in (learner / "checkpoints").glob("*.pt")) == [
        "model-00003.pt",
        "model-00007.pt",
    ]
    assert sorted(path.name for path in (target / "r0" / "checkpoints").glob("*.pt")) == [
        "model-00007.pt"
    ]
    assert len(list((target / "r0" / "checkpoints").glob("*.pt.json"))) == 8
    # Linked, not copied; the metrics to 7; the past selves the new learner's.
    assert (learner / "checkpoints" / "model-00007.pt").stat().st_ino == (
        source / "r2" / "checkpoints" / "model-00007.pt"
    ).stat().st_ino
    lines = (target / "r1" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["version"] for line in lines] == list(range(8))
    described = json.loads((target / "r0" / "run.json").read_text())
    assert Path(described["past_selves"]["learner"]) == learner.resolve()
    assert json.loads((source / "r0" / "run.json").read_text())["past_selves"]["learner"] == str(
        source / "r2"
    )
    # Not over a folder that is there, nor where the ring did not stand.
    again = subprocess.run(
        [*tool, "start", str(source), str(target), "7"], capture_output=True, check=False
    )
    assert again.returncode != 0
    missing = subprocess.run(
        [*tool, "start", str(source), str(tmp_path / "other"), "5"],
        capture_output=True,
        check=False,
    )
    assert missing.returncode != 0 and not (tmp_path / "other").exists()
    told = subprocess.run(
        [*tool, "pace", str(target), "--control", str(source), "--from", "3", "--skip", "0"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "540 learner updates an hour" in told.stdout


def test_searches_told_pooled_each_game_its_own(tmp_path):
    """`told --also` pools the answers asked at several searches' decisions
    (experiments/2026-12-19-exploiters-and-the-search.md): a game of one search is never one of
    another's, and the large mistakes are told by the correction and by the search's answer."""

    def found(name: str, rows: list[dict]) -> Path:
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "search": name,
                    "searched_checkpoint": "network.pt",
                    "networks": {"start": "network.pt", "arm": "arm.pt"},
                    "games": 1,
                    "searched": len(rows),
                    "unplayed": 0,
                    "start_apart": 0,
                    "decisions": rows,
                }
            )
        )
        return path

    def row(chosen: int, first: int, lead: float | None, arm: int) -> dict:
        return {
            "game": 0,
            "before": chosen,
            "kind": "Chain",
            "chosen": chosen,
            "first": first,
            "lead": lead,
            "first_kind": "Pass",
            "chosen_kind": "Activate",
            "first_said": "Chain: Pass",
            "chosen_said": "Chain: Activate Mirror Force",
            "asked": {"start": [first, 0.1, 0.9, 0.0], "arm": [arm, 0.5, 0.5, 0.0]},
        }

    one = found("one", [row(1, 0, 0.2, 1), row(2, 2, None, 2)])
    two = found("two", [row(1, 0, 0.3, 0), row(3, 3, None, 1)])
    tool = [sys.executable, str(ROOT / "tools" / "every_answer.py"), "told"]
    alone = subprocess.run(
        [*tool, str(one), "arm=start"], check=True, capture_output=True, text=True
    ).stdout
    pooled = subprocess.run(
        [*tool, str(one), "arm=start", "--also", str(two)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    first_line = "its first choice the search's answer"
    # One search's single game tells no spread; pooled, the two searches' games are two.
    assert "inf" in next(line for line in alone.splitlines() if first_line in line)
    assert (
        "pooled, 2 searches: 4 decisions asked in 2 games, 2 left by the search, "
        "2 large mistakes, 2 kept"
    ) in pooled
    told = next(line for line in pooled.splitlines() if first_line in line)
    assert "50.00 ± 50.00" in told and "inf" not in told
    assert "Pass -> Activate (2)" in pooled
    assert "Chain: Activate Mirror Force (2)" in pooled

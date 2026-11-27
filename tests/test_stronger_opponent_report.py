"""`tools/stronger_opponent_report.py`: champions against a stronger opponent, on games whose
readings are known."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "stronger_opponent_report", ROOT / "tools/stronger_opponent_report.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["stronger_opponent_report"] = tool
spec.loader.exec_module(tool)

DEALS = 1000
DECKS = ["x", "y"]
YARDSTICK = ["p", "q"]


def outcomes(share: float) -> list[str]:
    """``DEALS`` games, ``share`` of them won, spread so that two shares differ on as few
    deals as they can."""
    return ["win" if (deal * 7919) % DEALS < share * DEALS else "loss" for deal in range(DEALS)]


def write(path: Path, played: Path, held: Path, cases: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    found = {
        "seed": 2012,
        "opponent_checkpoint": {"path": str(held)},
        "records": [
            {
                "checkpoint": str(played),
                "evaluation_suite": {name: {"outcomes": won} for name, won in cases.items()},
            }
        ],
    }
    path.write_text(json.dumps(found))


def made(tmp_path: Path, against_champions: dict[str, float]) -> dict:
    """Every network's games, each champion of arm a, arm b and beside winning
    ``against_champions[who]`` against the yardstick's champions, 0.6 against batch seven
    and 0.4 against the student."""
    args = argparse.Namespace(
        out=tmp_path / "out",
        decks=DECKS,
        yardstick=YARDSTICK,
        runs=tmp_path / "runs",
        start=tmp_path / "start.pt",
        student=tmp_path / "student.pt",
        champions=tmp_path / "champions",
        beside=tmp_path / "beside",
        points=960,
    )
    measures = tool.Measures(args)
    for who, share in against_champions.items():
        for deck in DECKS:
            played = measures.champion(who, deck)
            for other in YARDSTICK:
                write(
                    args.out / who / deck / f"champion.{other}.json",
                    played,
                    measures.held("champion", other),
                    {f"{deck}-vs-{other}": outcomes(share)},
                )
            for kind, won in (("batch-seven", 0.6), ("student", 0.4)):
                write(
                    args.out / who / deck / f"{kind}.json",
                    played,
                    measures.held(kind, ""),
                    {f"{deck}-vs-{other}": outcomes(won) for other in YARDSTICK},
                )
    return tool.report(args)


def test_an_arm_that_beats_the_champions_more_is_stronger(tmp_path: Path) -> None:
    result = made(tmp_path, {"a": 0.40, "b": 0.45, "beside": 0.40})
    assert result["reading"] == "stronger"
    assert result["pooled"]["champion"][0] == pytest.approx(0.05)
    assert result["pooled"]["batch-seven"][0] == pytest.approx(0.0)
    assert result["beside_over_b"][0] == pytest.approx(-0.05)
    assert "**stronger**" in tool.shown(result)


def test_less_is_weaker_and_the_same_not_told_apart(tmp_path: Path) -> None:
    assert made(tmp_path / "less", {"a": 0.45, "b": 0.40, "beside": 0.4})["reading"] == "weaker"
    same = made(tmp_path / "same", {"a": 0.40, "b": 0.40, "beside": 0.4})
    assert same["reading"] == "not told apart"


def test_a_measure_of_another_network_is_refused(tmp_path: Path) -> None:
    made(tmp_path, {"a": 0.40, "b": 0.45, "beside": 0.40})
    wrong = tmp_path / "out" / "b" / "x" / "champion.p.json"
    found = json.loads(wrong.read_text())
    found["opponent_checkpoint"]["path"] = str(tmp_path / "elsewhere.pt")
    wrong.write_text(json.dumps(found))
    args = argparse.Namespace(
        out=tmp_path / "out",
        decks=DECKS,
        yardstick=YARDSTICK,
        runs=tmp_path / "runs",
        start=tmp_path / "start.pt",
        student=tmp_path / "student.pt",
        champions=tmp_path / "champions",
        beside=tmp_path / "beside",
        points=960,
    )
    with pytest.raises(SystemExit, match="held"):
        tool.report(args)

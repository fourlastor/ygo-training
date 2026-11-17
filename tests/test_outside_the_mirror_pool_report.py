"""`tools/outside_the_mirror_pool_report.py`: the reading's marks and the report on a
measure whose answers are known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "outside_the_mirror_pool_report", ROOT / "tools/outside_the_mirror_pool_report.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)


@pytest.mark.parametrize(
    ("value", "error", "told"),
    [
        (-0.05, 0.01, "shows more"),
        (0.05, 0.01, "shows less"),
        (0.0, 0.005, "the same"),
        (-0.02, 0.01, "not told apart"),
        (0.03, 0.01, "not told apart"),
    ],
)
def test_the_reading(value: float, error: float, told: str) -> None:
    assert tool.reading(value, error) == told


def measure(path: Path, wins: list[bool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    half = len(wins) // 2
    outcomes = ["win" if won else "loss" for won in wins]
    suite = {"b-vs-x-checkpoint": {"outcomes": outcomes[:half]}}
    suite["b-vs-y-checkpoint"] = {"outcomes": outcomes[half:]}
    path.write_text(json.dumps({"records": [{"evaluation_suite": suite}]}))


def test_a_champion_that_lacks_more_against_the_pool(tmp_path: Path) -> None:
    games = range(400)
    # all71 playing the deck wins every other game against both opponents; the champion
    # a tenth fewer against all71 and a fifth fewer against the pool's network.
    lacking = {"all71": {0, 2, 4, 6}, "pool": {0, 2, 4}}
    for stem in ("blackwing", "cyber"):
        for opponent, kept in lacking.items():
            folder = tmp_path / opponent
            for point in (480, 600, 720):
                measure(folder / f"{stem}-{point}.json", [i % 10 in kept for i in games])
            measure(folder / f"{stem}-all71.json", [i % 2 == 0 for i in games])
            measure(folder / f"{stem}-pool.json", [i % 2 == 0 or i % 4 == 1 for i in games])
    found = tool.report(tmp_path, [480, 600, 720])
    told, value, error = found["reading"]
    assert told == "shows more"
    assert value == pytest.approx(-0.10)
    assert error == pytest.approx(0.025 / 2**0.5, rel=0.05)
    side = found["sides"]["Blackwing"]
    assert side["all71"]["lack"]["gap"] == pytest.approx(-0.10)
    assert side["pool"]["lack"]["gap"] == pytest.approx(-0.20)
    assert side["pool"]["pool"] == pytest.approx(0.75)
    assert side["pool"]["decks"] == 2
    assert (
        "1. The pool's network shows more of what a champion of its mirror lacks: shows more."
        in (tool.shown(found))
    )

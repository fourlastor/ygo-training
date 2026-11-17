"""`tools/bigger_updates_report.py`: the reading's marks and the report on a measure whose
answers are known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "bigger_updates_report", ROOT / "tools/bigger_updates_report.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)


@pytest.mark.parametrize(
    ("gap", "error", "reading"),
    [
        (0.0, 0.002, "equivalent"),
        (-0.004, 0.002, "not told apart"),
        (-0.012, 0.003, "worse"),
        (-0.008, 0.003, "not told apart"),
        (0.01, 0.004, "equivalent"),
    ],
)
def test_the_reading(gap: float, error: float, reading: str) -> None:
    assert tool.reading(gap, error) == reading


def measure(path: Path, wins: list[bool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    outcomes = ["win" if won else "loss" for won in wins]
    path.write_text(
        json.dumps(
            {"records": [{"evaluation_suite": {"a-vs-each-checkpoint": {"outcomes": outcomes}}}]}
        )
    )


def test_the_report_pairs_the_arms_game_by_game(tmp_path: Path) -> None:
    games = 400
    # The start wins every other game; the smaller arm also wins one game in four more,
    # the larger the same games at its end and half of those at its half.
    start = [i % 2 == 0 for i in range(games)]
    small = [i % 2 == 0 or i % 4 == 1 for i in range(games)]
    large_half = [i % 2 == 0 or i % 8 == 1 for i in range(games)]
    measure(tmp_path / "start.json", start)
    measure(tmp_path / "520" / "1920.json", small)
    measure(tmp_path / "520" / "960.json", small)
    measure(tmp_path / "1040" / "960.json", small)
    measure(tmp_path / "1040" / "480.json", large_half)
    runs = tmp_path / "runs"
    for name, seconds in (("520", 11.0), ("1040", 21.0)):
        folder = runs / f"bigger-updates-{name}"
        folder.mkdir(parents=True)
        rows = [{"wall_seconds": seconds, "duel_clip_fraction": 0.3, "duel_approximate_kl": 0.1}]
        (folder / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in rows * 3))
    found = tool.report(tmp_path, runs, 520, 1920)
    assert found["gap"][0] == pytest.approx(0.0)
    assert found["reading"] == "equivalent"
    assert found["half"][0] == pytest.approx(-0.125)
    assert found["against start"]["520 at its end"][0] == pytest.approx(0.25)
    assert found["runs"]["1040"]["seconds"] == pytest.approx(21.0)
    shown = tool.shown(found)
    assert "1. A bigger update learns as much for the duels it plays: equivalent." in shown

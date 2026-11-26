"""`tools/champion_opponents_report.py`: whether a champion plays the other seat better or
worse than the start, on numbers whose answers are known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "champion_opponents_report", ROOT / "tools/champion_opponents_report.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)

OPPONENTS = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2, "f": 2}


def measure(path: Path, won: dict[str, int], games: int = 100) -> None:
    """A measure of the deck against each opponent, ``won`` of ``games`` and the rest lost."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = {
        "deck-vs-each": {
            "by_opponent": {
                opponent: {"wins": wins, "losses": games - wins, "games": games}
                for opponent, wins in won.items()
            },
            "outcomes": {opponent: [1] * wins for opponent, wins in won.items()},
        }
    }
    path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))


def made(tmp_path: Path, start: int, champion: int, itself: dict[str, int]) -> tuple:
    champions, out = tmp_path / "champions", tmp_path / "out"
    measure(champions / "x" / "start.json", dict.fromkeys(OPPONENTS, start))
    measure(champions / "x" / "clusters-960.json", dict.fromkeys(OPPONENTS, champion))
    measure(out / "x" / "itself.json", itself)
    measure(out / "x" / "start-again.json", dict.fromkeys(OPPONENTS, champion))
    found = {"clusters": OPPONENTS, "held": []}
    return tool.report(found, champions, out, ["x"], "x")


def test_a_champion_beaten_more_by_its_own_play_plays_the_other_seat_better(
    tmp_path: Path,
) -> None:
    itself = {opponent: 50 - index for index, opponent in enumerate(OPPONENTS)}
    result = made(tmp_path, 50, 56, itself)
    assert result["reading"] == "better"
    assert result["pooled"][0] < 0
    assert result["gain"][0] == pytest.approx(0.06)
    assert result["check"] == {"deck": "x", "same": True}


def test_a_champion_beaten_less_by_its_own_play_plays_it_worse(tmp_path: Path) -> None:
    itself = {opponent: 62 + index for index, opponent in enumerate(OPPONENTS)}
    result = made(tmp_path, 50, 56, itself)
    assert result["reading"] == "worse"
    assert "worse than the start" in tool.shown(result)


def test_the_same_play_in_the_other_seat_is_not_told_apart(tmp_path: Path) -> None:
    itself = {opponent: 56 + (1 if index % 2 else -1) for index, opponent in enumerate(OPPONENTS)}
    result = made(tmp_path, 50, 56, itself)
    assert result["reading"] == "not told apart"


def test_the_second_reading_reads_the_opponent_drawing_its_answers(tmp_path: Path) -> None:
    itself = {opponent: 50 - index for index, opponent in enumerate(OPPONENTS)}
    made(tmp_path, 50, 56, itself)
    out = tmp_path / "out"
    # Drawing costs the champion: its deck wins more against it, and more still
    # against the start drawing.
    measure(out / "x" / "itself-drawn.json", {o: 58 + index for index, o in enumerate(OPPONENTS)})
    measure(out / "x" / "start-drawn.json", {o: 64 + index for index, o in enumerate(OPPONENTS)})
    champions = tmp_path / "champions"
    found = {"clusters": OPPONENTS, "held": []}
    result = tool.report(found, champions, out, ["x"], "x")
    drawn = result["drawn"]
    assert drawn["reading against_first"] == "worse"
    assert drawn["reading over_the_run"] == "stronger"
    assert drawn["drawing_itself"][0] > 0 and drawn["drawing_start"][0] > 0
    assert "grows stronger" in tool.shown(result)


def test_the_third_reading_tells_counterplay_from_play_in_general(tmp_path: Path) -> None:
    itself = {opponent: 50 - index for index, opponent in enumerate(OPPONENTS)}
    made(tmp_path, 50, 56, itself)
    out, champions = tmp_path / "out", tmp_path / "champions"
    found = {"clusters": OPPONENTS, "held": []}
    # The start's deck wins as much against the champion as against itself.
    against = {o: 50 + (1 if index % 2 else -1) for index, o in enumerate(OPPONENTS)}
    measure(out / "x" / "start-against-champion.json", against)
    result = tool.report(found, champions, out, ["x"], "x")
    assert result["general"]["reading"] == "not told apart"
    assert "counterplay" in tool.shown(result)
    # And where it wins less against the champion, the champion plays better in general.
    measure(out / "x" / "start-against-champion.json", {o: 46 - i for i, o in enumerate(OPPONENTS)})
    result = tool.report(found, champions, out, ["x"], "x")
    assert result["general"]["reading"] == "better in general"

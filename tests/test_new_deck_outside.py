"""`tools/new_deck_outside.py`: the champions of new decks against an outside AI, beside
batch seven on the same decks, read on numbers whose answers are known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location(
    "new_deck_outside", ROOT / "tools/new_deck_outside.py"
)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def against_ai(path: Path, deck: str, won: dict[str, int], failed: int = 0) -> None:
    """Games of `tools/outside_duels.py play`: of four against each of the AI's decks, our
    side wins as many as ``won`` says, seats swapped each game; ``failed`` more, unfinished."""
    games = []
    for theirs, wins in won.items():
        for game in range(4):
            outside = game % 2
            winner = 1 - outside if game < wins else outside
            games.append({"ours": deck, "theirs": theirs, "outside": outside, "seed": game,
                          "winner": winner})  # fmt: skip
    games += [{"ours": deck, "theirs": "x", "outside": 0, "seed": 9, "failed": "no"}] * failed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"games": games}))


def against_start(path: Path, deck: str, won: dict[str, int]) -> None:
    """An `evaluate-suite` file: four games against batch seven on each deck, ``won`` won."""
    told = {o: {"wins": w, "losses": 4 - w, "games": 4} for o, w in won.items()}
    suite = {f"{deck}-vs-outside-checkpoint": {"by_opponent": told}}
    path.write_text(json.dumps({"records": [{"evaluation_suite": suite}]}))


def test_the_champion_gains_carries_and_a_student_is_not_told_apart(tmp_path: Path) -> None:
    place = tmp_path / "n1"
    against_ai(place / "ai-start.json", "n1", {"x": 2, "y": 2})
    against_ai(place / "ai-champion.json", "n1", {"x": 3, "y": 3})
    against_ai(place / "ai-37m-record.json", "n1", {"x": 3, "y": 2}, failed=1)
    against_start(place / "start.json", "n1", {"x": 2, "y": 2})
    against_start(place / "champion.json", "n1", {"x": 3, "y": 3})
    result = tool.new_deck_outside(tmp_path, ["n1", "n2"], ["37m-record"])
    got, readings = result["pooled"], result["readings"]
    assert got["champion"] == pytest.approx((0.25, 0.0))
    assert readings["1"] == "gains"
    # A quarter against the AI, a quarter against batch seven: the gain carries whole.
    assert got["carries"][0] == pytest.approx(0.25 - 0.75 * 0.25)
    assert readings["2"] == "carries"
    # The student gains a quarter against x and nothing against y: three eighths of the
    # champion's gain short of three quarters, half of it apart, not told apart.
    assert got["37m-record keeps"] == pytest.approx((-0.0625, 0.125))
    assert got["37m-record loses"] == pytest.approx((0.0, 0.125))
    assert readings["3 37m-record"] == "not told apart"
    told = result["decks"]["n1"]
    assert told["failed"]["37m-record"] == 1 and "n2" not in result["decks"]
    shown = tool.shown(result, ["37m-record"])
    assert "1. The champion against the AI: gains, +25.0 ± 0.0 points" in shown
    assert "1 games the AI could not finish" in shown


def test_what_carries_is_not_read_without_a_gain_against_batch_seven(tmp_path: Path) -> None:
    place = tmp_path / "n1"
    against_ai(place / "ai-start.json", "n1", {"x": 2, "y": 2})
    against_ai(place / "ai-champion.json", "n1", {"x": 1, "y": 1})
    against_start(place / "start.json", "n1", {"x": 2, "y": 2})
    against_start(place / "champion.json", "n1", {"x": 2, "y": 2})
    against_ai(place / "ai-16m-record.json", "n1", {"x": 2, "y": 2})
    result = tool.new_deck_outside(tmp_path, ["n1"], ["16m-record"])
    assert result["readings"]["1"] == "loses"
    assert result["readings"]["2"].startswith("not read")
    assert result["readings"]["3 16m-record"].startswith("not read")

"""tools/every_deck_report.py: the distillation of every deck read on the same deals."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "every_deck_report", ROOT / "tools/every_deck_report.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)

MET = ["a", "b", "d", "e", "f"]


def found(test: list[str]) -> dict:
    return {
        "clusters": {"a": 0, "b": 0, "c": 0, "d": 1, "e": 2, "f": 2},
        "held": ["c"],
        "test": test,
    }


def measure(path: Path, deck: str, games: str) -> None:
    """A measure of ``deck`` against each deck met, every opponent's games the same, in
    the order they were dealt ('w' a win, 'l' a loss)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ending = {"w": "win", "l": "loss"}
    told = {
        o: {"wins": games.count("w"), "losses": games.count("l"), "games": len(games)} for o in MET
    }
    case = {"by_opponent": told, "outcomes": [ending[g] for _ in MET for g in games]}
    suite = {f"{deck}-vs-met-checkpoint": case}
    path.write_text(json.dumps({"records": [{"evaluation_suite": suite}]}))


def test_the_student_is_read_on_its_four_deals_against_the_record_and_itself(
    tmp_path: Path,
) -> None:
    before, out, record = tmp_path / "before", tmp_path / "out", tmp_path / "record"
    for cluster, deck in ((0, "a"), (1, "d")):
        place = Path(f"cluster-{cluster}") / deck
        # Sixteen games before, the start takes two of the first four deals and the
        # champion all four; the rest are lost, so they read only where uncut.
        measure(before / place / "start.json", deck, "wwll" + "l" * 12)
        measure(before / place / "single.json", deck, "wwww" + "l" * 12)
        # The student wins three of the four at 4,096 and all four at 8,192; the record
        # three of the first four of its sixteen.
        measure(out / place / "student-4096.json", deck, "wwwl")
        measure(out / place / "student-8192.json", deck, "wwww")
        measure(record / place / "student-4096.json", deck, "wwwl" + "w" * 12)
    measure(out / "held" / "c" / "start.json", "c", "wlll")
    measure(out / "held" / "c" / "student-8192.json", "c", "wwll")
    result = tool.report(
        found(["a", "d"]), before, out, [4096, 8192], record, found(["a"]), 4096, None
    )
    last = result["points"][8192]
    assert last["student"]["share"] == pytest.approx(1.0)
    assert result["points"][4096]["student"]["share"] == pytest.approx(0.5)
    # All the champions' gain, half of it (0.25): over three quarters by 0.125.
    assert last["student"]["keeps"][0] == pytest.approx(0.125)
    assert last["student"]["reading 1"] == "keeps it"
    assert last["student"]["held"][0] == pytest.approx(0.25)
    assert last["against the record"]["points"][0] == pytest.approx(0.25)
    assert last["against the record"]["share"][0] == pytest.approx(0.5)
    assert last["against the record"]["record share"] == pytest.approx(0.5)
    assert last["against the record"]["decks"] == 1
    assert result["rise"]["points"][0] == pytest.approx(0.25)
    assert result["rise"]["reading 3"] == "still rises"
    shown = tool.shown(result)
    assert "1. keeps it: 2 decks, keeps 1.000" in shown
    assert "3. still rises: 8192 less 4096" in shown


@pytest.mark.parametrize(
    ("value", "reading"),
    [
        ((0.004, 0.001), "keeps more"),
        ((-0.004, 0.001), "keeps less"),
        ((0.001, 0.001), "not told apart"),
    ],
)
def test_two_networks_compared(value: tuple[float, float], reading: str) -> None:
    assert tool.compared(value, "keeps more", "keeps less") == reading


def test_a_reading_near_its_mark_is_measured_longer() -> None:
    result = {
        "last": 8192,
        "points": {8192: {"student": {"keeps": (0.001, 0.0003), "loses": (0.02, 0.0003)}}},
        "rise": {"points": (0.004, 0.0003)},
    }
    assert tool.near_marks(result) == ["reading 1, three quarters of the gains"]

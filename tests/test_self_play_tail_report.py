"""tools/self_play_tail_report.py: the tail's two arms read on the same deals."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "self_play_tail_report", ROOT / "tools/self_play_tail_report.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)

MET = ["a", "b", "d", "e", "f"]


def found() -> dict:
    return {
        "clusters": {"a": 0, "b": 0, "c": 0, "d": 1, "e": 2, "f": 2},
        "held": ["c"],
        "test": ["a", "d"],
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


def test_the_arms_are_read_against_the_student_and_each_other_on_the_same_deals(
    tmp_path: Path,
) -> None:
    before, student, out = tmp_path / "before", tmp_path / "student", tmp_path / "out"
    for cluster, deck in ((0, "a"), (1, "d")):
        place = Path(f"cluster-{cluster}") / deck
        # Sixteen games before: the start takes half of the first four deals, the
        # champion all four, the student at 4,096 three; the rest lost.
        measure(before / place / "start.json", deck, "wwll" + "l" * 12)
        measure(before / place / "single.json", deck, "wwww" + "l" * 12)
        measure(student / place / "student-4096.json", deck, "wwwl" + "l" * 12)
        # The arms on the first four: `tail` wins them all, `control` three.
        measure(out / "tail" / "37m" / place / "student-5120.json", deck, "wwww")
        measure(out / "control" / "37m" / place / "student-5120.json", deck, "wwwl")
    for arm, games in (("tail", "wwll"), ("control", "wwll")):
        measure(out / arm / "37m" / "others" / "b" / "student-5120.json", "b", games)
    measure(out / "student" / "others" / "b" / "student-4096.json", "b", "wlll")
    measure(out / "head" / "a" / "tail.json", "a", "wwww")
    measure(out / "head" / "a" / "control.json", "a", "wlll")
    result = tool.report(found(), before, student, out, [5120], 4096, None)
    # L on the sixteen: the champion 4 of 16, the student 3 of 16.
    assert result["L"][0] == pytest.approx(1 / 16)
    tail = result["points"][5120]["arms"]["tail"]
    control = result["points"][5120]["arms"]["control"]
    assert tail["share"] == pytest.approx(1.0) and control["share"] == pytest.approx(0.5)
    assert tail["over the student"][0] == pytest.approx(0.25)
    assert control["over the student"][0] == pytest.approx(0.0)
    assert tail["rest over the student"][0] == pytest.approx(0.25)
    paired = result["points"][5120]["tail less control"]
    assert paired["taught"][0] == pytest.approx(0.25) and paired["rest"][0] == pytest.approx(0.0)
    assert result["decided"]["verdict"] == "pays"
    # Head to head: tail wins all four in its hands, control one of four in its own.
    assert result["head to head"][0] == pytest.approx((1.0 - 0.25) / 2)
    shown = tool.shown(result)
    assert "Decided: pays." in shown
    assert "tail scores 0.875 against control" in shown


@pytest.mark.parametrize(
    ("diff", "error", "rest", "verdict"),
    [
        (0.005, 0.001, (0.0, 0.001), "pays"),
        (0.005, 0.001, (-0.01, 0.001), "not decided"),
        (-0.003, 0.001, None, "a cost"),
        (0.0005, 0.001, None, "not the lever"),
        (0.002, 0.001, None, "not decided"),
    ],
)
def test_the_verdict(diff: float, error: float, rest: tuple | None, verdict: str) -> None:
    paired = {"taught": (diff, error)}
    if rest is not None:
        paired["rest"] = rest
    # L is 0.01, a point: pays at 0.0025 over two errors, not the lever within 0.001.
    assert tool.decided(paired, 0.01)["verdict"] == verdict


def test_a_reading_near_its_mark_is_measured_longer() -> None:
    near = tool.decided({"taught": (0.003, 0.0005)}, 0.01)["near"]
    assert "a quarter of L" in near and "none" not in near

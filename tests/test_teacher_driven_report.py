"""The reading of distillation on the teachers' duels (`tools/teacher_driven_report.py`):
each arm against the control and the arms against each other, paired deck by deck on
the same deals, by the marks fixed before it ran."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "teacher_driven_report", ROOT / "tools/teacher_driven_report.py"
)
assert spec is not None and spec.loader is not None
read = importlib.util.module_from_spec(spec)
spec.loader.exec_module(read)

OPPONENTS = [f"o{index}" for index in range(24)]
FOUND = {
    "clusters": {
        **{name: index % 4 for index, name in enumerate(OPPONENTS)},
        "a": 0,
        "b": 1,
        "r": 2,
    },
    "held": ["o0"],
}
TEACHERS = {"clusters": FOUND["clusters"], "test": ["a", "b"]}


def measure(path: Path, wins: dict[str, int], games: int = 16) -> None:
    """A measure as `evaluate-suite` writes it: wins of ``games`` against each opponent."""
    by_opponent = {
        opponent: {"games": games, "wins": won, "losses": games - won}
        for opponent, won in wins.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"evaluation_suite": {"case": {"by_opponent": by_opponent}}}
    path.write_text(json.dumps({"records": [record]}), encoding="utf8")


def made(tmp: Path, control: int, first: int, drawn: int) -> None:
    """Measures where batch seven wins 4 of 16 against every opponent, the champion 12,
    and the control and the arms the wins given, every opponent alike but a few."""
    for cluster, deck in ((0, "a"), (1, "b")):
        measure(tmp / "champions" / deck / "start.json", {o: 4 for o in OPPONENTS})
        measure(tmp / "champions" / deck / "clusters-960.json", {o: 12 for o in OPPONENTS})
        for name, wins in (("control", control), ("out/first", first), ("out/drawn", drawn)):
            # A little spread over the opponents, so that the errors are not 0.
            told = {o: wins + (index % 3) - 1 for index, o in enumerate(OPPONENTS)}
            measure(tmp / name / f"cluster-{cluster}" / deck / "student-512.json", told)
    for name in ("control", "out/first", "out/drawn"):
        measure(tmp / name / "others" / "r" / "start.json", {o: 8 for o in OPPONENTS})
        measure(tmp / name / "others" / "r" / "student-512.json", {o: 8 for o in OPPONENTS})


def test_the_arms_are_read_against_the_control_and_each_other(tmp_path):
    made(tmp_path, control=10, first=8, drawn=11)
    result = read.report(
        FOUND,
        TEACHERS,
        tmp_path / "champions",
        tmp_path / "control",
        tmp_path / "out",
        ["first", "drawn"],
        [512],
    )
    told = result["points"][512]
    # The control keeps some 6 of the champions' 8 sixteenths (its spread over the
    # opponents aside), as its own report tells it.
    assert abs(told["control"]["share"] - 0.75) < 0.01
    assert told["arms"]["first"]["reading"] == "keeps less"
    assert told["arms"]["drawn"]["reading"] == "keeps more"
    assert told["drawn against first"]["reading"] == "keeps more"
    assert abs(told["drawn against first"]["against"][0] - 3 / 16) < 1e-9
    assert told["arms"]["first"]["rest reading"] == "holds"
    assert "drawing keeps more" in read.shown(result)


def test_an_arm_no_different_from_the_control_is_not_told_apart(tmp_path):
    made(tmp_path, control=10, first=10, drawn=10)
    result = read.report(
        FOUND,
        TEACHERS,
        tmp_path / "champions",
        tmp_path / "control",
        tmp_path / "out",
        ["first", "drawn"],
        [512],
    )
    told = result["points"][512]
    assert told["arms"]["first"]["reading"] == "not told apart"
    assert told["drawn against first"]["reading"] == "not told apart"


def test_the_marks_are_two_standard_errors():
    assert read.reading((0.03, 0.01)) == "keeps more"
    assert read.reading((-0.03, 0.01)) == "keeps less"
    assert read.reading((0.019, 0.01)) == "not told apart"

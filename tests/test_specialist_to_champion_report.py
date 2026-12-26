"""The report on a specialist trained on as a champion."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

TOOL = Path(__file__).parents[1] / "tools" / "specialist_to_champion_report.py"
spec = importlib.util.spec_from_file_location("specialist_to_champion_report", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def write(out: Path, arm: str, point: int, pairing: int, field: int) -> None:
    """A measure of 1,000 games a case, so many of them won."""
    lists = [{"name": "near", "opponent": "a"}, {"name": "others", "opponent": "b,c,d"}]
    (out / "suite.json").write_text(json.dumps({"cases": lists}))
    cases = {
        case: {"outcomes": ["win"] * won + ["loss"] * (1000 - won)}
        for case, won in (("pairing", pairing), ("near", field), ("others", field))
    }
    file = out / arm / f"{point}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))


@pytest.mark.parametrize(
    ("pairing", "field", "words"),
    [
        (680, 530, ("0.90 is there at 1000: it lasts", "a better start")),
        (570, 500, ("0.35 is there at 1000: a part of it lasts", "no better a start")),
        (520, 480, ("0.10 is there at 1000: it is gone", "a worse start")),
    ],
)
def test_the_marks_read_what_is_left_of_the_lead(tmp_path, pairing, field, words):
    write(tmp_path, "specialist", 0, 700, 500)
    write(tmp_path, "plain", 0, 500, 500)
    write(tmp_path, "specialist", 1000, pairing, field)
    write(tmp_path, "plain", 1000, 500, 500)
    told = tool.report(tmp_path, [500, 1000])
    assert "+20.00" in told and all(word in told for word in words)


def test_a_kind_weighs_the_square_root_of_its_lists():
    found = tool.weights({"a": 1, "b": 2, "c": 2, "d": 2, "e": 2}, "monarch")
    assert sum(found.values()) == pytest.approx(1)
    assert found["monarch>b"] * 4 == pytest.approx(2 * found["monarch>a"])


def test_the_suite_holds_the_pairing_and_every_list():
    kinds = {"b": 1, "a": 2, "c": 3}
    found = tool.suite(kinds, "monarch", "blackwing", [3], 4096, [40, 8])
    pairing, near, others = found["cases"]
    assert (pairing["opponent"], pairing["games"]) == ("blackwing", 4096)
    assert (near["opponent"], near["games"]) == ("c", 40)
    assert (others["opponent"], others["games"], others["learner"]) == ("a,b", 8, "monarch")

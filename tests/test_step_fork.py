"""`tools/step_fork.py`: the arms' gains over batch seven, over their champion at 960 and over
the control, and the record's rules, on measures whose gains are known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location("step_fork", ROOT / "tools/step_fork.py")
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)

GAMES = 16
# `a1`, `a2` in cluster 0, `b1` and the held-out `h1` in 1; the champions of `x` and `y`.
FOUND = {"clusters": {"a1": 0, "a2": 0, "b1": 1, "h1": 1}, "held": ["h1"], "test": ["x", "y"]}
START = {"a1": 0.5, "a2": 0.5, "b1": 0.5, "h1": 0.5}
MADE = {"a1": 0.5625, "a2": 0.5625, "b1": 0.5625, "h1": 0.5}
CONTROL = {"a1": 0.625, "a2": 0.625, "b1": 0.625, "h1": 0.5}
AHEAD = {"a1": 0.6875, "a2": 0.6875, "b1": 0.6875, "h1": 0.5}
SUITE = {"cases": [{"name": "x-vs-met"}]}


def write(path: Path, played: Path, held: Path, rates: dict, suite: dict = SUITE) -> None:
    """A measure of `played` against `held` winning `rates`, on its own copy of `suite`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "suite.json").write_text(json.dumps(suite))
    by_opponent = {
        o: {"games": GAMES, "wins": round(r * GAMES), "losses": GAMES - round(r * GAMES)}
        for o, r in rates.items()
    }
    found = {
        "seed": 2012,
        "suite": str(path.parent / "suite.json"),
        "opponent_checkpoint": {"path": str(held)},
        "records": [
            {
                "checkpoint": str(played),
                "evaluation_suite": {"x-vs-met": {"by_opponent": by_opponent}},
            }
        ],
    }
    path.write_text(json.dumps(found))


def laid(tmp_path: Path, arms: dict[str, dict]) -> dict[str, Path]:
    start = tmp_path / "runs" / "b7" / "3840.pt"
    champions = tmp_path / "runs" / "cluster-champions"
    runs = tmp_path / "runs" / "step-fork"
    measured = tmp_path / "analysis" / "measured"
    out = tmp_path / "analysis" / "step-fork"
    for deck in FOUND["test"]:
        write(measured / deck / "start.json", start, start, START)
        made = champions / f"{deck}-clusters-mean" / "960.pt"
        write(measured / deck / "clusters-960.json", made, start, MADE)
        for arm, rates in arms.items():
            mean = runs / arm / f"{deck}-clusters-mean" / "1920.pt"
            write(out / arm / deck / "clusters-1920.json", mean, start, rates)
    return {"start": start, "champions": champions, "runs": runs, "measured": measured, "out": out}


def read(paths: dict[str, Path], arms: list[str]) -> dict:
    return tool.report(
        FOUND,
        paths["out"],
        paths["measured"],
        paths["champions"],
        paths["runs"],
        paths["start"],
        arms,
    )


def test_each_arm_is_read_over_batch_seven_its_champion_and_the_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": CONTROL, "low": AHEAD, "drop": CONTROL}
    result = read(laid(tmp_path, arms), list(arms))
    control, low = result["arms"]["control"], result["arms"]["low"]
    # Each cluster alike: cluster 0 (a1, a2) and cluster 1 (b1), the held-out h1 left out.
    assert control["over start"]["value"][0] == pytest.approx(0.125)
    assert control["over made"]["value"][0] == pytest.approx(0.0625)
    assert "over control" not in control
    assert low["over control"]["value"][0] == pytest.approx(0.0625)
    assert low["over control"]["decks"] == 2
    assert result["decks"]["x"][960][0] == pytest.approx(0.0625)
    assert result["rules"][0] == "into the recipe: low, +6.25 points over the control"
    assert "two runs of the recipe +0.00 ± 0.00 points apart" in result["rules"]
    text = tool.shown(result)
    assert "low (2 decks)" in text
    assert "+1.00 of the control's doubling" in text
    assert result["missing"] == []


def test_arms_as_good_as_the_control_tell_the_step_is_not_the_lever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "low": CONTROL, "small": CONTROL}
    result = read(laid(tmp_path, arms), list(arms))
    assert result["rules"] == [
        "the step is not the lever: every arm within half a point of the control"
    ]


def test_two_runs_of_the_recipe_far_apart_ask_for_more_decks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": AHEAD, "low": CONTROL}
    rules = read(laid(tmp_path, arms), list(arms))["rules"]
    assert any(rule.endswith("needs twice the decks") for rule in rules)


def test_a_measure_not_yet_made_is_named_and_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    paths = laid(tmp_path, {"control": CONTROL})
    result = read(paths, ["control", "low"])
    assert result["missing"] == ["low x", "low y"]
    assert result["rules"] == ["not decided"]
    assert "Not yet measured: low x, low y" in tool.shown(result)


def test_a_measure_on_other_deals_or_of_another_network_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    paths = laid(tmp_path, {"control": CONTROL})
    mean = paths["runs"] / "control" / "x-clusters-mean" / "1920.pt"
    elsewhere = {"cases": [{"name": "x-vs-other"}]}
    write(
        paths["out"] / "control" / "x" / "clusters-1920.json",
        mean,
        paths["start"],
        CONTROL,
        elsewhere,
    )
    with pytest.raises(SystemExit, match="other deals"):
        read(paths, ["control"])
    wrong = paths["runs"] / "control" / "x-clusters-mean" / "1440.pt"
    write(paths["out"] / "control" / "x" / "clusters-1920.json", wrong, paths["start"], CONTROL)
    with pytest.raises(SystemExit, match="not"):
        read(paths, ["control"])

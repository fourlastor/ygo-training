"""`tools/confidence_floor.py`: the floors read as the step fork's arms, their lead at the single
checkpoint of 1,440, their own duels, and the record's rules, on measures whose gains are
known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "confidence_floor", ROOT / "tools/confidence_floor.py"
)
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
BEHIND = {"a1": 0.5625, "a2": 0.5625, "b1": 0.5625, "h1": 0.5}
SUITE = {"cases": [{"name": "x-vs-met"}]}


def write(path: Path, played: Path, held: Path, rates: dict) -> None:
    """A measure of `played` against `held` winning `rates`, on its own copy of the suite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "suite.json").write_text(json.dumps(SUITE))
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


def laid(
    tmp_path: Path,
    arms: dict[str, dict],
    half: dict[str, dict],
    entropies: dict[str, float] | None = None,
) -> dict[str, Path]:
    """The measures and the runs' metrics: the floors' forced answers, or with `entropies`
    each arm's entropy of its decisions."""
    start = tmp_path / "runs" / "b7" / "3840.pt"
    champions = tmp_path / "runs" / "cluster-champions"
    runs = tmp_path / "runs" / "step-fork"
    measured = tmp_path / "analysis" / "measured"
    out = tmp_path / "analysis" / "step-fork"
    for deck in FOUND["test"]:
        write(measured / deck / "start.json", start, start, START)
        made = champions / f"{deck}-clusters-mean" / "960.pt"
        write(measured / deck / "clusters-960.json", made, start, MADE)
        for point, chosen in ((1920, arms), (1440, half)):
            for arm, rates in chosen.items():
                mean = runs / arm / f"{deck}-clusters-mean" / f"{point}.pt"
                write(out / arm / deck / f"clusters-{point}.json", mean, start, rates)
        if entropies is not None:
            for arm, entropy in entropies.items():
                metrics = runs / arm / f"{deck}-clusters" / "metrics.jsonl"
                metrics.parent.mkdir(parents=True, exist_ok=True)
                rows = [
                    {
                        "duels": 520.0,
                        "learner_win_rate": 0.5,
                        "duel_entropy": entropy,
                        "version": 83760 + n,
                    }
                    for n in range(2)
                ]
                metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
            continue
        for arm, forced in (("control", None), ("floor1", 0.6), ("floor3", 1.8)):
            metrics = runs / arm / f"{deck}-clusters" / "metrics.jsonl"
            metrics.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {"duels": 520.0, "learner_win_rate": 0.5, "version": 83760 + n} for n in range(2)
            ]
            for row in rows:
                if forced is not None:
                    row["floor_forced"] = forced * 520
                    row["learner_win_rate"] = 0.45
            metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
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


def test_a_floor_ahead_by_a_point_goes_into_the_recipe_with_its_half_and_its_duels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": CONTROL, "floor1": CONTROL, "floor3": AHEAD}
    half = {"control": CONTROL, "floor1": CONTROL, "floor3": AHEAD}
    result = read(laid(tmp_path, arms, half), list(arms))
    assert result["arms"]["floor3"]["over control"]["value"][0] == pytest.approx(0.0625)
    assert result["half"]["floor3"]["value"][0] == pytest.approx(0.0625)
    assert result["half"]["floor1"]["decks"] == 2
    assert result["duels"]["floor3"]["forced a duel"] == pytest.approx(1.8)
    assert result["duels"]["control"]["forced a duel"] == 0.0
    assert result["duels"]["floor1"]["won"] == pytest.approx(0.45)
    assert result["rules"][0] == (
        "into the recipe, and worth the slope's test: floor3, +6.25 points over the control"
    )
    text = tool.shown(result)
    assert "Over the control at the single checkpoint of 1440:" in text
    assert "1.80 answers forced a duel, 45.0% won (4 updates)" in text
    assert result["missing"] == []


def test_floors_as_good_as_the_control_are_not_the_lever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "floor1": CONTROL, "floor3": CONTROL}
    result = read(laid(tmp_path, arms, {"control": CONTROL}), list(arms))
    assert result["rules"] == ["not the lever: both arms within half a point of the control"]
    assert "floor1 x at 1440" in result["missing"]


def test_a_floor_behind_by_a_point_is_a_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": AHEAD, "floor1": CONTROL, "floor3": BEHIND}
    rules = read(laid(tmp_path, arms, {}), list(arms))["rules"]
    assert rules[0] == "a cost: floor3, -6.25 points under the control"
    assert rules[-1].endswith("needs twice the decks")


def test_entropy_arms_are_read_as_the_floors_with_the_entropy_of_their_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": CONTROL, "entropy3": AHEAD, "entropy5": BEHIND}
    half = {"control": CONTROL, "entropy3": AHEAD, "entropy5": CONTROL}
    entropies = {"control": 0.28, "seed": 0.27, "entropy3": 0.4, "entropy5": 0.55}
    result = read(laid(tmp_path, arms, half, entropies), list(arms))
    assert result["half"]["entropy3"]["value"][0] == pytest.approx(0.0625)
    assert result["half"]["entropy5"]["value"][0] == pytest.approx(0.0)
    assert result["duels"]["entropy5"]["entropy"] == pytest.approx(0.55)
    assert result["duels"]["control"]["entropy"] == pytest.approx(0.28)
    assert result["rules"][:2] == [
        "into the recipe, and worth the slope's test: entropy3, +6.25 points over the control",
        "a cost: entropy5, -6.25 points under the control",
    ]
    text = tool.shown(result)
    assert "entropy5: 50.0% won (4 updates), entropy of its decisions 0.550" in text
    assert "forced" not in text
    assert result["missing"] == []


def test_the_results_are_kept_under_their_own_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": CONTROL, "entropy3": CONTROL, "entropy5": CONTROL}
    paths = laid(tmp_path, arms, {}, {arm: 0.3 for arm in arms})
    clusters = tmp_path / "clusters.json"
    clusters.write_text(json.dumps(FOUND))
    argv = ["confidence_floor.py", "report", str(clusters), str(paths["out"])]
    for flag in ("measured", "champions", "runs", "start"):
        argv += [f"--{flag}", str(paths[flag])]
    argv += ["--arms", *arms, "--name", "entropy-report"]
    monkeypatch.setattr(sys, "argv", argv)
    tool.main()
    kept = json.loads((paths["out"] / "entropy-report.json").read_text())
    assert kept["rules"][0] == "not the lever: both arms within half a point of the control"
    assert not (paths["out"] / "floor-report.json").exists()

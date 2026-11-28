"""`tools/champion_extended.py`: a champion's gain at each length, on measures whose gains
are known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "champion_extended", ROOT / "tools/champion_extended.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)

GAMES = 16
# `a1`, `a2` in cluster 0; `b1` and the held-out `h1`, `h2` in 1.
FOUND = {"clusters": {"a1": 0, "a2": 0, "b1": 1, "h1": 1, "h2": 1}, "held": ["h1", "h2"]}
START = {"a1": 0.5, "a2": 0.5, "b1": 0.5, "h1": 0.5, "h2": 0.5}
MADE = {"a1": 0.625, "a2": 0.5625, "b1": 0.5625, "h1": 0.5625, "h2": 0.5}
LONGER = {
    1920: {"a1": 0.6875, "a2": 0.5625, "b1": 0.625, "h1": 0.5625, "h2": 0.5625},
    3840: {"a1": 0.6875, "a2": 0.6875, "b1": 0.6875, "h1": 0.625, "h2": 0.5625},
}


def write(path: Path, played: Path, held: Path, rates: dict[str, float], seed: int = 2012) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_opponent = {
        o: {"games": GAMES, "wins": round(r * GAMES), "losses": GAMES - round(r * GAMES)}
        for o, r in rates.items()
    }
    found = {
        "seed": seed,
        "suite": str(path.parents[2] / "measured" / "x" / "suite.json"),
        "opponent_checkpoint": {"path": str(held)},
        "records": [
            {
                "checkpoint": str(played),
                "evaluation_suite": {"x-vs-met": {"by_opponent": by_opponent}},
            }
        ],
    }
    path.write_text(json.dumps(found))


def laid(tmp_path: Path, points: tuple[int, ...] = (1920, 3840)) -> dict[str, Path]:
    start = tmp_path / "runs" / "b7" / "3840.pt"
    runs = tmp_path / "second" / "runs" / "cluster-champions"
    measured = tmp_path / "analysis" / "measured"
    out = tmp_path / "analysis" / "extended"
    write(measured / "x" / "start.json", start, start, START)
    write(measured / "x" / "clusters-960.json", runs / "x-clusters-mean" / "960.pt", start, MADE)
    for point in points:
        played = runs / "x-clusters-mean" / f"{point}.pt"
        write(out / "x" / f"clusters-{point}.json", played, start, LONGER[point])
    return {"start": start, "runs": runs, "measured": measured, "out": out}


def read(paths: dict[str, Path]) -> dict:
    return tool.report(
        paths["out"], FOUND, "x", [1920, 3840], paths["start"], paths["runs"], paths["measured"]
    )


def test_each_length_is_read_over_the_start_the_champion_and_the_length_before(
    tmp_path: Path,
) -> None:
    result = read(laid(tmp_path))
    made = result["points"]["960"]
    # Cluster 0 (a1 0.125, a2 0.0625), cluster 1 (b1 0.0625): each cluster alike.
    assert made["over start"]["met"][0] == pytest.approx((0.09375 + 0.0625) / 2)
    assert made["over start"]["held"][0] == pytest.approx(0.03125)
    assert "over made" not in made
    longest = result["points"]["3840"]
    assert longest["over start"]["met"][0] == pytest.approx((0.1875 + 0.1875) / 2)
    # Over 960: a1 0.0625, a2 0.125 (cluster 0 0.09375), b1 0.125.
    assert longest["over made"]["met"][0] == pytest.approx((0.09375 + 0.125) / 2)
    assert longest["over made"]["held"][0] == pytest.approx((0.0625 + 0.0625) / 2)
    # Over 1920: a1 0, a2 0.125 (cluster 0 0.0625), b1 0.0625.
    assert longest["over previous"]["from"] == 1920
    assert longest["over previous"]["met"][0] == pytest.approx(0.0625)
    assert longest["over previous"]["held"][0] == pytest.approx(0.03125)
    text = tool.shown(result)
    assert "over itself at 960" in text
    assert "over itself at 1920" in text


def test_a_length_not_yet_measured_is_left_out(tmp_path: Path) -> None:
    result = read(laid(tmp_path, points=(1920,)))
    assert list(result["points"]) == ["960", "1920"]
    assert result["points"]["1920"]["over previous"]["from"] == 960
    assert "over itself at 960" in tool.shown(result)


def test_a_measure_of_another_network_is_refused(tmp_path: Path) -> None:
    paths = laid(tmp_path)
    wrong = paths["runs"] / "x-clusters-mean" / "3840.pt"
    write(paths["out"] / "x" / "clusters-1920.json", wrong, paths["start"], LONGER[1920])
    with pytest.raises(SystemExit, match="not"):
        read(paths)


def test_a_measure_on_other_deals_is_refused(tmp_path: Path) -> None:
    paths = laid(tmp_path)
    played = paths["runs"] / "x-clusters-mean" / "1920.pt"
    write(paths["out"] / "x" / "clusters-1920.json", played, paths["start"], LONGER[1920], 7)
    with pytest.raises(SystemExit, match="deals"):
        read(paths)


def test_the_champions_own_measure_is_needed(tmp_path: Path) -> None:
    paths = laid(tmp_path)
    (paths["measured"] / "x" / "clusters-960.json").unlink()
    with pytest.raises(SystemExit, match="own measure"):
        read(paths)

"""`tools/champion_held_report.py`: arm (c)'s champions against the current recipe's, on
numbers whose answers are known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "champion_held_report", ROOT / "tools/champion_held_report.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)

OPPONENTS = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2, "f": 2}


def measure(path: Path, won: dict[str, int], games: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = {
        "deck-vs-each": {
            "by_opponent": {
                opponent: {"wins": wins, "losses": games - wins, "games": games}
                for opponent, wins in won.items()
            }
        }
    }
    path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))


def made(tmp_path: Path, held_wins: int) -> dict:
    champions, against, out = tmp_path / "champions", tmp_path / "against", tmp_path / "out"
    measure(champions / "x" / "start.json", dict.fromkeys(OPPONENTS, 50))
    measure(champions / "x" / "clusters-960.json", dict.fromkeys(OPPONENTS, 56))
    measure(against / "x" / "itself.json", dict.fromkeys(OPPONENTS, 54))
    measure(out / "x" / "clusters-960.json", dict.fromkeys(OPPONENTS, 60))
    spread = {opponent: held_wins + (index % 3) - 1 for index, opponent in enumerate(OPPONENTS)}
    measure(out / "x" / "against-baseline.json", spread)
    for runs, wall in ((tmp_path / "runs", 9.0), (tmp_path / "baseline", 14.0)):
        (runs / "x-clusters").mkdir(parents=True)
        rows = [json.dumps({"wall_seconds": wall + step}) for step in range(5)]
        (runs / "x-clusters" / "metrics.jsonl").write_text("\n".join(rows) + "\n")
    found = {"clusters": OPPONENTS, "held": []}
    return tool.report(
        found, champions, against, out, ["x"], tmp_path / "runs", tmp_path / "baseline"
    )


def test_a_champion_that_beats_the_current_ones_opponent_more_is_stronger(tmp_path: Path) -> None:
    result = made(tmp_path, 58)
    assert result["reading"] == "stronger"
    assert result["against_start"][0] > 0
    assert result["decks"]["x"]["seconds"] == (12.0, 17.0)
    assert "is stronger" in tool.shown(result)


def test_one_that_beats_it_less_is_weaker_and_as_much_not_told_apart(tmp_path: Path) -> None:
    assert made(tmp_path / "less", 50)["reading"] == "weaker"
    assert made(tmp_path / "same", 54)["reading"] == "not told apart"

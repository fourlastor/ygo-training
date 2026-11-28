"""`tools/backrow_cap.py`: the cap on a champion's backrow, and its report on measures whose
gains are known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location("backrow_cap", ROOT / "tools/backrow_cap.py")
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)


def card(controller: int, location: int, position: int) -> dict:
    return {"controller": controller, "location": location, "position": position, "code": 1}


def test_the_backrow_counts_the_seats_own_face_down_spells_and_traps() -> None:
    view = {
        "cards": [
            card(0, 4, 8),  # its own, set
            card(0, 4, 2),  # its own, set (face-down attack bits)
            card(0, 4, 1),  # its own, face-up
            card(1, 4, 8),  # the opponent's, set
            card(0, 3, 8),  # its own monster, set
            card(0, 2, 0),  # in its hand
        ]
    }
    assert tool.backrow(view) == 2


def test_the_cap_takes_away_only_the_answers_that_set_a_spell_or_trap() -> None:
    scores = np.array([1.0, 3.0, 2.0, -np.inf])
    kinds = ["EndTurn", "SetSpellTrap", "SetSpellTrap", "Activate"]
    offered = np.array([True, True, True, False])
    kept = tool.capped(scores, kinds, offered)
    assert kept is not None and int(kept.argmax()) == 0
    assert kept[0] == 1.0
    # Where only setting is offered, or nothing sets, the answers stay as they are.
    assert tool.capped(scores, kinds, np.array([False, True, True, False])) is None
    assert tool.capped(scores, ["EndTurn", "Activate", "Activate", "Activate"], offered) is None


def test_a_suite_is_dealt_as_evaluate_suite_deals_it() -> None:
    suite = {
        "cases": [
            {
                "name": "met",
                "learner": "x",
                "opponent": "a,b",
                "opponent_policy": "checkpoint",
                "games": 2,
            },
            {
                "name": "held",
                "learner": "x",
                "opponent": "h",
                "opponent_policy": "checkpoint",
                "games": 2,
            },
        ]
    }
    games = tool.dealt(suite, 2012)
    assert [(g["case"], g["opponent"], g["learner_player"], g["seed"]) for g in games] == [
        ("met", "a", 0, 2012),
        ("met", "a", 1, 2013),
        ("met", "b", 0, 2012 + 10_000),
        ("met", "b", 1, 2012 + 10_001),
        ("held", "h", 0, 2012 + 10_000_000),
        ("held", "h", 1, 2012 + 10_000_001),
    ]


FOUND = {"clusters": {"a": 0, "b": 0, "c": 1, "h": 1}, "held": ["h"]}
GAMES = 16


def write(path: Path, played: Path, held: Path, wins: dict[str, int], bites: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = {}
    for name, opponents in (("met", ("a", "b", "c")), ("held", ("h",))):
        outcomes = []
        by_opponent = {}
        for o in opponents:
            outcomes += ["win"] * wins[o] + ["loss"] * (GAMES - wins[o])
            by_opponent[o] = {"games": GAMES, "wins": wins[o], "losses": GAMES - wins[o]}
        cases[name] = {
            "games": GAMES * len(opponents),
            "bites": bites if name == "met" else 0,
            "outcomes": outcomes,
            "by_opponent": by_opponent,
        }
    found = {
        "seed": 2012,
        "suite": "analysis/many-teachers/champions/x/suite.json",
        "opponent_checkpoint": {"path": str(held)},
        "records": [{"checkpoint": str(played), "evaluation_suite": cases}],
    }
    path.write_text(json.dumps(found))


def made(tmp_path: Path, measured_wins: dict[str, int] | None = None) -> dict:
    start = tmp_path / "runs" / "b7" / "3840.pt"
    champions = tmp_path / "runs" / "cluster-champions"
    champion = champions / "x-clusters-mean" / "960.pt"
    measured = tmp_path / "analysis" / "measured"
    out = tmp_path / "analysis" / "cap"
    uncapped = {"a": 8, "b": 8, "c": 8, "h": 8}
    write(measured / "x" / "start.json", start, start, {"a": 6, "b": 6, "c": 8, "h": 8})
    write(measured / "x" / "clusters-960.json", champion, start, measured_wins or uncapped)
    write(out / "x" / "uncapped.json", champion, start, uncapped)
    write(out / "x" / "cap-1.json", champion, start, {"a": 10, "b": 8, "c": 9, "h": 6}, bites=96)
    return tool.report(out, measured, FOUND, ["x"], [1], start, champions)


def test_the_capped_measure_is_read_against_the_uncapped_one(tmp_path: Path) -> None:
    result = made(tmp_path)
    each = result["decks"]["x"]["caps"]["1"]
    # Cluster 0: a +2/16, b 0; cluster 1: c +1/16; each cluster alike.
    assert each["met"][0] == pytest.approx((1 / 16 + 1 / 16) / 2)
    assert each["held"][0] == pytest.approx(-2 / 16)
    assert each["bites"] == pytest.approx(96 / 64)
    # The champion over the start: cluster 0 +2/16 each, cluster 1 nothing.
    assert result["decks"]["x"]["champion"][0] == pytest.approx((2 / 16 + 0) / 2)
    assert "A cap of 1" in tool.shown(result)


def test_uncapped_games_that_are_not_the_champions_own_measure_are_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="evaluate-suite's games"):
        made(tmp_path, {"a": 9, "b": 8, "c": 8, "h": 8})


def test_a_measure_made_again_here_is_the_one_held_to(tmp_path: Path) -> None:
    """Where the CUDA machine's measure parts from the uncapped games, the same champion
    measured again here by evaluate-suite is the one they are held to."""
    with pytest.raises(SystemExit, match="evaluate-suite's games"):
        made(tmp_path, {"a": 9, "b": 8, "c": 8, "h": 8})
    start = tmp_path / "runs" / "b7" / "3840.pt"
    champions = tmp_path / "runs" / "cluster-champions"
    champion = champions / "x-clusters-mean" / "960.pt"
    out = tmp_path / "analysis" / "cap"
    write(out / "x" / "evaluate-suite.json", champion, start, {"a": 8, "b": 8, "c": 8, "h": 8})
    result = tool.report(
        out, tmp_path / "analysis" / "measured", FOUND, ["x"], [1], start, champions
    )
    assert result["decks"]["x"]["held_to"].endswith("cap/x/evaluate-suite.json")

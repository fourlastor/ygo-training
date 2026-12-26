"""`tools/what_changes_the_play_report.py`: a theme's champion made with one change read beside the
plain one, by the readings of experiments/2026-12-25-what-changes-the-play.md, on searches, measures
and answers whose readings are known."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import what_changes_the_play_report as tool
from test_champion_from_nothing_report import decision, searched
from test_theme_champion_report import lists, measure

GAMES = 200
OWN = ["tl-00011", "tl-00012", "tl-00013", "tl-00014"]
NEW = ["tl-00021", "tl-00022"]


def answers(path: Path, moves: dict[str, tuple[float, float]]) -> None:
    """What networks would play at a search's decisions: by network, how far its odds of the
    search's answer moved from the start's at the large mistakes and where it is no better."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def chances(odds: float) -> list[float]:
        return [0, math.exp(odds) / 2, 0.5, 0.0]

    path.write_text(
        json.dumps(
            {
                "decisions": [
                    {
                        "game": game,
                        "before": 7,
                        "first": 0,
                        "chosen": 1 if game % 4 else 0,
                        # Of four games one kept its first choice; one lead is between the two.
                        "lead": [None, 0.2, 0.01, 0.07][game % 4],
                        "asked": {
                            "start": chances(-2.0),
                            **{
                                name: chances(-2.0 + (at if game % 4 == 1 else off))
                                for name, (at, off) in moves.items()
                            },
                        },
                    }
                    for game in range(80)
                ]
            }
        )
    )


def champion(folder: Path, large: int, rate: float, new: float, moves) -> None:
    """A theme's champion: LARGE large mistakes in its search's games, its share of the games with
    the lists it trained on and with the new ones, and how its odds moved."""
    lists(folder, "blackwings")
    at = folder / "blackwings" / "continued-2016" / "4000"
    measure(at / "recipe-32000.json", {**dict.fromkeys(OWN, rate), **dict.fromkeys(NEW, new)})
    # A third of them at chain windows, the rest commands of the Main Phase.
    left = [decision(game, "Idle" if game % 3 else "Chain", 0.15) for game in range(large)]
    searched(at / "search.json", [(0.0, 1.0)] * GAMES, left)
    answers(folder / "blackwings" / "taken" / "16000" / "asked.json", moves)


def test_an_arm_is_read_beside_the_plain_champion(tmp_path, capsys, monkeypatch):
    plain, arms = tmp_path / "plain", tmp_path / "arms"
    champion(plain, 110, 53.0, 40.0, {"continued-2016-1000": (0.3, 0.1)})
    champion(arms / "drills", 60, 55.5, 60.0, {"continued-2016-1000": (0.9, 0.2)})
    champion(arms / "calm", 105, 51.0, 40.0, {"continued-2016-1000": (0.3, 0.15)})
    monkeypatch.setattr(
        sys,
        "argv",
        ["report", "--folder", str(arms), "--plain", str(plain), "--output", str(arms / "r.json")],
    )
    tool.main()
    told = capsys.readouterr().out
    found = {arm: of["blackwings"] for arm, of in json.loads((arms / "r.json").read_text()).items()}
    assert list(found) == ["calm", "drills"]

    drills, calm = found["drills"], found["calm"]
    assert drills["search"]["arm"]["large"][0] == pytest.approx(0.3)
    assert drills["search"]["less"]["large"][0] == pytest.approx(-0.25)
    assert drills["search"]["reading"] == "it pays"
    # By the kind of decision: 40 and 20 of its 60, 73 and 37 of the plain champion's 110.
    assert drills["search"]["less"]["main"][0] == pytest.approx((40 - 73) / GAMES)
    assert drills["search"]["less"]["windows"][0] == pytest.approx((20 - 37) / GAMES)
    assert "Main Phase commands 0.20, 0.36: -0.165" in told
    assert "chain windows 0.10, 0.18: -0.085" in told
    assert calm["search"]["less"]["large"][0] == pytest.approx(-0.025)
    assert calm["search"]["reading"] == "it does not"
    # The lists it trained on alone: the new ones, far apart, are not read.
    assert drills["points"]["4000"]["less"][0] == pytest.approx(2.5)
    assert drills["points"]["4000"]["reading"] == "stronger"
    assert calm["points"]["4000"]["reading"] == "weaker"
    # At the large mistakes less where the other answer is no better, a lead between left out.
    odds = drills["odds"]["continued-2016-1000"]
    assert odds["arm"][0] == pytest.approx(0.7) and odds["plain"][0] == pytest.approx(0.2)
    assert odds["less"][0] == pytest.approx(0.5)
    assert calm["odds"]["continued-2016-1000"]["less"][0] == pytest.approx(-0.05)
    assert "(an early look goes on)" in told and "(an early look stops)" in told


def test_a_reading_is_of_the_numbers_told_and_their_error():
    assert tool.mistakes((-0.10, 0.045)) == "it pays"
    assert tool.mistakes((-0.10, 0.06)) == "perhaps"
    assert tool.mistakes((-0.06, 0.02)) == "perhaps"
    assert tool.mistakes((-0.04, 0.01)) == tool.mistakes((0.2, 0.05)) == "it does not"
    assert [tool.strength(gap) for gap in (-1.5, -1.4, 1.9, 2.0)] == [
        "weaker",
        "no weaker",
        "no weaker",
        "stronger",
    ]


def test_an_arm_not_yet_searched_is_read_by_what_there_is(tmp_path):
    plain, arm = tmp_path / "plain", tmp_path / "arm"
    champion(plain, 50, 53.0, 40.0, {"continued-2016-1000": (0.3, 0.1)})
    lists(arm, "blackwings")
    answers(
        arm / "blackwings" / "taken" / "16000" / "asked.json", {"continued-2016-1000": (0.3, 0.1)}
    )
    told = tool.read(tool.Theme(arm / "blackwings"), tool.Theme(plain / "blackwings"))
    assert "search" not in told and not told["points"]
    assert told["odds"]["continued-2016-1000"]["less"][0] == pytest.approx(0.0)


def test_an_arm_that_makes_the_last_updates_again_is_read_by_all_of_them(tmp_path):
    """Its 1,000 updates are a champion's last of 4,000: its search, its measure and its answers
    after them are read beside the plain champion's at 4,000."""
    plain, arms = tmp_path / "plain", tmp_path / "arms"
    asked = {"continued-2016-4000": (0.3, 0.1), "continued-2016-1000": (5.0, 0.0)}
    champion(plain, 110, 53.0, 40.0, asked)
    champion(arms / "released", 60, 55.5, 60.0, {"continued-2016-1000": (0.9, 0.2)})
    at = arms / "released/blackwings/continued-2016"
    (at / "4000").rename(at / "1000")
    folders = arms / "released/blackwings", plain / "blackwings"
    told = tool.read(*map(tool.Theme, folders), tool.begun("released"))
    assert told["search"]["less"]["large"][0] == pytest.approx(-0.25)
    assert list(told["points"]) == [4000] and told["points"][4000]["reading"] == "stronger"
    # The plain champion's own at 1,000 are of another age.
    assert list(told["odds"]) == ["continued-2016-4000"]
    assert told["odds"]["continued-2016-4000"]["less"][0] == pytest.approx(0.5)
    arms_begun = {"calm": 0, "released": 3000, "calm+released": 3000, "settled": 3000}
    assert {arm: tool.begun(arm) for arm in arms_begun} == arms_begun


def test_an_arm_searched_again_is_read_on_all_the_games(tmp_path, capsys):
    """A search on other deals is read beside the plain champion's on them, and the two together
    as one of all their games; one the plain champion was not searched on is left out."""
    plain, arm = tmp_path / "plain", tmp_path / "arm"
    asked = {"continued-2016-1000": (0.3, 0.1)}
    champion(plain, 110, 53.0, 40.0, asked)
    champion(arm, 95, 53.0, 40.0, asked)
    at = "blackwings/continued-2016/4000"
    for folder, large in ((plain, 100), (arm, 65)):
        left = [decision(game, "Chain", 0.15) for game in range(large)]
        searched(folder / at / "search-7012.json", [(0.0, 1.0)] * GAMES, left)
    searched(arm / at / "search-9012.json", [(0.0, 1.0)] * GAMES, [])
    told = tool.read(tool.Theme(arm / "blackwings"), tool.Theme(plain / "blackwings"))
    assert told["search"]["less"]["large"][0] == pytest.approx(-0.075)
    assert told["search"]["reading"] == "perhaps"
    assert list(told["again"]) == ["7012"]
    assert told["again"]["7012"]["less"]["large"][0] == pytest.approx(-0.175)
    whole = told["searches"]
    assert whole["less"]["large"][0] == pytest.approx(-0.125)
    assert whole["less"]["large"][1] < told["search"]["less"]["large"][1] * 1.2
    assert whole["arm"]["large"][0] == pytest.approx((95 + 65) / (2 * GAMES))
    assert whole["reading"] == "it pays"
    lines = tool.lines_of("drills", "blackwings", told)
    assert sum("large mistakes a game" in line for line in lines) == 3
    assert any(line.startswith("  on all of them, large mistakes a game 0.40") for line in lines)

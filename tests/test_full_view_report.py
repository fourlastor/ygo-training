"""`tools/full_view_report.py`: a champion shown all a player can tell beside the same one shown what
its seat keeps, on measures and searches whose answers are known."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import full_view_report as tool
from champion_from_nothing_report import OPPONENTS, THIRD

DECK = "tl-00001"
LISTS = [f"tl-{number:05d}" for number in range(1, 9)]
GAMES = 200


def measure(path: Path, rate: float, bent: float = 0.0) -> None:
    """A measure's file: the deck's share against each list, ``bent`` points more or less by turns."""
    told = {}
    for place, other in enumerate(LISTS):
        wins = round(GAMES * (rate + (bent if place % 2 else -bent)) / 100)
        told[other] = {"wins": wins, "losses": GAMES - wins, "games": GAMES}
    path.parent.mkdir(parents=True, exist_ok=True)
    case = {f"{DECK}-vs-met-checkpoint": {"by_opponent": told}}
    path.write_text(json.dumps({"records": [{"evaluation_suite": case}]}))


def searched(path: Path, large: list[int]) -> None:
    """A search of as many games as ``large``, all lost at the first choice and won searched, each with
    so many large mistakes and a decision the search kept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    decisions = []
    for game, count in enumerate(large):
        for lead in [0.2] * count + [None]:
            decisions.append(
                {
                    "game": game,
                    "kind": "Chain",
                    "first": 0,
                    "chosen": 0 if lead is None else 1,
                    "candidates": [
                        {"answer": 0, "kind": "Pass", "chance": 0.9},
                        {"answer": 1, "kind": "Activate", "chance": 0.1},
                    ],
                    **({} if lead is None else {"judged": {"lead": lead, "worlds": 32}}),
                }
            )
    games = [{"index": index, "plain": 0.0, "searched": 1.0} for index in range(len(large))]
    path.write_text(json.dumps({"games": games, "decisions": decisions}))


def both(folder: Path, full: list[int], kept: list[int]) -> None:
    searched(folder / "full-2016/4000/search.json", full)
    searched(folder / "nothing-2016/4000/search.json", kept)


@pytest.mark.parametrize(
    ("difference", "error", "verdict"),
    [
        (-0.16, 0.05, "FEWER"),
        (-0.15, 0.05, "PERHAPS"),
        (-0.11, 0.05, "PERHAPS"),
        (-0.10, 0.05, "NOT TOLD APART"),
        (0.20, 0.05, "NOT TOLD APART"),
    ],
)
def test_the_mark(difference: float, error: float, verdict: str) -> None:
    assert tool.fewer((difference, error)) == verdict


def test_fewer_large_mistakes_on_the_same_deals(tmp_path: Path) -> None:
    folder = tmp_path / DECK
    # One fewer in each game but one of the twelve.
    both(folder, [1] * 11 + [2], [2] * 12)
    for point, ours, theirs in ((500, 20.0, 20.0), (4000, 55.0, 50.0)):
        measure(folder / f"full-2016/{point}/{THIRD}.json", ours)
        measure(folder / f"nothing-2016/{point}/{THIRD}.json", theirs)
    told = tool.read([folder], 2016, 4000)
    large = told["large"]
    assert large["difference"] == pytest.approx(-11 / 12)
    assert large["error"] == pytest.approx(math.sqrt((11 / 12) * (1 / 12) / 11))
    assert large["verdict"] == "FEWER"
    # Five points stronger, which the recipe's own run leaves a tenth fewer a game.
    course = {point: pair[0] for point, pair in told["stronger"][THIRD].items()}
    assert course == pytest.approx({500: 0.0, 4000: 5.0})
    assert large["by strength"] == pytest.approx(-0.1)
    assert large["beside strength"][0] == pytest.approx(-11 / 12 + 0.1)
    # The three opponents are told only where all are measured.
    assert told["stronger"]["alike"] == {}
    full, kept = (told["networks"][f"{way}-2016"] for way in ("full", "nothing"))
    assert (full["games"], kept["games"]) == (12, 12)
    assert full["large"][0] == pytest.approx(13 / 12) and kept["large"][0] == 2.0
    # The lead judged a hundred decisions: 20 points at two of every three of the other's.
    assert kept["each"][0] == pytest.approx(100 * 20 * 2 / 3)
    text = "\n".join(tool.lines_of(told))
    assert "-0.92 ± 0.08: FEWER\n" in text
    assert "4,000 +5.0 ± 0.0" in text
    assert "-0.10 of it as many points stronger explain" in text
    assert json.loads(json.dumps(told))


def test_the_strength_errs_by_its_games_too(tmp_path: Path) -> None:
    folder = tmp_path / DECK
    both(folder, [1, 2] * 6, [2] * 12)
    for opponent in OPPONENTS:
        measure(folder / f"full-2016/4000/{opponent}.json", 55.0, bent=10.0)
        measure(folder / f"nothing-2016/4000/{opponent}.json", 50.0)
    told = tool.read([folder], 2016, 4000)
    # Ten points about their mean by turns, over the eight lists.
    error = 10.0 * math.sqrt(8 / 7) / math.sqrt(8)
    assert told["stronger"][THIRD][4000] == (pytest.approx(5.0), pytest.approx(error))
    assert told["stronger"]["alike"][4000] == (pytest.approx(5.0), pytest.approx(error))
    large = told["large"]
    assert large["beside strength"][1] == pytest.approx(
        math.hypot(large["error"], tool.FEWER_A_POINT * error)
    )


def test_a_difference_between_the_marks_asks_for_other_deals_and_is_read_on_both(
    tmp_path: Path,
) -> None:
    first, again = tmp_path / DECK, tmp_path / "again" / DECK
    # Seven of twenty-four games with one fewer and one with one more: 2.3 errors under zero.
    both(first, [0] * 7 + [2] + [1] * 16, [1] * 24)
    told = tool.read([first], 2016, 4000)
    assert told["large"]["verdict"] == "PERHAPS"
    assert "fewer at most; to be searched again on other deals" in "\n".join(tool.lines_of(told))
    # On other deals as many again: the same mean, its error less by the square root of two.
    both(again, [0] * 7 + [2] + [1] * 16, [1] * 24)
    whole = tool.read([first, again], 2016, 4000)
    assert whole["networks"]["full-2016"]["games"] == 48
    assert whole["large"]["difference"] == pytest.approx(told["large"]["difference"])
    assert whole["large"]["error"] == pytest.approx(
        told["large"]["error"] * math.sqrt(23 / 24 * 48 / 47 / 2)
    )
    assert whole["large"]["verdict"] == "FEWER"
    assert "2 sets of deals" in "\n".join(tool.lines_of(whole))


def test_the_other_champion_is_told_as_it_goes_on(tmp_path: Path) -> None:
    folder = tmp_path / DECK
    both(folder, [1, 1], [1, 1])
    searched(folder / "nothing-2016/8000/search.json", [1, 0])
    for point, rate in ((4000, 42.0), (8000, 50.0)):
        measure(folder / f"nothing-2016/{point}/{THIRD}.json", rate)
    told = tool.read([folder], 2016, 4000)
    assert {
        point: (there["won"][0], there["large"][0]) for point, there in told["grown"].items()
    } == {
        4000: (42.0, 1.0),
        8000: (50.0, 0.5),
    }
    # The full view's is not measured: no strength is told, nor what it explains.
    assert "beside strength" not in told["large"]
    text = "\n".join(tool.lines_of(told))
    assert "against the recipe's  not measured yet" in text
    assert " 8,000 updates: wins 50.0 ± 0.0, large mistakes 0.50 ± 0.50 a game" in text


def test_a_search_not_made_is_named(tmp_path: Path) -> None:
    searched(tmp_path / DECK / "nothing-2016/4000/search.json", [1, 1])
    with pytest.raises(SystemExit, match=r"not searched yet: .*full-2016/4000/search\.json"):
        tool.read([tmp_path / DECK], 2016, 4000)

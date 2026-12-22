"""`tools/champion_from_nothing_report.py`: champions from nothing read beside the network of
every list, on measures whose answers are known."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import champion_from_nothing_report as tool

COMMON, RARE = "tl-00001", "tl-00009"
LISTS = [f"tl-{number:05d}" for number in range(1, 10)]
# Four lists of the common deck's kind, four of another, and the rare deck alone.
KINDS = {
    "clusters": {
        name: 1 if place < 4 else 2 if place < 8 else 3 for place, name in enumerate(LISTS)
    }
}
KINDS["held"] = []
GAMES = 200


def measure(path: Path, deck: str, rate: float, bent: float = 0.0) -> None:
    """A measure's file: the deck's share against each list, ``rate`` points and ``bent`` more or
    less by turns, so that the mean over eight of the nine stays."""
    told = {}
    for place, other in enumerate(LISTS):
        bend = 0.0 if place == 8 else bent if place % 2 else -bent
        wins = round(GAMES * (rate + bend) / 100)
        told[other] = {"wins": wins, "losses": GAMES - wins, "games": GAMES}
    path.parent.mkdir(parents=True, exist_ok=True)
    case = {f"{deck}-vs-met-checkpoint": {"by_opponent": told}}
    path.write_text(json.dumps({"records": [{"evaluation_suite": case}]}))


def measured(
    out: Path, deck: str, champions: dict[int, tuple[float, float]], taken: dict[int, float]
) -> None:
    """The deck's folder: the two champions from nothing by point, `taken` by point, the other
    networks of every list half a point about it by turns."""
    for point, both in champions.items():
        for seed, rate in zip((2016, 2020), both, strict=True):
            for opponent in tool.OPPONENTS:
                measure(out / deck / f"nothing-{seed}/{point}/{opponent}.json", deck, rate)
    for point, rate in taken.items():
        for opponent in tool.OPPONENTS:
            measure(out / deck / f"taken/{point}/{opponent}.json", deck, rate)
    for point in (tool.END, tool.LAST):
        for place, name in enumerate(tool.OTHERS):
            rate = taken[point] + (0.5 if place % 2 else -0.5)
            for opponent in tool.OPPONENTS:
                measure(out / deck / f"{name}/{point}/{opponent}.json", deck, rate)


def test_a_mean_over_the_lists_and_its_error() -> None:
    values = {"a": 1.0, "b": 3.0, "c": 5.0}
    mean, error = tool.over_lists(values)
    assert mean == 3.0
    assert error == pytest.approx(2.0 / math.sqrt(3))
    # By weights: a list twice another's.
    assert tool.over_lists(values, {"a": 2.0, "b": 1.0, "c": 1.0})[0] == pytest.approx(2.5)


def test_the_spread_of_runs_is_pooled_about_each_groups_own_mean() -> None:
    # Two pairs: 2 and 4 points apart, whatever the pairs' own levels.
    assert tool.spread([[50.0, 52.0], [10.0, 14.0]]) == pytest.approx(math.sqrt((2 + 8) / 2))
    # Never under the floor, nor where no run is made twice.
    assert tool.spread([[50.0, 50.1]]) == tool.FLOOR
    assert tool.spread([[50.0], []]) == tool.FLOOR


def test_the_update_at_which_a_course_passes_a_rate() -> None:
    course = [(500, 40.0), (1000, 48.0), (2000, 52.0)]
    # Halfway between two points in the rate is halfway in the doubling between them.
    assert tool.passes(course, 50.0) == pytest.approx(1000 * math.sqrt(2))
    assert tool.passes(course, 30.0) == 500
    assert tool.passes(course, 60.0) is None


@pytest.mark.parametrize(("run", "lever", "count"), [(0.5, 1.0, 2), (1.0, 1.0, 8), (1.0, 2.0, 2)])
def test_how_many_champions_a_side_tell_a_lever(run: float, lever: float, count: int) -> None:
    assert tool.a_side(run, lever) == count
    # Their difference then errs by half the lever at most.
    assert 2 * run * math.sqrt(2 / count) <= lever + 1e-9


def test_a_champion_well_over_costs_and_pays(tmp_path: Path) -> None:
    measured(
        tmp_path,
        COMMON,
        {1500: (61.0, 62.0), 4000: (66.0, 67.0)},
        {1500: 48.0, 4000: 52.0, 16000: 56.0},
    )
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    cost = told["cost"][COMMON]
    assert cost["difference"] == pytest.approx(14.5)
    # The champions' pair, half a point about its mean, at its floor of 0.71; the five others'
    # spread about theirs. No list differs from another: the games' error is nothing.
    champions, others = math.sqrt(0.5), math.sqrt(1.2 / 4)
    assert told["champions"]["nothing 4000"] == pytest.approx(champions)
    assert told["every list"][COMMON][4000] == pytest.approx(others)
    assert cost["games"] == pytest.approx(0.0)
    assert cost["error"] == pytest.approx(math.sqrt(champions**2 / 2 + others**2))
    assert cost["over"]
    assert cost["seeds"] == pytest.approx({"nothing-2016": 14.0, "nothing-2020": 15.0})
    # Beside all six, whose mean errs by a sixth of the variance.
    assert cost["less all"]["networks"] == 6
    assert cost["less all"]["error"] == pytest.approx(math.sqrt(champions**2 / 2 + others**2 / 6))
    pay = told["pay"][COMMON]
    assert pay["pay"] == {"early": True, "late": True}
    # Against the third alone the first point measured is over already.
    assert pay["passes"] == 1500
    assert "THEY PAY: over at 1,500 by 2 errors and over at 4,000 by more than 6 points" in text
    assert "10.7 champions for that network's duels" in text


def test_a_champion_level_with_it_is_not_told_apart_and_does_not_pay(tmp_path: Path) -> None:
    measured(
        tmp_path,
        COMMON,
        {1500: (47.0, 48.0), 4000: (52.0, 53.0)},
        {1500: 48.0, 4000: 52.0, 16000: 56.0},
    )
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    cost = told["cost"][COMMON]
    assert not cost["over"]
    assert f"NOT TOLD APART: it is at most {0.5 + 2 * cost['error']:+.1f}" in text
    assert told["pay"][COMMON]["pay"] == {"early": False, "late": False}
    assert told["pay"][COMMON]["passes"] is None
    assert "THEY DO NOT PAY: neither mark is met" in text
    assert "it does not pass it by 4,000 updates" in text


def test_over_by_the_mean_is_not_enough_where_a_seed_is_under(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {4000: (51.0, 90.0)}, {4000: 52.0, 16000: 56.0})
    told, _ = tool.report(tmp_path, KINDS, COMMON, RARE)
    assert not told["cost"][COMMON]["over"]


def test_one_champion_has_no_verdict(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {1500: (61.0, 61.0), 4000: (66.0, 66.0)}, {4000: 52.0, 16000: 56.0})
    for path in sorted((tmp_path / COMMON / "nothing-2020").glob("*/*.json")):
        path.unlink()
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    assert not told["cost"][COMMON]["over"]
    assert "one champion alone, no verdict" in text
    assert "THEY" not in text
    assert "apart" not in told


def test_the_games_error_is_of_the_lists_differences_on_the_same_deals(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {4000: (60.0, 60.0)}, {4000: 52.0, 16000: 56.0})
    for opponent in tool.OPPONENTS:
        for seed in (2016, 2020):
            measure(
                tmp_path / COMMON / f"nothing-{seed}/4000/{opponent}.json", COMMON, 60.0, bent=4.0
            )
    told, _ = tool.report(tmp_path, KINDS, COMMON, RARE)
    # Eight of the nine lists lie 4 points about the mean.
    cost = told["cost"][COMMON]
    assert cost["difference"] == pytest.approx(8.0)
    assert cost["games"] == pytest.approx(math.sqrt(8 * 16 / 8 / 9))


def test_the_other_seat_is_the_networks_share_playing_the_lists(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {4000: (66.0, 67.0)}, {4000: 52.0, 16000: 56.0})
    # The recipe wins 60 with the deck against `taken`, 70 against the champions: they play the
    # lists 10 points worse.
    measure(tmp_path / COMMON / "taken/4000/other-seat.json", COMMON, 60.0)
    for seed in (2016, 2020):
        measure(tmp_path / COMMON / f"nothing-{seed}/4000/other-seat.json", COMMON, 70.0)
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    outgrows = told["outgrows"][COMMON]
    assert outgrows["difference"] == pytest.approx(-10.0)
    assert outgrows["under"]
    assert "UNDER: it does" in text


def test_where_a_champion_begins_is_read_on_the_two_decks_alike(tmp_path: Path) -> None:
    for deck, rate in ((COMMON, 70.0), (RARE, 60.0)):
        measured(tmp_path, deck, {4000: (rate, rate)}, {4000: 52.0, 16000: 56.0})
        for seed, off in ((2016, -3.0), (2020, -5.0)):
            for opponent in tool.OPPONENTS:
                path = tmp_path / deck / f"continued-{seed}/1000/{opponent}.json"
                measure(path, deck, rate + off)
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    begin = told["begin"]
    assert begin["difference"] == pytest.approx(-4.0)
    # The continued lie a point about their mean on both decks, those from nothing at the floor;
    # the two decks' errors are each their own.
    one = math.hypot(math.sqrt(2.0 / 2), tool.FLOOR / math.sqrt(2))
    assert begin["decks"][RARE]["error"] == pytest.approx(one)
    assert begin["error"] == pytest.approx(one / math.sqrt(2))
    assert "UNDER: from nothing" in text
    # The rare deck has no verdict of its own on whether champions pay.
    assert set(told["cost"]) == {COMMON, RARE}
    assert text.count("THEY") == 0


def test_a_reading_with_nothing_measured_says_so(tmp_path: Path) -> None:
    # The first champion at its early point alone, beside the network of every list.
    measured(tmp_path, COMMON, {}, {tool.END: 40.0, tool.LAST: 45.0})
    for opponent in tool.OPPONENTS:
        measure(tmp_path / COMMON / f"nothing-2016/{tool.EARLY}/{opponent}.json", COMMON, 47.0)
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    sections = text.split("The readings, in points")[1].split("\n\n")[1:]
    assert [tool.NOT_YET.strip() in section for section in sections] == [
        True, False, True, True, True
    ]  # fmt: skip
    assert told["pay"][COMMON][tool.EARLY]["difference"] == pytest.approx(2.0)
    # The networks of every list are read all the same, how far apart they lie.
    assert "networks of every list with" in sections[2]


def test_nothing_measured_is_said(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="nothing is measured"):
        tool.report(tmp_path, KINDS, COMMON, RARE)


def test_training_tells_the_decks_share_by_the_learners_updates(tmp_path: Path) -> None:
    # A ring of two: 250 updates a run make a window of 500.
    for run, rate in (("r0", 0.4), ("r1", 0.6)):
        path = tmp_path / "nothing-2016" / run / "metrics.jsonl"
        path.parent.mkdir(parents=True)
        rows = []
        for update in range(500):
            late = update >= 250
            rows.append(
                {
                    "training_schedule_update": float(update),
                    "other_seat_duels": {"self": 8.0, **({"checkpoint": 2.0} if late else {})},
                    "other_seat_win_rate": {
                        "self": rate + (0.1 if late else 0.0),
                        **({"checkpoint": 0.9} if late else {}),
                    },
                }
            )
        # An update told twice, as a run gone on tells it: the last counts.
        first = {**rows[0], "other_seat_win_rate": {"self": 1.0}}
        path.write_text("\n".join(json.dumps(row) for row in [first, *rows]) + "\n")
    windows = tool.training(tmp_path / "nothing-2016")["windows"]
    assert [window["updates"] for window in windows] == [500, 1000]
    assert windows[0]["won"] == pytest.approx(0.5)
    assert windows[0]["duels"] == 2 * 250 * 8
    assert "past duels" not in windows[0]
    assert windows[1]["won"] == pytest.approx(0.6)
    assert windows[1]["past won"] == pytest.approx(0.9)

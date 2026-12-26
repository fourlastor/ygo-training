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
    marked, beside = text.split("The readings, in points")[1].split("Told beside them")
    sections = marked.rstrip().split("\n\n")[1:]
    assert [tool.NOT_YET.strip() in section for section in sections] == [
        True, False, True, True, True, True
    ]  # fmt: skip
    # Beside: how fast and how far are told, no search, no other deck, no doubling.
    assert [tool.NOT_YET.strip() in section for section in beside.rstrip().split("\n\n")[1:]] == [
        False, False, True, True, True, True, True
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


def test_how_fast_and_how_far_are_told_with_no_mark(tmp_path: Path) -> None:
    course = {500: (40.0, 44.0), 1000: (48.0, 52.0), 2000: (52.0, 56.0), 4000: (54.0, 58.0)}
    measured(
        tmp_path,
        COMMON,
        course,
        {500: 30.0, 1000: 36.0, 2000: 41.0, 4000: 45.0, 8000: 48.0, 16000: 50.0},
    )
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    fast = told["beside"]["fast"][COMMON]
    # Each seed's own passing, halfway between its points, and the pair's at the point itself: it
    # has to be over, so just past it.
    assert fast["seeds"]["nothing-2016"] == pytest.approx(1000 * math.sqrt(2))
    assert fast["seeds"]["nothing-2020"] == pytest.approx(500 * 2 ** (6 / 8))
    assert fast["together"] == pytest.approx(1000)
    assert "at 1,000 updates, 0.52 million duels; by seed 2016 at 1,414, 2020 at 841" in text
    # Three kinds of deck, a thousand updates each, of the sixteen thousand.
    assert "for each of the 3 kinds: 0.2 times that network's duels, some 3 hours" in text
    far = told["beside"]["far"][COMMON]
    assert {point: pair[0] for point, pair in far["course"].items()} == pytest.approx(
        {500: -8.0, 1000: 0.0, 2000: 4.0, 4000: 6.0}
    )
    # Four of the nine lists are of the deck's kind, by whose root it meets them in two duels of
    # five: kinds of four lists, of four and of one.
    assert far["seats"]["champion"] == pytest.approx(4000 * tool.DUELS * (1 + 2 / 5))
    assert far["seats"]["taken"] == pytest.approx(2 * 16000 * tool.DUELS * 4 / 9)
    rising = told["beside"]["rising"][COMMON]
    assert {after: pair[0] for after, pair in rising["champion"].items()} == pytest.approx(
        {1000: 8.0, 2000: 4.0, 4000: 2.0}
    )
    assert {after: pair[0] for after, pair in rising["taken"].items()} == pytest.approx(
        {1000: 6.0, 2000: 5.0, 4000: 4.0, 8000: 3.0, 16000: 2.0}
    )
    assert "champion: to 1,000 +8.0 ± 0.0, to 2,000 +4.0 ± 0.0, to 4,000 +2.0 ± 0.0" in text


def test_a_champion_over_at_its_first_point_passed_by_then(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {500: (55.0, 40.0), 4000: (60.0, 48.0)}, {4000: 45.0, 16000: 50.0})
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    assert told["beside"]["fast"][COMMON]["seeds"] == {"nothing-2016": 500.0, "nothing-2020": None}
    assert "by seed 2016 by 500, 2020 not yet" in text


def test_a_doubling_is_read_on_the_champions_measured_at_both_its_points(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {2000: (50.0, 60.0), 4000: (53.0, 61.0)}, {4000: 45.0, 16000: 50.0})
    for path in sorted((tmp_path / COMMON / "nothing-2020/2000").glob("*.json")):
        path.unlink()
    told, _ = tool.report(tmp_path, KINDS, COMMON, RARE)
    assert told["beside"]["rising"][COMMON]["champion"][4000][0] == pytest.approx(3.0)


def gone_on(out: Path, course: dict[int, float], further: float | None = None) -> None:
    """One champion of the common deck gone on, by point, and the network of every list further on
    against the two opponents it is not."""
    for point, rate in course.items():
        for opponent in tool.OPPONENTS:
            measure(out / COMMON / f"nothing-2016/{point}/{opponent}.json", COMMON, rate)
    for opponent in ("batch-seven", "student"):
        if further is not None:
            measure(out / COMMON / f"recipe/32000/{opponent}.json", COMMON, further)


def test_a_champion_gone_on_past_the_network_of_every_list(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {}, {4000: 45.0, 8000: 51.0, 16000: 55.0})
    gone_on(tmp_path, {4000: 55.0, 8000: 58.0, 16000: 70.0}, 60.0)
    for name, point, rate in (("nothing-2016", 8000, 40.0), ("taken", 8000, 44.0)):
        measure(tmp_path / COMMON / f"{name}/{point}/other-seat.json", COMMON, rate)
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    found = told["longer"][COMMON]
    # Over the end of that network by three points with half its duels, and by fifteen with as many.
    assert {point: one["difference"] for point, one in found["end"].items()} == pytest.approx(
        {8000: 3.0, 16000: 15.0}
    )
    assert [(one["past"], one["pays"]) for one in found["end"].values()] == [
        (True, False),
        (True, True),
    ]
    # A champion alone lies about as those networks do with the deck, half a point about it.
    apart = told["every list"][COMMON][tool.LAST]
    assert apart == pytest.approx(math.sqrt(0.3))
    assert found["end"][16000]["error"] == pytest.approx(apart * math.sqrt(2))
    assert {point: one["difference"] for point, one in found["lead"].items()} == pytest.approx(
        {4000: 10.0, 8000: 7.0, 16000: 15.0}
    )
    # In the other seat a share of the lists' own: 60 of 100 less 56.
    assert found["lists"][8000]["difference"] == pytest.approx(4.0)
    # `entropy` lies half a point under at its end; it goes on to 60.
    assert found["further"][0] == pytest.approx(5.5)
    assert {point: one["difference"] for point, one in found["less further"].items()} == (
        pytest.approx({8000: -2.0, 16000: 10.0})
    )
    assert "at 8,000: +3.00 ± 0.77 (its games ± 0.00); PAST IT; champions so long, over +10" in text
    # The readings of the first 4,000 updates stay by them, and those beside go on.
    assert told["pay"][COMMON]["to"] == 4000
    assert told["pay"][COMMON]["passes"] is None
    assert told["beside"]["fast"][COMMON]["to"] == 16000
    assert told["beside"]["rising"][COMMON]["champion"][16000][0] == pytest.approx(12.0)
    assert json.loads(json.dumps(told))


@pytest.mark.parametrize(
    ("end", "verdict"), [(55.5, "LEVEL WITH IT: at most +2.0"), (50.0, "UNDER IT")]
)
def test_a_champion_gone_on_and_no_further_than_it(
    tmp_path: Path, end: float, verdict: str
) -> None:
    measured(tmp_path, COMMON, {}, {4000: 45.0, 16000: 55.0})
    gone_on(tmp_path, {4000: 52.0, 8000: 54.0, 16000: end})
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    found = told["longer"][COMMON]
    assert not found["end"][16000]["past"] and not found["end"][16000]["pays"]
    assert verdict in text and "not past it yet" in text
    # What is not measured beside it is not told: no lead at 8,000, nothing further on.
    assert list(found["lead"]) == [4000, 16000]
    assert "further" not in found and "further on" not in text.split("12. Whether")[1]


def test_a_second_champion_not_gone_on_leaves_the_pairs_course_where_both_are(
    tmp_path: Path,
) -> None:
    measured(tmp_path, COMMON, {2000: (44.0, 46.0), 4000: (48.0, 50.0)}, {4000: 45.0, 16000: 52.0})
    gone_on(tmp_path, {8000: 56.0})
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    fast = told["beside"]["fast"][COMMON]
    assert fast["together"] is None and fast["to"] == 4000
    assert fast["seeds"]["nothing-2016"] == pytest.approx(4000 * math.sqrt(2))
    assert "not by 4,000 updates; by seed 2016 at 5,657, 2020 not yet" in text


def test_the_rare_decks_gain_less_the_common_ones(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {4000: (50.0, 52.0)}, {4000: 45.0, 16000: 50.0})
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    assert "rare less common" not in told["beside"]
    measured(tmp_path, RARE, {4000: (60.0, 62.0)}, {4000: 45.0, 16000: 48.0})
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    apart = told["beside"]["rare less common"]
    assert apart["as many"]["difference"] == pytest.approx(16.0 - 6.0)
    assert apart["its end"]["difference"] == pytest.approx(13.0 - 1.0)
    assert "champion less `taken`, both at 4,000: +10.0 ± 0.0" in text
    assert json.loads(json.dumps(told["beside"]))


def searched(path: Path, games: list[tuple[float | None, float | None]], left: list[dict]) -> None:
    """A search's output: each game's end at the first choice and searched, and the decisions
    where the search left the first choice."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "games": [
                    {"index": index, "plain": plain, "searched": end}
                    for index, (plain, end) in enumerate(games)
                ],
                "decisions": left,
            }
        )
    )


def decision(game: int, kind: str, lead: float | None, move: str = "Activate -> Pass") -> dict:
    first, chosen = move.split(" -> ")
    return {
        "game": game,
        "kind": kind,
        "first": 0,
        "chosen": 0 if lead is None else 1,
        "candidates": [
            {"answer": 0, "kind": first, "chance": 0.9},
            {"answer": 1, "kind": chosen, "chance": 0.1},
        ],
        **({} if lead is None else {"judged": {"lead": lead, "worlds": 32}}),
    }


def asked(
    path: Path,
    networks: dict[str, list[int]],
    rows: list[tuple[int, float | None]],
    apart: int = 0,
) -> None:
    """The first choice of each network at a search's decisions, each a game and the lead judged,
    none where the search kept its choice, the answer 0; its own the answer 1."""
    path.write_text(
        json.dumps(
            {
                "start_apart": apart,
                "decisions": [
                    {
                        "game": game,
                        "kind": "Chain",
                        "first": 0,
                        "chosen": 0 if lead is None else 1,
                        "lead": lead,
                        "asked": {
                            "start": [0, 0.1, 0.9, 0.0],
                            **{name: [firsts[at], 0, 0, 0] for name, firsts in networks.items()},
                        },
                    }
                    for at, (game, lead) in enumerate(rows)
                ],
            }
        )
    )


def test_what_the_search_finds_in_a_champion_and_whose_mistakes_they_are(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {4000: (50.0, 50.0)}, {4000: 45.0, 16000: 50.0})
    at = tmp_path / COMMON
    # The network of every list: two of its four games are won once searched, and one the engine
    # stopped counts nowhere, nor does its mistake.
    searched(
        at / "taken/16000/search.json",
        [(0.0, 1.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (None, 1.0)],
        [
            decision(0, "Chain", 0.30, "Pass -> Activate"),
            decision(1, "Chain", 0.20),
            decision(1, "Idle", 0.05, "NormalSummon -> SetMonster"),
            decision(2, "Idle", None),
            decision(3, "Idle", 0.10, "NormalSummon -> SetMonster"),
            decision(4, "Chain", 0.50),
        ],
    )
    for seed, end in ((2016, 1.0), (2020, 0.0)):
        searched(
            at / f"nothing-{seed}/4000/search.json",
            [(0.0, end), (0.0, 0.0), (1.0, 1.0), (1.0, 1.0), (1.0, 1.0)],
            [decision(0, "Idle", 0.15, "NormalSummon -> SetMonster")],
        )
    asked(
        at / "taken/16000/asked.json",
        {
            "nothing-2016": [1, 0, 0, 0, 2],
            "seed-b": [0, 0, 0, 0, 0],
            "rows": [0, 1, 0, 0, 0],
        },
        [(0, 0.30), (1, 0.20), (3, 0.10), (1, 0.05), (2, None)],
    )
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    found = told["beside"]["search"][COMMON]
    taken = found["networks"]["taken 16000"]
    assert taken["games"] == 4
    assert {name: pair[0] for name, pair in taken.items() if name != "games"} == pytest.approx(
        {
            "won": 25.0,
            "searched": 75.0,
            "gain": 50.0,
            "lead": (30 + 20 + 5 + 10) / 4,
            "large": 3 / 4,
            "main": 1 / 4,
            "windows": 2 / 4,
            "passed": 1 / 4,
            "asked": 5 / 4,
        }
    )
    # The two champions' mean, on the four games both sides came to the end of.
    assert list(found["less"]) == ["4000 less taken 16000"] and not found["grown"]
    fewer = {name: pair[0] for name, pair in found["less"]["4000 less taken 16000"].items()}
    assert fewer["gain"] == pytest.approx(100 * 0.5 / 4 - 50.0)
    assert fewer["lead"] == pytest.approx(15 / 4 - 65 / 4)
    assert fewer["large"] == pytest.approx(1 / 4 - 3 / 4)
    # At its three large mistakes; the fourth decision left is a small one, the fifth kept.
    whose = found["whose"]["taken 16000"]
    assert whose["large"] == 3
    champion, others = whose["networks"]["nothing-2016"], whose["networks"]["others"]
    assert champion["same"][0] == pytest.approx(200 / 3)
    assert champion["searched"][0] == pytest.approx(100 / 3)
    assert champion["kept"][0] == 0.0
    assert whose["others"] == 2
    assert others["same"][0] == pytest.approx(100 * 2.5 / 3)
    assert others["searched"][0] == pytest.approx(100 * 0.5 / 3)
    assert "at the 3 large mistakes of taken 16000" in text
    assert "2 of every list" in text
    # What is written beside the report.
    assert json.loads(json.dumps(told["beside"]))


def test_a_champion_searched_further_on_is_read_beside_itself_and_the_end_of_every_list(
    tmp_path: Path,
) -> None:
    measured(tmp_path, COMMON, {4000: (50.0, 50.0)}, {4000: 45.0, 16000: 50.0})
    at = tmp_path / COMMON
    large = decision(0, "Idle", 0.40, "NormalSummon -> SetMonster")
    kept = [decision(game, "Idle", None) for game in (0, 1)]
    for network, ends, left in (
        ("taken/4000", [(0.0, 1.0), (0.0, 1.0)], [large, *kept]),
        ("taken/16000", [(1.0, 1.0), (0.0, 1.0)], [large, *kept]),
        ("nothing-2016/4000", [(0.0, 1.0), (0.0, 1.0)], [large, large, *kept]),
        # The second champion has not gone on: the first is read less itself alone.
        ("nothing-2020/4000", [(0.0, 0.0), (0.0, 0.0)], kept),
        ("nothing-2016/8000", [(1.0, 1.0), (0.0, 1.0)], [large, *kept]),
        ("nothing-2016/16000", [(1.0, 1.0), (1.0, 1.0)], kept),
    ):
        searched(at / network / "search.json", ends, left)
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    found = told["beside"]["search"][COMMON]
    # At 4,000 the two together, at as many updates and at its end; further on at its end alone.
    gain = {name: values["gain"][0] for name, values in found["less"].items()}
    assert gain == pytest.approx(
        {
            "4000 less taken 4000": 50.0 - 100.0,
            "4000 less taken 16000": 50.0 - 50.0,
            "8000 less taken 16000": 50.0 - 50.0,
            "16000 less taken 16000": 0.0 - 50.0,
        }
    )
    grown = {name: values["lead"][0] for name, values in found["grown"].items()}
    assert grown == pytest.approx({"8000 less its 4000": 20.0 - 40.0, "16000 less its 4000": -40.0})
    assert "nothing-2016 16000" in text and "16000 less its 4000" in text
    # One deck searched alone is not told beside another.
    assert "by deck" not in told["beside"]
    assert json.loads(json.dumps(told["beside"]))


def test_what_the_search_finds_deck_by_deck(tmp_path: Path) -> None:
    kept = [decision(game, "Idle", None) for game in (0, 1)]
    for name, lead, more in ((COMMON, 0.40, 1), (RARE, 0.20, 3)):
        measured(tmp_path, name, {4000: (50.0, 50.0)}, {4000: 45.0, 16000: 50.0})
        for network in ("taken/16000", "nothing-2016/4000"):
            searched(
                tmp_path / name / network / "search.json",
                [(0.0, 1.0), (1.0, 1.0)],
                [decision(0, "Idle", lead, "NormalSummon -> SetMonster"), *(more * kept)],
            )
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    found = told["beside"]["by deck"]
    assert list(found) == ["champions at 4,000", "`taken` at 16,000"]
    for there in found.values():
        # A lead of 40 over 3 decisions, and of 20 over 7: over two games each.
        assert there["common"]["lead"][0] == pytest.approx(20.0)
        assert there["common"]["asked"][0] == pytest.approx(1.5)
        assert there["common"]["each"][0] == pytest.approx(100 * 40 / 3)
        assert there["rare"]["each"][0] == pytest.approx(100 * 20 / 7)
        less = {name: pair[0] for name, pair in there["less"].items()}
        assert less == pytest.approx(
            {
                "won": 0.0,
                "gain": 0.0,
                "lead": -10.0,
                "large": 0.0,
                "asked": 2.0,
                "each": 100 * (20 / 7 - 40 / 3),
            }
        )
    assert "the rare one less it" in text.split("13. Which deck")[1]
    assert json.loads(json.dumps(told["beside"]))


def test_two_seeds_are_read_at_the_decisions_of_the_network_of_every_list(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {}, {4000: 45.0, 16000: 50.0})
    asked(
        tmp_path / COMMON / "taken/16000/asked.json",
        {
            "nothing-2016": [0, 2, 1, 1],
            "nothing-2020": [0, 2, 1, 0],
            "continued-2016": [0, 0, 1, 0],
            # One of the two gone on: read beside that network, and no third champion.
            "nothing-2016-16000": [0, 0, 0, 1],
            "rows": [0, 0, 0, 0],
        },
        [(0, None), (0, 0.30), (1, 0.20), (1, 0.05)],
    )
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    found = told["beside"]["seeds alike"][COMMON]
    assert (found["decisions"], found["large"]) == (4, 2)
    shares = {
        name: tuple(None if pair is None else pair[0] for pair in (one["all"], one["large"]))
        for name, one in found["pairs"].items()
    }
    # One continued alone makes no pair of them; that network's own first choice is the answer 0.
    assert shares == {
        "the two from nothing": pytest.approx((75.0, 100.0)),
        "one from nothing and `taken`": pytest.approx((37.5, 0.0)),
        "at 16,000 and `taken`": pytest.approx((75.0, 100.0)),
        "one continued and `taken`": pytest.approx((75.0, 50.0)),
        "another of every list and `taken`": pytest.approx((100.0, 100.0)),
    }
    assert "4 decisions, 2 large" in text
    assert json.loads(json.dumps(told["beside"]))


def test_a_search_with_no_large_mistake_has_no_share_of_them(tmp_path: Path) -> None:
    measured(tmp_path, COMMON, {}, {4000: 45.0, 16000: 50.0})
    at = tmp_path / COMMON / "taken/16000"
    searched(at / "search.json", [(1.0, 1.0), (0.0, 0.0)], [decision(0, "Chain", 0.05)])
    asked(at / "asked.json", {"rows": [1, 0]}, [(0, 0.05), (1, None)])
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    others = told["beside"]["search"][COMMON]["whose"]["taken 16000"]["networks"]["others"]
    assert others["same"] is None and others["searched"] is None
    assert others["kept"][0] == 100.0
    assert "nan" not in text and "NaN" not in json.dumps(told["beside"])


def test_answers_at_other_positions_than_the_searchs_are_refused(tmp_path: Path) -> None:
    asked(tmp_path / "asked.json", {"rows": [0, 1]}, [(0, 0.30), (1, None)], apart=1)
    with pytest.raises(SystemExit, match="at 1 of 2 decisions: not the positions searched"):
        tool.whose(tmp_path / "asked.json")


def test_nothing_beside_is_told_before_it_is_measured(tmp_path: Path) -> None:
    (tmp_path / COMMON).mkdir()
    told, text = tool.report(tmp_path, KINDS, COMMON, RARE)
    assert told["beside"] == {"kinds": 3}
    assert text.count(tool.NOT_YET) >= 5

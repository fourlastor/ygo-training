"""`tools/theme_champion_report.py`: one champion for a whole theme read beside the network of every
list and a champion of one list, on measures whose answers are known, and the lists
experiments/commands/theme-champion.sh measures it on."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import theme_champion_report as tool
from test_champion_from_nothing_report import asked, decision, searched

GAMES = 1000
AGAINST = [f"tl-{place:05d}" for place in range(100, 104)]
# By theme its list, the others measured by the cards they share with it, and the new ones.
THEMES = {
    "x-sabers": ("tl-00001", {"tl-00002": 24, "tl-00003": 30, "tl-00004": 36}, {}),
    "blackwings": (
        "tl-00011",
        {"tl-00012": 28, "tl-00013": 34, "tl-00014": 38},
        {"tl-00021": 39, "tl-00022": 30},
    ),
}


def lists(out: Path, theme: str) -> None:
    own, others, new = THEMES[theme]
    told = {"list": own, "kind": 1, "lists": 90, "measured": {**others, own: 40}, "new": new}
    (out / theme).mkdir(parents=True, exist_ok=True)
    (out / theme / "lists.json").write_text(json.dumps(told))


def measure(path: Path, by_list: dict[str, float]) -> None:
    """A measure's file: each list's share of its games in points, the same against each."""
    cases = {
        f"{own}-vs-met-checkpoint": {
            "by_opponent": {
                other: {
                    "wins": round(GAMES * rate / 100),
                    "losses": GAMES - round(GAMES * rate / 100),
                    "games": GAMES,
                }
                for other in AGAINST
            }
        }
        for own, rate in by_list.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))


def played(
    out: Path, theme: str, network: str, point: int, rate: float, own: float = 0.0, new: float = 0.0
) -> None:
    """A network with the theme's lists: ``rate`` with those it trained with, a point more and a point
    less by turns, ``own`` more with the theme's list and ``new`` more with the new ones."""
    listed, others, unseen = THEMES[theme]
    by_list = {name: rate + (-1) ** place for place, name in enumerate(others)}
    by_list[listed] = rate - 1 + own
    by_list |= {name: rate + (-1) ** place + new for place, name in enumerate(unseen)}
    measure(out / theme / network / str(point) / f"{tool.THIRD}.json", by_list)


def test_the_marks_are_what_the_network_of_every_list_would_gain() -> None:
    told = [tool.mark("continued", point) for point in (500, 1000, 2000, 4000)]
    assert [round(one, 1) for one in told] == [1.8, 3.2, 5.2, 8.0]
    assert tool.mark("nothing", 4000) == 6.0 and tool.mark("nothing", 500) is None


def test_it_pays_where_both_themes_are_over_and_the_mean_by_two_errors(tmp_path: Path) -> None:
    for theme, gains in (
        ("x-sabers", {500: 4.0, 1000: 7.0, 4000: 9.0}),
        ("blackwings", {500: 1.5, 1000: 6.0, 4000: 9.0}),
    ):
        lists(tmp_path, theme)
        played(tmp_path, theme, "taken", 16000, 50.0)
        for point, gain in gains.items():
            played(tmp_path, theme, "continued-2016", point, 50.0 + gain)
    told, text = tool.report(tmp_path)
    points = told["pays"]["points"]
    # On the same deals each list gains alike: the error is the two networks' alone, and the
    # network they are read over is one for both themes.
    assert points[1000]["leads"]["x-sabers"]["lead"] == pytest.approx(7.0)
    assert points[1000]["leads"]["x-sabers"]["error"] == pytest.approx(math.sqrt(0.5))
    assert points[1000]["themes"]["lead"] == pytest.approx(6.5)
    assert points[1000]["themes"]["error"] == pytest.approx(math.sqrt(0.25 / 2 + 0.25))
    # At 500 one theme is under the mark, at 4,000 both are over it by less than the error tells.
    assert not points[500]["pays"] and points[1000]["pays"] and not points[4000]["pays"]
    assert told["pays"]["length"] == 1000
    assert "The length taken: 1,000" in text


def test_the_length_taken_is_the_one_over_its_mark_by_the_most(tmp_path: Path) -> None:
    for theme in THEMES:
        lists(tmp_path, theme)
        played(tmp_path, theme, "taken", 16000, 50.0)
        for point, gain in {500: 6.0, 2000: 11.0}.items():
            played(tmp_path, theme, "continued-2016", point, 50.0 + gain)
    told, _ = tool.report(tmp_path)
    assert all(found["pays"] for found in told["pays"]["points"].values())
    assert told["pays"]["length"] == 2000


def test_one_theme_has_no_verdict(tmp_path: Path) -> None:
    lists(tmp_path, "x-sabers")
    played(tmp_path, "x-sabers", "taken", 16000, 50.0)
    played(tmp_path, "x-sabers", "continued-2016", 500, 70.0)
    # The other theme is there and not measured at that point.
    lists(tmp_path, "blackwings")
    played(tmp_path, "blackwings", "taken", 16000, 50.0)
    played(tmp_path, "blackwings", "continued-2016", 1000, 70.0)
    told, text = tool.report(tmp_path)
    assert all("pays" not in found for found in told["pays"]["points"].values())
    assert told["pays"]["length"] is None
    assert text.count("no verdict before two themes") == 2 and "pays at no length" not in text


def test_from_nothing_it_is_read_by_the_marks_of_a_champion_from_nothing(tmp_path: Path) -> None:
    for theme in THEMES:
        lists(tmp_path, theme)
        played(tmp_path, theme, "taken", 16000, 50.0)
        for point, gain in {1000: 9.0, 4000: 9.0}.items():
            played(tmp_path, theme, "nothing-2016", point, 50.0 + gain)
    told, text = tool.report(tmp_path)
    assert "pays" not in told["pays"]["points"][1000]
    assert told["pays"]["points"][4000]["mark"] == 6.0 and told["pays"]["points"][4000]["pays"]
    assert "no mark is fixed there: no reading" in text
    # A theme's champions are of one way.
    played(tmp_path, "x-sabers", "continued-2016", 1000, 60.0)
    with pytest.raises(SystemExit, match="two ways"):
        tool.report(tmp_path)


def test_the_theme_beside_the_champion_of_one_list(tmp_path: Path) -> None:
    lists(tmp_path, "x-sabers")
    played(tmp_path, "x-sabers", "taken", 16000, 50.0)
    played(tmp_path, "x-sabers", "continued-2016", 1000, 55.0)
    # Two champions of its list: two points over `taken` with the others, seven with their own.
    for seed, rate in ((2016, 51.0), (2020, 53.0)):
        played(tmp_path, "x-sabers", f"one-list-{seed}", 1000, rate, own=5.0)
    told, text = tool.report(tmp_path)
    found = told["seat"]["x-sabers"]
    assert found["others"] == 3 and found["alone"] == 2
    assert found["lead"] == pytest.approx(3.0) and found["own"] == pytest.approx(-2.0)
    assert found["error"] == pytest.approx(math.sqrt(0.25 + 0.25 / 2))
    assert found["have to"] and "they have to" in text
    # A theme with no champion of one list has no such reading.
    lists(tmp_path, "blackwings")
    played(tmp_path, "blackwings", "taken", 16000, 50.0)
    played(tmp_path, "blackwings", "continued-2016", 1000, 55.0)
    assert set(tool.report(tmp_path)[0]["seat"]) == {"x-sabers"}


@pytest.mark.parametrize(("new", "more"), [(-4.0, True), (-0.5, False), (1.0, False)])
def test_a_list_it_never_met(tmp_path: Path, new: float, more: bool) -> None:
    lists(tmp_path, "blackwings")
    played(tmp_path, "blackwings", "taken", 16000, 50.0)
    played(tmp_path, "blackwings", "continued-2016", 1000, 58.0)
    played(tmp_path, "blackwings", "continued-2016", 4000, 60.0, new=new)
    told, _ = tool.report(tmp_path)
    found = told["new"]["blackwings"]
    # No length pays by one theme: read at the end.
    assert found["at"] == 4000 and found["lists"] == 2
    assert found["points"][1000]["less"] == pytest.approx(0.0)
    assert found["points"][4000]["less"] == pytest.approx(new)
    # One champion plays both.
    assert found["points"][4000]["error"] == pytest.approx(0.5)
    assert found["more training"] is more
    assert found["at most"] == pytest.approx(max(0.0, 1.0 - new))


def test_the_new_lists_are_not_counted_among_those_it_trained_with(tmp_path: Path) -> None:
    lists(tmp_path, "blackwings")
    played(tmp_path, "blackwings", "taken", 16000, 50.0)
    played(tmp_path, "blackwings", "continued-2016", 4000, 60.0, new=-9.0)
    told, _ = tool.report(tmp_path)
    assert told["pays"]["points"][4000]["leads"]["blackwings"]["lead"] == pytest.approx(10.0)


def test_other_lists_than_those_named_are_refused(tmp_path: Path) -> None:
    lists(tmp_path, "x-sabers")
    played(tmp_path, "x-sabers", "taken", 16000, 50.0)
    measure(tmp_path / "x-sabers/continued-2016/500" / f"{tool.THIRD}.json", {"tl-00001": 60.0})
    with pytest.raises(SystemExit, match="not the lists"):
        tool.report(tmp_path)


def test_its_mistakes_beside_those_of_one_list_s_champions(tmp_path: Path) -> None:
    out, champions = tmp_path / "out", tmp_path / "champions"
    lists(out, "x-sabers")
    own = THEMES["x-sabers"][0]
    searched(
        out / "x-sabers/taken/16000/search.json",
        [(0.0, 1.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0)],
        [decision(0, "Chain", 0.30, "Pass -> Activate"), decision(1, "Idle", 0.20)],
    )
    # Beside the champions of one list it was searched with other pilots placing the cards.
    searched(
        champions / own / "taken/16000/search.json",
        [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 0.0)],
        [decision(0, "Chain", 0.30, "Pass -> Activate")],
    )
    for seed in (2016, 2020):
        searched(
            champions / own / f"nothing-{seed}/4000/search.json",
            [(0.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 0.0)],
            [decision(0, "Idle", 0.15)],
        )
    searched(
        out / "x-sabers/continued-2016/4000/search.json",
        [(1.0, 1.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0)],
        [decision(1, "Idle", 0.12)],
    )
    asked(
        out / "x-sabers/taken/16000/asked.json",
        {"continued-2016-4000": [1, 0, 0], "one-list-2016": [0, 0, 0]},
        [(0, 0.30), (1, 0.20), (2, None)],
    )
    told, text = tool.report(out, champions)
    found = told["mistakes"]["x-sabers"]
    assert list(found["searches"]) == [
        "taken at 16,000",
        "the theme's, continued, at 4,000",
        "taken at 16,000, beside one list's",
        "one list's, from nothing, at 4,000",
    ]
    assert found["searches"]["taken at 16,000"]["large"][0] == pytest.approx(0.5)
    fewer = found["less taken"]["the theme's, continued, at 4,000"]
    assert fewer["gain"][0] == pytest.approx(25.0 - 50.0)
    assert fewer["large"][0] == pytest.approx(0.25 - 0.5)
    # Each less the search of `taken` made beside it.
    assert list(found["less taken"]) == [
        "the theme's, continued, at 4,000",
        "one list's, from nothing, at 4,000",
    ]
    fewer = found["less taken"]["one list's, from nothing, at 4,000"]
    assert fewer["gain"][0] == pytest.approx(25.0 - 75.0)
    whose = found["asked"]["networks"]
    assert whose["continued-2016-4000"]["searched"][0] == pytest.approx(50.0)
    assert whose["one-list-2016"]["same"][0] == pytest.approx(100.0)
    assert "at the 2 large mistakes of `taken`" in text
    # What is written beside the report.
    assert json.loads(json.dumps(told))


def test_nothing_measured_is_said(tmp_path: Path) -> None:
    lists(tmp_path, "x-sabers")
    with pytest.raises(SystemExit, match="no theme's champion is measured"):
        tool.report(tmp_path)


def test_the_lists_measured_are_spread_by_the_cards_they_share() -> None:
    # Lists that share from none of forty cards with the first to all but one of them.
    whole = Counter({card: 1 for card in range(40)})
    decks = {"tl-00000": whole}
    for less in range(1, 41):
        kept = {card: 1 for card in range(40 - less)}
        decks[f"tl-{less:05d}"] = Counter({**kept, **{1000 * less + at: 1 for at in range(less)}})
    clusters = {name: 1 if name <= "tl-00020" else 2 for name in decks}
    unseen = {
        # One card apart, but a trained list's Main Deck whole; five more like the theme; one not.
        "tl-90000": Counter(decks["tl-00001"]),
        **{
            f"tl-9000{at}": Counter({**{card: 1 for card in range(39)}, 9000 + at: 1})
            for at in range(1, 6)
        },
        "tl-90009": Counter({card: 1 for card in range(500, 540)}),
    }
    told = tool.measured_on(clusters, decks, unseen, "tl-00000", count=6)
    assert told["lists"] == 21 and told["kind"] == 1
    # Of twenty others five: the third of each four, from the fewest cards shared.
    assert list(told["measured"].values()) == [22, 26, 30, 34, 38, 40]
    assert list(told["measured"])[-1] == "tl-00000"
    assert set(told["new"]) == {f"tl-9000{at}" for at in range(1, 6)}
    assert set(told["new"].values()) == {39}
    # Too few new lists tell nothing: none are measured.
    del unseen["tl-90005"]
    assert tool.measured_on(clusters, decks, unseen, "tl-00000", count=6)["new"] == {}
    # A theme of fewer lists than asked for is measured whole.
    small = {name: 1 if name <= "tl-00002" else 2 for name in decks}
    assert len(tool.measured_on(small, decks, {}, "tl-00000", count=6)["measured"]) == 3
    made = tool.suite(told, list(decks))
    assert [case["learner"] for case in made["cases"]] == [*told["measured"], *told["new"]]
    assert all(case["opponent"].count(",") == 40 for case in made["cases"])

"""The goat format's lists, taken from events as a site serves them (tools/goat_lists.py)."""

import json
import sqlite3
from pathlib import Path

import pytest

from tools.goat_lists import cards, lists, suites
from tools.tournament_lists import POLICIES

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / POLICIES / "vendor/BabelCdb/goat-entries.cdb").exists(),
    reason="not a checkout with its submodule",
)
SANGAN, OLD_SANGAN = 26202165, 504700178
METAMORPHOSIS, TOKEN_MAKER, OLD_SCAPEGOAT = 46411259, 73915051, 504700123


def monsters(count: int, start: int = 0) -> list[int]:
    """Normal Monsters of the database, `count` of them from the `start`th."""
    database = sqlite3.connect(ROOT / POLICIES / "vendor/BabelCdb/cards.cdb")
    try:
        found = database.execute(
            "SELECT id FROM datas WHERE type = 17 AND alias = 0 ORDER BY id LIMIT ? OFFSET ?",
            (count, start),
        ).fetchall()
    finally:
        database.close()
    return [code for (code,) in found]


def event(number: int, players: int, decks: list[tuple[int, int, list[int]]], platform="web"):
    return {
        "eventInfo": {"platform": platform, "date": "2024-01-01T00:00", "size": players},
        "decks": [
            {
                "id": deck,
                "deck": "Warrior",
                "place": place,
                "player": "a person",
                "ydk": "#main\n" + "\n".join(map(str, main)) + "\n#extra\n!side\n1\n",
            }
            for deck, place, main in decks
        ],
    }


def test_a_decks_lists_are_its_best_finishes_that_lie_apart_at_the_old_wordings(tmp_path):
    first, near, far = monsters(39), monsters(39, 3), monsters(39, 20)
    allowed = {OLD_SANGAN, METAMORPHOSIS, OLD_SCAPEGOAT, *first, *near, *far}
    lflist = tmp_path / "GOAT.lflist.conf"
    lflist.write_text("!goat\n$whitelist\n" + "".join(f"{c} 1 --a card\n" for c in allowed))
    events = tmp_path / "events"
    events.mkdir()
    for number, one in enumerate(
        [
            event(1, 50, [(11, 1, [*first, SANGAN]), (12, 2, [*far, SANGAN])]),
            # The larger event's first place stands before the smaller's; the list near it does not.
            event(2, 90, [(21, 1, [*near, SANGAN])]),
            # Not allowed, no Extra Deck to make Metamorphosis good, played in person.
            event(3, 200, [(31, 1, [*far, 89631139]), (32, 1, [*far, METAMORPHOSIS])]),
            event(4, 300, [(41, 1, [*far, SANGAN])], platform="IRL"),
        ]
    ):
        (events / f"event-{number}.json").write_text(json.dumps(one))

    taken = lists(events, lflist, each=2, decks=("Warrior",))

    assert [one["number"] for one in taken] == [21, 12]
    assert all(one["main"][OLD_SANGAN] == 1 and SANGAN not in one["main"] for one in taken)
    with pytest.raises(SystemExit, match="2 lists apart enough, not 3"):
        lists(events, lflist, each=3, decks=("Warrior",))


def test_the_old_wordings_a_list_allows_are_a_folder_of_extra_cards(tmp_path):
    lflist = tmp_path / "GOAT.lflist.conf"
    lflist.write_text(f"!goat\n{OLD_SANGAN} 1 --a\n{SANGAN} 0 --a\n{METAMORPHOSIS} 3 --a\n")

    assert cards(lflist, tmp_path / "cards") == 1

    made = sqlite3.connect(tmp_path / "cards/cards.cdb")
    assert made.execute("SELECT id, alias FROM datas").fetchall() == [(OLD_SANGAN, SANGAN)]
    made.close()
    assert (tmp_path / f"cards/c{OLD_SANGAN}.lua").is_file()


def test_every_list_meets_every_list(tmp_path):
    for name in ("tl-00001", "tl-00002"):
        (tmp_path / f"{name}.ydk").write_text("#main\n")

    made = suites(tmp_path, games=4)

    assert set(made) == {"pilots.json", "itself.json"}
    for suite in made.values():
        assert [case["learner"] for case in suite["cases"]] == ["tl-00001", "tl-00002"]
        assert all(case["opponent"] == "tl-00001,tl-00002" for case in suite["cases"])
        assert suite["primary"] == suite["cases"][0]["name"]

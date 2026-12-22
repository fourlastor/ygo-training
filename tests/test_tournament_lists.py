"""`tools/tournament_lists.py`: the tournament lists a network from nothing trains on, staged
under neutral names, and the suites it is read on; the lists committed as staged, naming no one,
and the same as those staged on the machine."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import tournament_lists as tool

from ygo_training.evaluation_suite import checked_evaluation_suite
from ygo_training.orchestration import evaluation_assignments

DARK_MAGICIAN = 46986414  # a Normal Monster: no script
DARK_MAGICIAN_PRINTING = 46986409  # another printing of it
MONSTER_REBORN = 83764718
MIND_CRUSH = 15800838  # names a card
UNKNOWN = 1  # no card of the database
# The lists the run from nothing trains on, committed as staged, and where they are staged.
COMMITTED = Path(__file__).resolve().parents[1] / "data/decks/tournament-lists-2011"
STAGED = Path.home() / "ygo-training/tournament-lists-2011"
MADE_BY = re.compile(r"#created by tools/tournament_lists\.py from (deck-\d{5}|duelingmeta-\d+)")


def record(number: int, main: dict[int, int], extra: dict[int, int] | None = None, **told) -> dict:
    cards = [
        {"passcode": code, "copies": copies, "section": "main"} for code, copies in main.items()
    ] + [
        {"passcode": code, "copies": copies, "section": "extra"}
        for code, copies in (extra or {}).items()
    ]
    cards.append({"passcode": MONSTER_REBORN, "copies": 3, "section": "side"})
    return {
        "deck_id": f"deck-{number:05d}",
        "event": "YCS Providence 2011",
        "date": "2011-06-18",
        "placing": "Top 8",
        "player": "A Player",
        "source_type": "historical_tournament",
        "source_url": "https://example.org/top-8",
        "cards": cards,
        **told,
    }


def test_each_step_leaves_out_its_lists() -> None:
    records = [
        record(1, {DARK_MAGICIAN: 37, MONSTER_REBORN: 3}),
        # Not whole: a card not resolved, a Main Deck of 39, an Extra Deck of 16.
        record(2, {DARK_MAGICIAN: 37})
        | {"cards": [{"passcode": None, "copies": 1, "section": "main"}]},
        record(3, {DARK_MAGICIAN: 39}),
        record(4, {DARK_MAGICIAN: 40}, {DARK_MAGICIAN: 16}),
        # Not played: a card the engine does not have.
        record(5, {DARK_MAGICIAN: 39, UNKNOWN: 1}),
        # The first list again, another printing of the same card: not distinct.
        record(6, {DARK_MAGICIAN_PRINTING: 37, MONSTER_REBORN: 3}),
        # Not official: a shop's tournament, an event played online.
        record(7, {DARK_MAGICIAN: 41}, event="Courtside Galleria Sanctioned Tournament"),
        record(8, {DARK_MAGICIAN: 42}, event="YCS Castellano (YVD online)"),
        record(9, {DARK_MAGICIAN: 43}, source_type="historical_simulator_tournament"),
        # A card that names a card.
        record(10, {DARK_MAGICIAN: 39, MIND_CRUSH: 1}, event="Regional - London England"),
        record(11, {DARK_MAGICIAN: 44}, event="WCQ European Championship 2011"),
    ]
    steps = tool.Steps()
    kept, left, named = tool.selected(records, steps=steps)

    assert [r["deck_id"] for r, _, _ in kept] == ["deck-00001", "deck-00011"]
    assert left == {"whole": 8, "played": 7, "distinct": 6, "official": 3, "names no card": 2}
    assert dict(named) == {MIND_CRUSH: 1}
    # Left out only as unofficial, kept for the lists unseen.
    assert [r["deck_id"] for r, _, _ in steps.unofficial] == [
        "deck-00007",
        "deck-00008",
        "deck-00009",
    ]


def test_staged_lists_have_neutral_names_and_no_player(tmp_path: Path) -> None:
    source = tmp_path / "decks.json"
    source.write_text(
        json.dumps(
            [
                record(330, {DARK_MAGICIAN: 37, MONSTER_REBORN: 3}, {DARK_MAGICIAN: 2}),
                record(331, {DARK_MAGICIAN: 40}, event="Local tournament"),
            ]
        )
    )
    folder = tmp_path / "lists"
    told = tool.stage(source, folder)

    assert told["staged"] == 1 and tool.staged(folder) == ["tl-00330"]
    listed = tool.load_list(folder / "tl-00330.ydk")
    assert sorted(listed["main"]) == sorted([DARK_MAGICIAN] * 37 + [MONSTER_REBORN] * 3)
    assert listed["extra"] == [DARK_MAGICIAN] * 2 and listed["side"] == []
    table = (folder / "lists.tsv").read_text()
    assert (
        "tl-00330\tdeck-00330\tYCS Providence 2011\t2011-06-18\tTop 8\thttps://example.org" in table
    )
    assert "Player" not in table and "Player" not in (folder / "tl-00330.ydk").read_text()

    # A staging again leaves a folder as it was; one that would drop a list refuses.
    assert tool.stage(source, folder)["staged"] == 1
    (folder / "tl-00999.ydk").write_text("#main\n")
    with pytest.raises(SystemExit):
        tool.stage(source, folder)


def test_the_lists_unseen_are_those_left_out_only_as_unofficial(tmp_path: Path) -> None:
    source = tmp_path / "decks.json"
    source.write_text(
        json.dumps(
            [
                record(330, {DARK_MAGICIAN: 37, MONSTER_REBORN: 3}),
                record(331, {DARK_MAGICIAN: 40}, event="Local tournament"),
                # The first list again at a shop: not distinct, in neither folder.
                record(332, {DARK_MAGICIAN_PRINTING: 37, MONSTER_REBORN: 3}, event="Shop event"),
                # Unofficial and naming a card: in neither.
                record(333, {DARK_MAGICIAN: 39, MIND_CRUSH: 1}, event="Local tournament"),
                record(334, {DARK_MAGICIAN: 41}, source_type="historical_simulator_tournament"),
                # Not whole: in neither.
                record(335, {DARK_MAGICIAN: 39}, event="Local tournament"),
            ]
        )
    )
    trained, unseen = tmp_path / "lists", tmp_path / "unseen"
    assert tool.stage(source, trained)["staged"] == 1
    told = tool.stage_unseen(source, unseen)

    assert tool.staged(trained) == ["tl-00330"]
    assert tool.staged(unseen) == ["tl-00331", "tl-00334"] and told["staged"] == 2
    table = (unseen / "lists.tsv").read_text()
    assert "tl-00331\tdeck-00331\tLocal tournament\t" in table and "Player" not in table
    assert sorted(tool.load_list(unseen / "tl-00334.ydk")["main"]) == [DARK_MAGICIAN] * 41

    lists = [f"tl-{n:05d}" for n in range(1, 6)]
    suite = tool.unseen_suite(lists)
    checked_evaluation_suite(suite)
    assert [case["learner"] for case in suite["cases"]] == lists
    for case in suite["cases"]:
        met = case["opponent"].split(",")
        assert sorted(met) == [n for n in lists if n != case["learner"]]
        assert case["games"] == tool.UNSEEN_GAMES and case["opponent_policy"] == "checkpoint"
    with pytest.raises(SystemExit):
        tool.unseen_suite(lists, games=3)
    with pytest.raises(SystemExit):
        tool.unseen_suite(lists[:1])


def test_a_champion_plays_the_deals_of_its_pairings() -> None:
    lists = [f"tl-{n:05d}" for n in range(1, 11)]
    made = tool.suites(lists, games=4, each=3, seed=7)
    for suite in made.values():
        checked_evaluation_suite(suite)
    pairings = made["pairings.json"]
    assert len(pairings["cases"]) == len(tool.READ_ON)
    assert {case["opponent_policy"] for case in made["pilots.json"]["cases"]} == {"ygo-policies"}

    def deals(suite: dict, seed: int) -> dict[tuple[str, str], list[tuple[int, int]]]:
        """Each pairing's games as evaluate-suite deals them: seed and seat."""
        found = {}
        for index, case in enumerate(suite["cases"]):
            base = seed + int(case.get("seed_index", index)) * 10_000_000
            opponents = case["opponent"].split(",")
            for game in evaluation_assignments(opponents, case["games"], base):
                found.setdefault((case["learner"], game["opponent"]), []).append(
                    (game["seed"], game["learner_player"])
                )
        return found

    every = deals(pairings, 2012)
    assert len(every) == len(tool.READ_ON) ** 2
    for deck in tool.READ_ON:
        champion = made[f"champion-{deck}.json"]
        theirs = deals(champion, 2012 + champion["seed_offset"])
        assert len(theirs) == len(tool.READ_ON)
        assert all(key[1] == deck and every[key] == value for key, value in theirs.items())

    cases = made["lists.json"]["cases"]
    assert [case["learner"] for case in cases] == lists
    for case in cases:
        met = case["opponent"].split(",")
        assert len(set(met)) == 3 and case["learner"] not in met and case["games"] == 2
    assert tool.suites(lists, games=4, each=3, seed=7)["lists.json"] == made["lists.json"]


def test_a_trial_reads_on_fewer_decks() -> None:
    made = tool.suites(["tl-00001", "tl-00002"], games=2, each=1, read_on=("chaos", "zombie"))
    assert sorted(made) == ["champion-chaos.json", "champion-zombie.json", "lists.json",
                            "pairings.json", "pilots.json"]  # fmt: skip
    assert made["pairings.json"]["cases"][1]["opponent"] == "chaos,zombie"
    assert made["champion-zombie.json"]["seed_offset"] == 10_000
    with pytest.raises(SystemExit):
        tool.suites(["tl-00001", "tl-00002"], games=3)


def event(identifier: str, name: str, date: str, decks: list[dict], platform: str = "IRL") -> dict:
    """A DuelingMeta event as /api/events/ID serves it."""
    return {
        "eventInfo": {
            "id": identifier,
            "name": name,
            "date": f"{date}T00:00:00.000Z",
            "platform": platform,
            "size": 500,
        },
        "decks": decks,
        "replays": [],
    }


def deck(number: int, place: int, main: dict[int, int]) -> dict:
    lines = ["created by...", "#main"]
    lines += [str(code) for code, copies in main.items() for _ in range(copies)]
    lines += ["#extra", "!side", str(MONSTER_REBORN)]
    return {"id": str(number), "deck": "Plant Synchro", "player": "Some Player",
            "place": str(place), "ydk": "\n".join(lines)}  # fmt: skip


def test_duelingmetas_lists_follow_the_collections(tmp_path: Path) -> None:
    source = tmp_path / "decks.json"
    source.write_text(json.dumps([record(330, {DARK_MAGICIAN: 37, MONSTER_REBORN: 3})]))
    events = tmp_path / "events"
    events.mkdir()
    providence = [
        # The collection's list, another printing of its card: not distinct.
        deck(3001, 1, {DARK_MAGICIAN_PRINTING: 37, MONSTER_REBORN: 3}),
        deck(3004, 5, {DARK_MAGICIAN: 39}),  # not whole
        deck(3002, 9, {DARK_MAGICIAN: 40}),
        deck(3003, 17, {DARK_MAGICIAN: 39, MIND_CRUSH: 1}),  # names a card
    ]
    for made in (
        event("YCSPROV11", "YCS Providence 2011", "2011-06-18", providence),
        # Played online; and played in person, but past 2011.
        event(
            "RETRO1",
            "Retro Series 1",
            "2011-05-01",
            [deck(3010, 1, {DARK_MAGICIAN: 41})],
            platform="Duelingbook",
        ),
        event("YCSLEI12", "YCS Leipzig 2012", "2012-02-25", [deck(3020, 1, {DARK_MAGICIAN: 42})]),
    ):
        (events / f"event-{made['eventInfo']['id']}.json").write_text(json.dumps(made))
    folder = tmp_path / "lists"
    told = tool.stage(source, folder, events=events)

    assert tool.staged(folder) == ["tl-00330", "tl-03002"] and told["staged"] == 2
    theirs = told["duelingmeta"]
    assert (theirs["events"], theirs["of the circuit"], theirs["lists"]) == (3, 1, 6)
    assert theirs["left"] == {"whole": 5, "played": 5, "distinct": 4, "official": 2,
                              "names no card": 1}  # fmt: skip
    assert theirs["names a card"] == {"Mind Crush": 1}
    table = (folder / "lists.tsv").read_text()
    assert (
        "tl-03002\tduelingmeta-3002\tYCS Providence 2011\t2011-06-18\t9\t"
        "https://www.duelingmeta.org/events/YCSPROV11"
    ) in table
    assert "Player" not in table and "Player" not in (folder / "tl-03002.ydk").read_text()
    assert sorted(tool.load_list(folder / "tl-03002.ydk")["main"]) == [DARK_MAGICIAN] * 40


def test_fetch_keeps_the_circuits_events_of_the_period(tmp_path: Path) -> None:
    listed = [
        {"id": "YCSPROV11", "name": "YCS Providence 2011", "date": "2011-06-18T00:00:00.000Z",
         "platform": "IRL"},
        {"id": "SJCNSH10", "name": "SJC Nashville 2010", "date": "2010-02-27T00:00:00.000Z",
         "platform": "IRL"},
        {"id": "RETRO1", "name": "Retro Series 1", "date": "2011-05-01T00:00:00.000Z",
         "platform": "Duelingbook"},
        {"id": "YCSLEI12", "name": "YCS Leipzig 2012", "date": "2012-02-25T00:00:00.000Z",
         "platform": "IRL"},
        {"id": "UTWT23", "name": "Ultimate Time Wizard Tournament 2023",
         "date": "2023-07-08T00:00:00.000Z", "platform": "IRL"},
    ]  # fmt: skip
    asked = []

    def get(url: str) -> bytes:
        asked.append(url)
        if url.endswith("/api/events"):
            return json.dumps({"events": listed}).encode()
        identifier = url.rsplit("/", 1)[1]
        return json.dumps(event(identifier, identifier, "2011-01-01", [])).encode()

    chosen = tool.fetch(tmp_path / "events", get=get, pause=0)

    assert [e["id"] for e in chosen] == ["SJCNSH10", "YCSPROV11"]
    assert asked == [
        "https://www.duelingmeta.org/api/events",
        "https://www.duelingmeta.org/api/events/SJCNSH10",
        "https://www.duelingmeta.org/api/events/YCSPROV11",
    ]
    assert sorted(p.name for p in (tmp_path / "events").iterdir()) == [
        "event-SJCNSH10.json",
        "event-YCSPROV11.json",
    ]


def test_the_committed_lists_name_no_one() -> None:
    """Each committed list holds its Deck's passcodes, its sections and the line that tells what
    made it, in plain ASCII: nothing of its player. Each is whole."""
    lists = sorted(COMMITTED.glob("*.ydk"))
    assert len(lists) == 613
    for path in lists:
        assert re.fullmatch(r"tl-\d{5}\.ydk", path.name)
        lines = path.read_text(encoding="ascii").splitlines()
        assert sum(bool(MADE_BY.fullmatch(line)) for line in lines) == 1, path.name
        assert all(
            line.isdigit() or line in ("#main", "#extra", "!side") or MADE_BY.fullmatch(line)
            for line in lines
        ), path.name
        listed = tool.load_list(path)
        assert 40 <= len(listed["main"]) <= 60 and len(listed["extra"]) <= 15, path.name
        assert not listed["side"], path.name


def test_a_main_deck_is_what_the_engine_deals_whatever_the_list_files_it_under(
    tmp_path: Path,
) -> None:
    stardust_dragon = 44508094  # a Synchro Monster
    (tmp_path / "tl-00001.ydk").write_text(
        f"#main\n{DARK_MAGICIAN}\n{DARK_MAGICIAN_PRINTING}\n{stardust_dragon}\n"
        f"#extra\n{MONSTER_REBORN}\n!side\n{MIND_CRUSH}\n"
    )
    assert tool.main_decks(tmp_path) == {"tl-00001": {DARK_MAGICIAN: 2, MONSTER_REBORN: 1}}


@pytest.mark.skipif(not STAGED.is_dir(), reason="no lists staged on this machine")
def test_the_lists_staged_are_the_committed_ones() -> None:
    staged = {path.name: path.read_bytes() for path in STAGED.glob("tl-*.ydk")}
    committed = {path.name: path.read_bytes() for path in COMMITTED.glob("tl-*.ydk")}
    assert staged == committed

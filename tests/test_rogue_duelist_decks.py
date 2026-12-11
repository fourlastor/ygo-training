"""`tools/rogue_duelist_decks.py`: Rogue Duelist's lists copied under neutral names that hold
from one copy to the next, and checked against the engine's data."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rogue_duelist_decks", ROOT / "tools/rogue_duelist_decks.py"
)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

DARK_MAGICIAN = 46986414  # a Normal Monster: no script
MONSTER_REBORN = 83764718
PROHIBITION = 43711255  # names a card
UNKNOWN = 1  # no card of the database


def write_list(path: Path, main: list[int], extra: list[int] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#created by someone", "#main", *map(str, main), "#extra", *map(str, extra), "!side"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_list_keeps_its_name_and_a_new_list_takes_the_next(tmp_path: Path) -> None:
    clone, folder = tmp_path / "clone", tmp_path / "decks"
    write_list(clone / "data/decks/b-tier-1.ydk", [DARK_MAGICIAN] * 40)
    write_list(clone / "data/decks/a-tier-1.ydk", [MONSTER_REBORN] * 40)
    # A name given beforehand, as lists seated elsewhere had it.
    folder.mkdir()
    (folder / "names.txt").write_text("rd-0001 b-tier-1.ydk\n", encoding="utf-8")

    report = tool.stage(clone, folder, "first")
    assert sorted(report["new"]) == ["rd-0001", "rd-0002"]
    assert tool.read_names(folder) == {"rd-0001": "b-tier-1.ydk", "rd-0002": "a-tier-1.ydk"}
    assert (folder / "rd-0002.ydk").read_bytes() == (clone / "data/decks/a-tier-1.ydk").read_bytes()
    assert (folder / "names.txt").read_text(encoding="utf-8").startswith("# data/decks of ")

    # The next copy: one list changed, one gone, one new.
    write_list(clone / "data/decks/a-tier-1.ydk", [MONSTER_REBORN] * 41)
    (clone / "data/decks/b-tier-1.ydk").unlink()
    write_list(clone / "data/decks/c-tier-1.ydk", [DARK_MAGICIAN] * 40)
    report = tool.stage(clone, folder, "second")
    assert report == {"new": ["rd-0003"], "changed": ["rd-0002"], "kept": [], "gone": ["rd-0001"]}
    assert (folder / "gone/rd-0001.ydk").exists() and not (folder / "rd-0001.ydk").exists()
    assert tool.read_names(folder)["rd-0003"] == "c-tier-1.ydk"
    assert len(tool.load_list(folder / "rd-0002.ydk")["main"]) == 41

    report = tool.stage(clone, folder, "third")
    assert report == {"new": [], "changed": [], "kept": ["rd-0002", "rd-0003"], "gone": []}


def test_the_check_tells_what_the_engine_cannot_play(tmp_path: Path) -> None:
    folder = tmp_path / "decks"
    write_list(folder / "rd-0001.ydk", [DARK_MAGICIAN] * 38 + [UNKNOWN], [DARK_MAGICIAN] * 16)
    write_list(folder / "rd-0002.ydk", [MONSTER_REBORN] * 39 + [PROHIBITION])
    pool = tmp_path / "pool"
    write_list(pool / "known.ydk", [DARK_MAGICIAN] * 40)

    checked = tool.check(folder, pool=[pool])
    assert checked["lists"] == 2
    assert checked["not in the database"] == [("rd-0001", UNKNOWN)]
    assert checked["no script"] == []
    assert checked["main deck size"] == [("rd-0001", 39)]
    assert checked["extra deck size"] == [("rd-0001", 16)]
    assert checked["names a card"] == [("rd-0002", PROHIBITION)]
    # Monster Reborn, Prohibition and the unknown code are in no list of this pool.
    assert checked["new cards"] == 3


def test_a_batch_trains_every_list_but_those_that_name_a_card_or_cannot_be_played(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "decks"
    write_list(folder / "rd-0001.ydk", [DARK_MAGICIAN] * 40)
    write_list(folder / "rd-0002.ydk", [MONSTER_REBORN] * 39 + [PROHIBITION])
    write_list(folder / "rd-0003.ydk", [MONSTER_REBORN] * 40, [PROHIBITION])
    write_list(folder / "rd-0004.ydk", [MONSTER_REBORN] * 40)
    # A card of their game's own, which the engine's database does not hold.
    write_list(folder / "rd-0005.ydk", [MONSTER_REBORN] * 39 + [UNKNOWN])
    assert tool.names_cards(folder) == {"rd-0002": [PROHIBITION], "rd-0003": [PROHIBITION]}
    assert tool.unplayable(folder) == {"rd-0005": [UNKNOWN]}
    assert tool.trained(folder) == ["rd-0001", "rd-0004"]
    # A list that names a card is played, if not trained.
    assert tool.playable(folder) == ["rd-0001", "rd-0002", "rd-0003", "rd-0004"]


def test_the_lists_the_game_fields_by_their_names(tmp_path: Path) -> None:
    clone, folder = tmp_path / "clone", tmp_path / "decks"
    write_list(clone / "data/decks/b-tier-1.ydk", [DARK_MAGICIAN] * 40)
    write_list(clone / "data/decks/a-tier-1.ydk", [MONSTER_REBORN] * 40)
    write_list(clone / "data/decks/a-tier-2.ydk", [MONSTER_REBORN] * 40)
    tool.stage(clone, folder, "first")
    index = {"opponent-1-tier-1": "a-tier-1", "opponent-2-tier-1": "b-tier-1",
             "opponent-3-tier-1": "b-tier-1"}  # fmt: skip
    (clone / "data/decks/index.json").write_text(json.dumps(index), encoding="utf-8")
    # The names follow the files' order: a-tier-1, a-tier-2, b-tier-1.
    assert tool.indexed(clone, folder) == ["rd-0001", "rd-0003"]
    # A list the index names that is not staged stops it.
    (clone / "data/decks/index.json").write_text(
        json.dumps({**index, "opponent-4-tier-1": "c-tier-1"}), encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        tool.indexed(clone, folder)

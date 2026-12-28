"""The revisions a run records, and what a continuation makes of them."""

from __future__ import annotations

from pathlib import Path

import pytest

from ygo_training.environment import DUEL_RULES, EXTRA_CARDS, EXTRA_DECKS, POLICIES_DIRECTORY
from ygo_training.revisions import duel_revisions, trainer_revision
from ygo_training.run_repository import RunRepository

ROOT = Path(__file__).resolve().parents[1]


def test_a_directory_git_knows_nothing_of_has_no_revision(tmp_path, monkeypatch):
    monkeypatch.delenv(EXTRA_DECKS, raising=False)
    monkeypatch.delenv(EXTRA_CARDS, raising=False)
    assert duel_revisions(tmp_path) == {"commit": None, "clean": False}
    assert trainer_revision(tmp_path)["commit"] is None


def test_folders_of_further_decks_and_cards_are_pinned_by_what_they_give_the_duels(
    tmp_path, monkeypatch
):
    decks, cards = tmp_path / "decks", tmp_path / "cards"
    decks.mkdir()
    cards.mkdir()
    (decks / "boss.ydk").write_text("#main\n89631139\n")
    (decks / "notes.md").write_text("notes")
    (cards / "cards.cdb").write_bytes(b"cards")
    monkeypatch.setenv(EXTRA_DECKS, str(decks))
    monkeypatch.setenv(EXTRA_CARDS, str(cards))
    first = duel_revisions(tmp_path)
    assert len(first["extra_decks"]) == 1 and len(first["extra_cards"]) == 1
    # What is not a list, a rule, a script or a database is not the duels'.
    (decks / "notes.md").write_text("other notes")
    assert duel_revisions(tmp_path) == first
    # A rule beside a list is.
    (decks / "boss.lua").write_text("local tp = ...")
    ruled = duel_revisions(tmp_path)
    assert ruled["extra_decks"] != first["extra_decks"]
    assert ruled["extra_cards"] == first["extra_cards"]
    monkeypatch.delenv(EXTRA_CARDS)
    assert "extra_cards" not in duel_revisions(tmp_path)


def test_rules_other_than_the_benchs_are_pinned(tmp_path, monkeypatch):
    monkeypatch.delenv(DUEL_RULES, raising=False)
    assert "duel_rules" not in duel_revisions(tmp_path)
    monkeypatch.setenv(DUEL_RULES, "goat")
    assert duel_revisions(tmp_path)["duel_rules"] == "goat"


@pytest.mark.skipif(
    not (ROOT / POLICIES_DIRECTORY / ".git").exists(), reason="not a checkout with its submodule"
)
def test_the_duels_revisions_are_the_pilots_and_what_they_pin():
    revisions = duel_revisions(ROOT)

    assert len(revisions["commit"]) == 40 and isinstance(revisions["clean"], bool)
    for pinned in ("vendor/ocgcore", "vendor/CardScripts", "vendor/BabelCdb"):
        assert len(revisions[pinned]) == 40 and revisions[pinned] != revisions["commit"]
    assert len(trainer_revision(ROOT)["commit"]) == 40


def test_a_run_is_not_continued_on_other_pilots_or_another_engine(tmp_path):
    run = RunRepository(tmp_path)
    first = {
        "duels": 4,
        "duel_revisions": {"commit": "a" * 40, "clean": True, "vendor/ocgcore": "b" * 40},
        "trainer_revision": {"commit": "c" * 40, "clean": True},
    }
    run.initialize(first)
    # The trainer's own commit may move between invocations.
    moved = {**first, "trainer_revision": {"commit": "d" * 40, "clean": False}}
    run.initialize(moved, continue_run=True, mutable_keys={"trainer_revision"})

    other_engine = {
        **first,
        "duel_revisions": {**first["duel_revisions"], "vendor/ocgcore": "e" * 40},
    }
    with pytest.raises(ValueError, match="duel_revisions.vendor/ocgcore"):
        run.initialize(other_engine, continue_run=True, mutable_keys={"trainer_revision"})
    modified = {**first, "duel_revisions": {**first["duel_revisions"], "clean": False}}
    with pytest.raises(ValueError, match="duel_revisions.clean"):
        run.initialize(modified, continue_run=True, mutable_keys={"trainer_revision"})

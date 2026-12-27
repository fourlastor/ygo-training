"""`tools/narrow_pairings.py`: which lists a champion that meets few of them meets."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import narrow_pairings as tool


def test_a_deck_is_its_main_decks_copies(tmp_path) -> None:
    path = tmp_path / "a.ydk"
    path.write_text("#created by\n#main\n11\n11\n22\n#extra\n33\n!side\n44\n")
    assert tool.main_deck(path) == Counter({"11": 2, "22": 1})


def test_one_list_of_every_large_kind_is_met_and_the_own_one_of_its_own() -> None:
    decks = {
        "own": Counter("aab"),
        "kin": Counter("aac"),
        "far": Counter("xyz"),
        "mid": Counter("xyw"),
        "near": Counter("xwv"),
        "lone": Counter("qqq"),
    }
    kinds = {"own": 1, "kin": 1, "far": 2, "mid": 2, "near": 2, "lone": 3}
    # Two of far's cards and two of near's are mid's; its own kind counts however small it is.
    assert tool.met(kinds, "own", decks, least=2) == ["own", "mid"]
    assert tool.met(kinds, "lone", decks, least=3) == ["mid", "lone"]

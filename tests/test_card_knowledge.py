"""`tools/card_knowledge.py`: the share of a deck's card copies a network trained with."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import card_knowledge as tool


def test_copies_read_a_printing_as_its_card_and_count_each_copy() -> None:
    deck = tool.copies([1, 1, 11, 2, 3], {11: 1})
    assert deck == Counter({1: 3, 2: 1, 3: 1})
    assert tool.known(deck, {1, 2}) == pytest.approx(4 / 5)
    assert tool.known(Counter(), {1}) == 0


def test_a_network_s_cards_from_its_lists_its_clusters_or_the_pool_s_decks(
    tmp_path: Path,
) -> None:
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "tl-00001.ydk").write_text("#main\n1\n1\n#extra\n5\n!side\n9\n")
    (lists / "tl-00002.ydk").write_text("#main\n12\n")
    (lists / "kept.ydk").write_text("#main\n7\n")  # not a staged list's name
    pool = {"a": Counter({3: 2}), "b": Counter({4: 1})}
    # The Side Deck is not played; a printing is its card.
    assert tool.trained(str(lists), pool.__getitem__, {12: 2}) == {1, 2, 5}
    clusters = tmp_path / "clusters.json"
    clusters.write_text(json.dumps({"clusters": {"a": 0, "b": 1}}))
    assert tool.trained(str(clusters), pool.__getitem__, {}) == {3, 4}
    assert tool.trained("b", pool.__getitem__, {}) == {4}


def test_each_deck_of_the_suites_once_with_its_share_known_to_each_network(
    tmp_path: Path,
) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "cases": [
                    {"learner": "x", "opponent": "y,x"},
                    {"learner": "z", "opponent": "x,y"},
                ]
            }
        )
    )
    assert tool.suite_decks([suite]) == ["x", "y", "z"]
    told = tool.knowledge(
        {"x": Counter({1: 3, 2: 1}), "y": Counter({2: 2})}, {"one": {1}, "two": {1, 2}}
    )
    assert told == {"x": {"one": 0.75, "two": 1.0}, "y": {"one": 0.0, "two": 1.0}}

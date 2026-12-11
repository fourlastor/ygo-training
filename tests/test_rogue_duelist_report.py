"""`tools/rogue_duelist_report.py`: the readings of a batch of Rogue Duelist's decks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import rogue_duelist_report as tool


def ai_file(path: Path, deck: str, theirs: list[str], won: list[int | None]) -> None:
    """Our side's games with DECK against each of THEIRS, two deals each, our side second in
    the first (their AI in seat 0) and first in the second; WON says, game by game, whether
    our side won (None a draw)."""
    games = []
    results = iter(won)
    for their in theirs:
        for outside, seed in ((0, 2012), (1, 2013)):
            ours = 1 - outside
            result = next(results)
            winner = None if result is None else (ours if result else outside)
            games.append(
                {"ours": deck, "theirs": their, "outside": outside, "seed": seed,
                 "winner": winner, "failure": None}
            )  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ours": "x", "against": "outside", "games": games}))


def learn_file(path: Path, outcomes: dict[str, list[str]]) -> None:
    suite = {f"{deck}-vs-each-checkpoint": {"outcomes": told} for deck, told in outcomes.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"records": [{"evaluation_suite": suite}]}))


def test_the_readings(tmp_path: Path) -> None:
    decks = ["rd-0001", "rd-0002", "rd-0003"]
    (tmp_path / "indexed.txt").write_text("\n".join(decks) + "\n")
    # Batch seven wins half of each deck's six games; the network wins five of six with the
    # first two decks and four with the third.
    for deck in decks:
        ai_file(tmp_path / "ai/start" / f"{deck}.json", deck, decks, [1, 0, 1, 0, 1, 0])
    ai_file(tmp_path / "ai/network/rd-0001.json", "rd-0001", decks, [1, 1, 1, 1, 1, 0])
    ai_file(tmp_path / "ai/network/rd-0002.json", "rd-0002", decks, [1, 1, 1, 0, 1, 1])
    ai_file(tmp_path / "ai/network/rd-0003.json", "rd-0003", decks, [1, 1, 0, 1, 1, None])
    start = {"rd-0001": ["win", "loss"] * 4, "rd-0002": ["loss", "loss"] * 4}
    learn_file(tmp_path / "0/learn.json", start)
    learn_file(tmp_path / "10/learn.json", {"rd-0001": ["win"] * 8, "rd-0002": ["loss"] * 8})
    learn_file(tmp_path / "20/learn.json", {"rd-0001": ["win"] * 8, "rd-0002": ["win"] * 8})
    (tmp_path / "batch.metrics.jsonl").write_text(
        "\n".join(json.dumps({"wall_seconds": 1800}) for _ in range(4)) + "\n"
    )

    found = tool.report(tmp_path, [10, 20], "batch", trained={"rd-0001", "rd-0002"})
    ai = found["against their AI"]
    # Each deck's gain: 2/6, 2/6 and 1.5/6 over batch seven's half.
    assert ai["gain"] == pytest.approx((2 / 6 + 2 / 6 + 1.5 / 6) / 3)
    assert ai["reading"] == "gains"
    assert ai["shares"]["start"] == pytest.approx(0.5)
    # Our side begins the second deal of each pairing: batch seven lost all of those.
    assert ai["first"]["start"] == 0.0
    assert ai["untrained"] == {"rd-0003": {"start": 0.5, "network": pytest.approx(4.5 / 6)}}
    assert ai["failed"] == {"start": 0, "network": 0}
    learned = found["learn"]
    assert learned["start"] == pytest.approx(0.25)
    assert learned["gains"][20]["gap"] == pytest.approx(0.75)
    assert learned["gains"][10]["gap"] == pytest.approx(0.25)
    assert learned["of the last"][10] == pytest.approx(1 / 3)
    assert learned["reading"] == "learns"
    assert found["hours"] == pytest.approx(2.0)
    shown = tool.shown(found, [10, 20])
    assert shown.startswith("1. Against their AI: gains")
    assert "rd-0003, not trained" in shown


def test_a_network_no_better_than_batch_seven(tmp_path: Path) -> None:
    decks = ["rd-0001", "rd-0002"]
    (tmp_path / "indexed.txt").write_text("\n".join(decks) + "\n")
    for name in ("start", "network"):
        ai_file(tmp_path / "ai" / name / "rd-0001.json", "rd-0001", decks, [1, 0, 1, 0])
    ai_file(tmp_path / "ai/start/rd-0002.json", "rd-0002", decks, [1, 1, 0, 0])
    ai_file(tmp_path / "ai/network/rd-0002.json", "rd-0002", decks, [1, 1, 1, 0])
    found = tool.ai_reading(tmp_path, trained=set(decks))
    assert found["gain"] == pytest.approx(0.125)
    assert found["reading"] == "not told apart"


def test_a_twin_against_the_batch_on_the_same_deals(tmp_path: Path) -> None:
    decks = ["rd-0001", "rd-0002", "rd-0003"]
    twin, batch = tmp_path / "twin", tmp_path / "batch"
    for directory in (twin, batch):
        (directory / "indexed.txt").parent.mkdir(parents=True)
        (directory / "indexed.txt").write_text("\n".join(decks) + "\n")
        for deck in decks:
            ai_file(directory / "ai/start" / f"{deck}.json", deck, decks, [1, 0, 1, 0, 1, 0])
    # The batch wins four of each deck's six games; the twin five, five and four with a draw.
    for deck in decks:
        ai_file(batch / "ai/network" / f"{deck}.json", deck, decks, [1, 1, 1, 1, 0, 0])
    ai_file(twin / "ai/network/rd-0001.json", "rd-0001", decks, [1, 1, 1, 1, 1, 0])
    ai_file(twin / "ai/network/rd-0002.json", "rd-0002", decks, [1, 1, 1, 0, 1, 1])
    ai_file(twin / "ai/network/rd-0003.json", "rd-0003", decks, [1, 1, 0, 1, 1, None])
    start = {"rd-0001": ["win", "loss"] * 4, "rd-0002": ["loss", "loss"] * 4}
    for directory in (twin, batch):
        learn_file(directory / "0/learn.json", start)
    learn_file(batch / "20/learn.json", {"rd-0001": ["win"] * 8, "rd-0002": ["loss"] * 8})
    learn_file(twin / "10/learn.json", {"rd-0001": ["win"] * 8, "rd-0002": ["win"] * 8})

    found = tool.report(twin, [10], "twin", trained=set(decks[:2]), against=(batch, 20))
    against = found["against"]
    # Each deck's gap: 1/6, 1/6 and 0.5/6 over the batch's four of six.
    assert against["against their AI"]["gain"] == pytest.approx((1 / 6 + 1 / 6 + 0.5 / 6) / 3)
    assert against["against their AI"]["reading"] == "plays better"
    assert against["against their AI"]["least"][0] == ("rd-0003", pytest.approx(0.5 / 6))
    # Deal by deal: the twin wins the eight games of rd-0002 the batch lost.
    assert against["against batch seven"]["gain"] == pytest.approx(0.5)
    assert against["against batch seven"]["reading"] == "plays better"
    shown = tool.shown(found, [10])
    assert "3. Against batch at 20: against their AI, plays better" in shown


def test_a_twin_measured_on_another_suite_is_refused(tmp_path: Path) -> None:
    decks = ["rd-0001"]
    twin, batch = tmp_path / "twin", tmp_path / "batch"
    for directory in (twin, batch):
        directory.mkdir()
        (directory / "indexed.txt").write_text("rd-0001\n")
        ai_file(directory / "ai/network/rd-0001.json", "rd-0001", decks, [1, 0])
    learn_file(twin / "10/learn.json", {"rd-0001": ["win"] * 2})
    learn_file(batch / "20/learn.json", {"rd-0002": ["win"] * 2})
    with pytest.raises(SystemExit):
        tool.compared(twin, 10, batch, 20)

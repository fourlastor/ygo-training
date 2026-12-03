"""`tools/measure_budget.py`: a student's measure read as `distilled-report` reads it, and
smaller measures cut from it that share no game, on a measure made up here."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location("measure_budget", ROOT / "tools/measure_budget.py")
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
# Its dataclasses look their module up by name.
sys.modules["measure_budget"] = tool
spec.loader.exec_module(tool)
import deck_clusters as dc

GAMES = 16
MET = ["o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8"]
# Four opponents met in each cluster, one held out; `t1` and `t2` taught, `r1` of the rest.
FOUND = {
    "clusters": {
        **{o: 0 for o in MET[:4]},
        **{o: 1 for o in MET[4:]},
        "h1": 1,
        "t1": 0,
        "t2": 1,
        "r1": 0,
    },
    "held": ["h1"],
    "test": ["t1", "t2"],
}


def suite(deck: str, games: int) -> dict:
    return {
        "name": f"suite-{deck}",
        "cases": [
            {"name": f"{deck}-vs-met-checkpoint", "opponent": ",".join(MET), "games": games},
            {"name": f"{deck}-vs-held-checkpoint", "opponent": "h1", "games": 4},
        ],
    }


def write(path: Path, deck: str, games: int, rate: float, rng: np.random.Generator) -> None:
    """A measure of `deck` winning each game at `rate`, its outcomes opponent by opponent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "suite.json").write_text(json.dumps(suite(deck, games)))
    met = ["win" if won else "loss" for won in rng.random(len(MET) * games) < rate]
    held = ["win" if won else "loss" for won in rng.random(4) < rate]

    def by_opponent(opponents: list[str], outcomes: list[str], each: int) -> dict:
        found = {}
        for i, o in enumerate(opponents):
            told = outcomes[i * each : (i + 1) * each]
            wins = told.count("win")
            found[o] = {"games": each, "wins": wins, "losses": each - wins}
        return found

    cases = {
        f"{deck}-vs-met-checkpoint": {
            "outcomes": met,
            "by_opponent": by_opponent(MET, met, games),
        },
        f"{deck}-vs-held-checkpoint": {
            "outcomes": held,
            "by_opponent": by_opponent(["h1"], held, 4),
        },
    }
    path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))


@pytest.fixture
def measure(tmp_path: Path) -> Path:
    rng = np.random.default_rng(2012)
    for cluster, deck in ((0, "t1"), (1, "t2")):
        before = tmp_path / "before" / f"cluster-{cluster}" / deck
        write(before / "start.json", deck, GAMES, 0.5, rng)
        write(before / "single.json", deck, GAMES, 0.7, rng)
        for arm, rate in (("a", 0.6), ("b", 0.65)):
            for point in (2, 4):
                place = tmp_path / arm / f"cluster-{cluster}" / deck / f"student-{point}.json"
                write(place, deck, GAMES, rate, rng)
    for arm in ("a", "b"):
        others = tmp_path / arm / "others" / "r1"
        write(others / "start.json", "r1", 4, 0.5, rng)
        for point in (2, 4):
            write(others / f"student-{point}.json", "r1", 4, 0.52, rng)
    return tmp_path


def test_the_full_measure_reads_as_the_report_does(measure: Path) -> None:
    taught_gaps, on_taught, rest_gaps, on_rest = tool.readings(["a", "b"], [2, 4])
    taught = tool.with_gaps(tool.taught_decks(measure, ["a", "b"], [2, 4], FOUND), taught_gaps)
    rest = tool.with_gaps(tool.rest_decks(measure, ["a", "b"], [2, 4], FOUND), rest_gaps)
    assert [d.name for d in taught] == ["t1", "t2"] and [d.name for d in rest] == ["r1"]
    full = tool.measured(taught, list(taught_gaps), [tool.whole(d) for d in taught])
    full_rest = tool.measured(rest, list(rest_gaps), [tool.whole(d) for d in rest])
    for arm in ("a", "b"):
        told = dc.distilled_report(
            FOUND, measure / arm, measure / "before", [0, 1], ["student-2", "student-4"],
            teachers="single",
        )  # fmt: skip
        for point in (2, 4):
            entry = told["names"][f"student-{point}"]
            net = f"{arm}-{point}"
            assert full[f"{net} keeps"] == pytest.approx(entry["keeps"], abs=1e-12)
            assert full[f"{net} loses"] == pytest.approx(entry["loses"], abs=1e-12)
            assert full_rest[f"{net} rest"] == pytest.approx(entry["rest"], abs=1e-12)
            reading = next(r for r in on_taught if r.name == f"{net} reading 1")
            assert tool.verdict(reading, full) == entry["reading 1"]
            reading = next(r for r in on_rest if r.name == f"{net} reading 2")
            assert tool.verdict(reading, full_rest) == entry["reading 2"]
    assert {r.name for r in on_taught if r.kind == "paired"} == {
        "a-4 - a-2",
        "b-4 - b-2",
        "b-2 - a-4",
        "b-4 - a-4",
    }


def test_smaller_measures_share_no_game_and_cover_the_full_one(measure: Path) -> None:
    taught_gaps, *_ = tool.readings(["a"], [2, 4])
    (deck, _) = tool.with_gaps(tool.taught_decks(measure, ["a"], [2, 4], FOUND), taught_gaps)
    rng = np.random.default_rng(7)
    for games, parts in ((4, 2), (8, 4), (1, 2), (2, 1)):
        cuts = tool.partitions(rng, deck, games, parts)
        assert len(cuts) == GAMES // games * parts
        seen = np.zeros((len(deck.opponents), GAMES), dtype=int)
        for rows, deals in cuts:
            assert len(deals) == games
            if games > 1:
                # As many deals of each seat: the seats alternate deal by deal.
                assert np.sum(deals % 2 == 0) == games // 2
            # Each group holds opponents of every cluster, dealt round.
            assert set(deck.cluster_of[rows]) == {0, 1}
            seen[np.ix_(rows, deals)] += 1
        assert (seen == 1).all()


def test_a_cut_reads_as_the_full_measure_on_its_games(measure: Path) -> None:
    """A measure cut to the first four deals reads as the same measure made of them alone."""
    taught_gaps, *_ = tool.readings(["a"], [2, 4])
    taught = tool.with_gaps(tool.taught_decks(measure, ["a"], [2, 4], FOUND), taught_gaps)
    first = [(np.arange(len(d.opponents)), np.arange(4)) for d in taught]
    cut = tool.measured(taught, list(taught_gaps), first)
    for d in taught:
        d.nets = {net: table[:, :4] for net, table in d.nets.items()}
        d.gaps = {}
    alone = tool.with_gaps(taught, taught_gaps)
    found = tool.measured(alone, list(taught_gaps), [tool.whole(d) for d in alone])
    for name in taught_gaps:
        assert cut[name] == pytest.approx(found[name], abs=1e-12)


def test_the_report_runs_end_to_end(measure: Path) -> None:
    shown = tool.report(measure, FOUND, ["a", "b"], [2, 4], cuts=2, seed=2012)
    assert "a and b: 2 taught decks, 1 decks of the rest" in shown
    assert "8 opponents met x 16 games + 1 held out x 4 = 132 games" in shown
    # Four opponents of a cluster: no design of eight groups.
    assert " 1/8 " not in shown and " 1/4 " in shown

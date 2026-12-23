"""The start of the every-answer arms (`tools/every_answer.py start`): a ring as it stood at a
checkpoint, made in another folder by hard links, its past selves its own learner's."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Self

import pytest

from ygo_training.environment import DuelError

ROOT = Path(__file__).resolve().parents[1]


def ring(tmp_path: Path) -> Path:
    made = tmp_path / "entropy"
    for place in range(3):
        run = made / f"r{place}"
        (run / "checkpoints").mkdir(parents=True)
        versions = [3, 7, 9] if place == 2 else [7, 9]
        for version in versions:
            (run / "checkpoints" / f"model-{version:05d}.pt").write_bytes(bytes([version]))
        for version in range(10):
            (run / "checkpoints" / f"model-{version:05d}.pt.json").write_text("{}")
        (run / "metrics.jsonl").write_text(
            "".join(
                json.dumps({"version": version, "wall_seconds": 20.0}) + "\n"
                for version in range(10)
            )
        )
        (run / "run.json").write_text(
            json.dumps(
                {"schedule_origin": 0, "past_selves": {"learner": str(made / "r2"), "every": 4}}
            )
        )
    return made


def test_a_ring_is_started_where_another_stood(tmp_path):
    source = ring(tmp_path)
    target = tmp_path / "branches"
    tool = [sys.executable, str(ROOT / "tools" / "every_answer.py")]
    subprocess.run([*tool, "start", str(source), str(target), "7"], check=True, capture_output=True)
    learner = target / "r2"
    # The learner's every checkpoint to 7, the others' at 7; every description to 7.
    assert sorted(path.name for path in (learner / "checkpoints").glob("*.pt")) == [
        "model-00003.pt",
        "model-00007.pt",
    ]
    assert sorted(path.name for path in (target / "r0" / "checkpoints").glob("*.pt")) == [
        "model-00007.pt"
    ]
    assert len(list((target / "r0" / "checkpoints").glob("*.pt.json"))) == 8
    # Linked, not copied; the metrics to 7; the past selves the new learner's.
    assert (learner / "checkpoints" / "model-00007.pt").stat().st_ino == (
        source / "r2" / "checkpoints" / "model-00007.pt"
    ).stat().st_ino
    lines = (target / "r1" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["version"] for line in lines] == list(range(8))
    described = json.loads((target / "r0" / "run.json").read_text())
    assert Path(described["past_selves"]["learner"]) == learner.resolve()
    assert json.loads((source / "r0" / "run.json").read_text())["past_selves"]["learner"] == str(
        source / "r2"
    )
    # Not over a folder that is there, nor where the ring did not stand.
    again = subprocess.run(
        [*tool, "start", str(source), str(target), "7"], capture_output=True, check=False
    )
    assert again.returncode != 0
    missing = subprocess.run(
        [*tool, "start", str(source), str(tmp_path / "other"), "5"],
        capture_output=True,
        check=False,
    )
    assert missing.returncode != 0 and not (tmp_path / "other").exists()
    told = subprocess.run(
        [*tool, "pace", str(target), "--control", str(source), "--from", "3", "--skip", "0"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "540 learner updates an hour" in told.stdout


def test_searches_told_pooled_each_game_its_own(tmp_path):
    """`told --also` pools the answers asked at several searches' decisions
    (experiments/2026-12-19-exploiters-and-the-search.md): a game of one search is never one of
    another's, and the large mistakes are told by the correction and by the search's answer."""

    def found(name: str, rows: list[dict]) -> Path:
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "search": name,
                    "searched_checkpoint": "network.pt",
                    "networks": {"start": "network.pt", "arm": "arm.pt"},
                    "games": 1,
                    "searched": len(rows),
                    "unplayed": 0,
                    "start_apart": 0,
                    "decisions": rows,
                }
            )
        )
        return path

    def row(chosen: int, first: int, lead: float | None, arm: int) -> dict:
        return {
            "game": 0,
            "before": chosen,
            "kind": "Chain",
            "chosen": chosen,
            "first": first,
            "lead": lead,
            "first_kind": "Pass",
            "chosen_kind": "Activate",
            "first_said": "Chain: Pass",
            "chosen_said": "Chain: Activate Mirror Force",
            "asked": {"start": [first, 0.1, 0.9, 0.0], "arm": [arm, 0.5, 0.5, 0.0]},
        }

    one = found("one", [row(1, 0, 0.2, 1), row(2, 2, None, 2)])
    two = found("two", [row(1, 0, 0.3, 0), row(3, 3, None, 1)])
    tool = [sys.executable, str(ROOT / "tools" / "every_answer.py"), "told"]
    alone = subprocess.run(
        [*tool, str(one), "arm=start"], check=True, capture_output=True, text=True
    ).stdout
    pooled = subprocess.run(
        [*tool, str(one), "arm=start", "--also", str(two)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    first_line = "its first choice the search's answer"
    # One search's single game tells no spread; pooled, the two searches' games are two.
    assert "inf" in next(line for line in alone.splitlines() if first_line in line)
    assert (
        "pooled, 2 searches: 4 decisions asked in 2 games, 2 left by the search, "
        "2 large mistakes, 2 kept"
    ) in pooled
    told = next(line for line in pooled.splitlines() if first_line in line)
    assert "50.00 ± 50.00" in told and "inf" not in told
    assert "Pass -> Activate (2)" in pooled
    assert "Chain: Activate Mirror Force (2)" in pooled


def test_a_pairs_difference_told_less_anothers(tmp_path):
    """`told --between` reads one pair's difference less another's, decision by decision, the
    error by the games (experiments/2026-12-22-search-imitation-16m.md)."""
    # At four large mistakes of four games, whether each network's first choice is the search's
    # answer, and the chance it gives it.
    answers = {
        "wide": ([1, 1, 1, 0], [0.9, 0.8, 0.6, 0.3]),
        "wide-control": ([0, 0, 1, 0], [0.2, 0.2, 0.6, 0.2]),
        "first": ([1, 0, 0, 0], [0.5, 0.2, 0.2, 0.1]),
        "first-control": ([0, 0, 0, 0], [0.1, 0.1, 0.2, 0.2]),
    }
    rows = [
        {
            "game": game,
            "before": 0,
            "kind": "Idle",
            "chosen": 1,
            "first": 0,
            "lead": 0.2,
            "asked": {
                "start": [0, 0.1, 0.9, 0.0],
                **{
                    label: [first[game], chance[game], 0.5, 0.0]
                    for label, (first, chance) in answers.items()
                },
            },
        }
        for game in range(4)
    ]
    path = tmp_path / "mistakes.json"
    path.write_text(
        json.dumps(
            {
                "search": "one",
                "searched_checkpoint": "network.pt",
                "networks": {},
                "games": 4,
                "searched": 4,
                "unplayed": 0,
                "start_apart": 0,
                "decisions": rows,
            }
        )
    )
    tool = [sys.executable, str(ROOT / "tools" / "every_answer.py"), "told", str(path)]
    pairs = ["wide=wide-control", "first=first-control"]
    plain = subprocess.run([*tool, *pairs], check=True, capture_output=True, text=True).stdout
    told = subprocess.run(
        [*tool, *pairs, "--between", ":".join(pairs)], check=True, capture_output=True, text=True
    ).stdout
    # The pairs are told as they are without it, and it comes after them.
    assert told.startswith(plain)
    between = told[len(plain) :]
    assert "(wide less wide-control) less (first less first-control)" in between
    # 1, 1, 0, 0 less 1, 0, 0, 0: a mean of a quarter over four games, its error a quarter.
    first = next(line for line in between.splitlines() if "first choice the search's" in line)
    assert "50.00 ± 28.87   25.00 ± 25.00  less +25.00 ± 25.00" in first
    # 0.7, 0.6, 0.0, 0.1 less 0.4, 0.1, 0.0, -0.1.
    chance = next(line for line in between.splitlines() if "the chance it gives the" in line)
    assert "35.00" in chance and "10.00" in chance and "less +25.00" in chance


def test_departures_weighed_to_the_large_mistakes_sureness(tmp_path):
    """`directed` (experiments/2026-12-21-exploiters-from-the-network.md): an arm's departures from
    the start at the decisions the search kept are weighed, band by band of the start's chance of
    its first choice, as the large mistakes lie, a large mistake in a band without a kept
    decision left out of the weighing; the differences' errors by game."""

    def row(game: int, chosen: int, first: int, sure: float, arm: int) -> dict:
        return {
            "game": game,
            "chosen": chosen,
            "first": first,
            "lead": 0.2 if chosen != first else None,
            "asked": {"start": [first, 0.1, sure, 0.0], "arm": [arm, 0.5, 0.5, 0.0]},
        }

    rows = [
        # Large mistakes: two at an even chance, one the search's answer; one at 0.05, alone.
        row(0, 1, 0, 0.5, 1),
        row(1, 1, 0, 0.5, 0),
        row(2, 1, 0, 0.05, 1),
        # Kept: at an even chance one of two left; at 0.9995 neither.
        row(0, 2, 2, 0.5, 3),
        row(1, 2, 2, 0.5, 2),
        row(2, 2, 2, 0.9995, 2),
        row(0, 2, 2, 0.9995, 2),
    ]
    path = tmp_path / "mistakes.json"
    path.write_text(json.dumps({"decisions": rows}))
    told = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "every_answer.py"), "directed", str(path), "arm"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    told = " ".join(told.split())
    assert "1 large mistakes in bands without a kept decision" in told
    assert "at the large mistakes, the search's answer 66.67 ± 33.33" in told
    assert "another than the start's 66.67 ± 33.33 (the search's answer at 100.0% of them)" in told
    assert "kept, another than the start's 25.00 ± 18.75" in told
    assert "kept, weighed to the large mistakes' sureness 50.00" in told
    # Each game's parts: the large mistakes' about 2/3 over 3, the kept of the even band's about
    # 1/2 over 2, taken away: -5/36, 1/36 and 4/36; the root of their squares' sum times 3/2.
    assert f"+16.67 ± {100 * math.sqrt(42 / 1296 * 1.5):4.2f}" in told
    assert "+41.67 ± 28.94" in told
    assert "inf" not in told and "nan" not in told


class Duel:
    """A duel as an episode plays it: SHOWN to its seat at each decision, over at DIGEST."""

    def __init__(self, shown: list[dict], digest: str) -> None:
        self.shown, self.digest, self.given = shown, digest, 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def advance(self) -> dict:
        if self.given == len(self.shown):
            return {"decision": None, "over": {"digest": self.digest}}
        return {"decision": self.shown[self.given], "over": None}

    def choose(self, answer: int) -> None:
        if answer >= len(self.shown[self.given]["choices"]):
            raise DuelError("the answer was refused")
        self.given += 1


def test_a_searched_game_is_asked_in_another_view_only_where_it_is_the_same_duel(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from every_answer import positions

    def seen(name: str, *offered: int) -> list[dict]:
        return [
            {"said": f"{name}-{place}", "choices": [None] * count}
            for place, count in enumerate(offered)
        ]

    # By the deal, and whether the seat is shown what it keeps: the duel the same answers make.
    duels = {
        (1, True): (seen("kept", 3, 2, 3), "one"),
        (1, False): (seen("shown", 3, 2, 3), "one"),
        # Every answer still taken, but another duel: a card its pilot placed elsewhere.
        (2, True): (seen("kept", 3, 2, 3), "two"),
        (2, False): (seen("shown", 3, 2, 3), "another"),
        # An answer no longer offered.
        (3, True): (seen("kept", 3, 2, 3), "three"),
        (3, False): (seen("shown", 3, 2, 1), "three"),
        # The same duel, a command it holds back offered at its first decision.
        (4, True): (seen("kept", 3, 2, 3), "four"),
        (4, False): (seen("shown", 4, 2, 3), "four"),
    }

    class Table:
        def start(self, setup: dict) -> Duel:
            return Duel(*duels[setup["seed"], bool(setup["seats"][0].get("kept"))])

    records = {
        game: {
            "a": "own",
            "b": "other",
            "seat": 0,
            "seed": game,
            "search": {"answers": [1, 0, 2], "digest": duels[game, True][1]},
        }
        for game in (1, 2, 3, 4)
    }
    found = {
        "views": ["kept", "shown"],
        "decisions": [
            {"game": game, "before": before, "answers": 3}
            for game in (4, 3, 2, 1)
            for before in (2, 0)
        ],
    }

    def told(view: str) -> dict:
        return {
            (decision["game"], decision["before"]): None if one is None else one["said"]
            for decision, one in positions(Table(), found, records, view)
        }

    # In the seats it was searched in, every decision as it was, by game and by its place there.
    assert list(told("kept")) == [(game, before) for game in (1, 2, 3, 4) for before in (0, 2)]
    assert told("kept") == {
        (game, before): f"kept-{before}" for game in (1, 2, 3, 4) for before in (0, 2)
    }
    assert told("shown") == {
        (1, 0): "shown-0",
        (1, 2): "shown-2",
        (2, 0): None,
        (2, 2): None,
        (3, 0): None,
        (3, 2): None,
        (4, 0): None,
        (4, 2): "shown-2",
    }
    # A game that is another duel in the very seats it was searched in is no longer that search's.
    records[2]["search"]["digest"] = "older"
    with pytest.raises(SystemExit, match="game 2 does not play again as it was searched"):
        told("kept")
    records[2]["search"]["digest"] = "two"
    duels[1, True] = (seen("kept", 3, 2, 4), "one")
    with pytest.raises(SystemExit, match="game 1 does not come to its decision 2"):
        told("kept")
    # A deck that is not there is said, not taken for a game that parted.
    monkeypatch.setattr(Table, "start", refused)
    with pytest.raises(DuelError, match="no deck"):
        told("shown")


def refused(*_: object) -> Duel:
    raise DuelError("cannot start the duel: no deck")

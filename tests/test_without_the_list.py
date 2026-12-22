"""`tools/without_the_list.py` and the worlds of `tools/in_place.py` dealt from another list: the
lists that fit what a seat was shown and the chance of each, a mistake's lead each way and the
share that stands with its error by games; through the pool, a world dealt from the other player's
own list by its name the world dealt plain, and one of another list played to its end."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tests.test_web_client_duels import needs_the_environment, network

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location(
    "without_the_list", ROOT / "tools/without_the_list.py"
)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules["without_the_list"] = tool
SPEC.loader.exec_module(tool)

TYPHOON, DISAPPEARANCE = 5318639, 57139487
SANGAN, SYNCHRON, BARBAROS = 26202165, 63977008, 78651105
URBELLUM = 80108118


def written(folder: Path, name: str, main: list[int], extra: list[int]) -> None:
    lines = ["#main", *map(str, main), "#extra", *map(str, extra), "!side", str(BARBAROS)]
    (folder / f"{name}.ydk").write_text("\n".join(lines) + "\n")


@needs_the_environment
def test_the_lists_that_fit(tmp_path: Path, monkeypatch) -> None:
    others = [DISAPPEARANCE, SANGAN, BARBAROS]
    written(tmp_path, "a-own", [TYPHOON] * 2 + others + [SYNCHRON], [URBELLUM])
    written(tmp_path, "b-more", [TYPHOON] * 3 + others, [URBELLUM])
    # A Synchro Monster filed in the Main Deck, which the engine puts where it belongs.
    written(tmp_path, "c-misfiled", [TYPHOON] * 2 + others + [SYNCHRON, URBELLUM], [])
    written(tmp_path, "d-without", [DISAPPEARANCE] * 3 + others, [URBELLUM])
    written(tmp_path, "e-longer", [TYPHOON] * 3 + others + [SYNCHRON], [URBELLUM])
    monkeypatch.setenv("YGO_EXTRA_DECKS", str(tmp_path))
    lists = tool.Lists()
    own = lists.place["a-own"]

    def card(code: int, location: int, controller: int = 1) -> dict[str, int]:
        return {"code": code, "location": location, "controller": controller}

    # The seat's own cards are not told, nor a card no list has (a token), nor a third Typhoon,
    # which cannot be of a list of two; the cards Set are counted by where they are.
    view = [card(TYPHOON, 5)] * 3 + [card(SANGAN, 3, 0), card(73915052, 3), card(0, 1)]
    view += [card(0, tool.SPELL_ZONE)] * 2 + [card(0, tool.MONSTER_ZONE)]
    seen, spells, monsters = lists.shown({"cards": view}, own)
    assert {code: seen[at] for code, at in lists.column.items() if seen[at]} == {TYPHOON: 2}
    assert (spells, monsters) == (2, 1)

    def fits(ever: list[int], now: list[int], spells: int = 0, monsters: int = 0):
        counted = []
        for codes in (ever, now):
            counts = np.zeros(len(lists.column), dtype=np.int64)
            for code in codes:
                counts[lists.column[code]] += 1
            counted.append(counts)
        places, chances = lists.fitting(own, *counted, spells, monsters)
        return {lists.names[at]: pytest.approx(chance) for at, chance in zip(places, chances)}

    # Nothing shown: every list of the same sizes, alike.
    quarter = {name: 1 / 4 for name in ("a-own", "b-more", "c-misfiled", "d-without")}
    assert fits([], []) == quarter
    # A Typhoon shown is one of two in the first and the third, one of three in the second.
    typhoon = {"a-own": 2 / 7, "b-more": 3 / 7, "c-misfiled": 2 / 7}
    assert fits([TYPHOON], [TYPHOON]) == typhoon
    # So is one shown before and hidden since; a card of the Extra Deck changes no chance.
    assert fits([TYPHOON], []) == typhoon
    assert fits([TYPHOON, URBELLUM], [URBELLUM]) == typhoon
    # Enough others for the cards Set: three Spells or Traps, or two monsters Set from the hand.
    assert fits([TYPHOON], [TYPHOON], spells=3) == {"b-more": 1}
    assert fits([TYPHOON], [TYPHOON], monsters=2) == {"a-own": 1 / 2, "c-misfiled": 1 / 2}


def test_a_lead_each_way_and_the_share_that_stands() -> None:
    results = {
        "own": {"first": [0.0, 0.5, None, 1.0], "chosen": [1.0, 1.0, 1.0, None]},
        "fitting": {"first": [0.0, 1.0, 1.0, 1.0], "chosen": [1.0, 1.0, 1.0, 0.0]},
    }
    # Over the worlds both answers have a result in.
    assert tool.leads({"results": results}) == pytest.approx((75.0, 0.0))
    results["own"]["first"] = [None] * 4
    assert tool.leads({"results": results}) is None
    # A game's mistakes are one: its values together, the plain standard error where each is alone.
    alone = [(game, value) for game, value in enumerate([3.0, -1.0, -2.0])]
    assert tool.spread(alone) == pytest.approx(math.sqrt(14 * 3 / 2))
    together = [(0, 3.0), (0, 1.0), (1, -4.0)]
    assert tool.spread(together) == pytest.approx(math.sqrt(32 * 2))


def test_the_report(capsys, tmp_path: Path) -> None:
    def mistake(game: int, fit: int, chance: float, own: float, fitting: float) -> dict:
        return {
            "search": "s",
            "game": game,
            "before": 10,
            "turn": 3,
            "kind": "Chain",
            "first": 0,
            "chosen": 1,
            "fit": fit,
            "chance_own": chance,
            "results": {
                "own": {"first": [0.0], "chosen": [own]},
                "fitting": {"first": [0.0], "chosen": [fitting]},
            },
        }

    mistakes = [
        mistake(0, 1, 1.0, 0.2, 0.2),
        mistake(1, 1, 1.0, 0.4, 0.4),
        mistake(2, 40, 0.02, 0.2, 0.0),
        mistake(3, 40, 0.02, 0.4, 0.2),
    ]
    found = tmp_path / "found.json"
    found.write_text(json.dumps({"mistakes": mistakes, "large": 5}))
    asked = [
        {"game": game, "before": 10, "asked": {"one": [answers[0]], "less": [answers[1]]}}
        for game, answers in enumerate([(1, 1), (1, 0), (0, 1), (0, 0)])
    ]
    students = tmp_path / "students.json"
    students.write_text(json.dumps({"decisions": asked}))
    tool.report(argparse.Namespace(found=[found], students=students, uptake=("one", "less")))
    told = {
        line.strip()[:34].strip(): line.split() for line in capsys.readouterr().out.splitlines()
    }
    assert told["5 large mistakes, 4 told, 1.0 worl"]
    cells = [float(cell) for cell in told["large mistakes"][2:] if cell != "±"]
    assert cells[1::1][:1] == [pytest.approx(30.0)]
    # The share that stands: 80 points of 120.
    assert cells[-2] == pytest.approx(0.67)
    assert float(told["1 to 1"][-3]) == 1.0 and float(told["31 to 613"][-3]) == pytest.approx(0.33)
    assert told["one alone"][2] == told["less alone"][2] == told["both"][1] == "1"


@pytest.fixture(scope="module")
def dealt_plays(tmp_path_factory):
    from winnable_duels import plain_games

    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool

    # The pool's Blackwings under another name, and a list of one Trap alone.
    folder = tmp_path_factory.mktemp("lists")
    with Environment(ROOT) as environment:
        main, extra = (list(environment.decks["blackwing"][pile]) for pile in ("main", "extra"))
    written(folder, "their-own", main, extra)
    written(folder, "another", [DISAPPEARANCE] * len(main), extra)
    patch = pytest.MonkeyPatch()
    patch.setenv("YGO_EXTRA_DECKS", str(folder))
    try:
        model = held = network(5)
        games = [
            {**game, "other": "checkpoint"}
            for game in evaluation_assignments(["their-own"], 2, 62_000)
        ]
        args = argparse.Namespace(candidates=2, limit=1000)
        with Environment(ROOT) as environment, DuelPool(ROOT, threads=2, slots=64) as pool:
            played, tasks = plain_games(
                pool,
                (model, held),
                "cpu",
                "blackwing",
                games,
                args,
                describer(environment),
                pool.choice_names,
            )
            # Of the game its seat begins, the first decisions, nothing of the other's shown yet,
            # and the last, their cards on the field.
            begun = [task for task in tasks if games[task["game"]]["learner_player"] == 0]
            begun.sort(key=lambda task: task["cut"])
            chosen = [*begun[:2], begun[-1]]
            worlds = range(3)
            ways, plan = [], []
            for each in chosen:
                answers = each["candidates"][:2]
                for name in (None, "their-own", "another"):
                    way = {**each, "results": {answer: {} for answer in answers}}
                    if name is not None:
                        way["lists"] = dict.fromkeys(worlds, name)
                    ways.append((name, way))
                    plan += [(way, answer, world) for answer in answers for world in worlds]
            stats: Counter = Counter()
            tool.play_in_place(pool, (model, held), "cpu", played, plan, stats, copies=2)
    finally:
        patch.undo()
    return ways, stats, len(plan)


@needs_the_environment
def test_worlds_of_another_list_through_the_pool(dealt_plays) -> None:
    ways, stats, count = dealt_plays
    by = {name: [way["results"] for at, way in ways if at == name] for name, _ in ways}
    values = {
        name: [[value for of in told.values() for value in of.values()] for told in found]
        for name, found in by.items()
    }
    assert sum(len(told) for found in values.values() for told in found) == count
    # By its name, the player's own list is the world dealt plain, every play with its result.
    assert by["their-own"] == by[None]
    assert not any(None in told for told in values[None])
    # The other list's worlds are dealt until the player has shown a card it does not hold: from
    # there none is, neither the first play of a decision nor those taken back to it, and it is
    # told.
    first, second, last = values["another"]
    assert None not in first + second
    assert set(last) == {None} and stats["undealt"] == stats["failed"] == len(last)

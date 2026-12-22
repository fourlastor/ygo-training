"""`tools/pass_or_activate.py` and the drawn plays of `tools/in_place.py`: a search's windows, a
window's lead and its error with a game's windows together, the reading; two networks of different
views refused; through the pool, drawn plays the same however a game's plays are dealt to its duels,
each with its result, the draws not all alike."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from tests.test_web_client_duels import needs_the_environment, network

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location(
    "pass_or_activate", ROOT / "tools/pass_or_activate.py"
)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules["pass_or_activate"] = tool
SPEC.loader.exec_module(tool)


def decision(game: int, kind: str, first: tuple[int, str], chosen: tuple[int, str], lead, extra=()):
    candidates = [{"answer": first[0], "kind": first[1], "chance": 0.9, "said": "Chain: Pass"}]
    if chosen[0] != first[0]:
        candidates.append(
            {"answer": chosen[0], "kind": chosen[1], "chance": 0.01, "said": "Chain: Activate X"}
        )
    candidates.extend(extra)
    return {
        "game": game,
        "before": 10 + game,
        "turn": 3,
        "kind": kind,
        "answers": 4,
        "first": first[0],
        "chosen": chosen[0],
        "candidates": candidates,
        "judged": None if lead is None else {"lead": lead, "worlds": 32},
    }


def test_the_windows_of_a_search() -> None:
    activate = {"answer": 2, "kind": "Activate", "chance": 0.05, "said": "Chain: Activate Y"}
    weaker = {"answer": 3, "kind": "Activate", "chance": 0.01, "said": "Chain: Activate Z"}
    found = {
        "decisions": [
            # A large mistake, and one under the bar.
            decision(0, "Chain", (0, "Pass"), (1, "Activate"), 0.15),
            decision(1, "Chain", (0, "Pass"), (1, "Activate"), 0.05),
            # Left for an answer that is no activation, or from a first choice not Pass.
            decision(2, "Chain", (0, "Pass"), (1, "Summon"), 0.30),
            decision(3, "Chain", (0, "Activate"), (1, "Pass"), 0.30),
            # Not a chain window.
            decision(4, "Idle", (0, "Pass"), (1, "Activate"), 0.30),
            # Kept Pass, its likeliest activation played; kept with no activation: no window.
            decision(5, "Chain", (0, "Pass"), (0, "Pass"), None, (weaker, activate)),
            decision(6, "Chain", (0, "Pass"), (0, "Pass"), None),
        ]
    }
    windows = tool.windows_of("a", found, 10.0, 5)
    assert [(w["role"], w["game"]) for w in windows] == [("mistake", 0), ("kept", 5)]
    assert windows[0]["pass"] == 0 and windows[0]["activate"] == 1
    assert windows[0]["card"] == "X" and windows[0]["judged"] == 0.15
    assert windows[1]["activate"] == 2 and windows[1]["card"] == "Y"
    # KEPT of them at most, drawn alike every time.
    assert [w["role"] for w in tool.windows_of("a", found, 10.0, 0)] == ["mistake"]
    assert tool.windows_of("b", found, 10.0, 5) == [{**w, "label": "b"} for w in windows]


def test_a_windows_lead_pairs_its_draws() -> None:
    window = {
        "results": {
            "held-drawn": {"pass": [0.0, 1.0, None, 0.5], "activate": [1.0, 1.0, 1.0, None]},
            "held-first": {"pass": [None], "activate": [1.0]},
        }
    }
    # The draws with both results: (1 - 0) and (1 - 1), a mean of a half.
    assert tool.lead(window, "held-drawn") == pytest.approx(50.0)
    assert tool.lead(window, "held-first") is None
    assert tool.lead(window, "itself-drawn") is None


def test_the_error_takes_a_games_windows_together() -> None:
    # Two windows of each game alike: as many values, half the clusters, a larger error.
    apart = [(game, value) for game, value in enumerate([10.0, -10.0, 10.0, -10.0])]
    together = [(0, 10.0), (0, 10.0), (1, -10.0), (1, -10.0)]
    centre, error, count, clusters = tool.clustered(apart)
    assert (centre, count, clusters) == (0.0, 4, 4)
    centre, wider, count, clusters = tool.clustered(together)
    assert (centre, count, clusters) == (0.0, 4, 2)
    assert wider > error
    # With every value its own cluster, the plain standard error.
    values = [3.0, 1.0, 4.0, 1.0, 5.0]
    mean = sum(values) / len(values)
    plain = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values))
    assert tool.clustered(list(enumerate(values)))[1] == pytest.approx(plain)


def told_reading(leads: dict[str, list[float]]) -> list[dict]:
    windows = []
    for at in range(len(leads["itself-drawn"])):
        results = {}
        for way, values in leads.items():
            # A lead of v points as one play of each answer: v / 100 less nothing.
            results[way] = {"pass": [0.0], "activate": [values[at] / 100]}
        windows.append(
            {
                "label": "s",
                "role": "mistake",
                "game": at,
                "failed": None,
                "own": True,
                "card": "X",
                "activate_chance": 0.001,
                "judged": 0.2,
                "results": results,
            }
        )
    return windows


def reading_of(windows, capsys, folder: Path) -> str:
    output = {
        "draws": 1,
        "searches": {
            "s": {
                "recorded": True,
                "itself": False,
                "ways": list(tool.WAYS),
                "stats": {"prepared": {}, **{way: {} for way in tool.WAYS}},
            }
        },
        "windows": windows,
    }
    path = folder / "out.json"
    path.write_text(json.dumps(output))
    tool.report(argparse.Namespace(outputs=[str(path)]))
    return capsys.readouterr().out


def test_the_reading(capsys, tmp_path: Path) -> None:
    ahead = [20.0, 25.0, 30.0, 20.0, 25.0, 30.0, 20.0, 25.0]
    level = [10.0, -10.0, 5.0, -5.0, 10.0, -10.0, 5.0, -5.0]
    told = reading_of(told_reading({w: ahead for w in tool.WAYS}), capsys, tmp_path)
    assert "A WRONG BELIEF IN ITS OWN PLAY" in told
    mixed = {**{w: ahead for w in tool.WAYS}, "itself-drawn": level}
    told = reading_of(told_reading(mixed), capsys, tmp_path)
    assert "THE HELD CHECKPOINT'S ALONE" in told
    told = reading_of(told_reading({w: level for w in tool.WAYS}), capsys, tmp_path)
    assert "THE SEARCH'S ALONE" in told


def test_passings_cost_a_game_of_a_search() -> None:
    # Per game, the judged leads in points of the chain windows' departures by their way; a game
    # with none counts 0; kept answers, departures not judged and other decisions are not counted.
    found = {
        "games": [{"index": 0}, {"index": 1}, {"index": 2}],
        "decisions": [
            decision(0, "Chain", (0, "Pass"), (1, "Activate"), 0.2),
            decision(0, "Chain", (0, "Pass"), (2, "Activate"), 0.1),
            decision(2, "Chain", (1, "Activate"), (0, "Pass"), 0.05),
            decision(1, "Chain", (0, "Pass"), (0, "Pass"), None),
            decision(1, "Chain", (0, "Pass"), (1, "Activate"), None),
            decision(1, "Battle", (0, "Pass"), (1, "Activate"), 0.4),
        ],
    }
    told = tool.chain_departures(found)
    assert told["passed"] == pytest.approx([30.0, 0.0, 0.0])
    assert told["activated"] == pytest.approx([0.0, 0.0, 5.0])
    assert told["counts"] == Counter({"passed": 2, "activated": 1})
    assert told["windows"] == 5 and told["games"] == 3
    assert {said: sum(leads) for said, leads in told["cards"].items()} == pytest.approx(
        {"Chain: Activate X": 30.0}
    )


def test_the_reading_among_the_lists() -> None:
    # Against the suite's 1.8 points a game: a third or less and two standard errors apart, the
    # lists'; two thirds or more, not theirs; partly between, or where the third is not apart.
    suite = (1.8, 0.3)
    assert tool.among_reading((0.5, 0.2), suite)[0] == "taught by the lists"
    assert tool.among_reading((0.6, 0.2), suite)[0] == "taught by the lists"
    assert tool.among_reading((0.61, 0.2), suite)[0] == "partly"
    assert tool.among_reading((0.5, 0.9), suite)[0] == "partly"
    assert tool.among_reading((1.2, 0.3), suite)[0] == "not the lists'"
    assert tool.among_reading((2.5, 0.4), suite)[0] == "not the lists'"
    assert tool.among_reading((0.9, 0.3), suite) == (
        "partly",
        pytest.approx(0.9 / math.hypot(0.3, 0.3)),
    )


def test_among_the_lists_reads_one_network_against_itself(capsys, tmp_path: Path) -> None:
    def found(lists: bool, leads: list[float], checkpoint: str = "a.pt") -> dict:
        return {
            "checkpoint": checkpoint,
            "opponent": "a.pt",
            "lists": "data/decks/tournament-lists-2011" if lists else None,
            "suite": None if lists else "suite.json",
            "games": [{"index": g, "plain": 0.5, "searched": 1.0} for g in range(len(leads))],
            "decisions": [
                decision(g, "Chain", (0, "Pass"), (1, "Activate"), lead)
                for g, lead in enumerate(leads)
                if lead
            ],
        }

    def written(name: str, given: dict) -> str:
        path = tmp_path / name
        path.write_text(json.dumps(given), encoding="utf8")
        return str(path)

    suite = written("suite.json", found(False, [0.04, 0.0, 0.02, 0.0] * 25))
    lists = written("lists.json", found(True, [0.03, 0.0, 0.02, 0.0] * 25))
    tool.among(argparse.Namespace(networks=[f"one={lists},{suite}"], cards=3))
    told = capsys.readouterr().out
    assert "on the suite 1.50" in told and "among the lists 1.25" in told
    assert "not the lists'" in told and "the answer: not the lists'" in told
    assert "Chain: Activate X" in told
    other = written("other.json", found(True, [0.0] * 100, checkpoint="b.pt"))
    with pytest.raises(SystemExit, match="against itself"):
        tool.among(argparse.Namespace(networks=[f"one={other},{suite}"], cards=3))
    with pytest.raises(SystemExit, match="among lists"):
        tool.among(argparse.Namespace(networks=[f"one={suite},{lists}"], cards=3))


@needs_the_environment
def test_two_networks_of_different_views_are_refused(tmp_path: Path) -> None:
    from ygo_training.checkpoints import save

    for name, view in (("searching", "kept"), ("held", "shown")):
        model = network(5, view)
        save(tmp_path / f"{name}.pt", model, torch.optim.Adam(model.parameters()), 1, {})
    found = tmp_path / "search.json"
    found.write_text(
        json.dumps(
            {
                "checkpoint": str(tmp_path / "searching.pt"),
                "opponent": str(tmp_path / "held.pt"),
                "games": [],
                "decisions": [],
            }
        ),
        encoding="utf8",
    )
    asked = {"searches": [f"one={found}"], "to": str(tmp_path / "out.json"), "network": []}
    given = {"draws": 1, "kept": 1, "bar": 10.0, "limit": None, "copies": 1, "device": "cpu"}
    with pytest.raises(ValueError, match="different views"):
        tool.play(argparse.Namespace(**asked, **given, threads=1, slots=2))


@pytest.fixture(scope="module", params=["shown", "full"])
def drawn_plays(request):
    from winnable_duels import plain_games

    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool

    # One untrained network at both seats of a mirror: its chances spread, its draws apart.
    model = held = network(5, request.param)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 4, 61_000)
    ]
    args = argparse.Namespace(candidates=3, limit=4096)

    def run(copies: int) -> tuple[list[dict], Counter]:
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
            chosen = tasks[:: max(1, len(tasks) // 6)][:6]
            for each in chosen:
                each["results"] = {answer: {} for answer in each["candidates"][:2]}
            plan = [
                (each, answer, draw)
                for each in chosen
                for answer in each["candidates"][:2]
                for draw in range(3)
            ]
            stats: Counter = Counter()
            tool.play_in_place(
                pool, (model, held), "cpu", played, plan, stats, copies=copies, drawn=True
            )
        return chosen, stats

    return run


@needs_the_environment
def test_drawn_plays_through_the_pool(drawn_plays) -> None:
    alone, stats = drawn_plays(1)
    shared, shared_stats = drawn_plays(4)
    assert stats["strayed"] == shared_stats["strayed"] == 0
    assert stats["failed"] == shared_stats["failed"] == 0
    assert stats["drawn"] > 0
    results = [each["results"] for each in alone]
    # However a game's plays are dealt to its duels, the same results.
    assert results == [each["results"] for each in shared]
    # Every play has its result, and the draws are not all alike.
    values = [value for each in results for by in each.values() for value in by.values()]
    assert len(values) == 6 * 2 * 3 and None not in values
    assert len({tuple(by.values()) for each in results for by in each.values()}) > 1

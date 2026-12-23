"""`tools/credit_at_mistakes.py` and the valued plays of `tools/in_place.py`: a search's decisions;
an answer's return the trainer's own advantage with the value there added; the readings by their
marks; through the pool, what a play keeps the same as its duel played from the deal gives."""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_web_client_duels import needs_the_environment, network
from ygo_training.ppo import transaction_advantages
from ygo_training.rewards import terminal_outcome_reward

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location(
    "credit_at_mistakes", ROOT / "tools/credit_at_mistakes.py"
)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules["credit_at_mistakes"] = tool
SPEC.loader.exec_module(tool)


def searched(game: int, first: int, chosen: int, lead: float | None, chances: dict[int, float]):
    return {
        "game": game,
        "before": 10 + game,
        "turn": 3,
        "kind": "Idle",
        "answers": 5,
        "first": first,
        "chosen": chosen,
        "candidates": [
            {"answer": answer, "chance": chance, "said": f"answer {answer}"}
            for answer, chance in chances.items()
        ],
        "judged": None if lead is None else {"lead": lead, "worlds": 32},
    }


def test_the_decisions_of_a_search() -> None:
    found = {
        "decisions": [
            # A large mistake, one under the bar, one left and not judged.
            searched(0, 1, 2, 0.15, {1: 0.9, 2: 0.02}),
            searched(1, 1, 2, 0.05, {1: 0.9, 2: 0.02}),
            searched(2, 1, 2, None, {1: 0.9, 2: 0.02}),
            # The first choice kept: the likeliest other answer; with no other, nothing to play.
            searched(3, 0, 0, None, {0: 0.6, 3: 0.1, 4: 0.3}),
            searched(4, 0, 0, None, {0: 1.0}),
        ]
    }
    played = tool.decisions_of("a", found, 10.0, 5)
    told = [(d["role"], d["game"], d["first"], d["other"], d["judged"]) for d in played]
    assert told == [("mistake", 0, 1, 2, 0.15), ("kept", 3, 0, 4, None)]
    assert played[0]["said"] == {"1": "answer 1", "2": "answer 2"}
    assert [d["role"] for d in tool.decisions_of("a", found, 10.0, 0)] == ["mistake"]


def test_another_network_plays_on_from_the_same_decisions() -> None:
    assert tool.parsed("a=b/search.json") == ("a", Path("b/search.json"), None)
    assert tool.parsed("a=b.json@runs/x/model-1.pt") == (
        "a",
        Path("b.json"),
        Path("runs/x/model-1.pt"),
    )
    found = {"decisions": [searched(g, 0, 0, None, {0: 0.6, 1: 0.4}) for g in range(200)]}

    def drawn(label: str, by: str | None) -> list[int]:
        return [d["game"] for d in tool.decisions_of(label, found, 10.0, 20, by)]

    assert drawn("500", "the search") == drawn("1000", "the search") != drawn("1000", None)
    assert drawn("champion", None) == drawn("champion", "champion")


def test_a_return_is_the_trainers_advantage_with_the_value_added() -> None:
    drawn = random.Random(3)
    for count in (0, 1, 2, 7, 30):
        for end in (1.0, -1.0, -0.5):
            here = drawn.uniform(-1, 1)
            values = [drawn.uniform(-1, 1) for _ in range(count)]
            rewards = [0.0] * count + [end]
            dones = [0.0] * count + [1.0]
            for lam in tool.LAMBDAS:
                advantages, _ = transaction_advantages(
                    rewards, [here, *values], dones, gae_lambda=lam
                )
                told = tool.returned(values, end, lam)
                assert told - here == pytest.approx(advantages[0], abs=1e-5)
    # The duel's end alone at λ 1, the next transaction's value alone at 0.
    assert tool.returned([0.2, -0.4], -1.0, 1.0) == -1.0
    assert tool.returned([0.2, -0.4], -1.0, 0.0) == pytest.approx(0.2)
    assert [tool.ahead([0.2, -0.4], -1.0, k) for k in (1, 2, 3)] == [0.2, -0.4, -1.0]
    # A draw is rewarded as the trainer rewards it.
    assert [tool.reward(end) for end in (1.0, 0.0, 0.5)] == [1.0, -1.0, -0.5]


def mistakes(ends: list[float], values: list[float]) -> list[dict]:
    """A large mistake a game: the search's answer won with a share of its draws ENDS over the first
    choice's half, and the head VALUES higher after it for the whole duel."""
    played = []
    for game, (end, value) in enumerate(zip(ends, values, strict=True)):
        draws = 20
        won = round(draws * (0.5 + end / 100))
        plays = {
            "0": {str(k): [[0.0] * 200, float(k < draws // 2)] for k in range(draws)},
            "1": {str(k): [[value / 50] * 200, float(k < won)] for k in range(draws)},
        }
        played.append(
            {
                "label": "s",
                "role": "mistake",
                "game": game,
                "kind": "Idle",
                "first": 0,
                "other": 1,
                "judged": 0.2,
                "failed": None,
                "value": 0.0,
                "chances": [0.9, 0.1],
                "own": [0] * draws,
                "plays": plays,
            }
        )
    return played


def test_the_readings() -> None:
    ahead = [20.0, 30.0, 25.0, 20.0, 30.0, 25.0]
    level = [10.0, -10.0, 5.0, -5.0, 10.0, -10.0]
    own, estimate = tool.reading(mistakes(ahead, ahead))
    assert (own, estimate) == ("mistakes in its own play", "the estimate points right")
    # The head says nothing of it, or a fifth of it.
    for seen in (level, [end / 5 for end in ahead]):
        assert tool.reading(mistakes(ahead, seen))[1] == "the estimate is at fault"
    seen = [end * 0.42 for end in ahead]
    assert tool.reading(mistakes(ahead, seen))[1] == "the estimate points right in part"
    # Ahead for the search and not in its own play: the estimate is not read.
    own, estimate = tool.reading(mistakes(level, ahead))
    assert own == "the search's alone" and estimate.startswith("not read")


def test_a_share_and_how_far_a_draw_strays() -> None:
    whole = [(0, 10.0), (0, 20.0), (1, 30.0)]
    share, error = tool.share_of([(game, value / 2) for game, value in whole], whole)
    assert (share, error) == (pytest.approx(0.5), pytest.approx(0.0))
    decision = mistakes([0.0], [0.0])[0]
    # Ten draws won and ten lost, at λ 1: a spread of 50 points, a draw's own correction with it.
    assert tool.spread_of([decision], tool.by_return(1.0)) == pytest.approx(50 * (20 / 19) ** 0.5)


def test_what_a_step_makes_of_the_returns_by_the_chances() -> None:
    # The rare answer won 7 of its 10 draws, the first choice 5 and the third answer 3; the network
    # drew the third at the last four, all of them lost.
    draws = 10
    won = {"0": 5, "1": 7, "2": 3}
    decision = {
        "label": "s",
        "game": 0,
        "first": 0,
        "other": 1,
        "chances": [0.6, 0.02, 0.38],
        "own": [0] * 6 + [2] * 4,
        "plays": {
            answer: {str(k): [[], float(k < count)] for k in range(draws)}
            for answer, count in won.items()
        },
    }
    mean = 0.02 * 20 + 0.6 * 0 + 0.38 * -50
    mine, first = tool.pushes(decision, tool.by_return(1.0))
    assert mine == pytest.approx(0.02 * (20 - mean))
    assert first == pytest.approx(0.6 * (0 - mean))
    # Better by 20 points, and its odds against the first choice fall.
    assert mine < first
    # With no draw of the rest, the two alone: the better one's odds rise, by little.
    mine, first = tool.pushes({**decision, "own": [0] * draws}, tool.by_return(1.0))
    assert mine == pytest.approx(-first)
    assert mine == pytest.approx(0.02 * 0.6 / 0.62 * 20)
    # The bonus takes each score by the entropy's own gradient.
    scores = torch.tensor(decision["chances"], dtype=torch.float64).log().requires_grad_()
    logs = torch.log_softmax(scores, dim=0)
    (-(logs.exp() * logs).sum()).backward()
    assert tool.bonus(decision) == pytest.approx((float(scores.grad[1]), float(scores.grad[0])))


def test_the_report_tells_both(capsys, tmp_path: Path) -> None:
    import json

    played = mistakes([20.0, 30.0, 25.0, 20.0], [20.0, 30.0, 25.0, 20.0])
    kept = [{**d, "role": "kept", "judged": None} for d in mistakes([-10.0] * 3, [-10.0] * 3)]
    left_out = {**played[0], "failed": "not the recorded digest", "plays": {}}
    path = tmp_path / "out.json"
    path.write_text(
        json.dumps(
            {"searches": {"s": {"checkpoint": "a.pt"}}, "decisions": [*played, *kept, left_out]}
        ),
        encoding="utf8",
    )
    tool.report(argparse.Namespace(outputs=[str(path)]))
    told = capsys.readouterr().out
    assert "4 large mistakes, 3 kept decisions; 1 left out" in told
    assert "THE ESTIMATE POINTS RIGHT" in told and "MISTAKES IN ITS OWN PLAY" in told
    with pytest.raises(SystemExit, match="told already"):
        tool.report(argparse.Namespace(outputs=[str(path), str(path)]))


def test_what_moved_the_odds() -> None:
    """The credit's part and the rest are found again, through the draws' noise and where the odds
    started."""
    drawn = np.random.default_rng(5)
    rows = []
    for game in range(3_000):
        start = drawn.normal(-1, 2)
        # The better the credit the likelier the answer was already.
        true = 6 + 4 * start + drawn.normal(0, 12)
        noise = 36.0
        change = -0.5 + 0.03 * true - 0.4 * (start + 1) + drawn.normal(0, 1)
        rows.append((game, change, true + drawn.normal(0, noise**0.5), noise, start))
    (slope, carried, rest, close), errors = tool.pull(rows)
    assert slope == pytest.approx(0.03, abs=4 * errors[0]) and errors[0] < 0.003
    assert carried == pytest.approx(0.03 * 2, abs=0.05)
    assert rest == pytest.approx(-0.5, abs=0.1)
    assert close == pytest.approx(0.36 / (0.36**2 + 1) ** 0.5, abs=0.06)


def test_what_the_networks_before_say() -> None:
    right, level, behind = (9.0, 1.0), (0.5, 1.0), (-6.0, 1.0)
    assert tool.before([(right, right)] * 3).startswith("other lessons pull it away")
    assert tool.before([(right, level), (right, behind), (right, right)]).startswith(
        "its estimate misled it"
    )
    assert tool.before([(level, level), (behind, behind), (right, right)]).startswith(
        "the mistake was right for a weaker player"
    )
    assert tool.before([(level, level), (right, right), (right, level)]).startswith("mixed")


def test_along_a_run_is_read_at_the_decisions_all_its_networks_played(
    capsys, tmp_path: Path
) -> None:
    import json

    rng = np.random.default_rng(2)
    decisions = []
    ahead = rng.normal(20, 10, 40).clip(-20, 40).round(-1)
    for step, label in enumerate(("500", "1000", "4000")):
        for role in ("mistake", "kept"):
            for each in mistakes(list(ahead), list(ahead)):
                odds = float(rng.normal(-1 - step, 0.5))
                decisions.append(
                    {**each, "label": label, "role": role, "before": 3, "odds": odds}
                    | ({"judged": None} if role == "kept" else {})
                )
    decisions[0]["failed"] = "not the recorded digest"
    paths = [tmp_path / "before.json", tmp_path / "after.json"]
    for path, some in zip(paths, (("500", "1000"), ("4000",)), strict=True):
        its = [decision for decision in decisions if decision["label"] in some]
        path.write_text(
            json.dumps({"searches": {k: {} for k in some}, "decisions": its}), encoding="utf8"
        )
    tool.along(argparse.Namespace(outputs=paths, searched="4000"))
    told = capsys.readouterr().out
    assert "The 39 large mistakes" in told and "The 40 kept decisions" in told
    assert "1. OTHER LESSONS PULL IT AWAY (CREDIT RIGHT, CREDIT RIGHT)" in told
    assert "SOMETHING ELSE PULLS TO THE MISTAKE" in told
    assert "500 to 4000" in told and "1000 to 4000" in told
    with pytest.raises(SystemExit, match="is not among"):
        tool.along(argparse.Namespace(outputs=paths, searched="8000"))


@needs_the_environment
def test_what_a_play_keeps_is_its_duel_played_from_the_deal() -> None:
    from in_place import draw_seed, play_in_place
    from network_search import scores_and_values_of
    from winnable_duels import plain_games

    from ygo_training.edopro import describer
    from ygo_training.environment import Environment
    from ygo_training.inference import _sample_with_seeds
    from ygo_training.orchestration import evaluation_assignments
    from ygo_training.pool import DuelPool

    model = network(5)
    games = [
        {**game, "other": "checkpoint"} for game in evaluation_assignments(["blackwing"], 2, 61_000)
    ]
    args = argparse.Namespace(candidates=3, limit=4096)
    with Environment(ROOT) as environment, DuelPool(ROOT, threads=2, slots=64) as pool:
        played, tasks = plain_games(
            pool,
            (model, model),
            "cpu",
            "blackwing",
            games,
            args,
            describer(environment),
            pool.choice_names,
        )
        chosen = tasks[:: max(1, len(tasks) // 4)][:4]
        for each in chosen:
            each["results"] = {answer: {} for answer in each["candidates"][:2]}
            each["values"] = {answer: {} for answer in each["candidates"][:2]}
        plan = [
            (each, answer, draw)
            for each in chosen
            for answer in each["candidates"][:2]
            for draw in range(2)
        ]
        stats: Counter = Counter()
        play_in_place(
            pool, (model, model), "cpu", played, plan, stats, copies=2, drawn=True, valued=True
        )
        assert stats["strayed"] == stats["failed"] == 0
        # Each play again as a duel of its own, from its deal: its game's answers to the decision,
        # the answer given there, then the same draws.
        first = pool.submit([played[each["game"]]["setup"] for each, _, _ in plan])
        steps: list[list[tuple[int, int, float]]] = [[] for _ in plan]
        ends: dict[int, dict] = {}
        pool.begin(0, ())
        while len(ends) < len(plan):
            round_ = pool.finish(0)
            for over in round_.finished:
                ends[int(over["duel"]) - first] = over
            if not len(round_):
                continue
            rows = np.arange(len(round_))
            scores, worth = scores_and_values_of(model, round_.arrays, rows, "cpu")
            given = np.zeros(len(round_), dtype=np.uint32)
            for row in rows:
                place = int(round_.duel[row]) - first
                each, answer, draw = plan[place]
                game, step = played[each["game"]], len(steps[place])
                steps[place].append(
                    (int(round_.player[row]), int(round_.transaction[row]), float(worth[row]))
                )
                if step < each["cut"]:
                    given[row] = game["answers"][step]
                elif step == each["cut"]:
                    given[row] = answer
                else:
                    seed = draw_seed(
                        int(game["game"]["seed"]),
                        each["engine_answer"],
                        draw,
                        step - each["cut"] - 1,
                    )
                    row_scores = torch.from_numpy(scores[row : row + 1])
                    given[row] = int(_sample_with_seeds(row_scores, [seed], 1.0)[0])
            pool.begin(0, given)
    several = 0
    for place, (each, answer, draw) in enumerate(plan):
        seat = int(played[each["game"]]["game"]["learner_player"])
        # The seat's transactions as the trainer takes them, each at its first decision's value.
        units: dict[int, list[tuple[int, float]]] = {}
        for step, (player, transaction, value) in enumerate(steps[place]):
            if player == seat:
                units.setdefault(transaction, []).append((step, value))
        estimates = [members[0][1] for members in units.values()]
        here = next(
            at
            for at, members in enumerate(units.values())
            if each["cut"] in [step for step, _ in members]
        )
        winner = ends[place].get("winner")
        end = terminal_outcome_reward(None if winner is None else int(winner), seat)
        count = len(estimates)
        advantages, _ = transaction_advantages(
            [0.0] * (count - 1) + [end],
            estimates,
            [0.0] * (count - 1) + [1.0],
            gae_lambda=tool.TRAINED,
        )
        values = each["values"][answer][draw]
        assert values == pytest.approx(estimates[here + 1 :], abs=1e-4)
        told = tool.returned(values, tool.reward(each["results"][answer][draw]), tool.TRAINED)
        assert told - estimates[here] == pytest.approx(advantages[here], abs=1e-3)
        several += len(values) > 1
    assert several == len(plan)

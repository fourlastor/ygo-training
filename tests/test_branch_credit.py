"""`tools/branch_credit.py`: the branches of a duel and their weights, the
signal of each credit and their gap and agreement by blocks, on numbers
whose answers are known, and the report."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location("branch_credit", ROOT / "tools/branch_credit.py")
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)


def test_what_a_first_choice_leaves_and_a_branchs_weight() -> None:
    chances = [np.array([0.9, 0.1]), np.array([0.2, 0.5, 0.3]), np.array([1.0, 0.0])]
    firsts = [0, 1, 0]
    assert tool.leaving(chances, firsts) == pytest.approx([0.1, 0.5, 0.0])
    # A credit of +2 in a duel that leaves 0.6 in all, over 8 branches.
    assert tool.weights(np.array([2.0, 0.0, -1.0]), 0.6, 8) == pytest.approx([-0.15, 0.0, 0.075])


def test_branches_are_drawn_where_the_first_choice_leaves_most() -> None:
    chances = [np.array([0.95, 0.05]), np.array([0.75, 0.25]), np.array([1.0, 0.0])]
    firsts = [0, 0, 0]
    generator = np.random.default_rng(1)
    drawn = tool.branch_points(chances, firsts, 60_000, generator)
    places = np.array([place for place, _ in drawn])
    # Left: 0.05 and 0.25: a sixth and five sixths; never the third.
    assert (places == 0).mean() == pytest.approx(1 / 6, abs=0.01)
    assert not (places == 2).any()
    # Never the first choice.
    assert all(answer != firsts[place] for place, answer in drawn)


def test_a_duel_with_nothing_left_has_no_branches() -> None:
    generator = np.random.default_rng(2)
    assert tool.branch_points([np.array([1.0, 0.0])], [0], 8, generator) == []


def test_the_branches_estimate_the_step_over_every_decision() -> None:
    # Two decisions, each answer's worth as the first choice plays on known:
    # the duel's weights, averaged over many draws of eight branches, are
    # -π(b) (Q(b) - Q(a*)) at every other answer b, as the policy's step over
    # every decision has them (a loss, so negated).
    chances = [np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.8])]
    firsts = [0, 1]
    worth = [np.array([0.0, 1.0, -1.0]), np.array([0.5, -0.5])]
    total = float(tool.leaving(chances, firsts).sum())
    generator = np.random.default_rng(3)
    summed = [np.zeros(3), np.zeros(2)]
    tries = 40_000
    for _ in range(tries):
        drawn = tool.branch_points(chances, firsts, 8, generator)
        credits = np.array(
            [worth[place][answer] - worth[place][firsts[place]] for place, answer in drawn]
        )
        for (place, answer), weight in zip(drawn, tool.weights(credits, total, 8), strict=True):
            summed[place][answer] += weight
    expected = [
        -chances[place] * (worth[place] - worth[place][firsts[place]]) for place in range(2)
    ]
    for place in range(2):
        assert summed[place] / tries == pytest.approx(expected[place], abs=0.01)


def arm(gradients: np.ndarray, blocks: int, play: float) -> dict:
    """An arm as the measure keeps it: its groups' gradients summed by
    blocks."""
    per = len(gradients) // blocks
    sums = np.stack(
        [gradients[block * per : (block + 1) * per].sum(axis=0) for block in range(blocks)]
    )
    squares = [
        float((gradients[block * per : (block + 1) * per] ** 2).sum()) for block in range(blocks)
    ]
    return {
        "gram": (sums @ sums.T).tolist(),
        "squares": squares,
        "counts": [float(per)] * blocks,
        "play_per_group": play,
        "sums": sums,
    }


def two_arms(groups: int = 1600, blocks: int = 16, seed: int = 4):
    """Two credits' gradients over the same groups: signals of squared length
    1 at a cosine of 0.6, each group's noise of variance 0.01 in each of 40
    directions; the first with 10 decisions a group, the second 40."""
    generator = np.random.default_rng(seed)
    dimension = 40
    one = np.zeros(dimension)
    one[0] = 1.0
    other = np.zeros(dimension)
    other[0], other[1] = 0.6, 0.8
    first = one + generator.normal(0.0, 0.1, (groups, dimension))
    second = other + generator.normal(0.0, 0.1, (groups, dimension))
    head, branch = arm(first, blocks, 10.0), arm(second, blocks, 40.0)
    per = groups // blocks
    found = {
        "counts": head["counts"],
        "head": head,
        "branch": branch,
        "cross_gram": (head["sums"] @ branch["sums"].T).tolist(),
        "cross_same": [
            float(
                np.einsum(
                    "ij,ij->", first[block * per : (block + 1) * per],
                    second[block * per : (block + 1) * per],
                )
            )
            for block in range(blocks)
        ],
    }  # fmt: skip
    return found


def test_each_credits_signal_per_decision_and_their_gap() -> None:
    # Signal 1 over a decision's noise: 10 (or 40) decisions times 40 x 0.01.
    found = two_arms()
    head = tool.per_decision(found["head"])
    branch = tool.per_decision(found["branch"])
    assert head["signal_per_duel"] == pytest.approx(0.25, rel=0.1)
    assert branch["signal_per_duel"] == pytest.approx(0.0625, rel=0.1)
    gap, error = tool.signal_gap(found["branch"], found["head"])
    assert gap == pytest.approx(0.0625 - 0.25, rel=0.15)
    assert 0.0 < error < 0.05


def test_how_far_two_credits_point_the_same_way() -> None:
    found = two_arms()
    every = np.arange(len(found["counts"]))
    assert tool.agreement(found, every) == pytest.approx(0.6, abs=0.03)


def test_the_report() -> None:
    found = two_arms()
    found["groups"] = 1600
    found["duels_per_group"] = 65.0
    found["trunks"] = [{"decisions": 120, "candidates": 30, "left": 2.5}] * 10 + [
        {"decisions": 80, "candidates": 3, "left": 0.0}
    ]
    found["branches"] = [
        {"duel": 0, "turn": turn, "first": 0.9, "credit": credit, "came": True, "later": 60}
        for turn, credit in ((1, 0.0), (1, 2.0), (2, 0.0), (5, -1.0), (9, 0.0))
    ] + [{"duel": 1, "turn": 3, "first": 0.8, "credit": 0.0, "came": False, "later": 0}]
    result = tool.report(found)
    # The second credit has a quarter of the first's signal: less signal.
    assert result["reading"] == "less signal"
    assert result["not_came"] == 1
    assert result["apart"] == pytest.approx(0.4)
    assert result["by_turn"]["turn 1"] == {"branches": 2, "apart": 0.5}
    assert result["without_branches"] == pytest.approx(1 / 11)
    shown = tool.shown(result)
    assert "1. Branch credit gives the step more signal: less signal." in shown
    assert "the two steps point the same way at 0.6" in shown

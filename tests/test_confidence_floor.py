"""`tools/confidence_floor.py`: the floors read as the step fork's arms, their lead at the single
checkpoint of 1,440, their own duels, and the record's rules, on measures whose gains are
known."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "confidence_floor", ROOT / "tools/confidence_floor.py"
)
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)

GAMES = 16
# `a1`, `a2` in cluster 0, `b1` and the held-out `h1` in 1; the champions of `x` and `y`.
FOUND = {"clusters": {"a1": 0, "a2": 0, "b1": 1, "h1": 1}, "held": ["h1"], "test": ["x", "y"]}
START = {"a1": 0.5, "a2": 0.5, "b1": 0.5, "h1": 0.5}
MADE = {"a1": 0.5625, "a2": 0.5625, "b1": 0.5625, "h1": 0.5}
CONTROL = {"a1": 0.625, "a2": 0.625, "b1": 0.625, "h1": 0.5}
AHEAD = {"a1": 0.6875, "a2": 0.6875, "b1": 0.6875, "h1": 0.5}
BEHIND = {"a1": 0.5625, "a2": 0.5625, "b1": 0.5625, "h1": 0.5}
SUITE = {"cases": [{"name": "x-vs-met"}]}


def write(path: Path, played: Path, held: Path, rates: dict) -> None:
    """A measure of `played` against `held` winning `rates`, on its own copy of the suite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "suite.json").write_text(json.dumps(SUITE))
    by_opponent = {
        o: {"games": GAMES, "wins": round(r * GAMES), "losses": GAMES - round(r * GAMES)}
        for o, r in rates.items()
    }
    found = {
        "seed": 2012,
        "suite": str(path.parent / "suite.json"),
        "opponent_checkpoint": {"path": str(held)},
        "records": [
            {
                "checkpoint": str(played),
                "evaluation_suite": {"x-vs-met": {"by_opponent": by_opponent}},
            }
        ],
    }
    path.write_text(json.dumps(found))


def laid(
    tmp_path: Path,
    arms: dict[str, dict],
    half: dict[str, dict],
    entropies: dict[str, float] | None = None,
) -> dict[str, Path]:
    """The measures and the runs' metrics: the floors' forced answers, or with `entropies`
    each arm's entropy of its decisions."""
    start = tmp_path / "runs" / "b7" / "3840.pt"
    champions = tmp_path / "runs" / "cluster-champions"
    runs = tmp_path / "runs" / "step-fork"
    measured = tmp_path / "analysis" / "measured"
    out = tmp_path / "analysis" / "step-fork"
    for deck in FOUND["test"]:
        write(measured / deck / "start.json", start, start, START)
        made = champions / f"{deck}-clusters-mean" / "960.pt"
        write(measured / deck / "clusters-960.json", made, start, MADE)
        for point, chosen in ((1920, arms), (1440, half)):
            for arm, rates in chosen.items():
                mean = runs / arm / f"{deck}-clusters-mean" / f"{point}.pt"
                write(out / arm / deck / f"clusters-{point}.json", mean, start, rates)
        if entropies is not None:
            for arm, entropy in entropies.items():
                metrics = runs / arm / f"{deck}-clusters" / "metrics.jsonl"
                metrics.parent.mkdir(parents=True, exist_ok=True)
                rows = [
                    {
                        "duels": 520.0,
                        "learner_win_rate": 0.5,
                        "duel_entropy": entropy,
                        "version": 83760 + n,
                    }
                    for n in range(2)
                ]
                metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
            continue
        for arm, forced in (("control", None), ("floor1", 0.6), ("floor3", 1.8)):
            metrics = runs / arm / f"{deck}-clusters" / "metrics.jsonl"
            metrics.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {"duels": 520.0, "learner_win_rate": 0.5, "version": 83760 + n} for n in range(2)
            ]
            for row in rows:
                if forced is not None:
                    row["floor_forced"] = forced * 520
                    row["learner_win_rate"] = 0.45
            metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {"start": start, "champions": champions, "runs": runs, "measured": measured, "out": out}


def read(paths: dict[str, Path], arms: list[str]) -> dict:
    return tool.report(
        FOUND,
        paths["out"],
        paths["measured"],
        paths["champions"],
        paths["runs"],
        paths["start"],
        arms,
    )


def test_a_floor_ahead_by_a_point_goes_into_the_recipe_with_its_half_and_its_duels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": CONTROL, "floor1": CONTROL, "floor3": AHEAD}
    half = {"control": CONTROL, "floor1": CONTROL, "floor3": AHEAD}
    result = read(laid(tmp_path, arms, half), list(arms))
    assert result["arms"]["floor3"]["over control"]["value"][0] == pytest.approx(0.0625)
    assert result["half"]["floor3"]["value"][0] == pytest.approx(0.0625)
    assert result["half"]["floor1"]["decks"] == 2
    assert result["duels"]["floor3"]["forced a duel"] == pytest.approx(1.8)
    assert result["duels"]["control"]["forced a duel"] == 0.0
    assert result["duels"]["floor1"]["won"] == pytest.approx(0.45)
    assert result["rules"][0] == (
        "into the recipe, and worth the slope's test: floor3, +6.25 points over the control"
    )
    text = tool.shown(result)
    assert "Over the control at the single checkpoint of 1440:" in text
    assert "1.80 answers forced a duel, 45.0% won (4 updates)" in text
    assert result["missing"] == []


def test_floors_as_good_as_the_control_are_not_the_lever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "floor1": CONTROL, "floor3": CONTROL}
    result = read(laid(tmp_path, arms, {"control": CONTROL}), list(arms))
    assert result["rules"] == ["not the lever: both arms within half a point of the control"]
    assert "floor1 x at 1440" in result["missing"]


def test_a_floor_behind_by_a_point_is_a_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": AHEAD, "floor1": CONTROL, "floor3": BEHIND}
    rules = read(laid(tmp_path, arms, {}), list(arms))["rules"]
    assert rules[0] == "a cost: floor3, -6.25 points under the control"
    assert rules[-1].endswith("needs twice the decks")


def test_entropy_arms_are_read_as_the_floors_with_the_entropy_of_their_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": CONTROL, "entropy3": AHEAD, "entropy5": BEHIND}
    half = {"control": CONTROL, "entropy3": AHEAD, "entropy5": CONTROL}
    entropies = {"control": 0.28, "seed": 0.27, "entropy3": 0.4, "entropy5": 0.55}
    result = read(laid(tmp_path, arms, half, entropies), list(arms))
    assert result["half"]["entropy3"]["value"][0] == pytest.approx(0.0625)
    assert result["half"]["entropy5"]["value"][0] == pytest.approx(0.0)
    assert result["duels"]["entropy5"]["entropy"] == pytest.approx(0.55)
    assert result["duels"]["control"]["entropy"] == pytest.approx(0.28)
    assert result["rules"][:2] == [
        "into the recipe, and worth the slope's test: entropy3, +6.25 points over the control",
        "a cost: entropy5, -6.25 points under the control",
    ]
    text = tool.shown(result)
    assert "entropy5: 50.0% won (4 updates), entropy of its decisions 0.550" in text
    assert "forced" not in text
    assert result["missing"] == []


def test_the_results_are_kept_under_their_own_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": CONTROL, "entropy3": CONTROL, "entropy5": CONTROL}
    paths = laid(tmp_path, arms, {}, {arm: 0.3 for arm in arms})
    clusters = tmp_path / "clusters.json"
    clusters.write_text(json.dumps(FOUND))
    argv = ["confidence_floor.py", "report", str(clusters), str(paths["out"])]
    for flag in ("measured", "champions", "runs", "start"):
        argv += [f"--{flag}", str(paths[flag])]
    argv += ["--arms", *arms, "--name", "entropy-report"]
    monkeypatch.setattr(sys, "argv", argv)
    tool.main()
    kept = json.loads((paths["out"] / "entropy-report.json").read_text())
    assert kept["rules"][0] == "not the lever: both arms within half a point of the control"
    assert not (paths["out"] / "floor-report.json").exists()


def check_rows(kl: float, *, most: float | None = None, floor: bool = False) -> list[dict]:
    """300 updates of a check: every update's KL `kl` but the 150th's, `most` where given; the
    entropy of a hundred's first ten updates 0.2 and of the rest 0.6; the first 150 updates won
    a quarter of their duels and the rest half, on updates of 520 and 260 duels in turn; at
    each update 9 passes and 1 activation a duel at chain windows, the passes at a chance of
    0.9."""
    rows = []
    for n in range(300):
        duels = 520.0 if n % 2 == 0 else 260.0
        row = {
            "duels": duels,
            "learner_win_rate": 0.25 if n < 150 else 0.5,
            "duel_entropy": 0.2 if n % 100 < 10 else 0.6,
            "duel_approximate_kl": most if most is not None and n == 149 else kl,
            "ppo_loss": 0.1,
            "chain_pass_samples": 9.0 * duels,
            "chain_activate_samples": 1.0 * duels,
            "chain_pass_probability_mean": 0.9,
            "version": 83760 + n,
        }
        if floor:
            row |= {
                "floor_forced": 1.4 * duels,
                "floor_trained": 100.0,
                "floor_lost": 60.0,
                "floor_weight": 0.5,
                "floor_dual_clipped": 0.3,
                "floor_chance": 0.07,
            }
        rows.append(row)
    return rows


def test_the_check_of_stability_is_read_by_its_rules_with_its_duels_told_by_the_hundred(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs" / "step-fork"
    for arm, rows in (
        ("check3", check_rows(0.002, floor=True)),
        ("check10", check_rows(0.002, most=0.2, floor=True)),
    ):
        metrics = runs / arm / "game-0104-clusters" / "metrics.jsonl"
        metrics.parent.mkdir(parents=True)
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    own = tmp_path / "own.jsonl"
    # The deck's own run: 960 updates before the check's, which are read beside it.
    before = [dict(row, learner_win_rate=0.9) for row in check_rows(0.002)] * 4
    own.write_text("".join(json.dumps(row) + "\n" for row in before[:960] + check_rows(0.002)))
    result = tool.stability({"test": ["game-0104"]}, runs, ["check3", "check10"], 960, own)
    check3 = result["runs"]["check3"]
    assert check3["passes"] and check3["finite"]
    assert not result["runs"]["check10"]["passes"]
    assert result["runs"]["check10"]["most kl"] == [pytest.approx(0.2), 150]
    assert not result["passes"]
    # Every update of a hundred, each weighed by its duels: the first ten 0.2, the rest 0.6.
    assert check3["entropy"] == pytest.approx([0.56, 0.56, 0.56])
    assert check3["won"] == pytest.approx([0.25, 0.375, 0.5])
    assert check3["chain windows"][0] == pytest.approx(
        {"a duel": 10.0, "activated": 0.1, "pass chance": 0.9}
    )
    assert result["own"]["won"] == pytest.approx([0.25, 0.375, 0.5])
    text = tool.stability_shown(result)
    assert "entropy of its duels by the hundred 0.560, 0.560, 0.560" in text
    assert (
        "by the hundred: training duels won 25.0%, 37.5%, 50.0%; chain windows with something"
        " to activate a duel 10.0, 10.0, 10.0, activated at 10.0%, 10.0%, 10.0%, the passes"
        " played at a chance of 0.900, 0.900, 0.900"
    ) in text
    assert "    FAILS" in text
    assert text.endswith("The check does not pass: the arms do not run")


def kind_rows(floor: bool) -> list[dict]:
    """300 updates of 100 duels: by kind, 30 Main Phase commands a duel at an entropy of 0.4
    over the first hundred updates, 0.45 over the second and 0.5 over the last; 5 Battle Phase
    commands at 0.2; 10 chain windows at 0.1, 0.2 and 0.3, two of them activated at; no
    yes-or-no question. A floor forces 0.1 Main Phase commands a duel and 0.2 chain windows,
    every one of them an activation: of the chain windows' 20 an update, 12 under zero at a mean
    weight of 0.5, their advantages summing to -2 as they are and to +1 weighted, the network's
    chance of them 0.05 over the first half of the updates and 0.1 over the second."""
    rows = []
    for n in range(300):
        third = n // 100
        row = {
            "duels": 100.0,
            "learner_win_rate": 0.5,
            "version": 83760 + n,
            "chain_pass_samples": 800.0,
            "chain_activate_samples": 200.0,
            "chain_pass_probability_mean": 0.9,
            "kind_idle_decisions": 3000.0,
            "kind_idle_entropy": (0.4, 0.45, 0.5)[third],
            "kind_battle_decisions": 500.0,
            "kind_battle_entropy": 0.2,
            "kind_chain_decisions": 1000.0,
            "kind_chain_entropy": (0.1, 0.2, 0.3)[third],
            "kind_yes_no_decisions": 0.0,
            "kind_yes_no_entropy": 0.0,
        }
        if floor:
            chance = 0.05 if n < 150 else 0.1
            row |= {
                "floor_forced": 30.0,
                "floor_trained": 30.0,
                "floor_lost": 17.0,
                "floor_weight": 10.0 / 17.0,
                "floor_dual_clipped": 0.0,
                "floor_chance": chance,
                "floor_chain_activations": 20.0,
            }
            for name in ("idle", "battle", "chain", "yes_no"):
                row |= {
                    f"floor_{name}_{part}": 0.0
                    for part in ("trained", "lost", "weight_sum", "advantage", "push", "chance_sum")
                }
            row |= {
                "floor_idle_trained": 10.0,
                "floor_idle_lost": 5.0,
                "floor_idle_weight_sum": 4.0,
                "floor_idle_advantage": -1.0,
                "floor_idle_push": -0.6,
                "floor_idle_chance_sum": 10.0 * chance,
                "floor_chain_trained": 20.0,
                "floor_chain_lost": 12.0,
                "floor_chain_weight_sum": 6.0,
                "floor_chain_advantage": -2.0,
                "floor_chain_push": 1.0,
                "floor_chain_chance_sum": 20.0 * chance,
            }
        rows.append(row)
    return rows


def test_an_arm_tells_its_decisions_by_kind_where_its_runs_counted_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    arms = {"control": CONTROL, "seed": CONTROL, "chance1": CONTROL, "chance3": AHEAD}
    paths = laid(tmp_path, arms, {}, {arm: 0.3 for arm in arms})
    for deck in FOUND["test"]:
        for arm in ("chance1", "chance3"):
            metrics = paths["runs"] / arm / f"{deck}-clusters" / "metrics.jsonl"
            metrics.write_text("".join(json.dumps(row) + "\n" for row in kind_rows(True)))
    result = read(paths, list(arms))
    # The control's runs were made before the kinds were counted.
    assert "kinds" not in result["duels"]["control"]
    kinds = result["duels"]["chance3"]["kinds"]
    assert list(kinds) == ["idle", "battle", "chain", "yes_no"]
    assert kinds["idle"]["a duel"] == pytest.approx(30.0)
    assert kinds["idle"]["entropy"] == pytest.approx([0.4, 0.5])
    assert kinds["yes_no"]["a duel"] == 0.0 and kinds["yes_no"]["entropy"] == [None, None]
    assert kinds["yes_no"]["floor"]["lost"] is None
    chain = kinds["chain"]
    assert chain["entropy"] == pytest.approx([0.1, 0.3])
    assert chain["floor"]["a duel"] == pytest.approx(0.2)
    assert chain["floor"]["lost"] == pytest.approx(0.6)
    assert chain["floor"]["weight"] == pytest.approx(0.5)
    assert chain["floor"]["advantage"] == pytest.approx(-0.1)
    assert chain["floor"]["push"] == pytest.approx(0.05)
    assert chain["floor"]["chance"] == pytest.approx([0.05, 0.1])
    # Of the 10 windows a duel, 0.2 forced, every one an activation: the network's own draws
    # activated at 1.8 of the other 9.8.
    assert chain["own activated"] == pytest.approx(1.8 / 9.8)
    assert kinds["idle"]["floor"]["weight"] == pytest.approx(0.8)
    assert "own activated" not in kinds["idle"]
    text = tool.shown(result)
    assert (
        "      Main Phase commands: 30.0 a duel, entropy 0.400, 0.500\n"
        "        forced 0.10 a duel, 50.0% under zero at a mean weight of 0.800; a forced"
        " answer's mean advantage -0.100, with the losers weighted -0.060; the network's chance"
        " of them 0.0500 over the first half, 0.1000 over the second"
    ) in text
    assert "        activated at by the network's own draw: 18.4%" in text
    assert "      yes-or-no questions: 0.0 a duel, entropy -, -" in text

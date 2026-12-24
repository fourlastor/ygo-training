"""`tools/early_pilots_report.py`: networks that had pilots opposite while young read beside the
baseline, on measures whose answers are known, and what experiments/commands/early-pilots.sh
measures them on."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import early_pilots_report as tool

DECKS = ["agents", "blackwing", "macro-dd", "x-saber"]
GAMES = 1000


def measure(path: Path, rate: float, bent: float = 2.0, acts: int = 100) -> None:
    """A measure's file: the network's share of every pairing ``rate`` points, ``bent`` more or
    less by turns over the pairings, and ``acts`` of a thousand chain windows acted on."""
    cases = {}
    for own in DECKS:
        told = {}
        for place, other in enumerate(DECKS):
            wins = round(GAMES * (rate + (bent if place % 2 else -bent)) / 100)
            told[other] = {"wins": wins, "losses": GAMES - wins, "games": GAMES}
        cases[f"{own}-vs-the-decks"] = {
            "by_opponent": told,
            "games": GAMES * len(DECKS),
            "mean_turns": 12.0,
            "pilot_agreement": 0.75,
            "learner_answers": {
                "Chain:Activate": acts * 4,
                "Chain:Pass": (1000 - acts) * 4,
                "Idle:SetSpellTrap": 8000,
            },
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))


def run(out: Path, share: int, seed: int, by_point: dict[int, tuple[float, float]], **more) -> None:
    """A run's measures: by point, its share against each of the three and against the pilots."""
    for point, (three, pilots) in by_point.items():
        at = out / f"pilots-{share}/seed-{seed}/{point}"
        for opponent in tool.THREE:
            measure(at / f"{opponent}.json", three, **more)
        measure(at / f"{tool.PILOTS}.json", pilots, **more)


def trained(out: Path, share: int, seed: int, by_window: list[float]) -> None:
    """What a run's training counted: the decisions it learnt from in each window, in millions."""
    windows = {
        str(500 * (place + 1)): {"decisions": 1e6 * count, "won": {}}
        for place, count in enumerate(by_window)
    }
    (out / f"pilots-{share}/seed-{seed}/training.json").write_text(json.dumps(windows))


def told(out: Path) -> tuple[dict, str]:
    measured = tool.Measured(out)
    found = tool.readings(measured)
    return found, "\n".join(tool.lines_of(measured, found))


def test_a_share_pays_where_every_seed_leads_and_harms_where_every_seed_trails(tmp_path):
    base = {2000: (40, 40), 3000: (46, 46), 3500: (48, 48), 4000: (50, 50)}
    for seed in (2016, 2020):
        run(tmp_path, 0, seed, base)
        run(tmp_path, 50, seed, {2000: (43, 43), 4000: (55, 55)}, acts=80)
        run(tmp_path, 100, seed, {2000: (30, 45), 4000: (47, 50)})
        # A duel against a pilot teaches from one seat of its two, and at first is soon over.
        trained(tmp_path, 0, seed, [10.0] * 8)
        trained(tmp_path, 50, seed, [6.5, 7.5, 7.5, 7.5, *[10.0] * 4])
        trained(tmp_path, 100, seed, [3.0, 5.0, 5.0, 5.0, *[10.0] * 4])
    found, said = told(tmp_path)
    half, whole = found["50"], found["100"]
    assert half["pay"]["verdict"] == "pay" and half["pay"]["lead"] == pytest.approx(5.0)
    assert whole["pay"]["verdict"] == "harm" and whole["pay"]["lead"] == pytest.approx(-3.0)
    # The same share of every pairing's games on both sides: no error of the games, and the
    # runs' at its least, over two seeds a side.
    assert half["pay"]["games"] == pytest.approx(0.0, abs=1e-9)
    assert half["pay"]["error"] == pytest.approx(tool.spread([[1.0]]))
    # Half of the duels against pilots learnt nothing of the pilots alone; all of them did.
    assert half["learnt"][2000]["more"] == pytest.approx(0.0)
    assert not half["learnt"][2000]["learnt the pilots"]
    assert whole["learnt"][2000]["more"] == pytest.approx(15.0)
    assert whole["learnt"][2000]["learnt the pilots"]
    # As many decisions, by what each run counted: 69 and 58 million, the baseline's 70 and 60.
    assert "of 58.0 million decisions a run, less the baseline at 3,000, of 60.0 million" in said
    assert half["as many decisions"]["base"] == 3500
    assert half["as many decisions"]["lead"] == pytest.approx(7.0)
    assert whole["as many decisions"]["base"] == 3000
    assert whole["as many decisions"]["lead"] == pytest.approx(1.0)
    assert "at 4,000: they pay" in said and "at 4,000: they harm" in said
    (row,) = [line for line in said.splitlines() if "acts at chain windows" in line][1:]
    assert [float(value) for value in row.split("%")[1].split()] == [10, 10, 8, 8, 10, 10]


def test_seeds_that_disagree_tell_nothing(tmp_path):
    """Four points over on average, by one seed alone: the runs' own distance is in the error, and
    a seed under keeps the word back whatever the error."""
    for seed, ours in ((2016, 59.0), (2020, 49.0)):
        run(tmp_path, 0, seed, {4000: (50, 50)})
        run(tmp_path, 100, seed, {4000: (ours, 50)})
    found, said = told(tmp_path)
    pay = found["100"]["pay"]
    assert pay["lead"] == pytest.approx(4.0) and pay["verdict"] == "not told apart"
    assert pay["error"] > 4.0 and pay["seeds"] == {
        2016: pytest.approx(9.0),
        2020: pytest.approx(-1),
    }
    assert "at 4,000: not told apart" in said


def test_a_report_of_what_is_measured_so_far(tmp_path):
    """One seed, the last point and the other networks not there yet, a case that failed: read
    without them; without a baseline, refused."""
    out = tmp_path / "out"
    run(out, 0, 2016, {2000: (40, 40)})
    run(out, 100, 2016, {2000: (30, 45)})
    measure(out / "pilots-100/seed-2016/500/recipe-32000.json", 20.0)
    failed = out / "pilots-100/seed-2016/4000/recipe-32000.json"
    failed.parent.mkdir(parents=True)
    case = {"error_type": "RuntimeError"}
    failed.write_text(
        json.dumps({"records": [{"evaluation_suite": {"agents-vs-the-decks": case}}]})
    )
    found, said = told(out)
    assert set(found) == {"100"} and "pay" not in found["100"]
    assert list(found["100"]["leads"]) == [2000]
    assert found["100"]["learnt"][2000]["learnt the pilots"]
    assert "100% 2016, the pilots" in said and "as many decisions" not in found["100"]
    command = [sys.executable, str(ROOT / "tools/early_pilots_report.py")]
    kept = tmp_path / "report.json"
    made = subprocess.run(
        [*command, "report", str(out), "--output", str(kept)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert made.returncode == 0 and made.stdout.strip() == said.strip()
    assert json.loads(kept.read_text())["100"]["leads"]["2000"]["three"]["lead"] == pytest.approx(
        -10
    )
    (out / "pilots-0").rename(tmp_path / "gone")
    refused = subprocess.run(
        [*command, "report", str(out)], capture_output=True, text=True, check=False
    )
    assert refused.returncode and "no baseline" in refused.stderr


def test_the_decks_meet_each_other_and_a_run_s_duels_are_told_by_window(tmp_path):
    made = tool.suite(DECKS, "ygo-policies", 64)
    assert [case["learner"] for case in made["cases"]] == DECKS
    assert {case["opponent"] for case in made["cases"]} == {",".join(DECKS)}
    assert made["primary"] in {case["name"] for case in made["cases"]}
    # A ring of two: its passes are the learner's in turn, the pilots gone after the first window.
    for place in range(2):
        folder = tmp_path / f"r{place}"
        folder.mkdir()
        rows = []
        for number in range(500):
            early = number < 250
            rows.append(
                {
                    "samples": 40.0,
                    "other_seat_duels": {"self": 260.0, "pilot" if early else "checkpoint": 260.0},
                    "other_seat_win_rate": {
                        "self": 0.5,
                        "pilot" if early else "checkpoint": 0.25 if place else 0.75,
                    },
                }
            )
        (folder / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert tool.training(tmp_path) == {
        "500": {"decisions": 20000.0, "won": {"pilot": 50.0}},
        "1000": {"decisions": 20000.0, "won": {"checkpoint": 50.0}},
    }

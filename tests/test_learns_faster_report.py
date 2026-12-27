"""How many times as fast a change learns, read from its strength (tools/learns_faster_report.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import learns_faster_report as report

# The recipe's share rises by 6 points a doubling: 32% at 500 updates, 38% at 1,000, 44% at 2,000.
RECIPE = {500: 0.32, 1000: 0.38, 2000: 0.44}


def measured(out: Path, point: int | str, share: float) -> None:
    """A measure of two hundred pairings of a hundred games, a share of them won."""
    at = out / str(point)
    at.mkdir(parents=True)
    suite = {}
    for own in range(20):
        by = {}
        for other in range(10):
            # Half of the pairings a little over the share, half as much under.
            wins = round(100 * share) + (3 if (own + other) % 2 else -3)
            by[f"tl-{other}"] = {"games": 100, "wins": wins, "losses": 100 - wins}
        suite[f"tl-{own}-vs-lists"] = {"by_opponent": by}
    found = {"records": [{"evaluation_suite": suite}]}
    (at / "lists.json").write_text(json.dumps(found), encoding="utf8")


def rows(run: Path, seconds: float) -> None:
    (run / "r3").mkdir(parents=True)
    # The first rows are slow, and are left out.
    told = [{"wall_seconds": 90.0}] * report.SETTLED + [{"wall_seconds": seconds}] * 30
    (run / "r3/metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in told), encoding="utf8"
    )


@pytest.fixture
def recipe(tmp_path: Path) -> Path:
    for point, share in RECIPE.items():
        measured(tmp_path / "recipe", point, share)
    rows(tmp_path / "recipe-run", 16.0)
    return tmp_path


def test_a_change_as_strong_as_the_recipe_after_twice_the_updates_learns_twice_as_fast(recipe):
    measured(recipe / "change", 500, 0.38)
    measured(recipe / "change", 1000, 0.41)
    rows(recipe / "change-run", 12.8)
    told = report.read(
        recipe / "change", recipe / "change-run", [recipe / "recipe"], recipe / "recipe-run"
    )
    assert told["updates an hour"] == pytest.approx(4 * 3600 / 12.8)
    at = told["points"]
    assert at[500]["a duel"] == pytest.approx(2.0)
    # Half a doubling of 6 points further, and its updates come 1.25 times as fast.
    assert at[1000]["a duel"] == pytest.approx(2**0.5)
    assert at[1000]["an hour"] == pytest.approx(1.25 * 2**0.5)
    assert at[1000]["less"] == pytest.approx(0.03)


def test_a_change_is_read_beside_the_mean_of_the_recipe_s_two_runs(recipe):
    measured(recipe / "again", 1000, 0.42)
    measured(recipe / "change", 1000, 0.46)
    runs = [recipe / "recipe", recipe / "again"]
    told = report.read(recipe / "change", recipe / "change-run", runs, recipe / "recipe-run")
    at = told["points"][1000]
    # 40 for the two, and a doubling of 6 points on from there.
    assert at["recipe"] == pytest.approx(0.40) and at["its runs"] == 2
    assert at["less"] == pytest.approx(0.06) and at["a duel"] == pytest.approx(2.0)
    # Told apart by less with the recipe's one run.
    alone = report.read(recipe / "change", recipe / "change-run", runs[:1], recipe / "recipe-run")
    wide = [told["points"][1000]["between"] for told in (told, alone)]
    assert wide[0][1] / wide[0][0] < wide[1][1] / wide[1][0]


def test_the_curve_goes_on_before_its_first_point_and_after_its_last():
    shares = sorted(RECIPE.items())
    assert report.reached(shares, 0.26)[0] == pytest.approx(250)
    assert report.reached(shares, 0.35)[0] == pytest.approx(500 * 2**0.5)
    updates, slope = report.reached(shares, 0.50)
    assert updates == pytest.approx(4000) and slope == pytest.approx(0.06)
    with pytest.raises(ValueError, match="does not rise"):
        report.reached([(500, 0.4), (1000, 0.4)], 0.5)


def test_the_mean_of_a_change_s_checkpoints_is_read_beside_the_recipe_s_mean(recipe):
    measured(recipe / "change", "mean-600-1000", 0.45)
    alone = report.means(recipe / "change", recipe / "again")
    assert alone["mean-600-1000"].keys() == {"share"}
    measured(recipe / "again", "mean-600-1000", 0.42)
    told = report.means(recipe / "change", recipe / "again")["mean-600-1000"]
    assert (told["share"], told["recipe"]) == pytest.approx((0.45, 0.42))
    assert told["less"] == pytest.approx(0.03)
    assert "of 600 to 1,000: 45.0% won, the recipe's 42.0 (+3.0" in report.mean_line(
        "mean-600-1000", told
    )
    # The recipe's own second run is beside nothing.
    assert report.means(recipe / "again", recipe / "again")["mean-600-1000"].keys() == {"share"}


def test_without_its_metrics_a_change_is_read_by_the_duel_alone(recipe, capsys, monkeypatch):
    measured(recipe / "changes/muon/seed-2016", 1000, 0.41)
    arguments = ["--changes-from", str(recipe / "changes"), "--runs-from", str(recipe / "runs")]
    arguments += ["--recipe", str(recipe / "recipe"), "--recipe-run", str(recipe / "recipe-run")]
    arguments += ["--output", str(recipe / "report.json")]
    monkeypatch.setattr(sys, "argv", ["learns_faster_report.py", *arguments])
    report.main()
    told = capsys.readouterr().out
    assert "1,000 updates: 41.0% won, the recipe 38.0 (+3.0" in told
    assert "1.41 times as fast a duel" in told and "an hour" not in told
    written = json.loads((recipe / "report.json").read_text(encoding="utf8"))
    assert written["muon"]["points"]["1000"]["an hour"] is None


def test_two_paces_are_read_over_the_rows_both_have_made(recipe):
    # The recipe's updates come slower later on, where the change has not been.
    path = recipe / "recipe-run/r3/metrics.jsonl"
    later = "".join(json.dumps({"wall_seconds": 32.0}) + "\n" for _ in range(100))
    path.write_text(path.read_text(encoding="utf8") + later, encoding="utf8")
    rows(recipe / "change-run", 20.0)
    ours, theirs = report.paces(recipe / "change-run", recipe / "recipe-run")
    assert (ours, theirs) == pytest.approx((4 * 3600 / 20.0, 4 * 3600 / 16.0))
    # With nothing to be read beside, each over all it has made.
    assert report.paces(recipe / "none", recipe / "recipe-run")[1] == pytest.approx(4 * 3600 / 32.0)


def test_a_change_is_read_beside_another_s_runs_of_every_seed(recipe, capsys, monkeypatch):
    changes, runs = recipe / "changes", recipe / "runs"
    for seed, more in ((2016, 0.0), (2020, 0.02)):
        for point, share in ((500, 0.34), (1000, 0.40)):
            measured(changes / f"muon/seed-{seed}", point, share + more)
    measured(changes / "muon+rare/seed-2016", 1000, 0.45)
    rows(runs / "muon/seed-2016", 16.0)
    rows(runs / "muon+rare/seed-2016", 12.8)
    arguments = ["--changes-from", str(changes), "--runs-from", str(runs), "--beside", "muon"]
    monkeypatch.setattr(sys, "argv", ["learns_faster_report.py", *arguments])
    report.main()
    told = capsys.readouterr().out
    # The mean of its two seeds, its own first seed's pace, and it is not read beside itself.
    assert "1,000 updates: 45.0% won, the recipe 41.0 (+4.0" in told
    assert "muon+rare: 1,125 updates an hour" in told
    assert not any(row.startswith("muon:") for row in told.splitlines())

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import ring_timing


def write(run: Path, seconds: list[float], wait: float | None = None) -> None:
    run.mkdir(parents=True)
    rows = []
    for index, wall in enumerate(seconds):
        row = {
            "version": index,
            "wall_seconds": wall,
            "duels": 520,
            "decisions": 52_000,
            "self_play_mean_turns": 20.0,
            "failed_duels": 1 if index == 3 else 0,
            "cutoff_loss_trajectories": 0,
        }
        if wait is not None:
            row["ring_wait_seconds"] = wait
        rows.append(row)
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_three_layouts_against_each_other(tmp_path: Path) -> None:
    # The first update of each run is its start, left out with warm=1.
    write(tmp_path / "alone", [99.0, 10.0, 10.0, 10.0])
    for place in range(2):
        write(tmp_path / "side" / f"r{place}", [99.0, 16.0, 16.0, 16.0])
        write(tmp_path / "ring" / f"r{place}", [99.0, 12.0, 12.0, 12.0], wait=3.0)
    found = ring_timing.report(tmp_path, warm=1)

    assert found["alone"]["updates an hour"] == pytest.approx(360)
    assert found["alone"]["a learner's updates an hour"] == pytest.approx(360)
    assert found["alone"]["duels an hour"] == pytest.approx(360 * 520)
    assert found["alone"]["failed duels"] == 1
    assert found["side"]["updates an hour"] == pytest.approx(450)
    assert found["side"]["a learner's updates an hour"] == pytest.approx(225)
    assert found["ring"]["updates an hour"] == pytest.approx(600)
    assert found["ring"]["a learner's updates an hour"] == pytest.approx(600)
    assert found["ring"]["seconds waiting a turn"] == pytest.approx(3.0)
    assert found["side"]["seconds waiting a turn"] is None
    assert found["ring"]["updates read"] == [3, 3]

    against = found["against each other"]
    assert against["the ring's learner against the lone run"] == pytest.approx(600 / 360)
    assert against["the ring against the runs side by side, the machine's updates"] == (
        pytest.approx(600 / 450)
    )
    assert against["a run side by side against the lone run"] == pytest.approx(225 / 360)

    shown = ring_timing.shown(found, threads=20)
    assert shown[0].startswith("One run alone: 1 run, 20 threads a run, 10.00 s an update")
    assert shown[2].startswith("A ring: 2 runs, 10 threads a run, 12.00 s an update")
    assert "3.00 s an update waiting a turn" in shown[2]
    assert "The ring's learner against the lone run: 1.67x" in shown


def test_a_layout_not_made_is_told(tmp_path: Path) -> None:
    write(tmp_path / "alone", [99.0, 10.0])
    found = ring_timing.report(tmp_path, warm=1)
    assert found["ring"] is None
    assert found["against each other"] == {}
    assert ring_timing.shown(found, threads=None)[1] == "Side by side: not made"


def test_a_run_with_nothing_past_its_start_is_refused(tmp_path: Path) -> None:
    write(tmp_path / "alone", [99.0])
    with pytest.raises(SystemExit):
        ring_timing.report(tmp_path, warm=1)

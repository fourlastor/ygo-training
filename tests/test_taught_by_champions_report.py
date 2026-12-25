"""What a network taught by champions is taught in, and how much of their better play it is told to
keep (tools/taught_by_champions.py)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import taught_by_champions as taught


def test_each_champions_pairings_are_its_own_and_the_champions_alike():
    joined = taught.pairings([{"a>x": 3.0, "a>b": 1.0}, {"b>x": 0.2, "b>a": 0.2}])
    assert joined == pytest.approx({"a>x": 0.375, "a>b": 0.125, "b>x": 0.25, "b>a": 0.25})
    with pytest.raises(SystemExit, match="two champions"):
        taught.pairings([{"a>x": 1.0}, {"a>x": 1.0}])


def test_the_duels_are_laid_out_with_each_teacher_and_its_list(tmp_path, monkeypatch):
    for deck in "ab":
        (tmp_path / f"{deck}.json").write_text(json.dumps({f"{deck}>x": 1.0}))
    command = [
        "taught_by_champions.py",
        "duels",
        "a=A.pt",
        "b=B.pt",
        "--into",
        str(tmp_path / "to"),
    ]
    weights = [str(tmp_path / "a.json"), str(tmp_path / "b.json")]
    monkeypatch.setattr(sys, "argv", [*command, "--weights", *weights])
    taught.main()
    assert json.loads((tmp_path / "to/teachers.json").read_text()) == [
        {"checkpoint": "A.pt", "decks": ["a"]},
        {"checkpoint": "B.pt", "decks": ["b"]},
    ]
    assert json.loads((tmp_path / "to/weights.json").read_text()) == {"a>x": 0.5, "b>x": 0.5}
    # One champion's duels named as the other's.
    monkeypatch.setattr(sys, "argv", [*command, "--weights", *reversed(weights)])
    with pytest.raises(SystemExit, match="not those of a's champion"):
        taught.main()


def test_the_share_of_the_fall_is_the_lists_together_and_has_the_games_error():
    # Falls of 1.0 and 0.5 a game, of which the student has 0.5 and 0.4.
    first = [(1.0, 2.0), (0.0, 0.0)] * 50
    second = [(0.4, 0.5)] * 100
    kept, error = taught.share([first, second])
    assert kept == pytest.approx(0.9 / 1.5)
    # The first list's games alone spread: 1 - 0.6 * 2 and 0, each half of them.
    assert error == pytest.approx(0.1 / 99**0.5 / 1.5, rel=1e-6)
    assert taught.share([[(1.0, 1.0), (0.0, 0.0)]]) == pytest.approx((1.0, 0.0))


@pytest.mark.parametrize(
    ("kept", "told"),
    [
        (0.6, "it keeps the better play"),
        (0.596, "it keeps the better play"),
        (0.59, "it keeps a part"),
        (0.31, "it keeps a part"),
        (0.3, "it loses it"),
        (-0.2, "it loses it"),
    ],
)
def test_the_reading_is_the_records(kept, told):
    assert taught.reading(kept) == told


def _search(large_at: set[int], games: int = 40) -> dict:
    """A search whose games LARGE_AT each hold one large mistake."""
    decision = {"first": 0, "chosen": 1, "kind": "Idle"}
    return {
        "games": [{"index": game, "plain": 1.0, "searched": 1.0} for game in range(games)],
        "decisions": [
            {
                **decision,
                "game": game,
                "candidates": [{"answer": 0, "kind": "a"}, {"answer": 1, "kind": "b"}],
            }
            for game in sorted(large_at)
        ],
    }


def test_the_report_reads_what_is_there(tmp_path, monkeypatch):
    # Every decision's judged lead is 20 points: what is told is told of the games they stand in.
    import champion_from_nothing_report as searches

    monkeypatch.setattr(
        searches, "judged_leads", lambda decisions: [(decision, 0.2) for decision in decisions]
    )
    rate = {"taken": 0.40, "champion": 0.60, "student/512": 0.55}
    large = {"taken": 20, "champion": 10, "student/512": 13}
    for name, won in rate.items():
        at = tmp_path / "tl-1" / name
        at.mkdir(parents=True)
        (at / "search.json").write_text(json.dumps(_search(set(range(large[name])))))
        suite = {"records": [{"evaluation_suite": {"case": {"win_rate": won}}}]}
        (at / "recipe-32000.json").write_text(json.dumps(suite))
    told, text = taught.report(tmp_path, 512)
    # Of a fall of 10 games in 40 the student has 7, and of 20 points 15.
    assert told["kept"][0] == pytest.approx(0.7)
    assert told["won"] == pytest.approx(0.75)
    assert told["reading"] == "it keeps the better play" and "0.70" in text
    # A point not searched yet is told by what is there.
    told, text = taught.report(tmp_path, 128)
    assert "kept" not in told and "champion: 0.250" in text

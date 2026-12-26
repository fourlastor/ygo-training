import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "theme_specialists_report", ROOT / "tools/theme_specialists_report.py"
)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

KINDS = {"own-1": 3, "own-2": 3, "a-1": 1, "a-2": 1, "b-1": 2, "c-1": 9}
OTHERS = ("a-1", "a-2", "b-1", "c-1")


def measured(path: Path, won) -> None:
    """A measure of both lists, ten games against each other list, WON(own, other) of them won."""
    suite = {
        f"{own}-vs-met-checkpoint": {
            "by_opponent": {
                other: {"games": 10, "wins": won(own, other), "losses": 10 - won(own, other)}
                for other in OTHERS
            }
        }
        for own in ("own-1", "own-2")
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"records": [{"evaluation_suite": suite}]}), encoding="utf8")


def searched(path: Path, lead: float | None, seed: int = 2012, others=OTHERS) -> None:
    """A search of a game against each list, one answer LEAD ahead of the first choice in each."""
    games = [
        {"index": OTHERS.index(other), "opponent": other, "plain": 0.0, "searched": 1.0}
        for other in others
    ]
    candidates = [{"answer": 0, "kind": "Pass"}, {"answer": 1, "kind": "Activate"}]
    decisions = [
        {
            "game": game["index"], "before": 0, "kind": "Chain", "first": 0,
            "chosen": 0 if lead is None else 1, "candidates": candidates,
            "judged": None if lead is None else {"lead": lead, "error": 0.0, "worlds": 32},
        }
        for game in games
    ]  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"seed": seed, "games": games, "decisions": decisions}), encoding="utf8"
    )


@pytest.fixture
def made(tmp_path: Path) -> dict:
    kinds, base, longer, out = (tmp_path / name for name in ("kinds.json", "base", "longer", "out"))
    kinds.write_text(json.dumps({"clusters": KINDS}), encoding="utf8")
    measured(base / "taken/16000/recipe-32000.json", lambda own, other: 4)
    (base / "lists.json").write_text(json.dumps({"measured": {"own-1": 1}, "new": {"own-2": 1}}))
    measured(base / "continued-2016/4000/recipe-32000.json", lambda own, other: 5)
    measured(longer / "4000/recipe-32000.json", lambda own, other: 5)
    searched(base / "taken/16000/search.json", 0.2)
    searched(base / "continued-2016/4000/search.json", 0.2)
    searched(longer / "4000/search.json", 0.2)
    # Against its own kind the first list, which it met, wins 30 points more and the new one 10; it
    # loses 10 against every other kind.
    for kind, own_kind in ((1, ("a-1", "a-2")), (2, ("b-1",))):
        measured(
            out / f"theme-vs-{kind}/240/recipe-32000.json",
            lambda own, other, here=own_kind: (7 if own == "own-1" else 5) if other in here else 3,
        )
        searched(out / f"theme-vs-{kind}/240/search.json", None, others=own_kind)
    return {
        "out": out, "name": "theme", "against": [1, 2], "points": [240, 60], "measured": base,
        "longer": longer, "kinds": kinds,
    }  # fmt: skip


def test_a_specialist_is_read_in_its_own_pairing_and_outside_it(made: dict) -> None:
    told = tool.report(**made)
    assert told["start"] == {1: 40.0, 2: 40.0}
    assert told["champions"][tool.CHAMPION] == {1: pytest.approx(10), 2: pytest.approx(10)}
    # What is not measured yet is left out.
    assert list(told["points"]) == ["240"]
    found = told["points"]["240"]
    assert found["gains"] == {1: pytest.approx(20), 2: pytest.approx(20)}
    assert (found["lists met"], found["lists new"]) == (pytest.approx(30), pytest.approx(10))
    assert found["elsewhere"][0] == pytest.approx(-10)
    assert found[f"less {tool.CHAMPION}"][0] == pytest.approx(10)
    assert found["reading"] == "pays"
    assert any("pays" in line for line in tool.lines_of(told))


def test_large_mistakes_are_read_on_the_games_against_the_specialists_kinds(made: dict) -> None:
    told = tool.report(**made)["large"]
    # The champion's three games against the two kinds, not its fourth.
    assert told[tool.CHAMPION]["start"]["games"] == [3]
    assert (
        told["240"][tool.CHAMPION]["ours"][0] == 0 and told["240"][tool.CHAMPION]["theirs"][0] == 1
    )
    assert told["240"]["reading"] == "err less"
    # Other deals of the champion's are read only beside a specialist's own of the same seed.
    searched(made["longer"] / "4000/search-7012.json", 0.2, seed=7012)
    assert tool.report(**made)["large"]["240"][tool.CHAMPION]["games"] == [3]
    # A kind's search still to be made leaves the point unread.
    (made["out"] / "theme-vs-2/240/search.json").unlink()
    assert "240" not in tool.report(**made)["large"]


def test_the_marks_are_the_records() -> None:
    assert tool.pays(8.0, (1.6, 0.8), 6.4) == "pays"
    assert tool.pays(8.0, (1.6, 0.9), 6.4) == "perhaps"
    assert tool.pays(7.9, (1.5, 0.1), 6.4) == "perhaps"
    assert tool.pays(6.3, (-0.1, 0.5), 6.4) == "does not"
    assert tool.errs((-0.10, 0.05)) == "err less"
    assert tool.errs((-0.12, 0.07)) == "perhaps"
    assert tool.errs((-0.04, 0.01)) == "do not"

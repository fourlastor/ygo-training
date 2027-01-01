"""The wider pool's tool: what is held out, how the duels are shared, the pairs and the readings."""

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("wider_pool", ROOT / "tools/wider_pool.py")
wider_pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wider_pool)

THEMES = {f"{theme}-{k}": theme for theme in "abcdefgh" for k in range(5)} | {"small-0": "small"}
FAR = dict.fromkeys(THEMES.values(), 0.1)
KINDS = {"tl-1": "7", "tl-2": "7", "tl-3": "7", "tl-4": "9"}


def test_a_split_leaves_out_whole_themes_and_a_list_of_each_other() -> None:
    found = wider_pool.split(THEMES, FAR, left_out=2, fewest=4, seed=1)
    every = [name for names in found.values() for name in names]
    assert sorted(every) == sorted(THEMES)
    whole = {THEMES[name] for name in found["themes"]}
    assert len(whole) == 2
    assert not whole & {THEMES[name] for name in found["learned"] + found["variants"]}
    assert set(Counter(THEMES[name] for name in found["variants"]).values()) == {1}
    # A theme of one list keeps it.
    assert "small" in whole or "small-0" in found["learned"]
    assert found == wider_pool.split(THEMES, FAR, left_out=2, fewest=4, seed=1)


def test_a_theme_the_first_pool_plays_is_not_left_out_whole(tmp_path: Path) -> None:
    near = {theme: 0.9 for theme in "abcdef"} | {"g": 0.1, "h": 0.2, "small": 0.4}
    found = wider_pool.split(THEMES, near, left_out=2, fewest=4, seed=1)
    assert {THEMES[name] for name in found["themes"]} == {"g", "h"}
    for folder, lists in (("new", {"a-0": [1, 1, 2, 3]}), ("first", {"x": [1, 2, 4, 5], "y": [9]})):
        (tmp_path / folder).mkdir()
        for name, cards in lists.items():
            text = "\n".join(["#main", *map(str, cards), "#extra", "3", "!side", "3"])
            (tmp_path / folder / f"{name}.ydk").write_text(text)
    assert wider_pool.nearest(tmp_path / "new", tmp_path / "first", {"a-0": "a"}) == {"a": 0.5}


def test_every_kind_has_as_many_seats() -> None:
    learned = ["a-0", "a-1", "a-2", "b-0"]
    found = wider_pool.pairings(KINDS, THEMES, learned, count=40_000, seed=1)
    seats: Counter[str] = Counter()
    for pair, weight in found.items():
        for name in pair.split(">"):
            seats[name] += weight
    kinds: Counter[str] = Counter()
    for name, count in seats.items():
        kinds[KINDS.get(name) or THEMES[name]] += count
    assert set(seats) == {*KINDS, *learned}
    for count in kinds.values():
        assert count == pytest.approx(20_000, rel=0.05)


def test_each_group_has_its_share_of_the_seats(tmp_path: Path) -> None:
    (tmp_path / "rare").mkdir()
    for name in ("r-1", "r-2"):
        (tmp_path / "rare" / f"{name}.ydk").write_text("#main\n1\n")
    rare = wider_pool.kinds_of(str(tmp_path / "rare"))
    assert rare == {"r-1": "r-1", "r-2": "r-2"}
    found = wider_pool.shared([(0.6, KINDS), (0.3, THEMES), (0.1, rare)], count=10_000, seed=1)
    assert sum(found.values()) == 10_000
    for place in (0, 1):
        seats: Counter[str] = Counter()
        for pair, weight in found.items():
            seats[pair.split(">")[place]] += weight
        # Every list as often as its group, its kind and itself ask, to the seat.
        for name, due in {
            "tl-1": 1000,
            "tl-4": 3000,
            "a-0": 3000 / 9 / 5,
            "small-0": 3000 / 9,
            "r-1": 500,
        }.items():
            assert abs(seats[name] - due) <= 1
        assert set(seats) == {*KINDS, *THEMES, *rare}
    assert found == wider_pool.shared(
        [(0.6, KINDS), (0.3, THEMES), (0.1, rare)], count=10_000, seed=1
    )
    with pytest.raises(ValueError, match="two groups"):
        wider_pool.shared([(1, KINDS), (1, KINDS)], count=10, seed=1)


def test_a_pair_is_played_both_ways_on_the_same_deals() -> None:
    lists = [f"d{k}" for k in range(7)]
    found = wider_pool.suite("learned", lists, pairs=20, seed=3)
    assert len(found["cases"]) == 40
    for first, second in zip(found["cases"][::2], found["cases"][1::2]):
        assert (first["learner"], first["opponent"]) == (second["opponent"], second["learner"])
        assert first["learner"] != first["opponent"]
        assert first["seed_index"] == second["seed_index"]
    seats = Counter(case["learner"] for case in found["cases"])
    assert max(seats.values()) - min(seats.values()) <= 3


def played(directory: Path, network: str, group: str, share: float) -> None:
    """A result in which ``share`` of the pairs is won on one side and the rest halved."""
    cases = {}
    for pair in range(100):
        for way in range(2):
            cases[f"{pair}-{way}"] = {
                "win_rate": 1.0 if pair < round(100 * share) else 0.0,
                "games": 2,
            }
    path = directory / network / f"{group}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))


def test_the_pilots_sit_opposite_on_the_lists_learned(tmp_path: Path) -> None:
    split = {"learned": ["a-0", "a-1"], "variants": ["a-2", "b-2"], "themes": ["c-0", "c-1"]}
    files = []
    for name, value in (("kinds", {"clusters": KINDS}), ("themes", {}), ("split", split)):
        files.append(str(tmp_path / f"{name}.json"))
        Path(files[-1]).write_text(json.dumps(value))
    command = [sys.executable, str(ROOT / "tools/wider_pool.py"), "suites", *files]
    subprocess.run([*command, str(tmp_path / "suites"), "--pairs", "3"], check=True)
    found = {path.stem: json.loads(path.read_text()) for path in tmp_path.glob("suites/*.json")}
    assert set(found) == set(wider_pool.GROUPS)
    for group, suite in found.items():
        policy = "ygo-policies" if group == "piloted" else "checkpoint"
        assert {case["opponent_policy"] for case in suite["cases"]} == {policy}
    assert {case["learner"] for case in found["piloted"]["cases"]} == {"a-0", "a-1"}


def test_the_readings_are_those_fixed_before(tmp_path: Path) -> None:
    before = {"tournament": 0.63, "learned": 0.30, "variants": 0.30, "themes": 0.30}
    after = {"tournament": 0.63, "learned": 0.55, "variants": 0.50, "themes": 0.30}
    for group, share in before.items():
        played(tmp_path, "taken/0", group, share)
    for group, share in after.items():
        played(tmp_path, "lists/4000", group, share)
        played(tmp_path, "lists/500", group, before[group])
    for point, more in ((16000, 0.0), (20000, 0.02)):
        for group in before:
            played(tmp_path, f"recipe/{point}", group, 0.60 + more)
    found = wider_pool.report(tmp_path, "taken/0", {"recipe": "recipe/16000"})
    assert found["networks"]["lists/4000"]["learned"]["gain"][0] == pytest.approx(0.25)
    said = "\n".join(found["readings"])
    assert "it plays the new lists it learned as well as the other network does" in said
    assert "it keeps the first pool's lists" in said
    assert "practice carries to a list it never met of a theme it learned" in said
    assert "practice does not carry to a theme it never met" in said
    assert "recipe: as long on the first pool alone gives its lists +2.0" in said
    assert len(found["readings"]) == 5
    assert "lists/4000" in wider_pool.shown(found)


def test_a_failed_case_leaves_its_pair_out(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    cases = {
        "0-0": {"win_rate": 0.5, "games": 2},
        "0-1": {"win_rate": 1.0, "games": 2},
        "1-0": {"win_rate": 0.5, "games": 2},
        "1-1": {"error_type": "x"},
    }
    path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))
    assert wider_pool.by_pair(path) == {0: 0.75}


def test_the_new_decks_of_the_pool() -> None:
    kinds = wider_pool.clusters(ROOT / "data/deck-clusters/new-decks-2026-12-25.json")
    assert len(kinds) == 552 and len(set(kinds.values())) == 113
    assert all(name.startswith(f"{theme}-") for name, theme in kinds.items())


def test_the_arms_are_set_side_by_side(tmp_path: Path) -> None:
    for group in wider_pool.GROUPS[:4]:
        played(tmp_path, "taken/0", group, 0.30)
        played(tmp_path, "every-list/4000", group, 0.40)
        played(tmp_path, "every-kind/4000", group, 0.45)
    said = wider_pool.report(tmp_path, "taken/0")["readings"]
    assert any(x.startswith("every-list over every-kind, learned: -5.0") for x in said)


def searched(path: Path, ends: list[tuple[float, float]], leads: list[tuple[int, float]]) -> None:
    """A search's output: each game's end at the first choice and searched, and the answers it
    took in place of the first choice, each a game and the lead judged."""
    path.parent.mkdir(parents=True, exist_ok=True)
    games = [{"index": k, "plain": one, "searched": other} for k, (one, other) in enumerate(ends)]
    decisions = [
        {
            "game": game,
            "kind": "Idle",
            "first": 0,
            "chosen": 1,
            "candidates": [{"answer": k, "kind": "Activate", "chance": 0.5} for k in range(2)],
            "judged": {"lead": lead, "worlds": 32},
        }
        for game, lead in leads
    ]
    path.write_text(json.dumps({"games": games, "decisions": decisions}))


def test_the_searches_beside_the_measures_are_told_with_them(tmp_path: Path) -> None:
    assert wider_pool.report(tmp_path, "taken/0")["searches"] == {}
    searched(
        tmp_path / "taken/0/search-learned.json", [(0.0, 1.0), (1.0, 1.0)], [(0, 0.3), (1, 0.2)]
    )
    searched(
        tmp_path / "every-list/4000/search-learned.json", [(1.0, 1.0), (1.0, 1.0)], [(0, 0.05)]
    )
    found = wider_pool.report(tmp_path, "taken/0")
    began, arm = found["searches"]["learned"].values()
    assert (began["games"], began["less"]) == (2, None)
    assert began["found"]["gain"][0] == 50 and began["found"]["large"][0] == 1
    assert arm["found"]["large"][0] == 0 and arm["found"]["lead"][0] == pytest.approx(2.5)
    assert arm["less"]["won"][0] == 50 and arm["less"]["large"][0] == -1
    said = wider_pool.shown(found).splitlines()
    assert "what the search finds a game, learned, and less taken/0's" in said
    assert said[-1].startswith("every-list/4000") and "0.00 (-1.00 ± 0.00)" in said[-1]
    json.dumps(found)


def test_a_measure_with_too_many_failures_is_none(tmp_path: Path) -> None:
    cases = {f"{k}-0": {"win_rate": 0.5, "games": 2} for k in range(200)}
    path = tmp_path / "a.json"
    for failures, code in ((2, 0), (3, 1)):
        for k in range(failures):
            cases[f"{k}-0"] = {"error_type": "x"}
        path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))
        done = subprocess.run(
            [sys.executable, ROOT / "tools/wider_pool.py", "whole", path], check=False
        )
        assert done.returncode == code

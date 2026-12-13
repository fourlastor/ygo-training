"""`tools/from_nothing_report.py`: a network from nothing read at its points, with the marks
fixed before the run."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import from_nothing_report as tool

DECKS = ("chaos", "zombie")


def measure(path: Path, won: dict[tuple[str, str], tuple[int, int, int]]) -> None:
    """A measure's file: for each pairing, the network's deck first, wins, losses and draws."""
    cases: dict[str, dict] = {}
    for (learner, opponent), (wins, losses, draws) in won.items():
        case = cases.setdefault(f"{learner}-vs-read-on", {"by_opponent": {}})
        case["by_opponent"][opponent] = {
            "games": wins + losses + draws,
            "wins": wins,
            "losses": losses,
            "draws": draws,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"records": [{"evaluation_suite": cases}]}))


def every(wins: int, losses: int, draws: int = 0) -> dict[tuple[str, str], tuple[int, int, int]]:
    return {(a, b): (wins, losses, draws) for a in DECKS for b in DECKS}


def test_rates_marks_and_two_runs(tmp_path: Path) -> None:
    out, other = tmp_path / "a", tmp_path / "b"
    # The pilots: under half at 2, at half at 4 (reached, not past), well over at 8 (past).
    measure(out / "2/pilots.json", every(6, 10))
    measure(
        out / "4/pilots.json",
        every(8, 8) | {("chaos", "chaos"): (10, 6, 0), ("zombie", "zombie"): (6, 10, 0)},
    )
    won = every(14, 2)
    won[("chaos", "chaos")] = (12, 4, 0)
    measure(out / "8/pilots.json", won)
    # Batch seven: draws count as half; at half, reached and not past.
    measure(
        out / "8/batch-seven.json",
        every(6, 6, 4) | {("chaos", "zombie"): (8, 4, 4), ("zombie", "chaos"): (4, 8, 4)},
    )
    # One champion of two measured: no rate for the champions yet.
    measure(
        out / "8/champion-chaos.json",
        {("chaos", "chaos"): (9, 7, 0), ("zombie", "chaos"): (9, 7, 0)},
    )
    (out / "8/champion-zombie.json").write_text(
        json.dumps({"records": [{"evaluation_suite": {"chaos-vs-zombie": {"error_type": "X"}}}]})
    )
    # The point before: lost by more than two standard errors.
    lost = every(3, 13)
    lost[("chaos", "zombie")] = (4, 12, 0)
    measure(out / "8/before.json", lost)
    measure(other / "8/batch-seven.json", every(4, 12))

    told = tool.report(out, [2, 4, 8], 520, other)
    pilots = {point: found["readings"]["pilots"] for point, found in told["points"].items()}
    assert pilots["2"]["rate"] == pytest.approx(6 / 16) and pilots["2"]["error"] == 0
    assert pilots["8"]["rate"] == pytest.approx((3 * 14 + 12) / 64)
    assert pilots["8"]["error"] == pytest.approx((0.125 / 2) / 2)  # sd of (0.75, .875 x3) / sqrt 4
    assert pilots["8"]["pairings"] == 4 and pilots["8"]["games"] == 64
    unconfirmed = {"confirmed": False}
    assert told["marks"]["pilots"]["reached"] == {
        "after": 2 * 520,
        "by": 4 * 520,
        "point": 4,
        **unconfirmed,
    }
    assert told["marks"]["pilots"]["past"] == {
        "after": 4 * 520,
        "by": 8 * 520,
        "point": 8,
        **unconfirmed,
    }
    assert told["points"]["8"]["readings"]["batch-seven"]["rate"] == pytest.approx(0.5)
    assert told["marks"]["batch-seven"]["reached"]["point"] == 8
    assert told["marks"]["batch-seven"]["past"] is None
    assert "champions" not in told["points"]["8"]["readings"]
    assert told["points"]["8"]["champions measured"] == 1
    assert told["marks"]["student"] == {"reached": None, "past": None}
    assert told["losses to the point before"] == [{"point": 8, "before": 4}]
    assert told["two runs"]["8"]["difference"] == pytest.approx(0.5 - 0.25)
    assert told["two runs"]["8"]["pairings"] == 4
    text = tool.shown(told)
    assert "champions: 1 measured, not all yet" in text and "loses to 4" in text


def test_the_champions_together_once_all_are_measured(tmp_path: Path) -> None:
    measure(
        tmp_path / "2/champion-chaos.json",
        {("chaos", "chaos"): (16, 0, 0), ("zombie", "chaos"): (8, 8, 0)},
    )
    measure(
        tmp_path / "2/champion-zombie.json",
        {("chaos", "zombie"): (0, 16, 0), ("zombie", "zombie"): (8, 8, 0)},
    )
    told = tool.report(tmp_path, [2], 520)
    champions = told["points"]["2"]["readings"]["champions"]
    assert champions["rate"] == pytest.approx(0.5) and champions["pairings"] == 4
    assert told["marks"]["champions"]["reached"] == {
        "after": 0,
        "by": 2 * 520,
        "point": 2,
        "confirmed": False,
    }
    assert told["to confirm"] == [{"point": 2, "opponent": "champions"}]


def test_a_mark_holds_where_the_second_deals_meet_it_too(tmp_path: Path, capsys) -> None:
    """A mark met on the fixed deals is confirmed at the same point on the second: where those
    do not meet it, the next point that meets it is confirmed in its turn."""
    out = tmp_path
    # Gen 1: reached at 2 on the fixed deals, not on the second; reached at 4 on both.
    measure(out / "2/batch-seven.json", every(9, 7) | {("chaos", "chaos"): (5, 11, 0)})
    measure(out / "2/confirm/batch-seven.json", every(7, 9))
    measure(out / "4/batch-seven.json", every(10, 6) | {("chaos", "chaos"): (4, 12, 0)})
    measure(out / "4/confirm/batch-seven.json", every(9, 7))
    # Past at 8 on the fixed deals, its second deals not measured yet.
    won = every(14, 2)
    won[("chaos", "chaos")] = (12, 4, 0)
    measure(out / "8/batch-seven.json", won)
    # The pilots: reached at 4, to confirm.
    measure(out / "4/pilots.json", every(8, 8))
    told = tool.report(out, [2, 4, 8], 520)
    marks = told["marks"]["batch-seven"]
    assert marks["reached"] == {"after": 2 * 520, "by": 4 * 520, "point": 4, "confirmed": True}
    assert marks["past"] == {"after": 4 * 520, "by": 8 * 520, "point": 8, "confirmed": False}
    assert told["not confirmed"] == [{"opponent": "batch-seven", "mark": "reached", "point": 2}]
    assert told["to confirm"] == [
        {"point": 4, "opponent": "pilots"},
        {"point": 8, "opponent": "batch-seven"},
    ]
    assert told["points"]["2"]["confirm"]["batch-seven"]["rate"] == pytest.approx(7 / 16)
    text = tool.shown(told)
    assert "reached at 2 on the fixed deals, not on the second" in text
    assert "past at 8 (0.00M to 0.00M duels), to confirm on the second deals" in text

    for asked, printed in (("--to-confirm", "4 pilots\n8 batch-seven\n"), ("--marked", "4\n")):
        argv = ["from_nothing_report.py", str(out), "--points", "2", "4", "8", asked]
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(sys, "argv", argv)
            tool.main()
        assert capsys.readouterr().out == printed


def test_elo_beside_the_rate_and_the_drawn_answers_beside_the_first_choice(tmp_path: Path) -> None:
    import math

    measure(tmp_path / "4/batch-seven.json", every(12, 4))
    measure(tmp_path / "4/sampled/batch-seven.json", every(7, 9))
    measure(tmp_path / "4/student.json", every(4, 12))
    measure(tmp_path / "4/sampled/student.json", every(5, 11))
    told = tool.report(tmp_path, [4], 520)
    reading = told["points"]["4"]["readings"]["batch-seven"]
    assert reading["elo"] == pytest.approx(400 * math.log10(3))
    assert reading["elo_error"] == 0
    student = told["points"]["4"]["readings"]["student"]
    assert student["elo"] == pytest.approx(-400 * math.log10(3))
    drawn = told["sampled"]["4"]
    assert drawn["batch-seven"]["sampled"]["rate"] == pytest.approx(7 / 16)
    assert drawn["batch-seven"]["other side of half"] is True
    assert drawn["student"]["other side of half"] is False
    text = tool.shown(told)
    assert "+191 ± 0" in text and "(other side of half)" in text
    # An error in Elo is the rate's by the slope there: 400 / ln 10 / (r (1 - r)).
    spread = every(12, 4) | {("chaos", "chaos"): (8, 8, 0)}
    measure(tmp_path / "8/batch-seven.json", spread)
    found = tool.report(tmp_path, [4, 8], 520)["points"]["8"]["readings"]["batch-seven"]
    rate = found["rate"]
    assert found["elo_error"] == pytest.approx(
        400 / math.log(10) * found["error"] / (rate * (1 - rate))
    )


def test_fourteen_decks_at_both_homes_with_batch_seven_beside(tmp_path: Path) -> None:
    out = tmp_path / "a"
    # The network against `fourteen-decks` on its decks: 3 games of 8 won in every pairing;
    # on the network's lists, 5 of 8.
    measure(out / "16/fourteen.json", every(3, 5))
    measure(out / "16/fourteen-lists.json", every(5, 3))
    # Batch seven against it on the same deals, told once beside each: half, a draw as half;
    # and a quarter.
    measure(out / "fourteen-batch-seven.json", every(3, 3, 2))
    measure(out / "fourteen-lists-batch-seven.json", every(2, 6))

    told = tool.report(out, [16], 520)
    readings = told["points"]["16"]["readings"]
    assert readings["fourteen"]["rate"] == pytest.approx(3 / 8)
    assert readings["fourteen"]["pairings"] == 4
    assert readings["fourteen-lists"]["rate"] == pytest.approx(5 / 8)
    beside = told[tool.FOURTEEN_BESIDE]
    assert beside["fourteen"]["rate"] == pytest.approx(0.5)
    assert beside["fourteen-lists"]["rate"] == pytest.approx(0.25)
    text = tool.shown(told)
    assert "fourteen-lists" in text.splitlines()[2]
    assert "Batch seven against fourteen-decks on the same deals as `fourteen`: 50.0 ± 0.0" in text
    assert (
        "Batch seven against fourteen-decks on the same deals as `fourteen-lists`: 25.0 ± 0.0"
        in text
    )


def test_batch_seven_beside_only_where_it_is_measured(tmp_path: Path) -> None:
    out = tmp_path / "a"
    measure(out / "16/fourteen.json", every(3, 5))
    told = tool.report(out, [16], 520)
    assert tool.FOURTEEN_BESIDE not in told
    assert "Batch seven against fourteen-decks" not in tool.shown(told)
    measure(out / "fourteen-lists-batch-seven.json", every(2, 6))
    told = tool.report(out, [16], 520)
    assert list(told[tool.FOURTEEN_BESIDE]) == ["fourteen-lists"]
    assert "same deals as `fourteen`:" not in tool.shown(told)


def test_fourteen_by_pairing_with_the_cards_each_network_never_trained_with(
    tmp_path: Path,
) -> None:
    out = tmp_path / "a"
    # Chaos the stronger deck: 6 of 8 against zombie, 2 of 8 where zombie meets it; mirrors
    # at half. An earlier point is not told by pairing.
    won = {
        ("chaos", "chaos"): (4, 4, 0),
        ("chaos", "zombie"): (6, 2, 0),
        ("zombie", "chaos"): (2, 6, 0),
        ("zombie", "zombie"): (4, 4, 0),
    }
    measure(out / "8/fourteen-lists.json", every(1, 7))
    measure(out / "16/fourteen-lists.json", won)
    measure(out / "fourteen-lists-batch-seven.json", every(3, 5))
    known = {
        "chaos": {"the network": 1.0, "fourteen-decks": 0.75, "batch seven": 0.9},
        "zombie": {"the network": 1.0, "fourteen-decks": 1.0, "batch seven": 1.0},
    }
    (out / tool.KNOWN).write_text(json.dumps({"networks": list(known["chaos"]), "decks": known}))

    told = tool.report(out, [8, 16], 520)
    assert "fourteen" not in told["by pairing"]
    found = told["by pairing"]["fourteen-lists"]
    assert found["point"] == 16 and found["decks"] == ["chaos", "zombie"]
    assert found["rates"]["the network"]["chaos vs zombie"] == {"rate": 0.75, "games": 8}
    # The deck's strength raises its own seat as much as it lowers the other: both at half.
    seats = found["seats"]["the network"]
    assert seats["chaos"] == pytest.approx({"own": 0.625, "other": 0.375, "both": 0.5})
    assert seats["zombie"] == pytest.approx({"own": 0.375, "other": 0.625, "both": 0.5})
    assert found["seats"]["batch seven"]["chaos"]["both"] == pytest.approx(3 / 8)
    assert found["unknown"]["chaos"]["fourteen-decks"] == pytest.approx(0.25)

    lines = tool.shown(told).splitlines()
    assert any("By pairing, `fourteen-lists` at 16" in line for line in lines)
    assert any("a pairing 8 games, ± about 17.7" in line for line in lines)
    # The rows of chaos, not the tables' headings that name it first.
    rows = [line.split() for line in lines if line.split()[:1] == ["chaos"]]
    rows = [row for row in rows if row[1] != "zombie"]
    assert rows[0] == ["chaos", "50.0", "75.0"]  # the network's pairings
    assert rows[1] == ["chaos", "37.5", "37.5"]  # batch seven's
    assert rows[2] == [
        "chaos",
        "62.5",
        "37.5",
        "50.0",
        "37.5",
        "37.5",
        "37.5",
        "0.0",
        "25.0",
        "10.0",
    ]


def test_by_pairing_without_the_cards_known(tmp_path: Path) -> None:
    out = tmp_path / "a"
    measure(out / "16/fourteen.json", every(3, 5))
    told = tool.report(out, [16], 520)
    found = told["by pairing"]["fourteen"]
    assert found["unknown"] == {} and list(found["seats"]) == ["the network"]
    text = tool.shown(told)
    assert "unknown" not in text and "By pairing, `fourteen` at 16" in text


def reading(
    both: dict[str, float], theirs: dict[str, float], ours: dict[str, float], error: float
) -> dict:
    """A reading by pairing as `by_pairing` tells it: each deck's share in both seats, the share
    of its copies unknown to `fourteen-decks` and to the network, the reading's error."""
    return {
        "decks": list(both),
        "seats": {"the network": {deck: {"both": share} for deck, share in both.items()}},
        "unknown": {
            deck: {"the network": ours[deck], "fourteen-decks": theirs[deck]} for deck in both
        },
        "rate": {"the network": {"error": error}},
    }


def test_the_cards_fit_pools_the_slope_within_the_readings() -> None:
    # Half a point of share a point unknown in both readings, each its own level: no scatter.
    # Away the network misses a fifth of chaos; at home fourteen-decks a fifth of b.
    nothing = {"chaos": 0.0, "zombie": 0.0, "a": 0.0, "b": 0.0}
    by = {
        "fourteen": reading(
            {"chaos": 0.4, "zombie": 0.5}, nothing, {"chaos": 0.2, "zombie": 0.0}, 0.03
        ),
        "fourteen-lists": reading({"a": 0.6, "b": 0.7}, {"a": 0.0, "b": 0.2}, nothing, 0.04),
    }
    fitted = tool.cards(by, "the network")
    assert fitted["slope"] == pytest.approx(0.5) and fitted["slope error"] == pytest.approx(0)
    levels = fitted["at equal cards"]
    # At equal cards: the mean less the slope at the mean unknown share (-0.1, then +0.1).
    assert levels["fourteen"]["share"] == pytest.approx(0.45 - 0.5 * -0.1)
    assert levels["fourteen-lists"]["share"] == pytest.approx(0.65 - 0.5 * 0.1)
    assert levels["fourteen"]["error"] == pytest.approx(0.03)
    assert fitted["both homes"]["share"] == pytest.approx((0.5 + 0.6) / 2)
    assert fitted["both homes"]["error"] == pytest.approx(math.hypot(0.03, 0.04) / 2)
    assert fitted["decks"] == 4
    # No deck whose unknown share differs from another's in a reading: nothing to fit.
    flat = {
        "fourteen": reading(
            {"chaos": 0.4, "zombie": 0.5}, nothing, {"chaos": 0.1, "zombie": 0.1}, 0.03
        )
    }
    assert tool.cards(flat, "the network") is None


def test_a_reading_of_many_decks_told_by_its_fit_alone(tmp_path: Path) -> None:
    out = tmp_path / "a"
    decks = [f"tl-{index:05d}" for index in range(tool.TABLED + 1)]
    won = {}
    for index, learner in enumerate(decks):
        for opponent in decks:
            if opponent != learner:
                won[(learner, opponent)] = (index, tool.TABLED + 1 - index, 0)
    measure(out / "16/fourteen-unseen.json", won)
    known = {
        deck: {"the network": 1.0, "fourteen-decks": 1.0 - index / 20, "batch seven": 1.0}
        for index, deck in enumerate(decks)
    }
    (out / tool.KNOWN).write_text(json.dumps({"networks": list(known[decks[0]]), "decks": known}))
    told = tool.report(out, [16], 520)
    assert told["points"]["16"]["readings"]["fourteen-unseen"]["pairings"] == len(won)
    assert told["cards"]["the network"]["decks"] == len(decks)
    text = tool.shown(told)
    assert (
        f"`fourteen-unseen` at 16 (fourteen-decks on the lists unseen): {len(decks)} decks" in text
    )
    assert "  the network\n" not in text  # no table of its pairings
    assert "at equal cards: `fourteen-unseen`" in text
    assert "fourteen-unseen" in text.splitlines()[2]

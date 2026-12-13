"""A network from nothing on the tournament lists of 2010-11, read
(experiments/2026-12-11-from-nothing-tournament-lists.md).

    uv run python tools/from_nothing_report.py analysis/gen-3/from-nothing/seed-2012 \\
        --points 500 1000 2000 --duels 520 [--other analysis/gen-3/from-nothing/seed-2016]
        [--to-confirm | --marked]

OUT holds what experiments/commands/from-nothing.sh measured: OUT/POINT/OPPONENT.json, the
learner's checkpoint after POINT updates in the network's seat. On the pool's lists of the
archetypes the tournament lists play, every ordered pairing: against each deck's pilot
(`pilots`), batch seven's network, gen 1 (`batch-seven`), gen 2's student (`student`) and gen
2's champions, each in the pairings where the other seat plays its deck (`champion-DECK`).
Beside them: against batch seven on the tournament lists (`lists`); against batch seven and
the student on the lists left out of them only as unofficial, which neither side trained on
(`unseen`, `unseen-student`); against `fourteen-decks`, a network of fourteen decks of the
pool, on every ordered pairing of the five of them the network knows (`fourteen`), of five
of the network's lists of those archetypes (`fourteen-lists`) and of the lists unseen
(`fourteen-unseen`), with batch seven against it on the same deals told once beside each
(OUT/fourteen-batch-seven.json, OUT/fourteen-lists-batch-seven.json,
OUT/fourteen-unseen-batch-seven.json); and against the learner at the point before
(`before`).

A rate is the network's share of a reading's games, a draw counted as half, each pairing
alike; its standard error the spread of the pairings' shares about it over the square root
of their number; beside it, in Elo, 400 log10(r / (1 - r)), its error by the same rule's
slope there. Marks, fixed before the run, for the pilots, gen 1, gen 2's student and gen
2's champions:
- **reached**: the first point whose rate is 50% or more;
- **past**: the first point at which 50% lies two standard errors below its rate;
the duels to a mark lying between that point and the one before. A mark is confirmed at the
same point on a second set of deals, the same for both seeds (OUT/POINT/confirm/OPPONENT.json):
where those deals meet it too. Where they do not, the next point that meets it is confirmed
in its turn; `--to-confirm` tells the measures still to make, a point and an opponent a
line, and `--marked` the points of the confirmed marks. Beside, without a mark: a point that
loses to the point before by two standard errors is told. Where the network and the networks
against it drew their answers (OUT/POINT/sampled/OPPONENT.json, the pilots as they are), its
rates are told beside its first choice's, and whether any falls on the other side of half.
With OTHER, the other seed's OUT: at each point both made, this run's rate against batch
seven less the other's, each pairing on the same deals.

The readings against `fourteen-decks` are told by pairing too, at the last point measured:
each pairing's share for the network and for batch seven on the same deals, and by deck its
share in the network's seat, in the other's and in both, in which the deck's own strength
cancels, as it raises one seat's share as much as it lowers the other's. Beside each deck,
the share of its card copies each network never trained with, from OUT/fourteen-known.json
(tools/card_knowledge.py) where it is there; a reading of more decks than a table holds is
told by its fit alone. The fit: a deck's share in both seats against the share of its copies
unknown to `fourteen-decks` less that unknown to the network, its slope pooled within the
readings, each its own level, and each reading's share where both sides know as much of a
deck's cards (at equal cards), with the mean of the two homes'. Its error: the reading's
beside the slope's, by the reading's mean unknown share.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

MARKED = ("pilots", "batch-seven", "student", "champions")
BESIDE = (
    "lists",
    "unseen",
    "unseen-student",
    "fourteen",
    "fourteen-lists",
    "fourteen-unseen",
    "before",
)
NAMES = {
    "pilots": "the pilots",
    "batch-seven": "gen 1 (batch seven)",
    "student": "gen 2's student",
    "champions": "gen 2's champions",
    "lists": "batch seven on the lists",
    "unseen": "batch seven on the lists unseen",
    "unseen-student": "the student on the lists unseen",
    "fourteen": "fourteen-decks on five of its decks",
    "fourteen-lists": "fourteen-decks on five of the network's lists",
    "fourteen-unseen": "fourteen-decks on the lists unseen",
    "before": "the point before",
}
ERRORS = 2.0
# Elo a unit of the log-odds.
ELO = 400.0 / math.log(10.0)
# Where a point's readings lie: its first choices on the fixed deals, on the deals that
# confirm a mark, and its draws on the fixed deals.
CONFIRM = "confirm"
SAMPLED = "sampled"
MARKS = ("reached", "past")
# Batch seven against `fourteen-decks` on the deals of a column, measured once: each column
# with its file in OUT.
FOURTEEN_BESIDE = "batch seven against fourteen-decks"
FOURTEEN_FILES = {
    "fourteen": "fourteen-batch-seven.json",
    "fourteen-lists": "fourteen-lists-batch-seven.json",
    "fourteen-unseen": "fourteen-unseen-batch-seven.json",
}
# The share of each deck's card copies each network trained with (tools/card_knowledge.py),
# and the labels of the networks in it and in the readings by pairing.
KNOWN = "fourteen-known.json"
NETWORK, GEN_1, FOURTEEN_DECKS = "the network", "batch seven", "fourteen-decks"
SEATS = ("own", "other", "both")
# The most decks a reading by pairing is shown with in tables.
TABLED = 8
HOMES = ("fourteen", "fourteen-lists")
Pairings = dict[tuple[str, str], tuple[float, int]]


def pairings(path: Path) -> Pairings | None:
    """Each pairing's share of the games and its games, the network's deck first; none
    where the measure is not there or a case of it failed."""
    if not path.is_file():
        return None
    (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
    found: Pairings = {}
    for case in record["evaluation_suite"].values():
        if "error_type" in case:
            return None
    for name, case in record["evaluation_suite"].items():
        learner = name.split("-vs-")[0]
        for opponent, told in case["by_opponent"].items():
            games = int(told["games"])
            won = told["wins"] + 0.5 * (games - told["wins"] - told["losses"])
            found[(learner, opponent)] = (won / max(games, 1), games)
    return found


def champions(at: Path) -> tuple[Pairings | None, int]:
    """The champions' pairings together, where every champion of the readings is measured,
    and how many are."""
    files = sorted(at.glob("champion-*.json"))
    found: Pairings = {}
    measured = 0
    for path in files:
        theirs = pairings(path)
        if theirs is None:
            continue
        measured += 1
        found.update(theirs)
    return (found if files and measured == len(files) else None), measured


def rate(found: Pairings) -> dict[str, float]:
    shares = [share for share, _ in found.values()]
    mean = sum(shares) / len(shares)
    variance = sum((share - mean) ** 2 for share in shares) / max(len(shares) - 1, 1)
    error = math.sqrt(variance / len(shares))
    # In Elo, a rate kept off 0 and 1 by a game in a thousand.
    kept = min(max(mean, 1e-3), 1 - 1e-3)
    return {
        "rate": mean,
        "error": error,
        "elo": ELO * math.log(kept / (1 - kept)),
        "elo_error": ELO * error / (kept * (1 - kept)),
        "pairings": len(shares),
        "games": sum(games for _, games in found.values()),
    }


def met(reading: dict[str, float], mark: str) -> bool:
    """Whether a reading meets a mark: reached at half, past by two errors."""
    if mark == "reached":
        return reading["rate"] >= 0.5
    return reading["rate"] - ERRORS * reading["error"] >= 0.5


def difference(ours: Pairings, theirs: Pairings) -> dict[str, float]:
    """Ours less theirs, each pairing on the same deals, over the pairings both played."""
    both = sorted(set(ours) & set(theirs))
    gaps = [ours[key][0] - theirs[key][0] for key in both]
    mean = sum(gaps) / len(gaps)
    variance = sum((gap - mean) ** 2 for gap in gaps) / max(len(gaps) - 1, 1)
    return {"difference": mean, "error": math.sqrt(variance / len(gaps)), "pairings": len(gaps)}


def readings(out: Path, point: int, kind: str = "") -> tuple[dict[str, Pairings], int]:
    """A point's readings of a kind: its first choices on the fixed deals, or `CONFIRM`'s or
    `SAMPLED`'s, which are of the marked opponents alone."""
    at = out / str(point) / kind if kind else out / str(point)
    found: dict[str, Pairings] = {}
    for name in ("pilots", "batch-seven", "student", *(() if kind else BESIDE)):
        measured = pairings(at / f"{name}.json")
        if measured:
            found[name] = measured
    together, measured = champions(at)
    if together:
        found["champions"] = together
    return found, measured


def report(out: Path, points: list[int], duels: int, other: Path | None = None) -> dict[str, Any]:
    told: dict[str, Any] = {
        "points": {},
        "marks": {},
        "not confirmed": [],
        "to confirm": [],
        "sampled": {},
        "losses to the point before": [],
    }
    before = None
    for point in points:
        found, measured = readings(out, point)
        confirming, _ = readings(out, point, CONFIRM)
        if found or measured:
            told["points"][str(point)] = {
                "duels": point * duels,
                "readings": {name: rate(value) for name, value in found.items()},
                "champions measured": measured,
            }
            if confirming:
                told["points"][str(point)][CONFIRM] = {
                    name: rate(value) for name, value in confirming.items()
                }
            back = told["points"][str(point)]["readings"].get("before")
            if back and back["rate"] + ERRORS * back["error"] < 0.5:
                told["losses to the point before"].append({"point": point, "before": before})
        drawn, _ = readings(out, point, SAMPLED)
        first = told["points"].get(str(point), {}).get("readings", {})
        if drawn:
            told["sampled"][str(point)] = {
                name: {
                    "first choice": first.get(name),
                    "sampled": rate(value),
                    "other side of half": None
                    if name not in first
                    else (first[name]["rate"] >= 0.5) != (rate(value)["rate"] >= 0.5),
                }
                for name, value in drawn.items()
            }
        before = point
    for name in MARKED:
        told["marks"][name] = {}
        for mark in MARKS:
            found = None
            for place, point in enumerate(points):
                at = told["points"].get(str(point), {})
                reading = at.get("readings", {}).get(name)
                if reading is None or not met(reading, mark):
                    continue
                entry = {
                    "after": (points[place - 1] if place else 0) * duels,
                    "by": point * duels,
                    "point": point,
                }
                check = at.get(CONFIRM, {}).get(name)
                if check is None:
                    # Met on the fixed deals, its confirming deals not yet measured.
                    found = {**entry, "confirmed": False}
                    if {"point": point, "opponent": name} not in told["to confirm"]:
                        told["to confirm"].append({"point": point, "opponent": name})
                    break
                if met(check, mark):
                    found = {**entry, "confirmed": True}
                    break
                told["not confirmed"].append({"opponent": name, "mark": mark, "point": point})
            told["marks"][name][mark] = found
    beside = {}
    for column, file in FOURTEEN_FILES.items():
        found = pairings(out / file)
        if found:
            beside[column] = rate(found)
    if beside:
        told[FOURTEEN_BESIDE] = beside
    known = {}
    if (out / KNOWN).is_file():
        known = json.loads((out / KNOWN).read_text(encoding="utf8"))["decks"]
    for column, file in FOURTEEN_FILES.items():
        for point in reversed(points):
            ours = pairings(out / str(point) / f"{column}.json")
            if ours:
                told.setdefault("by pairing", {})[column] = by_pairing(
                    point, ours, pairings(out / file), known
                )
                break
    for name in (NETWORK, GEN_1):
        fitted = cards(told.get("by pairing", {}), name)
        if fitted:
            told.setdefault("cards", {})[name] = fitted
    if other is not None:
        told["two runs"] = {}
        for point in points:
            ours = pairings(out / str(point) / "batch-seven.json")
            theirs = pairings(other / str(point) / "batch-seven.json")
            if ours and theirs:
                told["two runs"][str(point)] = difference(ours, theirs)
    return told


def seats(found: Pairings, decks: list[str]) -> dict[str, dict[str, float]]:
    """Each deck's share in the network's seat (the pairings it plays the deck in) and in the
    other's (those the other seat plays it in), each pairing alike, and their mean."""
    told = {}
    for deck in decks:
        own = [found[(deck, other)][0] for other in decks if (deck, other) in found]
        theirs = [found[(other, deck)][0] for other in decks if (other, deck) in found]
        if own and theirs:
            mine, others = sum(own) / len(own), sum(theirs) / len(theirs)
            told[deck] = {"own": mine, "other": others, "both": (mine + others) / 2}
    return told


def by_pairing(
    point: int, ours: Pairings, theirs: Pairings | None, known: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """A reading against `fourteen-decks` by pairing: the network's and batch seven's share of
    each pairing, by deck in each seat, and the share of each deck unknown to each network."""
    decks = list(dict.fromkeys(deck for pairing in ours for deck in pairing))
    found = {NETWORK: ours} | ({GEN_1: theirs} if theirs else {})
    return {
        "point": point,
        "decks": decks,
        "rates": {
            name: {
                f"{a} vs {b}": {"rate": share, "games": games}
                for (a, b), (share, games) in pairs.items()
            }
            for name, pairs in found.items()
        },
        "rate": {name: rate(pairs) for name, pairs in found.items()},
        "seats": {name: seats(pairs, decks) for name, pairs in found.items()},
        "unknown": {
            deck: {label: 1 - share for label, share in known[deck].items()}
            for deck in decks
            if deck in known
        },
    }


def cards(by: dict[str, dict[str, Any]], name: str) -> dict[str, Any] | None:
    """The fit of a network's readings by pairing (the module's docstring), where a deck's
    unknown share varies within some reading."""
    readings = []
    for column, found in by.items():
        seats = found["seats"].get(name, {})
        decks = [deck for deck in found["decks"] if deck in seats and deck in found["unknown"]]
        if decks:
            unknown = found["unknown"]
            x = [unknown[deck][FOURTEEN_DECKS] - unknown[deck][name] for deck in decks]
            y = [seats[deck]["both"] for deck in decks]
            readings.append((column, x, y, found["rate"][name]["error"]))

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    sxx = sum(sum((xi - mean(x)) ** 2 for xi in x) for _, x, _, _ in readings)
    if sxx == 0:
        return None
    sxy = sum(
        sum((xi - mean(x)) * (yi - mean(y)) for xi, yi in zip(x, y, strict=True))
        for _, x, y, _ in readings
    )
    slope = sxy / sxx
    residuals = [
        yi - mean(y) - slope * (xi - mean(x))
        for _, x, y, _ in readings
        for xi, yi in zip(x, y, strict=True)
    ]
    free = len(residuals) - len(readings) - 1
    scatter = math.sqrt(sum(r * r for r in residuals) / free) if free > 0 else float("nan")
    slope_error = scatter / math.sqrt(sxx)
    levels = {
        column: {
            "share": mean(y) - slope * mean(x),
            "error": math.hypot(error, mean(x) * slope_error),
            "unknown": mean(x),
            "reading error": error,
        }
        for column, x, y, error in readings
    }
    told: dict[str, Any] = {
        "slope": slope,
        "slope error": slope_error,
        "scatter": scatter,
        "decks": len(residuals),
        "at equal cards": levels,
    }
    if all(home in levels for home in HOMES):
        # The slope's error enters both homes' levels, each by its mean unknown share.
        first, second = (levels[column] for column in HOMES)
        unknown = (first["unknown"] + second["unknown"]) / 2
        told["both homes"] = {
            "share": (first["share"] + second["share"]) / 2,
            "error": math.hypot(
                math.hypot(first["reading error"], second["reading error"]) / 2,
                unknown * slope_error,
            ),
        }
    return told


def pairing_lines(column: str, found: dict[str, Any]) -> list[str]:
    """A reading by pairing: a table of the pairings for each network, then one by deck."""
    decks = found["decks"]
    games = max(cell["games"] for cell in found["rates"][NETWORK].values())
    width = max(len(deck) for deck in decks) + 2
    if len(decks) > TABLED:
        return [
            "",
            (
                f"By pairing, `{column}` at {found['point']} ({NAMES[column]}): {len(decks)}"
                " decks, told by the fit below (each deck in OUT/report.json)"
            ),
        ]
    lines = [
        "",
        f"By pairing, `{column}` at {found['point']} ({NAMES[column]}): the share %, the",
        (
            f"network's deck in rows and fourteen-decks' in columns; a pairing {games} games,"
            f" ± about {100 * math.sqrt(0.25 / games):.1f}"
        ),
    ]
    for name, cells in found["rates"].items():
        lines += [f"  {name}", f"  {'':>{width}}" + "".join(f"{deck:>{width}}" for deck in decks)]
        for row in decks:
            shares = [cells.get(f"{row} vs {deck}") for deck in decks]
            lines.append(
                f"  {row:>{width}}"
                + "".join(
                    f"{100 * cell['rate']:>{width}.1f}" if cell else f"{'-':>{width}}"
                    for cell in shares
                )
            )
    names = list(found["seats"])
    knowers = list(next(iter(found["unknown"].values()), {}))
    lines += [
        "  By deck: the share % in its own seat, in the other's and in both, where its strength",
        "  cancels" + ("; the share % of its copies unknown to each network" if knowers else ""),
        f"  {'':>{width}}"
        + "".join(f"{name:>18}" for name in names)
        + (f"  {'unknown to':<{sum(len(label) + 2 for label in knowers)}}" if knowers else ""),
        f"  {'':>{width}}"
        + "".join(f"{seat:>6}" for _ in names for seat in SEATS)
        + ("  " + "".join(f"{label:>{len(label) + 2}}" for label in knowers) if knowers else ""),
    ]
    for deck in decks:
        line = f"  {deck:>{width}}"
        for name in names:
            seat = found["seats"][name].get(deck)
            line += "".join(f"{100 * seat[part]:>6.1f}" for part in SEATS) if seat else f"{'-':>18}"
        if knowers:
            unknown = found["unknown"].get(deck)
            line += "  " + "".join(
                f"{100 * unknown[label]:>{len(label) + 2}.1f}"
                if unknown
                else f"{'-':>{len(label) + 2}}"
                for label in knowers
            )
        lines.append(line)
    return lines


def percent(reading: dict[str, float] | None) -> str:
    if reading is None:
        return "-"
    return f"{100 * reading['rate']:.1f} ± {100 * reading['error']:.1f}"


def elo(reading: dict[str, float] | None) -> str:
    if reading is None:
        return "-"
    return f"{reading['elo']:+.0f} ± {reading['elo_error']:.0f}"


def millions(value: int) -> str:
    return f"{value / 1e6:.2f}M"


def shown(told: dict[str, Any]) -> str:
    lines = ["The network's share of the games, % ± standard error, each pairing alike", ""]
    columns = [*MARKED, *BESIDE]
    wide = max(14, *(len(name) for name in columns))
    head = f"{'point':>7} {'duels':>8}  " + "  ".join(f"{name:>{wide}}" for name in columns)
    lines += [head, "-" * len(head)]
    for point, found in told["points"].items():
        readings = found["readings"]
        cells = [percent(readings.get(name)) for name in columns]
        lines.append(
            f"{point:>7} {millions(found['duels']):>8}  "
            + "  ".join(f"{cell:>{wide}}" for cell in cells)
        )
        total = found["champions measured"]
        if "champions" not in readings and total:
            lines.append(f"{'':>17}champions: {total} measured, not all yet")
    lines += ["", "In Elo, ± standard error"]
    lines += [head, "-" * len(head)]
    for point, found in told["points"].items():
        readings = found["readings"]
        lines.append(
            f"{point:>7} {millions(found['duels']):>8}  "
            + "  ".join(f"{elo(readings.get(name)):>{wide}}" for name in columns)
        )
    if FOURTEEN_BESIDE in told:
        lines.append("")
        for column, found in told[FOURTEEN_BESIDE].items():
            lines.append(
                f"Batch seven against fourteen-decks on the same deals as `{column}`: "
                f"{percent(found)} (in Elo {elo(found)})"
            )
    for column, found in told.get("by pairing", {}).items():
        lines += pairing_lines(column, found)
    if "cards" in told:
        lines += [
            "",
            "The cards each side knows, over the readings by pairing: a deck's share in both seats",
            "against the share of its copies unknown to fourteen-decks less that unknown to the",
            "network, and each reading's share at equal cards, %",
        ]
        for name, fitted in told["cards"].items():
            levels = ", ".join(
                f"`{column}` {100 * level['share']:.1f} ± {100 * level['error']:.1f}"
                for column, level in fitted["at equal cards"].items()
            )
            homes = fitted.get("both homes")
            lines += [
                (
                    f"  {name}: {fitted['slope']:+.2f} ± {fitted['slope error']:.2f} a point of"
                    f" share unknown ({fitted['decks']} decks, a deck's scatter"
                    f" {100 * fitted['scatter']:.1f})"
                ),
                f"    at equal cards: {levels}"
                + (
                    f"; both homes {100 * homes['share']:.1f} ± {100 * homes['error']:.1f}"
                    if homes
                    else ""
                ),
            ]
    lines += ["", "Marks (the duels to them lie between the two told):"]
    for name, marks in told["marks"].items():
        parts = []
        for mark in MARKS:
            value = marks[mark]
            if value is None:
                parts.append(f"{mark} not yet")
                continue
            parts.append(
                f"{mark} at {value['point']} ({millions(value['after'])} to "
                f"{millions(value['by'])} duels)"
                + ("" if value["confirmed"] else ", to confirm on the second deals")
            )
        lines.append(f"  {NAMES[name]}: " + "; ".join(parts))
    for missed in told["not confirmed"]:
        lines.append(
            f"  {NAMES[missed['opponent']]}: {missed['mark']} at {missed['point']} on the fixed "
            "deals, not on the second"
        )
    for loss in told["losses to the point before"]:
        lines.append(
            f"  The point {loss['point']} loses to {loss['before']} by two standard errors"
        )
    if told["sampled"]:
        lines += [
            "",
            (
                "Drawn answers (the network and the networks against it drawing; the pilots as "
                "they are), beside the first choice's"
            ),
        ]
        for point, found in told["sampled"].items():
            cells = []
            for name in MARKED:
                if name not in found:
                    continue
                pair = found[name]
                side = " (other side of half)" if pair["other side of half"] else ""
                cells.append(
                    f"{NAMES[name]} {percent(pair['sampled'])} against "
                    f"{percent(pair['first choice'])}{side}"
                )
            lines.append(f"  {point:>7}: " + "; ".join(cells))
    if "two runs" in told:
        lines += [
            "",
            "Two runs, against batch seven: this run's rate less the other's, paired by deal",
        ]
        for point, found in told["two runs"].items():
            lines.append(
                f"  {point:>7}: {100 * found['difference']:+.1f} ± {100 * found['error']:.1f} points"
                f" ({found['pairings']} pairings)"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--points", type=int, nargs="+", required=True)
    parser.add_argument("--duels", type=int, default=520)
    parser.add_argument("--other", type=Path)
    parser.add_argument("--output", type=Path)
    asked = parser.add_mutually_exclusive_group()
    asked.add_argument(
        "--to-confirm",
        action="store_true",
        help="the points and opponents whose marks wait on the second deals, one a line",
    )
    asked.add_argument(
        "--marked", action="store_true", help="the points of the confirmed marks, one a line"
    )
    args = parser.parse_args()
    told = report(args.out, sorted(args.points), args.duels, args.other)
    if args.to_confirm:
        for waiting in told["to confirm"]:
            print(waiting["point"], waiting["opponent"])
        return
    if args.marked:
        points = {
            value["point"]
            for marks in told["marks"].values()
            for value in marks.values()
            if value is not None and value["confirmed"]
        }
        for point in sorted(points):
            print(point)
        return
    if args.output:
        args.output.write_text(json.dumps(told, indent=2) + "\n", encoding="utf8")
    print(shown(told))


if __name__ == "__main__":
    main()

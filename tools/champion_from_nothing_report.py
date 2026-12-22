"""Champions from nothing on the tournament lists of 2010-11, read
(experiments/2026-12-22-champion-from-nothing.md).

    uv run python tools/champion_from_nothing_report.py training RUN --output TRAINING.json
    uv run python tools/champion_from_nothing_report.py report OUT --common tl-00151 \\
        --rare tl-25772 --kinds data/deck-clusters/tournament-lists-2011.json [--output REPORT.json]

`training`: how the duels of a champion went as it was trained, from the rows of its ring's runs
(RUN/r*/metrics.jsonl): over each WINDOW of the learner's updates, the share of its duels that
its deck won, against the latest network in the other seat and against its past selves.

`report`: what experiments/commands/champion-from-nothing.sh measured in OUT, a folder a deck,
OUT/DECK/NETWORK/POINT/OPPONENT.json: NETWORK after POINT updates playing DECK against each of
the lists, which OPPONENT plays. NETWORK is a champion from nothing (`nothing-SEED`), one
continued from the network of every list (`continued-SEED`, its points counted from there), that
network (`taken`), or one of the other networks of every list (OTHERS). Beside them `other-seat`,
the recipe's network at 32,000 updates playing DECK and NETWORK the lists, and `itself-drawn`,
`taken` in both seats, drawing its answers as in training.

A rate is DECK's share of the games, a draw a half, in points of a hundred; three opponents are
read as one, their mean list by list. A difference of two networks is told list by list on the
same deals: the mean over the lists, its error their spread about it over the square root of
their number. The readings take each list alike; beside them each kind of deck has the share it
has of the champion's duels (tools/deck_clusters.py, `roots`).

The error of a reading is that of its games with the spread of the runs it compares, each in
points a run and never under FLOOR: the champions' from their pairs of seeds at the reading's
points, over the decks; that of the networks of every list from OTHERS at the point, with the
deck. A spread is of the rates as measured, so it holds a little of their games' error twice.

The readings, fixed before the runs:

1. What many decks at once cost: champion less `taken` at END, for each deck. Over by ERRORS
   errors, both seeds over: so much. Otherwise not told apart, at most ERRORS errors above.
2. Whether champions pay, by the common deck: over `taken` at LAST by ERRORS errors at EARLY, or
   by more than MARGIN points at END. With it the update at which they pass it, against the third
   opponent, on the doublings between two points.
3. How far apart two champions land, and how many a side would tell a lever.
4. Whether a champion outgrows its opponents: its network's share playing the lists, less
   `taken`'s, at END. Under by ERRORS errors: it does.
5. Where a champion should begin: the continued at CONTINUED_END less those from nothing at END,
   the decks alike. Under by ERRORS errors: from nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import weights
from from_nothing_report import pairings

THIRD = "recipe-32000"
OPPONENTS = ("batch-seven", "student", THIRD)
NAMES = {"batch-seven": "batch seven", "student": "gen 2", THIRD: "the recipe"}
TAKEN = "taken"
OTHERS = ("seed-b", "both-dials", "entropy", "rows", "attention")
WAYS = ("nothing", "continued")
POINTS = (500, 1000, 1500, 2000, 3000, 4000)
CONTINUED_POINTS = (500, 1000)
TAKEN_POINTS = (*POINTS, 8000, 16000)
EARLY, END, CONTINUED_END, LAST = 1500, 4000, 1000, 16000
WINDOW = 500
ERRORS = 2.0
FLOOR = 0.5
MARGIN = 6.0
# The levers a number of champions a side is told for, in points.
LEVERS = (1.0, 2.0)
Shares = dict[str, float]


def shares(path: Path) -> Shares | None:
    """The deck's share of its games against each list, in points; none where not measured."""
    found = pairings(path)
    return None if not found else {other: 100 * won for (_, other), (won, _) in found.items()}


def mean_of(readings: list[Shares]) -> Shares:
    """Readings on the same lists as one, each alike."""
    lists = readings[0]
    if any(set(one) != set(lists) for one in readings):
        raise SystemExit("readings of different lists cannot be read as one")
    return {other: sum(one[other] for one in readings) / len(readings) for other in lists}


def less(ours: Shares, theirs: Shares) -> Shares:
    if set(ours) != set(theirs):
        raise SystemExit("readings of different lists cannot be compared")
    return {other: ours[other] - theirs[other] for other in ours}


def over_lists(values: Shares, by: Shares | None = None) -> tuple[float, float]:
    """The mean of ``values`` over the lists, each alike or by its weight, and its error."""
    weight = by or dict.fromkeys(values, 1.0)
    whole = sum(weight[other] for other in values)
    mean = sum(weight[other] * value for other, value in values.items()) / whole
    count = len(values)
    squares = sum((weight[other] / whole * (value - mean)) ** 2 for other, value in values.items())
    return mean, math.sqrt(squares * count / max(count - 1, 1))


def spread(groups: list[list[float]]) -> float:
    """How far apart runs made alike land, in points a run: the groups' rates about their own
    means, pooled; FLOOR at least, and where no group holds two."""
    free = sum(len(group) - 1 for group in groups if group)
    if free < 1:
        return FLOOR
    squares = sum(sum((rate - sum(g) / len(g)) ** 2 for rate in g) for g in groups if g)
    return max(FLOOR, math.sqrt(squares / free))


class Deck:
    """What is measured of one deck."""

    def __init__(self, folder: Path, by: Shares) -> None:
        self.folder = folder
        self.name = folder.name
        self.by = by

    def runs(self, way: str) -> list[str]:
        """The champions of a way that are measured, by seed."""
        return sorted(path.name for path in self.folder.glob(f"{way}-*") if path.is_dir())

    def against(self, network: str, point: int, opponent: str) -> Shares | None:
        return shares(self.folder / network / str(point) / f"{opponent}.json")

    def alike(self, network: str, point: int) -> Shares | None:
        """The three opponents as one; none until all are measured."""
        found = [self.against(network, point, opponent) for opponent in OPPONENTS]
        kept = [one for one in found if one]
        return mean_of(kept) if len(kept) == len(OPPONENTS) else None

    def playing_the_lists(self, network: str, point: int) -> Shares | None:
        """The network's share where it plays each list against the deck."""
        theirs = self.against(network, point, "other-seat")
        return None if theirs is None else {other: 100 - won for other, won in theirs.items()}

    def champions(self, way: str, point: int, reading: str = "alike") -> dict[str, Shares]:
        """Each champion of a way at a point: the three opponents alike, one of them by name, or
        its network playing the lists (`other-seat`)."""
        found = {}
        for run in self.runs(way):
            if reading == "alike":
                read = self.alike(run, point)
            elif reading == "other-seat":
                read = self.playing_the_lists(run, point)
            else:
                read = self.against(run, point, reading)
            if read:
                found[run] = read
        return found

    def every_list(self, point: int) -> list[Shares]:
        """The other networks of every list at a point, those measured."""
        return [read for name in OTHERS if (read := self.alike(name, point))]


def rates(readings: list[Shares]) -> list[float]:
    return [over_lists(read)[0] for read in readings]


def compared(ours: list[Shares], theirs: list[Shares], runs: float) -> dict[str, float]:
    """The mean of ours less the mean of theirs, its games' error and that with the runs'."""
    mean, games = over_lists(less(mean_of(ours), mean_of(theirs)))
    return {"difference": mean, "games": games, "error": math.hypot(games, runs)}


def of_runs(champions: float, count: int, others: float = 0.0, of: int = 1) -> float:
    """The runs' part of a difference's error: ``count`` champions' mean less ``of`` others'."""
    return math.sqrt(champions**2 / count + others**2 / of)


def passes(course: list[tuple[int, float]], end: float) -> float | None:
    """The update at which a course of rates passes ``end``, on the doublings between the point
    before and the first above it; that point where it is the first; none where it does not."""
    before = None
    for point, rate in course:
        if rate > end:
            if before is None:
                return float(point)
            start, low = before
            return start * (point / start) ** ((end - low) / (rate - low))
        before = (point, rate)
    return None


def a_side(run: float, lever: float) -> int:
    """How many champions a side tell a lever of so many points by ERRORS errors."""
    return math.ceil(2 * (ERRORS * run / lever) ** 2 - 1e-9)


def readings(decks: list[Deck], common: str) -> dict[str, Any]:
    told: dict[str, Any] = {"champions": {}, "every list": {}}

    def pairs(way: str, point: int, reading: str = "alike") -> list[list[float]]:
        return [rates(list(deck.champions(way, point, reading).values())) for deck in decks]

    for way, points in (("nothing", (EARLY, END)), ("continued", (CONTINUED_END,))):
        for point in points:
            told["champions"][f"{way} {point}"] = spread(pairs(way, point))
    told["champions"]["other seat"] = spread(pairs("nothing", END, "other-seat"))
    for deck in decks:
        told["every list"][deck.name] = {
            point: spread([rates(deck.every_list(point))]) for point in (END, LAST)
        }
    for deck in decks:
        name = deck.name
        lists_apart = told["every list"][name]
        # 1. What many decks at once cost.
        ours, taken = deck.champions("nothing", END), deck.alike(TAKEN, END)
        if ours and taken:
            runs = of_runs(told["champions"][f"nothing {END}"], len(ours), lists_apart[END])
            found = compared(list(ours.values()), [taken], runs)
            found["by its duels"] = over_lists(less(mean_of(list(ours.values())), taken), deck.by)[
                0
            ]
            found["seeds"] = {run: over_lists(less(read, taken))[0] for run, read in ours.items()}
            found["over"] = (
                len(ours) > 1
                and found["difference"] >= ERRORS * found["error"]
                and min(found["seeds"].values()) > 0
            )
            found["course"] = {
                point: over_lists(less(mean_of(list(at.values())), theirs))
                for point in POINTS
                if (at := deck.champions("nothing", point, THIRD))
                and (theirs := deck.against(TAKEN, point, THIRD))
            }
            others = deck.every_list(END)
            if others:
                all_of = [taken, *others]
                runs = of_runs(
                    told["champions"][f"nothing {END}"], len(ours), lists_apart[END], len(all_of)
                )
                found["less all"] = compared(list(ours.values()), all_of, runs)
                found["less all"]["networks"] = len(all_of)
            told.setdefault("cost", {})[name] = found
        # 2. Whether champions pay; the rare deck's told beside.
        last = deck.alike(TAKEN, LAST)
        if last:
            found = {}
            for point in (EARLY, END):
                at = deck.champions("nothing", point)
                if at:
                    runs = of_runs(
                        told["champions"][f"nothing {point}"], len(at), lists_apart[LAST]
                    )
                    found[point] = compared(list(at.values()), [last], runs)
                    found[point]["runs"] = len(at)
            end = deck.against(TAKEN, LAST, THIRD)
            if end:
                course = [
                    (point, over_lists(mean_of(list(at.values())))[0])
                    for point in POINTS
                    if (at := deck.champions("nothing", point, THIRD))
                ]
                found["passes"] = passes(course, over_lists(end)[0]) if course else None
                found["to"] = max((point for point, _ in course), default=None)
            if EARLY in found and END in found:
                early, late = found[EARLY], found[END]
                found["pay"] = {
                    "early": early["difference"] >= ERRORS * early["error"],
                    "late": late["difference"] > MARGIN,
                }
            told.setdefault("pay", {})[name] = found
        # 3. How far apart two champions land.
        for way, point in (("nothing", END), ("continued", CONTINUED_END)):
            both = list(deck.champions(way, point).values())
            if len(both) == 2:
                mean, error = over_lists(less(both[1], both[0]))
                told.setdefault("apart", {}).setdefault(name, {})[way] = {
                    "difference": mean,
                    "games": error,
                }
        # 4. Whether a champion outgrows its opponents.
        ours, taken = (
            deck.champions("nothing", END, "other-seat"),
            deck.playing_the_lists(TAKEN, END),
        )
        if ours and taken:
            runs = of_runs(told["champions"]["other seat"], len(ours), lists_apart[END])
            found = compared(list(ours.values()), [taken], runs)
            found["under"] = len(ours) > 1 and found["difference"] <= -ERRORS * found["error"]
            told.setdefault("outgrows", {})[name] = found
    told["champions a side"] = {
        lever: a_side(told["champions"][f"nothing {END}"], lever) for lever in LEVERS
    }
    # 5. Where a champion should begin, the decks alike.
    each = {}
    for deck in decks:
        begun, nothing = (
            list(deck.champions(way, point).values())
            for way, point in (("continued", CONTINUED_END), ("nothing", END))
        )
        if begun and nothing:
            runs = math.hypot(
                of_runs(told["champions"][f"continued {CONTINUED_END}"], len(begun)),
                of_runs(told["champions"][f"nothing {END}"], len(nothing)),
            )
            each[deck.name] = compared(begun, nothing, runs)
    if each:
        count = len(each)
        told["begin"] = {
            "decks": each,
            "difference": sum(found["difference"] for found in each.values()) / count,
            "games": math.sqrt(sum(found["games"] ** 2 for found in each.values())) / count,
            "error": math.sqrt(sum(found["error"] ** 2 for found in each.values())) / count,
        }
    told["common"] = common
    return told


def table(deck: Deck, lists: int, kind: int) -> list[str]:
    """The deck's rates, a line for each network and point."""
    lines = [
        "",
        f"{deck.name}, one of {kind} of its kind: its share of its games against the {lists} lists,",
        "each list alike; in brackets each kind by its share of the champion's duels.",
        (
            f"  {'network':16}{'updates':>8}"
            + "".join(f"{NAMES[opponent]:>16}" for opponent in OPPONENTS)
            + f"{'the three':>16}{'other seat':>12}"
        ),
    ]
    rows = [(run, point) for run in deck.runs("nothing") for point in POINTS]
    rows += [(run, point) for run in deck.runs("continued") for point in CONTINUED_POINTS]
    rows += [(TAKEN, point) for point in TAKEN_POINTS]
    rows += [(name, point) for name in OTHERS for point in (END, LAST)]
    for network, point in rows:
        reads = [deck.against(network, point, opponent) for opponent in OPPONENTS]
        reads.append(deck.alike(network, point))
        lists_seat = deck.playing_the_lists(network, point)
        if not any(reads) and not lists_seat:
            continue
        cells = [
            f"{over_lists(read)[0]:.1f} ({over_lists(read, deck.by)[0]:.1f})" if read else "-"
            for read in reads
        ]
        seat = f"{over_lists(lists_seat)[0]:.1f}" if lists_seat else "-"
        lines.append(
            f"  {network:16}{point:>8,}" + "".join(f"{cell:>16}" for cell in cells) + f"{seat:>12}"
        )
    return lines


def trained(deck: Deck) -> list[str]:
    """How each champion's duels went in training, beside the network of every list in both
    seats."""
    lines = []
    drawn = deck.against(TAKEN, LAST, "itself-drawn")
    for way in WAYS:
        for run in deck.runs(way):
            path = deck.folder / run / "training.json"
            if not path.is_file():
                continue
            windows = json.loads(path.read_text(encoding="utf8"))["windows"]
            told = [f"{100 * window['won']:.1f}" for window in windows]
            lines.append(f"  {deck.name} {run}: {', '.join(told)}")
            past = [
                f"{100 * window['past won']:.1f}" for window in windows if window.get("past duels")
            ]
            if past:
                lines.append(f"    against its past selves: {', '.join(past)}")
    if lines and drawn:
        lines.append(
            f"  {deck.name} with `{TAKEN}` at {LAST:,} in both seats, drawing its answers:"
            f" {over_lists(drawn, deck.by)[0]:.1f} by the same shares"
        )
    return lines


# Told where a reading has nothing to read yet.
NOT_YET = "  not measured yet"


def signed(found: dict[str, float]) -> str:
    return f"{found['difference']:+.2f} ± {found['error']:.2f} (its games ± {found['games']:.2f})"


def lines_of(told: dict[str, Any], decks: list[Deck], common: str, rare: str) -> list[str]:
    called = {common: "the common deck", rare: "the rare deck"}
    lines = ["", "The readings, in points; an error with the spread of runs."]
    lines.append("")
    lines.append(f"1. What many decks at once cost: champion less `{TAKEN}`, both at {END:,}.")
    for name, found in told.get("cost", {}).items():
        seeds = ", ".join(f"{value:+.2f}" for value in found["seeds"].values())
        if len(found["seeds"]) < 2:
            verdict = "one champion alone, no verdict"
        elif found["over"]:
            verdict = "OVER: learning every list at once costs this deck so much"
        else:
            most = found["difference"] + ERRORS * found["error"]
            verdict = f"NOT TOLD APART: it is at most {most:+.1f}"
        lines.append(f"  {name}, {called.get(name, 'a deck')}: {signed(found)}; {verdict}")
        lines.append(f"    by seed {seeds}; by its duels' shares {found['by its duels']:+.2f}")
        course = ", ".join(
            f"{point:,} {mean:+.2f} ± {error:.2f}"
            for point, (mean, error) in found["course"].items()
        )
        lines.append(f"    its course, against the recipe's alone, its games' errors: {course}")
        if "less all" in found:
            lines.append(
                f"    less the {found['less all']['networks']} networks of every list:"
                f" {signed(found['less all'])}"
            )
    if not told.get("cost"):
        lines.append(NOT_YET)
    lines += ["", f"2. Whether champions pay: champion less `{TAKEN}` at {LAST:,}."]
    if not any(EARLY in found or END in found for found in told.get("pay", {}).values()):
        lines.append(NOT_YET)
    for name, found in told.get("pay", {}).items():
        for point in (EARLY, END):
            if point in found:
                lines.append(
                    f"  {name}, {called.get(name, 'a deck')}, at {point:,}: {signed(found[point])}"
                )
        if found.get("passes"):
            lines.append(
                f"    it passes it at some {found['passes']:,.0f} updates, against the recipe's:"
                f" {LAST / found['passes']:.1f} champions for that network's duels"
            )
        elif found.get("to"):
            lines.append(f"    it does not pass it by {found['to']:,} updates")
        if name == common and "pay" in found and found[END]["runs"] > 1:
            pay = found["pay"]
            how = [
                f"over at {EARLY:,} by {ERRORS:g} errors" if pay["early"] else "",
                f"over at {END:,} by more than {MARGIN:g} points" if pay["late"] else "",
            ]
            lines.append(
                f"    THEY PAY: {' and '.join(filter(None, how))}"
                if any(pay.values())
                else "    THEY DO NOT PAY: neither mark is met"
            )
    lines += ["", "3. How far apart two champions land."]
    for name, ways in told.get("apart", {}).items():
        for way, found in ways.items():
            end = END if way == "nothing" else CONTINUED_END
            lines.append(
                f"  {name}, {way}, at {end:,}: {found['difference']:+.2f} ± {found['games']:.2f}"
            )
    if told.get("apart"):
        many = ", ".join(
            f"{count} a side for {lever:g}" for lever, count in told["champions a side"].items()
        )
        lines.append(
            f"  a champion lies {told['champions'][f'nothing {END}']:.2f} points about the mean of"
            f" its kind ({FLOOR:g} at least); to tell a lever, in points: {many}"
        )
    else:
        lines.append(NOT_YET)
    for deck in decks:
        apart = [
            f"{told['every list'][deck.name][point]:.2f} at {point:,}"
            for point in (END, LAST)
            if len(deck.every_list(point)) > 1
        ]
        if apart:
            lines.append(f"  networks of every list with {deck.name}: {', '.join(apart)}")
    lines += [
        "",
        f"4. Whether a champion outgrows its opponents: its play of the lists at {END:,}.",
    ]
    if not told.get("outgrows"):
        lines.append(NOT_YET)
    for name, found in told.get("outgrows", {}).items():
        verdict = "UNDER: it does" if found["under"] else "not under by two errors"
        lines.append(f"  {name}, less `{TAKEN}`'s: {signed(found)}; {verdict}")
    shown = [line for deck in decks for line in trained(deck)]
    if shown:
        lines.append(f"  its deck's share of its duels in training, each {WINDOW} updates:")
        lines += [f"  {line}" for line in shown]
    lines += [
        "",
        f"5. Where a champion should begin: continued for {CONTINUED_END:,} less nothing.",
    ]
    if "begin" in told:
        found = told["begin"]
        for name, one in found["decks"].items():
            lines.append(f"  {name}: {signed(one)}")
        if len(found["decks"]) == 2:
            under = found["difference"] <= -ERRORS * found["error"]
            verdict = (
                "UNDER: from nothing"
                if under
                else "NOT UNDER: beginning from the network of every list comes up for a decision"
            )
            lines.append(f"  the decks alike: {signed(found)}; {verdict}")
    else:
        lines.append(NOT_YET)
    return lines


def training(run: Path) -> dict[str, Any]:
    """The share of a champion's duels its deck won over each WINDOW of the learner's updates."""
    rings = sorted(run.glob("r*/metrics.jsonl"))
    if not rings:
        raise SystemExit(f"no run of a ring in {run}")
    sums: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for path in rings:
        # A run gone on from its last checkpoint tells the updates after it again: the last counts.
        rows = {}
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            rows[int(row["training_schedule_update"])] = row
        for index, row in rows.items():
            window = sums[index * len(rings) // WINDOW]
            for other, name in (("self", ""), ("checkpoint", "past ")):
                duels = row.get("other_seat_duels", {}).get(other, 0.0)
                window[f"{name}duels"] += duels
                window[f"{name}wins"] += duels * row.get("other_seat_win_rate", {}).get(other, 0.0)
    windows = []
    for place in sorted(sums):
        found = sums[place]
        window = {"updates": (place + 1) * WINDOW}
        for name in ("", "past "):
            if found[f"{name}duels"]:
                window[f"{name}duels"] = found[f"{name}duels"]
                window[f"{name}won"] = found[f"{name}wins"] / found[f"{name}duels"]
        windows.append(window)
    return {"run": run.name, "windows": windows}


def report(out: Path, kinds: dict[str, Any], common: str, rare: str) -> tuple[dict[str, Any], str]:
    decks = []
    lines = []
    for name in (common, rare):
        if not (out / name).is_dir():
            continue
        by = {pair.split(">")[1]: weight for pair, weight in weights(kinds, name, "roots").items()}
        deck = Deck(out / name, by)
        decks.append(deck)
        clusters = kinds["clusters"]
        kind = sum(cluster == clusters[name] for cluster in clusters.values())
        lines += table(deck, len(clusters), kind)
    if not decks:
        raise SystemExit(f"nothing is measured of {common} or {rare} in {out}")
    told = readings(decks, common)
    lines += lines_of(told, decks, common, rare)
    return told, "\n".join(lines).lstrip("\n") + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    duels = commands.add_parser("training")
    duels.add_argument("run", type=Path)
    duels.add_argument("--output", type=Path, required=True)
    reading = commands.add_parser("report")
    reading.add_argument("out", type=Path)
    reading.add_argument("--kinds", type=Path, required=True)
    reading.add_argument("--common", required=True)
    reading.add_argument("--rare", required=True)
    reading.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "training":
        args.output.write_text(json.dumps(training(args.run), indent=1) + "\n", encoding="utf8")
        return
    kinds = json.loads(args.kinds.read_text(encoding="utf8"))
    told, text = report(args.out, kinds, args.common, args.rare)
    print(text, end="")
    if args.output:
        args.output.write_text(json.dumps(told, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

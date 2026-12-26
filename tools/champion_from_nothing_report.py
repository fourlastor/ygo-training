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
network (`taken`), one of the other networks of every list (OTHERS), or the recipe's at 32,000 updates
itself (FURTHER), against the two others alone. Beside them `other-seat`,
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

Told beside them without a mark, noted before any champion was made:

6. How fast a champion passes `taken` at LAST, against the third opponent: in updates and in
   duels, each seed's own; and what a champion so long for each kind of deck would cost.
7. How far it gets: less `taken` at LAST at each of its points, against the third opponent; and in
   how many seats each of them held a deck of its kind.
8. What the search finds in it. Each network searched with the deck on the same deals, a game a
   list, the third opponent in the other seat (tools/network_search.py, `search.json` beside its
   measures): what it wins at its first choice and searched, the lead of the answers the search
   took, judged in fresh worlds, and its large mistakes, those judged LARGE points or more behind.
   And whose mistakes they are (tools/every_answer.py mistakes, `asked.json` beside): at the large
   mistakes of one, how often another network plays the same answer, the search's or a third. The
   first champions at LONGER too, beside the same champion at END (added on 2026-12-23, the common
   deck's searched at END and the rare one's not yet).
9. The common deck and the rare one: the rare deck's gain less the common deck's.
10. Whether it is still rising at END: its gain at each doubling of its updates, beside `taken`'s.
11. Whether two seeds learn the same play: how often the two champions of a deck make the same first
   choice at the decisions of `taken`'s search (`asked.json`), all of them and its large mistakes,
   beside a champion and `taken`. Noted on 2026-12-23, before a champion was measured.
13. Which deck leaves the search more to find, whoever plays it: what 8 tells, the rare deck's less
   the common one's, for `taken` and for the champions, with the decisions searched a game and the
   lead judged a hundred of them. Noted on 2026-12-23, before the rare deck was searched.

And one with a mark, fixed on 2026-12-23 before a champion went on past END:

12. Whether a champion gone on goes past the network of every list or levels off with it: at each of
   LONGER, less `taken` at LAST. Over by ERRORS errors: past it. By more than MARGINS: champions so
   long pay, by the rule of reading 2. A champion alone is taken to lie no closer about than a
   network of every list does with the deck. Told with it: its lead after as many duels, at END and
   at LONGER; its play of the lists there; and the network of every list further on, by the two
   opponents it is not.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_clusters import weights
from every_answer import clustered
from from_nothing_report import pairings
from network_search import centre_and_error, judged_leads

THIRD = "recipe-32000"
OPPONENTS = ("batch-seven", "student", THIRD)
NAMES = {"batch-seven": "batch seven", "student": "gen 2", THIRD: "the recipe"}
TAKEN = "taken"
OTHERS = ("seed-b", "both-dials", "entropy", "rows", "attention")
WAYS = ("nothing", "continued")
POINTS = (500, 1000, 1500, 2000, 3000, 4000)
CONTINUED_POINTS = (500, 1000)
EARLY, END, CONTINUED_END, LAST = 1500, 4000, 1000, 16000
# Where a champion gone on past END is read, and every point it and `taken` are measured at.
LONGER = (8000, 16000)
ALL_POINTS = (*POINTS, 6000, 8000, 12000, 16000)
# The network of every list further on: the recipe's own at 32,000, the run of `entropy` gone on.
FURTHER = ("recipe", 32000)
FURTHER_FROM = ("entropy", LAST)
WINDOW = 500
ERRORS = 2.0
FLOOR = 0.5
MARGIN = 6.0
# As MARGIN at END, for champions gone on: what `taken` would gain, at the pace of its last doubling,
# in the duels of one so long for each of the eleven common kinds.
MARGINS = {8000: 10.0, 16000: 14.0}
# The levers a number of champions a side is told for, in points.
LEVERS = (1.0, 2.0)
# The duels of an update, and the updates an hour a ring of four makes of its learner's on the CUDA
# machine (experiments/commands/ring-timing.sh).
DUELS = 520
AN_HOUR = 897
# The points a search's answer is judged ahead by, in fresh worlds, at a large mistake.
LARGE = 10.0
# The share of a search's decisions where its network, asked again, may play another answer than it
# searched from, and the positions still be the search's.
APART = 0.005
# What is told of a search, game by game: a share of games in points, or a count.
OF_A_SEARCH = {
    "won": "won",
    "searched": "searched",
    "gain": "the gain",
    "lead": "lead judged",
    "large": "large mistakes",
    "main": "Main Phase",
    "windows": "chain windows",
    "passed": "pass, activate",
    "asked": "decisions",
}
IN_POINTS = ("won", "searched", "gain", "lead", "asked")
# What is told of the two decks' searches, side by side.
OF_A_DECK = ("won", "gain", "lead", "large", "asked", "each")
# A champion asked at a search's decisions: how it began, its seed, and its updates where not its end.
ASKED = re.compile(r"(nothing|continued)-(\d+)(?:-(\d+))?")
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


def gone_on(
    deck: Deck, champions: dict[str, float], others: dict[int, float]
) -> dict[str, Any] | None:
    """The champions from nothing gone on past END (reading 12), less `taken`'s end at each of
    LONGER; none where none has. CHAMPIONS and OTHERS: how far apart champions land, and networks
    of every list with the deck."""
    end = deck.alike(TAKEN, LAST)
    runs = [run for run in deck.runs("nothing") if any(deck.alike(run, at) for at in LONGER)]
    if not runs or not end:
        return None
    two = [opponent for opponent in OPPONENTS if opponent != THIRD]

    def by_two(network: str, point: int) -> Shares | None:
        found = [read for one in two if (read := deck.against(network, point, one))]
        return mean_of(found) if len(found) == len(two) else None

    further, before = by_two(*FURTHER), by_two(*FURTHER_FROM)
    told: dict[str, Any] = {"end": {}, "lead": {}, "lists": {}, "less further": {}}
    if further and before:
        told["further"] = over_lists(less(further, before))
    for point in (END, *LONGER):
        ours = [read for run in runs if (read := deck.alike(run, point))]
        if not ours:
            continue
        # A network of every list at LONGER lies about as those at LAST do.
        theirs = others[END if point == END else LAST]
        alone = max(champions[f"nothing {END}"], others[LAST])
        apart = of_runs(alone, len(ours), theirs)
        if level := deck.alike(TAKEN, point):
            told["lead"][point] = compared(ours, [level], apart)
        seats = [read for run in runs if (read := deck.playing_the_lists(run, point))]
        if seats and (level := deck.playing_the_lists(TAKEN, point)):
            told["lists"][point] = compared(seats, [level], apart)
        if point not in LONGER:
            continue
        found = compared(ours, [end], apart)
        found["past"] = found["difference"] >= ERRORS * found["error"]
        found["pays"] = found["difference"] > MARGINS[point]
        told["end"][point] = found
        if further and (at := [read for run in runs if (read := by_two(run, point))]):
            told["less further"][point] = compared(at, [further], apart)
    return told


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
        # 12. Whether one gone on goes past the network of every list.
        if longer := gone_on(deck, told["champions"], lists_apart):
            told.setdefault("longer", {})[name] = longer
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


class Searched:
    """A network's search with the deck, game by game (OF_A_SEARCH): those both of whose duels, at
    the network's first choice and searched, came to an end."""

    def __init__(self, path: Path) -> None:
        found = json.loads(path.read_text(encoding="utf8"))
        self.games: dict[int, dict[str, float]] = {}
        # Each decision searched: its game, and the lead judged of the answer taken, in points.
        self.decisions: list[tuple[int, float]] = []
        for game in found["games"]:
            if game["plain"] is None or game["searched"] is None:
                continue
            won, searched = 100 * float(game["plain"]), 100 * float(game["searched"])
            self.games[int(game["index"])] = {
                **dict.fromkeys(OF_A_SEARCH, 0.0),
                "won": won,
                "searched": searched,
                "gain": searched - won,
            }
        judged = {id(decision): lead for decision, lead in judged_leads(found["decisions"])}
        for decision in found["decisions"]:
            told = self.games.get(int(decision["game"]))
            if told is None:
                continue
            told["asked"] += 1
            left = decision["chosen"] != decision["first"] and id(decision) in judged
            lead = judged[id(decision)] if left else 0.0
            self.decisions.append((int(decision["game"]), 100 * lead))
            if not left:
                continue
            told["lead"] += 100 * lead
            if 100 * lead < LARGE:
                continue
            told["large"] += 1
            told["main"] += decision["kind"] == "Idle"
            if decision["kind"] == "Chain":
                told["windows"] += 1
                kinds = {one["answer"]: one["kind"] for one in decision["candidates"]}
                told["passed"] += (kinds[decision["first"]], kinds[decision["chosen"]]) == (
                    "Pass",
                    "Activate",
                )

    def told(self) -> dict[str, tuple[float, float]]:
        return {
            name: centre_and_error([game[name] for game in self.games.values()])
            for name in OF_A_SEARCH
        }


def searches_less(ours: list[Searched], theirs: list[Searched]) -> dict[str, tuple[float, float]]:
    """The mean of our searches less the mean of theirs, game by game on the deals all of them came
    to an end on, with those games' error."""
    shared = set.intersection(*(set(one.games) for one in (*ours, *theirs)))

    def mean(some: list[Searched], game: int, name: str) -> float:
        return sum(one.games[game][name] for one in some) / len(some)

    return {
        name: centre_and_error(
            [mean(ours, game, name) - mean(theirs, game, name) for game in sorted(shared)]
        )
        for name in OF_A_SEARCH
    }


def found_with(some: list[Searched]) -> dict[str, tuple[float, float]]:
    """What the search finds with a deck, the mean of SOME, the searches of networks that play it, on
    the deals all of them came to an end on: OF_A_DECK, `each` the lead judged a hundred decisions
    searched."""
    shared = set.intersection(*(set(one.games) for one in some))
    told = {
        name: centre_and_error(
            [sum(one.games[game][name] for one in some) / len(some) for game in sorted(shared)]
        )
        for name in OF_A_DECK
        if name != "each"
    }
    mean, error = clustered([row for one in some for row in one.decisions if row[0] in shared])
    return {**told, "each": (100 * mean, 100 * error)}


def whose(path: Path) -> dict[str, Any]:
    """At the large mistakes of a search's network, how often each network asked there plays the
    same answer, the search's or another, in points; the other networks of every list as one, their
    mean. Beside, how often each plays as it does at every decision the search kept."""
    found = json.loads(path.read_text(encoding="utf8"))
    rows = found["decisions"]
    if found["start_apart"] > APART * len(rows):
        raise SystemExit(
            f"{path}: asked again, its network leaves its own first choice at"
            f" {found['start_apart']} of {len(rows)} decisions: not the positions searched"
        )
    large = [
        row
        for row in rows
        if row["chosen"] != row["first"] and row["lead"] is not None and 100 * row["lead"] >= LARGE
    ]
    kept = [row for row in rows if row["chosen"] == row["first"]]
    asked = [label for label in (rows[0]["asked"] if rows else {}) if label != "start"]
    groups = {label: [label] for label in asked if label not in OTHERS}
    if others := [label for label in asked if label in OTHERS]:
        groups["others"] = others

    def share(
        some: list[dict[str, Any]], labels: list[str], key: str
    ) -> tuple[float, float] | None:
        if not some:
            return None
        mean, error = clustered(
            [
                (row["game"], sum(row["asked"][one][0] == row[key] for one in labels) / len(labels))
                for row in some
            ]
        )
        return 100 * mean, 100 * error

    return {
        "large": len(large),
        "others": len(others),
        "networks": {
            name: {
                "same": share(large, labels, "first"),
                "searched": share(large, labels, "chosen"),
                "kept": share(kept, labels, "first"),
            }
            for name, labels in groups.items()
        },
    }


def alike_at(path: Path) -> dict[str, Any]:
    """At the decisions of a search of `taken`, how often two networks make the same first choice, in
    points: at all of them, and at its large mistakes. By what the two are; each share the mean of
    the pairs there are."""
    rows = json.loads(path.read_text(encoding="utf8"))["decisions"]
    asked = [label for label in (rows[0]["asked"] if rows else {}) if label != "start"]
    ways: dict[str, list[str]] = {way: [] for way in WAYS}
    further: dict[int, list[str]] = defaultdict(list)
    for label in sorted(asked):
        if (named := ASKED.fullmatch(label)) is None:
            continue
        if named[3] is None:
            ways[named[1]].append(label)
        else:
            further[int(named[3])].append(label)
    pairs = {
        "the two from nothing": list(itertools.combinations(ways["nothing"], 2)),
        "the two continued": list(itertools.combinations(ways["continued"], 2)),
        f"one from nothing and `{TAKEN}`": [(one, TAKEN) for one in ways["nothing"]],
        **{
            f"at {point:,} and `{TAKEN}`": [(one, TAKEN) for one in further[point]]
            for point in sorted(further)
        },
        f"one continued and `{TAKEN}`": [(one, TAKEN) for one in ways["continued"]],
        f"another of every list and `{TAKEN}`": [(one, TAKEN) for one in asked if one in OTHERS],
    }
    large = [
        row
        for row in rows
        if row["chosen"] != row["first"] and row["lead"] is not None and 100 * row["lead"] >= LARGE
    ]

    def said(row: dict[str, Any], network: str) -> int:
        return row["first"] if network == TAKEN else row["asked"][network][0]

    def share(some: list[dict[str, Any]], of: list[tuple[str, str]]) -> tuple[float, float] | None:
        if not some:
            return None
        mean, error = clustered(
            [
                (
                    row["game"],
                    sum(said(row, one) == said(row, other) for one, other in of) / len(of),
                )
                for row in some
            ]
        )
        return 100 * mean, 100 * error

    return {
        "decisions": len(rows),
        "large": len(large),
        "pairs": {
            name: {"all": share(rows, of), "large": share(large, of)}
            for name, of in pairs.items()
            if of
        },
    }


def seats(kind: list[str], by: Shares, updates: int, champion: bool) -> float:
    """The seats that held a deck of a kind over so many updates. Its champion's: one of every duel,
    and of the other seats the share BY gives the kind's lists. Among every list: either seat of a
    duel, by how many of the lists are of the kind."""
    duels = DUELS * updates
    if champion:
        return duels * (1 + sum(by[name] for name in kind) / sum(by.values()))
    return 2 * duels * len(kind) / len(by)


def beside(decks: list[Deck], clusters: dict[str, int], common: str, rare: str) -> dict[str, Any]:
    """What is told without a mark, by deck; CLUSTERS the kind of each list."""
    told: dict[str, Any] = {"kinds": len(set(clusters.values()))}
    gains: dict[str, dict[str, list[Shares]]] = {}
    by_player: dict[str, dict[str, dict[str, tuple[float, float]]]] = defaultdict(dict)
    for deck in decks:
        name = deck.name
        of_kind = [other for other in deck.by if clusters[other] == clusters[name]]
        runs = deck.runs("nothing")
        course = {point: deck.champions("nothing", point, THIRD) for point in ALL_POINTS}
        course = {point: at for point, at in course.items() if at}
        end = deck.against(TAKEN, LAST, THIRD)
        if course and end:
            level = over_lists(end)[0]
            by_run = {
                run: passes(
                    [(point, over_lists(at[run])[0]) for point, at in course.items() if run in at],
                    level,
                )
                for run in runs
                if any(run in at for at in course.values())
            }
            # Together at the points that each of them has, one gone on further or not.
            whole = {point: at for point, at in course.items() if len(at) == len(by_run)}
            told.setdefault("fast", {})[name] = {
                "seeds": by_run,
                "together": passes(
                    [
                        (point, over_lists(mean_of(list(at.values())))[0])
                        for point, at in whole.items()
                    ],
                    level,
                ),
                "from": min(course),
                "to": max(whole or course),
            }
            told.setdefault("far", {})[name] = {
                "course": {
                    point: over_lists(less(mean_of(list(at.values())), end))
                    for point, at in course.items()
                },
                "seats": {
                    "champion": seats(of_kind, deck.by, max(course), True),
                    TAKEN: seats(of_kind, deck.by, LAST, False),
                },
            }
        # The gain of each doubling, of the champions measured at both its points.
        taken = {
            point: {TAKEN: read}
            for point in ALL_POINTS
            if (read := deck.against(TAKEN, point, THIRD))
        }
        rising = {
            whom: {
                2 * point: over_lists(
                    less(
                        mean_of([at[2 * point][run] for run in both]),
                        mean_of([at[point][run] for run in both]),
                    )
                )
                for point in at
                if 2 * point in at and (both := sorted(set(at[point]) & set(at[2 * point])))
            }
            for whom, at in (("champion", course), (TAKEN, taken))
        }
        if rising["champion"]:
            told.setdefault("rising", {})[name] = rising
        # The rare deck's gain less the common's: over as many duels, and over that network's end.
        ours = list(deck.champions("nothing", END).values())
        for against, point in (("as many", END), ("its end", LAST)):
            theirs = deck.alike(TAKEN, point)
            if ours and theirs:
                gains.setdefault(against, {})[name] = [mean_of(ours), theirs]
        # What the search finds.
        searches = {
            (network, point): Searched(path)
            for network, point in [
                *((run, point) for run in runs for point in (END, *LONGER)),
                *((TAKEN, point) for point in (END, LAST)),
            ]
            if (path := deck.folder / network / str(point) / "search.json").is_file()
        }
        champions = {
            point: {
                run: one
                for (run, updates), one in searches.items()
                if run != TAKEN and updates == point
            }
            for point in (END, *LONGER)
        }
        if searches:
            found = {
                "networks": {
                    f"{network} {point}": {**one.told(), "games": len(one.games)}
                    for (network, point), one in searches.items()
                },
                # The champions at each point less that network, at as many updates and at its end.
                "less": {
                    f"{point} less {TAKEN} {theirs}": searches_less(
                        list(ours.values()), [searches[TAKEN, theirs]]
                    )
                    for point, ours in champions.items()
                    for theirs in (END, LAST)
                    if ours and point <= theirs and (TAKEN, theirs) in searches
                },
                # Those gone on less the same champions at END.
                "grown": {
                    f"{point} less its {END}": searches_less(
                        [champions[point][run] for run in both],
                        [champions[END][run] for run in both],
                    )
                    for point in LONGER
                    if (both := sorted(set(champions[point]) & set(champions[END])))
                },
                "whose": {
                    f"{network} {point}": whose(path)
                    for network, point in searches
                    if (path := deck.folder / network / str(point) / "asked.json").is_file()
                },
            }
            told.setdefault("search", {})[name] = found
            for player, some in (
                *(
                    (f"champions at {point:,}", list(champions[point].values()))
                    for point in champions
                ),
                *(
                    (f"`{TAKEN}` at {point:,}", [searches[TAKEN, point]])
                    for point in (END, LAST)
                    if (TAKEN, point) in searches
                ),
            ):
                if some:
                    by_player[player][name] = found_with(some)
        if (path := deck.folder / TAKEN / str(LAST) / "asked.json").is_file():
            told.setdefault("seeds alike", {})[name] = alike_at(path)
    for against, by_deck in gains.items():
        if common in by_deck and rare in by_deck:
            (one, one_error), (other, other_error) = (
                over_lists(less(*by_deck[name])) for name in (rare, common)
            )
            told.setdefault("rare less common", {})[against] = {
                "difference": one - other,
                "games": math.hypot(one_error, other_error),
            }
    for player, by_deck in by_player.items():
        if common in by_deck and rare in by_deck:
            told.setdefault("by deck", {})[player] = {
                "rare": by_deck[rare],
                "common": by_deck[common],
                "less": {
                    name: (
                        by_deck[rare][name][0] - by_deck[common][name][0],
                        math.hypot(by_deck[rare][name][1], by_deck[common][name][1]),
                    )
                    for name in OF_A_DECK
                },
            }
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
    rows = [(run, point) for run in deck.runs("nothing") for point in ALL_POINTS]
    rows += [(run, point) for run in deck.runs("continued") for point in CONTINUED_POINTS]
    rows += [(TAKEN, point) for point in ALL_POINTS]
    rows += [(name, point) for name in OTHERS for point in (END, LAST)]
    rows.append(FURTHER)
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
    lines += [
        "",
        (
            f"12. Whether a champion gone on goes past the network of every list: less `{TAKEN}`"
            f" at {LAST:,}."
        ),
    ]
    for name, found in told.get("longer", {}).items():
        lines += longer_lines(f"  {name}, {called.get(name, 'a deck')}", found)
    lines += [] if told.get("longer") else [NOT_YET]
    return lines


def longer_lines(named: str, found: dict[str, Any]) -> list[str]:
    """Reading 12 of a deck."""
    lines = []
    for point, one in found["end"].items():
        most = one["difference"] + ERRORS * one["error"]
        if one["past"]:
            verdict = "PAST IT"
        elif point < LAST:
            verdict = "not past it yet"
        else:
            verdict = f"LEVEL WITH IT: at most {most:+.1f}" if most > 0 else "UNDER IT"
        pays = "they pay" if one["pays"] else "they do not pay"
        lines.append(
            f"{named}, at {point:,}: {signed(one)}; {verdict}; champions so long, over"
            f" {MARGINS[point]:+.0f}: {pays}"
        )

    def course(of: dict[int, dict[str, float]]) -> str:
        return ", ".join(f"{point:,} {signed(one)}" for point, one in of.items())

    lines.append(f"    its lead after as many duels: {course(found['lead'])}")
    if found["lists"]:
        lines.append(f"    its play of the lists, less `{TAKEN}`'s: {course(found['lists'])}")
    if "further" in found:
        mean, error = found["further"]
        lines.append(
            f"    the network of every list from {LAST:,} to {FURTHER[1]:,}, by batch seven and gen"
            f" 2: {mean:+.2f} ± {error:.2f}; the champion less it: {course(found['less further'])}"
        )
    return lines


def share_of(pair: tuple[float, float] | None, points: bool = True, sign: str = "") -> str:
    if pair is None:
        return "-"
    return f"{pair[0]:{sign}.{1 if points else 2}f} ± {pair[1]:.{1 if points else 2}f}"


def beside_lines(told: dict[str, Any], decks: list[Deck], common: str, rare: str) -> list[str]:
    """The readings without a mark, each deck's."""
    called = {common: "the common deck", rare: "the rare deck"}

    def named(name: str) -> str:
        return f"  {name}, {called.get(name, 'a deck')}"

    def millions(updates: float) -> str:
        return f"{DUELS * updates / 1e6:.2f} million duels"

    lines = ["", "Told beside them, without a mark; the errors are the games' alone.", ""]
    lines.append(
        f"6. How fast: where a champion passes `{TAKEN}` at {LAST:,} ({millions(LAST)}), against"
        " the recipe's."
    )
    for name, found in told.get("fast", {}).items():

        def when(at: float | None, first: int = found["from"]) -> str:
            # Over at its first point already, it passed somewhere before.
            return "not yet" if at is None else f"{'by' if at <= first else 'at'} {at:,.0f}"

        by_seed = ", ".join(
            f"{run.removeprefix('nothing-')} {when(at)}" for run, at in found["seeds"].items()
        )
        together = found["together"]
        if together is None:
            lines.append(f"{named(name)}: not by {found['to']:,} updates; by seed {by_seed}")
            continue
        lines.append(
            f"{named(name)}: {when(together)} updates, {millions(together)}; by seed {by_seed}"
        )
        every = told["kinds"] * together
        lines.append(
            f"    a champion so long for each of the {told['kinds']} kinds: {every / LAST:.1f} times"
            f" that network's duels, some {every / AN_HOUR:,.0f} hours of the CUDA machine"
        )
    lines += [] if told.get("fast") else [NOT_YET]
    lines += ["", f"7. How far: a champion less `{TAKEN}` at {LAST:,}, against the recipe's."]
    for name, found in told.get("far", {}).items():
        course = ", ".join(
            f"{point:,} {share_of(pair, sign='+')}" for point, pair in found["course"].items()
        )
        held = {whom: f"{count / 1e6:.2f} million" for whom, count in found["seats"].items()}
        lines.append(f"{named(name)}: {course}")
        lines.append(
            f"    seats that held a deck of its kind: the champion's {held['champion']} by its last"
            f" point, `{TAKEN}`'s {held[TAKEN]} by its end"
        )
    lines += [] if told.get("far") else [NOT_YET]
    lines += [
        "",
        (
            "8. What the search finds in it: each searched with the deck on the same deals, against"
            " the recipe's."
        ),
    ]
    for name, found in told.get("search", {}).items():
        lines.append(f"{named(name)}, large mistakes told a game:")
        head = "".join(f"{title:>16}" for title in OF_A_SEARCH.values())
        lines.append(f"    {'':22}{'games':>6}{head}")

        def row(title: str, games: str, values: dict[str, Any], sign: str = "") -> str:
            cells = "".join(
                f"{share_of(values[key], key in IN_POINTS, sign or '+' * (key == 'gain')):>16}"
                for key in OF_A_SEARCH
            )
            return f"    {title:22}{games:>6}{cells}"

        for network, values in found["networks"].items():
            lines.append(row(network, str(values["games"]), values))
        for title, values in (*found["less"].items(), *found["grown"].items()):
            lines.append(row(title, "", values, "+"))
        for network, asked in found["whose"].items():
            large = f"at the {asked['large']} large mistakes of {network}"
            lines.append(f"    {large:46}{'the same':>14}{'the search':>14}{'where kept':>14}")
            for other, there in asked["networks"].items():
                title = f"{asked['others']} of every list" if other == "others" else other
                told_so = "".join(
                    f"{share_of(there[key]):>14}" for key in ("same", "searched", "kept")
                )
                lines.append(f"      {title:44}{told_so}")
    if told.get("search"):
        lines.append(
            "  In points of 100. Of the networks asked: how often each plays the same answer there,"
            " and the search's;\n  then as that network where the search kept its choice."
        )
    lines += [] if told.get("search") else [NOT_YET]
    lines += ["", "9. The rare deck's gain less the common deck's, the three opponents alike."]
    for against, title in (
        ("as many", f"both at {END:,}"),
        ("its end", f"`{TAKEN}` at {LAST:,}"),
    ):
        found = told.get("rare less common", {}).get(against)
        if found:
            lines.append(
                f"  champion less `{TAKEN}`, {title}:"
                f" {share_of((found['difference'], found['games']), sign='+')}"
            )
    lines += [] if told.get("rare less common") else [NOT_YET]
    lines += [
        "",
        "10. Whether it is still rising: the gain of each doubling, against the recipe's.",
    ]
    for name, found in told.get("rising", {}).items():
        lines.append(f"{named(name)}:")
        for whom, doublings in found.items():
            if doublings:
                told_so = ", ".join(
                    f"to {after:,} {share_of(pair, sign='+')}" for after, pair in doublings.items()
                )
                lines.append(f"    {f'`{whom}`' if whom == TAKEN else 'champion'}: {told_so}")
    lines += [] if told.get("rising") else [NOT_YET]
    lines += [
        "",
        (
            "11. Whether two seeds learn the same play: the same first choice, at every decision of"
            f" `{TAKEN}`'s search\n    and at its large mistakes."
        ),
    ]
    for name, found in told.get("seeds alike", {}).items():
        lines.append(f"{named(name)}: {found['decisions']:,} decisions, {found['large']:,} large")
        for title, there in found["pairs"].items():
            lines.append(
                f"    {title:38}{share_of(there['all']):>14}{share_of(there['large']):>14}"
            )
    lines += [] if told.get("seeds alike") else [NOT_YET]
    lines += [
        "",
        (
            "13. Which deck leaves the search more to find, by who plays it: as in 8, and the lead"
            " judged a hundred\n    decisions searched."
        ),
    ]
    titles = {**OF_A_SEARCH, "each": "a hundred"}
    if told.get("by deck"):
        lines.append(f"    {'':22}" + "".join(f"{titles[key]:>16}" for key in OF_A_DECK))
    for player, there in told.get("by deck", {}).items():
        lines.append(f"  {player}")
        for title, values, sign in (
            (rare, there["rare"], ""),
            (common, there["common"], ""),
            ("the rare one less it", there["less"], "+"),
        ):
            cells = "".join(
                f"{share_of(values[key], key != 'large', sign or '+' * (key == 'gain')):>16}"
                for key in OF_A_DECK
            )
            lines.append(f"    {title:22}{cells}")
    lines += [] if told.get("by deck") else [NOT_YET]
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
    clusters = kinds["clusters"]
    decks = []
    lines = []
    for name in (common, rare):
        if not (out / name).is_dir():
            continue
        by = {pair.split(">")[1]: weight for pair, weight in weights(kinds, name, "roots").items()}
        deck = Deck(out / name, by)
        decks.append(deck)
        kind = sum(cluster == clusters[name] for cluster in clusters.values())
        lines += table(deck, len(clusters), kind)
    if not decks:
        raise SystemExit(f"nothing is measured of {common} or {rare} in {out}")
    told = readings(decks, common)
    lines += lines_of(told, decks, common, rare)
    told["beside"] = beside(decks, clusters, common, rare)
    lines += beside_lines(told["beside"], decks, common, rare)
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

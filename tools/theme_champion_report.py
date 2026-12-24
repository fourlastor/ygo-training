"""One champion for a whole theme of the tournament lists, read
(experiments/2026-12-24-theme-champion.md).

    uv run python tools/theme_champion_report.py suite LIST --kinds KINDS.json --lists LISTS \\
        [--unseen UNSEEN] --output SUITE.json
    uv run python tools/theme_champion_report.py report OUT [--champions CHAMPIONS] \\
        [--output REPORT.json]

`suite`: what the champion of LIST's theme, the lists of its kind, is measured on: COUNT of
them, LIST and others spread evenly from the one that shares the fewest cards of its Main Deck to
the one that shares the most, LIST the last; then the theme's lists in UNSEEN, which no network
has trained on, where there are FEWEST or more: as like its lists as LIKE on the mean, their Main
Deck no list's of LISTS. Each plays GAMES games against each of LISTS. Beside it `lists.json`: the
lists and the cards each shares, with LIST or, one of UNSEEN, with the closest of the theme.

`report`: what experiments/commands/theme-champion.sh measured in OUT, a folder a theme,
OUT/THEME/NETWORK/POINT/recipe-32000.json: NETWORK after POINT updates playing the theme's lists
measured, each against each of LISTS, which the recipe's network at 32,000 updates plays. NETWORK
is the theme's champion, begun from the network of every list (`continued-SEED`, its points counted
from there) or from nothing (`nothing-SEED`), that network itself (`taken`), or a champion of LIST
alone continued from it as the theme's was (`one-list-SEED`). Beside them the searches with LIST
(`search.json`, tools/network_search.py) and what the others play at the decisions of `taken`'s
(`asked.json`, tools/every_answer.py mistakes). The searches of the champions of LIST alone are read
in CHAMPIONS/LIST, where experiments/commands/champion-from-nothing.sh made them, and set beside
`taken`'s there: with other pilots placing the cards, the same deals make other duels.

A list's rate is its share of its games, a draw a half, in points of a hundred, and a lead that of
two networks with it on the same deals. Over lists each counts alike, and the error is their
spread over the square root of their number, with FLOOR points for each network compared: how far
apart two made alike land.

The readings, fixed before the runs:

1. What a theme's champion gains, and for how long it pays. At each point its lead over `taken`, the
   mean of the lists it trained with, against what the network of every list would gain in the
   updates that champions so long for THEMES themes cost, at PACE a doubling from LAST. Every theme
   over it, two at least, their mean by ERRORS errors: it pays. The length taken is the one that
   does by the most. From nothing the marks are FROM_NOTHING's.
2. Whether the theme's lists have to sit in its seat: at ONE_LIST updates, on the lists but LIST,
   less the champions of LIST alone. Over by ERRORS errors: they do. Told with it, what it gives up
   with LIST.
3. A list it never met: its lead with the lists of UNSEEN less its lead with those it trained with,
   at the length taken, at END where none is. Under by ERRORS errors: a new list calls for more
   training. Otherwise it is covered, told with the most it could lose.
4. Whether the mistakes go, without a mark: what the search finds a game and the large mistakes a
   game, beside `taken` and the champions of LIST alone, and how often each plays the search's
   answer at `taken`'s large mistakes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from champion_from_nothing_report import (
    ERRORS,
    FLOOR,
    Searched,
    less,
    mean_of,
    of_runs,
    over_lists,
    searches_less,
    whose,
)
from deck_clusters import LIKE
from from_nothing_report import pairings

THIRD, TAKEN = "recipe-32000", "taken"
WAYS = ("continued", "nothing")
ALONE = "one-list"
LAST, END, ONE_LIST = 16000, 4000, 1000
# What the recipe gained on the lists from 16,000 to 32,000 updates, in points
# (experiments/2026-12-19-recipe-to-32000.md), and the common themes that would each have a
# champion: the kinds of twenty lists or more.
PACE, THEMES = 4.18, 11
# From nothing, reading 2 of experiments/2026-12-22-champion-from-nothing.md.
FROM_NOTHING = {4000: 6.0}
COUNT, GAMES = 24, 2
FEWEST = 5
Shares = dict[str, float]
Decks = dict[str, Counter[int]]


def shared(one: Counter[int], other: Counter[int]) -> int:
    return sum((one & other).values())


def alike(one: Counter[int], other: Counter[int]) -> float:
    """The share of the larger Main Deck two lists have in common."""
    return shared(one, other) / max(sum(one.values()), sum(other.values()))


def measured_on(
    clusters: dict[str, int], decks: Decks, unseen: Decks, own: str, count: int = COUNT
) -> dict[str, Any]:
    """The lists a theme's champion is measured on, and the cards each shares (`lists.json`)."""
    theme = sorted(name for name, kind in clusters.items() if kind == clusters[own])
    cards = {name: shared(decks[own], decks[name]) for name in theme if name != own}
    order = sorted(cards, key=lambda name: (cards[name], name))
    others = min(count - 1, len(order))
    drawn = [order[int((place + 0.5) * len(order) / others)] for place in range(others)]
    new = {}
    for name, deck in sorted(unseen.items()):
        like = sum(alike(deck, decks[other]) for other in theme) / len(theme)
        if like >= LIKE and deck not in decks.values():
            new[name] = max(shared(deck, decks[other]) for other in theme)
    return {
        "list": own,
        "kind": clusters[own],
        "lists": len(theme),
        "measured": {**{name: cards[name] for name in drawn}, own: sum(decks[own].values())},
        "new": new if len(new) >= FEWEST else {},
    }


def suite(told: dict[str, Any], against: list[str], games: int = GAMES) -> dict[str, Any]:
    cases = [
        {
            "name": f"{name}-vs-met-checkpoint",
            "learner": name,
            "opponent": ",".join(sorted(against)),
            "opponent_policy": "checkpoint",
            "games": games,
        }
        for name in (*told["measured"], *told["new"])
    ]
    return {"name": f"theme-{told['list']}", "primary": cases[0]["name"], "cases": cases}


def mark(way: str, point: int) -> float | None:
    """What a champion so long has to lead by to pay; none where nothing is fixed."""
    if way == "nothing":
        return FROM_NOTHING.get(point)
    return PACE * math.log2(1 + THEMES * point / LAST)


class Theme:
    """What is measured of one theme."""

    def __init__(self, folder: Path, champions: Path | None = None) -> None:
        self.folder = folder
        self.name = folder.name
        told = json.loads((folder / "lists.json").read_text(encoding="utf8"))
        self.list: str = told["list"]
        self.lists: int = told["lists"]
        self.trained: dict[str, int] = told["measured"]
        self.new: dict[str, int] = told["new"]
        self.alone = champions / self.list if champions else None
        # The way its champions were begun: one way a theme.
        ways = {way for way in WAYS if self.runs(way)}
        if len(ways) > 1:
            raise SystemExit(f"{folder} holds champions begun in two ways: {', '.join(ways)}")
        self.way = next(iter(ways), WAYS[0])

    def runs(self, named: str) -> list[str]:
        return sorted(path.name for path in self.folder.glob(f"{named}-*") if path.is_dir())

    def points(self) -> list[int]:
        """Those its champions are measured at."""
        found = {int(path.parent.name) for path in self.folder.glob(f"{self.way}-*/*/{THIRD}.json")}
        return sorted(found)

    def against(self, network: str, point: int) -> dict[str, Shares] | None:
        """By list of the theme, its share of its games against each list, in points."""
        found = pairings(self.folder / network / str(point) / f"{THIRD}.json")
        if not found:
            return None
        told: dict[str, Shares] = {}
        for (own, other), (won, _) in found.items():
            told.setdefault(own, {})[other] = 100 * won
        if set(told) != {*self.trained, *self.new}:
            raise SystemExit(f"{self.name}, {network} at {point}: not the lists of lists.json")
        return told

    def rates(self, networks: list[str], point: int) -> tuple[Shares, int] | None:
        """Each list's rate, the mean of the networks measured there, and how many are."""
        found = [read for name in networks if (read := self.against(name, point))]
        if not found:
            return None
        by_list = [{own: over_lists(of)[0] for own, of in read.items()} for read in found]
        return mean_of(by_list), len(found)

    def lead(self, point: int, lists: list[str]) -> dict[str, float] | None:
        """The champion's lead over `taken` with the lists, its error over them (`spread`) and of how
        many champions it is the mean."""
        ours, theirs = self.rates(self.runs(self.way), point), self.rates([TAKEN], LAST)
        if not ours or not theirs or not lists:
            return None
        gaps = less(ours[0], theirs[0])
        lead, spread = over_lists({name: gaps[name] for name in lists})
        return {"lead": lead, "spread": spread, "runs": ours[1]}

    def searches(self) -> dict[str, tuple[list[Searched], str]]:
        """The searches with LIST by network and point, each with the name of `taken`'s made beside
        it: those of the theme's champions and, made apart, those of the champions of LIST alone."""
        found: dict[str, tuple[list[Path], str]] = {}
        for whose_, folder, ways in (
            ("the theme's", self.folder, (self.way,)),
            ("one list's", self.alone, WAYS),
        ):
            if not folder:
                continue
            beside = f"{TAKEN} at {LAST:,}"
            if folder != self.folder:
                beside += f", beside {whose_}"
            taken = folder / TAKEN / str(LAST) / "search.json"
            if taken.is_file():
                found[beside] = [taken], beside
            for way in ways:
                paths = [path for path in folder.glob(f"{way}-*/*/search.json")]
                for path in sorted(paths, key=lambda path: (int(path.parent.name), str(path))):
                    after = "from nothing" if way == "nothing" else "continued"
                    named = f"{whose_}, {after}, at {int(path.parent.name):,}"
                    found.setdefault(named, ([], beside))[0].append(path)
        return {
            named: ([Searched(path) for path in paths], beside)
            for named, (paths, beside) in found.items()
        }

    def asked(self) -> dict[str, Any] | None:
        path = self.folder / TAKEN / str(LAST) / "asked.json"
        return whose(path) if path.is_file() else None


def with_runs(spread: float, *networks: int) -> float:
    """An error over lists with that of the networks compared, each the mean of so many."""
    return math.hypot(spread, *(of_runs(FLOOR, count) for count in networks))


def pays(themes: list[Theme]) -> dict[str, Any]:
    """The first reading, point by point, and the length it takes."""
    told: dict[str, Any] = {"points": {}, "length": None}
    over = {}
    for point in sorted({point for theme in themes for point in theme.points()}):
        leads = {
            theme.name: {**lead, "error": with_runs(lead["spread"], lead["runs"], 1)}
            for theme in themes
            if (lead := theme.lead(point, list(theme.trained)))
        }
        if not leads:
            continue
        marks = {mark(theme.way, point) for theme in themes if theme.name in leads}
        bar = marks.pop() if len(marks) == 1 else None
        found: dict[str, Any] = {"mark": bar, "leads": leads}
        told["points"][point] = found
        if len(leads) < 2 or len(leads) < len(themes):
            continue
        # Each theme's champion lands by itself; the network they are read over is the same one.
        count = len(leads)
        spread = math.hypot(*(one["spread"] for one in leads.values())) / count
        runs = math.hypot(*(of_runs(FLOOR, one["runs"]) for one in leads.values())) / count
        mean = sum(one["lead"] for one in leads.values()) / count
        found["themes"] = {"lead": mean, "error": math.hypot(spread, runs, FLOOR)}
        if bar is not None:
            found["pays"] = (
                all(one["lead"] > bar for one in leads.values())
                and mean - bar > ERRORS * found["themes"]["error"]
            )
            if found["pays"]:
                over[point] = mean - bar
    if over:
        told["length"] = max(over, key=lambda point: over[point])
    return told


def seat(theme: Theme) -> dict[str, Any] | None:
    """The second reading: less the champions of LIST alone, on the other lists and on LIST."""
    champions, alone = theme.runs(theme.way), theme.runs(ALONE)
    ours, theirs = theme.rates(champions, ONE_LIST), theme.rates(alone, ONE_LIST)
    if theme.way != "continued" or not ours or not theirs:
        return None
    gaps = less(ours[0], theirs[0])
    others = {name: gap for name, gap in gaps.items() if name in theme.trained}
    del others[theme.list]
    lead, spread = over_lists(others)

    def with_list(networks: list[str]) -> Shares:
        read = [found for name in networks if (found := theme.against(name, ONE_LIST))]
        return mean_of([found[theme.list] for found in read])

    own, games = over_lists(less(with_list(champions), with_list(alone)))
    error = with_runs(spread, ours[1], theirs[1])
    return {
        "others": len(others),
        "lead": lead,
        "error": error,
        "alone": theirs[1],
        "have to": lead > ERRORS * error,
        "own": own,
        "own error": with_runs(games, ours[1], theirs[1]),
    }


def met_never(theme: Theme, length: int | None) -> dict[str, Any] | None:
    """The third reading, at every point; its verdict at the length taken, or at END."""
    if not theme.new:
        return None
    told: dict[str, Any] = {"lists": len(theme.new), "points": {}}
    for point in theme.points():
        new, old = theme.lead(point, list(theme.new)), theme.lead(point, list(theme.trained))
        if new and old:
            gap = new["lead"] - old["lead"]
            # One champion plays both.
            error = with_runs(math.hypot(new["spread"], old["spread"]), int(new["runs"]))
            told["points"][point] = {"new": new["lead"], "less": gap, "error": error}
    at = length or END
    if at in told["points"]:
        found = told["points"][at]
        told["at"] = at
        told["more training"] = found["less"] < -ERRORS * found["error"]
        told["at most"] = max(0.0, ERRORS * found["error"] - found["less"])
    return told if told["points"] else None


def nearness(theme: Theme) -> dict[str, Any] | None:
    """Its lead by the cards a list shares with LIST, the others in thirds: at its last point."""
    point = max(theme.points(), default=0)
    others = [name for name in theme.trained if name != theme.list]
    if len(others) < 3 or not theme.lead(point, others):
        return None
    thirds = [others[at * len(others) // 3 : (at + 1) * len(others) // 3] for at in range(3)]
    told = []
    for part in thirds:
        found = theme.lead(point, part)
        assert found is not None
        cards = [theme.trained[name] for name in part]
        told.append(
            {"cards": [min(cards), max(cards)], "lead": found["lead"], "error": found["spread"]}
        )
    return {"point": point, "thirds": told}


def mistakes(theme: Theme) -> dict[str, Any]:
    """The fourth reading."""
    found = theme.searches()
    told: dict[str, Any] = {named: _of(some) for named, (some, _) in found.items()}
    fewer = {
        named: searches_less(some, found[beside][0])
        for named, (some, beside) in found.items()
        if beside in found and beside != named
    }
    return {"searches": told, "less taken": fewer, "asked": theme.asked()}


def _of(some: list[Searched]) -> dict[str, tuple[float, float]]:
    """What the searches found a game, the mean of them, each game's error with it."""
    each = [one.told() for one in some]
    count = len(each)
    return {
        name: (
            sum(one[name][0] for one in each) / count,
            math.hypot(*(one[name][1] for one in each)) / count,
        )
        for name in ("won", "searched", "gain", "lead", "large", "asked")
    }


def readings(themes: list[Theme]) -> dict[str, Any]:
    first = pays(themes)
    return {
        "pays": first,
        "seat": {theme.name: found for theme in themes if (found := seat(theme))},
        "new": {
            theme.name: found for theme in themes if (found := met_never(theme, first["length"]))
        },
        "near": {theme.name: found for theme in themes if (found := nearness(theme))},
        "mistakes": {theme.name: mistakes(theme) for theme in themes},
    }


def told_of(theme: Theme) -> list[str]:
    """The theme's measures, a line a network."""
    points = theme.points()
    said = [
        f"{theme.name}: {len(theme.trained)} of its {theme.lists} lists"
        + (f" and {len(theme.new)} no network trained on" if theme.new else "")
        + ", the recipe at 32,000 with each of the lists opposite",
        f"  {'':26}" + "".join(f"{point:>9,}" for point in points),
    ]
    rows = [(TAKEN, [TAKEN], [LAST])]
    rows += [(run, [run], points) for way in (theme.way, ALONE) for run in theme.runs(way)]
    for named, networks, at in rows:
        for group, lists in (("", theme.trained), (", new lists", theme.new)):
            cells = []
            for point in points if named != TAKEN else at:
                found = theme.rates(networks, point) if lists else None
                rate = over_lists({one: found[0][one] for one in lists})[0] if found else None
                cells.append(" " * 9 if rate is None else f"{rate:9.1f}")
            if "".join(cells).strip():
                label = f"{named} at {LAST:,}" if named == TAKEN else named
                said.append(f"  {label + group:26}" + "".join(cells))
    return [*said, ""]


def lines_of(told: dict[str, Any], themes: list[Theme]) -> list[str]:
    said = [line for theme in themes for line in told_of(theme)]
    first = told["pays"]
    said.append("1. What a theme's champion gains over `taken`, and for how long it pays")
    for point, found in first["points"].items():
        leads = "; ".join(
            f"{name} {one['lead']:+.2f} ± {one['error']:.2f}"
            for name, one in found["leads"].items()
        )
        said.append(f"  {point:>6,}: {leads}")
        both = found.get("themes")
        bar = found["mark"]
        over = "no mark is fixed there" if bar is None else f"to pay over {bar:+.1f}"
        if both:
            word = {True: "it pays", False: "it does not"}.get(found.get("pays"), "no reading")
            said.append(
                f"  {'':6}  the mean {both['lead']:+.2f} ± {both['error']:.2f}, {over}: {word}"
            )
        else:
            said.append(f"  {'':6}  {over}; no verdict before two themes are measured there")
    if any("pays" in found for found in first["points"].values()):
        length = first["length"]
        said.append(
            "  It pays at no length read" if length is None else f"  The length taken: {length:,}"
        )

    said += ["", f"2. Whether the theme's lists have to sit in its seat, at {ONE_LIST:,}"]
    for name, found in told["seat"].items():
        said.append(
            f"  {name}, the {found['others']} other lists, less"
            f" {found['alone']} of one list alone: {found['lead']:+.2f} ± {found['error']:.2f}: "
            + ("they have to" if found["have to"] else "not told that they have to")
        )
        said.append(
            f"  {'':{len(name)}}  with that list itself {found['own']:+.2f} ±"
            f" {found['own error']:.2f}"
        )
    if not told["seat"]:
        said.append("  not measured yet")

    said += ["", "3. A list it never met: its lead there less its lead with those it trained with"]
    for name, found in told["new"].items():
        for point, one in found["points"].items():
            said.append(
                f"  {name}, {found['lists']} new lists at {point:,}: {one['new']:+.2f}, less the"
                f" others' {one['less']:+.2f} ± {one['error']:.2f}"
            )
        if "at" in found:
            word = "calls for more training" if found["more training"] else "is covered"
            said.append(
                f"  read at {found['at']:,}: a new list {word},"
                f" at most {found['at most']:.1f} points less gained"
            )
    if not told["new"]:
        said.append("  not measured yet")

    said += ["", "4. Whether the mistakes go (no mark)"]
    for name, found in told["mistakes"].items():
        if found["searches"]:
            said.append(
                f"  {name + ', a game':38}{'won':>13}{'searched':>13}{'the gain':>13}"
                f"{'large mistakes':>16}{'decisions':>11}"
            )
        for network, one in found["searches"].items():
            said.append(
                f"    {network:36}"
                + "".join(f"{one[key][0]:7.1f} ± {one[key][1]:.1f}" for key in ("won", "searched"))
                + f"{one['gain'][0]:+7.1f} ± {one['gain'][1]:.1f}"
                + f"{one['large'][0]:9.2f} ± {one['large'][1]:.2f}{one['asked'][0]:11.0f}"
            )
        for network, one in found["less taken"].items():
            said.append(
                f"    {network}, less `{TAKEN}`: the gain {one['gain'][0]:+.1f} ±"
                f" {one['gain'][1]:.1f}, large mistakes {one['large'][0]:+.2f} ±"
                f" {one['large'][1]:.2f}"
            )
        if found["asked"]:
            said.append(
                f"  {name}: at the {found['asked']['large']} large mistakes of `{TAKEN}`, the"
                " search's answer, and the same mistake:"
            )
            for network, one in found["asked"]["networks"].items():
                if one["searched"]:
                    said.append(
                        f"    {network:36}{one['searched'][0]:7.1f} ± {one['searched'][1]:.1f}"
                        f"{one['same'][0]:7.1f} ± {one['same'][1]:.1f}"
                    )
    if not any(found["searches"] for found in told["mistakes"].values()):
        said.append("  not searched yet")

    if told["near"]:
        said += ["", "Beside: its lead by the cards a list shares with the one searched"]
        for name, found in told["near"].items():
            parts = "; ".join(
                f"{one['cards'][0]} to {one['cards'][1]}, {one['lead']:+.1f} ± {one['error']:.1f}"
                for one in found["thirds"]
            )
            said.append(f"  {name} at {found['point']:,}: {parts}")
    return said


def report(out: Path, champions: Path | None = None) -> tuple[dict[str, Any], str]:
    themes = [Theme(path.parent, champions) for path in sorted(out.glob("*/lists.json"))]
    themes = [theme for theme in themes if theme.points() or theme.searches()]
    if not themes:
        raise SystemExit(f"no theme's champion is measured in {out}")
    told = readings(themes)
    return told, "\n".join(lines_of(told, themes)) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("suite")
    making.add_argument("list")
    making.add_argument("--kinds", type=Path, required=True)
    making.add_argument("--lists", type=Path, required=True)
    making.add_argument("--unseen", type=Path, default=None)
    making.add_argument("--count", type=int, default=COUNT)
    making.add_argument("--games", type=int, default=GAMES)
    making.add_argument("--output", type=Path, required=True)
    reading = commands.add_parser("report")
    reading.add_argument("out", type=Path)
    reading.add_argument("--champions", type=Path, default=None)
    reading.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "suite":
        from tournament_lists import main_decks

        clusters = json.loads(args.kinds.read_text(encoding="utf8"))["clusters"]
        decks = main_decks(args.lists)
        unseen = main_decks(args.unseen) if args.unseen else {}
        told = measured_on(clusters, decks, unseen, args.list, args.count)
        beside = args.output.with_name("lists.json")
        beside.write_text(json.dumps(told, indent=1) + "\n", encoding="utf8")
        made = suite(told, list(clusters), args.games)
        args.output.write_text(json.dumps(made, indent=1) + "\n", encoding="utf8")
        return
    told, text = report(args.out, args.champions)
    print(text, end="")
    if args.output:
        args.output.write_text(json.dumps(told, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

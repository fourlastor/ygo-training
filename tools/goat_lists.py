"""The goat format's cards and the lists a network of it trains on
(experiments/2026-12-28-goat-from-nothing.md).

Goat is the format of April to August 2005. EDOPro plays it with a list of its own, which names
every card allowed, at its wording of the time where that was another than today's, and with
rules of their own (`YGO_DUEL_RULES=goat`).

`cards LFLIST FOLDER`: the cards LFLIST (EDOPro's `GOAT.lflist.conf`) allows that the policies'
database lacks, the old wordings, as a folder `YGO_EXTRA_CARDS` names: a `cards.cdb` of them and
their scripts beside it, all from the policies' own copies of BabelCdb and CardScripts.

`lists EVENTS LFLIST FOLDER [--each 3] [--decks NAME,...]`: from EVENTS, a folder of DuelingMeta's
goat events as the site serves them (`event-ID.json`; they name players, so it lies outside the
repository), EACH lists of each of the site's DECKS, written to FOLDER as `tl-NNNNN.ydk` by the
site's number, and FOLDER/lists.tsv: each list's deck, event's date, its players and the list's
place, no player's name. A deck's lists are taken in the order of their place, of two alike the
one of the larger event, where they were played online (where the format is played today), LFLIST
allows them, a list with Metamorphosis has an Extra Deck, and six cards or more of its Main Deck
are other than each list's taken before it. Each card is written at the wording LFLIST allows.

`suites LISTS OUT [--games 16]`: every list of LISTS against every one, GAMES games a pairing,
half from each seat: OUT/pilots.json against the generic pilot, OUT/itself.json against another
checkpoint.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.tournament_lists import OF_EXTRA_DECK, POLICIES, ydk, ydk_decks

DECKS = ("Chaos Turbo", "Warrior", "Goat Control", "Reasoning Gate")
# The databases an old wording is looked for in, and the folders of its script.
DATABASES = ("goat-entries.cdb", "cards-unofficial.cdb")
SCRIPTS = ("goat", "pre-errata")
WORDING = re.compile(r" \((GOAT|Pre-Errata)\)$")
OTHER_CARDS = 6


def allowed(lflist: Path) -> dict[int, int]:
    """How many copies the list allows of each card it allows."""
    found = re.findall(r"^(\d+)\s+(-?\d+)", lflist.read_text(encoding="utf-8"), re.MULTILINE)
    return {int(code): int(copies) for code, copies in found if int(copies) > 0}


def _read(database: Path, query: str) -> list[tuple[Any, ...]]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


def names(policies: Path = POLICIES) -> dict[int, str]:
    """Every card's name, an old wording's without the mark that tells it apart."""
    found: dict[int, str] = {}
    for database in ("cards.cdb", *DATABASES):
        for code, name in _read(
            policies / "vendor/BabelCdb" / database, "SELECT id, name FROM texts"
        ):
            found.setdefault(code, WORDING.sub("", name))
    return found


def cards(lflist: Path, folder: Path, policies: Path = POLICIES) -> int:
    """The old wordings the list allows, written to a folder of extra cards: how many."""
    vendor = policies / "vendor"
    own = {code for (code,) in _read(vendor / "BabelCdb/cards.cdb", "SELECT id FROM datas")}
    wanted = set(allowed(lflist)) - own
    folder.mkdir(parents=True)
    made = sqlite3.connect(folder / "cards.cdb")
    try:
        for (statement,) in _read(
            vendor / "BabelCdb/cards.cdb",
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name IN ('datas', 'texts')",
        ):
            made.execute(statement)
        missing = set(wanted)
        for database in DATABASES:
            here = missing & {
                code for (code,) in _read(vendor / "BabelCdb" / database, "SELECT id FROM datas")
            }
            for table in ("datas", "texts"):
                for row in _read(vendor / "BabelCdb" / database, f"SELECT * FROM {table}"):
                    if row[0] in here:
                        made.execute(
                            f"INSERT INTO {table} VALUES ({','.join('?' * len(row))})", row
                        )
            missing -= here
        made.commit()
    finally:
        made.close()
    if missing:
        raise SystemExit(f"No database has the cards {sorted(missing)}")
    for code in sorted(wanted):
        for scripts in SCRIPTS:
            script = vendor / "CardScripts" / scripts / f"c{code}.lua"
            if script.exists():
                shutil.copyfile(script, folder / script.name)
                break
    return len(wanted)


def lists(
    events: Path,
    lflist: Path,
    each: int = 3,
    decks: tuple[str, ...] = DECKS,
    policies: Path = POLICIES,
) -> list[dict[str, Any]]:
    """The lists taken, in the decks' order and in each as they were taken."""
    named, copies = names(policies), allowed(lflist)
    kinds = dict(_read(policies / "vendor/BabelCdb/cards.cdb", "SELECT id, type FROM datas"))
    legal: dict[str, int] = {}
    for code in sorted(copies, reverse=True):
        if code in named:
            legal[named[code]] = code
    found: dict[str, list[dict[str, Any]]] = {deck: [] for deck in decks}
    for path in sorted(events.glob("event-*.json")):
        event = json.loads(path.read_text(encoding="utf-8"))
        about = event["eventInfo"]
        for deck in event["decks"]:
            if deck["deck"] not in found or about["platform"] == "IRL" or not deck.get("ydk"):
                continue
            main, extra = ydk_decks(deck["ydk"])
            held = Counter(named.get(code, "?") for code in (main + extra).elements())
            if any(
                name not in legal or count > copies[legal[name]] for name, count in held.items()
            ):
                continue
            if any(kinds.get(code, 0) & OF_EXTRA_DECK for code in main) or main.total() < 40:
                continue
            if "Metamorphosis" in held and not extra:
                continue
            found[deck["deck"]].append(
                {
                    "number": int(deck["id"]),
                    "deck": deck["deck"],
                    "date": str(about["date"])[:10],
                    "players": int(about["size"] or 0),
                    "place": int(deck["place"]),
                    "main": Counter(legal[named[code]] for code in main.elements()),
                    "extra": Counter(legal[named[code]] for code in extra.elements()),
                }
            )
    taken: list[dict[str, Any]] = []
    for deck in decks:
        own: list[dict[str, Any]] = []
        for one in sorted(
            found[deck], key=lambda one: (one["place"], -one["players"], one["number"])
        ):
            if len(own) == each:
                break
            if all((one["main"] - other["main"]).total() >= OTHER_CARDS for other in own):
                own.append(one)
        if len(own) < each:
            raise SystemExit(f"{deck}: {len(own)} lists apart enough, not {each}")
        taken += own
    return taken


def suites(folder: Path, games: int) -> dict[str, dict[str, Any]]:
    """The readings' suites, by file name."""
    own = sorted(path.stem for path in folder.glob("tl-*.ydk"))

    def suite(name: str, policy: str) -> dict[str, Any]:
        cases = [
            {
                "name": f"{one}-vs-lists",
                "learner": one,
                "opponent": ",".join(own),
                "opponent_policy": policy,
                "games": games,
            }
            for one in own
        ]
        return {"name": name, "primary": cases[0]["name"], "cases": cases}

    return {
        "pilots.json": suite("goat-pilots", "ygo-policies"),
        "itself.json": suite("goat-itself", "checkpoint"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parts = parser.add_subparsers(dest="part", required=True)
    of_cards = parts.add_parser("cards")
    of_cards.add_argument("lflist", type=Path)
    of_cards.add_argument("folder", type=Path)
    of_lists = parts.add_parser("lists")
    of_lists.add_argument("events", type=Path)
    of_lists.add_argument("lflist", type=Path)
    of_lists.add_argument("folder", type=Path)
    of_lists.add_argument("--each", type=int, default=3)
    of_lists.add_argument("--decks", default=",".join(DECKS))
    of_suites = parts.add_parser("suites")
    of_suites.add_argument("lists", type=Path)
    of_suites.add_argument("folder", type=Path)
    of_suites.add_argument("--games", type=int, default=16)
    args = parser.parse_args()
    if args.part == "suites":
        args.folder.mkdir(parents=True, exist_ok=True)
        for name, suite in suites(args.lists, args.games).items():
            (args.folder / name).write_text(json.dumps(suite, indent=1) + "\n", encoding="utf-8")
            print(args.folder / name)
        return
    if args.part == "cards":
        print(f"{cards(args.lflist, args.folder)} old wordings into {args.folder}")
        return
    taken = lists(args.events, args.lflist, args.each, tuple(args.decks.split(",")))
    args.folder.mkdir(parents=True)
    rows = ["list\tdeck\tdate\tplayers\tplace"]
    for one in taken:
        name = f"tl-{one['number']:05d}"
        source = f"https://www.duelingmeta.org deck {one['number']}"
        (args.folder / f"{name}.ydk").write_text(
            ydk(one["main"], one["extra"], source), encoding="utf-8"
        )
        rows.append(f"{name}\t{one['deck']}\t{one['date']}\t{one['players']}\t{one['place']}")
    (args.folder / "lists.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

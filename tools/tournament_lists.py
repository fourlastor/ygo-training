"""The tournament lists of 2010-11 a network from nothing trains on, and the suites it is read
on (experiments/2026-12-11-from-nothing-tournament-lists.md).

`fetch FOLDER`: DuelingMeta's top cuts of the official events of 2010-11 played in person
(`DUELINGMETA`, `PERIOD`), each event as the site serves it, `event-ID.json`, into FOLDER,
outside the repository: they name players. A request a second.

`stage SOURCE FOLDER [--duelingmeta EVENTS]`: from SOURCE, the collection's records
(analysis/meta-decks-2011/decks.json, outside the repository: its records name players), the
lists the run trains, each written to FOLDER as `tl-NNNNN.ydk` by its record's number
(`deck-NNNNN`), and FOLDER/lists.tsv: each list's record, event, date, placing and source
page, no player's name. With EVENTS, a folder `fetch` filled, DuelingMeta's lists after the
collection's, each `tl-NNNNN` by the site's number of the deck (from 2,981; the collection's
end at 515), its placing the site's place (9 for the 9th to the 16th). FOLDER is then what
`YGO_EXTRA_DECKS` names. A list is staged where, in this order:
- it is whole: every card of its Main and Extra Deck resolved to a card, a Main Deck of 40
  to 60 cards and an Extra Deck of 15 at most;
- the engine plays it: every card in its database, with a script where it needs one;
- no list before it, in SOURCE or among DuelingMeta's before it, holds the same cards, a
  printing read as the card it prints;
- it placed at an official event (`official`): a YCS (or a Shonen Jump Championship before
  them), a WCQ or national championship, the World or the Asian Championship, or a regional,
  played in person; local, shop and online events are left out as of unknown strength
  (agreed on 2026-12-11);
- it holds no card that names a card, left out as the pool's are (agreed on 2026-11-16,
  experiments/2026-11-02-expanded-pool.md): a name chosen from some four thousand, and an
  update some four times as long.
Told: how many lists each step leaves, and the cards that name a card.

`stage-unseen SOURCE FOLDER [--duelingmeta EVENTS]`: the lists left out only as unofficial,
those that pass every other step and name no card, written to FOLDER as `stage` writes the
lists the run trains: lists of 2010-11 that neither the run nor the pool's networks trained
on, of cards both know as well (agreed on 2026-12-13). FOLDER is another than the run's, so
that its lists are only named where a reading plays them.

`nearest FOLDER`: each staged list's nearest deck of the pool, by the Jaccard index of their
Main Decks' cards (printings read as their cards), and how many lists are nearest each, the
decks the run is read on (`READ_ON`) first.

`suites FOLDER OUT`: the readings' suites, into OUT:
- `pairings.json`: every ordered pairing of `READ_ON`, mirrors too, GAMES games each, the
  seats in turn, against the checkpoint held in the other seat: a case for each deck in the
  network's seat, against every deck of them;
- `pilots.json`: the same against each deck's pilot;
- `champion-DECK.json`: the pairings where the other seat plays DECK, for its champion, a case
  for each deck in the network's seat. Played with `--seed` the seed of `pairings.json` and
  its `seed_offset`, ten thousand for each deck before DECK among `READ_ON`, its games are
  dealt as theirs in `pairings.json` (ygo_training/orchestration.py,
  `evaluation_assignments`: a case's deals by its place, then each opponent's by its own);
- `lists.json`: each staged list against EACH others drawn by SEED, the seats in turn, a game
  from each, against the checkpoint held.
With `--read-on`, the pairings of those decks alone, for a trial.

`unseen-suite FOLDER OUT`: OUT/unseen.json, each list `stage-unseen` wrote to FOLDER against
every other, UNSEEN_GAMES games each, the seats in turn, against the checkpoint held: a case
for each list in the network's seat, its games enough for a case to fill a measure's round.

    uv run python tools/tournament_lists.py fetch ~/ygo-training/duelingmeta-2010-11
    uv run python tools/tournament_lists.py stage analysis/meta-decks-2011/decks.json \\
        ~/ygo-training/tournament-lists-2011 --duelingmeta ~/ygo-training/duelingmeta-2010-11
    uv run python tools/tournament_lists.py suites ~/ygo-training/tournament-lists-2011 \\
        analysis/gen-3/from-nothing/suites
    uv run python tools/tournament_lists.py stage-unseen analysis/meta-decks-2011/decks.json \\
        ~/ygo-training/tournament-lists-2011-unseen
    uv run python tools/tournament_lists.py unseen-suite \\
        ~/ygo-training/tournament-lists-2011-unseen analysis/gen-3/from-nothing/suites
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rogue_duelist_decks import (
    POLICIES,
    TYPE_MONSTER,
    card_kinds,
    load_list,
    names_a_card,
    needs_script,
    scripted,
)

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"tl-(\d{5})")
# A monster of the Extra Deck: Fusion, Synchro, Xyz or Link.
OF_EXTRA_DECK = 0x40 | 0x2000 | 0x800000 | 0x4000000
# The pool's own lists of the archetypes the tournament lists play, nearest them by archetype
# rather than by staples or a shared engine (agreed on 2026-12-10 and 2026-12-11; Infernity,
# the Frog deck game-0040 and the Dragon deck game-0232 with DuelingMeta's lists): where gen 1
# and gen 2 are at home. The run never trains on them.
READ_ON = (
    "agents",
    "blackwing",
    "chaos",
    "game-0040",
    "game-0232",
    "gladiator",
    "gravekeeper",
    "infernity",
    "lightsworn",
    "machina",
    "macro-dd",
    "monarch",
    "quickdraw-plant",
    "scrap",
    "six-samurai",
    "x-saber",
    "zombie",
)
# An event of the official circuit, by its name in the records: a YCS (once the Shonen Jump
# Championship Series), a WCQ or a national championship, the World or the Asian Championship,
# a regional.
OFFICIAL = re.compile(
    r"ycs|championship series|wcq|world championship|national championship|"
    r"european championship|asian championship|regional|\bsjc\b|shonen jump",
    re.IGNORECASE,
)
# DuelingMeta (www.duelingmeta.org): the top cuts of the circuit's events, every deck's list
# as a YDK of passcodes; checked against the collection on 2026-12-11, where both hold a
# list, and its lists added to it (agreed on 2026-12-11).
DUELINGMETA = "https://www.duelingmeta.org"
PERIOD = ("2010-01-01", "2011-12-31")
AGENT = "Mozilla/5.0 (compatible; tournament-lists)"
# An event so named but played online, on a simulator: not the circuit's.
ONLINE = re.compile(r"online", re.IGNORECASE)
GAMES = 16
EACH = 8
UNSEEN_GAMES = 4
SEED = 2012
STEPS = ("whole", "played", "distinct", "official", "names no card")


def aliases(policies: Path = POLICIES) -> dict[int, int]:
    """Each printing of the database by its code, the card it prints."""
    database = sqlite3.connect(f"file:{policies / 'vendor/BabelCdb/cards.cdb'}?mode=ro", uri=True)
    try:
        return dict(database.execute("SELECT id, alias FROM datas WHERE alias != 0"))
    finally:
        database.close()


def card_names(policies: Path = POLICIES) -> dict[int, str]:
    database = sqlite3.connect(f"file:{policies / 'vendor/BabelCdb/cards.cdb'}?mode=ro", uri=True)
    try:
        return dict(database.execute("SELECT id, name FROM texts"))
    finally:
        database.close()


def decks_of(record: dict[str, Any]) -> tuple[Counter[int], Counter[int]] | None:
    """A record's Main and Extra Deck, or none where a card of them is not resolved."""
    main: Counter[int] = Counter()
    extra: Counter[int] = Counter()
    for card in record["cards"]:
        if card["section"] not in ("main", "extra"):
            continue
        if not card.get("passcode"):
            return None
        (main if card["section"] == "main" else extra)[int(card["passcode"])] += int(card["copies"])
    return main, extra


def official(record: dict[str, Any]) -> bool:
    """Whether a list placed at an official event, played in person."""
    event = str(record.get("event") or "")
    return (
        record.get("source_type") == "historical_tournament"
        and bool(OFFICIAL.search(event))
        and not ONLINE.search(event)
    )


Key = tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]


class Steps:
    """The steps a list passes to be staged (`STEPS`), in order. The lists seen are kept from
    one source to the next, so a list is distinct of every list before it in either. Those
    left out only as unofficial, naming no card, are kept in `unofficial`, as `run` keeps
    those it stages."""

    def __init__(self, policies: Path = POLICIES) -> None:
        self.kinds = card_kinds(policies)
        self.scripts = policies / "vendor/CardScripts"
        self.have = scripted(self.scripts)
        self.alias = aliases(policies)
        self.seen: set[Key] = set()
        self.naming: dict[int, bool] = {}
        self.unofficial: list[tuple[Any, Counter[int], Counter[int]]] = []

    def card(self, code: int) -> int:
        return self.alias.get(code, code)

    def names(self, code: int) -> bool:
        if code not in self.naming:
            self.naming[code] = names_a_card(self.scripts, code) or names_a_card(
                self.scripts, self.card(code)
            )
        return self.naming[code]

    def run(
        self, lists: Iterable[tuple[Any, tuple[Counter[int], Counter[int]] | None, bool]]
    ) -> tuple[list[tuple[Any, Counter[int], Counter[int]]], dict[str, int], Counter[int]]:
        """Of LISTS, each a list's record, its Main and Extra Deck (none where a card of them
        is not resolved) and whether it placed at an official event: those staged, how many
        each step leaves, and the cards that name a card in the lists that reach the last
        step, by lists."""
        left: dict[str, int] = dict.fromkeys(STEPS, 0)
        named: Counter[int] = Counter()
        kept = []
        for record, decks, at_official in lists:
            if decks is None:
                continue
            main, extra = decks
            if not 40 <= sum(main.values()) <= 60 or sum(extra.values()) > 15:
                continue
            left["whole"] += 1
            codes = list(main) + list(extra)
            if not all(
                code in self.kinds and (code in self.have or not needs_script(self.kinds[code]))
                for code in codes
            ):
                continue
            left["played"] += 1
            key = tuple(tuple(sorted(_read(part, self.card).items())) for part in (main, extra))
            if key in self.seen:
                continue
            self.seen.add(key)
            left["distinct"] += 1
            naming_here = sorted({self.card(code) for code in codes if self.names(code)})
            if not at_official:
                if not naming_here:
                    self.unofficial.append((record, main, extra))
                continue
            left["official"] += 1
            if naming_here:
                named.update(naming_here)
                continue
            left["names no card"] += 1
            kept.append((record, main, extra))
        return kept, left, named


def selected(
    records: list[dict[str, Any]], policies: Path = POLICIES, steps: Steps | None = None
) -> tuple[list[tuple[dict[str, Any], Counter[int], Counter[int]]], dict[str, int], Counter[int]]:
    """The collection's lists the run trains, each with its Main and Extra Deck; how many each
    step leaves; and the cards that name a card in the lists that reach the last step, by
    lists."""
    steps = steps or Steps(policies)
    return steps.run((record, decks_of(record), official(record)) for record in records)


def ydk_decks(text: str) -> tuple[Counter[int], Counter[int]]:
    """A YDK's Main and Extra Deck, by passcode; its Side Deck left out."""
    main: Counter[int] = Counter()
    extra: Counter[int] = Counter()
    part: Counter[int] | None = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#main"):
            part = main
        elif line.startswith("#extra"):
            part = extra
        elif line.startswith("!side"):
            part = None
        elif line.isdigit() and part is not None:
            part[int(line)] += 1
    return main, extra


def circuit(info: dict[str, Any], period: tuple[str, str] = PERIOD) -> bool:
    """Whether a DuelingMeta event is of the official circuit, played in person in PERIOD."""
    name = str(info.get("name") or "")
    return (
        info.get("platform") == "IRL"
        and period[0] <= str(info.get("date") or "")[:10] <= period[1]
        and bool(OFFICIAL.search(name))
        and not ONLINE.search(name)
    )


def duelingmeta(
    folder: Path,
) -> list[tuple[dict[str, Any], tuple[Counter[int], Counter[int]] | None, bool]]:
    """The lists of the events in FOLDER (`fetch`), each with its record, its decks and whether
    its event is of the circuit in `PERIOD`, by event date, event, place and deck. A record
    names no player."""
    found = []
    for path in sorted(folder.glob("event-*.json")):
        event = json.loads(path.read_text(encoding="utf-8"))
        info = event["eventInfo"]
        at_official = circuit(info)
        for deck in event["decks"]:
            number = int(deck["id"])
            if not 516 <= number <= 99_999:
                raise SystemExit(
                    f"A DuelingMeta deck's number is not one of five figures: {number}"
                )
            record = {
                "name": f"tl-{number:05d}",
                "record": f"duelingmeta-{number}",
                "event": info.get("name"),
                "date": str(info.get("date") or "")[:10],
                "placing": str(deck.get("place") or ""),
                "source": f"{DUELINGMETA}/events/{info['id']}",
                "order": (
                    str(info.get("date") or ""),
                    str(info["id"]),
                    int(deck.get("place") or 0),
                    number,
                ),
            }
            ydk = deck.get("ydk")
            found.append((record, ydk_decks(ydk) if ydk else None, at_official))
    return sorted(found, key=lambda entry: entry[0]["order"])


def fetch(
    folder: Path,
    period: tuple[str, str] = PERIOD,
    get: Callable[[str], bytes] | None = None,
    pause: float = 1.0,
) -> list[dict[str, Any]]:
    """DuelingMeta's events of the circuit in PERIOD, each written to FOLDER as the site serves
    it, a request every PAUSE seconds; the events, as listed."""

    def fetched(url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=60) as answer:
            return answer.read()

    get = get or fetched
    events = json.loads(get(f"{DUELINGMETA}/api/events"))["events"]
    chosen = sorted((e for e in events if circuit(e, period)), key=lambda e: (e["date"], e["id"]))
    folder.mkdir(parents=True, exist_ok=True)
    for event in chosen:
        time.sleep(pause)
        body = get(f"{DUELINGMETA}/api/events/{event['id']}")
        json.loads(body)
        (folder / f"event-{event['id']}.json").write_bytes(body)
    return chosen


def _read(part: Counter[int], card: Any) -> Counter[int]:
    """A deck's copies, each printing read as its card."""
    read: Counter[int] = Counter()
    for code, copies in part.items():
        read[card(code)] += copies
    return read


def list_name(record: dict[str, Any]) -> str:
    match = re.fullmatch(r"deck-(\d{5})", str(record["deck_id"]))
    if match is None:
        raise SystemExit(f"A record's number is not deck-NNNNN: {record['deck_id']!r}")
    return f"tl-{match.group(1)}"


def ydk(main: Counter[int], extra: Counter[int], source: str) -> str:
    lines = [f"#created by tools/tournament_lists.py from {source}", "#main"]
    lines += [str(code) for code, copies in main.items() for _ in range(copies)]
    lines.append("#extra")
    lines += [str(code) for code, copies in extra.items() for _ in range(copies)]
    lines.append("!side")
    return "\n".join(lines) + "\n"


def clean(text: Any) -> str:
    return " ".join(str(text or "").split())


Row = tuple[str, Any, Any, Any, Any, Any, Counter[int], Counter[int]]


def collection_rows(kept: list[tuple[dict[str, Any], Counter[int], Counter[int]]]) -> list[Row]:
    """The collection's lists as they are staged: name, record, event, date, placing, source
    page, Main and Extra Deck."""
    return [
        (
            list_name(record),
            record["deck_id"],
            record.get("event"),
            record.get("date"),
            record.get("placing"),
            record.get("source_url"),
            main,
            extra,
        )
        for record, main, extra in kept
    ]


def duelingmeta_rows(kept: list[tuple[dict[str, Any], Counter[int], Counter[int]]]) -> list[Row]:
    """DuelingMeta's lists as they are staged, as `collection_rows`."""
    return [
        (
            record["name"],
            record["record"],
            record["event"],
            record["date"],
            record["placing"],
            record["source"],
            main,
            extra,
        )
        for record, main, extra in kept
    ]


def written(folder: Path, rows: list[Row]) -> None:
    """Each row's list into FOLDER as `NAME.ydk`, and FOLDER/lists.tsv; refused where two
    lists would have one name or FOLDER holds a list the rows do not."""
    names = [row[0] for row in rows]
    if len(set(names)) != len(names):
        raise SystemExit("two lists would be staged under one name")
    folder.mkdir(parents=True, exist_ok=True)
    stale = {path.stem for path in folder.glob("tl-*.ydk")} - set(names)
    if stale:
        raise SystemExit(f"{folder} holds lists this staging does not: {sorted(stale)[:5]}")
    table = ["name\trecord\tevent\tdate\tplacing\tsource"]
    for name, record, event, date, placing, url, main, extra in rows:
        (folder / f"{name}.ydk").write_text(ydk(main, extra, record), encoding="utf-8")
        table.append("\t".join(clean(value) for value in (name, record, event, date, placing, url)))
    (folder / "lists.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")


def stage(
    source: Path, folder: Path, policies: Path = POLICIES, events: Path | None = None
) -> dict[str, Any]:
    """Write the lists the run trains into FOLDER, the collection's and, with EVENTS, then
    DuelingMeta's; and what was left at each step of each."""
    records = json.loads(source.read_text(encoding="utf-8"))
    steps = Steps(policies)
    names = card_names(policies)
    kept, left, named = selected(records, policies, steps)
    rows = collection_rows(kept)
    told: dict[str, Any] = {
        "records": len(records),
        "left": left,
        "names a card": {names.get(code, str(code)): count for code, count in named.most_common()},
    }
    if events is not None:
        theirs = duelingmeta(events)
        kept_theirs, left_theirs, named_theirs = steps.run(theirs)
        rows += duelingmeta_rows(kept_theirs)
        told["duelingmeta"] = {
            "events": len({record["source"] for record, _, _ in theirs}),
            "of the circuit": len({record["source"] for record, _, at in theirs if at}),
            "lists": len(theirs),
            "left": left_theirs,
            "names a card": {
                names.get(code, str(code)): count for code, count in named_theirs.most_common()
            },
            "staged": len(kept_theirs),
        }
    written(folder, rows)
    told["staged"] = len(rows)
    return told


def stage_unseen(
    source: Path, folder: Path, policies: Path = POLICIES, events: Path | None = None
) -> dict[str, Any]:
    """Write the lists left out only as unofficial, naming no card, into FOLDER, as `stage`
    writes the lists the run trains: the collection's and, with EVENTS, then DuelingMeta's,
    through the same steps in the same order; and how many there are of each."""
    records = json.loads(source.read_text(encoding="utf-8"))
    steps = Steps(policies)
    selected(records, policies, steps)
    rows = collection_rows(steps.unofficial)
    told: dict[str, Any] = {"records": len(records), "collection": len(rows)}
    if events is not None:
        steps.unofficial = []
        steps.run(duelingmeta(events))
        rows += duelingmeta_rows(steps.unofficial)
        told["duelingmeta"] = len(steps.unofficial)
    written(folder, rows)
    told["staged"] = len(rows)
    return told


def staged(folder: Path) -> list[str]:
    """The lists staged in FOLDER, by name."""
    return sorted(path.stem for path in folder.glob("tl-*.ydk") if NAME.fullmatch(path.stem))


def main_decks(folder: Path, policies: Path = POLICIES) -> dict[str, Counter[int]]:
    """The Main Deck of each list staged in FOLDER, its copies by card, a printing read as the
    card it prints: every card the list names but those of the Extra Deck, whichever Deck it
    names them in, as the engine deals it."""
    kinds, alias = card_kinds(policies), aliases(policies)

    def of_main(code: int) -> bool:
        return not (kinds[code] & TYPE_MONSTER and kinds[code] & OF_EXTRA_DECK)

    found = {}
    for name in staged(folder):
        main, extra = ydk_decks((folder / f"{name}.ydk").read_text(encoding="utf8"))
        listed = _read(main + extra, lambda code: alias.get(code, code))
        found[name] = Counter({code: copies for code, copies in listed.items() if of_main(code)})
    return found


def nearest(folder: Path, policies: Path = POLICIES) -> dict[str, Any]:
    """Each staged list's nearest deck of the pool, and the lists nearest each deck."""
    from ygo_training.environment import Environment

    alias = aliases(policies)
    pool = {
        name: {alias.get(code, code) for code in entry["main"]}
        for name, entry in Environment(str(ROOT)).decks.items()
        if not NAME.fullmatch(name) and not name.startswith("rd-")
    }
    found = {}
    for name in staged(folder):
        cards = {alias.get(code, code) for code in load_list(folder / f"{name}.ydk")["main"]}
        best = max(sorted(pool), key=lambda deck: len(cards & pool[deck]) / len(cards | pool[deck]))
        found[name] = (best, len(cards & pool[best]) / len(cards | pool[best]))
    counts = Counter(deck for deck, _ in found.values())
    return {
        "lists": found,
        "read on": {deck: counts[deck] for deck in READ_ON},
        "others": {deck: count for deck, count in counts.most_common() if deck not in READ_ON},
    }


def suites(
    lists: list[str],
    games: int = GAMES,
    each: int = EACH,
    seed: int = SEED,
    read_on: tuple[str, ...] = READ_ON,
) -> dict[str, Any]:
    """The readings' suites, by file name."""
    if games < 2 or games % 2:
        raise SystemExit(f"a pairing plays an even number of games, not {games}")
    if not 0 < each < len(lists):
        raise SystemExit(f"each list meets from 1 to {len(lists) - 1} others, not {each}")
    if not read_on or len(set(read_on)) != len(read_on):
        raise SystemExit("the decks read on are named once each")
    every = ",".join(read_on)

    def pairings(policy: str) -> list[dict[str, Any]]:
        return [
            {
                "name": f"{deck}-vs-read-on",
                "learner": deck,
                "opponent": every,
                "opponent_policy": policy,
                "games": games,
            }
            for deck in read_on
        ]

    made = {
        "pairings.json": {
            "name": "from-nothing-pairings",
            "primary": f"{read_on[0]}-vs-read-on",
            "cases": pairings("checkpoint"),
        },
        "pilots.json": {
            "name": "from-nothing-pilots",
            "primary": f"{read_on[0]}-vs-read-on",
            "cases": pairings("ygo-policies"),
        },
    }
    for other_place, other in enumerate(read_on):
        made[f"champion-{other}.json"] = {
            "name": f"from-nothing-champion-{other}",
            "primary": f"{read_on[0]}-vs-{other}",
            # Added to the seed of pairings.json, the deals of its games there.
            "seed_offset": other_place * 10_000,
            "cases": [
                {
                    "name": f"{deck}-vs-{other}",
                    "learner": deck,
                    "opponent": other,
                    "opponent_policy": "checkpoint",
                    "games": games,
                    # Dealt as the case of this deck in pairings.json.
                    "seed_index": place,
                }
                for place, deck in enumerate(read_on)
            ],
        }
    drawn = random.Random(seed)
    made["lists.json"] = {
        "name": "from-nothing-lists",
        "primary": f"{lists[0]}-vs-lists",
        "cases": [
            {
                "name": f"{name}-vs-lists",
                "learner": name,
                "opponent": ",".join(sorted(drawn.sample([o for o in lists if o != name], each))),
                "opponent_policy": "checkpoint",
                "games": 2,
            }
            for name in lists
        ],
    }
    return made


def unseen_suite(lists: list[str], games: int = UNSEEN_GAMES) -> dict[str, Any]:
    """The suite of the lists `stage-unseen` staged: each against every other, GAMES games
    each, the seats in turn, against the checkpoint held."""
    if games < 2 or games % 2:
        raise SystemExit(f"a pairing plays an even number of games, not {games}")
    if len(lists) < 2:
        raise SystemExit("the lists unseen are read two at least")
    return {
        "name": "from-nothing-unseen",
        "primary": f"{lists[0]}-vs-unseen",
        "cases": [
            {
                "name": f"{name}-vs-unseen",
                "learner": name,
                "opponent": ",".join(other for other in lists if other != name),
                "opponent_policy": "checkpoint",
                "games": games,
            }
            for name in lists
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetching = commands.add_parser("fetch")
    fetching.add_argument("folder", type=Path)
    staging = commands.add_parser("stage")
    staging.add_argument("source", type=Path)
    staging.add_argument("folder", type=Path)
    staging.add_argument("--duelingmeta", type=Path, help="a folder of DuelingMeta's events")
    unseen = commands.add_parser("stage-unseen")
    unseen.add_argument("source", type=Path)
    unseen.add_argument("folder", type=Path)
    unseen.add_argument("--duelingmeta", type=Path, help="a folder of DuelingMeta's events")
    near = commands.add_parser("nearest")
    near.add_argument("folder", type=Path)
    made = commands.add_parser("suites")
    made.add_argument("folder", type=Path)
    made.add_argument("out", type=Path)
    made.add_argument("--games", type=int, default=GAMES)
    made.add_argument("--each", type=int, default=EACH)
    made.add_argument("--seed", type=int, default=SEED)
    made.add_argument("--read-on", help="the decks read on, by commas (default: READ_ON)")
    unseen_made = commands.add_parser("unseen-suite")
    unseen_made.add_argument("folder", type=Path)
    unseen_made.add_argument("out", type=Path)
    unseen_made.add_argument("--games", type=int, default=UNSEEN_GAMES)
    args = parser.parse_args()
    if args.command == "fetch":
        chosen = fetch(args.folder)
        for event in chosen:
            print(event["date"][:10], event["id"], event["name"])
        print(f"{len(chosen)} events written to {args.folder}")
    elif args.command == "stage":
        print(json.dumps(stage(args.source, args.folder, events=args.duelingmeta), indent=2))
    elif args.command == "stage-unseen":
        print(json.dumps(stage_unseen(args.source, args.folder, events=args.duelingmeta), indent=2))
    elif args.command == "unseen-suite":
        lists = staged(args.folder)
        if not lists:
            raise SystemExit(f"no list is staged in {args.folder}")
        args.out.mkdir(parents=True, exist_ok=True)
        suite = unseen_suite(lists, args.games)
        (args.out / "unseen.json").write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
        print(f"{len(lists)} lists; {args.out / 'unseen.json'} written")
    elif args.command == "nearest":
        found = nearest(args.folder)
        print(json.dumps({key: found[key] for key in ("read on", "others")}, indent=2))
    else:
        lists = staged(args.folder)
        if not lists:
            raise SystemExit(f"no list is staged in {args.folder}")
        args.out.mkdir(parents=True, exist_ok=True)
        read_on = tuple(args.read_on.split(",")) if args.read_on else READ_ON
        for file, suite in suites(lists, args.games, args.each, args.seed, read_on).items():
            (args.out / file).write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
        print(f"{len(lists)} lists; suites written to {args.out}")


if __name__ == "__main__":
    main()

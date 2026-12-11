"""The tournament lists of 2010-11 a network from nothing trains on, and the suites it is read
on (experiments/2026-12-11-from-nothing-tournament-lists.md).

`stage SOURCE FOLDER`: from SOURCE, the collection's records (analysis/meta-decks-2011/
decks.json, outside the repository: its records name players), the lists the run trains,
each written to FOLDER as `tl-NNNNN.ydk` by its record's number (`deck-NNNNN`), and
FOLDER/lists.tsv: each list's record, event, date, placing and source page, no player's
name. FOLDER is then what `YGO_EXTRA_DECKS` names. A list is staged where, in this order:
- it is whole: every card of its Main and Extra Deck resolved to a card, a Main Deck of 40
  to 60 cards and an Extra Deck of 15 at most;
- the engine plays it: every card in its database, with a script where it needs one;
- no list before it in SOURCE holds the same cards, a printing read as the card it prints;
- it placed at an official event (`official`): a YCS, a WCQ or national championship, the
  World or the Asian Championship, or a regional, played in person; local, shop and online
  events are left out as of unknown strength (agreed on 2026-12-11);
- it holds no card that names a card, left out as the pool's are (agreed on 2026-11-16,
  experiments/2026-11-02-expanded-pool.md): a name chosen from some four thousand, and an
  update some four times as long.
Told: how many lists each step leaves, and the cards that name a card.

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

    uv run python tools/tournament_lists.py stage analysis/meta-decks-2011/decks.json \\
        ~/ygo-training/tournament-lists-2011
    uv run python tools/tournament_lists.py suites ~/ygo-training/tournament-lists-2011 \\
        analysis/gen-3/from-nothing/suites
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rogue_duelist_decks import (
    POLICIES,
    card_kinds,
    load_list,
    names_a_card,
    needs_script,
    scripted,
)

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"tl-(\d{5})")
# The pool's own lists of the archetypes the tournament lists play, nearest them by archetype
# rather than by staples or a shared engine (agreed on 2026-12-10 and 2026-12-11): where gen 1
# and gen 2 are at home. The run never trains on them.
READ_ON = (
    "agents",
    "blackwing",
    "chaos",
    "gladiator",
    "gravekeeper",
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
    r"european championship|asian championship|regional",
    re.IGNORECASE,
)
# An event so named but played online, on a simulator: not the circuit's.
ONLINE = re.compile(r"online", re.IGNORECASE)
GAMES = 16
EACH = 8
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


def selected(
    records: list[dict[str, Any]], policies: Path = POLICIES
) -> tuple[list[tuple[dict[str, Any], Counter[int], Counter[int]]], dict[str, int], Counter[int]]:
    """The lists the run trains, each with its Main and Extra Deck; how many each step leaves;
    and the cards that name a card in the lists that reach the last step, by lists."""
    kinds = card_kinds(policies)
    scripts = policies / "vendor/CardScripts"
    have = scripted(scripts)
    alias = aliases(policies)
    left: dict[str, int] = dict.fromkeys(STEPS, 0)
    seen: set[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = set()
    naming: dict[int, bool] = {}
    named: Counter[int] = Counter()
    kept = []

    def card(code: int) -> int:
        return alias.get(code, code)

    def names(code: int) -> bool:
        if code not in naming:
            naming[code] = names_a_card(scripts, code) or names_a_card(scripts, card(code))
        return naming[code]

    for record in records:
        decks = decks_of(record)
        if decks is None:
            continue
        main, extra = decks
        if not 40 <= sum(main.values()) <= 60 or sum(extra.values()) > 15:
            continue
        left["whole"] += 1
        codes = list(main) + list(extra)
        if not all(
            code in kinds and (code in have or not needs_script(kinds[code])) for code in codes
        ):
            continue
        left["played"] += 1
        key = tuple(tuple(sorted(_read(part, card).items())) for part in (main, extra))
        if key in seen:
            continue
        seen.add(key)
        left["distinct"] += 1
        if not official(record):
            continue
        left["official"] += 1
        naming_here = sorted({card(code) for code in codes if names(code)})
        if naming_here:
            named.update(naming_here)
            continue
        left["names no card"] += 1
        kept.append((record, main, extra))
    return kept, left, named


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


def stage(source: Path, folder: Path, policies: Path = POLICIES) -> dict[str, Any]:
    """Write the lists the run trains into FOLDER, and what was left at each step."""
    records = json.loads(source.read_text(encoding="utf-8"))
    kept, left, named = selected(records, policies)
    folder.mkdir(parents=True, exist_ok=True)
    stale = {path.stem for path in folder.glob("tl-*.ydk")} - {list_name(r) for r, _, _ in kept}
    if stale:
        raise SystemExit(f"{folder} holds lists this staging does not: {sorted(stale)[:5]}")
    rows = ["name\trecord\tevent\tdate\tplacing\tsource"]
    for record, main, extra in kept:
        name = list_name(record)
        (folder / f"{name}.ydk").write_text(ydk(main, extra, record["deck_id"]), encoding="utf-8")
        rows.append(
            "\t".join(
                clean(value)
                for value in (
                    name,
                    record["deck_id"],
                    record.get("event"),
                    record.get("date"),
                    record.get("placing"),
                    record.get("source_url"),
                )
            )
        )
    (folder / "lists.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    names = card_names(policies)
    return {
        "records": len(records),
        "left": left,
        "names a card": {names.get(code, str(code)): count for code, count in named.most_common()},
        "staged": len(kept),
    }


def staged(folder: Path) -> list[str]:
    """The lists staged in FOLDER, by name."""
    return sorted(path.stem for path in folder.glob("tl-*.ydk") if NAME.fullmatch(path.stem))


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    staging.add_argument("source", type=Path)
    staging.add_argument("folder", type=Path)
    near = commands.add_parser("nearest")
    near.add_argument("folder", type=Path)
    made = commands.add_parser("suites")
    made.add_argument("folder", type=Path)
    made.add_argument("out", type=Path)
    made.add_argument("--games", type=int, default=GAMES)
    made.add_argument("--each", type=int, default=EACH)
    made.add_argument("--seed", type=int, default=SEED)
    made.add_argument("--read-on", help="the decks read on, by commas (default: READ_ON)")
    args = parser.parse_args()
    if args.command == "stage":
        print(json.dumps(stage(args.source, args.folder), indent=2))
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

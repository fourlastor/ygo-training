"""The decisions the shared input crate is held to.

    uv run python tools/model_input_vectors.py \\
        native/ygo-model-input/input/vectors/decisions.json
    uv run python tools/model_input_vectors.py --view full \\
        native/ygo-model-input/input/vectors/told.json

The model's input has one definition: the crates of `native/ygo-model-input`,
which build its arrays for the trainer's library and for whatever else seats
a checkpoint.  This writes what that repository checks itself against:
decisions of real duels and a few made by hand, each as the view the library
reports, with what the library makes of it.  Of every array its name, its
type, its shape and a digest of its bytes are kept, one decision at a time
and all of them padded into one batch; and of every card they name, its row
of the card database.  Any change of what the arrays are then fails there,
and here (`tests/test_model_input_vectors.py`), until the file is written
again.

The decisions of the first file are what a pilot is shown.  Those of the
second are of networks shown all a player can tell (``--view full``,
checkpoint format 21), whose views hold it and are packed into arrays of its
own beside the others.

Run it again, and commit the files there, whenever the input is changed on
purpose.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.views import (
    ACTIVATE,
    HAND,
    MONSTER,
    MONSTER_ZONE,
    PASS,
    SPELL,
    TOGGLE,
    TRAP,
    card,
    choice,
    facts,
    hidden,
    named,
    note,
    told,
    view,
)
from ygo_training.checkpoints import FORMAT_VERSION, FULL_FORMAT
from ygo_training.environment import POLICIES_DIRECTORY, Environment
from ygo_training.schema import MAX_ACTION_MEMBERS, MAX_CARDS, MAX_HISTORY, MAX_NOTES

DATABASE = "vendor/BabelCdb/cards.cdb"
COLUMNS = "id, type, atk, def, level, race, attribute, setcode"
# Decisions kept of one kind: the same question about the same sort of thing.
ALIKE = 1
# Duels played for the decisions, each once by its pilots and once otherwise.
GAMES = 4


def digest(values: np.ndarray) -> str:
    """FNV-1a, 64 bits, of an array's bytes as NumPy keeps them: small
    enough to write again wherever the arrays are built."""
    found = 0xCBF29CE484222325
    for byte in values.tobytes():
        found = ((found ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{found:016x}"


def described(arrays: dict[str, np.ndarray]) -> list[list[Any]]:
    return [
        [name, str(values.dtype), list(values.shape), digest(values)]
        for name, values in arrays.items()
    ]


def played(environment: Environment, games: int, view: str = "shown") -> list[dict[str, Any]]:
    """Decisions of duels over the pool: pilots' games with both seats seen,
    then games a caller plays otherwise than the pilot, which have a
    command's card with the selections it leads to; or the caller's alone,
    in seats shown all a player can tell (``view`` ``full``)."""
    names = sorted(environment.decks)
    found = []
    for game in range(games):
        seated = [names[game * 7 % len(names)], names[(game * 5 + 3) % len(names)]]
        for control in ("pilot", "caller") if view == "shown" else ("caller",):
            seat = {"control": control, **({"observe": True} if control == "pilot" else {})}
            seat |= {"full": True} if view == "full" else {}
            setup = {"seed": 9_300 + game, "decks": seated, "seats": [seat, seat]}
            with environment.start(setup) as episode:
                while True:
                    event = episode.advance()
                    shown = [*event["samples"]]
                    if control == "caller" and event["decision"] is not None:
                        shown.append(event["decision"])
                        answers = len(event["decision"]["choices"])
                        episode.choose((len(found) * 7 + 3) % answers)
                    found.extend(shown)
                    if event["over"] is not None:
                        break
    return found


def kept(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A few decisions of every kind seen."""
    seen: dict[tuple, int] = {}
    chosen = []
    for shown in decisions:
        members = max((len(offered["members"]) for offered in shown["choices"]), default=0)
        kind = (
            shown["question"]["kind"],
            shown["question"]["hint"],
            shown["acting"] is not None,
            min(len(shown["chain"]), 2),
            bool(shown["events"]),
            min(len(shown["choices"]), 6) // 3,
            min(members, 4) // 2,
            min(len(shown["history"]), MAX_HISTORY) // MAX_HISTORY,
            shown["coin_toss"] is not None,
            shown["step"] > 0,
        )
        seen[kind] = seen.get(kind, 0) + 1
        if seen[kind] <= ALIKE:
            chosen.append(shown)
    return chosen


def telling(shown: dict[str, Any]) -> set[tuple]:
    """The kinds of things a decision's view tells beyond the rest of it."""
    more = shown["told"]
    found: set[tuple] = {
        ("asked", more["declares"], more["words"] > 0, more["sum"] > 0, more["exact"]),
        ("activated", *(min(count, 2) for count in more["activated"])),
        ("links", min(len(more["links"]), 3)),
    }
    for lying, known in zip(shown["cards"], more["cards"], strict=True):
        place = (lying["location"], lying["controller"])
        found.add(("came", known["came"], min(known["turns"], 2)))
        found.add(("used", min(known["used"], 2)))
        found |= {
            (name, *place)
            for name in ("summoned", "turned", "negated", "foreign", "seen", "words", "count")
            if known[name]
        }
        # A card made by hand may hold to none of the view's.
        if 0 <= known["holds"] < len(shown["cards"]):
            host = shown["cards"][known["holds"]]
            found.add(("holds", *place, host["location"], host["controller"]))
    for kept_ in more["notes"]:
        worded = 0 if kept_["description"] == 0 else 1 + (kept_["description"] >> 20 > 0)
        about = (kept_["code"] > 0, kept_["location"], worded, kept_["value"] > 0)
        found.add(("note", kept_["kind"], kept_["controller"], kept_["link"] > 0, *about))
        found |= {("negated", kept_["kind"])} if kept_["negated"] else set()
    for offered in shown["choices"]:
        worded = offered["description"]
        if worded and not worded >> 20:
            found.add(("option", shown["question"]["kind"], more["declares"]))
    return found


def covering(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The decisions that tell something of a kind none before them told."""
    seen: set[tuple] = set()
    chosen = []
    for shown in decisions:
        tells = telling(shown)
        if not tells <= seen:
            seen |= tells
            chosen.append(shown)
    return chosen


def told_by_hand() -> list[dict[str, Any]]:
    """What a player can tell at the limits and past them, a monster with
    cards under it, and an announcement of each sort."""
    crowded, plain, unseen = by_hand()
    kinds = (0, 0x21, 0x1021, 0x2021, 0x800021)
    everything = told(
        cards=[
            facts(
                turns=index % 13 - 1,
                came=index % 5,
                summoned=index % 2 == 0,
                turned=index % 3 == 0,
                negated=index % 4 == 0,
                holds=index * 7 % (MAX_CARDS + 14) - 2,
                used=index % 5,
                foreign=index % 5 == 0,
                seen=index % 7 == 0,
                words=index % 6,
                count=index % 9,
                kind=kinds[index % len(kinds)],
                attribute=1 << index % 7,
                race=1 << index % 26,
            )
            for index in range(len(crowded["cards"]))
        ],
        links=[(TRAP << 20) + 19, 0, (MONSTER << 20) + 2],
        notes=[
            note(
                1 + index % 14,
                controller=index % 2,
                code=(0, MONSTER, 4_007, SPELL)[index % 4],
                location=index % 9,
                description=(0, 1_160, 5_000, (SPELL << 20) + index)[index % 4],
                value=(0, 1 << index % 26, 40, 41, 1_000, 100_000)[index % 6],
                link=index % 5,
                negated=index % 3 == 0,
            )
            for index in range(MAX_NOTES + 9)
        ],
        activated=[3, 14],
        words=(SPELL << 20) + 17,
        sum=12_000,
        exact=True,
        declares=3,
    )
    # A monster with two cards under it, one of them named with it, and a
    # card of the other player's that holds to it.
    monster = card(84_013_237, attack=2500, defense=2000, level=4)
    materials = view(
        cards=[
            monster,
            card(SPELL, controller=1, location=4),
            card(MONSTER, location=8, position=0),
            card(TRAP, location=8, position=0),
        ],
        choices=[
            choice(TOGGLE, named(2, location=8), members=[named(0), named(3, TRAP, location=8)]),
            choice(PASS, description=1_160),
        ],
        told=told(
            cards=[
                facts(turns=0, came=3, summoned=True, used=1),
                facts(turns=2, holds=0),
                facts(holds=0),
                facts(holds=0),
            ],
            notes=[note(1, code=monster["code"], location=MONSTER_ZONE, link=1)],
            activated=[1, 0],
        ),
    )
    announced = [
        view(
            question={**view()["question"], "kind": 9 + sort},
            choices=[choice(TOGGLE, description=value) for value in values],
            told=told(declares=sort, words=(TRAP << 20) + 1),
        )
        for sort, values in (
            (1, [1 << bit for bit in (0, 1, 24, 40)]),
            (2, [1 << bit for bit in range(7)]),
            (3, [0, 1, 12, 40, 41, 100, 8_000, 50_000]),
        )
    ]
    return [
        {**crowded, "told": everything},
        {**plain, "told": told()},
        {**unseen, "told": told(cards=[facts(turns=3, came=1), facts()])},
        materials,
        *announced,
    ]


def by_hand() -> list[dict[str, Any]]:
    """What real duels seldom show: the limits, hidden cards, cards named by
    code alone, a coin toss, values with a second half, descriptions of an
    effect."""
    busy = [
        card(code=MONSTER + index % 3, counters=index % 14, battles=index % 5)
        for index in range(MAX_CARDS + 9)
    ]
    busy[3] = hidden()
    busy[5] = card(SPELL, location=HAND, position=0, attack=-2, defense=12_500, level=13)
    busy[6] = card(attacking=True)
    busy[8] = card(attacked=True, chained=True, targeted=True, selected=True, event=True, coin=2)
    busy[9] = card(TRAP, coin=1)
    many = [
        named(index % 11, MONSTER + index % 3, value=index * 70_000 - 5)
        for index in range(MAX_ACTION_MEMBERS + 6)
    ]
    crowded = view(
        cards=busy,
        turn=41,
        turn_player=1,
        step=12,
        life_points=[-300, 16_000],
        piles=[[3, 44], [9, 0], [17, 2], [1, 0], [15, 6]],
        summon_used=True,
        coin_toss=[2, 5],
        chain=[
            {"code": TRAP, "controller": 1, "source": 9, "targets": [6, 8]},
            {"code": SPELL, "controller": 0, "source": -1, "targets": []},
            {"code": MONSTER, "controller": 0, "source": MAX_CARDS + 2, "targets": []},
        ],
        events=[{"card": 400, "code": SPELL, "controller": 1, "location": 5}],
        acting=named(5, SPELL, location=HAND, position=0, value=3, required=True),
        question={
            "kind": 7,
            "forced": True,
            "triggers": True,
            "hint": 23,
            "minimum": 2,
            "maximum": 40,
            "subject": TRAP,
        },
        choices=[
            choice(TOGGLE, named(8), members=many, description=(SPELL << 20) + 19),
            choice(ACTIVATE, named(MAX_CARDS + 4, SPELL, value=-1, required=True), description=7),
            choice(ACTIVATE, named(2, 4_007), members=many[:3]),
            choice(PASS),
        ],
        history=[
            {
                "kind": ACTIVATE,
                "code": MONSTER + index,
                "location": index % 9,
                "description": (index << 20) + index,
            }
            for index in range(MAX_HISTORY + 5)
        ],
    )
    unseen = view(
        cards=[hidden(), hidden(location=HAND)],
        choices=[choice(PASS), choice(ACTIVATE, named(0, 0))],
    )
    return [crowded, view(turn_player=-1, coin_toss=[0, 0]), unseen]


def codes(value: Any) -> set[int]:
    """Every card a view names, by any of the fields that hold a code."""
    if isinstance(value, dict):
        own = {int(value[key]) for key in ("code", "subject") if key in value}
        return own.union(*(codes(inner) for inner in value.values()))
    if isinstance(value, list):
        return set().union(*(codes(inner) for inner in value))
    return set()


def made(environment: Environment, decisions: list[dict[str, Any]]) -> tuple[list, dict]:
    """What the library makes of each decision alone, and of all of them in
    one batch."""
    return [environment.pack(shown) for shown in decisions], environment.batch(decisions)


def vectors(games: int, view: str = "shown") -> dict[str, Any]:
    with Environment(ROOT) as environment:
        found = played(environment, games, view)
        if view == "full":
            decisions = [*covering(found), *told_by_hand()]
        else:
            decisions = [*kept(found), *by_hand()]
        packed, batch = made(environment, decisions)
    wanted = sorted(codes(decisions))
    database = sqlite3.connect(f"file:{ROOT / POLICIES_DIRECTORY / DATABASE}?mode=ro", uri=True)
    rows = [
        list(row)
        for code in wanted
        for row in database.execute(f"SELECT {COLUMNS} FROM datas WHERE id = ?", (code,))
    ]
    database.close()
    return {
        "about": (
            "Decisions as views, with what the crates of this repository make of each: "
            "every array's name, type, shape and the FNV-1a 64 digest of its bytes. "
            "Written by the trainer's tools/model_input_vectors.py; not to be edited."
        ),
        "checkpoint_format": FULL_FORMAT if view == "full" else FORMAT_VERSION,
        "columns": COLUMNS,
        "cards": rows,
        "decisions": [
            {"view": shown, "arrays": described(arrays_)}
            for shown, arrays_ in zip(decisions, packed, strict=True)
        ],
        "batch": described(batch),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--games", type=int, default=GAMES, help="duels played for the decisions")
    parser.add_argument(
        "--view",
        choices=("shown", "full"),
        default="shown",
        help="the decisions of seats shown what a pilot is, or all a player can tell",
    )
    args = parser.parse_args()
    found = vectors(args.games, args.view)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, separators=(",", ":")) + "\n", encoding="utf8")
    kinds = sorted({decision["view"]["question"]["kind"] for decision in found["decisions"]})
    print(
        f"{len(found['decisions'])} decisions (question kinds {kinds}), "
        f"{len(found['cards'])} cards, "
        f"{args.output.stat().st_size / 1e6:.2f} MB: {args.output}"
    )


if __name__ == "__main__":
    main()

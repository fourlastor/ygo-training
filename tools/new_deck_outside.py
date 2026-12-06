"""The champions of new decks against Rogue Duelist's AI, both sides on decks they know
(experiments/2026-12-06-new-deck-champions-against-the-ai.md).

    uv run python tools/new_deck_outside.py DIR --decks rd-0001 rd-0002 rd-0003 \\
        --names 37m-record 16m-record

DIR holds, for each deck, its networks' games against the AI (`DECK/ai-NAME.json`,
tools/outside_duels.py play) and against batch seven on the same decks of the AI's
(`DECK/NAME.json`, `evaluate-suite`), NAME `start` (batch seven itself), `champion` (the
deck's own) and each student of NAMES. A network's gain is its share of the games won less
batch seven's, against each of the other side's decks alike, with its standard error over
them: against the AI on the same deals, and against batch seven on the same deals of its
own. The readings, the decks pooled:

1. *The champion against the AI*: its gain over batch seven, over zero by two standard
   errors (**gains**), under zero by two (**loses**), otherwise **not told apart**.
2. *What carries*: its gain against the AI less three quarters of its gain against batch
   seven, the two by each of the AI's decks, over zero by two (**carries**); less half of
   it under zero by two (**does not carry**); otherwise **not told apart**. Read where its
   gain against batch seven is over zero by two standard errors.
3. *A student against the AI*: its gain less three quarters of the champion's, both against
   the AI on the same deals, over zero by two (**keeps it**); less half of it under zero by
   two (**does not**); otherwise **not told apart**. Read where the first reading gains.

Its games the AI could not finish are told apart and left out.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from deck_clusters import ERRORS, KEEPS, LOSES, pooled, shares, spread

Shares = dict[str, tuple[float, int]]


def against_ai(path: Path) -> tuple[Shares, int]:
    """Our side's share of the games won against each of the AI's decks, draws as half, and
    how many games the AI could not finish, which are left out."""
    won: dict[str, list[float]] = {}
    failed = 0
    for game in json.loads(path.read_text(encoding="utf8"))["games"]:
        if "failed" in game or game.get("failure"):
            failed += 1
            continue
        ours = 1 - game["outside"]
        result = 0.5 if game["winner"] is None else float(game["winner"] == ours)
        won.setdefault(game["theirs"], []).append(result)
    return {o: (sum(r) / len(r), len(r)) for o, r in won.items()}, failed


def gaps(
    ours: Shares, start: Shares, fraction: float = 0.0,
    theirs: Shares | None = None, their_start: Shares | None = None,
) -> dict[str, float]:  # fmt: skip
    """Each opponent's gain of ``ours`` over ``start``, less ``fraction`` of ``theirs``'s
    over ``their_start`` where they are given."""
    found = {}
    for o in ours:
        if o not in start:
            continue
        gap = ours[o][0] - start[o][0]
        if theirs is not None and their_start is not None:
            if o not in theirs or o not in their_start:
                continue
            gap -= fraction * (theirs[o][0] - their_start[o][0])
        found[o] = gap
    return found


def each_alike(values: dict[str, float]) -> tuple[float, float]:
    """The mean of ``values``, each opponent alike, and its standard error over them."""
    return spread(values, {}, False)


def level(found: Shares) -> float:
    return sum(share for share, _ in found.values()) / len(found) if found else math.nan


def marked(value: tuple[float, float], over: str, under: str) -> str:
    if value[0] - ERRORS * value[1] > 0.0:
        return over
    if value[0] + ERRORS * value[1] < 0.0:
        return under
    return "not told apart"


def kept_marked(keeps: tuple[float, float], loses: tuple[float, float], words: tuple[str, str]):
    if keeps[0] - ERRORS * keeps[1] >= 0.0:
        return words[0]
    if loses[0] + ERRORS * loses[1] <= 0.0:
        return words[1]
    return "not told apart"


def new_deck_outside(directory: Path, decks: list[str], names: list[str]) -> dict[str, Any]:
    """The readings of the champions of ``decks`` and the students ``names`` against the AI,
    beside batch seven on the same decks of the AI's."""
    result: dict[str, Any] = {"decks": {}, "pooled": {}}
    lists: dict[str, list[tuple[float, float]]] = {}

    def add(key: str, value: tuple[float, float]) -> tuple[float, float]:
        lists.setdefault(key, []).append(value)
        return value

    for deck in decks:
        place = directory / deck
        if not (place / "ai-start.json").is_file() or not (place / "ai-champion.json").is_file():
            continue
        start_ai, failed_start = against_ai(place / "ai-start.json")
        champion_ai, failed_champion = against_ai(place / "ai-champion.json")
        told: dict[str, Any] = {
            "levels": {"start": level(start_ai), "champion": level(champion_ai)},
            "failed": {"start": failed_start, "champion": failed_champion},
            "champion against the AI": add("champion", each_alike(gaps(champion_ai, start_ai))),
        }
        if (place / "start.json").is_file() and (place / "champion.json").is_file():
            start, champion = shares(place / "start.json"), shares(place / "champion.json")
            told["levels against batch seven"] = {
                "start": level(start),
                "champion": level(champion),
            }
            told["champion against batch seven"] = add(
                "champion against batch seven", each_alike(gaps(champion, start))
            )
            for key, fraction in (("carries", KEEPS), ("carries half", LOSES)):
                told[key] = add(
                    key, each_alike(gaps(champion_ai, start_ai, fraction, champion, start))
                )
        for name in names:
            path = place / f"ai-{name}.json"
            if not path.is_file():
                continue
            ours, failed = against_ai(path)
            told["levels"][name], told["failed"][name] = level(ours), failed
            told[name] = add(name, each_alike(gaps(ours, start_ai)))
            for key, fraction in (("keeps", KEEPS), ("loses", LOSES)):
                told[f"{name} {key}"] = add(
                    f"{name} {key}",
                    each_alike(gaps(ours, start_ai, fraction, champion_ai, start_ai)),
                )
        result["decks"][deck] = told
    for key, values in lists.items():
        result["pooled"][key] = pooled(values)
    got = result["pooled"]
    readings: dict[str, str] = {}
    if "champion" in got:
        readings["1"] = marked(got["champion"], "gains", "loses")
    if "carries" in got:
        against = got["champion against batch seven"]
        readings["2"] = (
            kept_marked(got["carries"], got["carries half"], ("carries", "does not carry"))
            if against[0] - ERRORS * against[1] > 0.0
            else "not read: no gain against batch seven"
        )
    for name in names:
        if f"{name} keeps" in got:
            readings[f"3 {name}"] = (
                kept_marked(got[f"{name} keeps"], got[f"{name} loses"], ("keeps it", "does not"))
                if readings.get("1") == "gains"
                else "not read: the champion gains nothing against the AI"
            )
    result["readings"] = readings
    return result


def shown(result: dict[str, Any], names: list[str]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.1f} ± {pair[1] * 100:.1f}"

    got, readings = result["pooled"], result["readings"]
    lines = []
    if "1" in readings:
        lines.append(
            f"1. The champion against the AI: {readings['1']}, {p(got['champion'])} points over"
            " batch seven, the decks pooled."
        )
    if "2" in readings:
        lines.append(
            f"2. What carries: {readings['2']}. Against batch seven it gains "
            f"{p(got['champion against batch seven'])} points; against the AI less three "
            f"quarters of that {p(got['carries'])}, less half of it {p(got['carries half'])}."
        )
    for name in names:
        key = f"3 {name}"
        if key in readings:
            lines.append(
                f"3. {name} against the AI: {readings[key]}, {p(got[name])} points over batch "
                f"seven; less three quarters of the champion's gain {p(got[f'{name} keeps'])}, "
                f"less half of it {p(got[f'{name} loses'])}."
            )
    lines.append("Each deck (the share won against the AI, each of its decks alike; the gains):")
    for deck, told in result["decks"].items():
        levels = ", ".join(f"{name} {value:.1%}" for name, value in told["levels"].items())
        parts = [f"  {deck}: {levels};", f"champion {p(told['champion against the AI'])}"]
        if "champion against batch seven" in told:
            parts.append(f"(against batch seven {p(told['champion against batch seven'])})")
        for name in names:
            if name in told:
                parts.append(f"{name} {p(told[name])}")
        failed = sum(told["failed"].values())
        if failed:
            parts.append(f"; {failed} games the AI could not finish, left out")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--decks", nargs="+", default=["rd-0001", "rd-0002", "rd-0003"])
    parser.add_argument("--names", nargs="+", default=["37m-record", "16m-record"])
    args = parser.parse_args()
    result = new_deck_outside(args.directory, args.decks, args.names)
    (args.directory / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    print(shown(result, args.names))


if __name__ == "__main__":
    main()

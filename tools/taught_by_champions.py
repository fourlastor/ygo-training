"""A network taught by champions of one list each: the duels it is taught in, and what it keeps of
their better play (experiments/2026-12-25-what-a-student-keeps.md;
experiments/commands/taught-by-champions.sh).

    uv run python tools/taught_by_champions.py duels tl-25772=HERALDS.pt tl-00151=X-SABERS.pt \\
        --weights heralds.json x-sabers.json --into FOLDER
    uv run python tools/taught_by_champions.py report ANALYSIS [--point 512] [--output REPORT.json]

``duels``: the student's pairings (FOLDER/weights.json, `train --self-play-weights`), each
champion's own (the weights it was trained with), the champions alike; and its teachers
(FOLDER/teachers.json, `train --distill-teachers`), each champion with its list.

``report``: for each list of ANALYSIS, the network the student began from (`taken`), the list's
champion (`champion`) and the student (`student/POINT`), each searched with the list on the same
deals and measured on the same games. Of the fall in large mistakes a game from `taken` to the
champion, how much the student has, the lists together: their falls summed, the error from the
games' spread. Beside it the same of the points won, and how far the odds of the better answer
have moved at `taken`'s own large mistakes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from champion_from_nothing_report import Searched
from what_changes_the_play_report import learned, moved

# The first reading, by the share of the fall the student has: so much of it or more, it keeps the
# better play; so much or less, it loses it.
KEEPS, LOSES = 0.6, 0.3
MEASURE = "recipe-32000.json"


def named(told: str) -> tuple[str, str]:
    deck, _, path = told.partition("=")
    if not deck or not path:
        raise SystemExit(f"a teacher is LIST=CHECKPOINT, not {told}")
    return deck, path


def pairings(weights: list[dict[str, float]]) -> dict[str, float]:
    """Each champion's pairings by its own weights, the champions alike."""
    joined: dict[str, float] = {}
    for one in weights:
        whole = sum(one.values())
        for pairing, weight in one.items():
            if pairing in joined:
                raise SystemExit(f"{pairing} is two champions' pairing")
            joined[pairing] = weight / whole / len(weights)
    return joined


def share(
    of: list[list[tuple[float, float]]],
) -> tuple[float, float]:
    """Of each list's games, each (the start's less the student's, the start's less the champion's):
    the sum of the lists' means of the first over that of the second, and its error."""
    means = [[sum(game[k] for game in games) / len(games) for k in (0, 1)] for games in of]
    kept, whole = (sum(mean[k] for mean in means) for k in (0, 1))
    ratio = kept / whole
    spread = 0.0
    for games in of:
        left = [one - ratio * other for one, other in games]
        mean = sum(left) / len(left)
        spread += sum((each - mean) ** 2 for each in left) / (len(left) - 1) / len(left)
    return ratio, math.sqrt(spread) / abs(whole)


def reading(kept: float) -> str:
    if round(kept, 2) >= KEEPS:
        return "it keeps the better play"
    return "it loses it" if round(kept, 2) <= LOSES else "it keeps a part"


def won(path: Path) -> float | None:
    """The points a network won of a list's measure."""
    if not path.is_file():
        return None
    suite = json.loads(path.read_text(encoding="utf8"))["records"][0]["evaluation_suite"]
    (case,) = suite.values()
    return 100 * float(case["win_rate"])


def report(folder: Path, point: int) -> tuple[dict[str, Any], str]:
    told: dict[str, Any] = {"point": point, "lists": {}}
    lines: list[str] = []
    falls: list[list[tuple[float, float]]] = []
    gains: list[tuple[float, float]] = []
    for at in sorted(path for path in folder.iterdir() if (path / "taken").is_dir()):
        places = {"taken": at / "taken", "champion": at / "champion"}
        places["student"] = at / "student" / str(point)
        found = {
            name: Searched(place / "search.json")
            for name, place in places.items()
            if (place / "search.json").is_file()
        }
        rates = {name: won(place / MEASURE) for name, place in places.items()}
        one: dict[str, Any] = {"won": rates, "large": {}, "odds": {}}
        lines.append(at.name)
        for name, place in places.items():
            text = f"  {name}:"
            if name in found:
                large = found[name].told()["large"]
                one["large"][name] = large
                text += f" {large[0]:.3f} ± {large[1]:.3f} large mistakes a game,"
            if rates[name] is not None:
                text += f" {rates[name]:.1f}% of its games"
            lines.append(text.rstrip(","))
            del place
        if len(found) == len(places):
            shared = set.intersection(*(set(each.games) for each in found.values()))
            large = {
                name: {game: each.games[game]["large"] for game in shared}
                for name, each in found.items()
            }
            falls.append(
                [
                    (
                        large["taken"][game] - large["student"][game],
                        large["taken"][game] - large["champion"][game],
                    )
                    for game in sorted(shared)
                ]
            )
            one["kept"] = share(falls[-1:])
            lines.append(
                f"  of the fall, the student has {one['kept'][0]:.2f} ± {one['kept'][1]:.2f}"
            )
        if None not in rates.values():
            gains.append((rates["student"] - rates["taken"], rates["champion"] - rates["taken"]))
        asked = at / "taken" / "asked.json"
        if asked.is_file():
            for name, moves in moved(asked).items():
                one["odds"][name] = learned(moves)
                mean, error = one["odds"][name]
                lines.append(
                    f"  the odds of the better answer at taken's mistakes, {name}: "
                    f"{mean:+.2f} ± {error:.2f}"
                )
        told["lists"][at.name] = one
    if falls:
        told["kept"] = share(falls)
        told["reading"] = reading(told["kept"][0])
        lines.append(
            f"Of the fall in large mistakes, {len(falls)} lists together, the student has "
            f"{told['kept'][0]:.2f} ± {told['kept'][1]:.2f}: {told['reading']}"
        )
    if gains:
        told["won"] = sum(one for one, _ in gains) / sum(other for _, other in gains)
        lines.append(f"Of the points gained it has {told['won']:.2f}")
    return told, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    laid = commands.add_parser("duels")
    laid.add_argument("teachers", nargs="+", metavar="LIST=CHECKPOINT")
    laid.add_argument("--weights", type=Path, nargs="+", required=True)
    laid.add_argument("--into", type=Path, required=True)
    read = commands.add_parser("report")
    read.add_argument("folder", type=Path)
    read.add_argument("--point", type=int, default=512)
    read.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "duels":
        weights = [json.loads(path.read_text(encoding="utf8")) for path in args.weights]
        teachers = [named(each) for each in args.teachers]
        for (deck, _), one in zip(teachers, weights, strict=True):
            if {pairing.split(">")[0] for pairing in one} != {deck}:
                raise SystemExit(f"the weights are not those of {deck}'s champion")
        args.into.mkdir(parents=True, exist_ok=True)
        (args.into / "weights.json").write_text(json.dumps(pairings(weights), indent=1) + "\n")
        (args.into / "teachers.json").write_text(
            json.dumps([{"checkpoint": path, "decks": [deck]} for deck, path in teachers], indent=1)
            + "\n"
        )
        return
    told, text = report(args.folder, args.point)
    print(text)
    if args.output is not None:
        args.output.write_text(json.dumps(told, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

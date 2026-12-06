"""One network for a game's boss decks, which play one seat alone against the whole pool
(experiments/2026-12-06-boss-decks.md).

    .venv/bin/python tools/boss_decks.py weights CLUSTERS.json --bosses A,B --output W.json
    .venv/bin/python tools/boss_decks.py suite CLUSTERS.json --bosses A,B --games 4 --output S.json
    .venv/bin/python tools/boss_decks.py report CLUSTERS.json DIR --base start --names 480 960

`weights`: `train --self-play-weights` of a network of the boss decks, each in the
learner's seat alike and a deck of the pool in the other, each cluster alike and each
deck of a cluster alike: every deck of CLUSTERS, those the champions' recipe holds out
among them, the whole pool.

`suite`: an `evaluate-suite` file, a case for each boss deck against every deck of the
pool, GAMES deals each, the other seat played by the checkpoint held there.

`report`: of the measures DIR/NAME.json (each `evaluate-suite --output` of the suite), a
network's score in its boss decks' games, and each network's gain over BASE and over
batch seven on the same deals: each deck's mean over its opponents, each cluster alike,
with its standard error over them, and the decks pooled. A gain is read as the champions'
are (tools/deck_clusters.py): gains from three points, does not under one, two standard
errors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from deck_clusters import gains_reading, pooled, spread

REFERENCE = "batch-seven"


def bosses_of(text: str, found: dict[str, Any]) -> list[str]:
    bosses = [boss for boss in text.split(",") if boss]
    if not bosses:
        raise ValueError("no boss decks named")
    pool = [boss for boss in bosses if boss in found["clusters"]]
    if pool:
        raise ValueError(f"decks of the pool, not boss decks: {', '.join(pool)}")
    return bosses


def weights(found: dict[str, Any], bosses: list[str]) -> dict[str, float]:
    inside: dict[int, list[str]] = {}
    for deck, cluster in sorted(found["clusters"].items()):
        inside.setdefault(cluster, []).append(deck)
    each = {
        f"{boss}>{other}": 1.0 / (len(bosses) * len(inside) * len(others))
        for boss in bosses
        for others in inside.values()
        for other in others
    }
    return dict(sorted(each.items()))


def suite(found: dict[str, Any], bosses: list[str], games: int) -> dict[str, Any]:
    pool = ",".join(sorted(found["clusters"]))
    cases = [
        {
            "name": f"{boss}-vs-pool-checkpoint",
            "learner": boss,
            "opponent": pool,
            "opponent_policy": "checkpoint",
            "games": games,
        }
        for boss in bosses
    ]
    return {"name": "boss-decks", "primary": cases[0]["name"], "cases": cases}


def scores(path: Path) -> dict[str, dict[str, tuple[float, int]]]:
    """Each boss deck's score against each opponent (a draw half a game), and the games."""
    (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
    found: dict[str, dict[str, tuple[float, int]]] = {}
    for name, case in record["evaluation_suite"].items():
        boss = name.removesuffix("-vs-pool-checkpoint")
        for opponent, told in case["by_opponent"].items():
            played = int(told["games"])
            won = told["wins"] + 0.5 * (played - told["wins"] - told["losses"])
            found.setdefault(boss, {})[opponent] = (won / max(played, 1), played)
    return found


def report(found: dict[str, Any], directory: Path, base: str, names: list[str]) -> dict[str, Any]:
    clusters = found["clusters"]
    measured = {
        name: scores(directory / f"{name}.json")
        for name in [base, REFERENCE, *names]
        if (directory / f"{name}.json").is_file()
    }
    result: dict[str, Any] = {"scores": {}, "gains": {}}
    for name, by_boss in measured.items():
        each = {
            boss: spread({o: s for o, (s, _) in told.items()}, clusters, True)
            for boss, told in by_boss.items()
        }
        result["scores"][name] = {"decks": each, "pooled": pooled(list(each.values()))}
    for name in names:
        if name not in measured:
            continue
        for against in (base, REFERENCE):
            if against not in measured or against == name:
                continue
            each = {}
            for boss, ours in measured[name].items():
                theirs = measured[against].get(boss, {})
                gaps = {o: ours[o][0] - theirs[o][0] for o in ours if o in theirs}
                each[boss] = spread(gaps, clusters, True)
            value, error = pooled(list(each.values()))
            result["gains"][f"{name} over {against}"] = {
                "decks": each,
                "pooled": (value, error),
                "reading": gains_reading(value, error),
            }
    return result


def shown(result: dict[str, Any]) -> str:
    def p(pair: tuple[float, float]) -> str:
        return f"{pair[0] * 100:+.1f} ± {pair[1] * 100:.1f}"

    lines = ["Scores in the boss decks' games, the decks pooled (each cluster of opponents alike):"]
    for name, told in result["scores"].items():
        lines.append(f"  {name}: {told['pooled'][0] * 100:.1f}% ± {told['pooled'][1] * 100:.1f}")
    for gain, told in result["gains"].items():
        lines.append(f"{gain}: {p(told['pooled'])} points, {told['reading']}. Each deck:")
        lines.extend(f"  {boss}: {p(value)}" for boss, value in told["decks"].items())
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    weighing = commands.add_parser("weights")
    weighing.add_argument("clusters", type=Path)
    weighing.add_argument("--bosses", required=True)
    weighing.add_argument("--output", type=Path, required=True)
    measuring = commands.add_parser("suite")
    measuring.add_argument("clusters", type=Path)
    measuring.add_argument("--bosses", required=True)
    measuring.add_argument("--games", type=int, default=4)
    measuring.add_argument("--output", type=Path, required=True)
    reporting = commands.add_parser("report")
    reporting.add_argument("clusters", type=Path)
    reporting.add_argument("directory", type=Path)
    reporting.add_argument("--base", default="start")
    reporting.add_argument("--names", nargs="+", default=["480", "960"])
    args = parser.parse_args(argv)
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    if args.command == "weights":
        written = weights(found, bosses_of(args.bosses, found))
    elif args.command == "suite":
        written = suite(found, bosses_of(args.bosses, found), args.games)
    else:
        result = report(found, args.directory, args.base, args.names)
        (args.directory / "report.json").write_text(
            json.dumps(result, indent=1) + "\n", encoding="utf8"
        )
        print(shown(result))
        return
    args.output.write_text(json.dumps(written, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

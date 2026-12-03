"""How small a distillation student's measure can be and still read as the full one
(experiments/2026-12-02-student-measure-budget.md), from the games a full measure played.

    .venv/bin/python tools/measure_budget.py MEASURE CLUSTERS.json --arms 16m \\
        [--points 2048 4096] [--cuts 5] [--seed 2012]

MEASURE is a students' measure with its links followed (`rsync -L`):
- `before/cluster-C/DECK/` holds a taught deck's suite and its start's and champion's
  measures (`suite.json`, `start.json`, `single.json`);
- `ARM/cluster-C/DECK/student-POINT.json` is each ARM's student there;
- `ARM/others/DECK/` is a deck of the rest of the pool (`suite.json`, `start.json`,
  `student-POINT.json`).
CLUSTERS.json gives the clusters the students were taught by.

Every network of a deck plays the same deals (`seed + opponent x 10,000 + game`, the seats
alternating), and a suite of G games plays the first G deals of a longer one. So any set of
a measure's deals is a measure that could have been played, its networks paired deal by
deal.

The readings are those of `tools/deck_clusters.py distilled-report`, on the opponents met
(no reading reads the case of those held out):
- for each ARM at each POINT, reading 1 (its gain over the start, less three quarters and
  less half of the champion's) and reading 2 (the rest of the pool's gain, against half a
  point lost);
- each ARM's last POINT over its first;
- with two ARMS, the second at each POINT over the first at its last.

Printed:
- the full measure's readings, beside the report's own (`ARM/report.json`);
- what a gap's spread over the opponents is made of: one game's noise, and the opponents'
  true differences;
- smaller measures of the taught decks cut from the full one, none sharing a game. Each
  deck's deals are cut into sets of GAMES, as many of each seat, and its met opponents into
  PARTS groups, each cluster's alike. Every set with every group is one measure, and each
  design is cut CUTS times. For each reading: the error the report would print, the spread
  of the measures' values, in points, and how often a measure's verdict is the full one's;
- the errors of other designs, projected from the breakdown, for the taught decks and for
  the rest, whose decks are too few to cut.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_clusters as dc

SCORE = {"win": 1.0, "loss": 0.0}
GAMES = (16, 8, 4, 2, 1)
PARTS = (1, 2, 4, 8)
SHARES = (1.0, 0.5, 0.25)
REST_GAMES = (4, 8, 16, 32)
REST_FACTORS = (1, 2, 4)

Gap = Callable[[dict[str, np.ndarray]], np.ndarray]


def case_of(suite: dict, ending: str) -> dict | None:
    found = [case for case in suite["cases"] if case["name"].endswith(ending)]
    return found[0] if found else None


def met_table(path: Path, suite: dict) -> tuple[list[str], np.ndarray]:
    """A measure's case of the opponents met: its opponents, and each game's score,
    opponents x games (a draw or an unfinished game half)."""
    (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
    case = case_of(suite, "-vs-met-checkpoint")
    if case is None:
        raise SystemExit(f"{path}: its suite has no case of the opponents met")
    opponents = case["opponent"].split(",")
    outcomes = record["evaluation_suite"][case["name"]]["outcomes"]
    scores = np.array([SCORE.get(outcome, 0.5) for outcome in outcomes])
    return opponents, scores.reshape(len(opponents), int(case["games"]))


@dataclass
class Deck:
    """A deck's measure: its met opponents, the cluster of each, each network's scores
    (opponents x games, the same deals) and each gap's, game by game."""

    name: str
    opponents: list[str]
    cluster_of: np.ndarray
    nets: dict[str, np.ndarray]
    gaps: dict[str, np.ndarray] = field(default_factory=dict)


def deck(name: str, opponents: list[str], nets: dict[str, np.ndarray], found: dict) -> Deck:
    held = set(found["held"])
    keep = np.array([o not in held for o in opponents])
    kept = [o for o, k in zip(opponents, keep) if k]
    return Deck(
        name,
        kept,
        np.array([found["clusters"][o] for o in kept]),
        {net: table[keep] for net, table in nets.items()},
    )


def taught_decks(measure: Path, arms: list[str], points: list[int], found: dict) -> list[Deck]:
    """The taught decks every ARM was measured on at every POINT: the start and the
    champion from `before`, each student as `ARM-POINT`."""
    decks = []
    for folder in sorted((measure / "before").glob("cluster-*/*")):
        paths = {
            f"{arm}-{point}": measure
            / arm
            / folder.parent.name
            / folder.name
            / f"student-{point}.json"
            for arm in arms
            for point in points
        }
        if not all(path.is_file() for path in paths.values()):
            continue
        suite = json.loads((folder / "suite.json").read_text(encoding="utf8"))
        opponents, start = met_table(folder / "start.json", suite)
        nets = {"start": start, "champion": met_table(folder / "single.json", suite)[1]}
        nets.update({net: met_table(path, suite)[1] for net, path in paths.items()})
        decks.append(deck(folder.name, opponents, nets, found))
    return decks


def rest_decks(measure: Path, arms: list[str], points: list[int], found: dict) -> list[Deck]:
    """The rest of the pool's decks every ARM was measured on: each ARM's own start there
    as `start-ARM`, its student as `ARM-POINT`."""
    decks = []
    for folder in sorted(p for p in (measure / arms[0] / "others").iterdir() if p.is_dir()):
        places = {arm: measure / arm / "others" / folder.name for arm in arms}
        names = ["start.json"] + [f"student-{point}.json" for point in points]
        if not all((place / n).is_file() for place in places.values() for n in names):
            continue
        nets: dict[str, np.ndarray] = {}
        seen: list[str] | None = None
        for arm, place in places.items():
            suite = json.loads((place / "suite.json").read_text(encoding="utf8"))
            opponents, nets[f"start-{arm}"] = met_table(place / "start.json", suite)
            if seen is not None and opponents != seen:
                raise SystemExit(f"{folder.name}: the arms met other opponents")
            seen = opponents
            for point in points:
                nets[f"{arm}-{point}"] = met_table(place / f"student-{point}.json", suite)[1]
        assert seen is not None
        decks.append(deck(folder.name, seen, nets, found))
    return decks


@dataclass(frozen=True)
class Reading:
    """A reading of the report: `keeps` from its two gaps (three quarters of the
    champion's gain, half of it), `rest` and `paired` from one."""

    name: str
    kind: str
    gaps: tuple[str, ...]


def kept_gap(ours: str, fraction: float) -> Gap:
    return lambda s: (s[ours] - s["start"]) - fraction * (s["champion"] - s["start"])


def gain_gap(ours: str, theirs: str) -> Gap:
    return lambda s: s[ours] - s[theirs]


def readings(
    arms: list[str], points: list[int]
) -> tuple[dict[str, Gap], list[Reading], dict[str, Gap], list[Reading]]:
    """The gaps and the readings of the taught decks, then those of the rest."""
    taught: dict[str, Gap] = {"champions' gain": gain_gap("champion", "start")}
    rest: dict[str, Gap] = {}
    on_taught: list[Reading] = []
    on_rest: list[Reading] = []

    def paired(ours: str, theirs: str) -> None:
        name = f"{ours} - {theirs}"
        taught[name] = rest[f"{name}, rest"] = gain_gap(ours, theirs)
        on_taught.append(Reading(name, "paired", (name,)))
        on_rest.append(Reading(f"{name}, rest", "paired", (f"{name}, rest",)))

    first, last = points[0], points[-1]
    for arm in arms:
        for point in points:
            net = f"{arm}-{point}"
            taught[f"{net} keeps"] = kept_gap(net, dc.KEEPS)
            taught[f"{net} loses"] = kept_gap(net, dc.LOSES)
            on_taught.append(Reading(f"{net} reading 1", "keeps", (f"{net} keeps", f"{net} loses")))
            rest[f"{net} rest"] = gain_gap(net, f"start-{arm}")
            on_rest.append(Reading(f"{net} reading 2", "rest", (f"{net} rest",)))
        if last != first:
            paired(f"{arm}-{last}", f"{arm}-{first}")
    if len(arms) == 2:
        for point in points:
            paired(f"{arms[1]}-{point}", f"{arms[0]}-{last}")
    return taught, on_taught, rest, on_rest


def verdict(reading: Reading, pool: dict[str, tuple[float, float]]) -> str:
    if reading.kind == "keeps":
        return dc.keeps_reading(pool[reading.gaps[0]], pool[reading.gaps[1]])
    value, error = pool[reading.gaps[0]]
    if reading.kind == "rest":
        return dc.slides_reading(value, error)
    if value - dc.ERRORS * error > 0.0:
        return "higher"
    if value + dc.ERRORS * error < 0.0:
        return "lower"
    return "not told apart"


def with_gaps(decks: list[Deck], gaps: dict[str, Gap]) -> list[Deck]:
    """Each gap game by game. The gaps are sums of the networks' scores, so a gap's mean
    over a set of deals is the gap of the networks' means over them."""
    for d in decks:
        d.gaps.update({name: gap(d.nets) for name, gap in gaps.items()})
    return decks


def weights(cluster_of: np.ndarray) -> np.ndarray:
    """Each cluster alike, each opponent of a cluster alike."""
    _, inverse, sizes = np.unique(cluster_of, return_inverse=True, return_counts=True)
    return 1.0 / (len(sizes) * sizes[inverse])


def spread(gaps: np.ndarray, cluster_of: np.ndarray) -> tuple[float, float]:
    """`dc.spread` by cluster, on arrays: the mean of the opponents' gaps and its
    standard error over the opponents."""
    weight = weights(cluster_of)
    mean = float(np.sum(weight * gaps))
    variance = float(np.sum((gaps - mean) ** 2)) / max(len(gaps) - 1, 1)
    return mean, float(np.sqrt(variance * np.sum(weight * weight)))


Cut = tuple[np.ndarray, np.ndarray]


def whole(d: Deck) -> Cut:
    opponents, games = next(iter(d.gaps.values())).shape
    return np.arange(opponents), np.arange(games)


def measured(
    decks: list[Deck], names: list[str], cuts: list[Cut]
) -> dict[str, tuple[float, float]]:
    """Each gap pooled over the decks as the report pools it, each deck on its cut's
    opponents and deals."""
    values: dict[str, list[tuple[float, float]]] = {name: [] for name in names}
    for d, (rows, columns) in zip(decks, cuts):
        cluster_of = d.cluster_of[rows]
        for name in names:
            values[name].append(
                spread(d.gaps[name][np.ix_(rows, columns)].mean(axis=1), cluster_of)
            )
    return {name: dc.pooled(found) for name, found in values.items()}


def partitions(rng: np.random.Generator, d: Deck, games: int, parts: int) -> list[Cut]:
    """Disjoint smaller measures of a deck: its deals cut into sets of ``games``, as many
    of each seat, and its met opponents into ``parts`` groups, each cluster's dealt round
    from a group drawn at random; every set with every group is one measure."""
    total = next(iter(d.gaps.values())).shape[1]
    if games == 1:
        deal_sets = [np.array([deal]) for deal in rng.permutation(total)]
    else:
        half = games // 2
        even = rng.permutation(np.arange(0, total, 2))
        odd = rng.permutation(np.arange(1, total, 2))
        deal_sets = [
            np.sort(
                np.concatenate([even[i * half : (i + 1) * half], odd[i * half : (i + 1) * half]])
            )
            for i in range(total // games)
        ]
    groups: list[list[int]] = [[] for _ in range(parts)]
    for label in np.unique(d.cluster_of):
        first = int(rng.integers(parts))
        for place, row in enumerate(rng.permutation(np.flatnonzero(d.cluster_of == label))):
            groups[(first + place) % parts].append(int(row))
    return [(np.array(sorted(group)), deals) for deals in deal_sets for group in groups]


def smaller(
    decks: list[Deck], names: list[str], rng: np.random.Generator, games: int, parts: int
) -> list[dict[str, tuple[float, float]]]:
    """Every measure of a design, on one cut of each deck."""
    cuts = [partitions(rng, d, games, parts) for d in decks]
    return [measured(decks, names, [cut[m] for cut in cuts]) for m in range(len(cuts[0]))]


Parts = tuple[float, float, float, int]


def broken_down(decks: list[Deck], name: str) -> list[Parts]:
    """A gap's variance deck by deck: one game's within an opponent; the opponents' true
    gaps' (the spread of their means less the game noise in it); the sum of the squared
    weights; the games."""
    found = []
    for d in decks:
        per_game = d.gaps[name]
        games = per_game.shape[1]
        within = float(per_game.var(axis=1, ddof=1).mean())
        between = float(per_game.mean(axis=1).var(ddof=1))
        squared = float(np.sum(weights(d.cluster_of) ** 2))
        found.append((within, max(between - within / games, 0.0), squared, games))
    return found


def projected(
    rows: list[Parts], games: float, share: float, decks_factor: float = 1.0
) -> tuple[float, float]:
    """A design's pooled errors from the breakdown: the one the report would print (the
    opponents' spread, their true differences with the game noise) and a fresh measure's
    noise (the game noise, and the opponents left out where only a share is kept); with
    ``decks_factor`` times as many decks alike."""
    printed = noise = 0.0
    for within, between, squared, _ in rows:
        w = squared / share
        printed += (between + within / games) * w
        noise += (within / games + (1.0 - share) * between) * w
    scale = 1.0 / (len(rows) ** 2 * decks_factor)
    return float(np.sqrt(printed * scale)), float(np.sqrt(noise * scale))


def points_of(pair: tuple[float, float]) -> str:
    return f"{100 * pair[0]:+.2f} ± {100 * pair[1]:.2f}"


def suite_games(folder: Path) -> tuple[int, int, int, int]:
    """A suite's opponents met and their games, and those held out and theirs."""
    suite = json.loads((folder / "suite.json").read_text(encoding="utf8"))
    met, held = case_of(suite, "-vs-met-checkpoint"), case_of(suite, "-vs-held-checkpoint")
    assert met is not None
    if held is None:
        return len(met["opponent"].split(",")), int(met["games"]), 0, 0
    return (
        len(met["opponent"].split(",")),
        int(met["games"]),
        len(held["opponent"].split(",")),
        int(held["games"]),
    )


def report(
    measure: Path, found: dict, arms: list[str], points: list[int], cuts: int, seed: int
) -> str:
    lines: list[str] = []
    say = lines.append
    taught_gaps, on_taught, rest_gaps, on_rest = readings(arms, points)
    taught = with_gaps(taught_decks(measure, arms, points, found), taught_gaps)
    rest = with_gaps(rest_decks(measure, arms, points, found), rest_gaps)
    if not taught:
        raise SystemExit(f"{measure}: no taught deck measured by {', '.join(arms)} at every point")
    met, games, held, held_games = suite_games(next((measure / "before").glob("cluster-*/*")))
    deck_games = met * games + held * held_games
    say(f"{' and '.join(arms)}: {len(taught)} taught decks, {len(rest)} decks of the rest")
    say(
        f"A taught deck's measure: {met} opponents met x {games} games + {held} held out x "
        f"{held_games} = {deck_games:,} games"
    )
    if rest:
        r_met, r_games, r_held, r_held_games = suite_games(
            measure / arms[0] / "others" / rest[0].name
        )
        rest_games = r_met * r_games + r_held * r_held_games
        say(
            f"A deck of the rest: {r_met} x {r_games} + {r_held} x {r_held_games} = {rest_games:,} games; "
            f"a checkpoint's measure {len(taught) * deck_games + len(rest) * rest_games:,} games"
        )

    full = measured(taught, list(taught_gaps), [whole(d) for d in taught])
    full_rest = measured(rest, list(rest_gaps), [whole(d) for d in rest]) if rest else {}
    truth = {r.name: verdict(r, full) for r in on_taught}
    truth.update({r.name: verdict(r, full_rest) for r in on_rest if rest})
    say("\nThe full measure (points):")
    for name, pair in {**full, **full_rest}.items():
        say(f"  {name:>32}: {points_of(pair)}")
    for name, told in truth.items():
        say(f"  {name:>32}: {told}")
    for arm in arms:
        path = measure / arm / "report.json"
        if not path.is_file():
            continue
        names = json.loads(path.read_text(encoding="utf8"))["names"]
        for point in points:
            entry = names.get(f"student-{point}", {})
            told = {
                k: entry[k]
                for k in ("keeps", "loses", "reading 1", "rest", "reading 2")
                if k in entry
            }
            shown = ", ".join(
                f"{k} {points_of(v)}" if isinstance(v, list) else f"{k} {v}"
                for k, v in told.items()
            )
            say(f"  the report's own, {arm}-{point}: {shown}")

    say(
        "\nWhat a gap's spread over the opponents is made of: the variance of one game's gap within "
        "an opponent, that of the opponents' true gaps, and the game noise's share of the spread"
    )
    for label, decks, gaps in (("taught", taught, taught_gaps), ("rest", rest, rest_gaps)):
        for name in gaps if decks else ():
            rows = broken_down(decks, name)
            within = float(np.mean([r[0] for r in rows]))
            between = float(np.mean([r[1] for r in rows]))
            played = rows[0][3]
            share = within / played / (within / played + between)
            say(
                f"  {label:>6} {name:>32}: {within:.3f}, {between:.4f}: at {played} games {share:.0%}"
            )

    shown = {r.name: r.gaps[0] for r in on_taught}
    needed = sorted({gap for r in on_taught for gap in r.gaps})
    say(
        f"\nSmaller measures of the taught decks, none sharing a game ({cuts} cuts of each design): "
        "the error printed / the spread of the measures' values, in points; how often the verdict "
        "is the full measure's. Cost: the share of a taught deck's measure today."
    )
    say(f"  {'games':>5} {'opponents':>9} {'cost':>6}  " + "  ".join(f"{n:>30}" for n in shown))
    rng = np.random.default_rng(seed)
    # A cluster's opponents are dealt among the groups: no more groups than the fewest of them.
    smallest = min(int(np.unique(d.cluster_of, return_counts=True)[1].min()) for d in taught)
    for g in GAMES:
        for parts in PARTS:
            if (g >= games and parts == 1) or g > games or parts > smallest:
                continue
            agree: dict[str, list[bool]] = {n: [] for n in shown}
            printed: dict[str, list[float]] = {n: [] for n in shown}
            spreads: dict[str, list[float]] = {n: [] for n in shown}
            for _ in range(cuts):
                found_measures = smaller(taught, needed, rng, g, parts)
                for reading in on_taught:
                    gap = reading.gaps[0]
                    agree[reading.name] += [
                        verdict(reading, m) == truth[reading.name] for m in found_measures
                    ]
                    printed[reading.name] += [m[gap][1] for m in found_measures]
                    spreads[reading.name].append(
                        float(np.std([m[gap][0] for m in found_measures], ddof=1))
                    )
            cost = met * g / parts / deck_games
            cells = [
                f"{100 * np.mean(printed[n]):.3f}/{100 * np.mean(spreads[n]):.3f} {np.mean(agree[n]):>4.0%}"
                for n in shown
            ]
            say(
                f"  {g:>5} {'1/' + str(parts):>9} {cost:>6.1%}  "
                + "  ".join(f"{c:>30}" for c in cells)
            )

    say(
        "\nProjected from the breakdown, the taught decks (the error printed / a fresh measure's noise, points):"
    )
    down = {n: broken_down(taught, gap) for n, gap in shown.items()}
    for g in GAMES:
        for share in SHARES:
            cells = []
            for n in shown:
                p, noise = projected(down[n], g, share)
                cells.append(f"{100 * p:.3f}/{100 * noise:.3f}")
            cost = met * g * share / deck_games
            say(f"  {g:>5} games, {share:>4} of the opponents ({cost:>5.1%}): " + "  ".join(cells))

    if rest:
        rest_shown = {r.name: r.gaps[0] for r in on_rest}
        down_rest = {n: broken_down(rest, gap) for n, gap in rest_shown.items()}
        say(
            "\nProjected from the breakdown, the rest of the pool (the error printed / a fresh "
            "measure's noise, points); games a checkpoint against the opponents met:"
        )
        say("  " + "  ".join(f"{n:>24}" for n in rest_shown))
        for g in REST_GAMES:
            for factor in REST_FACTORS:
                cells = []
                for n in rest_shown:
                    p, noise = projected(down_rest[n], g, 1.0, factor)
                    cells.append(f"{100 * p:.2f}/{100 * noise:.2f}")
                count = len(rest) * factor
                say(
                    f"  {g:>3} games, {count:>3} decks ({count * r_met * g:>9,} games): "
                    + "  ".join(cells)
                )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("measure", type=Path)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--points", nargs="+", type=int, default=[2048, 4096])
    parser.add_argument("--cuts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2012)
    args = parser.parse_args()
    if len(args.arms) > 2:
        parser.error("one arm or two")
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    print(report(args.measure, found, args.arms, args.points, args.cuts, args.seed))


if __name__ == "__main__":
    main()

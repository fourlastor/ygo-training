"""A deal's par: how much luck a game against the network carries
(experiments/2026-11-24-deal-par.md).

    .venv/bin/python tools/deal_par.py play runs/expanded-pool/batch-seven-mean/3840.pt \\
        --stand-in pilot --stand-in release/seventy-one-champions/seventy-one-champions.pt \\
        --output analysis/deal-par/played.json
    .venv/bin/python tools/deal_par.py report analysis/deal-par/played.json

``play``: for each deck of ``--decks``, in its mirror, ``--deals`` deals on seeds of
their own (``--first-seed``, plus 10,000 times the deck's place, plus the deal's), each
played by each stand-in from both seats against NETWORK, which takes its first choice
(``pilot`` is the deck's own pilot, any other stand-in a checkpoint by its first
choice); then ``--plays`` plays of each deal by NETWORK against itself, each from the
deal's Decks with each player's first ``--hand`` cards kept, the opening hand, the rest
shuffled again and the engine's seed new (``variant``). Written a deck at a time; a deck
already in OUTPUT is not played again.

``report``: the reading fixed on 2026-11-24. A game's estimate is its result less its
seat's par on the deal, plus that seat's par over all the deck's deals: unbiased
whatever par is worth, since par is made without the player. For each stand-in, its
games of every deck pooled, the variance of a game's result and of its estimate, each
about the mean of its deck and seat, and their ratio, the gain, its standard error by
resampling each deck's deals. Par **pays** where the gain is 1.5 or more by two
standard errors, **does not pay** where it is 1.11 or less by two, otherwise it is
**not told apart**. Told beside: each deck, the correlation of a result with its par,
the gain with a par of unlimited plays, the share of the network's own result against
itself that the opening hands decide, and what playing a deal from both seats takes
away.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DECKS = ["blackwing", "gishki", "spellcaster", "rock-block", "crystal", "burn"]
FIRST_SEED = 30_000_000
PAR_SEED = 40_000_000
PAYS = 1.5
DOES_NOT = 1.11
RESAMPLES = 2000


def score(outcome: str) -> float:
    """A game for the seat it is told of: a draw, or a duel the limit stops, is half."""
    return 1.0 if outcome == "win" else 0.0 if outcome == "loss" else 0.5


def engine_seed(seed: int) -> list[int]:
    """The engine's seed of a duel of ``seed``, as ``DuelOptions::seeded`` makes it."""
    return [seed, (seed * 1103515245 + 12345) & 0xFFFFFFFF, 3, 4]


def variant(record: dict[str, Any], seed: int, hand: int) -> dict[str, Any]:
    """The deal of ``record`` with each player's first ``hand`` cards kept, its opening
    hand (a record's Deck is in the order it is drawn, its top first), the rest of each
    Deck shuffled again by ``seed``, and the engine's seed that of a duel of ``seed``;
    no answers."""
    shuffled = random.Random(seed)
    decks = []
    for deck in record["decks"]:
        rest = list(deck["main"][hand:])
        shuffled.shuffle(rest)
        decks.append({**deck, "main": list(deck["main"][:hand]) + rest})
    return {**record, "decks": decks, "seed": engine_seed(seed), "responses": []}


def par_seed(first: int, place: int, deal: int, play: int) -> int:
    """The seed of a play of par: its shuffle and its engine's stream."""
    return first + place * 1_000_000 + deal * 100 + play


def _write(path: Path, value: Any) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value) + "\n", encoding="utf8")
    os.replace(part, path)


def play(args: argparse.Namespace) -> None:
    import torch

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, evaluate_games

    if args.deals > 10_000 or args.plays > 100:
        raise SystemExit("At most 10,000 deals a deck and 100 plays of par a deal: their seeds")
    torch.set_num_threads(args.torch_threads)
    described = {
        "network": str(args.network),
        "stand_ins": args.stand_in,
        "deals": args.deals,
        "plays": args.plays,
        "hand": args.hand,
        "first_seed": args.first_seed,
        "par_seed": args.par_seed,
        "limit": args.limit,
    }
    output: Path = args.output
    played = json.loads(output.read_text(encoding="utf8")) if output.is_file() else None
    if played is not None and played["described"] != described:
        raise SystemExit(f"{output} was played otherwise: {played['described']}")
    played = played or {"described": described, "decks": {}}
    network, _ = load_inference_model(args.network, device=args.device)
    stand_ins = {
        name: None if name == "pilot" else load_inference_model(Path(name), device=args.device)[0]
        for name in args.stand_in
    }
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        for place, deck in enumerate(args.decks):
            if deck in played["decks"]:
                continue
            started = time.perf_counter()
            seeds = [args.first_seed + place * 10_000 + deal for deal in range(args.deals)]
            games: dict[str, list[list[str]]] = {}
            records: list[dict[str, Any]] = []
            for number, (name, model) in enumerate(stand_ins.items()):
                # The first stand-in's game from seat 0 gives each deal's record.
                assignments = [
                    {
                        "index": 2 * deal + seat,
                        "seed": seed,
                        "opponent": deck,
                        "learner_player": seat,
                        "other": "checkpoint",
                        **({"keep_record": True} if number == 0 and seat == 0 else {}),
                    }
                    for deal, seed in enumerate(seeds)
                    for seat in (0, 1)
                ]
                results = evaluate_games(
                    pool,
                    model,
                    args.device,
                    learner=deck,
                    assignments=assignments,
                    limit=args.limit,
                    pilot=model is None,
                    held=network,
                )
                games[name] = [
                    [results[2 * deal]["outcome"], results[2 * deal + 1]["outcome"]]
                    for deal in range(args.deals)
                ]
                if number == 0:
                    records = [results[2 * deal]["record"] for deal in range(args.deals)]
                print(f"{time.strftime('%H:%M')} {deck}: {name} played", flush=True)
            assignments = []
            for deal in range(args.deals):
                for one in range(args.plays):
                    seed = par_seed(args.par_seed, place, deal, one)
                    assignments.append(
                        {
                            "index": len(assignments),
                            "seed": seed,
                            "opponent": deck,
                            "learner_player": 0,
                            "other": "checkpoint",
                            "record": variant(records[deal], seed, args.hand),
                        }
                    )
            results = evaluate_games(
                pool,
                network,
                args.device,
                learner=deck,
                assignments=assignments,
                limit=args.limit,
                held=network,
            )
            par = [
                [results[deal * args.plays + one]["outcome"] for one in range(args.plays)]
                for deal in range(args.deals)
            ]
            played["decks"][deck] = {
                "seeds": seeds,
                "games": games,
                "par": par,
                "seconds": time.perf_counter() - started,
            }
            _write(output, played)
            print(
                f"{time.strftime('%H:%M')} {deck}: par played, "
                f"{played['decks'][deck]['seconds'] / 60:.1f} minutes",
                flush=True,
            )


def _strata_variance(groups: list[np.ndarray]) -> float:
    """The variance of the values of all ``groups`` about each group's own mean."""
    squares = sum(float(((group - group.mean()) ** 2).sum()) for group in groups)
    return squares / (sum(len(group) for group in groups) - len(groups))


def _ratio(over: float, under: float) -> float:
    return over / under if under > 0 else float("nan")


def _seats(
    decks: dict[str, dict[str, np.ndarray]],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Each deck's and seat's results, estimates and par, from each deck's ``results``
    (deals by seat, the stand-in's score in seat 0 and in seat 1) and ``par`` (deals by
    plays, seat 0's score in the network's plays against itself)."""
    raw, adjusted, pars = [], [], []
    for found in decks.values():
        results, par0 = found["results"], found["par"].mean(1)
        for seat, par in ((0, par0), (1, 1.0 - par0)):
            raw.append(results[:, seat])
            adjusted.append(results[:, seat] - par + par.mean())
            pars.append(par)
    return raw, adjusted, pars


def gain(decks: dict[str, dict[str, np.ndarray]]) -> float:
    """A game's variance plainly over its variance with par, about each deck's and
    seat's mean."""
    raw, adjusted, _ = _seats(decks)
    return _ratio(_strata_variance(raw), _strata_variance(adjusted))


def measures(decks: dict[str, dict[str, np.ndarray]], plays: int) -> dict[str, float]:
    """A stand-in's measures over ``decks`` (as ``_seats`` reads them), par being of
    ``plays`` plays a deal."""
    raw, adjusted, pars = _seats(decks)
    variance, with_par = _strata_variance(raw), _strata_variance(adjusted)
    noise = np.concatenate(
        [np.repeat(found["par"].var(1, ddof=1) / plays, 2) for found in decks.values()]
    )
    centred = np.concatenate([value - value.mean() for value in raw])
    par_centred = np.concatenate([value - value.mean() for value in pars])
    pairs = [found["results"].mean(1) for found in decks.values()]
    return {
        "games": float(sum(len(value) for value in raw)),
        "won": float(np.concatenate(raw).mean()),
        "variance": variance,
        "with_par": with_par,
        "gain": _ratio(variance, with_par),
        # Par of unlimited plays: the noise of those made taken out.
        "gain_unlimited": _ratio(variance, with_par - float(noise.mean())),
        "correlation": float(np.corrcoef(centred, par_centred)[0, 1]),
        # Two games of a deal from both seats against two of deals of their own.
        "both_seats": _ratio(variance / 2, _strata_variance(pairs)),
    }


def decided(decks: dict[str, dict[str, np.ndarray]], plays: int) -> float:
    """The share of the network's own result against itself, its plays of par pooled,
    that the opening hands decide: the variance of the deals' par, its noise taken
    out, over the variance of a play's result (each about its deck's mean)."""
    between, total = [], []
    for found in decks.values():
        plays_ = found["par"]
        par0 = plays_.mean(1)
        noise = float((plays_.var(1, ddof=1) / plays).mean())
        between.append(float(par0.var(ddof=1)) - noise)
        total.append(float(plays_.var(ddof=1)))
    return float(np.mean(between) / np.mean(total))


def reading(gain: float, error: float) -> str:
    if gain - 2 * error >= PAYS:
        return "pays"
    if gain + 2 * error <= DOES_NOT:
        return "does not pay"
    return "not told apart"


def resampled(decks: dict[str, dict[str, np.ndarray]], resamples: int, seed: int) -> float:
    """The standard error of the gain, each deck's deals drawn again with replacement."""
    drawn = np.random.default_rng(seed)
    gains = []
    for _ in range(resamples):
        again = {}
        for deck, found in decks.items():
            deals = drawn.integers(0, len(found["par"]), len(found["par"]))
            again[deck] = {"results": found["results"][deals], "par": found["par"][deals]}
        gains.append(gain(again))
    return float(np.nanstd(gains, ddof=1))


def arrays(played: dict[str, Any], stand_in: str) -> dict[str, dict[str, np.ndarray]]:
    return {
        deck: {
            "results": np.array(
                [[score(one), score(other)] for one, other in found["games"][stand_in]]
            ),
            "par": np.array([[score(outcome) for outcome in plays] for plays in found["par"]]),
        }
        for deck, found in played["decks"].items()
    }


def report(args: argparse.Namespace) -> None:
    played = json.loads(args.played.read_text(encoding="utf8"))
    described = played["described"]
    plays = int(described["plays"])
    decks = list(played["decks"])
    result: dict[str, Any] = {"described": described, "decks": decks, "stand_ins": {}}
    print(
        f"A deal's par: {described['network']} against each stand-in in the mirrors of "
        f"{', '.join(decks)};\n{described['deals']} deals a deck, each from both seats, "
        f"{plays} plays of par a deal (the network against itself, the opening hands kept)."
    )
    print(
        f"Marks: par pays at a gain of {PAYS} or more by two standard errors, "
        f"does not at {DOES_NOT} or less.\n"
    )
    header = (
        f"{'':<22}{'Games':>7}{'Won':>8}{'Variance':>10}{'With par':>10}"
        f"{'Gain':>15}{'Reading':>16}{'Unlimited':>11}{'Corr.':>7}{'Both seats':>12}"
    )
    for stand_in in described["stand_ins"]:
        found = arrays(played, stand_in)
        pooled = measures(found, plays)
        error = resampled(found, args.resamples, args.seed)
        pooled["gain_error"] = error
        pooled["reading"] = reading(pooled["gain"], error)
        each = {deck: measures({deck: found[deck]}, plays) for deck in decks}
        result["stand_ins"][stand_in] = {"pooled": pooled, "decks": each}
        print(f"Stand-in {stand_in}")
        print(header)
        rows = [("pooled", pooled), *each.items()]
        for name, measured in rows:
            gain = f"{measured['gain']:.2f}" + (
                f" ± {measured['gain_error']:.2f}" if "gain_error" in measured else ""
            )
            print(
                f"{name:<22}{int(measured['games']):>7,}{measured['won']:>8.1%}"
                f"{measured['variance']:>10.4f}{measured['with_par']:>10.4f}{gain:>15}"
                f"{measured.get('reading', ''):>16}{measured['gain_unlimited']:>11.2f}"
                f"{measured['correlation']:>7.2f}{measured['both_seats']:>12.2f}"
            )
        print(
            f"Games to tell 60% from 50% by two standard errors: about "
            f"{400 * pooled['variance']:.0f} plainly, {400 * pooled['with_par']:.0f} with par.\n"
        )
    share = decided(arrays(played, described["stand_ins"][0]), plays)
    result["opening_hands_decide"] = share
    print(
        f"The opening hands decide {share:.2f} of the network's own result against itself "
        "(its plays of par, about each deck's mean, their noise taken out)."
    )
    args.played.with_name("report.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    played = commands.add_parser("play", help="the stand-ins' games and the deals' par")
    played.add_argument("network", type=Path)
    played.add_argument("--stand-in", action="append", required=True)
    played.add_argument("--decks", nargs="+", default=DECKS)
    played.add_argument("--deals", type=int, default=256)
    played.add_argument("--plays", type=int, default=16)
    played.add_argument("--hand", type=int, default=5)
    played.add_argument("--first-seed", type=int, default=FIRST_SEED)
    played.add_argument("--par-seed", type=int, default=PAR_SEED)
    played.add_argument("--limit", type=int, default=4096)
    played.add_argument("--device", default="cpu")
    played.add_argument("--threads", type=int, default=4)
    played.add_argument("--slots", type=int, default=64)
    played.add_argument("--torch-threads", type=int, default=4)
    played.add_argument("--output", type=Path, required=True)
    read = commands.add_parser("report", help="the reading")
    read.add_argument("played", type=Path)
    read.add_argument("--resamples", type=int, default=RESAMPLES)
    read.add_argument("--seed", type=int, default=2012)
    args = parser.parse_args()
    if args.command == "play":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        play(args)
    else:
        report(args)


if __name__ == "__main__":
    main()

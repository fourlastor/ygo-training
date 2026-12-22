"""A cap on the backrow (experiments/2026-11-28-backrow-cap.md): a deck's champion measured on
its deck's suite against a held network as evaluate-suite measures it, kept from setting a
spell or trap where it already holds CAP of them face-down.

    uv run python tools/backrow_cap.py play CHAMPION --held START --suite SUITE --cap 1 \\
        --device cuda --output OUT/DECK/cap-1.json
    uv run python tools/backrow_cap.py play CHAMPION --held START --suite SUITE \\
        --device cuda --output OUT/DECK/uncapped.json
    uv run python tools/backrow_cap.py report OUT --measured analysis/many-teachers/champions \\
        --clusters data/deck-clusters/batch-seven.json --start START \\
        --champions runs/cluster-champions --decks DECK ... --caps 1 2

`play` deals every case of the suite as evaluate-suite deals it: its seed plus its place in the
suite (or its seed_index) times ten million, so many games against each opponent, the seats in
turn. The champion plays the measured seat and the held network the other, both at their
first choice. With CAP, at each decision of the champion's seat where its own spell and trap
zones hold CAP or more face-down cards (as its view shows them), its answers that set a spell
or trap are taken away where another answer is left, and it takes its first choice among the
others. A decision where that changed its answer is a bite. The file is an evaluate-suite
measure's (each case's outcomes and its games by opponent), with the bites.

`report`, without a mark: each deck's capped measures less its uncapped one by opponent on the
same deals, the decks it meets each cluster alike and those held out each alike
(tools/deck_clusters.py gain), the decks pooled each alike; the bites a game. Beside, the
champion's own gain over the start on the same suite. Each uncapped measure must be the
champion's own evaluate-suite measure there game for game, that `play` plays evaluate-suite's
games: this machine's where one was made here (OUT/DECK/evaluate-suite.json), the one it was
made with otherwise (MEASURED/DECK/clusters-960.json). Two machines can part at a decision
their networks score as near as their arithmetic tells apart, so a deck's own measure is made
again here where they do.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from deck_clusters import gain, pooled
from exploiter_departures import first_choices, setup
from pairing_exploiters_breadth import measure
from pairing_exploiters_curve import relative

SET = "SetSpellTrap"
# The view's numbers (native/ygo-model-input/seat/src/view.rs): the seat's own cards have the
# controller 0; the spell and trap zones are location 4; OCGCore's face-down positions.
OWN = 0
SPELL_TRAP_ZONE = 4
FACE_DOWN = (2, 8)
OUTCOME = {1.0: "win", -1.0: "loss", 0.0: "draw"}


def result_for(over: dict[str, Any], seat: int) -> float:
    """A duel's result for ``seat``: +1, -1, or 0 for a draw or a duel the limit stops."""
    winner = over.get("winner")
    if over.get("limit") or winner not in (0, 1):
        return 0.0
    return 1.0 if winner == seat else -1.0


def backrow(view: dict[str, Any]) -> int:
    """The face-down cards in the seat's own spell and trap zones, as its view shows them."""
    return sum(
        1
        for card in view.get("cards", ())
        if card.get("controller") == OWN
        and card.get("location") == SPELL_TRAP_ZONE
        and card.get("position") in FACE_DOWN
    )


def capped(scores: np.ndarray, kinds: list[str], offered: np.ndarray) -> np.ndarray | None:
    """The scores with the answers that set a spell or trap taken away, where the decision
    offers one and another answer besides; None otherwise."""
    setting = np.array([kind == SET for kind in kinds], dtype=bool) & offered
    if not setting.any() or not (offered & ~setting).any():
        return None
    kept = scores.copy()
    kept[setting] = -np.inf
    return kept


def dealt(suite: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Every game of the suite as evaluate-suite deals it, case by case in its order."""
    from ygo_training.orchestration import evaluation_assignments

    games = []
    for index, case in enumerate(suite["cases"]):
        if case.get("opponent_policy") != "checkpoint":
            raise SystemExit(f"{case['name']}: not a case against a checkpoint")
        opponents = [name.strip() for name in str(case["opponent"]).split(",") if name.strip()]
        offset = int(case.get("seed_index", index)) * 10_000_000
        for game in evaluation_assignments(opponents, int(case["games"]), seed + offset):
            games.append(
                {
                    **game,
                    "case": str(case["name"]),
                    "learner": str(case["learner"]),
                    "other": "checkpoint",
                }
            )
    return games


def scores_of(network: Any, arrays: dict[str, np.ndarray], rows: np.ndarray, device: str):
    """The scores of ``network`` at the decisions ``rows`` of a round, asked as
    `first_choices` asks it."""
    import torch

    from ygo_training import apart

    count = len(arrays["action_mask"])
    given = arrays if len(rows) == count else {name: array[rows] for name, array in arrays.items()}
    with torch.no_grad():
        logits, _ = apart.answered(network, given, device)
    return logits.float().cpu().numpy()


def played(
    pool: Any, champion: Any, held: Any, device: str, games: list[dict], cap: int | None
) -> list[dict[str, Any]]:
    """The games played through ``pool`` to their end, the champion in each game's measured
    seat and the held network in the other, both at their first choice, the champion capped
    by ``cap``: how each duel ended and the bites in it."""
    networks = (champion, held)
    first = pool.submit([setup(game["learner"], game, networks) for game in games], show=True)
    found: list[dict[str, Any]] = [{"over": None, "bites": 0} for _ in games]
    answers: Any = ()
    while True:
        round_ = pool.step(answers)
        for over in round_.finished:
            found[int(over["duel"]) - first]["over"] = {
                name: over.get(name) for name in ("winner", "limit", "decisions", "turns")
            }
        if not len(round_):
            if round_.in_flight:
                raise SystemExit(f"{round_.in_flight} duels neither ended nor asked")
            break
        places = (round_.duel - first).tolist()
        players = round_.player.tolist()
        seats = [int(games[place]["learner_player"]) for place in places]
        mine = np.array([r for r in range(len(places)) if players[r] == seats[r]], dtype=np.int64)
        theirs = np.array([r for r in range(len(places)) if players[r] != seats[r]], dtype=np.int64)
        chosen = np.zeros(len(places), dtype=np.int64)
        if len(theirs):
            chosen[theirs] = first_choices(held, round_.arrays, theirs, device)
        if len(mine):
            scores = scores_of(champion, round_.arrays, mine, device)
            best = scores.argmax(-1)
            if cap is not None:
                kinds = round_.arrays["action_kind"][mine]
                offered = round_.arrays["action_mask"][mine].astype(bool)
                for place_in, row in enumerate(mine.tolist()):
                    if backrow(round_.views[row]) < cap:
                        continue
                    # The slots past the decision's answers only pad: they have no kind.
                    names = [
                        pool.choice_names[int(kind)] if here else ""
                        for kind, here in zip(kinds[place_in], offered[place_in], strict=True)
                    ]
                    kept = capped(scores[place_in], names, offered[place_in])
                    if kept is None:
                        continue
                    answer = int(kept.argmax())
                    if answer != int(best[place_in]):
                        found[places[row]]["bites"] += 1
                        best[place_in] = answer
            chosen[mine] = best
        answers = np.array(chosen, dtype=np.uint32)
    return found


def play(args: argparse.Namespace) -> None:
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.evaluation_suite import load_evaluation_suite
    from ygo_training.pool import DuelPool

    started = time.monotonic()
    suite = load_evaluation_suite(args.suite.resolve())
    games = dealt(suite, args.seed)
    champion, _ = load_inference_model(args.champion, device=args.device)
    held, _ = load_inference_model(args.held, device=args.device)
    champion.eval()
    held.eval()
    with DuelPool(ROOT, threads=args.pool_threads, slots=args.pool_slots) as pool:
        found = played(pool, champion, held, args.device, games, args.cap)
    cases: dict[str, Any] = {}
    for game, told in zip(games, found, strict=True):
        result = result_for(told["over"], int(game["learner_player"]))
        case = cases.setdefault(
            game["case"], {"games": 0, "bites": 0, "outcomes": [], "by_opponent": {}}
        )
        case["games"] += 1
        case["bites"] += told["bites"]
        case["outcomes"].append(OUTCOME[result])
        mine = case["by_opponent"].setdefault(
            game["opponent"], {"games": 0, "wins": 0, "losses": 0, "bites": 0}
        )
        mine["games"] += 1
        mine["wins"] += int(result == 1.0)
        mine["losses"] += int(result == -1.0)
        mine["bites"] += told["bites"]
    result = {
        "seed": args.seed,
        "suite": str(args.suite.resolve()),
        "cap": args.cap,
        "opponent_checkpoint": {"path": str(args.held.resolve())},
        "records": [{"checkpoint": str(args.champion.resolve()), "evaluation_suite": cases}],
        "seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n", encoding="utf8")
    bites = sum(case["bites"] for case in cases.values())
    print(
        f"{time.strftime('%H:%M')} {args.output}: {len(games)} games, {bites} bites, "
        f"{result['seconds'] / 60:.1f} minutes"
    )


def same_games(one: Path, other: Path) -> tuple[int, int]:
    """How many games of two measures differ, case by case, and how many there are."""
    cases = [
        json.loads(path.read_text(encoding="utf8"))["records"][0]["evaluation_suite"]
        for path in (one, other)
    ]
    if set(cases[0]) != set(cases[1]):
        raise SystemExit(f"{one} and {other} are not of the same cases")
    differ = count = 0
    for name in cases[0]:
        games, others = cases[0][name]["outcomes"], cases[1][name]["outcomes"]
        if len(games) != len(others):
            raise SystemExit(f"{one} and {other}: {name} is not as many games")
        differ += sum(a != b for a, b in zip(games, others, strict=True))
        count += len(games)
    return differ, count


def bites_of(path: Path) -> tuple[int, int]:
    """A measure's bites and its games."""
    (record,) = json.loads(path.read_text(encoding="utf8"))["records"]
    cases = record["evaluation_suite"].values()
    return sum(case["bites"] for case in cases), sum(case["games"] for case in cases)


def report(
    out: Path,
    measured: Path,
    found: dict[str, Any],
    decks: list[str],
    caps: list[int],
    start: Path,
    champions: Path,
) -> dict[str, Any]:
    clusters, held_out = found["clusters"], set(found["held"])
    result: dict[str, Any] = {"caps": caps, "decks": {}, "pooled": {}}
    for deck in decks:
        champion = champions / f"{deck}-clusters-mean" / "960.pt"
        uncapped = out / deck / "uncapped.json"
        deals, base = measure(uncapped, champion, start)
        # The champion's evaluate-suite measure: this machine's where one was made here
        # (OUT/DECK/evaluate-suite.json), the measure it was made with otherwise.
        here = out / deck / "evaluate-suite.json"
        own = here if here.is_file() else measured / deck / "clusters-960.json"
        own_deals, _ = measure(own, champion, start)
        if own_deals != deals:
            raise SystemExit(f"{own}: not the uncapped measure's deals")
        differ, count = same_games(uncapped, own)
        if differ:
            raise SystemExit(
                f"{deck}: {differ} of {count} uncapped games are not the champion's own measure "
                f"of them ({own}): `play` does not play evaluate-suite's games"
            )
        start_deals, begun = measure(measured / deck / "start.json", start, start)
        if relative(start_deals[1]) != relative(deals[1]) or start_deals[0] != deals[0]:
            raise SystemExit(f"{deck}: the start was measured on other deals")
        met = [o for o in base if o not in held_out]
        out_held = [o for o in base if o in held_out]
        told: dict[str, Any] = {
            "games": count,
            "held_to": relative(own),
            "champion": gain(base, begun, clusters, met, True),
            "caps": {},
        }
        for cap in caps:
            path = out / deck / f"cap-{cap}.json"
            its, ours = measure(path, champion, start)
            if its != deals or {o: n for o, (_, n) in ours.items()} != {
                o: n for o, (_, n) in base.items()
            }:
                raise SystemExit(f"{path}: not the uncapped measure's deals")
            bites, games = bites_of(path)
            told["caps"][str(cap)] = {
                "met": gain(ours, base, clusters, met, True),
                "held": gain(ours, base, clusters, out_held, False),
                "bites": bites / games,
            }
        result["decks"][deck] = told
    for cap in caps:
        each = [told["caps"][str(cap)] for told in result["decks"].values()]
        result["pooled"][str(cap)] = {
            "met": pooled([one["met"] for one in each]),
            "held": pooled([one["held"] for one in each]),
            "bites": sum(one["bites"] for one in each) / len(each),
        }
    result["champion"] = pooled([told["champion"] for told in result["decks"].values()])
    return result


def points_of(value: tuple[float, float]) -> str:
    return f"{100 * value[0]:+.2f} ± {100 * value[1]:.2f}"


def shown(result: dict[str, Any]) -> str:
    lines = [
        (
            "A cap on the backrow: each champion kept from setting a spell or trap where it "
            "holds the cap of them face-down, on its deck's suite against batch seven, less the "
            "same champion uncapped on the same deals, in points; the decks pooled, each alike. "
            "Every uncapped game was the champion's own evaluate-suite measure of it."
        ),
        f"Beside, the champions' own gain over batch seven there: {points_of(result['champion'])}",
    ]
    for cap, told in result["pooled"].items():
        lines.append(
            f"A cap of {cap}: the decks met, each cluster alike, {points_of(told['met'])}; those "
            f"held out {points_of(told['held'])}; {told['bites']:.2f} bites a game"
        )
    lines.append("Each deck (its champion's own gain; then each cap):")
    for deck, told in result["decks"].items():
        parts = "; ".join(
            f"cap {cap} {points_of(each['met'])} ({each['bites']:.2f} bites a game)"
            for cap, each in told["caps"].items()
        )
        lines.append(f"  {deck} ({points_of(told['champion'])}): {parts}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parts = parser.add_subparsers(dest="part", required=True)
    playing = parts.add_parser("play", help="a champion's suite, capped or not")
    playing.add_argument("champion", type=Path)
    playing.add_argument("--held", type=Path, required=True)
    playing.add_argument("--suite", type=Path, required=True)
    playing.add_argument("--cap", type=int)
    playing.add_argument("--seed", type=int, default=2012)
    playing.add_argument("--device", default="cpu")
    playing.add_argument("--pool-threads", type=int, default=4)
    playing.add_argument("--pool-slots", type=int, default=64)
    playing.add_argument("--output", type=Path, required=True)
    reading = parts.add_parser("report", help="the caps, told")
    reading.add_argument("out", type=Path)
    reading.add_argument("--measured", type=Path, required=True)
    reading.add_argument("--clusters", type=Path, required=True)
    reading.add_argument("--start", type=Path, required=True)
    reading.add_argument("--champions", type=Path, required=True)
    reading.add_argument("--decks", nargs="+", required=True)
    reading.add_argument("--caps", nargs="+", type=int, required=True)
    args = parser.parse_args()
    if args.part == "play":
        if args.cap is not None and args.cap < 0:
            raise SystemExit("a cap is a count of face-down spells and traps, none or more")
        play(args)
        return
    found = json.loads(args.clusters.read_text(encoding="utf8"))
    result = report(
        args.out, args.measured, found, args.decks, args.caps, args.start, args.champions
    )
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(shown(result))


if __name__ == "__main__":
    main()

"""A duel a person played on the web client, read again: each decision of
the network's seat beside another checkpoint's and the pilot's answers, or
the duel played on from each of the person's decisions where the checkpoint
would have answered otherwise.

    uv run python tools/web_client_reading.py beside CHECKPOINT SAVED.json... [--other CHECKPOINT]
    uv run python tools/web_client_reading.py what-if CHECKPOINT SAVED.json... [--playouts 64] [--every-kind]
    uv run python tools/web_client_reading.py stopped CHECKPOINT SAVED.json...
    uv run python tools/web_client_reading.py seated CHECKPOINT SAVED.json... [--index INDEX] [--deals 32] [--output OUT.json]

A file is a duel as `tools/web_client_duels.py` reads one; check first that
the page played it as the trainer's seat plays it.

`beside`: the duel read again as a recorded one, the network's seat asked
CHECKPOINT (the one the page played) and `--other` beside it, the pilot of
each deck asked alongside. For each decision of the network's seat: its
answer, how sure it was, its chances by its value head, and the other
checkpoint's and the pilot's answers where they are others; the person's
answers between, but for their passes. A selection the pilot answers as
recorded is walked in the pilot's order of picks, so at such a step an
answer said to be another may be the same cards picked in another order.

`what-if`: the person's seat is their record handed over to a caller where
it is cut (`handover` of a seat's setup), the network's seat a caller
throughout, its pilot made with the page's seed, as the page seated it: up
to the cut the duel is the person's, their zones and copies as they gave
them. The duel is first played whole this way and compared with the record.
Then at each of the person's decisions (Main and Battle Phase commands, or
every kind with `--every-kind`) where CHECKPOINT's first choice is another
answer, it is played on twice, with the person's answer and with the
checkpoint's, the checkpoint then answering both seats: once by its first
choices and PLAYOUTS times sampled from its probabilities. A duel the
network answered alone (the challenges of Beat the Model) is played on
alone: no pilot places a card, at the person's seat either once it is
handed over. The checkpoint
plays the person's deck after a cut, so it should be one that plays both
decks. Each branch tells the person's wins of each answer's playouts, and
is marked where they are a sixth of the playouts apart or more.

`stopped`: a duel saved before its end, as a surrender leaves one, read
again to its last answer kept with CHECKPOINT asked at both seats: the
person's chances at their last decision by its value head at their seat,
the checkpoint judging their position as if it played their deck, a biased
view; and at the network's last decision its own chances, told as the
person's (one less them). A duel played to its end is passed over. Beside,
the median of each over the duels told.

`seated`: what the person's deck carries, CHECKPOINT seated with it in
their place, at its first choice at both seats and with no pilot at
either, the zones its cards go to its own, as Beat the Model seats it. The
network's deck must be one of the site's (`SITE_DECKS`). Each duel's own
deal is played again, its Decks in their order and the engine's seed its
own, the checkpoint in the person's seat: its result beside theirs. Then
each pairing of a person's deck and the deck it met, a deck as a list
whatever its order, is played on DEALS new deals of its own, each Main Deck
shuffled by a seed of the pairing, from each seat: the checkpoint's rate
with the person's deck. Told beside the share of the person's cards the
checkpoint never met, in none of the decks it was trained against
(`--trained`, the keys of a deck-clusters file), and the deck of the pool
the person's is, where it is one (`matched`). Each person alike, a person
the browser of the duel's token in INDEX (the site's games, as
`analysis/ladder/games/index.json.txt` keeps them; without it each duel is
a person's), with its standard error over persons, of the duels played to
their end: the persons' rate; the checkpoint's in their seats on the same
deals, and theirs less its, paired; its rate with their decks on new deals
at the same rungs, and theirs less it; and that rate less the 71
tournament decks' against the same rungs (one less `SITE_DECKS`). Beside,
the duels stopped before their end and how the checkpoint fares on their
deals, and each deck: how much of it was never met, its rungs, the
checkpoint's rate with it less the 71's, and the decks of the pool and the
persons' own lists, each deck alike.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from deal_par import variant
from web_client_duels import kept, read

from ygo_training.checkpoints import load_inference_model
from ygo_training.edopro import PROCESSOR_THREADS, describer
from ygo_training.edopro_review import alike, checkpoint_asked, decisions, matched, reread
from ygo_training.environment import Environment
from ygo_training.inference import scored
from ygo_training.pool import SHOWN, DuelPool, evaluate_games, one_view, seat_of, view_of

COMMANDS = ("Idle", "Battle")
# Two answers' playouts this far apart, of every so many, are marked.
APART = 6
# The network's rate with each of Beat the Model's decks against the 71
# tournament decks, both seats its own, 568 games a deck
# (experiments/2026-11-27-series-against-persons.md, Design).
SITE_DECKS = {
    "toon": 0.120,
    "pyramid": 0.190,
    "spellcaster": 0.225,
    "fortune-lady": 0.264,
    "crystal": 0.343,
    "cyber": 0.411,
    "fabled": 0.493,
    "dark-world": 0.555,
    "blackwing": 0.595,
    "quickdraw-plant": 0.609,
    "gravekeeper": 0.632,
    "agents": 0.681,
    "six-samurai": 0.717,
    "machina": 0.746,
    "verdict": 0.768,
}
# The decks batch seven was trained against.
TRAINED = ROOT / "data/deck-clusters/batch-seven.json"
# The first seed of a pairing's new deals is this, and a thousand times a
# number the pairing gives.
SEATED_SEED = 50_000_000


def recorded(
    environment: Environment, saved: dict[str, Any]
) -> tuple[dict[str, Any], list[str | None]]:
    """The saved duel played again as the engine played it, and its decks."""
    replay = kept(saved)
    record = reread(environment, replay)
    names = [matched(environment, cards["main"])[0] for cards in replay["decks"]]
    return record, names


def first_choice(model: torch.nn.Module, environment: Environment, view: dict[str, Any]) -> int:
    count = len(view["choices"])
    return int(scored(model, environment, [view], "cpu")[0][0, :count].argmax())


def sampled_choice(
    model: torch.nn.Module, environment: Environment, view: dict[str, Any], rng: random.Random
) -> int:
    count = len(view["choices"])
    scores = scored(model, environment, [view], "cpu")[0][0, :count]
    weights = torch.softmax(scores.double(), -1).tolist()
    return rng.choices(range(count), weights)[0]


def played(
    environment: Environment,
    model: torch.nn.Module,
    saved: dict[str, Any],
    *,
    cut: int | None = None,
    answer: str | None = None,
    sampled: int | None = None,
    shown: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The duel with the person's record cut before the engine's answer
    `cut`, or whole to its last answer kept. After the cut the person's
    first question is answered as `answer` says ("person": as recorded,
    with `shown` the view of it read whole; "network": the checkpoint's
    first choice), and every one after it by the checkpoint, at both seats:
    by its first choice, or with `sampled` drawn from its probabilities by
    that seed. The person's views while recorded, and the end."""
    record, names = recorded(environment, saved)
    human = int(saved["duel"]["human"])
    network = 1 - human
    kept_record = dict(record["record"])
    responses = kept_record["responses"]
    if cut is not None:
        kept_record["responses"] = [
            given for at, given in enumerate(responses) if int(given[0]) != human or at < cut
        ]
    # The network answering alone on the page (the challenges of Beat the Model), the zone a
    # card goes to included: so it answers here, at the person's seat too once it is theirs.
    alone = bool(saved.get("alone"))
    seats: list[dict[str, Any]] = [{}, {}]
    # The checkpoint answers at both seats after the cut: each is shown what it was trained on.
    seats[human] = {
        **SHOWN[view_of(model)], "control": "record", "handover": True, "observe": True, "alone": alone
    }  # fmt: skip
    seats[network] = {**seat_of(model), "alone": alone}
    setup: dict[str, Any] = {
        # The page makes its pilot with its policy seed and one more; an
        # episode makes a seat's pilot with this seed and the seat's number.
        "seed": (int(saved["policy_seed"]) + 1 - network) % 2**64,
        # A seat needs the name of a deck of the pool; its cards are the record's.
        "decks": [name or min(environment.decks) for name in names],
        "seats": seats,
        "record": kept_record,
        "keep_record": True,
    }
    if alone:
        # No zone is left to a pilot: the network is shown where a card goes.
        setup["options"] = {"delegate_placement": False}
    if cut is None and record["winner"] is None:
        # A duel saved before its end is played to its last answer kept.
        setup["limit"] = len(responses)
    rng = random.Random(sampled)
    views: list[dict[str, Any]] = []
    handed = False
    with environment.start(setup) as episode:
        while True:
            event = episode.advance()
            views.extend(view for view in event["samples"] if int(view["player"]) == human)
            view = event["decision"]
            if view is not None:
                person = int(view["player"]) == human
                if person and not handed:
                    handed = True
                    if answer == "person":
                        if shown is None:
                            raise ValueError("the person's answer is named by the view read whole")
                        if [c["kind"] for c in view["choices"]] != [
                            c["kind"] for c in shown["choices"]
                        ]:
                            raise ValueError(
                                f"the person is asked another decision at answer {cut}"
                            )
                        choice = int(shown["chosen"])
                    else:
                        choice = first_choice(model, environment, view)
                elif sampled is None or not handed:
                    choice = first_choice(model, environment, view)
                else:
                    choice = sampled_choice(model, environment, view, rng)
                episode.choose(choice)
            if event["over"] is not None:
                return views, event["over"]


def departures(
    environment: Environment,
    model: torch.nn.Module,
    views: list[dict[str, Any]],
    every_kind: bool = False,
) -> list[dict[str, Any]]:
    """The person's decisions, read whole, where the checkpoint's first
    choice is another answer: the first step of a selection, a command but
    with `every_kind`."""
    describe = describer(environment)
    found = []
    for view in views:
        said = [describe(view, index) for index in range(len(view["choices"]))]
        if view["step"] != 0 or (not every_kind and said[0].split(":")[0] not in COMMANDS):
            continue
        first = first_choice(model, environment, view)
        if alike(view, int(view["chosen"]), first):
            continue
        found.append(
            {
                "answer": int(view["answer"]),
                "turn": int(view["turn"]),
                "theirs": said[int(view["chosen"])],
                "its": said[first],
                "view": view,
            }
        )
    return found


WORKER: dict[str, Any] = {}


def _start(checkpoint: str) -> None:
    torch.set_num_threads(1)
    WORKER["environment"] = Environment(ROOT)
    WORKER["model"] = load_inference_model(Path(checkpoint), device="cpu")[0]


def _branch(task: tuple[Path, int, str, int | None, dict[str, Any]]) -> tuple[tuple, bool]:
    path, cut, answer, sampled, view = task
    saved = read(path)
    _, over = played(
        WORKER["environment"],
        WORKER["model"],
        saved,
        cut=cut,
        answer=answer,
        sampled=sampled,
        shown=view,
    )
    return (str(path), cut, answer, sampled), over["winner"] == int(saved["duel"]["human"])


def what_if(args: argparse.Namespace) -> None:
    torch.set_num_threads(PROCESSOR_THREADS)
    model, _ = load_inference_model(args.checkpoint, device="cpu")
    tasks = []
    branches: list[tuple[Path, dict[str, Any]]] = []
    with Environment(ROOT) as environment:
        for path in args.saved:
            saved = read(path)
            record, _ = recorded(environment, saved)
            views, over = played(environment, model, saved)
            same = over["record"]["responses"] == record["record"]["responses"]
            print(
                f"{path.name}: played whole, {'the duel recorded' if same else 'NOT the duel recorded'} "
                f"({over['decisions']} answers, {len(views)} decisions of the person's)"
            )
            if not same:
                continue
            for found in departures(environment, model, views, args.every_kind):
                branches.append((path, found))
                for answer in ("person", "network"):
                    for seed in [None, *range(args.playouts)]:
                        tasks.append((path, found["answer"], answer, seed, found["view"]))
    if not tasks:
        return
    with Pool(args.workers, initializer=_start, initargs=(str(args.checkpoint),)) as pool:
        won = dict(pool.map(_branch, tasks, chunksize=2))
    for path, found in branches:
        key = (str(path), found["answer"])
        shares = {
            answer: sum(won[(*key, answer, seed)] for seed in range(args.playouts))
            for answer in ("person", "network")
        }
        first = {answer: "won" if won[(*key, answer, None)] else "lost" for answer in shares}
        line = (
            f"{path.name} turn {found['turn']}: you {found['theirs']}; it {found['its']} | "
            f"yours {shares['person']}/{args.playouts} ({first['person']} by first choices), "
            f"its {shares['network']}/{args.playouts} ({first['network']})"
        )
        if abs(shares["person"] - shares["network"]) * APART >= args.playouts:
            line += "  <-- " + (
                "yours better" if shares["person"] > shares["network"] else "its better"
            )
        print(line)


def beside(args: argparse.Namespace) -> None:
    torch.set_num_threads(PROCESSOR_THREADS)
    model, _ = load_inference_model(args.checkpoint, device="cpu")
    other = load_inference_model(args.other, device="cpu")[0] if args.other else None
    view_shown = view_of(model) if other is None else one_view(model, other)
    with Environment(ROOT) as environment:
        for path in args.saved:
            saved = read(path)
            human = int(saved["duel"]["human"])
            record, names = recorded(environment, saved)
            seats = [seat != human for seat in (0, 1)]
            first = checkpoint_asked(model, environment, seats)
            second = checkpoint_asked(other, environment, seats) if other is not None else None

            def asked(view: dict[str, Any], first=first, second=second) -> dict[str, Any]:
                found = first(view)
                if found and second is not None:
                    found["other"] = second(view)["model"]
                return found

            shown: list[dict[str, Any]] = []
            # A duel saved before its end is read to its last answer kept.
            stop = len(record["record"]["responses"]) if record["winner"] is None else None
            rows = decisions(
                environment,
                record["record"],
                names,
                views=[view_shown if seat else "shown" for seat in seats],
                stop=stop,
                asked=asked,
                shown=shown,
            )
            if record["winner"] is None:
                # A surrender or a game left: the save does not say which.
                ended = "stopped before its end"
            else:
                ended = f"{'the person' if record['winner'] == human else 'the network'} won"
            print(f"== {path.name}: {ended}, {record['turns']} turns")
            told = asked_pilot = with_other = with_pilot = 0
            for row, view in zip(rows, shown, strict=True):
                said = row["said"][row["chosen"]]
                if row["player"] == human:
                    if len(row["said"]) > 1 and not said.startswith("Chain: Pass"):
                        print(f"t{row['turn']:>2} {row['phase']:<11} PERSON {said}")
                    continue
                told += 1
                line = (
                    f"t{row['turn']:>2} {row['phase']:<11} NET [{len(row['said'])}] {said} "
                    f"p={row['probabilities'][row['chosen']]:.2f} ch={row['chances']:.2f} "
                    f"lp={view['life_points']}"
                )
                if "other" in row and not alike(view, row["chosen"], row["other"]):
                    line += f" | other: {row['said'][row['other']]}"
                else:
                    with_other += 1
                if row["pilot"] is not None:
                    asked_pilot += 1
                    if alike(view, row["chosen"], row["pilot"]):
                        with_pilot += 1
                    else:
                        line += f" | pilot: {row['said'][row['pilot']]}"
                print(line)
            summary = f"   {told} decisions of the network; " + (
                f"the pilot's answer in {with_pilot}" if asked_pilot else "no pilot beside it"
            )
            if other is not None:
                summary += f"; the other checkpoint's in {with_other}"
            print(summary)


def stopped(args: argparse.Namespace) -> None:
    torch.set_num_threads(PROCESSOR_THREADS)
    model, _ = load_inference_model(args.checkpoint, device="cpu")
    persons: list[float] = []
    networks: list[float] = []
    with Environment(ROOT) as environment:
        # Both seats asked: at the person's, the checkpoint plays their deck.
        asked = checkpoint_asked(model, environment, [True, True])
        for path in args.saved:
            saved = read(path)
            human = int(saved["duel"]["human"])
            record, names = recorded(environment, saved)
            if record["winner"] is not None:
                print(f"== {path.name}: played to its end, passed over")
                continue
            stop = len(record["record"]["responses"])
            rows = decisions(
                environment,
                record["record"],
                names,
                views=[view_of(model)] * 2,
                stop=stop,
                asked=asked,
            )
            decks = [name or "a deck that is no list of the pool" for name in names]
            print(
                f"== {path.name}: stopped at turn {record['turns']}, the person "
                f"{'first' if human == 0 else 'second'} with {decks[human]} against "
                f"{decks[1 - human]}"
            )
            person = [row for row in rows if row["player"] == human]
            network = [row for row in rows if row["player"] != human]
            if person:
                persons.append(person[-1]["chances"])
                print(
                    f"   the person's chances at their last decision (turn "
                    f"{person[-1]['turn']}): {person[-1]['chances']:.2f}"
                )
            else:
                print("   the person gave no answer")
            if network:
                networks.append(1.0 - network[-1]["chances"])
                print(
                    f"   at the network's last decision (turn {network[-1]['turn']}), its "
                    f"chances told as the person's: {1.0 - network[-1]['chances']:.2f}"
                )
            else:
                print("   the network gave no answer")
    for told, values in (
        ("at their last decisions", persons),
        ("at the network's last decisions, told as theirs", networks),
    ):
        if values:
            print(
                f"The person's chances {told}: median {statistics.median(values):.2f} "
                f"of {len(values)} duels"
            )


def ended(winner: int | None, seat: int) -> float | None:
    """A duel's result for ``seat``: 1 won, 0 lost, a half drawn (``winner``
    2); ``None`` where it stopped before its end."""
    if winner is None:
        return None
    return 1.0 if winner == seat else 0.0 if winner == 1 - seat else 0.5


OUTCOMES = {"win": 1.0, "loss": 0.0, "draw": 0.5}


def listed(deck: dict[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """A deck as a list, whatever the order its cards came in."""
    return tuple(sorted(deck["main"])), tuple(sorted(deck["extra"]))


def pairing_seed(deck: dict[str, Any], against: str) -> int:
    """The first seed of the new deals of ``deck`` against ``against``: the
    same in every reading, another for another pairing but by chance."""
    told = json.dumps([*listed(deck), against]).encode()
    return SEATED_SEED + int(hashlib.sha256(told).hexdigest(), 16) % 100_000 * 1_000


def dealt(record: dict[str, Any], decks: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    """A new deal of ``decks`` under ``record``'s rules: each Main Deck
    shuffled by ``seed`` from its list, so that a deal is the same whatever
    order the cards came in, and the engine's seed that of a duel of
    ``seed`` (`deal_par.variant`); no answers."""
    ordered = [
        {**deck, "main": list(listed(deck)[0]), "extra": list(listed(deck)[1])} for deck in decks
    ]
    return variant({**record, "decks": ordered}, seed, 0)


def never_met(deck: dict[str, Any], met: set[int]) -> float:
    """The share of a deck's copies, Main and Extra, of cards not in ``met``."""
    cards = [*deck["main"], *deck["extra"]]
    return sum(code not in met for code in cards) / max(len(cards), 1)


def over_persons(values: dict[str, list[float]]) -> tuple[float, float, int]:
    """Each person alike: the mean of their means, its standard error over
    persons (0 for one), and how many persons."""
    means = [sum(found) / len(found) for found in values.values() if found]
    if not means:
        return 0.0, 0.0, 0
    error = statistics.stdev(means) / len(means) ** 0.5 if len(means) > 1 else 0.0
    return sum(means) / len(means), error, len(means)


def same_deal(game: dict[str, Any]) -> dict[str, Any]:
    """The duel of ``game`` (`seated`) on its own deal, its Decks in their
    order and the engine's seed its own, the checkpoint in the person's seat
    and in its own, alone at both: a game of `evaluate_games` but its index."""
    record = game["record"]
    return {
        "seed": pairing_seed(record["decks"][game["seat"]], game["against"]),
        "opponent": game["against"],
        "learner": game["named"],
        "learner_player": game["seat"],
        "other": "checkpoint",
        "record": {**record, "responses": []},
        "alone": True,
    }


def new_deals(game: dict[str, Any], deals: int) -> list[dict[str, Any]]:
    """The pairing of ``game`` (`seated`) on ``deals`` new deals of its own,
    each played from both seats, the person's Deck and the network's dealt
    alike in both: games of `evaluate_games` but their indices."""
    record = game["record"]
    theirs, its = record["decks"][game["seat"]], record["decks"][1 - game["seat"]]
    first = pairing_seed(theirs, game["against"])
    games = []
    for deal in range(deals):
        new = dealt(record, [theirs, its], first + deal)
        for seat in (0, 1):
            games.append(
                {
                    "seed": first + deal,
                    "opponent": game["against"],
                    "learner": game["named"],
                    "learner_player": seat,
                    "other": "checkpoint",
                    "record": {**new, "decks": new["decks"] if seat == 0 else new["decks"][::-1]},
                    "alone": True,
                }
            )
    return games


def seated_games(
    model: Any, games: list[dict[str, Any]], args: argparse.Namespace
) -> dict[str, Any]:
    """The duels of ``games`` (`seated`) played again with the checkpoint in
    each person's seat, and their pairings on new deals: each game's result
    on its own deal (``same``) and each pairing's results (``pairings``)."""
    assignments = [same_deal(game) for game in games]
    places: dict[tuple, list[int]] = {}
    for game in games:
        if game["pairing"] not in places:
            found = new_deals(game, args.deals)
            places[game["pairing"]] = list(range(len(assignments), len(assignments) + len(found)))
            assignments.extend(found)
    with DuelPool(ROOT, threads=args.threads, slots=args.slots) as pool:
        results = evaluate_games(
            pool,
            model,
            args.device,
            learner=games[0]["named"],
            assignments=[{**found, "index": index} for index, found in enumerate(assignments)],
            limit=args.limit,
            held=model,
        )
    scores = [OUTCOMES[found["outcome"]] for found in results]
    return {
        "same": scores[: len(games)],
        "pairings": {key: [scores[place] for place in found] for key, found in places.items()},
    }


def seated(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.torch_threads)
    model, _ = load_inference_model(args.checkpoint, device=args.device)
    persons: dict[str, str] = {}
    if args.index is not None:
        persons = {
            str(found["token"]): str(found["browser"])
            for found in json.loads(args.index.read_text(encoding="utf8"))
        }
    trained = list(json.loads(args.trained.read_text(encoding="utf8"))["clusters"])
    games: list[dict[str, Any]] = []
    with Environment(ROOT) as environment:
        met = {
            code
            for name in trained
            for code in [*environment.decks[name]["main"], *environment.decks[name]["extra"]]
        }
        for path in args.saved:
            saved = read(path)
            seat = int(saved["duel"]["human"])
            again = reread(environment, kept(saved))
            record = again["record"]
            theirs, its = record["decks"][seat], record["decks"][1 - seat]
            against, shared = matched(environment, its["main"])
            if (
                against not in SITE_DECKS
                or shared < 1.0
                or len(its["main"]) != len(environment.decks[against]["main"])
            ):
                raise SystemExit(f"{path.name}: the network's deck is none of the site's")
            if path.stem not in persons and args.index is not None:
                raise SystemExit(f"{path.name}: no game of the index")
            own, share = matched(environment, theirs["main"])
            games.append(
                {
                    "file": path.name,
                    "person": persons.get(path.stem, path.stem),
                    "seat": seat,
                    "record": record,
                    "against": against,
                    "named": own or against,
                    "pool": [own, share],
                    "never_met": never_met(theirs, met),
                    "result": ended(again["winner"], seat),
                    "pairing": (*listed(theirs), against),
                }
            )
        if not games:
            return
    played = seated_games(model, games, args)
    told = told_seated(games, played)
    print(told["text"])
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(told["kept"], indent=1) + "\n", encoding="utf8")


def told_seated(games: list[dict[str, Any]], played: dict[str, Any]) -> dict[str, Any]:
    """The reading of `seated` from its duels: its text, and what is kept of
    each game and each deck (rates and shares, no list)."""
    lines: list[str] = []
    rates = {key: sum(found) / len(found) for key, found in played["pairings"].items()}
    decks: dict[tuple, dict[str, Any]] = {}
    for game, same in zip(games, played["same"], strict=True):
        game["same"] = same
        game["new"] = rates[game["pairing"]]
        game["the 71"] = 1.0 - SITE_DECKS[game["against"]]
        deck = decks.setdefault(
            game["pairing"][:2],
            {"never met": game["never_met"], "pool": game["pool"], "against": {}},
        )
        deck["against"][game["against"]] = game["new"]
        own = game["pool"][0]
        result = game["result"]
        lines.append(
            f"{game['file']}: the person {'first' if game['seat'] == 0 else 'second'} with "
            f"{own if own else 'a list of their own'} "
            f"({game['never_met']:.0%} of its cards never met) against {game['against']}: "
            f"{'stopped before its end' if result is None else {1.0: 'won', 0.0: 'lost'}.get(result, 'drawn')}; "
            f"on the same deal the network in their seat "
            f"{ {1.0: 'won', 0.0: 'lost'}.get(same, 'drew') }; with their deck "
            f"{game['new']:.2f} on {len(played['pairings'][game['pairing']])} new duels"
        )
    counted = [game for game in games if game["result"] is not None]

    def by_person(value: Any) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        for game in counted:
            found.setdefault(game["person"], []).append(value(game))
        return found

    kept_games = [
        {
            "person": game["person"],
            "against": game["against"],
            "seat": game["seat"],
            "result": game["result"],
            "same": game["same"],
            "new": game["new"],
            "never_met": game["never_met"],
            "pool": game["pool"],
        }
        for game in games
    ]
    if counted:
        persons = len({game["person"] for game in counted})
        lines.append(
            f"Played to their end: {len(counted)} duels of {persons} persons; each person "
            f"alike, standard errors over persons:"
        )
        for title, value in (
            ("the persons won", lambda game: game["result"]),
            ("the network in their seats, the same deals", lambda game: game["same"]),
            ("  the persons' less the network's", lambda game: game["result"] - game["same"]),
            ("the network with their decks, new deals at the same rungs", lambda game: game["new"]),
            ("  the persons' less the network's", lambda game: game["result"] - game["new"]),
            ("the 71 tournament decks against the same rungs", lambda game: game["the 71"]),
            (
                "  the network with their decks less the 71",
                lambda game: game["new"] - game["the 71"],
            ),
        ):
            mean, error, _ = over_persons(by_person(value))
            signed = "+" if title.startswith("  ") else ""
            lines.append(f"  {title}: {mean:{signed}.3f} ± {error:.3f}")
        pairs = {
            (person, network): sum(
                game["result"] == person and game["same"] == network for game in counted
            )
            for person in (1.0, 0.0)
            for network in (1.0, 0.0)
        }
        lines.append(
            f"  the same deals, duels: both won {pairs[(1.0, 1.0)]}, the person alone "
            f"{pairs[(1.0, 0.0)]}, the network alone {pairs[(0.0, 1.0)]}, neither "
            f"{pairs[(0.0, 0.0)]}"
        )
    stopped_games = [game for game in games if game["result"] is None]
    if stopped_games:
        lines.append(
            f"Stopped before their end: {len(stopped_games)} duels; on the same deals the "
            f"network in their seats won {sum(game['same'] for game in stopped_games):g}"
        )
    lines.append("By deck: the network's rate with it on new deals less the 71's at the same rungs")
    groups: dict[str, list[float]] = {"lists of the pool": [], "lists of their own": []}
    kept_decks = []
    for deck in sorted(decks.values(), key=lambda found: found["never met"]):
        edge = statistics.fmean(
            rate - (1.0 - SITE_DECKS[against]) for against, rate in deck["against"].items()
        )
        own, share = deck["pool"]
        groups["lists of the pool" if own else "lists of their own"].append(edge)
        kept_decks.append({**deck, "edge": edge})
        lines.append(
            f"  {own + f' ({share:.0%} of it)' if own else 'a list of their own'}, "
            f"{deck['never met']:.0%} never met, {len(deck['against'])} rung{'s' if len(deck['against']) > 1 else ''}: {edge:+.3f}"
        )
    for title, edges in groups.items():
        if edges:
            error = statistics.stdev(edges) / len(edges) ** 0.5 if len(edges) > 1 else 0.0
            lines.append(
                f"  {title}, each deck alike: {statistics.fmean(edges):+.3f} ± {error:.3f} "
                f"of {len(edges)} decks"
            )
    return {"text": "\n".join(lines), "kept": {"games": kept_games, "decks": kept_decks}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    read_again = commands.add_parser(
        "beside", help="each decision beside another checkpoint's and the pilot's"
    )
    read_again.add_argument("checkpoint", type=Path, help="the checkpoint the page played")
    read_again.add_argument("saved", type=Path, nargs="+")
    read_again.add_argument("--other", type=Path, help="a checkpoint asked beside it")
    branch = commands.add_parser("what-if", help="the duel played on from the person's decisions")
    branch.add_argument(
        "checkpoint", type=Path, help="the checkpoint the page played, which plays on"
    )
    branch.add_argument("saved", type=Path, nargs="+")
    branch.add_argument("--playouts", type=int, default=64)
    branch.add_argument(
        "--every-kind", action="store_true", help="every kind of decision, not commands alone"
    )
    branch.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 1))
    cut = commands.add_parser(
        "stopped", help="the person's chances where a duel saved before its end stopped"
    )
    cut.add_argument("checkpoint", type=Path, help="the checkpoint the page played")
    cut.add_argument("saved", type=Path, nargs="+")
    seat = commands.add_parser(
        "seated", help="the network seated with the persons' decks, on their deals and new ones"
    )
    seat.add_argument("checkpoint", type=Path, help="the checkpoint the page played")
    seat.add_argument("saved", type=Path, nargs="+")
    seat.add_argument("--index", type=Path, help="the site's games, each token's browser")
    seat.add_argument("--trained", type=Path, default=TRAINED)
    seat.add_argument("--deals", type=int, default=32, help="new deals a pairing, from each seat")
    seat.add_argument("--limit", type=int, default=4096)
    seat.add_argument("--device", default="cpu")
    seat.add_argument("--threads", type=int, default=4)
    seat.add_argument("--slots", type=int, default=64)
    seat.add_argument("--torch-threads", type=int, default=PROCESSOR_THREADS)
    seat.add_argument("--output", type=Path, help="what is kept of each game and deck, as JSON")
    args = parser.parse_args()
    for path in [
        args.checkpoint,
        *args.saved,
        *([args.other] if getattr(args, "other", None) else []),
        *([args.index] if getattr(args, "index", None) else []),
    ]:
        if not path.is_file():
            raise SystemExit(f"No file at {path}")
    if args.command == "seated" and not 0 < args.deals <= 1_000:
        raise SystemExit("From 1 to 1,000 new deals a pairing: their seeds")
    {"beside": beside, "what-if": what_if, "stopped": stopped, "seated": seated}[args.command](args)


if __name__ == "__main__":
    main()

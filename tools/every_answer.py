"""The start of experiments/2026-12-17-every-answer-a-turn-on.md's arms, and their pace.

``start FROM TO VERSION``: the ring of FROM (its runs FROM/r0 onwards, the last one the
learner, experiments/commands/ring.sh) as it stood at its runs' checkpoint VERSION, made in TO,
which must not exist: each run's checkpoint VERSION, the learner's every checkpoint up to it
(its past selves among them), every checkpoint's description up to it, each run's metrics to
there and its record, the past selves taken from TO's learner. The checkpoints are hard links:
nothing of FROM's is written, and a ring that goes on in TO writes its own.

``pace RING [RING...] --control CONTROL --from VERSION``: each ring's learner updates an hour
over the updates its runs made after VERSION but the first SKIP of each (the first of a launch
ready the card and the duels in flight), by the median time of a run's update, its runs making
theirs side by side; and the decisions branched and played of an update. The control's the same
way, to its checkpoint UNTIL where one is given, and two thirds of it, the floor the record
holds the dose to: the control a ring of the same start without the update, on the same card.

``mistakes SEARCH --start CHECKPOINT LABEL=CHECKPOINT ... --to OUT``: the record's reading 2.
Each decision the start's search searched (tools/network_search.py, its records beside it),
played again from its game's deal by the searched duel's answers to its place, and each network
asked there: its first choice, the chances it gives the search's answer and the start's first
choice, and the chance it gives the answers whose scores are 5 or more under its first choice's
(the threshold's floor). The start is asked too: its first choice must be the search's own at
every decision, a check that the position is the search's. Each decision keeps its place in its
game (its ``before``) and its first choice and the search's answer as the search names them. A
network is asked as its own seat is shown the decision: one shown what a pilot is and one shown what
its seat keeps too (`train --seat-view kept`) at the same decisions. A game that does not come to the
searched duel's digest in the seats of each of them is left out, and how many are told (`positions`).

``told OUT ARM=CONTROL ... [--also OUT ...]``: each pair read decision by decision, the arm less
the control, the error from the spread of the search's games: at the large mistakes (the search's
answer judged BAR points or more ahead in fresh worlds) the share at which its first choice is the
search's answer and the chance it gives that answer, by the decision's kind, and, the commonest,
by the correction (the start's first choice's kind and the search's answer's) and by the search's
answer itself; at the decisions the search kept, the share at which its first choice is another
than the start's; beside, the chance under the floor there. With ``--also``, the outputs of other
searches pooled, each game its own (experiments/2026-12-19-exploiters-and-the-search.md: a label
names a network of the same part in each, such as a pairing's own exploiter). With ``--between
ARM=CONTROL:OTHER=CONTROL``, after the pairs, one pair's difference less another's at the same
decisions, read the same way (experiments/2026-12-22-search-imitation-16m.md: what the corrections
teach a wider network less what they teach the network of the first width).

``directed OUT ARM ... [--also OUT ...]``: whether each arm's departures from the start's first
choice are aimed at the search's corrections (experiments/2026-12-21-exploiters-from-the-network.md).
At the large mistakes, the share at which its first choice is the search's answer, and at which it
is another than the start's; at the decisions the search kept, the share at which it is another
than the start's, as they are and weighed to the large mistakes' sureness: the kept decisions of
each band of the start's chance of its first choice (``SURENESS``) weighed as the large mistakes
of that band, since a network's choice moves most where it is least sure. The search's answer
less each, the error from the spread of the search's games.

    python tools/every_answer.py start runs/.../entropy/seed-2016 runs/.../branches/seed-2016 999
    python tools/every_answer.py pace runs/.../every-answer/dose-0.02/seed-2016 \\
        --control runs/.../every-answer/dose-0/seed-2016 --from 999
    python tools/every_answer.py mistakes analysis/.../entropy/seed-2016/search/4000/network-screened.json \\
        --start runs/.../entropy/seed-2016/r3/checkpoints/model-00999.pt \\
        arm-5000=runs/.../branches/seed-2016/r3/checkpoints/model-01249.pt ... --to mistakes.json
    python tools/every_answer.py told mistakes.json arm-5000=control-5000 ... \\
        --between arm-5000=control-5000:other-5000=its-control-5000
    python tools/every_answer.py directed mistakes.json itself-60 other-60 --also more.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = re.compile(r"^model-(\d{5})\.pt(\.json)?$")
# The threshold's floor: an answer whose score is this far or more under the first choice's is
# not pushed lower (ygo_training/branches.py).
FLOOR = 5.0
# The commonest corrections and answers told one by one.
TOP = 8
# The bands of the start's chance of its first choice `directed` weighs the kept decisions by.
SURENESS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.999)


def runs_of(ring: Path) -> list[Path]:
    """A ring's runs in their order, the learner last."""
    found = sorted(
        (path for path in ring.iterdir() if re.fullmatch(r"r\d+", path.name)),
        key=lambda path: int(path.name[1:]),
    )
    if len(found) < 2:
        raise SystemExit(f"{ring} holds no ring of two runs or more")
    return found


def start(source: Path, target: Path, version: int) -> None:
    if target.exists():
        raise SystemExit(f"{target} exists: a start is made in a folder of its own")
    runs = runs_of(source)
    learner = runs[-1]
    made = target.resolve()
    for run in runs:
        own = run / "checkpoints" / f"model-{version:05d}.pt"
        if not own.exists():
            raise SystemExit(f"{own} is not there: the ring did not stand at {version} in it")
    for run in runs:
        into = made / run.name
        (into / "checkpoints").mkdir(parents=True)
        for path in sorted((run / "checkpoints").iterdir()):
            match = CHECKPOINT.match(path.name)
            if match is None or int(match.group(1)) > version:
                continue
            # The learner's every checkpoint, its past selves among them; the others' at VERSION.
            if match.group(2) or run == learner or int(match.group(1)) == version:
                os.link(path, into / "checkpoints" / path.name)
        kept = []
        with (run / "metrics.jsonl").open(encoding="utf8") as lines:
            for line in lines:
                if line.strip() and int(json.loads(line)["version"]) <= version:
                    kept.append(line if line.endswith("\n") else line + "\n")
        (into / "metrics.jsonl").write_text("".join(kept), encoding="utf8")
        described = json.loads((run / "run.json").read_text(encoding="utf8"))
        selves = described.get("past_selves")
        if selves:
            if Path(selves["learner"]).resolve() != learner.resolve():
                raise SystemExit(f"{run}'s past selves are not its ring's learner's")
            selves["learner"] = str(made / learner.name)
        (into / "run.json").write_text(
            json.dumps(described, indent=2, sort_keys=True), encoding="utf8"
        )
        for name in sorted(path.name for path in run.iterdir() if path.is_file()):
            if name not in {"metrics.jsonl", "run.json"}:
                shutil.copy2(run / name, into / name)
        print(f"{into}: {len(kept)} updates, the run's checkpoint {version:05d}")


def updates(run: Path, after: int, until: int | None = None) -> list[dict]:
    """A run's metrics after checkpoint ``after`` and to ``until``, in order."""
    found = []
    with (run / "metrics.jsonl").open(encoding="utf8") as lines:
        for line in lines:
            if line.strip():
                metrics = json.loads(line)
                version = int(metrics["version"])
                if version > after and (until is None or version <= until):
                    found.append(metrics)
    return found


def pace_of(ring: Path, after: int, skip: int, until: int | None = None) -> dict[str, float]:
    runs = runs_of(ring)
    times, branched, played = [], [], []
    for run in runs:
        made = updates(run, after, until)[skip:]
        times.extend(float(metrics["wall_seconds"]) for metrics in made)
        branched.extend(float(metrics.get("branched_decisions", 0.0)) for metrics in made)
        played.extend(float(metrics.get("branched_prompts", 0.0)) for metrics in made)
    if not times:
        return {"updates": 0.0}
    median = statistics.median(times)
    return {
        "updates": float(len(times)),
        "median_seconds": median,
        "per_hour": len(runs) * 3600.0 / median,
        "branched": statistics.fmean(branched),
        "played": statistics.fmean(played),
    }


def pace(rings: list[Path], control: Path, after: int, skip: int, until: int | None) -> None:
    base = pace_of(control, after, skip, until)
    floor = 2.0 / 3.0 * base["per_hour"]
    print(
        f"control {control}: {base['per_hour']:.0f} learner updates an hour "
        f"(a run's update {base['median_seconds']:.1f} s, {base['updates']:.0f} updates); "
        f"two thirds {floor:.0f}"
    )
    for ring in rings:
        found = pace_of(ring, after, skip)
        if not found["updates"]:
            print(f"{ring}: no update after {after} past the first {skip}")
            continue
        print(
            f"{ring}: {found['per_hour']:.0f} an hour ({found['per_hour'] / base['per_hour']:.2f} "
            f"of the control's, {'over' if found['per_hour'] >= floor else 'under'} two thirds; "
            f"a run's update {found['median_seconds']:.1f} s over {found['updates']:.0f}); "
            f"{found['branched']:.0f} decisions branched an update, "
            f"{found['played']:.0f} decisions played on from them"
        )


def played_again(
    environment: Any, setup: dict[str, Any], answers: list[int], digest: str, places: set[int]
) -> dict[int, dict[str, Any]] | None:
    """What its seat is shown at PLACES, places among ANSWERS, of a duel played again from its deal
    by them; None where it does not end with them at DIGEST."""
    from ygo_training.environment import DuelError

    shown: dict[int, dict[str, Any]] = {}
    given = 0
    with environment.start(setup) as episode:
        try:
            while True:
                event = episode.advance()
                if event["decision"] is not None:
                    if given == len(answers):
                        return None
                    if given in places:
                        shown[given] = event["decision"]
                    episode.choose(int(answers[given]))
                    given += 1
                if event["over"] is not None:
                    ended = given == len(answers) and str(event["over"]["digest"]) == digest
                    return shown if ended else None
        except DuelError:
            # An answer refused: the duel is no longer the one that was searched.
            return None


def positions(environment: Any, found: dict[str, Any], records: dict[int, Any], view: str) -> Any:
    """Each decision the search searched, as a seat shown VIEW is shown it, its game played again
    from its deal by the searched duel's answers, its place among them its ``before``: (decision,
    view), the view None at every decision of a game that does not end at the searched duel's
    digest, and where the seat is offered another number of answers.

    In the seats it was searched in, each game plays again, and one that does not is an error. In
    the other view's most do: the pilot that places a seat's cards is shown what its network is, and
    where it places one elsewhere for it, the answers after can name other cards, though each may
    still be taken (8 and 7 of 612 games, in the first two searches asked so)."""
    from network_search import setup_of, views_again, withheld_moments

    withhold = withheld_moments(argparse.Namespace(withhold=found.get("withhold") or []))
    searched, held = found.get("views", ("shown", "shown"))
    views = views_again(found, (view, held))
    by_game: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for decision in found["decisions"]:
        by_game[int(decision["game"])].append(decision)
    for game in sorted(by_game):
        row = records[game]
        setup = setup_of(
            str(row["a"]),
            {"learner_player": row["seat"], "opponent": row["b"], "seed": row["seed"]},
            4096,
            views,
            withhold,
        )
        wanted = sorted(by_game[game], key=lambda decision: int(decision["before"]))
        shown = played_again(
            environment,
            setup,
            row["search"]["answers"],
            str(row["search"]["digest"]),
            {int(decision["before"]) for decision in wanted},
        )
        if shown is None and view == searched:
            raise SystemExit(f"game {game} does not play again as it was searched")
        for decision in wanted:
            place = int(decision["before"])
            one = None if shown is None else shown[place]
            if one is not None and len(one["choices"]) != int(decision["answers"]):
                if view == searched:
                    raise SystemExit(f"game {game} does not come to its decision {place}")
                one = None
            yield decision, one


def views_asked(*networks: Any) -> list[str]:
    """The views NETWORKS are asked in at a search's decisions: their one, or a pilot's and what a
    seat keeps beside it, since a pilot places the cards of both and a game of either mostly plays
    again as the other's (`positions`). A network shown all a player can tell places its own
    (`SeatSetup::full` in crates/ygo-env), and is asked beside networks of its view alone."""
    from ygo_training.pool import one_view, views_of

    views = sorted(set(views_of(*networks)))
    return views if set(views) <= {"kept", "shown"} else [one_view(*networks)]


def asked(
    model: Any, environment: Any, views: list[Any], decisions: list[Any], device: str
) -> list[list[float]]:
    """At each position: the network's first choice, the chances it gives the search's answer and
    the start's first choice, and the chance it gives the answers FLOOR or more under its first."""
    import torch

    from ygo_training.inference import scored

    logits, _ = scored(model, environment, views, device)
    logits = logits.float().cpu()
    chances = torch.softmax(logits, dim=-1)
    out = []
    for row, decision in enumerate(decisions):
        first = int(logits[row].argmax())
        under = logits[row] <= logits[row, first] - FLOOR
        out.append(
            [
                first,
                float(chances[row, int(decision["chosen"])]),
                float(chances[row, int(decision["first"])]),
                float(chances[row][under].sum()),
            ]
        )
    return out


def mistakes(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from network_search import judged_leads, records_path

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import Environment
    from ygo_training.pool import view_of

    found = json.loads(args.search.read_text(encoding="utf8"))
    records = {
        int(row["index"]): row
        for row in map(
            json.loads, records_path(args.search).read_text(encoding="utf8").splitlines()
        )
    }
    if args.games is not None:
        kept_games = set(sorted(records)[: args.games])
        found = {
            **found,
            "decisions": [d for d in found["decisions"] if int(d["game"]) in kept_games],
        }
    judged = {id(decision): lead for decision, lead in judged_leads(found["decisions"])}
    networks = [("start", str(args.start))] + [
        tuple(given.split("=", 1)) for given in args.networks
    ]
    labels = [label for label, _ in networks]
    if len(set(labels)) != len(labels):
        raise SystemExit("each network is given a label of its own")
    models = [
        load_inference_model(ROOT / path, device=args.device)[0].eval() for _, path in networks
    ]
    rows: list[dict[str, Any]] = []
    # The decisions some network's seat is not shown as they were searched, by game.
    unplayed: dict[int, int] = defaultdict(int)
    # A decision and what a seat of each view is shown there.
    buffer: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def flush() -> None:
        decisions = [decision for decision, _ in buffer]
        answers = []
        for model in models:
            view = view_of(model)
            shown = [each[view] for _, each in buffer]
            answers.append(asked(model, environments[view], shown, decisions, args.device))
        for place, decision in enumerate(decisions):
            lead = judged.get(id(decision))
            named = {
                int(candidate["answer"]): candidate
                for candidate in decision.get("candidates") or []
            }
            first = named.get(int(decision["first"]), {})
            chosen = named.get(int(decision["chosen"]), {})
            rows.append(
                {
                    "game": int(decision["game"]),
                    "before": int(decision["before"]),
                    "kind": str(decision["kind"]),
                    "chosen": int(decision["chosen"]),
                    "first": int(decision["first"]),
                    "lead": lead,
                    "first_kind": first.get("kind"),
                    "chosen_kind": chosen.get("kind"),
                    "first_said": first.get("said"),
                    "chosen_said": chosen.get("said"),
                    "asked": {label: answers[n][place] for n, label in enumerate(labels)},
                }
            )
        buffer.clear()

    with ExitStack() as opened:
        environments = {
            view: opened.enter_context(Environment(ROOT)) for view in views_asked(*models)
        }
        # Each game played again once a view, the same decisions in the same order.
        played = [
            positions(environment, found, records, view)
            for view, environment in environments.items()
        ]
        for each in zip(*played, strict=True):
            decision = each[0][0]
            shown = {view: one for view, (_, one) in zip(environments, each, strict=True)}
            if any(one is None for one in shown.values()):
                unplayed[int(decision["game"])] += 1
                continue
            buffer.append((decision, shown))
            if len(buffer) >= 256:
                flush()
        if buffer:
            flush()
    apart = sum(row["asked"]["start"][0] != row["first"] for row in rows)
    out = {
        "search": str(args.search),
        "searched_checkpoint": found["checkpoint"],
        "networks": dict(networks),
        "games": len({int(d["game"]) for d in found["decisions"]}),
        "searched": len(found["decisions"]),
        "unplayed": sum(unplayed.values()),
        "unplayed_games": len(unplayed),
        "start_apart": apart,
        "decisions": rows,
    }
    args.to.parent.mkdir(parents=True, exist_ok=True)
    args.to.write_text(json.dumps(out), encoding="utf8")
    print(
        f"{len(rows)} of {out['searched']} decisions searched asked, {out['unplayed']} not played "
        f"again in every network's seat, of {out['unplayed_games']} of {out['games']} games; "
        f"the start's first choice asked again differs at {apart}"
    )


def clustered(rows: list[tuple[Any, float]]) -> tuple[float, float]:
    """The mean of ROWS' values (a cluster, a value) and its standard error, the values of a
    cluster (a search's game) not taken as apart."""
    count = len(rows)
    if not count:
        return math.nan, math.nan
    centre = sum(value for _, value in rows) / count
    sums: dict[Any, float] = defaultdict(float)
    for cluster, value in rows:
        sums[cluster] += value - centre
    clusters = len(sums)
    if clusters < 2:
        return centre, math.inf
    return centre, math.sqrt(sum(s * s for s in sums.values()) * clusters / (clusters - 1)) / count


def of_label(label: str) -> Any:
    """What a reading takes of a row for a network asked: a value of its answer there."""
    return lambda row, value: value(row["asked"][label], row)


def of_pair(pair: str) -> Any:
    """The same for a pair ARM=CONTROL: the arm's value less its control's."""
    arm, control = map(of_label, pair.split("=", 1))
    return lambda row, value: arm(row, value) - control(row, value)


def mistakes_told(
    paths: list[Path], pairs: list[str], bar: float, between: list[str] | None = None
) -> None:
    rows: list[dict[str, Any]] = []
    for number, path in enumerate(paths):
        found = json.loads(path.read_text(encoding="utf8"))
        some = found["decisions"]
        large = [
            row
            for row in some
            if row["chosen"] != row["first"]
            and row["lead"] is not None
            and 100 * row["lead"] >= bar
        ]
        kept = [row for row in some if row["chosen"] == row["first"]]
        left = sum(row["chosen"] != row["first"] for row in some)
        print(
            f"the start's search ({found['search']}, {found['searched_checkpoint']}): "
            f"{found['searched']} decisions searched in {found['games']} games, "
            f"{found['unplayed']} not played again, the start's first choice asked again apart "
            f"at {found['start_apart']}; {left} left by the search, {len(large)} large mistakes "
            f"(judged {bar:g} points or more), {len(kept)} kept"
        )
        # Pooled, a game is its own search's: the games of two searches are never one.
        rows += [{**row, "game": (number, row["game"])} for row in some] if len(paths) > 1 else some
    large = [
        row
        for row in rows
        if row["chosen"] != row["first"] and row["lead"] is not None and 100 * row["lead"] >= bar
    ]
    kept = [row for row in rows if row["chosen"] == row["first"]]
    if len(paths) > 1:
        print(
            f"pooled, {len(paths)} searches: {len(rows)} decisions asked in "
            f"{len({row['game'] for row in rows})} games, "
            f"{sum(row['chosen'] != row['first'] for row in rows)} left by the search, "
            f"{len(large)} large mistakes, {len(kept)} kept"
        )

    def correction(row: dict[str, Any]) -> str | None:
        if row.get("first_kind") is None or row.get("chosen_kind") is None:
            return None
        return f"{row['first_kind']} -> {row['chosen_kind']}"

    corrections = Counter(name for name in map(correction, large) if name is not None)
    answers = Counter(row["chosen_said"] for row in large if row.get("chosen_said"))

    def reading(
        name: str, chosen: list[dict[str, Any]], arm: Any, control: Any, value: Any, scale: float
    ) -> str:
        one = [(row["game"], arm(row, value)) for row in chosen]
        other = [(row["game"], control(row, value)) for row in chosen]
        less = [(row["game"], arm(row, value) - control(row, value)) for row in chosen]
        a, a_error = clustered(one)
        c, c_error = clustered(other)
        d, d_error = clustered(less)
        z = d / d_error if d_error and math.isfinite(d_error) and d_error > 0 else math.nan
        return (
            f"    {name:44s} {scale * a:6.2f} ± {scale * a_error:4.2f}  {scale * c:6.2f} ± "
            f"{scale * c_error:4.2f}  less {scale * d:+6.2f} ± {scale * d_error:4.2f} ({z:+.1f} s.e.)"
        )

    told = []
    for pair in pairs:
        arm, control = pair.split("=", 1)
        title = f"{arm} less {control} (the arm's, the control's, the arm less the control; points of 100)"
        told.append((title, of_label(arm), of_label(control)))
    for two in between or []:
        first, second = two.split(":", 1)
        title = (
            f"({first.replace('=', ' less ')}) less ({second.replace('=', ' less ')}) (the first "
            "pair's difference, the second's, the first less the second; points of 100)"
        )
        told.append((title, of_pair(first), of_pair(second)))
    for title, arm, control in told:
        print(f"\n{title}")
        print(f"  at the large mistakes ({len(large)}):")
        print(
            reading(
                "its first choice the search's answer",
                large,
                arm,
                control,
                lambda a, row: float(a[0] == row["chosen"]),
                100,
            )
        )
        print(
            reading(
                "the chance it gives the search's answer",
                large,
                arm,
                control,
                lambda a, row: a[1],
                100,
            )
        )
        for kind in sorted({row["kind"] for row in large}):
            some = [row for row in large if row["kind"] == kind]
            print(
                reading(
                    f"  {kind} ({len(some)}): the search's answer first",
                    some,
                    arm,
                    control,
                    lambda a, row: float(a[0] == row["chosen"]),
                    100,
                )
            )
        if corrections:
            print(f"   by the correction, first choice -> the search's answer ({TOP} commonest):")
        for name, count in corrections.most_common(TOP):
            some = [row for row in large if correction(row) == name]
            print(
                reading(
                    f"  {name} ({count})",
                    some,
                    arm,
                    control,
                    lambda a, row: float(a[0] == row["chosen"]),
                    100,
                )
            )
        if answers:
            print(f"   by the search's answer ({TOP} commonest):")
        for name, count in answers.most_common(TOP):
            some = [row for row in large if row.get("chosen_said") == name]
            print(
                reading(
                    f"  {name} ({count})",
                    some,
                    arm,
                    control,
                    lambda a, row: float(a[0] == row["chosen"]),
                    100,
                )
            )
        print(f"  at the decisions the search kept ({len(kept)}):")
        print(
            reading(
                "its first choice another than the start's",
                kept,
                arm,
                control,
                lambda a, row: float(a[0] != row["first"]),
                100,
            )
        )
        print(
            reading(
                "the chance under the floor (beside)", kept, arm, control, lambda a, row: a[3], 100
            )
        )


def directed(paths: list[Path], arms: list[str], bar: float) -> None:
    rows: list[dict[str, Any]] = []
    for number, path in enumerate(paths):
        found = json.loads(path.read_text(encoding="utf8"))
        # A game is its own search's: the games of two searches are never one.
        rows += [{**row, "game": (number, row["game"])} for row in found["decisions"]]
    large = [
        row
        for row in rows
        if row["chosen"] != row["first"] and row["lead"] is not None and 100 * row["lead"] >= bar
    ]
    kept = [row for row in rows if row["chosen"] == row["first"]]

    def band(row: dict[str, Any]) -> int:
        return bisect.bisect_right(SURENESS, row["asked"]["start"][2])

    kept_in = Counter(band(row) for row in kept)
    matched = [row for row in large if kept_in[band(row)]]
    shares = {
        place: count / len(matched)
        for place, count in Counter(band(row) for row in matched).items()
    }
    print(
        f"Directed or not, points of 100: at the {len(large)} large mistakes (judged {bar:g} points "
        f"or more), how often each network's first choice is the search's answer, and another than "
        f"the start's; at the {len(kept)} decisions the search kept, how often it is another than "
        f"the start's, as they are and weighed to the large mistakes' sureness (the start's chance "
        f"of its first choice, {len(SURENESS) + 1} bands; {len(large) - len(matched)} large "
        f"mistakes in bands without a kept decision left out of the weighing)."
    )

    def apart(
        groups: dict[int, Any],
        values: dict[int, float],
        centres: dict[Any, float],
        weights: dict[Any, tuple[float, int]],
    ) -> float:
        """The error of a sum of shares, weighed (WEIGHTS: a group's weight and its rows), each
        row of GROUPS a part about its own group's share (CENTRES), the parts summed by game."""
        parts: dict[Any, float] = defaultdict(float)
        for row in rows:
            group = groups.get(id(row))
            if group is None:
                continue
            weight, count = weights[group]
            parts[row["game"]] += weight * (values[id(row)] - centres[group]) / count
        clusters = len({row["game"] for row in rows})
        if clusters < 2:
            return math.inf
        return math.sqrt(sum(p * p for p in parts.values()) * clusters / (clusters - 1))

    for arm in arms:
        searched = {id(row): float(row["asked"][arm][0] == row["chosen"]) for row in large}
        left = {id(row): float(row["asked"][arm][0] != row["first"]) for row in large}
        moved = {id(row): float(row["asked"][arm][0] != row["first"]) for row in kept}
        share, share_error = clustered([(row["game"], searched[id(row)]) for row in large])
        gone, gone_error = clustered([(row["game"], left[id(row)]) for row in large])
        plain, plain_error = clustered([(row["game"], moved[id(row)]) for row in kept])
        means: dict[Any, float] = {}
        for place in shares:
            some = [moved[id(row)] for row in kept if band(row) == place]
            means[place] = sum(some) / len(some)
        weighed = sum(shares[place] * means[place] for place in shares)
        # The search's answer less the kept as they are: the large mistakes one group, the kept
        # another, taken away.
        less_plain = share - plain
        less_plain_error = apart(
            {id(row): "large" for row in large} | {id(row): "kept" for row in kept},
            searched | moved,
            {"large": share, "kept": plain},
            {"large": (1.0, len(large)), "kept": (-1.0, len(kept))},
        )
        # Weighed: each band of the kept its own group, at the large mistakes' share of it.
        less_weighed = share - weighed
        less_weighed_error = apart(
            {id(row): "large" for row in large}
            | {id(row): band(row) for row in kept if band(row) in shares},
            searched | moved,
            {"large": share, **means},
            {"large": (1.0, len(large))}
            | {place: (-shares[place], kept_in[place]) for place in shares},
        )

        def z(value: float, error: float) -> str:
            ok = error and math.isfinite(error) and error > 0
            return f"{value / error:+.1f} s.e." if ok else "nan s.e."

        towards = f"{100 * share / gone:.1f}%" if gone else "none"
        print(f"  {arm}")
        print(
            f"    at the large mistakes, the search's answer     {100 * share:6.2f} ± {100 * share_error:4.2f}"
        )
        print(
            f"    at the large mistakes, another than the start's {100 * gone:5.2f} ± "
            f"{100 * gone_error:4.2f} (the search's answer at {towards} of them)"
        )
        print(
            f"    kept, another than the start's                 {100 * plain:6.2f} ± {100 * plain_error:4.2f}"
        )
        print(f"    kept, weighed to the large mistakes' sureness  {100 * weighed:6.2f}")
        print(
            f"    the search's answer less the kept weighed      {100 * less_weighed:+6.2f} ± "
            f"{100 * less_weighed_error:4.2f} ({z(less_weighed, less_weighed_error)})"
        )
        print(
            f"    the search's answer less the kept as they are  {100 * less_plain:+6.2f} ± "
            f"{100 * less_plain_error:4.2f} ({z(less_plain, less_plain_error)})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    made = commands.add_parser("start")
    made.add_argument("source", type=Path)
    made.add_argument("target", type=Path)
    made.add_argument("version", type=int)
    told = commands.add_parser("pace")
    told.add_argument("rings", type=Path, nargs="+")
    told.add_argument("--control", type=Path, required=True)
    told.add_argument("--from", dest="after", type=int, required=True)
    told.add_argument("--until", type=int, default=None)
    told.add_argument("--skip", type=int, default=5)
    read = commands.add_parser("mistakes")
    read.add_argument("search", type=Path)
    read.add_argument("networks", nargs="+", help="LABEL=CHECKPOINT")
    read.add_argument("--start", type=Path, required=True)
    read.add_argument("--to", type=Path, required=True)
    read.add_argument(
        "--games", type=int, default=None, help="the first GAMES games alone, a trial"
    )
    read.add_argument("--device", default="cpu")
    reported = commands.add_parser("told")
    reported.add_argument("found", type=Path)
    reported.add_argument("pairs", nargs="+", help="ARM=CONTROL, two labels of the networks asked")
    reported.add_argument("--bar", type=float, default=10.0)
    reported.add_argument(
        "--between",
        action="append",
        default=[],
        metavar="ARM=CONTROL:OTHER=CONTROL",
        help="one pair's difference less another's, told after the pairs",
    )
    reported.add_argument(
        "--also",
        type=Path,
        action="append",
        default=[],
        help="the output of another search's mistakes, pooled, each game its own",
    )
    aimed = commands.add_parser("directed")
    aimed.add_argument("found", type=Path)
    aimed.add_argument("arms", nargs="+", help="labels of the networks asked")
    aimed.add_argument("--bar", type=float, default=10.0)
    aimed.add_argument(
        "--also",
        type=Path,
        action="append",
        default=[],
        help="the output of another search's mistakes, pooled, each game its own",
    )
    args = parser.parse_args()
    if args.command == "start":
        start(args.source, args.target, args.version)
    elif args.command == "pace":
        pace(args.rings, args.control, args.after, args.skip, args.until)
    elif args.command == "mistakes":
        mistakes(args)
    elif args.command == "directed":
        directed([args.found, *args.also], args.arms, args.bar)
    else:
        mistakes_told([args.found, *args.also], args.pairs, args.bar, args.between)


if __name__ == "__main__":
    main()

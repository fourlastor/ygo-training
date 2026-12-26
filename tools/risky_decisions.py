"""Which decisions are likeliest a large mistake: a small reader taught on a network's searched
games, by which a run picks the decisions it plays out (`train --branch-aimed`,
`ygo_training/branches.py`).

    uv run python tools/risky_decisions.py teach DATA --output data/risky-decisions.npz
    uv run python tools/risky_decisions.py teach DATA --facts --output data/risky-by-kind.npz
    uv run python tools/risky_decisions.py told data/risky-decisions.npz --data DATA SEARCH.json...

DATA is the folder of the decisions kept of a network's searched games
(experiments/2026-12-23-can-the-network-tell-its-mistakes.md, `analysis/gen-3/separability/data`):
chunk-14 to 16 and held are read, chunk-13 says when to stop, the others are taught. A decision is
a large mistake where its search left the first choice for an answer judged ten points or more
ahead of it in fresh worlds.

It reads what the network itself says at a decision (`branches.risk_features`), and neither a card
nor any of its layers, so that it goes on reading a network that trains. With --facts it reads the
numbers of the duel beside, the two players' life points and cards, and the phase
(`branches.risk_facts`), which tell more of a chain window than of a command; and its cuts are
kept kind by kind too, for a run that picks a share of each (`train --branch-kinds`).

told: the share of the large mistakes, and of what the search gains, among the decisions it is
surest of, by the share of all decisions they are; and the same for the searches of other networks
(`tools/network_search.py play`), their games played again and the network asked at each decision
(their lists in YGO_EXTRA_DECKS), with the share of their decisions over the reader's own cuts.
Of a reader with cuts by kind, the same of each kind's.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# A lead of so many points is a large mistake's (`tools/champion_from_nothing_report.py`).
LARGE = 10.0
SHARES = (0.01, 0.02, 0.05, 0.1, 0.2)
# The shares whose cuts are kept with the reader (`branches.RiskReader.cut`).
CUTS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
WIDTH = 32
PASSES = 6
BATCH = 4096
READ = ("chunk-14", "chunk-15", "chunk-16", "held")
STOPS = "chunk-13"
TURN_PLAYER = 8


def features(columns: dict[str, Any]) -> np.ndarray:
    import torch

    from ygo_training.branches import risk_features

    kind = torch.from_numpy(np.asarray(columns.pop("kind"), dtype=np.int64))
    given = {
        name: torch.from_numpy(np.asarray(column, dtype=np.float32))
        for name, column in columns.items()
    }
    return risk_features(**given, kind=kind).numpy()


def behind(scores: np.ndarray) -> np.ndarray:
    """How far the two likeliest other answers are behind the first, SCORES' first column."""
    others = np.nan_to_num(scores[:, 1:] - scores[:, :1], nan=-20.0, neginf=-20.0)
    return -np.sort(-np.clip(others, -20.0, 0.0), axis=1)[:, :2]


def recorded(path: Path, facts: bool = False) -> dict[str, Any]:
    """A file's decisions with two answers or more: their features (the duel's facts among them
    with FACTS), whether each is a large mistake, what its search gains there, and how many games
    they are of."""
    from ygo_training.branches import risk_facts

    kept = np.load(path)
    some = np.isfinite(kept["c_logit"][:, 1:]).any(1)
    left = kept["d_chosen"] != kept["d_first"]
    lead = np.where(left, np.nan_to_num(kept["judged"][:, 0]), 0.0)[some]
    read = features(
        {
            "behind": behind(kept["c_logit"][some].astype(np.float32)),
            "chance": kept["c_chance"][some, 0],
            "answers": kept["d_answers"][some],
            "value": kept["d_value"][some],
            "turn": kept["d_turn"][some],
            "own": kept["scalars"][some, TURN_PLAYER] > 0.5,
            "kind": kept["asked"][some, 1],
        }
    )
    if facts:
        beside = risk_facts(kept["scalars"][some], kept["asked"][some, 0])
        read = np.concatenate((read, beside), axis=1)
    return {
        "features": read,
        "large": lead >= LARGE,
        "lead": lead,
        "games": len(np.unique(kept["d_game"])),
    }


def searched(path: Path, device: str, facts: bool = False) -> dict[str, Any]:
    """The same of a search's decisions (`tools/network_search.py play`), its games played again
    and the network it searched asked there, as a run asks its own (`branches.risk_of`)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from every_answer import positions
    from network_search import judged_leads, records_path

    from ygo_training import apart
    from ygo_training.branches import risk_of
    from ygo_training.checkpoints import load_inference_model
    from ygo_training.environment import Environment

    found = json.loads(path.read_text(encoding="utf8"))
    judged = {id(each): 100.0 * lead for each, lead in judged_leads(found["decisions"])}
    lines = records_path(path).read_text(encoding="utf8").splitlines()
    records = {int(row["index"]): row for row in map(json.loads, lines)}
    network = load_inference_model(ROOT / found["checkpoint"], device=device)[0].eval()
    view = found.get("views", ("shown", "shown"))[0]
    read, leads = [], []
    with Environment(ROOT) as environment:
        batch: list[tuple[dict[str, Any], Any]] = []

        def ask() -> None:
            given = environment.batch([shown for _, shown in batch])
            logits, values = apart.answered(network, given, device)
            read.append(risk_of(logits, values, given, facts).detach().cpu().numpy())
            for each, _ in batch:
                left = each["chosen"] != each["first"]
                leads.append(judged.get(id(each), 0.0) if left else 0.0)
            batch.clear()

        for each in positions(environment, found, records, view):
            batch.append(each)
            if len(batch) == 512:
                ask()
        if batch:
            ask()
    lead = np.array(leads)
    return {
        "features": np.concatenate(read),
        "large": lead >= LARGE,
        "lead": lead,
        "games": len({each["game"] for each in found["decisions"]}),
    }


def pooled(parts: list[dict[str, Any]]) -> dict[str, Any]:
    joined = {
        name: np.concatenate([part[name] for part in parts])
        for name in ("features", "large", "lead")
    }
    return {**joined, "games": sum(part["games"] for part in parts)}


def scored(reader: Any, found: dict[str, Any]) -> np.ndarray:
    import torch

    return reader.scores(torch.from_numpy(found["features"])).numpy()


def told_by_kind(name: str, scores: np.ndarray, found: dict[str, Any], reader: Any) -> None:
    from ygo_training.branches import KINDS, KINDS_TOLD, RISK_FEATURES

    told(name, scores, found, reader)
    if f"cuts_{min(KINDS)}" not in reader.arrays:
        return
    for place, kind in enumerate(sorted(KINDS)):
        of = found["features"][:, len(RISK_FEATURES) - len(KINDS) + place] > 0.5
        some = {**found, "large": found["large"][of], "lead": found["lead"][of]}
        if some["large"].any():
            told(f"  {KINDS_TOLD[kind]}", scores[of], some, reader, kind)


def told(
    name: str, scores: np.ndarray, found: dict[str, Any], reader: Any, kind: int | None = None
) -> None:
    order = np.argsort(-scores, kind="stable")
    large, lead = found["large"][order], found["lead"][order]
    print(
        f"{name}: {found['games']} games, {len(order) / found['games']:.1f} decisions and "
        f"{large.sum() / found['games']:.2f} large mistakes a game"
    )
    for share in SHARES:
        top = int(len(order) * share)
        over = scores >= reader.cut(share, kind)
        print(
            f"  its surest {share:4.0%} hold {large[:top].sum() / large.sum():4.0%} of them, one in "
            f"{top / max(1, large[:top].sum()):3.0f}, and {lead[:top].sum() / lead.sum():4.0%} of the "
            f"gain; the reader's own cut takes {over.mean():6.2%}, with "
            f"{found['large'][over].sum() / large.sum():4.0%}"
        )


def teach(data: Path, output: Path, facts: bool = False) -> None:
    import torch

    from ygo_training.branches import KINDS, RISK_FEATURES

    torch.manual_seed(0)
    torch.set_num_threads(4)
    taught = pooled([recorded(data / f"chunk-{place}.npz", facts) for place in range(13)])
    stops = recorded(data / f"{STOPS}.npz", facts)
    mean = taught["features"].mean(0)
    deviation = taught["features"].std(0) + 1e-2
    given, given_stops = (
        torch.from_numpy((found["features"] - mean) / deviation) for found in (taught, stops)
    )
    wanted, wanted_stops = (
        torch.from_numpy(found["large"].astype(np.float32)) for found in (taught, stops)
    )
    network = torch.nn.Sequential(
        torch.nn.Linear(given.shape[1], WIDTH),
        torch.nn.ReLU(),
        torch.nn.Linear(WIDTH, WIDTH),
        torch.nn.ReLU(),
        torch.nn.Linear(WIDTH, 1),
    )
    loss_of = torch.nn.functional.binary_cross_entropy_with_logits
    optimizer = torch.optim.AdamW(network.parameters(), 1e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 4e-3, total_steps=PASSES * (len(given) // BATCH) + 1, pct_start=0.1
    )
    best: tuple[float, dict[str, Any]] | None = None
    for _ in range(PASSES):
        order = torch.randperm(len(given))
        for begin in range(0, len(order) - BATCH + 1, BATCH):
            batch = order[begin : begin + BATCH]
            loss = loss_of(network(given[batch]).squeeze(-1), wanted[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        with torch.no_grad():
            loss = float(loss_of(network(given_stops).squeeze(-1), wanted_stops))
        if best is None or loss < best[0]:
            best = (loss, {name: each.clone() for name, each in network.state_dict().items()})
    assert best is not None
    network.load_state_dict(best[1])
    with torch.no_grad():
        scores = network(given).squeeze(-1).numpy()
    shares = np.array(CUTS, dtype=np.float32)
    arrays = {
        "mean": mean,
        "deviation": deviation,
        "shares": shares,
        "cuts": np.quantile(scores, 1.0 - shares),
    }
    if facts:
        kinds = taught["features"][:, len(RISK_FEATURES) - len(KINDS) : len(RISK_FEATURES)] > 0.5
        for place, kind in enumerate(sorted(KINDS)):
            arrays[f"cuts_{kind}"] = np.quantile(scores[kinds[:, place]], 1.0 - shares)
    for place, layer in enumerate((0, 2, 4)):
        arrays[f"weights_{place}"] = best[1][f"{layer}.weight"].numpy()
        arrays[f"biases_{place}"] = best[1][f"{layer}.bias"].numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **{name: array.astype(np.float32) for name, array in arrays.items()})
    print(f"{output}: taught {taught['games']} games, {len(given)} decisions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    taught = commands.add_parser("teach")
    taught.add_argument("data", type=Path)
    taught.add_argument("--output", type=Path, required=True)
    taught.add_argument("--facts", action="store_true", help="read the duel's facts beside")
    read = commands.add_parser("told")
    read.add_argument("reader", type=Path)
    read.add_argument("searches", type=Path, nargs="*")
    read.add_argument("--data", type=Path, default=None)
    read.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "teach":
        teach(args.data, args.output, args.facts)
        return
    import torch

    from ygo_training.branches import RiskReader

    torch.set_num_threads(4)
    reader = RiskReader(args.reader)
    if args.data is not None:
        found = pooled([recorded(args.data / f"{name}.npz", reader.facts) for name in READ])
        told_by_kind("the games it was not taught", scored(reader, found), found, reader)
    for path in args.searches:
        with torch.no_grad():
            found = searched(path, args.device, reader.facts)
        told_by_kind(str(path), scored(reader, found), found, reader)


if __name__ == "__main__":
    main()

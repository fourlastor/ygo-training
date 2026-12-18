"""What the kept view changes in the kept arm's answers: beside reading 3 of
experiments/2026-12-17-kept-cards-and-belief-head.md, without a verdict.

    YGO_EXTRA_DECKS=LISTS .venv/bin/python tools/kept_read.py CHECKPOINT \\
        --suite SUITE --seed SEED --duels N --output OUT.json

The network of CHECKPOINT plays itself at its first choice on N of the suite's deals, spread over
its cases (as tools/kept_speed.py deals them). Each deal is played in two pools at once: in one
each seat is shown what it keeps of the other player's cards (`SeatSetup::kept`), in the other
what it is shown now, each seat with its own questions, its own trail and its own history, as a
seat shown that view has them. Both are given the answer the network chooses from its kept view,
so the duels are the same, decision by decision.

The two seats can be offered different answers to the same decision: a seat is not offered again
a command or an activation it gave at the same position earlier in the turn
(`Trail::offered`), and the position is the view it is shown. So an answer is carried from one
pool to the other as what it is (its kind, its card's place and side, its members), not by its
number. A duel where it is not found there, or where the two pools are then asked different
questions, is followed apart from there: each pool answers it with its own first choice, and its
decisions are no longer read.

At each decision read where the two views differ: whether the first choice from the view as now
is another, and how far apart the two distributions over the answers are (half the sum of their
differences, an answer offered in one only counted whole); by kind of decision and by span of
turns. Where the views are the same, so are the two first choices (counted).

A network trained on the view as now can be read the same way: what the identities it was
never shown would change in its answers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# The kinds of decision, as a view numbers them (`native/ygo-model-input/seat/src/view.rs`).
KINDS = {
    1: "idle",
    2: "battle",
    3: "chain",
    4: "yes or no",
    5: "option",
    6: "position",
    7: "select cards",
    8: "select toggle",
    9: "select sum",
    10: "place",
    11: "sort",
    12: "announce",
    13: "counter",
    14: "other",
}
# The spans of turns told apart, by their first turn; the last goes on to the end.
SPANS = (0, 1, 2, 3, 5, 7, 11)
COUNTS = ("decisions", "differ", "offered apart", "changed", "apart")


def span_name(index: int) -> str:
    low = SPANS[index]
    if index + 1 == len(SPANS):
        return f"{low}+"
    high = SPANS[index + 1] - 1
    return f"{low}" if low == high else f"{low}-{high}"


def identity(choice: dict[str, Any]) -> tuple[Any, ...]:
    """What an answer of a view is, whichever view: its card and members by their place in the
    view's cards and their side, never their codes, which the two views tell apart; a card not
    among the view's cards by its code."""

    def named(card: dict[str, Any] | None) -> Any:
        if card is None:
            return None
        place = int(card["card"])
        return (
            place,
            int(card["controller"]),
            int(card["location"]),
            int(card["value"]),
            bool(card["required"]),
            int(card["code"]) if place < 0 else None,
        )

    return (
        int(choice["kind"]),
        named(choice.get("card")),
        int(choice.get("description", 0)),
        tuple(named(member) for member in choice.get("members", [])),
    )


def asked(view: dict[str, Any]) -> tuple[Any, ...]:
    """The question of a view, whichever view: its kind, its turn and phase, and where it stands
    in the duel."""
    return (json.dumps(view["question"], sort_keys=True), view["turn"], view["phase"], view["step"])


def read(args: argparse.Namespace) -> None:
    import torch
    from kept_speed import dealt

    from ygo_training.checkpoints import load_inference_model
    from ygo_training.pool import DuelPool, _setups

    torch.set_num_threads(args.torch_threads)
    model, _ = load_inference_model(args.checkpoint, device="cpu")
    model.eval()
    trained = getattr(model, "seat_view", "shown")
    games = dealt(json.loads(args.suite.read_text()), args.seed, args.duels)
    setups = {
        "kept": _setups("", games, {"control": "caller", "kept": True}, args.limit),
        "shown": _setups("", games, {"control": "caller"}, args.limit),
    }
    tally = np.zeros((len(COUNTS), len(KINDS) + 1, len(SPANS)))
    apart: dict[int, str] = {}
    same_views_apart = 0
    digests: dict[str, dict[int, str]] = {"kept": {}, "shown": {}}

    def chosen(round_: Any) -> tuple[np.ndarray, torch.Tensor]:
        """A round's first choices and its distributions over the answers."""
        if not len(round_):
            return np.zeros(0, dtype=np.int64), torch.zeros(0, 0)
        with torch.no_grad():
            logits, _ = model(
                {name: torch.from_numpy(array) for name, array in round_.arrays.items()}
            )
        return logits.argmax(-1).numpy(), torch.softmax(logits.float(), -1)

    with (
        DuelPool(ROOT, threads=args.threads, slots=args.slots) as kept_pool,
        DuelPool(ROOT, threads=args.threads, slots=args.slots) as shown_pool,
    ):
        pools = {"kept": kept_pool, "shown": shown_pool}
        first = {name: pool.submit(setups[name], show=True) for name, pool in pools.items()}
        answers: dict[str, Any] = {"kept": (), "shown": ()}
        while True:
            rounds = {name: pool.step(answers[name]) for name, pool in pools.items()}
            for name, round_ in rounds.items():
                for over in round_.finished:
                    digests[name][int(over["duel"]) - first[name]] = str(over["digest"])
            if not len(rounds["kept"]) and not len(rounds["shown"]):
                if rounds["kept"].in_flight or rounds["shown"].in_flight:
                    raise SystemExit("Duels neither ended nor asked")
                break
            choices = {name: chosen(round_) for name, round_ in rounds.items()}
            rows = {
                name: {int(duel) - first[name]: row for row, duel in enumerate(round_.duel)}
                for name, round_ in rounds.items()
            }
            given = {name: choices[name][0].copy() for name in rounds}
            for duel in set(rows["kept"]) | set(rows["shown"]):
                if duel in apart:
                    continue
                if duel not in rows["kept"] or duel not in rows["shown"]:
                    apart[duel] = "one pool asked, the other not"
                    continue
                kept_row, shown_row = rows["kept"][duel], rows["shown"][duel]
                kept_view = rounds["kept"].views[kept_row]
                shown_view = rounds["shown"].views[shown_row]
                same_question = asked(kept_view) == asked(shown_view) and int(
                    rounds["kept"].player[kept_row]
                ) == int(rounds["shown"].player[shown_row])
                if not same_question:
                    apart[duel] = "asked different questions"
                    continue
                kept_answers = [identity(choice) for choice in kept_view["choices"]]
                shown_answers = [identity(choice) for choice in shown_view["choices"]]
                kept_choice = int(choices["kept"][0][kept_row])
                shown_choice = int(choices["shown"][0][shown_row])
                carried = kept_answers[kept_choice]
                if carried not in shown_answers:
                    apart[duel] = "the answer not offered in the view as now"
                    continue
                given["shown"][shown_row] = shown_answers.index(carried)
                kind = int(kept_view["question"]["kind"])
                kind = kind if kind in KINDS else 0
                span = max(int(np.searchsorted(SPANS, int(kept_view["turn"]), side="right")) - 1, 0)
                tally[0, kind, span] += 1
                if kept_view == shown_view:
                    same_views_apart += int(kept_choice != shown_choice)
                    continue
                tally[1, kind, span] += 1
                tally[2, kind, span] += kept_answers != shown_answers
                tally[3, kind, span] += carried != shown_answers[shown_choice]
                kept_chances = choices["kept"][1][kept_row, : len(kept_answers)].tolist()
                shown_chances = choices["shown"][1][shown_row, : len(shown_answers)].tolist()
                every = dict.fromkeys(kept_answers + shown_answers, 0.0)
                for answer, chance in zip(kept_answers, kept_chances, strict=True):
                    every[answer] += chance
                for answer, chance in zip(shown_answers, shown_chances, strict=True):
                    every[answer] -= chance
                tally[4, kind, span] += 0.5 * sum(abs(value) for value in every.values())
            answers = {name: given[name].astype(np.uint32) for name in rounds}
    together = [duel for duel in range(len(games)) if duel not in apart]
    if any(digests["kept"].get(duel) != digests["shown"].get(duel) for duel in together):
        raise SystemExit("Duels followed together ended apart")

    def told(counts: np.ndarray) -> dict[str, Any]:
        decisions, differ, offered, changed, distance = (
            float(counts[place].sum()) for place in range(len(COUNTS))
        )
        return {
            "decisions": int(decisions),
            "differ": int(differ),
            "differ_share": differ / max(decisions, 1.0),
            "offered_apart": int(offered),
            "changed": int(changed),
            "changed_share": changed / max(differ, 1.0),
            "apart": distance / max(differ, 1.0),
        }

    found: dict[str, Any] = {"all": told(tally)}
    for kind, name in KINDS.items():
        found[name] = told(tally[:, kind])
    for span in range(len(SPANS)):
        found[f"turn {span_name(span)}"] = told(tally[:, :, span])
    reasons: dict[str, int] = {}
    for reason in apart.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    result = {
        "checkpoint": str(args.checkpoint),
        "trained_on": trained,
        "suite": str(args.suite),
        "seed": args.seed,
        "duels": len(games),
        "followed_apart": reasons,
        "same_views_apart": same_views_apart,
        "read": found,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
    print(
        f"{args.checkpoint} (trained on the view {trained}): {len(games)} duels, "
        f"{len(apart)} followed apart {reasons}; {same_views_apart} first choices apart on the "
        "same views"
    )
    for key, entry in found.items():
        if not entry["differ"]:
            continue
        print(
            f"  {key:14s} {entry['decisions']:8d} decisions, the views differ at "
            f"{entry['differ']:7d} ({100 * entry['differ_share']:5.1f}%; the answers offered "
            f"apart at {entry['offered_apart']}): the first choice another at "
            f"{100 * entry['changed_share']:5.1f}%, the answers {entry['apart']:.3f} apart"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2012)
    parser.add_argument("--duels", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    read(parser.parse_args())


if __name__ == "__main__":
    main()

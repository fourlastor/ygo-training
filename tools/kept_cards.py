"""How often a seat's kept view names more of the other player's cards than
its own view: reading 1 of experiments/2026-12-17-kept-cards-and-belief-head.md.

    .venv/bin/python -m ygo_training evaluate-suite CHECKPOINT --count-kept \\
        --opponent-checkpoint HELD --suite SUITE --seed SEED --output OUT.json
    .venv/bin/python tools/kept_cards.py OUT.json

`evaluate-suite --count-kept` counts, at each of the network's decisions, the
other player's cards its kept view would name beyond what it is shown, in the
hand, face-down among the monsters and face-down among the Spells and Traps,
by the span of turns of the decision (`KeptCount` in crates/ygo-env), and
sums them in each case's summary. The network plays as it was trained: the
count shows it nothing. This tells, of the first checkpoint measured, the
share of its decisions at which the kept view names a card more, in all and
by group, and the cards it names a decision, by span of turns. Each share's
error is the standard error of the cases' shares about it, each case weighed
by its decisions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# The spans of turns of a count (`KEPT_TURNS` in crates/ygo-env).
SPANS = ("1", "2", "3-4", "5-6", "7-10", "11+")
# A decision at which the kept view names a card more: any, then by group.
SHARES = (("any", "more"), ("hand", "hand"), ("monsters", "monsters"), ("spells", "spells"))
CARDS = (("hand", "hand_cards"), ("monsters", "monster_cards"), ("spells", "spell_cards"))


def share(cases: list[dict[str, list[int]]], name: str, spans: slice) -> tuple[float, float, int]:
    """The share of the decisions of ``spans`` counted in ``name``, its error
    from the cases' spread, and the decisions."""
    told = [(sum(case[name][spans]), sum(case["decisions"][spans])) for case in cases]
    decisions = sum(weight for _, weight in told)
    if not decisions:
        return 0.0, 0.0, 0
    mean = sum(count for count, _ in told) / decisions
    weighed = [(count / weight, weight) for count, weight in told if weight]
    if len(weighed) < 2:
        return mean, 0.0, decisions
    spread = sum(weight * (value - mean) ** 2 for value, weight in weighed) / decisions
    effective = decisions**2 / sum(weight**2 for _, weight in weighed)
    return mean, math.sqrt(spread / max(effective - 1, 1)), decisions


def report(path: Path) -> dict[str, Any]:
    measured = json.loads(path.read_text())
    record = measured["records"][0]
    cases = [case["kept"] for case in record["evaluation_suite"].values() if "kept" in case]
    if not cases:
        raise SystemExit(f"{path} counts nothing: measure it with evaluate-suite --count-kept")
    every = slice(None)
    told: dict[str, Any] = {"checkpoint": record.get("checkpoint"), "cases": len(cases)}
    told["decisions"] = sum(sum(case["decisions"]) for case in cases)
    for label, name in SHARES:
        mean, error, _ = share(cases, name, every)
        told[label] = {"share": mean, "error": error}
    told["cards_a_decision"] = {
        label: sum(sum(case[name]) for case in cases) / max(told["decisions"], 1)
        for label, name in CARDS
    }
    told["by_turns"] = {}
    for place, span in enumerate(SPANS):
        mean, error, decisions = share(cases, "more", slice(place, place + 1))
        told["by_turns"][span] = {"decisions": decisions, "share": mean, "error": error}
    return told


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("measured", type=Path, help="evaluate-suite's output, with --count-kept")
    args = parser.parse_args()
    told = report(args.measured)
    print(f"{told['checkpoint']}: {told['decisions']:,} decisions over {told['cases']} cases")
    for label, _ in SHARES:
        print(f"  {label:9} {100 * told[label]['share']:5.1f}% ± {100 * told[label]['error']:.1f}%")
    cards = ", ".join(f"{label} {value:.3f}" for label, value in told["cards_a_decision"].items())
    print(f"  cards a decision: {cards}")
    for span, row in told["by_turns"].items():
        print(
            f"  turns {span:5} {row['decisions']:8,} decisions "
            f"{100 * row['share']:5.1f}% ± {100 * row['error']:.1f}%"
        )


if __name__ == "__main__":
    main()

"""The belief head's probe, read (experiments/commands/belief-probe.sh,
experiments/2026-12-17-kept-cards-and-belief-head.md): the weight of the gradient the head gives
the network, a quarter of the median over the run with the head of the policy loss's gradient's
norm over the head's at a weight of 1, each at an update's first minibatch; how the two moved
over the run; what the head learned; and the head's cost, the time an update takes in the run
with it against the run without, from the same network and training seed.

    python tools/belief_probe.py HEAD_RUN PLAIN_RUN --output probe.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

# The head's gradient stands at this share of the policy loss's at the weight fixed.
SHARE = 0.25
# The numbers of an update's time read beside: its wall time, play's and the learner's.
TIMES = ("wall_seconds", "seconds", "ppo_update_seconds")


def rows(run: Path) -> list[dict[str, Any]]:
    """A run's updates, in order."""
    lines = (run / "metrics.jsonl").read_text(encoding="utf8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def halves(values: list[float]) -> dict[str, float]:
    """The median of the first half of a run's updates and of the second."""
    middle = len(values) // 2
    return {
        "first_half": statistics.median(values[:middle]) if middle else float("nan"),
        "second_half": statistics.median(values[middle:]) if values[middle:] else float("nan"),
    }


def read(head: list[dict[str, Any]], plain: list[dict[str, Any]]) -> dict[str, Any]:
    """The probe's numbers from the updates of the run with the head and of the one without."""
    if not head or not plain:
        raise ValueError("a run of the probe made no update")
    over = [
        row["belief_head_policy_gradient_norm"] / row["belief_head_gradient_norm"] for row in head
    ]
    found: dict[str, Any] = {
        "updates": {"head": len(head), "plain": len(plain)},
        "policy_over_head": {
            "median": statistics.median(over),
            **halves(over),
            "low": min(over),
            "high": max(over),
        },
        "weight": SHARE * statistics.median(over),
        "cosine": statistics.median(row["belief_head_gradient_cosine"] for row in head),
        "loss": halves([row["belief_head_loss"] for row in head]),
        "cards_a_decision": statistics.fmean(row["belief_head_cards"] for row in head),
        "groups": {
            group: halves(
                [
                    row[f"belief_head_{group}_loss"]
                    for row in head
                    if f"belief_head_{group}_loss" in row
                ]
            )
            for group in ("hand", "monsters", "spells")
        },
    }
    cost: dict[str, Any] = {}
    for name in TIMES:
        with_head = statistics.fmean(row[name] for row in head)
        without = statistics.fmean(row[name] for row in plain)
        cost[name] = {"head": with_head, "plain": without, "added": with_head / without - 1.0}
    found["cost"] = cost
    # The network learns as without the head at a weight of 0: the two runs' losses beside.
    found["same_network"] = {
        name: max(abs(one[name] - two[name]) for one, two in zip(head, plain, strict=False))
        for name in ("duel_policy", "duel_value", "duel_entropy")
        if name in head[0] and name in plain[0]
    }
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", type=Path, help="the run with the head beside, at a weight of 0")
    parser.add_argument("plain", type=Path, help="the run without it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    found = read(rows(args.head), rows(args.plain))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=2) + "\n", encoding="utf8")
    over = found["policy_over_head"]
    print(
        f"weight {found['weight']:.4g}: the policy loss's gradient {over['median']:.3g} times the "
        f"head's (halves {over['first_half']:.3g}, {over['second_half']:.3g}; "
        f"{over['low']:.3g} to {over['high']:.3g}), cosine {found['cosine']:+.3f}"
    )
    print(
        f"loss {found['loss']['first_half']:.3f} then {found['loss']['second_half']:.3f}, "
        f"{found['cards_a_decision']:.2f} hidden cards a decision"
    )
    for name, times in found["cost"].items():
        print(
            f"{name}: {times['head']:.2f} with the head, {times['plain']:.2f} without, {times['added']:+.1%}"
        )


if __name__ == "__main__":
    main()

"""A floor on the network's confidence, its losers counted by their chance
(experiments/2026-12-03-floor-by-chance.md; the first floor,
experiments/2026-11-30-confidence-floor.md, was withdrawn).

At a share of the learner's decisions of the kinds the network search searches
(`tools/network_search.py`: a Main or Battle Phase command, a chain window or a yes-or-no
question, the first decision of its transaction), the answer is not the one drawn by the
network's chances. It is drawn uniformly from the network's second to sixth likeliest distinct
answers, copies of one card where they lie alike counted once, as the search counts them. A
decision with a single distinct answer keeps the one drawn.

The coin and the draw come from the decision's own seed, apart from the draw by its chances, so
a run plays the same each time. The answer forced is kept with the chance the drawing network
gave it, `p`, and enters the update as any drawn answer does. Beside it is kept the weight its
transaction is learned from where its advantage is under zero: `p / m`, at most 1, `m` the
chance it was played with, `(1 - ε) p + ε / k`, of the floor ε and the `k` answers the floor
drew among (`ppo.joint_ppo_loss_components`, which also bounds that term by the dual clip). A
forced answer that wins is learned from at full weight. A floor of 0 changes nothing: nothing
here is called.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .inference import _seed_uniform
from .schema import ACTION_SCALARS, SCALARS

# The decisions the search searches, by the library's "decision" vocabulary: Idle, Battle, Chain
# and YesNo.
FLOORED = (1, 2, 3, 4)
# The likeliest distinct answers a forced answer is drawn among, the first choice the first.
CANDIDATES = 6
_STEP = SCALARS.index("step")
_HAS_CARD = ACTION_SCALARS.index("has_card")
_EFFECT = ACTION_SCALARS.index("effect_index")
_NAMES = ACTION_SCALARS.index("names_an_effect")
_MASK = (1 << 64) - 1
# The coin and the draw of a decision, each from its seed turned another way than the draw by
# its chances (`inference._sample_with_seeds`) takes it.
_COIN = 0xD1B54A32D192ED03
_PICK = 0x8CB92BA72F3D8DD7


def coins(arrays: dict[str, np.ndarray], seeds: list[int], floor: float) -> tuple[np.ndarray, int]:
    """The rows of `arrays` (one for each of `seeds`) whose answer the floor may force: decisions
    of the kinds it covers, each the first of its transaction, whose coin falls under `floor`;
    and how many rows are of those kinds."""
    kinds = np.asarray(arrays["decision_kind"]).reshape(len(seeds), -1)[:, 0]
    first = np.asarray(arrays["scalars"])[:, _STEP] == 0
    covered = np.flatnonzero(np.isin(kinds, FLOORED) & first)
    rows = [row for row in covered.tolist() if _seed_uniform((seeds[row] ^ _COIN) & _MASK) < floor]
    return np.asarray(rows, dtype=np.int64), len(covered)


def _card(arrays: dict[str, np.ndarray], part: str, at: tuple[int, ...]) -> tuple[int, ...]:
    """The code, the controller and the location of the card that ``part`` of the input names
    at ``at``, its decision's row first: given there, or at its place where the decision's seat
    is shown all a player can tell (`schema.TOLD_ARRAY_SCHEMA`)."""
    place = int(arrays[f"{part}_place"][at]) if f"{part}_place" in arrays else 0
    if place > 0:
        part, at = "state", (at[0], place - 1)
    elif place < 0:
        part, at = "named", (at[0], -place - 1)
    return tuple(int(arrays[f"{part}_{name}"][at]) for name in ("card", "controller", "location"))


def signature(arrays: dict[str, np.ndarray], row: int, answer: int) -> tuple[Any, ...]:
    """What tells two answers of a decision apart: two copies of a card where they lie alike,
    or two cards the seat cannot see, are one answer (as `edopro_review.alike` reads a view)."""
    numbers = arrays["action_scalars"][row, answer]
    cards = []
    if numbers[_HAS_CARD] > 0:
        cards.append(_card(arrays, "action", (row, answer)))
    for member in np.flatnonzero(arrays["action_member_mask"][row, answer]).tolist():
        cards.append(_card(arrays, "action_member", (row, answer, member)))
    return (
        int(arrays["action_kind"][row, answer]),
        float(numbers[_EFFECT]),
        float(numbers[_NAMES]),
        tuple(sorted(cards)),
    )


def likeliest(scores: np.ndarray, arrays: dict[str, np.ndarray], row: int) -> list[int]:
    """The CANDIDATES likeliest distinct answers of a decision by the network's `scores`, the
    first choice first; of copies alike, the likelier."""
    offered = np.flatnonzero(np.isfinite(scores))
    order = offered[np.argsort(-scores[offered], kind="stable")]
    kept: list[int] = []
    seen: set[tuple[Any, ...]] = set()
    for answer in order.tolist():
        told = signature(arrays, row, answer)
        if told in seen:
            continue
        seen.add(told)
        kept.append(answer)
        if len(kept) == CANDIDATES:
            break
    return kept


def applied(
    drawn: Any,
    log_probs: Any,
    scores: Any,
    rows: np.ndarray,
    arrays: dict[str, np.ndarray],
    seeds: list[int],
    temperature: float,
    floor: float,
) -> dict[int, tuple[float, float]]:
    """The answers the floor forces put in place of those drawn at `rows` (`drawn` and
    `log_probs` on the processor, a row for each of `seeds`; `scores` the network's scores of
    `rows`, in their order), each kept with the chance the network gave it at `temperature`,
    as a drawn answer is. For each row forced, that chance `p` and the weight of its
    transaction where its advantage is under zero (`weight`)."""
    import torch

    told = forced(scores.float().numpy(), arrays, rows, seeds)
    kept: dict[int, tuple[float, float]] = {}
    for place, row in enumerate(rows.tolist()):
        if row in told:
            answer, among = told[row]
            drawn[row] = answer
            chances = torch.log_softmax(scores[place].float() / temperature, dim=-1)
            log_probs[row] = chances[answer].to(log_probs.dtype)
            chance = float(chances[answer].exp())
            kept[row] = (chance, weight(chance, floor, among))
    return kept


def weight(chance: float, floor: float, among: int) -> float:
    """What a forced transaction whose advantage is under zero is learned from: the chance the
    network gave its answer over the chance it was played with, at most 1. It was played by the
    network's draw at `1 - floor` of such decisions and by the floor's at `floor`, uniformly
    among `among` answers."""
    played = (1.0 - floor) * chance + floor / among
    return min(1.0, chance / played) if played > 0.0 else 1.0


def forced(
    scores: np.ndarray, arrays: dict[str, np.ndarray], rows: np.ndarray, seeds: list[int]
) -> dict[int, tuple[int, int]]:
    """For each of `rows` (whose network scores are `scores`, in their order), the answer the
    floor forces, one of its second to sixth likeliest distinct answers, uniformly by the row's
    seed, and how many it was drawn among. A row with a single distinct answer is left out."""
    told: dict[int, tuple[int, int]] = {}
    for place, row in enumerate(rows.tolist()):
        others = likeliest(scores[place], arrays, row)[1:]
        if not others:
            continue
        draw = _seed_uniform((seeds[row] ^ _PICK) & _MASK)
        told[row] = (others[min(int(draw * len(others)), len(others) - 1)], len(others))
    return told

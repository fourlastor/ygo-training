"""Every answer of some of the learner's decisions played on a turn in the duel's own world,
and the update that moves each answer's score by the value read there
(`train --branch-share`; experiments/2026-12-17-every-answer-a-turn-on.md).

At a share of the first decisions of the transactions of the seats the learner plays and is
trained on, of the four kinds a search judges (the Main and Battle Phases' commands, chain
windows, yes or no) and with two answers or more, the decision is saved in its own duel
(`pool.DuelPool.save`) and each answer offered is played on from it in turn, both seats drawing
their answers by draws every answer of the decision meets alike, to the seat's first decision
a turn on, where the network's value is read, or to the duel's end, where its result is
(`pool.Stream`). Then the duel goes on by the answer it drew there: its own play is that of a
duel with no branches, and nothing a branch plays is kept or trained on but the values.

The update (`branch_term`): each answer's score is pushed by its lead over the first choice in
points, 50 times the difference of their values, clipped at `POINTS` and over it, whatever the
answer's chance: NeuRD's step, the one ACH's actor takes in expectation, every answer at once
with no draw. The scores pushed are measured from the mean of the decision's legal answers'
scores, and the first choice's own lead is 0: each answer's gap to the first choice moves by
its lead, an answer not played keeps its gap, and no push moves every score alike. An answer
already `FLOOR` or more under the first choice is not pushed lower. The term is added to PPO's
policy loss as a transaction's.

Aimed (`train --branch-aimed`; experiments/2026-12-25-what-changes-the-play.md), the decisions
are not drawn at random: they are the learner's own seat's alone, and of those the ones a small
reader scores likeliest to be a large mistake from what the network says there (`RiskReader`),
the share asked for. Their likeliest answers are played on, and both seats take their first
choice in those plays, for what an answer is worth is then not lost in what is drawn after it.
One share of all kinds of decision together is nearly all of the Main Phase's, where a decision is
likeliest a large mistake; with a share for each kind (`train --branch-kinds`) the surest of each
are picked among its own, and the answers at a chain window are practised too.

Confirmed (`train --branch-confirm`; the same record), an answer whose play in the duel's own
world looked good is not believed by it: it and the first choice are played on again in other
worlds, what the seat cannot see dealt afresh in each (`pool.DuelPool.deal`), and it is pushed by
its mean lead there alone, up or down (`pushes`). One play tells an answer that is worse, not
one that is better: most of what looks better in one is luck, the likelier the better it looks.

In pairs (`train --branch-pairs`; the same record), a push moves the scores of its answer and of
the first choice alone, half each. Measured from the mean of the legal answers' scores a push down
raises every answer that was not played, and one up lowers them all: where those down outweigh
those up the scores of a decision draw together, and where those up do, as with good looks
confirmed, nothing stops the fall of the answers not played. The first run made so had its scores
spread hundreds of times as wide within eighty updates, and fell apart.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# The kinds of decision branched: a Main or Battle Phase command, a chain window, a yes or no
# (`tools/network_search.py`'s SEARCHED).
KINDS = frozenset({1, 2, 3, 4})
# The answers branched at a decision: all of them up to so many, else the first choice and
# others drawn among the rest to so many.
MOST = 8
# Where an answer's play is read: the seat's first decision this many turns on, or either
# seat's (`--branch-either`).
TURNS = 1
# A lead of so many points over the first choice pushes an answer's score by 1, the most.
POINTS = 10.0
# An answer whose score is this far or more under the first choice's is not pushed lower.
FLOOR = 5.0
# A lead of so many points is told as a large one, as a search's is.
LARGE = 10.0
# Confirmed, an answer that looked so many points or more ahead of the first choice in the
# duel's own world is played on again in others, and one that looked behind it is pushed by that
# look; how much harder than another's push the first is pushed, and how much softer the second.
# So the pushes of a decision keep the size they have together where none is confirmed, and a
# large mistake is pushed three times as far (experiments/2026-12-25-what-changes-the-play.md).
LOOKED_GOOD = 10.0
CONFIRMED = 3.0
UNCONFIRMED = 1.0 / 3.0
# Aimed, the cut is set again once so many decisions have been scored since it was last.
RISKS_LEAST = 1000
# Two answers whose scores lie no farther apart are one answer offered twice, as by two copies of
# a card in the hand, which the network reads alike; and how many of a decision's likeliest are
# looked through for others.
TWINS = 1e-4
LOOKED = 16

# What sets a branch's draws, the draws that choose what is branched, and the worlds an answer is
# played on again in, apart from every other draw of its duel.
BRANCH_DRAWS = 0x4252414E
CHOSEN_DRAWS = 0x43484F53
WORLD_DRAWS = 0x574F524C
_MASK = 0xFFFF_FFFF_FFFF_FFFF


def _mixed(value: int) -> int:
    """SplitMix64's finish: a number spread over 64 bits."""
    value = (int(value) + 0x9E3779B97F4A7C15) & _MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    return value ^ (value >> 31)


def branch_seed(root: int, decision: int) -> int:
    """The seed of the answer drawn at the ``decision``-th decision of a play from the
    decision whose own draw is seeded by ``root``, whichever answer the play began with: every
    answer meets the same draws."""
    return _mixed(_mixed(int(root) ^ BRANCH_DRAWS) + int(decision)) & 0x7FFF_FFFF_FFFF_FFFF


def chosen_seed(root: int, what: int = 0) -> int:
    """A seed of what is chosen at the decision whose own draw is seeded by ``root``: whether
    it is branched (0) and which answers (1 and on)."""
    return _mixed(_mixed(int(root) ^ CHOSEN_DRAWS) + int(what)) & 0x7FFF_FFFF_FFFF_FFFF


def world_seed(root: int, world: int) -> int:
    """The seed of the ``world``-th world dealt for the decision whose own draw is seeded by
    ``root``, whichever answer is played on in it; its plays' draws are seeded by it too, in
    ``root``'s place (`branch_seed`)."""
    return _mixed(_mixed(int(root) ^ WORLD_DRAWS) + int(world)) & 0x7FFF_FFFF_FFFF_FFFF


def _uniform(seed: int) -> float:
    """A number drawn evenly from 0 to 1 by ``seed``, as the network's answers are drawn
    (`inference._seed_uniform`)."""
    return (_mixed(seed) >> 11) / float(1 << 53)


def branched(root: int, share: float) -> bool:
    """Whether the decision whose own draw is seeded by ``root`` is branched, at ``share``."""
    return share > 0.0 and _uniform(chosen_seed(root)) < share


# How a kind of decision is named in what a run tells of those it branches.
KINDS_TOLD = {1: "main", 2: "battle", 3: "windows", 4: "yes_no"}
# What `risk_features` reads of a decision, in its order.
RISK_FEATURES = (
    "second", "third", "chance", "answers", "value", "value squared", "value's size", "turn",
    "own turn", "main phase", "battle phase", "chain", "yes or no",
)  # fmt: skip
# The phases a reader of the duel's facts tells apart (`risk_facts`), as the input numbers them.
RISK_PHASES = (1, 2, 3, 4, 9, 10)


def risk_facts(scalars: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """The facts of the duel some readers read beside what the network says (`RiskReader.facts`),
    a row a decision: the numbers its input holds of the two players (`schema.SCALARS`) and
    which of `RISK_PHASES` it is in."""
    from .schema import SCALARS

    hot = np.asarray(phase).reshape(-1, 1) == np.array(RISK_PHASES)
    return np.concatenate((scalars[:, : len(SCALARS)], hot), axis=1).astype(np.float32)


def risk_features(
    behind: Any, chance: Any, answers: Any, value: Any, turn: Any, own: Any, kind: Any
) -> Any:
    """What a `RiskReader` reads of each decision (`RISK_FEATURES`), from tensors of a row a
    decision: how far the scores of its second and third likeliest answers are BEHIND the
    first's (nought or under, 20 under where there is none; a column each), the first's chance,
    how many answers it offers, the network's value, the turn's number, whether the turn is its
    seat's own, and its kind (`KINDS`)."""
    import torch

    value = value.float()
    return torch.cat(
        (
            behind.float().clamp(-20.0, 0.0),
            torch.stack(
                (
                    (chance.float() + 1e-9).log(),
                    answers.float().log(),
                    value,
                    value * value,
                    value.abs(),
                    turn.float() / 10.0,
                    own.float(),
                ),
                dim=1,
            ),
            torch.stack([(kind == each).float() for each in sorted(KINDS)], dim=1),
        ),
        dim=1,
    )


class RiskReader:
    """How likely a decision is to be a large mistake, from what the network itself says there
    (`risk_features`) and, where its file was taught them (``facts``), from the facts of the duel
    beside (`risk_facts`): a small network of two hidden layers, taught on another network's
    searched games (`tools/risky_decisions.py teach`), its arrays those of the file at ``path``.
    ``cut`` gives the score a share of those games' decisions lay above, all of them or those of a
    kind, from which a run begins."""

    def __init__(self, path: Any) -> None:
        with np.load(path) as kept:
            self.arrays = {name: kept[name].astype(np.float32) for name in kept.files}
        from .schema import SCALARS

        reads = len(self.arrays["mean"])
        self.facts = reads == len(RISK_FEATURES) + len(SCALARS) + len(RISK_PHASES)
        if not self.facts and reads != len(RISK_FEATURES):
            raise ValueError(f"{path} reads {reads} features of a decision")
        self.placed: dict[Any, dict[str, Any]] = {}

    def scores(self, features: Any) -> Any:
        """The score of each row of features, on their device."""
        import torch

        if features.device not in self.placed:
            self.placed[features.device] = {
                name: torch.from_numpy(array).to(features.device)
                for name, array in self.arrays.items()
            }
        at = self.placed[features.device]
        read = (features - at["mean"]) / at["deviation"]
        read = torch.relu(read @ at["weights_0"].T + at["biases_0"])
        read = torch.relu(read @ at["weights_1"].T + at["biases_1"])
        return (read @ at["weights_2"].T + at["biases_2"]).squeeze(-1)

    def cut(self, share: float, kind: int | None = None) -> float:
        """The score a SHARE of the taught games' decisions lay above, of those of KIND where one
        is named (`KINDS`)."""
        cuts = "cuts" if kind is None else f"cuts_{kind}"
        if cuts not in self.arrays:
            raise ValueError("the reader's file has no cuts by kind (tools/risky_decisions.py)")
        return float(np.interp(share, self.arrays["shares"], self.arrays[cuts]))


def answers_of(offered: np.ndarray, first: int, root: int, most: int = MOST) -> list[int]:
    """The answers branched at a decision that offers those of ``offered``, its first choice
    ``first`` the first of them: every one where there are ``most`` or fewer, else the first
    choice and others drawn evenly among the rest, in the order of the answers."""
    places = [int(place) for place in np.flatnonzero(offered)]
    if first not in places:
        raise ValueError(f"the first choice {first} is not offered")
    others = [place for place in places if place != first]
    if len(others) >= most:
        keys = [_uniform(chosen_seed(root, 1 + place)) for place in others]
        kept = sorted(range(len(others)), key=lambda at: keys[at])[: most - 1]
        others = [others[at] for at in sorted(kept)]
    return [first, *others]


def likeliest(
    order: list[int], scores: list[float], first: int, offered: np.ndarray, most: int
) -> list[int]:
    """The answers of a decision that offers those of ``offered`` played on where it is aimed at:
    its ``first`` choice and the next likeliest, ``most`` in all, from its places in ``order``,
    the likeliest down, with their ``scores``. An answer offered twice (`TWINS`) is played on
    once, as a search counts it once (`tools/network_search.py`)."""
    kept, taken = [first], [scores[order.index(first)]] if first in order else []
    for place, score in zip(order, scores, strict=True):
        if len(kept) == most:
            break
        if not offered[place] or any(abs(score - other) <= TWINS for other in taken):
            continue
        kept.append(place)
        taken.append(score)
    return kept


def risk_of(logits: Any, values: Any, given: dict[str, np.ndarray], facts: bool = False) -> Any:
    """What a `RiskReader` reads of the decisions of a call, a row each on the scores' device,
    from the scores and the values the network gave there and the arrays it was given; with
    FACTS what a reader of the duel's facts does (`RiskReader.facts`)."""
    import torch

    from . import copies
    from .schema import SCALARS

    scores = logits.float()
    top = scores.topk(min(LOOKED, scores.shape[1]), dim=1).values
    # A place with no answer scores -inf; an answer offered twice is read once.
    behind = torch.nan_to_num(top - top[:, :1], nan=-20.0, neginf=-20.0)
    twin = torch.zeros_like(behind, dtype=torch.bool)
    twin[:, 1:] = behind[:, :-1] - behind[:, 1:] <= TWINS
    behind = torch.nn.functional.pad(behind.masked_fill(twin, -20.0)[:, 1:], (0, 2), value=-20.0)
    behind = behind.topk(2, dim=1).values
    scalars = given["scalars"]
    about = np.stack(
        (
            given["action_mask"].sum(1),
            np.rint(scalars[:, SCALARS.index("turn")] * 100),
            scalars[:, SCALARS.index("turn_player")] > 0.5,
        ),
        axis=1,
    ).astype(np.float32)
    told = copies.moved(torch.from_numpy(about), scores.device)
    kind = copies.moved(
        torch.from_numpy(given["decision_kind"].astype(np.int64).reshape(-1)), scores.device
    )
    found = risk_features(
        behind,
        torch.softmax(scores, dim=-1).max(-1).values,
        told[:, 0],
        values.reshape(-1),
        told[:, 1],
        told[:, 2],
        kind,
    )
    if not facts:
        return found
    beside = copies.moved(torch.from_numpy(risk_facts(scalars, given["phase"])), scores.device)
    return torch.cat((found, beside), dim=1)


def result_value(over: dict[str, Any], seat: int) -> float | None:
    """A play that ended before its reading, as a value for ``seat``: 1 won, -1 lost, 0 drawn
    or cut by the duel's limit, as the gate read them (`tools/network_search.result`); none
    where the engine stopped it."""
    if over.get("failure") is not None:
        return None
    winner = over.get("winner")
    if winner is None or int(winner) not in (0, 1):
        return 0.0
    return 1.0 if int(winner) == seat else -1.0


def leads(branch: dict[str, Any]) -> list[tuple[int, float]]:
    """Each answer branched but the first choice, with its lead over it in points; none where
    the first choice's play has no value, and none for an answer whose own has none."""
    values = dict(zip(branch["answers"], branch["values"], strict=True))
    first = values.get(branch["first"])
    if first is None:
        return []
    return [
        (answer, 50.0 * (value - first))
        for answer, value in values.items()
        if answer != branch["first"] and value is not None
    ]


def looked_good(branch: dict[str, Any]) -> list[int]:
    """The answers of a decision whose plays in its duel's own world were read `LOOKED_GOOD`
    points or more ahead of its first choice's."""
    return [answer for answer, lead in leads(branch) if lead >= LOOKED_GOOD]


def confirmed(branch: dict[str, Any]) -> dict[int, list[float]]:
    """The answers of a decision played on again in other worlds (its ``fresh``: each play's
    world, answer and value), each with its lead over the first choice, in points, in every world
    where both plays have a value."""
    worlds: dict[int, dict[int, float | None]] = {}
    for world, answer, value in branch["fresh"]:
        worlds.setdefault(world, {})[answer] = value
    found: dict[int, list[float]] = {}
    for values in worlds.values():
        first = values.get(branch["first"])
        for answer, value in values.items():
            if answer == branch["first"]:
                continue
            told = found.setdefault(answer, [])
            if first is not None and value is not None:
                told.append(50.0 * (value - first))
    return found


def pushes(branch: dict[str, Any], points: float = POINTS) -> list[tuple[int, float, float]]:
    """Each answer pushed at a branched decision, with its lead over the first choice, in points,
    and its push: the lead over ``points``, clipped at 1. Where good looks are confirmed (the
    decision has its ``fresh`` plays, if only none), an answer played on again is pushed by its
    mean lead there, `CONFIRMED` times as hard, and not at all where no world gave one; one that
    looked behind by that look, `UNCONFIRMED` times as hard; and one that looked ahead by less
    than is confirmed is not pushed."""

    def push(lead: float) -> float:
        return max(-1.0, min(1.0, lead / points))

    if "fresh" not in branch:
        return [(answer, lead, push(lead)) for answer, lead in leads(branch)]
    again = confirmed(branch)
    found = []
    for answer, lead in leads(branch):
        if answer in again:
            if again[answer]:
                mean = sum(again[answer]) / len(again[answer])
                found.append((answer, mean, CONFIRMED * push(mean)))
        elif lead < 0.0:
            found.append((answer, lead, UNCONFIRMED * push(lead)))
    return found


def branch_term(
    logits: Any,
    steps: list[dict[str, Any]],
    temperature: float,
    points: float = POINTS,
    pairs: bool = False,
) -> Any:
    """The term of a minibatch's branched decisions, summed: for each, minus every answer's
    score less the mean of its legal answers' scores times its push (`pushes`), an answer `FLOOR`
    or more under the first choice not pushed lower; in ``pairs``, minus half its gap to the first
    choice's score times its push, so that its gap moves as far and no other answer does; and how
    many decisions, answers, answers pushed up, answers pushed down and answers held at the floor
    there were, and the pushes' sizes summed: all of them, those up and those down; and of the
    answers played on again in other worlds, how many there were, how many were ahead there and
    their leads summed. None where no decision of ``steps`` was branched."""
    import torch

    rows: list[int] = []
    answers: list[int] = []
    firsts: list[int] = []
    pushed_by: list[float] = []
    again: list[float] = []
    decisions = large = 0
    for position, step in enumerate(steps):
        branch = step.get("branch")
        if not branch:
            continue
        found = pushes(branch, points)
        if not found:
            continue
        decisions += 1
        looked = confirmed(branch) if "fresh" in branch else {}
        for answer, lead, push in found:
            rows.append(position)
            answers.append(answer)
            firsts.append(int(branch["first"]))
            pushed_by.append(push)
            large += lead >= LARGE
            if answer in looked:
                again.append(lead)
    if not rows:
        return None
    device = logits.device
    at = torch.tensor(rows, dtype=torch.long, device=device)
    pushed = torch.tensor(answers, dtype=torch.long, device=device)
    scores = logits / temperature
    first = torch.tensor(firsts, dtype=torch.long, device=device)
    gaps = scores[at, pushed] - scores[at, first]
    if pairs:
        moved_by = 0.5 * gaps
    else:
        # Each decision's scores from the mean of its legal answers' (`model.PolicyValueNet`
        # scores the places with no answer -inf).
        legal = torch.isfinite(scores)
        total = torch.where(legal, scores, torch.zeros_like(scores)).sum(-1)
        mean = total / legal.sum(-1).clamp_min(1)
        moved_by = scores[at, pushed] - mean[at]
    push = torch.tensor(pushed_by, dtype=scores.dtype, device=device)
    held = (gaps.detach() <= -FLOOR) & (push < 0)
    push = torch.where(held, torch.zeros_like(push), push)
    return (
        -(push * moved_by).sum(),
        {
            "branch_decisions": float(decisions),
            "branch_answers": float(len(rows)),
            "branch_large": float(large),
            "branch_up": (push > 0).sum(),
            "branch_down": (push < 0).sum(),
            "branch_floored": held.sum(),
            "branch_push": push.abs().sum(),
            "branch_push_up": push.clamp_min(0).sum(),
            "branch_push_down": (-push).clamp_min(0).sum(),
            "branch_confirmed": float(len(again)),
            "branch_confirmed_ahead": float(sum(lead > 0.0 for lead in again)),
            "branch_confirmed_lead": float(sum(again)),
        },
    )


# The kinds of decision branched as the steps name them (`pool.DuelPool.decision_names`).
KIND_NAMES = frozenset({"Idle", "Battle", "Chain", "YesNo"})


def firsts_of_kinds(steps: list[dict[str, Any]]) -> list[int]:
    """The places among ``steps`` of the first decisions of their transactions of the kinds
    branched."""
    places: list[int] = []
    opened: set[object] = set()
    for position, step in enumerate(steps):
        key = step["_transaction_key"]
        if key in opened:
            continue
        opened.add(key)
        if step.get("prompt_type") in KIND_NAMES:
            places.append(position)
    return places


def below_floor(logits: Any, steps: list[dict[str, Any]], temperature: float) -> tuple[Any, int]:
    """The chance the network gives the answers `FLOOR` or more under the first choice, at the
    first decisions of the kinds branched among ``steps`` with two answers or more: summed
    where it is worked out, with how many such decisions. Nothing is waited for."""
    import torch

    places = firsts_of_kinds(steps)
    if not places:
        return torch.zeros((), device=logits.device), 0
    with torch.no_grad():
        scores = logits[torch.tensor(places, dtype=torch.long, device=logits.device)].float()
        scores = scores / temperature
        legal = torch.isfinite(scores)
        top = scores.max(-1, keepdim=True).values
        chances = torch.softmax(scores, dim=-1)
        under = legal & (scores <= top - FLOOR)
        several = legal.sum(-1) >= 2
        return (chances * under).sum(-1)[several].sum(), int(several.sum())


def probed(steps: list[dict[str, Any]], most: int = 512) -> tuple[list[int], list[int]]:
    """The places among ``steps`` of the branched decisions with a push, and of as many first
    decisions of the kinds branched that were not (up to ``most``, the first of them), whose
    answers' scores are read before an update and after it (`moved`)."""
    branched_places = [
        place for place, step in enumerate(steps) if step.get("branch") and pushes(step["branch"])
    ]
    wanted = min(most, max(len(branched_places), 1))
    others = [place for place in firsts_of_kinds(steps) if not steps[place].get("branch")][:wanted]
    return branched_places, others


def pairs_of(
    logits: Any, steps: list[dict[str, Any]], branched_count: int, points: float = POINTS
) -> tuple[list[int], list[int], list[int], list[float]]:
    """The pairs of answers whose gaps are read (`moved`), for ``steps`` read as ``logits``,
    the first ``branched_count`` of them branched: at a branched decision each answer with a
    push and the first choice it was read against, with its push; at another every other legal
    answer, up to `MOST` in all, and the network's first choice now, with no push (nan)."""
    import torch

    rows: list[int] = []
    answers: list[int] = []
    firsts: list[int] = []
    pushed_by: list[float] = []
    for position, step in enumerate(steps[:branched_count]):
        branch = step["branch"]
        for answer, _, push in pushes(branch, points):
            rows.append(position)
            answers.append(answer)
            firsts.append(int(branch["first"]))
            pushed_by.append(push)
    if len(steps) > branched_count:
        scores = logits[branched_count:].detach().float().cpu()
        for offset, row in enumerate(scores):
            legal = torch.isfinite(row)
            if int(legal.sum()) < 2:
                continue
            first = int(row.argmax())
            others = [int(place) for place in torch.nonzero(legal).flatten() if int(place) != first]
            for answer in others[: MOST - 1]:
                rows.append(branched_count + offset)
                answers.append(answer)
                firsts.append(first)
                pushed_by.append(float("nan"))
    return rows, answers, firsts, pushed_by


def gaps(
    logits: Any, pairs: tuple[list[int], list[int], list[int], list[float]], temperature: float
) -> Any:
    """Each pair's answer's score less its first choice's, at ``temperature``, on the
    processor."""
    import torch

    rows, answers, firsts, _ = pairs
    if not rows:
        return torch.zeros(0)
    device = logits.device
    at = torch.tensor(rows, dtype=torch.long, device=device)
    scores = logits.detach().float() / temperature
    found = (
        scores[at, torch.tensor(answers, dtype=torch.long, device=device)]
        - scores[at, torch.tensor(firsts, dtype=torch.long, device=device)]
    )
    return found.cpu()


def moved(before: Any, after: Any, pushes: list[float]) -> dict[str, float]:
    """How an update moved the gaps of the pairs read (`pairs_of`): at the branched decisions,
    each pushed up, each pushed down and not held at the floor, and each moved towards its
    push, the mean change; at the others, the mean change and its mean size. And for those
    pushed up and those pushed down, how far a gap moved for each unit of its push beyond the
    others' mean change (the least squares slope through nought), which a push's size does not
    sway as a mean change does; and within each, the slope with an intercept of its own, which
    a baseline of the branched pairs apart from the others' does not sway either (the others
    are read against the network's first choice now, the greatest of its scores, the branched
    against the first choice of the play). And the mean change of the branched pairs given no
    push, held at the floor or with no lead."""
    import torch

    push = torch.tensor(pushes, dtype=torch.float32)
    change = after - before
    branched = ~torch.isnan(push)
    up = branched & (push > 0)
    down = branched & (push < 0) & (before > -FLOOR)
    toward = up | down

    def mean(values: Any) -> float:
        return float(values.mean()) if values.numel() else 0.0

    drift = mean(change[~branched])

    def per_push(at: Any) -> float:
        size = float((push[at] * push[at]).sum())
        return float(((change[at] - drift) * push[at]).sum()) / size if size else 0.0

    def slope(at: Any) -> float:
        centred = push[at] - push[at].mean() if bool(at.any()) else push[at]
        size = float((centred * centred).sum())
        return float((centred * change[at]).sum()) / size if size else 0.0

    unpushed = branched & ~toward
    return {
        "branch_moved_up_per_push": per_push(up),
        "branch_moved_down_per_push": per_push(down),
        "branch_moved_up_slope": slope(up),
        "branch_moved_down_slope": slope(down),
        "branch_unpushed_pairs": float(int(unpushed.sum())),
        "branch_moved_unpushed": mean(change[unpushed]),
        "branch_moved_pairs": float(int(branched.sum())),
        "branch_moved_up": mean(change[up]),
        "branch_moved_down": mean(change[down]),
        "branch_moved_toward": mean((change * torch.sign(push))[toward]),
        "branch_moved_size": mean(change[branched].abs()),
        "branch_still_pairs": float(int((~branched).sum())),
        "branch_still_moved": mean(change[~branched]),
        "branch_still_size": mean(change[~branched].abs()),
    }

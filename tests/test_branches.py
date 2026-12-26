"""Every answer of a share of the learner's first decisions of a transaction played on a turn
in the duel's own world (`branches`, `pool.Stream`, `train --branch-share`;
experiments/2026-12-17-every-answer-a-turn-on.md): the duels go on as they would have, each
answer's play is the one a duel played again to the decision and on by the same draws plays,
and the term moves each answer's score by its lead over the first choice. Aimed (`train
--branch-aimed`; experiments/2026-12-25-what-changes-the-play.md), the decisions are the learner's
own seat's that a reader scores likeliest to be a large mistake, their likeliest answers played on
with both seats at their first choice. Confirmed (`--branch-confirm`), an answer that looked good in
the duel's own world is played on again beside the first choice in others, dealt afresh, and pushed
by its lead there."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ygo_training import branches
from ygo_training.config import TrainerConfig
from ygo_training.environment import library_path
from ygo_training.schedules import duel_sample_seed, rollout_games
from ygo_training.schema import SCALARS

ROOT = Path(__file__).resolve().parents[1]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


built = pytest.mark.skipif(
    not _built(), reason="the environment is not built: cargo build --release"
)

OPPONENTS = ["monarch", "heroes", "burn", "gladiator", "lightsworn", "blackwing"]
GAMES = 6
READER = ROOT / "data" / "risky-decisions.npz"
BY_KIND = ROOT / "data" / "risky-by-kind.npz"


def block(index: int) -> tuple[list[dict], int]:
    """A rollout of six duels the learner plays against itself."""
    seed = (70 + index) * 1024
    opponents = [OPPONENTS[(game + index) % 6] for game in range(GAMES)]
    return rollout_games(seed, 2, opponents, others=["self"] * GAMES), seed


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    from ygo_training.model import PolicyValueNet

    torch.manual_seed(45)
    return PolicyValueNet().eval()


def streamed(model, updates: int, share: float, **aimed) -> tuple[list[dict], list[dict]]:
    """The duels a stream of two rollouts in flight hands over in ``updates`` updates, the same
    weights answering every one, the decisions branched at ``share``; and what it told."""
    from ygo_training.pool import DuelPool, Stream

    handed, told = [], []
    with DuelPool(ROOT, threads=2, slots=6, groups=2) as pool:
        stream = Stream(
            pool,
            "cpu",
            learner="blackwing",
            limit=4096,
            temperature=1.0,
            branch_share=share,
            **aimed,
        )
        for index in range(updates):
            trajectories, asked = stream.play(model, block, index, 1, GAMES)
            handed.extend(trajectories)
            told.append(asked)
            stream.trained()
    return handed, told


def game_of(trajectory: dict) -> tuple:
    """The game a duel is among the rollouts of `block`: its place in its rollout and the deck
    it meets, which differs from one rollout to the next."""
    return int(trajectory["episode_index"]), str(trajectory["opponent_deck"])


def played(trajectory: dict) -> tuple:
    return (
        trajectory["winner"],
        trajectory["turns"],
        tuple(
            (step["chosen"], step["player"], step["transaction"]) for step in trajectory["steps"]
        ),
    )


class Reader:
    """A reader that scores a decision by how many answers it offers, over a cut that leaves
    those of four or more (of a chain window's, two), and keeps what it was given to read."""

    def __init__(self, facts: bool = False) -> None:
        self.facts = facts
        self.read: list[torch.Tensor] = []

    def cut(self, share: float, kind: int | None = None) -> float:
        return math.log(2.0 if kind == 3 else 4.0)

    def scores(self, features: torch.Tensor) -> torch.Tensor:
        self.read.append(features)
        return features[:, branches.RISK_FEATURES.index("answers")]


@pytest.fixture(scope="module")
def runs(model):
    return streamed(model, 2, 0.0), streamed(model, 2, 0.3)


@pytest.fixture(scope="module")
def aimed(model):
    return streamed(model, 2, 0.3, branch_most=3, branch_aimed=Reader())


@pytest.fixture(scope="module")
def either(model):
    return streamed(model, 2, 0.3, branch_most=3, branch_aimed=Reader(), branch_either=True)


@pytest.fixture(scope="module")
def by_kind(model):
    reader = Reader(facts=True)
    shares = (0.3, 0.0, 0.2, 0.0)
    return reader, streamed(model, 2, 0.0, branch_most=3, branch_aimed=reader, branch_kinds=shares)


@pytest.fixture(scope="module")
def confirmed(model):
    # An untrained network's values lie close together: its good looks are of a point or so.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(branches, "LOOKED_GOOD", 0.5)
        return streamed(model, 2, 0.3, branch_most=3, branch_aimed=Reader(), branch_confirm=2)


@pytest.mark.integration
@built
@pytest.mark.parametrize("which", ["drawn", "aimed", "either", "confirmed", "by kind"])
def test_a_duel_whose_decisions_are_branched_plays_as_it_would_have(
    runs, aimed, either, confirmed, by_kind, which
):
    plain, _ = runs[0]
    branched, told = {
        "drawn": runs[1],
        "aimed": aimed,
        "either": either,
        "confirmed": confirmed,
        "by kind": by_kind[1],
    }[which]
    steps = [step for trajectory in branched for step in trajectory["steps"]]
    found = [step["branch"] for step in steps if "branch" in step]
    assert sum(asked.get("branched_decisions", 0.0) for asked in told) >= len(found) > 10
    for branch in found:
        assert branch["answers"][0] == branch["first"]
        assert len(branch["values"]) == len(branch["answers"]) == len(set(branch["answers"]))
        assert 2 <= len(branch["answers"]) <= branches.MOST
        assert all(value is None or -1.0 <= value <= 1.0 for value in branch["values"])
    # Only the first decisions of the transactions of the kinds a search judges.
    kinds = {step["prompt_type"] for step in steps if "branch" in step}
    assert kinds <= branches.KIND_NAMES
    # The same duels as without, where both handed them over: by the same weights, the same
    # answers, but where a draw falls on the last digit a batch of other decisions leaves on a
    # probability.
    alone = {game_of(trajectory): played(trajectory) for trajectory in plain}
    both = [
        (played(trajectory), alone[game_of(trajectory)])
        for trajectory in branched
        if game_of(trajectory) in alone
    ]
    assert len(both) >= GAMES
    assert sum(ours != theirs for ours, theirs in both) <= 1


@pytest.mark.integration
@built
def test_aimed_the_decisions_branched_are_the_learners_own_over_the_cut_and_their_likeliest(
    model, aimed
):
    branched, told = aimed
    found = 0
    for trajectory in branched:
        for step in trajectory["steps"]:
            if "branch" not in step:
                continue
            found += 1
            assert step["player"] == trajectory["learner_player"]
            assert 2 <= len(step["branch"]["answers"]) <= 3
    assert found > 10
    # Both seats of these duels are the learner's, and the other's decisions were as many.
    assert {step["player"] for each in branched for step in each["steps"]} == {0, 1}
    assert told[0]["branched_risk_cut"] == math.log(4.0)


@pytest.mark.integration
@built
def test_with_a_share_for_each_kind_each_is_picked_over_its_own_cut(model, by_kind, monkeypatch):
    reader, (trajectories, told) = by_kind
    found = [
        (step["prompt_type"], step["branch"])
        for each in trajectories
        for step in each["steps"]
        if "branch" in step
    ]
    # A kind given no share is not branched, and the chain windows, over a cut of their own, are.
    kinds = {kind for kind, _ in found}
    assert kinds == {"Idle", "Chain"}
    # The reader was given the numbers of the duel and its phase beside what the network says.
    wide = len(branches.RISK_FEATURES) + len(SCALARS) + len(branches.RISK_PHASES)
    assert {features.shape[1] for features in reader.read} == {wide}
    assert told[0]["branched_risk_cut_main"] == math.log(4.0)
    assert told[0]["branched_risk_cut_windows"] == math.log(2.0)
    assert not {"branched_risk_cut", "branched_risk_cut_battle"} & set(told[0])
    for name in ("main", "windows"):
        assert sum(asked.get(f"branched_decisions_{name}", 0.0) for asked in told) > 0
    assert sum(asked["branched_decisions"] for asked in told) == sum(
        asked.get(f"branched_decisions_{name}", 0.0)
        for asked in told
        for name in branches.KINDS_TOLD.values()
    )
    # Each kind's cut is set again by the scores of its own decisions.
    monkeypatch.setattr(branches, "RISKS_LEAST", 20)
    shares = (0.1, 0.0, 0.1, 0.0)
    _, told = streamed(
        model, 3, 0.0, branch_most=3, branch_aimed=Reader(facts=True), branch_kinds=shares
    )
    main, windows = (
        [asked[f"branched_risk_cut_{kind}"] for asked in told] for kind in ("main", "windows")
    )
    assert main[0] == math.log(4.0) and windows[0] == math.log(2.0)
    assert main[1] > main[0] and windows[1] >= windows[0] and main[1] > windows[1]


@pytest.mark.integration
@built
def test_aimed_the_cut_is_set_again_by_the_scores_seen_since(model, monkeypatch):
    monkeypatch.setattr(branches, "RISKS_LEAST", 20)
    _, told = streamed(model, 3, 0.1, branch_most=3, branch_aimed=Reader())
    cuts = [asked["branched_risk_cut"] for asked in told]
    # The reader's own first; then what a tenth of the decisions seen lie over: ten answers or so,
    # and not the four of the reader's cut.
    assert cuts[0] == math.log(4.0) and cuts[1] > cuts[0]
    assert told[2]["branched_decisions"] < told[0]["branched_decisions"]


@pytest.mark.integration
@built
def test_confirmed_every_answer_that_looked_good_is_played_again_beside_the_first_choice(
    aimed, confirmed, monkeypatch
):
    monkeypatch.setattr(branches, "LOOKED_GOOD", 0.5)
    trajectories, told = confirmed
    found = [step["branch"] for each in trajectories for step in each["steps"] if "branch" in step]
    good = [branch for branch in found if branches.looked_good(branch)]
    assert len(good) > 5 and len(good) < len(found)
    for branch in found:
        asked = [(world, answer) for world, answer, _ in branch["fresh"]]
        again = [branch["first"], *branches.looked_good(branch)]
        assert asked == [
            (world, answer) for world in range(2) for answer in again if len(again) > 1
        ]
    assert sum(asked["branched_again"] for asked in told) >= sum(len(b["fresh"]) for b in good) > 0
    # What an answer is worth in another world is not what it was in the duel's own.
    own = [dict(zip(b["answers"], b["values"], strict=True)) for b in good]
    differ = [
        value != mine[answer]
        for branch, mine in zip(good, own, strict=True)
        for _, answer, value in branch["fresh"]
    ]
    assert sum(differ) > len(differ) / 2
    # The looks themselves are those of the practice that believes them.
    looks = {
        (game_of(each), place): step["branch"]["values"]
        for each in aimed[0]
        for place, step in enumerate(each["steps"])
        if "branch" in step
    }
    same = [
        step["branch"]["values"] == pytest.approx(looks[(game_of(each), place)], abs=1e-4)
        for each in trajectories
        for place, step in enumerate(each["steps"])
        if "branch" in step and (game_of(each), place) in looks
    ]
    assert len(same) > 10 and sum(same) >= len(same) - 2


@pytest.mark.integration
@built
def test_confirmed_an_answer_is_read_in_the_world_a_duel_played_again_to_it_is_dealt(
    model, confirmed
):
    from ygo_training import apart
    from ygo_training.pool import DuelPool, _setups, _turn_of

    games = {}
    for index in range(4):
        listed, seed = block(index)
        for game in listed:
            games[(int(game["episode_index"]), str(game["opponent"]))] = (game, seed)
    plays = [
        (trajectory, place, *play)
        for trajectory in confirmed[0]
        for place, step in enumerate(trajectory["steps"])
        if "branch" in step
        for play in step["branch"]["fresh"]
    ][:24]
    assert len(plays) >= 12 and {play[2] for play in plays} == {0, 1}
    matched = 0
    for trajectory, place, world, answer, kept in plays:
        game, rollout_seed = games[game_of(trajectory)]
        steps = trajectory["steps"]
        root = duel_sample_seed(rollout_seed, int(game["episode_index"]), place)
        seat = int(steps[place]["player"])
        setup = _setups("blackwing", [game], {"control": "caller"}, 4096)[0]
        with DuelPool(ROOT, threads=1, slots=1) as pool:
            duel = pool.submit([setup])
            round_ = pool.step()
            for step in steps[:place]:
                assert round_.duel.tolist() == [duel]
                round_ = pool.step([int(step["chosen"])])
            turn = _turn_of(round_, 0)
            pool.deal(duel, branches.world_seed(root, world))
            round_ = pool.step([answer])
            while True:
                if round_.finished:
                    value = branches.result_value(round_.finished[0], seat)
                    break
                with torch.no_grad():
                    logits, values = apart.answered(model, round_.arrays, "cpu")
                if int(round_.player[0]) == seat and _turn_of(round_, 0) >= turn + branches.TURNS:
                    value = float(values[0])
                    break
                round_ = pool.step([int(logits.argmax(-1)[0])])
        matched += (value is None and kept is None) or (
            value is not None and kept is not None and math.isclose(value, kept, abs_tol=1e-4)
        )
    assert matched >= len(plays) - 2


@pytest.mark.integration
@built
@pytest.mark.parametrize("which", ["drawn", "aimed", "either"])
def test_an_answer_is_read_where_a_duel_played_again_to_it_and_on_reads_it(
    model, runs, aimed, either, which
):
    from ygo_training import apart
    from ygo_training.inference import _sample_with_seeds
    from ygo_training.pool import DuelPool, _setups, _turn_of

    branched, _ = {"drawn": runs[1], "aimed": aimed, "either": either}[which]
    games = {}
    for index in range(4):
        listed, seed = block(index)
        for game in listed:
            games[(int(game["episode_index"]), str(game["opponent"]))] = (game, seed)
    plays = [
        (trajectory, place, answer)
        for trajectory in branched
        for place, step in enumerate(trajectory["steps"])
        if "branch" in step
        for answer in step["branch"]["answers"]
    ][:24]
    assert len(plays) >= 12
    matched = others = 0
    for trajectory, place, answer in plays:
        game, rollout_seed = games[game_of(trajectory)]
        steps = trajectory["steps"]
        branch = steps[place]["branch"]
        root = duel_sample_seed(rollout_seed, int(game["episode_index"]), place)
        seat = int(steps[place]["player"])
        setup = _setups("blackwing", [game], {"control": "caller"}, 4096)[0]
        with DuelPool(ROOT, threads=1, slots=1) as pool:
            duel = pool.submit([setup])
            round_ = pool.step()
            for step in steps[:place]:
                assert round_.duel.tolist() == [duel]
                round_ = pool.step([int(step["chosen"])])
            turn = _turn_of(round_, 0)
            round_ = pool.step([answer])
            decision = 0
            while True:
                if round_.finished:
                    value = branches.result_value(round_.finished[0], seat)
                    break
                with torch.no_grad():
                    logits, values = apart.answered(model, round_.arrays, "cpu")
                own = int(round_.player[0]) == seat
                late = _turn_of(round_, 0) >= turn + branches.TURNS
                if late and (own or which == "either"):
                    value = float(values[0]) if own else -float(values[0])
                    others += not own
                    break
                seed = branches.branch_seed(root, decision)
                decision += 1
                drawn = _sample_with_seeds(logits, [seed], 1.0)
                if which != "drawn":
                    drawn = logits.argmax(-1)
                round_ = pool.step([int(drawn[0])])
        kept = branch["values"][branch["answers"].index(answer)]
        matched += (value is None and kept is None) or (
            value is not None and kept is not None and math.isclose(value, kept, abs_tol=1e-4)
        )
    assert matched >= len(plays) - 2
    assert (others > 0) == (which == "either")


def _step(answers: list[int], values: list[float | None], first: int) -> dict:
    return {"branch": {"answers": answers, "values": values, "first": first}}


def test_the_term_pushes_each_answer_by_its_lead_clipped_and_held_at_the_floor():
    # Logits of two decisions: the second's answer 2 already 6 under the first choice.
    logits = torch.tensor([[1.0, 0.0, -1.0, -math.inf], [3.0, 0.0, -3.0, 1.0]], requires_grad=True)
    steps = [
        # Leads of +5 and -50 points over the first choice: pushes of 0.5 and -1.
        _step([0, 1, 2], [0.0, 0.1, -1.0], 0),
        # Answer 2 lost 4 points but lies 6 under already: held; answer 3 none read.
        _step([0, 2, 3], [0.2, 0.12, None], 0),
    ]
    term, told = branches.branch_term(logits, steps, temperature=1.0)
    term.backward()
    step = -logits.grad
    # A step down the term's gradient moves each answer's gap to the first choice by its push,
    # and no score of a decision with no push; nor the place with no answer.
    assert torch.allclose(step[0, 1] - step[0, 0], torch.tensor(0.5))
    assert torch.allclose(step[0, 2] - step[0, 0], torch.tensor(-1.0))
    assert torch.allclose(step[0, :3].sum(), torch.tensor(0.0), atol=1e-6)
    assert float(step[0, 3]) == 0.0
    assert torch.allclose(step[1], torch.zeros(4))
    # An answer not played keeps its gap: four answers offered, two played.
    wide = torch.tensor([[2.0, 1.0, 0.0, -1.0]], requires_grad=True)
    term, _ = branches.branch_term(wide, [_step([0, 1], [0.0, 0.2], 0)], 1.0)
    term.backward()
    moved = -wide.grad[0]
    assert torch.allclose(moved[1] - moved[0], torch.tensor(1.0))
    assert torch.allclose(moved[2] - moved[0], torch.tensor(0.0))
    assert torch.allclose(moved[3] - moved[0], torch.tensor(0.0))
    assert told["branch_decisions"] == 2.0 and told["branch_answers"] == 3.0
    assert int(told["branch_up"]) == 1 and int(told["branch_floored"]) == 1
    # Pushed down: the -1 alone, the answer held at the floor not among them.
    assert int(told["branch_down"]) == 1
    assert math.isclose(float(told["branch_push_up"]), 0.5, rel_tol=1e-6)
    assert math.isclose(float(told["branch_push_down"]), 1.0, rel_tol=1e-6)
    # No value read for the first choice: nothing.
    assert branches.branch_term(logits, [_step([0, 1], [None, 0.5], 0)], 1.0) is None


def test_a_gap_is_read_moving_for_each_unit_of_its_push_beyond_the_pairs_not_branched():
    # Three pairs branched (pushed up 0.5, down 1, and down at the floor) and two not.
    pushes = [0.5, -1.0, -0.5, math.nan, math.nan]
    before = torch.tensor([-1.0, -2.0, -6.0, -1.0, -3.0])
    # The pairs not branched move 0.1; a branched one 0.2 for each unit of its push beyond it.
    after = before + torch.tensor([0.1 + 0.2 * 0.5, 0.1 - 0.2 * 1.0, 0.3, 0.1, 0.1])
    found = branches.moved(before, after, pushes)
    assert math.isclose(found["branch_moved_up_per_push"], 0.2, rel_tol=1e-5)
    assert math.isclose(found["branch_moved_down_per_push"], 0.2, rel_tol=1e-5)
    assert math.isclose(found["branch_still_moved"], 0.1, rel_tol=1e-5)
    # Their mean changes, swayed by the pushes' sizes and the others' move: 0.2 up, -0.1 down.
    assert math.isclose(found["branch_moved_up"], 0.2, rel_tol=1e-5)
    assert math.isclose(found["branch_moved_down"], -0.1, rel_tol=1e-5)
    assert found["branch_moved_pairs"] == 3.0 and found["branch_still_pairs"] == 2.0
    # The one held at the floor, given no push, moved 0.3.
    assert found["branch_unpushed_pairs"] == 1.0
    assert math.isclose(found["branch_moved_unpushed"], 0.3, rel_tol=1e-5)


def test_a_slope_within_the_pairs_pushed_is_not_swayed_by_their_baseline():
    # Pushed up 0.2 and 0.6, down 0.4 and 0.8, none at the floor; two not branched.
    pushes = [0.2, 0.6, -0.4, -0.8, math.nan, math.nan]
    before = torch.tensor([-1.0, -2.0, -1.0, -2.0, -1.0, -3.0])
    # Every branched gap moves 0.3 for each unit of its push, from a baseline 0.1 under the
    # others' move of 0.05: through nought from the others' move, up reads less, down more.
    branched = torch.tensor([0.2, 0.6, -0.4, -0.8])
    after = before + torch.cat([0.05 - 0.1 + 0.3 * branched, torch.tensor([0.05, 0.05])])
    found = branches.moved(before, after, pushes)
    assert math.isclose(found["branch_moved_up_slope"], 0.3, rel_tol=1e-5)
    assert math.isclose(found["branch_moved_down_slope"], 0.3, rel_tol=1e-5)
    assert found["branch_moved_up_per_push"] < 0.3 < found["branch_moved_down_per_push"]
    assert found["branch_unpushed_pairs"] == 0.0 and found["branch_moved_unpushed"] == 0.0


def test_the_answers_branched_are_the_first_choice_and_others_drawn_the_same_each_time():
    offered = np.zeros(20, dtype=bool)
    offered[[0, 2, 3, 5]] = True
    assert branches.answers_of(offered, 3, 11) == [3, 0, 2, 5]
    offered[:] = True
    drawn = branches.answers_of(offered, 7, 11)
    assert drawn[0] == 7 and len(drawn) == branches.MOST and len(set(drawn)) == branches.MOST
    assert drawn == branches.answers_of(offered, 7, 11) != branches.answers_of(offered, 7, 12)
    with pytest.raises(ValueError):
        branches.answers_of(offered[:5] & False, 1, 3)
    shares = [branches.branched(seed, 0.02) for seed in range(20_000)]
    assert 0.015 < sum(shares) / len(shares) < 0.025
    # Every play of a decision's answers meets the same draws, other decisions' others.
    assert branches.branch_seed(5, 3) == branches.branch_seed(5, 3) != branches.branch_seed(6, 3)


def test_a_play_that_ends_first_is_read_by_its_result():
    assert branches.result_value({"winner": 1, "failure": None}, 1) == 1.0
    assert branches.result_value({"winner": 0, "failure": None}, 1) == -1.0
    assert branches.result_value({"winner": 2, "failure": None}, 0) == 0.0
    assert branches.result_value({"winner": None, "limit": True, "failure": None}, 0) == 0.0
    assert branches.result_value({"winner": None, "failure": "a script failed"}, 0) is None


def test_confirmed_a_good_look_is_pushed_by_its_leads_in_other_worlds_alone():
    # Four answers beside the first choice: 40, 20 and 4 points ahead in the duel's own world, and
    # 15 behind.
    branch = {
        "answers": [0, 1, 2, 3, 4],
        "values": [0.0, 0.8, 0.4, 0.08, -0.3],
        "first": 0,
        "fresh": [
            *((0, 0, 0.2), (0, 1, 0.5), (0, 2, 0.0)),
            *((1, 0, 0.1), (1, 1, 0.4), (1, 2, None)),
            # A world the first choice's play has no value in tells nothing.
            *((2, 0, None), (2, 1, 0.9), (2, 2, 0.9)),
        ],
    }
    assert branches.looked_good(branch) == [1, 2]
    again = branches.confirmed(branch)
    assert again[1] == pytest.approx([15.0, 15.0]) and again[2] == pytest.approx([-10.0])
    pushed = {answer: (lead, push) for answer, lead, push in branches.pushes(branch, points=30.0)}
    # The look of 40 points is 15 in the others, that of 20 is 10 behind; the small one is not
    # pushed, and the one behind is by its look.
    assert set(pushed) == {1, 2, 4}
    assert pushed[1] == pytest.approx((15.0, branches.CONFIRMED * 0.5))
    assert pushed[2] == pytest.approx((-10.0, -branches.CONFIRMED / 3.0))
    assert pushed[4] == pytest.approx((-15.0, -branches.UNCONFIRMED * 0.5))
    # As ever where nothing is confirmed.
    looks = {name: value for name, value in branch.items() if name != "fresh"}
    assert [push for *_, push in branches.pushes(looks, points=30.0)] == pytest.approx(
        [1.0, 2.0 / 3.0, 4.0 / 30.0, -0.5]
    )
    # An answer no other world tells of is not pushed, and none is where none looked good but by
    # how far it looked behind.
    unknown = {**branch, "fresh": [(0, 0, None), (0, 1, 0.5), (0, 2, 0.5)]}
    assert [answer for answer, *_ in branches.pushes(unknown)] == [4]
    none_good = {"answers": [0, 1, 2], "values": [0.0, 0.1, -0.1], "first": 0, "fresh": []}
    assert branches.pushes(none_good) == [(2, pytest.approx(-5.0), pytest.approx(-0.5 / 3.0))]

    logits = torch.zeros(1, 5, requires_grad=True)
    term, told = branches.branch_term(logits, [{"branch": branch}], 1.0, 30.0, pairs=True)
    term.backward()
    step = -logits.grad[0]
    # Each push is taken half by its answer and half, the other way, by the first choice; the
    # answer given no push is left where it is.
    assert torch.allclose(step[1:], torch.tensor([0.75, -0.5, 0.0, -0.5 / 6.0]), atol=1e-6)
    assert torch.allclose(step[0], -step[1:].sum(), atol=1e-6)
    assert told["branch_answers"] == 3.0 and told["branch_large"] == 1.0
    assert told["branch_confirmed"] == 2.0 and told["branch_confirmed_ahead"] == 1.0
    assert told["branch_confirmed_lead"] == pytest.approx(5.0)
    _, answers, _, pushes = branches.pairs_of(logits.detach(), [{"branch": branch}], 1, points=30.0)
    assert answers == [1, 2, 4] and pushes == pytest.approx([1.5, -1.0, -0.5 / 3.0])
    assert branches.probed([{"branch": branch, "_transaction_key": 0}])[0] == [0]


def test_in_pairs_a_push_moves_its_answer_and_the_first_choice_alone():
    # Six answers offered, three played: 6 points ahead of the first choice, and 15 behind.
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0, -9.0, 0.5]])
    steps = [_step([0, 1, 2], [0.0, 0.12, -0.3], 0)]

    def step(pairs: bool) -> torch.Tensor:
        scores = logits.clone().requires_grad_(True)
        term, _ = branches.branch_term(scores, steps, 1.0, 30.0, pairs)
        term.backward()
        return -scores.grad[0]

    alone, among_all = step(True), step(False)
    assert torch.allclose(alone, torch.tensor([0.15, 0.1, -0.25, 0.0, 0.0, 0.0]), atol=1e-6)
    # Each gap to the first choice moves as far either way; measured from the mean of all of them,
    # the pushes down outweighing those up, the answers not played rise, as far as each other.
    assert torch.allclose(alone[1:3] - alone[0], torch.tensor([0.1 - 0.15, -0.25 - 0.15]))
    assert torch.allclose(among_all[1:3] - among_all[0], torch.tensor([0.2, -0.5]), atol=1e-6)
    assert torch.allclose(among_all[3:], torch.full((3,), 0.05), atol=1e-6)
    # Held at the floor as ever: an answer 5 or more under is not pushed lower, and is pushed up.
    logits = torch.tensor([[2.0, -4.0]])
    steps = [_step([0, 1], [0.0, -0.3], 0)]
    assert not step(True).any()
    steps = [_step([0, 1], [0.0, 0.3], 0)]
    assert torch.allclose(step(True), torch.tensor([-0.25, 0.25]))


def test_a_world_is_the_same_for_every_answer_and_another_each_time():
    seeds = [branches.world_seed(7, world) for world in range(4)]
    assert len(set(seeds)) == 4 and all(0 <= seed < 1 << 63 for seed in seeds)
    assert seeds == [branches.world_seed(7, world) for world in range(4)]
    assert not set(seeds) & {branches.world_seed(8, world) for world in range(4)}
    assert branches.branch_seed(7, 0) not in seeds and branches.chosen_seed(7, 0) not in seeds


def test_branches_are_played_in_duels_in_flight_by_the_networks_seated():
    TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_share=0.02)
    with pytest.raises(ValueError, match="duels kept in flight"):
        TrainerConfig(duels=4, branch_share=0.02)
    with pytest.raises(ValueError, match="no floor"):
        TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_share=0.02, floor=0.5)
    with pytest.raises(ValueError, match="share of decisions"):
        TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_share=1.5)
    with pytest.raises(ValueError, match="name a share"):
        TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_aimed=str(READER))
    with pytest.raises(ValueError, match="two answers or more"):
        TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_share=0.1, branch_most=1)
    with pytest.raises(ValueError, match="number of worlds"):
        TrainerConfig(
            duels=4, duels_in_flight=8, pool_slots=16, branch_share=0.1, branch_confirm=-1
        )
    with pytest.raises(ValueError, match="looks again at what branch_share branches"):
        TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_confirm=3)
    kinds = {"duels": 4, "duels_in_flight": 8, "pool_slots": 16, "branch_kinds": (0.2, 0, 0.1, 0)}
    aimed = {**kinds, "branch_aimed": str(BY_KIND)}
    assert TrainerConfig(**aimed, branch_confirm=3, branch_pairs=True).branched
    with pytest.raises(ValueError, match="name branch_pairs too"):
        TrainerConfig(**aimed, branch_confirm=3)
    with pytest.raises(ValueError, match="pushes what branch_share branches"):
        TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_pairs=True)
    assert not TrainerConfig(duels=4).branched
    with pytest.raises(ValueError, match="in branch_share's place"):
        TrainerConfig(**kinds, branch_aimed=str(BY_KIND), branch_share=0.1)
    with pytest.raises(ValueError, match="name branch_aimed"):
        TrainerConfig(**kinds)
    for shares, told in (((0.2, 0.1), "of each of four"), ((0, 0, 0, 0), "one kind at the least")):
        with pytest.raises(ValueError, match=told):
            TrainerConfig(**{**kinds, "branch_kinds": shares}, branch_aimed=str(BY_KIND))


def test_a_push_is_whole_at_the_lead_named():
    logits = torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True)
    # Leads of +30 and -15 points over the first choice.
    steps = [_step([0, 1, 2], [0.0, 0.6, -0.3], 0)]
    _, at_ten = branches.branch_term(logits, steps, 1.0)
    term, at_thirty = branches.branch_term(logits, steps, 1.0, points=30.0)
    assert float(at_ten["branch_push_up"]) == float(at_ten["branch_push_down"]) == 1.0
    assert math.isclose(float(at_thirty["branch_push_up"]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(at_thirty["branch_push_down"]), 0.5, rel_tol=1e-6)
    term.backward()
    step = -logits.grad[0]
    assert torch.allclose(step[1] - step[0], torch.tensor(1.0))
    assert torch.allclose(step[2] - step[0], torch.tensor(-0.5))
    *_, pushes = branches.pairs_of(logits.detach(), steps, 1, points=30.0)
    assert pushes == pytest.approx([1.0, -0.5])


def test_a_reader_reads_what_the_network_says_of_a_decision():
    reader = branches.RiskReader(READER)
    # The smaller a share, the higher its cut.
    cuts = [reader.cut(share) for share in (0.5, 0.2, 0.05, 0.01)]
    assert cuts == sorted(cuts) and len(set(cuts)) == 4

    def decisions(behind: float, turn: float) -> torch.Tensor:
        logits = torch.tensor([[2.0, 2.0 + behind, -math.inf, -5.0]])
        scalars = np.zeros((1, 32), dtype=np.float32)
        scalars[0, SCALARS.index("turn")] = turn / 100
        scalars[0, SCALARS.index("turn_player")] = 1.0
        given = {
            "action_mask": np.array([[1, 1, 0, 1]], dtype=np.float32),
            "scalars": scalars,
            "decision_kind": np.array([1]),
        }
        return branches.risk_of(logits, torch.tensor([0.25]), given)

    read = dict(zip(branches.RISK_FEATURES, decisions(-0.5, 7)[0].tolist(), strict=True))
    chance = 1.0 / (1.0 + math.exp(-0.5) + math.exp(-7.0))
    wanted = {
        "second": -0.5,
        "third": -7.0,
        "chance": math.log(chance),
        "answers": math.log(3.0),
        "value": 0.25,
        "value squared": 0.0625,
        "value's size": 0.25,
        "turn": 0.7,
        "own turn": 1.0,
        "main phase": 1.0,
        "battle phase": 0.0,
        "chain": 0.0,
        "yes or no": 0.0,
    }
    assert read == pytest.approx(wanted, abs=1e-5)
    # An answer offered twice is read once: the second is the next that is another.
    twice = torch.tensor([[2.0, 2.0, 1.0, -5.0]])
    given = {
        "action_mask": np.ones((1, 4), dtype=np.float32),
        "scalars": np.zeros((1, 32), dtype=np.float32),
        "decision_kind": np.array([3]),
    }
    assert branches.risk_of(twice, torch.zeros(1), given)[0, :2].tolist() == [-1.0, -7.0]
    # Riskier where the second answer is close behind than where it is far.
    close, far = (float(reader.scores(decisions(behind, 7))[0]) for behind in (-0.2, -6.0))
    assert close > far
    # The same as the arrays of its file say, layer by layer.
    arrays = np.load(READER)
    hidden = (decisions(-0.5, 7).numpy() - arrays["mean"]) / arrays["deviation"]
    for layer in range(2):
        hidden = np.maximum(hidden @ arrays[f"weights_{layer}"].T + arrays[f"biases_{layer}"], 0)
    score = (hidden @ arrays["weights_2"].T + arrays["biases_2"])[0, 0]
    assert float(reader.scores(decisions(-0.5, 7))[0]) == pytest.approx(float(score), abs=1e-4)
    assert not reader.facts
    with pytest.raises(ValueError, match="no cuts by kind"):
        reader.cut(0.05, 3)


def test_a_reader_of_the_duels_facts_reads_them_beside_and_has_a_cut_for_each_kind():
    reader = branches.RiskReader(BY_KIND)
    assert reader.facts
    scalars = np.zeros((2, 32), dtype=np.float32)
    scalars[:, 0], scalars[1, 5], scalars[:, 30] = 0.7, 0.4, 9.0
    given = {
        "scalars": scalars,
        "action_mask": np.ones((2, 3), dtype=bool),
        "decision_kind": np.array([[3], [1]]),
        "phase": np.array([4, 12]),
    }
    logits = torch.tensor([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0]])
    alone = branches.risk_of(logits, torch.zeros(2), given)
    beside = branches.risk_of(logits, torch.zeros(2), given, facts=True)
    said, numbers = len(branches.RISK_FEATURES), len(SCALARS)
    assert torch.equal(beside[:, :said], alone)
    # The numbers of the two players alone, and the phase where it is one the reader knows.
    assert torch.equal(beside[:, said : said + numbers], torch.from_numpy(scalars[:, :numbers]))
    assert beside[:, said + numbers :].tolist() == [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [0.0] * 6]
    assert reader.scores(beside).shape == (2,)
    # The surest twentieth of all decisions lie over a higher cut than that of the chain windows,
    # and under that of the Main Phase's commands.
    assert reader.cut(0.05, 3) < reader.cut(0.05) < reader.cut(0.05, 1)
    for kind in branches.KINDS:
        cuts = [reader.cut(share, kind) for share in (0.5, 0.2, 0.05, 0.01)]
        assert cuts == sorted(cuts) and len(set(cuts)) == 4


def test_the_likeliest_answers_are_those_offered():
    offered = np.zeros(8, dtype=bool)
    offered[[1, 4, 6]] = True
    order, scores = [4, 1, 6, 0, 2], [2.0, 1.0, 0.5, -math.inf, -math.inf]
    assert branches.likeliest(order, scores, 4, offered, 4) == [4, 1, 6]
    assert branches.likeliest(order, scores, 4, offered, 2) == [4, 1]
    # The first choice first, where another answer has its score, which is not played on; nor is
    # a second of any two alike.
    assert branches.likeliest(order, [2.0, 2.0, 0.5, *scores[3:]], 1, offered, 4) == [1, 6]
    assert branches.likeliest(order, [2.0, 1.0, 1.0, *scores[3:]], 4, offered, 4) == [4, 1]


@pytest.mark.integration
@built
@pytest.mark.parametrize("which", ["drawn", "aimed", "either", "confirmed", "by kind"])
def test_an_update_trains_on_its_branched_decisions_and_tells_what_it_did(which, monkeypatch):
    from ygo_training.ppo_trainer import PpoTrainer

    looks_again = which in ("confirmed", "by kind")
    if looks_again:
        monkeypatch.setattr(branches, "LOOKED_GOOD", 0.5)
    torch.set_num_threads(2)
    config = TrainerConfig(
        workers=2,
        duels=4,
        duels_in_flight=8,
        rollout_estimates="kept",
        pool_threads=2,
        pool_slots=4,
        device="cpu",
        seed=45,
        learner_deck="blackwing",
        learner_decks=["blackwing", "lightsworn"],
        opponent_decks=["blackwing", "lightsworn"],
        self_play_duels=4,
        minibatch=64,
        branch_share=0.0 if which == "by kind" else 0.5,
        branch_kinds=(0.5, 0.0, 0.5, 0.0) if which == "by kind" else None,
        **(
            {}
            if which == "drawn"
            else {
                "branch_most": 4,
                "branch_points": 30.0,
                "branch_aimed": str(BY_KIND if which == "by kind" else READER),
                "branch_either": which != "aimed",
                "branch_confirm": 2 if looks_again else 0,
                "branch_pairs": which != "aimed",
            }
        ),
    )
    with PpoTrainer(ROOT, config) as trainer:
        told = [trainer.train_update(None, update) for update in range(1, 4)]
        assert trainer._stream is not None
        assert trainer._stream.branch_either == (which not in ("drawn", "aimed"))
        assert trainer._stream.branch_confirm == (2 if looks_again else 0)
    assert sum(metrics.get("branched_decisions", 0.0) for metrics in told) > 0
    trained = [metrics for metrics in told if metrics.get("branch_trained", 0.0) > 0]
    assert trained, "no update trained on a branched decision"
    for metrics in trained:
        assert metrics["branch_answers"] >= metrics["branch_trained"]
        assert math.isfinite(metrics["branch_term"]) and math.isfinite(metrics["policy_ppo"])
        assert metrics["branch_gradient_norm"] > 0 and metrics["policy_ppo_gradient_norm"] > 0
        assert -1.0 <= metrics["branch_gradient_cosine"] <= 1.0
        assert metrics["branch_moved_pairs"] > 0
        assert 0.0 <= metrics["below_floor"] <= 1.0
        # The pushes' sizes, up and down, are the sizes of them all.
        assert math.isclose(
            metrics["branch_push_up"] + metrics["branch_push_down"],
            metrics["branch_push"],
            rel_tol=1e-5,
        )
        assert metrics["branch_up"] + metrics["branch_down"] <= metrics["branch_answers"]
        assert math.isfinite(metrics["branch_moved_up_per_push"])
        assert math.isfinite(metrics["branch_moved_down_per_push"])
        assert math.isfinite(metrics["branch_moved_up_slope"])
        assert math.isfinite(metrics["branch_moved_down_slope"])
        assert math.isfinite(metrics["branch_moved_unpushed"])
        assert ("branch_confirmed" in metrics) == looks_again
    if which == "by kind":
        for kind in ("main", "windows"):
            assert sum(metrics.get(f"branched_decisions_{kind}", 0.0) for metrics in told) > 0
        assert not any("branched_decisions_battle" in metrics for metrics in told)
        leads = [name for metrics in told for name in metrics if "again_lead_" in name]
        assert leads and set(leads) <= {"branched_again_lead_main", "branched_again_lead_windows"}
    if looks_again:
        looked = sum(metrics.get("branched_looked", 0.0) for metrics in told)
        assert looked > 0 and sum(metrics["branch_confirmed"] for metrics in trained) > 0
        again = sum(metrics.get("branched_again", 0.0) for metrics in told)
        # Each answer that looked good, and the first choice of its decision, in both worlds.
        assert 2 * looked < again <= 4 * looked


@pytest.mark.integration
@built
@pytest.mark.parametrize("pairs", [False, True])
def test_the_update_adds_the_term_to_the_policy_loss_by_its_weight(model, pairs):
    """What an update descends holds the term as `branches.branch_term` gives it, whose step moves
    each answer by its push (the test above), weighted by the weight over the transactions."""
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.pool import DuelPool, Stream
    from ygo_training.rewards import OutcomeRewardModel

    with DuelPool(ROOT, threads=2, slots=6, groups=2) as pool:
        stream = Stream(
            pool, "cpu", learner="blackwing", limit=4096, temperature=1.0, branch_share=0.3
        )
        trajectories, _ = stream.play(model, block, 0, 1, GAMES)

        def kept(rows: list[int]) -> dict[str, torch.Tensor]:
            return {name: torch.from_numpy(array) for name, array in pool.batch(rows).items()}

        def evaluated(weight: float):
            config = TrainerConfig(
                duels=GAMES,
                duels_in_flight=2 * GAMES,
                pool_slots=16,
                branch_share=0.3,
                branch_weight=weight,
                branch_pairs=pairs,
            )
            optimizer = PpoOptimizer(
                model,
                torch.optim.Adam(model.parameters(), lr=1e-3),
                config,
                OutcomeRewardModel(),
                "cpu",
            )
            optimizer.kept = kept
            samples, advantages, _ = optimizer.prepare_samples(trajectories)
            indices = list(range(len(samples)))
            with torch.no_grad():
                found = optimizer.objective(samples, advantages, indices)
            roots = optimizer._joint_groups(found.steps, indices)[1].numel()
            return found, roots

        weighted, roots = evaluated(3.0)
        plain, _ = evaluated(0.0)
    term, told = branches.branch_term(weighted.logits, weighted.steps, 1.0, pairs=pairs)
    assert told["branch_decisions"] > 0
    parts, without = weighted.components, plain.components
    assert float(parts["branch_term"]) == pytest.approx(3.0 * float(term) / roots, rel=1e-5)
    assert float(parts["branch_term"]) != 0.0 and float(without["branch_term"]) == 0.0
    assert float(parts["total"] - without["total"]) == pytest.approx(
        float(parts["branch_term"]), abs=1e-5
    )
    assert float(parts["policy"] - parts["policy_ppo"]) == pytest.approx(
        float(parts["branch_term"]), abs=1e-5
    )


class Selves:
    """Past selves that are given networks, drawing at 1: as `PastSelves` plays them."""

    def __init__(self, networks: dict) -> None:
        self.networks = networks
        self.temperature = 1.0

    def network(self, snapshot: int):
        return self.networks[snapshot]


def drawn_by(network, round_, seed: int) -> int:
    """The answer ``network`` draws by ``seed`` at a round's one decision."""
    from ygo_training.pool import _drawn_choices

    asked = np.ones(1, dtype=bool)
    return int(_drawn_choices(network, round_.arrays, asked, "cpu", [seed], 1.0)[0])


def against_selves(index: int) -> tuple[list[dict], int]:
    """A rollout of six duels against two past selves, each drawing its answers."""
    seed = (40 + index) * 1024
    games = rollout_games(seed, 2, [OPPONENTS[(game + index) % 6] for game in range(GAMES)])
    return [
        {**game, "other": "checkpoint", "past_self": 2 + 2 * (place % 2)}
        for place, game in enumerate(games)
    ], seed


@pytest.mark.integration
@built
@pytest.mark.parametrize("which", ["drawn", "aimed"])
def test_a_past_self_draws_alike_in_every_answers_play_and_as_it_would_have_in_its_duel(
    model, which
):
    """Where a past self sits in the other seat, its draws in a branch's plays are the branch's,
    the same for every answer, and leave its draws in the duel as they were without; aimed, it
    takes its first choice in them."""
    from ygo_training import apart
    from ygo_training.inference import _sample_with_seeds
    from ygo_training.model import PolicyValueNet
    from ygo_training.pool import DuelPool, Stream, _setups, _turn_of, held_draw_seed

    networks = {}
    for snapshot, seed in ((2, 46), (4, 47)):
        torch.manual_seed(seed)
        networks[snapshot] = PolicyValueNet().eval()
    past = Selves(networks)

    def handed(share: float) -> list[dict]:
        found = []
        with DuelPool(ROOT, threads=2, slots=6, groups=2) as pool:
            stream = Stream(
                pool,
                "cpu",
                learner="blackwing",
                limit=4096,
                temperature=1.0,
                opponent=model,
                past_selves=past,
                branch_share=share,
                **(
                    {"branch_most": 3, "branch_aimed": Reader()}
                    if which == "aimed" and share > 0.0
                    else {}
                ),
            )
            for index in range(2):
                trajectories, _ = stream.play(model, against_selves, index, 1, GAMES)
                found.extend(trajectories)
                stream.trained()
        return found

    plain, branched = handed(0.0), handed(0.3)
    alone = {game_of(trajectory): played(trajectory) for trajectory in plain}
    both = [
        (played(trajectory), alone[game_of(trajectory)])
        for trajectory in branched
        if game_of(trajectory) in alone
    ]
    assert len(both) >= GAMES
    assert sum(ours != theirs for ours, theirs in both) <= 1

    games = {}
    for index in range(4):
        listed, seed = against_selves(index)
        for game in listed:
            games[(int(game["episode_index"]), str(game["opponent"]))] = (game, seed)
    plays = [
        (trajectory, place, answer)
        for trajectory in branched
        for place, step in enumerate(trajectory["steps"])
        if "branch" in step
        for answer in step["branch"]["answers"]
    ][:16]
    assert len(plays) >= 8
    matched = 0
    for trajectory, place, answer in plays:
        game, rollout_seed = games[game_of(trajectory)]
        steps = trajectory["steps"]
        seat = int(trajectory["learner_player"])
        other = past.network(int(game["past_self"]))
        root = duel_sample_seed(rollout_seed, int(game["episode_index"]), place)
        setup = _setups("blackwing", [game], {"control": "caller"}, 4096)[0]
        with DuelPool(ROOT, threads=1, slots=1) as pool:
            pool.submit([setup])
            round_ = pool.step()
            # The duel played again to the decision: the learner's answers as they were, the
            # past self drawing by its game and its count of its decisions.
            count, mine = 0, iter(steps[:place])
            while True:
                if int(round_.player[0]) != seat:
                    seed = held_draw_seed(int(game["seed"]), count)
                    round_ = pool.step([drawn_by(other, round_, seed)])
                    count += 1
                    continue
                step = next(mine, None)
                if step is None:
                    break
                round_ = pool.step([int(step["chosen"])])
            turn = _turn_of(round_, 0)
            round_ = pool.step([answer])
            # And on, every seat drawing by the branch's seeds.
            decision = 0
            while True:
                if round_.finished:
                    value = branches.result_value(round_.finished[0], seat)
                    break
                seed = branches.branch_seed(root, decision)
                if int(round_.player[0]) == seat:
                    with torch.no_grad():
                        logits, values = apart.answered(model, round_.arrays, "cpu")
                    if _turn_of(round_, 0) >= turn + branches.TURNS:
                        value = float(values[0])
                        break
                    chosen = int(_sample_with_seeds(logits, [seed], 1.0)[0])
                    if which == "aimed":
                        chosen = int(logits.argmax(-1)[0])
                elif which == "aimed":
                    with torch.no_grad():
                        chosen = int(apart.answered(other, round_.arrays, "cpu")[0].argmax(-1)[0])
                else:
                    chosen = drawn_by(other, round_, seed)
                decision += 1
                round_ = pool.step([chosen])
        kept = trajectory["steps"][place]["branch"]["values"][
            trajectory["steps"][place]["branch"]["answers"].index(answer)
        ]
        matched += (value is None and kept is None) or (
            value is not None and kept is not None and math.isclose(value, kept, abs_tol=1e-4)
        )
    assert matched >= len(plays) - 2

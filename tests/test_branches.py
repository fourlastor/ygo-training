"""Every answer of a share of the learner's first decisions of a transaction played on a turn
in the duel's own world (`branches`, `pool.Stream`, `train --branch-share`;
experiments/2026-12-17-every-answer-a-turn-on.md): the duels go on as they would have, each
answer's play is the one a duel played again to the decision and on by the same draws plays,
and the term moves each answer's score by its lead over the first choice."""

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


def streamed(model, updates: int, share: float) -> tuple[list[dict], list[dict]]:
    """The duels a stream of two rollouts in flight hands over in ``updates`` updates, the same
    weights answering every one, the decisions branched at ``share``; and what it told."""
    from ygo_training.pool import DuelPool, Stream

    handed, told = [], []
    with DuelPool(ROOT, threads=2, slots=6, groups=2) as pool:
        stream = Stream(
            pool, "cpu", learner="blackwing", limit=4096, temperature=1.0, branch_share=share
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


@pytest.fixture(scope="module")
def runs(model):
    return streamed(model, 2, 0.0), streamed(model, 2, 0.3)


@pytest.mark.integration
@built
def test_a_duel_whose_decisions_are_branched_plays_as_it_would_have(runs):
    (plain, _), (branched, told) = runs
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
def test_an_answer_is_read_where_a_duel_played_again_to_it_and_on_reads_it(model, runs):
    from ygo_training import apart
    from ygo_training.inference import _sample_with_seeds
    from ygo_training.pool import DuelPool, _setups, _turn_of

    _, (branched, _) = runs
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
    matched = 0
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
                if int(round_.player[0]) == seat and _turn_of(round_, 0) >= turn + branches.TURNS:
                    value = float(values[0])
                    break
                seed = branches.branch_seed(root, decision)
                decision += 1
                drawn = _sample_with_seeds(logits, [seed], 1.0)
                round_ = pool.step([int(drawn[0])])
        kept = branch["values"][branch["answers"].index(answer)]
        matched += (value is None and kept is None) or (
            value is not None and kept is not None and math.isclose(value, kept, abs_tol=1e-4)
        )
    assert matched >= len(plays) - 2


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


def test_branches_are_played_in_duels_in_flight_by_the_networks_seated():
    TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_share=0.02)
    with pytest.raises(ValueError, match="duels kept in flight"):
        TrainerConfig(duels=4, branch_share=0.02)
    with pytest.raises(ValueError, match="no floor"):
        TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_share=0.02, floor=0.5)
    with pytest.raises(ValueError, match="share of decisions"):
        TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, branch_share=1.5)


@pytest.mark.integration
@built
def test_an_update_trains_on_its_branched_decisions_and_tells_what_it_did():
    from ygo_training.ppo_trainer import PpoTrainer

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
        branch_share=0.5,
    )
    with PpoTrainer(ROOT, config) as trainer:
        told = [trainer.train_update(None, update) for update in range(1, 4)]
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


@pytest.mark.integration
@built
def test_the_update_adds_the_term_to_the_policy_loss_by_its_weight(model):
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
    term, told = branches.branch_term(weighted.logits, weighted.steps, 1.0)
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
def test_a_past_self_draws_alike_in_every_answers_play_and_as_it_would_have_in_its_duel(model):
    """Where a past self sits in the other seat, its draws in a branch's plays are the branch's,
    the same for every answer, and leave its draws in the duel as they were without."""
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

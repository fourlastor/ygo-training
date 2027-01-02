"""Of two answers the one that wastes less, told by what each leaves as the turn ends (`tidy`,
`pool.Stream`, `train --tidy-share`; experiments/2026-12-30-a-correction-for-waste.md): the
checks leave the duels as they were, a pair is sure only where every world says so and the value
does not speak against it, and the term moves its two answers apart and no other."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ygo_training import tidy
from ygo_training.branches import KIND_NAMES
from ygo_training.config import TrainerConfig
from ygo_training.environment import library_path
from ygo_training.schedules import rollout_games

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


def stood(one: set, other: set, player: int) -> int:
    """Ends as sets of what is left: more is better, for either player."""
    if one == other:
        return tidy.SAME
    return tidy.BETTER if one > other else tidy.WORSE if one < other else tidy.APART


def checked(
    ends, values=None, chances=(-0.1, -3.0, -4.0), worlds: int = 2, apart: int = 0
) -> tidy.Check:
    """A check of the answers 5, 2 and 7 whose plays leave ``ends(answer, world)``, None where a
    play stops first, and the value ``values(answer, world)``; its worlds are told by their
    order."""
    check = tidy.Check([5, 2, 7], list(chances), 0, 99, worlds, stood, apart)
    seeds: list[int] = []
    while (play := check.next()) is not None:
        answer, seed = play
        if seed is not None and seed not in seeds:
            seeds.append(seed)
        world = 0 if seed is None else 1 + seeds.index(seed)
        check.told(ends(answer, world), 0.0 if values is None else values(answer, world))
    assert len(seeds) == len({tidy.world_of(99, world) for world in range(1, len(seeds) + 1)})
    return check


def test_an_answer_that_leaves_more_in_every_world_is_taught_over_the_one_that_wastes():
    left = {5: {"table"}, 2: {"table", "card"}, 7: {"other"}}
    check = checked(lambda answer, world: left[answer] | {world})
    assert (check.pair, check.came_to) == ((2, 5), "sure")
    # Each answer in the duel's own world, then the two in each of the others.
    assert check.played == 3 + 2 * 2


def test_the_likeliest_waste_is_taught_and_the_answer_that_leaves_the_most():
    left = {5: {"table", "card"}, 2: {"table"}, 7: {"table", "card", "more"}}
    # The first choice wastes too, if less: it is the likelier of the two wastes.
    assert checked(lambda answer, _: left[answer]).pair == (7, 5)


def test_a_pair_apart_in_one_world_or_stopped_there_is_not_taught():
    left = {5: {"table"}, 2: {"table", "card"}, 7: {"other"}}
    apart = checked(lambda answer, world: left[answer] if world < 2 else {answer})
    assert (apart.pair, apart.came_to, apart.played) == (None, "one world", 7)
    first = checked(lambda answer, world: left[answer] if world < 1 else {answer})
    assert (first.pair, first.came_to, first.played) == (None, "one world", 5)
    stopped = checked(lambda answer, world: None if world == 1 and answer == 5 else left[answer])
    assert (stopped.pair, stopped.came_to) == (None, "one world")


def test_a_pair_apart_in_as_many_worlds_as_a_run_allows_is_taught_and_one_ever_worse_is_not():
    left = {5: {"table"}, 2: {"table", "card"}, 7: {"other"}}

    def in_worlds(otherwise, ends):
        return lambda answer, world: ends[answer] if world in otherwise else left[answer]

    apart, alike = {5: {"this"}, 2: {"that"}, 7: {"other"}}, {answer: {"table"} for answer in left}
    worse = left | {5: {"table", "card", "more"}}
    for ends in (apart, alike, dict.fromkeys(left)):
        once = checked(in_worlds({2}, ends), worlds=4, apart=1)
        assert (once.pair, once.came_to, once.played) == ((2, 5), "sure", 3 + 2 * 4)
        twice = checked(in_worlds({2, 3}, ends), worlds=4, apart=1)
        assert (twice.pair, twice.came_to, twice.played) == (None, "one world", 3 + 2 * 3)
        assert checked(in_worlds({2, 3}, ends), worlds=4, apart=2).pair == (2, 5)
    never = checked(in_worlds({1}, worse), worlds=4, apart=4)
    assert (never.pair, never.came_to, never.played) == (None, "one world", 5)
    # In the duel's own world it has to leave more, or nothing is looked for.
    assert checked(in_worlds({0}, apart), worlds=4, apart=4).came_to == "alike"


def test_a_pair_the_value_speaks_against_is_not_taught():
    left = {5: {"table"}, 2: {"table", "card"}, 7: {"other"}}
    ends = lambda answer, _: left[answer]
    # A card kept that is worth more gone, in one world out of three and then in two.
    once = checked(ends, lambda answer, world: 0.2 if answer == 5 and world == 1 else 0.1)
    assert once.came_to == "behind"
    assert checked(ends, lambda answer, _: 0.3 if answer == 2 else 0.1).came_to == "sure"
    # Where a play has no value, the others tell.
    known = checked(ends, lambda answer, world: None if world else 0.3 if answer == 2 else 0.1)
    assert known.came_to == "sure"


def test_a_pair_the_network_is_settled_on_is_not_played_again():
    left = {5: {"table", "card"}, 2: {"table"}, 7: {"other"}}
    assert checked(lambda answer, _: left[answer]).came_to == "settled"
    near = checked(lambda answer, _: left[answer], chances=(-0.7, -0.9, -4.0))
    assert (near.pair, near.came_to) == ((5, 2), "sure")
    none = checked(lambda answer, _: {answer})
    assert (none.came_to, none.played) == ("alike", 3)


def test_the_term_moves_the_two_answers_apart_and_no_other():
    logits = torch.tensor(
        [[1.0, 0.0, 2.0, -math.inf], [0.0, 3.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    term, told = tidy.tidy_term(logits, [{"tidied": (1, 2)}, {}], 2.0)
    assert float(term.detach()) == pytest.approx(math.log(1.0 + math.exp(1.0)))
    assert told["tidy_pairs"] == 1.0
    assert float(told["tidy_chance"]) == pytest.approx(1.0 / (1.0 + math.exp(1.0)))
    term.backward()
    push = 0.5 * (1.0 - 1.0 / (1.0 + math.exp(1.0)))
    assert logits.grad[0].tolist() == pytest.approx([0.0, -push, push, 0.0])
    assert logits.grad[1].tolist() == [0.0] * 4
    assert tidy.tidy_term(logits, [{}, {}], 2.0) is None


def test_checks_are_made_in_duels_in_flight_by_the_networks_seated():
    flight = {"duels": 4, "duels_in_flight": 8, "pool_slots": 16}
    assert TrainerConfig(**flight, tidy_share=0.1).tidy_share == 0.1
    for wrong in (
        {"tidy_share": 0.1},
        {**flight, "tidy_share": 1.5},
        {**flight, "tidy_share": 0.1, "tidy_most": 1},
        {**flight, "tidy_share": 0.1, "tidy_worlds": 2, "tidy_apart": 3},
        {**flight, "tidy_picks": 0.1},
        {**flight, "tidy_share": 0.1, "tidy_picks": 1.5},
        {**flight, "tidy_share": 0.1, "branch_share": 0.1},
        {**flight, "tidy_share": 0.1, "floor": 0.1},
    ):
        with pytest.raises(ValueError):
            TrainerConfig(**wrong)


@pytest.fixture(scope="module")
def models():
    """A network by each view a run is made with: a pilot's, and gen 3's, whose arrays name an
    answer's card by its row among the decision's."""
    torch.set_num_threads(2)
    from ygo_training.model import PolicyValueNet

    made = {}
    for view in ("shown", "full"):
        torch.manual_seed(45)
        made[view] = PolicyValueNet(seat_view=view).eval()
    return made


@pytest.fixture(scope="module")
def model(models):
    return models["shown"]


def streamed(
    model, updates: int, share: float, keep=None, picks: float = 0.0
) -> tuple[list[dict], list[dict]]:
    """The duels a stream of two rollouts in flight hands over in ``updates`` updates, at a
    ``share`` of decisions checked and one of ``picks``; and what it told."""
    from ygo_training.pool import SHOWN, DuelPool, Stream

    def block(index: int) -> tuple[list[dict], int]:
        """A rollout of six duels the learner plays against itself."""
        seed = (70 + index) * 1024
        opponents = [OPPONENTS[(game + index) % 6] for game in range(GAMES)]
        return rollout_games(seed, 2, opponents, others=["self"] * GAMES), seed

    handed, told = [], []
    with DuelPool(ROOT, threads=2, slots=6, groups=2) as pool:
        stream = Stream(
            pool,
            "cpu",
            learner="blackwing",
            limit=4096,
            temperature=1.0,
            tidy_share=share,
            tidy_worlds=2,
            tidy_picks=picks,
            seat=SHOWN[model.seat_view],
        )
        for index in range(updates):
            trajectories, asked = stream.play(model, block, index, 1, GAMES)
            handed.extend(trajectories)
            told.append(asked)
            if keep is not None:
                keep(pool, trajectories)
            stream.trained()
    return handed, told


def test_a_pick_is_checked_where_every_card_it_offers_is_seen():
    arrays = {
        "action_mask": np.array([[1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 0, 0]]),
        # Two cards and the end of the choosing, which has none; then two with one unseen, two
        # beside an answer not offered, and no card at all.
        "action_kind": np.array([[21, 21, 22], [21, 21, 22], [21, 21, 21], [22, 0, 0]]),
        "action_card": np.array([[5, 6, 0], [5, 0, 0], [5, 6, 0], [0, 0, 0]]),
    }
    assert [tidy.pick_seen(arrays, row) for row in range(4)] == [True, False, True, False]
    # The same four named by their rows among the decision's cards, from 1.
    del arrays["action_card"]
    arrays["action_place"] = np.array([[2, 3, 0], [2, 1, 0], [3, 2, 0], [0, 0, 0]])
    arrays["state_card"] = np.array([[0, 5, 6], [0, 5, 6], [0, 6, 5], [5, 6, 0]])
    assert [tidy.pick_seen(arrays, row) for row in range(4)] == [True, False, True, False]


@pytest.mark.integration
@built
@pytest.mark.parametrize(
    ("view", "share", "picks"),
    [("shown", 0.4, 0.0), ("shown", 0.01, 1.0), ("full", 0.4, 0.0), ("full", 0.01, 1.0)],
)
def test_a_duel_whose_decisions_are_checked_plays_as_it_would_have(models, view, share, picks):
    model = models[view]
    plain, _ = streamed(model, 2, 0.0)
    checked_, told = streamed(model, 2, share, picks=picks)

    def game_of(trajectory):
        return int(trajectory["episode_index"]), str(trajectory["opponent_deck"])

    def played(trajectory):
        steps = trajectory["steps"]
        return (
            trajectory["winner"],
            trajectory["turns"],
            tuple((step["chosen"], step["player"], step["transaction"]) for step in steps),
        )

    alone = {game_of(trajectory): played(trajectory) for trajectory in plain}
    both = [(played(t), alone[game_of(t)]) for t in checked_ if game_of(t) in alone]
    assert len(both) >= GAMES
    assert sum(ours != theirs for ours, theirs in both) <= 1

    def total(name: str) -> float:
        return sum(asked.get(f"tidy_{name}", 0.0) for asked in told)

    ways = ("alike", "settled", "one_world", "behind", "sure")
    # Every check came to something, but those still under way.
    assert 20 < sum(total(way) for way in ways) <= total("checked")
    # A play stops before its turn's end only where the engine cannot deal its other world.
    assert 0 <= total("stopped") <= 0.02 * total("plays")
    steps = [step for trajectory in checked_ for step in trajectory["steps"]]
    sure = [step for step in steps if "tidied" in step]
    assert 0 < len(sure) <= total("sure")
    names = KIND_NAMES | ({"SelectCards"} if picks else set())
    assert {step["prompt_type"] for step in sure} <= names
    assert (total("checked_picks") > 20) == bool(picks)
    assert all(len(set(step["tidied"])) == 2 for step in sure)


@pytest.mark.integration
@built
def test_a_watched_play_tells_how_its_turn_ended_once_and_the_same_play_ends_the_same():
    from ygo_training.pool import DuelPool

    seat = {"control": "caller", "alone": True}
    with DuelPool(ROOT, threads=1, slots=1) as pool:
        duel = pool.submit([{"seed": 11, "decks": ["blackwing", "monarch"], "seats": [seat, seat]}])
        round_ = pool.step()
        ends: list[bytes] = []
        # Its first decision, played on three times by the first answer offered at each.
        pool.save(duel)
        pool.watch(duel)
        for _ in range(3):
            seen = 0
            while True:
                round_ = pool.step([0] * len(round_))
                seen += len(round_.ends)
                ends.extend(round_.ends.values())
                if any(over["duel"] == duel for over in round_.finished):
                    break
            assert seen == 1
            pool.resume(duel, 0)
        assert {pool.stands(one, other, 0) for one in ends for other in ends} == {tidy.SAME}
        # What was not saved is not watched, and a duel let go on is not either.
        with pytest.raises(Exception, match="saves no decision"):
            pool.watch(duel)


@pytest.mark.integration
@built
def test_the_update_adds_the_term_to_the_policy_loss_by_its_weight(model):
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.rewards import OutcomeRewardModel

    found = {}

    def keep(pool, trajectories) -> None:
        def kept(rows: list[int]) -> dict[str, torch.Tensor]:
            return {name: torch.from_numpy(array) for name, array in pool.batch(rows).items()}

        for weight in (3.0, 0.0):
            config = TrainerConfig(
                duels=GAMES,
                duels_in_flight=2 * GAMES,
                pool_slots=16,
                tidy_share=0.4,
                tidy_weight=weight,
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
                made = optimizer.objective(samples, advantages, indices)
            found[weight] = made, optimizer._joint_groups(made.steps, indices)[1].numel()

    streamed(model, 1, 0.4, keep)
    (weighted, roots), (plain, _) = found[3.0], found[0.0]
    term, told = tidy.tidy_term(weighted.logits, weighted.steps, 1.0)
    assert told["tidy_pairs"] > 0
    parts, without = weighted.components, plain.components
    assert float(parts["tidy_term"]) == pytest.approx(3.0 * float(term) / roots, rel=1e-5)
    assert float(parts["total"] - without["total"]) == pytest.approx(
        float(parts["tidy_term"]), abs=1e-5
    )
    assert float(parts["policy"] - parts["policy_ppo"]) == pytest.approx(
        float(parts["tidy_term"]), abs=1e-5
    )

"""Turns that end on another table than the usual one, tried or paid for (`usual`, `pool.Stream`,
`train --odd-share`, `train --usual-penalty`;
experiments/2026-12-31-pushed-from-its-usual-turns.md): what an end is told by, how an unusual turn
is chosen, followed and learned from, what the learner's own turn earns, and that the duels in which
nothing is tried are those of a run without either."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ygo_training import usual
from ygo_training.config import TrainerConfig
from ygo_training.environment import library_path
from ygo_training.past_selves import START, PastSelves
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
ATTACK, DEFENSE, SET = 0x1, 0x4, 0x8


def side(life: int = 8000, hand=(), monsters=(), spells=(), gone=()) -> dict:
    """A player's side as a round tells it: the hand's codes, the field's with how each lies."""
    held = [[usual.HAND, code, [0, 0, 0, 0], []] for code in hand]
    held += [[usual.MONSTERS, code, [lies, 1800, 1000, 0], []] for code, lies in monsters]
    held += [[usual.SPELLS, code, [lies, 0, 0, 0], []] for code, lies in spells]
    return {"life": life, "held": held, "gone": [[usual.GRAVE, code] for code in gone]}


def end(own: dict, other: dict | None = None) -> bytes:
    return json.dumps({"left": [own, side() if other is None else other]}).encode()


WON = json.dumps({"over": 0}).encode()


# What an end is told by.


def test_two_ends_are_told_apart_by_the_cards_and_not_by_how_they_came_about():
    stood = usual.table_of(end(side(monsters=[(7, ATTACK)], hand=[1, 2])))
    turned = usual.table_of(end(side(monsters=[(7, DEFENSE)], hand=[2, 1])))
    assert usual.apart(stood, turned) == 0.0
    # Another card on the field, face-down where it was face-up, and one less in the hand.
    under = usual.table_of(end(side(monsters=[(7, SET)], hand=[1])))
    assert usual.apart(stood, under) == pytest.approx(2.0 + 0.1)
    assert usual.apart(under, stood) == usual.apart(stood, under)
    # Life Points, up to so many cards, and cards gone at half a card each.
    hurt = usual.table_of(end(side(monsters=[(7, ATTACK)], hand=[1, 2]), side(3000, gone=[9])))
    assert usual.apart(stood, hurt) == pytest.approx(usual.LIFE_AT_MOST + 0.5)
    won = usual.table_of(WON)
    assert usual.apart(won, stood) == usual.OVER and usual.apart(won, won) == 0.0
    assert usual.table_of(None) is None


def test_less_on_the_table_a_full_hand_and_cards_spent_are_nothing_new():
    ordinary = usual.table_of(
        end(side(hand=[1], monsters=[(7, ATTACK)], spells=[(8, SET)]), side(monsters=[(5, ATTACK)]))
    )
    rival = side(monsters=[(5, ATTACK)])
    held = usual.table_of(end(side(hand=[1, 7, 8]), rival))
    # Nor is all of the hand Set, or a monster Set and not Summoned.
    dumped = side(monsters=[(7, SET)], spells=[(8, SET), (1, SET), (2, SET), (3, SET)])
    dumped = usual.table_of(end(dumped, rival))
    spent = usual.table_of(end(side(monsters=[(7, ATTACK)], gone=[1, 8, 3, 4]), rival))
    lost = usual.table_of(end(side(life=100, monsters=[(7, DEFENSE)], spells=[(8, SET)]), rival))
    for own in (ordinary, held, dumped, spent, lost):
        assert usual.newness(own, ordinary, 0) == 0.0
    # The other player's monster turned face-up is not one gone, and theirs is not one's own.
    seen = usual.table_of(end(side(), side(monsters=[(5, SET), (6, ATTACK)])))
    assert usual.newness(seen, ordinary, 0) == 0.0


def test_new_cards_on_the_field_monsters_gone_and_damage_are_new():
    ordinary = usual.table_of(end(side(monsters=[(7, ATTACK)]), side(monsters=[(5, ATTACK)])))
    other = usual.table_of(end(side(monsters=[(9, ATTACK)]), side(monsters=[(5, ATTACK)])))
    assert usual.newness(other, ordinary, 0) == pytest.approx(1 / usual.WHOLLY)
    cleared = usual.table_of(end(side(monsters=[(7, ATTACK)]), side(life=7000)))
    assert usual.newness(cleared, ordinary, 0) == pytest.approx((1 + 0.5) / usual.WHOLLY)
    # From the other player's side the same end has nothing of theirs that is new.
    assert usual.newness(cleared, ordinary, 1) == 0.0
    # Two cards new are wholly new, and a third is no newer.
    everything = usual.table_of(end(side(monsters=[(1, ATTACK), (2, SET)], spells=[(3, ATTACK)])))
    assert usual.newness(everything, ordinary, 0) == 1.0


# Which turn is tried.


def runs(ends: list[bytes | None], values: list[float | None], points: float = 5.0) -> usual.Runs:
    turn = usual.Runs([(at, -1.0, 0) for at in range(len(ends))], 0, 77, points)
    for at, (left, value) in enumerate(zip(ends, values, strict=True)):
        assert turn.told(left, value) == (at + 1 if at + 1 < len(ends) else None)
    return turn


def test_the_turn_that_ends_least_like_the_others_is_tried_unless_it_is_far_worse():
    ordinary = end(side(monsters=[(7, ATTACK)]))
    near = end(side(monsters=[(8, ATTACK)]))
    far = end(side(monsters=[(1, ATTACK), (2, ATTACK)], spells=[(3, SET)]))
    ends = [ordinary, ordinary, near, far]
    assert runs(ends, [0.2, 0.2, 0.2, 0.2]).chosen == 3
    # Five points of winning chance are 0.1 of a value from -1 to 1.
    assert runs(ends, [0.2, 0.2, 0.2, 0.11]).chosen == 3
    short = runs(ends, [0.2, 0.2, 0.2, 0.05])
    assert (short.chosen, short.came_to) == (2, "tried")
    none = runs(ends, [0.2, 0.2, 0.0, 0.0])
    assert (none.chosen, none.came_to) == (None, "worse")
    # A turn won is as unlike the others as can be, one lost is far worse.
    assert runs([ordinary, near, WON], [0.2, 0.2, 1.0]).chosen == 2


def test_turns_alike_or_stopped_are_not_tried():
    ordinary = end(side(monsters=[(7, ATTACK)]))
    held = end(side(monsters=[(7, ATTACK)], hand=[4]))
    alike = runs([ordinary, ordinary, held], [0.0, 0.0, 0.0])
    assert (alike.chosen, alike.came_to) == (None, "alike")
    stopped = runs([None, ordinary, held], [None, 0.0, 0.0])
    assert (stopped.chosen, stopped.came_to) == (None, "stopped")
    assert runs([ordinary, None, end(side())], [0.0, None, 0.0]).chosen == 2


def test_each_run_has_draws_of_its_own_and_all_of_them_one_world():
    turn = usual.Runs([(0, 0.0, 0)] * 8, 0, 1234, 5.0)
    seeds = []
    for _ in range(8):
        seeds.append(turn.seed)
        turn.told(None, None)
    assert len({*seeds, turn.world, 1234}) == 10
    drawn = [usual.turn_drawn(root, 0.125) for root in range(20_000)]
    assert np.mean(drawn) == pytest.approx(0.125, abs=0.01)
    assert not any(usual.turn_drawn(root, 0.0) for root in range(100))


def test_a_line_is_followed_past_a_question_it_did_not_meet_and_left_at_a_command_it_cannot_give():
    question, summon, activate, attack = 5, ("summon",), ("activate",), ("attack",)
    steps = [(question, ("zone",)), (usual.MAIN, activate), (question, ("target",))]
    steps += [(usual.MAIN, summon), (usual.BATTLE, attack)]
    offers = {summon: 3, activate: 4, attack: 1, ("zone",): 0, ("target",): 2}

    def find(wanted):
        return offers.get(wanted)

    line = usual.Line(steps)
    assert line.next(question, find) == 0
    assert line.next(usual.MAIN, find) == 4
    assert line.next(6, find) is None  # a question of another kind: the network's
    # The target is not asked for: passed over at the next command.
    assert line.next(usual.MAIN, find) == 3
    assert line.next(question, find) is None and not line.left
    del offers[attack]
    assert line.next(usual.BATTLE, find) is None and line.left
    offers[attack] = 1
    assert line.next(usual.BATTLE, find) is None
    # Another command than the line's next is not one it can give.
    other = usual.Line([(usual.BATTLE, attack)])
    assert other.next(usual.MAIN, find) is None and other.left


# What is learned from it.


def step(player: int, transaction: int, value: float, **more) -> dict:
    return {
        "player": player,
        "transaction": transaction,
        "value": value,
        "chosen": 0,
        "log_prob": -1.0,
        "prompt_type": "Idle",
        "action_kind": "Pass",
        "row": 0,
        **more,
    }


def prepared(steps: list[dict], winner: int = 0) -> list:
    from ygo_training.model import PolicyValueNet
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.rewards import OutcomeRewardModel

    model = PolicyValueNet()
    config = TrainerConfig(duels=1, duel_gae_lambda=0.5)
    optimizer = PpoOptimizer(
        model, torch.optim.Adam(model.parameters()), config, OutcomeRewardModel(), "cpu"
    )
    trajectory = {
        "episode_index": 0,
        "terminal": True,
        "winner": winner,
        "learner_player": 0,
        "other": "self",
        "steps": steps,
    }
    return optimizer.prepare_samples([trajectory])[0]


def test_what_came_before_an_odd_turn_is_not_judged_by_it_and_the_value_is_not_taught_by_it():
    plain = [
        step(0, 1, 0.1),
        step(1, 2, -0.2),
        step(0, 3, 0.3),
        step(0, 3, 0.3),
        step(1, 4, -0.4),
        step(0, 5, 0.5),
        step(1, 6, -0.6),
        step(0, 7, 0.7),
    ]
    odd = [dict(one) for one in plain]
    odd[2]["odd"] = "first"
    for at in (3, 4, 5):
        odd[at]["odd"] = "on"
    ordinary, cut = prepared(plain), prepared(odd)
    # The seat's own transaction before it, and the other seat's, end at the value it began at.
    assert cut[0].advantage == pytest.approx(0.3 - 0.1)
    assert cut[1].advantage == pytest.approx(-0.3 - -0.2)
    assert cut[0].return_ == pytest.approx(0.3)
    assert ordinary[0].advantage != pytest.approx(cut[0].advantage)
    # From the odd turn on every advantage is as it was; its own returns are the value's own.
    for at in range(2, 8):
        assert cut[at].advantage == ordinary[at].advantage
    for at in (2, 3, 4, 5):
        assert cut[at].return_ == pytest.approx(plain[at]["value"])
    for at in (6, 7):
        assert cut[at].return_ == ordinary[at].return_
    # An odd turn a duel begins with cuts nothing, and one just before the end takes no result.
    first = [dict(one) for one in plain]
    first[0]["odd"] = "first"
    assert [one.advantage for one in prepared(first)] == [one.advantage for one in ordinary]
    last = [dict(one) for one in plain]
    last[7]["odd"] = "first"
    ended = prepared(last)
    assert ended[6].advantage == pytest.approx(-0.7 - -0.6)
    assert ended[5].advantage == pytest.approx(0.7 - 0.5)
    assert ended[7].advantage == ordinary[7].advantage


def test_the_runs_draw_no_answer_the_network_hardly_gives():
    scores = torch.log(torch.tensor([[0.6, 0.3995, 0.0005, 0.0], [0.25, 0.25, 0.25, 0.25]]))
    open_ = usual.likely(scores, 1.0, 0.001)
    assert torch.isfinite(open_).tolist() == [[True, True, False, False], [True] * 4]
    assert torch.equal(open_[torch.isfinite(open_)], scores[torch.isfinite(open_)])
    # At the temperature the network plays at, and its likeliest answer always.
    assert torch.isfinite(usual.likely(scores, 2.0, 0.001)).tolist()[0] == [True, True, True, False]
    assert torch.isfinite(usual.likely(scores, 1.0, 0.5)).tolist() == [
        [True, False, False, False],
        [True, False, False, False],
    ]


def test_an_odd_turn_that_loses_is_bounded_however_little_its_answer_was_given():
    from ygo_training.model import PolicyValueNet
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.rewards import OutcomeRewardModel

    # Four transactions of one decision each, the first answer of two kept with a chance of one in
    # a million where the network now gives it a half: an odd turn's and an ordinary one's.
    steps = [
        step(0, at, 0.0, log_prob=float(np.log(chance)))
        for at, chance in enumerate((1e-6, 1e-6, 0.5, 0.5), 1)
    ]
    steps[0]["odd"] = steps[2]["odd"] = "on"
    pushes = {}
    for share in (0.0, 0.1):
        config = TrainerConfig(duels=4, duels_in_flight=8, pool_slots=16, odd_share=share)
        model = PolicyValueNet()
        optimizer = PpoOptimizer(
            model, torch.optim.Adam(model.parameters()), config, OutcomeRewardModel(), "cpu"
        )
        trajectory = {
            "episode_index": 0,
            "terminal": True,
            "winner": 1,
            "learner_player": 0,
            "other": "self",
            "steps": steps,
        }
        samples = optimizer.prepare_samples([trajectory])[0]
        scores = torch.zeros(4, 2, requires_grad=True)
        optimizer.forward_steps = lambda _, chunk, scores=scores: (scores, torch.zeros(4))
        for sign in (-1.0, 1.0):
            found = optimizer.objective(samples, torch.full((4,), sign), [0, 1, 2, 3])
            (pushes[share, sign],) = torch.autograd.grad(found.components["policy"], scores)
            if share:
                assert int(found.components["floor_lost"]) == (2 if sign < 0 else 0)
                assert int(found.components["floor_dual_clipped"]) == (1 if sign < 0 else 0)
    # Without the bound the loss is that one answer's; with it the odd one's is held, and an
    # ordinary one's is as it was.
    lost, bounded = pushes[0.0, -1.0].abs().sum(-1), pushes[0.1, -1.0].abs().sum(-1)
    assert lost[0] > 1e4 and bounded[0] == 0.0
    assert torch.equal(lost[1:], bounded[1:]) and bounded[2] > 0.0
    # One that wins is learned from as ever.
    assert torch.equal(pushes[0.0, 1.0], pushes[0.1, 1.0])


def test_a_price_goes_to_the_turn_s_own_decisions_and_to_nothing_else():
    plain = [step(0, 1, 0.1), step(1, 2, -0.2), step(0, 3, 0.3), step(0, 4, 0.2), step(0, 5, 0.5)]
    priced = [dict(one) for one in plain]
    priced[2]["usual"] = priced[3]["usual"] = -0.05
    ordinary, told = prepared(plain), prepared(priced)
    for at, (without, with_) in enumerate(zip(ordinary, told, strict=True)):
        more = -0.05 if at in (2, 3) else 0.0
        assert with_.advantage == pytest.approx(without.advantage + more)
        assert with_.return_ == without.return_


def test_a_turn_that_ends_as_the_ordinary_ones_do_loses_what_a_new_one_earns():
    kept, new = end(side(monsters=[(7, ATTACK)])), end(side(monsters=[(8, ATTACK), (9, SET)]))
    plays = usual.Plays([(0, START), (1, START), (2, 500), (3, 500)], 0, 5)
    seeds = []
    for at, left in enumerate((kept, kept, kept, new)):
        assert plays.who == (START, START, 500, 500)[at]
        seeds.append(plays.seed)
        assert plays.told(left) == (at + 1 if at < 3 else None)
    assert len(set(seeds)) == 4
    # Of the twelve pairs of ordinary turns, the new one's three are wholly new and the three
    # beside it half: one card of its own that the other has not.
    among = (3 * 1.0 + 3 * 0.5) / 12
    assert plays.credit(kept) == pytest.approx(((0.0 * 3 + 0.5) / 4, among))
    assert plays.credit(new) == pytest.approx((3 * 1.0 / 4, among))
    # A turn in which the duel ends, in its own play or an ordinary one, is not priced.
    assert plays.credit(WON) is None and plays.credit(None) is None
    plays.tables[1] = usual.table_of(WON)
    assert plays.credit(kept) is None


# The network the run began from among the past selves.


def past_selves(**more) -> PastSelves:
    settings = {
        "of": 4,
        "origin": 1000,
        "every": 2000,
        "first": 2000,
        "duels": 2,
        "uniform": 0.1,
        "temperature": 1.0,
    }
    return PastSelves(ROOT, **{**settings, **more})


def test_the_network_a_run_began_from_is_met_and_its_results_kept():
    games = [{"other": "self", "learner_player": 0, "seed": at} for at in range(12)]
    plain, met = past_selves(), past_selves(start=ROOT / "a.pt", start_duels=3)
    # Before the first past self it is met alone, and the rest are as they were.
    assert plain.seated(games, 5, 10) == games
    seated = met.seated(games, 5, 10)
    assert sum(game.get("past_self") == START for game in seated) == 3
    assert all(a == b for a, b in zip(games, seated, strict=True) if b.get("past_self") is None)
    # Beside a past self each has its own duels.
    both = met.seated(games, 5, 600)
    assert sorted(game["past_self"] for game in both if "past_self" in game) == [
        0,
        0,
        0,
        2000,
        2000,
    ]
    # Its share of points moves slowly from a half, and is taken up again as it was kept.
    assert met.rate(START) == 0.5
    lost = [{"past_self": START, "terminal": True, "winner": 1, "learner_player": 0}]
    met.record(lost * 100)
    assert 0.45 < met.rate(START) < 0.48
    again = past_selves(start=ROOT / "a.pt", start_duels=3)
    again.restore(json.loads(json.dumps(met.state())))
    assert again.rate(START) == met.rate(START)


def test_the_learner_s_own_latest_past_self_plays_its_usual_turns_once_it_is_kept():
    met = past_selves(start=ROOT / "a.pt", start_duels=1)
    for update, expected in ((1, (0,)), (127, (0,)), (128, (0, 500)), (253, (0, 1000))):
        met.seated([], 1, update)
        assert met.ordinary(500) == expected
    # And the one before it is kept loaded, whose plays may be under way still.
    met.networks.update({0: "start", 500: "a", 1000: "b", 1: "old"})
    assert set(met.staying) == {0, 500, 1000}


def test_the_options_say_what_they_need():
    flight = {"duels": 4, "duels_in_flight": 8, "pool_slots": 16}
    selves = {**flight, "self_play_duels": 4, "past_selves": "runs/x", "past_self_duels": 1}
    price = {**selves, "usual_penalty": 0.2, "usual_start": "a.pt", "usual_duels": 1}
    assert TrainerConfig(**flight, odd_share=0.1).odd_runs == 8
    assert TrainerConfig(**price).usual_plays == 4
    for wrong in (
        {"odd_share": 0.1},
        {**flight, "odd_share": 1.1},
        {**flight, "odd_share": 0.1, "odd_runs": 1},
        {**flight, "odd_share": 0.1, "odd_temperature": 0.0},
        {**flight, "odd_share": 0.1, "odd_least": 1.0},
        {**flight, "odd_share": 0.1, "tidy_share": 0.1},
        {**flight, "odd_share": 0.1, "floor": 0.1},
        {**flight, "odd_share": 0.1, "critic": True},
        {**flight, "usual_start": "a.pt"},
        {**flight, "usual_penalty": 0.2, "usual_start": "a.pt"},
        {**price, "usual_start": None},
        {**price, "usual_plays": 3},
        {**price, "usual_duels": 4},
        {**price, "odd_share": 0.1},
    ):
        with pytest.raises(ValueError):
            TrainerConfig(**wrong)


# In the duels.


def block(index: int) -> tuple[list[dict], int]:
    """A rollout of six duels the learner plays against itself."""
    seed = (70 + index) * 1024
    opponents = [OPPONENTS[(game + index) % 6] for game in range(GAMES)]
    return rollout_games(seed, 2, opponents, others=["self"] * GAMES), seed


@pytest.fixture(scope="module")
def networks():
    torch.set_num_threads(2)
    from ygo_training.model import PolicyValueNet

    made = []
    for seed in (45, 46):
        torch.manual_seed(seed)
        made.append(PolicyValueNet().eval())
    return made


def streamed(networks, updates: int = 2, threads: int = 2, keep=None, **options):
    """The duels a stream of two rollouts in flight hands over in ``updates`` updates, and what it
    told; with a price, beside the second network as the one the run began from."""
    from ygo_training.pool import DuelPool, Stream

    handed, told = [], []
    selves = None
    if options.get("usual_end") is not None:
        selves = past_selves(start=ROOT / "a.pt")
        selves.networks[START] = networks[1]
    with DuelPool(ROOT, threads=threads, slots=12 // threads, groups=2) as pool:
        stream = Stream(
            pool,
            "cpu",
            learner="blackwing",
            limit=4096,
            temperature=1.0,
            past_selves=selves,
            **options,
        )
        for index in range(updates):
            trajectories, asked = stream.play(networks[0], block, index, 1, GAMES)
            handed.extend(trajectories)
            told.append(asked)
            if keep is not None:
                keep(pool, trajectories)
            stream.trained()
    return handed, told


def played(trajectory) -> tuple:
    names = ("chosen", "player", "transaction", "action_kind")
    return tuple(tuple(step[name] for name in names) for step in trajectory["steps"])


def game_of(trajectory) -> tuple:
    return int(trajectory["episode_index"]), str(trajectory["opponent_deck"])


def total(told: list[dict], name: str) -> float:
    return sum(asked.get(name, 0.0) for asked in told)


@pytest.mark.integration
@built
def test_a_duel_s_own_turn_let_go_on_watched_tells_its_end_once():
    from ygo_training.pool import DuelPool

    seat = {"control": "caller", "alone": True}
    with DuelPool(ROOT, threads=1, slots=1) as pool:
        duel = pool.submit([{"seed": 11, "decks": ["blackwing", "monarch"], "seats": [seat, seat]}])
        round_ = pool.step()
        pool.save(duel)
        pool.watch(duel)
        ends: list[bytes] = []
        while not round_.finished:
            round_ = pool.step([0] * len(round_))
            ends.extend(round_.ends.values())
        assert len(ends) == 1
        with pytest.raises(ValueError, match="save point"):
            pool.resume(duel, 0, watched=True)
        with pytest.raises(Exception, match="its own world"):
            pool.resume(duel, 0, world=5, release=True, watched=True)
        pool.resume(duel, 0, release=True, watched=True)
        round_ = pool.step()
        while True:
            ends.extend(round_.ends.values())
            if round_.finished:
                break
            round_ = pool.step([0] * len(round_))
        # Told once more, the same as the play of the same answers, and the duel is over for good.
        assert len(ends) == 2 and ends[0] == ends[1]
        assert not round_.finished[0].get("parked") and not round_.in_flight


@pytest.mark.integration
@built
def test_an_odd_turn_is_carried_through_and_every_answer_kept_with_the_network_s_own_chance(
    networks,
):
    model = networks[0]
    checked = {"steps": 0, "odd": 0}

    def keep(pool, trajectories) -> None:
        from ygo_training import apart

        steps = [one for trajectory in trajectories for one in trajectory["steps"]]
        arrays = pool.batch([one["row"] for one in steps])
        with torch.no_grad():
            logits, values = apart.answered(model, arrays, "cpu")
        chances = torch.log_softmax(logits, dim=-1)
        for at, one in enumerate(steps):
            assert one["log_prob"] == pytest.approx(float(chances[at, one["chosen"]]), abs=1e-4)
            assert one["value"] == pytest.approx(float(values[at]), abs=1e-4)
            checked["steps"] += 1
            checked["odd"] += "odd" in one

    least = 0.05
    odd = usual.Tried(0.4, runs=4, temperature=2.0, points=100.0, least=least)
    handed, told = streamed(networks, keep=keep, odd=odd)
    assert checked["odd"] > 20 and checked["steps"] > checked["odd"]
    tried = total(told, "odd_tried")
    assert tried > 5 and total(told, "odd_turns") >= tried
    # Each first command of an odd turn is a transaction's first, its seat's, and the steps told as
    # its own go on from there; those of an odd turn are less likely than the usual one's.
    firsts = 0
    for trajectory in handed:
        steps = trajectory["steps"]
        for at, one in enumerate(steps):
            if one.get("odd") == "first":
                firsts += 1
                assert one["prompt_type"] == "Idle"
                before = [s["transaction"] for s in steps[:at] if s["player"] == one["player"]]
                assert not before or before[-1] != one["transaction"]
                assert one["log_prob"] >= np.log(least)
            elif one.get("odd") == "on":
                assert "odd" in steps[at - 1]
    assert firsts
    assert total(told, "odd_chance") < total(told, "odd_usual_chance")

    # A duel in which nothing was tried before a decision is played as in a run without; a call of
    # other decisions can move a score by its last bit, and with it a draw, in one of them.
    plain = {game_of(one): played(one) for one in streamed(networks)[0]}
    compared = other = 0
    for trajectory in handed:
        whole = plain.get(game_of(trajectory))
        if whole is None:
            continue
        at = next((at for at, one in enumerate(trajectory["steps"]) if "odd" in one), None)
        other += played(trajectory)[:at] != (whole if at is None else whole[:at])
        compared += 1
    assert compared > GAMES and other <= 1
    # And the whole is the same however the duels are shared out among threads.
    again = {game_of(one): played(one) for one in streamed(networks, threads=1, odd=odd)[0]}
    alike = [played(one) == again[game_of(one)] for one in handed if game_of(one) in again]
    assert len(alike) >= GAMES and alike.count(False) <= 1


@pytest.mark.integration
@built
def test_the_ordinary_plays_leave_the_duels_as_they_were_and_price_their_turns(networks):
    priced = usual.Priced(0.5, 0.2, plays=4, every=500)
    handed, told = streamed(networks, usual_end=priced)
    plain, _ = streamed(networks)
    ours = {game_of(one): played(one) for one in handed}
    theirs = {game_of(one): played(one) for one in plain}
    shared = ours.keys() & theirs.keys()
    assert len(shared) >= GAMES and sum(ours[game] != theirs[game] for game in shared) <= 1
    assert total(told, "usual_priced") > 5
    assert total(told, "usual_price_on") == total(told, "usual_priced")
    credits_ = [one["usual"] for each in handed for one in each["steps"] if "usual" in one]
    assert credits_ and all(-0.2 <= credit <= 0.2 for credit in credits_)
    assert any(credits_)
    # A turn's credit is one, its own seat's alone, from its first command on.
    for trajectory in handed:
        for one in trajectory["steps"]:
            assert "odd" not in one
    # With the price off nothing is earned, and the turns are told all the same.
    off, told_off = streamed(networks, usual_end=usual.Priced(0.5, 0.2, floor=0.6))
    assert total(told_off, "usual_priced") == total(told, "usual_priced")
    assert not total(told_off, "usual_price_on")
    assert not any(one.get("usual") for each in off for one in each["steps"])

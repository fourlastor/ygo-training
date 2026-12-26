"""The surest transactions thinned (`train --thin-sure`, `optimization.PpoOptimizer._thinned`):
one in so many of them trained on, each counted for as many, so that the push on every score is
in expectation what it is with all of them; the others, a rare answer among them, always."""

import math

import pytest
import torch

from tests.views import SHOWN, row, step
from ygo_training import optimization
from ygo_training.config import TrainerConfig
from ygo_training.model import PolicyValueNet
from ygo_training.optimization import PpoOptimizer, kind_entropy
from ygo_training.rewards import OutcomeRewardModel


def _optimizer(model=None, **settings) -> PpoOptimizer:
    if model is None:
        model = torch.nn.Linear(1, 1)
    optimizer = PpoOptimizer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-3),
        TrainerConfig(ppo_epochs=1, **settings),
        OutcomeRewardModel(),
        "cpu",
    )
    optimizer.kept = SHOWN
    return optimizer


def _duel(steps: list[dict]) -> dict:
    return {"terminal": True, "learner_player": 0, "winner": 0, "steps": steps}


def _steps(chances: list[float], **fields) -> list[dict]:
    """A transaction of one decision each, its answer drawn at each of ``chances``: no two shown
    the same, valued or answered alike."""
    return [
        step(
            row=row(life_points=[8000 - 400 * index, 8000]),
            log_prob=math.log(chance),
            value=(index * 7 % 10) / 10 - 0.5,
            chosen=index // 2 % 2,
            transaction=index,
            **fields,
        )
        for index, chance in enumerate(chances)
    ]


def _trained(optimizer: PpoOptimizer, steps: list[dict], epoch: int = 0):
    samples, advantages, _ = optimizer.prepare_samples([_duel(steps)])
    return samples, advantages, optimizer._thinned(samples, epoch)


def test_without_it_every_transaction_is_trained_on():
    samples, _, thinned = _trained(_optimizer(), _steps([0.999] * 8))
    assert len(samples) == 8 and thinned is None


def test_one_in_so_many_of_the_surest_is_trained_on_and_counts_for_all_of_them():
    # Every third is not sure of its answer: six of the eighteen.
    chances = [0.5 if index % 3 == 0 else 0.99 for index in range(18)]
    thinned = _trained(_optimizer(thin_sure=(0.98, 4)), _steps(chances))[2]
    unsure = {index for index in range(18) if index % 3 == 0}
    assert unsure <= set(thinned.indices) and len(thinned.indices) == 6 + 3
    assert set(thinned.counted) == set(thinned.indices) - unsure
    # Each of the three stands for four of the twelve, over the mean of the nine: 18 of 9.
    assert set(thinned.counted.values()) == {4 / (18 / 9)}
    assert thinned.once == 1 / (18 / 9)
    total = sum(thinned.counted.get(index, thinned.once) for index in thinned.indices)
    assert total == pytest.approx(len(thinned.indices))


def test_which_are_trained_on_is_drawn_afresh_and_the_same_when_played_again():
    chances = [0.99] * 60
    optimizer = _optimizer(thin_sure=(0.98, 4), seed=3)
    drawn = {}
    for update in (1, 2):
        optimizer._shuffle_update = update
        for epoch in (0, 1):
            drawn[update, epoch] = tuple(_trained(optimizer, _steps(chances), epoch)[2].indices)
    assert len(set(drawn.values())) == 4
    optimizer._shuffle_update = 1
    assert tuple(_trained(optimizer, _steps(chances), 1)[2].indices) == drawn[1, 1]


def test_a_transaction_is_as_sure_as_its_answers_together_and_goes_whole():
    # Two decisions a transaction at 0.99 each: 0.98 together, under the 0.985 asked for.
    pairs = [
        step(log_prob=math.log(chance), transaction=index // 2)
        for index, chance in enumerate([0.99, 0.99] * 4 + [0.999, 0.999] * 4)
    ]
    thinned = _trained(_optimizer(thin_sure=(0.985, 4)), pairs)[2]
    assert set(range(8)) <= set(thinned.indices)
    kept = [index for index in thinned.indices if index >= 8]
    assert len(kept) == 2 and kept[0] % 2 == 0 and kept[1] == kept[0] + 1
    assert list(thinned.counted) == [kept[0]]


@pytest.mark.parametrize("field", ["branch", "floor_weight"])
def test_a_branched_decision_or_a_forced_answer_is_never_thinned(field):
    steps = _steps([0.99] * 16)
    for index in (2, 5, 11):
        steps[index][field] = {"answers": [0], "values": [0.0], "first": 0}
    thinned = _trained(_optimizer(thin_sure=(0.98, 13)), steps)[2]
    assert {2, 5, 11} <= set(thinned.indices) and len(thinned.indices) == 4
    assert not {2, 5, 11} & set(thinned.counted)


def test_the_push_is_in_expectation_what_it_is_with_every_transaction(monkeypatch):
    """The sure ones cut into four sets that take their turn at being trained on: the mean of the
    four gradients of the policy's loss and the entropy bonus is the gradient with all of them."""
    torch.manual_seed(7)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    chances = [0.6 if index % 4 == 0 else 0.99 for index in range(16)]
    steps = _steps(chances)
    turn = {"at": 0}

    class Turns(optimization.random.Random):
        def sample(self, population, k, *args, **kwargs):
            assert (len(population), k) == (12, 3)
            return [place for place in population if place % 4 == turn["at"]]

    def gradient(thin_sure):
        optimizer = _optimizer(model, thin_sure=thin_sure, entropy_coefficient=0.3)
        samples, advantages, thinned = _trained(optimizer, steps)
        indices = list(range(len(samples))) if thinned is None else thinned.indices
        parts = optimizer.objective(samples, advantages, indices, thinned=thinned).components
        found = torch.autograd.grad(
            parts["policy"] + parts["weighted_entropy"], list(model.parameters()), allow_unused=True
        )
        told = {name: parts[name].item() for name in ("policy", "entropy", "approximate_kl")}
        return torch.cat([part.reshape(-1) for part in found if part is not None]), told

    whole, told = gradient(None)
    monkeypatch.setattr(optimization.random, "Random", Turns)
    parts = []
    for turn["at"] in range(4):
        parts.append(gradient((0.98, 4)))
    assert not torch.allclose(parts[0][0], whole, rtol=1e-2)
    assert torch.allclose(torch.stack([part for part, _ in parts]).mean(0), whole, atol=1e-6)
    assert float(whole.abs().max()) > 1e-3
    for name, value in told.items():
        assert sum(part[name] for _, part in parts) / 4 == pytest.approx(value, abs=1e-6), name


def test_an_update_with_nothing_to_thin_is_as_it_was():
    steps = _steps([0.5, 0.6, 0.7, 0.8] * 3)
    weights = []
    for thin_sure in (None, (0.98, 4)):
        torch.manual_seed(7)
        model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
        optimizer = _optimizer(model, thin_sure=thin_sure, minibatch=4)
        metrics = optimizer.update([_duel(steps)])
        assert metrics.get("thinned_decisions", 0.0) == 0.0
        weights.append(torch.cat([value.detach().reshape(-1) for value in model.parameters()]))
    assert torch.equal(*weights)


def test_an_update_trains_on_what_is_left_and_tells_how_much_was_not(monkeypatch):
    torch.manual_seed(7)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    optimizer = _optimizer(model, thin_sure=(0.98, 8), minibatch=8)
    asked = []
    objective = optimizer.objective

    def told(samples, advantages, indices, **settings):
        asked.extend(indices)
        return objective(samples, advantages, indices, **settings)

    monkeypatch.setattr(optimizer, "objective", told)
    chances = [0.5] * 8 + [0.99] * 32
    metrics = optimizer.update([_duel(_steps(chances, prompt_type="Chain"))])
    assert len(asked) == 8 + 4 and set(range(8)) <= set(asked)
    assert (metrics["thinned_decisions"], metrics["samples"]) == (28.0, 40.0)
    assert metrics["thinned_times"] == pytest.approx(8.0)
    assert math.isfinite(metrics["duel_total"]) and metrics["ppo_optimizer_steps"] == 2.0


def test_the_entropy_told_by_kind_counts_each_as_the_loss_does():
    steps = [
        {"_transaction_key": index, "prompt_type": kind}
        for index, kind in enumerate(["Chain", "Chain", "Idle"])
    ]
    logits = torch.tensor([[0.0, 0.0], [9.0, 0.0], [1.0, 0.0]])
    each = [float(torch.distributions.Categorical(logits=scores).entropy()) for scores in logits]
    told = kind_entropy(steps, logits, 1.0, [0.5, 2.0, 0.5])
    assert float(told["chain"][0]) == pytest.approx(0.5 * each[0] + 2.0 * each[1])
    assert told["chain"][1] == 2.5 and told["idle"][1] == 0.5
    plain = kind_entropy(steps, logits, 1.0)
    assert float(plain["chain"][0]) == pytest.approx(each[0] + each[1])
    assert plain["chain"][1] == 2


def test_beside_it_a_rare_answer_counts_over_the_same_mean():
    """`--rare-weight` counts a push over the mean of the minibatch's: one that stands for
    others counts as many times in that mean."""
    from ygo_training.ppo import PpoConfig, joint_ppo_loss_components

    scores = torch.tensor([[0.0, 0.0], [math.log(0.99 / 0.01), 0.0]])
    chosen = torch.tensor([0, 0])
    old = torch.distributions.Categorical(logits=scores).log_prob(chosen)

    def mean(rows, counted):
        rows = torch.tensor(rows)
        groups = torch.arange(len(rows))
        return float(
            joint_ppo_loss_components(
                scores[rows],
                chosen[rows],
                old[rows],
                groups,
                groups,
                torch.ones(len(rows)),
                torch.zeros(len(rows)),
                torch.zeros(len(rows)),
                PpoConfig(rare_weight=10.0),
                counted=None if counted is None else torch.tensor(counted),
            )["rare_mean"]
        )

    # One decision drawn at a half and four sure ones, all of them or one standing for the four.
    assert mean([0, 1], [0.4, 1.6]) == pytest.approx(mean([0, 1, 1, 1, 1], None))


@pytest.mark.parametrize("given", [(0.0, 4), (1.0, 4), (0.98, 1)])
def test_a_chance_or_a_share_that_thins_nothing_is_refused(given):
    with pytest.raises(ValueError, match="thin_sure"):
        TrainerConfig(thin_sure=given)


def test_training_is_told_what_to_thin():
    from tests.test_cli import parser
    from ygo_training.__main__ import trainer_config

    args = parser().parse_args(["train", "--thin-sure", "0.98", "8"])
    assert trainer_config(args).thin_sure == (0.98, 8)
    assert trainer_config(parser().parse_args(["train"])).thin_sure is None

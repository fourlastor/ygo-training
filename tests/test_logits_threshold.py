"""ACH's threshold in the joint PPO loss (`ppo.joint_ppo_loss_components`, `train
--logits-threshold`; experiments/2026-12-12-sureness-dials-from-nothing.md): a decision whose
answer already scores the threshold above the mean of its legal answers is not pushed higher
where its transaction won, nor one as far below pushed lower where it lost."""

import math

import pytest

GONE = float("-inf")


def _loss(logits, actions, groups, advantages, threshold, old=None):
    """The joint loss's components and the gradient of its policy term on the scores, for
    decisions of the given ``logits`` and ``actions``, each of the transaction ``groups``
    names; nothing but the policy's term counted. The old chances are the scores' own (ratios
    of one) unless ``old`` gives them."""
    import torch

    from ygo_training.ppo import PpoConfig, joint_ppo_loss_components

    scores = torch.tensor(logits, requires_grad=True)
    chosen = torch.tensor(actions)
    if old is None:
        old = torch.distributions.Categorical(logits=scores.detach()).log_prob(chosen)
    else:
        old = torch.tensor(old)
    count = max(groups) + 1
    components = joint_ppo_loss_components(
        scores,
        chosen,
        old,
        torch.tensor(groups),
        torch.tensor([groups.index(group) for group in range(count)]),
        torch.tensor(advantages),
        torch.zeros(count),
        torch.zeros(len(groups)),
        PpoConfig(entropy_coefficient=0.0, value_coefficient=0.0, logits_threshold=threshold),
    )
    components["policy"].backward()
    return components, scores.grad


def test_without_a_threshold_nothing_is_held_and_the_loss_is_as_it_was():
    import torch

    logits = [[4.0, 0.0], [1.0, 0.0, GONE]]
    logits = [row + [GONE] * (3 - len(row)) for row in logits]
    plain, plain_grad = _loss(logits, [0, 1], [0, 1], [1.0, -1.0], None)
    assert "logits_held" not in plain and "logits_held_count" not in plain
    # A threshold no score reaches holds nothing and changes nothing.
    far, far_grad = _loss(logits, [0, 1], [0, 1], [1.0, -1.0], 1e9)
    assert far["logits_held_count"].item() == 0
    assert torch.equal(far["policy"], plain["policy"])
    assert torch.equal(far_grad, plain_grad)


@pytest.mark.parametrize(
    ("action", "advantage", "threshold", "held"),
    [
        # The answer scoring 4 against 0: 2 over the mean of the two.
        (0, 1.0, 2.0, True),  # won, at the threshold: not pushed higher
        (0, 1.0, 2.5, False),  # won, under it: pushed
        (0, -1.0, 2.0, False),  # lost: pushed lower, wherever it lies
        (1, -1.0, 2.0, True),  # the other, 2 under the mean, lost: not pushed lower
        (1, -1.0, 2.5, False),  # lost, not that far under: pushed
        (1, 1.0, 2.0, False),  # won: pushed higher, wherever it lies
        (0, 0.0, 2.0, True),  # an advantage of zero counts as won, as ACH counts it
    ],
)
def test_a_decision_is_held_where_ach_holds_it(action, advantage, threshold, held):
    import torch

    told, grad = _loss([[4.0, 0.0]], [action], [0], [advantage], threshold)
    assert told["logits_held"].tolist() == [held]
    assert told["logits_held_count"].item() == int(held)
    if held or advantage == 0.0:
        assert torch.count_nonzero(grad).item() == 0
    else:
        plain, plain_grad = _loss([[4.0, 0.0]], [action], [0], [advantage], None)
        assert torch.equal(grad, plain_grad)


def test_the_places_with_no_answer_are_not_in_the_mean():
    # Legal scores 4 and 0, their mean 2: the first is 2 over it, under a threshold of 3.
    # Counted as zeros, the two places with no answer would make it 3 over a mean of 1.
    told, grad = _loss([[4.0, 0.0, GONE, GONE]], [0], [0], [1.0], 3.0)
    assert told["logits_held_count"].item() == 0
    assert grad[0, 0].item() < 0.0


def test_in_a_transaction_only_the_held_decision_loses_its_push():
    import torch

    # One transaction of two decisions, which won: the first's answer 3 over its mean, the
    # second's 0.5. A threshold of 3 holds the first only. Its ratio stays in the joint one.
    logits = [[6.0, 0.0], [1.0, 0.0]]
    old = [math.log(0.9), math.log(0.6)]
    told, grad = _loss(logits, [0, 0], [0, 0], [1.0], 3.0, old=old)
    plain, plain_grad = _loss(logits, [0, 0], [0, 0], [1.0], None, old=old)
    assert told["logits_held"].tolist() == [True, False]
    assert torch.count_nonzero(grad[0]).item() == 0
    assert torch.equal(grad[1], plain_grad[1])
    for name in ("policy", "approximate_kl", "clip_fraction", "total"):
        assert torch.equal(told[name], plain[name]), name


def test_a_decision_always_won_stops_at_twice_the_threshold():
    import torch

    from ygo_training.ppo import PpoConfig, joint_ppo_loss_components

    def gap_after(threshold, steps=3000, rate=0.5):
        scores = torch.zeros(1, 2, requires_grad=True)
        for _ in range(steps):
            chosen = torch.zeros(1, dtype=torch.long)
            old = torch.distributions.Categorical(logits=scores.detach()).log_prob(chosen)
            components = joint_ppo_loss_components(
                scores,
                chosen,
                old,
                torch.zeros(1, dtype=torch.long),
                torch.zeros(1, dtype=torch.long),
                torch.ones(1),
                torch.zeros(1),
                torch.zeros(1),
                PpoConfig(
                    entropy_coefficient=0.0, value_coefficient=0.0, logits_threshold=threshold
                ),
            )
            scores.grad = None
            components["policy"].backward()
            with torch.no_grad():
                scores -= rate * scores.grad
        return float((scores[0, 0] - scores[0, 1]).detach())

    # Two answers: the first 2 over the mean is 4 over the other, where it stops.
    held = gap_after(2.0)
    assert 4.0 <= held < 4.05
    # Unheld, the always-won answer goes on drawing away.
    assert gap_after(None) > 6.0


def test_the_held_decisions_by_kind_are_each_transactions_first():
    import torch

    from ygo_training.optimization import kind_held

    steps = [
        {"_transaction_key": "a", "prompt_type": "Idle"},
        {"_transaction_key": "a", "prompt_type": "SelectCards"},
        {"_transaction_key": "b", "prompt_type": "Chain"},
        {"_transaction_key": "c", "prompt_type": "Chain"},
        {"_transaction_key": "d", "prompt_type": "Position"},
    ]
    told = kind_held(steps, torch.tensor([False, True, True, False, True]))
    assert set(told) == {"idle", "chain"}
    assert told["idle"][0].item() == 0 and told["idle"][1] == 1
    assert told["chain"][0].item() == 1 and told["chain"][1] == 2


def test_an_update_tells_what_the_threshold_held(monkeypatch):
    import torch

    from tests.views import SHOWN, step
    from ygo_training.config import TrainerConfig
    from ygo_training.model import PolicyValueNet
    from ygo_training.optimization import PpoOptimizer
    from ygo_training.rewards import OutcomeRewardModel

    def update(threshold, above=None):
        """An update's metrics, where ``above`` puts every decision's answer 5 above the mean
        of its two answers' scores, or 5 under it where it is False."""
        torch.manual_seed(0)
        model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
        optimizer = PpoOptimizer(
            model,
            torch.optim.Adam(model.parameters(), lr=1e-3),
            TrainerConfig(ppo_epochs=1, minibatch=64, logits_threshold=threshold),
            OutcomeRewardModel(),
            "cpu",
        )
        optimizer.kept = SHOWN
        if above is not None:
            attached = next(model.parameters()).sum() * 0.0

            def forward_steps(_model, chunk):
                rows = [
                    [10.0, 0.0] if (int(step["chosen"]) == 0) == above else [0.0, 10.0]
                    for step in chunk
                ]
                return torch.tensor(rows) + attached, torch.zeros(len(chunk)) + attached

            monkeypatch.setattr(optimizer, "forward_steps", forward_steps)
        kinds = [("Idle", "Activate"), ("Chain", "Pass"), ("YesNo", "Yes"), ("Battle", "Attack")]
        # Values the rollout told of, some over the win and some under: transactions whose
        # advantages lie on both sides of their mean.
        steps = [
            step(
                chosen=index % 2,
                prompt_type=prompt,
                action_kind=answer,
                value=(-0.9, 0.9, 0.2, -0.4, 0.7, -0.6, 0.0, 0.95)[index],
            )
            for index, (prompt, answer) in enumerate(kinds * 2)
        ]
        game = {"terminal": True, "learner_player": 0, "winner": 0, "steps": steps}
        return optimizer.update([game])

    names = ("idle", "battle", "chain", "yes_no")
    plain = update(None)
    assert "logits_held" not in plain
    assert not any(f"kind_{name}_held" in plain for name in names)
    # Every answer far above its mean: held where its transaction won; far under it, where it
    # lost. Each transaction did one or the other.
    over, under = update(1.0, above=True), update(1.0, above=False)
    assert 0.0 < over["logits_held"] < 1.0
    assert over["logits_held"] + under["logits_held"] == pytest.approx(1.0)
    for name in names:
        assert over[f"kind_{name}_held"] + under[f"kind_{name}_held"] == pytest.approx(1.0)
    # A threshold no score reaches holds none.
    for above in (True, False):
        none = update(1e9, above=above)
        assert none["logits_held"] == 0.0
        assert all(none[f"kind_{name}_held"] == 0.0 for name in names)


def test_the_threshold_is_positive_where_given_and_train_takes_it():
    from tests.test_cli import parser
    from ygo_training.config import TrainerConfig

    assert TrainerConfig().logits_threshold is None
    assert TrainerConfig(logits_threshold=5.0).logits_threshold == 5.0
    for wrong in (0.0, -1.0):
        with pytest.raises(ValueError, match="logits_threshold"):
            TrainerConfig(logits_threshold=wrong)
    assert parser().parse_args(["train"]).logits_threshold is None
    assert parser().parse_args(["train", "--logits-threshold", "5"]).logits_threshold == 5.0

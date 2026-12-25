"""An answer's push counted by one over the chance it was drawn at (`train --rare-weight`,
`ppo.joint_ppo_loss_components`): what a rarely drawn answer earns moves it as fast as
another's, the loss's own numbers stay, and the chances rest where they did."""

import math

import pytest

GONE = float("-inf")


def _components(scores, chosen, groups, advantages, most, entropy=0.0, old=None):
    import torch

    from ygo_training.ppo import PpoConfig, joint_ppo_loss_components

    if old is None:
        old = torch.distributions.Categorical(logits=scores.detach()).log_prob(chosen)
    count = int(groups.max()) + 1
    # Each transaction's first decision: they come in order.
    roots = torch.searchsorted(groups, torch.arange(count))
    return joint_ppo_loss_components(
        scores,
        chosen,
        old,
        groups,
        roots,
        advantages,
        torch.zeros(count),
        torch.zeros(len(groups)),
        PpoConfig(entropy_coefficient=entropy, value_coefficient=0.0, rare_weight=most),
    )


def _grad(logits, actions, groups, advantages, most, entropy=0.0, old=None):
    import torch

    scores = torch.tensor(logits, requires_grad=True)
    components = _components(
        scores,
        torch.tensor(actions),
        torch.tensor(groups),
        torch.tensor(advantages),
        most,
        entropy,
        None if old is None else torch.tensor(old),
    )
    components["total"].backward()
    return components, scores.grad


def test_each_push_counts_one_over_its_chance_and_the_loss_is_as_it_was():
    import torch

    # Two decisions of two transactions, their answers drawn at 0.8 and 0.05.
    logits = [[math.log(0.8), math.log(0.2)], [math.log(0.95), math.log(0.05)]]
    plain, plain_grad = _grad(logits, [0, 1], [0, 1], [1.0, -2.0], None)
    told, grad = _grad(logits, [0, 1], [0, 1], [1.0, -2.0], 10.0)
    assert "rare_mean" not in plain
    # One over 0.8 and, of one over 0.05, the ten it may count at most.
    mean = (1.25 + 10.0) / 2
    assert told["rare_mean"].item() == pytest.approx(mean)
    assert torch.allclose(grad[0], plain_grad[0] * 1.25 / mean)
    assert torch.allclose(grad[1], plain_grad[1] * 10.0 / mean)
    for name in ("policy", "approximate_kl", "clip_fraction", "entropy", "total"):
        assert torch.equal(told[name], plain[name]), name


def test_the_decisions_of_a_transaction_count_each_by_its_own_chance():
    import torch

    logits = [[math.log(0.5), math.log(0.5)], [math.log(0.75), math.log(0.25)]]
    old = [math.log(0.4), math.log(0.2)]
    plain, plain_grad = _grad(logits, [0, 1], [0, 0], [1.0], None, old=old)
    told, grad = _grad(logits, [0, 1], [0, 0], [1.0], 100.0, old=old)
    # By the chances they were drawn at, not the network's now; one ratio for both, as it was.
    assert torch.allclose(grad[0], plain_grad[0] * 2.5 / 3.75)
    assert torch.allclose(grad[1], plain_grad[1] * 5.0 / 3.75)
    assert torch.equal(told["policy"], plain["policy"])


def test_counted_once_at_most_every_push_is_as_it_was():
    import torch

    logits = [[2.0, 0.0, -1.0], [0.5, 0.0, GONE]]
    plain, plain_grad = _grad(logits, [0, 1], [0, 1], [1.0, -1.0], None, entropy=0.3)
    told, grad = _grad(logits, [0, 1], [0, 1], [1.0, -1.0], 1.0, entropy=0.3)
    assert torch.allclose(grad, plain_grad, atol=1e-6)
    assert torch.isfinite(grad).all() and grad[1, 2].item() == 0.0
    assert torch.equal(told["entropy"], plain["entropy"])


def _played(most, steps, start, worth, bonus, rate=0.2, draws=1000):
    """The chances of one decision's answers after ``steps`` of the loss on as many draws of
    each as its chance gives, each answer's advantage its worth less what the draws earn."""
    import torch

    scores = torch.tensor([start], requires_grad=True)
    worths = torch.tensor(worth)
    for _ in range(steps):
        chances = torch.softmax(scores.detach()[0], 0)
        surprise = bonus * -torch.log(chances)
        # The value a critic would hold: what the draws earn, the bonus with it.
        value = (chances * (worths + surprise)).sum() - bonus * (chances * -chances.log()).sum()
        counts = (chances * draws).round().long().clamp_min(1)
        chosen = torch.repeat_interleave(torch.arange(len(worth)), counts)
        components = _components(
            scores.expand(len(chosen), -1),
            chosen,
            torch.arange(len(chosen)),
            worths[chosen] - value,
            most,
            bonus,
        )
        scores.grad = None
        components["total"].backward()
        with torch.no_grad():
            scores -= rate * scores.grad
    return torch.softmax(scores.detach()[0], 0)


def test_the_chances_rest_where_they_did_and_a_rare_answer_is_there_sooner():
    import torch

    worth, bonus = [1.0, 0.6, 0.0], 0.4
    rest = torch.softmax(torch.tensor(worth) / bonus, 0)
    even = [0.0, 0.0, 0.0]
    for most in (None, 10.0):
        assert torch.allclose(_played(most, 1500, even, worth, bonus), rest, atol=0.02), most
    # Its best answer begun at a chance of 0.02: counted by its chance it is found sooner.
    rare = [math.log(0.02), math.log(0.9), math.log(0.08)]
    assert _played(10.0, 40, rare, worth, bonus)[0] > 1.5 * _played(None, 40, rare, worth, bonus)[0]


def test_it_counts_more_than_once_at_most_or_is_none():
    from ygo_training.config import TrainerConfig

    assert TrainerConfig().rare_weight is None
    assert TrainerConfig(rare_weight=10.0).rare_weight == 10.0
    for most in (0.0, 1.0, math.inf):
        with pytest.raises(ValueError, match="rare_weight"):
            TrainerConfig(rare_weight=most)

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

# How far a forced transaction whose advantage is under zero may be pushed: its clipped
# objective is bounded by this many times its advantage, a dual clip (Ye et al. 2020,
# https://arxiv.org/abs/1912.09729; experiments/2026-12-03-floor-by-chance.md).
DUAL_CLIP = 3.0


@dataclass
class PpoConfig:
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    rollout_temperature: float = 1.0
    # ACH's threshold (`joint_ppo_loss_components`): None holds no decision.
    logits_threshold: float | None = None
    # How many times as much a rarely drawn answer may count (`joint_ppo_loss_components`): None
    # counts every one as it was drawn.
    rare_weight: float | None = None


def generalized_advantage(
    rewards: Tensor, values: Tensor, dones: Tensor, gamma: float = 1.0, gae_lambda: float = 1.0
) -> tuple[Tensor, Tensor]:
    advantages = torch.zeros_like(rewards)
    accumulator = torch.zeros((), device=rewards.device)
    for i in range(len(rewards) - 1, -1, -1):
        next_value = values[i + 1] if i + 1 < len(values) else torch.zeros((), device=values.device)
        delta = rewards[i] + gamma * next_value * (1 - dones[i]) - values[i]
        accumulator = delta + gamma * gae_lambda * (1 - dones[i]) * accumulator
        advantages[i] = accumulator
    return advantages, advantages + values


def transaction_advantages(
    rewards: list[float],
    values: list[float],
    dones: list[float],
    gamma: float = 1.0,
    gae_lambda: float = 1.0,
) -> tuple[list[float], list[float]]:
    """What :func:`generalized_advantage` gives for the same numbers, worked
    out on the processor one 32-bit number at a time.

    The tensors' loop makes a dozen small operations for every transaction.
    On a graphics card each of them is started and waited for, and every
    result read back is one more wait: seconds an update, for arithmetic a
    processor does in milliseconds.  Every operation here is the one the
    tensors make, on the same 32-bit numbers and in the same order, so the
    results are theirs to the last bit; a test holds the two together.
    """
    single = np.float32
    count = len(rewards)
    reward = [single(value) for value in rewards]
    value = [single(entry) for entry in values]
    going_on = [single(1) - single(done) for done in dones]
    discount, decay, zero = single(gamma), single(gamma * gae_lambda), single(0)
    advantages = [zero] * count
    accumulator = zero
    for i in range(count - 1, -1, -1):
        next_value = value[i + 1] if i + 1 < count else zero
        delta = reward[i] + discount * next_value * going_on[i] - value[i]
        accumulator = delta + decay * going_on[i] * accumulator
        advantages[i] = accumulator
    return (
        [float(advantage) for advantage in advantages],
        [float(advantage + entry) for advantage, entry in zip(advantages, value, strict=True)],
    )


def transaction_upgo_advantages(
    advantages: list[float],
    rewards: list[float],
    values: list[float],
    dones: list[float],
    gamma: float = 1.0,
) -> list[float]:
    """The advantages of :func:`transaction_advantages` with UPGO added, as
    ygo-agent's trainer adds it (`truncated_gae` with `upgo`, read at
    `26293f8`): to each transaction's advantage, its UPGO return less the
    head's estimate there.

    The UPGO return follows the seat's return on through the transaction
    after for as long as that one went at least as well as the head
    expected, its reward and the head's estimate after it at least the
    head's estimate before; where it went worse it stops and takes that
    estimate.  Theirs turns the numbers round where the other seat moves
    next; a seat's transactions here are all its own.  The same 32-bit
    numbers in the same order as theirs, and the head's target is left as
    it is, as theirs is.
    """
    single = np.float32
    count = len(rewards)
    reward = [single(value) for value in rewards]
    value = [single(entry) for entry in values]
    going_on = [single(1) - single(done) for done in dones]
    discount, zero = single(gamma), single(0)
    upgo_return = next_q = zero
    upgo = [zero] * count
    for i in range(count - 1, -1, -1):
        next_value = (value[i + 1] if i + 1 < count else zero) * going_on[i]
        step = discount * going_on[i]
        followed = upgo_return if next_q >= next_value else next_value
        upgo_return = reward[i] + step * followed
        next_q = reward[i] + step * next_value
        upgo[i] = single(advantages[i]) + (upgo_return - value[i])
    return [float(entry) for entry in upgo]


def ppo_loss(
    logits: Tensor,
    actions: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    returns: Tensor,
    values: Tensor,
    config: PpoConfig,
) -> Tensor:
    return ppo_loss_components(
        logits,
        actions,
        old_log_probs,
        advantages,
        returns,
        values,
        config,
    )["total"]


def ppo_loss_components(
    logits: Tensor,
    actions: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    returns: Tensor,
    values: Tensor,
    config: PpoConfig,
) -> dict[str, Tensor]:
    """Return the exact scalar terms used by the production PPO objective."""
    if config.rollout_temperature <= 0.0:
        raise ValueError("rollout_temperature must be positive")
    # Rollout sampling and PPO must use the same distribution.  A lower
    # temperature keeps stochastic exploration valid while making it much more
    # likely to visit the argmax branches used at deployment.
    distribution = torch.distributions.Categorical(
        logits=logits / config.rollout_temperature, validate_args=False
    )
    new_log_probs = distribution.log_prob(actions)
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    policy = -torch.minimum(
        ratio * advantages,
        ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantages,
    ).mean()
    value = torch.nn.functional.mse_loss(values, returns)
    entropy = distribution.entropy().mean()
    weighted_value = config.value_coefficient * value
    weighted_entropy = -config.entropy_coefficient * entropy
    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
    clip_fraction = ((ratio - 1.0).abs() > config.clip_epsilon).to(dtype=torch.float32).mean()
    return {
        "policy": policy,
        "value": value,
        "weighted_value": weighted_value,
        "entropy": entropy,
        "weighted_entropy": weighted_entropy,
        "approximate_kl": approximate_kl,
        "clip_fraction": clip_fraction,
        "total": policy + weighted_value + weighted_entropy,
    }


def open_still(value: float, least: float) -> float:
    """How open a duel still is where its seat puts its end at VALUE, from -1, lost, to 1, won:
    1 - VALUE², LEAST at the least (`train --decided-entropy`).

    What an answer is worth shrinks so as a duel is decided: an answer that moves the odds as
    far moves the chance of winning by 1 - VALUE² of what it does in an even duel. The entropy
    bonus does not shrink, and leaves the play of a duel all but lost, or won, near random
    (70 to 77 in a hundred for the first answer there); counted so, it asks for as much
    sureness of an answer that moves the odds as far, wherever the duel stands."""
    return max(least, 1.0 - min(1.0, value * value))


def joint_ppo_loss_components(
    logits: Tensor,
    actions: Tensor,
    old_log_probs: Tensor,
    group_ids: Tensor,
    root_positions: Tensor,
    advantages: Tensor,
    returns: Tensor,
    values: Tensor,
    config: PpoConfig,
    value_roots: Tensor | None = None,
    forced: Tensor | None = None,
    forced_weights: Tensor | None = None,
    counted: Tensor | None = None,
    openness: Tensor | None = None,
) -> dict[str, Tensor]:
    """PPO over variable-length transactions of conditional policy choices.

    ``value_roots`` names, among the transactions, those whose value the
    head is taught: all of them when left out.  Every transaction keeps its
    part in the policy's loss whatever it says.

    ``forced`` marks the transactions whose first answer a floor forced
    (`floor`), ``forced_weights`` what each is learned from where its
    advantage is under zero.  There its term is weighted so, and bounded by
    ``DUAL_CLIP`` times its advantage; every other term is as it was.  The
    components then tell how many forced transactions were under zero
    (``floor_lost``), their weights' sum (``floor_weight_sum``) and at how
    many the bound held the term (``floor_dual_clipped``).

    With ``config.logits_threshold``, ACH's threshold (Fu et al. 2022, "Actor-
    Critic Policy Optimization in a Large-Scale Imperfect-Information Game",
    https://openreview.net/forum?id=DTXZqTNV5nW; experiments/2026-12-12-
    sureness-dials-from-nothing.md): a decision whose answer's score already
    lies the threshold or more above the mean of its legal answers' scores is
    not pushed higher where its transaction's advantage is zero or more, nor
    one the threshold or more below that mean pushed lower where it is under
    zero. The gradient through its probability is stopped; its part in the
    ratio stays, so the loss's value, the clip and the KL are as they were,
    and every other decision is pushed as it was. Only the loss is held: the
    network's scores are its own. The components then tell, decision by
    decision, which were held (``logits_held``, a mask of the steps) and how
    many (``logits_held_count``).

    With ``config.rare_weight``, an answer's score is moved by what it earned
    rather than by that times how often it is drawn, as in ACH's loss and in
    NeuRD (Hennes et al. 2020, https://arxiv.org/abs/1906.00190): a decision's
    push counts one over the chance its answer was drawn at, ``rare_weight``
    at most, over the minibatch's mean of these. Its part in the ratio stays,
    so the loss's value, the clip and the KL are as they were. The entropy
    bonus's push on each answer counts the same, so the chances come to rest
    where they would have, a rare answer's sooner: at rest each answer's
    advantage is the bonus times its surprise less the decision's entropy,
    whatever either is multiplied by. The components then tell the mean
    (``rare_mean``).

    ``counted`` says how many times each transaction counts in the policy's
    loss, the entropy, the KL and the clipped fraction, one that stands for
    others left out more than once (`optimization.PpoOptimizer._thinned`):
    all of them once when left out. The value's loss counts each once
    whatever it says: what it is taught at a decision is the same however
    many like it are left out.

    ``openness`` says how much each transaction's entropy bonus counts
    (`open_still`): once for all of them when left out. Its entropy is told
    as it is, whatever its bonus counts.
    """
    if config.rollout_temperature <= 0.0:
        raise ValueError("rollout_temperature must be positive")
    # Its arguments are not checked: a check reads its answer back from the card,
    # and the step waited there for the network's answers at every minibatch
    # (2026-12-07). A score gone wrong still stops the run once the update's
    # numbers are read (`optimization.PpoOptimizer.update`).
    scores = logits / config.rollout_temperature
    distribution = torch.distributions.Categorical(logits=scores, validate_args=False)
    step_log_probs = distribution.log_prob(actions)
    held_told: dict[str, Tensor] = {}
    if config.logits_threshold is not None:
        with torch.no_grad():
            # The places with no answer score -inf (`model.PolicyValueNet`).
            legal = torch.isfinite(scores)
            mean = torch.where(legal, scores, torch.zeros_like(scores)).sum(-1) / legal.sum(
                -1
            ).clamp_min(1)
            above = scores.gather(-1, actions.unsqueeze(-1)).squeeze(-1) - mean
            held = torch.where(
                advantages[group_ids] >= 0,
                above >= config.logits_threshold,
                above <= -config.logits_threshold,
            )
        step_log_probs = torch.where(held, step_log_probs.detach(), step_log_probs)
        held_told = {"logits_held": held, "logits_held_count": held.sum()}
    step_entropy = distribution.entropy()
    rare_told: dict[str, Tensor] = {}
    if config.rare_weight is not None:
        with torch.no_grad():
            rarity = torch.exp(-old_log_probs).clamp(max=config.rare_weight)
            if counted is None:
                mean_counted = rarity.mean()
            else:
                each = counted[group_ids]
                mean_counted = (each * rarity).sum() / each.sum()
            # What each answer's draws count, times its chance: its share of the bonus's push.
            chances = (distribution.probs * config.rare_weight).clamp(max=1.0) / mean_counted
            # The places with no answer have no chance.
            surprise = torch.where(
                torch.isfinite(scores),
                distribution.logits + step_entropy.unsqueeze(-1),
                torch.zeros_like(scores),
            )
        kept = step_log_probs.detach()
        step_log_probs = kept + rarity / mean_counted * (step_log_probs - kept)
        logs = torch.where(torch.isfinite(scores), distribution.logits, torch.zeros_like(scores))
        push = -(chances * surprise * logs).sum(-1)
        step_entropy = step_entropy.detach() + (push - push.detach())
        rare_told = {"rare_mean": mean_counted}
    groups = int(root_positions.numel())
    new_joint = torch.zeros(groups, dtype=step_log_probs.dtype, device=logits.device)
    old_joint = torch.zeros_like(new_joint)
    joint_entropy = torch.zeros_like(new_joint)
    new_joint.index_add_(0, group_ids, step_log_probs)
    old_joint.index_add_(0, group_ids, old_log_probs)
    joint_entropy.index_add_(0, group_ids, step_entropy)
    log_ratio = new_joint - old_joint
    ratio = log_ratio.exp()
    surrogate = torch.minimum(
        ratio * advantages,
        ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantages,
    )
    floored: dict[str, Tensor] = {}
    if forced is not None:
        if forced_weights is None:
            raise ValueError("forced transactions need the weights of those under zero")
        losing = forced & (advantages < 0)
        bound = DUAL_CLIP * advantages
        floored = {
            "floor_lost": losing.sum(),
            "floor_weight_sum": (forced_weights * losing).sum(),
            "floor_dual_clipped": (losing & (surrogate < bound)).sum(),
        }
        surrogate = torch.where(losing, forced_weights * torch.maximum(surrogate, bound), surrogate)

    def averaged(term: Tensor) -> Tensor:
        return term.mean() if counted is None else (counted * term).mean()

    policy = -averaged(surrogate)
    if value_roots is None:
        value = torch.nn.functional.mse_loss(values[root_positions], returns)
    elif value_roots.numel():
        value = torch.nn.functional.mse_loss(
            values[root_positions][value_roots], returns[value_roots]
        )
    else:
        # None of the batch's transactions carries a target.
        value = torch.zeros((), dtype=values.dtype, device=values.device)
    entropy = averaged(joint_entropy)
    pushed = entropy if openness is None else averaged(openness * joint_entropy)
    weighted_value = config.value_coefficient * value
    weighted_entropy = -config.entropy_coefficient * pushed
    approximate_kl = averaged((ratio - 1.0) - log_ratio)
    clip_fraction = averaged(((ratio - 1.0).abs() > config.clip_epsilon).float())
    return {
        "policy": policy,
        "value": value,
        "weighted_value": weighted_value,
        "entropy": entropy,
        "weighted_entropy": weighted_entropy,
        "approximate_kl": approximate_kl,
        "clip_fraction": clip_fraction,
        "total": policy + weighted_value + weighted_entropy,
        **floored,
        **held_told,
        **rare_told,
    }

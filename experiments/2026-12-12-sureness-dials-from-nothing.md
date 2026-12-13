# Two dials of sureness from nothing: a larger entropy bonus, and ACH's threshold

**Status:** FUTURE

**Proposed:** 2026-12-12, once ygo-agent's released network was read at the same kinds of
decision, and agreed the same day: two arms of seed B's run from nothing beside
[the pass lever's](2026-12-12-pass-lever-from-nothing.md), the bonus at 0.03 and the threshold
at 5, run on the CUDA machine after the lever's arm is measured. Not waiting for seed
B's network search: they are read whatever it finds.

**Last updated:** 2026-12-13 (the arms run one after the other, both at once not fitting in the
machine's memory; designed and built before the arms ran, ygo-agent's trainer's curve read into
the Why on 2026-12-12)

The questions:
- Does a larger entropy bonus, the one at which our policy rests as ygo-agent's does, keep a
  network from nothing from growing sure at the chain windows, and what does it cost at play?
- Does ACH's threshold, which stops pushing a decision once its answer's score lies far enough
  above the others', keep it from growing sure there, at no cost at play?

## Why

- **Seed B grew sure at the chain windows.** On the fixed decisions of
  [the lineage reading](2026-12-11-lineage-sureness.md), the share of chain windows where seed B
  gives the other answers together under one in a million rose from 2% to 17% from 1,000 to
  4,000 updates, the median of their chance to 10^-3.1, while passing its first choice went
  from 82% to 84.5%: depth, not breadth (`analysis/gen-3/from-nothing/sureness/`).
- **Another recipe grows the same.** ygo-agent's released network (22,750M steps, its own
  engine wrapper, trainer and network), read on 2026-12-12 in 256 games against itself with
  our bands of the others' chance (49,715 decisions; scripts and rows in
  `analysis/gen-3/from-nothing/sureness/scripts/` and `.../ygo-agent/`): at its chain windows
  the others' chance has a median of 10^-3.8, its first choice is at 99.9% or more at 61.0% of
  them and the others under one in a million at 22.0%; over all its decisions the median is
  10^-1.8, its Main Phase 10^-1.1 and yes or no 10^-6.6. Two recipes make the same spike at
  the same windows, so the windows play their part, not our recipe alone.
- **Its trainer's settings.** By its history: advantages not normalized (off since Cleanba's
  PPO was brought in on 2024-03-27; Cleanba's own normalizes them), an entropy bonus of 0.01,
  GAE at λ 0.95 and one pass in the release's commit. It carries ACH's threshold as an option, never
  set for its runs, and the weights confirm it: 28.8% of the release's chain windows of two
  answers are more than 12 apart in score, which a threshold of 2 to 6 cannot train. Its code
  of regularized Nash dynamics is never called.
- **Its trainer's curve.** The same trainer at those settings, from scratch on the Blue-Eyes
  mirror for ten hours on the CUDA machine on 2026-10-09 (206.6 million steps, about 980,000
  games: [the record of that night](2026-10-09-ppo-with-a-head-that-predicts.md)), was read the
  same way at each of its 15 checkpoints on 2026-12-12 (`.../ygo-agent/curve-*.jsonl`). At its
  chain windows its first choice at 99.9% or more went from 12.1% of them at 1.0M steps to 68.1%
  at 5.2M, 78.8% at 41.9M and 78.9% at 206.6M; the others under one in a million from none to
  24.2%, 47.2% and 61.2%; their median from 10^-1.6 to 10^-4.2, 10^-5.6 and 10^-7.1. The spike
  comes within the first 5M steps, before the network passes the pilot (6.7M), and deepens long
  after its rate against the pilot stops rising (83 to 84% from 82.8M). The three released
  networks, of 11,300M to 22,750M steps, are looser (61.0 to 64.3%, 22.0 to 27.8%, 10^-3.8 to
  10^-4.1). At the rest the entropy arm takes, then, ygo-agent's windows grew deeper than seed
  B's at 4,000 updates (17%, 10^-3.1). A bonus bounds an answer by its gap: an answer ten points
  of winning chance under the first rests at 10^-8.7 at their bonus, as deep as their windows
  went. The entropy arm is expected to leave the windows less deep where the gaps are small, not
  to keep the spike away; the threshold bounds a decision whatever its gap.
- **Where an entropy bonus lets a policy rest.** With the bonus at c, a softmax policy's
  gradient rests where each answer's chance goes as exp(A/c), A in the units the advantages
  are in. For two answers the push on their gap z is p(1 − p)(ΔA − c z): it rests at
  z = ΔA / c, and slowly, as p(1 − p) goes to nothing. Ours are normalized within an update:
  the raw advantages' spread is about 0.31 at seed B's 4,000 updates (rewards of ±1,
  `duel_raw_advantage_std`), so our 0.01 rests as 0.0031 would on raw advantages, three times
  colder than ygo-agent's 0.01. At rest, a gap of one point of winning chance between two
  answers leaves the other at 10^-0.9 of the first in theirs and at 10^-2.8 in ours; five
  points leave it at 10^-4.3 in theirs. The bonus that rests as theirs does is 0.01 / 0.31,
  about 0.032.
- **The bonus was read only on a network already sure.** On a champion
  ([2026-12-04](2026-12-03-entropy-bonus.md)): 0.05 cost −1.27 ± 0.21 points, 0.03
  −0.00 ± 0.19 with its entropy at 0.58 against 0.34. That champion began from batch seven's
  copy, whose sureness the copies had made. The candidates list keeps it to be read again from
  nothing (`docs/gen-3-candidates.md`, 6).
- **ACH bounds the push, not the network.** ACH (Fu et al. 2022, the actor-critic of Tencent's
  Mahjong player, https://openreview.net/forum?id=DTXZqTNV5nW) gates each decision of its
  loss: no push higher on an answer whose score already lies a threshold above the mean of
  the legal answers' scores when it won, nor lower on one that far below it when it lost.
  The arm takes the gate alone: under the threshold PPO pushes as it did. With two answers a
  decision rests at a gap of at most twice the threshold: at 5, the other answer keeps at least e^-10 of the
  chance, one in 22,026, 10^-4.3. It is the bounded score the candidates list proposed on
  2026-12-12 (`C tanh(s / C)` at C = 5, the same gap of 10) moved from the network into the
  loss: the network's scores are not capped, only no longer pushed past the threshold by the
  decision itself. Pushes from other decisions through the shared network can still carry a
  score past it.

## Design

- **Two arms, seed B's run each with one change.** The run from nothing's recipe and seed B's
  start (`experiments/commands/from-nothing.sh`, seed 2016, its network, the lists, a fifth of
  the duels against past selves, PPO at 1e-4, 520 duels an update, a ring of four), as the
  pass lever's arm has it but without the lever, in training or at play, and with no chain
  window withheld:
  - **entropy**: the bonus at 0.03 rather than 0.01 (`train --entropy-coefficient 0.03`), its
    rest about ygo-agent's.
  - **ach**: ACH's threshold at 5 (`train --logits-threshold 5`), the middle of the 2 to 6 its
    option names.
- **ACH's threshold, as built** (`joint_ppo_loss_components` in `ygo_training/ppo.py`,
  `tests/test_logits_threshold.py`): a decision's answer's score at the rollouts' temperature,
  less the mean of its legal answers' scores (the places with no answer left out), at or above
  the threshold where its transaction's advantage is zero or more, or at or under its negative
  where it is under zero: its probability's gradient is stopped. Its part of the transaction's
  ratio stays, so the loss's value, PPO's clip and the approximate KL are as they were, and the
  transaction's other decisions are pushed as before. ACH's own loss has a ratio for each
  decision and its own form of the step (the score in place of the log-probability, divided by
  the old chance); the arm keeps PPO's joint surrogate and adds the threshold alone, a second
  change left aside. The share of the decisions held is logged at each update, overall
  (`logits_held`) and at the first decisions of the chain windows, the Main and Battle Phases
  and yes or no (`kind_*_held`).
- **To 4,000 updates of the learner** (2.1 million duels), its checkpoints at 500, 1,000,
  2,000 and 4,000: seed B's four points on the fixed decisions, and the lever's.
- **On the CUDA machine, one after the other** (`experiments/commands/from-nothing-dials.sh`,
  `ARMS=entropy` then `ARMS=ach`): each ring alone with the machine's 20 threads, as the pass
  lever's arm ran. Both rings at once, each with 10 threads through one MPS server as first
  planned, do not fit in the machine's 91 GB: each of the eight runs holds some 12 GB. The duels
  are the recipe's; the threads change only their pace.
- **Read at play** on the readings' suites as seed B is at each point: against batch seven,
  the pilots, the student, gen 2's champions, on the lists and against its own point before;
  the drawn answers at 4,000. No exploiters.

## Readings, fixed before it runs

1. **Sureness by kind, the chain windows first.** On the lineage reading's fixed decisions
   (the pilots' set, batch seven's beside it), at each arm's four points beside seed B's at
   the same decisions: at the chain windows, the share where the arm gives the other answers
   together under one in a million, the share where its first choice is at 99.9% or more, and
   the median of the others' chance; then the same at the Main Phase's commands, at the battle
   decisions with an attack offered and at yes or no. An arm is **less sure** at a kind where
   its share under one in a million at 4,000 updates is under seed B's by more than twice the
   difference's standard error, the game the unit; **as sure** otherwise. For the ach arm the
   chain windows of two answers are read apart: none can be pushed under 10^-4.3 there, so any
   share under one in a million is carried from other decisions; its held shares at 4,000
   updates beside them.
2. **Activations at the chain windows, by what is at hand.** On the same decisions: the share
   of chain windows each arm activates at, overall (seed B 9% at 4,000 updates, 52% at its
   start) and at the opponent's attack by card, for the free-chain cards Waboku, Call of the
   Haunted, Compulsory Evacuation Device and Book of Moon, with Swift Scarecrow and Battle
   Fader as the control, beside seed B's and the pilots' shares at the same windows. A card is
   read **nearer the pilots** in an arm where the arm's distance from the pilots' share is
   under seed B's by more than twice its standard error.
3. **At play, at 4,000 updates.** Each arm's readings beside seed B's at the same point, every
   opponent of the suites pooled and each apart. The arm **pays** where it is over seed B by
   more than twice the difference's standard error, **costs** where it is under by as much,
   and is **not told apart** otherwise. The other points are read the same way, as a curve.

## What follows

- An arm that is less sure and does not cost is a candidate for gen 3's runs from nothing,
  beside the lever's arm and the floor (`docs/gen-3-candidates.md`, 6).
- An arm less sure that costs tells that the sureness, there, is worth what it costs to keep
  away: the bonus cost a champion already sure the same way.
- Neither less sure: the spike is not the loss's push alone, and the windows themselves, the
  lever's arm's question, are what is left.

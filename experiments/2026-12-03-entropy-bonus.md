# A larger entropy bonus for a champion

**Status:** COMPLETED

**Proposed:** 2026-12-03, beside the redesigned floor
([A floor on the network's confidence, its losers counted by their chance](2026-12-03-floor-by-chance.md)),
from a study of PPO on Big 2. Agreed the same day, before it ran, to run on the development
machine's card once its twelfth round of champions ended, before the floor. Its reading was
fixed below before it ran. Read on 2026-12-04.

**Last updated:** 2026-12-04 (read: a cost at 0.05, nothing gained at 0.03; why, from the arms' own metrics)

The question:
- Over a doubling of a champion's training, does a larger entropy bonus buy more of its gain
  than the recipe's?

## Why

- **The answers the network is sure against.** The network search finds about nine points a
  game of better play for `game-0104`'s champion, as much at 15,360 updates as at 960
  ([A search with the network as its judge](2026-11-29-network-search.md)).
  - Four fifths of it lies behind answers the network gives under 5%.
  - The recipe moves an answer in proportion to its chance, so those answers are seldom
    tried and slowly learned.
- **The bonus is the recipe's own pull toward them.**
  - It has been 0.01 since September. It was lowered once, to 0.001, with no effect
    ([2026-09-28](2026-09-28-value-head-warmup.md)), and never raised.
  - It pushes an answer of chance `p` in proportion to `p log(1/p)`, so it is weak where the
    network is sure.
  - By reckoning: where an update's advantages are normalized, as ours are, the bonus
    settles an answer's chance in proportion to `exp(A / β)`, `A` its mean normalized
    advantage and `β` the bonus.
  - So an answer a twentieth of a standard deviation under the best is kept at under 1% of
    the best's chance at 0.01, and at over a third of it at 0.05.
- **A study of PPO on Big 2** (arXiv 2605.28863) normalizes its advantages within an update,
  as we do.
  - There a bonus of 0.05 beat both none and 0.10. Without a bonus its policy grew
    overconfident.
  - It ran one seed, on a laptop's budget, with four passes an update. Its direction may
    carry here; its numbers do not.
- **Against it.** The fresh agent's repair of the first floor flattened the policy, to an
  entropy of 0.55 and 0.78 against the control's 0.30. It cost points at first choice at
  every length it was measured to ([Training past the doubling](2026-12-01-fresh-agent.md)).
  - That cost was its hold's, which lifted the forced answers.
  - A larger bonus flattens the policy too, and could cost as that did. The entropy of the
    arms' duels is told for that reason.
- **Beside the floor.** If the floor runs, it is read against the same control. Then the two
  tell the floor's forcing apart from exploration in general.
- **Nothing to build.** The bonus is a flag (`train --entropy-coefficient`).

## Design

- **The champions, start, control and seed arm** are the step fork's
  ([A champion's step, forked from 960](2026-11-29-step-fork.md)).
  - The six champions are `game-0453`, `game-0180`, `game-0204`, `game-0136`, `game-0349`
    and `game-0225`. Each continues from its 960th update, checkpoint and optimizer's state,
    to 1,920.
  - Every other setting is the recipe's, its training seed the control's (2012).
  - The control gained +1.44 ± 0.19 points over its champions at 960, its doubling. The seed
    arm landed +0.13 ± 0.18 from it, so six decks tell some 0.35 to 0.4 points.
- **The arms.** A bonus of 0.03 (`entropy3`) and of 0.05 (`entropy5`), against the recipe's
  0.01.
  - `experiments/commands/step-fork.sh` runs them, `ARM=entropy3` and `ARM=entropy5`.
  - Each keeps its 1,440th update's checkpoint, as the control did.
- **Measured** as the step fork's arms were:
  - by the mean of the last six checkpoints at 1,920, 60 apart;
  - on the deck's suite against batch seven at its first choice, on the champion's own
    deals;
  - against the decks met each cluster alike, paired by opponent.

  The single checkpoint at 1,440 is measured too, the control's with them: it was kept, never
  measured. The report is `tools/confidence_floor.py report` with
  `--arms control seed entropy3 entropy5 --name entropy-report`.
- **Two machines.** The control and the seed arm ran on the CUDA machine, these arms on the
  development machine's card.
  - The two machines' measures of a checkpoint come out game for game, but for decisions the
    networks score as near as their arithmetic tells apart: one game in 10,272 for four of
    sixteen champions ([A cap on the champions' backrow](2026-11-28-backrow-cap.md)).
  - A run on another card lands as another run of the same seed would. The seed arm's
    spread is the yardstick for that.

## What is told (fixed before it runs)

For each arm, deck by deck and the six pooled:
- its gain over batch seven, and over its champion at 960, which is its doubling;
- its lead over the control, paired by opponent on the same deals, and that lead as a share
  of the control's doubling;
- its lead at the single checkpoint of 1,440;
- the entropy of its training duels' decisions and its training duels won, beside the
  control's.

## What it decides (fixed before it runs)

The floor's rules, the same:
- **Into the recipe, and worth the slope's test.** An arm is over the control at 1,920 by a
  point or more and by two standard errors, the six decks pooled. Of the two arms, the one
  that leads most. Whether its lead grows over the next doubling, to 3,840 beside the
  control, is a test of its own, agreed before it runs.
- **Not the lever.** Both arms are within half a point of the control.
- **A cost.** An arm is under the control by a point and by two standard errors.
- **Not decided.** None of these.

## Where and when

- On the development machine's card, six runs at once, one arm after the other, once the
  twelfth round of champions ends.
- Then the measures at 1,920 and at 1,440, the control's at 1,440 with them, and the report.

## Built

- `experiments/commands/step-fork.sh`: `ARM=entropy3`, `ARM=entropy5` and
  `ARM=entropy-report`.
- `tools/confidence_floor.py report`: every arm but the control and the seed is read as the
  floors are; the entropy of each arm's duels is told from its metrics; `--name` keeps the
  results apart from the floor's.
- Tested (`tests/test_confidence_floor.py`).
- Tried on the development machine's processor for 2 updates of 8 duels from
  `game-0453`'s 960th update: the run began from that checkpoint and its optimizer's state,
  at a bonus of 0.03 and the control's seed, rate and pins.

## Results (read on 2026-12-04)

The arms at 1,920, the means of their last six checkpoints, against batch seven on their
champions' deals, the decks met each cluster alike (`analysis/step-fork/entropy-report.txt`).
The six champions pooled, in points:

| Arm | Over batch seven | Over its champion at 960 | Over the control | Share of the control's doubling | Over the control at 1,440 |
|---|---|---|---|---|---|
| control (0.01) | +7.65 ± 0.23 | +1.44 ± 0.19 | | | |
| seed (0.01, seeded otherwise) | +7.77 ± 0.23 | +1.57 ± 0.19 | +0.13 ± 0.18 | +0.09 | |
| `entropy3` (0.03) | +7.64 ± 0.23 | +1.44 ± 0.20 | −0.00 ± 0.19 | −0.00 | −0.30 ± 0.19 |
| `entropy5` (0.05) | +6.37 ± 0.23 | +0.17 ± 0.21 | −1.27 ± 0.21 | −0.88 | −1.45 ± 0.21 |

Over the control, deck by deck (each about ± 0.5):

| Deck | Champion at 960 over batch seven | `entropy3` | `entropy5` |
|---|---|---|---|
| `game-0453` | +3.52 | −0.14 | −1.85 |
| `game-0180` | +4.08 | +0.32 | −0.12 |
| `game-0204` | +4.59 | −0.24 | −3.45 |
| `game-0136` | +5.40 | +0.36 | −0.33 |
| `game-0349` | +6.54 | −0.72 | −0.73 |
| `game-0225` | +13.07 | +0.40 | −1.17 |

Their training duels, from 960 to 1,920:

| Arm | Entropy of its decisions | Its duels won |
|---|---|---|
| control | 0.338 | 58.0% |
| seed | 0.336 | 58.1% |
| `entropy3` | 0.581 | 54.7% |
| `entropy5` | 0.793 | 49.7% |

- A bonus of 0.03 flattens the policy to an entropy of 0.58, against the control's 0.34, and
  gains nothing at first choice: −0.00 ± 0.19 over the control, no deck three quarters of a
  point from it. The fresh agent's milder repair of the first floor left its policy about as
  flat (0.55) and cost at first choice. This does not, so that cost was its hold's, as its
  record read ([Training past the doubling](2026-12-01-fresh-agent.md)).
- A bonus of 0.05 costs nine tenths of the doubling: −1.27 ± 0.21 over the control, behind on
  every deck, by 3.45 points on `game-0204`. The cost is there at 1,440 already
  (−1.45 ± 0.21).
- A flatter policy wins fewer of its own training duels, where its answers are drawn by
  their chance: 54.7% and 49.7% against 58.0%. At first choice, 0.03 plays as the control
  does.
- These arms ran on the development machine's card, the control on the CUDA machine. Two
  runs of the recipe land 0.13 ± 0.18 apart; the cost of 0.05 is far outside that.

### What the arms' own metrics show (read on 2026-12-04)

From each update's metrics, the six decks pooled (`runs/step-fork/ARM/DECK-clusters/metrics.jsonl`).
A chain window here is one where the learner had more than one answer.

| | control | `entropy3` | `entropy5` |
|---|---|---|---|
| Chain windows a duel | 34.5 | 25.1 | 17.3 |
| Of them, answered by an activation | 8.9% | 13.7% | 20.8% |
| Mean chance of a pass played | 0.963 | 0.920 | 0.861 |
| Mean normalized advantage of an activation | +0.060 | +0.036 | +0.022 |
| Turns a duel | 13.4 | 14.2 | 14.6 |
| Deck-outs in 520 duels, won and lost | 3.7 and 3.4 | 4.9 and 4.1 | 5.6 and 4.6 |
| Explained variance of the head | 0.77 | 0.73 | 0.70 |
| Spread of the raw advantages | 0.335 | 0.358 | 0.382 |
| KL of an update | 0.0019 | 0.0016 | 0.0015 |
| Share of the ratios clipped | 1.8% | 1.6% | 1.4% |
| Entropy, first half and second | 0.34 and 0.34 | 0.53 and 0.63 | 0.73 and 0.85 |

- **A flatter policy acts sooner.** The bonus is on the entropy of the answers. Waiting is one
  answer, and acting is one answer for each card that can act, so flattening moves chance from
  waiting to acting.
  - At chain windows the flatter arms pass less surely and activate more often.
  - At 0.05 they reach a chain window with something to activate half as often: their
    responses are spent sooner. So on every deck that meets many windows; `game-0136` meets
    about three a duel in every arm.
  - Their activations are worth less to the head.
  - This is the reverse of the patience the exploiters' play showed, traps and quick effects
    held past the first window that allows them
    ([What the exploiters found](2026-11-25-exploiters-found.md)).
- **Their duels' results are noisier.** The head explains less of them and the advantages
  spread wider. Duels last longer and end in more deck-outs.
  - Advantages are normalized in each update, so the part that tells answers apart is
    smaller.
  - The policy moved less an update: a lower KL and fewer ratios clipped.
- **Neither arm's entropy settled.** Both rose from the first half of the doubling to the
  second; the control's held. So the tie of 0.03 at 1,920 updates need not hold over a
  longer run.

## Conclusion

**A cost.** The bonus of 0.05 is under the control by more than a point and two standard
errors, by the rule fixed before it ran. The bonus of 0.03 is not told apart from it.
- A larger entropy bonus does not buy more of a champion's gain over a doubling. At 0.03
  the policy is far flatter for nothing; at 0.05 it loses most of the doubling. The study
  on Big 2 found 0.05 its best bonus; here it costs. The recipe's 0.01 stays.
- Why, from the runs' own metrics: a flatter policy spends its responses sooner, the reverse
  of the patience the exploiters found worth points, and its noisier results leave less to
  learn from in each update.
- So exploration in general, as a flatter policy, is not the lever. What remains of that
  question is the floor's: whether trying the answers the network is sure against, each
  learned from at full weight, buys what a flatter policy does not.
- **Next step.** The floor by chance is built and run, read against the same control and
  seed ([its record](2026-12-03-floor-by-chance.md)).

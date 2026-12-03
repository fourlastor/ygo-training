# A larger entropy bonus for a champion

**Status:** FUTURE

**Proposed:** 2026-12-03, beside the redesigned floor
([A floor on the network's confidence, its losers counted by their chance](2026-12-03-floor-by-chance.md)),
from a study of PPO on Big 2. Agreed the same day, before it runs, to run on the development
machine's card once its twelfth round of champions ends, before the floor. Its reading is
fixed below.

**Last updated:** 2026-12-03 (agreed)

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

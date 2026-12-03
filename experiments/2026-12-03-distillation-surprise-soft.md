# Surprise and a softened target in a student's distillation

**Status:** FUTURE

**Proposed:** 2026-12-03, as a side experiment of
[Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md),
from KataGo's methods page read that day. To be agreed before it runs.

**Last updated:** 2026-12-03 (proposed)

The question: does a student keep more of the champions' gains for its updates when its
distillation is changed in one of two ways?
- **Surprise weighting**: each decision weighs by how far the student is from its teacher
  there.
- **A softened target**: a head of its own learns a softened copy of the teacher's answers.

## Why

- **The students are still bound by their updates.** `16m` kept 0.72 of the champions'
  gains at 2,048 updates and 0.79 at 4,096, +0.44 ± 0.02 points from the one to the other.
  A loss that learns faster is a lever on every student to come.
- **Both changes touch the distillation's loss alone.**
  - At each decision of a seat held to a network, a student learns the cross-entropy of its
    answers against the scores that network gives them (`optimization.py`,
    `_teacher_cross_entropy`).
  - The record of the teachers' duels keeps those scores.
  - Each decision's divergence from its teacher is computed beside the loss already (the
    `distill_divergence` metric).
- **KataGo counts both among its larger gains in how fast its policy learns**
  (https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md).
  - **Policy Surprise Weighting**: KataGo writes a position into its training data more
    often the more the target surprised the network. Half of the weight is spread evenly,
    half in proportion to the divergence of the network's prior from the target. By its
    own account, one of the larger improvements between its runs.
  - **Auxiliary Soft Policy Target**: a second policy head learns the target raised to the
    power 1/4 and renormalized, at eight times the main target's weight. The main head is
    unchanged, and the second is not used at play. The main target barely tells the network
    how its unlikely moves compare; the softened one does. By KataGo's account it greatly
    speeds the policy's learning.
  - Most of a student's decisions teach it little, since it already answers as its teacher
    does there. Surprise weighting turns the update toward those that teach.
- **One difference.** KataGo's target comes from a search, ours from a champion network.
  The unlikely answers of a network trained by PPO may tell less than a search's visits.
- **A record is the place to compare losses.** Students taught from one record meet the
  same duels, which takes the duels' noise out of the comparison. That was one of the uses
  weighed on 2026-12-01, when the record was made.

## Design

- **The control is `16m-record`**: the 16M student taught from the 256 champions' record
  (that record's section in the active experiment), at 2,048 updates, measured as it is.
- **The arms** are that run in every way but the loss, from update 0 to 2,048: the same
  start, record, deals, seed, schedule and settings.
  - **`surprise`**: each decision's cross-entropy is weighted by `w = 0.5 + 0.5 d / d̄`.
    - `d` is the student's divergence from the network the decision is held to, taken as a
      constant.
    - `d̄` is the mean of `d` over the minibatch's decisions held to the same kind of
      network: the champions' decisions apart from the start's.
    - So each kind's weights average 1 in every minibatch. The champions' decisions and the
      rest of the pool's keep their shares of the loss.
  - **`soft`**: a second head scores the answers.
    - It has the main head's shape (`score`), reads the same state and answers, and its
      parameters come after every other.
    - Its loss is the cross-entropy of its answers against the teacher's probabilities
      raised to 1/4 and renormalized (the teacher's scores divided by 4). It weighs eight
      times the main distillation loss, summed and averaged over transactions as that one.
    - The main head and its loss are the control's. Nothing reads the second head at play.
- **Measured on a quarter of the games**, as agreed from the experiment after the 256
  students ([How small a student's measure can be](2026-12-02-student-measure-budget.md)):
  - Each of the 256 taught decks plays 4 games against each deck met, and none against
    those held out. These are the first 4 deals of the control's 16, so arm and control
    pair deal by deal.
  - The rest of the pool is measured as the control's: a deck of each cluster, 4 games
    against each deck met, the same deals.
  - The control's measure and the `before` measures (start, champions) are cut to those
    deals.
  - The duels are played in two groups, as the control's were (`--pool-groups 2`).
  - A reading the quarter leaves undecided is measured on the full sixteen games of its
    decks, and decided by the same rules.

## What is told (fixed before it runs)

For each arm at 2,048 updates:
- its lead over the control on the 256 taught decks, paired deal by deal, and by cluster
  beside;
- its lead over the control at 4,096 on the same deals: how much of the control's doubling it
  reaches in half the updates;
- the share of the champions' gains it keeps (reading 1), beside the control's on the same
  deals;
- the rest of the pool, against the start (reading 2) and against the control;
- for `surprise`, how far its weights spread: the largest in a minibatch, and the share of
  the weight on the top tenth of decisions;
- for `soft`, its own head's loss, and the main head's loss beside the control's;
- its seconds an update.

## What it decides (fixed before it runs)

- **Into the distillation's recipe.** An arm leads the control by 0.15 points or more and
  by two standard errors, the taught decks pooled, and its rest of the pool holds by
  reading 2.
  - 0.15 points is a third of `16m`'s gain from 2,048 to 4,096 updates: the worth of some
    1.3 times the updates.
  - Continuing it to 4,096 beside the control, and the two arms together, are then a test
    of their own, agreed before it runs.
- **Not the lever.** An arm is within 0.1 point of the control.
- **A cost.** An arm is under the control by 0.15 points and by two standard errors, or its
  rest of the pool slides.
- **Not decided.** None of these, on the full measure.

## Where and when

- On the CUDA machine after the record students, both arms at once.
  - Some 16 hours of updates by reckoning: the record students ran 28.7 seconds an update,
    two at once.
  - Then their measures, a quarter of the games: some 1.5 hours.
  - Or on the development machine, which holds the record too.
- The record plays again only where the engine, scripts, card data and pilots are those it
  was recorded with. A duel's digest is checked, and a mismatch stops the run.
  - So the arms run at a commit whose submodules, and whose Cargo manifest and lock in
    `crates/native`, are the record's.
- The order beside the floor and the next distillation is to be agreed.

## Built (to build, before it runs)

- The trainer gains `--distill-surprise`, and `--distill-soft-weight 8` with
  `--distill-soft-temperature 4`. All are off by default. Off, an update of the record
  student has the same loss and gradients to the last digit.
- The soft head's parameters come after every other.
  - The start's checkpoint loads into a model that has it.
  - A checkpoint with it plays as one without, its scores the same.
  - The export of a seat leaves it out.
- The smaller measure:
  - the taught decks' suites of 4 games, without the held-out case;
  - the report's cut of the control's and the `before` measures to the arms' deals.
- Tested:
  - off, the record student's update is unchanged;
  - `surprise`'s weights average 1 in each kind of network and follow the divergences;
  - `soft`'s target is the teacher's distribution at a temperature of 4;
  - the cut measures read as a measure made of those deals alone, as
    `tests/test_measure_budget.py` checks for the budget's cuts.

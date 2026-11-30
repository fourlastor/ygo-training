# A floor on the network's confidence

**Status:** FUTURE

**Proposed:** 2026-11-30, as the next step that
[A search with the network as its judge](2026-11-29-network-search.md) set for a floor, its
rules having found one worth an arm. Both next steps were taken up that day, and this design
was agreed that day, before it ran.

**Last updated:** 2026-11-30 (proposed and agreed)

The questions:
- Over a doubling of a champion's training, does trying the answers the network is sure
  against, and learning from them at full weight, buy more of its gain than the recipe does?
- Does its lead grow within the doubling?

## Why

- The search finds about nine points a game of better play for `game-0104`'s champion, as much
  at 15,360 updates as at 960. Four fifths of it lies behind answers the network gives under
  5%, two thirds under 1%. At 467 of the 1,071 decisions where it left the first choice (960),
  the network held that first choice above 99%.
- The recipe explores by its own chances. It draws at a temperature of 1 with an entropy bonus
  of 0.01, whose push fades as a choice nears certainty. An answer at 0.5% is tried once in 200
  visits, and the policy gradient moves an answer in proportion to its chance.
- In the review of the champions' growth (`reports/2026-11-29 champion growth (Fable panel).md`),
  a floor whose forced answers are weighted down by importance only cuts the variance, which
  can shift the curve and no more. Weighted 1, a floor is one of the two slope candidates the
  review found; the search as a teacher is the other.
- [A champion's step, forked from 960](2026-11-29-step-fork.md) tests the update's step. This
  tests what the steps are made of, on the same champions and against the same control.

## Design

- **The champions, start and control** are the step fork's.
  - Six of the eighth round's champions: `game-0453`, `game-0180`, `game-0204`, `game-0136`,
    `game-0349` and `game-0225`.
  - Each is continued from its 960th update, checkpoint and optimizer's state, to 1,920, every
    other setting the recipe's, its training seed the control's (2012).
  - The step fork's control is this one's control. Its seed arm tells how far two runs of the
    recipe land apart.
- **The floor.** It applies at each of the learner's decisions that the search would search: a
  Main or Battle Phase command, a chain window, or a yes-or-no question, the first decision of
  its transaction, with at least two distinct answers.
  - There, with chance ε, the answer is drawn uniformly from the network's second to sixth
    likeliest distinct answers. Copies of one card where they lie alike count as one, as the
    search counts them. Otherwise the answer is drawn as now.
  - The held seat is untouched.
  - The coin and the draw come from the decision's own seed, so a run plays the same each time.
- **At full weight.** A forced answer enters the update as any drawn answer does:
  - the chance kept for it is the one the drawing network gave it;
  - its ratio is clipped as any other's;
  - its advantage comes from the duel's return.

  Nothing weights it for having been forced.
- **The arms.** ε = 0.01 and ε = 0.03.
  - At `game-0104`'s 61 searched decisions a game at 960 updates, that is about 0.6 and 1.8
    forced answers a duel.
  - At the search's average, an answer the network gives under 1% loses 4 points against its
    first choice. The arms' own duels are told for what forcing costs them.
- **Measured** as the step fork's arms are:
  - by the mean of the last six checkpoints at 1,920, 60 apart;
  - on the deck's suite against batch seven at its first choice, on the champion's own deals;
  - against the decks met each cluster alike, paired by opponent (`tools/step_fork.py report`).

  The single checkpoint at 1,440, the floor's and the control's, is measured too.

## What is told (fixed before it runs)

For each arm, deck by deck and the six pooled:
- its gain over batch seven, and over its champion at 960, which is its doubling;
- its lead over the control, paired by opponent on the same deals, and that lead as a share of
  the control's doubling;
- its lead at the single checkpoint of 1,440;
- its forced answers a duel, and its training duels won, beside the control's.

## What it decides (fixed before it runs)

- **Into the recipe, and worth the slope's test.** An arm is over the control at 1,920 by a
  point or more and by two standard errors, the six decks pooled; of the two, the one that leads
  most. A point is about a doubling's gain. Whether its lead grows over the next doubling, to
  3,840 beside the control, is a test of its own, agreed before it runs.
- **Not the lever.** Both arms are within half a point of the control.
- **A cost.** An arm is under the control by a point and by two standard errors.
- **Not decided.** None of these. If the step fork's two runs of the recipe land more than a
  point apart, its reading of that holds here too: a test of a slope needs twice the decks.

## Where and when

On the CUDA machine, after the step fork's arms, whose control and seed it reads against.
- Each arm runs as six runs at once, in parts of no more than three hours. That is two parts,
  some five and a half hours an arm, eleven for both.
- The trainer gains `--floor ε` (`ygo_training/floor.py`), off by default. Each update's
  metrics tell the decisions it covered and those it forced (`floor_covered`,
  `floor_forced`).
- Tested (`tests/test_floor.py`):
  - off, it plays as before: the step fork's smoke control plays with the same rollout
    fingerprints;
  - on, it forces at its share of the decisions it covers, each answer one of the second to
    sixth likeliest distinct ones, kept with the network's chance of it, the same each time.
- Made by the step fork's command (`ARM=floor1`, `ARM=floor3`). The single checkpoint at
  1,440, the floors' and the control's, is measured with `POINT=1440 MEAN_KEPT=1
  PARTS=measure`. The arms are read by `ARM=floor-report` (`tools/confidence_floor.py report`,
  `tests/test_confidence_floor.py`).

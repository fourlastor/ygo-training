# A floor on the network's confidence

**Status:** INVALIDATED (withdrawn on 2026-12-01, before it ran: the floor as built is
unstable; see the last section)

**Proposed:** 2026-11-30, as the next step that
[A search with the network as its judge](2026-11-29-network-search.md) set for a floor, its
rules having found one worth an arm. Both next steps were taken up that day, and this design
was agreed that day, before it ran.

**Last updated:** 2026-12-01 (withdrawn before it ran)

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

## Withdrawn before it ran (2026-12-01)

As built, the floor makes the policy sink and then blow up. Its arms were withdrawn before
they ran. A floor redesigned against this is to be agreed before anything runs.

**Why, from the code.**
- A forced answer is kept with the drawing network's own chance (`floor.applied`), so its
  ratio starts at 1 however unlikely the answer.
- Most forced answers lose. The clip lets each update push a losing one down by up to a fifth
  of its kept chance, and the next duels keep the lower chance.
- The floor forces it at the same rate however unlikely it becomes, so nothing ends the fall.
  By the recipe's own draw, an answer's push fades with its chance.
- Once chances that small are kept, a losing answer kept an update or two earlier can have a
  ratio of many powers of ten. The clip bounds the ratio of a negative advantage only from
  below (`ppo.joint_ppo_loss_components`), so single updates move the policy by a KL in the
  hundreds and beyond.
- A loss gone non-finite does not stop a run: scores of NaN draw the first answer
  (`inference._sample_with_seeds`), and the run goes on.

**Measured** on 2026-12-01, on `game-0104`'s champion from its 960th update, by the recipe
with `--floor` as built, in a clone of this repository:

| Run | Entropy of its duels | KL of an update |
|---|---|---|
| ε = 0.03, one run | 0.31 at the start, 0.20 at 100 updates, 0.15 at 200, 0.095 at 300 | 0.003 at the start, 0.15 at 300; single updates at 119 (the 260th) and 7.6e5 (the 287th) |
| ε = 0.10, one run | 0.34 at the start, 0.25 at 78 updates | 0.006 to 0.011 |
| `game-0104`'s own run, no floor ([A champion sixteen times as long](2026-11-28-champion-extended.md)) | 0.27 to 0.28 over the same updates, 0.27 to 0.30 to 15,360 | about 0.002 |

- The two shares sink at the same pace: the clip sets it, not the share.
- Two runs taking turns at one network's pass, whose duels are staler: the KL passed 1
  within 49 to 75 updates a run, and the loss reached 1e10 to 1e28 by 119 to 145.
- ε = 0.01 was not measured.

**Decision.** An arm of 960 updates at ε = 0.03 would blow up in its first half. At ε = 0.01
nothing in the mechanism keeps it stable. The arms were withdrawn and are not read.

**Next step.** A floor that bounds how far a losing forced answer is pushed down, with a run
that stops on a loss gone non-finite, designed and agreed before it runs. The question this
record asked stays open: whether trying the answers the network is sure against buys more of
a champion's gain over a doubling than the recipe does.

Proposed on 2026-12-03, to be agreed before it runs:
[A floor on the network's confidence, its losers counted by their chance](2026-12-03-floor-by-chance.md).

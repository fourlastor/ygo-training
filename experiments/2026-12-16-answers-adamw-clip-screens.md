# Screens from nothing: an answer's members and effects, AdamW, the clip

**Status:** FUTURE

**Proposed:** 2026-12-16, and agreed the same day, from the gen-3 list
([`docs/gen-3-candidates.md`](../docs/gen-3-candidates.md), items 16 to 18): three changes of the
network and its optimizer, each read as a screen of 4,000 updates from nothing on gen 3's recipe
against the entropy arm, the answers' reading first. The clip's was not run (decided the same day,
before it ran).

**Last updated:** 2026-12-16 (before it ran: the error of one run against one, agreed once
[the past selves' arm](2026-12-15-past-selves-first-choice.md) was read at 4,000 updates, an arm
paying or costing only past some 1.5 points); 2026-12-16 (changed before it ran: the clip's arm not
run); 2026-12-16 (designed and built before it runs)

The questions: does a run from nothing gain, by 4,000 updates, when the network reads an answer's
members and the effect it names as the input gives an answer's own (18), or when its optimizer is
AdamW (17)? As designed, also when the clip of its gradient acts at every step (16).

## Changed on 2026-12-16, before it ran

- **The clip's arm is not run.** From nothing the clip at 1 barely acts (below), so the clip off
  would read as the entropy arm. Under Adam a gradient scaled alike at every step gives the same
  step, so a clip under the steps' norms, acting at every step, changes only how much one step's
  gradient counts against another's: an effect likely small, which gen 3 would take only on a clear
  gain, and whose null would decide nothing.
- **Where its question stands.** It is live where the clip acts at nearly every step, the
  champions' and students' runs (norms of 1.2 to 2.2), where item 16 first placed it: a student
  taught from the record, read when gen 3's distillation is designed. From nothing it becomes live
  should a change of the network raise the norms past 1, which every run's `gradient_norm` shows.
  `train --max-grad-norm` stays built, and the arms script's `clip-NORM` with it.

## Why

- **The answers' reading looks like a defect** (item 18). A member's value, the engine's number
  for a card of a selection (its level in a sum, its worth as a tribute, the counters a split
  takes from it), is read divided by 65,535, where an answer's own card reads its value capped at
  16 and divided by 16: a level 4 reads 0.25 on the answer's card and 0.00006 on a member. In
  trained networks the weights that read it grew past those of any of a card's features and a
  level-4 member still adds some 0.001 to its member's encoding. The effect an answer names, an
  index among its card's strings, is read as a quantity, capped at 15 and divided by 15, though
  the second effect is not between the first and the third.
- **AdamW was never tried** (item 17). Its decay pulls every weight toward zero at each step,
  read or not: the rows of a card between the duels it is seen in, and those of the database's
  cards outside the pool, never trained, from their random start toward zero. At the recipe's
  learning rate of 1e-4 and PyTorch's decay of 0.01 a step keeps 1 − 1e-6 of a weight; the entropy
  arm's runs make 120 to 146 steps an update, some 540,000 by 4,000 updates and 2.27 million by
  16,000, so a weight no gradient moves keeps 58% of itself by 4,000 and 10% by 16,000.
- **From nothing the clip barely acts** (item 16). Every step's gradient is clipped to a norm of
  1, never tested; the list read it acting at nearly every step, from the update's mean of its
  steps' norms before the clip, 1.19 to 1.27 for champions and 1.4 to 2.2 for the record's
  students. The entropy arm's own runs stand under it: 0.81 over its first 500 updates, 18 of them
  over 1, then 0.69 to 1,000, 0.58 to 2,000, 0.51 to 4,000, 0.48 to 8,000 and 0.47 to 16,000, one
  update of those 15,500 over 1 (1.26). A run keeps no single step's norm, and some steps of an
  update pass 1 where its mean does not; the clip off would still read as the entropy arm save
  for a rare step. What gen 2 trained under, a clip acting at every step, is read from nothing by
  a norm under the steps'. Under Adam a clip that always acts gives every step's gradient the
  same weight in Adam's averages, whatever its size, and caps a spike.

## Protocol

- **Two arms** of `experiments/commands/from-nothing-arms.sh`, with `ENTROPY=0.03`: gen 3's
  recipe from nothing (the entropy bonus at 0.03 alone,
  [the long run](2026-12-13-both-dials-long-run.md)), each changed in one thing; as designed, a
  third, the clip's.
  - `answers`: a member's value read as an answer's own, each of its halves capped at 16 and
    divided by 16 (`train --member-values levels`), and the effect an answer names, in the answers
    and in the history, read as one of sixteen, each a row of a table of 8 of its own
    (`train --effect-index kinds`): checkpoint format 18, the input the same.
  - `adamw`: AdamW of a decay of 0.01 (`train --weight-decay 0.01`) on every weight of two
    dimensions or more, the layers' matrices, the LSTM's and every table; the biases not.
  - As designed, `clip-NORM`: each step's gradient clipped to NORM (`train --max-grad-norm NORM`),
    under the steps' norms so that it acts at every step as gen 2's did. Not run.
  - Built on 2026-12-16 (`tests/test_answer_reading.py`, `tests/test_optimizer_settings.py`; a
    ring hands on AdamW's moments to the bit, `tests/test_ring.py`).
- **From seed B's network**, seed 2016 (`train --init-seed`), a ring of four, to 4,000 updates of
  the learner each, one run an arm, on the development machine after the rows arm, the answers
  first. `adamw` begins as the entropy arm does, every weight the same. So does
  `answers`: its effects' table is drawn after every other weight and the columns of the answers'
  first layer and the history's that read it begin at 0, so that it first answers as the entropy
  arm's network to the rounding of a wider layer's sums (some 6e-9 of a logit on the tests'
  decisions); a member of a value reads otherwise from its first decision.
- **Measured as the entropy arm** at 500, 1,000, 2,000 and 4,000 updates on the readings' suites
  and seed B's deals, its answers drawn at 4,000.
- **Read against the entropy arm**, pairing by pairing on the same deals, each suite alike
  (`analysis/gen-3/from-nothing/arms_play.py ARM`): paying or costing at twice the error, from two
  to three times to be confirmed. The error is that of one run against one, its games' and the
  spread of runs together (agreed on 2026-12-16, once
  [the past selves' arm](2026-12-15-past-selves-first-choice.md) was read at 4,000 updates): two
  runs of one recipe from one start, apart only by the cards they ran on, stood −0.72 ± 0.28 to
  +0.84 ± 0.31 points apart from 500 to 2,000 updates, as far as seeds A and B (up to
  +1.37 ± 0.30 by 4,000), so that one run less one carries some 0.74 points of error, each suite
  alike, and an arm pays or costs only past some 1.5 points. Its drawn answers are read beside,
  without a verdict.

## Readings, fixed before it runs

1. **At play**, at its first choice: each arm less the entropy arm at 4,000 updates, the effect;
   at 500 to 2,000, its course.
2. **Drawn**, at 4,000: each arm less the entropy arm.
3. **What the optimizer did**, for `adamw`: the update's gradient norm before the clip
   (`gradient_norm`) beside the entropy arm's, and the norm of its weights at 4,000 beside the
   entropy arm's, from the checkpoints.

## What it decides

- **`answers`**, a defect's fix: gen 3 takes it unless it costs at 4,000 by twice the error of
  one run against one, some 1.5 points. If it costs, members and effects are read apart.
- **`adamw`**: over the entropy arm at 4,000 by twice the error of one run against one, some 1.5
  points, it goes on to 16,000 against the
  entropy arm's points and is confirmed by a second seed before gen 3 takes it; otherwise Adam
  stays. Its pull compounds with the steps, which a longer run reads should a later question call
  for it.
- **The clip**, not run: it stays at 1, its question read where it acts at every step.

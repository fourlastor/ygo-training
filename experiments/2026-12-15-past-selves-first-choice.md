# Past selves at their first choice

**Status:** FUTURE

**Proposed:** 2026-12-15, and agreed the same day, from a review of
[the long run of both dials](2026-12-13-both-dials-long-run.md): the dials keep chance on answers
other than the first choice, so the answers they draw err more than seed B's, and every duel of
training draws them.

**Last updated:** 2026-12-16 (changed before it ran: the entropy bonus alone, read against the
entropy arm, on the development machine); 2026-12-15 (designed and built before it runs)

The question: does a run of the entropy bonus gain when the past selves it meets in training play
their first choice rather than drawing their answers? As designed, a run of both dials.

## Changed on 2026-12-16, before it ran

- **The bonus alone, not both dials.** [The long run](2026-12-13-both-dials-long-run.md), read on
  2026-12-16, found that gen 3's runs from nothing take the entropy bonus at 0.03 alone: the pair
  and the bonus alone are not told apart at play from 4,000 updates to 16,000, and the threshold
  costs beside it with the answers drawn. The arm is read on that recipe: `entropy-first`, the bonus
  at 0.03 with past selves at their first choice, against the entropy arm, the same recipe with
  past selves drawing, its points from 500 updates to 16,000 already measured. The bonus alone also
  draws weaker answers than seed B (−4.04 ± 0.40 points less than its first choice at 16,000), if
  less so than the pair (−5.93).
- **The development machine.** Its run as designed, on the CUDA machine, stopped at 952 updates
  when that machine was switched off to change its cooling; it is not continued. The arm runs from
  nothing on the development machine. The pins are those the entropy arm went on under from 4,000
  updates; the engine's change between its two parts concerns only a search's exchanges of hidden
  cards, and duels that exchange none are the same.
- **The entropy arm drawn at 8,000.** Measured for reading 3, as the arm is (drawn at 2,000, 4,000
  and 16,000 before).

## Why

- **The pair's drawn answers are weaker than seed B's.** Drawn rather than at its first choice,
  each dial plays 4 to 6 points worse against the same deals (the entropy arm −4.17 ± 0.40 at
  4,000 updates, the ACH arm −5.49 ± 0.39, the pair from seed 2012 −6.08 ± 0.40), and the pair at
  16,000 is 5 to 6 points under its own first choice; seed B, drawn, plays as at its first choice
  or better (+1.18 ± 0.37 at 4,000, +1.17 ± 0.38 at 16,000).
- **Training draws in every duel.** The learner's own seat draws, as PPO needs. The other seat
  draws too: the learner itself in the duels against itself, and one of its past selves in a
  fifth of them (`ygo_training/past_selves.py`). A run of both dials so learns against opponents
  that err more than seed B's do.
- **Play does not draw.** Persons meet the network at its first choice, as every reading's
  opponents and the network itself are held, and the exploiters train against their victim at
  its first choice.
- **No harm seen so far.** The long run named what it would look like: the pair's own step
  slowing against seed B's, and holes the exploiters find. From 8,000 to 16,000 updates the
  pair's step against the four fixed opponents was seed B's (+3.05 ± 0.38 against
  +3.15 ± 0.35), and exploiters find as much in it as in seed B (+0.23 ± 0.43 points more at
  16,000). Its lead over seed B in points narrowed from 4,000 to 8,000 all the same.
- **A past self at its first choice is a fixed player**, which the learner could learn to beat
  by rote (the reason past selves were made to draw). Many snapshots, a fifth of the duels and
  the deals' chance soften that; the arm reads it.
- **It changes a fifth of the duels.** The duels against itself stay drawn in both seats. Should
  this pay, a larger share of duels against an opponent at its first choice is the next
  question.

## Protocol

- **One arm**, `entropy-first` of `experiments/commands/from-nothing-dials.sh`: the entropy
  arm's recipe (the entropy bonus at 0.03, from seed B's network, seed 2016, a ring of four), with
  past selves at their first choice (`train --past-self-temperature 0`, built on 2026-12-15: a
  past self's seat answered as a checkpoint held at its first choice, drawing nothing;
  `tests/test_past_selves.py`), to 8,000 updates of the learner on the development machine. As
  designed, `both-first`: the pair's recipe, both dials, on the CUDA machine.
- **Past selves enter at 2,000 updates**, the first snapshot kept. To 2,000 the arm is the
  entropy arm's recipe exactly: what tells it from the entropy arm there is only what the cards do
  not repeat exactly from one run to another, here two machines' cards, a measure of the
  comparison's noise.
- **Measured as the entropy arm** at 500, 1,000, 2,000, 4,000 and 8,000 updates on the readings'
  suites and seed B's deals, its answers drawn at 4,000 and 8,000; the 4,000 measured before the
  run goes on.
- **Read against the entropy arm**, pairing by pairing on the same deals, each suite alike:
  paying or costing at twice the error, from two to three to be confirmed
  (`analysis/gen-3/from-nothing/dials/first_choice_play.py`).

## Readings, fixed before it runs

1. **At play**, at its first choice: the arm less the entropy arm at 4,000 and 8,000 updates,
   the effect; at 500, 1,000 and 2,000, two runs of one recipe.
2. **Its own step** from 4,000 to 8,000 against the four fixed opponents, beside the entropy
   arm's.
3. **Drawn**, at 4,000 and 8,000: the arm less the entropy arm.
4. **Against its past selves**: the learner's share of points against them from the run's
   metrics, beside the entropy arm's. At their first choice they should be harder to beat.

## What it decides

- **Pays at 8,000** (over the entropy arm by twice the error): past selves at their first choice
  join the recipe, and a larger share of duels against an opponent at its first choice is read
  next.
- **Not told apart**: drawing opponents cost nothing a run of 8,000 updates shows; the recipe
  keeps them drawing.
- **Costs**: the learner beats its past selves by rote or meets less variety; the recipe keeps
  them drawing.

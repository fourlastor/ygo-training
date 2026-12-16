# Past selves at their first choice

**Status:** FUTURE

**Proposed:** 2026-12-15, and agreed the same day, from a review of
[the long run of both dials](2026-12-13-both-dials-long-run.md): the dials keep chance on answers
other than the first choice, so the answers they draw err more than seed B's, and every duel of
training draws them.

**Last updated:** 2026-12-16 (read at 8,000 updates: not told apart at play); 2026-12-16 (read by a search as well, at 2,000 and 8,000 updates, its duels
recorded); 2026-12-16 (read at 4,000 updates; the error of one run against one, agreed from its
first 2,000 updates); 2026-12-16 (changed before it ran: the entropy bonus alone, read against
the entropy arm, on the development machine); 2026-12-15 (designed and built before it runs)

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

## Changed on 2026-12-16, at 4,000 updates: the error of one run against one

- **Two runs of one recipe stood as far apart as two seeds.** To 2,000 updates the arm is the
  entropy arm's recipe, from the same network and seeds. The two played the same duels at their
  first update, their sums apart at the fifth decimal by the rounding of two cards (the entropy
  arm's first 4,000 updates were made on the CUDA machine, the arm's on the development
  machine's card), and parted from the second. One card repeats a run exactly: the attention
  arm's smoke ran the plain network on this recipe on the same card and matched this arm's first
  30 updates in every measure of training. At their first choice, each suite alike, the two then
  stood −0.72 ± 0.28, −0.02 ± 0.30 and +0.84 ± 0.31 points apart at 500, 1,000 and 2,000
  updates, a cost and a gain by twice their games' error. Seeds A and B stood −0.29 ± 0.29,
  −0.61 ± 0.30, +0.51 ± 0.31 and +1.37 ± 0.30 apart at 500 to 4,000
  ([width and a card's row](2026-12-12-width-and-card-rows.md)). A change of the recipe parts its
  run from its control from its first update the same way.
- **The error of one run against one.** Over those seven differences a difference's square less
  its games' variance is 0.46 points² on average, 0.68 points between two runs beside their
  games: one run less one carries an error of some 0.74 points each suite alike, its games' 0.3
  with it. An arm is read by the marks with that error, as agreed on 2026-12-16: over or under
  beyond twice it, some 1.5 points; between twice and three times it, to be confirmed by a second
  seed; under twice, not told apart from the spread of runs. The points before the verdict's are
  its course, not a second way to pass: two successive points each beyond twice their games'
  error alone pass for two runs of one recipe 9% to 23% of the time, as from one point to the
  next a pair of runs keeps from none to most of its spread. The spread is known to 4,000 updates
  only, and at the first choice: drawn, the two runs of one recipe stood +1.55 ± 0.36 apart at
  2,000, so a drawn reading stays beside, without a verdict. `analysis/gen-3/from-nothing/paired_play.py`
  reads so from that day.

## Changed on 2026-12-16, at 4,000 updates: read by a search as well

- **The number may not answer alone.** Two arms not told apart at play may still play apart: one
  may avoid plays that a search finds costly where the other makes them, or both make the same.
  Agreed on 2026-12-16: both arms searched by the agreed screen (`tools/network_search.py
  --screen`: the value two turns on, a bar of 3.09 standard errors, a lead of two points or more),
  each playing quickdraw-plant against batch seven held on its champion's deals, as the long
  run's networks were (`experiments/commands/from-nothing-search.sh`, `SCREEN=agreed
  PARTS=network DECK=quickdraw-plant`): at 2,000 updates, two runs of one recipe, what the search
  tells apart where nothing differs; at 8,000, the effect.
- **Read so.** The search's gain game by game and its leads by kind and card
  (`analysis/gen-3/from-nothing/dials/compare_search.py`), the arm less the entropy arm on the
  same deals at 8,000, beside the same at 2,000; and, counted a game the same way, the decisions
  where the search left the first choice for an answer leading it by ten points or more in fresh
  worlds. The gain is expected alike in both, as the long run's pair's and seed B's were
  (−0.21 ± 1.31 points at 16,000).
- **The searched duels recorded**, from 2026-12-16: beside each search, each game's searched duel
  and its plain one, as the policies' bench keeps a search's row (`tools/network_search.py`,
  RECORDS; `story` tells a game's two duels with nothing hidden, beside its searched decisions),
  so that the two arms' play on the same deals is read beyond the points the search finds: what
  the large leads are, and whether the arm's plain duels make them where the entropy arm's do.
- **It decides nothing alone.** It says whether a reading at play not told apart hides plays of
  another kind, which the rate at play does not show.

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
  paying or costing at twice the error, from two to three times to be confirmed
  (`analysis/gen-3/from-nothing/dials/first_choice_play.py`); from 2026-12-16 the error of one
  run against one, its games' and the spread of runs together (above).

## Readings, fixed before it runs

1. **At play**, at its first choice: the arm less the entropy arm at 4,000 and 8,000 updates,
   the effect; at 500, 1,000 and 2,000, two runs of one recipe.
2. **Its own step** from 4,000 to 8,000 against the four fixed opponents, beside the entropy
   arm's.
3. **Drawn**, at 4,000 and 8,000: the arm less the entropy arm.
4. **Against its past selves**: the learner's share of points against them from the run's
   metrics, beside the entropy arm's. At their first choice they should be harder to beat.

## What it decides

- **Pays at 8,000** (over the entropy arm by twice the error of one run against one, some 1.5
  points; below three times it, once a second seed confirms it): past selves at their first
  choice join the recipe, and a larger share of duels against an opponent at its first choice is
  read next.
- **Not told apart**: drawing opponents cost nothing a run of 8,000 updates shows; the recipe
  keeps them drawing.
- **Costs**: the learner beats its past selves by rote or meets less variety; the recipe keeps
  them drawing.

## Read at 4,000 updates

At its first choice, the arm less the entropy arm, pairing by pairing on the same deals, in points
of winning chance (`analysis/gen-3/from-nothing/dials/first_choice_play.py`):

| Updates | Pilots | Batch seven | Student | Champions | Lists | Each suite alike |
|---|---|---|---|---|---|---|
| 500 | −1.23 ± 0.71 | −0.65 ± 0.65 | −0.35 ± 0.59 | −0.65 ± 0.63 | −0.73 ± 0.48 | −0.72 ± 0.28 |
| 1,000 | +0.87 ± 0.75 | −1.06 ± 0.71 | +0.35 ± 0.67 | −0.24 ± 0.71 | −0.02 ± 0.52 | −0.02 ± 0.30 |
| 2,000 | +0.91 ± 0.77 | +1.25 ± 0.73 | +0.09 ± 0.71 | +0.48 ± 0.73 | +1.46 ± 0.53 | +0.84 ± 0.31 |
| 4,000 | +2.08 ± 0.73 | −0.24 ± 0.65 | −0.17 ± 0.72 | +0.93 ± 0.67 | −0.20 ± 0.52 | +0.48 ± 0.30 |

1. **At play, not told apart at 4,000**: +0.48 points, ± 0.74 with the spread of runs, after
   2,000 updates with past selves at their first choice; the pilots' +2.08 ± 0.73 the largest of
   a suite. To 2,000, two runs of one recipe (above).
3. **Drawn**, on four suites (the lists are not drawn): +1.55 ± 0.36 at 2,000, two runs of one
   recipe; −0.41 ± 0.38 at 4,000.
4. **Against its past selves**, from 2,000 updates to 4,000, its one past self the snapshot of
   2,000: the arm's learner won 47.2% ± 0.1 of its duels against it at its first choice, the
   entropy arm's 53.8% ± 0.1 against its own drawing. At their first choice past selves are
   harder to beat, as expected: the learner, drawing, loses more duels than it wins against
   itself of 2,000 updates before at its first choice.

## Read at 8,000 updates

At its first choice, the arm less the entropy arm, as at 4,000:

| Updates | Pilots | Batch seven | Student | Champions | Lists | Each suite alike |
|---|---|---|---|---|---|---|
| 8,000 | +0.54 ± 0.74 | +0.54 ± 0.72 | +0.41 ± 0.75 | +0.65 ± 0.77 | +1.05 ± 0.51 | +0.64 ± 0.31 |

1. **At play, not told apart at 8,000**: +0.64 points, ± 0.75 with the spread of runs, every
   suite within its games' error of it. Its course: −0.72, −0.02 and +0.84 where the two were one
   recipe, then +0.48 and +0.64, the effect no larger than two runs of one recipe differ by.
2. **Its own step** from 4,000 to 8,000 against the four fixed opponents, each suite alike:
   +4.24 ± 0.37 points, the entropy arm's +4.35 ± 0.38
   (`analysis/gen-3/from-nothing/own_steps.py`). Past selves at their first choice neither slowed
   nor sped it.
3. **Drawn**: +1.44 ± 0.38, beside, as far apart as the two runs of one recipe stood drawn at
   2,000 (+1.55 ± 0.36). Each arm's drawn answers less its own first choice: the arm
   −3.39 ± 0.40 points at 8,000 (−5.23 ± 0.39 at 4,000), the entropy arm −4.29 ± 0.39
   (−4.17 ± 0.40): the arm's drawn answers err as the entropy arm's do
   (`analysis/gen-3/from-nothing/dials/drawn_less_first.py`).
4. **Against its past selves**, from 4,000 updates to 8,000, its past selves the snapshots of
   2,000, 4,000 and 6,000: the arm's learner won 48.9% of some 416,000 duels against them at
   their first choice, the entropy arm's 55.2% against its own drawing; against each snapshot
   some six points apart (53.8%, 46.9% and 44.9% against 60.4%, 53.5% and 50.6%). Against the
   snapshot of 2,000, met from 2,000 updates on, the two stood 6.6 points apart from 2,000 to
   4,000 and 6.6 from 4,000 to 8,000: the arm's learner came to beat it no more than the entropy
   arm's beat its drawing twin, nothing of a fixed player beaten by rote.

**Not told apart at play**: past selves drawing cost nothing a run of 8,000 updates shows, and the
recipe keeps them drawing. The search's reading at 2,000 and 8,000, and the two arms' recorded
duels on the same deals, are read before the record closes.

# Distillation on the teachers' duels

**Status:** COMPLETED

**Proposed:** 2026-12-01, as a side experiment of
[Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md),
before its distillation of 256 champions is designed. Its question, the control and its two
arms were agreed on 2026-12-01, the design and readings fixed before it ran.

**Last updated:** 2026-12-01 (proposed, agreed and read the same day: not told apart, both questions)

The questions:
- Does a student distilled on duels its teachers play keep more or less of the champions'
  gains than one distilled on its own duels?
- Does it matter whether the teachers play at their first choice or drawing their answers?

## Why

- The pool's distillation is on-policy: the student plays its own duels, drawing its
  answers, and at each decision is held to the champion of the deck its seat plays. It was
  chosen on 2026-11-17 from the training of large language models, where distillation on
  the student's own outputs kept 0.94 of three teachers' gains and training on the teachers'
  outputs 0.82 ([MOPD, Table 2](https://arxiv.org/html/2606.30406)). Here it has never been
  set beside its alternative.
- Duels that need not be the student's own can be played once. The champions' games,
  recorded with their answers, could then teach students of every width from the same
  record, the teachers asked once. The distillation of 256 champions is to weigh students
  of several widths, so its design depends on this answer, and a record's way of playing
  on the second question.
- A record made by drawing reaches more of the positions a student's own departures lead
  to; one made at the first choice holds only the teachers' own lines.
- A copy taught on one specialist's own games kept 0.91 ± 0.06 of its lead over the pilot,
  and won 41.0% in the mirror against its teacher, which those games never played
  ([Copy of the specialist](2026-10-22-copy-of-the-specialist.md)).

## Design

- **The control**: the student of sixteen teachers, already made
  ([Sixteen teachers at once](2026-11-17-champions-distilled.md) and its continuation to
  512 updates). Batch seven's network (7M) distilled alone from the champions of sixteen
  decks, one of each cluster (`data/deck-clusters/batch-seven-teachers.json`):
  - at 1e-4 under seed 2012, 520 duels an update with 1,040 in flight, minibatches of 512,
    one pass;
  - the sixteen decks alone in the learner's seat, each alike, the other seat a deck of
    the pool by cluster, never one held out;
  - every decision of a seat playing a champion's deck held to that champion, every other
    to batch seven's network, by the soft cross-entropy over the decision's answers;
  - PPO's policy loss off, its value loss and entropy bonus as they are.

  It kept 0.75 of the champions' gains at 256 updates and 0.79 at 512, flat from 384; the
  rest of the pool stood +0.4 ± 0.2 points over the start at both.
- **Two arms, on the teachers' duels**: each the same as the control but for who plays. At
  each decision the network the decision is held to gives the answer played: the deck's
  champion at the learner's seat, batch seven's network at the other seat. The student
  plays no answer. Its answers' chances and values are still taken at every decision, as a
  run keeps them. The two arms differ only in how those networks answer:
  - **first**: at their first choice;
  - **drawn**: drawing at the run's temperature of 1, by each decision's own seed, as the
    control's student draws.

  In both, every decision of both seats is learned from as the control's are:
  - the learner's seat held to its champion, the other seat to batch seven's network;
  - the same divergence, value loss and entropy bonus;
  - the same start, seed, seeds of deals and pairings, duels an update, duels in flight,
    rate, minibatches and length.

  The duels are those a record of the champions' games would hold, made one way or the
  other, so that a reading for an arm reads for students taught from such a record.
- **Measured** as the control was. Each arm's checkpoint at 256 and 512 updates, by itself:
  - on the sixteen decks' suites against batch seven at its first choice, on the
    champions' measures' deals (16 games against each deck met, 64 against each held out);
  - on the control's sixteen decks of the rest of the pool, 4 games against each deck of
    the pool, on the control's suites, against the start's games there.

## What is told (fixed before it runs)

At 256 and 512 updates:
- each arm's gain over the start on each of the sixteen decks, and the share of its
  champion's gain, the sixteen pooled, as the control's are told;
- each arm against the control, and the drawing arm against the first-choice arm, paired
  deck by deck on the same deals: the difference of the gains in points, the sixteen
  pooled with its standard error, and each deck alone;
- the rest of the pool: each arm against the start, and against the control on the same
  deals;
- the divergence to each teacher at the end, each run on its own duels;
- the development machine's hours.

## What it decides (fixed before it runs)

At 512 updates, the sixteen decks pooled, paired deck by deck:

- **Each arm against the control**:
  - **the teachers' duels keep more**: the arm's gain is over the control's by two
    standard errors;
  - **the teachers' duels keep less**: under by two standard errors;
  - **not told apart**: neither.
- **The drawing arm against the first-choice arm**:
  - **drawing keeps more**: over by two standard errors;
  - **drawing keeps less**: under by two standard errors;
  - **not told apart**: neither.

The same marks are told beside at 256 updates. The rest of the pool is read beside by the
design's marks: it holds where it is no more than half a point under the start by two
standard errors, and slides where it is half a point under or more by two.

On the same deals the control's own checkpoints at 256 and 512 updates differ by
+0.22 ± 0.08 points, the sixteen pooled. Two runs differ more than two checkpoints of one,
so an arm is told apart from the control, or from the other arm, at some 0.2 to 0.3 points,
about 0.04 of the champions' gains (+5.87 points on the mean).

## Where and when

On the development machine's card, the two arms at once through MPS: at sixteen teachers
of 7M a run holds well under 2 GiB of the card (the control's held 1.2 to 1.4 GiB). The
runs give way on the processor to other work there, so their hours are a range: some 2 to
3.5 hours of updates and 1 to 2.5 of measures (the control's first update played here at
9.5 seconds an update alone, against 11.6 to 15 on the CUDA machine).

- **Built**: `train --frozen-play first|drawn` (`ygo_training/frozen_play.py`, off by
  default): at each decision of a duel the run distils, the network the decision is held
  to answers, at its first choice or drawing by the decision's own seed at the run's
  temperature, the student's chance of the answer and its value kept beside; both ways of
  playing an update's games take it, and each update's metrics count its decisions
  (`frozen_played`). Tested on the processor (`tests/test_frozen_play.py`): unset, both
  ways play as before; set, each answer played is the held-to network's first choice, or
  its draw by the decision's own seed, and the student's chance and value are kept. Made
  by `experiments/commands/teacher-driven.sh` and read by `tools/teacher_driven_report.py`
  (`tests/test_teacher_driven_report.py`), which on the control's own measures gives its
  0.75 and 0.79 again.
- **Checked here before it runs**: the control's first update, played again on the
  development machine at the revision that adds the option, unset, gives its fingerprint,
  its 106,059 decisions and its 255 wins and 265 losses; its distillation loss differs in
  the seventh digit, each frozen network now answering an update's decisions once. One of
  its measures, its checkpoint at 512 on `game-0213`'s suite, played again here gives the
  same 10,272 games.

## Results (read on 2026-12-01)

Made on the development machine's card by the design's script, the two arms at once. Each
ran its 512 updates, a duel failing at 6 and 5 of them of some 266,000 duels; every measure
played its suites with no duel failed (`analysis/teacher-driven/report.txt`).

The sixteen decks pooled, in points over the start against batch seven at its first choice,
where their champions gain +5.87 ± 0.14:

| | The control | First choice | Drawing |
| --- | --- | --- | --- |
| Gain at 256 updates | +4.41 ± 0.13 | +4.32 ± 0.13 | +4.33 ± 0.13 |
| Share kept at 256 | 0.751 | 0.736 | 0.738 |
| Gain at 512 updates | +4.63 ± 0.13 | +4.65 ± 0.13 | +4.59 ± 0.13 |
| Share kept at 512 | 0.789 | 0.793 | 0.782 |
| The rest of the pool at 512 | +0.43 ± 0.19 | +0.43 ± 0.19 | +0.58 ± 0.19 |

By the readings fixed before it ran, at 512 updates, paired deck by deck on the same deals:
1. **First choice against the control: not told apart**, +0.02 ± 0.08 points.
2. **Drawing against the control: not told apart**, −0.04 ± 0.08 points.
3. **Drawing against first choice: not told apart**, −0.07 ± 0.08 points.

The rest of the pool **holds** in both arms: +0.43 ± 0.19 and +0.58 ± 0.19 points over the
start, −0.00 ± 0.16 and +0.15 ± 0.16 against the control.

Told beside:
- At 256 updates, the same readings: −0.09 ± 0.08 and −0.08 ± 0.08 points against the
  control, +0.01 ± 0.08 drawing against first choice, none told apart. The rest of the pool
  stands +0.43 ± 0.19 and +0.32 ± 0.19 over the start (holds).
- Deck by deck, one of the 32 differences against the control is beyond two of its standard
  errors at each point, a different deck each time: `game-0319` at first choice at 256
  (−0.74 ± 0.27), `game-0252` drawing at 512 (+0.93 ± 0.35). Chance gives some 1.5 of 32.
- The divergence at the end, each run on its own duels (the mean of its last 16 updates):
  - to the teachers, 0.030 to 0.067 at first choice and 0.029 to 0.064 drawing, against the
    control's 0.028 to 0.075 on its own;
  - to batch seven's network at the other seat, 0.014 in both.
- The hours: some 3.5 hours of updates for each arm, the two at once through MPS at the
  lowest priority beside other work (some 25 seconds an update each), and some 2 hours for
  both arms' measures. The control's 512 updates took some 1.9 hours alone on the CUDA
  machine.

## Conclusion

A student taught on duels its teachers play keeps as much of the champions' gains as one
taught on its own duels. At 512 updates the arms keep 0.79 and 0.78 against the control's
0.79, within 0.16 points by two standard errors (about 0.03 of the gains), and the rest of
the pool holds. Whether the teachers play at their first choice or drawing makes no
difference that can be told. The gap seen in the training of language models (0.94 against
0.82) does not appear here.

In both arms the student plays no answer, so an update's duels are those a record of the
champions' games would hold. For the distillation of 256 champions, then, the duels can be
played once and teach students of every width. Such a record has to keep what the
distillation reads at each decision: each teacher's chances over the decision's answers, not
only the answer played. Otherwise the teachers are asked again as it is read. This
experiment does not choose between the two ways of making it; drawing reaches more
positions.

Next step: the distillation of the 256 champions, designed on this answer in
[Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md).

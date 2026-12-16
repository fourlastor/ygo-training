# Both dials over a long run: the entropy bonus and ACH's threshold together, to 16,000 updates

**Status:** COMPLETED

**Proposed:** 2026-12-13, once [both dials of sureness](2026-12-12-sureness-dials-from-nothing.md)
had paid at 4,000 updates, and agreed the same day in seed A's place on the CUDA machine
([the run from nothing](2026-12-11-from-nothing-tournament-lists.md)): seed B's recipe and start
with both dials, to 16,000 updates, read against seed B there, the bonus constant. Its design and
readings were agreed the same day, with gates at 4,000 and 8,000 updates before the run goes on.

**Last updated:** 2026-12-16 (the entropy arm read at 16,000 updates: the bonus alone carries the pair's
gain, not told apart from the pair at play from 4,000 on and as far from seed B in sureness, 2.08
points better drawn; the threshold adds nothing beside it; a decay, should one be tried, of the
bonus); 2026-12-15 (read at play at 16,000 updates: the pair's lead over seed B held from
8,000 and the ACH arm's did not, the pair now over the ACH arm; in sureness: the pair far less sure
than seed B at every kind of decision, the ACH arm nearer it; agreed: the entropy arm goes on to
16,000 updates as a second control; 2026-12-14, the gate at 8,000
updates read: the run goes on, not told apart from
ACH's arm, both leads over seed B narrowed alike; the gate at 4,000 updates read: the run goes on, the two dials not
compounding; a schedule for the bonus built, for an arm to follow; agreed: ACH's arm goes on to 16,000 updates beside the pair as its
control, on the development machine; the search at 16,000 made by the value's screen alone, beside
seed B's network searched the same way, changed before it ran; 2026-12-13, designed and agreed, its
gates fixed: at 4,000 updates on the drawn answers, at 8,000 on the first choice)

The questions:
- Over 16,000 updates, does seed B's recipe with both dials stay less sure than seed B, and does
  what the dials paid at 4,000 updates hold, grow or turn at play?
- Do the two dials together compound: with its answers drawn, does the pair cost more at 4,000
  updates than the two alone added, and at its first choice is it under either dial alone?
- Which dial carries the pair's gain over a long run (added on 2026-12-15, once the threshold
  alone had faded by 16,000 updates): does the bonus alone hold it as the pair does?

## Why

- **Both dials paid at 4,000 updates, from seed B's start.** The entropy bonus at 0.03 was over
  seed B at every point (+1.75 ± 0.28 points at 500 updates, +2.42 ± 0.32 at 4,000), ACH's
  threshold at 5 from behind (−1.79 ± 0.29 at 500, +2.36 ± 0.32 at 4,000), both in the same decks.
  Read together, seed B's sureness had begun to cost it by 4,000 updates. With their answers drawn
  both played worse than seed B (−3.04 ± 0.40, −4.23 ± 0.41).
- **Seed A's slot.** The run from nothing was to make a second seed, A, to 16,000 updates and more
  on the recipe as it stands. Agreed on 2026-12-13 not to spend it on a recipe gen 3 would not
  keep: in its place, the recipe with the dials, read against seed B over the same length, a long
  ablation.
- **Both together.** The bonus for its gain from the start; the threshold as the bound that holds
  where the bonus's does not, for a bonus bounds an answer by its gap and the threshold whatever
  the gap. Each was read alone, and each softens the same decisions by its own road: together they
  may do no better than one, or soften play past what either did. The gate reads that first.
- **The bonus constant.** The trainer had no schedule for it. Whether and when to lower it in a
  long run is read from this run's curve rather than chosen now. A schedule was built on
  2026-12-14 for an arm to follow once this run and ACH's arm are read (`train --entropy-decay
  FINAL FROM TO`: the bonus held to the learner's update FROM, lowered on a straight line to
  FINAL at TO, then held, the updates counted as the learner's checkpoints count them). A run
  that had none takes one beginning where it goes on from (`--continue`), so such an arm can
  go on from this run's own runs copied at a point, beside this run's continuation.

## Design

- **One run.** The run from nothing's recipe and seed B's start
  (`experiments/commands/from-nothing.sh`, seed 2016: its network, the lists, a fifth of the duels
  against past selves, PPO at 1e-4, 520 duels an update, a ring of four), with the entropy bonus
  at 0.03 and ACH's threshold at 5 in every run of its ring
  (`train --entropy-coefficient 0.03 --logits-threshold 5`), no lever and no chain window
  withheld, as the runs of one dial had it, to 16,000 updates of the learner on the CUDA machine
  (`experiments/commands/from-nothing-dials.sh`, the arm `both`).
- **Read as seed B.** At 500, 1,000, 2,000, 4,000, 8,000 and 16,000 updates, at its first choice
  on the readings' suites and the same deals; the second deals where a mark is met; its answers
  drawn at 4,000 and 16,000; exploiters at 4,000 and 16,000 and at the points of its confirmed
  marks, as the launcher makes them for seed B.
- **Two gates** (`tools/dials_gate.py`), each pairing by pairing on the same deals, the suites
  each alike:
  1. **At 4,000 updates, the drawn answers.** The run stops at 4,000 updates and is measured. It
     goes on unless, with its answers drawn, its cost against seed B is more than the two runs of
     one dial cost added (3.04 and 4.23 points at 4,000) by more than twice the error. Its first
     choice is read beside it, against each run of one dial and seed B, and holds nothing there.
  2. **At 8,000 updates, the first choice.** It stops again at 8,000 updates and is measured, and
     goes on to 16,000 unless at its first choice it is under seed B by more than twice the error.
     The first choice is judged here rather than at 4,000 (agreed the same day): ACH's run was
     behind seed B up to 1,000 updates and passed it only between 2,000 and 4,000, and the pair may
     start as slowly or more slowly, ACH's slowness compounded rather than mended by the bonus. At
     8,000 the runs of one dial have stopped, so seed B is the reference.
  - Where either holds, the pair ends where it stands, read as a third arm of the dials, and the
    ACH arm goes on in its place from its 4,000 updates to 16,000, read the same way: the
    threshold is the dial meant to hold over a long run, and a constant bonus the one expected to
    need lowering.
  - **ACH's arm as a control (agreed on 2026-12-14).** The ACH arm goes on from its 4,000 updates
    to 16,000 beside the pair, whatever the gates, read at 8,000 and 16,000 as the pair is: whether
    the constant bonus holds the pair back. It was first to go on only should the pair's gain over
    seed B keep shrinking past 4,000 updates; it was set going the same day without waiting for
    that. From seed 2012 the pair's gain over plain narrowed from 1,000 to 4,000 updates
    (+2.05 ± 0.30 to +1.44 ± 0.32, not told apart), and ACH's arm gained the most of any run from
    seed B's start in each doubling to 4,000
    ([the dials from a second seed](2026-12-13-dials-second-seed.md)). It is made on the
    development machine, its four runs copied there from the CUDA machine byte for byte, with the
    pins moved from the policies' f6c347c and the engine's 0b056d1 to 9dde4bd and 9d96da8
    (`train --new-pins`, the move kept in its runs): the move changes only the worlds a search
    deals, and the pair's runs play at the new pins from their first update.
  - **The entropy arm as a second control (agreed on 2026-12-15).** Read at 16,000 updates,
    the pair is over the ACH arm, which differs from it by the bonus alone; past 4,000, where
    the pair and the entropy arm were not told apart, no arm differs from it by the threshold
    alone. A policy has to sharpen at some point and both dials work against that: where they
    come to cost more than they pay is not known, within 16,000 updates, past them or never. The
    entropy arm goes on from its 4,000 updates to 16,000 on the development machine as the ACH
    arm did (its four runs copied byte for byte, the pins moved with `--new-pins`), read at
    8,000 and 16,000 as the pair and the ACH arm are: at play, drawn at 16,000, in sureness, on
    the lists neither side trained on and against `fourteen-decks`. Whether the bonus alone
    keeps pace with the pair, falls back as the threshold alone did, or passes it with nothing
    capping its sharpening, where the pair's threshold held twice the share of its decisions at
    16,000 that it held at 4,000. A decay of a dial waits for this reading (agreed the same day): which
    dial would decay depends on it. Should the bonus alone pass the pair, what holds the
    pair's sharpening back is the threshold, and it is the threshold that a decay would lower,
    not the bonus. A schedule for the threshold was built on 2026-12-15 beside the bonus's,
    so that either arm can follow the reading (`train --logits-threshold-decay FINAL FROM TO`,
    as `--entropy-decay`; a FINAL above the threshold holds fewer decisions back).
  - The drawn bound is the sum because both dials take chance from the first choice. Less than
    their sum is the overlap of two dials that soften the same decisions, and whether that noise
    costs over a long run is what the run is for. More than their sum is a softness neither
    showed alone.

## Readings

Fixed before it runs:

1. **The gates**, at 4,000 and 8,000 updates, as above; at 4,000 the first choice against each
   run of one dial beside them.
2. **At play**, paired with seed B pairing by pairing at each point, at its first choice, each
   suite alike, paying or costing at twice the error; the second deals where a mark is
   confirmed; the drawn answers at 4,000 and 16,000. Beside it, what each dial alone gained
   against seed B from 500 to 4,000 updates; and, without a mark, the same on the lists neither
   side trained on, against batch seven and gen 2's student, measured once the run has made its
   16,000 updates (added on 2026-12-13,
   [the run from nothing's readings](2026-12-11-from-nothing-tournament-lists.md)).
3. **Sureness** on the lineage reading's fixed decisions, scored as the dials' were
   (`analysis/gen-3/from-nothing/sureness/`), at 4,000, 8,000 and 16,000 updates, beside seed B at
   the same points (its 8,000 and 16,000 scored too) and both runs of one dial at 4,000; the
   threshold's held share and the run's own activation at the chain windows over the run.
4. **Exploiters** at 4,000 and 16,000 updates, beside seed B's on the same pairings: how far a
   network softer at every kind of decision is exploited.
5. **The network search** at 16,000 updates, by the value's screen alone
   (`tools/network_search.py --screen`, the screen agreed on 2026-12-14 in
   [the value screen's record](2026-12-12-value-screen.md): two turns on, a bar of 3.09, a lead of
   2 points or more), on the deck seed B's search plays (`quickdraw-plant`), beside seed B's
   network at 16,000 searched the same way (`experiments/commands/from-nothing-search.sh` with
   `SCREEN=agreed`). Changed on 2026-12-14, before it ran, from the search by results with the
   screens beside it that seed B's was: the screen is what the search measures from then on, and
   its L does not compare with a search's by results. Seed B's screen was read along the games
   its search's answers made; searched by the screen alone, its games go on with the screen's
   answers, as the long run's do. Its plays are about a fifth of the decisions of seed B's search
   with the screens beside it.
6. **Against `fourteen-decks`**, without a mark, at each point to 16,000 updates (added on
   2026-12-13, [the run from nothing's readings](2026-12-11-from-nothing-tournament-lists.md)):
   at both homes and on the lists neither trained on, with the fit of the cards each side
   knows (`experiments/commands/from-nothing-fourteen.sh`, RUN and OUT naming the run), beside
   seed B's on the same deals. A cheap reading of how far the run has come at this scale, a
   few minutes a point.

## The gate at 4,000 updates (read on 2026-12-14)

The run reached 4,000 updates of the learner (2.08 million duels) on the CUDA machine as designed
and was measured on the readings' suites and seed B's deals. The gate is `tools/dials_gate.py
--point 4000 --hold drawn`; its output, the run's results and report are in
`analysis/gen-3/from-nothing/dials/both/seed-2016/` (`gate-4000.txt`). The tables pair two runs
pairing by pairing on the same deals, each suite alike (`../paired_play.py`, and its tables with
each arm of one dial in place of seed B; the drawn answers less the first choice from
`../drawn_less_first.py`, `dials/drawn-less-first.txt`).

1. **The gate does not hold: the run goes on to 8,000 updates.** With its answers drawn the pair
   is 6.09 ± 0.40 points under seed B, against 3.04 and 4.23 for the arms of one dial: 1.18 ± 0.56
   less than the two added (7.27), not more. Its first choice, read beside it, holds nothing.

2. **At play the pair is over seed B at every point, and at 4,000 is either dial alone.**

   | Points of winning chance | 500 | 1,000 | 2,000 | 4,000 | 4,000, drawn |
   | --- | --- | --- | --- | --- | --- |
   | Both dials less seed B | +1.07 ± 0.29 | +0.82 ± 0.31 | +2.68 ± 0.32 | +2.66 ± 0.33 | −6.09 ± 0.40 |
   | Both dials less the entropy arm | −0.68 ± 0.27 | −0.24 ± 0.29 | +1.45 ± 0.31 | +0.23 ± 0.31 | −3.05 ± 0.39 |
   | Both dials less the ACH arm | +2.86 ± 0.30 | +1.75 ± 0.31 | +2.37 ± 0.30 | +0.29 ± 0.31 | −1.86 ± 0.38 |

   - Over seed B paying at each point; at 4,000 every suite over it, the pilots' +1.77 ± 0.78 the
     least. From 2,000 to 4,000 its gain over seed B holds (+2.68, +2.66), where from seed 2012 the
     pair's gain over plain narrowed.
   - It does not start as slowly as ACH's arm: over that arm at 500 updates by 2.86 points, under
     the entropy arm there by 0.68, over both at 2,000. At 4,000 the three runs are not told
     apart, each 2.4 to 2.7 points over seed B: at the first choice the two dials do not add.
   - Its marks: the pilots reached at 2,000 updates (between 0.52 and 1.04 million duels) and
     passed at 4,000 (between 1.04 and 2.08 million), confirmed on the second deals, where seed B
     reached and passed them at 4,000; gen 1 and gen 2 not reached. Against its own point before,
     not paired: 56.9%, 56.2% and 53.0% at 1,000, 2,000 and 4,000, seed B's 57.2%, 54.1% and 53.8%.
   - Drawing its answers it plays 7.49 ± 0.39 points under its own first choice, against 4.17 for
     the entropy arm, 5.49 for ACH's, 6.08 for the pair from seed 2012, and seed B's +1.18: drawing
     costs the pair more than any run before it.

3. **The two dials do not compound at 4,000 updates** (the second question). Drawn, the pair costs
   more than either dial alone and less than the two added: they soften some of the same
   decisions. At the first choice at 4,000 it is under neither dial alone, and over neither. On the
   way its start is near the entropy arm's, not ACH's slow one, and it is over both at 2,000.

The first question is the run's to 16,000 updates. At 8,000 the second gate reads its first choice
against seed B. The exploiters at 4,000 are made with those at 16,000, after the run, and the
sureness at 4,000 is scored with the points after it.

## The gate at 8,000 updates (read on 2026-12-14)

The run reached 8,000 updates of the learner (4.16 million duels) and was measured as at 4,000, and
the ACH arm, gone on from its 4,000 updates on the development machine, the same way at 8,000. The
gate is `tools/dials_gate.py --point 8000 --hold first-control` (`gate-8000.txt`). The pair less the
ACH arm is `../paired_play.py` with that arm in seed B's place (`dials/long_run_play.py`); how a lead
moved is each pairing's lead at 8,000 less its lead at 4,000, on the same deals; each run's own step
from one point to the next is `../own_steps.py` (`dials/own-steps.txt`, the four fixed opponents'
suites alike, the lists left out).

1. **The gate does not hold: the run goes on to 16,000 updates.** At its first choice the pair is
   1.58 ± 0.32 points over seed B, every suite over it, batch seven's +1.15 ± 0.72 the least and
   the lists' +2.31 ± 0.53 the most.

2. **Both leads over seed B narrowed alike from 4,000 updates; the pair and the ACH arm are still
   not told apart.**

   | Points of winning chance | 4,000 | 8,000 | 8,000 less 4,000, paired |
   | --- | --- | --- | --- |
   | Both dials less seed B | +2.66 ± 0.33 | +1.58 ± 0.32 | −1.07 ± 0.45 |
   | The ACH arm less seed B | +2.36 ± 0.32 | +1.29 ± 0.32 | −1.07 ± 0.44 |
   | Both dials less the ACH arm | +0.29 ± 0.31 | +0.29 ± 0.32 | +0.00 ± 0.45 |

   - Each lead narrowed by 2.4 times its error, to be confirmed at 16,000. They narrowed by the
     same 1.07 points and the pair against the ACH arm did not move: what narrowed them lies in
     seed B, the control both share, or in what the two dials share, not in the pair alone.
   - Seed B's own step from 4,000 to 8,000 was the larger: +4.96 ± 0.38 points against the four
     fixed opponents, more than its step before and after it (+3.83 ± 0.36 from 2,000, +3.15 ± 0.35
     to 16,000). The pair's was +3.78 ± 0.37, about its step before (+3.90); the ACH arm's
     +3.61 ± 0.38, after +6.09 from 2,000. Against its own point before, not paired: the pair
     54.0%, the ACH arm 54.2%, seed B 54.6%. A seed B low at 4,000 on these deals would account
     for part of the narrowing; both dials learning against drawn selves that err more than seed
     B's would account for it too (each run's drawn answers less its first choice at 4,000: the
     pair −7.49, the ACH arm −5.49, seed B +1.18).
   - Counted in seed B's training the leads hold better than in points, as seed B gains less with
     each doubling. At 8,000 the pair is 0.45 of seed B's step from 8,000 to 16,000 over it
     (+3.52 ± 0.30 on the same suites): it plays as seed B would at some 10,900 updates, 1.37
     times its own. At 4,000 it was 0.51 of seed B's step to 8,000 (+5.20 ± 0.32): some 5,700
     updates, 1.43 times. The ACH arm: 1.29 times at 8,000, 1.37 at 4,000.
   - On the lists neither side trained on, measured for the ACH arm at each point, its lead over
     seed B narrowed the same way: +1.03 ± 0.54 against batch seven and +0.60 ± 0.54 against gen
     2's student at 8,000, from +2.29 ± 0.54 and +1.22 ± 0.53 at 4,000.
   - Marks at 8,000: the pilots passed, as at 4,000; gen 1, gen 2's student and gen 2's champions
     reached by none of the pair, the ACH arm and seed B. The pair's share against the pilots,
     batch seven, the student, the champions and on the lists: 59.8%, 41.5%, 38.9%, 37.7%, 58.6%;
     seed B's 58.0%, 40.4%, 37.4%, 36.5%, 56.3%.

3. **The constant bonus does not hold the pair back at 8,000 updates.** The ACH arm went on as the
   control for it. The pair's drawn answers, which its own duels and its past selves play in
   training, err more than the ACH arm's; had learning against them cost the pair, its first choice
   would have fallen behind the ACH arm's between 4,000 and 8,000. It kept pace.

The first question is read at 16,000 updates, where seed B's step from 8,000 is measured
(+3.15 ± 0.35 against the four fixed opponents) and the pair's and the ACH arm's are to come.

## At 16,000 updates, at play (read on 2026-12-15)

The run reached 16,000 updates of the learner (8.32 million duels) and was measured as at 8,000,
its answers drawn as at 4,000; the ACH arm, gone on beside it on the development machine, the same
way. Read with the tools of the gate at 8,000; how a lead moved is each pairing's lead at the later
point less its lead at the earlier, on the same deals (`dials/lead_change.py EARLY LATE`), and each
network's drawn answers less its first choice is `dials/drawn_less_first.py`
(`dials/drawn-less-first.txt`); the readings are in `dials/long-run-16000.txt`. The search, the
exploiters, sureness, the pair on the lists neither side trained on and against `fourteen-decks`
are read apart.

1. **The pair's lead over seed B held from 8,000 updates and the ACH arm's did not: at 16,000 the
   pair is over the ACH arm.**

   | Points of winning chance | 4,000 | 8,000 | 16,000 | 16,000 less 8,000, paired | 16,000 less 4,000, paired |
   | --- | --- | --- | --- | --- | --- |
   | Both dials less seed B | +2.66 ± 0.33 | +1.58 ± 0.32 | +1.29 ± 0.32 | −0.29 ± 0.43 | −1.37 ± 0.44 |
   | The ACH arm less seed B | +2.36 ± 0.32 | +1.29 ± 0.32 | +0.26 ± 0.33 | −1.03 ± 0.42 | −2.11 ± 0.44 |
   | Both dials less the ACH arm | +0.29 ± 0.31 | +0.29 ± 0.32 | +1.03 ± 0.32 | +0.74 ± 0.44 | +0.74 ± 0.44 |

   - The pair pays at 16,000, 4.0 times its error, every suite over seed B but the student's
     (+0.15 ± 0.75): the pilots +1.90 ± 0.73, batch seven +1.88 ± 0.82, the champions
     +1.28 ± 0.75, the lists +1.24 ± 0.52. Its narrowing from 4,000 is confirmed (3.1 times the
     error) and lies between 4,000 and 8,000; from 8,000 it held.
   - The ACH arm is not told apart from seed B at 16,000: its lead narrowed again from 8,000 (2.4
     times the error), from 4,000 by 4.8 times. On the lists neither side trained on it is now
     under seed B against batch seven, −1.37 ± 0.53 (to be confirmed), and not told apart against
     gen 2's student, −1.07 ± 0.55, from +1.03 ± 0.54 and +0.60 ± 0.54 at 8,000.
   - The pair over the ACH arm pays for the first time, 3.2 times its error: the pilots
     +1.21 ± 0.72, batch seven +1.64 ± 0.75, the student +1.19 ± 0.74, the lists +1.27 ± 0.52,
     the champions −0.15 ± 0.81.

2. **From 8,000 to 16,000 the pair learned as fast as seed B, the ACH arm more slowly.** Each run's
   own step against the four fixed opponents: seed B +3.15 ± 0.35, the pair +3.05 ± 0.38, the ACH
   arm +2.39 ± 0.35 (on the five suites of the leads +3.52, +3.22, +2.48). Against its own point
   before, not paired: the pair 51.8%, the ACH arm 52.4%, seed B 52.7%. At 8,000 two accounts of
   the narrowing of both leads were open: seed B low at 4,000 on these deals, or both dials learning
   against drawn selves that err more than seed B's. Neither accounts for what came after: seed B's
   4,000 is no part of a step from 8,000, and the pair, whose drawn answers erred more than the ACH
   arm's at 4,000, kept pace with seed B where the ACH arm fell behind it. Whether the ACH arm grew
   surer again is read in sureness at 16,000.

3. **Drawn, the two dials are alike at 16,000.** With their answers drawn the pair is 5.79 ± 0.41
   points under seed B (6.09 at 4,000) and the ACH arm 6.07 ± 0.43 (4.23 at 4,000); the pair less the
   ACH arm +0.28 ± 0.40, not told apart (−1.86 ± 0.38 at 4,000). Each network's drawn answers less
   its first choice at 16,000: the pair −5.93 ± 0.41 (−7.49 at 4,000), the ACH arm −5.23 ± 0.40
   (−5.49), seed B +1.17 ± 0.38 (+1.18).

4. **Counted in seed B's training.** Seed B stops at 16,000, so the step of its next doubling is
   not measured. Taken as its last, +3.52 ± 0.30 from 8,000 on the five suites, the pair at 16,000
   is 0.37 of it over seed B: it plays as seed B would at some 20,600 updates, 1.29 times its own
   (1.37 at 8,000, 1.43 at 4,000). Seed B's step shrank from +5.20 to +3.52 over its last two
   doublings, and a smaller next step would count the pair further ahead. The ACH arm: 1.05 times.

5. **Marks at 16,000 as at 8,000:** the pilots passed; gen 1, gen 2's student and gen 2's champions
   reached by none of the pair, the ACH arm and seed B. The pair's share against the pilots, batch
   seven, the student, the champions and on the lists: 62.7%, 45.3%, 41.2%, 40.9%, 62.5%; the ACH
   arm's 61.5%, 43.7%, 40.0%, 41.0%, 61.3%; seed B's 60.8%, 43.4%, 41.1%, 39.6%, 61.3%.

The first question at play: over 16,000 updates what the dials paid at 4,000 narrowed by 8,000 and
then held with both dials, where with ACH's threshold alone it went on narrowing to nothing. The
constant bonus does not hold the pair back by 16,000: its step from 8,000 is seed B's, and its lead
over the ACH arm grew from +0.29 to +1.03.

## At 16,000 updates, sureness (read on 2026-12-15)

On the lineage reading's fixed decisions as the dials' were read: the pilots' games played again,
each decision scored by seed B at 8,000 and 16,000 updates, the pair at 4,000, 8,000 and 16,000 and
the ACH arm at 8,000 and 16,000 (`analysis/gen-3/from-nothing/sureness/scripts/score_points.py`, into
`long-run-seed-2016-pilots.jsonl`), joined with seed B's and the ACH arm's scores at 4,000; 1,856
games of 67 decks, every decision the same in the five files. Read by `scripts/read_long_run.py`
(`read_dials.py` at these points, the pair in the entropy arm's place; `sureness/long-run.txt`), each
step from seed B with its error over the games resampled. The threshold's held share is the share of
decisions it held in training, over the last hundred updates before each point of the ring's last run
(`r3`), whose checkpoints are the points'.

1. **The pair stays far less sure than seed B at every kind of decision, at the chain windows ever
   further from it.** The others together under one in a million:

   | % of the decisions of the kind | 4,000 | 8,000 | 16,000 | 16,000, less seed B |
   | --- | --- | --- | --- | --- |
   | Chain windows: seed B | 17.2 | 25.0 | 29.2 | |
   | the pair | 0.1 | 0.4 | 1.0 | −28.2 ± 1.1 |
   | the ACH arm | 5.8 | 6.1 | 10.1 | −19.1 ± 0.9 |
   | Yes or no: seed B | 61.6 | 63.0 | 54.1 | |
   | the pair | 10.2 | 18.7 | 12.9 | −41.2 ± 1.5 |
   | the ACH arm | 38.9 | 45.5 | 49.1 | −5.0 ± 1.7 |

   At the Main Phase's commands and the battle decisions with an attack offered neither dial
   collapses any (0.1% or less), where seed B does at 4.1% and 10.0% at 16,000.

2. **The ACH arm drew nearer seed B where its lead at play faded.** Its first choice at 99.9% or
   more: at yes or no 85.4% at 16,000 against seed B's 79.7%, surer than seed B (+5.6 ± 1.2), from
   91.4% against 94.6% at 4,000; at the battle decisions with an attack offered 2.4%, 12.8% and 14.1%
   at the three points (seed B 38.6%, 42.7%, 38.7%); at the chain windows 39.4%, 40.3% and 45.5%
   (seed B 52.2%, 62.0%, 65.2%). The pair's at 16,000: 63.1% at yes or no, 7.1% in battle, 21.9% at
   the chain windows. The two readings are side by side, not cause and effect.

3. **The threshold held as much of the ACH arm's decisions throughout, and more of the pair's as it
   trained.** The ACH arm's held share was 21.4%, 20.1% and 21.4% of all decisions at the three
   points (28.8%, 25.9%, 28.6% of the chain windows' first decisions; about 40% at yes or no); the
   pair's 4.6%, 7.2% and 9.2% (5.6%, 9.0%, 12.8% at the chain windows): with the bonus the network
   presses on the threshold more with each doubling, while staying less sure than the ACH arm.

4. **Activating at the chain windows, the pair most.** Its mean chance of activating at the fixed
   chain windows 26.7%, 23.5% and 23.4% at the three points; seed B's 16.6%, 13.6%, 12.0%; the ACH
   arm's 15.6%, 15.2%, 13.6% (the pilots activate at 11.1%, batch seven 14.6%). At the opponent's
   attack the pair stands nearer the pilots than seed B with Waboku (−21.5 ± 3.6 points of distance),
   Book of Moon, Call of the Haunted and the control Swift Scarecrow; the ACH arm further than seed B
   with Waboku, Book of Moon and Mirror Force.

The first question's other half: over 16,000 updates the pair stays less sure than seed B at every
kind of decision.

## At 16,000 updates, the search, the exploiters and beyond the readings' suites (read on 2026-12-15)

Readings 4, 5 and 6 and the lists neither side trained on, each beside seed B on the same deals or
pairings (`analysis/gen-3/from-nothing/dials/`: `compare-search-16000.txt`, `exploit-compare.txt`,
`unseen-pair.txt`, `unseen-pair-less-ach.txt`, `fourteen-pair.txt`, `fourteen-ach.txt`, each by the
script of its name).

1. **The search finds as much in the pair as in seed B, in answers the pair gives more chance.**
   By the value's screen alone on `quickdraw-plant`'s 514 deals against batch seven held, game by
   game on the same deals:

   | | Seed B at 16,000 | The pair at 16,000 | The pair less seed B |
   | --- | --- | --- | --- |
   | Won, plain and searched | 75.4%, 89.9% | 75.0%, 88.9% | −0.39 ± 1.90, −0.97 ± 1.50 |
   | L, points a game | +13.35 ± 1.05 | +13.14 ± 1.06 | −0.21 ± 1.31 |
   | F | 81% | 55% | |
   | L in answers it gave under one in a million | +3.16 (260 decisions) | +0.14 (6) | −3.02 ± 0.41 |
   | The same, from 0.01 to 0.2 | +2.89 (255) | +7.55 (598) | |
   | L where its first choice was at 0.999 or more | +4.66 (394) | +1.33 (68) | |

   The leads are the same moves in both, Pass to Activate at the chain windows the largest (+2.92
   and +2.81 points a game; Enemy Controller, Book of Moon and Compulsory Evacuation Device in both),
   then the Main Phase's summons. The pair's first choice is no nearer the search's answers on
   this deck than seed B's; what the dials took away is the depth at which those answers lay.
2. **As exploitable as seed B.** Six exploiters from batch seven against each network held, pooled:
   the pair +6.14 points at 4,000 against seed B's +5.54 (+0.60 ± 0.41), +5.86 at 16,000 against
   +5.64 (+0.23 ± 0.43), not told apart at either point, and neither falling from 4,000 to 16,000
   (the pair +5.6 ± 0.3 at 2,000). The pairings at 16,000: the pair +2.9 to +8.1, seed B +2.5 to
   +7.5. A network softer at every kind of decision is no easier to exploit.
3. **On the lists neither side trained on, the pair's lead faded to nothing by 16,000.** Pairing by
   pairing on the same deals, against batch seven and gen 2's student pooled, without a mark:
   +2.88 ± 0.35 points at 500 updates, +0.68 ± 0.37 at 1,000, +2.38 ± 0.38 at 2,000,
   +2.15 ± 0.38 at 4,000, +0.83 ± 0.39 at 8,000 and +0.35 ± 0.37 at 16,000 (+0.17 ± 0.52 against
   batch seven, +0.53 ± 0.54 against the student). On the readings' suites at 16,000 it is
   +1.29 ± 0.32; the two are not told apart from each other (+0.94 ± 0.49, not paired). The ACH
   arm fell under seed B there, and the pair is over it at 16,000 (+1.57 ± 0.37), where at 4,000
   and 8,000 the two were alike (+0.40, +0.01).
4. **Against `fourteen-decks`, without a mark, the same.** The pair less seed B at 16,000:
   +0.31 ± 1.05 on five of `fourteen-decks`' decks, +0.50 ± 0.95 on five of the network's lists,
   +0.83 ± 0.49 on the lists unseen; over seed B by 0.7 to 3.7 points from 500 to 2,000 updates,
   by −0.3 to +2.6 at 4,000 and +0.3 to +1.2 at 8,000. The ACH arm within a point of seed B at every point measured (−0.34, −0.88,
   −0.69 at 16,000).

So at 16,000 the pair's gain is about a point where it was measured with a mark and under a point
beyond, not told apart from nothing there. The dials leave the search as much to find and
the exploiters as much to take, and move what the search finds from answers the network ruled out
to answers it draws.

## The entropy arm at 16,000 updates (read on 2026-12-16)

The entropy arm went on from its 4,000 updates to 16,000 on the development machine, its four runs
copied byte for byte and its pins moved (`--new-pins`), and was measured at 8,000 and 16,000 as the
pair and the ACH arm were, its answers drawn at 16,000, on the lists neither side trained on and
against `fourteen-decks`. Read by `dials/entropy_long_run.py` (`dials/entropy-long-run-16000.txt`:
the pair less the entropy arm and the entropy arm less the ACH arm at play and drawn, how each lead
moved, each network's drawn answers less its first choice, the unseen lists, `fourteen-decks`),
`../paired_play.py dials/entropy/seed-2016` (the arm less seed B) and `../own_steps.py`; sureness by
`sureness/scripts/score_points.py` at 8,000 and 16,000 (`long-run-entropy-seed-2016-pilots.jsonl`)
and `read_long_run_entropy.py`, `read_long_run.py` with the entropy arm in the ACH arm's column
(`sureness/long-run-entropy.txt`), the same 1,856 games.

1. **The bonus alone keeps pace with the pair: from 4,000 updates on the two are not told apart at
   play.**

   | Points of winning chance | 4,000 | 8,000 | 16,000 | 16,000 less 4,000, paired |
   | --- | --- | --- | --- | --- |
   | The entropy arm less seed B | +2.42 ± 0.32 | +1.76 ± 0.32 | +1.41 ± 0.33 | −1.01 ± 0.45 |
   | Both dials less the entropy arm | +0.23 ± 0.31 | −0.18 ± 0.32 | −0.12 ± 0.32 | −0.36 ± 0.43 |
   | The entropy arm less the ACH arm | +0.06 ± 0.31 | +0.47 ± 0.31 | +1.16 ± 0.33 | +1.10 ± 0.44 |

   - The entropy arm pays at every point (+1.75 ± 0.28 at 500 updates, +1.06 and +1.23 at 1,000 and
     2,000); at 16,000 the pilots +1.88 ± 0.73, batch seven +0.87 ± 0.80, the student +1.19 ± 0.77,
     the champions +2.03 ± 0.79, the lists +1.10 ± 0.53. Its lead narrowed from 4,000 as the pair's
     did (2.2 times the error, to be confirmed), by 0.66 ± 0.43 to 8,000 and 0.35 ± 0.43 from there.
   - Its own step against the four fixed opponents: +4.35 ± 0.38 from 4,000 to 8,000 and +2.94 ±
     0.37 from 8,000 to 16,000 (seed B +4.96 and +3.15, the pair +3.78 and +3.05, the ACH arm +3.61
     and +2.39). Against its own point before, not paired: 54.4% at 8,000, 52.0% at 16,000.
   - Over the ACH arm at 16,000 by 3.5 times the error, as the pair is: the threshold alone is the
     dial that faded.
2. **Drawn, the bonus alone plays better than the pair.** With its answers drawn at 16,000 the
   entropy arm is 3.71 ± 0.40 points under seed B (3.04 at 4,000), the pair 2.08 ± 0.38 under the
   entropy arm (3.05 at 4,000) and the entropy arm 2.36 ± 0.40 over the ACH arm. Each network's drawn
   answers less its first choice: the entropy arm −4.04 ± 0.40 at 16,000 (−4.17 at 4,000), the pair
   −5.93, the ACH arm −5.23, seed B +1.17.
3. **In sureness the bonus alone is as far from seed B as the pair.** The others together under one
   in a million at 16,000: at the chain windows 1.4% of them (0.5% and 0.8% at 4,000 and 8,000),
   the pair 1.0%, seed B 29.2%; at yes or no 19.4%, the pair 12.9%, seed B 54.1%; at the Main
   Phase's commands and the battle decisions with an attack offered 0.1% and 0.8%, against seed B's
   4.1% and 10.0%. Its first choice at 99.9% or more: at the chain windows 23.1% (the pair 21.9%,
   seed B 65.2%), in battle 15.5% (7.1%, 38.7%), at yes or no 57.8% (63.1%, 79.7%). Its mean chance
   of activating at the chain windows 22.5% (the pair 23.4%, seed B 12.0%, the pilots 11.1%); at the
   opponent's attack nearer the pilots than seed B with Waboku (−13.1 ± 2.9 points of distance),
   Call of the Haunted, Book of Moon and the control Swift Scarecrow, further with the control
   Battle Fader (+14.1 ± 4.9) and Mystical Space Typhoon (+6.7 ± 1.1), which the pilots never
   activate there. Without the threshold nothing in it sharpened past the pair.
4. **On the lists neither side trained on, its lead faded as the pair's did.** Against batch seven
   and gen 2's student pooled, the entropy arm less seed B: +1.29 ± 0.34 at 500 updates, +2.14 ±
   0.37 at 4,000, +0.97 ± 0.38 at 8,000 and −0.02 ± 0.38 at 16,000; the pair less the entropy arm
   +0.37 ± 0.37 at 16,000, the entropy arm less the ACH arm +1.20 ± 0.38.
5. **Against `fourteen-decks`, the same.** The entropy arm less seed B at 16,000: +2.16 ± 0.94 on
   five of `fourteen-decks`' decks (25 pairings, to be confirmed), −0.03 ± 0.97 on five of the
   network's lists, +0.85 ± 0.47 on the lists unseen; the pair less the entropy arm −1.84 ± 1.03,
   +0.53 ± 0.93 and −0.02 ± 0.47.

The third question: the bonus carries the pair's gain over a long run. It keeps pace with the pair at
play, neither falling back as the threshold alone did nor passing it, it is as unsure, and drawn it
plays better. Beside the bonus the threshold adds nothing at the first choice and costs drawn.

## What it decides

Whether gen 3's runs from nothing take both dials, one or neither, and whether the bonus needs a
schedule. Read on 2026-12-16: one, the bonus at 0.03, which carries the pair's gain at play over the
16,000 updates and plays better drawn; the threshold adds nothing beside it. Whether the bonus needs
a schedule is not settled by it: within 16,000 updates the turn a schedule would answer does not
show, the bonus's own step from 8,000 not told apart from seed B's (+2.94 against +3.15) and its
lead not told apart from its lead at 8,000 (−0.35 ± 0.43). An arm with a decay, should one be run,
decays the bonus (`train --entropy-decay`) and goes on from the entropy arm; the threshold's
schedule is not needed.

With [the dials from a second seed](2026-12-13-dials-second-seed.md), whether the dials' gain at
4,000 updates was the recipe's or seed B's start's. That record, read on 2026-12-14, found it the
recipe's: from seed 2012 both dials pay over plain at every point from 1,000 updates (+1.44 ± 0.32
points at 4,000), so this run reads the recipe.

The drawn answers' cost is no concern at play, which draws none (agreed on 2026-12-14). Each dial
plays 5 to 7 points worse drawing its answers than at its first choice, against the same deals with
the networks against it drawing theirs: the entropy arm −4.17 ± 0.40 at 4,000 updates, the ACH arm
−5.49 ± 0.39, the pair from seed 2012 −6.08 ± 0.40, where seed B gains +1.18 ± 0.37 at 4,000 and
+1.17 ± 0.38 at 16,000 and plain from seed 2012 −0.24 ± 0.34 (`analysis/gen-3/from-nothing/
dials/drawn-less-first.txt`): both dials keep chance on answers other than the first choice, and
drawing plays them. What is watched is training: the run plays its own duels and its past selves
drawing, so it learns against a copy of itself that errs more, which would show as its first
choice's growth slowing or turning against seed B's and the ACH arm's over the same stretch, and as
holes the exploiters find at 16,000.

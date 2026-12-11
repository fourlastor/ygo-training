# A tail of self-play after the distillation, the teachers held

**Status:** INVALIDATED (withdrawn on 2026-12-12, before it ran: gen 2 ends with the
distillation of every deck; see the last section)

**Proposed:** 2026-12-03, after Distral (Teh et al., 2017), as the step after gen 2's
distillation of every deck where its student still keeps less than its champions' gains
([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md),
its next step). Agreed the same day to try it first on the student that the 256 champions'
readings keep, before the distillation of every deck takes a tail of its own, a much longer
run. Its design
and readings were agreed the same day, before it runs; only its student waits on the 256's
readings.

**Last updated:** 2026-12-12 (withdrawn before it ran)

The question:
- After the distillation, does a tail of self-play with PPO's policy term on, each seat still
  held to its deck's champion, bring the student nearer its champions' gains than the same
  continuation with the term off?

## Why

- **The student keeps part of the gains.** At 128 decks, batch seven's network twice as wide
  kept 0.84 of its champions' gains. At 256 decks, `16m` keeps 0.79.
- **The distillation imitates.** It spends the student's room on matching the teachers
  everywhere, while a reward spends it where duels are won. The student is short of room: at
  128 decks the same network twice as wide kept 0.84 against 0.69.
- **Gen 1 went from a copy to PPO**: 7.6 ± 0.1 points over the copy on the pairings
  ([2026-10-28](2026-10-28-seventy-one-champions.md)). That took 20,160 updates, from a copy
  of recordings, with nothing held to the champions.
- **The nearest run.** Batch four's PPO went on, mostly on its new decks, with the seventy-one
  held to `seventy-one-champions` in their duels with each other
  ([the expanded pool](2026-11-02-expanded-pool.md)).
  - Their mirrors rose from 1.6 points under it to 0.9 under. The divergence from it barely
    moved, from 0.060 to 0.056.
  - No arm without the hold ran beside it.
- **Never run.** Every student so far, of 16, 64, 128 and 256 teachers, was distilled with the
  policy term off. This run was the active record's first design (2026-11-17), set aside the
  same day for distillation alone.
- **Against.** A deck gets little PPO of its own.
  - In 1,024 updates of 520 duels, each of the 256 decks takes the learner's seat some 2,080
    times.
  - A champion reaches 0.45 of its gain at 960 updates after 120 updates, some 62,000 duels.
  - So a gain would come from where the student spends its room, not from PPO learning a deck
    anew.

## Design

- **The student** is `37m-record` at 4,096 updates, from that checkpoint and its optimizer's
  state. Chosen on 2026-12-09 of the three the 256 champions' readings kept: it keeps the most
  of the champions' gains (0.85), at the width the distillation of every deck is made at.
- **Two arms** from it, the same in all but PPO's policy term:
  - `tail`: the term on;
  - `control`: the term off, the distillation continued. `16m` still rose +0.44 ± 0.02 points
    over its second 2,048 updates, so more distillation alone gains too.
- **Their duels** are the distillation's own:
  - 520 an update, the student in both seats and both seats learning;
  - the champions' decks in the learner's seat, the other seat by cluster;
  - each seat held to its deck's champion, a deck without one to batch seven's network, at
    the hold's weight of 1;
  - training seed 2012, a rate of 1e-4.

  They are played anew, the teachers answering live: the record of the teachers' duels holds
  the recorded student's answers, and PPO's term needs the student's own.
- **Length**: 1,024 updates, read at 512 and 1,024.
- **Measured** on a quarter of the games, the rule from the experiment after the 256 students
  ([How small a student's measure can be](2026-12-02-student-measure-budget.md)):
  - each taught deck plays 4 games against each deck met, on the first four of the deals its
    champion's measure played;
  - the rest of the pool is 64 decks, four of each cluster, each playing 4 games against each
    deck met;
  - a mark nearer than a quarter of a point is measured longer, up to the full sixteen games.
- **Head to head beside it**: `tail` against `control` on a deck of each cluster, each in both
  seats. The measure plays against batch seven, and self-play teaches the student to beat
  itself.

## What is told (fixed before it runs)

For each arm at 512 and at 1,024 updates, the 256 decks pooled and by cluster:
- the share of the champions' gains it keeps, and its gain over the student at 4,096;
- `tail` less `control`, paired by deal;
- the rest of the pool, against the student at 4,096;
- `tail` against `control` head to head;
- over the updates: the divergence from the teachers, the entropy of the duels, and the
  training duels won.

## What it decides (fixed before it runs)

`L` is what the student at 4,096 falls short of its champions' gains, the 256 decks pooled
(`37m-record`: some 0.9 points, 0.15 of the champions' +6.11).
- **Pays.** `tail` is over `control` at 1,024 updates by a quarter of `L` or more and by two
  standard errors, and the rest of the pool is not under `control` by half a point and two
  standard errors. The distillation of every deck then carries a tail, its length and its
  hold's weight designed on this reading.
- **A cost.** `tail` is under `control` by two standard errors.
- **Not the lever.** Neither, and `tail` within a tenth of `L` of `control`.
- **Not decided.** None of these.

## Where and when

- On the development machine's card, once the 256 students are read and the student is
  chosen, while the distillation of every deck runs on the CUDA machine (agreed on
  2026-12-03). Its reading decides that run's tail, so it is needed by the run's end, not its
  start. Until the run starts, the CUDA machine makes champions.
- Agreed on 2026-12-09: after the Rogue Duelist batch on the same card
  ([Rogue Duelist's decks](2026-12-08-rogue-duelist-batch.md)), so that batch can be offered
  to that game sooner. The distillation of every deck runs for days; this reading is needed
  only by its end.
- Agreed on 2026-12-11: after that batch's twin with their lists alone, on the same card
  ([its record](2026-12-11-rogue-duelist-theirs-alone.md)). The distillation of every deck,
  faster than reckoned, then ends before this reading, and its tail waits for it; the CUDA
  machine times runs from nothing meanwhile (docs/gen-3-candidates.md, 27).
- The two arms one after the other: each holds the 256 teachers on the card, which a 16M
  student's distillation filled to 8.8 GB of 12. Kept to the cards' rows (from 2026-12-07), a
  teacher takes 6.3 MiB, 1.6 GiB for the 256. Then their measures. The arms' hours are timed on
  their first updates.

## Built, and to build before it runs

- **Built**: `experiments/commands/champions-distilled.sh` takes `FROM` and `FROM_POINT`. A
  student's run goes on from its checkpoint and optimizer's state, its updates counted from
  the distillation's start, as `cluster-champions.sh`'s are. Decks without a champion are
  still held to `START`. `many-teachers.sh` (`STUDENT_FROM`, `STUDENT_FROM_POINT`,
  `STUDENT_POLICY_LOSS_WEIGHT`; the last was fixed at 0) and `teachers-256.sh` (`FROM`,
  `FROM_POINT`, `POLICY_LOSS_WEIGHT`) pass them through.
- **Tried** on the development machine's processor, with the step fork's six champions as
  teachers and 8 duels an update. A student of two updates from batch seven's network, then a
  tail of two more from its second checkpoint: the tail's checkpoints follow the student's
  (`model-82802` after `model-82801`), with the policy term at 1 against the student's 0.
- **Built on 2026-12-09**:
  - The quarter measure, which the distillation of every deck takes too
    (`tools/deck_clusters.py`). `cut-suite` keeps a champion's suite's case of the decks met
    alone at 4 games, so a student plays the first four of the champion's deals. `others
    --per-cluster 4` draws the rest's 64 decks, and `suite --held-games 0` leaves out the
    case of the decks held out. The report reads the `before` measures on the student's
    deals alone (`shares`, `first_deals`), checked against each opponent's tally.
  - Checked on the development machine's processor: four games of a champion's suite against
    its first twelve decks met ended all 48 as its measure's first four deals had. Cut to
    the first four deals, `37m-record` at 4,096 updates keeps 0.848 of the gains
    (+0.60 ± 0.05 points over three quarters) against 0.850 on all sixteen (+0.61 ± 0.02).
  - The command: `experiments/commands/self-play-tail.sh` (the arms through
    `teachers-256.sh` with `FROM`, their measures, the student at 4,096 on the rest's decks,
    the head to head on the first test deck of each cluster, the report). With `GAMES=16`
    it measures the full sixteen games where a reading is near its mark.
  - The report: `tools/self_play_tail_report.py`. `L` is read on the full measures, the
    rest on the first four deals. The marks are read as the experiment's other marks are:
    **pays** where `tail` less `control`, less two of its standard errors, is a quarter of
    `L` or more, and the rest less two of its errors is not half a point under; **a cost**
    where `tail` less `control`, plus two errors, is under nothing; **not the lever** where
    neither, and `tail` less `control` is within a tenth of `L`. A reading within a quarter
    of a point of one of these marks is reported as one to be measured longer.
  - Run on the 256 students' own measures, two of `37m-record`'s checkpoints standing in for
    the arms, the report gives `L` at +0.91 ± 0.03 points.
- **Before it runs**: on the development machine, the student's checkpoint at 4,096 updates
  with its optimizer's state and its mean, copied from the CUDA machine; the teachers and
  the 256's measures are there.

## Withdrawn (2026-12-12)

Agreed on 2026-12-12, before it ran: gen 2 ends with the distillation of every deck, and
nothing is trained further on its line.
- Gen 3 starts from nothing, not from gen 2 (agreed on 2026-12-11,
  [where batch seven's sureness was made](2026-12-11-lineage-sureness.md)). Gen 2's networks
  carry the copies' sureness, and gen 2 stays what the run from nothing is read against.
- This trial decided whether the distillation of every deck takes a tail. With gen 2 ended
  at the distillation, it has nothing to decide.
- Nothing of it ran. What was built for it stays: the quarter measure, which the
  distillation of every deck takes; `FROM` and `FROM_POINT` in `champions-distilled.sh`;
  `experiments/commands/self-play-tail.sh` and `tools/self_play_tail_report.py`.
- The distillation's student is read instead for its sureness beside batch seven's line
  ([the active record](2026-11-17-champions-distilled.md), the student's sureness).

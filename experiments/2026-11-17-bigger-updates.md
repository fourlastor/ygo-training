# Bigger updates: twice the duels an update

**Status:** COMPLETED (read on 2026-11-18 and closed the same day: equivalent)

**Proposed:** 2026-11-16

**Activated:** 2026-11-17, its run started on the CUDA machine that morning; the only
active record since [The expanded pool](2026-11-02-expanded-pool.md) was closed the same
day, whose record held it until then. **The design and reading were fixed and confirmed
before anything was built.**

**Last updated:** 2026-11-18 (closed; read the same day: equivalent, −0.13 ± 0.08 points;
on 2026-11-17 the
larger arm stopped five times by the card's memory beside the smaller, to go on alone
after it, and moved word for word from the expanded pool's record before that)

## Bigger updates (design and readings fixed on 2026-11-17, before anything was built)

Whether one run can be shared by several machines: each playing part of an update's duels
with the network as it stands, one of them taking the update from all of them. That pays
only where an update of more duels learns as much for the duels it plays, which the
measured noise of a step says it should (an update of 520 duels is some 2.5% signal, its
noise scale some 20,000 duels: [The signal of an update](2026-10-22-update-signal.md)), as
long as the answers played by a network a few more steps behind do not cost it. Agreed on
2026-11-16 to try it on the CUDA machine alone before any card is bought or anything of the
kind is built, and the design and readings confirmed before anything was built.

- **Two arms**, the first half of batch seven again at today's pins, from batch six's
  `pooled` mean at 7,680 updates, with batch seven's 113 new decks, old decks, distillation
  and settings (`experiments/commands/pool-batch-seven.sh`):
  - `520`: 1,920 updates of 520 duels, as batch seven ran them, a checkpoint every 60;
  - `1040`: 960 updates of 1,040 duels, the same duels played, in minibatches of 512 as
    `520`'s, so as many steps of the optimizer; twice the duels in flight; a checkpoint
    every 30.
  Both at once through MPS (`experiments/commands/bigger-updates.sh`), a run stopped by the
  card's memory going on from its last checkpoint.
- **Measured** by each arm's mean of its last six checkpoints, at its end and at its half
  (the same duels played for both, 156,000 duels each mean), and by the start: each new deck
  against the start at each of the 433 old decks, 4 games a pairing from both seats, some
  196,000 games, the same deals for every network.

Reading, fixed before anything was built:

1. *A bigger update learns as much for the duels it plays*: `1040` at its end against
   `520` at its end, game by game on the same deals: **equivalent** when `1040` is no more
   than 0.5 points under by two standard errors (batch seven's new decks had gained 2.17
   points there: `1040` keeping three quarters of it or more); **worse** when 0.5 points or
   more under by two; otherwise not told apart.

Told beside it: the same at half; each arm against the start; the seconds an update of each
on the CUDA machine; the clip fraction and the policy's divergence in an update, how far its
later minibatches are from the network that played them.

What follows: equivalent, a second machine is worth a card and the build of actors and a
learner; worse, more cards serve more runs at once and not a long one.

Started on the CUDA machine on 2026-11-17 at 8ad67d0f, `520` ran alone: the trainer took
at most 1,024 duels an update, the run of duel seeds each update owned, and refused
`1040` at once. From f75f67d2 an update of more than 1,024 duels owns the power of two
that holds them, 2,048 seeds for 1,040, and one of 1,024 or fewer is dealt exactly as
before. Stopped at `520`'s update 98 and started again the same morning with both arms at
once, `520` going on from its checkpoint: its seconds an update are of 98 updates alone
and the rest beside `1040`.

On 2026-11-17 `1040` was stopped five times by the card's memory beside `520`, from 14:00
to 14:47, `520` holding 6.3 to 6.9 GB of the card's 11.6 and `1040` asking 1.2 GB more
each time, and its tries ran out. `520` goes on alone to its end, and `1040` alone
from its last checkpoint after it, and the measure and report after that, on the same
deals (the CUDA machine's queue: `bigger-updates-larger`, then `bigger-updates-measure`).
The arms are the same duels and updates; only their seconds an update are not of the two
at once, `520`'s of 98 updates alone, some 900 beside `1040` and the rest alone, `1040`'s
of some 440 beside `520` and the rest alone.

Should it read worse, a follow-up proposed on 2026-11-17 from a review of the training of
large language models: `1040` again with the decoupled objective, its importance ratio
taken against the policy that played and its clipping centred on the weights before the
update, which held staleness of several updates in
[Hilton et al. §5.1](https://arxiv.org/abs/2110.00641) and
[AReaL Table 2](https://arxiv.org/abs/2505.24298), read again against `520`.

## Results (read on 2026-11-18)

`1040` went on alone from its update 444 once `520` had ended, from 17:54 to 21:14 on
2026-11-17, and the measure ran until 00:51 (`analysis/bigger-updates/`, its report in
`report.txt`).

1. **A bigger update learns as much for the duels it plays: equivalent.** `1040` at its
   end against `520` at its end, game by game over 195,716 games: −0.13 ± 0.08 points, no
   more than half a point under by two standard errors.

Beside it: at their halves, −0.02 ± 0.08 points. Against the start, which wins 50.15% of
the games: `520` +2.27 ± 0.09 points at its end and +1.61 ± 0.08 at its half, `1040`
+2.14 ± 0.09 and +1.59 ± 0.08. An update of `520` took 12.7 s and one of `1040` 24.9 s,
the same a duel, each partly beside the other and partly alone. The clip fraction was
0.016 and 0.020, the policy's divergence in an update 0.0015 and 0.0018: the later
minibatches of the larger update a little further from the network that played them.

What it says: an update of twice the duels, twice the optimizer's steps on one round of
games, learns as much for the duels it plays, to within a tenth of a point; the measured
noise of a step put the cost of doubling at some 2.5% more duels, here some 0.06 points.
By the design, a second machine is worth a card and the build of actors and a learner.

## Closed (2026-11-18)

Read and closed on 2026-11-18: an update of twice the duels learns as much for the duels
it plays, so one run can be shared by several machines, actors playing an update's duels
with the network as it stands and a learner taking the update from all of them. Whether
to buy the second card and build them is decided beside what follows:
[Champions of a cluster's decks](2026-11-17-champions-of-clusters.md), active from the
same day.

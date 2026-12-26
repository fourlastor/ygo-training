# Must every decision be trained on? The surest left out of the learner's pass

**Status:** FUTURE (read at 2,000 updates on 2026-12-26: neither taken nor dropped)

**Proposed:** 2026-12-26, from a look at where an update's time goes and at what its decisions teach. A
change of the training's speed, not of what it learns.

## What is known

- **A ring waits for the learner's pass.** Four runs make one learner, their passes in turn, and on both
  machines the four passes are the whole of the time four updates take: 4 × 4.13 s of 16.5 s on the CUDA
  machine, 4 × 3.64 s of 14.6 s on the development machine (the plain champions of
  [2026-12-24](2026-12-24-theme-champion.md), their second halves). Playing an update's 520 duels takes
  8.2 s and 6.7 s of the same time beside it.
- **Half of what a pass trains on was all but certain.** In 448 duels of the every-list network against
  itself, a list of the Blackwings against one of the pool's, its answers drawn as in training (74,355
  decisions, both seats):

  | The answer drawn had a chance of | of all decisions | chain windows | Main Phase | Battle Phase |
  | --- | --- | --- | --- | --- |
  | 0.90 or over | 61% | 86% | 30% | 35% |
  | 0.95 or over | 56% | 82% | 24% | 29% |
  | 0.98 or over | 50% | 75% | 17% | 25% |
  | 0.99 or over | 45% | 70% | 14% | 22% |

- **They move the answers next to nothing.** What a decision's draw can push a score by is what its
  chance leaves of 1, times the advantage. The decisions drawn under 0.95 hold 99.93% of the sum of its
  squares, those under 0.98 99.99%.
- **The value does not miss them.** What it is taught at a decision, how the duel went on and ended for its
  seat, is reckoned before any is left out, and an update's decisions share the results of 520 duels.

## What changes

`train --thin-sure 0.95 8`: of the transactions whose answers were drawn at 0.95 or over, all of a
transaction's together, one in eight is trained on, drawn afresh each update, and counts for eight in the
policy's loss and in the entropy bonus. Every other is trained on as before, a rare answer drawn where the
network was sure among them. So the push on every score is in expectation what it is with all of them, its
variance half a percent more, from half the decisions (51% are left). The value is taught at those trained
on, each once.

A minibatch stays at 512 decisions, so an update takes about half as many of the optimizer's steps, each
with twice as many decisions that say something. At the same rate the network would then move less far a
duel, as at a rate some 0.7 times as large with every decision, and a rate a third as large cost a champion
a third of its gain over a doubling, where four times as many steps gained it nothing
([2026-11-29](2026-11-29-step-fork.md)). So the rate is raised by the square root of two, to 1.41e-4:
Adam's steps then go as far a duel in what they learn, and as far by chance.

## Protocol

The champion of Blackwings begun from the every-list network, as in [the series of one change at a
time](2026-12-25-what-changes-the-play.md), with this change alone, its rate with it (`ARM=thinned`,
`experiments/commands/what-changes-the-play.sh`), on the CUDA machine, as the plain champion was: 2,000
updates, its strength at 500, 1,000 and 2,000 measured on the plain champion's own deals.

**Its reading, fixed before it runs.** Taken into every run after it where at 2,000 updates it wins no more
than 0.5 points less than the plain champion's 51.2% (two networks compared so are told apart to 0.3) and
its updates come at least 1.15 times as fast as the plain champion's, 829 an hour over as many. More than
1.0 points less: not taken. Between the two: it goes on to 4,000 and is read there by the same marks, beside
53.1%.

*Put right while it ran, before anything of it was measured:* the pace stood here as 924 an hour, a figure
that was wrong. By the times its checkpoints were written the plain champion made its first 2,000 updates at
829 an hour and its last 1,000 at 872.

**What is expected:** no difference in strength, and 1.25 to 1.35 times the pace. With a pass half as long
the duels become what the ring waits for, so more than that is not to be had from the pass alone.

## What came of it

**After 2,000 updates it is 0.6 ± 0.3 points behind, at 1.25 times the pace: neither taken nor dropped.**
Against the reference network, on the plain champion's own deals:

| Updates | Its games | The plain champion's | Less |
| --- | --- | --- | --- |
| 500 | 48.8% | 48.7% | +0.0 ± 0.2 |
| 1,000 | 49.6% | 50.6% | -1.0 ± 0.4 |
| 2,000 | 50.6% | 51.2% | -0.6 ± 0.3 |

- Its updates came at 1,039 an hour for 829. A pass took 93 of the optimizer's steps for 165 and some three
  seconds for four, and the duels are now as long as the four passes together.
- The errors are of the deals alone. Two champions of one recipe lie about half a point apart by their
  seeds, so this much can be chance. By the hour the two are level: a quarter more updates are worth some
  0.6 points at this age.
- Nothing in its updates is amiss beside the plain champion's: the entropy of its answers, how far an
  update moves them and the share of them clipped are the same.
- One thing it does take away. The value is taught at half the decisions, and a minibatch says no more of
  it than before, so with half the steps at 1.41 times the rate it goes 0.7 times as far a duel.

By its reading it goes on to 4,000 updates. That waits for another way to the same time that leaves nothing
out, minibatches of 1,024 decisions at the rate this has (`batch-1024` of [an hour from
nothing](2026-12-26-what-learns-faster.md), where chance is a tenth of a doubling and not a third): where
that is level a duel and as fast, this is not gone on with.

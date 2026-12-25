# The mean of a run's last checkpoints, in gen 3

**Status:** COMPLETED on 2026-12-25 (a measurement, no player trained)

**Last updated:** 2026-12-25

## Question

Gens 1 and 2 were read and played by the mean of a run's last checkpoints, weight by weight
(`tools/mean_checkpoint.py`). In gen 1 the mean of the last thirteen stood over the last one by
2.0 ± 0.4 points in the mirrors and 1.0 ± 0.3 over all pairings
([seventy-one champions](2026-10-28-seventy-one-champions.md)). Gen 3's networks have been read by single
checkpoints. What does the mean give there, and does it make fewer of the large mistakes the search
finds?

## What is measured

Two networks of the 613 tournament lists, each at the end of its run and as the mean of the run's last six
checkpoints kept, one every 500 updates of the learner:

- the one [the pool made wider](2026-12-25-wider-pool.md) begins from, at 16,000 updates;
- [the recipe's long run](2026-12-19-recipe-to-32000.md) at 32,000.

They play gen 1's network, itself a mean, on the pairs of lists and the deals the single checkpoints were
measured on ([decks for the whole card pool](2026-12-24-decks-for-the-whole-pool.md)): 1,228 pairs of
tournament lists and 1,104 of the new ones, both ways round.

For the mistakes: the decisions of 1,999 games in which the recipe's network at 16,000 updates was
searched, 1,261 of them large mistakes. Its last checkpoints' means are asked what they answer there.

## What it gives

| Against gen 1's network | The last checkpoint | The mean of six | Apart |
|---|---:|---:|---:|
| 16,000 updates, tournament lists | 63.0 | 64.2 | +1.2 ± 0.6 |
| 32,000 updates, tournament lists | 66.1 | 67.7 | +1.6 ± 0.6 |
| 16,000 updates, new lists | 31.8 | 33.6 | +1.8 ± 0.6 |
| 32,000 updates, new lists | 31.4 | 32.5 | +1.0 ± 0.7 |

Over the four +1.4 ± 0.3: a point and more for nothing, as in gen 1, and as much with lists the networks
never met as with their own.

**It is no other way to play.** Where the search found a large mistake, the mean of the last six gives the
same answer in 85% and the search's in 7%. The run's checkpoint of 500 updates before gives them in 82 and
8%. What the mean takes away is the noise of the last updates.

## What follows

- A gen 3 network is measured, and played, as the mean of its run's last six checkpoints. The launcher of
  the wider pool measures it beside the last one (`MEAN_OF=6`).
- What was read of gen 3 against gen 1's network by single checkpoints tells it as much too weak. Arms read
  against each other were each a single checkpoint: the comparisons stand, with that noise in them.

## Limits

Two runs, one other network. How many checkpoints, and how far apart, was not looked for: gen 1 found six
as good as thirteen.

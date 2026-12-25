# The wide pool for longer, with and without the fuller view

**Status:** FUTURE, put off on 2026-12-25 before it ran: what makes the network's large mistakes comes first, and
after it whether gen 3 is champions, of a deck or of a theme, or one network of all the decks. This run assumes the
last.

**Proposed:** 2026-12-25.

**Last updated:** 2026-12-25 (the readings fixed before anything runs)

Both networks begin from the one [the pool made wider](2026-12-25-wider-pool.md) with every kind of deck
alike.

## Question

1. What do 8,000 more updates on the wide pool give, on the lists learned and on those left out, and do the
   tournament lists come back?
2. Does a network gain when it goes on with all a player can tell (`--seat-view full`) in place of what its
   seat keeps?
3. Does the search find fewer large mistakes in it?

## What is run

One network, made with every kind alike for 4,000 updates (after 16,000 on the tournament lists alone), goes
on twice for 8,000 updates, on the same lists, the same deals and the same share of the duels, with the same
lists left out:

- **kept**: as it is;
- **full**: made to read all a player can tell (`tools/widen_checkpoint.py`). Every weight and the
  optimizer's state are kept, and what reads the new part begins at zero. Tried on the network the wider
  pool's arms began from, the first choice is the same at 99.86% of 12,000 recorded decisions, and it plays
  as well as before: against gen 1's network 62.4% with the tournament lists where it won 63.0 (−0.6 ± 0.4,
  1,228 pairs on the same deals), 32.0% with the new ones where it won 31.8 (+0.2 ± 0.3, 1,104 pairs). Its
  cards' zones are drawn at random, where the other's are its pilot's.

A ring of four each, one a machine, at 1,000, 2,000, 4,000 and 8,000 updates measured as the arms before
them were, on the same pairs of lists and the same deals, and at 8,000 once more by the
[mean of the run's last six checkpoints](2026-12-25-mean-of-the-last-checkpoints.md). Then the network both
begin from and each of the two at 8,000 are searched, in 512 games among the tournament lists and in as
many among the new ones learned, on the same deals.

These are the first runs on the policies' version that holds the new lists and their pilots: beside a seat
that holds one of them sits the pilot of its theme, where the arms before had the pilot of any deck. So
where both begin is measured again, and nothing is compared across the two versions but the tournament
lists, which both play alike.

Launcher: `experiments/commands/wider-pool.sh`, with `VIEW`, `TAKEN` and `MEAN_OF=6`.

## Readings, fixed before it runs

Two networks made alike land about half a point apart: that is added to the error of the pairs wherever the
two are compared. A run's ages are compared by its single checkpoints, the two runs at their end by the
means of six, which carry less of where a run happens to stop.

1. **More of the same.** The gain over 8,000 updates in each group of lists. The pool is *still being
   learned* where the last doubling, from 4,000 to 8,000, gives more than twice its error with the new
   lists; otherwise it is *read out* at this size. The tournament lists *come back* where the network stands
   with them at 8,000 no more than twice the error below what it won before the wide pool, on the same deals.
2. **The view.** Full less kept at 8,000, mean against mean, over the tournament lists and the new ones
   learned, each group counting alike: it *pays* above twice the error, *costs* below −1 point beyond the
   same, and otherwise is *no matter*. It is taken in the last case too, being what a player sees; it is
   left only where it costs.
3. **The mistakes.** Large ones a game, full less kept: *fewer* where the difference passes twice its error.

## Limits

One seed an arm. The network was made on the kept view: one that had the fuller one from its first update
may use it otherwise. The two differ in who places the cards as well.

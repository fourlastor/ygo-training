# The pool made wider

**Status:** FUTURE (built on 2026-12-25; it runs behind the searches of the themes' champions)

**Proposed:** 2026-12-25, from gen 3's candidates (30, 33): the new decks belong in gen 3's pool.

**Last updated:** 2026-12-25 (two measures added to what is told, neither to the readings: the lists' own
pilots opposite, and the search)

The question: when the network of the tournament lists goes on with many new decks beside them, does it
learn to play them, what does it lose on the lists it knew, and how much of what it learns reaches a deck
it never met? And how should the duels be shared among so many decks, by the list or by the kind?

## What is known

- **What the network learned on the tournament lists stays with them.** With those lists `taken` wins 63.0
  ± 0.7% against gen 1's 7M network, each pair of lists played both ways round. With the 552 new decks of
  2026-12-25 it wins 31.8 ± 0.7%: 36.1% in the quarter of the pairs whose cards it knows best, 28.1% in
  the quarter it knows least. Gen 1's network learned 71 decks, each of another theme, for much longer.
- **Going on is cheap.** A network continued from `taken` for 1,000 updates on one deck alone beats 4,000
  updates from nothing on it by 4.2 ± 0.4 points
  ([champions from nothing](2026-12-22-champion-from-nothing.md)).
- **Many decks at once cost each of them.** X-Sabers lose 10.5 ± 2.7 points to it and Heralds 23.8 ± 1.8,
  the rarer deck more (the same record).
- **The shares matter.** X-Sabers sit in 15% of the tournament lists' seats and Heralds in 0.3%. By the
  list, most of the practice goes to a few kinds.

## Protocol

- **The new decks:** 552 lists of 113 themes, made to cover the card pool (3,726 of its 4,066 cards) by the
  ban lists of the time. They lie in the policies' repository. Which list is of which theme:
  `data/deck-clusters/new-decks-2026-12-25.json`.
- **What is left out of training**, drawn once by a fixed seed (`tools/wider_pool.py split`): 13 whole
  themes, 69 lists, none of which shares as much as 35% of its Main Deck with a tournament list; and one
  list of each other theme that has four or more, 87 lists. The other 396 are learned.
- **Where it begins:** `taken`, the network of the 613 tournament lists at 16,000 updates. The run goes on
  by the same recipe, a ring of four, on the 613 and the 396 together.
- **Two arms, one seed each (2016), 4,000 updates:**
  - *every list alike* (`every-list`): any two of the 1,009 lists. Two seats in five hold a new list, and
    one in eleven an X-Saber list.
  - *every kind alike* (`every-kind`): a kind for each seat, then a list of it. The 60 kinds of the
    tournament lists and the 100 themes learned weigh the same, so five seats in eight hold a new list and
    X-Sabers sit in one of 160.
- **Measured** at 500, 1,000, 2,000 and 4,000 updates against gen 1's network, which knows neither pool, on
  five groups of lists: the tournament lists, the new ones learned, those left out of a theme that is
  learned, those of the themes left out, and the 71 hand-made decks. In each group 1,000 pairs of lists,
  both ways round, two games each way: how good a list is cancels. The deals are the same for every
  network, so a gain is counted pair by pair.
- **Beside them, for what as long without the new lists gives:** the recipe's network at 16,000 and at
  20,000 updates, on the tournament lists alone all along.

Launcher: `experiments/commands/wider-pool.sh`. Tool and report: `tools/wider_pool.py`.

## Readings, fixed before it runs

At 4,000 updates, for each arm. An error is that of the pairs; two networks made alike land about half a
point apart, which comes on top when the arms are compared.

1. **Does it learn them?** With the new lists it trains on it plays *as well as* gen 1's network where its
   share, with twice the error, reaches 50%; otherwise *not yet*, and the points before tell whether it
   still rises.
2. **What does it lose?** On the tournament lists it *keeps* where the change is above -1.5 points beyond
   twice the error, *loses* where it is under that beyond the same, and *may lose* between. The recipe's
   network from 16,000 to 20,000 tells what those lists would have gained instead.
3. **What carries?** The gain with the lists left out over the gain with those learned, for a theme that is
   learned and for one that is not: *carries* at half or more, *in part* below, *does not* where the gain
   is not told from none.
4. **By the list or by the kind?** The two arms on each group. The one to take for gen 3 is the better on
   the new lists learned and left out, unless it loses more than 3 points to the other on the tournament
   lists.

What follows from it: a gain that carries within a theme and not beyond means that gen 3's pool wants
every theme and few variants of each. One that carries to themes never met means that fewer decks will do.
If neither carries, each deck is learned apart, and champions are the way to bring them in.

## Added after the readings were fixed

Two measures, on 2026-12-25; neither has a part in the readings above.

- **Against the lists' own pilots** (`piloted`). The same new lists learned, 1,000 pairs both ways round,
  with the pilots of the policies' `themes` in the other seat: players no network was trained with. Each
  ± 0.8:

  | With the 396 new lists, against their pilots | Won |
  |---|---|
  | gen 1's 7M network, trained on the 71 hand-made decks | 55.6 |
  | gen 2's 37M student, of the same decks | 57.8 |
  | the network the arms begin from, the 613 lists for 16,000 updates | 37.3 |
  | the recipe's long run on the same lists, with the input of before, at 16,000 | 35.9 |
  | the same run at 32,000 | 35.6 |

  The pilots see the gap that gen 1's network saw. Seventy-one decks, each of another theme, taught more
  about decks never met than 613 lists of 60 kinds, and twice the training on those lists adds nothing
  (−0.2 ± 0.7 points, pair by pair, within the long run). What is missing is variety. A part of the gap
  may be another thing: gen 1's networks come of champions whose games were in part against the pilots of
  those decks, whose lower layers these share, and gen 3's never met one. The arms are read against where
  they begin, which is free of that.
- **What the search finds.** Each arm's network at 4,000 updates, and the one they begin from, searched in
  512 games among the tournament lists and in as many among the new ones learned, on the same deals: does
  more variety leave the search fewer large mistakes a game?

## Limits

- One seed an arm.
- The other network has its own habits, and how well it plays each deck moves the share. The gains are
  against the same opponent throughout.
- The decks are lists made for coverage and judged by pilots and networks, not tournament decks. Some are
  weak.

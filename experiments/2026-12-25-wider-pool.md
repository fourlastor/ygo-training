# The pool made wider

**Status:** COMPLETED on 2026-12-25 (read at every point; the searches are still to be added)

**Proposed:** 2026-12-25, from gen 3's candidates (30, 33): the new decks belong in gen 3's pool.

**Last updated:** 2026-12-25 (read at 4,000 updates)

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

## Results

Both arms ran their 4,000 updates, 2.08 million duels each. Won against gen 1's network with the same lists,
1,000 pairs a group, each ± 0.7 to 0.8; in brackets the gain over the start, pair by pair, each ± 0.7 to 0.9:

| At 4,000 updates | Tournament lists | New, learned | Left out of a theme learned | Themes left out | Hand-made |
|---|---:|---:|---:|---:|---:|
| the start | 63.5 | 32.3 | 34.1 | 28.4 | 32.8 |
| every list alike | 63.2 (−0.2) | 45.2 (+12.9) | 44.5 (+10.4) | 38.7 (+10.3) | 36.1 (+3.4) |
| every kind alike | 60.6 (−2.9) | 48.1 (+15.8) | 46.9 (+12.8) | 40.6 (+12.2) | 38.0 (+5.3) |
| the second less the first | −2.6 ± 0.8 | +2.9 ± 0.8 | +2.4 ± 0.8 | +1.9 ± 0.8 | +1.9 ± 0.7 |

1. **It learns them, and is not there yet.** With the new lists it learned neither arm plays as well as gen
   1's network: 45.2 and 48.1%, where 50% with twice the error was asked.
2. **It may lose the tournament lists**, by the reading fixed: −0.2 ± 0.8 with every list alike and −2.9 ± 0.9
   with every kind alike. The second loses most where both decks are of the ten largest kinds, which it now
   plays less (−4.0 ± 1.3), less where one is (−2.5 ± 1.2), and nothing is seen where neither is (+1.0 ± 2.9,
   97 pairs). Beside the first arm it stands at −4.4 ± 1.2, −1.1 ± 1.2 and −1.0 ± 2.2 on the three.
3. **It carries**, in both arms alike: a list it never met of a theme it learned gains 81% of what those
   learned do, a list of a theme it never met 80 and 77%.
4. **Every kind alike** is the one to take: better with the new lists learned and left out, and 2.6 points
   behind on the tournament lists, where more than 3 was the limit. It is a close call: with its error of 0.8
   the loss may be past that limit.

**On the way there**, the same way read (won, each ± 0.7 to 0.8):

| Updates | Tournament lists | New, learned | Left out of a theme learned | Themes left out | Hand-made |
|---|---:|---:|---:|---:|---:|
| every list alike, 500 | 62.5 | 39.0 | 39.2 | 34.6 | 33.7 |
| 1,000 | 63.0 | 41.4 | 40.7 | 35.7 | 34.2 |
| 2,000 | 63.1 | 43.1 | 43.0 | 37.5 | 36.5 |
| every kind alike, 500 | 61.6 | 40.8 | 41.0 | 35.0 | 35.5 |
| 1,000 | 60.3 | 43.8 | 43.1 | 36.3 | 35.7 |
| 2,000 | 59.8 | 45.4 | 44.7 | 39.1 | 36.3 |

Half of the gain with the new lists is there after 500 updates, and each doubling since gives about as much as
the one before: with every kind alike +2.9 ± 0.7, +1.7 ± 0.8 and +2.8 ± 0.8 with those learned, +1.3, +2.9
and +1.5 with the themes left out. So neither run had learned the pool when it ended. What every kind alike
costs the tournament lists it costs early: −3.2 ± 0.8 by 1,000 updates, and not told from that since.

**For as long on the first pool alone**, by the recipe's long run from 16,000 to 20,000 updates (another run on
the same 613 lists, with the input of before), the tournament lists gain and the new ones hardly do:

| Updates | Tournament lists | New, learned | Left out of a theme learned | Themes left out | Hand-made |
|---|---:|---:|---:|---:|---:|
| 16,000 | 63.6 | 30.4 | 32.3 | 28.9 | 31.9 |
| 20,000 | 65.7 (+2.1 ± 0.7) | 31.6 (+1.2 ± 0.7) | 33.4 (+1.1) | 28.3 (−0.5) | 31.4 (−0.4) |

So what the arms gain with the new lists comes of meeting them, not of the time. Beside the time spent, the
tournament lists pay more than the table above says: 4,000 updates of their own would have given them some two
points, so they stand 2.3 behind that with every list alike and 5.0 with every kind alike.

**Against the new lists' own pilots**, players that no network was trained with, both agree. From 37.3 ± 0.8%
the network passes to 52.4 ± 0.8 with every list alike (+15.1 ± 0.9) and to 54.5 ± 0.8 with every kind alike
(+17.2 ± 0.9), 2.1 ± 0.8 apart. Gen 1's stands at 55.6, gen 2's at 57.8. With every kind alike
none of the 100 themes learned comes out lower than it began, with every list alike five do, each within its
error (5 to 25 pairs a theme).

**Part of what carries is cards.** The new lists share cards among them: of a list of a theme left out, 39%
of the cards were in some training deck before and 75% are now. The pairs where the fewest came to be met
(24 cards of 100) gain 7.6 ± 1.3 and 7.4 ± 1.5 points in the two arms, the others (42 of 100) 11.7 ± 1.0
and 14.5 ± 1.0.

**The mean of the last checkpoints** (3,000, 3,500 and 4,000 updates) is worth less here than in the longer
runs: +0.5 ± 0.3 over the last one alone, both arms and both groups together, where
[there](2026-12-25-mean-of-the-last-checkpoints.md) it gave 1.4 ± 0.3. These runs still rise, so what it
averages in is weaker. By the means the arms stand as they do by the last ones: every kind alike wins 61.5%
with the tournament lists and 48.5 with the new ones learned, every list alike 63.5 and 45.9 (−1.9 ± 0.8 and
+2.6 ± 0.8).

## What follows

- Gen 3's pool takes the new decks, and its duels are shared by the kind.
- What a network learns with many themes reaches the ones it never met, at some four fifths. So a theme need
  not be in the pool to gain from it, and one that is rare or new can come later, by a champion of its own.
- The lists it began with are the price of equal shares, and the most common kinds pay most of it. Whether
  they come back with more updates is for a longer run to tell, which is [put
  off](2026-12-25-wide-pool-for-longer.md).

## Limits

- One seed an arm.
- 38 of the 4.16 million duels of the two runs were stopped, 37 by a fault of a card's script (all mended
  since) and one by a full arena. Each ended as a duel at the limit does, won by neither.
- The other network has its own habits, and how well it plays each deck moves the share. The gains are
  against the same opponent throughout.
- The decks are lists made for coverage and judged by pilots and networks, not tournament decks. Some are
  weak.

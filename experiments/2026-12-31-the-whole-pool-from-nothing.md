# The newest design from nothing on the whole pool's decks, corrected for waste from its first update

**Status:** COMPLETED: it learns the new decks, they are dear, and the correction works, if not by the mark

**Proposed:** 2026-12-31. A rehearsal of the final gen 3's first step. What that step is made of was each
read apart and never together, nor from nothing on so many decks.

**Last updated:** 2027-01-01

## Question

Does the network that reads the cards learn the tournament lists and the pool's new decks together from
nothing, what does that cost it on the tournament lists, and does the correction for waste work from the
first update?

## What is known

- The design, `muon+reading+full`, wins 62.0% against batch seven on the tournament lists after 4,000
  updates and 67.5% after 16,000 ([its record](2026-12-26-what-learns-faster.md)). It was trained on those
  613 lists alone.
- The new decks came into the older recipe's network after 16,000 updates, every kind of deck alike: after
  4,000 more it had gained 15.8 ± 0.9 points with those it learned, 12.1 ± 0.8 with themes it never met,
  and lost 2.8 ± 0.9 on the tournament lists ([the wider pool](2026-12-25-wider-pool.md)). Never from
  nothing.
- The correction for waste was given to networks of 4,000 updates and of 16,000, never from nothing: it
  halved the waste in the first and took a fifth to a third of it from the second ([its
  record](2026-12-30-a-correction-for-waste.md)). A network that knows nothing yet wastes in nearly every
  turn, and may be taught thrift before it is taught the game.

## Protocol

- One run from nothing, seed 2016, 4,000 updates of a ring of four, `muon+reading+full+tidy-0.03`
  (`experiments/commands/whole-pool.sh`).
- Its decks: the 613 tournament lists and the 396 new ones the wider pool's test learned, every kind and
  every theme alike, by that test's own files. A little over a third of the seats are the tournament
  kinds'. The 13 themes and the one list a theme held out there are held out here.
- Beside it: the same design's network of the tournament lists alone after 4,000 updates, without the
  correction.
- Both against gen 1's network on the five groups of the wider pool's suites, the same deals: the
  tournament lists, the new lists learned, lists held out of a learned theme, themes held out whole, the
  hand-made decks. The run also after 1,000 and 2,000.
- The plays surely wasted, counted in 600 of its duels against itself on the tournament lists, as the plain
  network's were (`tools/wasted_plays.py`).

## Readings, fixed before it runs

1. **It learns the new decks** where it is 10 points or more ahead of the tournament lists' network on the
   new lists learned. *Expected:* 15 ahead; under 10, one chance in five.
2. **What they cost on the tournament lists.** *Cheap* at 4 points behind or less, *dear* at 8 or more.
   With a third of the seats it has had some one and a half doublings fewer of them, at five to six points
   each this early, less what the decks share. *Expected:* 6 behind; dear, one chance in four. Where it is
   dear the final run is given a larger share of the tournament kinds or twice the updates.
3. **The correction works from the first update** where it wastes in 0.38 turns a game or fewer, three
   quarters of the plain network's 0.507 at 4,000, by two errors of the difference; and it does so honestly
   where it ends its own turns with at most 0.15 cards more in hand than the plain one, over all lists and
   with Infernity's, a deck that wants an empty hand ([why](2026-12-30-a-correction-for-waste.md)).
   *Expected:* it does, three chances in five.
4. **What a final run takes:** updates an hour on the development machine, memory on the card, and what
   failed. No mark.

One run, so what its luck is worth is not told. It is no network to release, and the final gen 3 does not
go on from it: lists are held out of it.

## Read (2027-01-01): it learns the new decks, and they are dear on the tournament lists

Games won against gen 1's network with the same lists, and the gain over the same
design's network of the tournament lists alone after 4,000 updates:

| | tournament lists | new lists learned | other lists of a theme learned | themes never met | hand-made |
| --- | ---: | ---: | ---: | ---: | ---: |
| tournament lists alone, 4,000 | 61.1 ± 0.8 | 31.1 ± 0.7 | 32.7 ± 0.7 | 28.3 ± 0.7 | 30.6 ± 0.7 |
| whole pool, 1,000 | 39.6 | 39.8 | 38.6 | 31.2 | 28.2 |
| whole pool, 2,000 | 46.7 | 44.7 | 43.3 | 37.4 | 33.9 |
| whole pool, 4,000 | 50.8 ± 0.8 | 49.0 ± 0.8 | 47.0 ± 0.8 | 39.8 ± 0.8 | 36.6 ± 0.7 |
| gain at 4,000 | −10.2 ± 0.9 | +17.9 | +14.3 ± 0.9 | +11.5 ± 0.9 | +5.9 |

1. *It learns the new decks: yes,* 17.9 points ahead where 10 was the mark and 15 expected. Four fifths of
   the gain carry to a list it never met of a theme it learned, and 64% to themes it never met.
2. *What they cost on the tournament lists: dear,* 10.2 points behind where 8 was the mark and 6 expected.
   By the strength the design has after 500, 1,000 and 2,000 updates on those lists alone (40.5%, 49.7% and
   56.2% on the lists' suite, where the network after 4,000 reads 0.9 higher than here), the whole pool's
   stands after 4,000 where that one stood after some 1,200; its share of the seats alone, 37.5%, would be
   1,500. After 1,000 and 2,000 updates it stood where the other did at a half and at some two fifths of
   them: it falls further behind as it goes.
3. *The correction works from the first update: not shown.* Over 600 deals it wastes a play for certain in
   0.497 ± 0.036 turns a game where the tournament lists' plain network after 4,000 updates does in 0.507 ±
   0.034: 0.011 ± 0.046 fewer, and 2.5 errors over the 0.38 asked. The network corrected from that plain
   one stood at 0.365 after 1,000 updates of it. It ends its turns with 0.144 ± 0.046 more cards in hand
   over all lists, at the mark of 0.15, and with 0.205 ± 0.045 more in the seats of Infernity against the
   others, over it. It misses fewer wins, in 0.390 ± 0.028 turns a game for 0.468 ± 0.031. It has all but
   stopped playing two cards, Cold Wave (0 times for 29) and Trap Stun (6 for 51).
4. *What a final run takes:* 6.0 hours for 4,000 updates on the development machine, so 48 for 32,000. In
   its first 1,232 updates one duel of some 118,000 was lost, to a card's script; the other failures its
   rows count are plays of the checks that were given up, whose duels went on.

The third says less than it seems. The two networks differ in their decks as well: this one had the
tournament lists in 37.5% of its seats and stands on them where the plain one stood after some 1,200
updates. So either the correction does nothing for a network that knows nothing yet, or it does and the
weaker play hides it. The plain network after 1,000 updates, as strong as this one, is counted to part the
two.

*That network counted (2027-01-01), on the same 600 deals:*

| | plain, 1,000 | plain, 4,000 | whole pool, corrected, 4,000 |
| --- | ---: | ---: | ---: |
| turns a game with a play wasted for certain | 0.863 ± 0.047 | 0.507 ± 0.034 | 0.497 ± 0.036 |
| games with one | 53.3% | 34.7% | 35.0% |
| wins missed, turns a game | 0.495 ± 0.030 | 0.468 ± 0.031 | 0.390 ± 0.028 |
| cards in hand as its turn ends | 1.585 | 1.669 | 1.812 |

The network as strong as this one wastes 1.75 ± 0.14 times as much, 0.367 ± 0.050 turns a game more, in
every one of the ten lists. It plays Cold Wave (46 times) and Trap Stun (45) as the plain one after 4,000
does, so leaving the two is the correction's work, or the pool's, and not a young network's habit. So the
correction most likely does work from the first update: the weaker play hid it. One thing is not parted
from it: this network has had 4,000 updates and that one 1,000, and the plain run wastes less as it goes
with no correction at all. The third mark stays as it was read, not reached.

So by the rule written beside the second mark the final run is given a larger share of the tournament kinds
or twice the updates. The correction is given at the end of a run even so: it is forgotten within 2,000
updates once it stops, and a run with it makes two thirds of the updates in the same time
([2027-01-01](2027-01-01-when-the-correction-stops.md)).

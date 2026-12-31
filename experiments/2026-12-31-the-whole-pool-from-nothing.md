# The newest design from nothing on the whole pool's decks, corrected for waste from its first update

**Status:** FUTURE: queued on the development machine

**Proposed:** 2026-12-31. A rehearsal of the final gen 3's first step. What that step is made of was each
read apart and never together, nor from nothing on so many decks.

**Last updated:** 2026-12-31 (the readings fixed before it runs)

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

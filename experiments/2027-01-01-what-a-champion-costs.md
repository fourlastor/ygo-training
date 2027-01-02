# What a champion costs, from nothing and from a network of many decks

**Status:** FUTURE

**Last updated:** 2027-01-01

**Agreed:** 2027-01-01, while the decks of gen 3's last network were being chosen.

The questions: how much more training does a champion of one theme need from nothing than from a network
that plays many decks, by the newest recipe? And does that network have to have learned the theme?

## Why

- **The final gen 3 is planned as one network of every deck, then a champion for each theme.** With some
  320 kinds of deck alike in it each has few duels, and the decks of the tournaments lose by it: 10.2 ± 0.9
  points after 4,000 updates ([the rehearsal](2026-12-31-the-whole-pool-from-nothing.md)). If a champion
  learns a theme as well from a network that never met it, that network can be made of fewer decks.
- **By the older recipe a champion from nothing is dear.** With the X-Sabers it was at 55.3%, 61.9 and 65.6
  after 4,000, 8,000 and 16,000 updates and with the Heralds at 58.8%, 63.1 and 66.1, where 1,000 updates
  from the network of every list gave 61.1% and 61.4 ([champions from
  nothing](2026-12-22-champion-from-nothing.md)). So it took six to seven times the updates to come as far
  as 1,000 do from that network. How far it stays behind a longer one was not read.
- **Both decks were decks that network had learned.** New decks come quickly into a network of others: in
  4,000 updates those it learned went from 32% to 48%, and lists of themes it never met from 28% to 41 ([a
  wider pool](2026-12-25-wider-pool.md)). No champion was made of such a theme.

## Protocol

- **Two themes.** *Blackwings*, 44 lists the network of many decks learned, of which several champions were
  made before. *Morphtronics*, five lists of the new decks (`morphtronic-second-shift`), which it never
  met: 40 of their 55 cards, and 73% of their copies, are in no tournament list. They were chosen among the
  thirteen new themes whose lists share 55% of their cards or more, by a first measure of the base with
  each against 48 tournament lists: it wins 4 to 28% of its games. The Aliens have as many cards never met,
  and at 4.7% little room to read anything; the Morphtronics have 9.0%. Neos, 16.1%, is a neighbour of the
  HEROes, which are in 50 of the tournament lists.
- **Two beginnings, each as it would be used.**
  - *From the base:* [gen-3-preview-3](../models/gen-3-preview-3.md)'s network, 17,000 updates of its own.
    The champion learns by Adam and the base is held in the other seat at its first choice, as was found
    best for champions ([what changes the play](2026-12-25-what-changes-the-play.md)).
  - *From nothing:* as the base itself was made, by Muon, its own network in both seats and its past selves
    in a fifth of the duels.

  So the two differ in more than where they begin. What is compared is two ways to a champion, each at its
  best as far as is known, and not the worth of a start alone.
- **Alike in all else:** a list of the theme in one seat, each alike, a tournament list in the other, each
  kind by the root of its lists; each answer reads the cards, and all a player can tell is shown. 520 duels
  an update. One seed: two champions of a recipe lie some half a point apart.
- **Neither is corrected for waste.** The correction is a matter of a last thousand updates, as the base
  had it: it cost no strength there, it slows a run by some three tenths, and given from the first update
  [it showed nothing](2026-12-31-the-whole-pool-from-nothing.md). That count came before any of the four
  was begun, and they were planned with it.
- **How long:** 4,000 updates each, and the two from nothing on to 8,000. They go on to 16,000 if they are
  still behind and still closing.
- **Measured** at 500, 1,000, 2,000, 4,000 and 8,000 updates beside the base itself, each at its first
  choice on the same deals: the theme's lists against tournament lists of other kinds, played by gen 3's
  second preview ([recipe-32000](2026-12-19-recipe-to-32000.md)). With the Blackwings 44 lists against 96
  each, 16,896 games over two seeds; with the Morphtronics five against all 613, 18,390 over three. The
  large mistakes of the four champions are searched once all are made.
- **In points at even strength.** A deck that wins one game in ten moves by fewer points than one that wins
  half, for as much learned. So the two themes are read beside one another, and the readings below, in 25
  times the logarithm of the odds, which are points where a deck wins half its games. The plain shares are
  told beside them.
- **How:** `experiments/commands/champion-costs.sh`.

## Readings, fixed before the runs

1. **The price of beginning from nothing,** for each theme: the updates it takes from nothing to come
   within a point of the champion from the base at 1,000, at 2,000 and at 4,000 updates, read along the
   line between the points measured, by the logarithm of the updates; *more than 8,000* where it does not.
2. **Whether the base has to have met the theme.** How far the champion from the base at 4,000 is ahead of
   the one from nothing at 8,000, with the Blackwings less with the Morphtronics. Two points or less: *it
   need not have met it*, and the last network can be made of fewer decks, the other themes left to their
   champions. Five or more: *it should*. Between, the theme is told and nothing is decided by one.
3. **Whether the base is worth it at all for a theme it never met.** From nothing at 8,000 level with or
   ahead of the champion from the base at 4,000, within a point: *not for its strength*, at twice the
   duels.

*Expected.* From nothing at 8,000 still behind both champions from the base at 4,000, by 3 to 6 points with
the Blackwings (4 in 5) and by 1 to 6 with the Morphtronics (2 in 3); the second reading at two points or
less, 1 in 2, and at five or more, 1 in 6.

## Whether the two ways end in another player

Asked once the Blackwings from nothing stood at 8,000 updates, where they win what the ones begun from the
base win at 500 (54.26% both). No reading was fixed before. Six networks played the same 800 deals, a
Blackwings list against a list of another kind, at their first choice against gen 3's second preview; in
the first 200 deals of these two champions, ten networks were asked at each of the Blackwings' 35,641
decisions with more than one answer, two copies of a card in hand counted as one.

| Two networks | The same answer | In the Main Phase |
|---|---|---|
| From the base at 500, from nothing at 8,000 | 88.5 ± 0.3% | 73.2% |
| From the base at 4,000, from nothing at 8,000 | 88.9 ± 0.4% | 74.0% |
| From nothing at 4,000 and at 8,000 | 90.4 ± 0.3% | 76.3% |
| From the base at 500 and at 4,000 | 90.9 ± 0.4% | 78.4% |
| The base, and its own run at 8,000 | 89.6 ± 0.4% | 76.7% |
| The base, and the rehearsal's network at 4,000 | 84.5 ± 0.4% | 65.2% |

They play alike: two champions that share nothing of their making but the recipe and the theme answer alike
within one to two and a half points of what a network does with an earlier self. Where both give their
answer nine chances in ten or more, 58% of the decisions, they give the same one in 99.8%. Their turns are
alike too: 1.66 and 1.65 cards in hand at a turn's end, 2.14 and 2.15 Spells and Traps down, 0.99 and 0.98
attacks a turn, 11.1 and 10.9 turns a duel. What each card is used for differs by 5.3% of the uses between
them, and by 4.2 to 5.7% among the base and the champions. The largest differences are of order: the one
from nothing Normal Summons Bora 42 times in 100 duels for 54 and Special Summons it 34 times for 26.

So where a champion begins decides what it costs and how strong it is, and hardly how it plays. One run of
each, and one theme.

## Cost

By the paces read so far without those checks, some 1,000 updates an hour on the development machine and
830 on the CUDA machine: 16,000 updates from nothing on the first, 16 hours, and 8,000 from the base on the
second, 10 hours. The measures take minutes, the four searches an hour each.

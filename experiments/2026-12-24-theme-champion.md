# One champion for a whole theme

**Status:** FUTURE (agreed and built on 2026-12-24; it runs after the pilots opposite)

**Proposed:** 2026-12-24, from gen 3's candidates (31): a champion a theme, added one at a time.

**Last updated:** 2026-12-24 (built; the readings fixed before anything runs)

The question: trained on every list of a theme, how much does one champion gain with each of them, and
for how long is it worth training? A theme here is a kind of deck of the tournament lists, those that
share at least half their Main Decks; the eleven largest hold 435 of the 613 lists.

## What is known

- **A champion of one list is not one of its theme.** The X-Saber champion at 16,000 updates stands 7.7
  points over the network of every list with its own list and 3.8 ± 0.5 with 23 others: 6.4 with its near
  copies, some 2.5 with the rest ([a champion from nothing](2026-12-22-champion-from-nothing.md), "Asked
  after").
- **Practice with a deck pays, and mends mistakes.** At 16,000 updates the search finds a third less in the
  X-Saber champion than in the network of every list (+11.7 ± 1.6 points a game against +17.5 ± 1.9), and
  three fifths less in the Heralds' (+8.0 ± 1.6 against +20.2 ± 1.9).
- **Begun from the network of every list, most of it comes at once.** The X-Saber champion continued from
  there gained 2.8 ± 0.5 points in its first 500 updates and 0.6 ± 0.5 in the next, the Heralds' 16.6 in
  1,000. By one seed a deck both then stand over champions from nothing at 4,000 (+4.3 ± 0.6); the
  second seeds are being made.
- **But so short, it keeps the mistakes of the network it began from.** At that network's large mistakes
  the X-Saber one plays the search's answer 11.4 ± 1.5% of the time, no more than any other network of
  every list (14.0 ± 1.2%). The champion from nothing does 22.9 ± 2.0% at 16,000. Whether more training
  from there mends them is not known.
- **Gen 2 tried it on clusters, and it did not pay.** A champion of a cluster kept a third or less of what
  a deck's own champion gained ([2026-11-17](2026-11-17-champions-of-clusters.md)). Its clusters were
  made of decks that fared alike, and two of them shared 1 to 4 of 40 cards. Two lists of the largest
  themes share 26 to 32.

## Protocol

- **Two themes.**
  - *X-Sabers,* 93 lists: the champions of one list to set it beside are made.
  - *Blackwings,* 44 lists: a second theme, to tell whether the first is one of its kind. There are eight
    more lists of it that no network has trained on, 30 to 39 of whose 40 cards the closest trained list
    has, for whether a theme's champion plays a list it never met. And its play can be judged by a person
    who knows the deck.
- **Who meets whom.** In the champion's seat every list of the theme, each alike. In the other seat all
  613, each kind by the square root of its lists, as the champions before.
- **Where it begins:** from the network of every list at 16,000 updates (`taken`), if the second seeds
  confirm it: reading 5 of the champions from nothing not under. If they turn it round, from nothing,
  and the mark of the first reading is then that record's reading 2's (+6 at 4,000).
- **How long:** 4,000 updates, a checkpoint every 500; one run a theme, of seed 2016. Everything else is
  the recipe of `taken`.
- **Measured** at 500, 1,000, 2,000 and 4,000 updates, beside `taken` on the same deals: the recipe's
  network at 32,000 updates in the other seat with each of the 613 lists, two games a pairing. With
  X-Sabers, the 24 lists the champion of one list was measured on, and beside it the two champions of
  that list continued for 1,000 updates; with Blackwings, 24 drawn the same way and the eight that no
  network trained on.
- **Searched** at 4,000 updates as the champions were, on the same deals: X-Sabers with their champion's
  list (`tl-00151`), Blackwings with the list nearest the others (`tl-00156`), `taken` beside each.
  `taken` is searched again with the X-Sabers' list: the pilots, which place the cards for the networks,
  have changed since its first search, and its duels no longer play again as they were recorded.

Launcher: `experiments/commands/theme-champion.sh`. Report: `tools/theme_champion_report.py`.

## Readings, fixed before it runs

The error of each is that of its lists and games, with half a point for each network compared: how far
apart two made alike land.

1. **What a theme's champion gains, and for how long it pays.** Its lead over `taken`, the mean of the
   theme's lists, against what the network of every list would gain in the updates that eleven such
   champions cost, at the pace the recipe had from 16,000 to 32,000 (+4.18 ± 0.51 points on the lists):

   | Updates each | Eleven cost | It pays over |
   | ---: | ---: | ---: |
   | 500 | 5,500 | +1.8 |
   | 1,000 | 11,000 | +3.2 |
   | 2,000 | 22,000 | +5.2 |
   | 4,000 | 44,000 | +8.0 |

   - *Pays at a length:* both themes over its mark, their mean by two standard errors. The length that
     clears its mark by the most is the one champions are made with.
   - *Pays at none:* the common themes are better served by training the network of every list on, and
     champions are for new themes and rare decks, where no such exchange is on offer.
2. **Whether the theme's lists have to sit in its seat.** With X-Sabers at 1,000 updates, on the 23 other
   lists, less the champions of one list continued as long from the same network (the first of the two
   leads `taken` by 1.7 ± 0.3 there). Over by two standard errors: they do. Told with it, what it gives up
   on that champion's own list.
3. **A list it never met.** With Blackwings, its lead over `taken` on the eight lists no network trained on
   less its lead on the 24 it trained with, at the length the first reading takes, at 4,000 where it takes
   none. Under by two standard errors: a new list of a known theme calls for more training. Otherwise a
   theme's champion covers it, told with the most it could lose.
4. **Whether the mistakes go,** without a mark: what the search finds a game and how many large mistakes a
   game, beside `taken` (0.75 with X-Sabers) and the champions of one list (0.75 at 4,000 updates from
   nothing, 0.59 at 16,000); and how often it plays the search's answer at `taken`'s large mistakes.

Two things the first mark leaves out are told beside it. For champions: a new theme costs one more, and
nothing already trained is touched. Against them: the network of every list, trained on, would play the
other 178 lists better too.

## What it decides

- **Pays:** gen 3 is the network of every list and a champion a theme, of the length read, the largest
  themes first. How they sit together, each by itself or merged into one network, is asked next (gen 2's
  merge kept 0.875 of its champions' gains).
- **Pays at none, and the lists have to sit in its seat:** a champion for a theme that is new or rare; the
  common ones by the network of every list, trained on.
- **Does not cover its theme better than one list's champion:** a theme is too broad for one, or too
  short trained. Smaller themes or longer runs come up, and nothing is taken.

## Cost

| | X-Sabers | Blackwings |
| --- | ---: | ---: |
| Machine | the development machine | the CUDA machine |
| 4,000 updates | 3.9 h | 4.4 h |
| Measures | 1 h | 1.6 h |
| Searches | 1.8 h | 1.8 h |
| Together | 6.7 h | 7.8 h |

The trainer does not change: a theme is a file of pairings (`tools/deck_clusters.py cluster-weights
KINDS LIST --arm roots`), 57,009 of them for X-Sabers.

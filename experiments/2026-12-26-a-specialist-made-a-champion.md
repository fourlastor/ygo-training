# A specialist made a champion: does self-play keep what one pairing taught?

**Status:** COMPLETED (read on 2026-12-27): the lead goes, and not because self-play takes it back

**Proposed:** 2026-12-26, beside [what an exploiter carries](2026-12-26-what-exploiters-carry.md).

Specialists of a pairing could be the start of champions: made fast on one pairing, then trained on in
self-play against every deck. That pays only if self-play keeps what the pairing taught. A start [taught
the search's answers](2026-12-19-search-taught-start.md) had lost its softer odds within 500 updates, but
those answers were copied, few of them taken on at all, and nothing in the duels rewarded them; a
specialist's play was learned by winning with it, and here both seats have it.

## Protocol

- **The specialist:** December's exploiter of Zombies against Lightsworn, 240 updates against seed B's
  network at 16,000 held at its first choice (`itself` of
  [2026-12-21](2026-12-21-exploiters-from-the-network.md)): +16.2 ± 0.9 points against it there, +16.9 ±
  0.9 against the network it is measured with here.
- **Two champions of that hand-made Zombie deck**, alike in all but the network they begin from:
  `specialist`, from it, and `plain`, from seed B's network, which it was made from. Self-play as a
  champion's: the deck against each of the 613 tournament lists, each kind by the square root of its lists,
  both seats learned from, a ring of four, 520 duels an update, 1,000 updates. The entropy coefficient
  stays the two networks' own, 0.01, so that nothing of the training changes but whom they meet.
- **Measured** at their starts and after 100, 200, 500 and 1,000 updates, each at its first choice against
  the arm of both dials at 16,000, which neither has met, the same deals for all: the specialist's pairing
  (4,096 games); the deck against the 25 tournament lists of Lightsworn (kind 9, 80 games each); and
  against the 588 others (eight games each). So a gain that never reached beyond the pairing is told from
  one that self-play took back.
- **The deck was changed before any run,** on 2026-12-26, from Monarchs against Blackwings, the pairing
  that had gained most: that deck keeps its own Spells and Traps off the field for Treeborn Frog and holds
  a single trap, which hardly another deck does. The Zombies hold eight, gained nearly as much, and all of
  it against the network never met. Their specialist is known to be some 4 to 5 points better than its
  start with its own list against other kinds ([what an exploiter
  carries](2026-12-26-what-exploiters-carry.md)), so a better start against every list would not by itself
  be news; its lasting would.
- `experiments/commands/specialist-to-champion.sh`, `tools/specialist_to_champion_report.py`; about two
  hours of training and a quarter of an hour of measures on the development machine.

## Readings, fixed before the runs

1. **The lead in the pairing**, `specialist` less `plain`, at 1,000 updates beside its size at the start.
   *It lasts* at half of it or more and over two errors; *it is gone* at a quarter or less, or under two
   errors; between them *a part of it lasts*. The error over the deals is some 0.9 points, and two runs
   made alike end about two points apart there. The two arms' change since their starts is told beside: a
   lead may go because the specialist forgets or because the plain champion learns the same, and only the
   first says that self-play cancels it.
2. **Against every list**, the two parts together, each list alike, at 1,000 updates: *a better start*
   where `specialist` is ahead by 1.0 point or more and by two errors, *a worse one* where it is as far
   behind.
3. **How far the specialist's play reaches, and how it goes:** the lead at the start against the lists of
   Lightsworn and against the others, and each lead along the four points, told without a mark.

Where the lead lasts and the start is no worse, a specialist of two whole groups of lists is made next and
trained on in the same way; its big mistakes are searched before and after. Where it is forgotten,
champions are not begun from specialists; distilling them stays open. What faded in earlier runs went at
two paces, the taught start's softer odds within 500 updates and the [early
pilots'](2026-12-24-early-pilots.md) restraint by 4,000: a lead still there at 1,000 is followed to 4,000
in both arms before it is believed. One run an arm: a reading at the edge of a mark asks for a second seed.

**Expected:** a lead of some 17 points at the start; a third of it at 1,000 updates, most of the loss in
the first 200 and more of it the specialist's fall than the other's rise; against every list some 4 points
ahead at the start and level at 1,000. One chance in four that it lasts.

## What came of it

Both arms trained steadily (a KL of 0.011 at most, an entropy of 0.20 to 0.25). The specialist's arm less
the plain one, each at its first choice against the network neither has met:

| Updates | In the pairing | Lists of Lightsworn | The 588 others |
| --- | --- | --- | --- |
| 0 | 65.4 − 48.5 = +17.0 ± 0.9 | +13.3 ± 1.2 | +4.6 ± 0.8 |
| 100 | 64.4 − 54.5 = +9.9 ± 0.9 | +7.9 ± 1.2 | +2.5 ± 0.8 |
| 200 | 64.0 − 56.0 = +8.0 ± 0.8 | +6.1 ± 1.2 | +1.7 ± 0.8 |
| 500 | 62.9 − 58.3 = +4.6 ± 0.8 | +4.2 ± 1.2 | +2.0 ± 0.8 |
| 1,000 | 63.9 − 61.2 = +2.7 ± 0.8 | +0.4 ± 1.2 | 0.0 ± 0.8 |

1. **The lead is gone:** 0.16 of it is there at 1,000 updates. But the specialist hardly forgets, −1.5 ±
0.8 points in its pairing over the whole run, while the plain champion gains 12.8 ± 0.9 there. Self-play
does not cancel what the pairing taught: a champion of the same deck learns as much of that pairing by
itself, among 613 others, within a thousand updates. The expectation had it the other way about, most of
the loss the specialist's fall.
2. **No better a start and no worse** against every list: +0.02 ± 0.74 at 1,000.
3. **How far it reached:** nearly as far against the 25 tournament lists of Lightsworn as in the pairing, a
quarter as far against the others. Each lead halves within some 200 updates, and against the others both
arms rise together, by 6.7 and 11.3 points.

By the marks, champions are not begun from specialists. The 240 updates spent on the pairing buy a lead
that a champion's first thousand make up. What this does not say: whether a specialist taught by many
pairings at once, whose leads would add up, is a better start; whether its large mistakes differ, as only
games won were counted; and one run an arm, of one deck and an older network that was weak with it.
Distilling specialists stays open.

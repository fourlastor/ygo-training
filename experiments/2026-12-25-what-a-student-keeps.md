# Does a network taught by champions keep their better play, or their wins alone?

**Status:** COMPLETED

**Agreed:** 2026-12-25, among the tests of what makes the network play better
([2026-12-25](2026-12-25-what-changes-the-play.md)).

**Last updated:** 2026-12-28 (read: by its mark the student keeps the better play, 0.79 of the fall, and
0.89 of the points; at even standings the champions had little better play to hand on)

Gen 3 may be made of champions taught to one larger network (`docs/gen-3-candidates.md`, 31). That their
wins survive it is known: gen 2's students kept 0.8 to 0.9 of their teachers' gains
([2026-11-17](2026-11-17-champions-distilled.md)). Whether their better play does is not.

## Why it could go either way

- **The mistakes are few and look like their neighbours.** A large mistake, a decision whose other answer
  is ten points or more better, is one decision in a hundred, and nothing the network of every list holds
  or is shown tells it from the others beyond three pairs of four
  ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)). A student could copy the champion's
  habits, which win most of its games, and miss its exceptions.
- **But a teacher says what no duel does.** Training by results moves the better answer a little, and only
  when it is drawn, one time in thirteen. A teacher gives its chances at every decision, and where it plays
  the exception the push is as large as anywhere the two differ.

## Protocol

- **The student** begins as the network of every list at 16,000 updates (`taken`, 7M) and is taught and
  nothing else for 512 updates of 520 duels: no policy loss and no entropy bonus, its value on the duels'
  results as ever.
- **Its teachers** are two champions of one list, trained from nothing for 16,000 updates
  ([2026-12-22](2026-12-22-champion-from-nothing.md)), those with the largest falls: Heralds (`tl-25772`),
  0.74 large mistakes a game for the network of every list and 0.38 for the champion, and X-Sabers
  (`tl-00151`), 0.75 and 0.59. A theme's champion begun from that network has fallen by 0.11 and 0.06, too
  little to tell a share of. Every duel has one of the two lists in a seat, half of them each, against the
  others as its champion met them: 133,000 duels a list. The seat of that list is held to its champion's
  chances, every other to the network it began from.
- **Measured** at 32, 128 and 512 updates on each champion's own suite, the recipe's network at 32,000
  updates in the other seat.
- **Searched** at 512 with each list, a game against each of the 613 lists, on the deals of the searches of
  the first network and of the champions, and with the library those were made with, the policies' pin of
  then (`SEARCH_LIBRARY`): their duels play again only with it, and what the pin has changed since would
  lie between the student and them.
- **Asked,** with the champion, what it would play at every decision of the first network's searches.

Launcher: `experiments/commands/taught-by-champions.sh`; read by `tools/taught_by_champions.py report`.

## Readings, fixed before it runs

1. **How much of the fall in large mistakes does it have?** From the first network to the champions they
   fell by 0.36 ± 0.05 a game with Heralds and 0.16 ± 0.05 with X-Sabers. The student's own fall over
   theirs, the two lists together, with an error of some 0.18:
   - *It keeps the better play:* 0.6 or more.
   - *It loses it:* 0.3 or less.
   - *It keeps a part:* between.
2. **How much of the points won does it have?** Told beside it, by the measures at 512 (+21.8 points for
   Heralds' champion, +7.9 for X-Sabers'). Under 0.6 of them it was taught too little for the first reading
   to say anything: it goes on to 2,048 updates and is read there.

If it keeps it, whatever lowers a champion's mistakes reaches the network that is played, and champions are
a way to better play as well as to more wins. If it loses it, the last network must learn that itself, and
what lowers mistakes has to be done there.

*Expected:* a part, about half. The exceptions are told to it often, but it has to tell them from their
neighbours by itself, as its teachers learned to in 8.3 million duels of one list.

## Cost

About an hour of a machine to teach, a few minutes to measure and two hours to search.

## Results (2026-12-28)

| | Heralds, won | X-Sabers, won | Heralds, large mistakes a game | X-Sabers, large mistakes a game |
| --- | --- | --- | --- | --- |
| The network of every list | 37.0% | 44.9% | 0.742 ± 0.040 | 0.750 ± 0.039 |
| The student at 32 updates | 49.4% | 47.5% | | |
| at 128 | 53.4% | 48.8% | | |
| at 512 | 56.6% | 51.7% | 0.478 ± 0.034 | 0.602 ± 0.034 |
| The champions | 58.8% | 52.8% | 0.380 ± 0.027 | 0.589 ± 0.033 |

1. **It keeps the better play, by the mark.** Of the fall in large mistakes, both lists together, the
   student has 0.79 ± 0.10, over 0.6 by two errors: 0.73 ± 0.10 with Heralds, 0.92 ± 0.25 with X-Sabers.
2. **It has 0.89 of the points gained,** still rising from 128 updates to 512, so it need not be taught
   longer for the first reading to count. The teaching took 0.7 hours and 266,000 duels, where each
   champion had learned from 8.3 million.

At the first network's own mistakes the chances moved to the better answer as its teachers' did: the odds
by +1.24 ± 0.23 for the champion's +1.65 ± 0.32 with Heralds, +0.94 ± 0.16 for +1.05 ± 0.23 with X-Sabers.

**But at even standings the champions had little better play to hand on.** A player who is well ahead has
fewer large mistakes to make, and a stronger one is ahead more often. Taken at the first network's own
spread of standings, a check that has gone beside every such count since these readings were fixed:

| Less the network of every list | Heralds | X-Sabers |
| --- | --- | --- |
| The champion | −0.036 ± 0.062 | −0.097 ± 0.049 |
| The student | +0.101 ± 0.072 | −0.145 ± 0.048 |

With Heralds nearly all of the champion's fall of 0.36 is that it stood better, and the student errs there
as often as the first network or more. With X-Sabers there is a fall of its own, and the student has it.
Both lists together the champions' is 0.07 ± 0.04 and the student's 0.02 ± 0.04: too little and too loosely
known to tell a share of.

## Conclusion

Teaching carries a champion's strength into the network of every list nearly whole, for a thirtieth of the
duels, and the better standings that come with it. Whether it carries fewer mistakes at the same standing
is open: it did with the one list whose champion had them to give. What the teaching cost the network on
the other lists, whose seats were held to its own chances, is little: under a point (below).

**What the teaching cost (written on 2026-12-28, before it was measured):** the student at 32, 128 and 512 updates with each
of the 613 tournament lists against batch seven, two games a pairing, on the deals the network it began
from was measured on (62.6%). What the teaching cost is the fall over the 518 lists that are neither of
Heralds' kind nor of X-Sabers': *little* under 1.0 point, *much* 3.0 or more. Over the 92 other lists of
X-Sabers' kind the same difference says whether one list's champion carries to its variants. *Expected:*
little at 32 and 128 updates, 1 to 2 points at 512; the other X-Sabers lists 1 to 3 points better.

*Read on 2026-12-29,* in % of the games won and less the network it began from, on the same deals, the
error over lists:

| Lists | games | It began from | 32 updates | 128 | 512 |
| --- | --- | --- | --- | --- | --- |
| The 518 of neither kind | 8,288 | 62.7 | −0.40 ± 0.44 | −0.71 ± 0.43 | −0.33 ± 0.44 |
| The 92 other X-Sabers lists | 1,472 | 62.3 | +2.72 ± 1.34 | +1.63 ± 1.20 | +2.11 ± 1.17 |

The cost is little at every age, at 512 updates less than was expected, and it does not grow. The other
X-Sabers lists gain what was expected, though each age by less than about two of its errors: one list's
champion carries to its variants for a part of its own gain. Heralds' kind has two lists only and is not
read.

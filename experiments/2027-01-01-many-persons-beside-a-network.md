# Do the persons who go far in a roguelike choose better than a network of its decks?

**Status:** COMPLETED: persons at large choose as well as the network where the two part; those who have
gone far perhaps a little better, by less than the readings ask

**Proposed:** 2027-01-01. [One strong person's games](2027-01-01-a-strong-person-beside-the-network.md) are
71 and 30: where they part from the network their answer is worth about a point more, and they keep more
cards back, which is not what earns it. The recorded duels of Rogue Duelist
([gen 1 on its lists](2026-12-11-rogue-duelist-theirs-alone.md)) are hundreds of thousands, by persons of
every strength, against the game's own computer player. Are its better players better where they part from
a network, and at what? For comparing only: nothing is trained on them.

**Last updated:** 2027-01-02

## The duels play again in our engine

A recorded duel holds its lists in their order, the engine's seed, the scripts the game runs at its start
and every answer. Played once in the game's own engine, at the version it was recorded with (0.2.47), each
answer gives its bytes, the empty chain windows its engine loop passes by itself among them; with those the
duel is a record of ours, and plays here with our cards' scripts. It counts only where it ends as it did
there, with the same winner at the same turn. Of 10,084 duels 8,132 do; 815 deal the two players different
opening hands, which a record of ours cannot hold, 395 were left before their end, 701 meet a card, a
script or an answer ours does not take, and 41 end otherwise.

Duels of one run are joined by the person's deck and the time (a next duel within three hours that shares
four fifths of the deck): 2,542 runs won 8 duels or more, and two duels are drawn from each; 5,000 more are
drawn from the runs that won one at most. The network asked is the one trained on that game's lists alone
(7M, 3,780 updates), and beside it the third preview of gen 3, which never saw most of these cards.

## Readings, fixed before the partings are played out

Where a person's answer is not the network's first choice (going from the Battle Phase to Main Phase 2 for
ending the turn not counted), at most two partings of a duel are drawn, and both answers are played on to
the end by that network in both seats, on the duel's own deal and in eight dealt at the decision. 2,000
partings of the far runs, as many of the short ones, and as many of the game's own computer player in the
duels of the far runs. The measure is the person's answer less the network's over the dealt worlds, its
error over duels.

1. Far runs at two errors or more above nothing: their players know something the network does not. At two
   or more below: they do not choose better, and there is nothing to learn from their answers one by one.
2. Far runs less short runs, two errors or more above nothing: going far shows in single choices, and the
   difference says at which. Otherwise a run's length does not tell a better player by their choices.
3. Where the network would activate a card and the person does not: above nothing by two errors, holding
   back pays them; below by two, the network's eagerness is right there.

## First reading

1,976 partings of the far runs and 1,991 of the short ones were played out. The far runs' persons stand
+0.40 ± 0.20 ahead of the network where the two part, the short runs' +0.09 ± 0.20, and the far less the
short +0.31 ± 0.28: the first reading is met by a hair, the second is not, and where the network would
activate and the person does not the far runs stand at +0.65 ± 0.44, neither way. Most of these duels are
decided: the network goes on to win 91% and 85% of them after either answer. Of the partings where both
answers together win between a tenth and nine tenths, a cut made after seeing the first figures, the far
runs' 492 stand at +1.79 ± 0.75 (+3.59 ± 1.49 where the network would activate and they do not) and the
short runs' 419 at +0.18 ± 0.90.

**A second sample, its readings fixed before it is played.** Duels not used in the first, and only partings
where the network's own value gives either player a tenth at least, known before anything is played out:
1,500 of the far runs and 1,500 of the short, at most two of a duel. The same three readings at two errors,
on this sample alone: the far runs above nothing; the far less the short above nothing; holding back, in
the far runs, above nothing or below.

## Life Points are worth keeping there

In that game Life Points last from one duel of a run to the next: of 61,613 duels won that had a next,
42,266 changed the winner's Life Points, and in 28,448 of those the next duel starts with exactly what the
last one ended with. A network plays to win the duel at hand alone, so a person may give up a little of it,
or nothing where the duel is decided, for Life Points. Healing cards, the plainest case, are one of the two
answers in 91 of the far runs' 1,976 partings: where the person heals and the network would not they stand
at −2.12 ± 1.32, and without healing cards on either side the far runs stand at +0.47 ± 0.21, in open duels
+2.00 ± 0.78, the short runs at +0.11 ± 0.20 and +0.26 ± 0.92. So these cards do not make the far runs'
lead; they hide a little of it.

The first sample's partings are played out again in four of the same worlds, and the Life Points the
person's seat has left at the end are counted, none where it loses. Fixed before they are read: the
person's answer less the network's in the worlds both win, far runs and short; at two errors above nothing
the persons play for Life Points beside the win, and their answers are no measure of play for the win
alone.

**Read.** In the worlds both win, the far runs' persons are left with 63 ± 18 Life Points more by their
answer than by the network's (1,926 partings, 7,070 left on the mean), the short runs' with 17 ± 11 (1,791;
6,688). Without healing cards it is 50 ± 18 and 7 ± 11, with them 335 ± 101 over 89 partings and 187 ± 76
over 95. By the mark the persons of the far runs play for Life Points beside the win: their answers
measured by wins alone are not all they are good for, and copying them would teach a network an aim that is
not its own. The amount is small, under a hundredth of what they have left.

The game's computer player, in the far runs' duels, stands level with the network where the two part, +0.03
± 0.17 over 1,993 partings, −0.11 ± 0.71 over the 440 of open duels: an answer is not ahead for being
another than the network's.

## Second reading, and a fault in the choice of the duels

The program played twice the partings written above, 2,980 of the far runs and 2,968 of the short; all are
read, and the first 1,490 of each say the same. The far runs stand at +0.70 ± 0.20, the short ones at +0.06
± 0.21, the far less the short at +0.64 ± 0.29: both readings are met. Holding back stands at +1.05 ± 0.67
in the far runs and −0.83 ± 0.68 in the short: the third is not. Where both answers together win between a
tenth and nine tenths it is +1.86 ± 0.49 and +0.01 ± 0.52.

The readings were met by a comparison that favours the far runs whoever plays them. A run goes far because
its duels were won, and a duel that was won holds more good answers than a duel drawn at random, even where
the answers were drawn by lot. The short runs show it: +0.28 ± 0.18 in the duels their person won and −0.47
± 0.57 in those lost. Of the far runs' partings 2,939 of 2,980 lie in duels won, of the short runs' 2,107
of 2,968. So the two samples do not say that persons who go far choose better.

**A third sample, its readings fixed before it is played.** Duels are taken by what came before them alone.
*Late:* any duel of a run after its first eight were won, however it ended itself, 6,678 of them, those of
the earlier samples left out. *First:* the first duel of a run, 3,800 drawn of all 23,779, however it ended
and however far the run went. Partings as in the second sample, open by the network's own value before
anything is played, at most two of a duel, 3,000 of each. Read on this sample alone, at two errors:

- The late above nothing: persons who have gone far choose better than the network where the two part. Of
  the earlier samples' partings the 570 in such duels stand at +0.68 ± 0.37.
- The late above the first: going far tells better choosers apart from persons at large.
- Neither: what the first two samples showed is what choosing won duels shows, and the persons' answers are
  no better than the network's as far as this can tell.

**Read.** Errors over runs; "open" is where both answers together win between a tenth and nine tenths.

| the person's answer less the network's | partings | points | open | points |
| --- | ---: | ---: | ---: | ---: |
| late, after eight duels won | 2,981 | +0.33 ± 0.17 | 891 | +1.05 ± 0.53 |
| first duels of runs drawn at random | 2,989 | +0.00 ± 0.17 | 768 | −0.07 ± 0.62 |
| late less first | | +0.33 ± 0.24 | | +1.11 ± 0.82 |

The late stand 1.95 errors above nothing and 1.37 above the first: neither reading is met, the one by a
hair. With the 570 partings of the earlier samples that lie in such duels it would be +0.39 ± 0.15, which
the readings left out. The lead is half of what the duels chosen for being won showed, +0.70, so much of
that was the choice of the duels.

## What it says

A network trained on these decks by playing itself answers as well as the persons who play them, and where
persons who have gone far answer otherwise they gain about a third of a point of winning by it, a point in
duels still open, if they gain at all. The persons play for Life Points beside the win, and the plays go on
by the network after either answer, which favours its own. So their duels are no store of better plays to
learn from.

Duels chosen by how they ended flatter whoever played them. Any count of choices takes its duels by what
came before them, or takes them all.

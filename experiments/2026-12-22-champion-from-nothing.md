# A champion from nothing: one deck alone, against the network of every list

**Status:** FUTURE

**Agreed:** 2026-12-22, from gen 3's candidates (31), the day it was proposed.

**Last updated:** 2026-12-22 (built and queued, X-Sabers on the CUDA machine and Heralds on the
development machine, its readings fixed before it runs)

The question: trained from nothing by gen 3's recipe on one deck, against the tournament lists,
does a network come to play that deck better than the network that learns all 613 lists at once,
and after how many duels?

## Why

- **What limits gen 3 is supposed, not read.** Most changes tried from nothing were not told apart
  from the recipe: [attention](2026-12-16-attention-from-nothing.md), [a row for each
  card](2026-12-12-width-and-card-rows.md), [a start taught by the
  search](2026-12-19-search-taught-start.md). One explanation covers them: the network is held back
  by how much it has to learn at once, 613 lists and some 376,000 ordered pairings, about 22 duels
  each in 16,000 updates. A champion tests it, as it learns one deck and 613 pairings.
- **How often a deck is played seems to count.** Joined where they share half their Main Decks, the
  613 lists make 60 kinds, from 93 lists to one. From 500 to 16,000 updates five networks of every
  list gained 35 points against batch seven with the two largest kinds and 23 with the kinds of a
  single list: +1.3 ± 0.5 points for each doubling of a kind's lists
  (`analysis/gen-3/lists-clusters/edge_by_size.py`). A rare deck may also be a harder one, which
  that reading does not tell apart.
- **No champion has been made this way.** Gen 3's are to begin from nothing (agreed on 2026-12-13);
  gen 2's were continued from batch seven, so what was read on them is of a trained start too.
- **Its opponents may fall behind.** The champion's deck is in every duel, each other list in one of
  613. From gen 2's trained start this did no harm that was read: the network's play in the other
  seat grew as well, by 3.47 ± 0.21 points over a run where the deck itself gained 6.00 ± 0.22
  ([2026-11-26](2026-11-26-champion-other-seat.md)), and an opponent five points stronger made no
  better champion (−0.21 ± 0.13, [2026-11-27](2026-11-27-stronger-opponent.md)). From nothing the
  other seat begins with nothing as well, so it is read again.

## Protocol

- **Two decks, by a rule.** Each is the list nearest the others of its kind, of a kind of middling
  strength: played by the networks of every list and by batch seven in turn, it wins 45% to 55%.
  - *Common:* the largest kind, X-Sabers, 93 lists (`tl-00151`), 45%. The network of every list has
    an X-Saber deck in 15% of its seats.
  - *Rare:* of the kinds of four lists or fewer, the one whose cards the other kinds play least,
    Herald of Perfection with Tethys, 2 lists (`tl-25772`), 52%. A card of it is in 5% of the other
    kinds' lists on average, one of the X-Saber deck in 24%. The network of every list has the kind
    in 0.3% of its seats, and at 16,000 updates plays it some 2 points better than batch seven does,
    where it plays X-Sabers some 34 better.
- **Champions from nothing.** The recipe with one change, who meets whom: the champion's deck in one
  seat of every duel and one of the 613 lists in the other. All else as `taken`
  ([2026-12-21](2026-12-21-attention-with-sighted-critic.md)): 7M with the changes gen 3 takes, a
  ring of four, 520 duels an update, the latest network in both seats and both learned, a past self
  in the other seat of a fifth of the duels once there is one. Those options stay whatever the arm
  with attention and the critic reads, so that `taken`'s own run is the comparison at no cost. Two
  seeds a deck, 2016 (`taken`'s own first weights) and 2020; 4,000 updates, 2.08 million duels, a
  quarter of `taken`'s; a checkpoint every 500.
  - *One after the other, each by its ring, and not side by side.* A machine makes as many updates
    either way: 897 an hour by a ring of four, 869 by four runs at once, timed from nothing on the
    CUDA machine (`experiments/commands/ring-timing.sh`). By a ring each is made as `taken` was, and
    the first is there to read in a quarter of the time.
- **Its opponents by kind.** Each kind of deck has a share by the square root of its lists, and the
  lists of a kind are alike. X-Sabers go from 15% of the duels to 6%, the 34 kinds of four lists or
  fewer from 10% to 29%. Each kind alike, as gen 2 did it, would give those 34 more than half.
- **Champions continued, beside.** The same two decks and seeds, begun from `taken`'s network at
  16,000 updates and trained for 1,000 more (0.52 million duels, about what gen 2's champions had;
  too few to meet a past self). Their opponents are played at that network's strength from the first
  duel, the simplest answer to a champion that outgrows them, and they tell whether beginning from
  nothing helps or costs. The rest stands without them.
- **Measured** on the deck against each of the 613 lists, 16 games each, 9,808 in all, every network
  at its first choice on the same deals. In the other seat sit three networks that none of these
  runs trained against: batch seven, gen 2's student, and the recipe's network at 32,000 updates,
  the strongest of gen 3 ([2026-12-19](2026-12-19-recipe-to-32000.md)).
  - The champions from nothing at 500, 1,000, 1,500, 2,000, 3,000 and 4,000 updates against the
    third, and at 1,500 and 4,000 against all three; the continued at 500 against the third and at
    1,000 against all three.
  - `taken` at the same points, at 8,000 against the third and at 16,000 against all three. The five
    other networks of every list as well, at 4,000 and at 16,000, for how far apart two such networks
    lie with one deck at either.
  - Told with each list alike, and with each kind at its share of the champion's duels. The readings
    are by the first, which is how the network of every list was trained, so that a champion gains
    nothing from being measured as it was trained.
- **The other seat.** The recipe's network at 32,000 plays the deck and the network read plays the
  613 lists: the champions at their end, `taken` at 4,000 and 16,000. In training, at no cost, the
  share of its duels the deck wins at each update, beside what it wins with `taken`'s network at
  16,000 in both seats.
- **Opponents that get stronger, only if reading 4 asks for them.** `taken`'s own checkpoints held
  in the other seat, moved up as the champion passes them. The past selves would have to draw from
  another run's checkpoints, and in every duel; not built before it is called for.
- **Built, with no change of the trainer:** the lists' kinds (`tools/deck_clusters.py kinds`,
  `data/deck-clusters/tournament-lists-2011.json`) and a champion's duels by the square root of a
  kind (`weights`, `roots`); the launcher, `experiments/commands/champion-from-nothing.sh`, over
  `from-nothing.sh`, which now takes a file of pairings (`WEIGHTS`); and the report with the
  readings below, `tools/champion_from_nothing_report.py`. Tried end to end at tiny scale on eight
  lists: a champion stopped and gone on, past selves met with the champion's deck in the learned
  seat, one continued, every measure and the report.

## Readings, fixed before it runs

The error of each is its games', by the lists' differences on the same deals, with the spread of
runs at the points it compares, neither under 0.5 points a run: the champions' from their two pairs
of seeds; that of the networks of every list, with the deck, from the five others, which differ in a
lever each and so rather overstate it. For one deck it should come to some ± 1 to 1.5 points (those
five lie about a point apart with one kind of deck): a difference of 3 points is told apart, one of
1 is not.

1. **What many decks at once cost.** Champion less `taken` after as many duels, at 4,000 updates,
   the three opponents alike, for each deck.
   - Over by two standard errors, both seeds over: learning every list at once costs that deck so
     much.
   - Otherwise not told apart, told with the most it could still be, two standard errors above. For
     the common deck that leaves the explanation above little to stand on.

   1,000 and 2,000 updates are its course. By the slope read from 500 to 4,000 updates (+0.6 ± 0.5
   points a doubling), more play of the deck alone would give the common one +1.1 ± 0.9 points and
   the rare one +4.4 ± 3.6: to go by, without a mark. So too the champion less all six networks of
   every list at 4,000, their mean: one run's luck weighs less there, each one's lever more.
2. **Whether champions pay for their duels,** by the common deck. Eleven kinds hold 20 lists or
   more, 435 of the 613. They pay where either holds:
   - At 1,500 updates a champion of each costs what `taken` cost at 16,000, and the champion is over
     `taken` at 16,000 by two standard errors.
   - At 4,000 updates each they cost 44,000 of that network's, and the champion is over `taken` at
     16,000 by more than the 6 points that network would gain by then at the pace of its last
     doubling (+4.18 ± 0.51 on the lists).

   Told with it: the update at which the champion passes `taken`'s end, against the recipe's network,
   and so how many champions that network's duels would buy. The network of every list plays the
   other 178 lists as well, which neither mark counts.
3. **How far apart two champions land,** from each deck's two seeds: how many champions a side a
   lever needs to be read on them. No mark; two pairs tell it roughly.
4. **Whether a champion outgrows its opponents.** Its network playing the other lists less `taken`'s
   after as many duels, at 4,000 updates. Under by two standard errors: it does, and opponents that
   get stronger come up for a decision. Otherwise playing itself is enough.
5. **Where a champion should begin.** The continued at 1,000 updates less those from nothing at
   4,000, the decks and the three opponents alike. Under by two standard errors: from nothing,
   as agreed. Otherwise beginning from gen 3's own network of every list comes up for a decision: a
   quarter of the duels a champion, once that network is made. All four continued begin from the
   one network, whose own luck is in no error here.

## What it decides

- **Champions pay:** gen 3 goes by champions. Its levers are read on them, attention first, with as
  many a side as reading 3 asks; then one for each of the eleven kinds, and their merge.
- **Both decks gain, and champions do not pay:** many decks at once is a limit, and one deck at a
  time is too dear a way round it. The network of every list goes on past 32,000 updates, and
  champions are a quicker place to read levers.
- **The rare deck alone gains:** what the network of every list lacks is play of its rare decks. Its
  own duels shared by kind would give it that with no champion, and is the lever to weigh.
- **Neither gains:** many decks at once is not what holds gen 3 back, or by less than this can tell.

What it does not tell: whether a champion plays the other lists of its kind; what a merge loses (gen
2's network kept 0.875 of its champions' gains); and what comes after 4,000 updates.

## Cost

By `taken`'s pace: on the CUDA machine the ring's four runs make an update each in 15.7 seconds, so
4,000 of the learner's take 4.4 hours; on the development machine in 17.4.

| Part | Runs | Hours |
| --- | --- | --- |
| X-Sabers from nothing | 2 | 8.7 |
| Heralds from nothing | 2 | 8.7 |
| Both decks continued | 4 | 4.4 |
| Measures, some 160 | | 3 |

About 25 hours of the CUDA machine; with a deck on each machine, its measures with it, some 13 of
each.

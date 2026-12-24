# A champion from nothing: one deck alone, against the network of every list

**Status:** COMPLETED

**Agreed:** 2026-12-22, from gen 3's candidates (31), the day it was proposed.

**Last updated:** 2026-12-25 (all eight champions made, measured and searched; read whole below)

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
  seat, one continued, every measure and the report. The searches, added the same day, are the
  launcher's `search` and `ask`; `tools/every_answer.py` now asks networks that are shown the cards
  they remember, as these champions and `taken` are, beside networks that are not, at the same
  decisions (1,100 of a trial's 1,100 played again, the searched network's first choice the same at
  each). Read by the new report, the recipe's own searches give the numbers told of them before.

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

## Told beside them, without a mark

Added on 2026-12-22, before any champion was made. None of these decides anything alone: they say
how large, how soon and of what kind the answers above are. The errors are the games' alone.

6. **How fast.** The update at which a champion passes `taken`'s end (16,000 updates, 8.32 million
   duels) against the recipe's network, each seed's and the pair's, interpolated between its points
   and told in duels too. With it, what a champion so long for each of the 60 kinds would cost:

   | Updates each | Duels each | The sixty beside `taken`'s duels | Hours of the CUDA machine |
   | --- | --- | --- | --- |
   | 500 | 0.26 million | 1.9 times | 33 |
   | 1,000 | 0.52 million | 3.8 times | 67 |
   | 2,000 | 1.04 million | 7.5 times | 134 |
   | 4,000 | 2.08 million | 15 times | 268 |

7. **How far.** A champion less `taken`'s end at each of its points, against the recipe's network.
   By its end `taken` has held an X-Saber deck in 2.52 million seats, more than that deck's
   champion in all its duels (2.21 million, its own and those it met), but a Herald deck in 0.05
   million. So what the common deck's champion has over that end is not play the network lacked,
   but what learning the other lists beside it costs; for the rare deck the two come together.
8. **What the search finds in it.** Networks of every list leave their search some 13 to 15 points
   a game. If a champion leaves as much, it plays its deck better without mending the mistakes all
   these networks share, and those do not come of learning many decks at once; if it leaves much
   less, one deck's duels teach the answers the search finds.
   - *The searches.* What a network leaves differs by the deck, the opponent and its own strength,
     so `taken` is searched in the same games: the champions from nothing at 4,000 updates, `taken`
     at 16,000 and at 4,000, each with the deck on this test's own deals, a game against each of the
     613 lists, the recipe's network at 32,000 in the other seat, by the screen agreed on
     2026-12-14. Told: what each wins at its first choice and searched, the lead of the search's
     answers judged in fresh worlds, its large mistakes a game (ten points or more), those at the
     chain windows and those where it passed and the search activates; and the champions less
     `taken`, game by game.
   - *A stronger network leaves less whatever made it stronger.* The recipe's run left 21.2 points
     at 2,000 updates and 10.9 at 32,000, going from 64.0% to 78.0% at its first choice and from
     85.2% to 88.9% searched ([2026-12-19](2026-12-19-recipe-to-32000.md)). So both are told: a
     champion ahead at its first choice and no better once searched has learned what the search
     already found; one ahead by as much in both has not.
   - *Whose mistakes they are.* At the large mistakes of each network searched, what the others
     would play: the same answer, the search's or a third. The champions, those continued from
     `taken` itself, and the networks of every list are all asked. Of the last, `taken` alone keeps
     what its seat was shown, as the champions do. In the other five's seats a searched game is
     played again without it, and the pilot that places the cards may then place one elsewhere: a
     game that does not come to the searched duel's digest there is left out for all of them (8 and
     7 of 612 in the first two searches). It does not rest on a champion's own value, which its own
     search is made by. To go by, at a network of every list's large
     mistakes on another deck: another such network makes the same one 75.2% ± 2.3 of the time and
     plays the search's answer 9.3%; gen 2's champion of that deck 58.9% ± 2.6 and 22.8%
     ([2026-12-15](2026-12-15-past-selves-first-choice.md)).
   - *How finely.* Two networks of every list searched on the same 514 deals lay −0.58 ± 2.17 points
     apart in what the search gained and −0.21 ± 1.31 in the lead judged: a champion that leaves four
     points less is told apart by the first, one that leaves three less by the second.
   - *What is known.* It points both ways. A champion of gen 2 left its search as much after sixteen
     times its training (+8.17 ± 1.87 points at 960 updates, +8.75 ± 1.90 at 15,360,
     [2026-11-29](2026-11-29-network-search.md)); another's search found 7.7 points, judged, where
     gen 3's network with the same deck left 12.8
     ([2026-12-11](2026-12-11-from-nothing-tournament-lists.md)); and exploiters begun from a
     network of every list played the search's answer at a quarter of its large mistakes after 240
     updates of one pairing, whether they met that network itself or another
     ([2026-12-21](2026-12-21-exploiters-from-the-network.md)).
9. **The common deck and the rare one.** The rare deck's gain less the common deck's, with its
   error, after as many duels and over `taken`'s end. The networks of every list hold X-Sabers in
   15% of their seats and Heralds in 0.3%. If the rare deck gains far more, what those networks lack
   is mostly play of their rare decks, which their own duels shared by kind, or more of them, may
   mend with no champion.
10. **Whether it is still rising at 4,000.** Its gain at each doubling of its updates, 500 to 4,000,
    beside `taken`'s to 16,000, against the recipe's network. A curve gone flat tells a champion's
    ceiling; one still rising, that the comparison was cut short, and the same champions go on from
    where they stand (`LAST=8000`, some 4.4 hours each).
11. **Whether two seeds learn the same play.** Added on 2026-12-23, before a champion was measured, and
    asking nothing new of either machine: from reading 8's answers, how often the two champions of a
    deck make the same first choice at the same decisions, at all of them and at the large mistakes,
    beside a champion with `taken` and with those continued. Two seeds of one recipe over every list
    did at 89.3% of the decisions at 4,000 updates and at 77.8% of the large mistakes, more at each
    doubling ([2026-12-13](2026-12-13-dials-second-seed.md)). Two champions much less alike than that
    have each kept what their seed gave them: luck would be driving what a champion learns, and the
    recipe, its exploration first, would come up for a decision.

## Each deck's first champion gone on, its reading fixed before it does

Agreed on 2026-12-23, once the common deck's first champion was measured at 4,000 updates and before
the rare deck's was: each goes on to 8,000 updates and then to 16,000, `taken`'s own length, before a
second champion of either deck is made. At 4,000 the first stood 10.3 points over `taken` after as
many duels and 2.6 under its end, and against the recipe's network its last doubling gave 9.2 points
where `taken`'s last gave 4.1. Whether it goes past that network or levels off with it no second seed
tells, and a longer run does. The champion continued with the first seed is made between the two
doublings for the common deck and before them for the rare one; the second champions, and what waits
on them, follow.

12. **Whether a champion goes past the network of every list or levels off with it.** At 8,000 updates
    (4.16 million duels, half of `taken`'s) and at 16,000 (as many), less `taken` at 16,000, the
    three opponents alike, each deck by itself.
    - *Past it:* over by two standard errors.
    - *Level with it:* not over at 16,000 updates, told with the most it could still be.
    - *Whether champions so long pay,* by the rule of reading 2: one for each of the eleven common
      kinds costs 88,000 of that network's updates at 8,000 each and 176,000 at 16,000, in which it
      would gain some 10 and 14 points at the pace of its last doubling. Over by more than that.

    A champion alone is taken to lie no closer about than a network of every list does with the deck,
    so that its error stands before a second one is made.

    Told with it, without a mark: its lead after as many duels at 4,000, 8,000 and 16,000, whether one
    deck alone learns faster to the end or only at first; its play of the other lists there, as in
    reading 4, whether weaker opponents are what holds it back; and the network of every list further
    on, the recipe's at 32,000 updates with the deck, against batch seven and gen 2's student, the
    two of the three that it is not.

**The same champions searched further on.** Agreed on 2026-12-23, once the common deck's first
champion was searched at 4,000 updates and before the rare deck's was: each is searched again at
8,000 updates and at 16,000, as reading 8 searches it, on the same deals, once it is measured there.
The first search left as much in the champion as in `taken` at its end (+16.6 ± 2.0 points against
+17.5 ± 1.9; judged, 21.3 ± 1.2 a game against 19.9 ± 1.1; 0.75 large mistakes a game each), where
the champion won 3.6 ± 2.3 points less at its first choice; at the large mistakes of either the other
makes the same one 68% to 69% of the time, as other networks of every list do (65% to 70%). What is
asked is whether that lasts once a champion is the stronger of the two. To go by, the recipe's
network left 10.3 points less for 14.0 more won at its first choice, from 2,000 to 32,000 updates,
and the rare deck's champion stands 13.8 ± 1.4 over `taken`'s end at 4,000 already:

- *about as much less as that:* its duels made it stronger, as more duels of every list would have;
- *as much as in `taken`:* the mistakes stand in a far better player, and playing one deck does not
  mend them;
- *far less:* one deck's duels teach the answers the search finds.

Each search is asked of the same champion at its other points too: whether it still makes, further
on, the large mistakes it made at 4,000.

13. **Which deck leaves the search more to find.** Supposed on 2026-12-23, before the rare deck was
    searched: the Heralds are the simpler to play, and the search finds less with them, whoever plays
    them. Told: the rare deck's gain, lead judged and large mistakes a game less the common deck's,
    with the decisions searched a game and the lead judged a hundred of them, as a deck can leave less
    because its duels ask less often or because its answers are easier. The two champions are the pair
    to go by: at 4,000 updates each has held its deck in as many seats, 2.10 and 2.21 million, where
    `taken` has held an X-Saber deck in 2.52 million and a Herald deck in 0.05, and what the search
    finds in `taken` with the Heralds is also what it has not had the duels to learn. What their
    training tells already points both ways: a duel with the Heralds asks 124 decisions of its two
    seats at 4,000 updates and one with the X-Sabers 158, but the difference is at the chain windows
    (33 and 69), the Main and the Battle Phase asking as much (64 and 60), and in the Main Phase the
    Heralds' champion is the less sure of its answer (an entropy of 0.91 against 0.79).

## What it decides

- **Champions pay:** gen 3 goes by champions. Its levers are read on them, attention first, with as
  many a side as reading 3 asks; then one for each of the eleven kinds, and their merge.
- **Both decks gain, and champions do not pay:** many decks at once is a limit, and one deck at a
  time is too dear a way round it. The network of every list goes on past 32,000 updates, and
  champions are a quicker place to read levers.
- **The rare deck alone gains:** what the network of every list lacks is play of its rare decks. Its
  own duels shared by kind would give it that with no champion, and is the lever to weigh.
- **Neither gains:** many decks at once is not what holds gen 3 back, or by less than this can tell.
- **By the first champions gone on (12).** Past that network's end, and rising where it flattens: one
  deck at a time goes where every list at once does not in as many duels, and champions come up again
  for gen 3 even where reading 2 finds them too dear. Level with it: many decks at once costs time
  alone, and the duels are better spent on the network of every list.

What it does not tell: what a merge loses (gen 2's network kept 0.875 of its champions' gains); and
what comes after 16,000 updates. Whether a champion plays the other lists of its kind was asked after,
below.

## Asked after: the other lists of its kind

Asked on 2026-12-24, once each deck's first champion stood at 16,000 updates and a champion a theme
came up for gen 3 (31): how much of its kind a champion of one list covers already. Without a mark.
Each plays other lists of its kind against the 613, the recipe's network at 32,000 updates in the other
seat, beside `taken` at 16,000 on the same deals: of the X-Sabers' 92 relatives every fourth in the
order of the cards they share with its list, 23 lists at two games a pairing; the Heralds' only one,
at eight.

| The list it plays | Main Deck cards shared | Lists | The champion less `taken` |
| --- | ---: | ---: | ---: |
| X-Sabers, its own | 40 of 40 | 1 | +7.7 ± 1.6 |
| the closest | 32 to 38 | 8 | +6.4 ± 0.5 |
| those between | 27 to 31 | 8 | +2.9 ± 0.7 |
| the furthest | 22 to 26 | 7 | +2.0 ± 0.7 |
| Heralds, its own | 42 of 42 | 1 | +23.1 ± 0.8 |
| its relative | 37 | 1 | +18.3 ± 0.9 |

- With the other X-Saber lists the champion keeps half of what it gained with its own, +3.8 ± 0.5:
  most of it where a list shares 32 cards or more, about a third where it shares fewer, +0.45 ± 0.09
  points for each card more. With the Heralds' close relative it keeps four fifths.
- The champion continued from `taken` for 1,000 updates keeps no more: +1.7 ± 0.3 of +4.6 ± 1.5.
- So a champion of one list is the champion of its near copies, not of its kind. A theme's champion
  needs the theme's lists in its seat. Whether it then gains with each as much as one does with its
  own is not read.

The measures are in `analysis/gen-3/champion-from-nothing-themes/` (ignored).

## Cost

By the pace of the arms from nothing over their first 4,000 updates of the learner: on the CUDA
machine the ring's four runs made an update each in 15.7 seconds (`taken`), 4.4 hours in all; on the
development machine in some 13.6 (`kept`, `rows`), 3.8 hours. By the CUDA machine's:

| Part | Runs | Hours |
| --- | --- | --- |
| X-Sabers from nothing | 2 | 8.7 |
| Heralds from nothing | 2 | 8.7 |
| Both decks continued | 4 | 4.4 |
| Measures, some 160 | | 3 |
| Searches, four a deck, and the others asked at them | 8 | 6 |

About 31 hours of the CUDA machine; with a deck on each machine, its measures and its searches with
it, some 16 of each. By 24 games of each deck tried on another network at 4,000 updates, a search
plays some 40 million decisions with the X-Sabers, 0.7 hours on the CUDA machine, and some 34 million
with the Heralds, 0.75 on the development machine.

A deck's first champion is searched as soon as it is measured, with `taken` at its end; the second
champion and `taken` at 4,000 once all else is made.

The first champions gone on, by their own first 4,000 updates: from 4,000 to 16,000 some 13.2 hours of
the CUDA machine for the X-Sabers and 11.7 of the development machine for the Heralds. Their two
further searches, some two hours of each machine with the others asked at them.

## Read (2026-12-25)

All eight champions are made and measured, and those named below searched. A deck's share of its
games against the 613 lists, the three opponents alike:

| Network | Updates | X-Sabers | Heralds |
| --- | ---: | ---: | ---: |
| A champion from nothing, by seed | 4,000 | 55.1, 55.5 | 58.4, 59.1 |
| The first of them gone on | 8,000 | 61.9 | 63.1 |
| | 16,000 | 65.6 | 66.1 |
| A champion continued from `taken`, by seed | 1,000 | 60.9, 61.2 | 61.2, 61.5 |
| `taken`, every list | 4,000 | 44.8 | 34.9 |
| | 8,000 | 53.1 | 39.1 |
| | 16,000 | 57.7 | 44.6 |

1. **Many decks at once cost both decks,** both seeds over: +10.53 ± 2.65 points with the X-Sabers and
   +23.82 ± 1.79 with the Heralds, after as many duels.
2. **Champions from nothing do not pay,** by the common deck: 16.0 ± 1.1 points under `taken`'s end at
   1,500 updates, 2.4 ± 1.0 under it at 4,000. The Heralds' pass that end at some 1,034 updates, 0.54
   million duels, and stand 14.1 ± 1.4 over it at 4,000.
3. **Two champions land 0.3 to 0.6 points apart,** four pairs of seeds: one champion a side tells a
   lever of 2 points, two a side one of 1. Two networks of every list lie 0.9 to 2.6 apart with one of
   these decks.
4. **A champion does not outgrow its opponents** in 4,000 updates: its play of the other lists is +3.7 ±
   2.7 and +17.7 ± 1.9 over `taken`'s after as many duels.
5. **A champion begins from the network of every list.** Continued for 1,000 updates less from nothing at
   4,000: +5.73 ± 0.57 and +2.60 ± 0.56, together +4.16 ± 0.40, for a quarter of the duels.
6. to 8. are in the tables; one from nothing for each of the 60 kinds, long enough for the Heralds to
   pass `taken`, would take 3.9 times that network's duels. What the search finds:

   | Searched | Updates | X-Sabers: first choice, gain | large mistakes | Heralds: first choice, gain | large mistakes |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | From nothing, 2016 | 4,000 | 43.1, +16.6 ± 2.0 | 0.75 | 49.1, +14.4 ± 1.7 | 0.58 |
   | From nothing, 2020 | 4,000 | 43.4, +17.8 ± 2.0 | 0.74 | 51.9, +10.0 ± 1.7 | 0.55 |
   | From nothing, 2016 | 8,000 | 47.5, +18.4 ± 1.9 | 0.68 | 56.1, +10.6 ± 1.8 | 0.50 |
   | | 16,000 | 55.5, +11.7 ± 1.6 | 0.59 | 58.4, +8.0 ± 1.6 | 0.38 |
   | `taken` | 4,000 | 33.6, +20.6 ± 2.0 | 0.80 | 29.4, +14.5 ± 1.7 | 0.67 |
   | | 16,000 | 46.7, +17.5 ± 1.9 | 0.75 | 36.7, +20.2 ± 1.9 | 0.74 |

   Large mistakes are a game's, each ± 0.04. At 4,000 updates the search finds as much in an X-Saber
   champion as in `taken` at its end and some 8 points less in a Herald one; at 16,000 less in both, by
   5.7 ± 2.5 and 12.2 ± 2.5 points.
9. **The rare deck gains more:** 13.3 ± 0.5 points more than the common one after as many duels, 16.5 ± 0.5
   over `taken`'s end.
10. **All still rise at 16,000:** the champions' last doubling gave +3.9 ± 0.5 and +3.3 ± 0.5, `taken`'s
    +4.1 ± 0.5 and +5.4 ± 0.5, against the recipe's network.
11. **Two seeds make the same first choice** at 88.9% of the decisions of `taken`'s searched duels with the
    X-Sabers and 73.2% with the Heralds, at 77.5% and 77.1% of its large mistakes; two networks of every
    list at 88% and 84%, 70% and 66%. The two Herald champions are the least alike where another network led
    the duel, and as strong as each other within 0.63 ± 0.30 points.
12. **Both go past the network of every list,** at 8,000 updates by 4.2 ± 1.3 and 18.5 ± 1.9 points, at
    16,000 by 7.9 ± 1.3 and 21.5 ± 1.9. By the rule that is under what so many champions cost for the
    common deck (+10, +14) and over it for the rare one. The common deck's lead after as many duels
    shrinks, 10.3, 8.8 and 7.9 points at 4,000, 8,000 and 16,000; the rare one's holds, 23.5, 24.0, 21.5.
13. **The Heralds leave the search less,** in the champions: 5.1 ± 2.0 points a game less at 4,000 updates,
    7.8 ± 2.6 at 8,000, 3.8 ± 2.3 at 16,000. Their duels ask fewer decisions, 45 a game searched to the
    X-Sabers' 65, not easier ones: the lead judged a hundred decisions is the same, 31.3 ± 1.8 and 31.5 ±
    1.4 at 4,000, 23.7 and 23.8 at 16,000. In `taken` the Heralds leave as much as the X-Sabers: it has
    held them too seldom.

## Conclusion

- **Learning every list at once is a limit of gen 3's network,** some 10 points with a common deck and 24
  with a rare one after as many duels; and with a rare deck most of it is that the network hardly ever
  plays it.
- **One deck at a time from nothing is too dear a way round it. From the network of every list it is not:** a
  quarter of the duels, and 4 points better than from nothing. Eleven so made cost 11,000 of that
  network's updates, in which it would gain some 3 points at the pace of its last doubling; the
  continued stand 3.4 over its end with the common deck and 16.8 with the rare one. That sum was made
  after the numbers were known, and is no mark.
- **Practice with a deck teaches a part of what the search finds,** soon with the Heralds, late with the
  X-Sabers. Some 8 to 12 points a game are left at 16,000 updates: champions do not do the search's work.
- **One seed a champion is enough.** Two land within 0.6 points.

For gen 3, agreed on 2026-12-24: a champion for each theme, not for each list, begun from the network of
every list, made once each, added one at a time. What a theme's champion gains with each of its lists
is [its own test](2026-12-24-theme-champion.md).

# Does a network taught the tidier of two answers waste less, and play better for it?

**Status:** FUTURE: read on goat's lists and on gen 3's, taken from early on

**Proposed:** 2026-12-30. A play is wasted where another answer the network was offered leaves the same table
as the turn ends and something more: a card, Life Points, damage, one of the other player's cards gone, the
duel itself won. A network that looks ahead leaves most such plays by the count of the table alone
([2026-12-29](2026-12-29-a-network-that-looks-ahead-at-play.md)). This asks whether the network can be taught
them, so that it needs no look ahead for it.

**Last updated:** 2027-01-01

## Question

If a small share of a network's decisions is checked for waste in training, and the better answer taught over
the wasteful one wherever the check is sure, does it waste less in duels it was not checked in? Is it stronger
for it, or does it only hold its cards back?

## What is known

- Some 303 plays of the network of 32,000 updates that are wasted whatever the other player holds cost 6.1 ±
  1.1 points each, about 0.8 points a seat and duel. So fewer of them is a better play, and not many more
  wins.
- The network is sure of them: it gives its wasteful answer 72% at the median. What it draws in training
  seldom shows it the other one.
- A reward for cards kept was earned by leaving a trap in the hand
  ([2026-12-29](2026-12-29-a-credit-for-cards-kept.md)): nothing here is paid for by the card.
- Every answer of 1% of the decisions played a turn on, and its score moved by the value there, changed
  nothing ([2026-12-17](2026-12-17-every-answer-a-turn-on.md)). Its labels were the network's own estimate of
  one duel, with the noise of both, and its gradient a tenth of PPO's. Here a label is a count of the table
  that holds in five worlds, there are far fewer of them, and each weighs more.

## The cheapest way to earn it

Written down before the run, since a network finds it if there is one. The term pays for a better table at the
end of the turn. The cheapest better table is a card not played. Four things stand against it:

1. *The table has to be the same but for the more.* A card held that would have changed the table is no pair:
   each line then has what the other lacks.
2. *Other worlds.* A card that failed in the duel as it was dealt, against a Set card its seat could not know,
   was a fair risk. The pair is taught only where the one answer leaves more in four other worlds too.
3. *Both ways.* An answer that uses a card and leaves more for it is taught over the one that holds it.
4. *The value's veto.* The table does not know a card wanted in the Graveyard, a field better empty, a hand of
   seven. A pair is let go where the network's value, as the next turn begins, stands lower on the whole for
   the answer that leaves more.

What is left: a card whose use would have paid turns later, and whose holding leaves more now, with a value
that has not seen it either. So how often it uses its cards is read beside what it wastes.

## Protocol

*The check* (`train --tidy-share 0.03`, `ygo_training/tidy.py`). At 3 in 100 of the first decisions of a
transaction, of the four kinds a search judges, drawn by the duel's own seeds: the decision is saved in its
duel, and its four likeliest answers are played on to the end of the turn, both seats at their first choices.
Two ends of the turn are compared card by card with nothing hidden, by the rule the look-ahead uses. Of the
pairs of which one leaves more, and of which the network does not already give that one nine in ten of the two,
the one with the likeliest wasteful answer is played again in four other worlds, what the seat cannot see
dealt again. The duel then goes on by the answer it drew, as it would have
(`tests/test_tidy.py`); its reward is its result.

*The term.* Minus the logarithm of the better answer's chance of the two, weighed as ten transactions of
PPO's policy loss (`--tidy-weight 10`). In a trial of eight updates of 64 duels from the starting network
2.7% of the decisions checked gave a pair. The plain run made 82,662 decisions an update between its
4,000th and its 6,000th, 87 in 100 of them of a kind that is checked: some 2,150 checks an update at this
share, and some 59 pairs among 74,861 transactions. One at a weight of 1 gives a gradient some 0.07 of
PPO's in its minibatch; at ten that is 0.7, in three minibatches of ten, and a quarter over all. In a
quarter of the pairs the wasteful answer was the network's first choice; the others teach it nothing it
would have played, but keep it from drawing it.

*The run* (`experiments/commands/goat-tidy.sh`). The first goat network after 4,000 updates, where its large
mistakes stop falling ([2026-12-28](2026-12-28-goat-from-nothing.md)), goes on for 2,000 by the recipe it was
made with. The same network gone on without the check is there already: after 6,000 updates it is what the arm
is read beside. One thing is not alike: that one met its past selves in a fifth of its duels, and a run begun
from another meets none in its first 2,000 updates.

*The cost.* A check at this share plays some 23 decisions; an update plays about three fifths more of them
than without. The pace is told beside the plain network's on the same machine.

*The measures.* After 500, 1,000 and 2,000 updates every list against every list, 2,304 games: against the
generic pilot, and against the plain network after 4,000, 6,000 and 8,000. After 2,000 the search of 576 of
its own duels, and 576 duels against the plain network after 6,000 for what it plays and holds. What it wastes
is counted by a program of its own (the wasted plays' counter, which shares no code with the check), in 600
duels of each network against itself on the same deals.

## Readings, fixed before the run

1. **Does it waste less?** Turns a game with a play wasted in every other world, beside the plain network after
   6,000 updates and after 8,000: *less* where it is under both by a quarter or more and by two errors; *no
   less* under a tenth. The share of games with one is told beside it, and has to point the same way.
2. **Does it hold back?** *It does* where against the plain network after 6,000 updates it ends its own turns
   with 0.3 cards or more over it in hand, or plays 5% fewer cards and effects a duel; *stalling* where its
   duels against itself last a fifth longer.
3. **Is it stronger?** Against the plain network after 6,000 updates, ± 1.0: *stronger* at 52.0% or more, *at
   no cost* at 48.5% or more.
4. **Does it err less?** Large mistakes a game at even standings, beside the plain networks after 4,000 and
   8,000 taken together: *less* at 0.10 or more under and by two errors, *no less* under 0.05.

*Expected.* It wastes a third less, *less* by the mark two in three. It holds back: one in five. Its strength
within 1.5 points of the plain network's: four in five; *stronger*: one in ten. It errs less by the mark: one
in eight, since plays wasted this way are few of the large mistakes.

## The plain networks counted, and a discard it may misread (2026-12-30, written while the run trains)

The plain networks' counts by [the count of wasted plays](2026-12-30-wasted-plays.md), 600 deals of the
twelve lists each, with a play wasted in all of eight other worlds:

| plain network after | turns a game | games with one | in 1,000 decisions | turns a game, the discard below left out |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 0.83 ± 0.08 | 39.5 ± 2.0% | 6.8 ± 0.6 | 0.76 ± 0.08 |
| 5,000 | 0.62 ± 0.04 | 38.3 ± 2.0% | 5.1 ± 0.4 | 0.59 ± 0.04 |
| 6,000 | 0.61 ± 0.05 | 35.0 ± 1.9% | 5.2 ± 0.4 | 0.58 ± 0.05 |
| 7,000 | 0.67 ± 0.06 | 37.3 ± 2.0% | 5.5 ± 0.5 | 0.61 ± 0.06 |
| 8,000 | 0.73 ± 0.06 | 40.2 ± 2.0% | 5.6 ± 0.4 | 0.65 ± 0.06 |

*One run wanders.* The count falls from 4,000 to 5,000 updates, stays to 6,000 and rises again to 8,000, by
some 15 to 20% beyond what a longer training explains; the errors are of the deals alone. So the plain
networks after 5,000 and 7,000 updates are counted too, the 7,000 after the first reading was made. The first
reading stays as it is, under both the 6,000 and the 8,000, and the five are told beside it: a trained
network inside their range has shown nothing. With the discard below left out the rise is less, 0.58, 0.61
and 0.65.

*A discard the table may misread.* Thunder Dragon as goat plays it may be discarded with none left to
fetch, and the three lists that play it want a LIGHT monster in the Graveyard for their Chaos monsters. The
table sees a card gone for nothing: 9 to 15% of the turns counted. A seat that plays it, 294 of them in the
600 deals:

| plain network after | discards with none left, a game | surely wasted of them | followed by a Chaos monster the same turn | Chaos monsters summoned, a game |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 0.34 ± 0.04 | 59 of 99 | 6 | 0.98 ± 0.06 |
| 5,000 | 0.13 ± 0.02 | 26 of 38 | 3 | 1.07 ± 0.06 |
| 6,000 | 0.21 ± 0.03 | 34 of 61 | 5 | 1.04 ± 0.06 |
| 7,000 | 0.29 | 52 of 85 | 8 | 1.06 ± 0.05 |
| 8,000 | 0.42 ± 0.04 | 68 of 123 | 16 | 1.08 ± 0.06 |

Mostly the table is right. The network that makes the discard half as often summons as many Chaos monsters;
of the 161 discards surely wasted five were followed by such a summon the same turn; and the card can be
discarded in any later Main Phase of its own, the turn the monster comes, and pays a cost until then. So a
trained network that makes the discard less has not been taught a mistake by that. The guard is what the
discard is for: *something of worth is given up* where a seat with Thunder Dragon summons fewer Chaos
monsters a game than the plain networks after 6,000 and 8,000 updates together (1.06), by two errors; the
veto is then looked at before anything goes on to other lists, which have cards wanted in the Graveyard
too. The first reading is taken both ways, and *less* stands only where it stands with the discard left out
as well.

The look-ahead's rule asks how the duel ends besides: of 19 duels it changed with these three lists, three
turned into wins and one into a loss.

## Read (2026-12-30): it wastes a third less, at no cost, and does not hold back

2,000 updates from the first goat network at 4,000, 3 in 100 of the decisions checked; its duels counted,
played and searched as the plain networks' are.

| | after the correction | plain, 6,000 | plain, 8,000 |
|---|---:|---:|---:|
| turns a game with a play surely wasted | 0.42 ± 0.04 | 0.61 ± 0.05 | 0.73 ± 0.06 |
| the same, Thunder Dragon's discard left out | 0.42 ± 0.04 | 0.58 ± 0.05 | 0.65 ± 0.06 |
| games with one | 26.2 ± 1.8% | 35.0 ± 1.9% | 40.2 ± 2.0% |
| decisions surely wasted, in 1,000 | 3.7 ± 0.3 | 5.2 ± 0.4 | 5.6 ± 0.4 |
| a win on the table not taken, turns a game | 0.38 ± 0.03 | 0.58 | 0.57 |
| Chaos monsters, a seat with Thunder Dragon | 1.02 ± 0.05 | 1.04 ± 0.06 | 1.08 ± 0.06 |

1. *It wastes less.* 0.69 ± 0.08 times the plain network's turns at 6,000 and 0.58 ± 0.07 times those at
   8,000; with the discard left out 0.73 ± 0.09 and 0.65 ± 0.08. It is under each of the five plain points
   counted, under the lowest of them in 99.9% of the draws, 99.6% with the discard left out, and 0.61 ± 0.06
   times the five together. It fell across the kinds of play: going to battle, ending the turn, passing,
   Thunder Dragon.
2. *It does not hold back.* Against the plain network at 6,000, 576 duels: 2.05 cards in hand as its own
   turns end for 2.09 (-0.04 ± 0.05), 2.30 cards and effects a turn for 2.23; its duels against itself last
   14.9 turns for the plain one's 16.1.
3. *At no cost*, just inside the mark, and no stronger: 48.9% against the plain network at 6,000, 50.9%
   against the one it began from, 46.9% against the one at 8,000, 92.4% against the pilots (2,304 games
   each, ± 1.0, ± 0.5 against the pilots). What was wasted less is worth about half a point by [the cost of
   a wasted play](2026-12-30-wasted-plays.md), measured on the lists of 2011, and this cannot tell so
   little.
4. *It errs no less by the mark*: 0.52 large mistakes a game at even standings for 0.57 over the plain
   networks at 4,000 and 8,000, 0.05 ± 0.04 fewer where 0.10 was asked.
5. *Nothing of worth is given up by the guard*: 1.02 Chaos monsters a game for the 1.06 of the plain
   networks at 6,000 and 8,000, 0.04 ± 0.06 fewer.

*What the guard does not see.* A seat that plays Thunder Dragon also discards it to fetch a card less
often: 0.68 ± 0.03 times a game for 0.77 over the two plain networks, 0.09 ± 0.02 fewer. With five in six
of the discards for nothing went one fetch in nine, which is a card gained: being taught that the play
wastes where nothing is left to fetch has made it a little less likely everywhere. No count here says
whether those fetches come later or never. On other lists it is watched for: a play taught to be a waste in
one place, made less where it is a gain.

*Was the better answer only pushed out of sight?* No. The training plays on the four likeliest answers, the
count each of the six next to the one played. By the place of the better answer, first to sixth, the plays
surely wasted are 265, 191, 91, 42, 26 and 17 for 369, 226, 114, 76, 59 and 24 of the plain network at
6,000: the places the training does not ask fell with the rest. The answers beyond the sixth, which 9 to
10% of the decisions have, were asked on the same deals afterwards: 27 for 43, and 87 of the plain one at
8,000. With every answer asked it wastes a play in 0.44 ± 0.04 turns a game for 0.63 ± 0.05 and 0.77 ±
0.07, 0.69 ± 0.08 and 0.57 ± 0.07 times as many, as with six. The network gives the better answer no less
chance either, 0.080 in the middle for 0.081.

*On goat's lists the fall is whole within the first thousand updates* (counted on 2026-12-31). After 1,000
of the 2,000 the network makes a surely wasted play in 0.33 ± 0.03 turns a game, 0.53 ± 0.05 times the
plain one at the same age (0.62) and under its own 0.42 at the end, 0.77 ± 0.09 of it. By decisions the two
are level, 3.65 and 3.66 in a thousand, and the games with one 24.5% and 26.2%: the second thousand added
nothing to what is surely wasted. What went on down is the count by the table as it lies, 10.8 then 9.2 in
a thousand decisions, and the wins not taken, 0.44 then 0.38 turns a game. Thunder Dragon's discard with
none left had gone by then, 14 times in 600 games for the start's 99. On gen 3's lists the second thousand
still paid, below.

*A design that reads the cards wastes less by itself.* The goat network of the newer design after 8,000
updates, with no correction, makes a surely wasted play in 0.57 ± 0.04 turns a game for the first design's
0.73. A fifth of its turns are Time Seal activated in the other player's turn, which [the count marks
wrongly](2026-12-30-wasted-plays.md); without those 0.45 for 0.73, and with Thunder Dragon's discard left
out too 0.43 ± 0.04 for 0.65, 0.67 ± 0.08 times as many: as few as the first design leaves after 2,000
updates of the correction (0.42). The wins it does not take are 0.42 ± 0.03 turns a game, under each of the
first design's five points. The check in training compares the tables at the same place, as does the rule
of a network that looks ahead, so both would have Time Seal kept to the seat's own turn, where it skips the
same draw: a card held a little longer, not one lost. The networks trained here activate it surely
wastefully once and never in 600 games, and the lists of 2011 may not play it.

*What is not known.* It is one run, of one start.

As the first four readings were fixed: *less*, at no cost and with no holding back, so it goes on to the
lists of gen 3.

*Told after, not one of the marks: the effects it uses less.* Eight effects are marked ten times or more in
the plain networks' duels at 6,000 and 8,000. Where no other answer is marked better, the trained network
uses the eight together 0.96 ± 0.03 times as often a game as the plain network at 6,000 and 0.92 ± 0.03
times as often as the two; the one at 8,000 plays longer duels. Against the two, Thunder Dragon alone is
used less than by either in every draw, 0.83 ± 0.03; Creature Swap, Tribe-Infecting Virus, Metamorphosis and
Monster Reincarnation lean the same way, 0.66 to 0.90; Mirror Force and Time Seal are used more, 1.21 ± 0.08
and 1.28 ± 0.15. All activations together are 0.97 ± 0.02 of the two's, attacks 1.01 ± 0.02, Summons and Sets
1.05 ± 0.02. One play all but goes: Thousand-Eyes Restrict's position is changed 40 times for 127 and 165,
while it attacks as often, 247 times for 239 and 261. Those changes mostly had nothing follow, neither an
attack that turn nor one of the other player's on the next, as no other monster attacks beside it.

## On gen 3's lists: what is run, and its readings fixed before it is (2026-12-30)

The same correction, the same share of 3 in 100 and the same weight, on the 613 tournament lists of 2011:
2,000 updates more of the newest design (Muon, answers that read the cards, the full view) from its own
network after 4,000 updates, beside that run's plain networks after 6,000 and 8,000
(`experiments/commands/lists-tidy.sh`). There is less to mend: that network wastes a play in 0.43 ± 0.05
turns a game, where the first goat network at the same age did in 0.83 ([the
count](2026-12-30-wasted-plays.md)).

*Is the table right on these lists?* They have cards wanted in the Graveyard and hands wanted empty. Of 303
marks of the kind that is taught here, better in every other world, played on in 64 fresh worlds, the
better answer was ahead by 6.1 ± 1.1 points, and behind at 15, by 4.6 at most. The veto by the network's
value takes some of those away besides. So nothing is left out of what is taught.

1. **Does it waste less?** The count over 600 deals of the ten tournament lists of [the earlier
   counts](2026-12-30-wasted-plays.md), every list against every list, eight other worlds: *less* where the
   turns a game are under those of the plain networks after 6,000 and after 8,000 by a quarter or more and
   by two errors, and the games with one fall as well; *no less* under a tenth.
2. **Does it hold back?** As on goat's lists, against the plain network after 6,000: 0.3 cards more in hand
   as its own turns end, or 5% fewer cards and effects a duel.
3. **Is it stronger?** 2,452 games against the plain network after 6,000 updates, ± 1.0: *stronger* at
   52.0% or more, *at no cost* at 48.5% or more. Against batch seven it is told beside the plain ones.
4. **Does it err less?** Large mistakes a game at even standings beside the plain network after 6,000, 600
   games of each: *less* at 0.10 or more under and by two errors, *no less* under 0.05.
5. **Is a good play made less?** On goat's lists a card that also gains was used less where it gains. For
   each effect that the count marks ten times or more in the plain networks' duels, how often a seat that
   plays it uses it where nothing is wasted, that is where no other answer is marked better: *a gain given
   up* where over all of them together that falls by a tenth or more, by two errors, against the plain
   network after 6,000, trained as long; against the two plain ones together it is told beside. On goat's
   lists this would have read 0.96 ± 0.03, as above.

   *Which effects those are, fixed on 2026-12-31 before the trained network is made.* On goat's lists the
   eight were wasted surely, in every other world, ten times or more. Here the waste is spread over ten
   lists: in the 600 duels of the plain network after 6,000 only Shrink is, at 0.08 uses a game, on which a
   tenth cannot be read. So here every mark counts, sure or by the table as it lies, a win not taken and a
   loss not avoided among them: every effect marked at all ten times or more in the duels of the two plain
   networks together, never the trained one's. In those of the first alone they are 15, used 4.39 ± 0.11
   times a game where nothing is marked. The set is drawn from duels it is then compared with, which can
   only lean towards a fall, so every activation, chosen by nothing, is told beside, and so are the two
   narrower sets.

*What it is held to, counted before it is made (2026-12-31).* The plain run over the 600 deals: the network
the correction starts from and the two it is read beside.

| | plain, 4,000 | plain, 6,000 | plain, 8,000 |
| --- | ---: | ---: | ---: |
| turns a game with a play surely wasted | 0.507 ± 0.034 | 0.547 ± 0.041 | 0.517 ± 0.039 |
| games with one | 34.7% | 37.3% | 34.5% |
| wins that turn not taken, turns a game | 0.468 ± 0.031 | 0.333 ± 0.023 | 0.330 |
| the game lost after one | 36 | 29 | 27 |

The plain run wastes as much at 8,000 as at 4,000, where the first goat network's went from 0.83 to 0.61 at
6,000 and to 0.73; the 0.43 ± 0.05 above are the first 200 of these deals. It only comes to take more of
its wins: at 6,000 a third fewer are missed. So *less* asks for 0.39 turns a game or under. The waste is
spread: entering the Battle Phase and passing are the plays wasted most often, 89 and 53 times in the two
later networks together, then attacks with Infernity Archfiend, 47.

The effects of the fifth reading are 25 with the second network in, used 5.93, 5.91 and 6.01 times a game
where nothing is marked, ± 0.14: the 4,000 is 1.00 ± 0.02 of the 6,000 and the 8,000 1.02 ± 0.02, so a fall
of a tenth would be plain. Single effects wander by a third between plain networks, Shrink and Royal
Tribute among them, and are not read one by one.

*Expected.* It wastes less by the mark: three in five, a quarter less being nearer the edge here. It holds
back: one in eight. Within 1.5 points of the plain network: four in five; *stronger*: one in ten, since a
third of so few plays is worth under a point. It errs less by the mark: one in ten. A gain given up: one in
three.

*What it decides.* Less, at no cost and with neither held back nor given up: the correction belongs to the
recipe of the final gen 3. Less, with gains given up: taught at a lower weight, or only where the network's
own value agrees by more, before it is taken. No less, or weaker: left to the look-ahead's rule, which
stays whatever comes of this.

## Read on gen 3's lists (2026-12-31): it wastes half as much, at no cost, and gives nothing up

| | corrected, 6,000 | plain, 6,000 | plain, 8,000 |
| --- | ---: | ---: | ---: |
| turns a game with a play surely wasted | 0.277 ± 0.023 | 0.547 ± 0.041 | 0.517 ± 0.039 |
| games with one | 23.0% | 37.3% | 34.5% |
| wins that turn not taken, in every world, turns a game | 0.095 | 0.148 | 0.150 |
| the marked effects used where nothing is marked, a game | 6.02 ± 0.15 | 5.91 | 6.01 |

1. *Less.* 0.277 turns a game, 0.52 ± 0.05 times the two plain networks together and under the lower of
   them in every draw; the games with one 0.64 ± 0.05 times. It is a larger fall than on goat's lists, over
   a base that does not wander.
2. *It does not hold back.* Against the plain network at 6,000, 1,200 duels on the ten lists: 1.46 cards in
   hand as its own turns end for 1.54 (-0.08 ± 0.04), 2.60 cards and effects a turn for 2.61. In duels
   against itself 34.3 cards and effects a duel for 33.6, and 11.5 turns for 11.1, where the plain one at
   8,000 has 11.5.
3. *At no cost*, and no stronger: 50.6 ± 0.4% against the plain network at 6,000 and 49.3 ± 0.4% against
   the one at 8,000, 19,616 games each over the 613 lists, more than were foreseen; 63.9% against batch
   seven.
4. *No fewer large mistakes.* A first search of 600 duels gave 0.520 a game for the plain network's 0.618,
   at both sides' standings together: 0.097 ± 0.043 fewer, just short of the 0.10 asked. As a first search
   has said too much before ([2026-12-29](2026-12-29-a-champion-that-reads.md)), both were searched again
   in 600 other duels, of seed 7012, the mark to be read over the two searches together. The second gives
   0.587 for 0.544, 0.043 ± 0.048 more; together 0.554 for 0.580, 0.026 ± 0.033 fewer, and the points in
   them 1.0 ± 0.8 a game fewer. The errors do not allow even *a little less*: the first search was luck.
5. *No gain given up.* The 25 marked effects are used 1.02 ± 0.02 times as often as by the plain network at
   6,000 where nothing is marked, and 1.01 ± 0.02 times as by the two together; every activation 1.02 ±
   0.02, every attack 1.03 ± 0.02. Giant Trunade alone is used less than by any plain network, 71 times for
   96 and more; one of 25, it is only named.

*Where it fell.* Entering the Battle Phase where ending the turn left more, 18 times for 46 and 43;
passing, 10 for 32 and 21; attacks with Infernity Archfiend, 4 for 13 and 34. Cards of its own and Life
Points kept fell by half or more, wins not taken in every world by a third. Two kinds did not fall: a card
of the other player's not taken, 0.05 turns a game, and a loss not avoided, 0.04. And what cost most stays:
it lost the game after a win not taken in 34 of the 600, for 29 and 27.

*What is left is less sure.* Of its marked plays a quarter are wasted in every world, of the plain
networks' a third or more: so by the table as it lies it falls less, 0.68 ± 0.06 and 0.81 ± 0.07 times a
thousand decisions, than surely, 0.43 and 0.51.

*A turn further would find little more.* The same count with the tables read after the other player's next
turn, in 48 duels of the plain network at 6,000: a play surely wasted in 0.33 turns a game, for 0.71 in the
same duels at the turn's end, and of the 0.33 only 0.04 are not marked there. Asked for in three worlds of
four, with no world worse, 0.77 for 0.96, and 0.19 of them new. After the other player's answer two tables
seldom differ by resources alone. So the correction is not stretched.

*It was still falling when the run ended.* The network halfway, after 1,000 updates of the correction,
counted over the same 600 deals:

| updates of the correction | 0 | 1,000 | 2,000 |
| --- | ---: | ---: | ---: |
| turns a game with a play surely wasted | 0.507 ± 0.034 | 0.365 ± 0.034 | 0.277 ± 0.023 |
| games with one | 34.7% | 25.7% | 23.0% |
| wins that turn not taken, in every world, turns a game | 0.230 | 0.153 | 0.095 |
| cards in hand as its own turns end, in duels against itself | 1.67 | 1.80 ± 0.06 | 1.70 ± 0.04 |

The first thousand leaves 0.72 ± 0.07 of the waste and the second 0.76 ± 0.09 of what is left: nothing says
it is through at 2,000. The wins not taken stand at 0.15 in the plain run at 6,000 and 8,000 and at 0.18 at
16,000 (below), so its points wander by a third on this mark; the corrected one is at the lowest of them
after the first thousand and under all four after the second. The 25 marked effects are used 0.97 ± 0.02 times as often as by the
two plain networks at 1,000 and 1.01 at 2,000. Halfway it keeps some more cards, 0.13 ± 0.06 over the plain
network at 6,000, and at 2,000 no longer (0.04 ± 0.05).

So the run goes on to 4,000 updates of the correction, 8,000 in all (written before it does), by the same
launcher. *It levels* where the third and fourth thousand together leave three quarters or more of the
0.277; *it goes on falling* at 0.20 or under, by two errors. It is held to the same limits as before,
against the plain network at 8,000: 48.5% of the games, 0.3 cards in hand, 0.90 of the uses of the 25
effects; and its large mistakes are read beside those of that plain network. *Expected:* it levels, three
in five; at no cost, four in five.

**At 4,000 updates of the correction, 8,000 in all (read on 2027-01-01): at no cost in strength, and no
fewer large mistakes.** It wins 51.2 ± 0.5% of 19,616 games against the plain network after 8,000 and 52.7
± 0.5% against the one after 6,000; against batch seven 65.3% for the plain one's 64.6, 0.7 ± 0.5 over it
on the same deals. In 600 searched games of each, at their standings together, it makes 0.627 large
mistakes a game for 0.563, 0.064 ± 0.046 more, which is no difference by these errors. Of the decisions
checked in training 26 in a thousand gave a sure pair at first, 20 after some 1,500 updates, and as many
ever since.

**Its waste levels, by the mark.** Counted over the same 600 deals:

| updates of the correction | 1,000 | 2,000 | 4,000 | none, 8,000 in all |
| --- | ---: | ---: | ---: | ---: |
| turns a game with a play surely wasted | 0.365 ± 0.034 | 0.277 ± 0.023 | 0.337 ± 0.034 | 0.517 ± 0.039 |
| games with one | 25.7% | 23.0% | 24.5% | 34.5% |
| wins that turn not taken, turns a game | 0.318 | 0.285 | 0.288 | 0.330 |

The last is 1.23 ± 0.15 of the one at 2,000, where three quarters was the line, and 0.65 ± 0.07 of the
plain network's of the same age. What it has over the point at 2,000 lies in few games: six with five such
turns or more hold 40 of its 202, and the point at 2,000 had none over three; with three counted at most in
any game, 0.300 for 0.277 (seen after the count, so a description). So what the correction does to waste on
these lists it has done after some 2,000 updates; the next 2,000 add nothing, and it stays a third under the plain
network.

Both limits are kept against that network: 1.772 cards in hand as its own turns end for 1.681, 0.091 ±
0.050 more where 0.3 was allowed, and the 25 effects used 1.01 ± 0.02 times as often where 0.90 was. Of
single effects Giant Trunade (0.79 ± 0.08) and Royal Decree (0.80 ± 0.07) are used less.

By the marks the correction belongs to the recipe of the final gen 3. It makes the network tidier, and
neither stronger nor surer in its large mistakes nor another player: the sure waste of a like network was
put at some 0.8 points a seat and duel, and half of that is no more than the error of these games.

## What it decides

*Less*, at no cost and with no holding back: it goes on to the lists of gen 3, from the network of the newest
design, where the look-ahead over it is measured too. *Less* and holding back, or weaker: dropped as it is, and
the veto looked at again before anything like it. *No less* at this dose: what is sure at a decision is not
carried to the next, and teaching single plays is left.

## With the look-ahead on both (written on 2026-12-31, before it is read)

Where people play, a network answers with [a look-ahead](2026-12-29-a-network-that-looks-ahead-at-play.md)
whose own rule already takes back a play that leaves its seat surely worse. That rule stays whatever
training brings; the question is what is left for it to do. The goat network trained with the correction
and the plain one after as many updates, 6,000, both looking ahead by that rule, play 480 duels of 240
deals of the goat lists, the seats changed.

Read: *less is left for the rule* where it changes fewer answers a duel for the trained network than for
the plain one by two standard errors over the deals; between the two goat networks after 8,000 updates it
changed 0.14 and 0.21. And the duels won, 50 where the correction is worth nothing once both look ahead:
*it pays there* at two errors over 50. *Expected:* a third fewer such changes, told by the mark in one case
of two; the duels level, four in five.

**Read (2026-12-31): nothing less is left for the rule, and it does not pay there.** The trained network
wins 46.7 ± 1.8% of the 480 duels, the error over the 240 deals. The rule changes 0.123 of its answers a
duel for what they leave and 0.144 of the plain one's, 0.021 ± 0.024 fewer, in 46 duels and in 57. By
neither mark: once both look ahead the correction is worth nothing on goat's lists, and the duels lean
against it by just under two standard errors, as the 48.9 ± 1.0% without the look-ahead leaned. Its other
answers are changed a little more, 1.66 a duel for 1.52, 0.14 ± 0.07.

*The same on gen 3's lists* (written before it is played). There the correction halved the waste, where
goat's fell by a third, and cost nothing without the look-ahead, 50.6 ± 0.4%. The corrected network after
6,000 updates and the plain one, both looking ahead, play 960 duels: 480 new deals of ten of the tournament
lists, each list against itself, the seats changed. It is read once, when all are played. *Less is left for
the rule*, and *it pays there*, as above. *It costs there* at two standard errors under 50: a network that
will be played with the look-ahead is then made without the correction, whose tidying the rule does at
play; between the two marks it stays in the recipe for where a network plays without one. *Expected:* fewer
changes by the mark, two in three; it costs, one in ten; it pays, one in ten.

**Read (2027-01-01): less is left for the rule, and the duels are level.** The corrected network wins 50.2
± 1.4% of the 960 duels, the error over the 480 deals. The rule changes 0.100 of its answers a duel for
what they leave and 0.160 of the plain one's, 0.060 ± 0.019 fewer, in 76 duels and in 121: three eighths of
those changes are no longer needed. All its other answers are changed as often, 1.81 a duel for 1.84. So
with the look-ahead on both it neither costs nor pays, and by the marks it stays in the recipe: what it
does at play the rule does too, and it is for where a network plays without one.

*The network released from it* (read on 2027-01-01). `gen-3-preview-3`, the network after 16,000 updates
and 1,000 with the correction, against `gen-3-preview-2`, both looking ahead by the same rule, on the same
ten lists: it wins 49.4 ± 1.5% of 842 games, the error over the 398 deals both of whose games were played.
The match was planned at 960 games and stopped where a processor was wanted back, not for what it showed.
Without the look-ahead it wins 52.1 ± 0.5% of 19,616 games over the lists' whole suite, which is another
set of pairings. With it on both, the two are level: what the newer one is better at, the look-ahead gives
the older one too, or is too little to see over this many games. That is one network against the other: how
hard either is for a person to beat is told by games against people only.

## At the end of a long run (written on 2026-12-31, before it is made)

The correction was taught from 4,000 updates on. A network that has all its updates behind it,
`muon+reading+full` after 16,000 (67.5% against batch seven on the lists' suite, the strongest of its size
made from nothing; [its record](2026-12-26-what-learns-faster.md)), goes on for 2,000 updates with the same
share and weight, by the same launcher, on the CUDA machine. If a finished network is tidied as well, the
correction need not be there from early on: it can be given to any network at its end, a champion among
them.

Read beside the network it begins from, over the 600 deals and the games of the first reading: *it tidies a
finished network too* at three quarters or less of its start's turns a game with a play surely wasted, by
two standard errors; *at no cost* where it wins 49.0% or more against its start over two seeds of the
lists' suite, by which time 2,000 plain updates would be worth some half a point; and its large mistakes a
game, at even standings, with no mark, as 600 duels do not tell a sixth. *Expected:* it tidies, four in
five, by a little less than from 4,000; at no cost, nine in ten.

**Its start, counted before the run is read (2026-12-31).** The same 600 deals, with the plain run's
earlier points:

| | 4,000 | 6,000 | 8,000 | 16,000 |
| --- | ---: | ---: | ---: | ---: |
| turns a game with a play surely wasted | 0.507 | 0.547 | 0.517 | 0.475 ± 0.043 |
| games with one | 34.7% | 37.3% | 34.5% | 33.0% |
| wins that turn not taken, turns a game | 0.468 | 0.333 | 0.330 | 0.448 ± 0.029 |
| the same, in every world | 0.230 | 0.148 | 0.150 | 0.180 ± 0.017 |
| the 25 marked effects used where nothing is marked, a game | 5.93 | 5.91 | 6.01 | 6.17 ± 0.15 |
| cards in hand as its own turns end, in duels against itself | 1.67 | 1.66 | 1.68 | 1.72 ± 0.05 |

Four times the training sheds next to none of the waste: the 16,000 has 0.91 ± 0.08 of the three before it
together, where the correction leaves 0.58 ± 0.07 of the 16,000's after 6,000 updates in all. So *it
tidies* asks for 0.36 turns a game or under. The effects' uses are held to the 16,000's own, which are 1.04
± 0.02 times those of the two before it. The wins not taken go up and down along the plain run, so that
mark is read against all four points and not against the start alone.

### Read (2026-12-31): no cost, and less waste than its start, but not by the mark

| over the same 600 deals | its start, 16,000 | with the correction, 18,000 |
| --- | ---: | ---: |
| turns a game with a play surely wasted | 0.475 ± 0.043 | 0.387 ± 0.055 |
| games with one | 33.0% | 22.7% |
| wins that turn not taken, turns a game | 0.448 ± 0.029 | 0.367 ± 0.028 |
| the 25 marked effects used where nothing is marked, a game | 6.17 ± 0.15 | 6.20 ± 0.15 |
| cards in hand as its own turns end | 1.72 ± 0.05 | 1.82 ± 0.06 |
| large mistakes a game at even standings, one search of 600 games | 0.592 | 0.533 |

*It tidies a finished network too: not passed.* It keeps 0.81 ± 0.12 of its start's turns with a play
surely wasted, where three quarters and two standard errors were asked; from 4,000 the correction left 0.58
of the 16,000's. The turns are fewer by 0.088 ± 0.058, 1.5 errors.

*At no cost: passed.* It wins 50.4 ± 0.4% of 19,616 games against its start, over both seeds, and 67.8%
against batch seven for the start's 67.5%. It gives none of the marked effects' good uses up. It ends its
turns with 0.10 ± 0.05 cards more in hand and plays no fewer cards for it.

*Large mistakes:* 0.059 ± 0.051 a game fewer in one search. It had no mark, and nothing is made of it.

*Where the rest lies, looked at after the count and so no reading.* One list, Infernity's tl-00270, holds
78 of the 232 turns that are left, and four of its six mirror games hold 56: turn after turn a monster
attacks another in Defense Position that it cannot destroy, for 200 Life Points. There the waste grew, from
70 turns. Without that list's seats it wastes 0.257 ± 0.024 for 0.358 ± 0.029, 0.72 ± 0.08 of its start,
where the network corrected from 4,000 keeps 0.54 ± 0.06 of the plain ones it was read beside. The Life
Points are not overlooked by the correction: an end of the turn with more of them, and nothing else less,
stands better (`Side::no_less` in `crates/ygo-env/src/board.rs`).

*After its first 1,000 updates, counted afterwards on the same deals.* 0.305 ± 0.025 turns a game with a
play surely wasted, 0.64 ± 0.06 of its start's and under 0.36 by two errors; games with one 24.8%; wins not
taken 0.283 ± 0.022; the marked effects' good uses 6.15 a game; 1.68 ± 0.04 cards in hand as its own turns
end; 50.4% against its start. All it has fewer than the 2,000 lies in the Infernity mirror, 27 turns for
78. Without that list the two points are level, 0.260 ± 0.022 and 0.257 ± 0.024: the fall was whole within
the first thousand updates, and it is 0.73 of the start where the network corrected from 4,000 came to
0.54. The mark was set for the end of the run and stays not passed; a point in the middle that passes,
looked at after the end did not, is no pass. Whether the mirror's stall is a habit that came back in the
second thousand or the luck of four games is counted on 100 new deals of that list against itself, for the
start and both points.

*Against the 7M network of 32,000 updates directly (2027-01-01).* Gen 3's second preview, by the older
recipe ([2026-12-19](2026-12-19-recipe-to-32000.md)), on the lists' suite over two seeds, 19,616 games
each: the point after 1,000 updates of the correction wins 52.1 ± 0.5% and the one after 2,000 wins 52.7 ±
0.5%, after 17,000 and 18,000 updates in all.

#### Infernity's list against itself, 100 new deals (2026-12-31)

| tl-00270 in both seats | its start, 16,000 | after 1,000 updates | after 2,000 |
| --- | ---: | ---: | ---: |
| turns a game with a play surely wasted | 4.75 ± 0.66 | 1.82 ± 0.29 | 2.69 ± 0.54 |
| games with one | 63 | 50 | 49 |
| cards in hand as its own turns end | 1.54 ± 0.15 | 1.16 ± 0.18 | 2.57 ± 0.21 |
| cards and effects played a duel | 54.0 | 47.6 | 40.0 |
| turns a duel | 23.2 | 16.3 | 22.7 |

*The missed mark was the luck of the deals.* The attack for 200 Life Points is the mirror's habit from the
start, and both points have less of it, the end of the run 0.57 ± 0.12 of its start. The six mirror games
among the 600 held 9.3 such turns a game for that network where 100 hold 2.7, and the other two drew about
their own rate. With each network's own rate in those six the 600 deals would read 0.48, 0.31 and 0.32
turns a game. The mark was fixed on the 600 as they fell, and stays not passed.

*But after 2,000 updates it holds cards back with this list.* It ends its turns in the mirror with a card
more than its start, plays 0.74 ± 0.04 as many cards and effects, and uses the two effects that want an
empty hand about half as often (3.22 a game for 5.73). Against nine other lists, in 108 of the 600 deals'
games, it ends its turns with 0.77 ± 0.09 cards for the start's 0.45 ± 0.04, with about as many of those
effects used. After 1,000 updates there is nothing of it in the mirror, and 0.62 ± 0.06 cards against the
others. A card kept counts to the correction as something saved, and to a deck that wants an empty hand it
is a cost: one of the ways to earn the correction without playing better, and seen in the lists' whole
count only as 0.10 cards more.

*Corrected from 4,000 on, it has part of the same habit.* Over the same 100 deals the network corrected
from 4,000 to 6,000 ends its turns in that mirror with 1.87 ± 0.18 cards in hand for the plain 6,000's 1.10
± 0.20, in duels of 24.7 turns for 19.2. It plays as many cards and effects a duel (49.1 for 48.1) and uses
the effects that want an empty hand as often. It wastes in 1.57 ± 0.32 turns a game for 2.10 ± 0.31, and
passes up more attacks that would have taken a monster, in 51 turns of the hundred duels for 12.

*After 8,000 updates it is the plain network that holds back there (2027-01-01).* The same 100 deals:

| tl-00270 in both seats | plain, 8,000 | corrected from 4,000, 8,000 |
| --- | ---: | ---: |
| turns a game with a play surely wasted | 3.80 ± 0.49 | 4.31 ± 0.64 |
| cards in hand as its own turns end | 3.32 ± 0.14 | 2.14 ± 0.17 |
| cards and effects played a duel | 46.4 | 51.3 |
| turns a duel | 37.3 | 28.4 |

The plain run's hand in this mirror reads 1.10 cards after 6,000 updates, 3.32 after 8,000 and 1.54 after
16,000. So it moves by one to two cards from point to point of a run that never had the correction, and the
differences above are no larger: what they were read as, a habit the correction teaches, they do not show.
The waste moves as much, and here the correction leaves none of its gain: the attack for 200 Life Points is
back in both, chosen at near-even odds (0.49 for the attack, 0.27 for the better answer). A pair is let go
where the network's own value stands lower for the answer that leaves more, and for so few Life Points that
is near to chance. One pairing of the lists is no measure of the correction, by either mark.

#### Does it cost that kind of deck? (written on 2026-12-31, before it is played)

What is at hand does not say. On the lists' suite against batch seven the 29 Infernity lists win 4.5 ± 2.5
points less than the start's after 1,000 updates and 3.0 ± 2.5 less after 2,000; corrected from 4,000 on,
they win 1.9 ± 2.4 less than the plain network's at 8,000, where all the lists together win 0.7 ± 0.5 less.
All lean one way, and each may be luck.

So the 29 lists are played in the network's seat, each against 288 lists of the other kinds, 16,704 games a
network on the same deals (`experiments/commands/one-kind.sh`): the start and its two corrected points with
the start in the other seat; and the plain network at 6,000 and the one corrected from 4,000 to 6,000 with
that plain one in the other seat. *It costs the kind* at 2.0 points or more under its plain network, by two
errors; *it does not* at less than 1.0 under; between them perhaps. *Expected:* at the end of the long run
a cost, one chance in two; from 4,000 on, one in three. Where the early correction costs the kind, gen 3
does not take it as it stands: pairs that differ only in cards kept in hand are first left out of what is
taught, or left out for such a deck.

**Read the same day: it does not.** The 29 lists' games won, on the same deals:

| in the network's seat | against | games won | less the plain one's |
| --- | --- | ---: | ---: |
| plain, 6,000 | plain, 6,000 | 40.5% | |
| corrected from 4,000 to 6,000 | plain, 6,000 | 42.1% | +1.6 ± 0.4 |
| the start, 16,000 | the start | 43.6% | |
| corrected for 1,000 updates | the start | 43.2% | −0.4 ± 0.4 |
| corrected for 2,000 | the start | 44.0% | +0.4 ± 0.5 |

None is 1.0 under, so what leaned the other way on the suites was luck. With tl-00270 alone the two late
points are 1.4 and 1.2 under the start in 576 games each, which tells nothing. So the card held back in
that mirror at the end of the long run is a habit between two copies of one network, and other decks do not
make it pay for it. The correction stays as it is for this kind of deck, and whether it holds cards is read
in every network made with it.

*What follows.* At the end of a long run the correction costs nothing and takes away a fifth to a third of
the waste, by the point read, where from 4,000 on it took nearly half. The final network of gen 3 has it
from early on, as was meant, and not as a last polish.

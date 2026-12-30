# Does a network taught the tidier of two answers waste less, and play better for it?

**Status:** FUTURE

**Proposed:** 2026-12-30. A play is wasted where another answer the network was offered leaves the same table
as the turn ends and something more: a card, Life Points, damage, one of the other player's cards gone, the
duel itself won. A network that looks ahead leaves most such plays by the count of the table alone
([2026-12-29](2026-12-29-a-network-that-looks-ahead-at-play.md)). This asks whether the network can be taught
them, so that it needs no look ahead for it.

**Last updated:** 2026-12-30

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
| 6,000 | 0.61 ± 0.05 | 35.0 ± 1.9% | 5.2 ± 0.4 | 0.58 ± 0.05 |
| 8,000 | 0.73 ± 0.06 | 40.2 ± 2.0% | 5.6 ± 0.4 | 0.65 ± 0.06 |

*One run wanders.* The count falls from 4,000 to 6,000 updates and rises again to 8,000, by some 15 to 20%
beyond what a longer training explains; the errors are of the deals alone. So the plain networks after
5,000 and 7,000 updates are counted too. The first reading stays as it is, under both the 6,000 and the
8,000, and the five are told beside it: a trained network inside their range has shown nothing.

*A discard the table may misread.* Thunder Dragon as goat plays it may be discarded with none left to
fetch, and the three lists that play it want a LIGHT monster in the Graveyard for their Chaos monsters. The
table sees a card gone for nothing: 9 to 15% of the turns counted. A seat that plays it, 294 of them in the
600 deals:

| plain network after | discards with none left, a game | surely wasted of them | followed by a Chaos monster the same turn | Chaos monsters summoned, a game |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 0.34 ± 0.04 | 59 of 99 | 6 | 0.98 ± 0.06 |
| 6,000 | 0.21 ± 0.03 | 34 of 61 | 5 | 1.04 ± 0.06 |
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

## What it decides

*Less*, at no cost and with no holding back: it goes on to the lists of gen 3, from the network of the newest
design, where the look-ahead over it is measured too. *Less* and holding back, or weaker: dropped as it is, and
the veto looked at again before anything like it. *No less* at this dose: what is sure at a decision is not
carried to the next, and teaching single plays is left.

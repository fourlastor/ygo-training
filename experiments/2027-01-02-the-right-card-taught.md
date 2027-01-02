# Can the correction for waste teach which card to pick?

**Status:** COMPLETED as a first look: it can, but there is little there to teach; no run is made for it

**Proposed:** 2027-01-02. The correction ([2026-12-30](2026-12-30-a-correction-for-waste.md)) checks
commands, attacks, chain windows and yes-or-no questions, never which card is picked: an effect's target, a
discard, a card taken from a Deck or a Graveyard. Wrong picks cost about five points of winning a duel
([2027-01-01](2027-01-01-the-wrong-card-picked.md)), and the look-ahead gains by mending some of them. This
asks whether the same check, made at picks while the network learns, would mend them in the network itself.

**Last updated:** 2027-01-02

## The doubt

The look-ahead changed 177 picks in its measure, and 168 of those by the lead, the chances of winning after
each card's plays. Only 9 came from the count of the table that the correction goes by. Two picked cards
usually leave two different tables, neither with all the other has, and then the count says nothing.

## What the check finds at picks

`train --tidy-picks S`, beside `--tidy-share`, checks the first card of a share S of the learner's picks in
the same way. A pick that offers a card the seat cannot see is left out: a world dealt there could take
that card from its place. The third preview played against itself on the tournament lists until 96 duels
had ended, every such pick checked and a tenth of the other decisions, those of the duels then still in
flight among them:

| | checked | sure pairs | of them, against its likeliest answer |
| --- | ---: | ---: | ---: |
| main phase | 622 | 24, 3.9% | 6 |
| battle | 204 | 6, 2.9% | 2 |
| chain windows | 748 | 6, 0.8% | 2 |
| yes or no | 40 | 2, 5.0% | 1 |
| picks | 1,370 | 25, 1.8% | 19 |

So the check works there, and a sure pair at a pick speaks against the network's own first choice more
often than elsewhere. But picks are few: for every 100 decisions of the other kinds there are 9 that could
be checked. At the same share they would bring 7% more pairs.

## How many picks are wasted

The count of wasted plays ([2026-12-30](2026-12-30-wasted-plays.md)) has judged picks all along. Read again
over the same 600 deals of each network, turns a game with a play wasted in every world, wins not taken and
losses not avoided among them:

| | a pick wasted | another play wasted | any |
| --- | ---: | ---: | ---: |
| plain, 6,000 updates | 0.092 ± 0.015 | 0.677 ± 0.040 | 0.713 ± 0.043 |
| plain, 8,000 | 0.103 ± 0.015 | 0.668 ± 0.041 | 0.707 ± 0.042 |
| corrected from 4,000 on, 6,000 | 0.083 ± 0.012 | 0.360 ± 0.026 | 0.400 ± 0.027 |
| corrected from 4,000 on, 8,000 | 0.098 ± 0.016 | 0.402 ± 0.035 | 0.455 ± 0.038 |
| the third preview | 0.077 ± 0.011 | 0.383 ± 0.026 | 0.412 ± 0.027 |

*The correction does not spread to what it does not check.* The plays it checks are wasted little more than
half as often, and picks as often as before, within the errors.

*There is little to gain.* The third preview wastes a pick in one game of thirteen. Were every one of them
mended, a play would still be wasted in 0.383 turns a game for 0.412. A run that halved them would move
neither its strength nor this count by more than their errors.

## Conclusion

No run is made for this. What wrong picks cost lies in cards that lead to different tables, which a count
cannot rank: only playing on tells, as the look-ahead does in a game. Labels of that kind cost some 2,000
decisions of the network for each pick checked, and teaching a network the answers of a search has carried
over little ([2026-12-21](2026-12-21-search-imitation-from-nothing.md)).

The option stays, off by default. At the share of the other checks it should slow a corrected run by about
3%, by the number of checks it adds, so it may be switched on in a long run that is made anyway. Its
cheapest way to earn nothing of worth is the correction's own: to avoid picks that can be counted by not
using the effects that ask for them, which the count of effects used would show.

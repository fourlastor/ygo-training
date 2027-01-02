# What does picking the wrong card cost, and does looking ahead at a pick win it back?

**Status:** COMPLETED: asking the picks too pays for the look-ahead, on the lists of 2010-11 and on goat's

**Proposed:** 2027-01-01. Every search of large mistakes here, the look-ahead at play and the check for
waste in training ask about commands, chain windows and questions of yes or no. Which card is then picked,
an effect's target or the card taken from the Deck, they leave to the network's first choice. A duel on a
page, where a face-up monster was taken and a Set one that had been shown was left, asked what that costs.

**Last updated:** 2027-01-02

## What the picks cost

200 duels of the third preview against itself on ten tournament lists, first choices at both seats. Every
pick of a card with two different answers or more was searched by the rule of every other search (the six
likeliest, 8 and then 32 worlds), and where another pick led, both were judged again in 32 fresh worlds
played to the end. A large mistake is ten points or more there.

| the card is picked from | picks searched a seat | another pick better | large mistakes a seat | points a seat loses by it |
| --- | ---: | ---: | ---: | ---: |
| the field, all of it seen | 1.51 | 4.3% | 0.028 ± 0.008 | 0.79 ± 0.30 |
| the field, a Set card among them | 0.76 | 3.3% | 0.015 ± 0.006 | 0.36 ± 0.16 |
| Graveyards, or places mixed | 1.44 | 6.1% | 0.045 ± 0.011 | 1.71 ± 0.70 |
| the monsters to attack, one of them Set | 0.10 | 7.3% | 0.003 ± 0.003 | 0.03 ± 0.05 |
| its own Deck | 1.93 | 10.0% | 0.072 ± 0.013 | 1.97 ± 0.48 |
| its own hand | 0.24 | 6.1% | 0.007 ± 0.004 | 0.14 ± 0.08 |

Two rarer kinds, 31 searched picks in all, cost nothing. Together the picks cost some 5.0 points a duel. By
the look-ahead's own rule, which asks another answer to lead by five points, 0.28 picks a seat would change
and bring nearly all of it, 4.9 points.

**A world cannot be dealt at the pick** where a card the seat cannot see is among those offered. The engine
holds the cards offered by what they are, and a deal at that moment moves the Set card away from the
choice: every world then tells of a pick the duel does not offer. Such worlds are dealt at the command that
led to the pick, and the same answers given up to it.

## The look-ahead asks the picks

`crates/ygo-ahead` looks ahead at the first card of a pick as well, its worlds dealt as above. It knows no
more for it: in whole duels with other hidden cards dealt again at 288 picks, all 10,212 plays turned out
the same to the last bit, as its own test holds it to (`crates/ygo-ahead/tests/ahead.rs`).

**The measure.** 480 deals of the ten lists, each played once by the third preview looking ahead as it does
now at both seats. From a seat's first pick that looking ahead would change, the duel is played a second
time with that seat asking its picks too; what it wins by that is averaged over both seats. A duel no pick
changes counts as no difference.

**Readings, fixed before the run.** Ahead by two of its errors and by a point or more: *it pays*, and the
picks go into the look-ahead where people play. Level within two errors: *not told apart*, and it stays out
until more deals tell. Behind by two errors: *out*. Told beside: how often a pick is changed, and the
seconds a pick costs.

**Read: it pays.** A seat that asks its picks too wins 1.46 ± 0.69 points more, over the 480 deals. A pick
was changed in 177 of the 960 seats (168 of the first changes by the lead, 9 because the other pick leaves
more); of those seats 29 turned a lost duel into a won one, 15 a won into a lost one, and 133 ended the
same. Six picks a seat come up in a duel and 4.3 are looked at, 1.3 seconds each on one core of these. The
lead is 2.1 of its errors: true by the reading, and not by much. Doing nothing (below) was in neither of
the two that were compared.

**Goat, its reading fixed before the run.** 480 mirrors of twelve goat lists by the goat network, in the
same way. The code is one for both formats, so the question is whether it does harm there: behind by two
errors, and goat's look-ahead goes without the picks; otherwise it asks them too.

**Read: it asks them too, and wins by it.** 2.55 ± 0.72 points more a seat over the 480 deals, 3.5 of its
errors. A pick was changed in 164 of the 960 seats: 38 of them turned a lost duel into a won one and 15 a
won into a lost one, seven moved to or from a draw, and 104 ended the same. 6.6 picks a seat come up in a
duel and 5.2 are looked at, 0.8 seconds each, some six seconds in every hundred the look-ahead takes
there. Whether goat gains more by it than the lists of 2010-11 is not told: the two are 1.1 ± 1.0 points
apart.

## Doing nothing is always among the plays

The look-ahead compares the six likeliest answers. Over 120 duels of the same kind, doing nothing (the turn
ended, the phase left, a chain window passed) was none of them at 1,412 of 15,582 commands and chain
windows (9.1%), every one of them in the Main Phase, where seven plays or more may be at hand. Searched
there, ending the turn was the better answer 10 times, worth 0.39 ± 0.28 points a seat, and 0.12 without
the largest single case (Dark Armed Dragon summoned at 99.996%, where ending the turn won 66 points more
often). It is rare, and a seventh play is cheap: it is played on too. The searches that measure networks
keep to the six, so that their counts stay comparable.

## What may follow

It pays at play, so the same picks can be asked in training's own check for waste, and in the search of
large mistakes, whose counts so far leave them out.

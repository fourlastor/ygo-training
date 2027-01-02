# Does the network know what a card does?

**Status:** COMPLETED (a first look, read on 2027-01-02)

**Proposed:** 2027-01-02, as two of its known mistakes speak against it: attacks into a stronger monster,
and Mirror Force used in a fight its monster already wins.

**Last updated:** 2027-01-02

Nothing was trained and no mark was fixed before. The network is the third preview; its duels are against
itself, at first choices.

## Its own attacks: it knows who wins a battle

At each command of the Battle Phase where one monster of its own may attack and the other player has one,
face-up in Attack Position (896 commands in 492 of 940 duels on the ten lists): the chance it gives the
attack, as it stands and with another whole real monster put in the other's place, six for each.

| the attacker's ATK less the other's | as it stands | with another monster there |
| --- | ---: | ---: |
| −801 and under | 0.8 ± 0.1% | 1.2 ± 0.1% |
| −800 to −401 | 4.4 ± 1.6% | 4.1 ± 0.5% |
| −400 to −1 | 23.7 ± 2.2% | 22.9 ± 1.2% |
| 0 | 71.3 ± 3.7% | 70.7 ± 1.9% |
| 1 to 400 | 93.6 ± 1.0% | 92.8 ± 0.7% |
| 401 to 800 | 98.6 ± 0.5% | 97.1 ± 0.5% |
| 801 and over | 99.5 ± 0.2% | 98.9 ± 0.2% |

It goes by the numbers, with a monster it did not meet there as with the one it did. Of the 308 times the
other monster was stronger it attacked 37, 35 of them where 400 or less was missing, and in 34 with a card
in hand or Set. Some of those have a reason (Ally of Justice Catastor, Jain, Machina Fortress,
Gravekeeper's Recruiter); how many have none was not counted.

## A trap against an attack: it hardly asks who wins

The same swap at 264 windows of 201 duels where a Set trap could answer an attack on its own face-up
monster (made on 2027-01-01). With another monster of its own attacked, the trap's chance is 77.6 to 82.1%
where the attack would win and 64.3 to 76.5% where it would fail: 3.5 ± 0.7 points for the outcome itself,
the ATK told apart. With another attacker, 10.3 ± 1.9. In its own duels an attack that would fail is nearly
never met (12 of 819 such windows), as it does not make them.

## What an effect does: it can be told from the network, on cards held out

The network's own encoding of the answer that uses a card, as it is once the answer has read the table,
averaged over each card's uses in 660 duels on all the tournament lists: 254 cards used three times or
more, in 189 archetypes or names. A linear read-out is asked which of nine things the card's effects
declare (`tools/card_records.py`), always on archetypes it was not fitted on. The area under the curve, 50
being chance:

| what it is read from | destroys | Special Summons | draws | negates an activation | the nine, mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| the card's printed data | 70 | 69 | 73 | 84 | 56.8 ± 2.5 |
| the network, its weights drawn afresh | 62 | 61 | 63 | 69 | 56.2 ± 1.9 |
| after 500 updates | 78 | 72 | 72 | 90 | 62.9 ± 1.9 |
| after 4,000 | 90 | 81 | 73 | 98 | 74.5 ± 1.6 |
| after 16,000 | 90 | 85 | 79 | 99 | 75.0 ± 2.1 |
| the third preview | 90 | 85 | 78 | 99 | 75.1 ± 2.1 |

So it holds what kind of thing a card does in a form its cards share, and learned it by 4,000 updates.
Banishing (58) and sending to the Graveyard (49) are not told from it; 20 and 16 cards have them. The cards
it uses in like positions may be told apart by the positions: the network drawn afresh is given the same
ones, and tells little.

## What it says

It knows the rule of battle and the common kinds of effect. Mirror Force in a fight already won is not
ignorance of the card or of the rule: it does not bring the rule to a question where its own duels never
made it matter. The descriptions of cards would tell it earlier what it knows by 4,000 updates, and little
for the play after that.

What it does not say: whether it knows a card's conditions, its costs and its finer text, nor cards seldom
used.

Made by `analysis/gen-3/lost-attacks/{own,own_read,cards,cards_read}.py` and
`analysis/gen-3/knows-effects/{gather,read}.py`, not in the repository.

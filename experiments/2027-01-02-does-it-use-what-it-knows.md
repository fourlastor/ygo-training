# Does the network use what it knows of a card?

**Status:** COMPLETED (a first look, read on 2027-01-02)

**Proposed:** 2027-01-02, after [what it knows](2027-01-02-does-it-know-what-a-card-does.md): a read-out
finds a card's effect in the network's numbers, which does not say that its answers go by it; and whether
the use of Mirror Force goes by the card alone or by the monsters on the field.

**Last updated:** 2027-01-02

Nothing was trained and no mark was fixed before. Errors are over duels.

## Does the use of a card go by what it is worth there?

From the stored searches of two networks of today's recipe (6,000 and 8,000 updates with the waste
correction, 600 duels each against itself): 63,046 times a card's use was offered at a chain window or in
the Main Phase. The worth is the network's own value two turns on after the use, less that after its
likeliest other answer, in worlds dealt again. The correlation of the log-odds of the use with that worth,
the worth's noise taken out by halves of the worlds (0: no link; a perfect player would not reach 1
either):

| Card | At | Link |
| --- | --- | --- |
| Solemn Warning | window | 0.73 ± 0.02 |
| Solemn Judgment | window | 0.69 ± 0.02 |
| Mystical Space Typhoon | window | 0.66 ± 0.03 |
| Dimensional Prison | window | 0.66 ± 0.06 |
| Torrential Tribute | window | 0.62 ± 0.03 |
| Bottomless Trap Hole | window | 0.59 ± 0.06 |
| Mirror Force | window | 0.53 ± 0.06 |
| Book of Moon | window | 0.51 ± 0.02 |
| Monster Reborn | Main Phase | 0.38 ± 0.03 |
| Foolish Burial | Main Phase | 0.29 ± 0.09 |
| Pot of Avarice | Main Phase | 0.16 ± 0.07 |
| Burial from a Different Dimension | window | 0.15 ± 0.07 |
| Call of the Haunted | window | 0.09 ± 0.05 |

Mistakes the network makes both in its answer and in its value do not show here.

## Which cards does the choice go by?

The third preview against itself on the tournament lists, 540 duels; at 7,638 offers of a card's use (at
most 14 of a card in each of six parts) one part of what it sees was replaced by whole other real cards
that stood in such a place elsewhere, and the network asked again. The root mean square change of the
log-odds of the use:

| Replaced | All uses | At a window | Under an attack | Main Phase |
| --- | --- | --- | --- | --- |
| The card used | 4.12 ± 0.04 | 4.32 ± 0.05 | 4.45 ± 0.11 | 3.82 ± 0.05 |
| Their face-up monsters | 1.90 ± 0.04 | 2.00 ± 0.05 | 3.29 ± 0.12 | 1.70 ± 0.08 |
| Its own face-up monsters | 1.40 ± 0.04 | 1.38 ± 0.05 | 1.70 ± 0.12 | 1.45 ± 0.05 |
| Its hand | 1.36 ± 0.03 | 0.79 ± 0.03 | 1.01 ± 0.10 | 1.86 ± 0.05 |
| Its Graveyard | 0.84 ± 0.04 | 0.77 ± 0.05 | 0.29 ± 0.02 | 0.94 ± 0.05 |

Mirror Force (84 offers): the card itself 4.89 ± 0.32, their monsters 4.42 ± 0.29, its own monsters 1.36 ±
0.13, its hand 0.63 ± 0.11, its Graveyard 0.24 ± 0.02. One more monster of theirs in Attack Position makes
it likelier (+1.10 ± 0.21), as Torrential Tribute (+1.42 ± 0.21), and Dimensional Prison less likely (-1.46
± 0.17), as each should be. So Mirror Force goes by the monsters that attack as much as by the card, and
little by its own side, which is where a fight it already wins would be seen. Call of the Haunted hardly
goes by its own Graveyard (0.66 ± 0.05; Monster Reborn 1.60 ± 0.19, Pot of Avarice 1.98 ± 0.30).

Two networks at 4,000 updates, whose answers read the table's cards and do not, one of each: their monsters
move a use in the Main Phase by 1.38 ± 0.05 and 0.85 ± 0.04, its own by 1.40 ± 0.05 and 0.79 ± 0.04; under
an attack by 2.62 ± 0.12 and 2.90 ± 0.13, and 1.31 ± 0.09 and 2.31 ± 0.13. Reading the cards goes with more
use of the field in the Main Phase, and not under an attack.

## The effect taken out

All that a linear read-out could tell of nine kinds of effect was taken out of the answer's numbers as the
score is given them, once it has read the table, changing them least (LEACE, arXiv 2306.03819; 81,718 uses
of 328 cards; 15.4% of their spread). As control the same with the effects dealt at random among cards of a
type, until as much of the spread was gone (six deals). The network so cut, at the uses of cards only,
against itself whole, 960 games each on the same deals from both seats: 47.3 ± 1.3% with the effects out,
47.4 ± 1.2% with the control; its first choice another in 10.4% and 7.5% of the decisions that offer a use.
The effects are worth no more there than as much of anything else (-0.1 ± 1.5). It still knows exactly
which card it is, and the score can read what a linear read-out cannot, so this does not say that it makes
no use of them.

## Are cards that do the same treated alike?

At 5,147 offers in 300 duels, up to ten other cards in the place of the card used; of two such cards of one
printed type, how far apart the log-odds of using them lie: 2.29 ± 0.03 where their scripts name the same
kinds of effect (14,380 pairs), 2.86 ± 0.03 where they share none (55,128): a fifth closer. Under an attack
a tenth (ratio 0.90 ± 0.03).

## What it says

It uses the situation, and most for the cards that answer something: the Solemns, the removal traps,
Mystical Space Typhoon. It uses what a card does a little and which card it is mostly: two cards of the
same effects are still played very differently, though nine kinds of effect are a coarse account of what
cards do. Mirror Force is not played by the card alone. What it leaves out is its own side, which fits its
use in fights it wins. Cards that go by a Graveyard or by banished cards follow their worth least, seen
after the fact, and only Call of the Haunted was held to its Graveyard.

Made by `analysis/gen-3/uses-it/{follows,swaps,read_swaps,erase,alike,read_alike}.py`, not in the
repository.

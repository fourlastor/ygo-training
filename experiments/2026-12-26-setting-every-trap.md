# Is setting every trap a mistake?

**Status:** COMPLETED (2026-12-26). Nothing trained.

**Asked:** 2026-12-26, of two habits that showed in twenty duels played by hand against the network
([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)): cards used for nothing, and a whole back
row put down at once. Is the second a mistake, or do persons fear a full back row more than it is punished?

**In short:** it is no mistake. One trap or quick-play more, Set and not kept in hand, is worth something
to the network however many already lie Set, less each time. In some 86,000 duels of persons against
another game's computer player those who kept a trap in hand won no more often at any number, and less
often where little lay Set. A sweep of two cards or more follows a turn in some 25 only. Nor is attacking
into a full back row, which persons shy from and the network does not. What the network does misjudge is
what Set cards are worth to who faces them: its value is too kind to each by nearly two points. And a card
it was shown in the other's hand is forgotten once any is Set, so it cannot play around one.

## What one more is worth to the network

The searches of the recipe's network at 16,000 updates, both seats its own
([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)): the 145,607 Main Phase decisions of 17,000
games at which it could Set a trap or a quick-play or end its turn. Of those the searches played on, with
no battle left in the turn, the lead of Setting one over ending the turn, in points of winning:

| Already Set | decisions | one more Set, over ending the turn | the last one in hand |
| --- | --- | --- | --- |
| 0 | 10,480 | +5.33 ± 0.13 | +4.5 ± 0.3 |
| 1 | 7,269 | +4.29 ± 0.11 | +3.4 ± 0.2 |
| 2 | 4,218 | +3.26 ± 0.12 | +3.1 ± 0.2 |
| 3 | 1,681 | +2.47 ± 0.17 | +2.3 ± 0.2 |
| 4 | 380 | +1.33 ± 0.32 | +1.5 ± 0.4 |

It is worth more ahead (+6.9 to +2.9) than behind (+3.2 to +0.7). Another Spell Set as a bluff is worth
nothing (+0.4 to −0.6). With two or more Set already it hangs on the card: Bottomless Trap Hole +6.5, Royal
Oppression +6.1, Book of Moon +3.7, Mystical Space Typhoon +3.3, Torrential Tribute +1.3, Mirror Force +0.6
± 0.3.

Two limits. These are the decisions the network is in some doubt about, for only those are searched: it
Sets the card itself at 55 to 75% of them. And it is the network that sits opposite, two turns on and by
its own value: a punishment it does not know how to give does not count.

## Who keeps a trap in hand

The turns left with a trap in hand and a free zone to Set it in, by how many cards lie Set:

| Already Set | the recipe's network, 32,000 updates, both seats, 800 games | persons against gen 1's network, 147 games | gen 1's network, opposite them | persons against the other game's computer, 86,325 duels |
| --- | --- | --- | --- | --- |
| 0 | 11% | 11% | 13% | 5% |
| 1 | 8% | 19% | 3% | 5% |
| 2 | 8% | 22% | 1% | 8% |
| 3 | 9% | 41% | 2% | 10% |
| 4 | 9% | (6 turns) | 3% | 12% |

Persons keep more back the more lies Set. The recipe's network keeps about one turn in ten whatever lies
Set, gen 1's hardly ever.

## What keeping one costs persons

Rogue Duelist's archive of recorded duels ([2026-12-08](2026-12-08-rogue-duelist-batch.md)): persons
against its computer player, with cards of 2004 and 2005. A duel is recorded as its start and its answers,
and plays again in that game's own engine, at the version it was recorded in, not in ours. The version most
were recorded at has 91,251; 2.5% of them do not play again to their recorded end and are left out, as are
those left undecided. That leaves 86,325, of which persons win 89.6%.

The odds of winning at a turn's end, by a logistic model of the life points, the cards in hand by kind, the
monsters and Set cards of both sides, the turn, and what the duel began with (relics, curses, life points):
among turns with as many cards Set or traps in hand, what each trap kept in hand and not Set goes with, in
points of winning in an even duel, errors by duel:

| Set cards and traps in hand | turns | a trap kept in | each one kept, not Set |
| --- | --- | --- | --- |
| 1 | 107,107 | 7% | −6.4 ± 1.7 |
| 2 | 50,046 | 11% | −2.5 ± 1.7 |
| 3 | 17,700 | 21% | −2.5 ± 2.1 |
| 4 or more | 5,119 | 49% | +1.0 ± 3.0 |
| all | 179,972 | | −2.8 ± 1.2 |

- *It is an association.* A trap kept may be the worse card, which makes keeping look dear; who keeps one
  may be the better player, which makes it look cheap. No duel tells who played it.
- *It is another game.* The cards are older, most duels have relics that change the rules, and the computer
  opposite is beaten nine times in ten. Among the 37,744 turns of duels with two relics at most and no
  curse the figure is +0.2 ± 3.1.
- A first reading of 27,000 of the duels had +10.5 ± 4.7 at four or more, and all of them do not bear it out.

## Why it is not punished

Two Set cards or more lost at once in the other player's next turn, by how many lay Set:

| Set | the recipe's network, both seats | the persons' cards, by the computer | the computer's cards, by persons |
| --- | --- | --- | --- |
| 2 | 4.0% | 0.7% | 2.2% |
| 3 | 4.5% | 1.6% | 3.4% |
| 4 | 2.8% | 1.9% | 4.1% |
| 5 | 3.4% | 2.5% | 6.6% |

By the same model a card Set is worth 4.3 ± 0.4 points in an even duel, a trap in hand 1.1 ± 1.3. Lost to a
sweep in one turn of 25, a Set card costs a fifth of a point for every turn it lies there, against some
three points gained by lying there and not in the hand. Most of the 613 lists hold a card that sweeps
(Black Rose Dragon in 91% of them, Giant Trunade 44%, Heavy Storm 36%), but it is seldom there when it
would take two.

## The other side: who faces a full back row

Set cards also tell the other player what they are: spells and traps, some of them ready, where a card in
hand can be anything. So the other side was read too.

**How often persons win**, the computer having just ended its turn, by the cards it has Set. The second row
is what as many cards in all cost the person in an even duel with that many of them Set and not in hand, by
the model above:

| the computer's Set cards | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| persons win | 89.5% | 87.3% | 84.3% | 81.3% | 79.3% | 78.0% |
| Set and not in hand | | −6.2 ± 0.6 | −10.2 ± 0.8 | −12.6 ± 1.1 | −15.4 ± 1.9 | −20.1 ± 4.6 |

What persons learn by seeing them does not make up for facing them. But this computer Sets all it can: what
it holds is mostly what it cannot use yet.

**What meets a player in its own turn.** Over 400 games of the recipe's network at 32,000 updates against
itself, 76% of the cards used by the player whose turn it is not lay Set, 0.29 a turn, and 15% were in
hand, 0.06 a turn (Effect Veiler, Gorz, Maxx "C" and Battle Fader the most).

**Who holds the attack back.** Turns with a monster that can attack and a face-up one opposite that it
beats, and the share in which it attacks, by the cards Set opposite; and what one card more changes in it,
all else alike:

| who | 0 | 1 | 2 | 3 | 4 | a card more Set | a card more in hand |
| --- | --- | --- | --- | --- | --- | --- | --- |
| persons, 45,000 duels | 94% | 92% | 88% | 82% | 76% | −2.3 ± 0.2 | −0.3 ± 0.1 |
| the recipe's network, 900 games | 97% | 96% | 96% | 98% | 100% | −0.4 ± 0.4 | −0.4 ± 0.3 |

Persons play safe before a back row and not before a hand. The network attacks whatever lies there. By its
own searches that is right: attacking leads leaving the battle by 9.5 ± 0.1 points with nothing Set, and
still by 7.1 ± 0.2, 5.7 ± 0.2 and 5.2 ± 0.4 with three, four and five. Of its 11,180 large mistakes in
17,000 games 160 are an attack or a battle it should have left, at most four in a thousand of those
it makes. Nor does holding back go with winning in the persons' duels: in an even duel those who hold back
lose 23.0 ± 1.8 points against those who attack with nothing Set opposite, 18.5 ± 2.0, 12.3 ± 2.7, 3.4 ±
4.4 and 17.8 ± 9.3 with one to four. That too is an association, for who does not attack often cannot well.

## Does the network read a Set card otherwise than a held one?

Its policy sees which is which. Its value was asked twice over, at the first Main Phase decision of each
turn of its own and at its first decision in each turn of the other player's, over 1,500 and 1,200 games
against itself. First the position as it stood and again with the other's unseen cards dealt otherwise
between hand and field, all else the same. Then what came of the games, by how many lay Set and how many
were held, the turns alike, errors by game. In points of winning for a card that lies Set and not in the
hand:

| | its own turn | the other player's |
| --- | --- | --- |
| the same position, a card moved from hand to field: its value | −0.19 ± 0.04 | +0.98 ± 0.05 |
| over positions: its value | −0.3 ± 0.4 | −2.5 ± 0.5 |
| over positions: what comes of it | −1.9 ± 0.8 | −4.5 ± 1.0 |
| so its value misses | −1.6 ± 0.6 | −2.0 ± 0.8 |

- It does read them apart, by seven to nine points either way with four or five cards moved, and by whose
  turn it is. In its own turn the two ways nearly cancel.
- A Set card is worse for it than a held one, more so in its own turn (−1.8 ± 0.6, value and miss together)
  than in the other player's (−1.1 ± 0.8).
- Its value is too kind to Set cards by nearly two points each, some seven for a back row of four.

Training's duels are drawn at a temperature of 1, and a Set card may be worth less in them, badly used. In
1,500 games drawn so its value misses 0.8 ± 0.6 a card in its own turn, half as much, but not told apart
from the 1.6 above nor from nothing. So whether that is where it comes from is open.

Its value chooses no play: it is what each answer's credit is measured from, and the critic was found not
to be what keeps the large mistakes ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)). So no
change of training is made for this. It is to be asked again of a network shown all a player can tell,
which sees when each card was Set.

## Can it play around a card it was shown? Not once the card is Set

In the one duel played by hand where holding back paid, the card was known: a Mirror Force searched for,
then Set. The network's view cannot follow such a card. A card shown in the other player's hand is known
there without its place once the hand is shuffled, as it is after a search. When a card then leaves the
hand unseen, as one that is Set does, the view drops all it so knew there, for it may have been any of
them. In 240 games of the network the champions begin from, against itself, no card Set opposite was known
at any of the 7,705 decisions that had one.

In as many games again 2.17 cards of a hand came to be known a game, both seats together, and 0.98 of them
were later dropped without being seen to leave:

| What was Set | the card dropped | where it was | a game |
| --- | --- | --- | --- |
| a Spell or Trap | a monster | still in the hand | 0.42 |
| | a Spell or Trap | it was the card Set | 0.14 |
| | a Spell or Trap | still in the hand | 0.10 |
| a monster | a monster | still in the hand | 0.12 |
| | a monster | it was the card Set | 0.05 |
| | a Spell or Trap | still in the hand | 0.03 |
| otherwise | | | 0.12 |

- The first line and the sixth need not be lost, for the one kind of card is not Set where the other is.
  Over 360 more games it had forgotten such a card at 4.9% of its decisions. With the card named again its
  first choice is another at 1.2 ± 0.2% of those, one decision in ten games, and its value moves by 1.9
  points in size, +0.2 ± 0.3 on the whole. So little is lost there.
- The second line is the bait's case, one game in seven. Named to it, a Mirror Force among the cards Set
  opposite takes 1.0 ± 0.2 points off its chance of attacking, 89.7%. It was never shown one in training,
  so it had no occasion to learn what to do about it.
- The view of all a player can tell (`--seat-view full`) drops them by the same rule. Both views are to be
  put right with the next change of the input ([gen 3's list](../docs/gen-3-candidates.md), 4).

## Cards used for nothing, there

By the rule of [2026-12-25](2026-12-25-what-changes-the-play.md), a card used at a chain window that leaves
its player a card down and the other's life points as they were: persons spend 0.27 a duel so, 27.6% of
what they use there, and the computer opposite 0.42, 29.3%. As on our own site, where persons and networks
were at 12 to 13% alike, persons are no more careful than who sits opposite. The two games' shares do not
compare: the cards and the windows differ.

## What it means

- Setting whatever it has is not one of the network's bad habits. Nothing is to be taught against it, and no
  measure of style should count it.
- What holding back costs is highest where little lies Set: the first trap or two should go down at once.
- Persons hold their attack back before a full back row and the network does not. On the whole that costs
  it nothing either. It can pay where the card is known: in one of the duels played by hand a Mirror Force
  had been searched for, and was baited with a weak monster. That play is closed to the network, whose view
  forgets the card as it is Set. It is one game in seven, so not what holds its play back.
- Its value hardly tells what the other player holds from what it has Set, though Set cards cost it more.
- The recorded duels of persons can be read this way for other habits, with the same two cautions.

## How to read it again

The scripts and what they gathered are kept outside the repository:
`analysis/gen-3/what-changes-the-play/backrow/` (`set_all.py`, `traps.py` for the searches, `kept.py` for
the hands, `attacks.py`, `hold.py` and `hold_large.py` for the attacks, `met.py`, `reads.py` for the
value), `known/` beside it (`known.py`, `forgets.py`, `restored.py`) and, for the persons' duels, a folder
beside the archive. No duel, name or list of theirs is in this repository.

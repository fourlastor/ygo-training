# Where the answers at chain windows go wrong

**Status:** FUTURE (the duels against itself and against the pilots read; persons' games next)

## Question

A network spends a trap on an attack that fails anyway, and hardly looks at who would win
([2027-01-01](2027-01-01-waste-in-most-worlds.md)). Are there other situations of the kind at chain
windows, where one answer is clearly better and the network gives the other?

## What is read

Every search of a network's duels plays both answers of a window on, in eight worlds or more, to two turns
later. Eight searches of networks of the newest recipe are read together: their duels played again from
their records, and each window where an effect and passing were both played on put back on what its seat
saw there. They are 167,624 windows of 4,867 duels on 1,566 deals. Duels that do not play again to their
length are left out (266 more). The worth of an answer is the network's own value two turns on, in points
of winning; the seats are played on by the network, so a habit it has itself is judged by the player who
has it.

Windows are put together by the card, the answer given and one or two things the seat sees: what opened the
window, how a battle would end, what stands on both sides, the cards in hand, the Life Points, what the
trap would hit. A situation is found on the deals of even number and told again on the odd ones, by two
standard errors. Errors are over deals.

## Against itself

- **No situation where the usual answer loses on the average.** Of 56,449 in four of the searches 70 were
  found and none told again. A loss of 12 points put on one card's windows is found. With the two first
  searches, planted losses of 10 points were found in 42 of 50 groups of 80 to 200 windows, of 6 points in
  16 of 23 groups of 200 to 600; smaller or rarer ones would be missed.

- **Large mistakes gather where the other player has just done something.** Their summon, a monster's
  effect or a spell opens 13% of the windows, and 185 of 380 large mistakes lie there (six searches); on
  the other two's deals, which had no part in finding it, 46 of 104. After their summon the cards are
  Solemn Warning (30 of 113), Solemn Judgment (23), Torrential Tribute and Book of Moon (14 each), by
  passing about as often as by using (63 and 50).

- **Cards spent for little.** Solemn Warning on a monster under 1,500 ATK that has done nothing yet: 2.4 ±
  1.1 points over passing in 69 uses on the two other searches' deals, for 10.0 ± 1.8 in its other uses;
  1.9 ± 0.8 for 6.4 ± 0.7 where it was found. A trap that answers attacks gains 10.6 ± 0.8 where the attack
  would win, and 1.6 ± 3.0 where it fails anyway, where it is used at 30 of 35 windows. Neither loses by
  this judge. Others found with them did not hold on the other deals, or had too few windows there:
  Bottomless Trap Hole with no monster of theirs over the seat's own, Solemn Judgment on a monster of
  middling ATK, a trap on an attack into a face-down monster.

## Against the pilots

Every search so far is of a network against a network. 600 duels of the third preview against the lists'
own pilots (the generic one), on the deals of the searches' seed 7100, are made, of which it won 519, and
are searched as they were played (`tools/network_search.py play --follow`), the second preview in the
pilot's seat where a play goes on. Fixed before they are read:

- large mistakes at chain windows a duel, and their share after something the other player did, beside the
  third preview's own duels on the same deals;

- the same search for situations. One counts where it is found on the even deals, told again on the odd by
  two errors, and its usual answer loses, or gains under 2 points where the card's other uses gain 4 or
  more.

*Expected:* more large mistakes a window than against itself (three in five), and one situation or more
that counts (two in five).

## Against the pilots, read on 2027-01-01

596 of the 600 duels were played again to their windows: 23,121 with a choice of passing and an effect, in
573 of them. Set beside them is not the third preview itself, as was written above, but the next point of
its run, a thousand updates on, against itself on the deals of the same seed: no search of the third
preview's own duels was made.

| turns with a large mistake, a game | against the pilots | against itself |
| --- | ---: | ---: |
| at a chain window | 0.135 ± 0.017 | 0.075 ± 0.011 |
| at any decision searched | 0.318 ± 0.027 | 0.244 ± 0.021 |

- **More of them, as expected.** Single decisions say more than twice as many (0.550 ± 0.057 a game for 0.250
  ± 0.022), but they count one missed chance again at every window it is missed at: nine times in one turn for
  one Mystical Space Typhoon. So turns are counted here.

- **They are cards held too long.** At the windows 114 of 136 are passes, where a card that lay ready would
  have gained 10 points or more: Mystical Space Typhoon first, then Book of Moon, Enemy Controller and Icarus
  Attack. They do not gather after something the other player did: 20% of them, for 50% against itself.

- **No situation counts**, where two in five was expected. One was found on the even deals and none was told
  again on the odd. The attack traps and Bottomless Trap Hole gain what they did; Solemn Warning on a monster
  under 1,500 ATK that has done nothing gains 2.7 ± 2.8 in 16 uses.

The seat across plays on as the second preview and not as the pilot, and the two networks are not the same
point, so part of the difference may lie there.
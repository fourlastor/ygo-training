# How strong is a network that looks ahead where people play?

**Status:** COMPLETED

**Proposed:** 2026-12-29

**Completed:** 2026-12-30

**Last updated:** 2026-12-31

The search the networks are read by (`tools/network_search.py`, its screen) made fast enough to sit between
a network and a person: `crates/ygo-ahead`, for a page. Before each command, battle step, chain window and
question of yes or no the six likeliest answers are each played on to the seat's first decision two turns
later, by the network's first choices at both seats, in 8 worlds; the best two beside the network's own go
on to 32. Another answer is given where it leads by 3.09 standard errors and by 0.1 on the value's scale,
five points in a hundred. Nothing was trained.

## Against the same network without it

| network | what it knows | games | deals | won |
| --- | --- | --- | --- | --- |
| `gen-3-preview-2`, ten tournament lists | the other list, and what its seat was shown | 192 | 20 | 64.1 ± 4.2% |
| the same | the hidden cards as they lie, the other answers drawn by their odds | 192 | 20 | 82.8 ± 3.5% |
| goat, 8,000 updates, mirrors of the twelve lists | the other list, what its seat was shown, and what follows from it | 240 | 120 | 62.1 ± 2.1% |

The errors are those of the deals and not of the games. A deal given as a record is dealt as its lists are
written, whatever its seed: the 192 games of the first two rows are 20 deals, each played from both seats
some five times, alike until a Deck is shuffled. Until 2026-12-30 they stood here as 192 games apart, ± 3.5
and ± 2.7.

The rows come of the revisions as they were built: the first two before a seat went by the cards it had
been shown (`Recall`), the third with it, and all of them before the leak below was mended. Remembering
changed 5 of 699 answers in nine duels against persons, the leak 3 of 889 in thirteen: neither is expected
to move these rates by more than their errors, and they were not measured again.

## A leak, and what the test had missed

With `cheats` off, nothing of the other player's hidden cards may be told. A test dealt them other cards
and held every play to turn out the same, to the last bit. It did, and the look-ahead still knew more than
it may: in a play the network answers for the other player too, and reads their earlier answers as its own
history. Those were the true ones, with the cards truly Set and the windows declined. The test dealt other
cards and left that history as it was, so both sides of its comparison read it.

Taken away, 7,056 of 51,236 plays (14%) turn out otherwise, and 3 of 889 answers in duels against persons.
A world is now begun with only the commands the seat saw (`Trail::keep_what_was_seen`), and the test takes
the history away with the cards: 50,312 of 50,312 plays the same, and 13,812 of 13,812 for two networks
shown all a player can tell. What a test of hidden information changes must be all that was worked out from
it, not the cards alone.

## At plays that waste a card

A play is marked as wasted where another answer, played on by the network to the turn's end, leaves the
same table and more beside it: a card kept, damage dealt, the duel won. The tool that marks them has a
record of its own. At its marks in 200 duels of `gen-3-preview-2` against itself, with the reading fixed
before it was asked, the look-ahead gives another answer than the network's:

| decisions | another answer |
| --- | --- |
| not marked | 25 of 861, 2.9 ± 0.6% |
| marked | 139 of 798, 17.4 ± 1.3% |
| marked, and wasted in eight other worlds | 96 of 333, 28.8 ± 2.5% |

At 82 of the 96 it takes an answer the tool lists as better in every world, and none of those needs the
wasted play to be kept from the seat afterwards. A better answer is among the six it looks at in 324 of the
333. So it sees the better play and rarely finds it five points better: seven in ten of the surest wastes
are played all the same.

What the better play is worth was asked afterwards, with no reading fixed: at the 303 marks wasted in every
world whose better answer needs nothing kept from the seat, both answers were played on two turns in 64
other worlds. Errors are over the 95 duels.

| the better answer less the wasted one, in points of winning | marks | |
| --- | --- | --- |
| all | 303 | +6.1 ± 1.1 |
| those the look-ahead gives another answer at | 95 | +16.2 ± 1.9 |
| those it leaves wasted | 208 | +1.6 ± 0.2 |

At 254 of the 303 the better answer is ahead by more than two errors, at 15 behind, by 4.6 points at most.
So the look-ahead mends the wastes that cost much, and what it leaves costs little each time: some 0.8
points of winning a seat and duel in all. Such a waste shows to a person all the same, and a play passes
the turn's end on its way to where it is judged.

## Taking the answer that leaves more

Every play passes the end of the turn it begins in. The cards and Life Points are read there, before the
next draw (`crates/ygo-env/src/board.rs`), and an answer is *tidier* than the network's own where it leaves
the same and more, or a duel won, in every world. The two tidier answers that stand best after 8 worlds go
on to 32 beside those that lead, and where none leads by the rule above, one that is still tidier in all of
them is taken unless it lies behind the network's own by two standard errors.

Fixed before it was asked. *Expected:* at the marks wasted in every world whose better answer needs nothing
kept, another answer at 60% or more, for 27% to an answer listed; at unmarked decisions no more than 5%,
for 2.9%. It is *safe* where, over the same deals, the win rate against the network without a look ahead is
not lower by two errors than with the older rule; a gain is not expected to show there, since what these
plays cost against the same network is small.

**At the marks it does what it is for.** Of the 303 marks wasted in every world whose better answer needs
nothing kept, another answer is given at 247, 82% (96 by the lead, 151 by what is left; 32% before); of 30
that need something kept, at one; of 465 wasted in some worlds only, at 46, 10%, three of them by what is
left; and at 25 of 862 unmarked decisions, 2.9%, none of them by what is left.

**It is safe on both networks.** 480 duels each, the mirrors of 240 deals with every list shuffled anew, by
the network that looks ahead against the same one without. Where the rule changed an answer the duel was
played again with the older rule on the same deal; elsewhere the two play alike. Errors are over the deals:

| | with the rule | older rule | less | changed | to a win | to a loss |
| --- | --- | --- | --- | --- | --- | --- |
| gen 3 at 32,000 updates | 66.9 ± 1.7% | 66.9% | 0.0 ± 0.5 | 63 | 3 | 3 |
| goat at 8,000 updates | 62.7 ± 1.6% | 61.9% | +0.8 ± 0.7 | 89 | 7 | 3 |

It takes such an answer 0.17 and 0.27 times a duel. No gain is shown, as was expected against a network
that errs in the same way; what it is worth against persons is not known. These rates take the place of the
first one of gen 3, whose 192 duels were of 20 deals only. With other hidden cards dealt, 6,860 of 6,860
plays, and what each leaves as its turn ends, came out the same.

**An answer that leads may waste a card too** (2027-01-01). The rule above compared the tidier answers with
the network's own only, and only where none led it. In a game a person played on the site against the
cheating look-ahead, the network would have negated Upstart Goblin with Legendary Six Samurai - Shi En. Two
answers led that by the rule, Mystical Space Typhoon chained to it and passing, by 33.0 and 30.7 points,
and the one that led by more was taken: 2.3 ± 2.5 points for a card that stops nothing. Passing left more
in 29 of the 32 worlds, and in three the two tables did not compare.

So of the answers that lead the network's own by the rule, one that leaves more than the best of them in
three worlds of four, and less in none, is now taken in its place, unless it lies behind it by two standard
errors. Of the 106 decisions of the site's games with gen 3 where a look ahead had overruled the network
with a third answer on offer, all came out again as they were given, and the new rule changes this one and
no other. So it is a rare slip that is mended; no change of strength is to be expected, and none was
measured.

## Two networks that both look ahead

[goat-preview-2](../models/goat-preview-2.md) against goat-8000, both looking ahead by the rule above, on
the 240 deals of the goat row, each played twice with the seats changed: it wins 57.7 ± 1.9%, for the 60.0
± 1.0% it wins where neither looks ahead (2026-12-31). So what the better network has over the other mostly
stands with the look-ahead on both: the look-ahead does not take the place of a better network. It gives
another answer 1.46 times a duel, of 81 it looks at, and the older network 1.57 times of 76.

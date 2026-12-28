# Do winning lines hold when the unseen cards are dealt again?

**Status:** COMPLETED (2026-12-28: a line found by repeating one deal is luck; whole turns chosen in worlds
dealt again find little that single decisions do not)

**Proposed:** 2026-12-28, after one deal was played 300 times over by the network: 17% of them won, most by
one line of several plays, a card baited out and taken with the next. Of 88 duels that made the line's main
play on the same turn 27 won: one right choice was not enough.

## What is known

- The search judges one decision at a time, the rest of the duel played by the network's first choices.
  Nearly half of what a large mistake costs lies in the network's own plays later in the same turn
  ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)), which such a judgement takes as they
  come.
- Practice on single decisions, played on in pairs, left fewer large mistakes, but hardly fewer than the
  same hours of plain training ([2026-12-25](2026-12-25-what-changes-the-play.md)). It never compared whole
  turns.
- Foretelling the board play by play tells no more than one pass does
  ([2026-12-27](2026-12-27-can-a-network-foretell-a-play.md)): what is left open is the choice among whole
  lines.
- A line found by playing one deal over and over may win by what the deal holds and no player could know:
  the next draws, the other player's hand.

## Question

Among the whole turns the network would itself think of, are there ones that win more than the turn it
plays, that a search of one decision at a time does not find; and do they still win when all its seat
cannot see is dealt again?

## Protocol

- **Turns.** 300 turns of the network's own, each from another game on the tournament lists, at the turn's
  first command, where its value gives it between 10% and 90%. The network is the recipe's at 16,000
  updates (`gen-3-preview`), in both seats, the other seat at its first choices.
- **Lines.** A line is all its seat answers from there to the turn's end. 128 turns are drawn from the
  network's own chances in the game's own world, and the first 64 of them that are unlike each other are
  kept, beside the turn of its first choices. In the turn the other seat plays its first choices; after it
  both do, but where it is said otherwise.
- **Chosen and judged apart.** The 64 are played in 6 worlds each, the best 8 in 24 more, and the best one
  is judged beside the turn of first choices in 64 fresh worlds, the same for both. A world deals again all
  the seat cannot see. A play made to choose is read two turns on by the network's value, as the search's
  screen reads its own; one made to judge is played to the duel's end.
- **A line in another world** is its answers by what they are (the kind, the card, the target). A command
  the world does not offer ends the line, and the network goes on by its first choices; a question the line
  did not meet is the network's, and the line goes on after it. How much of the line was given is kept.
- **Beside it, one decision at a time:** the same turns searched decision by decision as the screen does
  (the six likeliest answers in 8 worlds, the best two in 24 more, taken at 3.09 errors and 2 points or
  more), the turn it makes judged in the same 64 worlds. On the first turns tried it made some 600 plays a
  turn, and the lines' stages are set to make as many.
- **On the very deal:** the same 64 lines played on in the game's own world, where nothing is dealt again
  and what follows the turn is drawn from both seats' chances, by the same stages; the best there judged
  beside the turn of first choices in 64 such draws, which is what it is worth on that deal, and in the
  same 64 fresh worlds, which is what a line found by repeating one deal is worth elsewhere.
- **Checked at every turn:** the game played on from it by first choices in its own world ends as it did;
  the report is not to be read where one does not.

## How it is read, fixed before it runs

1. **Whole lines against single decisions**, by the mean lead over the turn of first choices in fresh
   worlds: *whole lines find more* at 1.5 times the single decisions' lead or more, the difference by two
   errors; *no more* under 1.1 times; between, *perhaps*: 300 turns more, read once over all. Expected: one
   chance in three of *more*.
2. **Luck of the deal:** of the lead the best line has on the very deal, judged there, the share left in
   fresh worlds: the lines *hold* at half or more, are *luck* at a quarter or less. Expected: about a
   third.
3. **A test for later networks**, without a mark: the turns whose best line leads by 20 points or more in
   fresh worlds are kept as a suite, and each network is read by how often its own turn there comes within
   10 points of the line's.
4. Without a mark: how long the lines that lead are, how likely the network's own chances make them, and in
   how many each play alone looks worse than the first choice.

*More* and *hold* together would be worth a run that teaches whole turns, designed then. *No more*, or
*luck*, ends it, and the suite of (3) stays.

The protocol's details above (the plays read two turns on, the draws after the turn on the very deal) were
settled as the tool was written, and how many worlds the lines are chosen in once three turns had been tried
with small budgets, by the plays the single decisions took there. The turns tried are of another seed and
are not read.

## What was read

**The first 300 turns (2026-12-28).** Every game played on from its turn ended as it did. The turn of first
choices wins 54.1% in fresh worlds; over it:

| The turn played instead | Points in fresh worlds | Another turn than the first choices' |
|---|---|---|
| the best line chosen in worlds dealt again | +3.05 ± 0.52 | 249 of 300 |
| the turn searched one decision at a time | +2.36 ± 0.44 | 77 of 300 |
| the best line of the very deal | +0.44 ± 0.58 | 270 of 300 |

1. *Perhaps.* Whole lines find 1.3 times what single decisions do, 0.69 ± 0.34 points more, for as many
   plays (439 and 482 a turn). As fixed, 300 turns more are made and all are read once.
2. *Luck.* On the very deal its best line leads by 7.60 ± 1.21 points; dealt again, 0.06 of that is left. A
   line found by playing one deal over and over wins by what that deal holds. This ends the thought of
   teaching lines so found, whatever (1) comes to.
3. 18 turns have a line that leads by 20 points or more in fresh worlds.
4. The lead lies in few turns: a tenth of them hold 79% of it. It lies in long turns more than in short
   ones (+4.5 where the turn of first choices has 9 answers or more, +1.6 under), and hardly at all on the
   first turn of a duel (+0.4 ± 1.0). The network would play the best line by its own chances once in 200
   (median), its turn of first choices once in 12.

*Beside the marks.* The lines were always taken where one looked better, a single decision only where the
lead was sure. Taken by that same rule the lines are worth +2.47 ± 0.44, as much as the single decisions.
Where the single decisions change the turn, they bring +9.2 ± 1.4 and the best line +10.0 ± 1.5; where they
change nothing, the best line brings +0.7 ± 0.4. So nearly all that whole turns hold is found one decision
at a time.

**All 600, read once (2026-12-28).** The second 300 are of another seed. Two turns could not be dealt again
and are left out. The turn of first choices wins 54.2% in fresh worlds; over it:

| The turn played instead | Points in fresh worlds | Another turn than the first choices' |
|---|---|---|
| the best line chosen in worlds dealt again | +3.31 ± 0.37 | 505 of 598 |
| the turn searched one decision at a time | +2.37 ± 0.31 | 163 of 598 |
| the best line of the very deal | +0.44 ± 0.41 | 549 of 598 |

1. *Perhaps*, still. Whole lines find 1.4 times what single decisions do, 0.95 ± 0.29 points a turn more,
   for as many plays (454 and 508 a turn): sure to be more, and short of the half more that was asked. The
   difference is in how readily they are taken. Taken only where the lead was sure, as a single decision
   is, the lines are worth +2.63 ± 0.32 beside the single decisions' +2.36 ± 0.31.
2. *Luck*, surer. The very deal's best line leads by 8.22 ± 0.87 points there and keeps 0.05 of it dealt
   again.
3. 39 turns have a line that leads by 20 points or more in fresh worlds. They are the suite.
4. A tenth of the turns hold 75% of the lead. It is +4.4 where the turn of first choices has 9 answers or
   more and +2.2 under, and least on a duel's first turn (+0.8 ± 0.7). Where the single decisions change
   the turn they bring +8.7 ± 1.0 and the best line +9.3 ± 1.0; where they change nothing, the best line
   brings +1.1 ± 0.3.

## Conclusion

Whole turns are not what the recipe lacks. Repeating one deal teaches that deal, and is not to be trained
on. Among turns that hold when the unseen cards are dealt again, most of what can be won is one decision
put right, the rest of the turn following from it by the network's own play; the choice among whole turns
adds about a point a turn at most, for some 450 plays each. No run that teaches whole turns is designed.
The 39 turns stay as a test: a later network is read by how often its own turn there comes within 10 points
of the line's.

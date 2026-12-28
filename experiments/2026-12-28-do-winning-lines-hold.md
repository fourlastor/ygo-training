# Do winning lines hold when the unseen cards are dealt again?

**Status:** FUTURE (designed on 2026-12-28; its tool is to be written)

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
- **Lines.** A line is all its seat answers from there to the turn's end. 64 a turn are drawn from the
  network's own chances, beside the turn of its first choices. After the turn both seats play their first
  choices to the duel's end.
- **Chosen and judged apart.** The 64 are played in 4 worlds each, the best 8 in 16 more, and the best one
  is judged beside the turn of first choices in 64 fresh worlds, the same for both. A world deals again all
  the seat cannot see.
- **A line in another world** is its answers by what they are (the kind, the card, the target). Where a
  world does not offer the next one, the network goes on by its first choices; how much of the line was
  played is kept.
- **Beside it, one decision at a time:** the same turns searched decision by decision as the screen does,
  with as many plays, the turn it makes judged in the same 64 worlds.
- **On the very deal:** the same 64 lines played on in the game's own world, the best there judged in the
  same 64 fresh worlds: what a line found by repeating one deal is worth elsewhere.

## How it is read, fixed before it runs

1. **Whole lines against single decisions**, by the mean lead over the turn of first choices in fresh
   worlds: *whole lines find more* at 1.5 times the single decisions' lead or more, the difference by two
   errors; *no more* under 1.1 times; between, *perhaps*: 300 turns more, read once over all. Expected: one
   chance in three of *more*.
2. **Luck of the deal:** of the lead the best line shows on the very deal, the share left in fresh worlds:
   the lines *hold* at half or more, are *luck* at a quarter or less. Expected: about a third.
3. **A test for later networks**, without a mark: the turns whose best line leads by 20 points or more in
   fresh worlds are kept as a suite, and each network is read by how often its own turn there comes within
   10 points of the line's.
4. Without a mark: how long the lines that lead are, how likely the network's own chances make them, and in
   how many each play alone looks worse than the first choice.

*More* and *hold* together would be worth a run that teaches whole turns, designed then. *No more*, or
*luck*, ends it, and the suite of (3) stays.

## Next step

The tool, on the pool's saved decisions (`DuelPool.save` and `resume`), and a trial of a few turns for its
cost, before the 300.

# Does the network miss the plays that pay only several steps later?

**Status:** FUTURE (design and readings fixed on 2026-12-27, before either check is made)

**Proposed:** 2026-12-27, with the champions of gen 3 put on hold until it is clearer what the recipe
is missing.

A doubling of all the training takes 0.06 to 0.07 large mistakes a game off. That reads as a want of duels,
but not deck by deck. In the 17,000 searched games of the recipe's network at 16,000 updates, the kinds of
one or two lists hold 0.720 ± 0.031 large mistakes a game and those of 61 to 99 lists, with some fifty
times the duels, 0.734 ± 0.015; a doubling of a kind's duels goes with 0.013 ± 0.015 fewer, the 60 kinds
counted alike. Common decks may be harder to play, which this cannot tell.

[What was learned of the mistakes](2026-12-23-can-the-network-tell-its-mistakes.md) suggests another
reading: the network answers from one look at the position and never works out where a play leads. It holds
no sign that a decision is a mistake; its own search finds the better answer by playing a turn or two on
with the same network; nearly half of a mistake's worth is what the network itself would do next in the
same turn. Every change tried so far, of size, view, attention, opponents, credit or step, left it
answering at one look. This is a reading of old numbers. Two checks could prove it wrong before anything is
built on it.

## Protocol

- **1. The turn cut short.** Large mistakes of the seat's own Main Phase, and as many decisions there whose
  first choice was right by as much (10 points or more), at most one of a game, drawn at random from the
  same 17,000 games. The first choice and the other answer are each played on in 8 fresh worlds, the same
  for both, the network of the games at both seats and at its first choices, to its value at the seat's
  first decision two turns on. The seat may give K more commands in that turn (a command of the Main or
  Battle Phase, or an activation in a chain, the selections they ask for not counted) and then must end it:
  K is 0, 1, 2, 4 or without a limit. 300 decisions of each sort.
- **2. Wins within reach.** Positions of the same games at the first command of the seat's Main Phase where
  the other player has nothing Set, so that little is hidden. From each, 256 plays of the turn in the
  game's own world, the seat's answers drawn from its odds at temperatures of 1, 2 and 4; a play that wins
  the duel in that turn is a line the engine itself vouches for. The shortest found is kept, its length the
  plays it takes besides its attacks (a trial of 24 positions, 12 of them winnable, showed five attacks by
  monsters already there counted as a line of five). The network at its first choices then plays on from
  every step of that line. From the position itself it plays on to the duel's end: training gives nothing
  for winning a turn sooner, so a win passed over costs only where the duel is then lost, and that share is
  told beside the other, without a mark.

## How it will be read

The share S(K) is the lead of the better answer over the other with K further commands, over its lead
without a limit; errors by drawing the decisions again.

- **Check 1.** *Looking ahead is what is missing*: S(1) of the mistakes is 0.20 or more under that of the
  right decisions, and by two errors. *It is not*: S(1) of the mistakes is no more than 0.05 under.
  *Perhaps* between: made once more with 300 others of each sort, and read over all. The right decisions
  are the measure because a play that needs several steps may still be known by heart: that alone is no
  sign against the network.
- **Check 2.** Of the positions with a winning line, the share the network does not win that turn, by the
  length of the line; and along the lines it misses, from how many plays before the end it finishes by
  itself. *It fits*: the share missed with lines of three plays or more besides attacks is 20 points or
  more above that with none or one, and by two errors. *It does not*: 5 points or less. Longer lines are
  harder for any player, so this check can refute the reading but not prove it alone. The lines found are
  those the network's own odds can reach, so long wins it never comes near are left out, which counts
  against the reading and not for it.
- If check 1 says *it is not*, the reading is dropped, whatever check 2 tells. If both hold, a network that
  takes several passes and is taught what each play leads to is designed next, in a record of its own, with
  the positions of check 2 as its first measure.

Expected before either is made: check 1 holds, three in five; check 2 fits, four in five.

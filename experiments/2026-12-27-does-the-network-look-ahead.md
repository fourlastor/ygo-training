# Does the network miss the plays that pay only several steps later?

**Status:** COMPLETED (both checks read on 2026-12-27: they fit a network that does not look ahead)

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
  plays it takes besides its attacks (a trial of 24 positions, 9 of them winnable, showed five attacks by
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

## Results

**Check 1: looking ahead is what is missing, by the mark set.** 300 decisions of each sort, every play
made; the lead of the better answer in points of winning, and its share of the lead without a limit:

| Further commands allowed | Mistakes | Share | Right decisions | Share |
| --- | --- | --- | --- | --- |
| 0 | +2.8 ± 0.7 | 0.16 ± 0.04 | +6.8 ± 0.7 | 0.33 ± 0.04 |
| 1 | +4.8 ± 0.8 | 0.27 ± 0.05 | +10.5 ± 0.8 | 0.51 ± 0.04 |
| 2 | +8.0 ± 0.9 | 0.45 ± 0.05 | +13.9 ± 0.9 | 0.68 ± 0.04 |
| 4 | +14.1 ± 0.9 | 0.80 ± 0.04 | +17.3 ± 0.9 | 0.85 ± 0.03 |
| no limit | +17.7 ± 0.9 | 1 | +20.5 ± 1.1 | 1 |

- S(1) of the mistakes is 0.24 ± 0.06 under that of the right decisions. The two sorts differ in what they
  choose between: one of the two answers leaves the Main Phase in 103 of the mistakes and 168 of the right
  decisions. Where neither does, the gap is 0.33 ± 0.08 (0.22 for 0.55, 197 and 132 decisions).
- Of the lines whose better answer goes on with three commands or more, a mistake shows nothing of its
  worth after one (0.01 of it), a right decision 0.29; with two or fewer, 0.67 and 0.78.

**Check 2: it fits.** Of 1,500 positions 441 have a line that wins that turn; the network does not make 88
of them. Every line, played again by its own answers, wins again. A win found in the game's own world may
hang on a draw nobody could foresee, so, added after the count was read, each line was also played in 16
worlds dealt afresh from what the seat saw, its answers told by what they name; 353 win in nine worlds of
ten or more. By the plays a line takes besides its attacks:

| Plays | All lines | Not won that turn | Lines that hold | Not won that turn | And the duel lost |
| --- | --- | --- | --- | --- | --- |
| none | 181 | 1.7 ± 0.9% | 163 | 1.8 ± 1.1% | 0% |
| 1 | 96 | 4.2 ± 2.0% | 81 | 3.7 ± 2.1% | 0% |
| 2 | 57 | 31.6 ± 6.2% | 46 | 32.6 ± 6.9% | 2.2% |
| 3 | 36 | 38.9 ± 8.1% | 21 | 33.3 ± 10.3% | 0% |
| 4 | 20 | 50.0 ± 11.2% | 17 | 47.1 ± 12.1% | 11.8% |
| 5 or more | 51 | 76.5 ± 5.9% | 25 | 68.0 ± 9.3% | 16.0% |

- Three or more less none or one: 56.4 ± 4.8 points over all lines, 48.3 ± 6.4 over those that hold, for a
  mark of 20.
- On the 53 lines that hold and it misses, put on the line itself and left to go on alone, it finishes from
  no play left in 88%, from one in 69%, two in 43%, three in 31%, four in 20% and five or more in 12%. It
  is the same line and the same network: what changes is how far off the win is.
- A win passed over seldom costs the duel: 87% of those 53 are won later all the same, and training gives
  nothing for the sooner win, so it has had little reason to learn them. That weakens this check as a sign
  of what the network cannot do, not as a measure of what a network that looks ahead should do better.

**Check 1 made again** on 600 other decisions (9 shared with the first), though its mark was passed: the
gap at one command is 0.17 ± 0.07, a little under the mark by itself. Over all 1,200 the shares after 0, 1,
2 and 4 commands are 0.12, 0.29, 0.46 and 0.78 for the mistakes and 0.31, 0.49, 0.66 and 0.85 for the right
decisions, and the gap at one is 0.21 ± 0.05: the mark holds, just.

- It is all where the choice is between two plays: 0.31 ± 0.06 (398 and 266 decisions). Where one of the
  two answers is to leave the phase there is none (0.02 ± 0.08; 202 and 334): whether to stop or go on is
  got wrong for some other reason.

## Conclusion

Neither check proved the reading wrong. The plays the network misses are those whose worth shows late, more
than its right decisions at equal stakes, and it finishes a win from one play away in two cases of three
and from five in one of eight. It is no proof that a network taught to look ahead would play better: right
decisions, too, hold plays that need several steps, which it must know by heart, and nothing has been
trained. It is about two thirds of the Main Phase's large mistakes, those between two plays, and not the
choice of stopping.

Next: a network that takes several passes and is taught what each play leads to, in a record of its own.
The positions of check 2 whose lines hold are its first measure.

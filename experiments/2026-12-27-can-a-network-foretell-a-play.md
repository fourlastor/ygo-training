# Can a network foretell what a play leads to, one to four plays on?

**Status:** COMPLETED (design and readings fixed on 2026-12-27, before anything was built; read the same
day: it foretells the board well, one play on and four, and no better step by step than in one pass, so
foretelling the board is not what the network lacks)

**Proposed:** 2026-12-27, after [the network was found to miss what pays
late](2026-12-27-does-the-network-look-ahead.md).

A network that looks ahead would take a play in its head, see the board it leads to, take the next from
there, and choose by what it finds at the end. More passes alone need not become that: nothing asks them
to. Each pass would have to be taught what the board becomes after a play. This first step asks only
whether that can be taught, with no duel played and nothing yet chosen by it.

## Protocol

- **Data.** The 17,000 recorded searches' games of the recipe's network at 16,000 updates against itself on
  the tournament lists, and the 1,000 held out: at every decision the whole input its seat was given.
  445,000 commands of a seat's own turn have the next one of that turn after them, 347,000 the second,
  254,000 the third and 175,000 the fourth. Learned on 15 of the 17 parts, tuned on the other two, read on
  the games held out. Lists of three kinds are left out of the learning whole, for reading 4.
- **A play** is a command with the seat's own selections up to its next command, named by what they are and
  which cards they name. What the other player answers between is not given: it is part of what has to be
  foretold, or cannot be.
- **The network.** The recipe's own, frozen, reads the position into its cards and its state. A new block
  takes those and a play and gives the cards and the state as they would be at the next command, by
  attention among the cards. It is run again on what it gave, with the next play, up to four times, and
  taught at every one.
- **What it is taught** at each: where each card lies and in which position, its ATK, both players' life
  points, whether the Normal Summon is spent, and what the frozen network makes of the real position there,
  its value.
- **Two controls.** *Copy*: nothing changes. *One pass*: a network of the same size told all the plays at
  once, asked for the end alone, with no board in between.
- **What can be known at all.** 1,000 of the plays held out are played again in 16 fresh worlds each, for
  how much of the change of value hangs on cards the seat cannot see.

- **How a change is counted** (written once the recorded plays were counted, before the network is built).
  A card carries no number of its own, so it is followed by its name and its side: of two boards the cards
  that are alike in name, side, place and position are the ones that stayed, and those left over with one
  name and one side the ones that moved. From a command to the next a card leaves its place 1.03 times and
  one comes to another 1.17 times, 1.9 and 2.2 after two, 3.6 and 4.3 after four; nothing changes in 35% of
  the steps, most of them to another phase or an attack. 73% of the cards that come were seen elsewhere
  before; 13% are the seat's own from the Deck and 13% the other player's turned up. Readings 1 and 2 are
  of the cards the seat had seen on the board it began from, one said to be gone counted right where it is;
  what comes from nowhere is told beside them, without a mark.
- **What is told of a play.** Its command and the seat's selections, by kind and by the names of the cards;
  not the cards' numbers as they were then, nor that the seat was asked at a chain window, as either would
  tell what came of the plays before or what the other player did. The recordings hold the commands and not
  the selections, so the games are played again from their answers for those: the target, the cost, the
  card searched out.

## Readings, fixed before it is built

1. **One play on.** Of the cards that change place or position, those foretold right, set against those
   said to change that do not (F1; *copy* has 0). *It can* at 0.80 or more, *it cannot* at 0.60 or less,
   between them *in part*.
2. **Four plays on, from its own foretelling.** The same. *It holds* at 0.60 or more, *it does not* at 0.40
   or less.
3. **What the plays are worth.** The share of the change in value, from the position to the command after
   the plays, that is foretold, of what can be known. *It looks ahead* where at four plays it is 0.30 or
   more, and 0.05 or more above *one pass* by two errors; *it does not* where it is not above *one pass* at
   all.
4. **Cards never met.** The first reading on the kinds left out, over its own on the others, without a
   mark: what it learned of cards, against what it learned by heart.

Where 1 fails, what a card does is not in what the network is given or has learned, and its text or its
script comes before any looking ahead. Where 1 and 2 hold and 3 does not, foretelling the board is not what
the network lacks. Where all three hold, a network that chooses by its own foretelling is trained on one
theme, in a record of its own, and read by its large mistakes at even standings and by the wins of the
look-ahead record that lie three plays away or more, of which today's misses half.

For that network (written before this one is read): its unit is the transaction. The value is taught at a
transaction's first decision alone, so a board foretold is judged only where one ends and the next begins;
what is compared is a command with its selections, a command being worth its best ones. The steps read here
keep to that, each from a command to the next, both the first decision of a transaction, with any window
answered between them inside the step. They count attacks and changes of phase, which the look-ahead
record's plays do not: wins it misses need two to five plays besides attacks, so that network must look
further than four of these steps.

Expected: 0.85 on the first, as most plays do what their card says; 0.55 on the second; on the third 0.25
at four plays, a little above one pass; two chances in five that all three hold.

What a success would not say: that it plays better. Right decisions, too, rest on plays that pay late,
known by heart, and repetition alone mends many of the mistakes [where one pair of lists comes back often
enough](2026-12-27-does-repetition-mend-mistakes.md). Looking ahead is meant for the pairs that do not.

## What can be known at all (2026-12-27, before the network is read)

1,000 plays of the games held out, each made again in 16 fresh worlds, the frozen network answering for the
other player and at the chain windows, the seat's commands and selections those of the record. What differs
from world to world is what the cards the seat cannot see decide.

| Commands on | Plays | The value moves by | Share of that a seat could know | Changed cards, best F1 |
| --- | --- | --- | --- | --- |
| 1 | 988 | 6.0 points | 0.74 ± 0.03 | 0.91 |
| 2 | 751 | 8.3 | 0.75 ± 0.03 | 0.92 |
| 3 | 536 | 9.2 | 0.76 ± 0.03 | 0.93 |
| 4 | 353 | 9.6 | 0.71 ± 0.04 | 0.94 |

So most of what a play leads to, within the turn, hangs on what the seat does see: there is something to
foretell. The best F1 is that of the likeliest place of each card over the other fifteen worlds. The third
reading's share is the share of the spread foretold over these. The plays read further on are those whose
later commands were still on offer in the new world: 99, 95, 92 and 86 of 100 after one to four.

## What was read (2026-12-27)

20,751 plays of 865 games held out; 1,460 of the games' errors by drawing games again are given after each
figure.

| | 1 on | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Changed cards, F1: from its own foretelling | 0.866 | 0.856 | 0.850 | 0.845 |
| the same, in one pass | 0.868 | 0.855 | 0.849 | 0.844 |
| the same, not told the plays | 0.569 | 0.574 | 0.588 | 0.601 |
| Change in value, of what can be known: from its own foretelling | 0.28 ± 0.02 | 0.34 ± 0.02 | 0.38 ± 0.03 | 0.41 ± 0.04 |
| the same, in one pass | 0.29 ± 0.02 | 0.37 ± 0.02 | 0.40 ± 0.02 | 0.45 ± 0.03 |
| the same, not told the plays | 0.09 ± 0.01 | 0.11 ± 0.02 | 0.13 ± 0.02 | 0.16 ± 0.03 |

1. **One play on: it can** (0.866 ± 0.003 against the mark of 0.80).

2. **Four plays on: it holds** (0.845 ± 0.004 against 0.60). What it foretells wrong does not pile up: a
step from its own foretelling costs less than a hundredth.

3. **It does not look ahead.** At four plays it foretells 0.41 of what can be known of the change in value,
over the 0.30 asked, but one pass told all the plays at once foretells as much or more (from its own
foretelling less one pass: −0.02 ± 0.01, −0.02 ± 0.01, −0.02 ± 0.02 and −0.04 ± 0.02). The board imagined
on the way adds nothing to the plays and the board they began from.

4. **Kinds left out.** 0.800 one play on, 0.92 of what it has on the others (one pass 0.816). Most of what
cards do carries over to decks it never learned from.

By the rule fixed above, foretelling the board is not what the network lacks, and the network that chooses
by its own foretelling is not trained. What a line of plays leads to can be read from the plays and the
board in one pass, as far as it is read at all: over half of what could be known of its worth is not, by
either way. What is left open is the choice among lines, which nothing here measured: whether the lines
that win are among those the network would think of, and whether judged whole they come out ahead.

The frozen network's state is what every arm began from, and four commands the furthest asked: neither a
network trained whole on this nor longer lines were tried.

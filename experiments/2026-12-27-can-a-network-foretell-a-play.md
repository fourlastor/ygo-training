# Can a network foretell what a play leads to, one to four plays on?

**Status:** FUTURE (design and readings fixed on 2026-12-27, before anything is built)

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

Expected: 0.85 on the first, as most plays do what their card says; 0.55 on the second; on the third 0.25
at four plays, a little above one pass; two chances in five that all three hold.

What a success would not say: that it plays better. Right decisions, too, rest on plays that pay late,
known by heart, and repetition alone mends many of the mistakes [where one pair of lists comes back often
enough](2026-12-27-does-repetition-mend-mistakes.md). Looking ahead is meant for the pairs that do not.

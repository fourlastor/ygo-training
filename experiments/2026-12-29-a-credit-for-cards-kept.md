# Does a credit for the cards a player keeps give another way of playing?

**Status:** COMPLETED

**Proposed:** 2026-12-29. Every network of gen 3 plays alike, whatever was changed in how it learns, and
the goat network, with a pool of twelve lists, comes to a level of large mistakes after 4,000 updates and
stays there ([2026-12-28](2026-12-28-goat-from-nothing.md)). What would set it on another way is a reason
of its own to play otherwise. Holding a card pays a network nothing but the chance of winning it may bring
turns later.

**Completed:** 2026-12-30

**Last updated:** 2026-12-30

## Question

If a share of a duel's reward is what a seat kept of its cards while the duel went on, does the network
learn to manage them, and is it a better player for it or only another?

## Where it comes from

A person new to the format played 23 games against the goat network in one afternoon with one list, and got
better at it: none of the first 7 won, 3 of the next 8, 4 of the last 8. Asked what had changed, the answer
was the cards: summoning with more thought, strong cards held for a strong monster of the other side, no
chaos monster brought down before it wins or is safe. The games say the same. At the end of each player's
own turns:

| | cards in hand | turns ended with none | cards ahead of the network, hand and field |
|---|---|---|---|
| that person's games 1 to 7 | 1.39 | 19 of 51 | −0.7 |
| games 8 to 15 | 2.05 | 7 of 58 | +1.1 |
| games 16 to 23 | 2.62 | 6 of 52 | +1.0 |
| a strong person, six games, all won | 3.07 | 2 of 45 | +3.0 |

The strong person kept 2.24 in five games with the same list and 5.33 in one with Goat Control.

In 288 duels of the network of 8,000 updates against itself, counted at each seat's decisions, the winner
had more cards in hand through the duel in 55 of 100, 2.35 for 2.13, and was ahead in cards in 89 of 100,
+1.64 for −0.93; over a duel's first half in 71. So the lead goes with winning, as cause or as consequence,
and the hand by itself hardly does.

## What speaks against it

- The four goat pilots end their turns with 2.65 cards in hand for the network's 2.18, and with none in 8
  of 100 for its 15, and lose two games of three to it ([2026-12-29](2026-12-29-a-start-from-pilots.md)).
  Cards kept are not play.

- A dial of patience set at play was worth a loss for the champions of gen 3's lists
  ([2026-12-24](2026-12-24-too-eager-with-its-cards.md)). There the network had learned no use for what it
  held back; here it learns the use with the price.

- A card of lead is worth 0.5 to 1.4 points beside what the network itself says of its chances: it is no
  sign it misses.

## Protocol

*The credit.* 0.8 of a duel's reward is its result and 0.2 what the seat kept, from −1 to 1 (`train
--reserve-weight 0.2`, `reserve_of` in `ygo_training/rewards.py`): the mean over the ends of its own turns,
so that a duel won is not drawn out for more, and up to three cards, so that no more is better than enough.
Two arms:

- **`hand`:** the cards in its hand, none the lowest and three or more the highest. A card more held
  through a duel is worth 8 points of winning.
- **`lead`:** how many more cards than the other player it has in the hand and on the field, tokens not
  counted, three behind the lowest and three ahead the highest. A fair trade costs nothing, a card spent
  for nothing does. A card more through a duel is worth 4 points.

*The runs* (`experiments/commands/goat-reserve.sh`). Each goes on for 2,000 updates from the first goat
network after 4,000, by the recipe it was made with. The same network gone on without the credit is there
already: after 6,000 updates it is what they are read beside. They take its optimizer's state with them and
are dealt what it was dealt next. One thing is not alike: it met its past selves in a fifth of its duels,
and a run begun from another meets none in its first 2,000 updates. Where an arm lands near a mark, a third
arm without the credit is made beside them.

*The measures.* After 500, 1,000 and 2,000 updates every list against every list, 2,304 games: against the
generic pilot, and against the plain network after 4,000, 6,000 and 8,000. After 2,000 the search of 576 of
their own duels. And 288 duels of each network against itself, with the plain ones asked beside: what is
played, and the hands and leads at the ends of turns. The search picks its answers by the network's own
value, a fifth of it the credit; what judges them plays each duel to its end and counts results alone.

## Readings, fixed before the runs

1. **Is it another way of playing?** *It is* where the hand at the end of its own turns is 0.3 cards or
   more over the plain network's after 6,000 updates, or in 288 duels against that network it is 0.3 cards
   or more ahead at them (against itself a lead says nothing), and in the Main Phase its first choice parts
   from that network's oftener than the plain one after 8,000 does, by 5 points or more. *It is not* where
   neither holds.
2. **What does it cost?** Its share against the plain network after 6,000 updates, ± 1.0: *nothing* at 48.5%
   or more.
3. **Does it err less?** Large mistakes a game at even standings, beside the plain networks after 4,000 and
   8,000 taken together: *less* at 0.10 or more under and by two errors, *no less* under 0.05.
4. **Is it stalling?** *Yes* where its duels against itself last a fifth longer or more.

*Expected.* `hand`: half a card more, empty hands half as often, 1 to 3 points weaker, mistakes no less.
`lead`: closer to the plain network in all of them, no weaker, up to 0.05 fewer mistakes. That either errs
less by the mark: one in eight.

## What it decides

An arm that plays another way and costs nothing, or that errs less, goes on to the lists of gen 3. One that
plays another way and is weaker is kept as another kind of opponent, to be trained against only if that is
decided. One that plays as before is dropped, and the credit with it.

## Read: `hand` (2026-12-30)

1. **Another way, just.** In 576 duels against the plain network after 6,000 updates it ends its own turns
   with 2.67 cards in hand for that one's 2.09, +0.58 ± 0.06, and with none in 9 of 100 for 19. In the Main
   Phase its first choice parts from that network's at 25.3 ± 0.5% of the decisions, the plain one's after
   8,000 at 20.0 ± 0.5: 5.2 ± 0.4 points more, for a mark of 5.
2. **At no cost.** 49.4 ± 1.0% against the plain network after 6,000 updates, 50.7 and 47.8 against those
   after 4,000 and 8,000, 92.5 ± 0.5% against the generic pilot.
3. **It errs no less.** 0.594 large mistakes a game, at even standings 0.059 ± 0.045 more than the plain
   networks after 4,000 and 8,000.
4. **No stalling.** 15.0 ± 0.5 turns a duel against itself, the plain one 16.1 ± 0.6.

**What it does otherwise is one thing: it Sets less, and at once.** On its first turn it Sets 0.37 ± 0.07
fewer Spells and Traps and ends with 0.40 ± 0.07 more in hand; from the second turn on it Sets and plays
about as many a turn as the plain network, and the difference stays, 0.5 to 0.8. A card held back once is
counted at every turn's end after. Over a duel it Sets 5.1 for 5.6 and plays 16.5 cards and effects for
16.8, and has 1.24 Spells and Traps down for 1.54. Of 1,000 Main Phase decisions of the plain network's
searched duels it Sets a Spell or Trap at some 66 fewer than the plain network after 6,000 updates and ends
the turn or goes to battle at 99 more.

**What it holds it does not use better.** 42% of the cards kept at a turn's end are used within two turns,
45% by the plain network. Its lead in all cards is 0.47 ± 0.22, that of the plain network after 8,000
against the same opponent 0.12 ± 0.22: not told apart. And it makes the large mistakes of the plain network
after 8,000 again at 68.0 ± 2.9%, where those after 4,000 and 6,000 do at 69.8 ± 2.6 and 73.4 ± 2.5.

So the credit was earned the cheapest way, a trap left in the hand. It has the outside of the strong
person's habit ([2026-12-28](2026-12-28-a-strong-persons-plays.md): 0.89 more in hand, 0.79 fewer Set on
the first turn) and none of the strength, on other decks than theirs. The lead of `lead` counts a card Set
as one in the hand, and pays nothing for this.

**Dropped, against what was fixed above.** By the marks `hand` goes on to the lists of gen 3: it plays
another way, by 0.2 points over the mark, and at no cost. The marks asked whether it plays otherwise and
not in what, and the one thing it does otherwise leaves what is wrong as it was. A hand kept is what good
choices leave behind; paid for by itself it is had without them. `lead` is read as planned, and first for
what it does to earn its credit.

## Read: `lead` (2026-12-30)

1. **The same way of playing.** In the Main Phase its first choice parts from that of the plain network after
   6,000 updates at 20.4 ± 0.4% of the decisions, the plain one's after 8,000 at 20.0 ± 0.5: 0.3 ± 0.4
   points more, for a mark of 5. The other half of the mark it meets: against itself it ends its own turns
   with 2.36 cards in hand for that network's 2.00. In 576 duels against that network it holds 0.27 ± 0.06
   more (the plain one after 8,000 0.13 ± 0.06), nearly all of it Spells (0.21 ± 0.05).
2. **At no cost.** 49.9 ± 1.0% against the plain network after 6,000 updates, 51.8 and 49.6 against those
   after 4,000 and 8,000, 92.1 ± 0.6% against the generic pilot.
3. **It errs no less.** 0.655 large mistakes a game, at even standings 0.006 ± 0.046 more than the plain
   networks after 4,000 and 8,000. It makes those of the plain network after 8,000 again at 68.6 ± 2.8%, as
   they do.
4. **No stalling.** 15.8 turns a duel against itself, the plain one 16.1.

**What it earned the credit with is not told.** Against the plain network after 6,000 updates it ends its
turns 0.59 ± 0.23 cards ahead, where the plain one after 8,000 is 0.12 ± 0.22 ahead: a difference of 0.47 ±
0.32. No shortcut was found, and no other play.

**Dropped, and the credit with it.** Paid for cards in hand a network leaves a trap in its hand; paid for
its lead in cards it plays as before. Neither errs less. That fits what the searched games say of the lead
in cards: the network's own estimate has it already, and half of what better plays are worth comes without
it ([2026-12-30](2026-12-30-what-tells-who-is-ahead.md)).

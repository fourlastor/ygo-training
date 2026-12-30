# Does a way of playing taken from pilots outlast self-play?

**Status:** COMPLETED on 2026-12-30: between by both sets of marks; neither arm goes on

**Proposed:** 2026-12-29. Networks of three generations, begun from pilots' copies or from nothing, end as
one player: they make the same kind of large mistake, and a change of the recipe changes how strong they
are more than how they play. Self-play seems not to find plays that pay only when several of them go
together, a card kept or a bait laid. Here a network is first made to play as someone else does, by
imitation, and then left to self-play: is anything of it still there a thousand updates on? Generations 1
and 2 began with copies too, and nothing of the copy was looked for afterwards.

## Question

Does a habit taken from pilots by imitation outlast self-play, by itself or where the network is held to it
for a while?

## Protocol

- **The ground** is goat ([2026-12-28](2026-12-28-goat-from-nothing.md)): twelve lists of four decks, a
  network whose large mistakes stop falling at 4,000 updates, and one from nothing to compare with at every
  age. The recipe, the network's kind and the seed are that run's.
- **The pilots** are the four written for these decks to the plans of their guides
  ([2026-12-28](2026-12-28-does-the-goat-network-follow-the-plan.md)). They are no part of the pool, and
  lie outside the repository; a library of their own seats them.
- **The copy** (`copy`): from nothing, 1,000 updates of 520 duels between the pilots, the answers of one
  seat of each imitated and the value head taught the duels' outcomes (`train --imitation-only-updates`).
- **Left alone** (`left`): the copy gone on from by self-play, 1,000 updates.
- **Pulled** (`pulled`): the same, held besides to the copy's answers at the weight PPO gives a decision, a
  weight lowered on a straight line to nothing over the first 1,000 updates (`train --distill-decay`), and
  left alone for 1,000 more. Read at 2,000, so that what is there then has stood without the pull.
- **The habits,** read by one tool on 288 deals, every ordered pairing of the lists twice: at the decisions
  the 8,000-update network meets against itself, how often a network answers as the deck's pilot does,
  above all where that network and the pilot part; and in each network's own duels against itself, what it
  holds at the end of its turns.
- **Strength** at every point against the network from nothing at 1,000, 2,000 and 8,000 updates, and
  against the generic pilot, as that run was measured.

## Whether the pilots play otherwise (read before the runs, on 2026-12-29)

At 57,370 decisions of the 8,000-update network against itself the pilot of the deck, asked beside it,
answers as it does at 77.7%, in the Main Phase at 54.3%; the same run's network after 1,000 updates at
76.3% and 63.0%, after 4,000 at 88.0% and 76.6%. The pilots part from the network further in the Main Phase
than its own young self does, and above all by ending the turn where it goes to battle. At 11.6% of the
Main Phase's decisions the network gives the pilot's play a chance under 5%.

| Own turns, 288 duels of each against itself | ended with an empty hand | cards in hand at the end |
|---|---|---|
| after 1,000 updates | 25.4% | 2.00 |
| after 2,000 | 16.1% | 2.38 |
| after 8,000 | 15.4% | 2.18 |
| the pilots | 7.8% | 2.65 |

Where the pilot and the 8,000-update network part (12,802 decisions) the network after 1,000 updates plays
as the pilot at 26.9%, after 2,000 at 21.1%, after 4,000 at 18.3%. The pilots keep Heavy Storm and Chaos
Sorcerer in hand for longer (3.9 turns each, the network 2.5 and 2.8), and play Tribe-Infecting Virus,
Mirror Force and Torrential Tribute sooner. So they do play otherwise, somewhat more so than the network
when young (another play at 46 of 100 decisions of the Main Phase, its young self 37), but they are no
strange player. They win 34 games in 100 against it
([2026-12-28](2026-12-28-does-the-goat-network-follow-the-plan.md)).

## Marks

What is left of a habit is the arm's distance from the network from nothing at the same number of updates
of self-play, as a share of the copy's distance from the network from nothing at 1,000 updates. Two are
read: the share of the decisions where the 8,000-update network and the pilot part at which the pilot's
play is answered, and the share of its own turns that end with an empty hand.

- *It lasts:* a quarter or more is left of both, each by two errors, at 1,000 updates (`left`) or at 2,000
  (`pulled`). The arm goes on to 4,000 updates, and its large mistakes are searched for beside the network
  from nothing's 0.549 a game.
- *It is gone:* under a tenth is left of both. A start is then no way to another style in this recipe, and
  no stranger pilot is written for one.
- *Between:* neither is said; that arm goes on for as many updates again and is read once more.

Expected: gone from `left`, three in four; gone from `pulled`, two in three. A lasting habit is not yet a
good one: strength and the large mistakes at 4,000 say that, and duels with persons after them.

## Commands

```bash
PILOTS=LIBRARY BESIDE="plain-1000=... plain-2000=... plain-8000=..." \
  bash experiments/commands/goat-from-pilots.sh
```

## The copy, read on 2026-12-29

After 1,000 updates it answers as the pilots in 94.6% of the recorded decisions. In 288 duels against
itself the pilot of its deck would play the same at 94.0% of 54,690 decisions, 86.3% in the Main Phase
(77.7 and 54.3% for the network from nothing after 8,000 updates). It took the habits whole:

| | from nothing, 1,000 updates | the copy | the pilots |
| --- | --- | --- | --- |
| own turns ended with an empty hand | 25.4% | 8% | 7.8% |
| cards in hand at its own turns' ends | 2.00 | 2.76 | 2.65 |
| plays as the pilot where the 8,000-update network does otherwise | 26.9% | 78.9% | |

So there is something to lose, and both shares of the reading have room: 52 points of the plays and some 17
of the empty hands lie between the copy and the network from nothing.

## Left alone for 1,000 updates, read on 2026-12-29: between, and fading

| | plays as the pilot where the 8,000-update network does otherwise | own turns ended with an empty hand | cards in hand |
| --- | --- | --- | --- |
| the copy | 78.9 ± 0.6% | 7.7 ± 0.8% | 2.76 |
| left alone, 200 updates | 56.3 ± 0.7% | 10.9 ± 0.8% | 2.25 |
| 500 | 44.5 ± 0.7% | 10.0 ± 0.9% | 2.47 |
| 1,000 | 33.6 ± 0.6% | 16.3 ± 1.3% | 2.15 |
| from nothing, 500 updates | 27.0 ± 0.6% | 28.8 ± 1.6% | 1.81 |
| 1,000 | 26.9 ± 0.6% | 25.4 ± 1.6% | 2.00 |
| 2,000 | 21.1 ± 0.6% | 16.1 ± 1.3% | 2.38 |

Beside the network from nothing at as many updates of self-play, 0.13 ± 0.01 of the copy's distance is left
in the plays and 0.51 ± 0.08 in the empty hands: *between* by the marks, so it goes on for 1,000 more and
is read once more. Both are falling, the plays at every reading.

What is left of the hands is what strength brings. At 1,000 updates it wins 63.2% against the network from
nothing at 1,000, 51.5% against the one at 2,000 and 42.7% against the one at 8,000 (2,304 games each;
against the generic pilot 87.9, 89.6 and 90.1% at 200, 500 and 1,000). Beside the one from nothing at
2,000, as strong as it, nothing is left in the empty hands (−0.02 ± 0.08), and a quarter in the plays (0.24
± 0.01). The copy took as many updates as the self-play it saves.

## Does it settle into a way of its own?

The marks above ask what is left of the pilots. A run whose pilots' habits fade may still come to play
otherwise than the networks from nothing do, which would serve as well: the aim is another way of playing,
not the pilots' own. Two runs of one recipe differ too, so the measure needs a second ordinary one: goat's
recipe from nothing on seed 2020 to 2,000 updates, as strong as the arm at 1,000.

Fixed on 2026-12-29, before any of it is read. At the searched decisions of the network from nothing after
2,000 updates (576 games), how often each answers otherwise than it, and how many of its large mistakes
each makes again (`analysis/gen-3/goat/style/cross_many.py`), beside the second start at 2,000:

- *Another way of playing:* the arm answers otherwise 1.25 times as often as the second start or more, by
  two errors, and makes 8 points or more fewer of the large mistakes again.
- *The same way:* 1.10 times as often or less, and within 4 points at the mistakes.
- *Between:* neither is said, and the arm after its next 1,000 updates decides, beside the networks from
  nothing as strong as it.

Read for `left` at 1,000 and 2,000 and for `pulled` at 2,000. *Expected:* the arm 1.1 to 1.3 times as
often, the mistakes 0 to 8 points fewer; another way, one chance in four. Until the second start is made,
the ages of the first run stand in for it, which are nearer to one another than two runs are.

### `left` after 1,000 updates, beside the first run's ages (2026-12-29)

Every network asked at each searched decision of 576 games of the one from nothing after 2,000 updates
(41,493, 419 large mistakes) and of the one after 8,000 (46,108, 331):

| | otherwise than the one at 2,000 | its large mistakes made again | otherwise than the one at 8,000 | its large mistakes made again |
| --- | --- | --- | --- | --- |
| the copy | 24.4 ± 0.5% | 49.9 ± 2.5% | 22.6 ± 0.4% | 51.1 ± 2.8% |
| left alone, 200 updates | 20.8 ± 0.4% | 59.2 ± 2.2% | 19.2 ± 0.4% | 60.7 ± 2.7% |
| 500 | 18.4 ± 0.4% | 60.4 ± 2.4% | 16.8 ± 0.3% | 63.4 ± 2.7% |
| 1,000 | 15.9 ± 0.4% | 67.5 ± 2.2% | 14.5 ± 0.3% | 65.9 ± 2.4% |
| from nothing, 1,000 | 19.2 ± 0.6% | 69.2 ± 2.2% | 25.4 ± 0.6% | 57.4 ± 2.8% |
| 2,000 | | | 16.0 ± 0.4% | 66.8 ± 2.6% |
| 4,000 | 13.4 ± 0.4% | 69.7 ± 2.2% | 12.8 ± 0.3% | 69.8 ± 2.6% |
| 8,000 | 15.5 ± 0.4% | 64.4 ± 2.4% | | |

It comes to the way of the networks from nothing. After 1,000 updates it is as near to the 8,000-update
network as that run itself was after 2,000 (14.5% otherwise for 16.0), and it makes as many of the large
mistakes again (65.9% for 66.8). The copy made half of them; self-play teaches the others back, at every
reading. That two runs are further from one another than the ages of one was supposed here, and is not so:
the second start, read on 2026-12-30 below, is as near to the first as its own later ages are in its
answers, and nearer at the large mistakes.

## Held to the copy for 1,000 updates and left alone for 1,000, read on 2026-12-30: between, fading as before

| | plays as the pilot where the 8,000-update network does otherwise | own turns ended with an empty hand | cards in hand |
| --- | --- | --- | --- |
| the copy | 78.9 ± 0.6% | 7.7 ± 0.8% | 2.76 |
| held, 200 updates | 77.8 ± 0.7% | | |
| 500 | 77.6 ± 0.6% | | |
| 1,000, the hold's end | 68.5 ± 0.6% | 11.7 ± 1.0% | 2.34 |
| 500 left alone after it | 42.6 ± 0.7% | | |
| 1,000 left alone after it | 34.1 ± 0.6% | 14.1 ± 1.1% | 2.21 |
| `left`, 1,000 left alone after the copy | 33.6 ± 0.6% | 16.3 ± 1.3% | 2.15 |
| from nothing, 2,000 | 21.1 ± 0.6% | 16.1 ± 1.3% | 2.38 |

Beside the network from nothing at 2,000, 0.25 ± 0.01 of the copy's distance is left in the plays and 0.11
± 0.08 in the empty hands: *between* by the marks. **The hold only put the fading off.** A thousand updates
after it ended the pilots' plays are where they were a thousand after the copy, 34.1% for 33.6.

Strength, 2,304 games each: held, it stands still, at 47.4, 46.4 and 54.3% against the network from nothing
at 1,000 updates after 200, 500 and 1,000 of its own (`left` 54.9, 60.7 and 63.2), and gains once let go:
64.9 at 1,500, 66.8 at 2,000. There it wins 53.5% against the one from nothing at 2,000 and 44.5% against
the one at 8,000, two points over `left` after half as many updates of self-play.

| | otherwise than the one at 2,000 | its large mistakes made again | otherwise than the one at 8,000 | its large mistakes made again |
| --- | --- | --- | --- | --- |
| held, 200 updates | 23.9 ± 0.5% | 51.9 ± 2.4% | 22.2 ± 0.4% | 51.4 ± 2.8% |
| 1,000, the hold's end | 22.1 ± 0.5% | 52.8 ± 2.4% | 20.2 ± 0.4% | 60.4 ± 2.8% |
| 1,500 | 18.1 ± 0.4% | 62.3 ± 2.5% | 16.6 ± 0.3% | 60.1 ± 2.9% |
| 2,000 | 16.5 ± 0.4% | 62.0 ± 2.3% | 15.0 ± 0.3% | 62.2 ± 2.9% |

Whether that is a way of its own waits for the second ordinary start. It makes 62% of the large mistakes
again where the ages of the first run make 64 to 70, which is not told apart from them.

By the marks this arm would go on for 2,000 more. It fades as `left` does, and `left` is read after 2,000
updates alone first: where nothing is left of the habits there, this one is not gone on with. Decided
before that reading.

## Beside the second ordinary start, read on 2026-12-30: between, both arms on their way to the ordinary play

Goat's recipe from nothing on seed 2020 is as strong after 2,000 updates as on seed 2016: 50.2% of 2,304
games against it, 41.8% against the 8,000-update network, 89.9% against the generic pilot. At the searched
decisions of the first run after 2,000 updates (41,493, 419 large mistakes;
`analysis/gen-3/goat/style/own_way.py`, errors by games drawn again):

| | otherwise than the first at 2,000 | times the second start | its large mistakes made again | fewer than the second start |
| --- | --- | --- | --- | --- |
| **the second start, 2,000** | 13.7 ± 0.4% | | 77.6 ± 2.0% | |
| the second start, 1,000 | 21.1 ± 0.6% | 1.54 ± 0.03 | 68.5 ± 2.3% | 9.1 ± 2.5 |
| the first run, 1,000 | 19.2 ± 0.6% | 1.40 ± 0.03 | 69.2 ± 2.2% | 8.4 ± 2.5 |
| 4,000 | 13.4 ± 0.4% | 0.98 ± 0.02 | 69.7 ± 2.2% | 7.9 ± 2.4 |
| 8,000 | 15.5 ± 0.4% | 1.13 ± 0.02 | 64.4 ± 2.4% | 13.1 ± 2.5 |
| `left`, 200 | 20.8 ± 0.5% | 1.52 ± 0.03 | 59.2 ± 2.3% | 18.4 ± 2.5 |
| 500 | 18.4 ± 0.4% | 1.35 ± 0.02 | 60.4 ± 2.4% | 17.2 ± 2.6 |
| **1,000** | 15.9 ± 0.4% | 1.16 ± 0.02 | 67.5 ± 2.2% | 10.0 ± 2.4 |
| `pulled`, 1,000, the hold's end | 22.1 ± 0.5% | 1.62 ± 0.03 | 52.3 ± 2.4% | 25.3 ± 2.7 |
| 1,500 | 18.1 ± 0.4% | 1.32 ± 0.02 | 62.1 ± 2.5% | 15.5 ± 2.6 |
| **2,000** | 16.5 ± 0.4% | 1.21 ± 0.02 | 62.3 ± 2.3% | 15.3 ± 2.5 |

By the marks both arms are *between*: `left` at 1.16 times and 10.0 points fewer, `pulled` at 1.21 times
and 15.3 points fewer, where *another way* asks for 1.25 times and 8 points. The marks leave it to the next
1,000 updates, and the way there says where it goes: `left` is at 1.52, 1.35 and 1.16 times after 200, 500
and 1,000 updates alone, `pulled` at 1.62, 1.32 and 1.21 after 0, 500 and 1,000. Neither has stopped
anywhere short of the ordinary play.

The part of the mark on large mistakes tells less than it was meant to: the first run's own 4,000 and 8,000
updates make 7.9 and 13.1 points fewer of them again, by having unlearned some, so an arm that is merely
further on passes it.

**Two starts of one recipe are one player.** Begun from other random weights and trained on other duels,
the second start makes 77.6 ± 2.0% of the first one's large mistakes at the same age, more than the first
makes itself 2,000 updates later (69.7 ± 2.2%). What the networks get wrong is for the most part the
recipe's and the age's, not the run's luck.

## `left` after 2,000 updates, read on 2026-12-30: the pilots' habits nearly gone, a small difference that stays

Strength, 2,304 games each: 65.1, 53.9 and 44.2% against the network from nothing at 1,000, 2,000 and 8,000
updates, 91.2% against the generic pilot. The second thousand of its updates brought some two points; it
stands where `pulled` does after as many of self-play (66.8, 53.5 and 44.5%).

| | plays as the pilot where the 8,000-update network does otherwise | own turns ended with an empty hand | cards in hand |
| --- | --- | --- | --- |
| `left`, 1,000 | 33.6 ± 0.6% | 16.3 ± 1.3% | 2.15 |
| 1,500 | 30.0% | | |
| 2,000 | 27.7 ± 0.6% | 14.5 ± 1.1% | 2.34 |
| from nothing, 2,000 | 21.1 ± 0.6% | 16.1 ± 1.3% | 2.38 |
| the second start, 2,000 | 22.6 ± 0.5% | 18.7 ± 1.3% | 2.15 |

Of the copy's distance 0.13 ± 0.01 is left in the plays and 0.09 ± 0.08 in the empty hands (0.10 ± 0.01 and
0.24 ± 0.08 beside the second start): *between* by a hair, nearly *gone*. The two ordinary starts lie as
far from one another in the empty hands.

Its answers, though, have stopped coming nearer to the ordinary ones. Otherwise than the first run at 2,000
it answers 15.9, 15.9 and 16.7% of the time after 1,000, 1,500 and 2,000 updates, 1.22 ± 0.02 times as
often as the second start, with 14.3 ± 2.4 points fewer of the large mistakes: *between* again, just short
of 1.25. That both arms were on their way to the ordinary play, as written above, does not hold after the
first thousand. They are a family (`analysis/gen-3/goat/style/family.py`), answers otherwise than one
another at the same 41,493 decisions:

| | `left`, 2,000 | `pulled`, 2,000 | the second start, 2,000 | the first run, 2,000 | 4,000 | 8,000 |
| --- | --- | --- | --- | --- | --- | --- |
| `left`, 2,000 | | 13.4% | 17.0% | 16.7% | 16.2% | 16.5% |
| `pulled`, 2,000 | 13.4% | | 17.3% | 16.5% | 16.4% | 16.5% |
| the second start, 2,000 | 17.0% | 17.3% | | 13.7% | 15.3% | 16.5% |

Two begun from the pilots are as near to one another as two from nothing are, and either is 3 to 4 points
further from the ordinary ones of its age (`left` 3.6 ± 0.3 from the second start, 3.3 ± 0.2 from the
first). So a start is not forgotten. But the difference is small, and it is not one of the large mistakes:
at those of the 8,000-update network `left` makes 65.9 ± 2.8% again and `pulled` 62.2 ± 2.9%, the second
start 66.8 ± 2.6%. Where the two answer together against both ordinary starts (1,791 decisions) the
commonest are passing through Main Phase 2 before the turn's end, which by itself changes nothing,
activating at a chain window where the others pass, and Setting a Spell or Trap in place of ending the
turn; by the first run's own search such an answer is worth 1.2 ± 0.1 points less than its own, as another
ordinary network's are (1.6 ± 0.1).

## What it leaves

A start from pilots leaves a small mark that stays: the difference between two seeds and a fifth more. It
saves nothing, for the copy took as many updates as the self-play it stands in for. It brings neither
strength nor other large mistakes: self-play teaches those to whatever it is begun from. So neither arm
goes on, no stranger pilot is written for a start, and another way of playing is to be looked for in what
the training rewards and whom it meets, not in where it begins.

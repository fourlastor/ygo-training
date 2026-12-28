# Does a player of another kind know better where the network errs?

**Status:** COMPLETED (read on 2026-12-28, its questions and its own duels)

**Proposed:** 2026-12-28. Everything tried on the network's large mistakes came from its own lineage or
from rules written by hand. The pool's pilots answer them as the network does at 52.5% and with the
search's answer at 22.6% ([2026-12-26](2026-12-26-the-pilots-large-mistakes.md)); nothing in the position
told a large mistake from a decision like it beyond some three times in four
([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)). Claude Sonnet 5.6 plays level with the
network when it sees what the network sees, 53.5 ± 4.3 of 100 duels
([2026-12-28](2026-12-28-hidden-cards-to-a-good-player.md)), learned from none of our duels, and reads what
a card says, which no network here is told.

## Question

Asked at the network's large mistakes, and at decisions that look the same where the network is right, does
it choose better? And does it make as many of its own?

## Protocol

- **The decisions.** From the 17,000 searched games of the recipe's network at 16,000 updates (the network
  it played against), 200 large mistakes drawn at random: the search's answer 10 points or more ahead of
  the first choice when judged again in fresh worlds. 120 commands of the Main Phase, 67 chain windows, 9
  of the Battle Phase and 4 questions of yes or no, as all 11,180 are spread. Each has a match, as 5,141 of
  them do: a decision of another game, a deck of the same kind and a turn alike, with the same first choice
  and the same other answer, where the first choice was 10 points or more ahead in the search's own worlds.
- **The questions.** Each in words, as in its duels: the seat's deck, the last 32 things done, the board,
  both Graveyards, its hand, every answer the engine offers, and what the cards in sight say. Nothing the
  seat cannot see. Ten to a player, the two of a pair never to the same one, in an order drawn at random;
  it is told neither that some are mistakes nor what the network does. It gives one answer to each, how
  sure it is, and why in a few words.
- **Its own duels.** The 200 it played with the cards hidden are searched as the network's games were, its
  answer standing where the network's first choice stands, beside the network's likeliest five; and the
  network's own duels in that seat on the same 100 deals.

What plays on from an answer is the network, for both. A good answer that needs a plan the network has not
is worth less there than in the hands that chose it: as with the pilots.

## Readings, fixed before any answer is read

1. **At the 200 mistakes,** the share it answers as the search does. *It knows better* at 45% or more,
   about twice the pilots'; *it does not* under 30%; between, *perhaps*. An error of some 3.5 points.
   Expected: 35%, one chance in five that it knows better.
2. **At the 200 matches,** the share it answers as the search does there, with the network's first choice.
   Under 60%, the first reading is one of a player that departs everywhere, and says nothing of knowing.
   Beside it the two together: of its answers that are one of the pair's two, how many are the right one,
   over both kinds alike; 50% is a player that cannot tell them apart. Expected: 65%, and 55% for the two
   together.
3. **Its own large mistakes a duel,** less the network's on the same deals: *as many* within 0.15, *fewer*
   or *more* beyond, by two errors. Expected: more, by 0.3.
4. Without a mark: by the kind of decision; by how sure it is; what its reasons rest on (what a card says,
   what may be hidden, the rest of the turn, the life points); and at how many of its own mistakes the
   network's first choice is the better answer.

*It knows better* would say that what the network lacks can be known from the table: then the same
questions without the cards' words say whether it lies there, and a network told what its cards say comes
next. *It does not* would say that these decisions are hard for a good player of any kind, and that only
playing them out finds them: more duels, or a search.

## What was read

**The 400 questions (2026-12-28).** All answered, each file read whole and nothing else opened. Two copies
of a card count as one answer.

| | the better play | the network's | another |
|---|---|---|---|
| at the 200 mistakes | 36.5 ± 3.4% | 43.5 ± 3.5% | 20.0 ± 2.8% |

| | the right play, the network's | the pair's other | another |
|---|---|---|---|
| at the 200 matches | 75.5 ± 3.0% | 7.0 ± 1.8% | 17.5 ± 2.7% |

1. *Perhaps*: 36.5%, between 30 and 45.
2. The reading holds, 75.5% at the matches. Of its answers that are one of the pair's two, 68.9 ± 2.6% are
   the right one. It answered both decisions of a pair within the two at 139: right at both 51 times, wrong
   at both once, the usual play at both 76 times and the other at both 11.
3. Not read yet: its own duels are to be searched.
4. By kind: 37.5 ± 4.4% of the Main Phase's mistakes and 40.3 ± 6.0% of the chain windows', 1 of the 13
   others. At chain windows it finds the pass where a card should be kept (11 of 17) oftener than the card
   to use where the network passes (16 of 50). How sure it says it is tells little: 40.9 ± 6.1% at 90 and
   over, 33 to 38% from 60 to 89. What a mistake costs makes no difference. Its reasons where it is right
   often count the damage to the end of the duel, or put the attack before a summon that can wait.

**Beside other networks, not fixed beforehand.** The same 400 decisions were given to five other networks,
each at its first choice. The network's own mistakes are where it errs by how they were picked, so another
player finds more of them without knowing more; another run of the same training is what that amounts to.

| Player | Better at the mistakes | Right at the matches | Pairs right at both | wrong at both |
|---|---|---|---|---|
| Claude Sonnet 5.6 | 36.5% | 75.5% | 51 | 1 |
| the same run at 32,000 updates | 11.0% | 91.0% | 20 | 3 |
| another run of the recipe | 9.5% | 85.5% | 15 | 3 |
| a run of a later recipe | 8.0% | 90.0% | 14 | 0 |
| generation 2, 37M | 12.0% | 77.0% | 16 | 5 |
| generation 1, 7M | 13.0% | 78.0% | 18 | 4 |

So Sonnet finds three times what any network does, and generation 1 and 2, which leave the usual play at
the matches as often as it does, find a third of what it finds. The five together find 27.5%; at 16.5%
Sonnet alone does. The networks err alike, across runs, recipes, sizes and generations. The pilots' 22.6%
was read on other decisions, of two decks, and does not stand beside these.

What it says: a good part of these mistakes can be told from the table by a player that thinks before it
answers, and no network trained here has learned to. It does not say Sonnet plays better: it wins as often
as the network, so it must err elsewhere as much, which (3) is to show. Nor would it do as an adviser:
large mistakes are 1 decision in 104, and it leaves a right play for the pair's other at 7%.

## Two more rounds, fixed before they run (2026-12-28)

The same 400 questions, ten to a player in the same files and order, by fresh players of the same kind, so
that each answer is read beside the first round's.

- **At first sight.** It is asked for the answer it sees at once, with nothing worked out, at the least
  effort it can be set to, and gives no reasons. Read by the share of the better play at the 200 mistakes,
  36.5% in the first round and 8 to 13% for the five networks: at 20% or less what it has over them is
  *worked out at the table*; at 30% or more it is *known at sight*, which a network of one pass could
  learn; between, some of both. It holds where it writes less than a third of the first round's words and
  the right play stays at 60% or more of the matches. Expected: 25%; one chance in four of *worked out*,
  one in three of *known*.
- **Without the cards' words.** The lines that say what each card does are left out; names, statistics on
  the board and the engine's own words for an answer stay. *The words matter* where the share falls by 8
  points or more and by two errors, each answer beside its first; *they are not needed* where it falls by
  less than 4. It knows many of these cards by name, so only a fall says something of the words themselves.
  Expected: a fall of 4 points; one chance in five that they matter.

### Read (2026-12-28)

| Round | Better at the mistakes | Right at the matches | The pair's other at the matches | Pairs right at both | wrong at both |
|---|---|---|---|---|---|
| the first | 36.5 ± 3.4% | 75.5 ± 3.0% | 7.0% | 51 | 1 |
| at first sight | 22.0 ± 2.9% | 60.5 ± 3.5% | 14.0% | 28 | 14 |
| without the cards' words | 34.0 ± 3.3% | 73.5 ± 3.1% | 8.5% | 45 | 3 |

- **At first sight: some of both, by the mark**, 22.0%, close to *worked out at the table*. It wrote 329
  tokens for ten answers where the first round took some 12,100, and the matches hold by a hair (60.5%). It
  fell by 14.5 ± 3.3 points at the mistakes and by 15.0 ± 3.4 at the matches.
- **Without the cards' words: not needed**, a fall of 2.5 ± 2.3 points. 82% of its answers at the mistakes
  are the first round's. It names the cards' effects from memory, so this says that the text told it
  nothing it lacked, not that a player without that knowledge would do as well.

**Beside the marks: how well each tells a mistake from its match.** The share that takes the pair's other
answer where it is the better one, less the share that takes it where it is not: 29.5 points in the first
round, 25.5 without the words, 8.0 at first sight; the five networks lie between 6.5 and 8.5. A player that
only strays oftener from the usual answer finds more of the better ones and gains nothing here. So at first
sight it tells them apart as the networks do, and all it has over them comes with the working out, some
1,200 tokens a decision.

*What it says.* What these decisions ask for is not on the table to be seen at once, by two kinds of player
that learned in ways that have nothing in common, but can be worked out from it at a third of them. That
agrees with what was read of the network itself: nothing in the position tells a mistake from its like
beyond three times in four, and the search's answers taught to it carry little to positions it has not met.
It does not show that no training could put the working out into one pass.

**Eight more of our networks (2026-12-28).** Champions made with one change each and the student they
taught were put to the same 400 decisions: `calm` tells a mistake from its match by 9.0 points, `decided`
at 2,000 updates by 7.5, the plain champions by 6.0 to 9.5, those that practised single decisions by 11.0
and 12.5, the taught student by 5.5, each ± 2.1 to 2.6. The practised ones lie highest, as their fewer
large mistakes had it; none comes near the 29.5 of a player that thinks. No change tried so far has made a
network of another kind.

## Its own duels searched (2026-12-28)

196 of its 200 duels were searched as they were played, beside 100 of the network's on the same deals; the
other four do not play again in this network's seat, which is offered fewer answers there than Sonnet was
given. The differences are by deal, over 99 deals.

| A duel | Sonnet | The network | By deal |
|---|---|---|---|
| Won | 54.1 ± 3.6% | 53.0 ± 5.0% | +1.5 ± 5.1 |
| Large mistakes | 1.29 ± 0.17 | 1.91 ± 0.38 | -0.63 ± 0.42 |
| of them in the Main Phase | 0.44 | 0.59 | -0.15 ± 0.18 |
| at a chain window | 0.82 | 1.20 | -0.38 ± 0.27 |
| in the Battle Phase | 0.03 | 0.12 | -0.10 ± 0.04 |
| Points lost by them | 30.1 ± 4.3 | 48.5 ± 10.4 | -18.3 ± 11.4 |
| Decisions searched | 87.1 | 103.0 | -15.8 ± 6.3 |

- **(3) Fewer, but not by two errors: not decided.** More were expected, by 0.3. They stand as well, won as
  often, so the standings do not explain it; its duels ask 15% fewer decisions, which would be
  nearly half of it.
- **(4) At half of its own large mistakes the network errs alike.** At its 252 the network's first choice
  is the very play at 132 (52%) and the better answer at 62 (25%). That is what the pilots gave, 52% and
  23%. Over all 17,066 decisions the two play alike at 81.8%.

*What it says.* A player that works its plays out at the table makes no more large mistakes than the
network, perhaps a third fewer, and wins no more often. Three players that learned in ways with nothing in
common, the network, the hand-written pilots and this one, err at the same decisions about half the time: a
good part of the large mistakes lies in the decisions and not in who takes them, and only playing them out
finds the better answer. The search played on with the network at both seats, so a play whose worth lies in
what Sonnet would have done next is counted for less than it was; that makes its mistakes here too many,
not too few.

## Conclusion

What it has over the networks at their large mistakes, 36.5% for 8 to 13%, it works out at the table; none
of it is seen at once, and the cards' words are not what it lacks. Its own duels show a few large mistakes
fewer, not told apart, and no more duels won. So the better play can be found by thinking at a third of the
network's large mistakes, and by a search at all of them; no training tried so far has put either into one
pass.

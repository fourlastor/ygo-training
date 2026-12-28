# Does a player of another kind know better where the network errs?

**Status:** FUTURE (its readings fixed on 2026-12-28, before any answer is read)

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

## Next step

The 400 questions, then its duels searched.

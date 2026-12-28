# What are the network's hidden cards worth to a good player?

**Status:** FUTURE (readings fixed on 2026-12-28, before any duel of either part is read)

**Proposed:** 2026-12-28, after [our pilots, let to cheat, gained some three points by
it](2026-12-27-a-pilot-that-cheats.md).

## Question

How much more often does a good player beat the network when it sees the network's hand and face-down
cards? A pilot gained little, but a pilot has few ways to use what it sees. If a good player gains much,
the network's habits with hidden cards can be punished, and an opponent that punishes them is worth
weighing for training. If a good player gains little, a cheating opponent is dropped.

## What was read before: a language model in the seat (2026-12-27)

Claude Sonnet 5.6 played 100 deals with a Blackwing list (`tl-00156`) against one list from each of the 26
largest kinds in turn, through a text server; a new agent played each duel, and saw only what a seat sees.
The network opposite is the recipe at 16,000 updates, at its first choice. It won 47 ± 5 of 100. On the
same deals the network itself wins 53 in that seat, and our Blackwing pilot 25. So it is a player near the
network's own strength which learned nothing from our networks.

## Protocol

**A language model.** The same 100 deals, each played twice by new agents: once with the network's cards
hidden, once with its hand and face-down cards shown beside each question. Both are played on one version
of the server, which refuses an answer that does not name the question it answers: some of the first 100
duels were lost to answers sent unread. The network is shown nothing more than ever in either.

**A person.** 40 duels of the same kind in a page, 20 with the network's cards shown and 20 hidden, in
pairs: both lists, the starter and the person's opening hand are the same in a pair, the rest is dealt
again, and the order is drawn. Read by halves.

## Readings, fixed before the duels

1. **What the cards are worth** to the language model, shown less hidden, paired by deal (some 6 points of
error expected): *much* at 15 points or more and two errors; *little* under 5; between, the 100 deals are
played once more and read once.

2. **The person's**, by the same marks, with some 12 points of error: a jump of 30 shows, one of 10 does
not. It says whether the first reading holds for a person, no more.

3. **Baits**, no mark: the share of the attacks into Set cards that a trap answers, shown and hidden.

Expected: 12 points for the language model, two chances in five of *much*; more for the person.

A pilot, a person or a model that sees hidden cards plays for our measures only, never where other people
play.

## What was read

**The language model, first time (2026-12-28): between the marks.** With the network's cards hidden it won
54 ± 5 of the 100 deals, with them shown 62 ± 5: 8 ± 6 more, 20 deals won only shown and 12 only hidden. By
the rule above the 100 deals are played once more, by new agents on the same version of the server, and
read once over both. One answer of all was refused for naming no question.

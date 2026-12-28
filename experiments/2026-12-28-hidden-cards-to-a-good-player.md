# What are the network's hidden cards worth to a good player?

**Status:** FUTURE (the language model's part read on 2026-12-28, between the marks; the person's duels are
to be played)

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

**Over both times (2026-12-28): eleven points, still between the marks.** The second time it won 53 ± 5
hidden and 67 ± 5 shown. Read once over both, by the mean of a deal's two duels each way: 53.5 ± 4.3
hidden, 64.5 ± 4.0 shown, 11.0 ± 4.2 more with the cards shown (7 ± 6 going first, 15 ± 6 going second); 32
deals better shown, 14 better hidden, the others alike. It is a gain, by 2.6 errors, and it is under the 15
points that were to be *much*. Twelve were expected.

- With the cards hidden it is level with the network in the same seat (53 ± 5); with them shown, 11.5 ± 5.2
  better. Our pilots gained some three points by the same sight
  ([2026-12-27](2026-12-27-a-pilot-that-cheats.md)): what the cards are worth lies in who reads them.

- Baits: it attacks as often either way (4.8 and 5.1 times a duel), and a card of the network's back row
  answers as many of its attacks, 10.4 ± 1.1% hidden and 9.7 ± 1.1% shown. Which cards they are differs:
  Mirror Force and Dimensional Prison answered 40 of 964 attacks hidden and 23 of 1,022 shown, Book of Moon
  27 and 39.

- The same deal played twice the same way ends alike in 75% of the deals hidden and 71% shown: a deal
  decides much of a duel, and new agents play it differently. No agent looked at anything but its duel.

So a player as good as the network wins some 11 more duels in 100 against it by seeing everything. That does
not by itself make the case for training against a cheating opponent, which waits for the person's duels.

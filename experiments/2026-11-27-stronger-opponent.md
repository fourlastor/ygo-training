# Champions against a stronger opponent

**Status:** FUTURE

**Proposed:** 2026-11-27. Its design and readings were written and confirmed that day,
before anything was built.

**Last updated:** 2026-11-27 (proposed; its design and readings confirmed, to run on the
development machine that night)

Whether a champion trained against a stronger opponent comes out stronger. The opponent
here is a network that plays each opposing deck near the level of that deck's own
champion.

## Why

- The champions made so far are likely a first generation. Once every deck has one, the
  plan is to distill them all into the pool's network, then make the next generation
  from that network and against it, held in the other seat as batch seven is held now.
  That plan stands on one assumption: a stronger opponent makes a stronger champion.
- The only evidence so far points the other way, at a smaller distance
  ([A champion's other seat](2026-11-26-champion-other-seat.md)). The current recipe's
  opponent grew 3.47 ± 0.21 points stronger over a run. Yet its champions were not told
  apart from those trained against batch seven held as it is (+0.22 ± 0.20 points).
- The gen 2 student of 128 champions, 16M (the *wide* student of the hundred and
  twenty-eight teachers; the names are the index's, agreed the same day), kept 0.84 of
  their gains
  ([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md)).
  It plays each of those 128 decks some 5 points over batch seven: a far stronger
  opponent there than any tried, and the kind a second generation would meet.

## Hypothesis

- A champion trained against that student, which plays each opposing deck near its
  champion's level, comes out stronger than one trained against batch seven on the same
  opponents. It is measured against each opposing deck played by its own champion.

## Design (written and confirmed on 2026-11-27, before anything was built)

- **The decks**: the six decks of [A champion's other seat](2026-11-26-champion-other-seat.md):
  `game-0010`, `game-0368`, `game-0387`, `malefic`, `game-0089`, `game-0344`. All six are
  among the 128.
- **The arms**: the champions' recipe from the fifth round (`cluster-champions.sh`,
  `HELD=1`). Each run starts from batch seven's network and makes 960 updates of 520 duels
  at 1e-4, seed 2012, six at once with four threads each. Its champion is the mean of its
  last six checkpoints. The other seat is held at its first choice, and only the
  champion's own seat is learned from. The opponents are the 128's decks alone, each of
  their clusters alike. Both arms have the same pairings and deals.
  - **A**: batch seven's network held in the other seat.
  - **B**: the gen 2 student of 128 champions, 16M, held in the other seat
    (`runs/many-teachers-128/wide/student-mean/4096.pt`).
- **The yardstick**: sixteen of the 128's decks, one in each cluster, drawn at random
  (seed 2012, in the clusters' order), none of the six: `flamvell`, `game-0482`,
  `game-0282`, `game-0182`, `game-0302`, `game-0373`, `game-0001`, `game-0383`,
  `game-0265`, `game-0267`, `game-0338`, `game-0076`, `game-0224`, `game-0192`,
  `game-0211`, `game-0291`.
- **Measured**: each arm's champion of each deck against each yardstick deck, on 1,024
  deals a deck, half from each seat. The same deals are used for every network measured.
  - Decisive: each yardstick deck played by its own champion
    (`runs/cluster-champions/DECK-clusters-mean/960.pt`), held at its first choice.
    Neither arm trained against these networks.
  - Beside: the yardstick decks played by batch seven, arm A's training opponent, and by
    the student, arm B's.
  - Beside: arm (c)'s champions of the same decks, which were trained against every deck
    of the pool with batch seven held. Measuring them on the same yardsticks shows what
    keeping the opponents to the 128 decks changes.

## Reading (fixed before it runs), with standard errors of the deals

*Against the opposing decks' own champions*: B's deck wins more or less than A's, deal by
deal, each yardstick deck alike (one a cluster), the six decks pooled.
- **Stronger** where B wins more by two standard errors.
- **Weaker** where B wins less by two.
- Otherwise the two are **not told apart**.

Told beside, without a mark:
- each deck alone;
- both arms against batch seven and against the student on the same deals, each arm's
  own training opponent among them;
- arm (c)'s champions against all three;
- each arm's seconds an update.

## What it decides

- **Stronger**: a second generation of champions, made against the distilled pool
  network, is worth making, and the champions' loop with it.
- **Not told apart**: a stronger opponent does not make a stronger champion, even at this
  distance. A second generation's worth would then rest on its start, not on its opponent.
  Agreed the same day, beside the reading: a second generation would start from each
  deck's own champion, which keeps the whole of its gain, where the distilled network
  keeps some 0.84 of it.
- **Weaker**: B learnt the student's habits rather than its deck's play. A second
  generation would be made against batch seven, or against several opponents.

Made by `experiments/commands/stronger-opponent.sh`, read by
`tools/stronger_opponent_report.py` (`tests/test_stronger_opponent_report.py`).

## Where and when

On the development machine, the night of 2026-11-27 (agreed that day):
- the six of arm B at once, then the six of arm A (B first: its held network is the wider);
- then the measures.

By reckoning, some eight to nine hours.

# Champions against a stronger opponent

**Status:** COMPLETED

**Proposed:** 2026-11-27. Its design and readings were written and confirmed that day,
before anything was built.

**Last updated:** 2026-11-27 (read: not told apart, -0.21 ± 0.13 points; closed)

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

## Results (read on 2026-11-27)

Every measure is 1,024 deals a yardstick deck, half from each seat, the same deals for every
network. Each arm's champion is the mean of its last six checkpoints at 960 updates.

**Against the yardstick decks' own champions, B over A, the six decks pooled: -0.21 ± 0.13
points: not told apart.** By two standard errors it lies between -0.47 and +0.05.

| Deck | B over A, against the champions | against batch seven | against the student | A, B and (c) against the champions |
|---|---|---|---|---|
| `game-0010` | -2.98 ± 0.35 (weaker) | -2.52 ± 0.33 | -3.09 ± 0.35 | 69.8%, 66.8%, 65.8% |
| `game-0368` | -0.20 ± 0.32 | -0.91 ± 0.33 | -0.20 ± 0.32 | 37.1%, 36.9%, 36.4% |
| `game-0387` | -0.40 ± 0.31 | -0.54 ± 0.29 | -0.40 ± 0.31 | 73.4%, 73.0%, 72.3% |
| `malefic` | +0.52 ± 0.31 | -0.23 ± 0.29 | +0.12 ± 0.30 | 72.8%, 73.3%, 72.7% |
| `game-0089` | +0.41 ± 0.32 | -0.49 ± 0.32 | +0.35 ± 0.32 | 55.7%, 56.1%, 56.5% |
| `game-0344` | +1.40 ± 0.34 (stronger) | +0.95 ± 0.32 | +0.99 ± 0.34 | 63.1%, 64.5%, 63.5% |
| **pooled** | **-0.21 ± 0.13** | -0.63 ± 0.13 | -0.37 ± 0.13 | |

Told beside:
- The opponent was as much stronger as the design meant. A's champions win against the
  student some 1 point more than against the yardstick decks' own champions (0.7 to 1.3 a
  deck), and against batch seven 3.6 to 7.3 points more.
- B does no better than A against its own training opponent: against the student B wins
  0.37 ± 0.13 points less. Against batch seven, A's opponent, it wins 0.63 ± 0.13 less.
- Arm (c)'s champions, trained against every deck of the pool with batch seven held, win
  0.76 ± 0.14 points less than A's and 0.55 ± 0.13 less than B's against the yardstick
  decks' champions. Keeping the opponents to the 128's decks, among which the yardstick
  lies, is worth some two thirds of a point there.
- Seconds an update: A 12.0 to 13.0, B 8.6 to 9.3. They are not comparable: B's runs were
  made three at a time on the card, A's six at a time.

## Conclusion

Not told apart. A champion trained against an opponent that plays its opposing decks
within a point of their own champions comes out no stronger than one trained against batch
seven, which plays them some five points worse. As fixed before it ran, a second
generation's worth rests on its start, not on its opponent. It starts from each deck's own
champion (agreed beside the reading), and batch seven held, the 7M network, serves as its
opponent as well as the 16M student would.

Next step: what further updates from a deck's own champion add. How many generations are
worth making rests on that.

## Where and when

On the development machine, the night of 2026-11-27 (agreed that day):
- the six of arm B at once, then the six of arm A (B first: its held network is the wider);
- then the measures.

By reckoning, some eight to nine hours.

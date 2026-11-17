# Champions against the pool's clusters

**Status:** COMPLETED (read on 2026-11-17 with its follow-up; given a record of its own
and closed the same day)

**Proposed:** 2026-11-16

**Activated:** 2026-11-16, beside [The expanded pool](2026-11-02-expanded-pool.md),
whose record held it until 2026-11-17, on the CUDA machine overnight. **The design and
readings were fixed and confirmed before the run; its follow-up's, outside the mirror
against the pool's network, before anything was built.**

**Last updated:** 2026-11-17 (moved here word for word from the expanded pool's record,
which held it until then)

## Champions against the pool's clusters: a first test (design and readings fixed on 2026-11-16, before the run)

Whether the pool's network can be made stronger deck by deck by champions, as the
seventy-one's were made, but of a deck against the whole pool: agreed on 2026-11-16 to
try a few on the CUDA machine overnight and decide on their results whether to make them
for the pool. A champion's opponents are drawn by cluster, each cluster of decks alike
and a deck of it at random, so that it meets every way of playing the pool holds rather
than the pool's own mix, where the game Decks are seven in eight.

- **The clusters** (`tools/deck_clusters.py`, `data/deck-clusters/batch-seven.json`):
  batch seven's measured pairings at its end, every deck of the 546 against each of the
  433 old ones, as logits of their win rates less each deck's mean and each opponent's,
  what is left being who beats whom; their first eight main directions, and sixteen
  clusters of them (k-means on the cosine, 20 starts, seed 2012), of 21 to 53 decks.
  Measured on games kept apart from those they were made from, a cluster's other decks
  tell a deck's results against a learner at a correlation of 0.27, as well as that
  pairing's own games from the other seat (0.25), where clusters by the decks' cards
  tell 0.05 to 0.08 and by their cards' texts 0.06 to 0.12 (`analysis/deck-clusters/`).
- **Test decks**: from each of the three largest clusters, its game Deck nearest the
  cluster's mean strength: `game-0213` (a deck's mean win rate 0.74), `game-0482` (0.48)
  and `game-0086` (0.26). **Held out**: two decks of each cluster drawn at random, 32,
  never a champion's opponent (four of them of the seventy-one: `exodia`,
  `fortune-lady`, `nordic`, `toon`).
- **Two arms a deck**, PPO from batch seven's network (its mean at 3,840 updates) at
  1e-4 for 960 updates of 520 duels, each the test deck against a deck of the pool, the
  network in both seats, at the batches' settings, a checkpoint every 60: `clusters`,
  each cluster alike and each deck of a cluster alike; `uniform`, each deck alike. Two
  at a time through MPS (`experiments/commands/cluster-champions.sh`): three at a time
  ran out of the card's memory, one run holding 6.5 GB, and went on from their last
  checkpoints at two.
- **Measured**: the test deck against every deck of the pool, the other seat played by
  batch seven's network at its first choice: 16 games against each deck met, 64 against
  each held out, from both seats, the same deals for every network; by batch seven's
  network itself and by each arm's mean of its last six checkpoints at 480 and 960
  updates. A gain is the network's share of the games won less the start's, over the
  opponents named, its standard error from their spread.

Readings, fixed before the run and confirmed with the design on 2026-11-16, while it ran:

1. *A champion plays its deck better against the pool*: the `clusters` arm at 960
   updates against the start, over the decks met, each cluster alike, the three test
   decks pooled: **gains** at 3 points or more by two standard errors, **does not** at 1
   point or less by two, otherwise not told apart.
2. *The clusters hold for decks held out*, read where the first gains: the gain against
   the decks held out, both arms and the three decks pooled, is at least half the gain
   against the decks met of the same clusters by two standard errors: **holds**; a
   quarter of it or less by two: **does not hold**; otherwise not told apart.
3. *Drawing a champion's opponents by cluster pays*: the `clusters` arm against the
   `uniform` arm at 960 updates, over the decks met, each cluster alike, the three decks
   pooled: **pays** at 1 point or more by two standard errors, **costs** at −1 or less by
   two, otherwise not told apart.

Told beside them: each deck, each arm at 480 updates, the gains each deck alike, and the
hours a champion takes.

## Champions against the pool's clusters: results (read on 2026-11-17)

Run on the CUDA machine from 2026-11-16 to 2026-11-17, two runs at a time, `game-0213`'s
`uniform` arm stopped a second time by the card's memory at update 819 and ending alone;
measured at 8ad67d0f on the same deals for every network (`analysis/cluster-champions/`,
its `report.txt`).

1. **A champion plays its deck better against the pool: gains.** The `clusters` arm at
   960 updates won +5.44 ± 0.31 points more of its games than the start against the decks
   met, each cluster alike, the three decks pooled (+5.25 ± 0.30 each deck alike).
2. **The clusters hold for decks held out: holds.** Against the 32 held out, both arms and
   the three decks pooled, +4.98 ± 0.48 points, against +5.33 ± 0.21 against the decks
   met of the same clusters: nine tenths of it.
3. **Drawing a champion's opponents by cluster pays: not told apart.** The `clusters` arm
   −0.02 ± 0.26 points against the `uniform` arm, each cluster alike (−0.15 ± 0.25 each deck
   alike): within a point of it either way by two standard errors.

Each deck, points against the start, against the decks met each cluster alike and
against those held out:

| Deck (the start's mean win rate) | `clusters` 480 | `clusters` 960 | `uniform` 480 | `uniform` 960 |
| --- | --- | --- | --- | --- |
| `game-0213` (0.74) | +2.3 / +1.8 | +2.5 / +2.6 | +2.5 / +1.4 | +3.1 / +1.9 |
| `game-0482` (0.48) | +7.9 / +6.7 | +8.8 / +7.5 | +7.1 / +6.1 | +8.1 / +7.4 |
| `game-0086` (0.26) | +4.2 / +2.4 | +5.1 / +6.1 | +4.2 / +3.2 | +5.2 / +4.4 |

The standard errors are some 0.5 points against the decks met and 0.8 to 1.3 against
those held out. At 480 updates the three decks pooled had +4.80 ± 0.29 (`clusters`) and
+4.57 ± 0.29 (`uniform`) against the decks met, nine tenths of what they had at 960, and
+3.6 ± 0.6 in both arms against those held out, which came up to the decks met by 960.

A champion's update took 6.9 seconds for `game-0213`, 11 for `game-0086` and 19 for
`game-0482`, two runs at a time: 1.8 to 5.1 hours a run of 960 updates, 3.3 on average,
some 1.7 hours of the card a champion.

Looked at after the readings, on the same measures (`analysis/cluster-champions/`:
`champion_exposure.py`, `held_follow.py`, their output in `after-the-readings.txt`), the
gain is not the same against every deck, and part of it is learned against the kinds of
decks a champion meets:

- It differs by cluster beyond its noise for `game-0086`, from 0 to 15 points by cluster
  at 960 updates (Q of 34 and 57 on 15 degrees of freedom, its two arms); less for
  `game-0482` (Q of 18 to 35 over the two arms and both points); not seen for
  `game-0213` (11 to 21).
- A held-out deck's gain follows the gain against the decks met of its own cluster:
  +0.42 ± 0.18 of it at 480 updates and +0.51 ± 0.20 at 960, where against another
  cluster's it follows +0.06 ± 0.17 and +0.19 ± 0.19 (the six runs pooled, the 32 decks
  held out in each; the cluster means' own noise draws these slopes down).
- At 960 updates the arm that met a cluster more often gained more against it:
  +1.82 ± 0.59 points a doubling of how often (the arms met each cluster from 0.63 to
  1.69 times as often as each other); at 480 not (−0.04 ± 0.58).

With the champions of one deck made in their mirror alone, 5 to 11 points weaker against
the decks outside it ([Two decks](2026-10-24-two-decks.md), 2026-10-24), what a champion
gains is partly its deck's play against every deck and partly play against the kinds of
decks it meets, which carries to the decks of those kinds it never met. Drawing its
opponents by cluster or each deck alike gave the same here, where each arm met every
cluster at least 0.63 times as often as the other.

At the pool's 546 decks, champions at 1.7 hours of the card each are some 900 hours at
960 updates and 450 at 480, before the copy that would make one network of them. Whether
to make them, and how, is decided with the bigger updates' result.

## Outside the mirror against the pool's network (design and reading fixed on 2026-11-17, before anything was built)

Whether the network a champion is measured against hides some of what it lacks against
decks it never met: the single-deck champions of 2026-10-24, made in their mirror and
against the thirteen decks' pilots, were 7.0 ± 0.8 (Blackwing alone) and 5.1 ± 0.8
(`cyber-old`) points under `all71` playing their deck against `all71` playing each deck
outside the thirteen ([Two decks](2026-10-24-two-decks.md)), where `all71` is far weaker
than the pool's network. Agreed on 2026-11-17, the design and reading confirmed before
anything was built.

- **Playing the deck**: Blackwing alone and `cyber-old` at their last three checkpoints
  (480, 600 and 720 updates of PPO), as on 2026-10-24; `all71` playing the same deck, the
  network that played every pairing of the seventy-one against itself; and beside them
  the pool's network, batch seven's mean at 3,840 updates.
- **Against**: each deck outside the thirteen, 58 for Blackwing and 57 for Cyber, played
  at its first choice by `all71`, again at today's pins, and by the pool's network, which
  trained on every one of them. 128 games a deck from both seats, twice 2026-10-24's, the
  same deals for every network and both opponents; on the development machine's
  processor (`experiments/commands/outside-the-mirror-pool.sh`).
- **A champion's lack** against an opponent: its share of the games won less `all71`'s
  playing the same deck in the same games, the three checkpoints' games of a deal
  together, its standard error from the games' gaps.

Reading, fixed before anything was built:

1. *The pool's network shows more of what a champion of its mirror lacks*: the lack
   against the pool's network less the lack against `all71`, the two champions pooled:
   **shows more** at −2 points or less by two standard errors; **shows less** at +2 or
   more by two; **the same** when within 2 points of it either way by two; otherwise not
   told apart.

Told beside it: each champion's lack against each opponent; how much harder the pool's
network is to beat than `all71`, by `all71`'s own share against each; and each champion
against the pool's network playing its deck.

What follows: shows more, the figures of 2026-10-24 understate what a champion needs of
the decks it meets, and champions are measured against the strongest network there is;
the same, they stand.

## Outside the mirror against the pool's network: results (read on 2026-11-17)

Played on the development machine's processor from 12:08 to 13:55 at f75f67d2's pins
(`analysis/outside-the-mirror-pool/`, its report in `report.txt`).

1. **The pool's network shows more of what a champion of its mirror lacks: the same.**
   The lack against the pool's network less the lack against `all71`, the two champions
   pooled: +0.3 ± 0.6 points.

| Champion | Lack against `all71` | Against the pool's network | Difference |
| --- | --- | --- | --- |
| Blackwing alone (58 decks) | −7.4 ± 0.5 | −6.9 ± 0.5 | +0.5 ± 0.8 |
| `cyber-old` (57 decks) | −5.0 ± 0.6 | −4.9 ± 0.6 | +0.1 ± 0.8 |

The pool's network is the harder opponent: `all71` playing Blackwing wins 60.8% of its
games against `all71` and 55.8% against it, playing Cyber 43.3% and 37.8%. It also plays
the champions' decks better than `all71` does, 64.7% playing Blackwing against `all71`
and 49.3% playing Cyber, so outside its mirror each champion is some 11 points under it
(Blackwing alone −11.3 ± 0.5 against `all71` and −10.4 ± 0.5 against the pool's network;
`cyber-old` −11.1 ± 0.6 and −11.0 ± 0.6). The lacks against `all71` are those of
2026-10-24 at today's pins (then −7.0 ± 0.8 and −5.1 ± 0.8).

What it says: a champion of its mirror lacks as much against the decks it never met when
the opponent is five points harder to beat. The figures of 2026-10-24 stand, and between
these two networks the one a champion is measured against does not change what it is
shown to lack.

## Closed (2026-11-17)

Read on 2026-11-17: a champion gains, +5.44 ± 0.31 points against the start; the gain holds against decks held out (+4.98 ± 0.48, against +5.33 ± 0.21 against those met of the same clusters); drawing its opponents by cluster is not told apart from each deck alike (−0.02 ± 0.26). Looked at after the readings, part of the gain is play against the kinds of decks a champion meets. Its follow-up found a champion of its mirror lacking as much against the pool's network as against `all71` (+0.3 ± 0.6 points). Closed on 2026-11-17 for whether one champion can serve a whole cluster: [Champions of a cluster's decks](2026-11-17-champions-of-clusters.md).

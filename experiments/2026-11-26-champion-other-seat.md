# A champion's other seat

**Status:** COMPLETED (read on 2026-11-27)

**Proposed:** 2026-11-26. Its first reading was fixed that evening, before it ran; the
champions it compares are designed once that reading is read.

**Last updated:** 2026-11-30 (arm (c) read again against batch seven drawing: its edge over
the current recipe holds, +0.50 ± 0.21 points, no sign of batch seven's habits learnt).
Closed on 2026-11-27: a champion learning only its own seat against batch seven held is not
told apart from one of the current recipe, +0.22 ± 0.20 points, with half the decisions
learned an update.

Whether a deck's champion is better made learning only its own seat. Every duel of a
champion is against itself, its deck in one seat and a deck of the pool in the other as
the clusters' weights draw them, and every decision of both seats is learned from
(`cluster-champions.sh`, `train --self-play-duels`), a recipe kept from the pool's
batches, where both seats teach the network so that its older decks go on being trained.
A champion is never asked the other seat's decisions: the distillation holds each
decision of a champion's deck to that champion and every other to batch seven's network.
What the other seat learns can only help the champion through its opponent, which is the
champion's own network.

## Hypotheses

- Learning the other seat does not keep the opponent good: trained for the deck it is
  made to play, the champion plays the other seat worse than the network it began from,
  and its opponent weakens as its updates go.
- A champion trained against the network it began from, held as it is in the other seat,
  learning only its own seat, comes out stronger than one of the current recipe.
- A champion that learns only its own seat with its own network still in the other seat
  weakens its opponent faster still.

## The arms, agreed on 2026-11-26

- **(a)** the current recipe: the champions made already, measured on their decks'
  suites against batch seven's network; none made again.
- **(b)** its own seat only, the other seat played by the champion's own network and not
  learned from.
- **(c)** its own seat only, the other seat held to batch seven's network as it is,
  answering at its first choice while the learner draws its answers, as a held network
  answers in the trainer already (agreed on 2026-11-26): the opponent at its best.

Both new arms want a change of the trainer: the network held in the other seat plays
only the learner's own deck there now (`schedules.allocate_other_seats`), the duels kept
in flight from update to update, the champions' setting, take no held network at all
(`pool.Stream`), and every step of a duel against itself is learned from. A champion of
(c) is trained against the very opponent it would be measured against, at the same first
choice, so its measures take a second opponent beside batch seven's network, to tell a
better champion from one that has learnt that network's habits. Their decks, length,
measures and readings are fixed after the first reading, before anything of them is
built.

## First reading: does the champion play the other seat better or worse? (fixed on 2026-11-26, before it ran)

- **The champions**: one deck's champion in each of six clusters drawn at random (seed
  2012) among the 128 teachers, one deck of each at random: `game-0010` (cluster 3),
  `game-0368` (5), `game-0387` (7), `malefic` (9), `game-0089` (13), `game-0344` (15).
  Each is the mean of its last six checkpoints at 960 updates.
- **Measured**: each on its deck's suite with the champion in the other seat as well, both
  at their first choice, on the deals its measure against batch seven was played on
  (`analysis/many-teachers/champions/DECK`), at the settings of that measure
  (`experiments/commands/champion-opponents.sh`). The deck's play is the champion's in
  both, so that what differs is who plays the other seat. The engine, scripts and pilots
  are at the pins the champions were measured at; `game-0010`'s measure against batch
  seven is played again beside, to be the same game for game.
- **The reading** (`tools/champion_opponents_report.py`): what the champion's deck wins
  more against itself than against batch seven, each cluster of the pool alike, with its
  standard error over the opponents, the six pooled. The champion plays the other seat
  **worse** than batch seven where its deck wins more against itself by two standard
  errors, **better** where less by two, and the two are **not told apart** otherwise.
  Told beside, without a mark: each deck alone, and each champion's own gain over batch
  seven on its deck.

## First reading: results (read on 2026-11-26)

Played on the CUDA machine in six minutes (`analysis/champion-opponents/report.txt`):
**better**. Each champion's deck wins 2.48 ± 0.21 points less against the champion in the
other seat than against batch seven's network there, the six pooled; every deck alone the
same way by two standard errors: `game-0010` −1.98 ± 0.52, `game-0368` −2.67 ± 0.49,
`game-0387` −1.17 ± 0.50, `malefic` −5.62 ± 0.50, `game-0089` −1.69 ± 0.52, `game-0344`
−1.78 ± 0.54. Beside it, the champions' own gains over batch seven on their decks,
+6.00 ± 0.22 pooled. `game-0010`'s measure against batch seven played again differs from
the one kept in one game of 10,272, by 0.02 ± 0.01 points: the measures kept stand for
those of today's trainer.

Learning the other seat did not weaken the opponent: at its first choice the champion
plays the decks of the pool against its own deck better than the network it began from,
by some two fifths of what its own deck gained. The first hypothesis is not borne out.
What a champion trains against is its network drawing its answers in that seat, not its
first choice; batch seven's at its first choice, arm (c)'s opponent, is 2.48 points weaker
than the champion's first choice there.

## Second reading: how strong is the opponent a champion trains against? (fixed on 2026-11-26, before it ran)

The first reading measured the other seat at its first choice; in the games a champion
trains on that seat draws its answers. Agreed the same evening, before arms (b) and (c)
are designed: the six champions again, each on its deck's suite at its first choice as
before, and in the other seat each drawing its answers at temperature 1, the champions'
own, each draw seeded by its game and its place among that seat's decisions so that the
games are the same however they are played (`evaluate-suite --opponent-temperature`):

- the champion itself drawing, the opponent it trains against at the end of its run;
- batch seven's network drawing, the opponent at its beginning, a champion beginning as
  that network.

Readings, each by the first reading's marks (each cluster alike, the six pooled, two
standard errors):

1. *The champion drawing against batch seven at its first choice*, arm (c)'s opponent: it
   plays the other seat **better** where the deck wins less against it, **worse** where
   more, otherwise **not told apart**.
2. *The champion drawing against batch seven drawing*: over its run the opponent a
   champion trains against grows **stronger** where the deck wins less against the
   champion drawing, **weaker** where more, otherwise **not told apart**.

Told beside, without a mark: what drawing costs each network in the other seat against
its first choice, and each deck alone.

## Second reading: results (read on 2026-11-26)

Played on the CUDA machine in nine minutes (`analysis/champion-opponents/report.txt`):

1. *The champion drawing against batch seven at its first choice*: **better**, the deck
   winning 1.80 ± 0.21 points less against it, the six pooled; five decks alone by two
   standard errors, `game-0089` not told apart (−0.34 ± 0.53).
2. *The champion drawing against batch seven drawing*: over its run the opponent a
   champion trains against grows **stronger**, by 3.47 ± 0.21 points, every deck alone by
   two standard errors (−2.36 to −4.95).

Beside it: drawing costs the champion 0.69 ± 0.19 points in the other seat and batch seven
1.67 ± 0.20. The opponent a champion trains against at the end of its run is stronger than
batch seven's network at its first choice, arm (c)'s opponent; at its beginning, batch
seven drawing, it is the weaker. Its first choice in the other seat during training would
make it at most some 0.7 points stronger and stop it learning, which gains it some 3.5.

## Third reading: the other seat in general, or counterplay? (fixed on 2026-11-26, before it ran)

What the champion plays better in the other seat, by the first reading, can be the pool's
decks played better in general, or counterplay learnt against its own deck's play, which
it met in every duel there. Agreed the same evening: the six champions in the other seat,
both seats at their first choice, against batch seven's network playing the deck, as
batch seven played both in its measure of the deck's suite, on the same deals. The
champion plays the other seat **better in general** where batch seven's deck wins less
against it than against batch seven there, by two standard errors, each cluster alike, the
six pooled; **worse in general** where more by two; otherwise the two are **not told
apart**, and what it plays better against its own deck is counterplay to that deck's
play. Told beside, without a mark: how much of the first reading's 2.48 points that keeps,
and each deck alone.

## Third reading: results (read on 2026-11-26)

Played on the CUDA machine in five minutes (`analysis/champion-opponents/report.txt`):
**better in general**. Batch seven's deck wins 3.02 ± 0.21 points less against the champion
in the other seat than against batch seven there, the six pooled, every deck alone by two
standard errors: `game-0010` −3.53 ± 0.51, `game-0368` −3.88 ± 0.51, `game-0387`
−1.36 ± 0.52, `malefic` −4.10 ± 0.52, `game-0089` −2.82 ± 0.51, `game-0344` −2.42 ± 0.53.
That is 1.21 of the first reading's difference: what the champion plays better in the
other seat is the pool's decks played better, not counterplay to its own deck's play.

With the first two readings: learning the other seat makes the champion's network a
better player of the pool's decks against its deck, whoever plays that deck, and the
opponent it trains against grows stronger as it goes. A champion's measure against
itself in the other seat is then a fair measure against a stronger opponent than batch
seven's network, which arm (c) can be measured by beside it. The distillation holds those
decisions to batch seven's network, not to the champion that plays them better.

## Arm (c): design and reading (fixed on 2026-11-26, before it ran)

Agreed the same evening, arm (b) dropped as of no use after the first reading: tested
for what it takes out of the making, the other seat's draws and its learning, though the
first two readings expect a weaker champion.

- **The champions**: the six decks of the readings, by the champions' recipe
  (`cluster-champions.sh`, the `clusters` arm: from batch seven's network at 1e-4, 960
  updates of 520 duels shared out by the clusters' weights, seed 2012, six at once with
  four threads each), with batch seven's network held in the other seat of every duel at
  its first choice and only the champion's own seat learned from (`train
  --self-play-held --opponent-checkpoint`); each the mean of its last six checkpoints at
  960 updates (`experiments/commands/champion-held.sh`, `runs/champion-held`). The pairings
  and the deals are those of the current recipe's champions of the same decks, their
  weights the same to the bit.
- **Measured** on each deck's suite, both seats at their first choice, on the deals the
  current recipe's champion was measured on: against the current recipe's champion of the
  deck in the other seat, set beside that champion's own measure against itself
  (`analysis/champion-opponents/DECK/itself.json`); and against batch seven's network
  there, set beside the current recipe's champion's measure against it.
- **The reading** (`tools/champion_held_report.py`): (c) is **stronger** where its deck wins
  more against the current recipe's champion than that champion's own play of the deck
  does, by two standard errors, each cluster alike, the six pooled; **weaker** where less
  by two; otherwise the two are **not told apart**. Told beside, without a mark: the same
  against batch seven's network, which (c) was trained against and may have learnt the
  habits of; each deck alone; each arm's seconds an update.
- **The option**: off, every duel as before; on the processor duels kept in flight against
  a held network are the games played to their end against it (`tests/test_stream.py`),
  and with no network held the trainer's answers are those of the trainer before the
  change, to the bit.
- **Where**: the CUDA machine's queue at high priority, some 5 hours of updates and half an
  hour of measures.

## Arm (c): results (read on 2026-11-27)

Made on the CUDA machine, six at once, at the design's commit, and measured there
(`analysis/champion-held/report.txt`). No run or case failed. The table gives the points
by which the deck of (c)'s champion wins more than that of the current recipe's champion.
Each cluster of the pool counts alike, the deals are the same, and both seats play at their
first choice:

| Deck | Against the current recipe's champion | Against batch seven's network |
| --- | --- | --- |
| `game-0010` | −0.22 ± 0.50 | +1.09 ± 0.48 |
| `game-0368` | −0.04 ± 0.50 | +0.61 ± 0.46 |
| `game-0387` | −0.69 ± 0.48 | −0.58 ± 0.46 |
| `malefic` | +1.09 ± 0.48 | +0.04 ± 0.48 |
| `game-0089` | +1.34 ± 0.50 | +2.51 ± 0.50 |
| `game-0344` | −0.16 ± 0.52 | +0.48 ± 0.50 |
| The six pooled | **+0.22 ± 0.20** | +0.69 ± 0.20 |

**Reading: not told apart.** With the current recipe's champion in the other seat, (c)'s
champion's deck wins 0.22 ± 0.20 points more than the current recipe's champion's own
play does, the six pooled. By two standard errors, that is between 0.18 points less and
0.62 more. Two decks alone are stronger by two standard errors, `malefic` and `game-0089`;
no deck alone is weaker.

Told beside, without a mark:
- Against batch seven's network, which (c) was trained against, (c)'s champion's deck
  wins 0.69 ± 0.20 points more than the current recipe's. Some of that may be batch
  seven's habits learnt.
- (c)'s updates took 14.4 to 15.8 seconds each, six at once (each run's median from its
  third update). The current recipe's champions of the same decks took 14.4 to 19.4
  seconds, and `game-0387`'s 41.3. Those were made at earlier commits beside other work,
  so they do not compare. Lot seven's six champions, the current recipe on other decks at
  the same commit and setting, took 15.5 to 30.3 seconds.
- Per update, (c) learns from about half the decisions: 35,000 to 45,000, against 75,000
  to 86,000 for the same decks. Its pass of learning takes 2.7 to 3.5 seconds against 6.7
  to 8.8.
- (c)'s duels take some 30% longer for as many decisions: 0.12 to 0.14 seconds a thousand,
  against 0.09 to 0.11 for lot seven. The held network answers each round in a pass of its
  own.

## Closed (2026-11-27)

Read and closed on 2026-11-27, as arm (c)'s measures ended.
- The first hypothesis is not borne out. Learning the other seat makes a champion's
  network a better player of the pool's decks against its deck, in general. The opponent it
  trains against grows stronger over its run.
- The second is not borne out either. A champion that learns only its own seat, with
  batch seven's network held in the other seat, is not told apart from one of the current
  recipe: +0.22 ± 0.20 points against the current recipe's champion. It learns from half
  the decisions an update. Neither the current recipe's stronger opponent nor its learning
  of the other seat is shown to help the champion's deck.
- Arm (b) was dropped before it was built.
- Agreed on 2026-11-27, on this reading: the champions to come are made as arm (c) made
  them, from the fifth round of
  [Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md),
  for its cost. Those made before keep the current recipe. Measured the same day on the
  development machine, six champions at once over the same first sixteen updates of the
  same decks: 22% more updates an hour than the current recipe (1,879 against 1,541), the
  held network's answers read with the learner's in one wait (`docs/commands.md`).

## Arm (c) against batch seven drawing (read on 2026-11-30)

Agreed on 2026-11-30 as a check on the recipe. Arm (c)'s champions are trained against
batch seven's network held at its first choice, which plays the same line wherever the same
position comes back. Against that network their decks win 0.69 ± 0.20 points more than the
current recipe's champions' decks do, and some of that may be its habits learnt. Here both
arms' champions play batch seven drawing its answers at temperature 1, so that its play
varies.

- **Measured**: each of (c)'s six champions on its deck's suite at its first choice, with
  batch seven drawing in the other seat. The deals and the draws, seeded by game and place,
  are those of the current recipe's champions' measure of 2026-11-26 against the same
  opponent (the second reading, `analysis/champion-opponents/DECK/start-drawn.json`). They
  were played on the development machine, where `game-0010`'s measure of 2026-11-26 played
  again gave the same games, all 10,272.
- **The readings**, fixed before the measures were read, each cluster alike and the six
  pooled:
  - against varied play, (c) is **hurt** where its decks win less than the current recipe's
    against batch seven drawing, by two standard errors, and **helped** where they win more
    by two; otherwise the two are not told apart;
  - its edge at first choice is **batch seven's habits** where it shrinks against batch
    seven drawing by two standard errors, opponent by opponent.

The table gives the points by which (c)'s deck wins more than the current recipe's, each
cluster alike:

| Deck | Batch seven at its first choice | Batch seven drawing | Change |
| --- | --- | --- | --- |
| `game-0010` | +1.09 ± 0.48 | +1.02 ± 0.48 | −0.07 ± 0.54 |
| `game-0368` | +0.61 ± 0.46 | −0.08 ± 0.49 | −0.68 ± 0.59 |
| `game-0387` | −0.58 ± 0.46 | −0.70 ± 0.48 | −0.12 ± 0.59 |
| `malefic` | +0.04 ± 0.48 | +0.83 ± 0.44 | +0.79 ± 0.54 |
| `game-0089` | +2.51 ± 0.50 | +1.60 ± 0.58 | −0.91 ± 0.65 |
| `game-0344` | +0.48 ± 0.50 | +0.30 ± 0.55 | −0.18 ± 0.65 |
| The six pooled | +0.69 ± 0.20 | **+0.50 ± 0.21** | −0.19 ± 0.24 |

- **Helped**, by the rule: against batch seven drawing, (c)'s decks win 0.50 ± 0.21 points
  more than the current recipe's.
- **Not batch seven's habits**: the edge changes by −0.19 ± 0.24 from its first choice to
  drawing, not told apart from none, and no deck alone changes by two standard errors.
- Both arms' decks win more against batch seven drawing than at its first choice, by about
  as much: (c)'s by 1.48 ± 0.19 points, the current recipe's by 1.67 ± 0.20.
- The engine stopped one duel of `malefic`'s measure without giving a reason. A suite scores
  such a duel as a draw.

What it does not reach: batch seven drawing varies its play only where its network is
unsure, so a habit that the network keeps at temperature 1 goes untested. Against the
current recipe's champion, a network of its own, (c)'s edge was +0.22 ± 0.20. Holding the
opponent at its first choice is not shown to cost the champions anything against a varied
batch seven.

Made by `analysis/champion-held-drawn/held-drawn.sh` (`evaluate-suite
--opponent-temperature 1.0`, seed 2012) and read by `held_drawn_report.py` beside it, with
the clusters' means and errors of `tools/deck_clusters.py` (`gain`, `spread`), into
`analysis/champion-held-drawn/report.txt`.

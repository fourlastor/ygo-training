# A champion sixteen times as long

**Status:** FUTURE

**Proposed:** 2026-11-28, after [A cap on the champions' backrow](2026-11-28-backrow-cap.md)
was read. Its design was written and agreed that day, before it ran. Its reading is told
without a mark.

**Last updated:** 2026-11-28 (proposed and agreed)

Whether a champion goes on gaining as it has, about a point for each doubling of its
training, when it is trained sixteen times as long: to 15,360 updates, some 15,500 duels
against each deck it meets, as many as a pairing exploiter had played in its one pairing
after 30 updates.

## Why

- A champion plays 960 updates of 520 duels, 499,200 duels, against the 514 decks of the
  pool it meets (its own among them, none of the 32 held out), each cluster alike: 31,200
  against each cluster's decks, so 612 to 1,642 against each deck, 891 at the median,
  as its cluster is larger or smaller.
- A pairing exploiter gains 10.92 ± 0.31 points in its pairing after 240 updates, 124,800
  duels there, and 4.33 after 30 updates, 15,600 duels
  ([How fast the pairing exploiters learn, and what they change](2026-11-28-pairing-exploiters-curve.md)).
  What it learns stays in its pairing
  ([How far the pairing exploiters' gain carries](2026-11-28-pairing-exploiters-breadth.md)).
- A champion's gain over batch seven grows with the logarithm of its length
  ([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md)):
  - from 120 to 960 updates, +1.2, +1.1 and +1.0 points a doubling, the sixteen
    champions of the first round pooled;
  - from 960 to 2,040, +1.0 ± 0.3, nine champions trained past 960 by the recipe before
    the fifth round; each of them from +0.1 to +3.7.
- No champion was trained past 2,040 updates. A gain that goes on at a point a doubling
  costs a doubling of a champion's training for each point. One that grows faster, as
  its duels against each deck reach the thousands from which the exploiters learn their
  pairings, would make longer champions worth their cost.

## Design

- **The champion**: `game-0104`'s, of the seventh round, made by the recipe from the fifth
  round (batch seven held in the other seat at its first choice, the champion's own seat
  alone learned from; `cluster-champions.sh` with `HELD=1`). Its gain over batch seven at
  960 updates, +5.23 ± 0.52 points against the decks met, each cluster alike, is near the
  seventh round's median (+4.9).
- **The run** goes on from its 960th update, its last checkpoint with the optimizer's state,
  to 15,360 by the same recipe, nothing else changed:
  - `cluster-champions.sh` at the commit the run was made at (`8c4d8cec`);
  - the same duels, 520 an update against the same decks drawn the same way, the same
    rate, seed and schedules (none depends on how long a run is to be).
  - It runs alone on the card with 24 engine threads, where the run was made six at a time
    with 4 each. That changes how its duels in flight finish, not the recipe.
- **Measured** at 1,920, 3,840, 7,680 and 15,360 updates, by the mean of the last six
  checkpoints there, 60 apart, as at 960. Each mean plays its deck's suite against batch
  seven at its first choice, on the deals of its measure at 960
  (`analysis/many-teachers/champions/game-0104/`: 16 games against each of the 514 decks
  met, 64 against each of the 32 held out, 10,272 games), with the same threads and slots.

## What is told (fixed before it runs, without a mark)

At each point, against the decks met each cluster alike and against those held out each
deck alike, as a champion's gain is read (`tools/deck_clusters.py gain`):
- its gain over batch seven;
- its gain over itself at 960, paired by opponent on the same deals;
- what it adds over the point before it, paired the same way.

Beside: the doublings before, +1.2, +1.1 and +1.0 points from 120 to 960 and +1.0 ± 0.3
from 960 to 2,040.

## What it decides

- **About a point a doubling, to the end**: a champion's length buys its gain at the same
  rate far past 960 updates, a doubling of its training for each point.
- **More, growing with the length**: past some length a champion learns faster, as the
  exploiters learn a pairing from thousands of its duels. Longer champions are then to be
  weighed against more of them.
- **Less, or nothing**: a champion's play of its deck stops gaining past some length.

The reading says which of these the measures stand nearest to. It does not fix a mark.
One deck tells of one deck: over the doubling past 960 the ten champions trained past it
added from +0.1 to +3.7 points.

## Where and when

On the development machine's card, from 2026-11-28: 14,400 updates alone on the card, by
reckoning some 650 an hour, about a day; each point is measured beside the training of the
next. The run keeps the six checkpoints of each mean, its latest and those a duel the engine
stopped was played with.

Made by `experiments/commands/champion-extended.sh`, read by
`tools/champion_extended.py report` (`tests/test_champion_extended.py`).

# The value head's curve, gen 1 beside the run from nothing

**Status:** COMPLETED

**Proposed:** 2026-12-15, and agreed the same day, from a review of
[the long run of both dials](2026-12-13-both-dials-long-run.md): the run from nothing's value tells
far less of how a game ends than gen 1's and gen 2's networks did.

**Last updated:** 2026-12-15 (read; the sets after the first added once it was read, below)

The question: is the run from nothing's value where gen 1's line was at the same stage of its
training, or behind it, which would point at something in how the value is trained from nothing?

**Answer: neither; where the positions are played decides which value reads them better.** On the
seventeen decks gen 1 was trained on and the run from nothing never was, seed B's value at 16,000
updates is over gen 1's copy at its end and under gen 1's PPO by 0.04 to 0.06 of r². On fifty
lists neither line was trained on it is over gen 1's PPO by 0.04 to 0.06, on its own lists by 0.06
to 0.08. Nothing to change in how the value is trained from nothing.

## Why

- **The value tells less.** Seed B's network at 16,000 updates, its value read two turns on beside
  the plays' ends of its network search, accounts for r² 0.21 of the results' spread (0.15 at one
  turn, 0.27 at three; `analysis/gen-3/from-nothing/seed-2016/search/16000/network.txt`). A
  champion of the pool, `game-0104` at 960 updates, measured the same way on its own searches,
  accounts for 0.49 (0.47, 0.53; [the value screen](2026-12-12-value-screen.md)). Not the same
  games, but less than half.
- **Gen 1's value learned from its teachers first.** The seventy-one's copy of the champions,
  11,360 updates from scratch, trained the value beside the policy on the champions' results
  (an imitation value weight of 0.5; at its end the value's explained variance of those results
  0.39, in its checkpoint's metadata). Its PPO began from that value. A run from nothing learns its
  value from its own duels' results alone, from its first update.
- **The value's uses grow with gen 3.** The network search's screen reads it two turns on
  ([the value screen](2026-12-12-value-screen.md)), and PPO's advantages are measured against it.

## Protocol

- **The same positions for every network**: the pilots' games of every ordered pairing of the
  seventeen decks the run from nothing is read on, where gen 1 and gen 2 are at home, two deals
  each (578 games), both seats watched (`analysis/value-curve/scripts/score_values.py`). The
  positions are the pilots', the same for every network; a value learned from a network's own
  duels is read on another's play, alike for all.
- **At each decision** of either seat, each network's value of that seat's position, against
  that seat's result (1 a win, −1 a loss, 0 a draw).
- **The networks**: gen 1's line as the lineage reading has it (the copy from scratch at seven
  points from 142 to 11,360 updates, its PPO at six from 160 to 21,760, the seventy-one champions'
  release, the batches to batch seven); gen 2's student at 8,192; the run from nothing's seed B,
  the pair, the ACH arm and the entropy arm at their points from 500 to 16,000 updates.

## Readings, fixed before they are read

`analysis/value-curve/scripts/read_values.py`:

1. **r²**, the share of the results' spread the value accounts for, and the correlation, each with
   its standard error by a bootstrap of the games.
2. **By the turn of the decision** (turns 1-2, 3-4, 5-6, 7-10, 11 on): early positions tell less
   for any value.
3. **The curves side by side**: gen 1's copy and PPO by their updates, the run from nothing by its
   own.

## What it decides

- **The run from nothing near gen 1's copy at the same updates, or over it**: what it lacks is
  the copy's teachers, a matter of scale; nothing to change in how its value is trained.
- **Under gen 1 at every point, and not closing**: a systematic difference in how the value is
  trained from nothing, to be found before gen 3 leans on its value (the search's screen, a value
  for every answer).

## The sets added after the first reading

The first reading could not tell a value trained worse from a value away from home: the seventeen
decks are where gen 1 was trained and where the run from nothing never was (it trains on 613
tournament lists). Seven more sets of positions were read the same way, each scored by every
network (`score_home_away.sh`, `score_lists.sh` beside the scripts):

- **On the seventeen decks, networks playing**: seed B at 16,000 against itself, gen 1's PPO end
  (`ppo-21760`) against itself, and the two against each other from both seats (578, 578 and
  1,156 games, each network at its first choice).
- **On fifty lists neither line was trained on** (`tournament-lists-2011-unseen`, the lists the
  run from nothing is read on as unseen): the pilots on 300 ordered pairings drawn at random, and
  seed B against gen 1's PPO end on 150, from both seats; two deals each (600 games a set).
- **On seed B's own 613 lists**, the same two sets.

## Results (read on 2026-12-15)

r² of the result at every decision of either seat, and each network's r² less gen 1's PPO end's,
paired on the same resamples of the games (`analysis/value-curve/values-*.txt`):

| Positions | gen 1's PPO end | seed B, 16,000 | less gen 1's PPO | the pair, 16,000 | less gen 1's PPO |
| --- | --- | --- | --- | --- | --- |
| 17 decks, the pilots (the first reading) | 0.345 | 0.299 | −0.046 ± 0.019 | 0.314 | −0.031 ± 0.018 |
| 17 decks, seed B against itself | 0.339 | 0.297 | −0.042 ± 0.016 | 0.296 | −0.043 ± 0.016 |
| 17 decks, gen 1 against itself | 0.320 | 0.260 | −0.060 ± 0.017 | 0.264 | −0.055 ± 0.017 |
| 17 decks, seed B against gen 1 | 0.374 | 0.329 | −0.045 ± 0.012 | 0.332 | −0.042 ± 0.013 |
| 50 unseen lists, the pilots | 0.236 | 0.274 | +0.038 ± 0.015 | 0.296 | +0.060 ± 0.016 |
| 50 unseen lists, seed B against gen 1 | 0.283 | 0.346 | +0.064 ± 0.011 | 0.348 | +0.066 ± 0.012 |
| seed B's lists, the pilots | 0.259 | 0.322 | +0.063 ± 0.017 | 0.365 | +0.106 ± 0.016 |
| seed B's lists, seed B against gen 1 | 0.252 | 0.329 | +0.077 ± 0.018 | 0.328 | +0.077 ± 0.019 |

- **The first reading, as fixed: the first branch.** On the pilots' games of the seventeen decks
  seed B is over gen 1's copy at every point (at their ends 0.299 against 0.258, +0.041 ± 0.021)
  and under gen 1's PPO by 0.03 to 0.05 from 4,000 updates on.
- **The gap is the seventeen decks.** On every set played there, whichever network plays, seed B
  is 0.04 to 0.06 under gen 1's PPO end; on the lists neither was trained on it is over it by 0.04
  to 0.06, on its own by 0.06 to 0.08. Seed B over gen 1's copy at its end: +0.137 ± 0.015 and
  +0.123 ± 0.022 in the two lists' games of the two networks. Batch seven, at home on the seventeen
  decks too, stands as gen 1's PPO does (−0.01 to −0.02 under it there, +0.02 to +0.04 over it on
  the unseen lists). The search's 0.21 was quickdraw-plant against batch seven, one of the
  seventeen decks; `game-0104`'s 0.49 was a champion in its own mirror.
- **Over its training**, on the games of seed B against gen 1 on the unseen lists, seed B's lead
  rises from −0.007 ± 0.017 at 500 updates to +0.043 ± 0.014 at 4,000, +0.061 at 8,000 and
  +0.064 ± 0.011 at 16,000; on its own lists from −0.001 ± 0.023 to +0.077 ± 0.018. Gen 1's PPO
  barely moved its value on the unseen lists' pilot games (0.230 at 160 updates, 0.236 at 21,760).
- **On the pilots' games of its own lists, seed B's value is best at 500 updates** (0.356, over
  gen 1's PPO end by +0.097 ± 0.019) and drifts to 0.322 by 16,000 (+0.063 ± 0.017): learned on
  its own play, the value reads the pilots' play less well as its own moves from theirs, where on
  its own duels against gen 1 it keeps rising.
- **Calibration is not the gap.** The slope of the result on the value is 0.86 to 1.03 for the run
  from nothing's networks and gen 1's PPO, everywhere; gen 1's copy reads too far from even (0.72
  to 0.78), gen 2's student is the weakest value on every set (0.20 to 0.30, near 0 at turns 1-2
  on several).
- **The dials' values** are seed B's or a little over, by the point readings (not paired): the
  pair at 16,000 less seed B −0.001 to +0.043 on the eight sets (the most on the pilots' games of
  its own lists), the ACH arm within 0.02 of seed B.
- **On each line's own training duels** (the trainer's explained variance of a duel's result,
  each update's games), seed B rises from 0.27 to 0.36 over its 16,000 updates, gen 1's PPO from
  0.30 to 0.38: alike, on duels of their own.

## Conclusion

The run from nothing's value is not weaker than gen 1's: on lists neither line was trained on it
reads the result better, and it was read as weaker on positions where gen 1 is at home and it has
never played. Nothing points at how the value is trained from nothing. Every value read accounts
for 0.15 to 0.37 of a result, most for 0.25 to 0.35, whatever the network and wherever it is read,
which leaves open what caps any of them:
[the value's cap, offline](2026-12-15-value-cap-offline.md) asks it.

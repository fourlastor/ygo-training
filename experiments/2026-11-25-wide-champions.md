# Champions twice as wide

**Status:** COMPLETED (read on 2026-11-26)

**Proposed:** 2026-11-25. Its design and readings were fixed and confirmed that evening,
before anything was built or run, the measure at half the run added to what is told
beside when it was confirmed.

**Last updated:** 2026-11-26 (read and closed: not told apart, a quarter of a point at 960 updates; the champions stay at the network's width)

Whether a deck's champion is short of room: the champions' recipe from batch seven's
network made twice as wide, against the champion of the same recipe at the network's
width, on four decks whose champions are made.

## Why

The champions are the teachers the pool's network is distilled from, made at its width.
Whether that width holds what one deck's champion learns was never measured. The tests
of width were of the seventy-one's copy, many decks in one network: twice as wide it fit
its teachers better and won 2.32 ± 0.19 points more of its deals against them
([The copy's width and rate](2026-11-12-copy-width-rate.md)), and PPO from it was not
made, the copy falling short of its mark
([The seventy-one's copy twice as wide](2026-11-14-seventy-one-wide.md)). The hundred and
twenty-eight teachers' two students ask the same of a network of many decks
([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md)).
In their first 785 updates the wide student's answers came closer to its teachers' than
the standard one's, a divergence of 0.043 against 0.059, and drifted less from batch
seven's at the decisions held to it, 0.014 against 0.024. Those are training numbers on
each student's own duels, read by nothing.

If a single deck's champion is short of room, every teacher falls short of what its deck
allows, and the champions to come would be made wide. If it is not, the room a network
needs is a question of many decks, which the hundred and twenty-eight's wide student
answers.

## Design (fixed and confirmed on 2026-11-25, before it ran)

- **The decks**: four, chosen by rule and not by their results. They are the first four
  of the development machine's second round, in the clusters' order, clusters 0 to 3:
  `game-0045`, `game-0468`, `game-0303` and `game-0234`
  (`data/deck-clusters/batch-seven-wide-champions.json`). Their champions were made there
  at `8e76d960`, every checkpoint kept.
- **The wide champions**: the champions' recipe
  (`experiments/commands/cluster-champions.sh`, the `clusters` arm), with one change.
  - What stays: seed 2012, a rate of 1e-4, and 960 updates of 520 duels, every one
    against itself, the deck in one seat and a deck of the pool in the other, each
    cluster alike.
  - The change is the start: batch seven's network twice as wide
    (`runs/expanded-pool/batch-seven-wide/3840.pt`). Its card identity is 192 wide and
    its decision 384. It is the hundred and twenty-eight's wide student's start, which
    plays as batch seven does when it begins, its weights checked against the
    fingerprint fixed for it.
  - Read by the means of their last six checkpoints at 480 and 960 updates, as a
    champion is.
  - Made on the development machine, four at a time through MPS with six threads each
    (`experiments/commands/wide-champions.sh`), three at a time where the card's memory
    does not hold four. The trainer and pins are the champions' own: since `8e76d960`
    only which checkpoints a run keeps changed, and how a measure is dealt a recorded
    game.
- **Measured** on each deck's suite against batch seven's network at its first choice,
  as the champions are measured: 16 games against each deck of the pool it meets, 64
  against each held out (`tools/deck_clusters.py suite`). Played on it:
  - batch seven's network itself;
  - the standard champion's means at 480 and 960 updates, made from its checkpoints;
  - the wide champion's means at 480 and 960 updates.

  All on the same deals, all on the development machine's card.

Reading: the wide champion's result less the standard one's at 960 updates, each cluster
of the pool alike, as a champion's gain is read, its standard error over the opponents,
the four decks pooled (`tools/wide_champions_report.py`). Width **pays** for a deck's
champion where it is a point or more by two standard errors, about what doubling a
champion's updates past 960 adds (1.3 ± 0.2 points). It **does not pay** where it is half
a point or less by two. Otherwise it is **not told apart**.

Told beside, without a mark:
- each deck alone;
- each width's gain over batch seven's network at 480 and 960 updates;
- the wide champion less the standard one at 480;
- what doubling the updates, 480 to 960, adds at each width. This was added when the
  design was confirmed. It is known so far at the network's width only: the sixteen's
  champions reached 0.64 of their gain at 960 by 240 updates and 0.83 by 480, about a
  point a doubling.

## Results (read on 2026-11-26)

Made on the development machine's card through MPS. The four wide champions trained at
once from 18:35 on 2026-11-25, beside the exploiters' readings for part of the evening, and
ended between 23:19 and 00:34; their measures ran from 00:34 to 00:49. No run or case
failed. The wide champions took 15.5 to 23.6 seconds an update (each run's median), four at
once; the standard ones took 13.3 to 21.7, six at once. Width cost about 1.7 times the
card's time an update.

Points over batch seven's network on the same deals, each cluster of the pool alike
(`analysis/wide-champions/report.txt`):

| Deck | Standard, 480 | Standard, 960 | Wide, 480 | Wide, 960 | Wide less standard, 960 |
| --- | --- | --- | --- | --- | --- |
| `game-0045` | +4.69 ± 0.46 | +6.69 ± 0.51 | +5.31 ± 0.49 | +7.13 ± 0.50 | +0.44 ± 0.42 |
| `game-0468` | +2.30 ± 0.46 | +3.21 ± 0.48 | +2.50 ± 0.44 | +3.97 ± 0.49 | +0.76 ± 0.44 |
| `game-0303` | +7.97 ± 0.52 | +11.23 ± 0.59 | +9.38 ± 0.55 | +11.17 ± 0.59 | −0.06 ± 0.48 |
| `game-0234` | +2.84 ± 0.42 | +3.69 ± 0.47 | +3.19 ± 0.44 | +3.52 ± 0.43 | −0.17 ± 0.42 |
| The four pooled | +4.45 ± 0.23 | +6.21 ± 0.26 | +5.10 ± 0.24 | +6.45 ± 0.25 | **+0.24 ± 0.22** |

**Reading: not told apart.** At 960 updates the wide champion is 0.24 ± 0.22 points over
the standard one. By two standard errors that is at most 0.68, under the point at which
width pays and over the half point at which it does not. No deck alone is told apart: the
four lie from −0.17 to +0.76, each ± 0.42 to 0.48.

Told beside, without a mark:
- At 480 updates the wide champion is ahead by two standard errors, +0.65 ± 0.21.
- Doubling the updates from 480 to 960 adds less twice as wide, +1.35 ± 0.21, than at the
  network's width, +1.75 ± 0.22.
- By 480 updates the standard champions reach 0.72 of their gain at 960, the wide ones
  0.79. The sixteen's champions reached 0.83.
- At its cost, width is not a shorter road either. The wide champion at 480 updates takes
  some 0.85 of the standard one's card time at 960. It gains 5.10 ± 0.24 over the start,
  against the standard one's 6.21 ± 0.26.

## Closed (2026-11-26)

Read and closed on 2026-11-26, as its measures ended.
- A deck's champion is not shown to be short of room at the network's width. Twice as wide,
  it gains a quarter of a point more at 960 updates, not told apart and at most 0.68 by two
  standard errors, for about 1.7 times the card's time.
- The champions to come stay at the network's width.
- Whether a network of many decks needs more room is the question of the hundred and
  twenty-eight's wide student
  ([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md)).

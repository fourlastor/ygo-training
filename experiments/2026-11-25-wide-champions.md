# Champions twice as wide

**Status:** FUTURE

**Proposed:** 2026-11-25. Its design and readings were fixed and confirmed that evening,
before anything was built or run, the measure at half the run added to what is told
beside when it was confirmed.

**Last updated:** 2026-11-25 (proposed, its design and readings fixed and confirmed)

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

**Current next step:** made on the development machine as the exploiters of batch seven's
network end on 2026-11-25, before the twenty champions agreed that day, which then begin;
read by the marks above (`analysis/wide-champions/report.txt`).

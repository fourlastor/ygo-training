# Rogue Duelist's decks alone, beside the batch

**Status:** COMPLETED

**Proposed:** 2026-12-11, and agreed that day, to choose which network is offered to Rogue
Duelist's game: [the batch](2026-12-08-rogue-duelist-batch.md) trains their lists beside the
pool's decks and holds the pool's decks to batch seven, which a network for their game does not
need; this twin of it trains their lists alone. Its design and readings fixed below before it
runs: on the development machine's card after the batch's readings, before the self-play
tail's trial.

**Last updated:** 2026-12-12 (read: the twin is offered; leaving the pool's decks out cost
their decks nothing measurable)

The question:
- Does a batch of Rogue Duelist's decks trained alone, with no deck of the pool and nothing
  held, play them better than the batch, which trained them beside the pool's decks, at the
  same games a list?

## Why

- **The pool's decks take much of the batch.** Its 546 old decks have 43% of the seats, and a
  list of theirs meets one of them in 57% of its games, mirrors aside. Their cards are not
  their game's.
- **The batch holds them.** At each decision in a duel between two of the pool's decks, the
  divergence of the network's answers from batch seven's, or from `seventy-one-champions'` in a
  duel between two of the seventy-one, is added to PPO's loss. Its answers there come from the
  same weights their lists learn with.
- **The games a list are not what differs.** The batch is as long as it is (6,660 updates) for
  each of its lists to play some 18,600 games, about what batch seven gave its new decks. What
  the pool's decks and their hold do to their lists' learning is not measured.
- **The closest evidence does not answer it.** In the expanded pool's batch played again in two
  arms, the arm that held the old decks by distillation had its new decks gain +9.2 points
  against +8.9 without, not told apart; but it also gave them 27% more games, on decks of the
  pool's own cards ([The expanded pool](2026-11-02-expanded-pool.md)).
- **The next batch leaves the pool's decks out**, as agreed on 2026-12-11 (the batch's record,
  What follows). This tells whether that costs their decks anything.

## Design

- **Decks**: the batch's 213 lists (`runs/rogue-duelist/batch-one.decks`, their lists at
  4bd2264) and nothing else. No old decks, none held.
- **Start**: batch seven's network (`runs/expanded-pool/batch-seven-mean/3840.pt`), as the
  batch's.
- **The recipe** is the batch's but for its old decks: PPO at 1e-4, 520 duels an update, each
  against itself, at the settings of `fast`, a checkpoint every 60.
  - 12.28% of the duels are in the mirrors, so that a list plays as many of its games in its
    mirror as in the batch; the rest are between two of their lists.
- **Length**: 3,780 updates.
  - A list plays some 18,460 games, against 18,570 in the batch (0.6% fewer), some 1,130 of
    them mirror duels against the batch's 1,141.
  - It meets another list of theirs in some 16,200 games, against some 7,100 in the batch.
- **Built**: `experiments/commands/rogue-duelist-batch.sh` with `OURS=0` trains their lists
  alone; `pool-batch.sh` gains the switch that leaves the seventy-one out of the old decks
  (`SEVENTY_ONE=0`), which the next batch needs too.
- **The measures** are the batch's, on the same deals (`BESIDE`, the batch's directory):
  - *against their AI*: the twin's network at 3,780 updates, the mean of its last six
    checkpoints, on the deals the batch's network and batch seven played. Batch seven's games
    are the batch's, not played again.
  - *against batch seven*: on the batch's learning suite, the twin at 3,780 updates. Batch
    seven's own games at the start are the batch's.

## Readings

`tools/rogue_duelist_report.py` with `--against`, fixed on 2026-12-11 before anything was
built:

1. *Against their AI*: the twin's share of the games won against their AI, draws as half, less
   the batch's on the same deals.
   - Each deck their game fields is taken as ours, with its games against all of theirs.
   - Those decks count alike, and the standard error is over them.
   - Over zero by two standard errors, the twin **plays better**; under zero by two, it **plays
     worse**; otherwise **not told apart**.
2. *Against batch seven*: the twin's share against batch seven at 3,780 updates, less the
   batch's at 6,660, the deals paired, with the same marks.

Which of the two is offered to their game, where it gains over batch seven against their AI
(agreed on 2026-12-09):
- the one reading 1 finds better;
- where reading 1 does not tell them apart, the one reading 2 finds better;
- where neither does, the twin: all its games are of their era's cards, and the batches after
  train their decks alone.

Where the batch plays better by reading 1, the next batch's design is read again before it is
built: leaving the pool's decks out cost their decks something.

Told beside, without a mark: the twin's own readings as the batch's (against their AI over
batch seven; their decks learn against batch seven); the decks that differ most and least
between the two; the games their AI could not finish; the hours.

## Results

Read on 2026-12-12 (`analysis/rogue-duelist/theirs-alone/report.txt`), after 9.9 hours of
updates, against the batch's 17.3 at the same games a list:

1. *Against their AI*: the twin is ahead of the batch, +0.58 ± 0.27 points on the 141 decks
   their game fields, the decks alike: 57.8% won against 57.2%. By the marks fixed before it
   ran, it **plays better**.
2. *Against batch seven*: the twin at 3,780 updates is ahead of the batch at 6,660, +0.70 ±
   0.24 points, the deals paired. By the same marks, it **plays better**.

Both lie between two and three standard errors (2.2 and 2.9), which from 2026-12-12 is written
**to confirm** ([Margins and repeated looks](METHODOLOGY.md#margins-and-repeated-looks)).
Nothing rests on them alone: the twin is offered whichever way they fall, and the batch is
ahead by neither.

Told beside:
- The twin's own readings, as the batch's: against their AI, +5.6 ± 0.5 points over batch
  seven (57.8% against 52.2%, and 61.6% against 56.3% where our side began); against batch
  seven, their decks learn, +4.9 ± 0.3 points at 3,780 updates.
- Their AI finished every game.
- The two lists that name a card, never trained, against their AI: `rd-0032` 73.8% (the
  batch's network 77.0%, batch seven 70.9%), `rd-0083` 27.0% (25.5%, 19.9%).
- Against their AI, over the batch, most: `rd-0085` +13.5, `rd-0072` +6.7, `rd-0213` +6.7;
  least: `rd-0022` −9.9, `rd-0086` −8.2, `rd-0038` −6.0.
- Read afterwards, beside their AI's own play on the same deals (the batch's games of their AI
  against itself): the twin +6.2 ± 0.8 points, the batch +5.6 ± 0.8, batch seven +0.7 ± 0.9.
  Of the four decks the batch plays worse than their AI against the 141, the twin still plays
  three worse than their AI by two errors: `rd-0100` −24.1 ± 2.9, `rd-0015` −14.9 ± 3.2 and
  `rd-0035` −11.3 ± 3.1, the twin less the batch there −2.8 ± 2.6, +6.4 ± 2.5 and
  +5.7 ± 2.7; `rd-0205` −5.3 ± 2.8. More than twice the games against their other lists did
  not close the gap with their AI's play of those decks.

## Conclusion

The twin is offered to their game: `runs/rogue-duelist/theirs-alone-mean/3780.pt`, the mean of
its last six checkpoints. Leaving the pool's decks and their hold out cost their decks nothing
measurable, and the batches after train their decks alone, as agreed on 2026-12-11; the next
starts from the twin. Trained alone, their decks took 57% of the batch's hours.

## Next step

Built and tried on 2026-12-11 on the processor: two updates of eight duels of their lists
alone, then the measure, their AI and the report on two decks, and the same again beside the
first on its deals, which played the same games. None follows in this record: the next batch,
from the twin, at the next fetch of their lists, has a record of its own when it is designed.

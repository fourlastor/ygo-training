# Card identities beside the batches

**Status:** COMPLETED (both steps read by 2026-11-04; given a record of its own on
2026-11-17)

**Proposed:** 2026-11-03

**Activated:** 2026-11-03, beside [The expanded pool](2026-11-02-expanded-pool.md),
whose record held it until 2026-11-17. **Its steps and readings were fixed before
anything was played.**

**Last updated:** 2026-11-17 (moved here word for word from the expanded pool's record,
which held it until then)

## Card identities, beside the batches (fixed on 2026-11-03, before anything was played)

What a deck learns in a batch is bound to its cards' identity keys, read by the trunk,
more than written into them. On a probe of the first batch test's twelve Decks against
twelve old decks, 1,152 games an arm, putting the 318 new cards' identity rows back to
their untrained values cost 0.4 ± 1.0 of a 10.1-point gain, and drawing them afresh 6.3
± 1.3 and 6.7 ± 1.3 points on two draws; training moved a row by about 1.1 against a key
of about 6.9. A card the network never trained on keeps its random key. Two steps beside
the batches, each read on its own:

1. *What an unseen card's key costs at play*, on this machine's CPU, with no training.
   The test's network (`runs/expanded-pool/first-batch-mean/4320.pt`, the first batch's
   start), its identity rows that no update moved rewritten (`tools/identity_keys.py`):
   blank, the mean of the rows training moved, or drawn afresh on two seeds; a row
   training moved, and row 0, the code of a card the seat cannot see, is never touched.
   In the twelve Decks the first batch holds out, 58% of the copies have such a low row
   and 26% both halves. Each arm plays those Decks against the network as it is at each of
   the 83 old decks, 8 deals from both seats from deal 60,000, 15,936 games, and the
   network as it is plays them against each arm (`experiments/commands/identity-keys.sh`).
   A random key is read as the mean of three draws, the network itself and the two drawn
   afresh, the deals paired.
   1. *Blank keys, playing unseen cards*: blank less the random keys, at the held-out
      Decks: **help** when at least +1.0 point by two standard errors, **hurt** when at
      most −1.0 point by two standard errors, otherwise **not decided**.
   2. *Blank keys, facing unseen cards*: the same, the arm at the old decks against the
      held-out Decks.

   Told beside them, without a mark: the mean keys by the same rule, the three random
   draws, what a key's luck is worth, and the held-out Decks one by one. If blank keys
   help, a new card starts from a blank key in step 2, and a network seated against decks
   it never met plays with blank keys; if they hurt, random keys stay.
2. *Identity rows that learn faster* (design and readings fixed on 2026-11-03, before
   anything was built). The first batch as it runs is the control. The fast arm is the same
   batch, from the same network on the same decks, weights and seed, with the two identity
   tables at ten times the learning rate in an optimizer group of their own
   (`--identity-learning-rate-scale 10`), queued after the first batch on the CUDA machine
   and played to 4,020 updates, some 40,000 games a new deck and some 10 hours
   (`experiments/commands/pool-batch-one-fast.sh`). Both are read at 4,020 updates against
   the same frozen start on the same games, deals paired (`tools/pool_batch_compare.py`).
   Each is one run, and what a run's own luck is worth is not in the errors.
   1. *It learns faster*: the fast arm's gain less the first batch's: **faster** when at
      least +1.0 point by two standard errors, **not faster** when at most +0.3 points by
      two standard errors, otherwise **not decided**.
   2. *The old decks are no worse*: the fast arm's head-to-head share on the old decks'
      pairings less the first batch's: **no worse** when at least −1.0 point by two
      standard errors, **worse** when at most −1.0 point by two standard errors, otherwise
      **not decided**.

   Told beside them, without a mark: both arms' mirrors against their champions at 4,020
   updates, the first batch's measured there for this, the held-out Decks, and where what is
   learnt lives. If it learns faster and the old decks are no worse, the fast arm goes on to
   8,040 updates as the first batch's network and the batches after take the faster tables;
   otherwise it stops at 4,020 and the second batch starts from the first.

## Card identities, step 1: results (read on 2026-11-03)

The arms played 15,936 games each on this machine's processor, 1 hour 52 minutes in all
(`analysis/identity-keys/report.txt`). With random keys the held-out Decks win 13.4%
against the old decks.

1. *Blank keys, playing unseen cards*: **not decided**, +0.8 ± 0.2 points against the
   random keys: more than nothing, not shown to reach a point.
2. *Blank keys, facing unseen cards*: **not decided**, +0.4 ± 0.1 points: under a point
   by two standard errors, though the reading has no verdict for that.

Beside them:

- The mean keys: +0.5 ± 0.2 playing, +0.3 ± 0.1 facing, both not decided.
- What a key's luck is worth: playing, the three random draws win 14.0% (the network's
  own keys), 13.2% and 13.0%, up to 1.0 point apart, some 0.5 points a draw beyond what
  their games tell; facing, 86.0%, 86.0% and 85.9%, nothing. With that luck in the
  error, blank keys playing are +0.8 ± 0.4. Against the keys the network has, blank
  keys are +0.2 ± 0.2 playing and +0.4 ± 0.2 facing.
- Deck by deck, a key's luck is worth several points. `game-0072` wins 9.8% with the
  network's own keys, 9.6% blank and 9.9% with the mean, but 5.4% and 5.6% with the two
  drawn afresh; `game-0076` wins 34.2% with its own keys, 28.7% and 31.8% drawn afresh
  and 28.2% blank. Blank keys gain most at `game-0066`, +4.1, and lose most at
  `game-0076`, −3.4.

Blank keys do not help by either reading, so nothing changes: a new card starts from a
random key in step 2, as in the first batch, and a network seated against decks it
never met plays with the keys it has.

## Card identities, step 2: results (read on 2026-11-04)

The fast arm took 10.1 hours to 4,020 updates on the CUDA machine
(`analysis/expanded-pool/batch-one-fast/compare.txt`), and the first batch was measured
at the same point for it (`analysis/expanded-pool/batch-one-4020/`). Its measure stopped
once, four measures at once running out of the card's memory; the one that failed was
played again alone, as the batch script now does (`db4f9130`).

1. *It learns faster*: **not decided**, +0.6 ± 0.1 points: +8.0 against +7.4 over the
   frozen network.
2. *The old decks are no worse*: **not decided**, −0.8 ± 0.2 points head to head: 48.4%
   against 49.2%.

Beside them:

- The mirrors against their champions: 42.4% against the first batch's 44.9% at 4,020
  updates, twenty-two decks under 45% by two standard errors against ten.
- The twelve held out, trained on nothing: +0.8 ± 0.2 points more than the first
  batch's, +1.1 against +0.3 from 13.5%.
- The new decks against the thirteen decks' pilots: 28.7% against 27.9%.
- Where what is learnt lives, on this machine's processor: each network at the fifty new
  decks against the start at each old deck, 8,300 games an arm, the deals paired
  (`experiments/commands/identity-rows.sh`, `analysis/identity-rows/report.txt`). The
  batch met first 715 rows of the low table and 268 of the high, rows the start had
  untrained. The first batch moved them 1.0 against keys of 6.9: putting them back to
  their untrained values costs 0.9 ± 0.3 points of its +6.1 ± 0.4 there, 15%, and
  drawing them afresh 3.9 ± 0.4, 64%. The fast arm moved them 5.4 and 5.0: putting them
  back costs 3.7 ± 0.4 of its +7.6 ± 0.4, 48%, and drawing them afresh 5.1 ± 0.4, 67%.
  The rows of the cards trained before the batch moved 0.65 in the first batch and 4.1
  to 4.2 in the fast arm, against keys of 7.0 to 7.5; the rest of the network moved as
  far in both, 62 and 60 against 639.

Neither reading is met, so the fast arm stops at 4,020 and the identity tables keep the
network's learning rate; the two arms of the batch again take them so, as
`pool-replay.sh` read at `quarter`'s start. At the network's rate most of what a batch
learns of its new cards lies outside their rows, bound to their random keys; at ten
times it half lies in them, and the old cards' keys move six times as far, which the
mirrors' fall fits but does not show.

## Closed (2026-11-17)

Both steps were read by 2026-11-04. A card the network never trained on keeps its random key: blank keys were not decided, +0.8 ± 0.2 points playing such cards and +0.4 ± 0.1 facing them. The identity tables keep the network's rate: ten times it was not decided on the new decks (+0.6 ± 0.1 points) nor on the old (−0.8 ± 0.2), and at ten times half of what a batch learns of its new cards lies in their rows, against 15% at the network's rate. Closed on 2026-11-17, when the experiments made beside the expanded pool were given records of their own.

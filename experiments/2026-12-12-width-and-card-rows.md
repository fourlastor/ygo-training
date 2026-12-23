# Width and a card's row, from nothing: two by two

**Status:** COMPLETED

**Proposed:** 2026-12-12, and agreed the same day, as the first of gen 3's changes of the
network read from nothing ([gen 3's candidates](../docs/gen-3-candidates.md), 2 and 15): on
the development machine's card, beside [the run from nothing](2026-12-11-from-nothing-tournament-lists.md),
whose seed B it extends, while its seed A runs on the CUDA machine.

**Last updated:** 2026-12-23 (the 16M cells ruled out, agreed, and the record closed);
2026-12-18 (`rows` at 16,000: −0.59 points from the entropy arm, ± 0.75
with the error of one run against one, not told apart: gen 3 takes a row each, as agreed);
2026-12-17 (`rows` at 8,000: not told apart; agreed, a row each is gen 3's
where it is not told apart at 16,000, the halves kept only where it costs); 2026-12-16 (before
`rows` ran: read alone with the error of one run against
one, agreed once [the past selves' arm](2026-12-15-past-selves-first-choice.md) was read at 4,000
updates); 2026-12-16 (`rows` released, on the recipe gen 3 takes, the entropy bonus at
0.03, against the entropy arm; the 16M cells still held); 2026-12-15 (held again until the recipe
from nothing is settled); 2026-12-12 (designed and built before any arm runs, its arms held the
same day)

**Held (agreed on 2026-12-12):** no arm begins until
[the pass lever from nothing](2026-12-12-pass-lever-from-nothing.md) and seed B's network
search have read, as seed A of the run from nothing waits for them. **Held again (agreed on
2026-12-15):** no arm begins until the recipe from nothing is settled, its dials of sureness
first ([the long run](2026-12-13-both-dials-long-run.md)), so that a change of the network is
read on the recipe it would join rather than on seed B's.

**Released for `rows` (agreed on 2026-12-16):** the long run settled the dials, gen 3's runs from
nothing taking the entropy bonus at 0.03 alone ([the long run](2026-12-13-both-dials-long-run.md)).
`rows` runs on that recipe, and its first cell, 7M of two halves on it, is the entropy arm of
[the dials](2026-12-12-sureness-dials-from-nothing.md), from seed B's network and seeds, already
made to 16,000 updates and measured at every point. On the development machine, after
[the past selves' arm](2026-12-15-past-selves-first-choice.md), at its points of 500 to 16,000
updates (`experiments/commands/from-nothing-arms.sh` with `ENTROPY=0.03`, its folders
`arms-entropy-0.03`). The 16M cells stay held: two to three days each of that card, and the
attention block's shape ([its screen](2026-12-16-attention-block-screen.md)) changes what a
wider network would widen.

- **Read alone, before the 16M cells:** `rows` less the entropy arm at every point, its answers
  at their first choice, paired on the same deals, each suite alike, by the usual marks with the
  error of one run against one (below); the verdict at 16,000; its answers drawn at 4,000, 8,000
  and 16,000 beside, without a verdict.
- **One run against one.** The spread of seeds (reading 2) is known to 4,000 updates: seed A's
  first 4,000 on seed B's recipe, the plain arm of [a second seed](2026-12-13-dials-second-seed.md),
  stand −0.29 ± 0.29, −0.61 ± 0.30, +0.51 ± 0.31 and +1.37 ± 0.30 points from seed B at 500 to
  4,000 updates; past 4,000, nothing. One start does not narrow it: two runs of one recipe from
  seed B's network and seeds, apart only by the cards they ran on
  ([the past selves' arm](2026-12-15-past-selves-first-choice.md) to 2,000 updates), stood
  −0.72 ± 0.28, −0.02 ± 0.30 and +0.84 ± 0.31 points apart at 500 to 2,000. Over the seven, one
  run less one carries some 0.74 points of error each suite alike, its games' with the spread of
  runs, and `rows` read alone pays or costs only beyond twice that, some 1.5 points (agreed on
  2026-12-16). An effect told apart is confirmed by a second seed (seed 2020) before gen 3's
  recipe takes it, as designed.

**The 16M cells ruled out (agreed on 2026-12-23):** `16m` and `16m-rows` are not run, and gen 3
stays at 7M from nothing, its champions with it.

- **Nothing read at this scale would pay for it.** Champions of 16M were not told apart from
  those of 7M (+0.24 ± 0.22 points, [2026-11-25](2026-11-25-wide-champions.md)), and a student
  of 16M carried the search's corrections no further into new games (+0.15 ± 0.91,
  [2026-12-22](2026-12-22-search-imitation-16m.md)).
- **Its cost is certain.** A pass some tenth longer, so a day in ten, before its games, which
  answer more slowly too; and a checkpoint of 183 MB against 85, with halves.
- **A wider network comes back only with a reason of its own,** as a student of many champions
  is: gen 2's kept 0.78 of 256 champions' gains at 16M and 0.85 at 37M
  ([2026-11-17](2026-11-17-champions-distilled.md)). It would then likely be 37M, as gen 2's
  was, not 16M.

The questions:
- Does a network from nothing gain more for its duels at 16M than at 7M?
- Does it gain more for them when each card's identity is a row of its own, rather than
  two halves shared by the bits of the card's passcode?
- Do the two add up?

## Why

- **Width was settled on batch seven's line.** Champions twice as wide were not told apart
  from those at the network's width (+0.24 ± 0.22 points at 960 updates,
  [wide champions](2026-11-25-wide-champions.md)), but they began from a copy that had
  made the network sure of its answers. Gen 3 starts from nothing, and that verdict is to
  be read again there (gen 3's list, *Settled on batch seven's line, to test again from
  nothing*).
- **A card's identity is shared by the bits of its passcode.** It is two rows side by
  side, of the low and the high 16 bits: two tables of 65,536 rows, 6.29M of the 7M's
  7.24M weights. 94% of the pool's cards share their high row with other cards of the
  pool, so what one card learns there moves the others. A row each is a row for each of
  the databases' 14,759 cards and for 0, 1.42M weights at 7M; nothing is shared.
- **One reading for both.** Each arm is a run from nothing, the run from nothing's own
  recipe; the 2×2 reads each change on two runs against two.

## Design

- **Four cells.** The widths of 7M (identity 96, trunk 192) and 16M (192 and 384, the
  index's [16M](../EXPERIMENT_LOG.md#names)), each with a card's identity of two halves or
  a row of its own. The names are the widths': with a row each the 7M holds 2.37M
  weights and the 16M 5.98M (7.24M and 15.73M with halves).

  | | Two halves | A row each |
  | --- | --- | --- |
  | 7M | seed B of the run from nothing | `rows` |
  | 16M | `16m` | `16m-rows` |

- **Seed B is the first cell.** Its first 16,000 updates of the learner are the run from
  nothing's seed B, already made by its recipe. Seed A's first 16,000, on the CUDA machine,
  are a second run of that cell.
- **Every arm is seed B's run but for its network.** The lists, the recipe (self-play, a
  fifth of the duels against past selves, PPO at 1e-4, 520 duels an update, a ring of
  four), seed 2016 (the network it begins from, `train --init-seed`; the runs' training
  seeds 2016 to 2019), 16,000 updates of the learner (8.3 million duels).
- **A row each begins as the two halves.** Each card's row is its two halves side by
  side, drawn as the network of halves draws them, and every other weight is drawn after
  them as before. Under one seed the two networks are one function at their start:
  `rows` begins as seed B's network, `16m-rows` as `16m`'s
  (`tests/test_identity_rows.py`). Only the sharing differs. The 16M arms begin from
  networks of their own.
- **The cards a row is kept for.** Those of the databases the engine reads when the run
  begins, the lists' among them, and 0, a card the seat cannot see. A run that goes on
  keeps its checkpoint's. A code without a row reads zeros, which never learn; no duel of
  the run shows one.
- **Format 17.** A network of a row each is written in checkpoint format 17, its cards in
  its state. Only a network built the same loads it; `evaluate-suite`, a held opponent
  and a past self are built from it. It is not exported (`tools/export_checkpoint.py`).

## Readings

At each point, 500, 1,000, 2,000, 4,000, 8,000 and 16,000 updates of the learner, each
arm's checkpoint is measured as seed B's is: the run from nothing's readings 1 and 2, on
the same deals, with its marks and their confirmation, every rate in Elo beside its points,
its error by the slope. Its exploiters are made as seed B's, at its confirmed marks and at
16,000, on the same six pairings.

1. **Against batch seven**, in Elo, at 16,000 updates, the deals paired; beside it, every
   point.
   - Width: the mean of `16m` and `16m-rows` less that of seed B and `rows`.
   - A card's row: the mean of `rows` and `16m-rows` less that of seed B and `16m`.
   - Their interaction: `16m-rows` less `16m`, less `rows` less seed B.
2. **The spread of seeds.** Each cell is a single run, and a game's error does not cover
   how a run varies with its seed. Seed A less seed B at the same point, the deals paired,
   gives that spread: its square less its games' variance, halved (at least 0), is a run's
   variance, σ². A main effect carries σ² beside its games' variance, the interaction
   4σ².
3. **Verdicts**, of each effect at 16,000, its error from its games and σ² together:
   three standard errors or more, more or less; between two and three, *to confirm*; under
   two, not told apart. σ² rests on two seeds: an effect told apart is confirmed by a
   second seed of the arms it compares (seed 2020, training seeds 2020 to 2023) before
   gen 3's recipe takes it.
4. **Beside, without a verdict**: the same effects against gen 2's student, its champions
   and the pilots; the marks each arm reaches and when; each arm's exploitability at
   16,000.
5. **What each costs**: an arm's learner updates an hour, alone and with another arm's
   ring beside it on the card (its runs' metrics), and the card's memory.
- *Not told apart*, gen 3 keeps 7M, and takes a row each (agreed on 2026-12-17, when `rows`
  stood within a point of the entropy arm to 8,000): a network a third the size (2.37M weights
  against 7.24M), each card an identity of its own rather than halves shared by the bits of
  other passcodes. The two halves stay only where `rows` costs at 16,000, under the entropy arm
  by twice the error of one run against one or more (between twice and three times, confirmed
  by a second seed). A gain told apart is confirmed by a second seed before it is claimed, not
  before gen 3 takes the row. 16M stays an option (ruled out on 2026-12-23, above). Taken, a row
  each is exported as the halves are (`tools/export_checkpoint.py` refuses format 17 as built).
- *16M told apart*: per duel. Its hours are read beside it (5), and the decision weighs
  them.

### `rows` at 16,000 (read on 2026-12-18)

`rows` less the entropy arm, its answers at their first choice, pairing by pairing on the
same deals, in points of winning chance, ± the games' standard error
(`analysis/gen-3/from-nothing/arms_play.py rows`):

| Updates | Pilots | Batch seven | Student | Champions | Lists | Each suite alike |
|---|---|---|---|---|---|---|
| 500 | −0.97 ± 0.77 | +0.00 ± 0.66 | +0.28 ± 0.64 | −0.41 ± 0.63 | +0.40 ± 0.47 | −0.14 ± 0.29 |
| 1,000 | +1.12 ± 0.74 | −0.39 ± 0.67 | +0.26 ± 0.69 | −0.02 ± 0.63 | −0.74 ± 0.51 | +0.05 ± 0.29 |
| 2,000 | +0.74 ± 0.78 | +0.15 ± 0.71 | +0.06 ± 0.71 | −0.76 ± 0.76 | +1.54 ± 0.53 | +0.35 ± 0.32 |
| 4,000 | +0.91 ± 0.77 | −0.95 ± 0.73 | −1.64 ± 0.71 | +1.36 ± 0.75 | −0.36 ± 0.53 | −0.14 ± 0.31 |
| 8,000 | −0.87 ± 0.76 | −0.76 ± 0.70 | −0.99 ± 0.73 | −0.80 ± 0.77 | −0.06 ± 0.52 | −0.70 ± 0.31 |
| 16,000 | −0.15 ± 0.68 | −0.87 ± 0.74 | −0.80 ± 0.73 | −1.47 ± 0.80 | +0.36 ± 0.52 | −0.59 ± 0.31 |

- **Verdict: not told apart.** With the spread of runs, each suite alike carries ± 0.74 to
  0.75 at every point: −0.59 ± 0.75 at 16,000, within its error at every point. The halves
  would have stayed only at some −1.5 or below; so gen 3 takes a row each, as agreed on
  2026-12-17. No gain is claimed, and none needs a second seed before it is taken.
- **Against batch seven** at 16,000: `rows` 43.4% ± 1.2 (−46 ± 9 Elo), the entropy arm
  44.3% ± 1.2 (−40 ± 9). Their marks are the same: the pilots reached at 2,000 and passed at
  4,000; neither has reached gen 1 nor gen 2's student or champions.
- **Drawn answers, beside, without a verdict:** +0.06 ± 0.37 at 4,000, +1.05 ± 0.39 at
  8,000 and +0.71 ± 0.38 at 16,000, each suite alike (± 0.78 with the spread of runs).
- **Exploitability** was measured for neither arm: their exploiters were not made.
- **What it costs:** nothing told. Over each ring's 16,000 updates, an update took 18.8 s
  on average against the entropy arm's 18.3, of which play 9.8 s against 9.4 (74,322
  decisions an update against 72,958), the learner's pass 4.0 s in both and the ring's wait
  1.4 against 1.5; the card's memory at its peak 0.86 GB against 0.81. A third of the
  weights (2.37M against 7.24M) buys no speed: the two differ only in the identity's table,
  a lookup either way.
- Taken, a row each needs the exporter extended to format 17 before a client seats it.

## What it costs

- **16M's passes are three times 7M's.** A probe of the recipe at 16M on the development
  card, beside seed B's ring: passes of 11 to 16 seconds, against 4.8 for each of seed B's
  runs; at most 1.2 GB of the card allocated a run, against 0.8 for seed B's (the queue's
  expandable segments keep a run's cache near it: the probe's own, without them, held
  2.7 GB at its first update). A ring of four is bound by its passes: some 220 to 330
  updates of the learner an hour, its 16,000 in two to three days of the card. The probe ran
  beside a ring at work. In the search imitation at 16M
  ([2026-12-22](2026-12-22-search-imitation-16m.md)), two students at once and nothing else on the
  card, a pass took 5.3 seconds against the 7M students' 4.7, so these hours are likely too
  many. They were not taken again, the 16M cells being ruled out.
- **`rows`** runs at seed B's pace, some 850 updates an hour alone, under a day.
- **Two rings at once.** `16m` and `rows` together, through one MPS server, the second
  begun three minutes after the first, so that their first updates, which ready each
  run's kernels and cache, do not fall together.
  `16m-rows` after them.
- **The measures** as seed B's at six points, an arm; 16M's games answer more slowly.
- About a week of the development card in all, within seed A's run.

## Built

- One row per card: `model.CardRowEmbedding`, `PolicyValueNet(identity_codes=...)`,
  `train --card-rows cards`, the databases' cards (`card_rows.database_codes`).
- Checkpoint format 17 (`checkpoints.ROWS_FORMAT`): its cards in its state
  (`card_identity.codes`), the metadata's `card_rows`; `checkpoints.load` refuses a network
  built otherwise; `load_inference_model`, `evaluate-suite` and a run that goes on build
  from it.
- `experiments/commands/from-nothing.sh`: `NETWORK`, the options of `train` that make
  another network than 7M.
- `experiments/commands/from-nothing-arms.sh`: the arms, their runs together on the card
  through one MPS server, their other parts in turn, their folders under
  `runs/gen-3/from-nothing/arms` and `analysis/gen-3/from-nothing/arms`.
- Tests: `tests/test_identity_rows.py`.

## Conclusion

Gen 3 gives each card's identity a row of its own: not told apart from the two halves at any
point to 16,000 updates, at the same cost, with a third of the weights. Whether a network from
nothing gains more for its duels at 16M than at 7M was not read, nor whether the two add up, and
at this scale neither is to be: the width has a certain cost and nothing read so far that it
would buy. Gen 3 stays at 7M, and a wider network waits for a reason of its own, as a student of
many champions is.

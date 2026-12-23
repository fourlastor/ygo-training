# Attention with the critic that sees the hidden cards, beside the changes gen 3 takes

**Status:** COMPLETED

**Proposed and agreed:** 2026-12-21; once its cost was read, `taken-sighted` on the development
machine and `taken` on the CUDA machine. Noted in gen 3's candidates on 2026-12-20 (item 1), where it waited for
[the search-taught start](2026-12-19-search-taught-start.md), read on 2026-12-21: it does not pay.

**Last updated:** 2026-12-23 (read: not told apart at 16,000 updates, neither is taken);
2026-12-21 (agreed; the critic built for a ring and duels in flight, tried; its
cost read on the card, 2.37 times `taken`'s an update; run as designed, an arm on each machine)

The question: on gen 3's recipe with the changes it takes (the kept view, a row each, an
answer's members and effects), does a network whose cards attend, trained with a critic that
sees the hidden cards, play better at 16,000 updates than the same network without either?

## Why

- **Each was read where the other's gain could not show.** Offline, the hidden cards add
  +0.044 of r² at 300,000 duels to a value whose cards attend, 0.013 to one mean, and nothing
  to one mean on as little data as the critic of 2026-10-22 was taught on
  ([the value's cap](2026-12-15-value-cap-offline.md)). That critic, on one mean, was not told
  apart (+0.1 ± 0.2 points, [2026-10-22](2026-10-22-privileged-critic.md)); attention, without
  it, was not told apart either (−0.46 ± 0.75 at 16,000 updates against the entropy arm, its
  value explaining +0.001 to +0.004 more of the duels' results in training from 4,000 updates
  on, less than half the offline gain; [2026-12-16](2026-12-16-attention-from-nothing.md)).
- **The critic is the policy's own network in shape** (`ygo_training/critic.py`: a reader of the
  seat's view and one of the whole duel, each a copy of the policy's network), so on a network
  whose cards attend, its readers attend too.
- **The kept view adds a reason.** Its arm makes little yet of what it keeps (its first choice
  another at 2.3% where the kept identities are hidden,
  [2026-12-17](2026-12-17-kept-cards-and-belief-head.md)): one card among up to 160 in a mean,
  which cards that attend may read better.

## Built (2026-12-21)

Found writing this record: the configuration refused a critic in a ring (a ring handed on the
network alone) and with duels in flight (the critic read an update's games played to their end),
and the recipe's runs are a ring of four with 1,040 duels in flight. Both now go with it.

- **With duels in flight** a duel is handed over whole once it ends, as before; its decisions are
  now kept whole beside until then (`pool.Stream` with `whole`, and the next `critic_deck` cards
  of each Deck), so that the critic values and is taught a streamed update's duels as it does
  an update's games played to their end. With a critic and without, the duels are the same
  (`tests/test_critic.py`). A run that can keep duels in flight keeps them with a critic too,
  where it names no number of its own (`train --duels-in-flight`).
- **In a ring** the critic and its optimizer are handed on with the network after each run's
  pass, as the head that guesses the hidden cards is (`PpoTrainer._beside_ring`), and kept
  beside each checkpoint as before. A run tells the critic's values before its turn, by the
  critic as it last handed it on, as its duels were played by the network as it last handed it
  on; it teaches the learner's critic in its turn, taken from the pass before. A ring launched
  again (`--continue --ring-learner`, as `experiments/commands/ring.sh` goes on) begins every
  run from the learner's critic, kept beside its checkpoint. Tried on a ring of two with duels in
  flight, launched and launched again: every pass took the critic the pass before it left, and
  the learner's critic made the steps of every pass of both launches, both runs'
  (`tests/test_critic.py`).
- **The arms** `taken` and `taken-sighted` in `experiments/commands/from-nothing-arms.sh`.
- **Its cost read on the card** before the arms run: both arms 30 updates a run of a ring from
  nothing on the recipe, the first five of each run dropped, as attention's was. The critic
  reads every decision of an update through two networks of the policy's shape without a
  gradient, and is taught at its positions through both; attention's pass took 1.45 to 1.50
  times the plain one's. Should `taken-sighted` take more than twice `taken`'s time an update,
  the design comes back for a decision before anything runs.
- **Read on 2026-12-21** on the development machine's card, by night on its 24 cores
  (`runs/gen-3/from-nothing/sighted-timing`): `taken` 17.39 seconds an update a run, its pass
  4.05; `taken-sighted` 41.24, **2.37 times**, its pass 9.05 (its cards attending, and the card
  shared with the other runs' critic), the critic's values and teaching 8.26, its wait for its
  turn 11.02, over games as long (84,714 decisions an update against 83,178; 121,754 over its
  first ten, its play from nothing longer at first). The card was busy 96% of the time against
  71%, 7.5 GB of it against 4.6; the machine's memory at most 98 GB, each of the ring's runs
  some 20 GB against 12. At these paces 4,000 updates a run take `taken` some 19 hours and
  `taken-sighted` some 46. Past twice `taken`'s time, the design came back for a decision:
  decided on 2026-12-21, as designed, an arm on each machine (below).

## The arms

Each from seed B's network on gen 3's recipe (the entropy bonus at 0.03), everything else the
entropy arm's, 16,000 updates of the learner in a ring of four, measured as the arms are
(`experiments/commands/from-nothing-arms.sh`, `ENTROPY=0.03`):

- **`taken`**: the changes gen 3 takes together, `--seat-view kept --card-rows cards
  --member-values levels --effect-index kinds` (format 20). Each was read alone against the
  entropy arm; this is also the run of them together that the kept view's record proposed
  before gen 3's long run, here run first as the control.
- **`taken-sighted`**: the same with the cards attending (`--board-representation
  attended-mean`) and the critic (`--critic --critic-deck 5`: the next five cards of each Deck,
  as the offline cap's whole view and the critic of 2026-10-22; its 8 positions and its rate of
  3e-4 by default).

`taken-sighted` on the development machine, whose card it keeps busy 96% of the time, and `taken`
on the CUDA machine, decided once the cost was read; each measured where it runs.

## Readings, fixed before it runs

1. **The verdict**: `taken-sighted` less `taken` at 16,000 at its first choice, each suite alike,
   with the spread of runs, one run against one: over or under beyond twice the error, some 1.5
   points, confirmed beyond three times, to be confirmed between; at 500 to 8,000, its course.
2. **The changes gen 3 takes together**, beside, without a verdict: `taken` less the entropy arm
   at 16,000, as reading 1 reads.
3. **The value in training**: the share of the duels' results the value head explains in an
   update's games (`duel_outcome_explained_variance`), each arm's, and the critic's in
   `taken-sighted`, by spans of 500 to 16,000. The offline cap predicts the critic some 0.04
   over the head.
4. **Drawn**, at 4,000, 8,000 and 16,000, beside, without a verdict.
5. **What it costs**: each arm's learner updates an hour.

## What it decides

- **Over `taken`** by twice the error (between twice and three times, confirmed by a second
  seed, seed 2020): gen 3 trains with the pair; then the two read apart, each alone on `taken`,
  designed and agreed then.
- **Not told apart**: neither is taken. The critic stays built for rings and duels in flight,
  the attention block as it is (format 19).
- **Under it**: neither is taken, and the record reads which of the two cost.

Whatever its verdict, `taken` is the run of the changes gen 3 takes together.

## Cost

- The build and its trial; the cost read on a card, some hours of one machine.
- `taken`: as the entropy arm, some 20 hours of the CUDA machine's card, more by the kept view's
  packing; its measures some hours more.
- `taken-sighted`: read before it ran, 2.37 times `taken`'s time an update on the development
  machine, some 46 hours for its 4,000 updates a run (it took 34.5, reading 5); attention alone took 1.45 times the entropy
  arm's time an update on the CUDA machine, its 4,000 updates a run in 28.4 hours.

## Read (2026-12-23)

`taken` made its 4,000 updates a run on the CUDA machine and `taken-sighted` its own on the
development machine, both at e715b1cd, each measured where it ran.

1. **The verdict: not told apart.** At 16,000 updates `taken-sighted` stands +0.75 ± 0.75 points
   from `taken`, each suite alike with the spread of runs. Pairing by pairing on the same deals, in
   points of winning chance, ± the games' standard error alone:

   | Updates | Pilots | Batch seven | Student | Champions | Lists | Each suite alike |
   |---|---|---|---|---|---|---|
   | 500 | +0.35 ± 0.76 | +0.58 ± 0.70 | −0.32 ± 0.67 | +0.51 ± 0.68 | +1.08 ± 0.51 | +0.44 ± 0.30 |
   | 1,000 | +0.13 ± 0.78 | +1.75 ± 0.72 | +3.33 ± 0.75 | +3.07 ± 0.73 | +1.41 ± 0.52 | +1.94 ± 0.32 |
   | 2,000 | +1.17 ± 0.72 | +1.06 ± 0.72 | +2.08 ± 0.71 | +2.14 ± 0.71 | +0.79 ± 0.54 | +1.45 ± 0.31 |
   | 4,000 | −0.93 ± 0.77 | −1.64 ± 0.75 | +0.37 ± 0.67 | −0.32 ± 0.69 | +0.35 ± 0.53 | −0.44 ± 0.31 |
   | 8,000 | −0.87 ± 0.77 | +0.58 ± 0.72 | +0.93 ± 0.76 | +0.43 ± 0.73 | +0.02 ± 0.52 | +0.22 ± 0.32 |
   | 16,000 | +0.95 ± 0.72 | +0.48 ± 0.78 | +0.74 ± 0.78 | +0.52 ± 0.80 | +1.07 ± 0.51 | +0.75 ± 0.33 |

   It led at 1,000 and 2,000 updates, by 2.6 and 1.9 times the error of one run against one, and no
   longer at 4,000. A gain of some two points at 16,000 is not ruled out; one is not seen.
2. **The changes gen 3 takes together: they cost nothing at play and are not seen to gain.** `taken`
   less the entropy arm stands +0.19, −0.40, −0.31, +0.04, +0.16 and **−0.16** ± 0.75 points at 500
   to 16,000 updates, never told apart. At 16,000 `taken` wins 61.8% ± 1.3 against the pilots, 45.3%
   ± 1.2 against batch seven, 41.6% ± 1.2 against gen 2's student, 41.1% ± 1.1 against its champions
   and 62.6% ± 0.5 on the lists. `taken-sighted`: 62.7%, 45.8%, 42.3%, 41.7% and 63.7%. Both reached
   the pilots by 2,000 updates and passed them by 4,000; neither has reached batch seven.
3. **The value in training: the critic explains what the offline cap said it would.** The share of the
   duels' results explained in an update's games, the four runs' mean:

   | The learner's updates | Entropy arm | `taken` | `taken-sighted`, its own head | Its critic |
   |---|---|---|---|---|
   | to 500 | 0.269 | 0.269 | 0.256 | 0.297 |
   | 500 to 1,000 | 0.306 | 0.305 | 0.295 | 0.332 |
   | 1,000 to 2,000 | 0.311 | 0.310 | 0.301 | 0.332 |
   | 2,000 to 4,000 | 0.319 | 0.317 | 0.303 | 0.333 |
   | 4,000 to 8,000 | 0.322 | 0.321 | 0.311 | 0.341 |
   | 8,000 to 16,000 | 0.326 | 0.326 | 0.314 | 0.352 |

   Over the last 8,000 updates the critic stands 0.038 over its own network's head, where some 0.04
   was predicted, and 0.026 over `taken`'s. Its own head stands 0.012 under `taken`'s, each on its
   own network's games.
4. **Drawn, without a verdict:** −0.85, −0.96 and −0.76 ± 0.79 points at 4,000, 8,000 and 16,000,
   each suite alike with the spread of runs: the other way from the first choice, and no more told
   apart.
5. **What it costs.** An update of `taken-sighted` took 31.0 seconds a run over its whole length, 34.5
   hours for its 4,000, some 460 updates of the learner an hour; a plain arm on the same machine
   (`rows`) 18.8 seconds, so 1.65 times; `taken` on the CUDA machine 17.8. The trial's 2.37 times and
   46 hours, over the first 30 updates of a run from nothing, were too high. At its peak a run took
   1.86 GB of the card against 0.79.

## Conclusion

Neither is taken: not told apart from the run without them at 16,000 updates, at 1.65 times the time
an update. The critic does what it was built for: seeing the hidden cards, it explains 0.04 more of
the duels' results than the network's own value. The network taught with it does not play better for
it, as attention's better value did not show at play either
([2026-12-16](2026-12-16-attention-from-nothing.md)). So at this many duels, over 613 lists, what
the network knows of who is winning is not seen to be what holds its play back. The critic stays
built for rings and duels in flight (`train --critic`), the attention block as it is (format 19), and
gen 3 goes on with the changes `taken` carries.

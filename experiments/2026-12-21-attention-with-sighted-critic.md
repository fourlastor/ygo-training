# Attention with the critic that sees the hidden cards, beside the changes gen 3 takes

**Status:** FUTURE

**Proposed and agreed:** 2026-12-21; once its cost was read, `taken-sighted` on the development
machine and `taken` on the CUDA machine. Noted in gen 3's candidates on 2026-12-20 (item 1), where it waited for
[the search-taught start](2026-12-19-search-taught-start.md), read on 2026-12-21: it does not pay.

**Last updated:** 2026-12-21 (agreed; the critic built for a ring and duels in flight, tried; its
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
  machine, some 46 hours for its 4,000 updates a run; attention alone took 1.45 times the entropy
  arm's time an update on the CUDA machine, its 4,000 updates a run in 28.4 hours.

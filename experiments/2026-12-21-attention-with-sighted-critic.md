# Attention with the critic that sees the hidden cards, beside the changes gen 3 takes

**Status:** FUTURE

**Proposed:** 2026-12-21, not agreed. Noted in gen 3's candidates on 2026-12-20 (item 1), where it
waited for [the search-taught start](2026-12-19-search-taught-start.md), read on 2026-12-21: it
does not pay.

**Last updated:** 2026-12-21 (proposed; what has to be built found)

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

## What has to be built first

Found writing this record: the critic does not go with gen 3's recipe as it stands. The
configuration refuses a critic in a ring (a ring hands on the network alone) and with duels in
flight (the critic reads an update's games played to their end), and the recipe's runs are a
ring of four with 1,040 duels in flight.

- **In a ring**, the critic and its optimizer handed on with the network after each run's
  update, as the head that guesses the hidden cards is (`Ring.after`), and kept beside each
  checkpoint as now.
- **With duels in flight**, the critic's value at each transaction of an update, from both
  packings, a duel the update cuts valued at its cut as the value head's is; the critic taught
  at its drawn positions of each seat once their duel ends, those of a duel begun in an earlier
  update kept until then.
- **The arms** in `experiments/commands/from-nothing-arms.sh`: `taken` and `taken-sighted`.
- **Tried** at tiny scale (the critic handed on, a ring continued, a duel cut by an update taught
  once it ends), and **its cost read on a card** before it runs, both arms 30 updates a run of a
  ring from nothing on the recipe, the first five of each run dropped, as attention's was: the
  critic reads every decision of an update through two networks of the policy's shape without a
  gradient, and is taught at its positions through both; attention's pass took 1.45 to 1.50
  times the plain one's. Should `taken-sighted` take more than twice `taken`'s time an update,
  the design comes back for a decision before anything runs.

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

The two at once, one on each machine: the CUDA machine holds one ring of four.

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
- `taken-sighted`: the cost read before it runs decides it; attention alone took 1.45 times the
  entropy arm's time an update on the CUDA machine, its 4,000 updates a run in 28.4 hours.

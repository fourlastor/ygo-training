# The state's cards attending to each other, from nothing

**Status:** COMPLETED

**Proposed:** 2026-12-16, once [the attention block's shape](2026-12-16-attention-block-screen.md)
was read, and agreed the same day: the block as fitted there, built into the network, trained from
nothing on gen 3's recipe to 16,000 updates of the learner and read against the entropy arm, the
state reading the attended cards' mean (the summary token not told apart from it).

**Last updated:** 2026-12-16 (before it runs: its cost read on one card; the error of one run
against one, agreed once [the past selves' arm](2026-12-15-past-selves-first-choice.md) was read
at 4,000 updates); 2026-12-16 (designed and built before it runs); 2026-12-19 (read: not told
apart, the plain mean stays)

The question: does a network trained from nothing play better when its state reads the cards of
the seat's view once each has read the others, as a value read more of a duel's result so offline?

## Why

- **A value read more so, offline.** On seed B's duels, a value alone fitted on the seat's view
  read more of a result when every card of the view attended to every other over two layers of
  four heads, with LayerNorm and residual connections, the state reading their mean: over one
  mean by +0.0122 ± 0.0016 of r² at 80,000 duels and +0.0097 ± 0.0015 at 300,000
  ([the value's cap](2026-12-15-value-cap-offline.md)). No shape screened was over that block at
  300,000; the field's cards alone attending were under it
  ([the screen](2026-12-16-attention-block-screen.md)).
- **A better value need not play better.** In PPO the value is the baseline of the advantages,
  and the policy reads the same state: what the offline fit says is that the block reads more of
  the board. Whether play gains is the question of a run, which reads the block in the network
  that plays, learning from its own duels.
- **The fair test's first half** (docs/gen-3-candidates.md, 1): the cards the seat sees attending
  to each other over two layers or more, with several heads, LayerNorm and residual connections,
  the state reading them pooled. Its second half, the answers attending to those cards and to
  each other, waits for this reading.

## Protocol

- **`attention`**, an arm of `experiments/commands/from-nothing-arms.sh` with `ENTROPY=0.03`:
  gen 3's recipe from nothing, the entropy bonus at 0.03 alone
  ([the long run](2026-12-13-both-dials-long-run.md)), its network's state reading the attended
  cards (`train --board-representation attended-mean`, checkpoint format 19). Every other setting
  is the entropy arm's ([the dials](2026-12-12-sureness-dials-from-nothing.md)).
- **The block** (`model.AttendedCards`): each card of the state, as the plain mean read it,
  brought to 96 numbers; two layers of four heads, each `x + attention(LayerNorm(x))` then
  `x + feedforward(LayerNorm(x))`, 96 to 192 to 96; a LayerNorm; the mean of the cards there are.
  The state's first layer reads it in place of the plain mean of the cards. The answers read the
  state as before, and no card apart. The input is the same.
- **Its size.** The block holds 166,368 parameters; the state's first layer reads 96 numbers in
  place of 172, 14,592 weights fewer. The network is 7,395,531 parameters against 7,243,755,
  1,104,075 against 952,299 beside the card identities' tables.
- **From seed B's network**, seed 2016 (`train --init-seed`), a ring of four, to 16,000 updates
  of the learner, on the CUDA machine. Every other weight is drawn as the entropy arm's network
  draws it, then the block, then the columns of the state's first layer that read it
  (`tests/test_attended_cards.py`). It does not answer as the entropy arm's network at first:
  its state reads another vector from its first decision.
- **Measured as the entropy arm** at 500, 1,000, 2,000, 4,000, 8,000 and 16,000 updates on the
  readings' suites and seed B's deals, its answers drawn at 4,000, 8,000 and 16,000.
- **One run against one.** Its error is its games' and the spread of runs together (agreed on
  2026-12-16, once [the past selves' arm](2026-12-15-past-selves-first-choice.md) was read at
  4,000 updates). Sharing seed B's start does not narrow it: two runs of one recipe from one
  start, apart only by the cards they ran on, stood −0.72 ± 0.28 to +0.84 ± 0.31 points apart
  from 500 to 2,000 updates, as far as seeds A and B (−0.29 ± 0.29 to +1.37 ± 0.30 from 500 to
  4,000), so that one run less one carries some 0.74 points of error each suite alike, twice that
  some 1.5 points. Past 4,000 updates the spread of runs is not known.

## Readings, fixed before it runs

1. **At play**, at its first choice: `attention` less the entropy arm at 16,000 updates, pairing
   by pairing on the same deals, each suite alike, by the usual marks with the error of one run
   against one: over or under beyond twice it, some 1.5 points, confirmed beyond three times, to
   be confirmed between (`analysis/gen-3/from-nothing/arms_play.py attention`); at 500 to 8,000,
   its course.
2. **Drawn**, at 4,000, 8,000 and 16,000: `attention` less the entropy arm, beside, without a
   verdict.
3. **The value in training**: the share of the duels' results the value explains in an update's
   games (`duel_outcome_explained_variance`, the four runs' metrics together), beside the entropy
   arm's over the same updates, by spans of 500 to 16,000. The offline fit predicts it higher.
4. **Beside, without a verdict**: against batch seven, gen 2's student and champions, and the
   pilots; the marks it reaches and when.
5. **What it costs**: its learner updates an hour, and the block's own cost on one card, both
   networks on gen 3's recipe, read before it runs.

## What it decides

- **Over the entropy arm at 16,000** by twice the error of one run against one, some 1.5 points:
  gen 3's network reads its state so, confirmed by a second seed (seed 2020) before gen 3's
  recipe takes it, as a change of the network from nothing is; the fair test's second half, the answers attending to the attended
  cards, is built on it.
- **Not told apart**: what the value read offline does not reach play by 16,000 updates. The
  plain mean stays in gen 3's recipe, the simpler; the block stays built, the base of the fair
  test's second half, which is designed and agreed on its own.
- **Under it**: the plain mean stays, and the second half is designed without the block.

## Cost

The entropy arm's ring made its 4,000 updates a run in 20.3 hours (18.2 seconds an update), its
first 1,000 on the CUDA machine and the other 3,000 on the development machine's card, its
measures after. The block's share was read on the development machine's card before the arm
runs: each network 30 updates a run of its ring from nothing on this recipe, the first five of
each run dropped. The arm took 26.8 seconds an update a run against the plain network's 25.3,
1.06 times. In a ring of four an update waits on the learner's four passes in turn, and the
arm's pass took 6.6 seconds against 5.8 over games 6% shorter (79,700 decisions an update
against 84,900): a decision costs the arm 1.13 times the plain network's time, 1.20 times in
the pass and 1.42 times in play. At the same length of games the arm takes some 1.1 times the
entropy arm's 20.3 hours.

## Built

- `model.AttendedCards` and `model._AttendingLayer`: the attention worked out by its sums, as
  `nn.MultiheadAttention`'s and begun as it begins its weights, the same with a gradient and
  without, deterministic on a card; a state of no card, as a row a call is filled out with,
  reads 0.
- Checkpoint format 19 (`checkpoints.ATTENDED_FORMAT`), the metadata's `board_representation`:
  `checkpoints.load` refuses a network that reads its board otherwise; a held opponent, a past
  self and a run that goes on build theirs from it, and `evaluate-suite` reads the board as the
  first checkpoint's network does where `--board-representation` is not given.
  `tools/export_checkpoint.py` and `tools/widen_checkpoint.py` refuse it.
- `experiments/commands/from-nothing-arms.sh`: the arm `attention`.
- Tried on the development machine's card before it runs, with the cost above: the arm's
  checkpoint is format 19 and reads its board attended, and `evaluate-suite`, naming no board,
  measured it in four games against batch seven and four against itself as a held opponent.

## Read (2026-12-19)

`attention` less the entropy arm, its answers at their first choice, pairing by pairing on the
same deals, in points of winning chance, ± the games' standard error
(`analysis/gen-3/from-nothing/arms_play.py attention`); each suite alike carries ± 0.74 to 0.75
with the spread of runs, the drawn answers ± 0.78 to 0.79:

| Updates | Each suite alike | Drawn, beside |
|---|---|---|
| 500 | +0.49 ± 0.28 | |
| 1,000 | +0.99 ± 0.30 | |
| 2,000 | −0.84 ± 0.32 | |
| 4,000 | −1.46 ± 0.32 | −2.19 ± 0.39 |
| 8,000 | −0.14 ± 0.31 | −0.20 ± 0.38 |
| 16,000 | −0.46 ± 0.31 | +0.64 ± 0.39 |

At 16,000, suite by suite: −1.02 ± 0.68 against the pilots, −0.13 ± 0.76 against batch seven,
−0.99 ± 0.80 against gen 2's student, −1.17 ± 0.72 against its champions and +0.99 ± 0.53 on the
lists.

- **At play (reading 1): not told apart.** −0.46 ± 0.75 at 16,000 with the spread of runs, and
  within twice that error at every point from 500 on; the farthest, −1.46 at 4,000, back to
  −0.14 at 8,000.
- **Drawn (reading 2)**, beside, without a verdict: −2.19 ± 0.78 at 4,000 with the spread of
  runs, then −0.20 ± 0.78 and +0.64 ± 0.79.
- **The value in training (reading 3).** The share of the duels' results the value explains in
  an update's games, the four runs together, against the entropy arm's over the same updates of
  the learner, the difference ± an error from the means of blocks of 400 updates: under it over
  the first 500 (0.249 against 0.269, −0.020 ± 0.029), the same from 500 to 4,000 (each span
  within 0.002 of it, ± 0.002 to 0.003), over it from 4,000 on: 0.325 against 0.322
  (+0.0031 ± 0.0012) to 8,000, 0.328 against 0.324 (+0.0038 ± 0.0014) to 12,000, 0.329 against
  0.328 (+0.0013 ± 0.0008) to 16,000. Higher as the offline fit predicted, from 4,000 updates on
  and by less than half of what a value alone gained offline on seed B's duels (+0.0097 to
  +0.0122 of r²); the network did not play better for it.
- **Beside (reading 4).** Its own measures at 16,000: against batch seven 44.2% ± 1.2
  (−41 ± 8 Elo), the entropy arm's 44.3% ± 1.2 (−40 ± 9); against gen 2's student 41.3% ± 1.1
  against 42.3% ± 1.2, its champions 40.5% ± 1.1 against 41.6% ± 1.2, the pilots 61.7% ± 1.3
  against 62.7% ± 1.3. The pilots reached by 4,000 updates (the entropy arm by 2,000) and passed
  by 4,000, as the entropy arm; neither has reached batch seven, gen 2's student or its
  champions.
- **What it costs (reading 5).** On the CUDA machine its ring made 563 updates of the learner an
  hour, 25.6 seconds an update a run, its 4,000 a run in 28.4 hours. Over the first 1,000 updates
  a run, which the entropy arm also made there, 23.45 seconds an update against 16.16, 1.45
  times: there an update waits on the learner's four passes in turn (4 × 5.86 seconds), and the
  arm's pass took 5.86 seconds against 3.91, 1.50 times, over 71,500 decisions an update against
  69,000, 1.45 times a decision. The development machine's card read 1.06 times an update before
  it ran, where play set the pace, and 1.14 times the pass over the first 30 updates from
  nothing: where the learner sets the pace, the block costs more than that trial said.

## Conclusion

What the value read offline does not reach play by 16,000 updates. The attended cards' value
reads a little more of the duels' results in training from 4,000 updates on, and the network
plays no better for it (−0.46 ± 0.75 points at 16,000), at 1.45 times the time an update on the
CUDA machine. The plain mean stays in gen 3's recipe, the simpler; the block stays built
(`train --board-representation attended-mean`, format 19), the base of the fair test's second
half, the answers attending to the attended cards, which is designed and agreed on its own.

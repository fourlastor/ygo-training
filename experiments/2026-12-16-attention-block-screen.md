# The attention block's shape, screened offline on the value's duels

**Status:** FUTURE

**Proposed:** 2026-12-16, once [the value's cap, offline](2026-12-15-value-cap-offline.md) was read,
and agreed the same day with a summary token among the variants: before the cards of a network
attend to each other in a run, which shape of the block reads a value best, on the same duels and
by the same readings.

**Last updated:** 2026-12-16 (designed and built before anything is fitted)

The question: which shape of the cards' attention reads a value best, its depth, its width, how the
attended cards are summed up for the state and which cards attend, before a network that reads its
board so is trained from nothing.

## Why

- **Attention read more than one mean, the groups did not.** On the seat's view two layers of
  attention over the cards were over one mean at 80,000 duels (+0.012 of r²) and at 300,000
  (+0.010 ± 0.0015), and over one mean as wide at 80,000; the groups learnt sooner and were not
  told apart from one mean by 300,000. Every shape was still rising from 80,000 to 300,000.
- **That block was one choice.** Two layers of four heads, 96 wide, its feedforward 192, then the
  mean of the attended cards, so that the state still reads an average, of cards that have read
  each other. Its depth and width were not varied, and a learned summary token reading the
  attended cards, so that no card's read is averaged, was named as the alternative in the gen-3
  candidates' fair test (items 1 and 20). Offline a fit takes 5 to 20 minutes; a run from nothing
  takes a night or more.
- **Attention over the seat's view is cheap.** A position of these duels holds 34 cards on average
  (32 the median, at most 102): no Deck card, the Decks being counts among the scalars; the seat's
  own Extra Deck 41% of them, the Graveyards 27%, the hands 17%, the field 13%. Which cards need to
  attend is then a question of what is read, not of cost: the `individual-tokens` of item 1 read
  the field's cards alone.

## Protocol

- **The duels, the positions, the schedule and the readings' duels** are the value's cap's: seed B
  at 16,000 updates against itself on its 613 lists, its 330,000 duels, of one seat its first
  decision and five at random; the first 80,000 or 300,000 duels to train on, 10,000 to stop on,
  20,000 to read; Adam at 3·10⁻⁴, minibatches of 512, the gradient's norm clipped at 1, the log loss
  on the stopping duels every 500 steps, the learning rate halved after three readings without a
  better one, the fit stopped after ten; the best reading's weights kept.
- **The seat's view alone**, what the policy reads.
- **(c) as fitted** (`attention`): each card brought to 96 numbers, two layers of four heads
  (`x + attention(LayerNorm(x))`, then `x + feedforward(LayerNorm(x))`, 96 to 192 to 96), a
  LayerNorm after them, then the mean. Its fits at 80,000 and 300,000 are the value's cap's, of
  seed 1; a second fit of it at each size, of seed 2, for its own spread.
- **Five variants, each differing from (c) in one thing** (`tools/value_cap.py`, `ATTENTION`):
  1. one layer (`attention-1`);
  2. four layers (`attention-4`);
  3. 192 wide, its feedforward 384, four heads (`attention-192`);
  4. a summary token in place of the mean (`attention-token`): a learned vector of 96 reading the
     attended cards by four heads, then a feedforward and a LayerNorm as in a layer; the state
     reads it alone, and no card's read is averaged;
  5. the field's cards alone attending (`attention-field`): the cards in the Monster and Spell &
     Trap Zones, as `individual-tokens` read them, their attended mean beside the plain mean of
     every card, today's, so that the rest of the view is read as it is now.
- **Their parameters beside the card identities** (6,291,456 in each): (c) 741,193; one layer
  666,409; four layers 890,761; 192 wide 1,220,905; the summary token 816,073; the field 774,217.
- **Checked before anything is fitted:** (c) rebuilt by the variants' code, its weights loaded,
  gives its stored estimates of the read duels exactly (4,096 positions, the largest difference of
  a logit 0); every variant takes a step with every parameter given a gradient.
- **In order:** at 80,000 duels (the five and (c)'s second fit), then at 300,000 the same, each
  size reported as it ends (`experiments/commands/value-cap.sh`, `screen-SIZE`).

## Readings, fixed before anything is fitted

On the 20,000 duels read (`tools/value_cap.py report`, its section of the attention's shape):

1. **Each variant less (c)**, r² over every decision kept, paired on the same 1,000 resamples of the
   duels read, at 80,000 and at 300,000; its error the paired bootstrap's and (c)'s own spread at
   that size together, √(SE² + d²), d the difference of (c)'s two fits.
2. **The marks** are the usual ones: over or under beyond twice the error, confirmed beyond three
   times, to be confirmed between; within twice not told apart. Told beside, not marked: the same
   at a seat's first decision, the log loss, and each variant less (a).
3. **The 300,000 size decides**; the 80,000 is read first, for orientation. Seed B's head, taught
   by PPO over 8.3 million duels, read as one mean fitted at 300,000 did.

## What it decides

- **The block a network trained from nothing with its cards attending takes:** (c) as fitted,
  unless a variant is over it at 300,000; then that variant. Where two or more are over (c), the
  two over it by the most are fitted together at 300,000 and read against each alone the same way,
  before the block is chosen.
- **The summary token:** over (c), the state reads no average of cards; not told apart, the mean,
  the simpler.
- **The field alone:** not told apart from (c), what attention adds is in the field's cards reading
  each other; under it, reading the hands, the Graveyards and the Extra Deck beside the rest is part
  of it.
- **One layer, four layers, 192 wide:** where depth and width stand for this value; whether the
  block is near its size.

## Cost

On the development machine: the 80,000 size some 30 to 45 minutes, four fits at a time, the four
layers' and the 192 wide fits some 1.6 times (c)'s step; the 300,000 size some 1.5 to 2 hours. No
run, checkpoint or recipe changes.

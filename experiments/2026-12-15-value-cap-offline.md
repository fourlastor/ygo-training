# The value's cap, offline: the game, the data or the network's reading of cards

**Status:** FUTURE

**Proposed:** 2026-12-15, and agreed the same day, from [the value head's curve](2026-12-15-value-head-curve.md)
and [the privileged critic](2026-10-22-privileged-critic.md). Agreed with its design changed in three
places from the first proposal, the value head's curve read by then: the deal's share measured for
these duels rather than taken from all71's; a second fit of today's shape, for the fits' own spread;
the reasons told from the curve's readings. The usual marks in place of a margin named in words.

**Last updated:** 2026-12-15 (designed and built before anything is played)

The question: is a value capped by the game's luck, by too little data, or by how the network reads
the cards? Values alone, fitted on one fixed set of duels, no reinforcement learning.

## Why

- **Every value read tells about as much.** Forty-four networks of three lines, read on eight sets of
  positions, account for 0.15 to 0.37 of a duel's result, most for 0.25 to 0.35
  ([the value head's curve](2026-12-15-value-head-curve.md)). Which is best depends on where the
  positions are played: on lists neither line was trained on, seed B's value is over gen 1's by 0.04
  to 0.06; on the seventeen decks gen 1 was trained on, under it by as much.
- **A value shown the hidden cards did not tell much more.** The privileged critic, shown both hands,
  the face-down cards and the next five draws of each Deck, explained 0.14 of a result at a seat's
  first decision where the value head explained 0.115, and less than the head from the second
  decision on. At a seat's first decision the deal decides 0.58 of a result in all71's duels (0.51 in
  its duels against itself; [the signal of an update](2026-10-22-update-signal.md)). That critic
  learnt from some 250,000 positions with a value begun anew, and read the board as the policy does,
  one mean over every card.
- **Three accounts fit.**
  - The game: what stays hidden, the draws after the next few and both players' drawn answers,
    decides most of what is not told by the cards in view.
  - The data: a value begun anew needs more than 250,000 positions.
  - The shape: one mean over up to 160 cards cannot say which card, or where
    ([the gen-3 candidates](../docs/gen-3-candidates.md), 1, 20 and 21).
- **Offline they can be told apart.** On one fixed set of duels the data and the shape change
  independently, and what the hidden cards add is read for each shape. The duels are one policy's,
  so nothing moves under a fit as it does under PPO.

## Protocol

### The duels

- **Seed B at 16,000 updates** (`runs/gen-3/from-nothing/seed-2016/r3/checkpoints/model-03999.pt`)
  against itself on its 613 training lists, both seats drawing their answers as in its training
  (temperature 1, no lever, no chain window withheld, the decision limit 4,096).
- **A fresh deal in every duel**: its two lists drawn at random from the 613, a mirror as likely as
  any other pairing; which sits first drawn at random; a seed of its own. No duel is played twice.
- **330,000 duels**, in rollouts of 1,000. In their order: the first 300,000 to train on, nested at
  20,000, 80,000 and all 300,000; the next 10,000 to tell a fit when to stop, and nothing else; the
  last 20,000 to read.
- **Of each duel, one seat at random**, and of its decisions (those the network is asked; a
  decision with a single answer is none) the first and five drawn at random from the rest, or all
  where there are fewer.
- **At each of them**: the seat's view, as the policy reads it; the whole view
  (`DuelPool.batch(whole=True)`, `whole_deck` 5: both hands, every face-down card, both Extra Decks
  and the next five cards of each Deck); the turn; the seat's result (1 a win, −1 a loss, 0 a draw
  or a duel cut at the limit); seed B's own value at that decision, as it was played.
  - The next five cards of each Deck, not whole Decks: the input carries no card's place in a Deck
    (zone numbers do not reach the trainer), so a whole Deck would show what is in it and not its
    order, and would put some 70 Deck cards into today's one mean. The next five are what the
    privileged critic read.
  - What a value reads is kept, and nothing else: the state's cards, the decision's context cards,
    the history (the seat's own earlier answers), the phase, the decision's kind and hint, the
    scalars. The two views share the history; the state is each view's own, and so is the context,
    which in the whole view names a hidden card where one is in it (some 2.5% of decisions).
  - Checked before anything is played: seed B's network shown the stored seat views gives the
    values it gave as they were played, to 1.3·10⁻⁶ (476 positions of a trial).
- `tools/value_cap.py play`, `experiments/commands/value-cap.sh`; some 31 GB.

### The deal's share

512 deals drawn as the duels are, each played 16 times by seed B against itself, the answers drawn
afresh each time, as [the signal of an update](2026-10-22-update-signal.md) measured it: the share of
a seat's results' spread that is its deal's, its standard error by resampling the deals. The deal is
the whole of it, the order of both Decks and the engine's seed, more than the whole view shows; it
bounds what any value at a seat's first decision can tell, and is that bound for these duels in
all71's 0.58's place.

### The fits

- **A value alone, from nothing**: seed B's network's own modules for the cards (their identities and
  printed data, a card where it lies, the decision's context) and for the history (an LSTM over the
  seat's earlier answers), the state's two layers and a value head of two, all begun anew from the
  fit's seed; its output a logit of winning, taught by binary cross-entropy (a draw at 0.5).
- **Three shapes**, which differ only in how the state's cards are summed up before the state's
  layers:
  - (a) today's: one mean over every card.
  - (b) by groups: each card brought to 32 numbers by a layer, then their mean and their max for each
    controller and place (Deck, hand, Monster Zone, Spell & Trap Zone, Graveyard, banished, Extra
    Deck, overlay), side by side; an empty group gives zeros. How many cards lie in each place is
    among the scalars already.
  - (c) attention: each card brought to 96 numbers, then two layers of four heads in which every card
    of the view attends to every other, each layer `x + attention(LayerNorm(x))` then
    `x + feedforward(LayerNorm(x))` (96 to 192 to 96), a LayerNorm after the two, then the mean as
    in (a).
- **Their parameters**: (a) 6,880,873, (b) 7,049,993, (c) 7,032,649, within 2.5% of each other, since
  6,291,456 of each are the card identities (two tables of the passcode's halves). Beside the
  identities, (b) and (c) have 758,537 and 741,193 to (a)'s 589,417. So **(a) as wide** is fitted
  too, at 80,000 on the seat's view: (a) with its state's and value's layers 286 wide where they are
  192, 750,345 beside the identities, the control of their size.
- **Two views**: the seat's, what the policy is given; and the whole.
- **One schedule for every fit**: Adam at 3·10⁻⁴, minibatches of 512 positions drawn at random from
  the fit's own, the gradient's norm clipped at 1 (the privileged critic's); every 500 steps the log
  loss on the stopping duels' positions; the learning rate halved after three readings without a
  better one; the fit stopped after ten, or at 100,000 steps; the weights of its best reading kept.
- **In order**: the 80,000 size first, its six fits, a second fit of (a) on the seat's view from
  another seed and (a) as wide, read and reported before the rest; then 20,000 and 300,000.

## Readings, fixed before anything is played

On the 20,000 duels read (`tools/value_cap.py report`):

1. **For each fit, seed B's own value head and the deal's share**: r² (1 less the mean squared error
   of the value over the variance of the result, the value 2p − 1, as the value head's curve reads
   it), the log loss (of p; a draw's target 0.5) and the calibration (the slope of the result on the
   value; the mean gap between p and the share won, in tenths of p): over every decision kept, at a
   seat's first decision alone, and by turn (1-2, 3-4, 5-6, 7-10, 11 on).
2. **Their errors** by a bootstrap of the duels read, 1,000 resamples, every difference paired on the
   same resamples.
3. **The shape**: (b) less (a) and (c) less (a), each view, each size; at 80,000 on the seat's view,
   (a) as wide less (a), and (b) and (c) less (a) as wide.
4. **The data**: each shape's 80,000 less its 20,000, and its 300,000 less its 80,000, each view.
5. **The hidden cards**: the whole view less the seat's, each shape, each size.
6. **The fits' own spread**: (a)'s two fits on the seat's view at 80,000, d their difference.
7. **The marks**, on r² over every decision kept, are the usual ones: a difference is over or under
   where it is beyond twice its error, and confirmed beyond three times; between two and three it is
   to be confirmed; within twice it is not told apart. Two fits compared take as their error the
   paired bootstrap's and d together, √(SE² + d²): a fit has a spread of its own that resampling the
   duels does not hold. Told beside, not marked: the same at a seat's first decision, and the log
   loss.

## What it decides

On the seat's view, which is what the policy reads:

- **(b) or (c) over (a) at 80,000 and at 300,000, and over (a) as wide at 80,000**: the cap is in how
  the network reads the cards. The gen-3 items 1, 20 and 21 move up: (c) over (b) points at
  attention (1, 20), (b) as good as (c) at the groups (21).
- **(b) or (c) over (a) at 80,000 alone**: a shape that learns sooner, not one that reads more; read
  with the data.
- **No shape over (a), every shape rising from 80,000 to 300,000**: the privileged critic lacked data,
  and its reading that the hidden cards add little is not to be relied on; the whole view less the
  seat's at 300,000 says what they add.
- **Neither**: the cap is the game. The whole view's r² at a seat's first decision against the deal's
  share says how much of what a deal decides the cards of its first turns tell.

Told beside: seed B's own head less (a) at 300,000, a head taught by PPO over its run's 16,000 updates
against a fit of its shape on 300,000 duels of the policy it ended as; and the whole view less the
seat's beside the privileged critic's reading (over the head by 0.026 at a seat's first decision,
under it by 0.030 over every decision, the critic reading both views at once).

## Cost

On the CUDA machine: the duels some 1.5 hours (seed B's rollouts play some 100 duels a second there),
31 GB of positions; the fits some 5 hours, most of them the 300,000 size's. Nothing of any run, its
checkpoints or its recipe changes.

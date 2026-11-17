# The network under PPO: a screen beside the batches

**Status:** COMPLETED (both sessions read on 2026-11-10; given a record of its own on
2026-11-17)

**Proposed:** 2026-11-09

**Activated:** 2026-11-09, beside [The expanded pool](2026-11-02-expanded-pool.md),
whose record held it until 2026-11-17, on rented cards. **The designs and readings of
both sessions were fixed before anything was built.**

**Last updated:** 2026-11-17 (moved here word for word from the expanded pool's record,
which held it until then)

## The network under PPO, a screen beside the batches (design and readings fixed on 2026-11-09, before anything was built)

Every result under PPO since format 13 is of one network: the board read as the mean of
its cards, each answer scored alone, and the seat's own last 32 answers read by an LSTM
that holds 254,976 of its 738,410 weights. Two other shapes are built, and were read on
copies only: the board as its cards, each answer attending to them
(`--board-representation individual-tokens`, +1.1 ± 0.4 points on a copy of the Blackwing
pilot, [The learner itself](2026-10-08-value-head-and-board.md)), and the network without
its history (`--leave-out history`, a copy of the Blackwing pilot without it equivalent
outside training, +0.5 ± 0.8, and not decided on the decks of training, −0.3 ± 0.9,
[Without the deck lists](2026-10-15-without-deck-lists.md)). Neither has been through
PPO. A review of the project proposed it on 2026-11-09, and it was agreed the same day to
run beside the batches on a rented card, asking nothing of the CUDA machine. The question
is narrow: whether the shape changes what PPO makes of one deck, not what one network
holds of hundreds of decks.

- **The fair start.** A board of tokens cannot begin from weights trained on the pooled
  board, so every arm is made from scratch by the champions' recipe
  (`experiments/commands/champions.sh`) at one code, pins and seed (2012). The three
  shapes own the same parameters and begin as the same network. The control is today's
  shape made again the same way, not a champion there is.
- **The arms**, all of Cyber: `cyber`, the control; `cyber-tokens`; `cyber-no-history`.
  Each is the deck's pilot imitated from scratch for 240 updates of 520 duels against the
  thirteen decks' pilots, then 720 updates of PPO at 1e-4, 260 of an update's duels the
  mirror against itself, with fast's settings; a shape is given at both stages. Cyber's
  mirror has moved most from network to network.
- **Measured** by each run's last three checkpoints (480, 600 and 720 updates of PPO):
  each variant head to head against the control, checkpoint for checkpoint, on Cyber's
  mirror suite (2,048 deals, each from both seats, 12,288 games), a deal's games together;
  each run against `all71` in the mirror, as a champion is read.

What one pair can find: two runs of the recipe on the same pilot were 1.9 ± 0.4 points
apart head to head ([Four decks](2026-10-24-four-decks.md)), so a difference between two
runs is taken to have a standard deviation of 1.9 to 2.4 points beside the deals' 0.4. By
simulation, a mark at 54% by two standard errors of the deals is passed by a true effect
of 4 points 34% to 37% of the time, of 6 points 69% to 73%, of 8 points 91% to 95%, and by
none 1% to 2%. The screen finds a large lever and nothing finer; two points would take
some ten pairs an arm.

Readings, at 720 updates, each arm by what it would decide:

1. *The board as its cards*: `cyber-tokens` against the control: **stronger** when it
   wins at least 54% by two standard errors of the deals, **weaker** when at most 46% by
   two, otherwise **not a large lever for one deck**.
2. *The history*: `cyber-no-history` against the control: the history is **needed** when
   it wins at most 46% by two standard errors of the deals, otherwise **not shown to be
   needed**, which frees nothing: one pair can show that the history cannot go, not that
   it can.

Told beside them, without a mark: each run against `all71` in the mirror, and the
seconds an update and the hours of each.

If the board as its cards is stronger, cards that attend to each other are worth a build
and a new format, which is every seat's too: the web client's and the 3D game's. If it is
not a large lever, the shape of the board is not what limits one deck, and whether one
network holds hundreds of decks as well as it could stays open. The history stays unless
a larger test, ten pairs, shows that it can go.

**Where it runs**: on a pod rented for it, the three runs at once, the card and its price
agreed before the pod is created; some three to four hours. Nothing of it runs on the CUDA
machine.

## The network under PPO: the screen's results (read on 2026-11-10)

Run at `359322b7` (`experiments/commands/network-screen.sh`) on a pod rented for it, an
RTX 4090 of Runpod's Secure Cloud at $0.89 an hour with 36 threads. The three runs went at
once through MPS from 2026-11-09 22:24, were measured on the same card, and were read at
01:43 on 2026-11-10.

- Each run trained in its own shape at both stages, as its checkpoints and metrics carry
  it, all three with the same 7,243,755 parameters.
- Their PPO played the designed mix: some 258 of an update's 520 duels were the mirror
  against itself, and no duel failed.
- A run took 2.7 hours, copy and PPO. An update of PPO took 10.9 seconds for the control
  and 11.1 for each variant, the three sharing the card. The pod ran 3.5 hours, about
  $3.10.

1. *The board as its cards*: **stronger**. `cyber-tokens` wins 58.4% ± 0.4% against the
   control over their last three checkpoints (2,048 deals, each from both seats, 12,288
   games). It is over 54% at each of them: 59.4%, 58.2% and 57.6% at 480, 600 and 720
   updates of PPO, ± 0.7 each.
2. *The history*: **not shown to be needed**. `cyber-no-history` wins 45.5% ± 0.5%: under
   46%, but not by two standard errors. By checkpoint it wins 42.3%, 46.0% and 48.0%, the
   gap closing as PPO goes on.

Told beside, without a mark:

- **Against `all71` in the mirror:**
  - the control 74.7% ± 0.5%, where the two arms of
    [Cyber champion](2026-10-23-cyber-champion.md) stood at 74.4% and 76.4%;
  - `cyber-tokens` 75.5% ± 0.4%, +0.8 ± 0.6 points over the control, the deals paired;
  - `cyber-no-history` 72.5% ± 0.5%, −2.2 ± 0.6.

  Head to head, the board as its cards is eight points over the control. Against the
  older network it is under one point over it.
- **The copies end alike:** the imitation loss over their last 20 updates is 0.155 for the
  control, 0.154 for the board as its cards and 0.163 without the history.

The design took the board as its cards, if stronger, for a build and a new format. The
shape tested needs neither:

- Both shapes own the same four matrices of the attention (`board_query`, `board_key`,
  `board_value`, `board_fusion`); the pooled board does not read them.
- The shape is in a checkpoint's metadata, the format stays 15, and no array of the input
  changes.
- `tools/export_checkpoint.py` already names the four matrices for a forward pass written
  elsewhere.

What a seat needs is that one step in its own forward pass, held to the trainer by
`outputs.json`: each answer attends to the cards in the monster zones and the spell and
trap zones, and adds what it reads through `board_fusion`. Whether the web client's and
the 3D game's seats have the step is not checked here. With `board_fusion` at zero, the
step leaves the network as it was. The history stays. The screen does not tell whether
the lever holds for other decks, or for one network of hundreds of decks, which is the
pool's question.

## The network under PPO, a second session (design and readings fixed on 2026-11-10, before anything was built)

The screen found the board as its cards stronger for Cyber: 58.4% head to head against
the control, under a point over it against `all71`. Three questions follow from it. They
were agreed on 2026-11-10 to run in one session on a rented card before batch five is
read, so that their answers stand beside batch five's when the next batch is designed:

- whether the edge holds for a second deck;
- whether it holds after twice the training, or the control closes it;
- whether a network trained on the pooled board takes the attention from where it
  stands. The pool's network cannot be made again cheaply, so this would be its route.
  The attention is only added to each answer (`action + board_fusion(context)`): with
  `board_fusion` at zero, the switched network answers as the one it came from.

- **The arms**, five runs at once:
  - `blackwing` and `blackwing-tokens`: Blackwing from scratch by the champions' recipe at
    seed 2012, as the screen's Cyber arms were made: 240 updates of copy, then 720 of PPO.
  - `cyber` and `cyber-tokens` go on: the screen's two runs continue from 720 to 1,440
    updates of PPO, everything else as it was.
  - `cyber-switched`: `cyber` at 720 updates of PPO, given the board as its cards from
    there on with `board_fusion` set to zero (`tools/switch_board.py`), then 720 updates of
    PPO as the control's continuation: from the same checkpoint, with its optimizer's
    state and the same rate.
- **Measured** as the screen was, each run by its last three checkpoints (Blackwing's at
  480, 600 and 720 updates of PPO, Cyber's at 1,200, 1,320 and 1,440): head to head against
  its control, checkpoint for checkpoint, on the deck's mirror suite (2,048 deals, each
  from both seats), a deal's games together; each run against `all71` in the mirror.

Readings, with the screen's marks:

1. *A second deck*: `blackwing-tokens` against `blackwing`: **stronger** when it wins at
   least 54% by two standard errors of the deals, **weaker** when at most 46% by two,
   otherwise **not a large lever for Blackwing**.
2. *Twice the training*: `cyber-tokens` against `cyber` at 1,200 to 1,440 updates: the edge
   **holds** when it is stronger by the same mark; otherwise it is **not shown to hold**,
   its share told beside the screen's 58.4%.
3. *The switch*: `cyber-switched` against `cyber` at the same checkpoints: the switch
   **pays** when it wins at least 54% by two standard errors, **harms** when at most 46%
   by two, otherwise it is **not shown**. A gain smaller than the screen's eight points
   would often be missed: a true four points passes about a third of the time.

Told beside them, without a mark: each run against `all71`, the seconds an update and the
hours.

**Checks with no training**, on the development machine while the session is prepared,
read by the same paired deals on Cyber's mirror suite:

- the two copies' last checkpoints (240 updates) head to head: whether the edge was there
  before PPO, told without a mark;
- `cyber-tokens` and `cyber` at 720 updates of PPO, each against `cyber-old` at 720, the
  arm of [Cyber champion](2026-10-23-cyber-champion.md) made by the same recipe at the
  same seed: the edge **carries to a third network** when `cyber-tokens` wins more against
  it than the control does, by two standard errors of the deals paired; otherwise it is
  **not shown to carry**, and the edge head to head may be one network's over its sibling.

What follows from the readings is decided beside batch five's results.

**Where it runs**: a pod rented for it, an RTX 4090 or an RTX 3090 of Runpod's Secure
Cloud, whichever is available (agreed on 2026-11-10), the five runs at once; some five
hours. The checks run on the development machine. Nothing of it runs on the CUDA machine.

## The second session: the checks with no training (read on 2026-11-10)

Played on the development machine's processor with the code of `a13bf9fd`
(`experiments/commands/network-screen-checks.sh`), read by
`tools/network_screen_checks.py`, each on Cyber's mirror suite (2,048 deals, each from
both seats).

- *The edge against a third network*: it **carries to a third network**. Against
  `cyber-old` at 720 updates, `cyber-tokens` wins 54.8% ± 0.7% and the control 46.2% ±
  0.7%: +8.5 ± 1.0 points, the deals paired. The edge head to head is found again against
  a third network of the same recipe, so it is strength in the mirror, not one network's
  over its sibling.
- Told without a mark, the copies head to head: the board as its cards wins 51.6% ± 0.6%
  against the control's copy. Most of the edge came under PPO.
- Beside them: the control itself wins 46.2% against `cyber-old`, two runs of one recipe
  3.8 points apart, where two runs on the same pilot were 1.9 ± 0.4 apart.

## The second session's results (read on 2026-11-10)

Run at `a13bf9fd` (`experiments/commands/network-screen-two.sh`) on a pod rented for it,
an RTX 4090 of Runpod's Secure Cloud at $0.89 an hour with 32 threads. The five runs went
at once through MPS from 2026-11-10 12:00 to 15:41, and the two decks were measured at
once on the same card after them.

- Each run trained in its own shape, as its checkpoints and metrics carry it;
  `cyber-switched` in the board as its cards from its first update.
- No duel failed.
- An update of PPO took 15.1 seconds for `blackwing` and 13.1 for `blackwing-tokens`,
  17.6, 17.9 and 18.1 for `cyber`, `cyber-tokens` and `cyber-switched`, the five
  sharing the card; an update of Blackwing's copies 9.7 and 10.6. The pod ran 4.6 hours,
  about $4.10.

1. *A second deck*: **not a large lever for Blackwing**. `blackwing-tokens` wins 53.7% ±
   0.4% against `blackwing` over their last three checkpoints (2,048 deals, each from both
   seats): 53.1%, 55.5% and 52.6% at 480, 600 and 720 updates of PPO, ± 0.6 or 0.7 each.
2. *Twice the training*: **not shown to hold**. `cyber-tokens` wins 52.5% ± 0.5% against
   `cyber` at 1,200 to 1,440 updates: 52.5%, 51.8% and 53.1%, ± 0.7 each, where the
   screen found 58.4% at 480 to 720.
3. *The switch*: **not shown**. `cyber-switched` wins 50.0% ± 0.4% against `cyber` at the
   same checkpoints: 49.7%, 49.8% and 50.5%, ± 0.7 each. By two standard errors it is
   within 0.8 points of the control.

Told beside, each against `all71` in the mirror, the deals paired against the control:

- `blackwing` 64.9% ± 0.5%; `blackwing-tokens` 66.4% ± 0.5%, +1.5 ± 0.5 points.
- `cyber` 78.5% ± 0.4%, from 74.7% at 480 to 720; `cyber-tokens` 78.8% ± 0.4%, +0.3 ±
  0.5, from 75.5%; `cyber-switched` 78.2% ± 0.4%, −0.3 ± 0.5.

The board as its cards, in a run made in that shape from the start, stays ahead of the
pooled board for both decks, by less than the screen's mark: Blackwing's by 3.7 points
head to head, Cyber's by 2.5 after twice the training, where the screen's checkpoints
had 8.4. Both are over 50% by more than five standard errors. Against `all71` it adds
1.5 points for Blackwing and 0.3 for Cyber. Cyber's control closed most of the gap as PPO
went on, both runs rising some four points against `all71`. A network trained on the
pooled board and given the attention at 720 updates gains nothing measured in the 720
that follow: within 0.8 points of its control by two standard errors, where the run made
in that shape from the start keeps 2.5. The pool's network could take the attention by
that route alone, or be made again from the start.

## Closed (2026-11-17)

Read on 2026-11-10. For Cyber the board as its cards was stronger head to head (58.4% ± 0.4%) and the history not shown to be needed (45.5% ± 0.5% without it). In the second session the board as its cards was not a large lever for Blackwing (53.7% ± 0.4%), Cyber's edge was not shown to hold after twice the training (52.5% ± 0.5%), and switching a trained network to it was not shown (50.0% ± 0.4%). The switch was then tried at the pool's scale in batch six of [The expanded pool](2026-11-02-expanded-pool.md), and the board made from scratch at fourteen decks ([The board as its cards from scratch](2026-11-12-fourteen-tokens.md)). Closed on 2026-11-17, when the experiments made beside the expanded pool were given records of their own.

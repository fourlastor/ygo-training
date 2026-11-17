# The board as its cards from scratch, at fourteen decks

**Status:** COMPLETED (read on 2026-11-14; given a record of its own on 2026-11-17)

**Proposed:** 2026-11-12

**Activated:** 2026-11-12, beside [The expanded pool](2026-11-02-expanded-pool.md),
whose record held it until 2026-11-17. **The design and readings were fixed before
anything was built.**

**Last updated:** 2026-11-17 (moved here word for word from the expanded pool's record,
which held it until then)

## The board as its cards from scratch, at fourteen decks (design and readings fixed on 2026-11-12, before anything was built)

Made from scratch, the board as its cards was ahead for single decks: 53.7% head to head
for Blackwing and 52.5% for Cyber after twice the training, each about a point over its
control against `all71`. Switched into a trained network it was not shown (50.0%), and
batch six's `switched` arm asks the same of the pool's network. What remains open is a
network of many decks made from scratch with the board as its cards. Made for the
seventy-one by `seventy-one-champions`' recipe, that takes some five days of the CUDA
machine. It was agreed on 2026-11-12 to ask it first of the fourteen decks of
[A network of fourteen decks](2026-10-26-fourteen-decks.md), in a day and a half, and to
make the seventy-one only where the board as its cards is stronger there.

- **The arms**, `pooled` and `tokens`: two networks of the fourteen decks from scratch,
  seed 2012, the same in everything but the board, which `tokens` takes as its cards at
  both stages (`--board-representation individual-tokens`). The two are trained at once,
  as that record's `quarter` and `half` were.
- **The copy**: each deck's games are its champion's recorded games, played again with its
  answers and imitated. The recordings are those of the seventy-one, whose teachers for
  these fourteen decks are the fourteen decks' network's own. 2,240 updates of 520 duels,
  160 a deck: 260 in the mirrors, both seats imitated, and 260 against the thirteen decks'
  pilots. At 3e-4, in minibatches of 256 with no duels in flight, every game seen once and
  its result at four of its positions; a checkpoint every 80 updates. Each deck's copy
  takes 41,600 of its 44,000 recorded mirror games and 3,200 of the 4,000 against each
  pilot, as `seventy-one-champions`' copy did.
- **PPO**: from each copy's last checkpoint, as that record's `quarter` arm: 4,320
  updates of 520 duels at 1e-4 with `fast`'s settings, every duel against itself and none
  against a pilot, a quarter of them in the mirrors (each mirror weighed 13, each other
  ordered pairing 3). A checkpoint every 240 updates of the trainer's count, which goes on
  from the copy's 2,240. Each deck has some 320,900 games, as many as
  `seventy-one-champions`' PPO gave each of its decks.
- **Measured** on the 196 ordered pairings of the fourteen decks, 64 games each
  (`eval_suites/fourteen-decks-pairings-quick-checkpoint.json`, seed 2012):
  - `tokens` head to head against `pooled` at their last three checkpoints (after 4,000,
    4,240 and 4,320 updates of PPO), checkpoint for checkpoint. Each game is played once
    with each arm in the learner's seat, and a deal's games at the three checkpoints are
    read together, as the screens read theirs: 12,544 deals of six games.
  - The same for the two copies' last checkpoints and after 1,360 and 2,800 updates of
    PPO.
  - Each arm's last three checkpoints against `all71`, on the same deals as that record's
    `quarter` arm.

Reading, with the marks of batch six's head to head, so that the switch and the network
made from scratch read alike:

1. *The board as its cards from scratch*: `tokens` against `pooled` at the last three
   checkpoints is **stronger** when it wins at least 51% of the deals by two standard
   errors and **weaker** when at most 49% by two; otherwise it is **not decided**.

What follows was agreed on 2026-11-12. The seventy-one are made from scratch with the
board as its cards only when the reading is **stronger**, after the fixes held for the
experiment's end and against `seventy-one-champions`. Otherwise the route from scratch is
dropped.

Told beside it, without a mark:

- the head to head of the copies and after 1,360 and 2,800 updates of PPO: whether an edge
  comes from the copy or from PPO, and whether it grows or closes as Cyber's did;
- each arm against `all71`, and the two deal by deal;
- `pooled` against that record's `quarter` arm against `all71` on the same deals: whether
  a copy from recordings, at today's pins, lands where the copy that asked its champions
  did;
- the copies' imitation losses, the seconds an update and the hours.

**Where and when**: on the CUDA machine's queue at high priority, after batch six's head
to head. By reckoning some 10 hours for the two copies, 14 for PPO and 2 to measure. That
record's copy, which asked its champions, took 13.4 hours; its two arms of PPO took 12.6
and 12.8 hours at once; `seventy-one-champions`' copy from recordings took 11.2 seconds an
update. A copy from recordings stops at the first game that plays again with another
digest, so the test runs before the pins move. The fixes held for the experiment's end
reach the fourteen decks only through four scripts that failed a few times in all the
batches (Compulsory Evacuation Device, Enemy Controller, Fire Princess and Mei-Kou,
Master of Barriers), so its answer stands after them.

## The board as its cards from scratch, at fourteen decks: results (read on 2026-11-14)

The two arms ran at once on the CUDA machine from 2026-11-13 02:56 at `9f0f8c9c` to
2026-11-14 00:11, 21.3 hours against the 30 reckoned
(`experiments/commands/fourteen-tokens.sh`, `analysis/fourteen-tokens/report.txt`). No
duel failed in the copies or in PPO, and every game of the measures played, 225,792 in
all with 16 drawn.

1. *The board as its cards from scratch*: **not decided**. `tokens` wins 49.85% ± 0.14%
   of the 12,544 deals head to head against `pooled` at 4,000, 4,240 and 4,320 updates
   of PPO, within half a point of even by two standard errors.

Beside it:

- The head to head along the way: 50.1% ± 0.2% at the copies' last checkpoints, 50.1% ±
  0.2% after 1,360 updates of PPO and 50.5% ± 0.2% after 2,800. No edge comes from the
  copy, and along PPO the two stay within a point of even.
- Against `all71` at the last three checkpoints: `pooled` 56.1% ± 0.4%, `tokens` 56.0% ±
  0.4%; `tokens` less `pooled`, deal by deal, −0.1 ± 0.3 points.
- `pooled` less the fourteen decks' `quarter` arm against `all71` on the same deals
  (56.2% ± 0.4%): −0.1 ± 0.3 points. A copy from recordings, at today's pins, lands
  where the copy that asked its champions did.
- The copies over their last 80 updates: `pooled`'s imitation loss 0.113 and 97.6% of
  the teachers' answers, `tokens`' 0.117 and 97.4%. Each took 12.0 seconds an update and
  7.5 hours, the two at once, where that record's one copy, which asked its champions,
  took 13.4 hours.
- PPO: `pooled` 10.4 seconds an update and 12.4 hours, `tokens` 10.6 and 12.8, the two
  at once. The board as its cards costs 3% an update here, 6% in batch six's
  `switched`.

Made from scratch at fourteen decks, as switched into a trained network, the board as its
cards is not shown to pay; it was ahead only for single decks. As agreed on 2026-11-12,
the seventy-one are not made from scratch with the board as its cards. Whether they are
made from scratch at all, with today's board and the copy's width or rate changed
([The copy's width and rate](2026-11-12-copy-width-rate.md)), is decided on these results and the copy's.

## Closed (2026-11-17)

Not decided: the board as its cards won 49.85% ± 0.14% of the deals against the pooled board, so the seventy-one are not made from scratch with it, as agreed on 2026-11-12. Closed on 2026-11-17, when the experiments made beside the expanded pool were given records of their own.

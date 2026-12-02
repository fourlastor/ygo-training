# EDOPro's chain levers

**Status:** COMPLETED

**Proposed:** 2026-12-02. The measures at play were agreed that day, and the training test
after them, with a cost or a wash expected.

**Last updated:** 2026-12-02 (read: the levers stay off)

The questions:
- At play, does a champion lose strength when the chain windows EDOPro's client passes by
  itself are passed for it? And when the first effect of a forced window is taken for it?
- Trained with the pass lever, does a champion learn as much an update? Its updates are
  quicker, since it is no longer shown those decisions.

## Why

- In each chain window it asks, the engine counts the answers it calls special
  (`MSG_SELECT_CHAIN`'s third byte). Special answers are:
  - an answer to the event at hand;
  - an optional trigger;
  - a card of free chain whose script names the moment;
  - every answer, once a chain is open or an attack declared.
- EDOPro's client passes a window that may be passed where none is special, unless its player
  asks to chain always. With its automatic chain order, it takes the first effect of a forced
  window. The network is shown every such window.
- If those windows are passes the network would give anyway, answering them for it saves its
  calls and the trainer's samples. Without decisions that teach nothing, an update's signal
  might also be clearer.
- The count errs towards showing: a window it calls special may still be one a player would
  pass.

## Design

- **The levers** (d22b4288, f446075b):
  - A seat's pass lever answers a window that may be passed and holds no special answer, unless
    the window is a trigger's.
  - Its order lever takes the first effect of a forced window.
  - A window a lever answers is never shown to the network, like any decision the seat does
    not show.
  - With a lever off, the windows it would answer are counted where they are shown, and where
    the network answers them otherwise.
  - The levers are given only to the learner's seats (both, where it plays itself), never to a
    held checkpoint's or a pilot's.
  - They are off unless named (`evaluate-suite` and `train`: `--chain-pass`, `--chain-order`).
- **At play, one champion**: `game-0213`'s champion of the eighth round, the mean of its last
  six checkpoints at 960.
  - It plays its suite against batch seven at its first choice four times: levers off, each
    lever alone, and both.
  - The suite: 16 games against each of the 514 decks met and 64 against each of the 32 held
    out, seed 2012.
  - It is read as a champion's gain is read (`tools/deck_clusters.py`): paired by opponent, the
    decks met each cluster alike.
- **Exposure**: batch seven's network plays each of the pool's 514 decks against 33 decks
  spread over the pool, 66 games a deck, levers off. Counted: the share of each deck's
  decisions the pass lever would answer.
- **At play, the exposed decks**: the champions of four of the most exposed decks (`game-0162`,
  `game-0311`, `game-0388`, `game-0308`), with the pass lever and without, measured as above.
- **Trained with the lever**: `game-0162`'s champion, the one the lever cost most at play,
  made again with `train --chain-pass`.
  - Everything else is the recipe: `cluster-champions.sh` with `HELD=1`, batch seven held in
    the other seat, 960 updates, the original's cluster weights and seed.
  - It is measured as the original was: the mean of its last six checkpoints at 960, with the
    lever and without, on the original's deals.
  - Read against the original by two standard errors, on the decks met and on those held out.
  - Its time an update is set against the recipe's: 30 updates of each on the same card.

## Results (read on 2026-12-02)

Measures, sweep, timings and report: `analysis/chain-levers/` (`report.txt`).

### At play

- **`game-0213`** has 1.2 windows a game to pass, 3% of its decisions. Its champion acts at
  10% of them.
  - Pass costs −0.10 ± 0.07 points on the decks met (held out +0.15 ± 0.18).
  - Order: −0.00 ± 0.02. Both: −0.09 ± 0.08.
- **Exposure across the pool**:
  - The pass lever would answer 34.2% of the pool's decisions; a deck's median is 30.2%, up to
    64.3% (`game-0330`).
  - The network acts at 1.1% of them.
  - The order lever would answer 0.6% of the decisions.
- **The four exposed champions**, pass over off. "Acts at" is where, with the lever off, the
  champion answers a window the lever would pass:

| Deck | Its decisions the lever answers | Met | Held out | Decisions a game | Acts at |
|---|---|---|---|---|---|
| `game-0162` | 62.1% | −0.98 ± 0.35 | +0.83 ± 0.82 | 171 → 65 | 0.51% (0.54 a game) |
| `game-0311` | 61.3% | −0.05 ± 0.29 | +0.44 ± 0.60 | 172 → 70 | 0.77% (0.80 a game) |
| `game-0388` | 60.7% | −0.52 ± 0.30 | −0.54 ± 0.61 | 187 → 79 | 2.25% (2.54 a game) |
| `game-0308` | 59.3% | −0.32 ± 0.25 | +0.27 ± 0.58 | 218 → 101 | 0.22% (0.26 a game) |
| The four pooled | | −0.47 ± 0.15 | +0.25 ± 0.33 | | |

  With the lever, a measure takes 14% to 30% less time.

### Trained with the lever

- **Decisions an update**: 87,177 → 35,458 (−59%). The lever answers some 54,000 windows an
  update.
- **Failed duels**: the engine could not finish about as many in both runs, 15 and 19 (its
  arena full, nearly all against `game-0484`).
- **Time an update**: 8.79 s against the recipe's 12.79 s on the same card, 1.45 times as many
  updates an hour.
  - PPO's pass is 2.36 times as quick, the network's calls 1.33 times.
  - Batch seven, in the other seat, makes as many decisions as before (82,500 an update).
  - On this card the recipe's first update is the original's, decision for decision.
- **At 960**, on the original's deals:

| Comparison | Met | Held out |
|---|---|---|
| Trained and played with the lever, against the original without it | −1.00 ± 0.47 | −1.86 ± 0.84 |
| Both played with the lever | −0.01 ± 0.49 | −2.69 ± 1.22 |
| Trained with the lever and played without it, against the original | −1.57 ± 0.47 | −1.12 ± 1.01 |
| Trained with the lever: with it at play over without | +0.58 ± 0.31 | −0.73 ± 0.73 |

## Conclusion

- **The windows the pass lever answers matter to a champion.** `game-0162`'s acts at half a
  window a game of the 107 it is shown, and that is worth about a point.
- **Trained with the lever, the champion is about a point weaker**: −1.00 ± 0.47 on the decks
  met and −1.86 ± 0.84 held out, two standard errors on both.
  - It learns no better from the decisions it is still shown: −0.01 ± 0.49 against the
    original, both played with the lever.
  - It leans on the lever after: −1.57 ± 0.47 without it.
- **The time saved does not buy the point back.**
  - 1.45 times the updates an hour is about half a doubling.
  - A champion gains a point to 1.75 a doubling around 960:
    - the sixteen of the first round about a point to 960
      ([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md));
    - the step fork's six +1.44 ± 0.19 from 960 to 1,920
      ([A champion's step, forked from 960](2026-11-29-step-fork.md));
    - `game-0104`'s about 1.75 from 960
      ([A champion sixteen times as long](2026-11-28-champion-extended.md)).
  - Half a doubling is then worth some 0.5 to 0.9 points, less than the point lost on one of
    the most exposed decks. On a less exposed deck, both the cost and the saving shrink.
- **The levers stay off, in training and at play.** No exception is added to the
  representation (AGENTS.md). The code stays, off unless named, and counts the windows.

## Next

Nothing on this line. The count's cautious side, windows it calls special that a player would
still pass, was not tested. It was agreed on 2026-12-02 not to choose them card by card either:
the simple version already costs a point.

# The pass lever from nothing: do the windows with nothing to answer make a network sure?

**Status:** FUTURE

**Proposed:** 2026-12-12, and agreed the same day, before the longer runs from nothing: seed
A of [the run from nothing](2026-12-11-from-nothing-tournament-lists.md) and the arms of
[width and a card's row](2026-12-12-width-and-card-rows.md) wait until this and seed B's
network search have read.

**Last updated:** 2026-12-12 (designed and built before the arm runs)

The questions:
- In training, do the chain windows with nothing to answer, which EDOPro's client passes for
  its players, make a network from nothing sure, at those windows and at others?
- Does the habit of passing them carry to the windows where answering matters?
- At play, does a network trained without them gain more than the lever costs it?

## Why

- **The lever was read on a network already sure.** [EDOPro's chain levers](2026-12-02-chain-levers.md)
  passed, in training and at play, the chain windows that may be passed and hold no special
  answer by the engine's count. `game-0162`'s champion trained with the lever was
  −1.00 ± 0.47 points at play, and −0.01 ± 0.49 when both were played with it: no better
  learning from the decisions left. That champion began from batch seven's copy, whose
  sureness the copies had made ([where it was made](2026-12-11-lineage-sureness.md)). What
  the windows do while a network forms its sureness was not read.
- **Seed B's own games.** Passes at chain windows are 51% of seed B's transactions. The
  advantages run over a seat's transactions at λ = 0.95 each, passes included
  (`ygo_training/optimization.py`), so with about one pass between two other transactions a
  decision's credit decays by about 0.95² ≈ 0.90 a decision: its reach is halved. Seed B
  activates at 9% of its chain windows, 52% at its start, flat from about 2,000 updates.
- **Its sureness there is depth, not breadth.** On the fixed decisions of
  [the lineage reading](2026-12-11-lineage-sureness.md), the share of chain windows where
  seed B gives the other answers together under one in a million rose from 2% to 17% from
  1,000 to 4,000 updates, while the share where passing is its first choice went from 82%
  to 84.5% (`analysis/gen-3/from-nothing/sureness/`).
- **The cards offered at every window.** Waboku and Call of the Haunted are offered with
  nothing at hand at 77% and 72% of the windows they are offered at, where passing them is
  right (the pilots activate them there at 0% and 7.5%). Seed B learned to pass them there
  first (Waboku 44% at 500 updates, 0.5% at 2,000), and at the opponent's attack its use of
  them fell over the same span: Waboku from 68% to 15% and Call of the Haunted from 58% to
  22% from 500 to 4,000 updates, against the pilots' 62% and 86%. The cards offered only at
  an attack held or rose: Dimensional Prison 73% to 95%, Battle Fader 67% to 86%, Sakuretsu
  Armor 43% to 68%. But Swift Scarecrow, never offered with nothing at hand, fell as far, 73%
  to 31% (the pilots 67%): such falls come without those windows too
  (`analysis/gen-3/from-nothing/sureness/card-windows.txt`).
- **No cascade through attacks was found.** At the opponent's attack seed B uses the traps
  that stop it (Mirror Force 73% of the times it is offered, the pilots 87%), so attacking
  is not without its risk in its games. Its certainty of attacking formed by 1,000 updates,
  99.9999% or more at 19% of the battle decisions with an attack offered, and has not grown
  since (batch seven 4%). Against two set cards or more it attacks 83% of the time and 87%
  against none; the pilots 74% and 84% (`attacks.txt` beside).

## Design

- **One arm, seed B's run with the lever.** The run from nothing's recipe and seed B's start
  (`experiments/commands/from-nothing.sh`, seed 2016, its network, the lists, a fifth of the
  duels against past selves, PPO at 1e-4, 520 duels an update, a ring of four), with the pass
  lever in training (`train --chain-pass`): each chain window that may be passed and holds
  no special answer is passed for the network and is never a step of its own. Its past
  selves sit with the lever too (`pool._setups`, from 2026-12-12; a past self's seat had
  none before, and would have been asked the windows its network never answered).
- **To 4,000 updates of the learner** (2.1 million duels), its checkpoints at 500, 1,000,
  2,000 and 4,000: seed B's four points already scored on the fixed decisions.
- **On the CUDA machine**, in seed A's place (`experiments/commands/from-nothing-lever.sh`).
- **Read at play with the lever** on its seat (`evaluate-suite --chain-pass`), on the
  readings' suites as seed B is at each point: against batch seven, the pilots, the
  student, gen 2's champions and on the lists; the drawn answers at 4,000. Not against its
  own point before, which would sit without the lever; no exploiters.

## Readings, fixed before it runs

1. **Sureness where the lever leaves it the windows.** On the lineage reading's fixed
   decisions, played again with each decision's context and, from 2026-12-12, whether the
   lever would pass its window (`Event.levered`, `crates/ygo-env/src/episode.rs`): at the
   chain windows the lever leaves, by kind, the share where the arm gives the other answers
   together under one in a million, at its four points beside seed B's. If the windows the
   lever passes drive the sureness, the arm is sure at fewer of them.
2. **Elsewhere.** The same at the battle decisions with an attack offered, at the Main
   Phase's commands and at yes or no: sureness carried from those windows would show as
   less of it here too.
3. **The free-chain cards at the opponent's attack**, where an attack declared makes every
   answer special and both networks are asked: Waboku, Call of the Haunted, Book of Moon and
   Compulsory Evacuation Device beside the pilots' share, Swift Scarecrow and Battle Fader
   the control. If the habit carries, the arm keeps Waboku and Call of the Haunted nearer the
   pilots' than seed B does, and the control alike in both.
4. **At play.** Each point's readings beside seed B's at the same point. The lever cost a
   champion that had learned the windows it passes about a point at play (2026-12-02); a
   gain here is the arm's beyond that cost.

## What follows

- Seed A and the arms of the two by two wait for this and seed B's network search (agreed on
  2026-12-12); what gen 3 does with the answer is decided then.
- If the arm reads a gain, a second can tell the two ways it may come apart: the windows
  kept, a pass not counted as a step of λ.

# The pass lever from nothing: do the windows with nothing to answer make a network sure?

**Status:** FUTURE

**Proposed:** 2026-12-12, and agreed the same day, before the longer runs from nothing: seed
A of [the run from nothing](2026-12-11-from-nothing-tournament-lists.md) and the arms of
[width and a card's row](2026-12-12-width-and-card-rows.md) wait until this and seed B's
network search have read.

**Last updated:** 2026-12-12 (designed and built before the arm runs; what the lever takes away
read the same day, and the readings at the opponent's attack kept to the windows it leaves)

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

## What the lever takes away

The engine's count of special answers is broad, as raised on 2026-12-12: an open chain or an
attack declared makes every answer special, and many free-chain cards name most of the opponent's
moments in their scripts' hint timings (Book of Moon its Standby, the end of its Main Phase, its
Battle Phase, its summons and its End Phase; Call of the Haunted and Mystical Space Typhoon most
of the same; Waboku none). Read on the lineage reading's 1,962 pilots' games played again with
the lever's answer beside each window (`analysis/gen-3/from-nothing/sureness/lever-coverage.txt`):

- It passes 59% of the chain windows, and 83% of those with nothing at hand: nearly all of the
  Draw Phases' and of its own Standby and Battle's start, 41% of the opponent's End Phase and 54%
  of its Standby.
- Of the windows of kinds where the pilots act under 5% of the time, 46% of the windows, it
  passes two thirds. The third it leaves is answering its own chain, which it never passes, its
  own attack, of which it passes 36%, and the opponent's moments that a set card names.
- By card, of its offers where nothing is at hand it passes 96% of Waboku's, 91% of Compulsory
  Evacuation Device's, 77% of Mystical Space Typhoon's, 70% of Book of Moon's and 65% of Call of
  the Haunted's. Book of Moon is offered at a third of the windows with nothing at hand that the
  lever leaves, more than any other card.
- At the opponent's attack it passes a third of the windows: mostly the attack's second window,
  once its declaration's has been passed. At the windows it leaves the pilots activate Waboku 76%
  of the time, Call of the Haunted 85%, Book of Moon 46%, Compulsory Evacuation Device 71%, Swift
  Scarecrow 67% and Battle Fader 60%; the lever never passes the last two.

So the arm takes most of the noise away, not all of it, and less of it for some cards than for
others. A change in the arm points to the windows; no change does not clear them, with a third of
them left.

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
   lever passes drive the sureness, the arm is sure at fewer of them, and at the windows of
   kinds where the pilots seldom act that it leaves (answering its own chain, its own attack,
   the opponent's moments a set card names) less sure than seed B there too: a habit carried
   from the windows it no longer sees rather than learned at each.
2. **Elsewhere.** The same at the battle decisions with an attack offered, at the Main
   Phase's commands and at yes or no: sureness carried from those windows would show as
   less of it here too.
3. **The free-chain cards at the opponent's attack**, at the windows the lever leaves, where
   both networks are asked: Waboku, Compulsory Evacuation Device, Book of Moon and Call of the
   Haunted beside the pilots' share there, Swift Scarecrow and Battle Fader the control. If the
   habit carries, the arm keeps them nearer the pilots' than seed B does, the more so the more
   of a card's windows with nothing at hand the lever passes (Waboku's 96% the most, Call of the
   Haunted's 65% the least), and the control alike in both.
4. **At play.** Each point's readings beside seed B's at the same point. The lever cost a
   champion that had learned the windows it passes about a point at play (2026-12-02); a
   gain here is the arm's beyond that cost.

## What follows

- Seed A and the arms of the two by two wait for this and seed B's network search (agreed on
  2026-12-12); what gen 3 does with the answer is decided then.
- If the arm reads a gain, a second can tell the two ways it may come apart: the windows
  kept, a pass not counted as a step of λ.

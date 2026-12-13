# The pass lever from nothing: do the windows with nothing to answer make a network sure?

**Status:** COMPLETED

**Proposed:** 2026-12-12, and agreed the same day, before the longer runs from nothing: seed
A of [the run from nothing](2026-12-11-from-nothing-tournament-lists.md) and the arms of
[width and a card's row](2026-12-12-width-and-card-rows.md) wait until this and seed B's
network search have read.

**Last updated:** 2026-12-13 (the arm run to 4,000 updates and read: surer at the chain windows it
answers, less sure at the rest, not told apart at play; the drawn answers at 4,000, which the design
named and the first reading left out, read the same day: under seed B)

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

## Results (read on 2026-12-13)

The arm ran on the CUDA machine as designed, its four points measured at play with the lever on its
seat. Readings 1 to 3 are on the lineage reading's 1,856 pilots' games played again, each decision
scored by seed B's points and the arm's, every game's decisions the same in all
(`analysis/gen-3/from-nothing/sureness/lever-arm.txt`, `scripts/read_lever_arm.py`; the arm's scores
`lever-seed-2016-pilots.jsonl`); their errors come from resampling the decks, a step between the two
networks on the same draws. Reading 4 pairs the two networks pairing by pairing on the same deals
(`analysis/gen-3/from-nothing/pass-lever/paired-play.txt`, `../paired_play.py`, from each point's
results in `seed-2016/` beside them and seed B's). The numbers are at 4,000 updates unless told.

1. **Surer at the chain windows the lever leaves, not less.** The lever leaves 40.9% of the 62,266
   chain windows. At those the arm gives the other answers together under one in a million at 23.9%
   of them, seed B at 18.0% (+5.9 ± 0.7; +2.2 ± 0.4 at 1,000 updates, +5.5 ± 0.8 at 2,000). Nearly
   all of it is a sure pass: the windows collapsed on an activation are 1.2% against 2.0%, and
   passing is the first choice about as often (77.3% against 76.7%). At those of kinds where the
   pilots act under 5% of the time it is 39.1% against 29.5% (+9.7 ± 1.2): answering its own chain
   45.3% against 37.4% (+7.8 ± 1.4), its own attack 33.4% against 22.3% (+11.1 ± 1.9), and the
   opponent's Standby and Main Phase 2 with nothing at hand 59.8% against 39.7% and 38.4% against
   20.5%. Even at the windows the lever passes, which the arm never answered in training, it is
   surer than seed B: 20.6% against 16.6% (+4.0 ± 1.1). It is less sure where the pilots act more
   with nothing at hand: at the opponent's End Phase 0.5% against 12.9%, passing first at 80.1%
   against 97.8% (the pilots act at 25.1% of those), at its own End Phase 28.0% against 49.1%, at
   its own Main Phase 1 2.1% against 6.3%. The sign the reading gave for a habit carried from the
   windows it no longer sees, fewer sure windows, is not there.
2. **Less sure at the other decisions.** Of the decisions that are not chain windows, the arm has
   the others under one in a million at 5.7% against seed B's 8.9% (−3.3 ± 0.3; −2.7 ± 0.3 at
   2,000) and its first choice at 99.9% or more at 22.0% against 28.2% (−6.2 ± 0.3). At the battle
   decisions with an attack offered 4.1% against 10.8% (−6.7 ± 0.8), at the Main Phase's commands
   2.1% against 4.5% (−2.3 ± 0.3), at yes or no 49.9% against 61.6% (−11.7 ± 2.6). This is what
   the reading gave for a sureness carried from the windows the lever passes.
3. **The free-chain cards at the opponent's attack, at the windows the lever leaves**, the arm's mean
   chance of activating each beside seed B's, the pilots' share and the offers there: Waboku 27.1%
   against 15.6% (+11.4 ± 4.1; the pilots 75.9%, 83 offers), Compulsory Evacuation Device 38.6%
   against 37.3% (+1.3 ± 2.9; 67.3%, 52), Book of Moon 21.4% against 27.4% (−6.1 ± 1.0; 45.8%,
   369), Call of the Haunted 35.7% against 22.4% (+13.3 ± 1.5; 84.7%, 124). The control: Swift
   Scarecrow 32.6% against 30.7% (+2.0 ± 1.8; 66.7%), Battle Fader 90.6% against 85.9%
   (+4.7 ± 4.7; 59.5%), alike at 4,000 (the arm's Scarecrow was 13 to 21 points under seed B's from
   500 to 2,000). Two of the four nearer the pilots, one alike and one further, and not in the order
   of what the lever passes of their offers with nothing at hand: Call of the Haunted, of which it
   passes the least, moves most. Both networks lose them from their start: the arm's Waboku from
   82.7% at 500 updates and its Call of the Haunted from 83.6%, which it held at 80.2% and 73.8% at
   1,000 and 2,000 updates while seed B's stood at 33.2% and 41.9%.
4. **At play, not told apart.** The arm less seed B, pairing by pairing on the same deals, each
   suite alike: +0.37 ± 0.28 points at 500 updates, −0.37 ± 0.31 at 1,000, −0.28 ± 0.31 at 2,000
   and −0.37 ± 0.31 at 4,000. At 4,000, against the pilots −1.02 ± 0.77, batch seven −0.43 ± 0.73,
   the student +0.48 ± 0.68, gen 2's champions −0.69 ± 0.77 and on the lists −0.18 ± 0.54. Of the
   twenty readings three lie past two standard errors, two ways and none at 4,000: on the lists at
   500 and 1,000 updates (+1.63 ± 0.49, +1.23 ± 0.52) and against the pilots at 1,000
   (−2.25 ± 0.77). Both reach the pilots' mark at 4,000 updates (the arm 52.5 ± 1.3%, seed B
   53.5 ± 1.3%, which passes it there too). With the answers drawn at 4,000, the arm's with the
   lever on its seat and the networks against it drawing theirs, the arm is under seed B by
   1.40 ± 0.36 points, each suite alike: against the pilots −1.75 ± 0.72, batch seven
   −1.23 ± 0.73, the student −1.43 ± 0.76 and gen 2's champions −1.19 ± 0.66. That goes with
   reading 2, a network less sure at the decisions it does not pass drawing more answers it would
   not choose, but was not measured apart. The first choice, which EDOPro plays, is the reading.

One run of each: the errors tell that these two networks differ, not that the lever alone made the
difference, and no second seed of the recipe has been read to say how far a run's own course moves
its sureness.

## Conclusion

The chain windows with nothing to answer do not make a network from nothing sure at the chain
windows. Trained without them, the arm grew surer at the windows it still answers, nearly all of it
sure passes, and at the windows it never answered too, while it grew less sure at the other
decisions: the lever moved where the sureness lies rather than taking it away. The habit at the
opponent's attack falls in the arm as in seed B, for two of the four cards less. At play, with the
lever on its seat, the arm is seed B's equal at every point: training without the windows neither
gained nor lost anything that shows, where playing with the lever cost a champion trained with them
about a point (2026-12-02). Gen 3 has no reason from this arm to train with the lever, and the spike at the
chain windows is not the noise windows' making: the [two dials](2026-12-12-sureness-dials-from-nothing.md)
take it at the loss.

## What follows

- No gain, so no second arm to tell how a gain came apart.
- Seed A and the arms of the two by two still wait for seed B's network search, as agreed on
  2026-12-12; what gen 3 does with the answer is decided then.

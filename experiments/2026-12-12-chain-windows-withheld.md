# Chain windows withheld: do the phases' empty windows matter at play, or to the search?

**Status:** COMPLETED

**Proposed:** 2026-12-12, beside [the pass lever from nothing](2026-12-12-pass-lever-from-nothing.md),
whose lever leaves a third of the empty windows: two cheap checks before a network is trained
without the windows of the Draw and Standby Phases and the Main Phases' ends.

**Last updated:** 2026-12-14 (the search read: not told apart either; the window after the Draw
Phase's draw stays asked under the rule as built; withholding agreed not needed the same day)

The questions:
- At play, does a network lose anything when the chain windows of the Draw and Standby Phases
  and of a Main Phase's end are passed for it, whatever they offer?
- The network search found a gain at those windows: is it theirs, or the first place a card
  that could be used later is offered?

## Why

- **A rule of our own, not EDOPro's.** EDOPro's pass lever leaves a window open wherever a card
  names the moment in its script, Book of Moon, Mystical Space Typhoon and Call of the Haunted
  most of the opponent's (read on 2026-12-12 in the lever's record). Withholding by the moment
  takes them all.
- **What the pilots do there** (the lineage reading's 1,962 pilots' games played again,
  `analysis/gen-3/from-nothing/sureness/`): they act at 10% of the opponent's Draw Phases
  (continuous and drawing traps as soon as they can: Skill Drain, Jar of Greed, Reckless Greed),
  5% of their own (Mystical Space Typhoon, which Main Phase 1 allows as well), under 1% of the
  Standby Phases and Main Phases 2. The opponent's Battle start (Threatening Roar) and End Phase
  (Mystical Space Typhoon, Call of the Haunted, 17%) are timing plays, and stay asked.
- **What the search found there.** `game-0104`'s champion at 960 updates, searched against
  batch seven on 2026-11-30 (`analysis/network-search/960.json`), its games played again to place
  each searched chain window (`analysis/network-search/960-windows.txt`): of the +9.32 points a
  game the search found, the chain windows hold +1.61 and the empty ones of the Draw and Standby
  Phases and Main Phases +0.73 ± 0.16, half of the chain windows' searched decisions. All of it
  is an activation where the network passed (97 decisions, never the other way): Raigeki Break,
  Call of the Haunted and Mystical Space Typhoon, cards the network holds. The network activates
  at 0.5% of those windows, and where it did, passing led in the search's first worlds.

## Design

- **The withholding** (`SeatSetup::chain_withhold`, `withheld` in `crates/ygo-env/src/episode.rs`):
  for the seat that sets it, a chain window is passed without asking where no chain is open, it
  is not a trigger's, the engine's timing of the moment (both players') holds only the moments
  named, and every answer but passing is a card's in the hand or the Spell & Trap Zones. A window
  that offers a monster's effect on the field or a card's in the Graveyard (Treeborn Frog's
  trigger in the Standby Phase) is asked. Here the moments named are the Draw Phase, the Standby
  Phase and a Main Phase's end, which the engine asks of the player whose turn it is not.
- **At play** (`tools/chain_withhold.py`): batch seven in both seats over the pool's 514 decks as
  the chain levers' exposure sweep played them on 2026-12-02 (each deck the learner's against 33
  decks spread over the pool, two games a pair, seed 2012), as it plays and with its learner's
  seat withholding, on the same deals: 33,924 games each.
- **In the search** (`tools/network_search.py play --withhold`): `game-0104`'s champion at 960
  searched again as on 2026-11-30, its seat withholding in the plain games, the searched ones
  and every game played on. On the engine from 9d96da8 (the policies' 9dde4bd): before it, a
  world dealt where a face-up card had outlived its own destruction took another answer than
  the one it was given, Earthbound Immortal Ccarayhua with Hardened Armed Dragon's protection
  in game-0292's and game-0365's games, and the engine refused it at times. The search stopped
  at its game against game-0292 so, a refused answer failing its round
  ([the network search's note](2026-11-29-network-search.md#an-engine-fault-in-the-worlds-dealt)).

## Readings, fixed before they run

1. **At play**: the withholding seat's result over its plain play, game by game on the same
   deals, with its standard error over the decks; the games whose course it changed (another
   digest of the duel's questions and answers). Not told apart from zero, the windows cost the
   network nothing at play, and training without them may be read.
2. **In the search**: the gain found at the chain windows still asked, by window and by card,
   beside the search of 2026-11-30, and the gain over all. If the activations found at the
   withheld windows are found at later ones, the windows are only the first place the cards were
   offered; if the gain over all falls by about the +0.73, they were theirs.

## Results

1. **At play** (read on 2026-12-12, `analysis/chain-withhold/batch-seven.json`): batch seven
   withholding the Draw and Standby Phases and the Main Phases' ends, 9.9 windows a game, over
   its plain play on the same deals: **−0.08 ± 0.06 points** (33,924 games, 514 decks; won
   47.79% against 47.86%). The withholding changed the course of 4,865 games (14%), most of them
   through the trail, whose earlier answers no longer hold those passes; their ends changed in
   470, 222 from a loss to a win and 248 the other way. Not told apart: the windows cost the
   network nothing at play, and a network trained without them may be read.
2. **In the search** (read on 2026-12-14, `analysis/network-search/960-withheld.json`; its
   searched decisions placed by playing its games again, `960-withheld-context.jsonl`, in the
   kinds of 2026-11-30, `960-withheld-windows.txt`; the two searches beside each other game by
   game, `960-withheld-compare.txt`): `game-0104`'s champion at 960, its seat withholding,
   searched 8,845 chain windows where the search of 2026-11-30 searched 12,108. The gain judged
   in fresh worlds, the withholding's less that of 2026-11-30 on the same deals: **−0.04 ± 0.35
   points a game at the chain windows** (+1.57 against +1.61), −0.25 ± 0.88 over all (+9.07
   against +9.32). The activations the search took where the network passed, their count and
   the gain judged, in points a game:

   | | 2026-11-30 | withheld |
   |---|---|---|
   | the empty windows of the Draw, Standby and Main Phases | 97, +0.73 | 42, +0.40 |
   | the other chain windows | 94, +0.59 | 90, +0.78 |

   The same three cards at both: Raigeki Break, Call of the Haunted, Mystical Space Typhoon. The
   withholding took 55 of the activations at those windows, worth about +0.33; the 42 left are at
   windows the rule asks: a Main Phase's empty windows before its end, which it never names, the
   Draw Phase's first (below), and any offering a card from elsewhere than the hand or the Spell &
   Trap Zones. At the other windows the cards were taken no more often (90
   against 94), and the gain judged there rose by +0.19, Raigeki Break's. Whether the +0.33 went
   to later windows or was lost lies within a standard error of the chain windows' change: not
   told apart. The search's plain games ended otherwise in 4 of 514, each a win become a loss
   (−0.78 ± 0.39), beside reading 1's 33,924 games.

   **The Draw Phase's first window stays asked.** The turn's draw adds to the drawing player's
   timing those of a card drawn and of a card added to the hand (`TIMING_DRAW` and
   `TIMING_TOHAND`, `operations.cpp` of the policies' engine), and the window after it is asked
   with them (`processor.cpp`, the Draw Phase's step: the draw, its window, then the phase's own,
   whose timing is the Draw Phase's alone). The rule names neither, so it withholds only the
   phase's own window. Of the empty windows the search searched, the Draw Phase's went from 2,606
   to 1,363, each of those left offering only Raigeki Break, Call of the Haunted or Mystical
   Space Typhoon besides passing; the Standby Phase's from 1,314 to 41, the opponent's Main
   Phases' from 1,552 to 827. Reading 1 withheld the same windows: what it found is the rule as
   built, the window after the draw kept.

## Conclusion

Neither reading tells the windows the rule takes from playing them: at play −0.08 ± 0.06 points
over 33,924 games, in the search −0.04 ± 0.35 at the chain windows. What the search found there
(+0.73 on 2026-11-30, of which the rule takes about +0.33) is too little for one search of 514
games to tell moved from lost. The rule as built keeps the window after the Draw Phase's draw,
where about half the Draw Phase's searched windows remain.

## What follows

- **Withholding is not needed for now (agreed on 2026-12-14, on these readings).** The windows
  are left as the engine asks them: no network is trained without them, and the window after
  the Draw Phase's draw is not taken up. The rule (`SeatSetup::chain_withhold`) stays as built,
  asked for only by the readings' tools (`tools/chain_withhold.py`, `tools/network_search.py
  --withhold`).

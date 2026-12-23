# The dials from a second seed: seed A's start, with and without them, to 4,000 updates

**Status:** COMPLETED

**Proposed:** 2026-12-13, once [both dials of sureness](2026-12-12-sureness-dials-from-nothing.md)
had paid at 4,000 updates from seed B's start, and agreed the same day beside
[the long run of both dials](2026-12-13-both-dials-long-run.md), on the development machine.

**Last updated:** 2026-12-23 (read beside: two seeds of one recipe come to play alike as they
train, and one seed's trace is gone by 4,000 updates); 2026-12-14 (read beside reading 3: seed B's start slows after 1,000 updates where seed
2012's does not, in the decks where the dials gained most; both runs made to 4,000 updates and read: the dials pay from seed 2012
too, at every point from 1,000 updates, +1.44 ± 0.32 points at 4,000, and take the chain windows'
collapse away there as from seed B's start; plain from seed 2012 stands 1.37 ± 0.30 points over seed
B at 4,000)

The question: does what the dials paid at 4,000 updates hold from another network's start, or
was it seed B's?

## Why

- **One start.** Each dial was one run from seed B's start, read against seed B on the same
  deals. Their errors tell that those networks differ from seed B's, not that the dial would make
  the same difference from any start. The lever's arm, a run from the same start with a change
  not told apart at play, stood within 0.4 points of seed B at every point: a bound on two runs'
  spread from one start, not on another start's.
- **A second seed with its own control.** Seed A's start (2012), the run from nothing's other
  seed, which is not made on the recipe as it stands: its first 4,000 updates without the dials
  are the control, and beside them the same with the dials.

## Design

- **Two runs from seed 2012's network**, with the recipe and readings of the dials' runs
  (`experiments/commands/from-nothing-dials.sh`, SEED=2012), each to 4,000 updates, a ring of four
  on the development machine with its 24 threads:
  - **plain**: seed B's recipe as it stands, as seed A's run would have begun;
  - **dials**: those [the long run](2026-12-13-both-dials-long-run.md) goes on with from its
    gate at 4,000 updates, both (the arm `both`), or ACH's threshold alone where that gate holds
    the pair.
- Measured at 500, 1,000, 2,000 and 4,000 updates at the first choice on the readings' suites and
  the same deals as seed B, and with the answers drawn at 4,000. No exploiters.

## Readings

Fixed before it runs:

1. **At play**: the dials less plain, pairing by pairing on the same deals, at the first choice
   at each point and drawn at 4,000, each suite alike, paying or costing at twice the error.
   Beside it, the same reading from seed B's start: the long run's at 4,000 updates (or the ACH
   arm's) and each dial's alone.
2. **Sureness** at 4,000 updates on the fixed decisions, both runs scored as the dials' were.
3. **Two starts of one recipe**: plain less seed B at each point, on the same deals though not
   from the same start: how far two seeds of the recipe stand apart.

## What it decides

With the long run's gate, whether the dials' gain at 4,000 updates is the recipe's. If it holds
from seed 2012, the long run reads the recipe; if not, seed B's start.

## Results (read on 2026-12-14)

Both runs ran on the development machine as designed, one after the other, each from seed 2012's
network to 4,000 updates of the learner (2.08 million duels), measured on the readings' suites and
seed B's deals. The dials' arm is `both`, the entropy bonus at 0.03 and ACH's threshold at 5: it ran
before the long run's gate at 4,000 had read. Readings 1 and 3 pair two runs pairing by pairing on
the same deals, each suite alike (`analysis/gen-3/from-nothing/dials/second-seed-play.txt`, from
`../second_seed_play.py`, which is `../paired_play.py`'s tables with plain-2012 as the control, and
from `../paired_play.py`; the runs' results in `dials/{plain,both}/seed-2012/`). Reading 2 is on the
lineage reading's 1,856 pilots' games of 67 decks played again, scored as the dials' were
(`analysis/gen-3/from-nothing/sureness/second-seed.txt`, `scripts/read_second_seed.py`; the scores
`dials-seed-2012-pilots.jsonl`), its errors from resampling the games, a step between two networks on
the same draws; every verdict holds as well with the decks resampled but the one marked.

1. **At play the dials pay from seed 2012 too, at every point from 1,000 updates.**

   | Points of winning chance | 500 | 1,000 | 2,000 | 4,000 | 4,000, drawn |
   | --- | --- | --- | --- | --- | --- |
   | Both dials less plain, seed 2012 | +0.18 ± 0.28 | +2.05 ± 0.30 | +1.75 ± 0.31 | +1.44 ± 0.32 | −4.73 ± 0.41 |
   | The entropy bonus less seed B | +1.75 ± 0.28 | +1.06 ± 0.31 | +1.23 ± 0.32 | +2.42 ± 0.32 | −3.04 ± 0.40 |
   | ACH's threshold less seed B | −1.79 ± 0.29 | −0.93 ± 0.30 | +0.30 ± 0.31 | +2.36 ± 0.32 | −4.23 ± 0.41 |

   - Not told apart at 500 updates, paying at 1,000, 2,000 and 4,000. At 4,000 no suite is under
     plain, the champions' +0.45 ± 0.70 the least.
   - Largest at 1,000 updates, the gain narrows to 4,000, where it is under each dial's alone from
     seed B's start; from that start both dials' gains grew to 4,000.
   - With the answers drawn the pair costs at 4,000, as each dial did: more than either alone from
     seed B, less than the two added (7.27 points), the bar the long run's gate at 4,000 holds it to.
   - The pair's reading from seed B's start, the long run's at 4,000 updates, is read at that gate.

2. **The pair is less sure than plain at every kind of decision, in the entropy bonus's shape.**
   - At the chain windows the other answers together are under one in a million at 0.3% of them
     against plain's 21.8% (−21.5 ± 1.0); the first choice is at 99.9% or more at 12.4% against
     51.9%, the others' median 10^-0.9 against 10^-3.1. From seed B's start the entropy arm had 0.5%,
     15.1% and 10^-0.9, the ACH arm 5.8%, 39.4% and 10^-2.2.
   - Elsewhere, the others under one in a million: at the Main Phase's commands 0.0% against 3.8%,
     at the battle decisions with an attack offered 0.0% against 10.2%, at yes or no 4.3% against
     27.4%, where either dial alone from seed B's start kept more (20.9%, 38.9%).
   - Its mean chance of activating at the fixed chain windows is 26.4%, plain's 16.2% (+10.2 ± 0.5),
     as the entropy arm's 28.2% against seed B's 16.6%; the pilots activate at 11.1% of them.

3. **Two starts of one recipe stand as far apart at a point as the dials' gain.**
   - Plain-2012 less seed B on the same deals: −0.29 ± 0.29, −0.61 ± 0.30, +0.51 ± 0.31 and
     +1.37 ± 0.30 points at 500 to 4,000 updates; drawn at 4,000, +0.21 ± 0.39. From seed B's start
     the lever's arm, a change not told apart at play, stood within 0.4 points of seed B at every point.
   - At the fixed decisions plain-2012 is surer than seed B at the chain windows (21.8% against 17.2%
     under one in a million, +4.7 ± 0.6), as sure at the battle decisions, a little less sure at the
     Main Phase (3.8% against 4.5%, −0.7 ± 0.2; not with the decks resampled, ± 0.4) and far less at
     yes or no (27.4% against 61.6%, −34.2 ± 1.4). The collapse at the chain windows is the recipe's:
     it came from a second start too, a little deeper.
   - Read beside it on 2026-12-14, without a mark: the two runs' settings differ only in their seeds.
     Seed B's start slows where seed 2012's does not. Against the readings' four fixed opponents on
     the same deals, each run's own gain from a point to the next is +5.56, +4.39 and +3.83 points
     for seed B over the doublings from 500 to 4,000 updates, and +5.03, +5.95 and +4.66 for
     plain-2012, each ± 0.33 to 0.38. The lever's arm, from seed B's start, slows as seed B does (+4.74, +5.00,
     +3.57). The entropy arm keeps +4.77, +4.71 and +4.91; the ACH arm gains the most, +6.67,
     +5.40 and +6.09; the pair from seed 2012 gains +7.02, +5.29 and +4.40
     (`analysis/gen-3/from-nothing/dials/own-steps.txt`, `../own_steps.py`).
   - By the network's deck, plain-2012's edge over seed B at 4,000 lies in a few decks, X-Saber
     +7.0 ± 1.4, Scrap +4.3 ± 1.5, Six Samurai +4.0 ± 1.3, Gladiator +3.2 ± 1.3, Zombie
     +2.8 ± 1.2, and in none against it past twice the error. Those are the decks where the dials
     gained most from seed B's start: by deck the edge correlates with the entropy arm's gain at
     0.68 and the ACH arm's at 0.62, where the lever's arm, which plays as seed B does, correlates
     with them at 0.52 and 0.51 through seed B's results that every one of them is read against
     (`../by_deck.py`). It does not follow the cards the training lists hold: Scrap's are all
     there (correlation 0.22 over the 17 decks). At the pilots' decisions the two runs' first
     choices differ at 9.9% of the chain windows, each the pilots' answer at 85.9%, and at 0.3% of
     yes or no, where seed B is far surer of the same answers
     (`analysis/gen-3/from-nothing/sureness/second-seed-apart.txt`).
   - The likeliest reading of one run of each start: seed B's start met something in those decks
     after 1,000 updates that seed 2012's did not, and the dials took seed B's start past it. That
     fits the dials' smaller gain from seed 2012.

## Read beside on 2026-12-23: whether two seeds learn the same play

How much of what a network learns is its seed's luck, asked of the networks at hand: no mark, no
training and no new game. The four are each recipe from each seed: plain (seed B, plain-2012) and
both dials ([the long run's](2026-12-13-both-dials-long-run.md) at 4,000 updates and before, and
this record's). Each was asked its first choice at the same 34,899 decisions, those the search
searched in the entropy arm's 514 games at 4,000 updates (`tools/every_answer.py mistakes`;
`analysis/gen-3/from-nothing/dials/seeds-over-time.txt`, from `../seeds_over_time.py`). How often two
of them make the same choice, % ± the games' standard error:

| Updates | One recipe, two seeds | One seed, two recipes | Neither the same |
| --- | --- | --- | --- |
| 500 | 85.1 ± 0.3 | 86.5 ± 0.3 | 84.2 ± 0.3 |
| 1,000 | 86.6 ± 0.3 | 85.9 ± 0.3 | 83.6 ± 0.4 |
| 2,000 | 87.2 ± 0.3 | 85.5 ± 0.3 | 85.1 ± 0.3 |
| 4,000 | 89.3 ± 0.2 | 85.2 ± 0.3 | 85.1 ± 0.3 |

1. **The seed's trace fades, the recipe's grows.** At 500 updates two networks are alike by their
   seed first; at 4,000 by their recipe alone, one seed making them no more alike than nothing
   shared. Two seeds of one recipe come closer at every doubling, and at 4,000 are as alike as a run
   is to itself a doubling before (88.0% ± 0.2).
2. **So at the large mistakes.** At the entropy arm's 378 (the search's answer judged ten points or
   more ahead), two seeds of one recipe play the same answer at 68.9%, 70.1%, 71.2% and
   77.8% ± 1.5, from 500 to 4,000; two recipes from one seed at 79.4%, falling to 70.8% ± 1.9. Each
   of the four plays that arm's own mistake at 72% to 75% of them and the search's answer at 10% to
   11%: these mistakes are the recipes', not a seed's bad luck, and a luckier run has them too.
3. **On one deck luck weighs more than over all.** On the readings' deals, seed 2012 less seed 2016
   deck by deck, 17 decks: the spread left once the games' error is taken out is 3.1, 2.6, 1.6 and 2.2
   points a deck for plain, at 500 to 4,000, X-Saber the widest at 4,000 (+7.0 ± 1.4); 2.0, 2.6, 1.9
   and 1.2 for both dials, X-Saber −0.2 ± 1.4 there and Infernity the widest (+4.6 ± 1.3)
   (`dials/seeds-by-deck.txt`). With the decks drawn again, the dials' spread at 4,000 is the smaller
   in 88% of the draws: a hint that more exploration leaves less to luck, not told apart.

It rests on one pair of seeds a recipe, on decisions from one network's games, and on networks of
every list to 4,000 updates. A champion of one deck, which meets mostly itself, may keep more of its
seed: [the champions from nothing](2026-12-22-champion-from-nothing.md) have two seeds a deck.

## Conclusion

- The dials' gain at 4,000 updates is the recipe's, not seed B's start's: from seed 2012 the pair pays
  at every point from 1,000 updates (+1.44 ± 0.32 at 4,000) and takes the chain windows' collapse
  away, as each dial did from seed B's start. By what this record decides, the long run reads the
  recipe.
- From seed 2012 the gain at 4,000 is about a point under each dial's alone from seed B, and it
  narrows after 1,000 updates. That compares other arms from another start and is not read as a
  difference. The control's sureness does not account for it: plain-2012's chain windows collapse more
  than seed B's.
- Two seeds of the plain recipe stand up to 1.4 points apart at a point. A difference of that size
  between runs from different starts is within what a start moves; a lever is read from one start,
  paired on the same deals, as here.
- One run of each.

## What follows

- The long run is read against seed B from seed B's start; its gate at 4,000 updates puts the pair's
  own reading from that start beside this one.
- Were that gate to hold the pair, ACH's threshold alone is the arm this design names in its place
  from seed 2012, a run of its own.

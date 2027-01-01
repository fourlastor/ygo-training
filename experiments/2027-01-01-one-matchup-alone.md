# How far does a network go in one matchup?

**Status:** COMPLETED (closed on 2027-01-01 without its run: what was measured before it took its reason away)

**Last updated:** 2027-01-01 (the run withdrawn from the queue; whether holding a trap pays against other
opponents, read in its place)

## Why

- A network spends Mirror Force on a lone attacker, and against itself it is right to. At 63 such moments of
  `gen-3-preview-3`, where the attack could not end the duel, holding the trap until two or more monsters
  stand in Attack Position wins 9.9 ± 2.3 points less than using it, and passing once 7.0 ± 2.3 less. A held
  trap is used in 58% of the worlds, on 2.0 monsters: 1.15 a trap held, for the one it takes now. So nothing
  in its own duels asks it to wait.
- Patience seemed to come with long training before. `game-0104`'s champion passed 29.1 chain windows a game
  after 960 updates and 38.8 after 15,360 ([a champion sixteen times as
  long](2026-11-28-champion-extended.md)). Looked at again before this run, that is not patience with its
  traps (below).
- That champion met many decks, a median of 14,300 duels against each. With one matchup in all of its
  duels a network plays as many in 28 updates, and some two million in 4,000. What long training brings
  should show there in hours, if it comes of knowing a matchup.

## Does it still consider waiting? (measured before the run)

An answer a network has stopped drawing is not learned about. At the windows where it could use Mirror Force
on a lone attacker that could not end the duel, over 170 duels against itself on the lists that play it:

| | windows | would use it | chance of passing, mean | under 1% | under 1 in 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `muon+reading+full`, 1,000 updates | 33 | 73% | 32% | 15% | 9% |
| the same, 16,000 | 39 | 67% | 32% | 38% | 15% |
| `gen-3-preview-3` | 34 | 59% | 41% | 21% | 9% |
| `gen-3-preview-2` | 52 | 46% | 41% | 15% | 8% |
| batch seven | 72 | 39% | 56% | 10% | 6% |

Waiting is drawn often enough to be learned about. The long champion closed the other way: at its chain
windows with something to activate, activating had a chance under 1 in 100,000 at 35% of them for batch
seven, 60% after 960 updates, 69% after 3,840 and 72% after 15,360 (150 duels each against batch seven).
It was trained at an entropy bonus of 0.01 and without a threshold; the recipe's is 0.03.

**Yet it uses its cards as often.** Over 300 other duels against batch seven, its first choices activate 1.65
times a duel at chain windows after 960 updates and 1.67 after 15,360, and Sakuretsu Armor at 70 ± 3% of the
attacks that offer it at both. The attacker it is used on has 2,039 ± 66 ATK and 2,182 ± 66: a lean towards
stronger ones, not told apart from none. What grew is the windows, with longer duels and Raigeki Break, which
may be activated at any of them, waiting on the field. Nor did it turn to stalling everywhere: 28% of the
wins it added were by the other player's deck-out, but these grew against the slowest decks, most of them
stall decks, and not against the 308 fastest, where it won 270 more games (that record, 2026-11-30). So sixteen
times the training did not teach it to hold a trap for more, and neither did it drop its traps.

## Design

- **The matchup:** the Gravekeepers' mirror, `tl-00009` in both seats. It plays Mirror Force and six other
  traps that answer an attack or a summon, its duels are slow, and a duel of it lost to a person holds the
  case this began from: Mirror Force used on an attack that was lost anyway.
- **The run:** from `gen-3-preview-3`, the recipe as it is (`muon+reading+full`, the bonus at 0.03), every
  duel that mirror with both seats its own, 4,000 updates, read after 250, 500, 1,000, 2,000 and 4,000
  (`experiments/commands/one-matchup.sh`).
- **The same with the threshold** (`ach-5`: an answer that scores 5 above the mean of its decision's is
  pushed no higher, nor one as far below it lower). Beside the larger bonus it added nothing over many decks
  ([2026-12-13](2026-12-13-both-dials-long-run.md)); in one matchup a network may grow surer than there. It
  runs second, and is left out if the first has closed nothing.

## Readings, fixed before the run

At the lone attackers of 600 duels of the mirror, and in the worlds of the test above, for the start and for
each point:

1. **Is it more patient?** *Yes* where it would use the trap at a share of those moments lower than its
   start's by a quarter of it and by two standard errors.
2. **Does waiting pay in its own hands?** The trap held for two or more against used now, by the network
   read: *it does* where holding is level within two errors or ahead, and the start's was behind by them.
3. **Has it closed?** The share of those moments with passing, and of all windows with activating, under 1 in
   1,000. Twice the start's is *closing*, and the second run is then wanted.
4. **Is it better at the mirror?** Its games against its start, 8,192 on two seeds of deals.
5. **Is it patience or a stall?** The share of its wins by deck-out, and the turns a game: a share over its
   start's by 10 points is *a stall*, and the first reading is then told with it.

Beside them, without a mark: its chance of Mirror Force at the decision of the duel against a person, where
its start gives 85%, and its large mistakes a game by the network search.

*Expected.* Better at the mirror by 5 to 12 points at even strength, nine in ten. More patient by the mark,
one in four (two in five before the long champion was looked at again): its opponent is itself, and for
waiting to pay the other seat has to commit more to the field. Waiting pays in its own hands, one in five.
Closing, one in three.

## What it decides

- *More patient, and waiting pays:* patience is a matter of duels in a matchup. A champion of a theme then
  wants fewer opposing decks at a time, or far more updates, and which of the two is the next question.
- *Better and no more patient:* self-play does not ask for patience however long, and it has to come from an
  opponent that asks for it.
- *A stall, or closed:* read as that, with the second run beside it.

A network of one matchup is no candidate for anything played: it is made for these readings.

## Closed without the run (2027-01-01)

Once the long champion was seen to use its traps as often after 15,360 updates as after 960, a run to see
patience come of long training was not worth its hours, and both were taken out of the queue. The question
it leaves is which opponent makes an early trap costly. Before any is trained against, holding the trap has
to pay against it, by the same test:

| The other seat | moments | wins, used on one | held for two or more, less using it | the same at even strength | a held trap is used | monsters a trap held |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gen-3-preview-3` itself | 63 | 62.3% | −9.9 ± 2.3 | −10 | 58% | 1.15 |
| batch seven | 50 | 75.0% | −5.3 ± 2.3 | −7 | 44% | 0.84 |
| the lists' own pilots | 77 | 85.3% | −3.4 ± 1.6 | −6 | 36% | 0.69 |

Against none of the three does it pay. The pilots come nearest in points, since most of those duels are won
either way; at even strength (25 times the logarithm of the odds) they stand with batch seven, and a trap
held against them is used least and takes fewest. None of them is an opponent to learn patience from.

**An opponent that holds back** (read the same day; that it has to pay was fixed before). `gen-3-preview-3`
with a rule laid over its answers: while a card it cannot see lies Set across from it and it has a monster
out, it summons none of 1,900 ATK or more, and of the attacks on offer it makes its weakest monster's first.
The moments are those with a lone attacker under 2,000 ATK, and the trap is held for two or more, or for one
of 2,000 or more; 1,080 duels each.

| The other seat | moments | wins, used on one | held, less using it | passed once, less using it | it loses to the plain network |
| --- | ---: | ---: | ---: | ---: | ---: |
| with the rule | 39 | 70.1% | −2.1 ± 1.7 | −1.5 ± 1.5 | 63.5% |
| without it | 27 | 69.1% | −10.2 ± 3.0 | −7.7 ± 2.8 | 50.6% |

Against it an early trap costs more, by 8.1 ± 3.4 points, and is still no mistake: holding is level at best.
The rule changes some 5% of its answers and makes it 13 points weaker, so that a network trained against it
would learn as much about beating a timid player. Nothing is trained against it. What is left to take out of
the network's play with traps is what is plainly wasted, by the correction for waste
([2026-12-30](2026-12-30-a-correction-for-waste.md)).

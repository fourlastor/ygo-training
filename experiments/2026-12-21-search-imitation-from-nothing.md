# The search imitation from nothing: a fresh network taught the searched games alone, corrected and uncorrected

**Status:** COMPLETED

**Proposed and agreed:** 2026-12-21, once [the search-taught start](2026-12-19-search-taught-start.md)
was read after PPO: the one combination of its students not tried.

**Last updated:** 2026-12-22 (read: the gate not passed)

The question: taught from nothing on the search's games alone, each correction seen at every
pass through them, does a fresh network take the search's answers at the large mistakes of
games it never saw, more often than one taught the same games uncorrected?

## Why

- **The search-taught start's corrections were fitted, then lost, after a trunk of the
  teacher's own answers.** Its branches began from an imitation of 312,000 of the teacher's
  games, and each correction was taught once among the teacher's answers at like positions:
  taken on in the games just taught (chunk 19, taught last, +2.56 ± 0.67 points over the same
  games uncorrected) and lost within the updates after (chunk 0 +0.00 ± 0.68 at 40), in new
  games +0.79 ± 0.69, not past the gate. Whatever the trunk taught first, and whatever the
  updates after a correction taught again, outvoted it. From nothing, on the searched games
  alone, nothing but the same games teaches the network, and each correction is taught again
  at every pass: the confound of the trunk removed.
- **Kept for this case, and noted since.** The record kept a start from nothing on searched
  games alone as the alternative should the corrections not be fitted; they were fitted, then
  lost, and its rings found the softer start they left lost within PPO's first 500 updates.
  Every other combination of its students has run: from the trunk, taught once, corrected and
  uncorrected, and their rings. This is the last.
- **Gen 2's search imitation took a little of its departures on, its games taught many times.**
  Imitating the pilots' searched games from its seed
  ([2026-10-05](2026-10-05-search-imitation.md)), sets of 960 to 7,680 games for 64 updates, it
  gave the search's answer at 7.3% of the held-out departures on 7,680 games, four passes, where
  its control gave it at 2.8%, and at 13 to 97% of those of the games it was taught; the set of
  960, 32 passes, rose to 8.6% at most, with more answers changed where the search changed none
  and fewer wins, and none of it played better (+0.5 ± 1.1 points). Its departures were a
  pilot's search's; here they are the network search's, kept only past its bar and judged again
  in fresh worlds, and the student begins from nothing.

What it does not tell apart: a start from nothing differs from the branches by two things, no
trunk and 32 passes in place of one. Should the corrections be taken on, a branch from the trunk
taught the searched games as many times would tell which of the two held them off; it is not
part of this design.

## Protocol

- **The games.** The search-taught start's: its teacher, the entropy arm's learner at 16,000
  updates, searched against itself among the 613 lists by the agreed screen, 20,000 games
  (chunks 0 to 19) holding 24,849 corrections at a least lead of 2 points, every game played
  again to its digest; its held-out 1,026 games, their 631 large mistakes, for the readings.
- **Two students from nothing,** from the initial weights of seed 2016's run (the trunk's own
  start), taught as the branches were taught but for their start and their passes:
  imitation-only updates of 520 duels, 500 of them searched games played again to their digests,
  their searched seat alone taught the teacher's distribution, the other 20 the teacher's own
  games in both seats, the value taught on those alone (the searched seat wins more than the
  network does); 3e-4 in minibatches of 256, one pass over an update's decisions.
  - `searched`: half the target on the search's answer at each correction.
  - `replayed`: the same games and seat uncorrected (`--searched-lead 2`), the control.
  - Each goes through the 20,000 games 32 times, in their order each time
    (`train --searched-passes 32`), 40 updates a pass, 1,280 updates: as many passes as gen 2's
    search imitation gave its smallest set, some 640,000 searched games played again, twice the
    trunk's 600 updates; the 20 games an update add 25,600 of the teacher's own. A checkpoint at
    each pass. Fewer distinct games than the trunk's 312,000, each taught more: the students
    are expected to imitate the teacher less well than the trunk in games they never saw.
  - The two at once on one machine, its threads shared, so that only the corrections tell them
    apart: the same games in the same order, their decisions' fingerprints the same at every
    update.
- **Built.** `train --searched-passes`: the searched games gone through so many times, in their
  order each time, an update ending one pass and beginning the next
  (`Searched.of_update`); the run's record names its passes with its searched games, and a
  continuation given other passes is refused (`tests/test_searched_games.py`,
  `tests/test_config.py`). `experiments/commands/search-taught-start.sh` begins its branches
  from nothing with `FROM=nothing` (`taught`, the teacher's own games from nothing, is then the
  trunk itself and is refused), goes through the searched games `PASSES` times, and its gate asks
  the branches `GATE_NAMES` and, beside them, the networks `BESIDE`, told as `BESIDE_PAIRS`;
  every default as before. `experiments/commands/search-imitation-from-nothing.sh` gives it this
  design: 32 passes, a checkpoint every 40 updates, the two students at once (`students`), the
  gate at 1, 2, 4, 8, 16 and 32 passes with the branches from the trunk at their 40 updates
  beside, then each measured; asked to stop, it begins no part after the one running.
- **Tried at tiny scale,** on six searched games of chunk 0 and four held-out games, two of three
  duels an update, three passes: both students from seed 2016's weights, each pass the same
  games' samples (114, 284 and 74 decisions of the searched seat), `searched` taught its six
  corrections at every pass and `replayed` none, their decisions' fingerprints the same at every
  update; a run stopped at 6 updates and launched again went on to 9 through its third pass;
  launched again with other passes it was refused; `taught` from nothing and no passes refused;
  the gate asked the trunk, both students at every pass and the two branches beside, and told
  every pair. Again with the two students at once, asked to stop after their first checkpoint:
  both stopped at 5 updates and the gate did not begin; launched again, both went on to 9, their
  fingerprints at every update those of the students made straight through, then the gate.

## Readings, fixed before it runs

1. **The gate, the mark.** At the 631 large mistakes of the held-out games (the search's lead 10
   points or more), at 32 passes, the share at which `searched`'s first choice is the search's
   answer, less `replayed`'s, the error clustered by game. At three standard errors or more,
   while at the decisions the search kept `searched` gives another first choice than the
   teacher's no more than 1 point more often than `replayed` (gen 2's limit), the corrections
   are taken on from nothing, and the rings follow (reading 4); otherwise the record reads why
   and nothing goes on. The points before 32 passes (1, 2, 4, 8 and 16) are its course, not a
   second way to pass.
2. **Beside, without a mark.** At each point: the chance each gives the search's answer, the
   share under 0.1%, and sureness at the decisions the search kept (the share at 99.9% or more
   by kind), as the search-taught start read them; the same pair in games taught (chunks 0 and
   19, each taught at every pass), whether the corrections were fitted; each student less the
   trunk; and each at 32 passes less the branch of its name from the trunk at its 40 updates:
   from nothing against from the trunk, the confound itself.
3. **At play, before PPO, without a mark.** Each student at 32 passes on the readings' suites at
   its first choice, less the teacher and less the trunk, pairing by pairing on the same deals.
4. **Should the gate pass, PPO.** Each student's last checkpoint as the four runs of a ring at the
   recipe, 4,000 updates of its learner by the search-taught start's command, measured at its
   4,000: `searched`'s ring less `replayed`'s at its first choice, each suite alike, with the
   spread of runs: over by twice the error, the corrections pay after PPO. Beside, each less the
   search-taught start's `teacher` ring by the same command, and the reading along the rings at
   500, 1,000, 2,000 and 4,000 updates as that record read its own.

## Cost

- The two students: 1,280 updates each, at once on one machine; a branch alone on the CUDA
  machine took some 12 seconds an update, its searched games played again by their answers.
- The gate: the held-out games and chunks 0 and 19 played again, each decision asked of 15
  networks, minutes on a card.
- The measures at play: some half an hour a student, as the branches were measured.
- Should the gate pass, two rings of 4,000 updates, some 5 hours each on the CUDA machine.

## Read (2026-12-22)

The two students, the gate and their measures ran on the CUDA machine at c8775596. Both were
taught the same decisions in the same order, their fingerprints alike at all 1,280 updates, every
searched game played again to its digest; the teacher asked again gave the search's first choice
at every decision of the gate. The readings: `analysis/gen-3/search-taught/fresh/gate/told.txt`,
`gate/chunk-0/told.txt` and `gate/chunk-19/told.txt`, the `pass-activate.txt` beside each, and at
play `fresh/at-play.txt` (`scripts/students_play.py`).

1. **The gate: not passed.** At the 631 large mistakes of the held-out games, at 32 passes,
   `searched` takes the search's answer first at 8.40% of them and `replayed` at 6.18%: +2.22 ±
   0.99 points, 2.2 standard errors of the three asked. At the decisions the search kept it leaves
   the teacher's first choice +0.41 ± 0.10 points more often, within the limit. Nothing goes on
   to PPO.

   | `searched` less `replayed`, points | 1 pass | 2 | 4 | 8 | 16 | 32 |
   |---|---|---|---|---|---|---|
   | Held-out games: the search's answer first | −0.16 ± 0.73 | −0.32 ± 0.98 | +1.27 ± 1.00 | +1.27 ± 0.92 | +0.79 ± 0.91 | +2.22 ± 0.99 |
   | Chunk 0, taught first in each pass | +0.15 ± 0.81 | +1.45 ± 0.82 | +0.15 ± 0.91 | +1.74 ± 0.89 | +2.18 ± 1.02 | +6.40 ± 1.19 |
   | Chunk 19, taught last | +2.11 ± 0.87 | +2.26 ± 0.86 | +2.71 ± 0.92 | +3.46 ± 0.95 | +4.07 ± 1.01 | +6.63 ± 1.14 |
   | Held-out games: the chance of the search's answer | +0.57 ± 0.19 | +0.73 ± 0.23 | +1.21 ± 0.31 | +1.16 ± 0.34 | +1.38 ± 0.36 | +2.33 ± 0.38 |
   | Chunk 0: the chance | +0.48 ± 0.21 | +1.06 ± 0.24 | +1.30 ± 0.33 | +2.20 ± 0.33 | +3.58 ± 0.40 | +5.47 ± 0.41 |
   | Chunk 19: the chance | +1.44 ± 0.19 | +2.00 ± 0.24 | +2.40 ± 0.32 | +3.68 ± 0.33 | +4.86 ± 0.39 | +7.03 ± 0.43 |
   | Held-out games, the search's choice kept: another first | −0.04 ± 0.10 | −0.10 ± 0.10 | +0.25 ± 0.11 | +0.24 ± 0.11 | +0.15 ± 0.10 | +0.41 ± 0.10 |

2. **Why: fitted slowly where taught, and a third of that in new games.** Taught again at every
   pass the corrections were kept, not lost, and grew with the passes, but after 32 lessons
   `searched` still takes the search's answer first at only 10.2% and 10.8% of the large mistakes
   it was taught (chunks 0 and 19), `replayed` at 3.8% and 4.2%. In new games the difference is a
   third of that. Neither student began at the teacher: at one pass both leave its first choice
   at 13.7% of the decisions the search kept and take the search's answer at 11% of the large
   mistakes, by not imitating yet; as they come to imitate it `replayed` falls to 6.2% and
   `searched` stays at 8.4%.
3. **The trunk is not told apart as what held the corrections off.** From nothing less the branch
   of its name from the trunk, the search's answer first: at the held-out large mistakes
   `searched` +1.43 ± 1.13, `replayed` +0.00 ± 1.03; in the games taught `searched` +4.07 ± 1.12
   (chunk 0) and +4.22 ± 1.16 (chunk 19). The passes fitted the games taught more; new games
   gained little by them.
4. **What moved, as from the trunk: the chance, and the sureness.** At the held-out large
   mistakes, the chance each network gives the search's answer, and at the decisions the search
   kept, the share at which it gives the teacher's first choice 99.9% or more:

   | | Teacher | Trunk | `replayed` | `searched` |
   |---|---|---|---|---|
   | The search's answer, mean chance | 7.65% | 10.05% | 10.28% | 12.61% |
   | Median | 2.02% | 3.51% | 3.26% | 6.05% |
   | Under 0.1% | 20.9% | 12.8% | 14.1% | 4.4% |
   | Pass to Activate (159): the activation's median chance | 0.61% | 1.12% | 1.28% | 4.43% |
   | Pass to Activate: under 0.1% | 35.8% | 22.6% | 23.3% | 3.1% |
   | Kept, 99.9% or more: chain windows | 37.0% | 28.5% | 29.7% | 19.1% |
   | Main Phase | 6.4% | 3.4% | 3.4% | 2.0% |
   | Battle | 9.7% | 4.7% | 5.2% | 3.3% |
   | Yes or no | 66.5% | 52.6% | 57.0% | 34.2% |

   At the Pass to Activate mistakes the activation is the first choice no more often (+0.00 ±
   2.00 points): its chance rose, the choice did not.
5. **At play, before PPO, without a mark.** Each student less the teacher on the same deals,
   points ± over the pairings:

   | | Teacher | `replayed` | `searched` |
   |---|---|---|---|
   | Pilots | 62.7% | −2.77 ± 0.63 | −2.38 ± 0.65 |
   | Batch seven | 44.3% | −2.44 ± 0.69 | −2.23 ± 0.65 |
   | Gen 2's student | 42.3% | −2.25 ± 0.68 | −2.66 ± 0.67 |
   | Gen 2's champions | 41.6% | −2.66 ± 0.70 | −3.55 ± 0.75 |
   | The lists, against batch seven | 62.4% | −1.89 ± 0.46 | −2.22 ± 0.47 |
   | The unseen lists, against batch seven | 56.1% | −1.52 ± 0.48 | −1.72 ± 0.48 |
   | The unseen lists, against gen 2's student | 53.9% | −1.41 ± 0.49 | −2.20 ± 0.51 |
   | Drawn: pilots | 56.4% | −3.70 ± 0.79 | −5.71 ± 0.75 |
   | Drawn: batch seven | 42.1% | −4.78 ± 0.79 | −7.14 ± 0.77 |
   | Drawn: gen 2's student | 39.4% | −4.33 ± 0.74 | −6.38 ± 0.74 |
   | Drawn: gen 2's champions | 36.8% | −4.15 ± 0.70 | −6.06 ± 0.75 |

   At the first choice, the seven suites alike, `searched` less `replayed` is −0.29 ± 0.22 and
   each some 2 points under the teacher (−2.42 ± 0.23, −2.13 ± 0.23). Drawn, the four suites
   alike, −2.08 ± 0.35: the softer answers cost what they cost from the trunk. Less the branch of
   its name, `searched` −0.56 ± 0.23, `replayed` +0.01 ± 0.23. Less the trunk, −0.27 ± 0.23 and
   +0.02 ± 0.22; drawn, −2.10 ± 0.36 and −0.02 ± 0.36.
6. **Beside: fewer games, taught again, imitate the teacher as well.** The protocol expected the
   students to imitate it less well than the trunk in games they never saw, from fewer distinct
   games: some 45,600, the 20,000 searched and 25,600 of the teacher's own, against its 312,000,
   for about as many lessons. `replayed` leaves the teacher's first choice as often as the trunk
   at the held-out decisions the search kept (6.32 ± 0.16% against 6.38 ± 0.15%) and plays level
   with it.

## Conclusion

Not passed: by the gate's rule the rings do not run. From nothing and taught 32 times, the
search's corrections are fitted slowly in the games taught and carry to new games at a third of
that, 2 points of a hundred large mistakes; what else comes with them, again, is a softer
distribution everywhere, which costs 2 points where the answers are drawn. The trunk was not what
held them off. With this every combination of the search-taught students is read, from the trunk
and from nothing, taught once and 32 times, before PPO and after it, and none moved the large
mistakes past where PPO alone does. The labels were fair: the leads hold where the search does not
know the other player's list, 0.96 ± 0.04 of them
([2026-12-22](2026-12-22-leads-without-the-list.md)). What is left to hold the corrections off is
the network's room, or the number and variety of the games: the same games taught to a network
twice as wide tell the first ([2026-12-22](2026-12-22-search-imitation-16m.md)). Read on
2026-12-23: the wider network keeps more of the corrections in the games taught and no more in
new ones, so the games are the limit.

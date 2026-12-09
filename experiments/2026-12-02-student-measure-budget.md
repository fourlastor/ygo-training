# How small a student's measure can be

**Status:** COMPLETED

**Proposed:** 2026-12-02. The analysis was agreed that day. So was a smaller measure for the
experiment after the 256 students, on the condition that `16m`'s full measure, then running,
read the same way.

**Last updated:** 2026-12-03 (read: a quarter of the games, from the experiment after the 256
students)

The question: how many of a distillation student's measured games can go, its readings still
the full measure's?

## Why

- At 256 decks a student's measure plays 2,664,576 games a checkpoint:
  - each taught deck's suite, 16 games against each of the 514 decks met and 64 against each
    of the 32 held out (10,272);
  - a deck of each cluster of the rest, 4 games against each deck (2,184).
- `16m`'s two checkpoints took some 7 hours of the CUDA machine's card, six measures at once.
  More students are coming, wider ones and later generations, each measured at two points.
- A reading pools some two million games, so the error it prints may be far below what
  deciding it needs.

## Design

- **No new games.** The full measures' games are cut. Every network of a deck plays the same
  deals (`seed + opponent × 10,000 + game`, the seats alternating), and a suite of G games
  plays the first G deals of a longer one. Any set of a measure's deals is a measure that
  could have been played, its networks paired deal by deal.
- **The readings** are those of `tools/deck_clusters.py distilled-report`, on the decks met
  (it reads no game against those held out):
  - reading 1, the gain kept, against three quarters and against half of the champion's;
  - reading 2, the rest of the pool's gain, against half a point lost;
  - the paired comparisons the records read: a student at 4,096 updates over itself at
    2,048, and one student over another.
- **What a gap's spread over the opponents is made of**: the variance of one game's gap
  within an opponent, and the variance of the opponents' true gaps.
- **Smaller measures cut from the full one**, none sharing a game:
  - each taught deck's deals are cut into sets of G, as many of each seat, and its decks met
    into K groups, each cluster's dealt among them;
  - every set with every group is one measure;
  - each design is cut five times;
  - each measure is read as the report reads it, and counted where its verdict is the full
    measure's.
- **The rest of the pool** is projected from its breakdown: its 16 decks are too few to cut.
- **Read first on the 128's two students**: `standard` and `wide`,
  `analysis/many-teachers-128`. Then, as agreed, on `16m` (`analysis/gen2-students-256`)
  before the smaller measure was taken.
- **Tool**: `tools/measure_budget.py` (`tests/test_measure_budget.py`). Reports:
  `analysis/student-measure-budget/` (`report-128.txt`, `report-256.txt`).

## Results (read on 2026-12-02 for the 128, on 2026-12-03 for `16m`)

- **The full measures read again from their games** give the reports' own numbers to the
  last digit.
  - The 128: `standard` −0.34 ± 0.04 points from three quarters, `wide` +0.52 ± 0.03, `wide`
    over `standard` +0.87 ± 0.04. The rest +0.57 ± 0.20 and +0.17 ± 0.17.
  - `16m`: +0.26 ± 0.02 from three quarters at 4,096 updates (keeps it), −0.18 ± 0.03 at
    2,048 (not told apart), 4,096 over 2,048 +0.44 ± 0.02. The rest +0.36 ± 0.19 (holds).
- **A gap's spread over the opponents is the games' noise**: 95% to 98% of it at 16 games,
  on every reading of both measures.
  - One game's variance is 0.10 to 0.13; the opponents' true differences 0.0002 to 0.0003.
  - So the error a reading prints is its measure's noise, falling as the root of the games
    paired: ± 0.025 points at 256 decks, ± 0.035 at 128.
  - Games and decks met trade one for the other: 4 games against every deck and 16 against a
    quarter of them print the same error and agree as often.
  - The errors the smaller measures print match the spread of their values.
- **Smaller measures of the taught decks**, how often a measure's verdict is the full
  measure's:

| A taught deck's games kept | Designs: games against the decks met | `16m`'s three readings | The 128's seven others | The 128's `wide`, 2,048 to 4,096 |
|---|---|---|---|---|
| 40% | 8 against each; 16 against half | 100% | 100% | 100% |
| 20% | 4 against each; 8 against half; 16 against a quarter | 100% | 100% | 85%, 100%, 90% |
| 10% | 2 against each; 4 against half; 8 against a quarter; 16 against an eighth | 90% to 100% | 85% to 100% | 55% to 68% |
| 5% | 1 against each; 2 against half; 4 against a quarter; 8 against an eighth | 70% to 100% | 60% to 100% | 25% to 36% |

  - At 20% the error printed is ± 0.05 points at 256 decks and ± 0.07 at 128.
  - A verdict is lost where its reading lies near its line in the smaller measure's errors:
    - the 128's `wide`, +0.20 ± 0.03 points from 2,048 to 4,096, lies three errors of a 20%
      measure from its line;
    - `16m` at 4,096, +0.26 from three quarters, lies three to four errors of a 10% measure
      from it.
  - A reading five errors or more from its line kept its verdict in every measure.
- **The rest of the pool** has the widest error, ± 0.17 to 0.20 points on 16 decks at 4
  games.
  - Its spread too is the games' noise (95% to 99%).
  - Projected at 64 decks and 4 games: ± 0.09 to 0.10 on both measures, for 131,584 games a
    checkpoint against the decks met.
  - 16 games on 16 decks would print as much for as many games, but more decks stand for
    more of the rest.
- **The held-out case** is read by no reading of the students' report: 32 decks × 64 games, a
  fifth of a taught deck's measure. A champion's report does read it.

## Conclusion

- **A student is measured on a quarter of the games**, from the experiment after the 256
  students. Agreed on 2026-12-02 on this condition, which `16m` met on 2026-12-03:
  - each taught deck plays 4 games against each deck met, none against those held out;
  - the rest of the pool is 64 decks, four of each cluster, each playing 4 games against
    each deck met;
  - at 256 decks that is 657,920 games a checkpoint, 24.7% of 2,664,576;
  - its errors are ± 0.05 points on the taught decks (± 0.025 now) and ± 0.10 on the rest
    (± 0.19 now).
- **Its readings pair a student's four deals with the first four of the start's and the
  champion's sixteen**, as here: the `before` measures are cut to the student's deals.
- **Its limit**: it decides a reading a quarter of a point or more from its line at 256
  decks, five of its errors, as the full measure decides it: every reading of `16m`. A
  reading nearer, as the 128's `wide` from 2,048 to 4,096 (+0.20 points, three errors), is
  decided only some of the time. Such a reading is measured longer, up to the full sixteen
  games of its decks.
- **Unchanged**: the 256 students are measured as designed, and the champions' measures as
  ever.

## Next

- The next distillation's design takes the smaller measure. Three things are to be built:
  - its suites (4 games, no held-out case);
  - the rest's 64 decks (`tools/deck_clusters.py others`, four of each cluster);
  - the report's cut of the `before` measures to the student's deals.

  Built on 2026-12-09 (`tools/deck_clusters.py`: `cut-suite`, `others --per-cluster`,
  `suite --held-games 0`, and `shares` cut to the first deals), for
  [the tail's trial](2026-12-03-self-play-tail.md) and the distillation of every deck. A
  champion's first four deals, played again on the processor against twelve decks, ended all
  48 games as its measure had.
- Not tried:
  - measuring in rounds and stopping once a reading is decided, corrected for looking more
    than once;
  - a quick proxy for the measure, checked against it.

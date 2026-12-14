# A value in place of a play's end: could the search stop its plays some turns on?

**Status:** COMPLETED

**Proposed:** 2026-12-12, once the levers of [the network search](2026-11-29-network-search.md)
were read from its run in place. Agreed and built the same day, as a check run beside a search
that changes none of its answers.

**Last updated:** 2026-12-14 (read on 2026-12-13: a screen two turns on meets the rule at 0.30
of the search's decisions, and the screens find leads the search's test cannot tell; confirmed on
seed B's network search on 2026-12-14: the rule's screen meets all three there, 1.37 L at 0.38 of
the decisions; built the same day as a search by the screen alone, `--screen`, and agreed as what
the search measures)

The questions:
- How well does a champion's value, read one, two or three turns after an answer, tell how the
  play from that answer ends?
- How much of the search's lead would a search find if its plays stopped there, with the value
  read in place of the end, and at what cost?

## Why

- **What a search costs.** The search of `game-0104`'s champion at 960 updates
  (`analysis/network-search/inplace-960.json`, the search of 2026-11-30 run again in place,
  alike to the digit) plays some 187 million decisions:
  - 514 games;
  - 61.1 decisions searched a game;
  - 41.6 plays a decision;
  - 142.7 decisions a play.

  The first three numbers are tight. Replaying the tool's rules on its recorded results
  (`analysis/network-search/scripts/search_levers.py`), each cut loses the lead about as fast
  as it saves plays:

  | Cut | L kept, of 9.33 | Plays kept |
  | --- | --- | --- |
  | the four likeliest answers | 6.6 | 84% |
  | stage 1 in 4 worlds | 6.5 | 62% |
  | stage 2 to 16 worlds | 6.4 | 77% |

  The fourth, a play's length, is spent mostly after the answer has done what it does: every
  play goes on to the game's end.
- **A value in its place.** The champion's value head predicts, from the seat's view, how its
  own play ends: +1 a win, −1 a loss. Read some turns after the answer, it would stand in for
  the rest of the play, at the cost of a play to that turn. This check reads whether it tells
  the ends well enough to choose by. The answers chosen are still judged by plays to the end.
- **The game's own world as the judge, considered the same day.** Judged by its result in the
  game's own world alone, a decision where no answer changes that result scores exactly 0 and
  needs no search. These figures are read from the in-place search:
  - **Cheaper a game.** The answers end apart in 19.5% of a decision's worlds, so a game costs
    2.8 times less.
  - **The real games' gain.** In the game's own world, a game's leads add up exactly to its
    result searched less its result plain: between the decisions the search left, the searched
    game is the plain play that each lead was played on with. So this judge is the real games'
    gain, +8.17 ± 1.87 points, against the fresh worlds' +9.33 ± 0.93: the dealt worlds do not
    measurably flatter the search.
  - **Twice the error.** A single deal reads each lead as a whole win, a whole loss or nothing.
    At the decisions the search left, the answers end apart in 22% of the worlds, for a lead of
    +4.5 points. The judge's precision would take some 2,100 games, about 1.4 times the cost.
  - **The deal as a filter only.** Searching only the decisions whose answers end apart in the
    game's own world, and judging their leads in fresh worlds still, keeps about a third of L
    (32%): most of a decision's lead lies in deals other than the one played.

  Neither is a lever.

## Design

- **The search, as the in-place search ran it** (`tools/network_search.py play`):
  - `game-0104`'s champion at 960 (`runs/cluster-champions/game-0104-clusters-mean/960.pt`),
    against batch seven at 3,840, held;
  - its suite's 514 games against the decks met, seed 2012;
  - the same stages, rule and judge.

  It runs on the engine from 9d96da8, so its games against game-0292 and game-0365 may differ
  from the in-place run's. The others are expected alike to the digit.
- **What is recorded beside it** (`--horizons 1 2 3`). Each play the search makes records the
  champion's value at three points: its seat's first decision in a turn one, two and three
  turns after the decision searched (the turn is read from the input). Beside each value, the
  number of decisions the play had made there, and the play's result. A play that ends before
  a horizon counts its end there.
- **A screen for each horizon**: the search's stages and rule, run on those values in place of
  the results.
  - Stage 1 is the search's own 8 worlds.
  - Its stage 2 takes the first choice and the two best of the answers whose values beat it to
    32 worlds. Answers the search itself did not take there are played to 32 worlds for the
    screen alone.
  - It leaves the first choice only for an answer that leads it by 1.645 standard errors over
    the same worlds.
  - Its answer is judged beside the first choice in the search's 32 fresh worlds, played to the
    end.
- **Each screen at nine settings**, replayed from the same plays: a bar of 1.645, 2.326 or
  3.090 standard errors, each with a least lead of 0, 1 or 2 points of chance. The run's own
  screens are the first; a stricter setting only drops answers they took, each judged already,
  or rarely takes another, counted apart where it was not judged.
  - **Why a least lead.** A trial of the tool on the suite's first six games found the reason.
    Two answers that come to almost the same position, such as another copy of a card or two
    orders that meet, read almost the same values in every world. A lead of a hundredth of a
    point then stands many standard errors clear. A quarter of the screens' leaves were such,
    each judged at exactly nothing, at the cost of 64 plays to the end.
  - **The judgement's cost.** In that trial a screen left the first choice far more often than
    the search (81 times at one turn against 11), and at one turn its judgement cost more than
    all its stopped plays. So the stricter settings are read for what they save as well as what
    they keep.
- **The search is untouched**: its answers, results and judgement are those it makes alone, and
  its game follows its own answers (`tests/test_network_search.py`). Every play still goes to
  the end. What a screen would cost if its plays stopped at the horizon is counted from the
  decisions recorded there.

## Readings, fixed before they run

`tools/network_search.py report` gives them beside the search's own.

1. **How the value tells the end**, by horizon:
   - the share of plays that come to the horizon, and at how many decisions, against a play's
     length;
   - how much of the results' spread the value, read as a chance, accounts for (r²), and its
     correlation with them;
   - where an answer's end and the first choice's differ in the same world, how often their
     values differ the same way.
2. **What each screen finds**, at each of its nine settings:
   - its leads judged in the fresh worlds, summed game by game (Lh), with its standard error and
     its share of the search's L on the same games;
   - its gain over the search's, game by game;
   - its F;
   - where it leaves the first choice, against the search: the same answer, another answer, or
     a decision where the search kept the first choice; and where it keeps the first choice the
     search left.
3. **What it would cost**, at each setting: the decisions its plays would make, each stopped at
   the horizon or at its end, with its judgement played to the end, against the search's own.

## What it decides (agreed on 2026-12-13, before it ran)

- **A screen to build**: the cheapest of the 27 screens (three horizons, each at nine settings)
  that meets all three:
  - its Lh is at least nine tenths of L;
  - its F is within 5 points of the search's;
  - it costs no more than half the search's decisions.

  The cheapest of many flatters itself, so it is confirmed on a second search before it
  replaces the full search. The search's plays then stop at its horizon. That needs a change to
  the pool, which cannot yet stop a play part way.
- **Not a lever**: no screen reaches three quarters of L at half the decisions or fewer.
- **Between the two**: the readings decide.

## Results (read on 2026-12-13)

`analysis/network-search/value-960.json` and `.txt`.

**The search is the in-place run's.** Its answers, first choices, answers taken and stage leads are
alike game by game and decision by decision, and the network's chances agree within 1.5e-5. One
judged lead of the 1,071 differs, by one fresh world of 32, at a game against game-0411 (−0.006
points on L). The games against game-0292 and game-0365 are alike. L is +9.33 ± 0.93 points a game,
F 79.0%, at 188.8M decisions (its stages 177.8M, its judgement 11.0M). The report had told the
search's lead for each 1,000 games played on over the screens' plays as well, 1.621 points; its own
plays give 3.624 (corrected in b536d210).

**1. How the value tells the end.**

| | 1 turn | 2 turns | 3 turns |
| --- | --- | --- | --- |
| Plays that come to the horizon | 95% | 92% | 81% |
| Decisions to it, of a play's 141.2 | 16.1 | 26.4 | 46.1 |
| r² of the results | 0.468 | 0.490 | 0.526 |
| Correlation | 0.685 | 0.701 | 0.726 |
| On the results' side, where an answer's end and the first choice's differ | 61.2% | 64.8% | 72.1% |

The last row is over the 176,967 worlds where they differ.

**2 and 3. What each screen finds, and what it would cost.** A screen is named by its horizon, its
bar in standard errors and its least lead in points of chance. Its leads are judged in the search's
fresh worlds and summed game by game. Its decisions are those of its plays, each stopped at the
horizon or at its end, and of its judgement, played to the end.

| Screen | Lh, points a game | Over the search | F | First choice left (where the search kept it) | Kept where the search left | Decisions, of the search's | The rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 turn, 1.645, 0 | +8.94 ± 1.74 (0.96 L) | −0.39 ± 1.71 | 70.8% | 8,903 (8,344) | 512 | 104.8M, 0.56 | fails F and the cost |
| 1 turn, 1.645, 1 | +9.57 ± 1.64 (1.03 L) | +0.24 ± 1.60 | 70.0% | 4,359 (3,891) | 603 | 66.8M, 0.35 | fails F |
| 1 turn, 1.645, 2 | +9.84 ± 1.44 (1.06 L) | +0.52 ± 1.38 | 69.0% | 3,179 (2,755) | 647 | 55.3M, 0.29 | fails F |
| 1 turn, 2.326, 0 | +8.64 ± 1.64 (0.93 L) | −0.68 ± 1.60 | 75.3% | 7,650 (7,162) | 583 | 95.2M, 0.504 | fails the cost |
| 1 turn, 2.326, 1 | +9.14 ± 1.55 (0.98 L) | −0.19 ± 1.52 | 74.8% | 3,697 (3,295) | 669 | 60.9M, 0.32 | meets all three |
| 1 turn, 2.326, 2 | +9.67 ± 1.36 (1.04 L) | +0.34 ± 1.30 | 73.6% | 2,718 (2,350) | 703 | 51.3M, 0.27 | fails F |
| 1 turn, 3.09, 0 | +6.60 ± 1.55 (0.71 L) | −2.73 ± 1.55 | 77.7% | 6,551 (6,144) | 664 | 86.2M, 0.46 | fails Lh |
| 1 turn, 3.09, 1 | +7.21 ± 1.47 (0.77 L) | −2.12 ± 1.48 | 76.8% | 3,074 (2,746) | 743 | 55.2M, 0.29 | fails Lh |
| 1 turn, 3.09, 2 | +7.75 ± 1.27 (0.83 L) | −1.58 ± 1.25 | 74.8% | 2,234 (1,939) | 776 | 46.9M, 0.25 | fails Lh |
| 2 turns, 1.645, 0 | +14.45 ± 1.62 (1.55 L) | +5.13 ± 1.53 | 78.0% | 7,262 (6,719) | 528 | 108.1M, 0.57 | fails the cost |
| 2 turns, 1.645, 1 | +14.78 ± 1.54 (1.59 L) | +5.46 ± 1.44 | 77.0% | 3,557 (3,082) | 596 | 75.0M, 0.40 | meets all three |
| 2 turns, 1.645, 2 | +15.08 ± 1.39 (1.62 L) | +5.75 ± 1.26 | 76.6% | 2,751 (2,318) | 638 | 67.4M, 0.36 | meets all three |
| 2 turns, 2.326, 0 | +12.42 ± 1.42 (1.33 L) | +3.09 ± 1.34 | 79.6% | 5,779 (5,341) | 633 | 96.3M, 0.51 | fails the cost |
| 2 turns, 2.326, 1 | +12.78 ± 1.33 (1.37 L) | +3.45 ± 1.23 | 78.0% | 2,683 (2,299) | 687 | 67.2M, 0.36 | meets all three |
| 2 turns, 2.326, 2 | +13.13 ± 1.23 (1.41 L) | +3.81 ± 1.11 | 77.3% | 2,117 (1,762) | 716 | 61.7M, 0.33 | meets all three |
| 2 turns, 3.09, 0 | +10.23 ± 1.26 (1.10 L) | +0.90 ± 1.20 | 82.6% | 4,493 (4,153) | 731 | 85.1M, 0.45 | meets all three |
| 2 turns, 3.09, 1 | +10.67 ± 1.19 (1.14 L) | +1.34 ± 1.12 | 81.4% | 1,931 (1,637) | 777 | 60.0M, 0.32 | meets all three |
| 2 turns, 3.09, 2 | +11.02 ± 1.11 (1.18 L) | +1.69 ± 1.01 | 80.7% | 1,512 (1,242) | 801 | 55.9M, 0.30 | meets all three |
| 3 turns, 1.645, 0 | +16.95 ± 1.44 (1.82 L) | +7.63 ± 1.14 | 76.3% | 4,517 (4,021) | 575 | 116.7M, 0.62 | fails the cost |
| 3 turns, 1.645, 1 | +17.24 ± 1.42 (1.85 L) | +7.91 ± 1.10 | 75.8% | 2,498 (2,020) | 593 | 95.9M, 0.51 | fails the cost |
| 3 turns, 1.645, 2 | +16.91 ± 1.41 (1.81 L) | +7.59 ± 1.07 | 75.8% | 2,113 (1,654) | 612 | 91.6M, 0.49 | meets all three |
| 3 turns, 2.326, 0 | +12.35 ± 1.20 (1.32 L) | +3.02 ± 0.95 | 77.4% | 2,775 (2,445) | 741 | 101.6M, 0.54 | fails the cost |
| 3 turns, 2.326, 1 | +12.66 ± 1.15 (1.36 L) | +3.34 ± 0.90 | 77.2% | 1,404 (1,086) | 753 | 85.8M, 0.45 | meets all three |
| 3 turns, 2.326, 2 | +12.58 ± 1.15 (1.35 L) | +3.25 ± 0.87 | 77.5% | 1,210 (898) | 759 | 83.4M, 0.44 | meets all three |
| 3 turns, 3.09, 0 | +9.08 ± 1.00 (0.97 L) | −0.25 ± 0.84 | 75.7% | 1,804 (1,609) | 876 | 92.3M, 0.49 | meets all three |
| 3 turns, 3.09, 1 | +9.40 ± 0.96 (1.01 L) | +0.07 ± 0.79 | 75.9% | 782 (595) | 884 | 79.3M, 0.42 | meets all three |
| 3 turns, 3.09, 2 | +9.40 ± 0.97 (1.01 L) | +0.07 ± 0.78 | 76.4% | 671 (487) | 887 | 77.9M, 0.41 | meets all three |

**By the rule.** Fourteen of the 27 meet all three. Every one-turn screen but one fails:
- at the bar of 3.09, its Lh is under nine tenths of L;
- at the bar of 1.645, and at 2.326 with a least lead of 2, its F is more than 5 points under the
  search's (69.0% to 73.6%);
- the one left at 2.326 with no least lead costs just over half.

The cheapest of the fourteen reads **two turns on, at a bar of 3.09, with a least lead of 2
points**:
- 55.9M decisions, 0.296 of the search's (its stages 41.4M, its judgement 14.5M);
- Lh +11.02 ± 1.11 points a game, 1.18 L, +1.69 ± 1.01 over the search, not told apart;
- F 80.7%;
- it leaves the first choice at 1,512 decisions, 1,242 of them where the search kept it, and keeps
  it at 801 of the search's 1,071.

So the verdict is a screen to build, confirmed on a second search before it replaces the full
search.

**What the screens show of L.** At two and three turns no screen finds less than the search,
within its error (0.97 to 1.85 L). At the search's own bar they find far more: 1.55 to 1.85 L, 5.1 to 7.9 points a game over the
search, 3.4 to 7.2 standard errors. Their leads are judged as the search's are, by plays to the end
in worlds no stage dealt: the stages deal worlds 0 to 31, the judgement 32 to 63. So these are leads
the search does not find, and most lie where it kept the first choice.

The search's test explains it, read from the same plays. Over the 32 worlds of its second stage, the
standard error of an answer's paired lead over the first choice, at the median, is:

| Read by | Standard error | Lead a bar of 1.645 needs |
| --- | --- | --- |
| The results (two answers' results differ in 21% of these worlds) | 7.7 points | 12.7 points |
| The value one turn on | 1.0 | 1.7 |
| The value two turns on | 1.4 | 2.4 |
| The value three turns on | 2.5 | 4.2 |

The leads only the screens find are small and many. Two turns on, at a bar of 3.09 with a least lead
of 2, the 1,242 of them average 2.0 points each and add +4.92 points a game. At the bar of 1.645, the
2,318 of them average 1.6 points and add +7.41. Three turns on at that bar, 1,654 of them average
2.6 points and add +8.39. The search's own 1,071 average 4.5 points each in the fresh worlds, a
third of what its bar asks of a lead at the median: most of what it reads in 32 worlds is noise.

So L, as the search reads it, is what its test can tell from 32 worlds. It is not all that the
network leaves with what it knew. A value one turn on tells small leads best but the end worst, and
its screens leave the first choice for answers that lead less: Lh 0.71 to 1.06 L, F 69.0% to 77.7%.
At two and three turns, F stays near the search's, 75.7% to 82.6%. The share of the lead in answers
under 5% belongs to the network, not to the instrument.

## Conclusion

A champion's value read two turns after an answer is good enough to choose by. Its screen, judged
by plays to the end, finds the search's lead at less than a third of the search's decisions. Looser,
it finds much more at about a third of them. The search's L is a floor.

## The second search (read on 2026-12-14)

Seed B's network at 16,000 updates of [the run from nothing](2026-12-11-from-nothing-tournament-lists.md),
searched on `quickdraw-plant` against batch seven held (514 games,
`analysis/gen-3/from-nothing/seed-2016/search/16000/network.txt`): L +12.78 ± 1.01 points a game,
F 81.8%, its plays 176.7M decisions. The screens' plays stopped at three turns.

**1. How the value tells the end**, over the search's plays and its judgement's that reach the
horizon:

| | 1 turn | 2 turns | 3 turns |
| --- | --- | --- | --- |
| Plays that come to the horizon | 91% | 88% | 70% |
| Decisions to it, of a play's 120.4 | 14.7 | 26.6 | 48.2 |
| r² of the results | 0.154 | 0.210 | 0.271 |
| Correlation | 0.490 | 0.522 | 0.555 |
| On the results' side, where an answer's end and the first choice's differ | 66.3% | 69.7% | 76.7% |

The last row is over 112,230 worlds. This network's value tells the end less well than the
champion's (r² 0.468 to 0.526), and reads its chances low against batch seven: 0.69 to 0.71 told
where 0.76 to 0.79 were won, the champion's 0.44 told where 0.45 were.

**2 and 3. The rule's screen**, two turns on at a bar of 3.09 with a least lead of 2 points:
- Lh +17.48 ± 1.39 points a game, 1.37 L, +4.70 ± 1.17 over the search; five of its answers
  not judged, counted as the first choice's;
- F 82.4%, against the search's 81.8%;
- its plays and judgement 66.9M decisions, 0.38 of the search's.

**It meets all three.** Eight of the 27 do: the two-turn screens but those with no least lead at
bars of 1.645 and 2.326 (0.60 and 0.54 of the decisions), and one turn on at 3.09 with a least lead
of 2 (0.90 L, F 77.3%, 0.36), which fell short of nine tenths of L on the champion's search. Every
three-turn screen costs over half the search's decisions (0.51 to 0.66): the plays are shorter
here, 120.4 decisions against 141.2. At the search's own bar the screens again find far more:
two turns on +21.38 ± 1.57 (1.67 L, +8.60 ± 1.34 over the search), three turns on +24.22 ± 1.47
(1.90 L, +11.44 ± 1.06). Here too the search's L is a floor.

## What follows

- **The second search** (read on 2026-12-14, above: the rule's screen confirmed, so it is built).
  Seed B's network search at 16,000 runs with the same check beside it
  (`HORIZONS="1 2 3"`, `experiments/commands/from-nothing-search.sh`). Its own readings are
  unchanged, as here. A play made for the screens alone goes only as far as the furthest horizon
  one reads it at (`Pool::stop`): the screens' stages, answers, judgements and values are those of
  plays to the end, but how well the value tells a play's end (reading 1) is read over the plays
  that reach it, the search's own and the judgement's. If the two-turn screen at 3.09 with a least
  lead of 2 meets all three there, it is built.
- **Built on 2026-12-14**: a search by the screen alone, `tools/network_search.py play --screen`
  (with no numbers the screen agreed here; or `--screen TURNS BAR LEAST`, the least lead in
  points), and `SCREEN=agreed` in `experiments/commands/from-nothing-search.sh`. Its stages are the
  screen's, every play of theirs dropped at the horizon (`Pool::stop`) or ended before it; where it
  leaves the first choice, its answer is judged beside it in the fresh worlds played to the end, as
  the search's is; its plays keep their values as the check's do. On the same plays it takes the
  answer, and finds the judged lead, that the screen beside a search takes and finds
  (`screen_pick`, which read the screens here; `tests/test_network_search.py`, through the pool as
  well). For the rule's screen that is 0.30 of the search's decisions here and 0.38 on seed B's
  (66.9M against the search's own 176.7M, 1,732 decisions a searched decision against 4,576). The
  check costs more, since it makes the search's plays beside the screens': here 414M decisions with
  three screens, against the search's 189M. Of the 226M it adds, the screens' plays past their
  horizon are 92M, which the stop saves (to 1.71 times the search's); their plays up to it, 33M,
  are what the screens read; and the judgement of their answers, 101M, is the measurement, played
  to the end.
- **What the search measures** (agreed on 2026-12-14): the rule's screen, two turns on at 3.09 with
  a least lead of 2, rather than a screen that finds more (two turns on at 1.645 with a least lead
  of 2 finds 1.62 L at 0.36 of the decisions). Its L does not compare with a search's by results.
  Of the searches read so far, the screen's reading is there for `game-0104`'s champion at 960 and
  seed B's network at 16,000, from the check beside them (1.18 L and 1.37 L); `game-0104`'s
  champion at 15,360 and gen 2's champion of quickdraw-plant were searched by results alone, and a
  reading set beside them is made by the search with the screens beside it.

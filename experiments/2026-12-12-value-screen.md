# A value in place of a play's end: could the search stop its plays some turns on?

**Status:** FUTURE

**Proposed:** 2026-12-12, once the levers of [the network search](2026-11-29-network-search.md)
were read from its run in place. Agreed and built the same day, as a check run beside a search
that changes none of its answers.

**Last updated:** 2026-12-13 (its readings and rule agreed before it ran)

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

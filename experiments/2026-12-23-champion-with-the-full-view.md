# A champion shown all a player can tell: are its large mistakes for want of information?

**Status:** FUTURE

**Agreed:** 2026-12-23, the day it was proposed, once PPO's own credit was read to point at the
search's answers while the networks move away from them.

**Last updated:** 2026-12-23 (designed and built, its readings fixed; put off the same day, until it
was understood why the networks do not tell their large mistakes from the rule, which has been read
since: not for want of this view ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)). The
view is wanted in any case)

The question: the X-Saber champion from nothing leaves its search 0.75 large mistakes a game, and so
does the network of every list with that deck. Does the same champion leave fewer where its network
is shown all a player can tell of the duel?

## Why

- **The credit is not at fault.** At a finished network's large mistakes PPO's own credit says the
  search's answer is the better ([2026-12-23](2026-12-23-credit-at-the-mistakes.md)), and it said so
  on the way while the network moved to the mistake
  ([2026-12-23](2026-12-23-credit-along-the-run.md)). What moved the odds was not the credit there,
  and it moved them as much where the usual answer was right: the network does not tell the exceptions
  from the rule.
- **What it is not shown comes first.** Two positions that differ only in what no view shows are one
  to the network, and nothing it is trained on parts them. The view that shows a player's whole
  knowledge of the duel is built (`train --seat-view full`,
  [gen 3's candidates](../docs/gen-3-candidates.md), 22) and no network has been trained on it.
- **What is known says to expect little.** At the 631 large mistakes of the search-taught start's
  held-out games, against the other decisions of the same game and kind, any of the first ten gaps
  counted is there at 177, 170 ± 9 expected
  (`analysis/gen-3/blind-spots/large-mistakes-within-a-game.txt`). Some twenty were asked one by one;
  most are there no more often than expected, among them what the other player activated this turn
  (171, 177 ± 10) and the age of their Set cards. Those that are: a monster of theirs Summoned this
  turn (101, 69 ± 6), one whose effect was used this turn (56, 41 ± 5), their Xyz materials (26, 18 ±
  3). Were every one above its expectation a mistake made for want of it, that would be a tenth of
  the mistakes at most, and what this run can tell is a fifth. Read since, on searched games: taught
  the search's leads, a network tells the mistakes from the rule no better with this view than with
  the champions', −0.3 ± 0.9 points of a hundred from nothing and +0.7 ± 0.4 from a trained one
  ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)).
- **Why it is run all the same.** That count finds only what is missing at the decision itself, and
  not what a network shown it all along would have learned to look at. Gen 3 is to take the view
  whatever is read here, as it is right and costs no speed, and this is its first training. And the
  answer decides what is tried next at these mistakes: more of such positions to train on, or a
  network that thinks longer, are dearer, and neither is worth building while the input might be the
  cause.
- **On one deck,** as the champion makes the mistakes the network of every list makes (the same one at
  68% to 69% of either's, [2026-12-22](2026-12-22-champion-from-nothing.md)) for a quarter of the
  duels, and X-Sabers rather than Heralds, whose champion leaves fewer to count (0.58 a game).

## Protocol

- **One champion with one change.** X-Sabers (`tl-00151`) from nothing, seed 2016, 4,000 updates, a
  checkpoint every 500: all as the first champion of that deck
  ([2026-12-22](2026-12-22-champion-from-nothing.md)), with `--seat-view full` in place of `kept`. It
  is read beside that champion.
- **What comes with it.** Both seats of its duels are shown the view, its past selves too. No pilot
  sits beside such a seat: the zones its cards go to are drawn at random, where a pilot places the
  other champion's. The network has the inputs the view adds (2.50 million parameters for 2.38), so
  the same seed does not give it the same first weights: the two are two runs, not one told more.
- **Measured** as the other was, on the same deals: against each of the 613 lists, 16 games each, the
  recipe's network at 32,000 updates in the other seat at 500, 1,000, 1,500, 2,000, 3,000 and 4,000,
  and batch seven and gen 2's student as well at 1,500 and 4,000.
- **Searched** as the other was at 4,000: a game against each list on the same deals, by the same
  screen, the recipe's network at 32,000 in the other seat.
- **Not asked:** what other networks would play at its mistakes. A decision is shown as one seat is
  shown it, and no other network has this view.
- **Built:** the launcher's part `full` (`experiments/commands/champion-from-nothing.sh`) and the
  report, `tools/full_view_report.py`. Tried end to end at tiny scale on eight lists: both champions,
  their measures, their searches and the report.

## Readings, fixed before it runs

1. **Does it leave fewer large mistakes?** Those a game, judged ten points or more behind in fresh
   worlds, the full view's champion less the other, game by game on the 613 deals, by those games'
   error (some 0.05).
   - *Fewer:* under zero by three standard errors.
   - *Not told apart:* not under zero by two, told with the most it could be.
   - *Perhaps:* between the two. Both are then searched again on other deals (of seed 7012, a game
     against each list), and it is read once more on all 1,226 games; what it reads then stands.

   Two runs of one recipe lay no further apart than their games' error so far: five pairs of networks
   of every list, each searched on the same 514 deals, differed by 0.045 at the root mean square, with
   errors of 0.05 to 0.07. Once the second champion of the kept view is searched (seed 2020), how far
   the two champions lie apart is told beside this, and the full view's less their mean.

   Told with it, without a mark: how many fewer as many points stronger explain. The recipe's own
   network left 0.02 fewer a game for each point more it won at its first choice, from 2,000 to 32,000
   updates ([2026-12-19](2026-12-19-recipe-to-32000.md)). Fewer by more than that is a view that goes
   at these mistakes; by no more, one that makes a better player all round. The mark does not take it
   away: a champion that makes fewer of them is the stronger for it.
2. **Is it stronger?** Without a mark, at each point, as one run stands for each. Five networks of
   every list lie 2.6 points about each other with this deck at 4,000 updates, so that under some 7
   points nothing is told.
3. **What else its search tells,** without a mark: the gain, the lead judged a game and a hundred
   decisions, the large mistakes at chain windows and those of passing where the search activates.

## What it decides

- *Fewer:* what the network was not shown is part of the cause. The network of every list is trained
  with the full view next, from nothing by `taken`'s recipe, and its search read against `taken`'s.
- *Not told apart:* less than a fifth of these mistakes, more likely a tenth or less, are for want of
  information. Gen 3 takes the view all the same, and the two other ways come up: duels begun where a
  search found such a mistake, and a network that thinks longer before it answers.
- *Stronger or weaker by more than two runs may lie apart:* the view is read on a second seed before
  gen 3 takes it.

## Cost

Six hours of the CUDA machine: 4.8 for the champion at the pace of the first one, a quarter of an
hour for its eleven measures, an hour for its search. Two more where reading 1 asks for other deals.

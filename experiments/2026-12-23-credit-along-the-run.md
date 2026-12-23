# What did PPO's credit say while a network moved toward its mistakes?

**Status:** COMPLETED

**Proposed:** 2026-12-23, once PPO's own credit was read to point at the search's answers at the
mistakes of two finished networks ([its record](2026-12-23-credit-at-the-mistakes.md)). A
measurement: it trains nothing.

**Last updated:** 2026-12-23 (read the same day: the credit was right all the way, and it was not what
moved the odds; the network grows surer of its first answers everywhere, right or wrong, and unlearns
some of these mistakes later)

The question: networks trained from nothing move toward their large mistakes. At the 378 the search
found in the entropy arm at 4,000 updates, four other networks play the search's answer at 19.2% of
them after 500 updates and at 10.6% after 4,000, and the mistake at 57.6% and 74.1%. At a finished
network's mistakes its credit says the search's answer is the better, by some 80% of what it is worth.
Did it say so while the network was moving away from it? If it did, the lesson was there and lost to
others. If it did not, either the estimate was wrong then, or the mistake was the right answer for the
weaker player the network was.

## Why

- **The answers were not rare at first.** After 500 updates the four networks gave them a chance of
  18.8% on average. That a finished network hardly draws them (2% at the median) is what training made
  of them, not where it began.
- **What an answer is worth depends on who plays on.** A card held back is worth little to a player who
  wastes it later. At a chain window of far older networks the drift from a pilot's play had made
  itself right: the later network's own play no longer lost by it
  ([2026-09-28](2026-09-28-archetype-fix-rebaseline.md)).
- **The three ways ask for different things**, as told below, and none of them is a guess that a run
  could settle more cheaply.

## The plays

- **The decisions:** the 378 large mistakes the search found in the entropy arm at 4,000 updates (seed
  2016, `analysis/gen-3/from-nothing/dials/entropy/seed-2016/search/4000/network-screened.json`), and
  200 of the decisions where it kept the first choice, drawn, each with the likeliest other answer.
- **The networks:** the same run at 500, 1,000, 2,000, 4,000, 8,000, 16,000 and 32,000 updates (the
  last from `recipe-32000`, which is this run gone on). All were shown the same view.
- **Played on** as in the record before: from each position the network has both seats, draws every
  answer from its chances in the duel's own world and reads its own values, 8 draws with the search's
  answer given, the 4,000-update network's first choice given (the mistake), and its own draw given.
  Eight in place of 16: what a mean errs by is mostly how decisions differ (16.5 points, against 7 of
  the draws' noise at eight).
- **The tool:** `tools/credit_at_mistakes.py`, `play` with `@CHECKPOINT` behind the search, and `along`.

## Readings (fixed on 2026-12-23, before it was run)

T and E are the search's answer less the mistake, as in the record before: by the duels' ends, and by
the returns at λ = 0.95.

1. **What did the credit say on the way?** At 500, 1,000 and 2,000 updates, each network by itself:
   - *Credit right:* E above zero by three standard errors.
   - *Credit at fault:* T above zero by three, and E not by two.
   - *Mistake right:* neither above zero by two.
   - *Weak* otherwise.

   The answer is what two of the three say. *Credit right:* other lessons pull the network away.
   *Credit at fault:* its estimate misled it. *Mistake right:* the mistake was right for a weaker
   player. *Mixed* where no two agree, or two are weak.
2. **Do the odds move as the credit says?** From 500 to 4,000 updates, the change of the odds between
   the two answers at each mistake, on the mean of the credit at 500, 1,000 and 2,000, between
   decisions whose odds started alike, the draws' noise taken out of the credit. *It does* where the
   slope is above zero by three standard errors, *it does not* where it is not by two, *it may*
   between. Beside it, what moved the odds where the credit said nothing: *something else pulls to the
   mistake* where that is below zero by three.

Told beside, without a mark: the same at the kept decisions; from 4,000 to 32,000, and step by step;
and at the same decisions a network whose own mistakes did not choose them, the both arm of seed 2012
at 500, 1,000, 2,000 and 4,000.

**What the choice of the decisions does.** They are where the 4,000-update network was wrong, so its
odds stand on the mistake's side by the choice, and some of the movement toward it is that choice. It
does not touch what the earlier networks' credit says. The kept decisions were chosen by the same
network's first choice, and the other network's odds were not chosen at all: what moves theirs is read
against these.

What each would point to:

- *Other lessons pull it away:* the network does not tell these positions from the many where its
  usual answer is right. What would help is what lets it tell them apart, or more of such positions in
  what it trains on; no better estimate would.
- *Its estimate misled it:* the value head of a young network, and what it could be given at the start.
- *The mistake was right for a weaker player:* the lesson was sound when it was learned and is unlearned
  slowly. Then what is slow is the unlearning, and what the later steps say of it comes up.
- *The credit moves the odds:* the mistakes are on their way out, at the pace of the push: more of such
  decisions, or longer runs.

## Cost

Some 10,600 plays a network, seven minutes on a fifth of the development machine's card: 47 minutes for
the run's seven networks, 27 for the other's four.

## Read on 2026-12-23

`analysis/gen-3/credit-along-the-run` (`to-4000.json`, `after-4000.json`, `control.json`, their
reports, and `scripts` for what is told beside the marks). All 378 mistakes and 200 kept decisions,
in 304 games, each played again to its digest.

At the mistakes, the search's answer against the mistake; the odds the natural logarithm, their mean:

| Network | Plays the search's | The mistake | Odds | T, the ends | E, as PPO |
| --- | --- | --- | --- | --- | --- |
| the run, 500 | 19.8% | 56.6% | −1.51 | +4.3 ± 1.3 | +4.0 ± 0.8 |
| 1,000 | 12.2% | 70.6% | −2.23 | +5.6 ± 1.4 | +5.2 ± 0.8 |
| 2,000 | 7.7% | 78.6% | −2.91 | +6.6 ± 1.4 | +6.5 ± 1.0 |
| 4,000, the one searched | 0% | 100% | −3.45 | +9.7 ± 1.4 | +8.3 ± 0.9 |
| 8,000 | 14.8% | 71.7% | −2.89 | +7.8 ± 1.3 | +7.9 ± 0.9 |
| 16,000 | 16.1% | 69.6% | −2.61 | +8.0 ± 1.3 | +8.1 ± 0.9 |
| 32,000 | 21.7% | 58.7% | −1.98 | +6.0 ± 1.5 | +7.5 ± 0.9 |
| the other run, 500 | 17.5% | 61.1% | −1.69 | +3.9 ± 1.2 | +4.2 ± 0.7 |
| 1,000 | 13.2% | 67.5% | −2.12 | +4.5 ± 1.3 | +4.8 ± 0.8 |
| 2,000 | 9.5% | 75.1% | −2.32 | +6.5 ± 1.3 | +6.1 ± 0.9 |
| 4,000 | 11.1% | 74.3% | −2.44 | +7.9 ± 1.5 | +6.6 ± 0.9 |

1. **Credit right, at all three:** other lessons pull the network away. So it is in the run whose
   mistakes did not choose the decisions.
2. **The credit does not move the odds, and something else pulls to the mistake.** From 500 to 4,000
   the odds moved by −1.94 ± 0.12; ten points of credit moved them by −0.03 ± 0.09, the credit in all
   by −0.02 ± 0.05 and the rest by −1.92 ± 0.13. In the other run −0.75 ± 0.13, −0.05 ± 0.11, −0.02 ±
   0.05 and −0.73 ± 0.14.

Beside the marks:

- **The network grows surer of its first answers everywhere, right or wrong.** In the other run, which
  chose none of these decisions, the odds moved from the search's answer by −0.75 ± 0.13 at the
  mistakes and by −0.79 ± 0.18 at the kept decisions, where the first choice was right. Of the run's
  own move at its mistakes about that much is this. The rest is the choice of the decisions: at 4,000
  its odds stand 1.01 ± 0.10 further on the mistake's side than the other run's.
- **It unlearns some of them later.** From 4,000 to 32,000 the odds came back by +1.47 ± 0.15, at the
  kept decisions by +0.01 ± 0.14. A part is the choice wearing off. Against the other run at 4,000,
  which has no such part, the run at 32,000 plays the search's answer more often by 10.6 ± 1.9 points
  of a hundred at the mistakes, and the other answer by 4.0 ± 2.0 at the kept decisions. That is three
  doublings. What moved the odds back was not the credit there either (ten points moved them by +0.12
  ± 0.13).
- **What the mistakes are,** at the 907 of the two networks read before: passing where the search
  activates 20%, activating where it passes 7%, another monster Special Summoned 6%, a monster Set
  where it is Normal Summoned 4%.
- **Training on the largest advantages alone** (gen 3's candidates, 7), read on these plays: a bar that
  a quarter of the draws at ordinary decisions pass is passed by 37% to 46% of those at the mistakes,
  so that a decision trained on carries about twice the push; at the ordinary decisions the push
  toward the usual answer stays. It may teach faster. It does not tell the two apart.

## What it says

The lesson is in PPO's own numbers from the first few hundred updates on, and is not what the network
follows. Its answers at like positions move together, toward what is right at most of them. That it
does not tell the exceptions from the rule is supposed here, not read: whether what the network works
from holds the difference is asked next
([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)). No better critic, other λ or larger
bonus is asked for by these mistakes.

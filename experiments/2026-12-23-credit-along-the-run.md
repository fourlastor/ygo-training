# What did PPO's credit say while a network moved toward its mistakes?

**Status:** FUTURE

**Proposed:** 2026-12-23, once PPO's own credit was read to point at the search's answers at the
mistakes of two finished networks ([its record](2026-12-23-credit-at-the-mistakes.md)). A
measurement: it trains nothing.

**Last updated:** 2026-12-23 (designed, its readings fixed before it was run)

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

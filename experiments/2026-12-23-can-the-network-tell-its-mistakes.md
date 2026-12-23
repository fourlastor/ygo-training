# Does the network hold what would tell its large mistakes from the rule?

**Status:** FUTURE

**Proposed and agreed:** 2026-12-23, once PPO's own credit was read to point at the search's answers
all along a run that moved to the mistakes ([its record](2026-12-23-credit-along-the-run.md)). A
measurement: no player is trained.

**Last updated:** 2026-12-23 (designed, its readings fixed before any of it was read)

The question: at the moment a network makes a large mistake, does what it works from hold what tells
that decision from the many where the same answer is right? If it does, the policy does not use what
the network knows, and more or other lessons could make it. If it does not, no lesson at that layer
can, and what is wanted is what the network is shown or how it reads it.

## Why

- **It has been supposed, not read.** The credit is right at the mistakes and the odds move away from
  the search's answers all the same, there as at ordinary decisions. From that it was concluded that
  the network does not tell the exceptions from the rule. That is one way to explain it; the other is
  that it tells them and other lessons win.
- **The two ask for different things.** More of such positions to train on helps a policy that can
  tell them. What the network is shown, or a network that reads it otherwise, helps one that cannot.
- **It costs minutes.** The searches are made: 18,028 games of the recipe's network at 16,000 updates
  against itself among the 613 lists ([the search-taught start's](2026-12-19-search-taught-start.md)),
  some 1.2 million decisions searched and 12,000 large mistakes. At each decision up to six answers
  were played on in 8 or 32 worlds, those the search kept as those it left.

## What is compared

- **A mistake:** a decision where the search left the network's first choice for an answer judged ten
  points or more ahead in fresh worlds.
- **Decisions like it:** up to eight, of other games, that offered the same two answers by their kind
  and their card, the same one the first choice, with a deck of the same kind (60 of them), on the
  same player's turn and a turn alike (1, 2, 3 and 4, 5 and 6, 7 to 9, later). The rule, two ways:
  - *agreed:* the search kept the first choice;
  - *right by as much:* it kept it, and in its own worlds the first choice was ten points or more
    ahead of the other answer. A large mistake can only be made while the duel is open, so against the
    first group a classifier can look successful by telling that much is at stake. Against this group
    it has to tell which way.
- **What a classifier is given:**
  - the policy's own odds of the two answers, a number: what the policy makes of it already;
  - the layers the policy's score works from: the state (192 numbers) and the two answers' vectors
    (192 each);
  - the layer before the state: the cards' mean, the history, the question (752);
  - the input itself, each card where it lies as a word.
- **How it is read:** a logistic regression fitted within the sets, so that nothing a set has in common
  counts; fitted on four fifths of the games and read on the others, five times over. The number is how
  often it scores the mistake over a decision like it: 50% is guessing.
- **What it is worth, in points a game.** The same layers read by a small network taught the search's
  leads, those of every candidate at every decision of 13,000 games, whichever way they went. In 4,000
  other games it is followed wherever it puts another answer over the first choice, and what the
  search's own worlds say of that answer there is added up. The policy's own numbers (the chances and
  the value) read the same way are the baseline. That takes in what a set of pairs leaves out: that
  the exceptions are few, and what is lost where a decision only looks like one.

## Readings (fixed on 2026-12-23, before any of it was read)

1. **Is it in there?** Against the decisions right by as much, the linear classifier on the state and
   the answers, beside the odds alone:
   - *In there, unused:* 75% or more, and over the odds by ten points or more.
   - *Not in there:* not over the odds by two standard errors, or under 55%.
   - *Partly:* between.
2. **What is it worth?** The read-out of the same layers, in points a game over the first choice:
   - *Worth going after:* three points or more, what a doubling of the training gives.
   - *Little there:* under one and a half.
   - *Some:* between. The search itself is judged to gain some 14.
3. **Where is it lost?** Told, without a mark: the same two from the layer before the state and from
   the input, and a whole network taught the same leads from the input.

What each would point to:

- *In there and worth going after:* the policy's answers are taught apart from what the network knows:
  its head taught the leads, or duels begun at such positions.
- *Not at the state but in the input:* the network loses it on the way: how it reads the board.
- *In neither:* what the network is not shown, or more games than there are to learn it from. How the
  number grows with the games taught tells the two apart.

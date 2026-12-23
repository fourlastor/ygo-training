# Does PPO's own credit point at the search's answers?

**Status:** FUTURE

**Proposed:** 2026-12-23, from an observation made outside the repository on the first search of a
champion from nothing. A measurement: it trains nothing.

**Last updated:** 2026-12-23 (designed, its readings fixed before it was built; built; one more thing
told beside, before the plays were read)

The question: at the decisions a network's search calls large mistakes, when the network draws the
search's answer in the duels it learns from, does the advantage PPO computes for it say that it is
the better answer? If it does not, what is wrong is the estimate. If it does, the lesson is in the
duels, and what keeps the network from it is something else.

## Why

- **The mistakes outlast every change of what a network trains on.** The first X-Saber champion from
  nothing leaves its search as much as the network of every list does at its end, and where either
  makes a large mistake the other makes the same one 68% to 69% of the time
  ([its record](2026-12-22-champion-from-nothing.md)). Neither the larger entropy bonus, attention,
  a critic that sees the hidden cards, the search's own answers taught, nor now one deck alone has
  moved them. What these networks have in common is how PPO learns from a duel.
- **Whether they are mistakes in the duels it learns from is known for a third of them.** At the
  chain windows the activation the search takes in place of Pass is worth +9.0 ± 1.1 points more in
  the network's own play, both seats drawing
  ([2026-12-18](2026-12-18-pass-or-activate.md)). Nearly two thirds of the large mistakes are
  commands of the Main Phase, and there it was not read.
- **The value head does not see the answer's worth at first.** At the first decision of the seat's
  next transaction it reads the search's answer ahead at 46% of the large mistakes, by nothing in
  points; a turn on at 71%, by 0.40 of the lead judged
  ([2026-12-17](2026-12-17-one-world-gate.md)). An advantage at λ = 0.95 is made of all of the
  seat's later transactions, the next one weighing a twentieth: what it adds up to at these decisions
  was not read.
- **It was asked once before, of one kind of decision and far older networks.** At chain windows where
  a pilot passed, in Blackwing duels, the credit an earlier network's head gave activating at
  λ = 0.95 was the true difference's in sign and size (−0.119 ± 0.015 against −0.119 ± 0.022). A
  later network's head gave −0.021 of −0.139 ± 0.023 at 0.95 and −0.118 at 0.999, the pilot playing
  on ([2026-09-28](2026-09-28-archetype-fix-rebaseline.md)): with a poor head the credit was in the
  duels and lost at 0.95.
- **A shorter λ was once clearer on paper and no better in training.** On a champion of gen 2 an
  update at λ = 0.8 had 3.8 times the signal a duel, and 240 updates of it gave +0.26 ± 0.34 points,
  1,200 with a wider clip −0.00 ± 0.34 ([2026-12-01](2026-12-01-fresh-agent.md)). What the λ told
  below are read for is where the credit is lost, not which to train with.
- **There is a third way beside the two of the question.** An estimate can be right on average and
  say little in any one duel. On gen 2's network an update's step was some 2.5% signal
  ([2026-10-22](2026-10-22-update-signal.md)), and these answers are seldom drawn: the two networks
  below give the search's answer a chance of 2% at the median large mistake. An update that moved
  each answer by one world's value a turn on, however seldom it was drawn, fixed no more of them than
  the recipe without it ([every answer a turn on](2026-12-17-every-answer-a-turn-on.md)).

## The plays

- **The decisions.** Of a search, every large mistake (its answer judged ten points or more ahead in
  fresh worlds), and beside them 200 of the decisions where it kept the first choice, drawn, each
  with the likeliest other answer of its candidates. The searches of the common deck in the champion
  test: the champion at 4,000 updates (458 large mistakes) and `taken` at 16,000 (460); the rare
  deck's two are read alike once they are made.
- **The position.** Each searched duel is played again by its recorded answers, both seats shown what
  the searching network was trained on, and kept where it comes to the recorded digest.
- **Played on as its training plays.** From the decision the network has both seats and draws every
  answer from its chances, in the duel's own world. 16 draws: the search's answer given, the first
  choice given, and the network's own draw given, each with the same draws after it.
- **What is kept of a play:** the network's value at the first decision of each later transaction of
  the seat, and how the duel ended, in the trainer's reward (won 1, lost −1, drawn −0.5). The
  trainer's advantage is made of these alone (`prepare_samples` in `ygo_training/optimization.py`):
  with λ, the return R of an answer is the mean of the values k transactions on, weighing
  (1 − λ)λ^(k−1), with the end for what is left, and its advantage R less the value at the decision.
  In points of the seat's chance to win: half of a difference of rewards, times a hundred.
- **The tool:** `tools/credit_at_mistakes.py` (`play`, `report`), the plays made in place
  (`tools/in_place.py`). `tests/test_credit_at_mistakes.py` holds a play's return to what the
  trainer's own `transaction_advantages` gives the same duel played from its deal.

## Readings (fixed on 2026-12-23, before it was built)

On a network's large mistakes, the search's answer less the first choice, the errors with a game's
decisions taken together: **T**, their duels' ends (λ = 1), what the answer is worth in the duels
the network learns from; **E**, their returns at λ = 0.95, what PPO is told of it.

1. **Are they mistakes in its own play?**
   - *Yes:* T above zero by three standard errors.
   - *The search's alone:* T not above zero by two. Its answers then pay only against the opponent it
     was held to at its first choice, and no estimate made of the network's own duels can teach them:
     whom it trains against would come up.
   - *Weak* between.
2. **Where they are, does the estimate say so?**
   - *It is at fault:* E not above zero by two standard errors, or under a third of T by two.
   - *It points right:* E above zero by three, and not under half of T by two.
   - *In part* otherwise.

The answer is the two networks' where they read alike, and split where they do not.

Told beside, without a mark:

- Both by kind of decision, by the chance the network gave the search's answer, and by the lead
  judged; and at the decisions the search kept, where the other answer should be behind.
- **How clear one draw is:** the lead E over the spread of a single draw's return, and from it how
  many draws of the answer at one decision it takes for its push to stand two standard errors from
  none, beside the chance the network draws it with. This is what tells a lesson drowned in the
  duels' luck from one held down by something else.
- The same at λ of 0, 0.5, 0.8, 0.9, 0.98 and 1: at which λ a draw is clearest.
- The lead the head reads 1, 2, 3, 5, 10 and 20 of the seat's transactions on: when it comes to see
  the answer's worth.
- The advantage itself, against the value at the decision: its mean, how often one draw's is above
  zero, and over the network's own draw there.

Added the same day, once the tool was tried on 12 mistakes of the champion and before its plays were
read: what PPO's step makes of the returns. At a decision it moves an answer's score by the answer's
chance times how far its return is ahead of what the network's draws come to there, so that the odds
of a rare answer against a likely one can fall where the rare one's return is the better: both gain
on the rest, the likely one by the larger share. Told for the search's answer, the first choice, and
the odds of the one against the other, with what the entropy bonus adds to them. It was added for
what networks were seen to do as they train, in answers asked on 2026-12-23 for another reading
(`analysis/gen-3/from-nothing/dials/seeds-asked-4000.json` and `seeds-asked-before-4000.json`). At the
378 large mistakes the search found in the entropy arm at 4,000 updates, four other networks, two
seeds of each of two recipes:

| Updates | Play the search's answer | Play the mistake | The chance of the search's answer: mean, median |
| --- | --- | --- | --- |
| 500 | 19.2% | 57.6% | 18.8%, 6.9% |
| 1,000 | 15.6% | 64.1% | 16.5%, 4.3% |
| 2,000 | 12.5% | 70.8% | 14.2%, 3.7% |
| 4,000 | 10.6% | 74.1% | 13.0%, 3.0% |

As they train these networks leave the search's answer, though each began at it more often: the
mistakes a network of 4,000 updates makes are in part taught, not left over from its beginning. Where
such a network is wrong was how the decisions were chosen, which is some of it.

What each would point to:

- *At fault:* the credit's reach or the value head, by where the curve of λ and the head's horizon
  show it lost. An arm on that alone would come up.
- *Points right, one draw unclear:* the lesson is there and small beside the luck of a duel, or its
  answer seldom drawn. Duels where such decisions arise, or more draws of those answers, are what
  would teach it; a better critic is not.
- *Points right, one draw clear:* something holds the answer down: by the last measure above, the
  step's own weighing by the chances, or, if that takes the odds the search's way, what the recipe's
  updates do to its score through every other decision, which would be measured next.
- *The search's alone:* the opponents.

Its limit: the positions are of duels against the recipe's network at its first choice, up to the
decision, not of the network's own duels; what it does from there is its training's.

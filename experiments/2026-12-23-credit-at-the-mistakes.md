# Does PPO's own credit point at the search's answers?

**Status:** COMPLETED

**Proposed:** 2026-12-23, from an observation made outside the repository on the first search of a
champion from nothing. A measurement: it trains nothing.

**Last updated:** 2026-12-23 (designed, its readings fixed before it was built; built; one more thing
told beside, before the plays were read; the common deck's two networks read)

**Result:** yes, in both networks. The search's answers are the better ones in the network's own play,
and PPO's credit says so, by some 80% of what they are worth. What keeps the network from them is
neither the estimate nor its λ.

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

## Results

The common deck, X-Sabers (2026-12-23, the tool at b01e443c on a fifth of the development machine's
card, 14 minutes a network). Seven of 744 games played again did not come to their recorded digest:
the pilot beside a seat that is shown the kept view places its cards by it, and the other seat of the
search was shown less. Their 14 decisions are left out.

**Both readings are the same in both networks.** The search's answer less the first choice, in points:

| | The champion at 4,000 | `taken` at 16,000 |
| --- | --- | --- |
| Large mistakes | 454 | 453 |
| Judged by the search | +26.9 | +25.1 |
| T, how the duels end in its own play | +11.3 ± 1.3 | +9.3 ± 1.2 |
| E, what PPO is told at λ = 0.95 | +9.1 ± 0.8 | +7.5 ± 0.7 |
| E of T | 0.80 ± 0.05 | 0.81 ± 0.06 |
| At 200 decisions kept, the likeliest other answer: T | −4.3 ± 1.5 | −5.8 ± 1.4 |
| The same: E | −4.4 ± 0.9 | −4.3 ± 0.9 |

1. **They are mistakes in its own play:** T is above zero by 8.7 and 7.8 standard errors.
2. **The estimate points right:** E is above zero by 11 and by 10, and over half of T.

The advantage itself is +2.7 ± 0.9 and +1.8 ± 0.9 for the search's answer and −6.4 ± 0.9 and −5.7 ±
0.9 for the first choice. The draws' noise taken out, the credit favours the search's answer at 71% and
69% of these decisions, as the duels' ends do (69% and 66%): in the others the hidden cards of that
one duel make the network's own choice the better.

Beside them:

- **By kind** the share told is alike: the Main Phase 0.78 and 0.81, chain windows 0.82 and 0.80.
- **By λ.** The shorter ones tell less of the lead and are clearer of the duel's luck. How many draws
  of the answer at one decision its mean takes to stand two standard errors from none:

  | λ | The lead, champion and `taken` | One draw strays by | Draws |
  | --- | --- | --- | --- |
  | 0 | +0.2, −1.2 | 3.5, 2.7 | 915, never |
  | 0.5 | +2.0, +1.0 | 3.8, 3.0 | 14, 38 |
  | 0.8 | +5.1, +4.1 | 5.9, 5.4 | 5, 7 |
  | 0.9 | +7.3, +6.1 | 9.4, 9.0 | 7, 9 |
  | 0.95 | +9.1, +7.5 | 14.3, 13.8 | 10, 14 |
  | 0.98 | +10.3, +8.5 | 22.0, 21.5 | 18, 26 |
  | 1 | +11.3, +9.3 | 37.7, 38.2 | 45, 68 |

- **When the head sees it.** At the seat's next transaction not at all (+0.2 ± 0.5, −1.2 ± 0.5), at the
  fifth 63% of the lead, at the tenth 84% and 90%.
- **The luck of a duel does not single these decisions out.** At the decisions kept the answers differ
  by half as much under the same luck, and there the network is right.
- **What the step makes of it.** It moves the odds the search's way too, by +1.13 ± 0.18 and +0.82 ±
  0.15 points, with +0.12 of the entropy bonus: the weighing by the chances does not turn it round. But
  it is nearly all where the network still draws the answer. Both networks, by its chance:

  | The chance of the search's answer | Of the mistakes | T | Of the push on the odds |
  | --- | --- | --- | --- |
  | under 1% | 41%, 41% | +11.6 ± 2.1, +11.5 ± 1.9 | 1%, 7% |
  | 1% to 5% | 22%, 21% | +11.9 ± 2.5, +9.9 ± 2.5 | 9%, 14% |
  | 5% or more | 38%, 38% | +10.5 ± 2.0, +6.5 ± 2.1 | 90%, 79% |

- **Early and late mistakes**, asked after the readings: whether an earlier play weighs more on a duel
  and gets less of the credit. Both networks together:

  | The duel's turn | Of the 907 mistakes | T | E of T |
  | --- | --- | --- | --- |
  | 1 and 2 | 12% | +9.4 ± 2.2 | 0.68 ± 0.11 |
  | 3 and 4 | 25% | +8.8 ± 1.7 | 0.77 ± 0.08 |
  | 5 to 8 | 37% | +11.5 ± 1.4 | 0.85 ± 0.06 |
  | 9 on | 27% | +10.3 ± 1.7 | 0.82 ± 0.06 |

  The credit thins out for the earlier ones, by little (0.74 ± 0.07 to turn 4, 0.84 ± 0.04 after it).
  They do not cost more: with under ten of the seat's transactions to come a mistake costs +20.6 ± 3.2
  points, with forty or more +6.9 ± 1.1, though the search, which plays on at first choice, judges
  the two alike (28.2 and 25.0). Nor are they more common: 36% of the mistakes fall in the first four
  turns, and 38% of the decisions.

## What it says

- **The estimate and its λ are not what is wrong.** A critic that sees better or another λ would tell
  the network at these decisions what it is told already.
- **The lesson is there and not learned.** Two things may hold it: at four mistakes in ten the answer is
  never drawn, so nothing is told of it; at the others the push is there, and something else is
  stronger. Rarity by itself is not a likely cause. After 500 updates four other networks gave these
  answers 18.8% on average, and two of them, whose training keeps them less sure, still gave 5.9% at
  the median after 4,000 against 0.1% and made the mistakes as often (73.3% and 75.0%).
- **What it was while the network moved toward them** is asked of the same run's earlier networks
  ([credit along the run](2026-12-23-credit-along-the-run.md)).
- **The rare deck's two searches** are read alike where a difference would matter.

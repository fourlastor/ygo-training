# The credit offline: a value head with more results, and pairing at the decision

**Status:** COMPLETED (closed on 2026-11-17, its four measurements read; made beside
[Duels in flight](2026-10-23-duels-in-flight.md), as it trained nothing, and left
active beside the experiments after it until then)

**Proposed:** 2026-10-23

**Activated:** 2026-10-23

**Last updated:** 2026-11-17 (closed; on 2026-11-16, a fourth measurement, the step's signal with
credit from branches played on greedily against the head's, fixed before
anything was built, then built, run and read on the development machine
that day: less signal, branch credit's step not told from none where the
head's has some twenty times as much for the same play; a third, pairs played on at the network's first
choice, fixed before anything was built, then built, run and read on the
development machine that day: a greedy pair follows what two answers are
worth better than a sampled pair, 0.75 against 0.56 where the policy
hesitates; on 2026-10-23 the design and readings were fixed
before anything was built, and both measurements built, run and read on
the development machine that day: neither remedy's reading met)

On 2026-10-23, while the run of duels in flight went, other ideas for the
noise in the learning signal were sought. What was known of it:
[The signal of an update](2026-10-22-update-signal.md) found an update's
step at λ = 0.95 about 2.5% signal (a noise scale of some 20,000 duels,
against the update's 520), pairing deals cancelling 0.037 of the
advantages' variance and λ = 1 not told apart from 0.95: the advantages
are the value head's estimates from one transaction to the next, and the
noise is in that credit. [A privileged critic](2026-10-22-privileged-critic.md),
begun as the head, seeing the hidden cards as well and taught five times as
long, explained 0.400 of a result on held games where the head explains
0.398, and its advantages gave no stronger signal (4.7e-5 a duel against
the head's 5.2e-5).

Two remedies were proposed: a value phase that gives the head more results
(Phasic Policy Gradient, Cobbe et al. 2020), which was expected, from the
critic's figures, to come out neither; and pairing at the decision, two
answers played on from one position with the same draws to come, so that
their difference holds the answers' worth without the luck of what
follows, the noise no estimate made at a position can take out. Both are
made offline, beside duels in flight, on the development machine: they train
nothing and touch nothing of the CUDA machine's run.

## Design (fixed on 2026-10-23)

Both of `all71`'s last checkpoint (`model-27599.pt`, after 10,560 updates of
PPO) in its run's own games, as the measurements of the update's signal and
of the critic were, so that their figures can be set beside these.

### 1. A value head with more results

- The policy fixed, playing the games of 48 updates (24,960 duels). Two
  copies of its network are taught on them, their value alone:
  - **control**: as `all71`'s PPO taught its head: each update's games
    once, the λ-returns at every transaction (λ = 0.95, from the copy's own
    estimates), one pass of minibatches of 256, a learning rate of 1e-4;
  - **variant**: the same, and after every 16th update a value phase, as
    Phasic Policy Gradient has one: two passes over the last 16 updates'
    duels, each seat's result at four of its transactions a duel (some
    50,000 positions), the way the head was found to learn best
    ([The learner itself](2026-10-08-value-head-and-board.md);
    more positions, or more passes, and it learnt results by heart).
- Both read on the games of 8 updates neither was taught (4,160 duels), at
  every decision.

### 2. Pairing at the decision

- 2,000 decisions, one of each of 2,000 duels from another stretch of the
  schedule: the first decision of a transaction of a seat the network
  plays, with at least two answers, drawn uniformly. *a* is the answer the
  game took, *b* another drawn from the policy's chances without *a*.
- Each duel is played again from its start with its seed and draws up to
  that decision, which it reaches as it was (checked: plays that do not are
  counted and left out); then four times answering *a* and four times *b*.
  The k-th play of *a* and the k-th of *b* share their future: the engine's
  random stream from there, the network's draws and the pilots'. Plays of
  different k are independent.
- A play's result: +1, −1 or 0, for the seat that decided.

## Readings (fixed on 2026-10-23, before anything was built)

Of the value head with more results:

1. *It predicts better*: the variant explains at least 0.02 more of a result
   than the control, over every decision of the held games, by two standard
   errors.
2. *A stronger signal*, made only where the first is met: with the
   variant's advantages the update's signal per duel is at least 1.5 times
   the control's, the gap more than two standard errors, on the games of 32
   updates in 256 groups of 65 duels, as the critic's second phase.

Of pairing at the decision:

1. *A shared future cancels the luck*: pairing pays when the paired
   difference of the two answers' results has at most half the variance of
   the same difference with independent futures, by two standard errors; it
   does not pay at a quarter or less cancelled, by two standard errors;
   otherwise it is not told apart. Pairing deals cancelled 0.037.
2. *A paired play judges better than the head*: one paired play's
   difference strays less from what the two answers are worth (the mean of
   the four pairs, its own noise allowed for) than the head's difference
   does (its estimate at the seat's next decision after *a*, less the same
   after *b*), by two standard errors.

Told beside them, without a mark: by the chance of the answer taken (under
0.9, 0.9 to 0.99, over 0.99), against the pilots and against itself, and
what a decision played on costs in play.

## The build (2026-10-23)

Its tools of the second and fourth measurements, `tools/decision_pairing.py` and
`tools/branch_credit.py`, were taken out of the tree on 2026-12-14, the experiment closed;
they are in the history up to 1358f7f8.

- **`tools/decision_pairing.py`** (`play`, `report`; tests in
  `tests/test_decision_pairing.py`): the duels on the pool, the network's
  answers drawn as the run's updates draw them (a draw seeded by the duel and
  the decision's place in it), so that a duel played again from its start
  with the same draws comes to the same position; at the decision the answer
  given, and after it the draws of the play's pair. Tried small: two plays of
  the same answer with the same pair's draws came out the same in all 30
  decisions tried, and another pair's draws changed the play in 27.
- **`tools/value_phase.py`** (`fit`, `report`; tests in
  `tests/test_value_phase.py`): the trainer's own minibatches and value term
  teach the control (the returns from its own estimates); the variant's
  phase teaches the results at the transactions kept for it in the pool.
  Tried small: before any teaching both copies explain what the head explains
  (0.418 of the first update's results).

## Results of pairing at the decision (read on 2026-10-23)

On the development machine from 12:00 to 12:16 (`tools/decision_pairing.py
play` and `report`, `analysis/credit-offline/pairing.json` and
`pairing-report.txt`): `all71`'s last checkpoint, 2,000 duels of its run's
games 20,000 updates on, one decision drawn in each and played on four times
with each answer (16,000 plays); every play came to its decision as it was.
**Neither reading is met.**

1. **Pairing does not pay.** A shared future cancels 0.136 ± 0.025 of the
   variance of the two answers' difference (0.400 with independent futures),
   under a quarter by more than two standard errors.
2. **Not shown: the head strays less.** One paired play's difference strays
   from what the two answers are worth by 0.346 ± 0.017 (a variance, in a
   result's units), the head's difference by 0.183 ± 0.015: the head by
   0.163 ± 0.024 less.

Told beside them (variances in a result's units; the spread of what the
answers are worth apart is the variance of the pairs' means less their own
noise, its square root here; the head's correlation with it from the pairs
that share no play with its difference):

| Decisions | Count | Cancelled | A pair strays | The head strays | Worth apart spreads by | The head's correlation with it |
| --- | --- | --- | --- | --- | --- | --- |
| All | 2,000 | 0.136 ± 0.025 | 0.346 | 0.183 | 0.371 | 0.16 ± 0.03 |
| The answer taken at a chance under 0.9 | 658 | 0.327 ± 0.047 | 0.229 | 0.134 | 0.324 | 0.01 ± 0.06 |
| 0.9 to 0.99 | 268 | 0.129 ± 0.062 | 0.401 | 0.098 | 0.257 | 0.17 ± 0.14 |
| Over 0.99 | 1,074 | 0.043 ± 0.031 | 0.403 | 0.234 | 0.415 | 0.19 ± 0.04 |
| Against itself | 995 | 0.146 ± 0.032 | 0.424 | 0.173 | 0.369 | 0.20 ± 0.05 |
| Against the pilots | 1,005 | 0.120 ± 0.040 | 0.268 | 0.192 | 0.374 | 0.13 ± 0.05 |

A play on from a decision takes 66 of the network's decisions, 57% of its
duel's: the four pairs of a decision are some four and a half duels of play.

What it says:

- **Two answers' futures part as soon as they differ.** What a shared future
  cancels is a third of the variance where the policy hesitates (an answer
  taken at a chance under 0.9) and next to nothing where it does not (0.043
  over 0.99): the difference of two answers' results carries almost all the
  luck of each play. Played on from a decision, a credit costs four and a
  half duels for a figure noisier than the head's: not a cheaper credit.
- **The head strays less than a play, but not because it tells the answers
  apart.** Its difference follows what they are worth at a correlation of
  0.16 ± 0.03, and not at all where the policy hesitates (0.01 ± 0.06). It
  strays less because its differences are small (a variance of 0.078 where
  what the answers are worth apart spreads by 0.138): a head that always said
  the two were worth the same would stray by 0.138, less than one play.
- **For a search that scores positions with the head** (the idea of the same
  day, a search on the head's estimates and the network taught its choices):
  the head ranks two answers at a position little better than chance, and
  not at all where the policy hesitates, so a search on it would follow its
  errors. Played on, the answers are told apart on average (one pair's noise
  is two and a half times the spread of their worth, and the mean of four
  pairs would follow it at about 0.8), but these plays go on in the duel
  itself with the hidden cards as they are, as a search cannot, and four
  pairs cost four and a half duels a decision.

## Results of the value head with more results (read on 2026-10-23)

On the development machine from 12:17 to 13:22 (`tools/value_phase.py fit`
and `report`, `analysis/credit-offline/value-phase/` and
`value-phase-report.txt`): `all71`'s last checkpoint, the policy fixed, the
games of 48 updates (24,960 duels) taught to both copies, three phases of
the variant (after the 16th, 32nd and 48th updates, about 49,900 positions
each, two passes), read on 4,160 held duels. **The first reading is not
met, so the second is not made.**

1. **Not shown to predict better.** Over every decision of the held games
   (522,609) the variant explains 0.392 of a result and the control 0.396:
   −0.004 ± 0.002. The head they were both begun as explains 0.400 there.

Told beside it: at each transaction's first decision (473,282) the variant
0.406, the control 0.409 (−0.003 ± 0.002), the head 0.412. On each update's
games before they were taught the two copies stayed within 0.009 of each
other throughout (the variant 0.0007 under the control after the first
phase, 0.001 over after the second, on average); the phases' loss went from
0.250 to 0.239.

What it says: **the head is not short of results.** Taught three times as
many results again, at the positions it learns them best from, it explains
no more of them on games it has not seen; nor did the control, taught as
PPO teaches it on the same games, gain on the head it began as. With the
critic that saw the hidden cards and was taught five times as long (0.400
against 0.398), the head explains about as much of a result as its data
and what a seat sees allow, and the noise of the credit is the luck of what
follows, which neither more results nor a pair played on from the decision
takes out (above).

## Greedy futures (fixed on 2026-11-16, before anything was built)

On 2026-11-16 the credit of single transactions was taken up again as what
holds the network's strength back: at λ = 0.95 the first of a seat's
transactions gets some 3% of a result, at λ = 1 it gets the result with
all its luck, and no head, whatever it sees, tells two answers apart where
the policy hesitates (0.01 ± 0.06 above). The pairs above part as soon as
their answers do: the network's draws after the decision are seeded by
their place among the duel's decisions, so the k-th play of *a* and of *b*
draw alike only while they decide alike. Played on at the network's first
choice for both seats nothing is drawn, and two answers' futures differ
only where their positions do. If such a pair holds what the answers are
worth, training could take it as the credit of the transaction it is
played from: a deal played at the first choice throughout, a few of its
transactions played again with an answer drawn from the policy and on at
the first choice, the difference of the two results the answer's credit
in that deal, a turn-one decision's as whole as the last one's, with no
head and no λ; and a head taught on such pairs could credit the rest.
Agreed on 2026-11-16 to measure first whether a pair played on that way
holds the answers' worth, on the development machine, beside the expanded
pool and the seventy-one's copy twice as wide, touching neither.

### Design

- The pairing above again, at today's revisions of the engine, the
  scripts and the pilots: `all71`'s `model-27599.pt`, 2,000 duels of its
  run's games 20,000 updates on, one decision drawn in each as before (*a*
  the answer taken, *b* another drawn from the policy's chances without
  *a*), played on twice:
  - **sampled**, as on 2026-10-23: four pairs, each pair's draws its own
    from 40,000 updates on;
  - **greedy**: from the decision on, the network answers both seats at
    its first choice, as a measure plays it. The duel's own random stream
    goes on from the decision as in every play of it, and the pilots, in a
    duel against them, draw as they did; so two plays of an answer are
    the same play, and two pairs are played only to check that they are.
- Both plays draw the same decisions; a decision a play does not come to,
  in either, is left out of both.
- A pair played on greedily is the two answers' worth in that deal as the
  first choice plays it on: it has no noise of its own to stray by. What
  it is measured against is what the sampled pairs say the two answers
  are worth, the mean of four, their own noise allowed for: the reference
  the pairs above had, and the worth a policy's step is after. What
  neither play can see is the luck from one deal to another (other hands,
  other orders of the Decks, another random stream), the same for both;
  a head taught on such pairs meets it, and that is the next measure's.

### Reading (fixed on 2026-11-16, before anything was built)

1. *A greedy pair follows the answers' worth*: where the policy hesitates
   (the answer taken at a chance under 0.9), one greedy pair's difference
   follows what the two answers are worth, as the four sampled pairs
   measure it, at a higher correlation than one sampled pair's difference
   does (against the mean of the other three, so that it shares no play
   with it; the head's correlation above is measured the same way), by
   two standard errors, the decisions drawn again with the same draws for
   both. It does not where its correlation is lower by two standard
   errors; otherwise not told apart.

A first wording of this reading, that a greedy pair strays from its own
pairs' mean by at most half what a sampled pair strays from theirs, was
dropped the same day before anything was built: greedy pairs of one deal
are the same play, so it could not have failed.

Told beside it, without a mark: the sampled plays' measures as above, by
the chance of the answer taken and against itself or the pilots, and the
reading's correlations the same way; how often a greedy pair's two plays
end differently, by the turn of the decision (one, two, three to six,
seven on); the head's difference against the greedy pair; how many of the
network's decisions a greedy play takes after its decision; and whether
the greedy pairs of a decision were the same play.

What follows, only if the reading is met, each with its marks fixed before
it is made: a head taught on greedy pairs of other duels (the lead head,
in every checkpoint) ranking two answers better than the value head; the
step's signal per duel with such credit against the head's at equal play,
as [The signal of an update](2026-10-22-update-signal.md) measured it;
then an arm at the pool's scale.

## Results of greedy futures (read on 2026-11-16)

On the development machine from 16:06 to 16:36 (`tools/decision_pairing.py
play --futures sampled` and `--futures greedy`, then `compare`;
`analysis/credit-offline/greedy-futures/`): both plays drew the 2,000
decisions of 2026-10-23 and every play came to its decision. The sampled
plays gave every figure of 2026-10-23 again to the last digit, so today's
revisions play these duels as they were played then. The two greedy pairs
of each decision were the same play at all 2,000. **The reading is met: a
greedy pair follows better.**

1. Where the policy hesitates (658 decisions), one greedy pair's
   difference follows what the two answers are worth at 0.75 ± 0.06, one
   sampled pair's at 0.56 ± 0.05: +0.19 ± 0.07.

Told beside it (each correlation against the worth as the four sampled
pairs measure it, their own noise allowed for):

| Decisions | Count | A greedy pair | A sampled pair | Greedy beyond | The head | A greedy pair's plays end apart |
| --- | --- | --- | --- | --- | --- | --- |
| All | 2,000 | 0.76 ± 0.03 | 0.53 ± 0.02 | +0.22 ± 0.04 | 0.16 ± 0.03 | 9.4% |
| The answer taken at a chance under 0.9 | 658 | 0.75 ± 0.06 | 0.56 ± 0.05 | +0.19 ± 0.07 | 0.01 ± 0.06 | 5.0% |
| 0.9 to 0.99 | 268 | 0.66 ± 0.36 | 0.37 ± 0.10 | +0.28 ± 0.40 | 0.17 ± 0.14 | 8.2% |
| Over 0.99 | 1,074 | 0.78 ± 0.04 | 0.55 ± 0.03 | +0.23 ± 0.05 | 0.19 ± 0.04 | 12.5% |
| Against itself | 995 | 0.75 ± 0.05 | 0.49 ± 0.03 | +0.26 ± 0.06 | 0.20 ± 0.05 | 10.5% |
| Against the pilots | 1,005 | 0.77 ± 0.05 | 0.58 ± 0.03 | +0.18 ± 0.05 | 0.13 ± 0.05 | 8.5% |
| Turn one | 91 | 0.76 ± 0.21 | 0.40 ± 0.11 | +0.36 ± 0.25 | −0.34 ± 0.19 | 11.0% |
| Turn two | 273 | 0.95 ± 0.17 | 0.43 ± 0.07 | +0.51 ± 0.21 | 0.23 ± 0.10 | 12.1% |
| Turns three to six | 812 | 0.79 ± 0.04 | 0.58 ± 0.03 | +0.21 ± 0.05 | 0.26 ± 0.06 | 10.3% |
| Turns seven on | 824 | 0.62 ± 0.07 | 0.54 ± 0.04 | +0.08 ± 0.08 | 0.07 ± 0.06 | 7.5% |

A greedy play takes as many of the network's decisions after its decision
as a sampled one (65 against 66), and the head's difference follows a
greedy pair's at 0.08 (0.07 where the policy hesitates).

What it says:

- **Played on at the first choice, a pair holds what two answers are worth
  in their deal better than a pair played on as training plays, at the
  same cost.** Where the policy hesitates it follows that worth at 0.75
  against 0.56: in squares, the share of the worth one pair holds, 0.56
  against 0.31. The gain is largest in the first turns (+0.36 and +0.51
  at turns one and two, +0.08 from turn seven on), where the head's
  difference follows nothing (−0.34 ± 0.19 at turn one).
- **Most greedy pairs end alike.** One answer in place of another changes
  the result at 9.4% of the decisions, 5.0% where the policy hesitates;
  the others credit the two answers with nothing, which is what they are
  worth in that deal as the first choice plays it on.
- **What it does not tell.** Both plays had the deal as it was: how the
  worth varies from one deal to another for a seat that sees only its
  view, and whether such credit gives a training step more signal per
  duel than the head's, are the next measures', their marks fixed before
  they are made.

## The step's signal with branch credit (fixed on 2026-11-16, before anything was built)

Agreed on 2026-11-16, once greedy futures were read, to measure next
whether credit taken from greedy branches gives a training step more
signal than the head's credit for the same play, by the measure of [The
signal of an update](2026-10-22-update-signal.md), on the development
machine, beside the expanded pool and the wide copy.

### Design

- `all71`'s `model-27599.pt` and the games of its run's next 32 updates,
  as that record's follow-up measured the step at λ = 0.95: each update's
  duels in 8 groups of 65, the groups of 2 updates kept as a block (16
  blocks), the same duels in the same groups for both credits.
- **The head's credit**: the duels played as the run's update plays them,
  the network's answers drawn; the policy term of the update's objective
  at its start, with GAE at λ = 0.95 from the head, a group's gradient its
  mean over the group's transactions, as measured on 2026-10-22.
- **Branch credit**: each duel played at the network's first choice for
  both seats, the trunk. Among the transactions the network's seats begin
  in it with at least two answers, eight a duel are drawn with replacement,
  each at a chance in proportion to what its first choice leaves the other
  answers (1 − π(a*)); at each, an answer drawn from the policy's chances
  without the first choice is given and the duel played on from it at the
  first choice, a branch. A branch's credit is its result less the
  trunk's, for the seat that decided (a result +1, −1, or 0 for a draw or a
  duel the limit stops). A duel's gradient is the sum over its branches of
  the credit times the gradient of the answer's log-chance, times the
  duel's total of 1 − π(a*) over eight: so that it estimates, over every
  transaction the network begins, the sum over the other answers of π(b)
  (Q(b) − Q(a*)) ∇ log π(b), Q the result as the first choice plays on. A
  group's gradient is its duels' mean.
- **Play** is counted in the network's decisions: for the head's credit,
  the decisions of the duels played; for branch credit, the trunk's and
  each branch's after its decision. In training a branch would come to its
  decision by the trunk's answers with no network (a recorded duel played
  again); here it is played again by the network, which is not counted.
- **Signal per decision played**, each credit its own: the squared length
  two groups' gradients share, over the noise of a decision's play (the
  groups' own beyond the shared, times the decisions a group played),
  with its error by leaving a block out at a time; the gap between the
  two the same way, on the same blocks.

### Reading (fixed on 2026-11-16, before anything was built)

1. *Branch credit gives the step more signal*: its signal per decision
   played is at least twice the head's, the gap more than two standard
   errors (a block left out at a time). *Less signal* at half or less by
   two standard errors; otherwise not told apart.

Told beside it, without a mark: the head's figure in duels against the
2026-10-22 follow-up's (5.0e-5 ± 1.6e-5 a duel, which these games should
give again); each credit's noise scale, in duels of its play; how far the
two credits' steps point the same way (what their groups share across the
two, over both); how many branches end apart from their trunk, by the
turn; and a duel's play under branch credit, its trunk and its branches.

## Results of the step's signal with branch credit (read on 2026-11-16)

On the development machine (`tools/branch_credit.py measure` and `report`;
`analysis/credit-offline/branch-credit/`). A first run stopped at its third
update: a branch played again to its decision at the network's first
choice came elsewhere, two answers of nearly the same score changing
places from one batch to another, once in some 12,000 branches; a branch
now comes to its decision by its trunk's recorded answers. Run again from
17:45 to 20:56: 32 updates, 256 groups of 65 duels, 133,112 branches, every
one coming to its decision. **Less signal.**

1. A decision played gives the step 1.5e-8 ± 2.9e-8 of signal with branch
   credit and 3.3e-7 ± 1.3e-7 with the head's: −3.2e-7 ± 1.2e-7.

Told beside it:

- The head's credit in duels, as the update's signal was measured on
  2026-10-22: 4.2e-5 ± 1.6e-5 a duel, a noise scale of 23,910 ± 10,096
  duels (then 5.0e-5 ± 1.6e-5 and 20,018 ± 6,347: within the error, not
  to the digit).
- In duels of play (126 of the network's decisions a duel as training
  plays): branch credit 1.9e-6 a duel, the head's 4.2e-5; their noise
  scales some 527,000 and 23,910 duels of play. What two groups share is
  0.5 standard errors from none with branch credit, 2.5 with the head's.
- The two steps point the same way at 0.32, its error not measured (left
  out a block at a time, branch credit's shared part falls to nothing).
- A branch ends apart from its trunk at 4.9% of them: 8.4% at turn one,
  7.1% at turn two, 5.5% at turns three to six, 3.1% from turn seven.
- A trunk is 127 of the network's decisions, a branch 62 after its own: a
  group of branch credit plays 40,562 decisions where training plays 8,210,
  4.9 times as many.

What it says:

- **Branch credit gives a step far less for its play than the head's.**
  A greedy pair holds what two answers are worth in their deal (above),
  but one branch in twenty ends apart from its trunk, and a step of eight
  branches a duel is not told from none over 256 groups where the head's
  credit, which reaches every decision, has some twenty times its signal
  for the same play.
- **The route closes here.** Taken as the step's credit, branches cost
  more play than they give; a head taught on greedy pairs, to credit every
  decision from them, would learn from labels as sparse (one in twenty not
  nothing) and is not proposed.

## Closed (2026-11-17)

Its four measurements were read. A value phase over more results did not make the head
explain more of a result (−0.004 ± 0.002); two answers played on one future did not
cancel enough of their difference to pay (0.136 ± 0.025); greedy futures met, a greedy
pair following what two answers are worth at 0.75 ± 0.06 where a sampled pair does at
0.56 ± 0.05, where the policy hesitates; and branch credit gave a step some twenty times
less signal than the head's for the same play, which closed that route. Left marked
active beside the experiments after it, it was closed on 2026-11-17, when the records
were set straight.

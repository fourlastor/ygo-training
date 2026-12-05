# A value for every answer, learned from the search's results: its gate

**Status:** COMPLETED

**Proposed:** 2026-12-04, as the first step a consultation that day set for gen 3
(`reports/2026-12-04 methods beyond PPO (Fable panel).md`: four researchers, three judges and
an adversarial review, on training methods other than PPO that start from gen 2). It found no
method shown to buy more strength a duel than PPO from a trained start, and put a gate on
files that exist before any method. To be agreed before it runs.

**Agreed:** 2026-12-05, as written, and amended the same day before any reading: the heads
read the body's outputs rescaled (Design, The heads).

**Last updated:** 2026-12-05 (agreed, amended before any reading, and read the same day:
closed)

The questions:
- Can a head learn, from the results the network search played, which of the answers the
  network gives little chance beat its first choice, at the decisions of games it was not
  fitted on?
- Does a head that knows only the kind of an answer (a summon, a set, an activation, an
  attack) do it as well as one that reads the answer itself, or better?

## Why

- **Only two kinds of rule move an answer the network almost never plays** (the
  consultation's reading of the update rules):
  - rules that hold a value for answers not played: MPO, Muesli, discrete SAC, the replicator
    and mirror-descent updates, a search's targets;
  - rules that make the network play them: the floor
    ([built](2026-12-03-floor-by-chance.md)).

  Every other rule learns from answers played, as PPO does: the advantage filter, V-MPO,
  advantage-weighted regression, and learners offline from the record of the champions'
  duels. That record keeps the scores of every answer, but its duels were played at the
  champions' first choices: one answer a position, and only its result known
  (`tools/distill_record.py`).
- **The search's gain lies behind such answers** ([2026-11-29](2026-11-29-network-search.md)),
  read again for this record from its files:
  - where the search left the first choice, the first choice's log chance was a median 8.3
    over that of the answer taken, whose median chance was 2.1e-4 at 960 updates and 2.3e-4
    at 15,360;
  - in the Main Phase at 960 the first choice is left at 4.4% to 7.3% of decisions in every
    band of the chance the network gives it, from under 0.5 to over 0.999. How sure the
    network is does not tell where it errs;
  - the Main Phase gain a searched decision is 0.276 points at 960 and 0.270 at 15,360, so
    sixteen times the training does not reduce it;
  - 82% of the gain is a switch to an answer of another kind: 7.67 of 9.32 points a game at
    960, and 7.29 of 8.83 at 15,360.
- **A value of every answer would give a method a way past it.** Each answer would be learned
  about without being played at that decision, and moved by its predicted lead, not in
  proportion to its chance. Of the methods the consultation weighed, only this one has a
  mechanism for a steeper slope. It is not built unless this gate passes.
- **Against it:**
  - [Learning the search's leads](2026-10-07-search-leads.md): a head taught the leads of a
    search played by the policies' pilots ranked unseen alternatives at a correlation of 0.49,
    where eight worlds allowed about 0.72. It found which answers do worse, not which do
    better.
  - [Imitating the search](2026-10-05-search-imitation.md): a learner taught the answers a
    pilots' search played, on up to 7,680 games, gave them at 9% of the departures of games
    it had not seen, and won no more often than its control.
  - [The search as a teacher](2026-11-30-search-teacher-gate.md): the search's answers,
    fitted in half the games, did not carry to the other half's decisions.
  - The noise, as the consultation read it from the same files. An answer's true lead
    spreads 5 to 10 points from decision to decision, and one world played with both answers
    carries some 35 points of noise. An alternative ahead of the first choice in worlds 1 to
    4 stays ahead in worlds 5 to 8 at 22% of decisions, against 11% for any alternative.
- **The labels exist.** Each decision the search searched at both lengths is in
  `analysis/search-teacher/960` and `15360` (`labels.jsonl.gz`), with the view it was packed
  from, checked against the search's record when the teacher's gate was made. Each answer's
  results in the search's worlds are in `analysis/network-search/960.json` and `15360.json`.
  No duel is played.
- **Heads by the kind of answer** were proposed on 2026-12-04 for gen 3. The consultation
  found no kind better on average: a fixed shift by kind, fitted on half the games, loses on
  the other half. It read the error as which position calls for which kind. A head of the
  state with an output for each kind is read here beside the head of the answer, at no cost
  of its own.

## Design

- **The decisions.** Every searched decision of both lengths: 31,429 at 960 and 35,326 at
  15,360.
  - At each, the network's six likeliest answers, its first choice among them, were played on
    in the same eight worlds, dealt again from what the seat cannot see. That is the search's
    first stage. The first choice and the two best of those that did better than it then went
    on to 32 worlds.
  - In all, 76,834 alternatives to a first choice at 960 and 86,674 at 15,360. Of these,
    75,975 and 84,868 have a result in a world where the first choice has one.
- **The target.** An alternative's lead over the first choice, in points:
  - its mean result in the first stage's eight worlds, less the first choice's in the same
    worlds, paired world by world;
  - a world in which either has no result is left out, and an alternative with no world left
    is left out and counted.
- **The halves.** As in the teacher's gate, the 514 games are split by the parity of their
  place in the suite.
  - The even half is fitted and the odd half is read.
  - Within the even half, places 0 mod 4 are fitted, and places 2 mod 4 choose each fit's
    length and each rule's margin.
  - The two lengths are the same 514 deals, so the 15,360 is another network on the same
    deals, not another sample.
- **The heads.** Each gives every answer a value. An alternative's predicted lead is its value
  less the first choice's. Each head is fitted on the network the search used (the mean
  checkpoints at 960 and at 15,360), its body frozen and its scores untouched.
  - **(a) By answer:** the model's own head of an answer's lead (`model.py`, `lead`, over the
    state and the answer), begun afresh.
  - **(b) By kind:** a head of the state with one output for each kind of answer. An answer's
    value is its kind's output, so two answers of one kind are not told apart.
  - **(c) Both,** their values added.

  Each is fitted by squared error to the target, every alternative alike, with Adam at 1e-3,
  minibatches of 512 alternatives and seed 2012. It runs up to 50 epochs, and the epoch with
  the least error on the choosing quarter is kept.

  Each head reads the body's outputs rescaled: each dimension less its mean and over its
  spread on the decisions of the fitted quarter, a dimension that does not vary there at 0.
  The information is the same. This was amended on 2026-12-05, before any T or G was read.
  Read raw, the state's dimensions reach 667 at 960, and a head of the state alone began at
  errors of 150 points; after 50 epochs it was still worse than no head (19.5 points against
  15.6 on the choosing quarter).
- **The baselines,** on the same halves:
  - **the chance:** an alternative rated by the log chance the network gives it;
  - **the kinds:** each pair of kinds (the first choice's and the alternative's) rated by the
    mean lead the fitted quarter shows for that pair.
- **The rule each plays by.** At each decision, the alternative it rates highest is taken over
  the first choice where that rating is over a margin.
  - The margin is the one that gains most on the choosing quarter.
  - It is raised where needed, so that the odd half switches at most 1,500 times. Past that,
    the noise in the switches' leads alone comes near the +2.0 points a game the rule asks.

## What is told (fixed before it runs)

All of the following is read on the odd half, for each length, for (a), (b), (c) and the two
baselines. Each lead is read in the answer's own first-stage worlds, with standard errors by
game.
- **T:** the mean lead over the first choice of the tenth of alternatives it rates highest, in
  points.
- **G:** the gain of its rule, each switch's lead summed by game, in points a game, and its
  number of switches.
- T and G by the kind of decision.
- The correlation of rated and read leads within a decision. It is told and decides nothing:
  the head of October reached 0.49 and still found only what loses.
- Each fit's length and error.

## What it decides (fixed before it runs)

The 960's reading decides; the 15,360's is told beside it.
- **A value of the answers worth its next gate.** For the best of (a), (b) and (c) by G, all
  of these hold:
  - T is over zero by two standard errors;
  - G is at least +2.0 points a game, and over zero by two standard errors;
  - G is over the chance baseline's G by two standard errors, paired by game;
  - at 15,360 its T and its G are of the same sign.
- **Closed.** T is zero or below, or G is not over the chance baseline's by two standard
  errors. A value of the answers not played, learned from their results, is then not built on
  this deck's data.
- **Not decided.** Neither of these. The fit is then made once more with the network's body
  free, and read by the same rules, with no arm either way.
- **The kind.** (b) or (c) is kept over (a) only where its G is over (a)'s by two standard
  errors, paired by game. Otherwise the kind adds nothing to what the answer tells.

## What a result would mean

- **A pass** is a bound from above. Its labels come from up to six answers each played
  evenly, which training never sees. Two gates would follow before any method:
  - the head's rule played as a seat on the odd half's deals, at least 2,000 of them, kept at
    +1.0 points over the plain champion, paired by deal. Leads summed over a game stop adding
    up once the game has many departures;
  - then the head taught on the floor's forced answers in a frozen champion's duels, some
    50,000 of them, after the floor's check of stability.

  Only then would a method be designed: a value of every answer, with an update that moves
  each answer by its predicted lead, held near the policy.
- **A failure** closes the family on this data and this one deck, not at the pool's scale.
  `game-0104` loses more than it wins against batch seven. A second searched deck, six to ten
  hours of play, is the check this gate does not make.

## Where and when

On the development machine, beside its queue, at the lowest priority. It plays no duel.
- The views are packed by the library, and the network's body runs over them once on the
  card, in minutes.
- The heads are fitted on the card or the processor, in some hours at most.

It is made by a tool of its own, `tools/answer_values.py`, whose parts are tested apart from
the machine.

## Results (read on 2026-12-05)

- **The decisions.** Every searched decision joined to its label, each game's in order, and
  every one as recorded: 31,429 at 960 and 35,326 at 15,360. The network's first choice over
  each view packed again is the record's at every decision. Alternatives with a lead: 75,975
  at 960 (859 left out) and 84,868 at 15,360 (1,806); at 960, 20,618 fitted, 19,727 choosing
  and 35,630 read.
- **The fits.** On the choosing quarter none beats a constant. With no head (a lead of 0) the
  root error there is 15.6 points at 960 and 17.3 at 15,360, and 15.3 and 16.9 with the mean
  lead. The heads read 16.1, 17.0 and 18.0 at 960, kept after 4, 4 and 9 epochs. Their error
  on the fitted quarter falls to 7 to 9 points by the fiftieth epoch: they learn the fitted
  quarter's results by heart. This is what the noise allows: eight worlds leave some 12 points
  of noise in a lead, whose spread is 14 to 17.
- **Read on the odd half, at 960** (it decides), in points, standard errors by game:

  | | T | G a game | Switches | Correlation within a decision |
  | --- | --- | --- | --- | --- |
  | (a) by answer | −2.08 ± 0.27 | −0.63 ± 0.73 | 126 | 0.09 |
  | (b) by kind | −2.24 ± 0.45 | −1.97 ± 0.63 | 197 | 0.09 |
  | (c) both | −1.66 ± 0.35 | −0.51 ± 0.49 | 80 | 0.09 |
  | The chance | −0.46 ± 0.16 | −2.30 ± 1.40 | 1,410 | 0.15 |
  | The kinds | −1.04 ± 0.27 | −0.05 ± 0.05 | 1 | 0.15 |

  - The tenth of alternatives each head rates highest trails the first choice by 1.7 to 2.2
    points. That is further behind than the tenth the network itself gives the most chance,
    and further than the kind pairs' table rates highest.
  - Paired by game, (c) over the chance is +1.79 ± 1.31, and (a) +1.67 ± 1.36. Neither is
    two standard errors over: every switch of the chance's rule loses, and the heads' rules
    switch less.
  - By the kind of decision, the best head's T is negative in each: Idle −1.35 ± 0.37,
    Battle −2.60 ± 0.67, Chain −2.06 ± 0.84, YesNo −7.03 ± 5.06. No kind's G is two
    standard errors from zero.
- **At 15,360** (told beside): T −2.10 ± 0.30, −2.40 ± 0.36 and −1.53 ± 0.28 for (a), (b)
  and (c), against −0.47 ± 0.15 for the chance. On the choosing quarter (b) and (c) find no
  margin that gains, and (a) switches 4 times on the odd half (+0.15 ± 0.11 a game).
- **What it decides,** by the rules fixed before it ran: **closed.** The best head by G at
  960 is (c): its T is −1.66, at zero or below, and its G is not over the chance's by two
  standard errors. The kind is not kept: (b) less (a) is −1.34 ± 0.93, and (c) less (a)
  +0.12 ± 0.61.

## Conclusion

A head fitted on the search's results in a quarter of the games does not find, at the other
half's decisions, the answers the network gives little chance that beat its first choice. The
alternatives it rates highest lose about two points to the first choice: more than those the
network itself rates next. What it learns of eight worlds' results is mostly their noise. A
head that knows only the answer's kind does no better: told the kind beside the answer, the
head reads as the answer alone. By the rules fixed before it ran, a value of the answers not
played, learned from their results, is not built on this deck's data. Like
[Learning the search's leads](2026-10-07-search-leads.md), it tells what loses rather than
what wins; like [the search as a teacher](2026-11-30-search-teacher-gate.md), what it learns
of the search does not carry to the games it was not fitted on.

The failure closes the family on this data and this one deck only. A second searched deck is
the check this gate does not make.

Next step: none for a value of every answer. The other way to move an answer the network almost
never plays is play forced on it: [the floor](2026-12-03-floor-by-chance.md), whose arms run
after the champions.

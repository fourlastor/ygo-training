# Training past the doubling, by a session of its own

**Status:** COMPLETED

**Proposed:** 2026-12-01, as a test of whether an agent session working apart from this one,
told to aim at the outcome rather than at what the records had found, finds a way to train
that does not cost a doubling for each step of a champion's gain. It worked in a clean clone
of this repository on the development machine, its pushes disabled, the records read and
left unedited, and reported by message. Its readings were agreed on 2026-12-01, before it
reported.

**Last updated:** 2026-12-02 (read: partly; runs that take turns are a clock for one
student, and no way of training it tried changed the slope)

The questions:
- Is there a way of training that takes `game-0104`'s champion from its 960th update to the
  strength of its 15,360th in an eighth of the time, under four hours of the development
  machine's card, or that gains more for each doubling than the recipe does?
- Played against by the session itself, does batch seven's network show anything about its
  play that was not known?

## Why

- A champion gains about the same for each doubling of its training: some 1.75 points a
  doubling for `game-0104`'s from 960 to 15,360 updates
  ([A champion sixteen times as long](2026-11-28-champion-extended.md)). The review of the
  champions' growth found no strategy that beats it, but it only read the evidence
  (`reports/2026-11-29 champion growth (Fable panel).md`); and the update's step was not the
  lever ([A champion's step, forked from 960](2026-11-29-step-fork.md)).
- A session of its own, with hours on a card, could try what a reading cannot.

## Design

- **The bar**: from `game-0104`'s 960th update (its weights and its optimizer's state) to the
  15,360th's strength on the deck's suite, in an eighth of the time the recipe takes; then a
  second deck.
- **The match**: the session plays batch seven's network at its first choice, two of the
  strongest decks of the pool, decks swapped each game, at least three games.
- **Its measures**: the deck's suite against batch seven at its first choice, as
  `tools/deck_clusters.py gain` reads it. Arms chosen on other deals of the same suite (seeds
  7001 to 7003), the champions' own deals kept for final measures.

## Readings (fixed on 2026-12-01, before it reported)

- **It worked**: a method reaches the bar, or gains more for each doubling than the recipe by
  two standard errors on the measure, holding on a second deck and when played again here on
  the same deals.
- **Partly**: more points for the same hours without a better slope (a shift), by two
  standard errors; or something about the network's play from the match that was not known.
- **Nothing**: claims that do not hold when checked, or only ways of training already run.
- Every gain, lead and share below, but those said to be its own, was checked here from its
  measures with this repository's own tools (`tools/deck_clusters.py gain`,
  `tools/teacher_driven_report.py`), on the same deals; each reproduced to its last digit.
  Times and entropies are from its runs' logs. The measures, the logs, the session's report
  and the match's games are kept in `analysis/fresh-agent/`.

## Results (read on 2026-12-02)

**Partly**, on one count: runs that take turns are a clock for a single run, about twice as
fast for a distillation's student at no cost in what it keeps. The bar was not met (its timed
run was stopped early, once the clock below was known to be no gain for champions), and no
way of training changed the slope.

**Runs that take turns** (`Ring` on the session's branch): several runs of one recipe, each
playing its own duels at the same time and making its pass in turn, each pass begun from the
weights and the optimizer's state the pass before it left; three runs taking turns are one
optimizer making the same steps in order, by test.
Brought to main on 2026-12-10 (`ygo_training/ring.py`, launched by
`experiments/commands/ring.sh`) for gen 3's runs from nothing, the branch kept in
`analysis/fresh-agent/past-the-doubling.bundle`. As ported it also hands on each weight's own
count of steps and the cards a model was trained on, begins a ring from nothing on one
network, goes on from the learner launch after launch, and stops as one; the session's
summed and averaged runs and its floor held are not brought.

- *A distillation's student*: the student of sixteen teachers at 7M, by the command of the
  control of [Distillation on the teachers' duels](2026-12-01-teacher-driven-distillation.md)
  (the same teachers, start, weights, rate and minibatch), as four runs taking turns, each on
  its own seed of duels, each run's samples and teachers' answers worked out before its
  turn. To 512 updates' worth in 39.5 minutes on the development machine's card, against
  some 84 for one run on that card (9.9 seconds an update).

  | Updates' worth | The control keeps | Four runs taking turns keep | Against the control, paired | The rest of the pool, against the start |
  | --- | --- | --- | --- | --- |
  | 256 | 0.751 | 0.744 | −0.05 ± 0.08 | +0.28 ± 0.19 (holds) |
  | 512 | 0.789 | 0.784 | −0.03 ± 0.08 | +0.46 ± 0.19 (holds) |

  At about the same minutes, four runs to 512 against one run to 256: +0.19 ± 0.09 points.
  Both measured at one checkpoint (the control's mean is the mean of one). A fourth run only
  waits for the pass and eight did not fit the card's 12 GB: the pass bounds it near 2.2
  times. One run against one control, made on the CUDA machine.
- *A champion*: six runs make 1,474 of the recipe's updates an hour on the development
  machine's card against some 500 for one run alone, and six champions made at once make
  1,879 between them: one champion sooner, none cheaper.
- *They learn from an update what the recipe does*: `game-0104` from 960 by two runs taking
  turns, against the old run's own means on the other deals (seeds 7001 and 7002), −0.19 ±
  0.31 at 960 updates' worth and −0.21 ± 0.34 at 2,880; over the old 960 mean +1.79 ± 0.33,
  +2.79 ± 0.35, +3.25 ± 0.29 and +3.90 ± 0.29 at 960, 1,920, 2,880 and 3,840 updates' worth
  (three seeds from 2,880), 1.55 ± 0.32 points a doubling against the record's 1.75.

**No way of training changed the slope**, all from `game-0104`'s 960th update:

| Change to the recipe | Length | Against the recipe | Seeds of deals |
| --- | --- | --- | --- |
| A rate of 3e-4 | 240 updates | −0.86 ± 0.52 | one |
| GAE's λ at 0.8 (3.8 times the signal a duel along the recipe's direction, offline) | 240 updates | +0.26 ± 0.34 | two |
| PPO's clip at 0.4 | 1,200 updates' worth | −0.11 ± 0.34 | two |
| The clip at 0.4 and λ at 0.8 | 1,200 updates' worth | −0.00 ± 0.34 | two |

- A wider clip sharpened the policy (an entropy of 0.22 and 0.19 against 0.30) and won about
  a point more of the duels it drew; its first choice did not change faster.
- Its report also tried, with no gain: three passes over each update's duels; several runs'
  updates summed, which diverged, or averaged, which made no progress; weights further
  along a champion's displacement, or two champions averaged; the network search's leads
  fitted as advantages. These figures are its own, not checked here.

**A floor on the network's confidence.**
- The floor as built cannot be trained. Its runs are the evidence of the floor's withdrawal
  ([A floor on the network's confidence](2026-11-30-confidence-floor.md)).
- The session's own repair holds a forced answer that lost at the floor's share, never
  pushing it under. It is stable to 2,880 updates' worth.
- It costs at first choice at every length. With a forced answer at 3% of the decisions:
  −0.90 ± 0.34, −0.57 ± 0.36 and −0.60 ± 0.29 against the control at 960, 1,920 and 2,880.
  At 10%: −1.60 ± 0.35, −2.40 ± 0.37 and −2.13 ± 0.33. Three seeds at 2,880, two before.
- No change of slope.
- The hold also lifts the forced answers and never pushes them down, and it flattened the
  policy: an entropy of 0.55 and 0.78 against the control's 0.30. So the cost is that hold's.
  It does not tell what a floor that keeps forced answers from sinking without lifting them
  would do.

**The match**: batch seven's network at its first choice won 3–2, `machina` and
`six-samurai` swapped each game; the first seat won all five. Its errors were first choices
it was sure of, about cards it could not see and the other deck's texts, the kind the
network search and the exploiters had found. Nothing new.

## Conclusion

Partly. Runs that take turns buy one run's hours, about twice for a 7M student of sixteen
teachers on the development machine's card, and nothing for champions made six at once.
Nothing tried changed what an update buys at first choice. This matches the step fork: the
update's step, its credit and its clip are not the lever.

**Next step:** time runs that take turns against a single run on the 16M and 37M students
taught from the 256 champions' record, once those students are trained. With 256 teachers
on the card, a run that asks them cannot take turns with others. What of the session's code
comes back is decided then. Before any floor runs again, as the floor's record says: a run
stops on a loss gone non-finite, and a forced answer's bad result counts by the chance it
was played with.

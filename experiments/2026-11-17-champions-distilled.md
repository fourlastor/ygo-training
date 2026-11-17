# Champions distilled on-policy into the pool's network

**Status:** FUTURE (proposed on 2026-11-17, to be taken on once the runs then queued are
read; designed on the result of
[Champions of a cluster's decks](2026-11-17-champions-of-clusters.md), its readings fixed
before its run)

**Proposed:** 2026-11-17

**Last updated:** 2026-11-17 (proposed, from a review of how the training of large
language models consolidates specialists)

Whether champions can be brought back into the pool's network by distilling them on the
network's own duels, keeping most of what each gained, so that champions of the pool's
clusters become teachers of a network that keeps training instead of sources of
recordings for a copy made again from scratch.

## Why

A review of the training of large language models, made on 2026-11-17 at the
suggestion of a community chat, found the labs consolidating specialists trained by RL
from one start into a single model, and moving from training on the specialists'
outputs to distillation on the student's own outputs:

- DeepSeek-V3.2 trains a specialist a domain by RL from one checkpoint, trains the final
  model on their data, then runs one mixed RL stage; it gives no figure for either step
  ([DeepSeek-V3.2 §3](https://arxiv.org/html/2512.02556v1)). DeepSeek-V4 consolidates more
  than ten specialists by a divergence to each, computed over every answer on the
  student's own outputs, also without figures
  ([DeepSeek-V4 §5.1](https://arxiv.org/html/2606.19348)).
- The one head-to-head comparison, of three RL teachers from one start
  ([MOPD, June 2026, Table 2](https://arxiv.org/html/2606.30406)), kept of the teachers'
  gains 0.94 by distillation on the student's own outputs, 0.88 by one mixed RL stage,
  0.86 by summing the teachers' weight changes (task arithmetic), 0.82 by training on the
  teachers' own outputs, and 0.33 by averaging weights; distillation needed a fifth or
  less of mixed RL's samples. Qwen3's 8B model gained more from distillation on its own
  outputs than from RL, at a tenth of the compute
  ([Qwen3 Table 21](https://arxiv.org/html/2505.09388v1)); GKD found distillation on the
  student's outputs ahead of training on fixed outputs
  ([GKD §4](https://arxiv.org/pdf/2306.13649)).
- In games, Honor of Kings distilled teachers of fixed lineups into one network, which
  then converged on 40 heroes where training from scratch had not
  ([HoK §3.3](https://arxiv.org/abs/2011.12692)).

The records here fit that ordering. A copy taught on a specialist's own games kept nine
tenths of its lead in such games but won 41.0% against it in the mirror it was never
shown, and soft labels did no better there
([Copy of the specialist](2026-10-22-copy-of-the-specialist.md)): the weakness of
training on the teacher's own outputs. The pool's hold is already distillation on the
network's own duels, a divergence to a frozen network at the old decks' decisions, and
it kept them ([The expanded pool](2026-11-02-expanded-pool.md)). An update of one
matchup is some two fifths signal where the pool's is 2.5%
([The signal of an update](2026-10-22-update-signal.md)): champions learn where the
signal is, and distillation hands it back at every decision. None of the sources
distils sixteen teachers into a network of some 7M parameters: the fraction kept here is
the unknown this experiment measures.

## Design, to be fixed before the run

- **Teachers**: the champions of the two clusters of
  [Champions of a cluster's decks](2026-11-17-champions-of-clusters.md) (`game-0482`'s and
  `game-0086`'s), their means at 1,920 updates, where they gain; otherwise single-deck
  champions of the same clusters.
- **Student**: batch seven's network (its mean at 3,840 updates), the champions' start,
  on PPO at the batches' settings and, at each decision of a seat playing a deck of one
  of the two clusters, the divergence to that cluster's champion, computed exactly over
  the decision's answers (the hold's soft cross-entropy); at every other decision, the
  divergence to the frozen start, as the hold. The network in both seats, the two
  clusters' decks given a large share of the learner's seats as new decks had in the
  batches, the other seat drawn by cluster. A few hundred updates, measured at half and
  end.
- **A merge beside it**, measured only: the start plus both champions' changes summed
  (task arithmetic); if it keeps three quarters of the gains or more, the student starts
  from it, as Command A fine-tunes after merging
  ([Command A §3.4.3](https://arxiv.org/pdf/2504.00698)).
- **Measured** as the champions of a cluster's decks are, on the same decks and deals:
  each cluster's test deck, seven drawn and two held out, against the start; and the rest
  of the pool against the start, on the batches' suites.
- **To build**: the divergence chosen per seat by the seat's deck among several frozen
  networks (the hold chooses per duel, between two); the champions asked at the student's
  decisions as the copy's live teachers are.

Readings proposed, to be fixed with the design:

1. *The student keeps a champion's gain*: on each cluster's measured decks it keeps three
   quarters or more of its champion's gain over the start by two standard errors; not at
   half or less; otherwise not told apart.
2. *The rest of the pool holds*: the other decks no more than half a point under the
   start by two standard errors.

Told beside them: the merge's kept fraction; the fraction kept at half length, the
distillation's speed against the champions' 1,920 updates; the divergence to the start
by cluster, as an alarm for decks that slide.

What would follow: kept, champions of all sixteen clusters distilled the same way; not
kept, the same champions distilled into the network made twice as wide with its answers
unchanged, and widened before the sixteen if the fraction kept rises by 0.15 or more.

Cost on the CUDA machine: about half a day of the card once the champions exist, the
merge about two hours of measure.

**Current next step:** none until [Champions of a cluster's decks](2026-11-17-champions-of-clusters.md)
is read; then the design and readings above are fixed and confirmed before anything is
built.

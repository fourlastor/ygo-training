# Champions distilled on-policy into the pool's network

**Status:** ACTIVE

**Activated:** 2026-11-18, when [Champions of a cluster's decks](2026-11-17-champions-of-clusters.md)
was read and closed; its first run, 8 updates of distillation alone, had been made and
read the same day, and its continuation to 32 updates begun. **The design and readings
were fixed and confirmed before anything was built.**

**Proposed:** 2026-11-17

**Last updated:** 2026-12-14 (active; read at sixteen games: the distillation of every deck keeps
more than `37m-record` on the 256's decks, +0.23 ± 0.03 points; 2026-12-12, read: the distillation of every deck keeps it, 0.875 of the gains at 8,192 updates, its student gen 2's network, its second reading near its mark and measured longer; the student looser than its teachers where it was taught, by about two thirds of the line's largest step, as sure as batch seven where it was not; agreed: gen 2 ends with the distillation of every deck, the tail of self-play withdrawn before it ran; the student's sureness to be read beside batch seven's line, its readings fixed before it is read; 2026-12-09, agreed: the distillation of every deck makes 8,192 updates, its design and readings fixed before it runs; 2026-12-08, agreed: the distillation of every deck is one run, taught on-policy from its champions, not from a record, at `37m`'s width once a student eight times as wide was read; on 2026-12-06 read: on the decks they were not taught, new or the pool's own, the students keep a tenth to a fifth of each deck's own champion's gain; agreed: the students from the record measured on three decks no network was trained on, against each deck's own champion; on 2026-12-05 the students from the record read: both keep it, `37m-record` 0.85 of the gains and `16m-record` 0.78; the width keeps more, +0.44 ± 0.02 points; the record keeps less than the student's own duels, 0.08 ± 0.02 points under `16m`; `37m-record` at 2,048 updates keeps more than `16m-record` at 4,096, so a distillation half as long is weighed for the wider network; on 2026-12-03 agreed: after the distillation of every deck, where a loss remains, a tail of self-play with each seat held to its champion; `16m` read: keeps it, 0.79 of the gains; on 2026-12-01 the 256 champions' distillation fixed: `16m` on-policy, `16m-record` and `37m-record` from a record of the teachers' duels; distillation on the teachers' duels read and closed, not told apart from the student's own duels: the 256 champions' duels can be recorded once; on 2026-11-27 a champion's other seat read and closed: the champions to come learn only their own seat, batch seven's network held in the other, from the fifth round, drawn the same day; on 2026-11-26 the hundred and twenty-eight teachers read: batch
seven's network not told apart, 0.69 of the gains, the same twice as wide keeps it, 0.84,
more by +0.87 ± 0.04 points paired, the rest held by both; champions twice as wide read
and closed, not told apart; on 2026-11-25 champions twice as wide fixed in a record of their own, to be made
before the development machine's next twenty champions, agreed and drawn the same day,
the third round's other ten and a fourth round's first ten; on
2026-11-24 champions go on being made, two more rounds of one
deck of each cluster drawn, 128 champions with them; on 2026-11-23 the sixty-four's
student continued to 4,096 updates read: keeps it, 0.77 of the gains in 33,280 duels a deck, the rest +0.5 ± 0.2
(holds), the sixteen decks not told apart from the student of sixteen where it stopped;
on 2026-11-22 that continuation fixed before it ran, champions of twelve more decks
queued after it, and sixty-four teachers at once read: not told apart,
0.73 of the gains kept in 16,640 duels a deck, the rest +0.2 ± 0.2 (holds), the sixteen
decks a quarter of a point under the student of sixteen and the student still rising;
the ten champions past 960 read: about a point a doubling past 960, as before it; on
2026-11-19 the sixteen continued to 512 updates and read, keeps it, 0.79; on 2026-11-18
sixteen teachers at once designed, confirmed and built;
continued to 32 updates and read: keeps it, 0.82 and
0.89 of the gains in 8,320 duels a deck, the rest −0.4 ± 0.2; its first 8 updates read: the student keeps 0.68 and 0.69 of the two
champions' gains in 2,080 duels a deck, not told apart from either mark; the rest of
the pool −0.2 ± 0.2; earlier the same day, refused to begin as built, its cluster
teachers not reading that they gain; proposed on 2026-11-17 from a review of how the training of large
language models consolidates specialists, its design and readings confirmed, the
length, the routing of the decks held out, the measure of the rest of the pool and the
pooling of the two clusters fixed with them)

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

## Design (confirmed on 2026-11-17, before anything was built)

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
  end. Fixed with the confirmation: 480 updates, about a sixth of the champions' 1,920, as
  the sources' distillation needed a sixth or less of RL's samples; a checkpoint every
  20, each point read by the mean of its last six; the 83 decks of the two clusters the
  champions trained at four times another deck's share of the learner's seat, as the
  batches gave new decks about four times an old one's; the 32 decks held out of every
  champion's opponents never played, in either seat, so that they still measure what the
  student never met; a decision of a seat playing one of a champion's 83 decks held to
  that champion, every other decision to the start.
- **A merge beside it**, measured only: the start plus both champions' changes summed
  (task arithmetic); if it keeps three quarters of the gains or more, the student starts
  from it, as Command A fine-tunes after merging
  ([Command A §3.4.3](https://arxiv.org/pdf/2504.00698)).
- **Measured** as the champions of a cluster's decks are, on their suites and deals: each
  cluster's test deck, seven drawn and two held out, against the start, beside that
  measure's start and champion; and the rest of the pool, one deck drawn at random from
  each of the fourteen other clusters (never a deck held out), 4 games against each deck
  of the pool, by the start and the student. The merge on both.
- **To build**: the divergence chosen per seat by the seat's deck among several frozen
  networks (the hold chooses per duel, between two); the champions asked at the student's
  decisions as the copy's live teachers are.

Readings proposed, to be fixed with the design:

1. *The student keeps a champion's gain*: on the clusters' measured decks the champions
   trained, the two clusters pooled, it keeps three quarters or more of its champion's
   gain over the start by two standard errors (**keeps it**); half or less by two (**does
   not**); otherwise not told apart.
2. *The rest of the pool holds*: the fourteen other decks no more than half a point under
   the start by two standard errors (**holds**); half a point under or more by two
   (**slides**); otherwise not told apart.

Told beside them: each cluster alone; the decks held out; the merge's kept fraction and
the rest of the pool under it; both readings at half length, the distillation's speed
against the champions' 1,920 updates; the divergence from the start and from each
champion through the run, as an alarm for decks that slide; the hours.

What would follow: kept, champions of all sixteen clusters distilled the same way; not
kept, the same champions distilled into the network made twice as wide with its answers
unchanged, and widened before the sixteen if the fraction kept rises by 0.15 or more.

Cost on the CUDA machine: about half a day of the card once the champions exist, the
merge about two hours of measure.

Built on 2026-11-17 (`experiments/commands/champions-distilled.sh`: the trainer's
divergence chosen seat by seat among several frozen networks, `train
--distill-teachers`; `tools/merge_checkpoints.py`; `tools/deck_clusters.py`'s
`distill-weights`, `distill-teachers`, `others`, `merge-keeps` and `distilled-report`)
and tried on the development machine's processor at the run's sizes for 4 updates,
the start standing in for the champions. The run refuses to begin unless the champions
of a cluster's decks read that they gain, the design's condition for them to teach.

Queued on the CUDA machine after [Champions of a cluster's
decks](2026-11-17-champions-of-clusters.md), it refused to begin on 2026-11-18 as built:
those champions read not told apart (+1.26 ± 0.24 points against the start, under the
mark of two), not that they gain.

## The single-deck champions as teachers, distilled alone first (fixed and confirmed on 2026-11-18, before anything was built for them)

The design's other teachers, as fixed on 2026-11-17: the single-deck champions of the
same clusters. What had been fixed for cluster teachers was fixed for them on 2026-11-18,
before anything was built, and with it what is asked first: whether several champions can
be distilled into one network efficiently. Once there are champions of every deck, the
aim is to distill them together into one network and then perhaps go on with PPO.

- **Teachers**: the champions of the two clusters' test decks, `game-0482`'s and
  `game-0086`'s (the `clusters` arm of
  [Champions against the pool's clusters](2026-11-16-champions-against-clusters.md), their
  means at 960 updates), PPO from the same start as the student: +8.8 and +5.1 points
  against it on the measure of the champions of a cluster's decks. Each teaches its own
  deck alone.
- **Distillation alone**: the student plays only the two decks in the learner's seat,
  each alike, against a deck of the pool in the other seat, drawn by cluster as fixed,
  never one held out. PPO's policy loss is off, its value loss and entropy bonus left as
  they are. A decision of a seat playing `game-0482` is held to its champion, one playing
  `game-0086` to its, and every other decision, the other seat's, to the start, each at
  the hold's weight. 8 updates of 520 duels: 2,080 duels each in the learner's seat,
  against the 499,200 its champion trained on. Read at 4 and 8 updates, each point by its
  own checkpoint. If the student falls short of a reasonable strength on the two decks,
  more of their duels follow, twice or four times as many.
- **The first reading** is taken on the two test decks against their own champions'
  gains, the two pooled, with the same marks: three quarters or more by two standard
  errors keeps it, half or less does not. The two clusters' other measured decks, no
  longer taught, are told beside. The second reading, the merge (now the start plus the
  two single-deck champions' changes) and the rest stand as fixed. With the other decks
  only in the other seat, the second reading tells less than in the run fixed on
  2026-11-17.

Considered and set aside the same day: the two decks at four times another deck's share
of the learner's seat within the 480 updates of PPO fixed on 2026-11-17, some 1,900 duels
each among the pool's ordinary training. That costs sixty times the updates for the same
duels of the two decks, and asks a further question, whether the rest of the pool holds
while the champions teach. It is the run for that question once distillation is shown to
keep the gain.

Built on 2026-11-18 (`896105ea`: a zero policy loss allowed where the run distils;
`tools/deck_clusters.py`'s `--teachers single` and `--learner taught`; distillation alone
the default of `experiments/commands/champions-distilled.sh`) and tried on the development
machine's processor at the run's sizes for 4 updates, the start standing in for the
champions: every decision trained was held to its network.

## Results (read on 2026-11-18)

Run on the CUDA machine from 12:25 to 13:26 on 2026-11-18 (`analysis/champions-distilled/`,
its report in `report.txt`): the merge measured, the student begun from the start (the
merge's first reading not told apart), its 8 updates in 97 seconds, then the measure.

1. **The student keeps a champion's gain: not told apart.** After 8 updates, 2,080 duels
   a deck, the two decks pooled: its gain less three quarters of its champion's
   −0.5 ± 0.3 points, less half of it +1.3 ± 0.3; more than half and less than three
   quarters, by two standard errors. `game-0482` +6.0 ± 0.5 points against the start
   where its champion gained +8.8 ± 0.6 (0.68 of it), `game-0086` +3.5 ± 0.5 where its
   champion gained +5.1 ± 0.5 (0.69).
2. **The rest of the pool holds: not told apart.** −0.2 ± 0.2 points against the start
   over a deck of each other cluster: within half a point, but not by two standard
   errors.

Beside them:

- At 4 updates, 1,040 duels a deck: 0.53 and 0.56 of the champions' gains, the rest
  −0.4 ± 0.2.
- The two clusters' other decks measured, no longer taught, −0.3 ± 0.2 points; their
  decks held out −0.0 ± 0.3.
- The merge: `game-0482` +6.5 ± 0.6 (0.74 of its champion's gain), `game-0086`
  +1.5 ± 0.5 (0.29), the rest of the pool −7.3 ± 0.3 (slides). The two champions' changes
  summed take every other deck down some seven points.
- The divergence from each champion at its deck's decisions fell from 0.157 and 0.153 at
  the first update to 0.043 and 0.057 at the eighth, still falling; from the start at
  the other seat's decisions it rose from 0.003 to 0.008.
- 97 seconds of updates, where each champion trained some 5 hours (960 updates).

What it says: distillation on the student's own duels brought two thirds of each
champion's gain into the pool's network in 2,080 duels a deck, 0.4% of what the
champion trained on, and the student was still nearing its teachers when it stopped.
Summing the champions' changes kept less of one gain and cost the rest of the pool
seven points.

Agreed the same day, the student short of three quarters: the same run continued to 32
updates, read at 16 and 32 (4,160 and 8,320 duels a deck) beside 4 and 8, on the CUDA
machine from 13:53 (`UPDATES=32 POINTS="4 8 16 32"`, at `896105ea` as before).

## The run continued to 32 updates (read on 2026-11-18)

Its 24 updates more and the measure of updates 16 and 32 ran from 13:53 to 14:34, some
6 minutes of updates in all for the 32.

1. **The student keeps a champion's gain: keeps it.** After 32 updates, 8,320 duels a
   deck, the two decks pooled: its gain less three quarters of its champion's
   +0.7 ± 0.3 points, less half of it +2.4 ± 0.3. `game-0482` +7.2 ± 0.6 points against
   the start where its champion gained +8.8 (0.82 of it), `game-0086` +4.5 ± 0.5 where
   its champion gained +5.1 (0.89).
2. **The rest of the pool holds: not told apart.** −0.4 ± 0.2 points over a deck of each
   other cluster.

Through the run, the share of each champion's gain kept and the rest of the pool:

| Updates | Duels a deck | `game-0482` | `game-0086` | The rest |
|---|---|---|---|---|
| 4 | 1,040 | 0.53 | 0.56 | −0.4 ± 0.2 |
| 8 | 2,080 | 0.68 | 0.69 | −0.2 ± 0.2 |
| 16 | 4,160 | 0.75 | 0.80 | −0.1 ± 0.2 (holds) |
| 32 | 8,320 | 0.82 | 0.89 | −0.4 ± 0.2 |

Beside them: the two clusters' other decks measured, no longer taught, +0.1 ± 0.2 points
at 32 updates; their decks held out −0.2 ± 0.3. The divergence from each champion at
its deck's decisions was 0.023 and 0.029 at the end, still falling; from the start at
the other seat's decisions, 0.009.

What it says: distillation on the student's own duels kept more than three quarters of
both champions' gains in 8,320 duels a deck, under 2% of what a champion trained on,
and some 6 minutes of updates for the two; it had not stopped rising. The rest of the
pool, played only in the other seat, stayed within half a point at every point, though
by two standard errors only at 16 updates.

Whether the divergence the run logs at every update could stand in for a measure (looked
at on 2026-11-18): the share of a champion's gain still missing went down with it at the
four points, but not at one rate for both decks. `game-0482` missed 7.4 to 7.9 times its
divergence from its champion (0.063, 0.043, 0.033 and 0.023 at 4, 8, 16 and 32 updates),
`game-0086` 5.7 times at 4 updates and 3.7 at 32 (0.077 to 0.029). One rate for both
puts a share within 0.06 (0.04 to 0.09 off at single points). The divergence tells when
a copy stops coming closer, not how much of a gain it keeps: the readings stay measured.
The sixteen decks at 128 and 256 updates tell whether a rate taken from one measure of a
deck holds at its next.

## Sixteen teachers at once (fixed and confirmed on 2026-11-18, before anything was built for them)

The design's own follow-up for a student that keeps the gain: champions of all sixteen
clusters distilled the same way, here as single-deck champions. It asks whether
distillation keeps the gains of many teachers at once, where two had kept 0.82 and
0.89. Confirmed on 2026-11-18, once the CUDA machine had been measured for runs at once
(six at a time hold their speed; `docs/commands.md`, the card's memory).

- **Teachers**: a champion of one deck of each of the sixteen clusters. A cluster's deck
  is chosen as the clustering tool chose the three test decks: its game Deck nearest the
  cluster's mean strength, never one of the two that fill the engine's memory, nor one
  held out, which keeps the 32 held-out decks unplayed. That gives the three champions
  made before (`game-0213`, `game-0482`, `game-0086`) and thirteen to train: `game-0010`,
  `game-0319`, `game-0459`, `game-0432`, `game-0400`, `game-0157`, `game-0267`,
  `game-0216`, `game-0076`, `game-0240`, `game-0060`, `game-0252` and `game-0344`
  (clusters 3 to 15). Each is trained as the three were: PPO from batch seven's network
  at 1e-4 for 960 updates of 520 duels, its deck in the learner's seat against the pool
  by cluster (the `clusters` arm), none held out, read by the mean of its last six
  checkpoints at 960; six at a time.
- **Each champion's measure**: its deck on its suite against the start (16 games against
  each deck met, 64 against each held out), by the start and by the champion: the gain
  the first reading compares the student's with.
- **The student**: distillation alone, as with two teachers. Batch seven's network plays
  only the sixteen decks in the learner's seat, each alike, against the pool by cluster;
  PPO's policy loss off; each seat's decisions held to its deck's champion, the other
  seat's to the start. 8,320 duels a deck, the length that kept 0.82 and 0.89: 256
  updates of 520, read at 128 and 256. No merge.
- **The rest of the pool**: a deck drawn from each cluster other than its teacher's,
  never one held out, by the start and the student.

Readings, the same marks:

1. *The student keeps the champions' gains*: on the sixteen decks pooled, three quarters
   of each deck's champion's gain or more by two standard errors (**keeps it**); half or
   less by two (**does not**); otherwise not told apart. Each deck told beside.
2. *The rest of the pool holds*: no more than half a point under the start by two
   standard errors (**holds**); half a point under or more (**slides**); otherwise not
   told apart.

Cost on the CUDA machine: some fifteen hours for the thirteen champions six at a time,
a few hours of measure, and a few hours for the student and its measure.

Told beside, agreed on 2026-11-18 after a review of where the work goes: how short a
champion can be. Each of the sixteen champions' single checkpoints at 120, 240, 480 and
960 updates on its deck's suite against the start, the share of the gain at 960 that
each point reaches, the sixteen pooled
(`experiments/commands/champion-lengths.sh`, nothing trained, some two hours, six
measures at a time as the champions' own). With only 480 and 960 measured before (nine
tenths of the gain at 480), a curve through them puts some two thirds at 240; the length
the pool's champions are trained to is decided on these figures.

Built on 2026-11-18: `tools/deck_clusters.py teachers` writes the clusters with a test
deck in each (`data/deck-clusters/batch-seven-teachers.json`) and `others --among all`
draws the rest from every cluster, its test deck aside;
`experiments/commands/many-teachers.sh` makes the champions with
`experiments/commands/cluster-champions.sh` (the three made before are not made again),
links their measures where the distillation reads them, and runs
`experiments/commands/champions-distilled.sh` for the sixteen. Tried on the development
machine's processor at the run's sizes for 2 updates, two stand-in teachers (the start
itself) with their measures linked: the two decks alone in the learner's seat, each
held to its teacher, and the report.

## Sixteen teachers at once: results (read on 2026-11-19)

The thirteen champions trained six at a time from 18:29 to 06:47 on the CUDA machine;
the sixteen were measured six at a time in 42 minutes (no measure out of the card's
memory); the student took 1.1 hours of updates for its 256 and its measure an hour,
three measures at a time.

1. **The student keeps the champions' gains: not told apart.** At 256 updates, 8,320
   duels a deck, the sixteen decks pooled: their gain less three quarters of their
   champions' +0.0 ± 0.1 points, less half of it +1.5 ± 0.1; 0.75 of the gains kept
   (0.68 at 128 updates, not told apart either).
2. **The rest of the pool holds: holds.** +0.4 ± 0.2 points over the start at 128 and at
   256 updates, a deck of every cluster but the taught ones'.

Each deck, its champion's gain over the start and the student's (points), the share kept:

| Cluster | Deck | Champion | Student at 128 | Student at 256 | Share at 256 |
|---|---|---|---|---|---|
| 0 | `game-0213` | +2.5 ± 0.5 | +1.6 ± 0.5 | +1.4 ± 0.5 | 0.58 |
| 1 | `game-0482` | +8.8 ± 0.6 | +6.1 ± 0.6 | +7.1 ± 0.6 | 0.81 |
| 2 | `game-0086` | +5.1 ± 0.5 | +3.7 ± 0.5 | +4.2 ± 0.5 | 0.83 |
| 3 | `game-0010` | +5.6 ± 0.6 | +3.5 ± 0.5 | +4.2 ± 0.5 | 0.74 |
| 4 | `game-0319` | +3.4 ± 0.5 | +1.4 ± 0.4 | +2.0 ± 0.4 | 0.58 |
| 5 | `game-0459` | +5.5 ± 0.6 | +4.2 ± 0.5 | +4.8 ± 0.5 | 0.88 |
| 6 | `game-0432` | +4.2 ± 0.5 | +2.4 ± 0.5 | +2.9 ± 0.5 | 0.69 |
| 7 | `game-0400` | +10.6 ± 0.6 | +6.5 ± 0.6 | +6.9 ± 0.6 | 0.66 |
| 8 | `game-0157` | +8.8 ± 0.6 | +6.2 ± 0.6 | +6.5 ± 0.6 | 0.73 |
| 9 | `game-0267` | +2.8 ± 0.5 | +1.8 ± 0.4 | +2.0 ± 0.5 | 0.72 |
| 10 | `game-0216` | +5.2 ± 0.5 | +4.2 ± 0.5 | +4.3 ± 0.6 | 0.84 |
| 11 | `game-0076` | +4.8 ± 0.5 | +3.0 ± 0.5 | +3.4 ± 0.5 | 0.70 |
| 12 | `game-0240` | +3.4 ± 0.4 | +2.5 ± 0.4 | +2.4 ± 0.4 | 0.71 |
| 13 | `game-0060` | +8.3 ± 0.5 | +6.1 ± 0.5 | +6.7 ± 0.5 | 0.82 |
| 14 | `game-0252` | +7.0 ± 0.6 | +5.3 ± 0.5 | +5.2 ± 0.5 | 0.74 |
| 15 | `game-0344` | +8.0 ± 0.6 | +5.8 ± 0.6 | +6.4 ± 0.6 | 0.80 |

The champions gained +2.5 to +10.6 points over the start on their own decks, +5.9 on the
mean. The two decks distilled before kept about what they kept with two teachers at the
same 8,320 duels a deck: 0.81 against 0.82, 0.83 against 0.89. Pooled, the share still
missing fell by a fifth from 128 to 256 updates (0.32 to 0.25), where with two teachers
it fell by a third over the same doubling (0.23 to 0.16).

The divergences at the end were 0.036 to 0.074, falling by some 15% over the last 128
updates. Across the sixteen decks the share still missing does not go with a deck's
divergence (a correlation of 0.14 at 256 updates); a deck's rate at 128 updates
foretold its share at 256 to within 0.12 at single decks (0.05 at the median), whose
shares are measured to ±0.07 to ±0.25, and to within 0.02 pooled (0.73 for 0.75). The pass took
10.4 seconds an update at the end where two teachers took 7.8, each teacher asked at
each minibatch (the run's revision came before `e5717a62`).

What it says: sixteen champions distilled together into the pool's network kept three
quarters of their gains in 8,320 duels a deck, some 1.1 hours of updates, and the rest
of the pool held; the share was still rising, more slowly than with two teachers.

## The sixteen continued to 512 updates (fixed on 2026-11-19, before it ran)

Agreed on 2026-11-19 on the results above: the student goes on from its checkpoint at
256 updates to 512, 16,640 duels a deck, nothing else changed, and is measured at 384
and 512 updates as it was at 128 and 256. Readings, the same marks, at 512 updates: the
sixteen decks pooled keep three quarters of their champions' gains or more by two
standard errors (**keeps it**), half or less by two (**does not**), otherwise not told
apart; the rest of the pool **holds** or **slides** by half a point. 384 updates told
beside. Had the share still missing gone on falling by a fifth a doubling, some 0.80
would be kept at 512.

It runs at the repository's revision of the day, where each frozen network answers an
update's decisions once, before its minibatches (`e5717a62`): the same answers but for
the last digits of a batch of other decisions, held alike to 1e-5 in
`tests/test_distill.py`; the pass's time beside the first 256 updates' tells what it
saves. Its measures go six at a time (three before), with the same threads and slots,
which the games depend on; how many go at once they do not.

## How short a champion can be: results (read on 2026-11-19)

The sixteen champions' single checkpoints at 120, 240, 480 and 960 updates were measured
six at a time on the CUDA machine in 86 minutes, each on its deck's suite against the
start, the start's measures the champions' own. The sixteen pooled, the gain over the
start and its share of the gain at 960:

| Updates | Gain (points) | Share |
|---|---|---|
| 120 | +2.6 ± 0.1 | 0.45 |
| 240 | +3.8 ± 0.1 | 0.64 |
| 480 | +4.9 ± 0.1 | 0.83 |
| 960 | +5.9 ± 0.1 | 1.00 |

Each doubling of the length added about the same, +1.2, +1.1 and +1.0 points: the gain
goes with the length's logarithm and was still rising at 960. Two thirds at 240, as the
curve through the three champions measured before put it; 0.83 at 480, under the nine
tenths those three had. The mean of the last six checkpoints at 960, which teaches,
gained what the single checkpoint did, +5.9 pooled.

Each deck's gain over the start (points, each ±0.4 to ±0.6):

| Cluster | Deck | 120 | 240 | 480 | 960 |
|---|---|---|---|---|---|
| 0 | `game-0213` | +1.4 | +2.2 | +2.1 | +2.4 |
| 1 | `game-0482` | +5.5 | +7.2 | +8.0 | +8.9 |
| 2 | `game-0086` | +2.4 | +3.5 | +4.8 | +4.9 |
| 3 | `game-0010` | +2.0 | +2.8 | +3.8 | +5.7 |
| 4 | `game-0319` | +1.9 | +2.2 | +3.5 | +3.6 |
| 5 | `game-0459` | +2.2 | +4.0 | +4.7 | +5.0 |
| 6 | `game-0432` | +1.8 | +3.0 | +3.4 | +3.9 |
| 7 | `game-0400` | +4.8 | +6.2 | +7.7 | +9.6 |
| 8 | `game-0157` | +3.5 | +5.5 | +7.7 | +9.4 |
| 9 | `game-0267` | +1.0 | +2.0 | +2.7 | +2.8 |
| 10 | `game-0216` | +2.9 | +3.5 | +4.0 | +5.0 |
| 11 | `game-0076` | +2.1 | +3.1 | +4.0 | +4.6 |
| 12 | `game-0240` | +1.6 | +2.0 | +2.7 | +3.3 |
| 13 | `game-0060` | +2.8 | +4.3 | +5.5 | +8.4 |
| 14 | `game-0252` | +2.6 | +3.2 | +5.9 | +7.1 |
| 15 | `game-0344` | +3.3 | +5.6 | +7.2 | +9.1 |

Decks differ: `game-0213` had its gain by 240 updates, `game-0086`, `game-0319` and
`game-0267` theirs by 480, where `game-0060` and `game-0010` gained half as much again
from 480 to 960 (+2.9 and +1.9). A deck's gain at 240 goes with what it gains after (a
correlation of 0.52 with its gain from 240 to 960; at 480, 0.57 with its gain from 480 to
960); its rise from 120 to 240 hardly tells its rise from 240 to 480 (0.21).

What it says: a champion of 240 updates reaches about two thirds of the gain of one of
960 at a quarter of its cost, one of 480 five sixths at half. A champion of 960 took some
0.95 hours of the card six at a time (the thirteen in 12.3 hours), the distillation of
the sixteen 1.1 hours: champions of the 546 decks the clusters hold would take some three
weeks of the card at 960 updates, eleven days at 480, five and a half at 240, and their
distillation at the sixteen's duels a deck and pace a day and a half. The length the
pool's champions are trained to is decided on these figures.

Whether a deck's stopping point shows early, read on 2026-11-19 from the same measures
and the champions' training. A deck's rise over a doubling is measured to ±0.47 points
(two measures on the same deals; ±0.75 on different ones), and the decks do differ in
what they gain from 480 to 960 updates: +1.0 on the mean, ±0.7 between decks once the
measures' noise is taken out. A plateau does not show before it comes: `game-0086`,
`game-0319`, `game-0459` and `game-0267` rose 0.8 to 1.4 points from 240 to 480 and 0.0
to 0.3 after, where `game-0010` and `game-0060` rose more after 480 than before. A
deck's rise from 240 to 480 goes with its rise from 480 to 960 with a correlation of
0.45, its gain at 480 with 0.56. The champion's training win rate with its deck tells no
more: playing both seats, it rose half what the measures did (+3.0 points to 960 against
+5.9); its rise from 240 to 480 goes with the measured rise after with 0.41, its rise to
240 with the rise from 240 to 960 not at all (−0.02).

Chosen by their gain at 480, half of the sixteen held 0.68 of all that was gained from
480 to 960; the eight that gained the most there held 0.84, eight at random would hold
half. All decks to 480 and the half with the larger gains on to 960 would have reached
95% of the gain at 960 with 75% of the updates, a quarter on 90% with 62%. A cut at 240
does not pay: fifteen of the sixteen were still rising there, and all to 240, half on
to 480 and a quarter to 960 reached 82% with half the updates, where all to 480 reaches
83%. The figures are the sixteen's own, used both to choose and to score, nothing
fitted. At the thirteen's pace the pool's 546 decks would take some 11 days of the card
all to 480, 13.5 with a quarter on to 960, 16 with half, and their measures at 480 some
12 hours.

Decided on 2026-11-19 on these figures: the pool's champions, when they are made, go
to 960 updates every deck; the days a ranking would save are not worth champions short
of their length.

## The sixteen continued to 512 updates: results (read on 2026-11-19)

The student went on from 256 updates to 512 in 0.82 hours of updates on the CUDA
machine, and was measured at 384 and 512 updates six at a time (11:10 to 12:45 in all).

1. **The student keeps the champions' gains: keeps it.** At 512 updates, 16,640 duels
   a deck, the sixteen decks pooled: their gain less three quarters of their champions'
   +0.2 ± 0.1 points, less half of it +1.7 ± 0.1; 0.79 of the gains kept. At 384
   updates the same reading, 0.79 kept.
2. **The rest of the pool holds: holds.** +0.4 ± 0.2 points over the start at 512
   updates, +0.5 ± 0.2 at 384.

Each deck, the student's gain over the start (points) and the share of its champion's
kept at 512 updates:

| Cluster | Deck | Champion | Student at 384 | Student at 512 | Share at 512 |
|---|---|---|---|---|---|
| 0 | `game-0213` | +2.5 ± 0.5 | +1.9 ± 0.5 | +1.5 ± 0.5 | 0.59 |
| 1 | `game-0482` | +8.8 ± 0.6 | +6.8 ± 0.6 | +7.3 ± 0.6 | 0.83 |
| 2 | `game-0086` | +5.1 ± 0.5 | +4.2 ± 0.5 | +4.3 ± 0.5 | 0.86 |
| 3 | `game-0010` | +5.6 ± 0.6 | +4.9 ± 0.5 | +4.6 ± 0.5 | 0.81 |
| 4 | `game-0319` | +3.4 ± 0.5 | +2.4 ± 0.4 | +1.9 ± 0.4 | 0.56 |
| 5 | `game-0459` | +5.5 ± 0.6 | +4.6 ± 0.5 | +5.1 ± 0.5 | 0.93 |
| 6 | `game-0432` | +4.2 ± 0.5 | +2.8 ± 0.5 | +2.7 ± 0.5 | 0.65 |
| 7 | `game-0400` | +10.6 ± 0.6 | +7.1 ± 0.6 | +7.6 ± 0.6 | 0.72 |
| 8 | `game-0157` | +8.8 ± 0.6 | +6.7 ± 0.6 | +6.7 ± 0.6 | 0.76 |
| 9 | `game-0267` | +2.8 ± 0.5 | +2.4 ± 0.5 | +2.3 ± 0.5 | 0.82 |
| 10 | `game-0216` | +5.2 ± 0.5 | +4.9 ± 0.6 | +4.5 ± 0.6 | 0.88 |
| 11 | `game-0076` | +4.8 ± 0.5 | +3.4 ± 0.5 | +4.0 ± 0.5 | 0.84 |
| 12 | `game-0240` | +3.4 ± 0.4 | +2.8 ± 0.4 | +2.6 ± 0.4 | 0.79 |
| 13 | `game-0060` | +8.3 ± 0.5 | +6.4 ± 0.5 | +6.9 ± 0.5 | 0.84 |
| 14 | `game-0252` | +7.0 ± 0.6 | +5.4 ± 0.5 | +5.1 ± 0.5 | 0.72 |
| 15 | `game-0344` | +8.0 ± 0.6 | +7.3 ± 0.6 | +6.8 ± 0.6 | 0.84 |

Pooled, the share kept went 0.68, 0.75, 0.79 and 0.79 at 128, 256, 384 and 512
updates: the share still missing fell from a quarter to a fifth by 384 updates, as the
fifth a doubling foretold, and not after. The lowest shares are the decks of the
smallest champions' gains (`game-0213`, `game-0319`, `game-0432`), whose shares are
measured to ±0.15 to ±0.2. The divergences to the teachers were 0.028 to 0.075 at the
end.

Each frozen network answering an update's decisions once (`e5717a62`, 83 to 86 calls
of the frozen networks an update) took the pass from 10.8 seconds an update at the end
of the first 256 updates to 6.9 to 7.2, a third less, under the 7.8 that two teachers
took the old way; an update in all from 15.0 seconds to 11.2 to 11.8, and 256 updates
from 1.07 hours to 0.82.

What it says: sixteen champions distilled together into the pool's network keep about
four fifths of their gains, three quarters by two standard errors, in 12,480 to 16,640
duels a deck, some 1.9 hours of updates, and the rest of the pool holds; the share stops
rising near 0.79 after 384 updates.

## Sixty-four teachers at once (fixed on 2026-11-19, before it ran)

Agreed on 2026-11-19 on the sixteen's results: before champions of the whole pool are
made, whether distillation keeps its share with many more teachers, on a first batch of
them. Every champion it makes is one the pool needs. The record stays open until the
distillation has been tried at hundreds of decks.

- **The decks**: four of each cluster, 64
  (`data/deck-clusters/batch-seven-teachers-64.json`, `tools/deck_clusters.py teachers
  --per-cluster 4`): the sixteen test decks and three more game Decks of each cluster
  drawn at random (seed 2012), none held out and none that fills the engine's memory.
- **The champions**: of the 48 new decks, made as the sixteen were
  (`cluster-champions.sh`, the `clusters` arm, 960 updates, six at a time with four
  threads each), each teaching by the mean of its last six checkpoints at 960 and
  measured on its deck's suite against the start, by the start and by that mean.
- **The student**: distillation alone, as with sixteen. Batch seven's network plays the
  64 decks alone in the learner's seat, each alike, against the pool by cluster; each
  seat's decisions held to its deck's champion, the other seat's to the start; PPO's
  policy loss off. The sixteen's duels a deck: 2,048 updates of 520, 16,640 duels a
  deck, read at 1,024 (8,320) and 2,048 updates. The teachers kept in the machine's
  memory past 32, each brought to the card once an update for its decisions.
- **The rest of the pool**: a deck of each cluster, never a test deck, by the start and
  the student.
- **Measures** with 64 duels in flight a thread (16 before: no game ended otherwise in
  `measure-speed.sh`), six at a time.

Readings, the same marks, at 2,048 updates:

1. *The student keeps the champions' gains*: on the 64 decks pooled, three quarters of
   each deck's champion's gain or more by two standard errors (**keeps it**); half or
   less by two (**does not**); otherwise not told apart. Each cluster told beside.
2. *The rest of the pool holds*: no more than half a point under the start by two
   standard errors (**holds**); half a point under or more (**slides**); otherwise not
   told apart.

Told beside: 1,024 updates; the sixteen decks' share in this student beside the share
the sixteen-teacher student kept at the same duels a deck (0.75 at 8,320, 0.79 at
16,640), what forty-eight more teachers cost them; the new champions' gains.

Cost on the CUDA machine: some 43 hours for the 48 champions six at a time and an hour
and a half for their measures; some 7 hours for the student and 2 for its measure;
some 53 hours in all.

As run: the first job (from 2026-11-19 at 13:02, at 77b2f77d) gave the champions the
student's 2,048 updates, its UPDATES reaching `cluster-champions.sh` from the job's
environment, and took four of the sixteen made before on from 960 as well. It was
stopped on 2026-11-20 at 10:47, after some 22,000 updates of which some 12,600 were past
960, and queued again at 2883a4db, which gives the champions their 960 by name. The
means at 960 are the recipe's all the same: the trainer's rate and schedules do not
depend on how long a run is to be, and every 60th checkpoint is kept. Its end moves
from the evening of 2026-11-21 to the morning of 2026-11-22.

Told beside, outside the design (agreed on 2026-11-20): the ten champions that went past
960, six new and four of the sixteen, measured by the mean of their last six checkpoints
at their last multiple of 60 (2,040; game-0010, stopped at 2,011, at 1,980) on their
decks' suites, beside their 960 (`champions-past-960.sh`, after the sixty-four's
champions are measured): the gain at 960 as a share of the longer one's, and what the
longer adds, read as the lengths were (from 480 to 960 the sixteen added +1.0 ± 0.2
points, the error as if the two were measured apart).

## Champions made beside the CUDA machine (from 2026-11-19)

Every deck of the pool is to have its champion at 960 updates. The development machine
makes some of them while it is free, started and stopped on request
(`tools/second_machine.sh`), by the same recipe (`cluster-champions.sh`, the `clusters`
arm, 960 updates, the same start) from a checkout of its own at the CUDA machine's pins
and trainer; each one made is brought to the CUDA machine and measured there as its own
(`import-champions.sh`). Until its new card it trains on its GTX 1060 with PyTorch
2.13.0 for CUDA 12.6, three at a time, some 336 updates an hour where the CUDA machine
makes some 1,100 six at a time; first one deck of each cluster drawn at random (seed
2012) among the 448 left, neither held out nor among the sixty-four nor one that fills
the engine's memory. The 1060 then goes to a third machine, one training at a time.

## Sixty-four teachers at once: results (read on 2026-11-22)

The job queued again at 2883a4db ran from 2026-11-20 at 10:50 to 2026-11-22 at 13:17,
50.5 hours: the 48 new champions made and all 64 measured at 960 updates by 02:55, the
student's 2,048 updates in 8.5 hours of updates (14.9 seconds an update, the sixteen's
11.2 to 11.8), then its measures at 1,024 and 2,048 updates
(`analysis/many-teachers-64/student/report.txt`).

1. **The student keeps the champions' gains: not told apart.** At 2,048 updates, 16,640
   duels a deck, the 64 decks pooled: their gain less three quarters of their champions'
   −0.12 ± 0.05 points, less half of it +1.43 ± 0.05; 0.73 of the gains kept, between
   the marks and short of three quarters by two standard errors as well. At 1,024
   updates, 8,320 duels a deck, 0.67 kept (−0.48 ± 0.05 and +1.07 ± 0.05), not told
   apart either.
2. **The rest of the pool holds: holds.** +0.2 ± 0.2 points over the start at 2,048
   updates, +0.4 ± 0.2 at 1,024.

Each cluster, its four decks pooled, the gain over the start (points) and the share of
the champions' gains kept at 2,048 updates:

| Cluster | Champions | Student at 1,024 | Student at 2,048 | Share at 2,048 |
|---|---|---|---|---|
| 0 | +3.3 ± 0.2 | +2.0 ± 0.2 | +2.3 ± 0.2 | 0.68 |
| 1 | +8.6 ± 0.3 | +6.0 ± 0.3 | +6.1 ± 0.3 | 0.71 |
| 2 | +6.0 ± 0.2 | +4.2 ± 0.2 | +4.5 ± 0.2 | 0.74 |
| 3 | +5.4 ± 0.3 | +3.6 ± 0.3 | +4.0 ± 0.3 | 0.74 |
| 4 | +6.4 ± 0.3 | +4.0 ± 0.3 | +4.1 ± 0.3 | 0.64 |
| 5 | +6.1 ± 0.3 | +4.2 ± 0.3 | +4.4 ± 0.2 | 0.72 |
| 6 | +3.9 ± 0.3 | +2.7 ± 0.2 | +2.8 ± 0.2 | 0.73 |
| 7 | +8.7 ± 0.3 | +4.9 ± 0.3 | +5.5 ± 0.3 | 0.63 |
| 8 | +8.8 ± 0.3 | +6.4 ± 0.2 | +7.1 ± 0.3 | 0.80 |
| 9 | +4.9 ± 0.3 | +3.2 ± 0.2 | +3.6 ± 0.2 | 0.74 |
| 10 | +6.2 ± 0.3 | +4.6 ± 0.3 | +4.9 ± 0.3 | 0.79 |
| 11 | +5.3 ± 0.3 | +3.4 ± 0.3 | +3.8 ± 0.3 | 0.71 |
| 12 | +3.9 ± 0.2 | +2.4 ± 0.2 | +2.7 ± 0.2 | 0.69 |
| 13 | +7.2 ± 0.3 | +4.9 ± 0.3 | +5.3 ± 0.3 | 0.73 |
| 14 | +9.3 ± 0.3 | +6.4 ± 0.3 | +7.4 ± 0.3 | 0.80 |
| 15 | +5.5 ± 0.3 | +4.0 ± 0.2 | +4.3 ± 0.2 | 0.79 |

Told beside:

- **The sixteen decks** kept 0.69 of their champions' gains in this student at 8,320
  duels a deck, where the student of sixteen teachers kept 0.75, and 0.75 at 16,640,
  where it kept 0.79. On the same deals and against the same start, this student's gain
  on them is under the other's by 0.36 ± 0.10 points at 8,320 duels a deck and by
  0.23 ± 0.10 at 16,640, the error paired by opponent as the readings' are: what
  forty-eight more teachers cost them.
- **Still rising**: from 1,024 updates to 2,048 the student gained +0.36 ± 0.04 points
  more on the 64 decks, paired the same way; the student of sixteen gained +0.22 ± 0.08
  from 256 to 512 and nothing more after 384.
- **The new champions** gained +6.3 ± 0.1 points over the start pooled (the sixteen
  +5.9), from +2.1 (`game-0054`) to +16.5 (`game-0394`), 3 of the 48 under 3 points. The
  decks' shares kept ran from 0.42 (`game-0302`) to 0.97 (`game-0216`), each measured to
  ±0.1 to ±0.2.
- The divergences to the teachers were 0.032 to 0.097 at the end, to the start 0.019.

What it says: sixty-four champions distilled together into the pool's network keep
0.73 of their gains in 16,640 duels a deck, 8.5 hours of updates, and the rest of the
pool holds; less than sixteen kept in as many duels a deck, the sixteen decks
themselves a quarter of a point lower, and still rising at the end, where the student
of sixteen had stopped. More teachers slow the distillation in duels a deck; whether
they also lower where it stops, these figures do not tell.

## The ten champions past 960: results (read on 2026-11-22)

Measured after the sixty-four, 13:17 to 13:28 on 2026-11-22, each by the mean of its
last six checkpoints at its last multiple of 60
(`analysis/many-teachers/champions/past-960-2040.txt`, `past-960-1980.txt`), the gain
over the start in points:

| Deck | At 960 | At its last point | Last point |
|---|---|---|---|
| `game-0213` | +2.5 ± 0.5 | +3.4 ± 0.5 | 2,040 |
| `game-0109` | +3.3 ± 0.5 | +4.8 ± 0.5 | 2,040 |
| `game-0255` | +4.4 ± 0.5 | +5.5 ± 0.5 | 2,040 |
| `game-0323` | +3.2 ± 0.5 | +3.3 ± 0.5 | 2,040 |
| `game-0482` | +8.8 ± 0.6 | +9.1 ± 0.6 | 2,040 |
| `game-0043` | +7.2 ± 0.6 | +8.2 ± 0.6 | 2,040 |
| `game-0286` | +10.1 ± 0.6 | +11.5 ± 0.6 | 2,040 |
| `game-0086` | +5.1 ± 0.5 | +6.6 ± 0.6 | 2,040 |
| `game-0177` | +5.5 ± 0.5 | +7.1 ± 0.5 | 2,040 |
| `game-0010` | +5.6 ± 0.6 | +9.3 ± 0.6 | 1,980 |

The nine at 2,040 pooled: +5.6 ± 0.2 points at 960, +6.6 ± 0.2 at 2,040, which adds
+1.0 ± 0.3 (the error as if the two were measured apart; ±0.15 paired by opponent);
0.84 of the longer gain made by 960. `game-0010` adds +3.7 ± 0.8, 0.61 by 960. The ten
pooled add +1.3 ± 0.2 points, 0.81 by 960.

What it says: past 960 a champion goes on gaining about a point a doubling, as from 120
to 960 (+1.0 ± 0.2 from 480 to 960): 960 updates make some four fifths of what twice
as many make.

## The sixty-four continued to 4,096 updates (fixed on 2026-11-22, before it ran)

Agreed on 2026-11-22 on the results above: the student goes on from its checkpoint at
2,048 updates to 4,096, 33,280 duels a deck, nothing else changed, and is measured at
3,072 and 4,096 updates as it was at 1,024 and 2,048, six at a time with 64 duels in
flight a thread. Readings, the same marks, at 4,096 updates: the 64 decks pooled keep
three quarters of their champions' gains or more by two standard errors (**keeps it**),
half or less by two (**does not**), otherwise not told apart; the rest of the pool
**holds** or **slides** by half a point. 3,072 updates told beside.

Told beside as well, whether more teachers only slow the distillation or also lower
where it stops: the sixteen decks' gain in this student at 4,096 updates against the
student of sixteen's at 512, where it had stopped rising (0.79 kept from 384 updates
on), paired by opponent on the same deals. Not told apart by two standard errors, more
teachers have slowed it and not lowered it at this length; under by two, they have
lowered it here, or the student has not stopped, if its 64 decks still gain from 3,072
updates to 4,096 by two standard errors, paired the same way. Had the share still
missing gone on falling as from 1,024 to 2,048 updates (0.33 to 0.27, by a sixth a
doubling), some 0.76 would be kept at 3,072 and 0.78 at 4,096.

It runs at the revision that fixes this section: the trainer, the scripts and the pins
of the first 2,048 updates unchanged since 2883a4db (`many-teachers.sh`, its `distill`
part, which goes on from the last checkpoint). Cost on the CUDA machine: some 8.5 hours
of updates and 2 of measures.

## The sixty-four continued to 4,096 updates: results (read on 2026-11-23)

The job, at e5196959, ran from 2026-11-22 at 17:08 to 2026-11-23 at 03:23: the
student's 2,048 more updates in 8.4 hours of updates (14.7 seconds an update; 16.9 hours
for all 4,096), then its measures at 3,072 and 4,096 updates
(`analysis/many-teachers-64/student/report.txt`).

1. **The student keeps the champions' gains: keeps it.** At 4,096 updates, 33,280 duels
   a deck, the 64 decks pooled: their gain less three quarters of their champions'
   +0.10 ± 0.05 points, less half of it +1.66 ± 0.05; 0.77 of the gains kept. At 3,072
   updates, 24,960 duels a deck, 0.75 kept (+0.03 ± 0.05 and +1.58 ± 0.05), not told
   apart.
2. **The rest of the pool holds: holds.** +0.5 ± 0.2 points over the start at 4,096
   updates, +0.2 ± 0.2 at 3,072.

Each cluster, its four decks pooled, the gain over the start (points) and the share of
the champions' gains kept at 4,096 updates:

| Cluster | Champions | Student at 2,048 | Student at 3,072 | Student at 4,096 | Share at 4,096 |
|---|---|---|---|---|---|
| 0 | +3.3 ± 0.2 | +2.3 ± 0.2 | +2.3 ± 0.2 | +2.3 ± 0.2 | 0.68 |
| 1 | +8.6 ± 0.3 | +6.1 ± 0.3 | +6.5 ± 0.3 | +6.6 ± 0.3 | 0.78 |
| 2 | +6.0 ± 0.2 | +4.5 ± 0.2 | +4.4 ± 0.2 | +4.4 ± 0.2 | 0.73 |
| 3 | +5.4 ± 0.3 | +4.0 ± 0.3 | +4.2 ± 0.3 | +4.2 ± 0.3 | 0.78 |
| 4 | +6.4 ± 0.3 | +4.1 ± 0.3 | +4.9 ± 0.3 | +4.7 ± 0.3 | 0.74 |
| 5 | +6.1 ± 0.3 | +4.4 ± 0.2 | +4.6 ± 0.3 | +4.8 ± 0.3 | 0.79 |
| 6 | +3.9 ± 0.3 | +2.8 ± 0.2 | +2.7 ± 0.2 | +2.9 ± 0.2 | 0.74 |
| 7 | +8.7 ± 0.3 | +5.5 ± 0.3 | +5.8 ± 0.3 | +6.3 ± 0.3 | 0.73 |
| 8 | +8.8 ± 0.3 | +7.1 ± 0.3 | +7.0 ± 0.3 | +7.1 ± 0.3 | 0.81 |
| 9 | +4.9 ± 0.3 | +3.6 ± 0.2 | +3.4 ± 0.2 | +3.4 ± 0.2 | 0.71 |
| 10 | +6.2 ± 0.3 | +4.9 ± 0.3 | +4.9 ± 0.3 | +5.0 ± 0.3 | 0.81 |
| 11 | +5.3 ± 0.3 | +3.8 ± 0.3 | +3.7 ± 0.3 | +4.0 ± 0.3 | 0.76 |
| 12 | +3.9 ± 0.2 | +2.7 ± 0.2 | +2.7 ± 0.2 | +2.7 ± 0.2 | 0.70 |
| 13 | +7.2 ± 0.3 | +5.3 ± 0.3 | +5.6 ± 0.3 | +5.7 ± 0.3 | 0.78 |
| 14 | +9.3 ± 0.3 | +7.4 ± 0.3 | +7.6 ± 0.3 | +7.7 ± 0.3 | 0.83 |
| 15 | +5.5 ± 0.3 | +4.3 ± 0.2 | +4.6 ± 0.2 | +4.3 ± 0.2 | 0.79 |

Told beside:

- **The sixteen decks, against the student of sixteen where it stopped:** 0.78 of their
  champions' gains kept at 4,096 updates (0.77 at 3,072), where the student of sixteen
  kept 0.79 at 384 and at 512. On the same deals and against the same start, paired by
  opponent, this student's gain on them is under the other's at 512 updates by
  0.03 ± 0.10 points (0.11 ± 0.10 at 3,072 updates, 0.23 ± 0.10 at 2,048): not told
  apart. By the rule fixed beforehand, forty-eight more teachers have slowed the
  distillation and not lowered where it stops at this length: the sixteen decks kept
  0.75 at 16,640 duels a deck where the student of sixteen had at 8,320, and 0.78 at
  33,280 where it had kept 0.79 at 12,480.
- **The rise flattens:** paired the same way on the 64 decks, +0.15 ± 0.04 points from
  2,048 updates to 3,072 and +0.08 ± 0.04 from 3,072 to 4,096 (not told apart from
  none), after +0.36 ± 0.04 from 1,024 to 2,048. The share still missing went from 0.33
  to 0.27, 0.25 and 0.23 at 1,024, 2,048, 3,072 and 4,096 updates, a little under the
  projection's sixth a doubling (0.76 and 0.78 kept).
- **The 48 new decks** kept 0.76 (0.72 at 2,048 updates), the sixteen 0.78. The decks'
  shares ran from 0.53 (`game-0059`) to 0.99 (`game-0291`), 4 of the 64 under 0.6 and 4
  over 0.9, each measured to ±0.1 to ±0.2.
- The divergences to the teachers were 0.028 to 0.126 at the end, to the start 0.020.

What it says: sixty-four champions distilled together into the pool's network keep
three quarters of their gains, as sixteen did, given some two and a half times the duels
a deck (33,280 against 12,480), and the rest of the pool holds; more teachers slowed the
distillation and did not lower where it stops by as much as these measures tell, a
tenth of a point. In updates, four times the teachers took ten times as many (4,096
against 384; 16.9 hours of updates against some 1.4): each update spreads the same 520
duels over four times the decks, and each deck needed more of them. At 33,280 duels a
deck, the pool's 514 decks not held out would take some 33,000 updates, five to six
days of updates on the CUDA machine, more if the duels a deck needed grow again with
the teachers.

## Champions made on the CUDA machine between its experiments (from 2026-11-22)

Agreed on 2026-11-22: once the sixty-four's continuation ends, in the night, the CUDA
machine goes on making champions of decks the pool will need, by the sixty-four's recipe
(`cluster-champions.sh`, the `clusters` arm, 960 updates, six at a time with four
threads each, each measured on its deck's suite against the start, by the start and by
the mean of its last six checkpoints at 960; into `runs/cluster-champions` and
`analysis/many-teachers/champions`). They go at low priority, so that whatever of the
experiment is queued goes first, in parts of some three hours: 480 updates, then 960
and the measures, the second going on from the first's checkpoints. The decks: one of
each cluster drawn at random (seed 2012) among the 432 neither held out, nor filling the
engine's memory, nor among the sixty-four, nor on the development machine's list, six
at a time in the clusters' order (`data/deck-clusters/batch-seven-champions-1.json` to
`-3.json`: clusters 0 to 5, 6 to 11 and 12 to 15); the first twelve queued.

The development machine's sixteen decks are those the rest of the pool is measured on
in the sixty-four's student: both drew one deck of each cluster at random with seed 2012
among the same decks. A student taught by their champions has its rest drawn among
other decks.

Made by 2026-11-24: the development machine's sixteen, by 2026-11-23, each measured on
the CUDA machine; the twelve of the first two lots, the first in two parts of 480
updates, the second, held for a day while the CUDA machine was opened for its cooler, in
three parts of 320, since the first lot's slowest deck took 3.8 hours a part of 480 and
a part of 320 stays under three. The third lot was queued on 2026-11-24 in the same
three parts, and made that day.

Agreed on 2026-11-24, on the reading at 4,096 updates: champions go on being made, so
that a larger pool can be distilled if it is needed. Two more rounds are drawn the same
way, one deck of each cluster at random (seed 2012) in the clusters' order among those
neither held out, nor filling the engine's memory, nor with a champion made or drawn:
416 decks before them, 384 after. The same draw gives the development machine's list and
the three lots above exactly. The first round goes to the CUDA machine as
`data/deck-clusters/batch-seven-champions-4.json` to `-6.json` (clusters 0 to 5, 6 to 11
and 12 to 15), queued after the third lot in parts of 320 updates: `game-0005`,
`game-0450`, `game-0282`, `game-0222`, `game-0269`, `game-0368`; `game-0002`,
`game-0340`, `game-0263`, `game-0297`, `game-0246`, `game-0434`; `game-0039`,
`game-0289`, `game-0185`, `game-0032`. The second is the development machine's list from
its next start: `game-0045`, `game-0468`, `game-0303`, `game-0234`, `game-0119`,
`game-0373`, `game-0003`, `game-0354`, `game-0265`, `game-0325`, `game-0270`,
`game-0457`, `game-0048`, `game-0192`, `game-0206`, `game-0072`. With both, 128
champions, eight of each cluster: the sixty-four's four, the development machine's two
rounds and the CUDA machine's two.

On 2026-11-24 the development machine's GTX 1060 gave way to an RTX 5070. It runs the
CUDA machine's own build of PyTorch (the GTX 1060 needed one for CUDA 12.6) and makes its
champions as the CUDA machine makes its lots, six at a time with four threads each: some
1,340 updates an hour in all over their first twenty updates, against some 1,060 on the
CUDA machine over the same updates of the fourth lot's decks. Its second round began that
evening. Agreed the same evening: the development machine goes on with six decks of a
third round, drawn the same way (384 decks before it, 368 after), begun as the second
round's last trainings end, with none of that round left to begin; the first six in the
clusters' order, clusters 0 to 5:
`game-0092`, `game-0475`, `game-0308`, `game-0237`, `game-0121`, `game-0374`. The
round's other ten, clusters 6 to 15: `game-0018`, `game-0402`, `game-0275`, `game-0331`,
`game-0312`, `game-0474`, `game-0087`, `game-0199`, `game-0260`, `game-0077`.

Agreed on 2026-11-25: once the exploiters of batch seven's network are made and measured
there, the development machine goes on overnight with the third round's other ten, then
the first ten of a fourth round, drawn the same way (368 decks before it, 352 after; the
earlier draws reproduced exactly), in the clusters' order, clusters 0 to 9: `game-0131`,
`game-0477`, `game-0311`, `game-0095`, `game-0132`, `game-0377`, `game-0042`,
`game-0425`, `game-0280`, `game-0362`. The round's other six, clusters 10 to 15:
`game-0327`, `reptilianne`, `game-0004`, `game-0266`, `game-0345`, `game-0137`. The
RTX 5070 made the second round and the third round's first six, twenty-two champions,
in 21.6 hours; twenty take some fifteen.

## A hundred and twenty-eight teachers, and a student twice as wide (design and readings fixed on 2026-11-24, before it ran)

Agreed on 2026-11-24: the pool's next distillation takes the 128 champions made by then,
eight of each cluster (`data/deck-clusters/batch-seven-teachers-128.json`: the
sixty-four, the development machine's two rounds and the CUDA machine's six lots; the
third round's six aside, so that every cluster has as many). Beside it, two students at
once rather than one alone, it asks whether a wider student keeps more of what the
champions gained, though the network was not shown to be full at sixty-four. Both go
together through MPS on the CUDA machine (`experiments/commands/teachers-128.sh`):

- **`standard`**: batch seven's network, distilled as the sixty-four were: seed 2012, 520
  duels an update with the 128 decks alone in the learner's seat, each decision of a
  champion's deck held to that champion and every other to batch seven's network,
  distillation alone (PPO's policy loss off), at 1e-4; eight threads for its duels.
- **`wide`**: the same from batch seven's network twice as wide, a card's identity 192
  wide and a decision 384 as the seventy-one's wide copy was
  ([The seventy-one's copy twice as wide](2026-11-14-seventy-one-wide.md)): 15.7 million
  weights against 7.2. It is made by `tools/widen_checkpoint.py`: each unit of batch
  seven's network keeps its weights, the units it has more of are drawn under seed 2012,
  and nothing they give reaches what the network gives until training moves it. It
  begins giving batch seven's answers, within 1.5e-5 of logits up to 266, and its first
  update plays the very games `standard`'s does (both tried on the development machine);
  its weights are checked on the CUDA machine against those tried. The teachers and batch
  seven's network are read at their own widths.
- **Length**: 4,096 updates, 16,640 duels a deck, where the sixty-four kept 0.73 of the
  gains (their 2,048 updates). Each student is measured at 2,048 and 4,096 updates as the
  sixty-four were: on the 128 decks' suites against batch seven's network, and on a deck
  of each cluster of the rest. Whether either goes on is decided on this reading.

Reading, at 4,096 updates:

1. *Each student*, by the marks of the experiment's design: the 128 decks pooled, it keeps
   three quarters or more of the champions' gains by two standard errors (**keeps it**),
   half or less by two (**does not**), otherwise not told apart; the rest of the pool no
   more than half a point under the start by two (**holds**), half a point under or more
   by two (**slides**), otherwise not told apart.
2. *The wider student*, against `standard` on the same deals, paired deck by deck: it
   **keeps more** when the share of the gains it keeps is higher by two standard errors,
   **keeps less** when lower by two, otherwise **not told apart**; the rest of the pool
   compared the same way.

Told beside, without a mark: both readings at 2,048 updates; `standard` on the
sixty-four's decks against the student of sixty-four at its 2,048 updates, where both had
16,640 duels a deck, paired by deal: whether twice the teachers lower where it stops; each
student's seconds an update and hours. It goes on the CUDA machine's queue at high
priority once the 128 champions are measured, the sixth lot and the development
machine's second round taken in; some 1.5 days of updates by reckoning, two students at
once not timed there, and some 7 hours of measures.

## A hundred and twenty-eight teachers: results (read on 2026-11-26)

Both students made to 4,096 updates together through MPS on the CUDA machine, 23.7 hours
of updates for `standard` and 25.0 for `wide` (some 21 and 22 seconds an update), and
measured at 2,048 and 4,096 updates (`analysis/many-teachers-128`: `standard/report.txt`,
`wide/report.txt`; reading 2 paired by `tools/deck_clusters.py`'s gains, deck by deck).

Reading 1, at 4,096 updates, the 128 decks pooled:

- `standard`: **not told apart**. Its gain is 0.34 ± 0.04 points under three quarters of
  the champions' and 1.12 ± 0.03 over half: 0.69 of the gains, the clusters 0.59 to 0.74.
  The rest of the pool **holds**, +0.57 ± 0.20 points against the start.
- `wide`: **keeps it**, 0.53 ± 0.03 points over three quarters: 0.84 of the gains, the
  clusters 0.78 to 0.89. The rest **holds**, +0.17 ± 0.17.

Reading 2, on the same deals: the wider student **keeps more**, +0.87 ± 0.04 points over
`standard`, 0.84 of the champions' gains against 0.69 (+0.15 ± 0.01). On the rest of the
pool it is **lower**, 0.40 ± 0.19 points under `standard`, by two standard errors and
little more.

Told beside, without a mark: at 2,048 updates the same readings, `standard` not told
apart (0.63 of the gains, the rest +0.56 ± 0.19) and `wide` keeping it (0.80, the rest
+0.18 ± 0.17), the wide one +1.04 ± 0.04 points over `standard`, the rest −0.38 ± 0.19.
On the sixty-four's decks, `standard` at 4,096 updates is 0.19 ± 0.05 points under the
student of sixty-four at its 2,048, both at 16,640 duels a deck: twice the teachers lower
it a little at the same duels a deck, the student still rising (0.63 to 0.69 of the gains
from 2,048 updates to 4,096).

At 128 decks the network of batch seven's width no longer keeps three quarters of what
the champions gained, where the sixty-four's student kept 0.73 at the same duels a deck;
the network twice as wide keeps 0.84, the rest of the pool held, though 0.4 points under
the network of its width there. A network of many decks is short of room at batch
seven's width.

## Exploiters of the pool's network

Fixed and confirmed on 2026-11-24 as a section of this record, and moved word for word
the same evening, before it ran, to a record of its own: [Exploiters of the pool's
network](2026-11-24-pool-exploiters.md), the first measure of the pool's network that is
not relative. Read and closed on 2026-11-25: a hole in five of the six decks' mirrors,
57.0% ± 0.2% of the games pooled, the exploiters still gaining at 240 updates. Whether
the hundred and twenty-eight teachers' students close the holes is left to be decided
once they are read. What the exploiters found has a record of its own,
[What the exploiters found](2026-11-25-exploiters-found.md), read and closed the same
evening: better players of their mirrors (their gain carries to `seventy-one-champions`,
0.93 of the hole) and no better against the rest of the pool (−1.45 ± 0.21 points), most of
what they change patience with traps, quick effects and spells. The champions get under a
duel an update in their mirrors, so distilling them is not expected to close the holes.

## Champions twice as wide

Fixed and confirmed on 2026-11-25, before it ran, in a record of its own: [Champions twice
as wide](2026-11-25-wide-champions.md). Whether a deck's champion is short of room, which
the hundred and twenty-eight's wide student does not tell: four decks' champions made
again from batch seven's network twice as wide, on the development machine before the
twenty champions agreed that day.

Read and closed on 2026-11-26: not told apart. At 960 updates the wide champion is
0.24 ± 0.22 points over the standard one, the four decks pooled, at most 0.68 by two
standard errors, for about 1.7 times the card's time an update; it was ahead at 480
updates, +0.65 ± 0.21. The champions to come stay at the network's width. Whether a
network of many decks needs more room is the hundred and twenty-eight's wide student's
question.

## A champion's other seat

Fixed on 2026-11-26 in a record of its own, each reading and arm before it ran:
[A champion's other seat](2026-11-26-champion-other-seat.md). Every duel of a champion is
against itself and both seats are learned from, though the distillation asks a champion
only its own deck's decisions; whether a champion is better made learning only its own
seat.

Read and closed on 2026-11-27. A champion plays the other seat better than batch seven's
network, the pool's decks played better in general, and the opponent it trains against
grows stronger over its run. A champion made with batch seven's network held in the other
seat at its first choice, learning only its own seat (`train --self-play-held`), is not
told apart from one of the current recipe: +0.22 ± 0.20 points against the current
recipe's champion, the six decks pooled. It learns from half the decisions an update and
takes about 12% less time an update for as many decisions played on the CUDA machine. On
the development machine, over the same first sixteen updates of the same six decks, it
makes 22% more updates an hour, its held network's answers read with the learner's in
one wait (`docs/commands.md`). Agreed the same day: the champions to come are made so,
from the fifth round (`cluster-champions.sh`, `HELD=1`).

## Distillation on the teachers' duels

Fixed on 2026-12-01 in a record of its own, before it ran:
[Distillation on the teachers' duels](2026-12-01-teacher-driven-distillation.md). It asks
whether a student distilled on duels its teachers play keeps more or less of the champions'
gains than one distilled on its own duels, this record's way. It was run before the
distillation of 256 champions is designed.

Read and closed the same day: not told apart. Taught on its teachers' duels, the sixteen
teachers' student keeps 0.79 of the gains at 512 updates when they play at their first
choice, and 0.78 when they draw. On its own duels it keeps 0.79. That is +0.02 ± 0.08 and
−0.04 ± 0.08 points against it, and the rest of the pool holds. The student plays no answer
there. So the duels of the 256 champions' distillation can be played once, recorded with
each teacher's chances at each decision, and teach students of every width.

## Two hundred and fifty-six teachers, on-policy and from a record (design and readings fixed on 2026-12-01, before it ran)

Agreed on 2026-12-01, once [Distillation on the teachers' duels](2026-12-01-teacher-driven-distillation.md)
was read. The pool's next distillation takes the 256 champions, sixteen of each cluster
(`data/deck-clusters/batch-seven-teachers-256.json`: the 128's decks, then the third to
tenth rounds in the order they were drawn; none of the 32 held out). Each is its run's mean
at 960 updates and teaches its own deck's seats; every other decision is held to batch
seven's network. Three students, each distilled as the 128's were: seed 2012, 520 duels an
update, the 256 decks alone in the learner's seat and each alike, the other seat a deck of
the pool by cluster; distillation alone (PPO's policy loss off) at 1e-4, minibatches of
512, one pass; 4,096 updates, 8,320 duels a deck.

- **`16m`**: on-policy, the student playing its own duels as the 128's did, from batch
  seven's network twice as wide (the 128's `wide` start). It runs alone on the CUDA
  machine's card with its 256 teachers all kept there (`--resident-teachers 256`), as every
  run of more than 32 teachers was timed (`experiments/commands/teachers-256.sh`).
- **`16m-record`** and **`37m-record`**: taught on the teachers' duels from a record.
  - The duels are the very deals `16m`'s updates deal, listed beforehand from the run's
    seeds: each update's, and a few more for the duels in flight. They are played once, by
    the networks their decisions are held to, at their first choice: each deck's champion
    at its own seats, batch seven's network at the seat of a deck with no champion.
  - The record keeps each duel's answers and digest and, at each decision, the scores the
    network it is held to gives the decision's answers.
  - A student deals its updates as `16m` does and plays each duel again by its recorded
    answers, learning from the recorded scores, no teacher asked. A duel counts only where
    it ends with the digest it was recorded with. So `16m-record` and `16m` train on the
    same deals, played by the teachers or by the student.
  - `16m-record` begins where `16m` does. `37m-record` begins from batch seven's network
    four times as wide (a card's identity 384 wide and a decision 768, 36.7 million
    weights), made by `tools/widen_checkpoint.py` under seed 2012; on the development
    machine's card it gave batch seven's answers and played its games.
  - The record and the distillation from it are built and checked first: the duels played
    again end as recorded, and an update taught from the record is the same update taught
    by the networks asked live.

Each student is measured at 2,048 and 4,096 updates as the 128's were: on the 256 decks'
suites against batch seven's network at its first choice, and on a deck of each cluster of
the rest.

The two students from the record are measured with their duels in two groups
(`evaluate-suite --pool-groups 2`, agreed on 2026-12-02, before they ran), which is
faster. The games are those of one group except where two answers of a decision score the
same to their last digits: where it was timed, none of 10,272 games ended otherwise
(docs/commands.md). `16m` is measured with one group, as the 128's students were, and the
readings still pair the students deal by deal.

Reading, at 4,096 updates:

1. *Each student*, by the marks of the experiment's design: the 256 decks pooled, it keeps
   three quarters or more of the champions' gains by two standard errors (**keeps it**),
   half or less by two (**does not**), otherwise not told apart; the rest of the pool no
   more than half a point under the start by two (**holds**), half a point under or more
   by two (**slides**), otherwise not told apart.
2. *The width*: `37m-record` against `16m-record` on the same deals, paired deck by deck:
   it **keeps more** where the share of the gains it keeps is higher by two standard
   errors, **keeps less** where lower by two, otherwise **not told apart**; the rest of the
   pool compared the same way.
3. *The record at the pool's scale*: `16m-record` against `16m`, the same way.
4. *A shorter distillation* (agreed on 2026-11-26): `37m-record` at 2,048 updates against
   `16m-record` at 4,096, the same way; where it keeps more, a distillation half as long is
   weighed for the wider network.

Told beside, without a mark: every reading at 2,048 updates; `16m` on the 128's decks
against the 128's `wide` at 2,048 updates, where both had 8,320 duels a deck, paired by
deal: whether twice the teachers lower what is kept; each student's seconds an update and
hours; the record's hours and size.

`16m` goes on the CUDA machine's queue at high priority after the confidence floor's
runs: some 28 hours of updates by reckoning, and some 7 of measures. The record is made on
the development machine once it is free, in parts at once, the duels split so that each
part needs few of the networks. The two students from it follow `16m` on the CUDA machine:
some 21 and 28 hours of updates by reckoning, and their measures.

## Two hundred and fifty-six teachers: `16m` (read on 2026-12-03)

`16m`, on-policy, 4,096 updates: 24.0 hours of updates on the CUDA machine's card, 21 seconds
an update. The other readings wait on the two students from the record.

- **Reading 1: keeps it.** The 256 decks pooled, its gain is +0.26 ± 0.02 points over three
  quarters of the champions' and +1.78 ± 0.02 over half. It keeps 0.79 of the gains (the
  champions' +6.11 ± 0.03 points), 0.71 to 0.83 by cluster.
- **The rest of the pool holds**: +0.36 ± 0.19 points over its start, on a deck of each
  other cluster.
- Told beside:
  - At 2,048 updates: not told apart, 0.72 of the gains (−0.18 ± 0.03 points under three
    quarters, +1.35 ± 0.02 over half); the rest +0.48 ± 0.19 (holds). From 2,048 updates to
    4,096: +0.44 ± 0.02 points.
  - On the 128's decks, against the 128's `wide` at 2,048 updates, both at 8,320 duels a
    deck, paired by deal: +0.02 ± 0.04 points, 0.81 of the gains each. Twice the teachers did
    not lower what is kept at as many duels a deck. Against `wide` at 4,096, with twice the
    duels a deck: −0.19 ± 0.04.
  - On the 256's other 128 decks, the third to tenth rounds' champions, whose gains are
    larger (+6.38 ± 0.05 points against +5.84 ± 0.05), it keeps 0.78 (+0.18 ± 0.03 points
    over three quarters).
- Its measure read again from its games: a quarter of them keeps every one of these
  readings ([How small a student's measure can be](2026-12-02-student-measure-budget.md)).
  From the experiment after the 256 students a student is measured so; these three are
  measured as designed.

## Two hundred and fifty-six teachers: the students from the record (read on 2026-12-05)

`16m-record` and `37m-record`, 4,096 updates each, made at once through MPS on the CUDA
machine's card with no teacher on it: 31.5 and 35.5 hours of updates, some 28 and 31 seconds
an update. Every duel played again that ended did so with the digest it was recorded with,
since one that does not stops the run; 55 duels of each failed in the engine, against 68 of
`16m`'s. Both were measured with their duels in two groups and `16m` with one,
paired deal by deal; the start and the champions are the same games for all three. The
champions' gain is +6.11 ± 0.03 points, the 256 decks pooled.

- **Reading 1.**
  - `16m-record` **keeps it**: +0.17 ± 0.02 points over three quarters of the champions'
    gain and +1.70 ± 0.02 over half, 0.78 of the gains, 0.69 to 0.82 by cluster. The rest of
    the pool **holds**, +0.47 ± 0.19 points over its start.
  - `37m-record` **keeps it**: +0.61 ± 0.02 points over three quarters and +2.14 ± 0.02 over
    half, 0.85 of the gains, 0.79 to 0.88 by cluster. The rest **holds**, +0.51 ± 0.18.
- **Reading 2, the width: keeps more.** `37m-record` is +0.44 ± 0.02 points over
  `16m-record`, 0.85 of the gains against 0.78 (+0.072 ± 0.004). On the rest of the pool, not
  told apart (+0.04 ± 0.18).
- **Reading 3, the record: keeps less.** `16m-record` is 0.08 ± 0.02 points under `16m`, 0.78
  of the gains against 0.79 (−0.014 ± 0.004). On the rest, not told apart (+0.11 ± 0.18).
- **Reading 4, a shorter distillation: keeps more.** `37m-record` at 2,048 updates is
  +0.15 ± 0.03 points over `16m-record` at 4,096, 0.80 of the gains against 0.78
  (+0.024 ± 0.004). On the rest, not told apart (−0.04 ± 0.18). By the design, a
  distillation half as long is weighed for the wider network.
- Told beside:
  - At 2,048 updates:
    - `16m-record` is not told apart (0.71 of the gains, 0.24 ± 0.03 points under three
      quarters, +1.29 ± 0.02 over half), the rest +0.38 ± 0.19 (holds).
    - `37m-record` keeps it (0.80, +0.32 ± 0.02 over three quarters), the rest
      +0.43 ± 0.18 (holds).
    - The width is +0.56 ± 0.02 points (+0.092 ± 0.004 of the gains) and the record
      −0.06 ± 0.03 (−0.010 ± 0.004). On the rest, neither is told apart.
  - `37m-record` against `16m` at 4,096 updates: +0.36 ± 0.03 points, 0.85 of the gains
    against 0.79 (+0.059 ± 0.004). On the rest, +0.15 ± 0.18.
  - `16m` made 4,096 updates alone with its 256 teachers on the card, in 24.0 hours, 21
    seconds an update; the two from the record are above.
  - The record holds 2,130,960 duels, 365,161,829 decisions and 1,352,443,172 scores, 6.5 GB
    joined. It took some 8 hours on the development machine's card, six workers at once and
    restarts included; with one call per network from the start it would have taken some 5
    hours, an estimate.
  - Measured in two groups, the starts' games on the rest of the pool differ from those
    measured in one in 3 of 32,896 games.

The network four times as wide keeps the most of the champions' gains, 0.85. At half its
length it already keeps more than the network twice as wide at full length. The record cost
the student little, 0.014 of the gains at the same width, against the student's own duels.
Agreed on 2026-12-05, on these readings: the distillation of every deck is taught from a
record of its teachers' duels. Agreed the same day: a student eight times as wide is taught
from the same record, to find where width stops paying
([A student eight times as wide](2026-12-05-width-ceiling.md)). Agreed on 2026-12-06: the two
students are measured on three decks no network was trained on, every card of which a
teacher's deck holds, against each deck's own champion from batch seven
([Champions of new decks](2026-12-06-new-deck-champions.md)). Read the same day: neither keeps
the champions' gains, `37m-record` 0.11 of them and `16m-record` 0.18; a deck brought in is
played well once it is trained on, by a champion of its own and a distillation. Read beside the
same day, from measures already made: on the sixteen decks of the rest of the pool, whose
champions were made after the 256, the three students keep 0.07 to 0.10 of those champions'
gains on the same deals (+0.4 to +0.5 points of +5.4 ± 0.2). A deck the student was not
taught, a new list or the pool's own, is played little better than batch seven plays it
(`docs/gen-3-candidates.md`, 13).

## The distillation of every deck (design and readings fixed on 2026-12-09, before it ran)

Agreed on 2026-12-08 and 2026-12-09, before it ran. The teachers
are the champions of the 512 decks that take a learner's seat
(`data/deck-clusters/batch-seven-teachers-512.json`: the 256's in their order, then the rest
by name). None of the 32 held out is among them, nor `game-0195` and `game-0484`, which fill
the engine's memory. Each is its run's mean at 960 updates and teaches its own deck's
seats; every other decision is held to batch seven's network.

- **One student, `37m`**, on-policy as `16m` was, from batch seven's network four times as
  wide, the start of `37m-record`. Seed 2012, 520 duels an update, the 512 decks alone in the
  learner's seat and each alike, the other seat a deck of the pool by cluster. Distillation
  alone (PPO's policy loss off) at 1e-4, minibatches of 512, one pass.
- **8,192 updates**, 8,320 duels a deck, as the 256's students had at 4,096.
- **Every teacher on the card** (`--resident-teachers 512`), alone on the CUDA machine's card.
  Tried for 8 updates on the development machine's card of the same 12 GB, with no setting
  of the allocator as on the CUDA machine and 136 teachers stood in for by a champion of
  their cluster, which changes no network's size: every one of the 512 was asked, the run
  held at most 5.4 GiB and reserved at most 8.7 GiB (on its first update, 6.1 to 7.1 after),
  in 19 to 20 seconds an update after its first three.
- **Command**: `experiments/commands/teachers-512.sh`, the 256's command with these.

Measured at 4,096 and 8,192 updates on a quarter of the games, the rule from
[How small a student's measure can be](2026-12-02-student-measure-budget.md):
- each of the 512 decks plays 4 games against each deck met, against batch seven's network
  at its first choice, on the first four of the deals its champion's measure played;
- there is no rest of the pool: every deck that takes a seat is taught;
- beside them, the 32 decks held out, each in the learner's seat, batch seven's network and
  the student 4 games against each deck met: decks no network was trained on;
- some 1.05 million games a checkpoint, and 66,000 a network on the decks held out.

Reading, at 8,192 updates:

1. *The student*, by the marks of the experiment's design: the 512 decks pooled, it keeps
   three quarters or more of the champions' gains by two standard errors (**keeps it**),
   half or less by two (**does not**), otherwise not told apart.
2. *Twice the decks*: on the 256's decks, against `37m-record` at 4,096 updates, where both
   had 8,320 duels a deck, paired by deal on the first four. It **keeps more** where the
   share of the gains it keeps is higher by two standard errors, **keeps less** where lower
   by two, otherwise **not told apart**. `37m-record` was taught from a record, which cost
   `16m-record` 0.014 of the gains against `16m`'s own duels.
3. *The length*: the student at 8,192 against itself at 4,096 on the same deals, the 512
   pooled. It **still rises** where higher by two standard errors, **falls** where lower by
   two, otherwise not told apart.

A reading nearer one of its marks than a quarter of a point is measured longer, up to the
full sixteen games of its decks. The report is `tools/every_deck_report.py`; on the 256
students' measures it gives the readings of 2026-12-05 to the digit.

What it decides:
- **Keeps it**: the student at 8,192 is gen 2's network, and the start of the tail
  where the tail's trial pays.
- **Otherwise**: what follows is weighed with the third reading before the tail.

Agreed on 2026-12-12, before it was read: gen 2 ends with this distillation. The tail is
withdrawn before it ran ([its record](2026-12-03-self-play-tail.md)): gen 3 starts from
nothing ([where batch seven's sureness was made](2026-12-11-lineage-sureness.md)), so
nothing is trained further on gen 2's line. The student at 8,192 is gen 2's network, or the
one at 4,096 where the third reading says it falls.

Told beside, without a mark: every reading at 4,096 updates; the decks held out, the
student's gain over batch seven's network; the divergence from the teachers over the
updates; the seconds an update and the hours.

### The student's sureness (fixed on 2026-12-12, before it was read)

Agreed on 2026-12-12: whether distilling the champions into one network kept the sureness of
batch seven's line. It is read as
[where batch seven's sureness was made](2026-12-11-lineage-sureness.md) read that line, with
four readings more. Gen 1's batches mixed distillation with PPO over hundreds of new decks,
and loosened the sureness most. This student is distilled alone, with PPO's policy loss off,
and learns its teachers' probabilities, not their first choices. It is five times as wide as
each teacher, and holds 512 of them.

- **The decisions**:
  - that record's two sets, on its 67 decks. The pilots' set has the pilots on both seats,
    134,940 decisions. Batch seven's set has batch seven on the watched seat by its first
    choices, 152,174 decisions.
  - The pilots' games of the other 28 of the 32 decks held out, dealt as that record's games
    were: each deck against itself and the thirteen, from each seat, its seat watched. Four
    of the 32 are among the 67 (`exodia`, `fortune-lady`, `nordic`, `toon`).
  - The network search's decisions of `game-0104`'s champion at 960 updates: 31,429 of 514
    games (`analysis/search-teacher/960/labels.jsonl.gz`, with the views they were packed
    from). At 1,071 of them the search left the champion's first choice for another of its
    six likeliest answers. That champion is the student's teacher of `game-0104`, checked by
    its file against the one the student was taught by.
- **The networks**:
  - the student at 4,096 and at 8,192 updates, the means measured;
  - its teachers: the champion of each of the 63 taught decks among the 67, each on its own
    deck's decisions;
  - batch seven, read in that record. The student's start is batch seven widened, which
    plays as batch seven does (`tools/widen_checkpoint.py`).
  - Beside: `37m-record` at 4,096 updates, half the decks at as many duels a deck, taught from
    a record.
- **Read**, over every decision and by the kind of decision, as that record split them:
  1. *Sureness, paired.* At each decision of the 63 taught decks, the student's entropy less
     its teacher's. Beside it, that record's two shares: decisions whose likeliest answer has
     99.9% or more, and other answers under one in a million.
  2. *Where they differ.* At each of those decisions, the divergence of the student from its
     teacher, the teacher's chances against the student's (the direction the distillation
     lowers). Each kind's share of the whole is told beside its share of the decisions.
  3. *Taught decks against held out.* The student's entropy and two shares on the 32 decks
     held out, against those on the taught decks. Each is read less batch seven's at the same
     decisions, which takes away what is the decks' own. Less sure on the decks held out: it
     is sure where it was taught. As sure: it is as sure where it was not.
  4. *Whether the sureness is earned.* Where the search left the champion's first choice,
     the share of decisions at which a network gives the search's answer under 5%. The
     champion gave it under 5% at 894 of the 1,071 (83%). The same is read for the student
     and for batch seven, paired by decision.
- **Errors**: from resampling the decks for 1 to 3, the games for 4. A step between two
  networks is read on the same draws.
- **Marks**, the student at 8,192 against its teachers:
  - 1: the mean entropy and each share, each read on its own. **Kept** within two standard
    errors of the teachers'. **Looser** where less sure by two. **Surer** where surer by
    two. A student learning its teachers' probabilities is expected as sure or a little
    looser. Surer would be the finding. A step that is looser or surer is told by its size.
    The batches' step from `seventy-one-champions` to batch seven is the line's largest
    (−14.9 and −23.3 points).
  - 4: **inherited** where the student's share is within two standard errors of its
    teacher's; **loosened** where lower by two; **sharper** where higher by two. Batch seven's
    share is told beside it.
  - 2 and 3 are told without a mark.
- **Told beside, without a mark**:
  - the student at 4,096 against 8,192: whether the sureness grows with the length, as the
    copy of first choices grew surer from 1,420 updates to 11,360;
  - the student against batch seven on all 67 decks;
  - `37m-record` against the student.
- **When**: once the student's measure ends, on the development machine's processor. Of the
  63 teachers, 8 are on the development machine; the rest come from the CUDA machine.

## The distillation of every deck: results (read on 2026-12-12)

The student made its 8,192 updates in 42.4 hours, 18.7 seconds an update, every teacher on the
card; its divergence from the teachers fell from 0.1303 to 0.0413
(`analysis/gen2-students-512/report-37m.txt`, `tools/every_deck_report.py`).

1. **Keeps it.** The 512 decks pooled, the student keeps 0.875 of the champions' gains
   (+5.27 ± 0.04 of +6.03 ± 0.04 points), +0.75 ± 0.03 points over three quarters; each
   cluster keeps from 0.81 to 0.91.
2. **Keeps more, near its mark.** On the 256's decks, +0.24 ± 0.05 points over `37m-record`
   at 4,096 updates where both had 8,320 duels a deck (+0.039 ± 0.008 of the gains; the
   record keeps 0.848). It lies within a quarter of a point of no difference, so it is
   measured longer, up to the full sixteen games of those decks, as fixed: the student on
   the 256's decks at sixteen games against each deck met, the deals `37m-record` played
   (`experiments/commands/every-deck-sixteen.sh`).
   - **Measured at sixteen games (read on 2026-12-14): keeps more.** +0.23 ± 0.03 points over
     `37m-record` (+0.037 ± 0.004 of the gains; the record keeps 0.850). Still within a
     quarter of a point of no difference, at the full sixteen games of those decks, so it
     stands as read. Told beside on those decks, the student keeps 0.887 of their champions'
     gains (`analysis/gen2-students-512/sixteen/report-37m.txt`).
3. **Still rises.** +0.35 ± 0.03 points from 4,096 updates to 8,192.

Told beside: at 4,096 updates the student kept 0.816 (+4.92 ± 0.04 points), −0.13 ± 0.05
points under `37m-record` (−0.021 ± 0.008 of the gains): the record kept more at as many
duels a deck as its student's half, and the student passed it in its second half. On the 32
decks held out, decks no network was trained on, it is +1.21 ± 0.17 points over batch seven's
network (+1.48 ± 0.17 at 4,096).

What it decides: the student at 8,192 updates is gen 2's network
(`runs/gen2-students-512/37m/student-mean/8192.pt`). The longer measure of reading 2 tells
how it stands against `37m-record`, and changes nothing of that.

Of these runs the CUDA machine keeps, from 2026-12-23, the student's checkpoints after 2,048,
4,096 and 8,192 updates with its means, and the last checkpoint and the mean of each of the 512
champions. The checkpoints between them, which nothing read, were deleted: 604 GB with those of
`95m` ([2026-12-05](2026-12-05-width-ceiling.md)).

### The student's sureness: results (read on 2026-12-12)

Read on the development machine's processor as fixed above
(`analysis/gen2-students-512/sureness/`: its scripts, report and scores). Checked first: the
student's checkpoints and all 63 teachers are the CUDA machine's files to the byte;
`game-0104`'s teacher is the searched champion; the search's 894 of 1,071 come out again from
its views; both sets' games played again decision for decision as the lineage reading's files
hold them (134,940 and 152,174), batch seven's chances within 0.01 of that reading's. The 28
decks held out were played as fixed, 784 games and 65,599 decisions, their deals numbered on
from the 71 (71 and the deck's place among the 28), which the design left open. The pilots'
set first, batch seven's in brackets.

1. **Looser**, all three, on both sets. Entropy 0.3047 against the teachers' 0.2609,
   +0.0437 ± 0.0011 [+0.0419 ± 0.0013]; likeliest answer at 99.9% or more at 35.1% of the
   decisions against 45.1%, −10.0 ± 0.2 [−9.8 ± 0.4]; other answers under one in a million at
   14.1% against 29.0%, −14.8 ± 0.6 [−15.0 ± 0.6]. About two thirds of the line's largest
   step (−14.9 and −23.3 from `seventy-one-champions` to batch seven). Looser at every kind
   with enough decisions: at the chain windows 53.3% against 63.5% at 99.9% or more
   (−10.1 ± 0.4) and 20.5% against 40.6% under one in a million (−20.1 ± 1.3) [57.4 against
   67.9; 24.8 against 45.9]; at yes or no 14.9% against 47.8% under one in a million
   (−33.0 ± 2.9); in the Main Phase the entropy +0.080 ± 0.002. At 4,096 updates the same
   (+0.0461, −10.7, −15.8).
2. **Where they differ.** A mean divergence of 0.0483 nats [0.0432] at 8,192 updates, 0.0555
   [0.0502] at 4,096. The Main Phase holds 48.7% of it for 28.2% of the decisions, the chain
   windows 29.1% for 46.0%, card selections 12.4% for 8.0%, the Battle Phase 6.6% for 10.7%,
   positions 1.4% for 3.4%, yes or no 0.7% for 2.3%. `37m-record` at 4,096 is three times as
   far (0.1562), the Main Phase 55.7% of it.
3. **Sure where it was not taught.** Less batch seven's at the same decisions, on the 63
   taught decks against the 32 held out: entropy +0.0320 against −0.0009, likeliest at 99.9%
   or more −4.5 against +1.9 points, under one in a million −4.3 against −0.3; held out less
   taught −0.0328 ± 0.0069, +6.5 ± 1.2 and +4.0 ± 0.8. On the decks held out it is as sure as
   batch seven: it loosened only where it was taught. At the chain windows, held out less
   taught +9.3 ± 1.8 at 99.9% or more and +9.7 ± 1.6 under one in a million.
4. **Loosened.** Where the search left the champion's first choice (1,071 decisions of 376
   games), the champion gives the search's answer under 5% at 894 (83.5%), the student at
   8,192 updates at 866 (80.9%, −2.6 ± 0.9), at 4,096 at 861 (80.4%, −3.1 ± 1.0), batch seven
   at 836 (78.1%, −5.4 ± 1.3). By kind, the student at 8,192: the Main Phase −2.8 ± 1.1
   (loosened), the chain windows −1.9 ± 1.1 and the Battle Phase −3.4 ± 3.4 (inherited).

Told beside, on all 67 decks: from 4,096 updates to 8,192 the student grew a little surer
(entropy −0.0019 ± 0.0013, +0.7 ± 0.2 and +0.9 ± 0.2 points; the search's +0.5 ± 0.7); at
8,192 against batch seven, entropy +0.0325 ± 0.0039, −4.5 ± 0.6 and −4.4 ± 0.5 points;
`37m-record` less the student, entropy −0.0158 ± 0.0037, +1.4 ± 0.6 and −0.0 ± 0.4.

So distilling the champions' probabilities into one network loosens the sureness where it
teaches, at every kind and by about two thirds of the line's largest step, and leaves it as it
was on decks it did not teach. It does not reach the answers the search found: four fifths of
them are still under 5% in the student, a little fewer than in its champion. A divergence
counted by the teacher's chances weighs next to nothing on the answers it all but never plays,
so their depth is the student's own.

**Current next step:** agreed on 2026-11-26, on the hundred and twenty-eight's reading:
the pool's network is distilled twice as wide from here, as `wide` was, width paying more
than twice the updates did (`wide` at 2,048 updates kept 0.80 of the gains where
`standard` kept 0.69 at 4,096). Champions go on being made for a larger pool, from the
fifth round learning only their own seat, batch seven's network held in the other
(agreed on 2026-11-27, [A champion's other seat](2026-11-26-champion-other-seat.md)). The
fifth round, drawn on 2026-11-27 the same way as the rounds before it (352 decks before
it, 336 after; the third and fourth rounds reproduced exactly), in the clusters' order:
`game-0144`, `game-0481`, `game-0074`, `game-0115`, `game-0158`, `game-0424`,
`game-0057`, `game-0437`, `game-0328`, `game-0382`, `game-0339`, `worm`, `game-0029`,
`game-0284`, `game-0358`, `game-0155`; on the CUDA machine as
`data/deck-clusters/batch-seven-champions-8.json` to `-10.json` (clusters 0 to 5, 6 to 11
and 12 to 15). With it, 176 champions: the 128, the third and fourth rounds made by the
recipe before it, and the fifth. The sixth round, drawn the same way on 2026-11-27 (336
decks before it, 320 after; the third to fifth rounds reproduced exactly), was drawn for the
development machine, by the same recipe: `game-0218`, `game-0341`, `game-0097`,
`game-0118`, `game-0172`, `game-0433`, `game-0062`, `game-0445`, `game-0388`, `game-0405`,
`game-0359`, `game-0190`, `game-0101`, `game-0294`, `game-0372`, `game-0197`; 192
champions with it. Made in the end on the CUDA machine, as
`data/deck-clusters/batch-seven-champions-11.json` to `-13.json` (clusters 0 to 5, 6 to 11
and 12 to 15), the development machine taking
[Champions against a stronger opponent](2026-11-27-stronger-opponent.md) that night. The
seventh round, drawn the same way on 2026-11-27 (320 decks before it, 304 after; the third
to sixth rounds reproduced exactly), is made on the development machine by the same recipe:
`game-0226`, `game-0348`, `game-0106`, `game-0153`, `game-0179`, `game-0449`, `game-0104`,
`game-0446`, `game-0471`, `game-0413`, `game-0140`, `game-0207`, `game-0125`, `game-0307`,
`game-0391`, `game-0008`; 208 champions with it. The eighth round, drawn the same way on
2026-11-28 (304 decks before it, 288 after; the third to seventh rounds reproduced
exactly), is made on the CUDA machine after the sixth by the same recipe, as
`data/deck-clusters/batch-seven-champions-14.json` to `-16.json` (clusters 0 to 5, 6 to 11
and 12 to 15): `game-0241`, `game-0353`, `game-0120`, `game-0160`, `game-0180`,
`game-0453`, `game-0136`, `spirit`, `game-0141`, `game-0225`, `game-0196`, `game-0044`,
`game-0204`, `game-0431`, `game-0079`, `game-0349`; 224 champions with it. The ninth
and tenth rounds, drawn the same way on 2026-11-29 (288 decks before the ninth, 272 after
it and 256 after the tenth; the third to eighth rounds reproduced exactly), are made on the
CUDA machine after the eighth by the same recipe, as
`data/deck-clusters/batch-seven-champions-17.json` to `-19.json` and `-20.json` to
`-22.json`: the ninth `game-0249`, `game-0365`, `game-0126`, `game-0168`, `game-0184`,
`game-0466`, `game-0142`, `game-0242`, `game-0162`, `game-0245`, `crystal`, `game-0135`,
`game-0406`, `game-0181`, `game-0091`, `game-0287`; the tenth `game-0250`, `game-0367`,
`game-0138`, `game-0244`, `game-0210`, `game-0469`, `game-0161`, `game-0238`,
`game-0150`, `game-0232`, `game-0384`, `game-0047`, `game-0281`, `game-0324`,
`game-0023`, `game-0442`; 256 champions with them. The eleventh round, drawn the same
way on 2026-12-02 (256 decks before it, 240 after; the third to tenth rounds reproduced
exactly), is made on the development machine by the same recipe while the CUDA machine
distils: `game-0274`, `game-0375`, `game-0152`, `game-0271`, `game-0215`, `game-0473`,
`game-0166`, `game-0253`, `game-0189`, `game-0243`, `game-0423`, `game-0063`,
`game-0404`, `game-0414`, `game-0068`, `game-0028`; 272 champions with it. The twelfth
round, drawn the same way on 2026-12-03 (240 decks before it, 224 after; the third to
eleventh rounds reproduced exactly), is made on the development machine by the same recipe:
`game-0290`, `game-0380`, `game-0154`, `game-0276`, `game-0223`, `game-0483`,
`game-0174`, `game-0264`, `game-0236`, `verdict`, `game-0151`, `game-0329`,
`game-0178`, `burn`, `game-0399`, `game-0381`; 288 champions with it. The thirteenth
round, drawn the same way on 2026-12-03 (224 decks before it, 208 after; the third to
twelfth rounds reproduced exactly), is made on the development machine by the same recipe:
`game-0321`, `game-0396`, `game-0173`, `game-0288`, `game-0279`, `game-0011`, `venom`,
`game-0296`, `game-0025`, `game-0467`, `harpie`, `game-0124`, `game-0170`, `watt`,
`game-0017`, `benkei`; 304 champions with it. After it, one of the clusters has no
deck left to draw, and the 208 eligible decks left are in the other fifteen (from 32 down to
2). Every one of them needs a champion before the distillation of every deck, so the rule of
one deck of each cluster ends there: agreed on 2026-12-03, the rest are made in any order, on
whichever machine is free. Agreed on
2026-11-26: when the pool has 256 champions,
their distillation carries a network wider still beside the twice-as-wide one, paired as
the 128's were; where the wider one at 2,048 updates passes the other at 4,096, the
shorter distillation is weighed, in half the time. Fixed on 2026-12-01: the 256 champions' distillation, a student on-policy and two from a record of the teachers' duels (its section above). The record is kept open until the distillation has been tried at hundreds of decks.

Agreed on 2026-12-03, as the step after the distillation of every deck: where the student
still keeps less than its champions' gains, a tail of self-play, to see whether it comes near
its champions' strength or over it.
- PPO's policy term on, each seat still held to its deck's champion as in the distillation,
  the champions' decks in the learner's seat (`experiments/commands/champions-distilled.sh`,
  `POLICY_LOSS_WEIGHT=1`, `LEARNER=taught`). With every deck taught, the decks in the
  learner's seat are nearly the pool's.
- Every student so far was distilled with the policy term off. This was the record's first
  design (2026-11-17), set aside the same day for distillation alone.
- Read against the same continuation with the policy term off, since `16m` still rose
  +0.44 ± 0.02 points over its second 2,048 updates; paired by deal on the students' measure,
  and head to head against that continuation, since the measure plays against batch seven
  and self-play teaches the student to beat itself.
- Its hold's weight and its length are fixed before it runs.
- Agreed the same day: tried first on the student the 256 champions' readings keep, about
  half a day of the CUDA machine, before a much longer run at every deck
  ([A tail of self-play after the distillation](2026-12-03-self-play-tail.md)).
- Withdrawn on 2026-12-12, before it ran: gen 2 ends with the distillation of every deck
  (its section above, what it decides).

Agreed on 2026-12-08: the distillation of every deck is one run, taught on-policy from its
champions as `16m` was, not from a record; this replaces what was agreed on 2026-12-05. A
record pays where several students share its duels, and one student of every deck is planned.
Its start then waits only on the last champions and their measures. Agreed the same day, once
[A student eight times as wide](2026-12-05-width-ceiling.md) was read: the student is made at
`37m`'s width, batch seven's network four times as wide. Eight times as wide kept
+0.21 ± 0.02 points more of the champions' gains than `37m-record`, where the step before it
had kept +0.44, at some 49 seconds an update alone on the card against some 31 for
`37m-record` beside another student.

Agreed on 2026-12-09: the distillation of every deck makes 8,192 updates. Over some 512 taught
decks that is as many duels a deck as the 256's students had at 4,096 updates, 8,320, where
`37m-record` kept 0.85 of its champions' gains against 0.80 at half of them. Some three days
of updates on the CUDA machine by reckoning; its seconds an update are read on its first
updates.

Agreed on 2026-12-09: its design and readings, as fixed in
[The distillation of every deck](#the-distillation-of-every-deck-design-and-readings-fixed-on-2026-12-09-before-it-ran):
measured at 4,096 and 8,192 updates on a quarter of the games, the 32 decks held out in the
learner's seat beside them; read by the design's marks, against `37m-record` on the 256's
decks at as many duels a deck, and at 8,192 updates against 4,096. It starts on the CUDA
machine once the last champions and their measures are in
(`experiments/commands/teachers-512.sh`).

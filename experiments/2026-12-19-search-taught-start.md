# A start taught by the search: a fresh network taught the trained network's answers, corrected where its search finds better, then PPO

**Status:** COMPLETED

**Proposed and agreed:** 2026-12-19, once [the every-answer arm](2026-12-17-every-answer-a-turn-on.md)
stopped and the screens from nothing were read.

**Last updated:** 2026-12-19 (agreed: the teacher the network at 16,000 updates, one imitation then two branches; built; the gate's reading along the rings, whatever their verdict, agreed and built; revised before anything ran, on a review of the design: the corrections' dose, a branch of the same games uncorrected, the verdict's pair and a ring from the teacher, agreed and built); 2026-12-20 (noted: the trunk's length read as the games an imitation from nothing needs, and a start from nothing on searched games alone kept as the alternative should `searched` not take the corrections on in the games it was taught); 2026-12-21 (run and read to its gate: not passed; its rings run all the same, decided the same day, to read whether its softer start pays in PPO; its rings run and read the same day: not told apart, the softer start lost within PPO's first 500 updates)

The questions:
1. Taught the recipe's network's answers with its search's corrections, does a fresh network take
   the search's answers at the large mistakes of games it never saw, more often than one taught
   the same games without them?
2. From such a start, does PPO keep them, and end ahead of a start taught without them, and of
   the network's own ring taken on as long by the same command?

## Why

- **The large mistakes are the lineage's, and PPO's update does not reach them.** Of a network
  from nothing's mistakes the search judges 10 points or more, the other gen-3 networks make the
  same 72% to 78%, at the chain windows 86% to 93%
  (`analysis/gen-3/from-nothing/dials/cross_mistakes.py`, 2026-12-17), and of the changes to the
  recipe read since the entropy bonus none moved its play past the error of one run against
  one. At the chain windows where the search
  activates and the network passes, the activation leads by +9.0 ± 1.1 points even with the
  network in both seats drawing ([pass or activate](2026-12-18-pass-or-activate.md)): the lesson
  is in its own duels. PPO moves an answer in proportion to its chance, and the chance it gives
  those activations sank with training (3.2%, 1.5% and 0.45% at 2,000, 4,000 and 8,000 updates).
- **In the training's own duels the search is far ahead.** The entropy arm at 8,000 updates
  searched against itself among the 613 tournament lists, each seat on any list as training draws
  its pairs (`analysis/gen-3/from-nothing/dials/entropy/seed-2016/search/8000-among-lists`): it
  wins 65.4% where the network alone wins 50.2%, +15.18 ± 2.12 points game by game. It leaves the
  network's first choice at 3.1% of the decisions it searches, about two a game, Pass to Activate
  the most often; Idle +11.02 and Chain +6.21 points a game; 55% of the lead in answers the
  network gives under 5% of the chance.
- **A taught answer moves by its target, not by its chance.** The cross-entropy against a target
  raises an answer's score by the weight the target gives it, however rare the answer is in the
  network's play. What PPO cannot reach, a teacher can teach.
- **Order.** A network from nothing may learn to pass while it cannot yet use what it would
  activate, and then never come back to it. A start that already plays well meets the activation
  as the good answer it is. Whether the activation was worse early in a run from nothing is not
  measured.
- **Gen 2's search imitation, and what differs.** Imitating the pilots' searched games
  ([2026-10-05](2026-10-05-search-imitation.md)) did not make a better player: on 7,680 games
  +0.5 ± 1.1 points over its control. The search's departures were noisy (found again in fresh
  worlds 57% of the time at most, a leader's 9.1-point lead after 32 worlds 0.9 points in the next
  64), learned by heart (97% of the departures of 960 games taught over 32 passes) and taken on
  new games at 7.3% against the
  control's 2.8%; its gain in the search's own measure was still rising at 7,680 games. Here the
  teacher is a trained network's answers, not a pilot's choices; the network search keeps a
  departure only past its bar (z 3.09, a lead of 2 points or more) and judges it again in 32
  fresh worlds, which measure its lead apart from the worlds that chose it; and the chain
  windows' departures held in the duel's own world.
- **Overconfidence.** The copies made gen 2's sureness
  ([where batch seven's sureness was made](2026-12-11-lineage-sureness.md)): taught a pilot's
  choice alone, a learner grows surer than its teacher. Here every decision is taught the
  teacher's distribution (`--imitation-teacher-targets distribution`), the teacher the recipe's
  network: at 16,000 updates the other answers were under one in a million at 1.4% of its chain
  windows, seed B's at 29.2% (`analysis/gen-3/from-nothing/sureness/long-run-entropy.txt`).
- **The value.** A fresh network's value head is fitted in the imitation, as gen 1's copy's was:
  each game seen once and its result taught at four of its positions, it explained 0.35 of new
  games' results and the copy lost nothing ([the learner itself](2026-10-08-value-head-and-board.md));
  from that copy PPO in one pass added to it, the head predicting throughout
  ([PPO with a head that predicts](2026-10-09-ppo-with-a-head-that-predicts.md)).

## Design

- **The teacher.** The entropy arm's learner at 16,000 updates, the recipe's network where
  [its next doubling](2026-12-19-recipe-to-32000.md) begins
  (`runs/gen-3/from-nothing/dials/entropy/seed-2016/r3/checkpoints/model-03999.pt`), chosen at
  the agreement over the network at 32,000: it tells as much of the method, and its search need
  not wait for the doubling. The network at 32,000 may teach again if this one pays.
- **The search's records.** The network search by the agreed screen (`tools/network_search.py
  --lists`, as the among-lists search above): the teacher against itself held, among the 613
  lists, each seat on any list as training draws its pairs. 20,000 games to teach, read in nested
  parts of 5,000, 10,000 and 20,000, and 1,028 held out, in chunks of 1,000 games
  (`experiments/commands/search-taught-start.sh`): chunk K on the deals of seed 7,100 + K, the
  held-out games on 7,199, game i of each at its seed + 10,000 i, so that no two games share a
  deal nor any shares one with the readings, whose seeds are 2,012 and its multiples of 10,000
  added. Each game recorded and played again to its digest before it is taught or read.
- **One imitation, then three branches.** A fresh network of the teacher's shape, from the initial
  weights of seed 2016's run (`--init-seed 2016`), taught in imitation-only updates by the
  teacher (`--imitation-teacher`), its distribution the target at every decision
  (`--imitation-teacher-targets distribution`). The teacher plays at its first choice among the
  lists, in both seats, 520 duels an update. The value is taught each game's result at four of
  its positions, each game seen once (`--imitation-value-weight 0.5
  --imitation-value-positions 4`), at 3e-4 in minibatches of 256, as the champions' copies were
  taught. It is taught until the share of the teacher's first choices it takes on new games rises
  by less than half a point in 200 updates, at most 4,000: every 200 updates, the mean of its last
  100 updates against that of the 100 ending 200 updates before them. From its last checkpoint,
  three branches of 40 updates each, on the same deals:
  - `taught`: on as before.
  - `searched`: 500 of each update's 520 games the searched games played again to their digests,
    each once, in their order, chunk 0 first: 5,000 of them by the branch's 10th update, 10,000
    by its 20th, 20,000 by its 40th. Only the searched seat is taught: at each of its decisions
    the target is the teacher's distribution; where the search left the first choice and its 32
    fresh worlds hold the lead at 2 points or more, half of the weight is on the search's answer
    and the other half spread as the teacher's. The other seat's play, the teacher's own at its
    first choice, is not taught. The value is taught on the update's 20 games of the teacher's
    own alone: the searched seat wins more than the network does.
  - `replayed`: the same games and seat, uncorrected (`--searched-lead 2`, a lead no decision
    holds). `searched` less `replayed` is what the corrections teach; `replayed` less `taught`
    the mix of games: the searched seat's positions, the value taught on fewer games.
  - Decided at the agreement, in place of two imitations side by side: spread over a whole
    imitation of 520 games an update, the searched games would be some 1% of what a student is
    taught, their corrections lost among the teacher's own games.
  - Revised before anything ran, on a review of the design by a panel of agents the same day, in
    place of 40 searched games in each of 500 updates: a searched game holds some 1.4 corrections
    (702 in the 514 games of the search among the lists at 8,000), and the teacher makes the same
    mistakes in its own games and in the other seat of a searched one, where it is taught its own
    answer. At 40 searched games of 520, an update would teach some 55 corrections against some
    1,400 decisions of the same kind taught the teacher's answer, about 2% of the target on the
    search's answer at such decisions, too little to move a first choice; at 500 of 520 with the
    searched seat alone, some 46%. With the mix of games changed that far, `taught` no longer
    tells the corrections apart, and `replayed` does.
- **A start from nothing on searched games alone, noted on 2026-12-20, not agreed.** Branched
  from the trunk, `searched` begins as sure as the teacher of the answers the search corrects.
  In imitation that sureness is not expected to hold them off, the target moving an answer
  however rare its chance (above), and the gate tells it: a correction not taken on in the games
  the branches were taught was not fitted. Should that be the gate's reading, the alternative is
  a student taught from nothing on searched games alone, which no branch tells. Its cost is the
  trunk's length, the searched games here 20,000: gen 2's copies on the CUDA machine
  (`runs/seventy-one-wide/copy`, `runs/fourteen-tokens/tokens-copy` and `pooled-copy`), held to
  the trunk's rule over their own agreement, would have stopped at 800, 600 and 600 updates of
  520 duels, some 312,000 to 416,000 games, taking 95.6%, 96.5% and 96.7% of their teachers'
  first choices there. On 20,000 games it would end its imitation weaker than the trunk; its
  worth, should it run, would be the direction it gives PPO from it, another bias among the
  answers PPO draws than the recipe's from nothing. Its dials then: the imitation's learning
  rate, more taken from fewer games (gen 2's search imitation learned its departures by heart
  over 32 passes and took them on in new games at 7.3% against its control's 2.8%), and a trained
  gen-3 network among PPO's opponents (champions trained against a stronger opponent did no
  better, [their start deciding](2026-11-27-stronger-opponent.md)). Whether a bias taught before
  PPO lasts through its drawn answers is what the reading along the rings (4) reads.
- **PPO.** `taught`'s and `searched`'s last checkpoints, and the teacher, each as the four runs
  of a ring at the recipe (the entropy bonus at 0.03, past selves drawing, one pass an update),
  4,000 updates of its learner, on the CUDA machine. The ring from the teacher, `teacher`, was
  added with the revision: the doubling's ring, the teacher taken on as long, meets eight past
  selves in 104 of its 520 duels from its first update, where a ring begun from a checkpoint meets
  none for its learner's first 2,000 updates, and only the same command tells a student's start
  from the teacher's. Each ring keeps a checkpoint every 5 of a run's updates: a ring keeps its
  past selves among the checkpoints it keeps, and from a branch of 40 updates the recipe's 25
  would not keep them.
- **Built.** The searched games in imitation-only updates with their targets (`train
  --searched-games`, `ygo_training/searched_games.py`): each played again from its deal by its
  answers to its digest, or the run stops; their decisions apart from the teacher's own in the
  update's metrics (`imitation_searched_*`). One teacher for every list of a learner among the
  lists, in both seats (`--imitation-teacher` for a learner of several decks, loaded once). A
  ring begun from a student (`experiments/commands/from-nothing.sh` with START). The trunk, the
  branches and the rings are parts of `experiments/commands/search-taught-start.sh`, tried on the
  lists at 16 duels an update with four searched games of the trial: each played again to its
  digest, its four corrections taught. The reading along the rings is its part `along`, tried on
  the trial's held-out games with rings of the trial's checkpoints: every decision asked, each
  point's checkpoint found as the ring counts its learner's updates, the teacher's ring refused
  where its learner at 16,000 is not the teacher. A search's output is trained on again, as the
  pilots' search was until 2026-11-05, now the network search's own records. No hidden card
  reaches the student's policy: the search judges in worlds dealt from what its seat sees.
  Revised and built again before anything ran: a searched game teaches its searched seat alone,
  and a correction at the other seat stops the run; `replayed` is `searched` at a least lead of 2;
  a branch launched again gives its searched games again, and the trainer refuses a run
  continued without them (`RunRepository.initialize(given_again=...)`); the gate and the
  reading along the rings refuse positions at which the teacher asked again leaves the search's
  first choice at more than 0.5% of the decisions, and answers asked before a network they hold
  was made; a failed check of the trunk's agreement stops it. Tried on the trial's searched
  games at 2 of 3 duels an update, each branch launched twice: `searched` and `replayed` taught
  the same 110 and 132 decisions of the searched seat (478 for the four games with both seats),
  `searched` its four corrections, `replayed` none; the gate on the held-out games and the taught
  chunk, every decision asked, the teacher's first choice the search's own at each; the reading
  along the rings with three rings of the trial's checkpoints.

## Readings, fixed before it runs

1. **The gate, before PPO.** At the large mistakes of the 1,028 held-out games (the search's lead
   10 points or more, `tools/every_answer.py mistakes`), the share at which a student's first
   choice is the search's answer, `searched` less `replayed`, the error clustered by game. At
   three standard errors or more, while at the decisions the search kept `searched` gives another
   first choice than the teacher's no more than 1 point more often than `replayed` (gen 2's
   limit), the students go on to PPO; otherwise the record reads why and nothing goes on. Beside:
   the chance each gives the search's answer; `searched` and `replayed` less `taught`; each
   branch less the trunk, how far a branch moves at those decisions without a correction; the
   branches at 10 and 20 updates (5,000 and 10,000 searched games), whether more games teach
   more; and the same in the games of chunks 0 and 19, which the branches were taught (19 last):
   a correction not taken on there was not fitted, one taken on there and not in the held-out
   games does not carry over.
2. **At play, before PPO, without a mark.** Each student less the teacher on the readings'
   suites, each suite alike; each value's explained variance on new games.
3. **After PPO, the verdict.** `searched`'s ring at 4,000 updates less `taught`'s, at its first
   choice, each suite alike, with the spread of runs beside its games' error: `searched` over by
   twice the error, the corrections pay after PPO, a ring of `replayed` then telling them from
   the mix of games. Beside it, each student's ring less `teacher`'s, 4,000 updates on by the
   same command: `searched` over by twice the error, the start pays, a second seed before gen 3
   takes it; both under by twice the error, a network taught again from nothing costs more than
   the corrections give; `taught` over by twice the error, a fresh start from the teacher's
   distribution pays by itself. `searched` not over `taught`: the reading along the rings (4)
   tells whether the corrections were lost, and from when. The doubling's ring at 20,000 beside,
   `teacher`'s less it the share of the diet.
4. **Along the rings, whatever the verdict, without a mark.** The gate's reading on the learner
   of each ring at 500, 1,000, 2,000 and 4,000 of its updates, and on the doubling's ring as far
   on from the teacher (its learner at 16,500, 17,000, 18,000 and 20,000): at the large mistakes
   of the held-out games, the share at which its first choice is the search's answer and the
   chance it gives it; each ring less its start (a branch's last checkpoint, the teacher), and
   `searched`'s ring less `taught`'s and less `teacher`'s at each point, the error clustered by
   game. A ring that rises took on what its start was taught; one that falls lost it, and its
   points tell from when. The teacher's two rings are PPO from the teacher alone: how far any
   change of the network moves decisions chosen where the teacher was wrong. The suites' verdict
   does not tell these apart: a ring may end ahead having lost the corrections, or keep them and
   not end ahead.
5. **Beside, without a mark.** The trunk's length, the updates and games it took to its plateau
   and the share of the teacher's first choices it took there: the games an imitation from
   nothing needs on gen 3, and so what a start from nothing on searched games alone would need of
   the search (gen 2's copies held to the same rule: 312,000 to 416,000). Sureness at the chain
   windows; the chance given the activation at the Pass to Activate mistakes; updates of the
   learner an hour; the search's cost.

## Cost

- The search: 21,028 games, its chunks shared between the two machines: some 520 games an hour
  on 12 of the development machine's threads (514 among the lists in 0.99 hours), some 590 on the
  CUDA machine's 20 (514 against batch seven held in 52 minutes), about 13 hours of both.
- The students: one imitation of at most 4,000 updates, and three branches of 40, `replayed`'s
  and `searched`'s 500 games an update played again by their answers, no network asked.
- The gate: the held-out games and two chunks played again, each decision asked of 11 networks.
- PPO: three rings of 4,000 updates on the CUDA machine, some 19 hours at the doubling's 640
  updates an hour, and their measures; a checkpoint every 20 of the learner's updates, some 17 GB
  a ring.
- The reading along the rings: the held-out games played again once, each decision asked of 19
  networks; the trial asked its 280 decisions of nine in 5 seconds on the CPU, under an hour for
  the held-out games' some 72,000 at that pace.

## Read (2026-12-21)

The search's 21 chunks were shared between the two machines, chunks 0 to 16 and the held-out
games on the development machine, 17 to 19 on the CUDA machine, the copies checked byte for
byte; the trunk, the branches, the gate and the branches' measures ran on the CUDA machine at
ffbc5c9e. The teacher asked again at every decision of the gate's searches gave the search's
first choice again, every searched game played again to its digest. The readings:
`analysis/gen-3/search-taught/gate/told.txt`, `gate/chunk-0/told.txt` and
`gate/chunk-19/told.txt`, `gate/pass-activate.txt`
(`analysis/gen-3/search-taught/scripts/pass_activate.py`), and at play
`analysis/gen-3/search-taught/branches/at-play.txt` (`scripts/at_play.py`).

1. **The gate: not passed.** At the 631 large mistakes of the 1,026 held-out games (of 68,323
   searched decisions, 1,803 left the first choice, 66,520 kept), `searched` at 40 updates takes
   the search's answer first at 6.97% of them, `replayed` at 6.18%: +0.79 ± 0.69 points, 1.1
   standard errors of the three asked. At the decisions the search kept it leaves the teacher's
   first choice +0.10 ± 0.06 points more often than `replayed`, within the limit. Nothing goes on
   to PPO, nor to the reading along the rings.

   | `searched` less `replayed`, points | 10 updates | 20 | 40 |
   |---|---|---|---|
   | Held-out games: the search's answer first | +0.79 ± 0.52 | −0.16 ± 0.53 | +0.79 ± 0.69 |
   | Chunk 0, taught in the first two updates | +1.02 ± 0.56 | +0.73 ± 0.56 | +0.00 ± 0.68 |
   | Chunk 19, taught in the last two | +0.15 ± 0.50 | +0.30 ± 0.52 | +2.56 ± 0.67 |
   | Held-out games: the chance of the search's answer | +1.11 ± 0.15 | +1.34 ± 0.16 | +1.44 ± 0.17 |
   | Chunk 0: the chance | +1.79 ± 0.15 | +1.77 ± 0.16 | +1.61 ± 0.18 |
   | Chunk 19: the chance | +0.89 ± 0.12 | +1.10 ± 0.15 | +3.00 ± 0.20 |

   Each branch less the trunk at 40, the search's answer first: `taught` +1.11 ± 0.85,
   `replayed` +1.27 ± 0.81, `searched` +2.06 ± 0.93; `searched` less `taught` +0.95 ± 1.10.
2. **Why: taken on, then lost.** The corrections were fitted where just taught: in chunk 19,
   taught in the branch's last two updates, `searched` takes the search's answer first +2.56 ±
   0.67 points more often than `replayed`, 3.8 standard errors. In chunk 0, taught in its first
   two, the same was +1.02 ± 0.56 eight updates on and +0.00 ± 0.68 at 40. Each correction was
   taught once, at half its target, and every update after it taught the teacher's own answer at
   like positions; in new games none reached the first choice beyond the error. The trunk's
   sureness did not hold them off, the case the alternative from nothing was kept for. Gen 2's
   search imitation, its departures taught over 32 passes, took them on in new games at 7.3%
   against its control's 2.8%; here each was taught once.
3. **What moved: the chance, and the sureness.** At the held-out games' large mistakes, the
   chance each network gives the search's answer, and at the decisions the search kept, the
   share at which it gives the teacher's first choice 99.9% or more:

   | | Teacher | Trunk | `taught` | `replayed` | `searched` |
   |---|---|---|---|---|---|
   | The search's answer, mean chance | 7.65% | 10.05% | 9.83% | 10.34% | 11.78% |
   | Median | 2.02% | 3.51% | 3.09% | 3.83% | 5.67% |
   | Under 0.1% | 20.9% | 12.8% | 14.7% | 12.7% | 3.8% |
   | Pass to Activate (159): the activation's median chance | 0.61% | 1.12% | 1.31% | 1.43% | 3.27% |
   | Pass to Activate: under 0.1% | 35.8% | 22.6% | 23.9% | 23.3% | 6.3% |
   | Kept, 99.9% or more: chain windows | 37.0% | 28.5% | 29.2% | 28.8% | 15.6% |
   | Main Phase | 6.4% | 3.4% | 3.4% | 2.8% | 1.3% |
   | Battle | 9.7% | 4.7% | 4.6% | 4.7% | 2.8% |
   | Yes or no | 66.5% | 52.6% | 56.8% | 54.8% | 26.5% |

   Taught the teacher's distribution, the trunk was already less sure than its teacher and gave
   the search's answers more chance. `searched` moved them further: under 0.1% at 3.8% of the
   large mistakes against `replayed`'s 12.7%, the activation at the Pass to Activate mistakes at
   a median of 3.27% against 1.43%. With them it lost sureness where the search agreed with the
   teacher, at the chain windows 99.9% or more at 15.6% of them against 28.8%, as the
   every-answer arm did (2026-12-19), which did not move the first choice at the large mistakes
   either. The corrections taught a softer distribution more than a first choice.
4. **At play, before PPO, without a mark.** Each student less the teacher on the same deals
   (the CUDA machine's measure of the teacher, the recipe's point 16,000), points ± over the
   pairings:

   | | Teacher | `taught` | `replayed` | `searched` |
   |---|---|---|---|---|
   | Pilots | 62.7% | −1.75 ± 0.62 | −1.51 ± 0.63 | −1.71 ± 0.64 |
   | Batch seven | 44.3% | −0.56 ± 0.65 | −1.54 ± 0.71 | −1.04 ± 0.72 |
   | Gen 2's student | 42.3% | −2.27 ± 0.69 | −2.12 ± 0.70 | −1.47 ± 0.71 |
   | Gen 2's champions | 41.6% | −2.23 ± 0.72 | −3.33 ± 0.66 | −2.38 ± 0.67 |
   | The lists, against batch seven | 62.4% | −2.00 ± 0.47 | −1.45 ± 0.46 | −1.59 ± 0.47 |
   | The unseen lists, against batch seven | 56.1% | −2.21 ± 0.47 | −1.99 ± 0.49 | −2.02 ± 0.47 |
   | The unseen lists, against gen 2's student | 53.9% | −2.30 ± 0.49 | −3.09 ± 0.48 | −2.80 ± 0.47 |
   | Drawn: pilots | 56.4% | −3.59 ± 0.75 | −4.15 ± 0.74 | −4.80 ± 0.74 |
   | Drawn: batch seven | 42.1% | −5.41 ± 0.79 | −4.84 ± 0.77 | −6.12 ± 0.79 |
   | Drawn: gen 2's student | 39.4% | −4.84 ± 0.71 | −4.43 ± 0.75 | −6.08 ± 0.77 |
   | Drawn: gen 2's champions | 36.8% | −3.63 ± 0.73 | −4.95 ± 0.75 | −5.38 ± 0.77 |

   At their first choice the three are alike, some 2 points (15 Elo) under the teacher:
   `searched` less `replayed` −0.19 to +0.95 points at each suite, none beyond twice its error.
   Drawn, all three lose more, `searched` the most: less `replayed` −0.43 to −1.64 (against
   batch seven −1.28 ± 0.61, against the student −1.64 ± 0.61). The value explained 0.317 of
   each update's new games' results over the trunk's last 40 updates (correlation 0.570),
   0.312 in `taught`; in `replayed` and `searched`, taught and read on the update's 20 games of
   the teacher's own, 0.145 and 0.142 (0.519 and 0.517), on too few games an update to set
   beside them.
5. **Beside.** The trunk ended at 600 updates of 520 duels, 312,000 games, at the check of 600
   updates risen +0.44 points over 200 updates (+1.29 at 400), taking 93.64% of the teacher's
   first choices over its last 100: the games an imitation from nothing needs on gen 3 at the low
   end of gen 2's copies held to the same rule (312,000 to 416,000), its agreement under theirs
   (95.6% to 96.7%). 214 updates an hour on the CUDA machine, 17 seconds an update as `taught`'s,
   11 as `replayed`'s and `searched`'s, whose searched games are played again by their answers.
   The search took 33.7 hours of searching for its 21,028 games, 1.46 to 1.75 hours a chunk on either
   machine (the development machine's 24 threads by night, the CUDA machine's 20), against 13
   hours of both estimated; in each chunk the searched seat won 61.3% to 68.2% where the network
   alone won 45.9% to 54.6%, leaving the first choice at 2.6% to 3.0% of its searched decisions.
   The gate took two minutes a search on the CUDA machine's card.

## Conclusion at the gate

Not passed: by the gate's rule nothing would go on to PPO. Taught once among the teacher's own
answers, the search's corrections were taken on in the games just taught and lost within the updates
after (chunk 0 +0.00 ± 0.68 at 40 updates where chunk 19, taught last, +2.56 ± 0.67), and in new
games they did not move the first choice past the error (+0.79 ± 0.69 points against `replayed`).
What they moved is the distribution: the search's answers at the large mistakes left under 0.1% at
3.8% of them against 12.7%, the activation at the Pass to Activate mistakes at a median of 3.27%
against 1.43%, at the cost of sureness everywhere (the chain windows at 99.9% or more at 15.6%
against 28.8%) and, with its answers drawn, of 0.4 to 1.6 points before PPO. Whether a softer start
pays in PPO, the direction a start from the search would give the answers PPO draws, only the rings
tell. The alternative from nothing on searched games alone was kept for corrections not fitted;
these were fitted, then lost.

## The rings, run all the same (decided on 2026-12-21)

The gate not passed, the rings run as designed: `searched`'s, `taught`'s and `teacher`'s, 4,000
updates each by the same command at ffbc5c9e, each measured at its 4,000, then the gate's reading
along them (`PARTS=rings`, `PARTS=along`). They read the softer start, not corrections taken on: the
verdict and the reading along the rings as fixed before anything ran (readings 3 and 4), a
`searched` ring over `taught`'s telling what a start that gives the search's answers more chance
does to the answers PPO draws, and the reading along the rings whether PPO takes them on from it.

## Read after PPO (2026-12-21)

`searched`'s and `taught`'s rings ran on the CUDA machine, `teacher`'s on the development
machine (its 24 threads by night, moved there to end sooner), all at ffbc5c9e and each measured on
the machine it ran on. The teacher, the suites' opponents and the lists were checked byte for byte
between the two machines, and a ring's duels in flight are 1,040 a run whatever its threads: only
the pace differs. The reading along the rings ran on the CUDA machine, its 19 networks asked at
the held-out games' 68,323 decisions in 3 minutes on the card. The readings:
`analysis/gen-3/search-taught/rings/at-play.txt` (`scripts/rings_play.py`, with
`analysis/gen-3/from-nothing/paired_play.py`'s pairing, suites and error),
`analysis/gen-3/search-taught/along/told.txt`, `along/told-beside.txt` (each student's ring less
`teacher`'s, `teacher`'s less the doubling's) and `along/pass-activate.txt`
(`scripts/pass_activate.py`).

1. **The verdict: not told apart.** `searched`'s ring at 4,000 updates less `taught`'s at its
   first choice: +0.02 points each suite alike, ± 0.74 with the spread of runs. Beside it, each
   student's ring less `teacher`'s, −0.53 ± 0.75 and −0.55 ± 0.74: neither over nor under past
   twice the error, so neither the start pays, nor a fresh start from the teacher's distribution
   by itself, nor a network taught again costs. `teacher`'s ring less the doubling's at 20,000,
   the share of the diet: +0.35 ± 0.74. Pairing by pairing on the same deals, points ± the games'
   error:

   | At the first choice, 4,000 updates | Pilots | Batch seven | Student | Champions | Lists | Each suite alike |
   |---|---|---|---|---|---|---|
   | `searched` less `taught` | −0.17 ± 0.68 | −0.43 ± 0.71 | +0.65 ± 0.68 | +0.32 ± 0.69 | −0.27 ± 0.49 | +0.02 ± 0.29 |
   | `searched` less `teacher` | −0.76 ± 0.64 | −0.80 ± 0.73 | −0.45 ± 0.74 | +0.00 ± 0.79 | −0.64 ± 0.50 | −0.53 ± 0.31 |
   | `taught` less `teacher` | −0.58 ± 0.72 | −0.37 ± 0.68 | −1.10 ± 0.70 | −0.32 ± 0.76 | −0.37 ± 0.49 | −0.55 ± 0.30 |
   | `teacher` less the doubling at 20,000 | +0.61 ± 0.68 | +0.63 ± 0.67 | +1.23 ± 0.67 | −0.11 ± 0.72 | −0.63 ± 0.49 | +0.35 ± 0.29 |
   | `searched` less its start | +1.10 ± 0.67 | +2.01 ± 0.73 | +2.21 ± 0.69 | +2.29 ± 0.71 | +1.95 ± 0.52 | +1.91 ± 0.30 |
   | `taught` less its start | +1.32 ± 0.72 | +1.97 ± 0.67 | +2.36 ± 0.72 | +1.82 ± 0.67 | +2.62 ± 0.50 | +2.02 ± 0.29 |
   | `teacher` less the teacher | +0.15 ± 0.65 | +1.77 ± 0.68 | +1.19 ± 0.73 | −0.09 ± 0.68 | +0.99 ± 0.49 | +0.80 ± 0.29 |
   | The doubling at 20,000 less the teacher | −0.45 ± 0.67 | +1.15 ± 0.71 | −0.04 ± 0.74 | +0.02 ± 0.69 | +1.62 ± 0.49 | +0.46 ± 0.30 |

   The students began some 1.7 points under the teacher (reading 4 at the gate) and rose +1.9 and
   +2.0 in their rings, where `teacher`'s rose +0.8: imitation's cost was made up within 4,000
   updates, and nothing beyond it. Drawn, beside, without a verdict (the lists and the doubling
   at 20,000 not drawn): `searched` less `taught` −0.13 ± 0.37 (± 0.78 with the spread of runs),
   each student less `teacher` −1.40 ± 0.37 and −1.27 ± 0.38; each student's drawn answers
   +6.13 and +5.03 over its start, `teacher`'s +1.93 over the teacher's.
2. **Along the rings: the softer start lost within 500 updates.** At the 631 large mistakes of
   the held-out games, the search's answer each network's first choice, and how sure each is
   (the start of `teacher`'s ring and the doubling's is the teacher, whose first choice is never
   the search's answer there):

   | | Start | 500 | 1,000 | 2,000 | 4,000 |
   |---|---|---|---|---|---|
   | The search's answer first: `searched`'s ring | 6.97% | 8.56% | 8.72% | 9.83% | 10.78% |
   | `taught`'s ring | 6.02% | 8.08% | 9.98% | 9.67% | 11.25% |
   | `teacher`'s ring | 0 | 8.40% | 7.77% | 8.40% | 8.56% |
   | The doubling | 0 | 5.39% | 6.81% | 8.40% | 9.19% |
   | `searched` less `taught`, points | | +0.48 ± 1.09 | −1.27 ± 1.14 | +0.16 ± 1.18 | −0.48 ± 1.28 |
   | The search's answer, mean chance: `searched`'s ring | 11.78% | 10.95% | 11.47% | 12.40% | 12.35% |
   | `taught`'s ring | 9.83% | 10.09% | 11.68% | 12.30% | 12.07% |
   | `teacher`'s ring | 7.65% | 10.27% | 11.13% | 10.77% | 11.59% |
   | Under 0.1%: `searched`'s ring | 3.8% | 15.5% | 19.8% | 20.8% | 19.7% |
   | `taught`'s ring | 14.7% | 20.4% | 22.8% | 20.4% | 20.6% |
   | `teacher`'s ring | 20.9% | 19.8% | 19.2% | 22.2% | 21.7% |
   | Pass to Activate (159), the activation under 0.1%: `searched`'s ring | 6.3% | 25.8% | 30.8% | 28.9% | 28.9% |
   | `teacher`'s ring | 35.8% | 31.4% | 33.3% | 34.0% | 36.5% |
   | Kept chain windows, the teacher's choice at 99.9% or more: `searched`'s ring | 15.6% | 32.8% | 37.7% | 36.4% | 37.0% |
   | `taught`'s ring | 29.2% | 38.4% | 39.2% | 33.9% | 40.5% |
   | `teacher`'s ring | 37.0% | 34.3% | 33.8% | 35.6% | 38.0% |
   | Kept decisions, another first choice than the teacher's: `searched`'s ring | 6.53% | 10.24% | 11.01% | 11.56% | 11.95% |
   | `taught`'s ring | 6.30% | 10.19% | 11.04% | 11.20% | 11.29% |
   | `teacher`'s ring | 0 | 8.83% | 8.94% | 10.28% | 10.08% |

   PPO took `searched` back to the teacher's sureness from its first 500 updates: the search's
   answers under 0.1% at 15.5% of the large mistakes, then some 20% as in every ring, the chain
   windows the search kept at 99.9% or more at 32.8%, then 37%, the teacher's own; the chance it
   gives the search's answers over `taught`'s +0.86 ± 0.47 points at 500, −0.21 ± 0.53 at 1,000.
   Its first choice at the large mistakes is `taught`'s at every point, within 1.3 standard
   errors. Both students' rings rise there from their starts (+3.80 ± 1.31 and +5.23 ± 1.25
   points at 4,000) and end over `teacher`'s (+2.22 ± 1.22 and +2.69 ± 1.29), but they leave the
   teacher's choice more where the search kept it as well (+1.88 ± 0.21 and +1.22 ± 0.18): a
   network taught again lies further from the teacher everywhere, not nearer the search. The
   ring from a checkpoint and the doubling's, which meets past selves from its first update, part
   at first and meet again: at the large mistakes `teacher`'s ring over the doubling's
   +3.01 ± 1.24 points at 500, +0.00 ± 1.25 at 2,000, −0.63 ± 0.95 at 4,000.
3. **Beside.** Its learner's 4,000 updates took `searched`'s ring 4 hours 46 minutes on the CUDA
   machine (839 an hour), `taught`'s 4 hours 48 minutes (833), `teacher`'s 4 hours 13 minutes on
   the development machine by night (948), each ring's measures 25 to 29 minutes: some 14 hours
   of PPO, not the 19 estimated at the doubling's 640 an hour.

## Conclusion

The search-taught start does not pay. The corrections were lost before PPO, taken on where just
taught and lost within the updates after; the softer distribution they left was lost in PPO's
first 500 updates, which brought the network back to its teacher's sureness, and from there
`searched`'s ring and `taught`'s are one, at play (+0.02 ± 0.74 points) and at the large mistakes
(−0.48 ± 1.28). A network taught the teacher's distribution again makes up in PPO what imitation
cost it (+1.9 and +2.0 points against `teacher`'s ring's +0.8 over 4,000 updates) and ends where
the teacher's own ring ends (−0.53 and −0.55 ± 0.75): no lasting cost, and no gain. Twice the
search's answers have now been set before the network, as a term beside PPO's update
([the every-answer arm](2026-12-17-every-answer-a-turn-on.md)) and as a start: neither moved its
first choice at the large mistakes past where PPO alone moves it. The alternative
from nothing on searched games alone was kept for corrections not fitted; these were fitted, then
lost, and nothing here asks for it.

# A start taught by the search: a fresh network taught the trained network's answers, corrected where its search finds better, then PPO

**Status:** FUTURE

**Proposed and agreed:** 2026-12-19, once [the every-answer arm](2026-12-17-every-answer-a-turn-on.md)
stopped and the screens from nothing were read.

**Last updated:** 2026-12-19 (agreed: the teacher the network at 16,000 updates, one imitation then two branches; built; the gate's reading along the rings, whatever their verdict, agreed and built; revised before anything ran, on a review of the design: the corrections' dose, a branch of the same games uncorrected, the verdict's pair and a ring from the teacher, agreed and built); 2026-12-20 (noted: the trunk's length read as the games an imitation from nothing needs, and a start from nothing on searched games alone kept as the alternative should `searched` not take the corrections on in the games it was taught)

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

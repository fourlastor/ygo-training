# A start taught by the search: a fresh network taught the trained network's answers, corrected where its search finds better, then PPO

**Status:** FUTURE

**Proposed and agreed:** 2026-12-19, once [the every-answer arm](2026-12-17-every-answer-a-turn-on.md)
stopped and the screens from nothing were read.

**Last updated:** 2026-12-19 (agreed: the teacher the network at 16,000 updates, one imitation then two branches; built; the gate's reading along the rings, whatever their verdict, agreed and built)

The questions:
1. Taught the recipe's network's answers with its search's corrections, does a fresh network take
   the search's answers at the large mistakes of games it never saw, more often than one taught
   the network's answers alone?
2. From such a start, does PPO keep them, and end ahead of the network's own ring taken on as
   long?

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
- **One imitation, then two branches.** A fresh network of the teacher's shape, from the initial
  weights of seed 2016's run (`--init-seed 2016`), taught in imitation-only updates by the
  teacher (`--imitation-teacher`), its distribution the target at every decision
  (`--imitation-teacher-targets distribution`). The teacher plays at its first choice among the
  lists, in both seats, 520 duels an update. The value is taught each game's result at four of
  its positions, each game seen once (`--imitation-value-weight 0.5
  --imitation-value-positions 4`), at 3e-4 in minibatches of 256, as the champions' copies were
  taught. It is taught until the share of the teacher's first choices it takes on new games rises
  by less than half a point in 200 updates, at most 4,000: every 200 updates, the mean of its last
  100 updates against that of the 100 ending 200 updates before them. From its last checkpoint,
  two branches of 500 updates each, on the same deals:
  - `taught`: on as before.
  - `searched`: 40 of each update's 520 games the searched games played again to their digests,
    each once, in their order, chunk 0 first: 5,000 of them by the branch's 125th update, 10,000
    by its 250th, 20,000 by its 500th. At each decision of the searched seat the target is the
    teacher's distribution; where the search left the first choice and its 32 fresh worlds hold
    the lead at 2 points or more, half of the weight is on the search's answer and the other half
    spread as the teacher's. The other seat is the teacher's own play, taught as it is. The value
    is not taught on these games: the searched seat wins more than the network does.
  - Decided at the agreement, in place of two imitations side by side: spread over a whole
    imitation of 520 games an update, the searched games would be some 1% of what a student is
    taught, their corrections lost among the teacher's own games. Here they are 8% of the
    branch's, the last a student is taught before PPO, and the two students differ in them alone.
- **PPO.** Each branch's last checkpoint as the four runs of a ring at the recipe (the entropy bonus at 0.03, past
  selves drawing, one pass an update), 4,000 updates of its learner, on the CUDA machine. The
  teacher's ring taken on as long is the doubling's at 20,000 updates, measured there.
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

## Readings, fixed before it runs

1. **The gate, before PPO.** At the large mistakes of the 1,028 held-out games (the search's lead
   10 points or more, `tools/every_answer.py mistakes`), the share at which a student's first
   choice is the search's answer, `searched` less `taught`, the error clustered by game. At three
   standard errors or more, the students go on to PPO; otherwise the record reads why and nothing
   goes on. Beside: the chance each gives the search's answer; at the decisions the search kept,
   how often the first choice is another than the teacher's; the teacher's own; the branches at
   125 and 250 updates (5,000 and 10,000 searched games), whether more games teach more.
2. **At play, before PPO, without a mark.** Each student less the teacher on the readings'
   suites, each suite alike; each value's explained variance on new games.
3. **After PPO, the verdict.** Each student's ring at 4,000 updates less the teacher's ring at
   20,000 (4,000 on from the teacher), at its first choice, each suite alike, with the spread of
   runs beside its games' error. `searched`
   over by twice the error: the start pays, a second seed before gen 3 takes it. `taught` over by
   twice the error: a fresh start from the teacher's distribution pays by itself. Neither: the
   reading along the rings (4) tells whether the corrections were lost, and from when.
4. **Along the rings, whatever the verdict, without a mark.** The gate's reading on each ring's
   learner at 1,000, 2,000 and 4,000 of its updates, and on the teacher's own ring as far on
   from the teacher (the doubling's learner at 17,000, 18,000 and 20,000): at the large mistakes
   of the held-out games, the share at which its first choice is the search's answer and the
   chance it gives it; each ring less its branch's last checkpoint, the teacher's ring less the
   teacher, and `searched`'s ring less `taught`'s at each point, the error clustered by game.
   A ring that rises took on what its start was taught; one that falls lost it, and its points
   tell from when. The teacher's ring is PPO from the teacher alone: how far any change of the
   network moves decisions chosen where the teacher was wrong. The suites' verdict does not tell
   these apart: a ring may end ahead having lost the corrections, or keep them and not end
   ahead.
5. **Beside, without a mark.** Sureness at the chain windows; the chance given the activation at
   the Pass to Activate mistakes; updates of the learner an hour; the search's cost.

## Cost

- The search: 21,028 games, its chunks shared between the two machines: some 520 games an hour
  on 12 of the development machine's threads (514 among the lists in 0.99 hours), some 590 on the
  CUDA machine's 20 (514 against batch seven held in 52 minutes), about 13 hours of both.
- The students: one imitation of at most 4,000 updates, and two branches of 500.
- PPO: two rings of 4,000 updates on the CUDA machine, some 9 hours at 884 updates an hour.
- The reading along the rings: the held-out games played again once, each decision asked of 12
  networks; the trial asked its 280 decisions of nine in 5 seconds on the CPU, under half an hour
  for the held-out games' some 72,000 at that pace.

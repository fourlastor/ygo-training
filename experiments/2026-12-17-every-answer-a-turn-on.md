# Every answer a turn on: an update from the value read there

**Status:** FUTURE

**Proposed:** 2026-12-17, after [the gate](2026-12-17-one-world-gate.md) stopped at the end of an
answer's transaction and found its value a turn on reading the search's answers as the search does.
Agreed the same day: the update is tried, and from a network already trained, the entropy arm's
learner at 4,000 updates, since it rests on the value head judging answers, which the head of a
network from nothing cannot. The design below was agreed whole the same day, the arm to run on the
CUDA machine after the attention arm; the step's form and the readings of the update's own numbers
were settled in the build (below).

**Last updated:** 2026-12-17 (agreed; built); 2026-12-19 (the dose read: p 1%)

The question: does an update that plays every answer of some of the learner's decisions on in the
duel's own world to a turn on, and moves each answer's score by the value read there, fix the
mistakes the lineage makes, and does it pay for its plays?

## What it rests on

- **A turn on, one world ranks the search's answers where no head chose them.** The gate's value a
  turn on read the search's answer above the first choice at 71.2% ± 1.2 of its 1,515 large
  mistakes, but its decisions were chosen by the value two turns on. Read again on 2026-12-17: the
  two searches that judged their answers by results alone, with no screen, kept the value at each
  horizon in every fresh world they played (`fresh_plays`). At their large mistakes (the search's
  answer judged 10 points or more ahead), the share of a decision's fresh worlds that rank the
  search's answer above the first choice, averaged over its decisions:
  - seed B at 16,000 updates (`analysis/gen-3/from-nothing/seed-2016/search/16000/network.json`,
    271 large mistakes on `quickdraw-plant`): 68.5% ± 2.1 a turn on, 69.8% two turns on, 71.5%
    three;
  - game-0104's champion at 960 updates (`analysis/network-search/value-960.json`, 241): 60.9% ±
    2.1, 62.7%, 65.6%.

  One world's lead a turn on keeps 0.46 of the judged lead in both (+11.35 points of +24.6; +9.75 of
  +21.3). A fresh world is one the search dealt; the update reads the duel's own, also one of the
  worlds the seat cannot tell apart.
- **The head judges early.** A turn on in the gate, the two arms at 2,000 updates read the search's
  answer above at 70.3% ± 2.2 and 72.2% ± 2.2 of their large mistakes, at 8,000 at 71.5% ± 2.4 and
  70.8% ± 2.5; false alarms 14.3% to 15.9%; the lead kept 0.35 to 0.48. The head of a network from
  nothing judges nothing. By 2,000 updates it judges as at 8,000.
- **The answers to move are rare.** At the 1,515 large mistakes the network gave the search's answer
  a chance under 0.1% at 13.3% of them, 0.1% to 1% at 19.2%, 1% to 5% at 24.0%, 5% to 20% at 27.0%,
  20% or more at 16.5%. A push weighted by an answer's chance barely moves the first half.
  - PPO's needs the answer drawn, then holds it to 1.2 times its chance an update.
  - Muesli's target fitted by KL, one of the two pushes the gate's design named, is weighted so too.
    Its gradient on an answer's score is the answer's chance times one less the ratio by which the
    target multiplies it. An answer at 0.1% whose odds the target multiplies by e is pushed by
    0.0017, against 1 for a step on its score.

  Only the other, NeuRD's step on the scores, moves a rare answer.
- **Not branch credit.** Branch credit ([2026-11-16](2026-10-23-credit-offline.md)) played one other
  answer at the network's first choice to the duel's end and took the result. Its branches ended
  apart from their trunks at 4.9%, and it gave a step less signal per decision played than the
  head's credit. Here every answer is read by the head a turn on, where one world ranks the
  search's answers as above.

## The update

- **The decisions branched.** The first decision of a transaction of a seat the learner plays and
  is trained on: each seat of a duel against itself, and the learner's against a past self. Only the
  four kinds the search judges are branched (the Main Phase's and the Battle Phase's commands, a
  chain window, a yes or no), with two answers or more. Each such decision is branched by a chance p
  (the dose, below).
- **The branches.**
  - Each answer offered is given in a copy of the duel as it stands, saved and restored in place as
    a network search plays its answers (`Episode::save`, `restore`); no world is dealt. Where more
    than 8 are offered, the first choice is given with seven others drawn uniformly from the rest.
  - The duel is played on, both seats answering as they do in it: the learner drawing from its
    chances, its opponent as itself or as the past self. Every answer meets the same draws.
  - The value is read at the seat's first decision of a later turn, the search's horizon of one
    turn: always the first decision of a transaction (1,189 of 1,189 such decisions in 150 searched
    duels), where the head is taught. Where the duel ends first, its result is read instead.
  - The duel then goes on by its own answer, as drawn. Nothing of a branch is trained on but those
    values. Every input is the seat's view, as in the duel; a branch plays the duel's own world, as
    the duel does.
  - The duels are kept in flight from one update to the next, as the recipe keeps them: where an
    update falls between a decision's plays, the later ones are answered by its weights.
- **The advantage.** An answer's lead in points over the first choice, the answer the network rates
  most likely there: 50 times the difference of their values. One world's sample of what the answer
  leads to.
- **The step.** Each answer's score is moved against the first choice's by its lead, clipped at 10
  points, the search's bar for a large mistake, and over ten: a lead of 10 points or more pushes
  the answer's score by 1 against the first choice, as far behind by -1, between in proportion,
  whatever the answer's chance. That is NeuRD's step, the one ACH's actor takes in expectation,
  here on every answer at once with no draw.
  - As a loss: minus the sum over the decision's answers of each one's clipped lead over ten times
    its score less the mean of the decision's legal answers' scores, the first choice's own lead
    being 0. It is added to the policy loss as a transaction's term (weight 1). A step down its
    gradient moves each answer's gap to the first choice by its push, an answer not played keeps
    its gap, and no push moves every score alike (`ygo_training/branches.py`,
    `tests/test_branches.py`).
  - Settled in the build: the pushes are on the scores measured from their mean. Pushed on each
    answer's gap to the first choice instead, the first choice's score takes the sum of every
    answer's push, and the gaps move by their own push plus that sum: pushes of +0.5 and -1 at one
    decision moved the first gap by 0 and the second by -1.5.
  - Settled in the build: no bound within an update. A bound would hold each gap to its value at
    play, and a duel in flight is answered by weights an update or more old. The recipe's update
    is one pass (PPO's epochs 1), so the gradient at the network as it stands is the step.
  - ACH's threshold as the dials took it (5) holds the floor: an answer whose score is already 5 or
    more under the first choice's now is not pushed lower. It holds one way only: at 13.3% of the
    large mistakes the network gave the search's answer a chance under 0.1%, which a hold both
    ways would leave where it is. What the network gives the answers under it is read beside.
  - PPO's update, the entropy bonus and the value head's teaching stay as they are.
- **The dose.** p is the largest of 1%, 2%, 4% and 8% at which the ring makes two thirds or more of
  the updates an hour the recipe makes without it, on the arm's card. That pace is read in the same
  trial at a share of 0: the control was made on another card (below), where it made 708 updates
  of its learner an hour from 4,000 to 8,000 (a run's update a median of 20.3 seconds). p is fixed
  from a trial of 100 updates at each share, 0 among them, before the arm, each from a start of its
  own, its pace taken over its runs' updates but the first five of each, which ready the card and
  the duels in flight (`experiments/commands/every-answer.sh` dose, `tools/every_answer.py pace`).
  - A branched decision plays some 55 decisions: 3.72 answers a decision and 14.7 decisions an
    answer a turn on, in the entropy arm's search at 8,000. A duel plays 147.
  - The control's runs barely waited for their turns (a median of 0.3 seconds a run's update), so
    the branches' play adds to the ring's time as it adds to a run's duels: 11.1 seconds of its 20.3
    on the development machine.
    Some 1,000 decisions branched a run's update would add about half its duels' play; p near 2%
    is expected.
  - **Read on the CUDA machine (2026-12-19): p is 1%.** At a share of 0 the ring made 884 updates
    of its learner an hour (a run's update 16.3 seconds), two thirds of it 589. At 1% it made 696,
    0.79 of it, branching 563 decisions an update and playing 25,062 decisions on from them, some
    45 a branched decision; at 2% 565, 0.64 of it, just under two thirds; at 4% 417 (0.47) and at
    8% 269 (0.30). Each share's pace was taken over 80 updates a run.

## The arms

- **The start** (agreed on 2026-12-17): the entropy arm's ring as it stood at 4,000 updates of its
  learner (`runs/gen-3/from-nothing/dials/entropy/seed-2016`, the learner's
  `r3/checkpoints/model-00999.pt`). It carries its network, Adam's moments, its schedule and the
  past selves it had kept. The recipe is gen 3's: the entropy bonus at 0.03, past selves drawing.
- **The arm, `branches`:** that ring with the update, to 8,000 updates of its learner, on the CUDA
  machine. The entropy arm's first 4,000 updates were made there at the policies' f6c347c and the
  engine's 0b056d1; the development machine went on from a copy of its four runs byte for byte,
  the pins moved to 9dde4bd and 9d96da8 (`train --new-pins`), which are still main's. The arm
  starts from the CUDA machine's own folders at 4,000 and moves the pins as the control did: from
  there both play at the same pins. Its start is those folders as they stood, its checkpoints
  linked, its past selves its own learner's from there (`tools/every_answer.py start`); it goes
  on as the ring goes on from any launch (`experiments/commands/every-answer.sh`, into
  `runs/gen-3/from-nothing/every-answer/branches/seed-2016`).
- **The control:** the entropy arm itself from 4,000 to 8,000, made on the development machine at
  the same pins, some 5.7 hours by its median update, its learner kept every 500 updates. It is
  measured at 4,000 and 8,000, and is to be measured at 5,000 and 6,000. Its play is compared with
  the arm's across the two cards as any two runs are, by the spread of one run against one; its
  pace is not compared: the pace without the update on the arm's card is the dose's share of 0.

## Before the arm

- **The branches played as a duel played again.** Each answer's play is the one a duel played again
  to the decision with the duel's answers, then on by the same draws, plays: its value read at the
  same decision, the same (`tests/test_branches.py`). A duel whose decision is branched plays as it
  would have, its digest, the rows its decisions are kept under and its observed seat's decisions
  the same (the same test, `crates/ygo-env/tests/pool.rs`). So too where a past self sits in the
  other seat: in each answer's play it draws by the branch's draws, and its draws in the duel are
  those it made without the branches. Proposed first against the gate
  (`analysis/gen-3/from-nothing/dials/one_world_gate.py`) from the same draws; the gate draws its
  own way, by its own code, and a duel played again is the stronger check of what the pool plays.
- **The step.** On a fixed batch, a step down the term's gradient moves each branched answer's gap
  to the first choice by its clipped lead over ten, whatever its chance, and the threshold holds;
  the loss an update descends holds the term at its weight over the minibatch's transactions
  (`tests/test_branches.py`).
- **No branches.** With p at 0 the update is the recipe's, and the pool's duels stay the bench's
  (`tests/test_environment.py`).
- **The pushes up and down, in a network.** On the development machine, the entropy arm's ring
  at 4,000 taken on 40 updates at a share of 2%, played twice from the same start and alike update
  for update: within the answers pushed up and within those pushed down, each with a baseline of
  its own, a gap moved 0.117 ± 0.013 and 0.100 ± 0.008 an update for each unit of its push, not
  told apart (0.017 ± 0.017). The pushes were alike in size (0.45 and 0.44 on average) and in
  number (31% and 32% of the pairs, 30% held at the floor). The pairs at the decisions not
  branched, read against the network's first choice of the moment, the greatest of its scores,
  rose 0.053 an update, as the branched pairs given no push did (0.061; held at the floor or with
  no lead); the pushed pairs' baselines were near nought (0.007 and 0.000). Read through nought
  from the others' move, the pushes up seemed to move a third as far as those down (0.058 against
  0.170): a baseline, not the pushes, told them apart.
- **The start's own search.** The entropy arm at 4,000 is searched by the agreed screen on
  `quickdraw-plant`'s 514 deals against batch seven held, its duels recorded, for the reading of its
  mistakes. A screened search of 8,000 took under an hour on the development machine.
- **The trial of the dose** (above).

## Readings (proposed, to be fixed before the arm runs)

1. **At play, at its first choice:** the arm less the control at 8,000 updates, pairing by pairing
   on the same deals, each suite alike, as [the past selves' arm](2026-12-15-past-selves-first-choice.md)
   was read. Its error is that of one run against one, its games' and the spread of runs together,
   some 0.75 points. It is marked as agreed on 2026-12-16:
   - over or under beyond twice the error (some 1.5 points);
   - between twice and three times it, confirmed by a second run of the arm.
   
   Over and confirmed, the update goes into gen 3's recipe, from a point decided then. Under, it
   stops. 5,000 and 6,000 are its course.
2. **The start's mistakes.** At the large mistakes of the start's search (its answer judged 10
   points or more ahead), each network is read decision by decision, the arm less the control, at
   5,000, 6,000 and 8,000:
   - the share at which its first choice is the search's answer;
   - the chance it gives that answer.

   Beside it, at the decisions the start's search kept, the share at which each changed its first
   choice: a change where none was found needed.
3. **Not told apart at play** (within twice the error):
   - Where the arm fixes the start's mistakes no more than the control (within twice their error),
     it stops.
   - Where it fixes more by three standard errors, the signal moves the mistakes but not the play at
     this dose. A stronger dose or a longer run is decided then.

Told beside, without a mark:

- the arm at 8,000 against the control at the update the recipe without it reaches on the arm's
  card in the arm's time, by the pace of the dose's share of 0 (the control's checkpoints every
  500);
- the drawn answers;
- how sure each is: the chain windows collapsed, the share of first choices at 0.999 or more;
- the update's own numbers: decisions branched an update, the mean clipped lead, and the share of
  branched decisions where an answer was read ahead of the first choice, by kind;
- the update's own numbers settled in the build (each update's, `branch_*` and `below_floor` in the
  arm's metrics):
  - the size of the term's gradient beside that of PPO's policy loss, at the first minibatch of an
    update that has a branched decision, and how alike their directions are. One world's lead
    lands on every answer read at once; whether more worlds a decision are needed is decided from
    it, each costing as much again;
  - the gaps of the branched answers to the first choice before each update and after it: the move
    for each unit of a push within the pushes up and within those down, each with a baseline of its
    own (`branch_moved_up_slope`, `branch_moved_down_slope`), beside the move of the gaps at as
    many first decisions of the same kinds not branched;
  - the chance the network gives the answers 5 or more under the first choice, at the first
    decisions of the kinds branched: in each update for the arm, and at the decisions the start's
    search kept for the arm and the control at 5,000, 6,000 and 8,000;
  - the approximate KL and the clip fraction of each update, the arm's against the control's. The
    recipe has no KL target, and its passes do not stop on one;
- updates an hour.

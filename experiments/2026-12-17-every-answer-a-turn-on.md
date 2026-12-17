# Every answer a turn on: an update from the value read there

**Status:** FUTURE

**Proposed:** 2026-12-17, after [the gate](2026-12-17-one-world-gate.md) stopped at the end of an
answer's transaction and found its value a turn on reading the search's answers as the search does.
Agreed the same day: the update is tried, and from a network already trained, the entropy arm's
learner at 4,000 updates, since it rests on the value head judging answers, which the head of a
network from nothing cannot. The rest is as below, to be agreed before it is built.

**Last updated:** 2026-12-17 (proposed)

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
- **The advantage.** An answer's lead in points over the first choice, the answer the network rates
  most likely there: 50 times the difference of their values. One world's sample of what the answer
  leads to.
- **The step.** Each answer's score is moved against the first choice's by its lead, clipped at 10
  points, the search's bar for a large mistake:
  - a lead of 10 points or more raises its odds against the first choice by e at most, in an
    update; as far behind lowers them as much; between, in proportion.
  - As a loss: half the squared distance of each answer's score less the first choice's from its
    value before the update plus its clipped lead over ten. It is summed over the decision's answers
    and added to the policy loss as a transaction's term.
  - At the network before the update, its gradient on each answer's score is that clipped lead
    over ten, whatever the answer's chance. That is NeuRD's step, the one ACH's actor takes in
    expectation, here on every answer at once with no draw and bounded within an update.
  - ACH's threshold as the dials took it (5) holds the floor: an answer whose score is already 5 or
    more under the first choice's is not pushed lower.
  - PPO's update, the entropy bonus and the value head's teaching stay as they are.
- **The dose.** p is the largest of 1%, 2%, 4% and 8% at which the ring makes two thirds or more of
  the control's updates an hour on the CUDA machine. The control made 708 updates of its learner an
  hour from 4,000 to 8,000 (a run's update a median of 20.3 seconds), so the floor is 472. p is
  fixed from a trial of 100 updates at each, before the arm.
  - A branched decision plays some 55 decisions: 3.72 answers a decision and 14.7 decisions an
    answer a turn on, in the entropy arm's search at 8,000. A duel plays 147.
  - The control's runs barely waited for their turns (a median of 0.3 seconds a run's update), so
    the branches' play adds to the ring's time as it adds to a run's duels: 11.1 seconds of its 20.3.
    Some 1,000 decisions branched a run's update would add about half its duels' play; p near 2%
    is expected.

## The arms

- **The start** (agreed on 2026-12-17): the entropy arm's ring as it stood at 4,000 updates of its
  learner (`runs/gen-3/from-nothing/dials/entropy/seed-2016`, the learner's
  `r3/checkpoints/model-00999.pt`). It carries its network, Adam's moments, its schedule and the
  past selves it had kept. The recipe is gen 3's: the entropy bonus at 0.03, past selves drawing.
- **The arm, `branches`:** that ring with the update, to 8,000 updates of its learner. It runs on
  the CUDA machine at the pins the entropy arm was made at, which are still main's (the policies at
  9dde4bd, the engine at 9d96da8).
- **The control:** the entropy arm itself from 4,000 to 8,000, made on the same card at the same
  pins, some 5.7 hours by its median update, its learner kept every 500 updates. It is measured at
  4,000 and 8,000, and is to be measured at 5,000 and 6,000.

## Before the arm

- **The branches against the gate.** At decisions of the searched duels of past selves, the pool's
  value for each answer equals the one `analysis/gen-3/from-nothing/dials/one_world_gate.py` plays,
  from the same draws.
- **The step.** On a fixed batch, the term's gradient on each branched answer's score at the network
  before the update is its clipped lead over ten: an answer at 0.1% moves as one at 50%. The
  threshold holds.
- **No branches.** With p at 0 the update is the recipe's, and the pool's duels stay the bench's
  (`tests/test_environment.py`).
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

- the arm at 8,000 against the control at the update the arm's card time reaches (the control's
  checkpoints every 500);
- the drawn answers;
- how sure each is: the chain windows collapsed, the share of first choices at 0.999 or more;
- the update's own numbers: decisions branched an update, the mean clipped lead, and the share of
  branched decisions where an answer was read ahead of the first choice, by kind;
- updates an hour.

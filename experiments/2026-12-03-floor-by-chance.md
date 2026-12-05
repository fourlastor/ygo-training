# A floor on the network's confidence, its losers counted by their chance

**Status:** FUTURE

**Proposed:** 2026-12-03, as the redesign that the withdrawn
[A floor on the network's confidence](2026-11-30-confidence-floor.md) left as its next step,
on the rule that [Training past the doubling](2026-12-01-fresh-agent.md) set for it. Read
beside KataGo's methods the same day. Agreed the same day, before it runs, its reading fixed
below. It is built first. Its place beside the rounds of champions, which are needed either
way, is agreed once it is built: agreed on 2026-12-04, its check first, its arms after the
champions (Where and when).

**Last updated:** 2026-12-05 (built; its check first and its arms after the champions, agreed
on 2026-12-04; the larger entropy bonus read beside it on 2026-12-04: a cost; its check of
stability read the same day: it passes; what its arms tell by the kind of decision, added on
2026-12-05 before they run)

The questions:
- Over a doubling of a champion's training, does trying the answers the network is sure
  against buy more of its gain than the recipe does? A forced answer that wins is learned
  from at full weight. One that loses is learned from by the chance the network gave it.
- Does the floor so built stay stable, where the first one sank and blew up?

## Why

- **The question of the first floor stands.** The network search finds about nine points a
  game of better play for `game-0104`'s champion, as much at 15,360 updates as at 960
  ([A search with the network as its judge](2026-11-29-network-search.md)).
  - Four fifths of it lies behind answers the network gives under 5%.
  - The recipe moves an answer in proportion to its chance, so those answers are seldom
    tried and slowly learned.
- **The first floor kept every forced answer at full weight, its losers too.**
  - A losing answer was pushed down at the same rate however unlikely it became, since the
    floor forced it as often.
  - Its chances sank, the ratios of stale answers grew by powers of ten, and single updates
    blew up (its record, the section on its withdrawal).
- **The fresh agent's repair cost points.** It never pushed a losing forced answer under the
  floor's share, and lifted the winners.
  - It was stable, but it flattened the policy: an entropy of 0.55 and 0.78 at 3% and 10%,
    against the control's 0.30.
  - It cost −0.57 to −0.90 points at 3% and −1.60 to −2.40 at 10% against the control, at
    every length it was measured to 2,880 updates.
- **KataGo meets neither problem, by its learning rule.**
  - Its floor is in its search. The root's prior is noised, and every child the noise
    reaches gets a minimum of visits ("forced playouts").
  - The network learns from the visit counts with those forced visits taken out again,
    unless the search found the move good ("policy target pruning", Wu 2019,
    https://arxiv.org/abs/1902.10565).
  - So a move tried by force that proves bad is pushed down only as far as the network
    still gives it, a push that fades to nothing. One that proves good is pushed up
    whatever the network thought of it.
  - Its methods page shapes the noise toward moves above the mass of bad ones
    (https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md). The floor
    already does that: it draws among the second to sixth likeliest answers.
- **This floor takes KataGo's rule.** A forced answer that wins counts in full. One that
  loses counts by the chance the network gave it over the chance it was played with.
  - By reckoning: let a duel's result be 0 or 1 and the head's estimate 0.45. Then an
    answer that wins 40 to 44% of its duels settles near 0.7 to 0.9 times the chance it is
    forced with.
  - Under the fresh agent's repair the same answer rose to 4 to 24 times that chance. That
    fits the flattening it measured.
- **One difference no rule removes.** KataGo judges a forced move by a search of many
  playouts. Here a forced answer is judged by its duel's result, of which the head
  predicts some 43%.

## Design

- **The champions, start, control and seed arm** are the step fork's, as the first floor's
  were ([A champion's step, forked from 960](2026-11-29-step-fork.md)).
  - The six champions are `game-0453`, `game-0180`, `game-0204`, `game-0136`, `game-0349`
    and `game-0225`. Each continues from its 960th update, checkpoint and optimizer's state,
    to 1,920.
  - Every other setting is the recipe's, its training seed the control's (2012).
  - The control gained +1.44 ± 0.19 points over its champions at 960 (its doubling). The
    seed arm landed +0.13 ± 0.18 from it, so six decks tell some 0.35 to 0.4 points.
- **The floor draws as the first one did.**
  - It covers the learner's decisions the search searches: a Main or Battle Phase command,
    a chain window, or a yes-or-no question.
  - Each is the first decision of its transaction and has at least two distinct answers.
  - There, with chance ε, the answer is drawn uniformly from the network's second to sixth
    likeliest distinct answers. Otherwise it is drawn as now.
  - The held seat is untouched. The coin and the draw come from the decision's own seed.
- **How a forced answer is learned from.** Its transaction enters the update as any drawn
  one does, with its ratio taken at the chance the drawing network gave the answer.
  - Where its advantage is zero or more, nothing else changes: full weight.
  - Where its advantage is under zero, its term is weighted by `p / m`, at most 1:
    - `p` is the chance the network gave the answer;
    - `m = (1 − ε) p + ε / k` is the chance it was played with;
    - `k` is the number of distinct answers the floor drew among.
  - That term's push is also capped: for a forced transaction with a negative advantage,
    the clipped objective is bounded by three times the advantage, a dual clip (Ye et al.
    2020, https://arxiv.org/abs/1912.09729).
  - Every other transaction is the recipe's, unchanged.
- **A run stops on a number gone wrong.**
  - It stops with an error, before the optimizer's step or any checkpoint, when a loss is
    not finite.
  - The rollouts stop the same way when a score the network draws from is not finite.
    The draw itself takes the first answer of such a decision. Where a run already stopped
    is told under Built.
  - These stops apply to every run. They change nothing in a run whose numbers are finite.
- **The arms.** ε = 0.01 and ε = 0.03, as agreed for the first floor.
  - At `game-0104`'s 61 searched decisions a game at 960 updates, that is about 0.6 and
    1.8 forced answers a duel.
- **Beside a larger entropy bonus.** Two arms of a larger bonus against the same control
  were agreed on 2026-12-03, to run before this
  ([A larger entropy bonus for a champion](2026-12-03-entropy-bonus.md)). Read beside them,
  the floor's forcing is told apart from exploration in general.
  - They were read on 2026-12-04: a cost. A bonus of 0.05 lost −1.27 ± 0.21 points against
    the control; 0.03 flattened the policy (an entropy of 0.58 against 0.34) and gained
    nothing (−0.00 ± 0.19). So a gain of the floor's would be its forcing's, not a flatter
    policy's.
- **A check of stability before the arms.**
  - `game-0104`'s champion continues from its 960th update for 300 updates, at ε = 0.03
    and at ε = 0.10. There the first floor blew up within 260 to 290 updates at 0.03.
  - It passes when, in both runs, three things hold:
    - no loss is ever non-finite;
    - no update's KL exceeds 0.1;
    - the median KL of updates 201 to 300 is at most twice that of updates 1 to 100.
  - That run's own updates without a floor held a KL of about 0.002.
  - If it fails, the arms do not run, and the record says why.
- **Measured** as the step fork's arms were:
  - by the mean of the last six checkpoints at 1,920, 60 apart;
  - on the deck's suite against batch seven at its first choice, on the champion's own
    deals;
  - against the decks met each cluster alike, paired by opponent (`tools/step_fork.py
    report`).

  The single checkpoint at 1,440 is measured too.

## What is told (fixed before it runs)

For each arm, deck by deck and the six pooled:
- its gain over batch seven, and over its champion at 960, which is its doubling;
- its lead over the control, paired by opponent on the same deals, and that lead as a share of
  the control's doubling;
- its lead at the single checkpoint of 1,440;
- its forced answers a duel and the share of them that lost, the mean weight the losers were
  given, and how often the dual clip bound;
- the mean chance the network gives the answers it is forced to play, over the updates: does
  it settle?
- the entropy of its duels and the KL of its updates, beside the control's, and its training
  duels won;
- its chain windows, as the entropy arms' were read (added on 2026-12-04, before it runs):
  how many a duel the learner had more than one answer at, the share of them it activated at,
  and the mean chance of the passes it played;
- by the kind of decision the floor covers: a Main Phase command, a Battle Phase command, a
  chain window and a yes-or-no question (added on 2026-12-05, before it runs). The check of
  stability showed the floor at 0.03 activating at chain windows as the costly bonus of 0.05
  did, and these tell where a floor's forcing moves the network. For each kind:
  - how many of them a duel the learner had more than one answer at, and the entropy of the
    network's chances at them, over its first and its last hundred updates;
  - for a floor:
    - its forced answers of that kind a duel;
    - the share of them under zero, and the mean weight of those;
    - the mean advantage of a forced answer, before and after the losers are weighted. Over
      zero after means that the update raises the forced answers of that kind on balance;
    - the network's chance of them over the first and the second half of the updates;
  - at chain windows, the share the network activated at by its own draw, the forced
    answers left out.

  The control's and the seed's runs were made before these were counted. Of theirs, only the
  chain windows are told, as above.

For the check of stability, the same of its two runs, beside the first floor's and
`game-0104`'s own run.

## What it decides (fixed before it runs)

As the first floor's rules, unchanged:
- **Into the recipe, and worth the slope's test.** An arm is over the control at 1,920 by
  a point or more and by two standard errors, the six decks pooled. Of the two arms, the
  one that leads most. Whether its lead grows over the next doubling, to 3,840 beside the
  control, is a test of its own, agreed before it runs.
- **Not the lever.** Both arms are within half a point of the control.
- **A cost.** An arm is under the control by a point and by two standard errors.
- **Not decided.** None of these.

## Where and when

- The check of stability: on the development machine's card, the two runs at once, about
  an hour.
- The arms: six runs at once on the CUDA machine, in parts of no more than three hours,
  some five and a half hours an arm, then their measures. The development machine at six
  at once does the same work some 1.25 times as fast.
- The order beside the other work of either machine, agreed on 2026-12-04 once it was built:
  - the check first, a task of the development machine's queue ahead of its lots of
    champions, its two runs at once (`AT_ONCE=1` each, so that neither starts an MPS
    server), then its report;
  - the arms once every deck of the pool has its champion, on the development machine's card
    while the CUDA machine distils every deck, with gen 3's other tests (agreed for them on
    2026-12-03).

## Built (2026-12-04)

- **The weight.** `ygo_training/floor.py` keeps each forced answer with the chance the
  network gave it, `p`, and the weight of its transaction where its advantage is under zero,
  `p / m` at most 1 (`floor.weight`), `k` the number of distinct answers the floor drew
  among. Both drawing sites of `ygo_training/pool.py` keep the two on the forced decision's
  step.
- **The loss.** In `ygo_training/ppo.py` (`joint_ppo_loss_components`), a forced transaction
  whose advantage is under zero has its clipped objective bounded by three times its
  advantage (`DUAL_CLIP`), and that term weighted. `ygo_training/optimization.py` tells the
  loss which transactions were forced and their weights. Every other term, and every run
  without a floor, is worked out as before.
- **The stops.** Both apply to every run and change nothing in a run whose numbers are
  finite.
  - **The update** stops at its end, not before the optimizer's step as the design had it,
    when a loss or the gradient's norm is not finite. That is before its checkpoint is kept
    and before the network plays again, so a run that stops keeps nothing of that update.
    - An update makes some 89 optimizer steps. Reading the loss at each would be a wait for
      the card at each.
    - Read with the numbers the update reads at its end already, the stop costs nothing.
    - The imitation update reads its losses at each step already, and stops before the step.
  - **The rollouts.** The design held that a non-finite score draws the first answer and the
    run goes on.
    - In the learner's rollouts a run already stopped, with an error, wherever PyTorch checks
      a distribution's arguments, as it does unless Python is told to optimize.
    - An explicit check now stops it either way, before an answer drawn from such scores is
      played.
- **Metrics.**
  - `gradient_norm`: the norm of the gradient before it is clipped, in every run now, since
    the stop reads it.
  - With a floor:
    - `floor_forced`: the answers forced in the rollouts;
    - `floor_trained`: the forced transactions trained on;
    - `floor_lost`: of them, those under zero;
    - `floor_weight`: the losers' mean weight;
    - `floor_dual_clipped`: the losers whose term the dual clip held;
    - `floor_chance`: the network's mean chance of the answers forced.
- **By the kind of decision** (2026-12-05, as What is told asks since that day). Each
  update tells of the transactions trained on by the kind of their first decision, where it
  is one the floor covers (`idle`, `battle`, `chain` and `yes_no`, `optimization.DECISION_KINDS`):
  - in every run, `kind_NAME_decisions`, how many, and `kind_NAME_entropy`, the mean entropy
    of the network's chances at those first decisions over the update's steps
    (`optimization.kind_entropy`: summed on the card and read with the update's other
    numbers, nothing more waited for);
  - with a floor, of the forced transactions of each kind (`decision_kind_metrics`):
    - `floor_NAME_trained`, `floor_NAME_lost` and `floor_NAME_weight_sum`;
    - `floor_NAME_advantage`, their advantages summed;
    - `floor_NAME_push`, the same with the losers' weighted as the loss weighs them;
    - `floor_NAME_chance_sum`, the network's chances of their answers summed;
    - `floor_chain_activations`, the forced answers at chain windows that were activations.

  The report tells them by arm (`tools/confidence_floor.py`, `kinds_told`), the control's and
  the seed's runs having none.

  Tried on the development machine's processor with the step fork's smoke control, two
  updates of 8 duels from `game-0104`'s 960th update:
  - without a floor, every number of both updates came out the same before the change and
    after it, the rollouts' fingerprints, the entropy and the losses among them;
  - at ε = 0.03, each update's forced transactions, losers and weights by kind added up to its
    totals.
- **The command.** `experiments/commands/step-fork.sh` runs:
  - the arms, `ARM=chance1` and `ARM=chance3` (the first floor's names, `floor1` and
    `floor3`, stay its runs');
  - the check, `ARM=check3` and `ARM=check10`, 300 updates from 960 with nothing measured,
    on `data/deck-clusters/floor-check.json` (the step fork's clusters with `game-0104` the
    one deck tested). It starts from `game-0104`'s 960th checkpoint, taken from the run that
    continued it to 15,360 updates (`runs/cluster-champions/game-0104-clusters`);
  - the reports, `ARM=chance-report` and `ARM=check-report`.
- **The report.** `tools/confidence_floor.py report` tells, beside what it told before:
  - for every arm, the KL of its updates and its chain windows;
  - for a floor, its forced transactions: the share under zero, their mean weight, the share
    the dual clip held, and the network's chance of the answers forced over the first and
    second half of the updates.

  `tools/confidence_floor.py stability` reads the check by its rules, beside `game-0104`'s
  own run over the same updates. That run, from 960 to 1,260 updates: a KL of at most
  0.0026, its median 0.0021 over updates 1 to 100 and over 201 to 300.
- **Tested** (`tests/test_floor.py`):
  - a loser's weight is `p / m`, at most 1;
  - a forced transaction that wins is learned from as the recipe learns from it;
  - one that loses is weighted and bounded by the dual clip, and a transaction not forced
    keeps the recipe's term;
  - a loss gone non-finite stops the update before its checkpoint;
  - a score gone non-finite stops the draw, PyTorch's check of arguments off as well;
  - through the pool, each forced step keeps the chance the network gave it and a weight
    over 0 and at most 1, one for each answer the floor forced.
- **Tried** on the development machine's processor: the step fork's smoke control, two
  updates of 8 duels from `game-0104`'s 960th update.
  - Before and after the change, the rollouts' fingerprints, the entropy and the losses of
    both updates came out the same to the last digit. Off, the floor plays and trains as
    before.
  - At ε = 0.03 the floor's metrics were told, and nothing failed.

## The check of stability (read on 2026-12-04)

`game-0104`'s champion from its 960th update, 300 updates at each ε, beside its own run over
the same updates, read by `tools/confidence_floor.py stability`
(`analysis/step-fork/check-report.txt`; its duels told by the hundred since 97cb58ae, as this
record asks). **It passes: the arms may run,** in their place after the champions.

| | ε = 0.03 | ε = 0.10 | its own run, no floor |
|---|---|---|---|
| Every loss finite | yes | yes | yes |
| The most KL of an update | 0.0175 (the 4th) | 0.0777 (the 5th) | 0.0026 (the 43rd) |
| Median KL, updates 1 to 100 and 201 to 300 | 0.0026, 0.0021 | 0.0031, 0.0022 | 0.0021, 0.0021 |
| Entropy of its duels, by the hundred | 0.511, 0.640, 0.640 | 0.700, 0.915, 0.916 | 0.279, 0.271, 0.279 |
| Training duels won, by the hundred | 30.9%, 29.8%, 30.6% | 22.2%, 20.1%, 20.8% | 37.0%, 37.2%, 37.8% |
| Chain windows with something to activate, a duel | 12.7, 9.5, 9.4 | 7.4, 5.3, 5.3 | 24.4, 27.2, 27.2 |
| Of them, answered by an activation | 15.1%, 20.9%, 21.5% | 27.0%, 38.3%, 38.8% | 6.9%, 6.3%, 6.2% |
| Mean chance of a pass played | 0.951, 0.904, 0.902 | 0.892, 0.757, 0.754 | 0.987, 0.989, 0.988 |
| Answers forced a duel | 1.40 | 4.03 | |
| Of the forced transactions trained on, under zero | 60.8% | 63.7% | |
| Their mean weight, and the share the dual clip held | 0.539, 0.5% | 0.582, 0.6% | |
| The network's chance of a forced answer, by the hundred | 0.070, 0.095, 0.099 | 0.101, 0.146, 0.147 | |

- **Stable where the first floor was not.** At ε = 0.03 the first floor's entropy sank from
  0.31 to 0.095 in 300 updates, and its KL reached 0.15, with single updates of 119 and
  7.6e5. Here the median KL is the own run's by the last hundred, and the network's chance
  of a forced answer settles: it rose 0.025 and 0.045 in the second hundred, 0.004 and 0.001
  in the third.
- **Flatter, and it acts sooner.** The entropy settles at 2.3 and 3.3 times the own run's.
  At chain windows the network activates at three and six times the own run's rate and
  meets a third and a fifth as many windows with something to activate: its responses are
  spent sooner. Its training duels won fall by 6.1 and 14.8 points in the first hundred,
  by 7.2 and 17.0 in the third.
- **Beside the entropy arms** (six decks, [their record](2026-12-03-entropy-bonus.md)). At
  chain windows the floor at 0.03 on `game-0104` acts as the bonus of 0.05 did, which cost
  −1.27 ± 0.21 points: activations at 21.5% against its own run's 6.2% (0.05: 20.8% against
  the control's 8.9%), windows down to a third (0.05: half), passes played at a chance of
  0.90 (0.05: 0.91). Its entropy, 0.64, lies between the 0.03 bonus's 0.58, which cost
  nothing, and the 0.05's 0.79.
- Whether that costs is the arms' to tell, by their rules unchanged. This is one deck over
  300 updates.

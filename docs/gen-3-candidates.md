# Gen 3: what to test over gen 2

Gen 3 is the next generation. Each deck's champion is continued from its gen 2 champion,
and a student is distilled from them (the index's [Names](../EXPERIMENT_LOG.md#names)).

This list holds the changes worth testing for gen 3: what is known of each so far, and
where it would be read. Nothing here is agreed to run. Each change gets a record of its
own, with its design and readings fixed before it runs. The list was begun on 2026-12-03.

Most of the changes can be read at the pool's scale in one of two places.

- **The record of the 256 champions' duels** (`runs/distill-record-256`; see the section
  on the 256 teachers in [the active record](../experiments/2026-11-17-champions-distilled.md)).
  - Students taught from it meet the same duels, so two students differ by their own
    change and not by their duels' luck.
  - A student of another shape reads the same record.
  - It replays only at its pins. A change to the input, the engine or the pilots needs a
    record of its own.
- **The step fork's design** ([A champion's step, forked from 960](../experiments/2026-11-29-step-fork.md)).
  - Six of the eighth round's champions, each continued from 960 updates to 1,920.
  - Each arm is read against one control, paired by opponent on the same deals.
  - It tells apart some 0.4 points.

## The student

1. **Cards that attend to each other.**
   - **What was tried.** The board as its cards (`individual-tokens`) lets each answer
     read the cards once, through a single attention. The cards never attend to each
     other, and each answer is scored alone.
   - **What it gave:**
     - +1.1 ± 0.4 points to a copy ([2026-10-08](../experiments/2026-10-08-value-head-and-board.md)).
     - Under PPO from scratch ([2026-11-09](../experiments/2026-11-09-network-screen.md)),
       head to head against the pooled board: 58.4% ± 0.4% for Cyber and 53.7% ± 0.4%
       for Blackwing. For Cyber after twice the training, 52.5% ± 0.5%.
     - At fourteen decks from scratch, 49.85% ± 0.14%
       ([2026-11-12](../experiments/2026-11-12-fourteen-tokens.md)).
     - So it led early and for single decks, and not at fourteen decks.
   - **Not yet tried:**
     - Cards attending to each other over a few layers, and answers attending to each
       other. ygo-agent's network does this: two layers over up to 160 cards, one over
       the answers. Ataraxos's networks (arXiv 2511.07312) are transformers whose moves
       are scored as products of queries and keys.
     - A network that learns hundreds of decks, where room is likeliest to bind.
   - **Read** as a student taught from the record, beside `16m-record`.
2. **Width.**
   - `16m` kept 0.79 of the 256 champions' gains at 4,096 updates.
   - The record's students, 16M and 37M on the same duels, tell whether a larger network
     keeps more (the active record).
   - That reading belongs to gen 2. It is listed here because gen 3's student starts from
     its answer.
3. **A belief head.**
   - **What.** A head beside the policy that predicts the other player's hidden cards,
     its hand and its face-down cards, from the seat's view. It trains with the policy
     and is never read at play.
   - **Its agreement.** The hidden cards would be the targets of a loss, never input.
     That is a use of hidden information beside the one agreed on 2026-10-22, a critic
     in training only. It needs its own agreement.
   - **For:**
     - In the fresh agent's match, the network's mistakes included errors on hidden
       cards ([2026-12-01](../experiments/2026-12-01-fresh-agent.md)).
     - Ataraxos predicts the other player's hidden pieces from what the player knows.
       There, though, it is a separate network, trained after the policy, which deals
       the worlds its search plays.
   - **Against:** heads beside the policy have not paid here.
     - A head of how cards work: +0.3 ± 0.2 ([2026-09-08](../experiments/2026-09-08-engine-transition-prediction.md)).
     - A critic that sees the hidden cards: +0.1 ± 0.2 ([2026-10-22](../experiments/2026-10-22-privileged-critic.md)).
   - **Read** as a student taught from the record. Its targets come from the duel, as the
     sighted critic's view does (`whole`).
4. **What the other player has shown.**
   - A seat is not shown a card it has seen at 23.2% ± 0.7% of its decisions: 18.0% for
     a card in the other player's hand, 7.0% for a card face down on the field
     ([2026-11-10](../experiments/2026-11-10-learning-review.md)).
   - The policies' projection forgets a public card at a hand shuffle. The view hides a
     face-down card the seat saw. A person keeps both.
   - This changes the input: a commit in `native/ygo-model-input` and in the projection.
     So it cannot use the record. It is read on students taught on-policy, or on a
     record of its own.

## The champions

5. **Exploiters among a champion's opponents.**
   - An exploiter of one pairing found a hole in every pairing read: +10.40 ± 0.29 points
     over batch seven ([2026-11-27](../experiments/2026-11-27-exploiters-outside-the-mirror.md)).
   - Against a champion trained sixteen times as long, +9.82 ± 0.29; against the same run
     at 960 updates, +7.35 ± 0.28 ([2026-12-01](../experiments/2026-12-01-longer-champion-exploiters.md)).
     Longer training does not close the holes.
   - Agreed on 2026-12-01 as a change for gen 3, not gen 2.
   - Exploiters by pairing grow as the square of the decks. Which exploiters, and how
     many, is the design's question.
6. **Exploring what the network is sure against.**
   - The network search found four fifths of its gain behind answers the network gives
     under 5% ([2026-11-29](../experiments/2026-11-29-network-search.md)). Two forms:
   - **A floor, its losers counted by their chance.** Designed and waiting to be agreed
     ([its record](../experiments/2026-12-03-floor-by-chance.md)).
   - **A larger entropy bonus.**
     - Ours has been 0.01 since September. It was lowered once, to 0.001, with no effect
       ([2026-09-28](../experiments/2026-09-28-value-head-warmup.md)), and never raised.
     - A study of PPO on Big 2 (arXiv 2605.28863) normalizes its advantages within an
       update, as we do. There 0.05 beat both none and 0.10. Without a bonus its policy
       grew overconfident.
     - That study had one seed, a laptop's budget and four passes an update.
     - It is a flag (`--entropy-coefficient`), with nothing to build. Read on the step
       fork's design beside the floor's arms, against the same control, it tells the
       floor's forcing from exploration in general.
     - Agreed on 2026-12-03, at 0.03 and 0.05, to run before the floor
       ([its record](../experiments/2026-12-03-entropy-bonus.md)).
   - Gen 3's champions take whichever pays.
7. **Training on the decisions with the largest advantages.**
   - **What Ataraxos does.** It trains only on the quarter of its moves with the largest
     advantages, each over 0.01. It took this from a study of self-driving that did the
     same: *Robust autonomy emerges from self-play* (Cusumano-Towner et al.).
   - **What it reports.** The filter cut an iteration's time 2.5 times. It also raised
     how much the network learned a game and where it ended. Ataraxos calls that a
     phenomenon to investigate.
   - **Ours** trains on every decision, and the learner's pass is a large share of an
     update. The review of the champions' growth (2026-11-29) leaned to many small lessons
     under the duels' luck as what slows them.
   - **The λ.** Ataraxos's advantages use λ 0.5 and its outcomes 0.8; ours use 0.95 for
     both. Over some twenty transactions, a large advantage may be more the duel's luck
     than the decision's. So an arm may need the shorter λ for the filter alone.
   - **Read** on the step fork's design.
8. **The opponent.**
   - Left open on 2026-11-27: batch seven held, as in gen 2, or the gen 2 student.
   - A stronger held opponent was not told apart: −0.21 ± 0.13
     ([2026-11-27](../experiments/2026-11-27-stronger-opponent.md)).
   - Decided with gen 3's design.

## The distillation

9. **Surprise and a softened target.**
   - Designed and waiting to be agreed
     ([its record](../experiments/2026-12-03-distillation-surprise-soft.md)).
   - Read on the record against `16m-record`.
10. **The ring.**
    - Several runs of one recipe act as one learner, taking turns at the pass (the fresh
      agent's `Ring`, [2026-12-01](../experiments/2026-12-01-fresh-agent.md)).
    - A 16-teacher 7M student ran 512 updates in 39.5 minutes against some 84 for one
      run. At as many updates it was not told apart from that run: −0.03 ± 0.08.
    - A speed lever, not a strength one.
    - It is to be timed on the 16M and 37M students after the record's students, as
      agreed on 2026-12-01.
11. **PPO after the distillation, the teachers held.**
    - **What.** Suggested on 2026-12-03, after Distral (Teh et al., 2017). The student goes
      on from its distillation with PPO's policy term on, every decision still held to its
      network: a taught deck's seat to its champion, the rest to the start. PPO's term moves
      it toward what wins; the hold keeps it near the teachers, and so keeps out most of
      PPO's noise.
    - **Never run.** Every student so far, of 16, 64, 128 and 256 teachers, was distilled
      with the policy term off; the 0.84 of the 128's `wide` is distillation alone. This
      run was the active record's first design, fixed on 2026-11-17 and set aside the
      same day for distillation alone, as the run to make once distillation kept the gains.
    - **Nothing to build.** It is `experiments/commands/champions-distilled.sh` with
      `POLICY_LOSS_WEIGHT=1` (`--policy-loss-weight`; the teachers and the start held by
      `--distill-teachers` and `--distill-reference` at `--distill-weight 1`). The batches
      brought in their new decks the same way, the policy term on and the old decks held
      to a frozen network.
    - **Self-play over the pool**, preferred on 2026-12-03.
      - The distillation's duels are already self-play: the student sits in both seats, and
        both seats learn.
      - The choice is which decks take the learner's seat. The students took the champions'
        decks alone (`LEARNER=taught`). With `LEARNER=all`, every deck not held out takes
        it, the champions' decks at four times another deck's share, and the decks without
        a champion are trained under the hold to the start, as the batches' old decks were.
    - **For:**
      - Gen 1's copy, then PPO: 7.6 ± 0.1 points over the copy on the pairings
        ([2026-10-28](../experiments/2026-10-28-seventy-one-champions.md)). That took
        20,160 updates, though. It began from a copy of recordings, and nothing was held
        to the champions.
      - The student is short of room, and a reward can spend room where an imitation
        cannot. At 128 decks, the same network twice as wide kept 0.84 of the gains
        against 0.69; at 256, `16m` keeps 0.79 (the active record).
    - **The nearest run so far.** Batch four went on with PPO, mostly on its new decks,
      the seventy-one held to `seventy-one-champions` in their duels with each other
      ([the expanded pool](../experiments/2026-11-02-expanded-pool.md)).
      - Their mirrors rose from 1.6 points under it to 0.9 under. The divergence from it
        barely moved, from 0.060 to 0.056.
      - No arm without the hold ran beside it, so what the hold did is not known.
    - **Against:** each deck gets little PPO of its own, so the run is not short.
      - At 2,048 updates of 520 duels, a champion's deck takes the learner's seat in some
        3,300 duels.
      - A champion reaches 0.45 of its gain at 960 updates after 120 updates, some 62,000
        duels.
      - So a gain would come from where the student spends its room, not from PPO
        learning a deck anew.
    - **Read** as a continuation of gen 2's kept student.
      - **Its control** is the same continuation with the policy term off. `16m` still rose
        +0.44 ± 0.02 points from 2,048 updates to 4,096, so more distillation alone gains
        too.
      - **Its duels** are its own, with the teachers live: the record holds the recorded
        student's answers, and PPO's term needs the student's own.
      - **Measured** on the students' measure, paired by deal. Beside it, the run head to
        head against its control on the pool's pairings: the measure plays against batch
        seven, and self-play teaches the student to beat itself.
      - To be agreed before it runs: the hold's weight and the length.

## Beyond the decks and pairings trained on

12. **Card descriptions at the pool's scale.**
    - Format 16 places a vector of each card's text beside its identity, and hides
      identities for a share of the cards in training.
    - At thirteen decks it was not told apart on the decks outside training: +0.5 ± 0.5
      ([2026-10-17](../experiments/2026-10-17-card-descriptions.md)).
    - A card never trained on costs some 2.1 points a main-deck copy
      ([2026-10-19](../experiments/2026-10-19-darker-than-black.md)), and persons bring
      decks outside the pool.
    - It changes no array of the input. So it is read as a student taught from the
      record, on the decks held out.
13. **The weaker pairings.**
    - A network trained on fewer decks is stronger on their pairings. `fourteen-decks`
      won 52.0% ± 0.4% against `seventy-one-champions` on its decks' pairings
      ([the expanded pool](../experiments/2026-11-02-expanded-pool.md)). The network
      learns decks and cards more than pairings.
    - Duels aimed at a deck's weaker pairings, or narrow specialists distilled in, were
      discussed on 2026-11-07. Nothing is designed.
    - The exploiters (5) are one form of it.

## An extension of a generation, not a priority

- **A search at play.**
  - Ataraxos's form (arXiv 2511.07312): the other player's hidden cards dealt by a belief
    network, the network playing both seats in each world dealt, and one step toward what
    the search finds, held near the network. It needs nothing the seat does not see.
  - The network search, dealt from the opponent's real list and played out by the
    opponent's own network, found about nine points a game
    ([2026-11-29](../experiments/2026-11-29-network-search.md)).
  - Decided on 2026-12-03: an extension of a generation, not a priority. It would make a
    much stronger opponent, which has its worth, but not a stronger network, and a
    stronger network is the goal.

## Settled: not to test again without a new reason

- **Champions twice as wide:** +0.24 ± 0.22 points at 960 updates, at 1.7 times the
  card's time ([2026-11-25](../experiments/2026-11-25-wide-champions.md)).
- **A stronger held opponent for a champion:** −0.21 ± 0.13
  ([2026-11-27](../experiments/2026-11-27-stronger-opponent.md)).
- **The champions' step** ([2026-11-29](../experiments/2026-11-29-step-fork.md)):
  - a second seed, +0.13;
  - minibatches of 128, +0.04;
  - a drop to 3e-5 at 1,440 updates, +0.04;
  - 3e-5 throughout, −0.45 ± 0.18.
- **PPO's other settings:**
  - small updates, minibatch and clip, UPGO
    ([2026-10-16](../experiments/2026-10-16-training-differences.md));
  - λ 0.8, clip 0.4, 3e-4 and three passes in the fresh agent's runs
    ([2026-12-01](../experiments/2026-12-01-fresh-agent.md)).
- **A critic that sees the hidden cards:** +0.1 ± 0.2
  ([2026-10-22](../experiments/2026-10-22-privileged-critic.md)).
- **The search as a teacher:** not one, by its gate
  ([2026-11-30](../experiments/2026-11-30-search-teacher-gate.md)).

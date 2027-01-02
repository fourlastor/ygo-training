# Gen 3: what to test over gen 2

Gen 3 is the next generation (the index's [Names](../EXPERIMENT_LOG.md#names)). It starts
from nothing, not from gen 2, as agreed on 2026-12-11 (27), and the run from nothing begins
it ([its record](../experiments/2026-12-11-from-nothing-tournament-lists.md)): batch seven's
7M network, its shape and input unchanged.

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

A run from nothing on gen 3's recipe, read against the entropy arm one run against one, tells
apart some 1.5 points each suite alike. Two runs of one recipe from one start, apart only by the
cards they ran on, stood as far apart as seeds A and B, and its error carries that spread beside
its games' (agreed on 2026-12-16,
[past selves at their first choice](../experiments/2026-12-15-past-selves-first-choice.md)). A
smaller effect needs runs of more seeds.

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
   - **Bound to thinking inside the network (14),** noted on 2026-12-06. The tokens tried
     were read once by each answer alone, in a network that answers in one pass, and an
     answer already carries its own cards. A network that reasons over a board needs its
     cards apart, to be read again at each pass; a mean cannot be asked which card. Not
     told apart on results pooled over every decision, most of them easy, does not say
     how either does in the few that need a line worked out.
   - **What a fair test needs,** from a review of the network's shape on 2026-12-07. The
     tokens tried attend to the cards on the field alone, not the hands or the
     Graveyards, in one layer with one head and no normalization, and the state and the
     value still read the mean. A fair test:
     - the cards the seat sees attending to each other, over two layers or more, with
       several heads, LayerNorm and residual connections (20);
     - the state and the value read from the attended cards, pooled or through a learned
       summary token;
     - then the answers attending to those cards, and to each other.
     So what the tokens gave at fourteen decks says little of attention as such. The
     board read by groups (21) is its control: what attention adds over a board that is
     not blurred.
   - **Read offline for the value (2026-12-16).** The fair test's first half, for a value
     alone fitted on one policy's duels ([the value's cap](../experiments/2026-12-15-value-cap-offline.md)):
     every card of the seat's view attending to every other over two layers of four heads,
     with LayerNorm and residual connections, the state reading their mean, is over one mean
     at every size (+0.0122 ± 0.0016 of r² at 80,000 duels, +0.0097 ± 0.0015 at 300,000) and
     over one mean as wide. The block's shape, screened on the same duels
     ([its record](../experiments/2026-12-16-attention-block-screen.md), read on
     2026-12-16), stands as fitted: one layer, four layers, 192 wide and a learned summary
     token in place of the mean are not told apart from it at 80,000 or 300,000 duels; the
     field's cards alone attending are under it, so the hands, the Graveyards and the Extra
     Deck read beside the field are part of what it adds. Built into the network on
     2026-12-16 (`train --board-representation attended-mean`, format 19) and read from
     nothing on gen 3's recipe to 16,000 updates against the entropy arm
     ([its record](../experiments/2026-12-16-attention-from-nothing.md)); the answers
     attending to the attended cards, the fair test's second half, waits for it.
   - **Read from nothing on 2026-12-19: not told apart; the plain mean stays.** At 16,000
     updates −0.46 ± 0.75 points against the entropy arm, each suite alike with the spread of
     runs, and never beyond twice that error from 500 on. Its value explained a little more
     of the duels' results in training from 4,000 updates on (+0.001 to +0.004), less than
     half of the offline gain, and the network played no better for it. It cost 1.45 times
     the time an update on the CUDA machine, where the learner's pass sets the pace. The
     block stays built (format 19), the base of the second half, which is designed and agreed
     on its own.
   - **The second half, the answers that read the cards, built on 2026-12-26** (`train
     --answer-layers 2`, format 23) and to be read from nothing ([its
     record](../experiments/2026-12-26-what-learns-faster.md), `reading`): each answer reads
     every card of the state apart, not the field's alone, and every other answer, over two
     layers of four heads with LayerNorm, residual connections and a feedforward; the cards are
     not made to read each other first, as that read nothing more at play. It adds nothing when
     it begins, so a trained network can be given it (`tools/widen_checkpoint.py
     --answer-layers`) and a champion begun from there. It is also depth (20) where an answer
     meets the board.
     Read from nothing on 2026-12-28: 10.2 ± 0.5 points ahead at 1,000 updates and 5.6 ± 0.5 at
     4,000, there as 1.87 times the duels and 1.50 times as fast an hour, the most of any change
     tried: **taken for gen 3's recipe**. To 4,000 updates it plays as our networks do, learned
     sooner. At 8,000, read on 2026-12-29, it wins 64.2% against batch seven on the tournament
     lists, 5.0 ± 0.6 over the older recipe there and 1.6 ± 0.5 over it at 16,000, and begins to
     leave the others' way: at the recorded large mistakes it errs alike in 64.5% for 73.4 and
     finds the better play in 17.7% for 12.9. In its own duels it makes 0.58 ± 0.03 large
     mistakes a game for the older recipe's 0.66 at 16,000, at even standings: an eighth fewer.
     At 16,000 it wins 66.8%, as the older recipe does at 32,000, makes 61.2% of those mistakes
     again and finds the better play in 19.9%; its own duels there hold as many as at 8,000. It
     has learned the goat lists too, where the older kind's mistakes stop falling at 4,000
     updates: 55.8 ± 1.0% against that one at 8,000, and 0.07 ± 0.04 fewer large mistakes a game,
     which did not yet say it ends lower. At 8,000 it does: 60.0 ± 1.0% against that one, 0.16 ±
     0.04 fewer a game, and its mistakes still fall from 4,000 to 8,000 (read on 2026-12-30, [its
     record](../experiments/2026-12-28-goat-from-nothing.md)). The first half joined to it, the
     cards reading each other before the answers read them (both flags together), was read the
     same evening: 2.3 ± 0.6 points behind the answers' reading alone at 1,000 updates, at two
     thirds of its pace, and it plays the same way: dropped. One layer in place of two was 1.3 ±
     0.5 behind there, 0.96 times as fast an hour, and plays the same way: two are kept.
   - **Paired with the critic that sees the hidden cards** (noted on 2026-12-20, not agreed:
     it waited for the reading of [the search-taught start](../experiments/2026-12-19-search-taught-start.md),
     read on 2026-12-21: it does not pay, so nothing is waited for).
     Offline the hidden cards add +0.044 of r² at 300,000 duels to a value whose cards attend,
     0.013 to one mean, and nothing to one mean on as little data as the critic was taught on
     ([the value's cap](../experiments/2026-12-15-value-cap-offline.md)): each was read where
     the other's gain could not show. The critic is built as the policy's own network
     (`ygo_training/critic.py`), so on a network whose cards attend it attends too. One arm
     with both beside the run of the changes gen 3 takes (the kept view, a row each, an
     answer's members and effects); only should it pay, the two read apart. The kept view
     adds a reason: its arm makes little yet of what it keeps (its first choice another at
     2.3% where the kept identities are hidden), one card among up to 160 in a mean.
     Agreed on 2026-12-21
     ([its record](../experiments/2026-12-21-attention-with-sighted-critic.md)): `taken` and
     `taken-sighted` from seed B's network to 16,000, `taken-sighted` on the development machine
     and `taken` on the CUDA machine; the critic built for a ring and for duels in flight, which
     the recipe has.
   - **Read with it on 2026-12-23: not told apart; neither is taken.** `taken-sighted` less
     `taken` at 16,000 updates +0.75 ± 0.75 points, each suite alike with the spread of runs; it
     led at 1,000 and 2,000 and no longer at 4,000. The critic explains 0.038 more of the duels'
     results than its network's own head, what the offline cap predicted, and the network plays
     no better for it, at 1.65 times a plain arm's time an update. `taken` less the entropy arm,
     −0.16 ± 0.75: the changes gen 3 takes cost nothing at play together.
   - **Read** as a student taught from the record, beside `16m-record`.
2. **Width.**
   - `16m` kept 0.79 of the 256 champions' gains at 4,096 updates.
   - The record's students, 16M and 37M on the same duels, tell whether a larger network
     keeps more (the active record).
   - That reading belongs to gen 2. It is listed here because gen 3's student starts from
     its answer.
   - **Two widths in one.** Our sizes widen the cards' identity and the trunk together:
     an identity of 96, 192 and 384 beside a trunk of 192, 384 and 768 at 7M, 16m and
     37m. So a larger network keeping more does not say which of the two paid. Outside
     the identity tables only some 0.74M of the 7M's weights learn, and 8.5M of the
     37m's. `tools/widen_checkpoint.py` widens each apart. Once one row per card (15) is
     in, two arms from the same record: the identity widened with the trunk held, and
     the trunk widened with the identity held.
   - **From nothing** (agreed on 2026-12-12): 16M against 7M, each with two halves and with
     a row each (15), the two widened together, in [Width and a card's row](../experiments/2026-12-12-width-and-card-rows.md).
     A row each was read and taken; **the 16M cells were ruled out on 2026-12-23** (agreed):
     gen 3 stays at 7M from nothing, its champions with it. A pass some tenth longer and a
     checkpoint twice the size buy nothing read at this scale. A wider network comes back only
     with a reason of its own, as a student of many champions is, then likely at 37M, as gen
     2's was.
   - **On the search's games first** (agreed on 2026-12-22; read on 2026-12-23: room is not what
     keeps the search's corrections from new games): two students of 16M taught the searched games
     the 7M students were taught (6, [its record](../experiments/2026-12-22-search-imitation-16m.md)).
     The corrections carry to new games as little as at 7M (+0.15 ± 0.91 points more). Beside,
     each imitates its teacher more closely than its 7M twin, 0.7 to 0.8 ± 0.2 points at play. A
     pass took a tenth longer than at 7M, two students at once, where the probe behind the two to
     three days of a 16M run from nothing had three times.
3. **A belief head.**
   - **What.** A head beside the policy that predicts the other player's hidden cards,
     its hand and its face-down cards, from the seat's view. It trains with the policy
     and is never read at play.
   - **Its agreement, given on 2026-12-14.** The hidden cards are used in training only,
     as the targets of a loss. They are never given to the network when it ranks its
     answers, in training as at play, as no seat has them. That is a use of hidden
     information beside the one agreed on 2026-10-22, a critic in training only. Read at
     play, the head reads the seat's view alone.
   - **For:**
     - In the fresh agent's match, the network's mistakes included errors on hidden
       cards ([2026-12-01](../experiments/2026-12-01-fresh-agent.md)).
     - Ataraxos predicts the other player's hidden pieces from what the player knows.
       There, though, it is a separate network, trained after the policy, which deals
       the worlds its search plays.
   - **Against:** heads beside the policy have not paid here.
     - A head of how cards work: +0.3 ± 0.2 ([2026-09-08](../experiments/2026-09-08-engine-transition-prediction.md)).
     - A critic that sees the hidden cards: +0.1 ± 0.2 ([2026-10-22](../experiments/2026-10-22-privileged-critic.md)),
       and with the cards attending +0.75 ± 0.75, not told apart ([2026-12-21](../experiments/2026-12-21-attention-with-sighted-critic.md)).
   - **Read** as a student taught from the record. Its targets come from the duel, as the
     sighted critic's view does (`whole`).
   - **Agreed from nothing on 2026-12-17** with 4: a head of the other player's hidden cards
     beside the policy, by group, 16,000 updates against the entropy arm
     ([its record](../experiments/2026-12-17-kept-cards-and-belief-head.md)).
   - **Built on 2026-12-18**: its targets from the pool beside each decision (a setup's
     `hidden`), held over 200 duels each way; `train --belief-head`, kept beside a checkpoint
     and handed on by a ring; its weight fixed by a probe of 50 updates before the arm.
   - **Probed on 2026-12-18**: the head's gradient a quarter of the policy loss's, W = 0.0525;
     it adds 8.8% to an update's time (play 1.9%, the learner's update 22.6%).
   - **Read on 2026-12-19 at play: not taken.** Under the entropy arm at every point from 500
     updates, −5.99 ± 0.76 points at 16,000, each suite alike with the spread of runs (against
     batch seven 37.6%, the entropy arm 44.3%): gen 3's network trains without the head. The
     head guesses the other player's hidden cards at 3.09 nats a card against 5.01 for each
     card's share where it can lie, learned by 4,000 updates. Its gradient reached the network
     at some 0.8 of the policy loss's over the run, not the quarter the probe fixed, unrelated
     in direction to it; a lighter push was not read, left for later on 2026-12-20, read
     only should it be wanted. It stays built for its uses at play.
   - **Read at play** (noted on 2026-12-14), it would do two more jobs, still from the
     seat's view alone. The names a seat gives, from its guesses of the other player's
     hand and Deck: a card that names one would be trained on and played legally (30).
     And the worlds a search at play deals, in place of the other player's real list,
     which the network search used. The lists favour its guesses: a list shares 80% of
     its cards with its nearest other (28). It needs what the seat has seen kept (4).
4. **What the other player has shown.**
   - A seat is not shown a card it has seen at 23.2% ± 0.7% of its decisions: 18.0% for
     a card in the other player's hand, 7.0% for a card face down on the field
     ([2026-11-10](../experiments/2026-11-10-learning-review.md)).
   - The policies' projection forgets a public card at a hand shuffle. The view hides a
     face-down card the seat saw. A person keeps both.
   - This changes the input: a commit in `native/ygo-model-input` and in the projection.
     So it cannot use the record. It is read on students taught on-policy, or on a
     record of its own.
   - **What a seat has seen, by what became of it** (made clear on 2026-12-14). A card
     seen and not moved since is known, as one the seat saw before it was Set, or a Set
     Trap that De-Spell revealed and left in place, which the view hides again. A card
     shuffled where it is, as at a hand shuffle, is still known to be there: the hand
     holds the same cards, only their order is lost, and that is what the projection
     forgets. A card shuffled into the Deck is one of its cards, a chance: the belief
     head's to guess (3).
   - **Agreed from nothing on 2026-12-17** with 3: the cards kept by those rules shown to a
     network trained on them, the pilots and every network before as they are, a screen of 4,000
     updates against the entropy arm, taken unless it costs at play or in speed (1% or more of a
     decision's time, it must pay)
     ([its record](../experiments/2026-12-17-kept-cards-and-belief-head.md)).
   - **Built on 2026-12-18**: the policies' `Projection::observation_kept`, `train --seat-view
     kept` (format 20), held over 400 duels by a second account of the rules; readings 1 and 2
     before the arm.
   - **Read on 2026-12-18**: the kept view names a card the view as now does not at 14.9% of a
     network's decisions, 11.8% in the other player's hand (reading 1); it adds 0.19% ± 0.25% to
     the time a decision takes to play, under 1% (reading 2). Decided at play, by its arm.
   - **Read on 2026-12-19 at play: taken.** At 4,000 updates, −0.10 ± 0.75 points from the
     entropy arm, each suite alike with the spread of runs, not told apart at any point; costing
     nothing in speed, gen 3's seat keeps what it has seen (`train --seat-view kept`, format 20).
     Its side reading: where a kept identity is shown, the arm's first choice is another without
     it at 2.3% of the decisions, the entropy arm's network, never trained on one, at 2.9% where
     it is shown: at 4,000 updates the arm makes little of what it keeps yet.
   - **Found on 2026-12-26: it still forgets once a card is Set.** A card searched for is known
     in the hand without its place, and when any card then leaves the hand unseen the view drops
     every one it so knew: 0.98 of the 2.17 a game that come to be known. A monster still in the
     hand when a Spell or Trap is Set need not be dropped (0.42 a game), and a Spell or Trap may
     be shown as in the hand or Set (0.14 a game are the card Set). Such a card named again
     changes its first choice once in ten games, so it is no reason for a change of the input by
     itself: to be put right with the next one, in the kept view and the full one alike
     ([2026-12-26](../experiments/2026-12-26-setting-every-trap.md)).

## The champions

5. **Exploiters among a champion's opponents.**
   - An exploiter of one pairing found a hole in every pairing read: +10.40 ± 0.29 points
     over batch seven ([2026-11-27](../experiments/2026-11-27-exploiters-outside-the-mirror.md)).
   - Against a champion trained sixteen times as long, +9.82 ± 0.29; against the same run
     at 960 updates, +7.35 ± 0.28 ([2026-12-01](../experiments/2026-12-01-longer-champion-exploiters.md)).
     Longer training does not close the holes.
   - Agreed on 2026-12-01 as a change for gen 3, not gen 2.
   - Among a champion's opponents, read on 2026-12-27: they close no holes
     ([2026-12-26](../experiments/2026-12-26-exploiters-in-training.md)). Six in a fifth of the
     duels for 4,000 updates leave fresh exploiters 19.7 points for the plain champion's 21.0
     (−1.3 ± 1.3), and those very six 10.5 for 11.3. An exploiter's gain is its own better play
     of its list, and no hole of its victim.
   - Exploiters by pairing grow as the square of the decks. Which exploiters, and how
     many, is the design's question.
   - Whether an exploiter finds the holes the network's own search finds, read on 2026-12-21
     ([its record](../experiments/2026-12-19-exploiters-and-the-search.md)): not those. At the
     search's large mistakes, exploiters of seed B at 16,000, of seed B at 4,000 and of another
     run take its answers alike, a little more than batch seven, their start (29.1%, 27.5% and
     29.4% against 26.4%): their pairings' patience, as gen 2's; at the search's commonest
     correction, activating where the network passed, less. Against the network they win about
     as much as its search, by other answers.
   - Whether an exploiter started from the network itself finds the holes its search finds,
     read on 2026-12-21 ([its record](../experiments/2026-12-21-exploiters-from-the-network.md)):
     not its own. Exploiters from seed B at 16,000, of seed B and of another run, take the
     search's answers at its large mistakes alike (18.5% and 16.8% at 60 updates, 24.5% and
     25.5% at 240), each aimed at them beyond its departures elsewhere at the same sureness:
     play the network lacks in its pairings against any victim, a quarter of the search's
     corrections at 240. Against their victims they gain as much as the search over the
     network's own play (+14.9 and +15.2 points at 240, the search +14.2).
6. **Exploring what the network is sure against.**
   - The network search found four fifths of its gain behind answers the network gives
     under 5% ([2026-11-29](../experiments/2026-11-29-network-search.md)). Its forms:
   - **A floor, its losers counted by their chance.** Designed, and agreed on 2026-12-03,
     to be built; built on 2026-12-04 ([its record](../experiments/2026-12-03-floor-by-chance.md));
     its check first, its arms after the champions, agreed the same day. Its check passed on
     2026-12-04: it is stable, but its policy is flatter and acts sooner at chain windows, as
     the costly bonus of 0.05 did. On 2026-12-05, before the arms, what they tell by the kind
     of decision was added, to show where the forcing moves the network.
     - A pointed reading for its arms, found on 2026-12-11: three of Rogue Duelist's decks
       that batch one plays 17 to 21 points worse than their AI, each with a route the network
       gives next to no probability (Exodia Necross's pieces sent to the graveyard, 0.68% and
       0.00% where their AI sends them), or is near-certain of another (Ectoplasmer at 80%)
       ([the batch's record](../experiments/2026-12-08-rogue-duelist-batch.md)). An arm's
       network against their AI with `rd-0035`, `rd-0100` and `rd-0015`, traced
       (`tools/outside_duels.py --trace`), tells whether the floor finds such a route. These
       moves were next to zero already in batch seven, the batch's start. The batch's PPO did
       not raise them and lowered the one that had some probability (Exodia pieces for Painful
       Choice, 6.2% to 0.8% in its first 479 updates).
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
     - **Read on 2026-12-04: a cost.** At 0.05, −1.27 ± 0.21 points against the control,
       nine tenths of its doubling. At 0.03, −0.00 ± 0.19, its policy far flatter (an
       entropy of 0.58 against 0.34). Not a change for gen 3: the recipe's 0.01 stays, and
       the floor is the form left.
     - **Read again from nothing, beside the floor, if the search finds the sureness
       costly** (agreed on 2026-12-12). Then agreed the same day without waiting for the
       search, once ygo-agent's released network showed the same spike at its chain windows:
       an arm of seed B's run at 0.03, the bonus at which our normalized advantages rest as
       its raw ones do at 0.01 ([two dials of sureness](../experiments/2026-12-12-sureness-dials-from-nothing.md)). That cost was read from champions the copies had
       made sure. The bonus pushes an answer of chance `p` in proportion to
       `p log(1/p)`, least where the network is sure, and in a doubling neither arm's
       entropy settled. From nothing it acts while the sureness forms.
     - The way the cost came may carry over all the same. It came at chain windows:
       waiting is one answer and acting one for each card that can act, so a flatter
       policy spent its responses sooner. That is the answers' and not the start's, so an
       arm from nothing is read at its chain windows too (`tools/confidence_floor.py`'s
       kinds of decision).
     - **Read from nothing on 2026-12-13: it pays.** Seed B's run with the bonus at 0.03, to
       4,000 updates ([two dials of sureness](../experiments/2026-12-12-sureness-dials-from-nothing.md)):
       less sure than seed B at every kind of decision (at the chain windows the others under
       one in a million at 0.5% of them against 17.2%), it activates at more of them, and at
       its first choice it is over seed B at every point, +1.75 ± 0.28 points at 500 updates
       and +2.42 ± 0.32 at 4,000, about half a doubling. Drawn, it plays 3.04 ± 0.40 worse.
       One run. Kept, beside the threshold, for the long run in seed A's place (agreed on
       2026-12-13), the bonus constant in it.
     - **Read over a long run on 2026-12-15: with the threshold, it holds.** Both dials from
       seed B's start to 16,000 updates ([the long run](../experiments/2026-12-13-both-dials-long-run.md)):
       over seed B at every point, +2.66 ± 0.33 at 4,000, +1.58 ± 0.32 at 8,000 and
       +1.29 ± 0.32 at 16,000, its own step from 8,000 as seed B's, some 1.3 times seed B's
       training; far less sure than seed B at every kind of decision throughout, and over the
       threshold alone at 16,000 (+1.03 ± 0.32). The bonus alone is read past 4,000 next
       (agreed on 2026-12-15): its arm goes on to 16,000 beside the pair.
     - **Read alone over the long run on 2026-12-16: it carries the pair's gain.** The bonus
       alone from seed B's start to 16,000 updates ([the long run](../experiments/2026-12-13-both-dials-long-run.md)):
       +1.41 ± 0.33 over seed B at 16,000 (+2.42 at 4,000, +1.76 at 8,000), the pair not told
       apart from it at any point from 4,000 (−0.12 ± 0.32 at 16,000), as unsure as the pair,
       and drawn 2.08 ± 0.38 points better than it. On the lists neither side trained on its
       lead faded by 16,000 as the pair's did. Gen 3's runs from nothing take the bonus at 0.03
       alone; within 16,000 updates the turn its schedule would answer does not show.
   - **A bounded score** (proposed on 2026-12-12). Each answer's score passed through
     `C tanh(s / C)` before the places with no answer are masked (`ygo_training/model.py`,
     the head's scores), so that no two scores lie more than 2C apart: at C = 5 no answer
     falls under e^-10, one in 22,026, of the first choice's chance. Scores well inside ±C
     stay as they are, so a network from nothing begins as it would without it. It never
     changes the first choice, only the chances answers are drawn at and what training
     makes of them.
     - What it reaches, on `game-0104`'s searches
       (`analysis/network-search/score-cap-gaps.txt`): 33% of L at 960 updates and 30% at
       15,360 lie behind answers more than e^10 under the first choice, down to a chance of
       3e-15 at 960 and 5e-21 at 15,360. A
       cap of 3 reaches 57% and 52%, a cap of 2 71% and 67%. Of what 5 reaches, chain
       windows where the network passes hold 0.88 of 3.09 points a game at 960 and 0.38 of
       2.65 at 15,360; most of the rest is the Main Phase's.
     - A cap low enough to reach most of it bounds every decision. At 2, two answers are
       never further apart than 98% and 2%, and at a chain window with three cards to
       activate a pass is drawn at most 95% of the time: the push to act that cost the
       entropy bonus. At 5, a pass drawn at most 99.986% of the time.
     - Below the cap the slope of tanh is small: an answer held at its floor is drawn, but
       learns little when it wins. The floor by chance learns from its forced answers at
       full weight.
     - The sureness readings' others under one in a million go to nothing by construction
       (under 47 answers none can be), so they would tell that the cap is there, not that
       it pays. The search and the readings of strength tell that.
     - If the search finds the sureness costly, proposed as a third arm from nothing beside
       the floor and the bonus.
     - Its form in the loss, ACH's threshold at 5 (no push past a score 5 above its
       decision's mean; `train --logits-threshold`), agreed on 2026-12-12 as the bonus's
       twin arm from seed B's start ([two dials of sureness](../experiments/2026-12-12-sureness-dials-from-nothing.md)):
       the network's scores are not capped, only no longer pushed past it.
     - **Read on 2026-12-13: it pays from behind.** Less sure than seed B at every kind of
       decision (5.8% of the chain windows under one in a million), its self-play activating
       as seed B's, it was under seed B at 500 and 1,000 updates (−1.79 ± 0.29, −0.93 ± 0.30)
       and over it at 4,000 (+2.36 ± 0.32), passing it as seed B's collapsed windows went from
       4.7% to 17.2%, with its gains in the same decks as the bonus's. Its threshold, on a
       score less its decision's mean, also holds decisions of many answers well short of sure.
       Drawn, it plays 4.23 ± 0.41 worse. One run. Kept with the bonus for the long run.
     - **Read over a long run on 2026-12-15: alone, it fades.** Gone on to 16,000 updates
       beside the pair as its control ([the long run](../experiments/2026-12-13-both-dials-long-run.md)):
       +1.29 ± 0.32 over seed B at 8,000 and +0.26 ± 0.33 at 16,000, not told apart, its own
       step from 8,000 the smallest (+2.39 against seed B's +3.15), as it drew nearer seed B's
       sureness at yes or no and in battle.
     - **Beside the bonus it adds nothing (read on 2026-12-16).** The pair and the bonus alone
       are not told apart at play from 4,000 updates to 16,000, and drawn the pair plays 2.08 ±
       0.38 points worse. No part of gen 3's recipe.
   - **A value for every answer, learned from the search's results.**
     - A consultation on training methods beyond PPO (2026-12-04,
       `reports/2026-12-04 methods beyond PPO (Fable panel).md`) found two ways to move an
       answer the network almost never plays: a value held for answers not played, or play
       forced on them. The floor is the second, and this is the first.
     - Its gate runs on the search's files, with no duel played. A head of every answer's
       lead is fitted on half the searched games and read on the other half
       ([its record](../experiments/2026-12-04-answer-values-gate.md)).
     - **Closed on 2026-12-05.** The alternatives the heads rate highest trail the first
       choice by about two points, more than those the network itself rates next, and their
       switches gain nothing over the network's log chance. Heads by the kind of answer,
       read in the same gate, add nothing to the head of the answer.
     - It closes the family on this deck's data only: a second searched deck is the check it
       does not make.
   - Set aside on 2026-12-11, when gen 3 was agreed to start from nothing (27). The
     sureness its arms would correct on gen 2's champions was made by the copies
     ([2026-12-11](../experiments/2026-12-11-lineage-sureness.md)). Whether a start from
     nothing needs a floor is read from the run from nothing's network search reading.
   - **A start from nothing grows sure too.** At 4,000 updates seed B of the run from
     nothing was as sure as batch seven at the decisions that told where batch seven's
     sureness was made (its likeliest answer at 99.9% or more at 39.2% of them, batch
     seven's at 39.7%), surer on the decks of the archetypes it trains on, some 10
     points more at each doubling of its updates (read once on 2026-12-12). So the
     search's reading is made on seed B too, at 16,000, days after it ends (agreed on
     2026-12-12).
     - Where, read the same day (`analysis/gen-3/from-nothing/sureness/collapse-by-kind.txt`):
       the decisions whose other answers together are under one in a million rose from 0.1%
       at 500 updates to 12.7% at 4,000 (batch seven's, 14.2%). Of them 59% are chain
       windows where it passes (batch seven's, 83%): a fifth of those windows, their
       others' median ten times lower at 4,000 than at 2,000, a faster fall than before.
       Yes-or-no questions, 2.5% of the decisions, are 62% so. The Main Phase's summons and
       Sets and the selections of cards stay unsure, their others' median 13% to 20%, barely
       lower than at 1,000. `game-0104`'s search found most of its gain in the Main Phase:
       7.01 of 9.32 points a game at 960.
     - By chain window, the same day (`collapse-by-window.txt` beside it; each window's
       chain, event and attack read from the pilots' games played again): 46% of the chain
       windows are of kinds where the pilots act under 5% of the time, among them answering
       its own chain or its own attack, and the Standby, the Battle's start and Main 2 with
       nothing at hand. They hold 59% of seed B's collapsed windows at 4,000. A quarter, 23%,
       lies where the pilots act 15% of the time or more: after its own monster comes to the
       field (the pilots 28%, seed B collapsed at 29% of them), its own Main Phase 1 with
       nothing at hand (22%, 25%), the opponent's End Phase (17%, 11%). At the opponent's
       attack the pilots act 34% of the time and seed B is unsure (collapsed at 3.9%).
     - The windows with nothing to answer may make it so in training rather than at play
       (raised on 2026-12-12): they are half of seed B's transactions, each a step of λ, and
       an answer sure at them may carry to the windows where answering matters. Waboku and
       Call of the Haunted, offered with nothing at hand at three quarters of their windows,
       were passed there first, and at the opponent's attack seed B's use of them fell from
       68% and 58% to 15% and 22% from 500 to 4,000 updates (the pilots 62% and 86%); Swift
       Scarecrow, offered only at an attack, fell as far (`card-windows.txt` beside). Read
       from nothing with EDOPro's pass lever in training and at play before the longer runs
       ([the pass lever from nothing](../experiments/2026-12-12-pass-lever-from-nothing.md),
       agreed on 2026-12-12); seed A and the two by two wait for it and the search.
   - **Agreed on 2026-12-12: found costly, it is addressed.** If the search finds the
     sureness costs a network from nothing as it cost gen 2's champion (an F about the
     champion's), gen 3 addresses it before its recipe settles: the floor, the form built,
     and a larger entropy bonus beside it, each an arm from nothing (the bonus agreed the
     same day). Found well under it, the floor stays aside.
   - Gen 3's champions take whichever pays.
   - **Both dials paid from nothing (read on 2026-12-13).** By 4,000 updates seed B's sureness
     had begun to cost it, the likeliest reading of one run of each. A long run of seed B's
     recipe and seed with both, to 16,000 updates against seed B, takes seed A's place, agreed
     the same day with gates at 4,000 and 8,000 updates
     ([its record](../experiments/2026-12-13-both-dials-long-run.md)), and the dials are run
     from seed A's start beside a control to 4,000
     ([a second seed](../experiments/2026-12-13-dials-second-seed.md)). The floor, the other
     form, run from nothing with Muon at 0.03 ([read on
     2026-12-31](../experiments/2026-12-26-what-learns-faster.md)): 2.7 ± 0.6 points behind
     at 4,000 updates, and no other play. Not taken.
   - **Their gain is the recipe's (read on 2026-12-14).** From seed 2012's start both dials
     pay over plain at every point from 1,000 updates (+1.44 ± 0.32 points at 4,000), about a
     point under each dial's alone from seed B's start, and take the chain windows' collapse
     away; two starts of the plain recipe stand 1.37 ± 0.30 points apart at 4,000
     ([a second seed](../experiments/2026-12-13-dials-second-seed.md)).
   - **They do not compound (read on 2026-12-14).** At the long run's gate at 4,000 updates the
     pair is +2.66 ± 0.33 points over seed B at its first choice, not told apart from either
     dial alone, without ACH's slow start; drawn it costs 1.18 ± 0.56 points less than the two
     dials alone added. The run goes on to 8,000
     ([its record](../experiments/2026-12-13-both-dials-long-run.md)).
   - **A schedule for the bonus (built on 2026-12-14).** `train --entropy-decay FINAL FROM TO`
     holds the bonus to the learner's update FROM and lowers it on a straight line to FINAL at
     TO; a run copied at a point takes it from there. An arm with it follows the long run and
     ACH's to 16,000, designed from their curves.
     Read on a champion of Blackwings on 2027-01-02: from 0.03 to 0.003 over its last 1,000 of
     4,000 updates it is 0.9 ± 0.3 points weaker.
   - **A schedule for the threshold (built on 2026-12-15).** `train --logits-threshold-decay
     FINAL FROM TO` moves ACH's threshold the same way, a FINAL above it holding fewer
     decisions back. The entropy arm's reading at 16,000 tells which dial an arm decays: the
     threshold should the bonus alone pass the pair.
   - **The bonus alone, read on 2026-12-16.** It kept pace with the pair and did not pass it,
     and the threshold adds nothing beside it: an arm with a decay, should one be run, decays
     the bonus; the threshold's schedule stays, unused.
   - **Every answer played a turn on (agreed on 2026-12-17).** At a share of the learner's
     first decisions of a transaction, every answer is played on in the duel's own world to
     the seat's first decision a turn on, and its score moved against the first choice's by
     its lead there, beside PPO's update (`train --branch-share`,
     [its record](../experiments/2026-12-17-every-answer-a-turn-on.md)). It moves answers
     the network almost never plays by their value, where the floor forces play on them. Its
     arm goes on from the entropy arm's ring at 4,000 updates to 8,000, against that ring's
     own; over by twice the error of one run against one (between twice and three times,
     confirmed by a second run), it joins gen 3's recipe.
   - **Read on 2026-12-19: it stops.** At the dose, 1% of the first decisions, from 4,000 to
     8,000: −0.15 ± 0.74 points from the entropy arm at 8,000, each suite alike, not told apart;
     at the start's large mistakes the search's answer first 1.9 ± 2.0 points less often than
     the entropy arm, no more fixed. It made the network far less sure (its likeliest answer at
     99.9% or more at 7.3% of the chain windows against 20.2%), its term's gradient a ninth of
     PPO's policy loss's and unrelated in direction. `train --branch-share` stays built, unused.
   - **A start taught by the search (agreed on 2026-12-19; read on 2026-12-21: it does not
     pay).** A
     fresh network taught the recipe's network's distribution at 16,000 updates in imitation,
     then 40 updates on its searched games, half the target on the search's answer where it
     leads ([its record](../experiments/2026-12-19-search-taught-start.md)). At the held-out
     games' large mistakes the search's answer first +0.79 ± 0.69 points more often than the
     same games uncorrected, three standard errors asked: taken on where just taught and lost
     within the updates after, each correction taught once. It moved the distribution instead,
     the search's answers under 0.1% at 3.8% of the large mistakes against 12.7%, and like the
     every-answer arm made the network less sure everywhere (the chain windows at 99.9% or more
     at 15.6% against 28.8%). Its rings run all the same, decided on 2026-12-21, to read
     whether the softer start pays in PPO: it does not. At 4,000 updates of PPO `searched`'s
     ring less `taught`'s +0.02 points each suite alike, ± 0.74 with the spread of runs; each
     student's ring less the teacher's own ring by the same command −0.53 and −0.55 ± 0.75,
     imitation's cost of some 1.7 points made up and nothing beyond. PPO brought the softer
     start back to the teacher's sureness within its first 500 updates (the search's answers
     under 0.1% at 15.5% of the large mistakes, then some 20% as in every ring; the chain
     windows at 99.9% or more at 32.8%, then 37%, the teacher's own), and at the large
     mistakes `searched`'s ring takes the search's answer first as often as `taught`'s at every
     point. With the every-answer arm, the search's answers set before the network twice,
     beside PPO's update and as a start, and neither moved the large mistakes past where PPO
     alone moves them.
   - **The search imitation from nothing (agreed on 2026-12-21; read on 2026-12-22: not
     passed).** The one combination of the start's students not tried: two fresh networks from
     seed 2016's weights taught the 20,000 searched games alone, corrected and uncorrected, 32
     passes through them, the trunk's confound removed
     ([its record](../experiments/2026-12-21-search-imitation-from-nothing.md)). At the held-out
     large mistakes the search's answer first +2.22 ± 0.99 points more often, three standard
     errors asked, a third of what it is in the games taught (+6.40 ± 1.19 and +6.63 ± 1.14), and
     not told apart from the branches: the trunk was not what held the corrections off. What came
     with them, again, was a softer distribution everywhere (−2.08 ± 0.35 at play where the
     answers are drawn). No ring runs by it.
   - **Whether the search's leads need the other player's list (agreed and read on 2026-12-22:
     they do not).** The search deals its worlds from the other player's own hidden cards, so it
     knows a list its seat does not. Its answers at the held-out large mistakes played on again in
     worlds dealt from every list that fits what the seat was shown: where the list is open 0.96 ±
     0.04 of the lead stands, the mark 0.8. The labels were fair, and a search that teaches need
     not deal its worlds from the lists that fit. What kept its corrections from new games is
     something else ([its record](../experiments/2026-12-22-leads-without-the-list.md)).
   - **The same searched games taught at 16M (agreed on 2026-12-22; read on 2026-12-23: the games
     are the limit, not the room).** What was left to hold the corrections off was the network's
     room and the number and variety of the games: 20,000 for some 376,000 ordered pairings of the
     613 lists. Two students twice as wide, corrected and uncorrected, taught as the 7M students
     were ([its record](../experiments/2026-12-22-search-imitation-16m.md)). At the large mistakes
     of the games taught the corrections move the first choice +10.65 ± 0.94 points at 16M against
     +6.51 ± 0.82 at 7M; at those of two thousand games held out +1.56 ± 0.67 against +1.42 ± 0.72,
     not told apart. Decks with many lists alike, so with more of the taught play, keep no more of
     them in new games. With the labels, the trunk, the passes and now the width read, what is
     left of this way of teaching the search's answers is more games; whether PPO on one deck
     teaches them is read in the champions from nothing (31).
   - **PPO's own credit is not what is wrong (read on 2026-12-23).** At the large mistakes of
     two searches the network played on as its training plays, from the search's answer and from
     its own first choice: the advantage PPO computes says the search's answer is the better, by
     0.8 of what the duels' ends say
     ([its record](../experiments/2026-12-23-credit-at-the-mistakes.md)). It said so on the way
     as well, at 500, 1,000 and 2,000 updates of a run that moved to the mistakes all the while;
     what moved the odds was not the credit there, and it moved them as much at decisions where
     the usual answer was right ([its record](../experiments/2026-12-23-credit-along-the-run.md)).
     So no better critic, no other λ and no more exploring is asked for by these mistakes: the
     network does not tell the exceptions from the rule. It unlearns some of them later, slowly.
   - **Why the networks do not tell them (read on 2026-12-23).** Asked on 18,008 searched games, no
     player trained ([its record](../experiments/2026-12-23-can-the-network-tell-its-mistakes.md)).
     Of a mistake and a decision like it that was right by as much, the policy's odds pick the
     mistake 69% of the time, all its layers hold 74%, and nothing else that looks at the position
     alone does better: other shapes taught the search's leads, all a player can tell (22), a
     pilot's rules (68%). They are any network's: gen 2's student and batch seven make three
     quarters of them too. Nearly half of what they cost lies in what the network itself would do
     with the better play, most of that in the rest of the turn: with another network playing on it
     is gone, where a right decision is right whoever plays on. It makes those plays once the first
     is made for it. Where they are likely is known: a tenth of the decisions holds 55% of what the
     search gains. They are not mistakes against itself alone: the search's answers keep 80 to 97%
     of their worth with another network opposite, a bit over half with hand-written pilots, and
     persons punished batch seven's about as hard as it would itself. Against a person in the other
     seat, twenty duels played blind, 69 ± 20% of what the better plays gain still stood two turns on:
     the search's answers are worth learning, and not against itself alone.
   - **What is left to try at them:** duels begun at such decisions and played on by the network,
     for more of the lessons that move them in as many duels, PPO's own credit teaching them and no
     label (not designed); a network that takes several passes before it answers; and more of the
     plain training. That moves the odds the right way by half a unit in 16,000 updates, where the
     median mistake lacks four, and as fast where the better play is tried under once in a thousand
     as where one time in three: forcing it to be tried is not what is wanting. The full view is
     wanted for its own sake, not for these (its champion, put off on 2026-12-23:
     [its record](../experiments/2026-12-23-champion-with-the-full-view.md)).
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
   - **At the large mistakes, read offline on 2026-12-23**, on the plays of the two probes of
     PPO's credit (6), six networks from 500 to 16,000 updates. A bar that a quarter of the draws
     at ordinary decisions pass is passed by 37% to 46% of those at the mistakes, and what passes
     holds 78% to 93% of PPO's push toward the search's answer there: a decision trained on
     carries about twice the push. At the ordinary decisions the push toward the usual answer
     stays as it was. So it may teach more for the time of a pass, and does not tell these
     positions from the others. The shorter λ for the bar changes little (33% to 44%).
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
   - Its target is the teacher's answers. With the value head's reading of each answer as
     the target instead, as in KataGo, it would reach what the teachers share (25).
10. **The ring.**
    - Several runs of one recipe act as one learner, taking turns at the pass (the fresh
      agent's `Ring`, [2026-12-01](../experiments/2026-12-01-fresh-agent.md)).
    - A 16-teacher 7M student ran 512 updates in 39.5 minutes against some 84 for one
      run. At as many updates it was not told apart from that run: −0.03 ± 0.08.
    - A speed lever, not a strength one.
    - It is to be timed on a 37M student after the record's students, as agreed on
      2026-12-01 (16M, asked for beside it then, ruled out on 2026-12-23).
    - On main since 2026-12-10 (`ygo_training/ring.py`, `experiments/commands/ring.sh`;
      [the commands](commands.md), its section), for the run from nothing's arms (27): a
      ring goes on from its learner launch after launch, as a queue's parts do, and stops
      as one.
- **Moved to gen 2 on 2026-12-03: PPO after the distillation, the teachers held.** A tail of
  self-play after gen 2's distillation of every deck, where the student still keeps less than
  its champions' gains, each seat held to its champion
  ([the active record](../experiments/2026-11-17-champions-distilled.md), its next step).
  What gen 3 does after its own distillation follows from that reading. Its case for and
  against, as first written, is in 3d66e534.
  - Withdrawn on 2026-12-12, before it ran: gen 2 ends with the distillation of every deck,
    and gen 3 starts from nothing (27), so the trial has nothing to decide
    ([its record](../experiments/2026-12-03-self-play-tail.md)). Whether gen 3 takes PPO
    after a distillation of its own is left to gen 3.

## Beyond the decks and pairings trained on

**Playing a card it was never trained on is gen 4's goal, not gen 3's** (decided on 2026-12-30):
a network that has learned Ryko and plays Man-Eater Bug, which does much the same, without having
met it. There is enough to do in getting the network to play well. So the parts below that serve
it (11, 13's share kept on decks held out, 14), and under 30 a network that reads a card it never
trained with, are kept for gen 4. Gen 3 still has to cover the pool's some 4,000 cards, by
training on decks that hold them (30, 33): the 613 tournament lists are the smaller pool its tests
are made on, to be widened.

11. **Card descriptions at the pool's scale.**
    - Format 16 places a vector of each card's text beside its identity, and hides
      identities for a share of the cards in training.
    - At thirteen decks it was not told apart on the decks outside training: +0.5 ± 0.5
      ([2026-10-17](../experiments/2026-10-17-card-descriptions.md)).
    - A card never trained on costs some 2.1 points a main-deck copy
      ([2026-10-19](../experiments/2026-10-19-darker-than-black.md)), and persons bring
      decks outside the pool.
    - It changes no array of the input. So it is read as a student taught from the
      record, on the decks held out.
    - **What the scripts do**, begun on 2026-12-09 as the data such a table would hold in
      place of a text's vector. Each card's script is run against a stand-in for the engine
      (`tools/card_records.py`, its `recorder.lua`). The record keeps what the card declares,
      its effects as initial_effect registers them. For each effect it keeps what the effect
      asks, who chooses what among what, and what it does, branch by branch; a filter is kept
      as the answers that make it true. A choice the players make is a branch of the record,
      not something left out.
      - Checked so far: on the pool's 3,836 scripted cards, every card's effects are the
        engine's own in type, event, category, description, range, flags, cost and
        targeting (`card_records.py engine`, against `Core::effect_profiles`). 98% of the
        5,927 effects explored have a run that resolves. Under 1% of the 173,000 runs end in
        an error. The pool records in about a minute on the processor.
      - Not checked yet: what an effect does, against what the engine does when it resolves
        in recorded duels. The records are not yet turned into what a card table holds.
      - Agreed on 2026-12-09 to prepare while the card trains gen 2.
      - Read on the processor on 2026-12-09
        ([record](../experiments/2026-12-09-card-records-identities.md)): whether a card's
        record predicts what training wrote into a gen-2 student's identity row for the
        card, beside its text's vector, on 2,877 cards held out by archetype.
        - What a row learns is almost all unexplained by any description of the card: 2.1%
          of it with printed data, text and record together.
        - The record tells three quarters of what the text does, and a little beside it:
          +0.0044 ± 0.0006 of R², a third of the text's gain. That is under the bar fixed
          for it, so beside the text it is not decided, and in the text's place it is worse.
        - No arm is run on that reading. Whether a table of records helps a network that
          reads it from the start is left to an arm, as it was for the text.
      - Set aside on 2026-12-09: its arm comes after Rogue Duelist's batch and the tail's
        trial (the tail withdrawn on 2026-12-12). The records, and their reading as names and vectors
        (`tools/card_identities.py`), are ready for it.
    - **For the pool's 4,000 cards, not for the play** (asked again on 2027-01-02). Nothing read
      so far says that knowing what a card does mends how it is played: with the texts the
      thirteen decks were no stronger, on their own decks or on others. What was never tried is
      whether it makes many decks cheaper to learn. The 552 new lists cost the tournament lists
      10.2 ± 0.9 points at 4,000 updates
      ([2026-12-31](../experiments/2026-12-31-the-whole-pool-from-nothing.md)), as
      each list is then met less often. One short run from nothing over the whole pool, with the
      descriptions read from the start, beside the one there is, would tell; once its decks are
      settled. Fitting the network to the descriptions before it trains is not proposed: in
      October what the descriptions gave the copies, +2.4 ± 0.7 points, was +1.0 ± 0.5 after PPO.
12. **The weaker pairings.**
    - A network trained on fewer decks is stronger on their pairings. `fourteen-decks`
      won 52.0% ± 0.4% against `seventy-one-champions` on its decks' pairings
      ([the expanded pool](../experiments/2026-11-02-expanded-pool.md)). The network
      learns decks and cards more than pairings.
    - Duels aimed at a deck's weaker pairings, or narrow specialists distilled in, were
      discussed on 2026-11-07. Nothing is designed.
    - The exploiters (5) are one form of it.
    - **Stall opponents**, another, added on 2026-12-09: a deck that hardly plays the game
      and stalls until a second win condition comes. Countdown by its pilot is the natural
      one. Against gen 1 on the ladder's fifteen decks it won 0.841 ± 0.008, and against
      those decks' own pilots 0.941; on each of the 71 decks 0.744, losing more than it won
      only to the five that race it, Herald's Veto and Ice Barrier
      ([Games against persons](../experiments/2026-11-27-series-against-persons.md#after-the-reading-a-stall-deck-2026-12-09)).
      Trained against, as one of a champion's opponents, or measured against.
      - Expected to pay little: the pairing decides most of these games. Its pilot plays far
        from perfectly and still wins 0.94 against the pilots, and gen 1, much the stronger
        player, takes back 0.10 of it.
      - Playing one is the other side: gen 1 with Countdown is 0.126 ± 0.011 under its pilot
        on the same deals. Replayed on 1,920 other deals against the ladder's decks, the
        pilot won 9.2 points more. Where gen 1 plays Final Countdown on its first turn in
        hand, 77% of the deals, it is level with the pilot (+0.012 ± 0.010 a deal). Tried
        on the same deals (2026-12-09): the card played wherever the pilot would play it,
        +4.1 ± 0.6 points; one Spell & Trap zone kept free for it until it is played, as
        the pilot keeps it, +0.1 ± 0.3 alone and +0.4 ± 0.2 beside the first. All five
        zones were taken in 115 of gen 1's games, but with one kept free it still waited:
        what costs is the waiting. The rest, 4.8 ± 1.0 points, lies in the rest of the
        stall's play. Countdown's gen 2 champion against its pilot would tell how much of
        that gen 2 closes.
13. **A deck the student was not taught.**
    - On three new decks of known cards, each deck's own champion gains +14.2 points over
      batch seven; the 256 champions' students keep 0.11 and 0.18 of it, where they keep
      0.85 and 0.78 on the decks they were taught
      ([2026-12-06](../experiments/2026-12-06-new-deck-champions.md)). The champions' gain
      holds against another family's AI
      ([2026-12-06](../experiments/2026-12-06-new-deck-champions-against-the-ai.md)).
    - The same on the pool's own decks, read the same day from measures already made
      (`analysis/students-untaught-decks/report.txt`). The rest of the pool the students
      were measured on is sixteen decks, one of each cluster, whose champions were made
      after the 256. On the same deals, those champions gain +5.4 ± 0.2 points over batch
      seven, near the teachers' +6.1 on their own decks. `37m-record`, `16m-record` and
      `16m` keep 0.10, 0.09 and 0.07 of it (+0.5, +0.5 and +0.4 ± 0.2). Batch seven was
      trained on these decks; the students were not taught them.
    - What a champion adds carries to opponents it never met. Against the 32 decks held out
      of all training, the same sixteen champions gain +4.8 ± 0.3 points, against
      +5.4 ± 0.1 against the decks met.
    - So the student is a generalist of the decks it was taught. On a deck it was not, a
      new list or the pool's own, it brings little more than batch seven does, though it
      knows the cards. What a champion adds is its own deck's play: it carries to other
      opponents, and not to the student's other decks.
    - Raised on 2026-12-06 as a question to understand before the word is relied on.
      Nothing is designed. What would tell it:
      - how fast a new deck's champion gains: read on 2026-12-06, 0.85 of its gain by 320
        updates and 0.94 by 640, sooner than the pool's champions
        ([the curve](../experiments/2026-12-06-new-deck-champions-curve.md)); and whether a
        champion started from the student gains sooner than one from batch seven, read
        against that curve;
      - whether the share kept rises with how many teachers' decks hold the new deck's
        cards, or with how near the deck is to one of the pool's;
      - a student's share kept on decks held out of its distillation, read beside the
        decks taught, as a measure of each generation.
14. **Any deck: the game and the cards.**
    - The aim set on 2026-12-06 for gen 3, once 13 was read, gen 2 being finished first: a
      network that plays a deck it was never trained on as a player who knows the cards
      does, well from the first duels and better after a few. Ours keeps a tenth of the
      deck's own champion's gain.
    - What such a player has that the network lacks: the cards' text read for what it
      says, and thinking ahead at a decision. A language model that never played a duel
      won some games against batch seven, watched, not measured. Our networks know a card
      only by an identity learned in the duels it was played in (format 15 holds no text),
      and answer in one pass.
    - Routes, none designed:
      - cards known by their text alone, with no identity of their own, at the pool's
        scale (11), the text read better than one fixed vector: its mechanics from the
        scripts (their records, under 11, begun on 2026-12-09), or a language model's reading
        of it. Doubted on 2026-12-06: to the network
        a text is data, not reading; at most it tells similar effects apart, which the
        test at thirteen decks did not show. Every card of the three new decks of 13 was
        known, and the student still kept a tenth: what is missing is working out a
        deck's play, not knowing its cards;
      - the cards' knowledge held by the network, raised on 2026-12-07 to test what it
        changes in the results: a table its checkpoint carries of what each card is, looked
        up by the passcode the input carries, as format 16 looks up its text, in place of
        the printed data the input sends with every card at every decision (124 of a card
        slot's 216 bytes). What is printed tells the network nothing it is not told now.
        What it lacks is what a card's effect does, which it learns only for the cards it
        was trained on, so the table is worth a test once it holds that too, read on the
        decks held out (13), where an identity learned in training cannot stand in for it.
        It would also be faster, fewer bytes built and copied and each card worked out once
        a pass, though that is not why it was raised. A card outside the table would have
        no printed data, which matters little: a card is mostly its effect, and a card
        never trained on costs some 2.1 points a copy with its printed data given (11);
      - decks it cannot learn by heart: lists drawn anew from the pool's cards, or its
        decks' variants, so that only what holds for a card pays;
      - thinking ahead with the engine, which knows every card's rules: a search at play
        (the section below);
      - thinking inside the network, raised on 2026-12-06 as a model that reasons where
        ours answers at once: more passes over a decision before answering, the same
        layers run again, or a learned model of what a card does to plan with. Small
        networks have learned to plan in narrow tasks: a recurrent agent trained by RL in
        Sokoban that solves more levels given more steps (Guez et al. 2019), recursive
        networks of a few million weights on hard puzzles (2025). Those tasks show
        everything and are learned from exact answers; ours hides cards and teaches by
        results. Untested here. Agreed on 2026-12-06 to be planned as a line of work of
        gen 3, not a probe: our recipe took months of experiments to reach what it is, and
        one cheap run of an approach so different would mostly test its first settings; a
        run that does not pay is not a conclusion. It needs a way to iterate fast first,
        stages that do not end it early (whether the passes are used at all, then whether
        what they learn carries to decks not taught, then the comparison with our
        students), a network bootstrapped from ours and one made from scratch, and an
        investment counted in weeks. One fast measure: positions from recorded duels with
        a winning line the engine can check, a win in the turn or a line of several
        answers, where a network that reasons solves more as it is given more passes;
      - a language model's knowledge brought in: its reading of each card, or its first
        duels of a new deck as a start;
      - a few duels' practice: how fast a new deck is learned, and from the student (13).
    - Read by 13's measure: the share of a deck's own champion's gain kept on decks held
      out of all training.

## The network and its optimizer

Agreed on 2026-12-07 for gen 3: 15 to 17 from what the card identity tables showed
(`docs/commands.md`, the cards' identity tables kept to their rows), and 18 to 21 from a
review of the network's shape the same day, its findings checked in the code, in trained
weights and in eight champions' updates (260,018 decisions of their learners).

15. **One row per card.**
    - A card's identity is two rows side by side, of the low and the high 16 bits of its
      passcode (format 8, 2026-07-30): every passcode had its own pair, with no list of
      cards. The halves are shared by passcode alone: 94% of the pool's 4,066 cards share
      their high row with other cards of the pool, 2.8 a row and up to nine, and 7% their
      low row.
    - One row per card gives each card a vector of its own. The run keeps its identities to
      the database's cards since 2026-12-07, so the list is at hand. Built on 2026-12-12
      (`train --card-rows cards`, checkpoint format 17) and read from nothing at 7M and
      16M, in [Width and a card's row](../experiments/2026-12-12-width-and-card-rows.md).
      Its 7M cell released on 2026-12-16, on gen 3's recipe (the entropy bonus at 0.03),
      against the entropy arm; the 16M cells ruled out on 2026-12-23 (2).
    - Taken unless it costs (agreed on 2026-12-17, with the 7M cell within a point of the
      entropy arm to 8,000): not told apart at 16,000, gen 3 takes a row each, a third of
      the network's weights and an identity of each card's own; the two halves stay only
      where it plays worse by twice the error of one run against one or more (between twice
      and three times, confirmed by a second seed). The exporter refuses format 17 as built,
      and is extended when gen 3 takes it.
    - **Read on 2026-12-18: taken.** At 16,000, −0.59 ± 0.75 points from the entropy arm,
      each suite alike with the spread of runs, not told apart at any point, at the same cost
      in time and memory.
    - A start carries over: each card's row begins as its two halves side by side, so the
      network plays as its start does when it begins, and only the sharing differs.
    - A change of the network, not of the input. Read from nothing, as gen 3 starts (27).
    - A card printed again under another passcode, raised on 2026-12-08: an alternate
      artwork, or a reprint such as Polymerization 27847700. It is the same card, but the
      input carries the passcode, so the network learns it as a card of its own. An
      artwork a code or two from its original shares the high row and learns its own low
      row; the Polymerization, 3.7 million codes away, shares neither.
      - The pool plays eleven such printings: 26 copies in 8 of the 555 decks, all eight of
        the 71, each beside its original in many more (Monster Reborn in 195 decks and its artwork in 4, Stardust
        Dragon in 55 and 5, Black Rose Dragon in 50 and 5). Their rows learn from those few
        decks' duels only.
      - Lists from outside the pool name printings it never plays: two of the five lists
        EDOPro ships name Harpie's Feather Duster's artwork, and Structure Deck lists of the
        time those of Mystic Tomato, Red-Eyes Black Dragon and Ultimate Offering, whose
        originals the pool plays (in 29, 3 and 10 decks). A network playing outside the
        trainer keeps whole tables, so such a printing's low row is, in most cases, one no
        duel trained: its random start, beside correct printed data. It is a card never
        trained on (11).
      - With one row per card, a printing takes its card's row. Without 15, the passcode
        can be mapped to its card's before the halves are read: done for gen 1 and 2 on
        2026-12-08, in the input (`Features::with_printings` of `native/ygo-model-input`),
        so that a printing's printed data is its card's as well. The pool's eleven and
        every token are read as they are, as gen 1 and 2 learned them (Scapegoat's Sheep
        Tokens 73915053 to 73915055 are artworks of 73915052), so no duel of the pool reads
        otherwise (`crates/ygo-env/tests/printings.rs`). Gen 3 may read those as their
        cards too.
      - An alias also marks a card only treated as another by name, which keeps its own
        row: in the pool A Legendary Ocean (alias Umi), and Harpie Lady 1, 2 and 3 and
        Cyber Harpie Lady (alias Harpie Lady). Of the database's 438 aliases, 393 are within
        20 codes, the pilots' rule for a printing (`ctx.canonical`); 24 are farther with
        the same name, data and text, tokens and the Polymerization; the other 21 differ in
        name, text or data.
      - Nothing to read at the pool's scale. It was checked by a printing answering as its
        card, except where the database's row of the printing differs, as the input read
        that row until 2026-12-08: the Cyber Dragon artwork 70095155 lacks its set code (in
        the pool it is only in a Side Deck, which duels do not use).
16. **The gradient clip.**
    - Every step's gradient is clipped to a norm of 1, since the first training
      (2026-07-20). Never tested.
    - It acts at nearly every step. The mean of an update's norms before the clip was over
      1 in every update read on 2026-12-07: medians of 1.19 to 1.27 for champions and the
      boss decks' run, 1.85 for the floor's check, 1.4 to 2.2 for the record's students.
    - Under Adam the threshold itself mostly washes out while the clip always acts. What
      it does is give every step's gradient the same weight in Adam's averages, whatever
      its size, and cap a rare spike.
    - From nothing it barely acts (read on 2026-12-16). In the entropy arm's run the mean of
      an update's norms was 0.81 over its first 500 updates, 18 of them over 1, and 0.69 to
      0.47 after, one update of the next 15,500 over 1. A run keeps no single step's norm.
      The clip off would so read as the recipe; what gen 2 trained under, a clip acting at
      every step, is read from nothing by a norm under the steps'.
    - Built on 2026-12-16 (`train --max-grad-norm`, 0 for none) and not run from nothing
      (decided the same day, [the screens](../experiments/2026-12-16-answers-adamw-clip-screens.md)):
      under Adam a clip acting at every step changes only how much one step's gradient counts
      against another's, likely little. Read where it acts at every step, as a student taught
      from the record when gen 3's distillation is designed; from nothing, should a change of
      the network raise the norms past 1.
17. **AdamW.**
    - Plain Adam with no weight decay since the first training (2026-07-20). AdamW was
      never tried.
    - Its decay pulls every weight toward zero at each step, read or not: the rows of a
      card between the duels it is seen in, and those of the database's cards outside the
      pool, which are never trained, from their random start toward zero.
    - The identity tables kept to their rows answer the same under it. Only the rows no
      card reads would be written otherwise, unless the whole tables kept beside decay
      too.
    - Built on 2026-12-16 (`train --weight-decay`: AdamW, the layers' matrices and the tables
      decaying, the biases not) and read as a screen of 4,000 updates from nothing on gen 3's
      recipe, at a decay of 0.01, against the entropy arm
      ([the screens](../experiments/2026-12-16-answers-adamw-clip-screens.md)). At the
      recipe's rate a weight no gradient moves keeps 58% of itself by 4,000 updates and 10% by
      16,000.
    - **Read on 2026-12-19: Adam stays.** At 4,000, −0.42 ± 0.75 points from the entropy arm,
      not told apart; it would have gone on to 16,000 only past some +1.5. Its decay shrank the
      weights the network has by 43% by then, as much as a weight never trained (56.5% kept),
      for nothing told at play.
18. **What the network reads of an answer's members and effects.**
    - A member's value is the engine's number for a card of a selection: its level in a
      sum, its worth as a tribute, the counters a split removes from it. The input gives
      it whole, and the network reads it divided by 65,535, where an answer's own card
      reads its value capped at 16 and divided by 16. A level 4 reads as 0.25 on the
      answer's card and as 0.00006 on a member.
    - It does not learn past it. In the 7M chaos champion and in the 16m and 37m
      students, the weights that read a member's value grew to a norm of 14.6, above those
      of any of a card's features (at most 8.8), and a level-4 member still adds some
      0.001 to what its member's encoder works out, where its place among the members
      adds some 1.5.
    - What is muted: a split of counters, whose answers differ in their members' values
      alone; a sum's running total, which the members' printed levels partly tell; and
      Finish, which has members and no card. Legality is not at stake: the policies offer
      only the picks that can still complete a legal answer.
    - The effect an answer names (an index among its card's strings) is read as a
      quantity, capped at 15 and divided by 15, in the answers and in the history, though
      the second effect is not between the first and the third. An embedding of the
      sixteen, as the phase and a card's location have.
    - Changes of the network alone, the input's arrays as they are: a new format, read as
      a student taught from the record.
    - Built on 2026-12-16 (`train --member-values levels --effect-index kinds`, checkpoint
      format 18; the effect's table of 8 a kind, read beside the kind of answer, its columns
      beginning at 0) and read both together as a screen of 4,000 updates from nothing on gen
      3's recipe, against the entropy arm, first of the three
      ([the screens](../experiments/2026-12-16-answers-adamw-clip-screens.md)). A defect's
      fix: gen 3 takes it unless it costs.
    - **Read on 2026-12-19: taken.** At 4,000, −0.08 ± 0.75 points from the entropy arm, not
      told apart at any point: gen 3 reads an answer's members in levels and its effect as one
      of sixteen (format 18).
19. **Answers the input cannot tell apart.**
    - An answer's description is all that tells some answers apart: an option's string,
      or the race, attribute or number an answer announces. The input gives it only as
      the effect's index, capped at 15, and whether it names a card. Options from the
      engine's own strings, past 15 and naming no card, read alike, as do the races from
      Zombie to Reptile, those from Psychic up (their bits past the index's 20), and the
      attributes LIGHT, DARK and DIVINE.
    - In eight champions' updates (2026-12-07, 260,018 decisions), 9 of the 197 decisions
      among options and 1 of the 3 announcements (five answers alike) offered answers the
      network could not tell apart; at argmax it then takes the first. Answers alike that
      are copies of one card in one place, 16% of the Main Phase's decisions and 41% of
      card selections, are the same answer in effect.
    - The input to give what an answer announces as what it is, and an option from the
      engine's strings its own id or its place among the options. Three inputs that are
      1.0 on every row, each doing a bias's work (`scalars[7]`, `action_scalars[7]`,
      `history_scalars[1]`), can go with it.
    - A change of the input: a commit in `native/ygo-model-input`, read on students taught
      on-policy or on a record of its own.
    - **Built on 2026-12-22 with the view of 22**: an option of the engine's own strings, a
      race, an attribute and a number declared each have a row of their own there, and an
      effect's index is one of seventeen. The three inputs that are always 1.0 stay.
20. **Depth.**
    - The state is worked out by two layers, an answer's score by two, a card by one.
      There is no normalization in the network, and one residual connection, in the
      tokens' attention. Every capacity test widened this shape (2; champions twice as
      wide, settled); none deepened it.
    - Width lets a layer read more features at once; depth lets a feature be built from
      others, as a card being a threat given another on the field.
    - More layers in the trunk, each a residual block with LayerNorm, `x + f(norm(x))`.
      Without both, a deeper network tends to train worse, which would read as depth not
      paying for the wrong reason. BatchNorm fits poorly: the data moves as the policy
      does.
    - Bound to 1, whose attention is depth where the relations between cards are, and to
      thinking inside the network (14).
    - The value's cap (2026-12-16): two attention layers with LayerNorm and residual
      connections read more than one mean. Screened for the value in
      [the attention block's shape](../experiments/2026-12-16-attention-block-screen.md), one,
      two and four layers are not told apart, nor 96 wide from 192: depth and width do not
      stand for this value past the block's size.
    - A change of the network: read as a student taught from the record.
21. **The board read by groups.**
    - The state reads one mean over every card the seat sees, up to 160. It cannot say
      how many there were, where, or whether one stood out; the piles' sizes among the
      scalars tell how many.
    - A mean and a max for each controller and place (one's own field and the other's,
      one's hand, one's Graveyard and so on), side by side: a wider first layer of the
      state and nothing else, no change of the input.
    - The control for 1: what attention adds over a board that is not blurred. Read as a
      student taught from the record.
    - **Read offline for the value (2026-12-16): it learns sooner, not more.** +0.0206 ±
      0.0023 of r² over one mean at 20,000 duels, not told apart from it at 80,000 and 300,000
      (−0.0009 ± 0.0014), where attention stays over it
      ([the value's cap](../experiments/2026-12-15-value-cap-offline.md)).

## From a person's games

Read on 2026-12-09: a person's account of nineteen games of the ladder
([Games against persons](../experiments/2026-11-27-series-against-persons.md)), each replayed
exactly as the site played it, at the decisions they pointed to. Batch seven, which played
them, `37m-record` at 4,096 updates and each deck's gen-2 champion where one was at hand were
asked at each. All eight were found, the eighth once the person had named it: two came from
what the input does not give (22), two were made in duels the network had already lost (23),
and four were mistakes in positions still open, of which the deck's champion avoided the three
it could be asked about. The eighth was a monster of 2,300 ATK kept from attacking one of 2,100
in Attack Position, at chances of 12%: batch seven chose Main Phase 2 at 55% against the
attack's 45%, `37m-record` alike, and the deck's champion attacks at 99.7%. Without the other
seat's face-down card, or with the network's Life Points given back, batch seven stays near
even (57%, 37% for the attack): no reason it was shown, only a comparison it had not learned.
Of the ladder's fifteen decks `37m-record` was taught one, and it gave batch seven's answer
at 97.0% of the 1,723 decisions; the champions did at 93.3% of 1,230.

22. **What lingers on a card, and what else no view shows.**
    - The input gives a card's current ATK and DEF, and nothing of an effect that ends
      with the turn or acts at its End Phase. A monster whose ATK was doubled until the End
      Phase, to be destroyed then (Limiter Removal), reads as any monster of that ATK. The
      card that did it is in the Graveyard, but the input keeps neither the Graveyard's
      order nor the turn a card came there.
    - Two of the decisions came from it. Two monsters switched to Defense Position in Main
      Phase 2 against such a monster at 2,800: 98%. In the same view with its ATK put back
      to its printed 1,400, End Turn at 81%. And an effect that destroys a card spent on
      that same monster, which the End Phase was to destroy, at 99.7%, beside two Set cards.
      `37m-record` and the decks' champions answer both the same way (89% to 99.8%).
    - The input to mark a card under an effect that ends at the End Phase, or that will
      destroy it or send it away then. The engine holds both, the effect on the card with
      its reset and the delayed effect; whether its interface can report them to a seat is
      to be found. First, how often such a card is on the field at a decision.
    - A change of the input: a commit in `native/ygo-model-input` and in the projection,
      read on students taught on-policy or on a record of its own.
    - **The cards under an Xyz monster (found on 2026-12-22; shown by the view built that day,
      below, to be used once the champions from nothing are read).** Not before: the champions and
      the network of every
      list they are read beside must see the same. Neither champion's deck plays an Xyz monster, and
      some 16% of its duels meet a list that does. No other view shows them,
      nor how many there are, of either player: the projection keeps them with their monster
      (`Card::materials`), and what builds a view goes through the hands, the piles and the zones
      alone (`Projection::observed`), so nothing reaches the input at `Location::Overlay`. A person
      sees both players'. They tell what the monster can still do: Utopia attacked with none under
      it is destroyed, and Wind-Up Zenmaines stays on the field by giving one up. 105 of the 613
      lists play one, no deck of the pool. In the 1,028 held-out games of the search-taught start
      one is on the field in 153, at 6.9% of the two seats' decisions, the other player's at 2.9%,
      and no view showed a card under it (`analysis/gen-3/search-taught/scripts/xyz_seen.py`).
    - **Everything else a player can tell and no view shows (looked for on 2026-12-22; agreed and
      built the same day, below).** Each layer from the engine's messages to the
      arrays was read for what it drops, and what it drops counted at the two seats' 165,726
      decisions of the same 1,028 games (`analysis/gen-3/blind-spots/`; shares of decisions, then
      of games).
      - *Shown wrong:* the mark of a chained card. The engine names the card before its cost is
        paid, so one that leaves the field or the hand as its own cost keeps its old place in the
        view: the mark falls on another card that lies there now (0.4%, 30%), and the link has
        lost its card's place in all such cases (2.3%, 65%).
      - *In the duel:* which cards each player activated this turn (the other player: 32%, 99%),
        and with them the effects that last. 13 cards leave one on a player and the engine says
        nothing of it, in 380 of the 613 lists (Sangan, Trap Stun); 14 say so and the view drops it
        (Pot of Duality, Cold Wave). Which of its effects a chained card used, and whether it was
        negated (2.9%, 74%). What was declared, chosen or rolled (1.4%, 25%).
      - *On a card:* whether it was Set, Summoned or turned this turn (64%, all) and how long it
        has lain there (a Set card of the other player's, two turns or more: 31%, 88%); its effects
        negated (7.3%, 47%); whose it is where another controls it (4.6%, 33%); what it is attached
        to or holds (2.3%, 16%); its type, attribute or kind where they are not the printed ones
        (2.1%, 6.5%); words or a count on it or on a player (8.3%, 68%); whether the other player
        has seen it, in the hand or face-down (15%, 94%).
      - *Its own remaining Deck*, at every decision (the lists were dropped on 2026-10-15), and a
        known top of a Deck (0.5%, 10%).
      - Nothing is kept from its answers: of the engine's questions with more than one answer, only
        the zone a card goes to does not reach the network.
      - **What they are worth, read two ways, is little.** At the search's 631 large mistakes, each
        against the other decisions of its game and kind, any of the first ten gaps counted is there
        at 177, 170 ± 9 expected. Ahead of what is expected: a monster of the other player's
        Summoned this turn (101, 69 ± 6), one that used its effect this turn (56, 41 ± 5), materials
        of the other player's (26, 18 ± 3), a card of the network's own under the other player's
        control (21, 14 ± 3), a hand card the other player has seen (105, 85 ± 7); some twenty were
        asked, and a sharp moment is not told from a blind one. Of who wins, beyond the network's
        own value, at 107,762 decisions of 17,991 searched games (log loss 0.402, in thousandths,
        in games left out of the fit): the cards activated this turn 1.06 ± 0.18, their number
        0.29 ± 0.11, how long the Set cards have lain 0.22 ± 0.09, what was Summoned this turn
        0.16 ± 0.07, all the counts together 0.65 ± 0.14; the materials, the negated, the attached,
        the words and what the other player has seen, nothing told apart from 0; the seat's own
        remaining Deck card by card 0.03 ± 0.28. The other player's hidden cards, for scale,
        4.11 ± 0.44. A linear reading, of games where neither seat could act on what it was not
        shown: a floor.
    - **Built (agreed on 2026-12-22): a view of the network's own that shows a player's whole
      knowledge of the duel**, `train --seat-view full`, checkpoint format 21
      ([commands.md](commands.md) says what it holds): the mark mended, the materials and all of the
      above but the seat's remaining Deck and the top of a Deck, which nothing speaks for. It is for
      networks trained from nothing once the champions are read. The pilots' view, the bench's
      digest and every network before are as they were, to the bit where it was asked, and none of
      it enters what the rule against repeated commands compares (`Trail::offered`). The input
      before it is the tag `schema-3` of `native/ygo-model-input`.
      - *Where it comes from:* the messages and the refreshes the seat is given, as in a room of
        EDOPro: a shown card's type, attribute and status by the refreshes; what is attached, the
        materials, the counters, the words and the owner by the messages alone, which an account of
        the seat's own keeps (`seat/src/account.rs`). It is held to the engine's own word at every
        decision (`crates/ygo-env/src/told_check.rs`): 178,277 decisions of 800 duels of the
        tournament lists, nothing wrong, after four faults it found were mended. Two more were the
        projection's, with Xyz materials: forgotten when their monster changed hands, and put under
        another monster while theirs was being Summoned. No pilot's view reads them.
      - *The zone a card goes to* is drawn by the seat at random, by no pilot and not by the
        network, for which it would be a decision of noise alone; and not the first free one, which
        would crowd one side of the field. So a network of this view owes nothing to a pilot.
        Gen 3's networks are to owe nothing to one whichever view they take (decided on
        2026-12-28). Should this view be dropped, the seats of the others draw their zones the
        same way: from the start of a recipe, not within a series of runs, whose duels would part
        from those they are read beside. Let to answer for them, a network would have 15% more
        decisions to take, 13.8 a duel with the tournament lists; none of those 613 lists plays a
        card that blocks a zone or counts a column, and eight cards of the pool do; and the input
        names no zone, so all of a question's answers score the same. A seat whose network
        answers for its zones is not the seat it was trained in either: those answers stand in
        its history, and gen 1's network then answered 23 of 483 decisions of ten games
        otherwise. Under rules with Link Monsters the zone decides much, and there it would be
        shown, chosen and remembered.
      - *Its cost in speed:* none (`tools/view_speed.py`: 21,470 decisions of 120 duels of the
        tournament lists, the same in every seat). The library takes as long over a decision as
        with what the seat keeps and its pilot beside it, +0.3% ± 0.6%: what the view adds, 8%, is
        what the pilot took that such a seat does without. The 7M network answers a call of 512
        decisions 15% ± 5% sooner and trains on one 10% ± 2% sooner, each card encoded once and
        29.6 kB a decision in place of 40.3.
      - *What plays or reads a network's games* seats it as it was trained: the search and its
        readings, the exploiters' departures, the saved and the recorded duels, which until then
        seated or read every network as one shown what a pilot is. A world dealt in a search now
        leaves in the other player's hand the cards a seat remembers of it; it could take them out,
        for a network of `--seat-view kept` as well. No search recorded used either.
      - *What cannot teach it:* the games recorded until now, the searched ones and the champions'.
        A pilot placed their cards, and they do not play again in seats that draw their zones: what
        teaches such a network by its answers has to be played by networks of its own view.
      - One run cannot tell a gain under some 1.5 points, and two readings say to expect less: it is
        taken because it is right, not for a gain measured.
      - *A network trained on what its seat keeps can go on with it,* from 2026-12-25:
        `tools/widen_checkpoint.py --seat-view full` gives it the parts that read the rest, beginning
        at 0, and leaves every weight and its optimizer where they stood. Made so, the recipe's
        network at 16,000 updates plays level with its own form against gen 1's: 62.4% where it won
        63.0 with the tournament lists (−0.6 ± 0.4, 1,228 pairs on the same deals), 32.0 where it won
        31.8 with the new decks (+0.2 ± 0.3, 1,104 pairs). So a generation need not begin from
        nothing to have the view.
      - *Its first training,* agreed on 2026-12-23 and put off the same day, until it is understood
        why the networks do not tell their large mistakes from the rule (6): the X-Saber champion
        from nothing again, one seed, with this view and nothing else changed, for whether its
        search finds fewer large mistakes
        ([its record](../experiments/2026-12-23-champion-with-the-full-view.md)). The champions of
        that test and the network they are read beside all see the same still.
      - *Taken for gen 3's recipe,* 2026-12-28: from nothing with Muon the network with this view
        is level with the one without at 500, 1,000, 2,000 and 4,000 updates (55.5% for 55.1
        there, +0.3 ± 0.5), and plays alike by the searched decisions ([its
        record](../experiments/2026-12-26-what-learns-faster.md)): right to have, and no cure for
        the large mistakes. With answers that read the cards one by one it is 1.2 ± 0.5 ahead at
        4,000 (62.0% for 60.8), after nothing at 1,000, and level with it at 16,000 (67.5% for
        66.8, 2026-12-31).
23. **A margin beside the result.**
    - A champion's reward is the duel's result alone: 1 for a win, −1 for a loss, −0.5 for
      a draw (`OutcomeRewardModel` in `ygo_training/rewards.py`). Where every answer leads to
      the same result, none is credited over another. The network's play there is what
      carries over from positions where answers mattered, and nothing corrects it.
    - Two of the decisions were made at chances of 11% and 2% by the network's value head,
      in duels it lost: a second copy of its Field Spell activated over the first, and a
      Mystical Space Typhoon spent on its own Spell, the only cards it could choose. The
      decks' champions answer both the same way (92%, 99.9%). Neither cost a duel, but a
      person reads them as weakness.
    - KataGo's search maximizes, beside the result, a bounded utility of the score's
      margin: an arctangent of its distance from the margin expected at the search's root,
      weighted 0.4 to 0.5 against the result's 1 (Wu 2019, arXiv 1902.10565, appendix F).
      It acts in the search; its training learns the score only as an auxiliary target.
      Ours has no search in training, so here it would be a term of the reward: the Life
      Points' difference at the duel's end, small, beside the result. Once the result is
      settled it is the only thing an answer still changes: damage dealt when losing, Life
      Points kept when winning. In close duels it adds a little signal too.
    - Against: it can trade a duel for Life Points, and it pulls on decks that win without
      damage (Exodia, Destiny Board, the stall decks). It must be small enough to break ties
      only.
    - Read as a change of the champions on the step fork's design: the duels' rate not
      lower, less waste where the network's chances are under a tenth, and the decks that
      win without damage read apart.
    - **Counted on 2026-12-09** (the count of 24): an attack into a stronger monster, lost
      with nothing else happening, comes 41 to 70 times per 1,000 attacks where batch
      seven's value head gives the attacking seat under a tenth, 6 to 10 where it gives
      between a tenth and nine tenths, and about once where it gives over nine tenths, for
      batch seven, `37m-record` and the champions alike. Training on the deck halves it
      where the duel is open (the champions 5.7 against batch seven's 10.2) and not where
      it is lost (70 against 64): what the result cannot tell apart, training does not
      correct.
    - **The stall and burn decks, a caution raised on 2026-12-09.** Few decks of the pool,
      but a margin reads them wrong: a stall deck wins with the other's Life Points
      untouched and pays its own (Final Countdown's 2,000), and a burn deck's cards are
      damage, which a margin credits whether or not it wins the duel. One form, proposed the
      same day, leaves every win alone by construction: the margin counted only in a duel
      lost, a win worth 1 however it was won. That is also where the count finds the waste.
      Either form is read with the stall and the burn decks apart, as the network's decks
      and as its opponents'.
    - **A credit for the cards kept through a duel, built on 2026-12-29** (`train
      --reserve-weight 0.2 --reserve-of hand|lead`): a fifth of the reward goes to the cards in
      the seat's hand at the ends of its own turns, three at the most, or to its lead over the
      other player in cards, and the result keeps the rest. A strong person ends their turns with
      some three cards in hand against the goat network and wins, and a person who learned the
      format there came to keep more as they won more. To be read on the goat lists beside a run
      without it, for the way it plays before its strength ([its
      record](../experiments/2026-12-29-a-credit-for-cards-kept.md)).
    - **The cards left at the duel's end, three tenths of the reward, read on 2027-01-02**
      ([`margin`](../experiments/2026-12-25-what-changes-the-play.md)): a champion of Blackwings
      as strong at 2,000 updates, −0.1 ± 0.4, which uses Kalut 29 times in 100 duels for 41 and
      plays alike in all else. Not taken: the correction for waste does more, and costs nothing.
24. **Known mistakes, told in training.**
    - Some answers are mistakes by the seat's own view alone: an attack into a stronger
      face-up monster in Attack Position, with nothing of the seat's able to change the
      battle and nothing of its own set off by the loss. One of the decisions was such an
      attack (2,000 into 2,400, at 81%); the deck's champion goes to Main Phase 2 instead
      (94%).
    - Proposed on 2026-12-09: patterns known to make no sense told to the network in
      training.
    - Not a filter. The invariant keeps every legal answer, losing battle targets named
      among them (`AGENTS.md`); a signal in training leaves every answer offered, and an
      exception the result rewards can still be learned. The exceptions are real: Machina
      Fortress destroyed by battle destroys a card, and a DARK or LIGHT monster in the
      Graveyard pays for a Chaos monster. So the mark is the engine's, from what the seat
      sees: the battle played on with the other seat passing, the seat offered nothing that
      changes it and nothing of its own activating. The card-script records tell which
      cards can change a battle or act on their own destruction (11).
    - First, how often: such answers counted in batch seven, `37m-record` and the
      champions on the evaluation suites' duels, each with its cost by the value head (the
      chances before and after). Where the champions avoid them and the student does not,
      the cure is the distillation, not a signal.
    - **Counted on 2026-12-09.** Batch seven, `37m-record` and each deck's champion played
      the same 1,312 duels a network against batch seven: two decks of each cluster among
      the 256 teachers' and the ladder's nine with a champion, sixteen deals each from both
      seats. Each duel's record was replayed, and an attack counted where, at its
      declaration, the target was face-up in Attack Position with more ATK, and by the
      seat's next command nothing had changed but the attacker gone to the Graveyard and
      the seat's Life Points less by the difference.
      - Such attacks: 5.4 per 100 duels for batch seven, 3.7 for `37m-record`, 3.5 for the
        champions, each costing 6 to 10 points of the network's chances by its own value
        head.
      - Nearly nine in ten lacked 300 ATK or less, about half only 100: close comparisons,
        which a board read as a mean blurs (1, 21).
      - Where the duel is open (batch seven's value head between a tenth and nine tenths),
        per 1,000 attacks: batch seven 10.2, `37m-record` 7.6, the champions 5.7. Batch
        seven less the champions +4.5 ± 1.7, `37m-record` less the champions +1.9 ± 1.6,
        by bootstrap over the decks. The student keeps part of the champions' cut, not
        told apart from all of it or half.
      - The two wasted plays of the person's account are rarer: a removal with only the
        seat's own cards to choose, 3 to 7 in 1,312 duels; a Field Spell over its own copy,
        7 to 16, some on purpose (another once-per-turn use).
    - Then the signal: a small penalty in the reward when one is played, or a small pull
      away from the marked answers in the policy's loss. Read as a change of the champions
      on the step fork's design: the marked answers fewer, the duels' rate not lower, and
      the marked answers the champions keep playing read apart, as the exceptions they may
      be.
    - **Set aside on 2026-12-09, once counted.** The attacks cost about 0.2 to 0.5 points
      of the duels' rate in all, by the networks' own value heads; the champions already
      halve them where the duel is open, and the rest come where it is lost, which the
      margin (23) is for. The two wasted plays are rarer still, and a Field Spell over its
      own copy is sometimes meant.
    - **Taken up again on 2026-12-29, as hints in the input, and held until there are more of
      them.** A mark beside an answer that says what comes of it by the numbers both players see,
      and leaves the answer and its exceptions to the network: no ban and no penalty. One alone
      would bring little, so they are collected here first, each with what is known of its worth:
      - An attack's result against each target: wins or loses by how much, no damage. As a rule
        over the network on the Blackwings it was the first change in 869 duels of 16,000 and won
        44.8% of them for 39.5 ([2026-12-28](../experiments/2026-12-28-rules-over-a-network.md)).
        In 400 duels against itself on the tournament lists the older recipe loses 78 attacks so
        at 32,000 updates, the one that reads the cards 34 at 16,000, gen 1's network 40; without
        the monsters that gain by it (Wind-Up Zenmaines, Reborn Tengu and their like) 49, 26 and
        31.
      - Damage that ends the duel, a boost in hand counted: Kalut for the last damage was the
        first change in 928 of those duels, 99.4% won for 93.4.
      - A trap spent on a monster whose work is done, a Gadget or Machina Gearframe after its
        search: named by a strong person, who let them by. In the network's own hands passing
        there loses, −6.4 ± 3.5 points over 15 moments ([holding an
        answer](../experiments/2026-12-29-holding-an-answer.md)): not to be marked as a mistake
        before that is understood.
      - The other side of the first (2027-01-01): a trap spent on an attack that fails anyway.
        The third preview, holding a trap that answers attacks, hardly looks at who would win the
        battle: with other real monsters in the attacked one's place the chance it gives the trap
        moves by 3.5 ± 0.7 points between an attack that wins and one that fails
        ([record](../experiments/2027-01-01-waste-in-most-worlds.md)). One mark, how the battle
        ends as it stands, told at the attack and at the window it opens, would say both.
        Counted in a strong person's 71 duels it is rare: 10 of the networks' 263 attacks fail as
        they stand, five of them for no plain reason, for 9 of the person's 338, and the one trap
        a network could have spent on such an attack it kept. Not worth a run by itself.

25. **A play its own value head reads as worse.**
    - Read on 2026-12-10, from a person's notes on games in Beat Claudi-oh's lobby against
      two networks of `model/ladder-champions`, Machina's and the Verdict's. The lobby keeps
      no record of its duels, so neither note could be replayed; each was looked for in
      duels of our own.
    - In the Machina mirror the person won eight games of ten, and the network played Dark
      Hole on a lone Gadget. Machina's champion and batch seven each played Machina against
      batch seven in 512 duels of the mirror and 512 against decks drawn from the 256
      teachers', on the same deals, each from both seats. Every Dark Hole the network played
      was read with its chances by its own value head, at the activation and at the seat's
      next command once the Spell resolved.
      - On a lone monster, in the mirror: the champion 79 times (21 on a Gadget, 27 on
        Machina Fortress), batch seven 74, chosen at about 0.9. The value head reads the
        position after it 6.3 ± 1.1 points of chances lower for the champion, 4.0 ± 0.8 for
        batch seven. On two monsters or more it reads no loss (+0.9 ± 1.5, +0.6 ± 1.2), nor
        on a lone monster against the pool's decks (+0.5 ± 0.8).
      - If the head is right, about a point of the mirror's rate for the champion and half
        a point for batch seven. It is the head's reading once the Spell resolved, not a
        comparison with keeping the card; the duels played on from each such decision both
        ways would measure it.
      - The policy plays, as often in the champion as in batch seven, what its own value
        head reads as worse. The network does not lack the knowledge but a way to act on
        it: at play, one answer looked ahead (the search at play, below); in training, a
        step toward the answer the value head rates best once it has resolved.
      - That step fits the surprise of 9 in KataGo's own form: a decision weighs by how far
        the network's prior is from an improved target, there its search's answer, here
        the value head's reading of each answer once resolved. As 9 is designed, a
        student's surprise is its distance from its teacher, and that is nothing here: the
        champion plays the same Dark Hole. Reading the head after each answer costs a step
        of the engine and a pass of the network for each answer; first, whether the head
        is right.
      - Where it comes from, and why it stays: the pilots' rule, copied (27), and the
        pool's decks, which reward it (26).
    - The mirror itself: Machina's champion won 48.8% ± 2.0 of the mirror's duels against
      batch seven, −1.2 ± 2.0 points from batch seven's own 50%, and 88.7% against the
      pool's decks on the same deals, +3.1 ± 1.7 over batch seven. Its gain is against
      other decks: it met its own in 0.22% of its training's duels, as gen 2 draws a
      champion's opponents. Whether gen 2's other champions gain in their mirrors is not
      measured; the lobby seats each with its own deck, a mirror one pick away.
    - Not found: the Verdict champion, Pot of Duality its only card at 2,000 Life Points
      against a monster of 2,000 ATK, took Skill Drain over Goblin Attack Force (2,300 ATK,
      which it could Normal Summon) and lost to the attack. The position was rebuilt by a
      list's rule (`YGO_EXTRA_DECKS`) at the network's Standby Phase of turns 5, 7 and 9 in
      six deals against Machina's pilot: both fields cleared, Pot of Duality alone in hand,
      Skill Drain, Goblin Attack Force and a third card on top of the Deck, Gene-Warped
      Warwolf on the other side, with Solemn Judgment or Mystical Space Typhoon the third,
      and with two cards Set on the other side. In all 45 positions reached, the Verdict
      champion, batch seven and `37m-record` each took Goblin Attack Force at 99.6% or more,
      Skill Drain at 0.01% or less. The real board held something these did not.

## The decks

26. **The decks' quality, the network's and its opponents'.**
    - Agreed on 2026-12-10 to be essential for gen 3. A deck that cannot come back from a
      lost card does not punish a play that wastes one, and so teaches it: Dark Hole on a
      lone monster (25) pays against it.
    - The pool's 546 decks by strength, a deck's win rate across the pool
      (`tools/deck_clusters.py`). The 475 game decks average 0.48 and are 88.6% of a
      champion's opponents as gen 2 draws them, each cluster alike (Machina's draw, lot 31).
      The 73 decks of 0.7 or more are 11.8% of it, the 15 of 0.8 or more 2.4%, and the
      ladder's fifteen 2.3%. Machina's own strength is 0.87.
    - In the duels of 25 against the pool's decks, by thirds of the opponent's strength,
      Dark Hole on a lone monster reads +2.9 ± 1.4 points of chances against the weakest,
      +1.0 ± 1.0 against the middle and +0.7 ± 1.0 against the strongest (Machina's champion
      and batch seven together); in the mirror, the strongest deck of all, −6.3 ± 1.1 and
      −4.0 ± 0.8. The pool's usual opponent rewards the play.
    - A measure meets every deck alike, as training does, so the pool's rate is mostly its
      game decks. Strong decks are read apart: those of 0.7 or more, and the ladder's.
    - In our own runs, what an exploiter gained stayed in its pairing (2026-11-28). Whether
      strong opponents teach play in general, or only their own pairings, is the first
      thing to read.
    - Read as a change of the champions on the step fork's design: the opponents drawn by
      strength, the mirror's share as it is. Beside the pool's rate, the strong decks apart
      and the plays of 25: the mirror's lone Dark Hole fewer with no more duels in the
      mirror would be play learned in general. How to draw by strength, and whether the
      decks a student plays are drawn so too, is the design's question.
    - How the decks themselves are made better is open (2026-12-10). One source needs no
      design of ours: the 252 complete tournament lists of September 2010 to September 2011
      in `analysis/meta-decks-2011/decks.json`, gathered for the deck variants' record
      ([2026-10-22](../experiments/2026-10-22-deck-variants.md)): decks built to win, in
      the format the pool plays. Measured first as the pool's decks are, to place them
      beside the game decks.

## Where gen 3 starts

**The order of work**, set on 2026-12-25:

1. What makes the network's large mistakes, and what changes them. They stand in every network searched so far,
   whatever its size, its view or its opponents, and go only slowly with more of the plain training. The cards
   it spends for nothing are a second thing, which practice stops touching after 8,000 updates: about one a
   game, at 32,000 as at 8,000, and as many once a theme's champion is made. One change at a time is tried on
   such a champion
   ([2026-12-25](../experiments/2026-12-25-what-changes-the-play.md)).
2. Then what gen 3 trains: a champion a theme (31), decided on 2026-12-30, begun from the network of every
   list, on a pool widened to the cards the tournament lists leave out (33). From gens 1 and 2 the leaning is to distil them afterwards into a bigger network: one
   network of so many decks learns each with the noise of all the others. A network taught by two champions keeps 0.89 of
   their points and 0.79 of their fall in large mistakes, for a thirtieth of the duels
   ([2026-12-25](../experiments/2026-12-25-what-a-student-keeps.md)); at even standings the
   champions themselves erred little less (0.07 ± 0.04 a game), so what is carried is mostly
   strength.

27. **No copy of the pilots: from nothing, or from gen 2.**
    - Proposed on 2026-12-10: gen 3 starts from no copy of the pilots. Their rules still
      show two generations on. Dark Hole on a lone monster (25) is their shared rule
      (`main_phase` in `native/ygo-policies/crates/ygo-policies/src/staples.rs`: when it
      takes at least what it costs, and the other side has two monsters or more, or a
      stronger one, or the seat's own field is empty; Machina's pilot has no rule of its
      own), and 69 of the champion's 79 (batch seven's 67 of 74) came with the seat's own
      field empty. A copy of rules also leaves a policy sure of its answers: the search
      found four fifths of its gain behind answers the network gives under 5% (6).
    - Where that sureness was made, read on 2026-12-11
      ([the record](../experiments/2026-12-11-lineage-sureness.md)): by the copies. At the same
      decisions the pilots' copies are the surest networks of batch seven's line, and the
      seventy-one's copy grew surer for its last seven eighths of updates, choosing no
      differently. PPO kept the deepest sureness and deepened it only at chain windows. The
      batches loosened it most.
    - Agreed on 2026-12-11, once that was read: no copy of the pilots to start from. At today's
      speed the time it saves does not pay for the sureness it leaves. Imitation stays for
      distillation. There a student learns its teachers' probabilities
      (`_teacher_cross_entropy` in `ygo_training/optimization.py`), which draws it to their
      sureness and not past it. Both copies of batch seven's line imitated first choices.
    - The copy saves little. ygo-agent's trainer, from nothing on our card, passed our
      Blue-Eyes pilot in its mirror after 28,000 games, and scored against the pilots what
      their released network scores after 356,000
      ([2026-10-10](../experiments/2026-10-09-ppo-with-a-head-that-predicts.md)). A third
      of a lot of champions is about a million duels in an hour and a half on the
      development machine.
    - In gen 2's recipe the pilots play no duel of training: every duel of a champion is
      against batch seven held (`--self-play-duels` as many as `--duels`). They are in the
      networks through where those began.
    - A network from nothing starts without a leaning (measured on 2026-12-10,
      `analysis/blank-bias-2026-12-10/`). Five, made as `train` makes one by its seeding and
      PyTorch's own initialisation, were shown 35,413 decisions of 150 duels between decks
      of the pool drawn at random, the pilots playing both seats, 3.8 answers a decision on
      average. Their policies' entropy is a uniform choice's to three decimals: in 95
      decisions of 100 the top answer is within 4% of a uniform chance, and the likeliest
      within 8% of the least likely. By the answer's kind or its place in the list none is
      favoured by more than 3%, and in no direction the seeds share (their biases by kind
      correlate at +0.10). Their value heads give 0.48 to 0.52 by seed, alike at every
      decision. Batch seven's entropy on the same decisions is 0.29 of a uniform choice's.
    - Agreed on 2026-12-11: from nothing, not from gen 2.
      - Gen 2's networks descend from the copies and carry their sureness. It reaches cards
        they never trained, and PPO on the same decks does not take it away. A student
        distilled from them is drawn to it.
      - Gen 2 stays what the run from nothing is read against, and the release.
      - Until then this was open: from nothing, or from gen 2, continued as the plan above
        has it or distilled. A network taught by gen 2 learns the pilots' rules as gen 2
        plays them.
      - For a start from nothing: OpenAI Five's Rerun, trained from nothing with the final
        settings, won 98% of its games against the network carried through the earlier
        ones, on about a fifth of its compute (Berner et al. 2019, arXiv 1912.06680).
      - Against: a network taught from nothing by the same pool learns the same lessons, so
        26 comes first or with it. And the cost is past the pilots' level: ygo-agent's
        released network of 32 decks took over a hundred million games, and a champion of
        gen 2 is about half a million duels (960 updates of 520), of some five hundred.
      - Read: the run from nothing, staged over weeks and continued while its curve can
        still cross. The floor's arms (6) were to come first; they were set aside with the
        agreement above. A gen 3 of another shape (1, 2, 15, 20, 21) carries no weights over
        in any case.
      - The run's measure, agreed on 2026-12-10: how many duels a network from nothing
        takes to reach gen 1's strength and gen 2's, with neither in its training, no duel
        against them and nothing taught by them, so that it does not become their
        exploiter. It plays itself, and in a fifth of its duels its past selves (agreed on
        2026-12-12), drawing their answers: past selves at their first choice were not told
        apart from them at 8,000 updates, at play or by the search, which finds three
        quarters of either's large mistakes in the other
        ([2026-12-15](../experiments/2026-12-15-past-selves-first-choice.md), read on
        2026-12-17). It is read at each doubling of its duels against batch seven, gen 2's
        student and each deck's champion of gen 2 on its own deck, and the pilots, when it
        passes them being what the copy saves at the pool's scale; the strong decks apart
        (26).
      - A pilot run, proposed on 2026-12-10: the run from nothing on the tournament lists of
        26 alone, a small pool of strong decks, measured so. Of `decks.json`'s 515 lists,
        276 are whole (every main and Extra Deck card resolved). They are a few archetypes:
        by their main decks' cards, nearest to 33 of the pool's decks, most to Quickdraw
        Plants (56), Six Samurai (29), Blackwing (28), Verdict (26), Gravekeeper's (21),
        X-Sabers (19), Machina (18) and Agents (13), at a median Jaccard of 0.34. 93.3% of
        their slots are cards some deck of the pool holds, 86.1% cards of the 71 named decks.
        Batch seven met the rest in no training, at about two points a copy (Darker Than
        Black, [2026-10-19](../experiments/2026-10-19-darker-than-black.md)). So the
        decisive reading, agreed on 2026-12-10, is where batch seven is at home: the pool's
        own lists of those archetypes, which the run from nothing never plays. On the
        tournament lists it is read beside, without a mark.
      - Its record, agreed and built on 2026-12-11:
        [A network from nothing, on the tournament lists of 2010-11](../experiments/2026-12-11-from-nothing-tournament-lists.md).
        It trains on 613 lists of official events (YCS, WCQs and national
        championships, Worlds, regionals; shop events left out as of unknown strength,
        agreed on 2026-12-11) that hold no card that names a card: 209 of a collection,
        checked against their sources on a sample of 23 and against DuelingMeta's top cuts,
        and 404 of those top cuts the collection lacked. It is read on the pool's lists of
        the archetypes those lists genuinely play.
      - Its arms, agreed on 2026-12-10: first among gen 3's tests, as the ones likeliest to
        change what the network becomes. Several at once on each machine, as the lots fill
        one, compared at equal duels; the baseline carried as far as gen 1's own training,
        some 80 million duels by the count used that day. Both machines make about a million
        duels an hour of this kind, so a week holds some 140 million, shared by the arms. A
        single arm takes a whole machine through the ring (10), on main since 2026-12-10. A
        lone run from nothing, four side by side and a ring of the four are timed on the
        CUDA machine once the distillation of every deck is measured (agreed on 2026-12-11;
        `experiments/commands/ring-timing.sh`).
      - Once as strong as gen 1, it is the first opponent from outside batch seven's
        lineage. Gen 2's champions train against batch seven and are read against it. Read
        against each other they meet most of batch seven's habits again, so a gain that
        holds there does not tell strength from what exploits those habits: set aside on
        2026-12-10, not run. A champion's edge read against the network from nothing does.

28. **The speed from nothing, at the same decks: an ablation.**
    - Noted on 2026-12-13 as a possible ablation, not agreed to run.
    - Why. The run from nothing's seed B, at 16,000 updates (8.32 million duels, about a day
      of the development machine's card), is level with batch seven where a list lies as
      near the one side's training as the other's: 49.3% ± 1.7, and 47.0% ± 1.9 against gen
      2's student. Read on the 50 lists neither side trained on, each game fitted on its two
      lists' nearness to each side's training and read where the nearness is equal, with
      errors by a bootstrap over the lists
      ([its record](../experiments/2026-12-11-from-nothing-tournament-lists.md)). On the
      pool's own lists of those archetypes, where gen 1 and gen 2 are at home, it is under
      batch seven (43.4%) and under each deck's champion of gen 2 (39.6%).
    - But it learned narrower decks. Its 613 lists hold 648 different cards, and a list
      shares 80% of its cards with its nearest other (the median); the pool's 546 decks hold
      3,265, sharing 31%. Its speed may be the narrower decks', not the start's.
    - The deciding test waits for gen 3's champions (agreed on 2026-12-13): each made by gen
      3's own recipe, not a copy of gen 2's, which what gen 3 learns may better, and read
      against gen 2's champion of its deck.
    - The ablation could tell sooner, at matched variety: a run from nothing on the fourteen
      decks of `fourteen-decks` ([its card](../models/fourteen-decks.md), released on
      2026-10-28), read head to head against that network on its 196 ordered pairings. Both
      play at home, on the same decks and cards, and the duels the run takes to reach it
      compare with that network's whole making, the pilots' copies included: about 10.4
      million. Its fourteen champions took about 7.0 million (960 updates of 520 duels each,
      the pilot imitated from scratch and then PPO), their copy from scratch about 1.2
      million (2,240 updates) and its PPO about 2.2 million (4,320).
    - Agreed on 2027-01-02 in a smaller form: gen 3's recipe from nothing on five of gen 2's
      decks, against gen 2's own champions of them ([its
      record](../experiments/2027-01-02-the-same-decks-by-two-generations.md)).
    - Not seed B against it on lists neither trained on: it knows 293 cards, 61.9% of those
      lists' card copies, where seed B knows 95.6% and batch seven 95.7%. Its own decks are
      its home.
    - Gen 3 trains on strong decks by design, lists placed at official events (26, 27). The
      fourteen are the pool's decks, not tournament lists, and some are weak: Burn,
      Spellcasters and Crystal Beasts win 29.7% to 43.1% against the pilots as
      `fourteen-decks` plays them. That could change what the ablation reads, so beside the
      speed it tells whether the strong decks bear on it.
    - Its recipe is gen 3's, once the run from nothing settles it, as for the champions
      ([the long run of both dials](../experiments/2026-12-13-both-dials-long-run.md)). Read
      at each doubling of its duels, some 3,000 games a point (16 a pairing).

29. **A yardstick at gen 3's home: October's recipe on fourteen of the lists.**
    - Noted on 2026-12-13, not agreed and not for now.
    - Why. Gen 3's runs are read against networks made elsewhere: batch seven, gen 2's
      student and champions, the pilots and `fourteen-decks`, all at home on the pool's
      decks, where a run on the lists plays away; and against seed B, gen 3's own line,
      which a change of recipe makes again. A network made once by a fixed recipe on lists
      gen 3 trains on would be a yardstick at gen 3's home that no change of its recipe
      asks to make again: each run read head to head on its lists, both at home and both
      knowing the cards, without training new opponents for every recipe.
    - The recipe, fixed: that of `fourteen-decks` ([its card](../models/fourteen-decks.md)).
      Each list's champion from its pilot's copy (240 updates imitated from scratch, then
      720 of PPO), the fourteen copied into one network from scratch (2,240 updates), then
      PPO on the fourteen (4,320): about 10.4 million duels, about one run of gen 3 to 16,000
      updates (8.32 million), made once. Fourteen strong lists of fourteen archetypes, among
      those gen 3 trains on (26).
    - The pilots are its cost: fourteen written for the lists, as each deck of
      `fourteen-decks` had its own. The policies give a list from outside the pool their
      generic policy (`crates/ygo-env/src/episode.rs`), and another deck's pilot plays the
      cards it was not written for as it can: either would make it another recipe. A list
      of an archetype the pool has could start from that deck's pilot: 304 of the 613 lists
      share at least 40% of their cards with a deck of the pool, on 24 decks (Quickdraw
      Plants 89, Six Samurai 38, Blackwing 33, Gravekeepers and Machina 19 each); only 80
      share 50%, on 11 decks.
    - What it reads: a run of gen 3 at its points on the 196 ordered pairings of the
      fourteen lists, a few minutes a point, as against `fourteen-decks` now
      (`experiments/commands/from-nothing-fourteen.sh`, agreed on 2026-12-13). The deciding
      test of gen 3's champions against gen 2's stays as it is (28).
    - Two uses, told apart the same day. Between gen 3's recipes, in relative terms: each
      run read against the yardstick, and the differences between the runs read, not any
      one reading's level. Made for its fourteen lists alone, the yardstick specialises on
      them, at home there as `fourteen-decks` and seed B are on theirs, but for runs on the
      same lists that offset is the same and cancels.
    - Between gen 3's recipe and October's, the offset counts, and needs a calibration: one
      model of gen 3's recipe, made once on the same fourteen lists and read against the
      yardstick, at matched variety. That is 28 at gen 3's home, on strong lists; beside 28
      on the pool's decks, it would tell whether the decks' strength bears on the speed.

## Once the recipe is settled

30. **More cards than strong decks hold.**
    - Noted on 2026-12-13, not for now: the recipe and its candidates come first, longer
      runs and more decks after.
    - Why. Gen 3 trains on strong decks by design (26), and strength gathers on few cards:
      the 613 lists hold 648 different cards, where the pool's 546 decks hold 3,265. Their
      side decks, which the staged lists leave out, add little: in the 209 staged lists
      from the collection (the other 404 are DuelingMeta's, not read), the side decks hold
      61 cards their Main and Extra Decks do not, 17 of them outside the pool, in 560 of
      their 3,077 copies. Lists placed at events run out long before the cards do.
    - **Strategies as well as cards, a limitation accepted** (2026-12-22). The lists hold 596 of
      the 4,059 cards the game's list names, 15%, and what a network meets is their strategies
      alone: it learns neither the other cards nor how to play against other kinds of decks. Fair
      while the search is for a good recipe, not yet for a good generalist; what gen 3's readings
      say of a recipe, they say of play among these decks.
    - Ways, none designed:
      - Later formats, not older: power creep makes the older ones weaker (made clear the
        same day). After the lists' year come the Xyz formats, to Pendulum's rules in 2014:
        EDOPro's second Master Rule, which differs from the first, the one the duels play,
        by one old ruling of ignition priority, and allows Xyz monsters, which the first
        forbids (`DUEL_MODE_MR1_FORB`). The pool holds none; the lists hold 11, from the
        period's last weeks; the seat's view has a place for Xyz materials, which nothing
        fills yet (22). Each format's decks would outclass those of the year before, so
        formats would be mixed by drawing a duel's two decks from the same format, never
        across them. Cards beyond the game's list play as they are, as 52 of the lists' do;
        only naming them, where an effect asks for a card's name, would need the names a
        seat may give widened (`announce::nameable`, the game's cards since 2026-11-12).
        Each format still holds few strong decks.
      - Weaker decks for breadth beside the strong for play, at a share and in a seat to be
        read: a weak opponent rewards plays a strong one punishes (26).
      - A network that reads a card it never trained with, as format 16 tells a card's
        description and hides the identity of every card not trained on: not told apart on
        decks outside training at thirteen decks' scale (+0.5 ± 0.5, 2026-10-18). The cards
        each side knows now give a cheap measure of it: about 0.2 points of share for each
        point of a deck's copies a side never trained with, read on `fourteen-decks`
        against seed B (2026-12-13, `tools/card_knowledge.py`).
      - Lists players built for the games the pool's cards come from (noted on 2026-12-14):
        the GameFAQs boards of the World Championship and Tag Force games hold many threads
        of advice on building decks, niche lists to start from and improve on. A list built
        for World Championship 2011 holds only cards a seat may name: the game's list
        (`data/wc2011.lflist.conf`) holds 4,059 cards, 794 of them in no deck of the pool.
        But GameFAQs' robots.txt refuses Anthropic's crawlers and other AI crawlers (read on
        2026-12-14), so its lists are not gathered by program. Decks would be built by hand
        on the threads' advice, inspired by their lists rather than copied (the plan the same
        day). Not to the game's limits: in training a banned card is fair game, short of
        those that make no sense in the format, as Pot of Greed in 2011's (the same day).
        The game's list forbids 53 cards, limits 66 and semi-limits 18, and the duels hold
        no deck to it: 331 of the pool's 555 decks pass its limits, 276 with a forbidden
        card, 47 of the 53 among them (Heavy Storm in 193, mostly a copy a deck; Pot of
        Greed in 28). It forbids cards most games of its years allow (made clear the same
        day), Heavy Storm for one, which 223 of the 613 lists run, a copy each. Nor do the
        duels hold a deck to its cards: the 613 lists hold 52 beyond it (T.G. Striker,
        Nimble Sunfish and Infernity Barrier among them), which play as they are, though a
        seat cannot name them where an effect asks for a card's name (`announce::nameable`).
        That is seldom asked: no list of the 613 runs a card that names one, and 7 of the
        pool's 555 decks do; a network naming one of some 4,000 cards would hardly hit. The
        games the pool's decks come from name with the hidden cards in view, which a seat
        may never do. Nor does EDOPro give a shorter list: the engine sends only a filter of
        the legal names, and EDOPro's window searches every card of its database that passes
        it by the name typed (read in its source on 2026-12-14). A shorter list a seat could
        give legally, the cards it has seen in the duel, would change the rule of 2026-11-12,
        and is not worth it while no list names a card. A belief head read at play would
        give one too: its guesses of the other player's cards (3).
        So a list for EDOPro's deck editor would forbid only the cards kept out. Posters' names stay
        outside the repository, as the tournament records' do.
      - Decks built by a program for strength, the most open of them (sketched the same
        day). An archetype that never placed at an event still has a best build, far
        stronger than its game deck. The network judges: a candidate played in both seats
        against strong lists, a few hundred games each. Candidates come from changing a
        card, its copies or a package of a list or a deck of the pool, and the best deck is
        kept in each niche, an archetype or a strategy, so the search spreads instead of
        converging on one deck (a search for quality and diversity). Then trained on, judged
        again and searched again: a league of decks.
      - What makes it hard. It judges a deck as the network plays it, so it needs a strong
        network, and it finds the network's holes as the exploiters did. A card the network
        never trained with looks weak (about 0.2 points a point of copies), so the search
        shuns the very cards it is for, unless candidates are trained on before they are
        judged or the network reads cards. A search for wins finds stall locks and loops
        (the cut duels' Cloudian and Destructotron) unless a cut duel counts as a loss. A
        deck strong for two networks is likelier strong in itself. 10,000 candidates of 200
        games are some 2 million games, about 30 hours of the development machine's card at
        the unseen reading's pace; a model that tells a deck's result from its list, taught
        on the decks judged, could screen candidates first. A first probe: the slots in
        which an archetype's lists differ, searched over the pool's cards, the variants
        against the lists they came from.

31. **Champions of the lists: one deck at a time.**
    - Noted on 2026-12-22, to take once the recipe is settled. A first test of it designed, agreed
      and queued the same day ([its record](../experiments/2026-12-22-champion-from-nothing.md)).
      Beside its marks it tells how soon and how far a champion passes the network of every list,
      whether the rare deck gains more than the common one, whether either is still rising at its
      end, and what the search still finds in a champion: as much as in the network of every list,
      and the mistakes they share do not come of learning many decks at once. Each deck's first
      champion goes on to 16,000 updates, that network's own length, before a second is made
      (agreed on 2026-12-23): whether it goes past that network or levels off with it. It is
      searched again at 8,000 and at 16,000, and the two decks' searches are read side by side.
      Read whole on 2026-12-25: learning every list at once costs a common deck some 10 points and a
      rare one 24 after as many duels; from nothing a champion pays for its duels only with the rare
      one; begun from the network of every list it is 4.2 ± 0.4 points better for a quarter of them;
      two seeds land within 0.6 points; and the search finds a third to three fifths less in a
      champion once it has had 16,000 updates, soon with the Heralds and late with the X-Sabers.
    - **A champion a theme, added one at a time** (preferred on 2026-12-24; [its
      test](../experiments/2026-12-24-theme-champion.md), read on 2026-12-25). Champions are trained
      apart, so a new deck, or a new cluster of them, costs one champion more and not the network of
      every list trained again. In its seat sit the lists of a theme, a cluster's, rather than a
      single one: its duels are named by a file of pairings, so that only the file changes. For the
      common themes it does not pay: X-Sabers' and Blackwings' gained 5.2 ± 0.7 points in 4,000
      updates from the network of every list, which would gain 8.0 itself in what eleven of them cost,
      and it is behind at 500, 1,000 and 2,000 updates too. It covers a list of its theme that nothing
      trained on, and its large mistakes go slowly (one in eight fewer at 4,000). What is left to a
      champion is a theme that is new or rare: the Heralds' gained 16.6 points in 1,000 updates. Whether
      a theme's lists have to sit there is open: one list's champion, from nothing at 16,000 updates,
      kept half of its gain with 23 other X-Saber lists, but after 1,000 updates from the network of
      every list the theme's was no better with them than one list's.
    - **Gen 3 is made through champions** (decided on 2026-12-30). What spoke against them for
      the common themes is the machines' time, not their play: a champion is stronger with its
      theme than the network it begins from, and errs less. They are easier to use again than one
      network of every deck. Some weeks of training are accepted for the final gen 3, so the
      network of every list is trained first and a champion a theme is begun from it. None of it
      starts before there is a plan for better play.
    - **From nothing.** Gen 3's champions are made by gen 3's own recipe (agreed on 2026-12-13,
      28), which begins from nothing. Gen 2's were continued from batch seven, a trained network
      of every deck, so what was read on them is of one deck *and* of a trained start, and says
      less here.
    - Why. Learning many decks and pairings at once has been a large limit where it was read.
      Gen 3's network plays 613 lists in both seats, some 376,000 ordered pairings, about 22 duels
      each in 16,000 updates; a champion of one list has 613, some 800 duels each in 960 updates.
      `fourteen-decks` won 52.0% ± 0.4% against `seventy-one-champions` on its decks' pairings
      (12); a champion of gen 2 gained +5.44 ± 0.31 points with its deck in 960 updates
      ([2026-11-16](../experiments/2026-11-16-champions-against-clusters.md)).
    - **Its opponents' share, by cluster.** The lists gather on a few decks. Joined where they
      share half their Main Decks (average linkage, read on 2026-12-22,
      `analysis/gen-3/lists-clusters`), the 613 make 60 clusters: the largest, X-Sabers, 93 lists
      (15%), the five largest 46%, the ten largest 68%, 16 of a single list. Met each list alike,
      five kinds of deck would take almost half of a champion's duels, so its duels would be
      shared by cluster. Read in gen 2, where the clusters held 21 to 53 decks each: not told
      apart from each deck alike (−0.02 ± 0.26). It costs nothing, and the lists are more uneven:
      each cluster alike would give the 34 of four lists or fewer, 10% of the lists, 57% of the
      duels, so the design shares them by the square root of a cluster's lists (29%).
    - **The network of every list learns the rarer kinds less.** From 500 to 16,000 updates five of
      them gained 35 points against batch seven with the two largest kinds and 23 with the kinds of
      a single list, +1.3 ± 0.5 points for each doubling of a kind's lists; at 16,000 they play the
      first 32 points better than batch seven does, the last 11 (`analysis/gen-3/lists-clusters`,
      read on 2026-12-22; a rare deck may also be a harder one). If a champion gains with a rare deck
      and not with a common one, that network's own duels shared by kind is the lever to weigh, not
      champions.
    - **Size counts for less**, as far as it was read: twice as wide, a champion was not told
      apart (+0.24 ± 0.22, [2026-11-25](../experiments/2026-11-25-wide-champions.md)), where a
      student of 256 champions kept 0.78 of their gains at 16M and 0.85 at 37M, taught the same
      duels. Champions at 7M, and the room for the network that holds them all.
    - **It may outgrow its opponents**, from nothing most of all: playing itself, its deck is in
      every duel and each other list in one of 613, so the lists it meets may be played ever worse
      than its own. What gen 2 read, from a trained start:
      - learning both seats, the network's play in the other one grew too, by 3.47 ± 0.21 points
        over a run where its own deck gained 6.00 ± 0.22
        ([2026-11-26](../experiments/2026-11-26-champion-other-seat.md));
      - an opponent some five points stronger, held, made no stronger champion in 960 updates
        (−0.21 ± 0.13, 8);
      - trained sixteen times as long against batch seven held, a champion went on gaining 1.75
        points a doubling against it, and was no harder to exploit: an exploiter gained +9.82 ±
        0.29 points against it, +7.35 ± 0.28 against itself at 960 (5).

      Ways, for once it is read to:
      - The champion continued from gen 3's own network of every list rather than begun from nothing:
        its opponents are played at that network's strength from the first duel. Built; in the design
        as an arm beside.
      - The other seat played by gen 3's network of every list, held, taken from its own run from
        nothing: its checkpoints are kept every 125 updates of a run, each stronger than the one
        before, so the opponent moves up as the champion passes it. Holding a network in the other
        seat is built (`train --self-play-held`); moving it up is not.
      - Rounds, once a champion passes the last of them: champions made, merged into one network
        of every list, and that network the opponent of the next round's champions.
    - **The levers, for one deck.** Read from nothing on 613 lists; what carries over to one deck
      from nothing is not known, and differs by what a lever changes.
      - *The network's shape*, chosen anew by a champion from nothing: to be read again. A shape's
        reading has changed with the number of decks before. The board as its cards was ahead on
        both single decks made from fresh weights, 53.7% ± 0.4% for Blackwing and 52.5% ± 0.5%
        for Cyber after twice the training ([2026-11-09](../experiments/2026-11-09-network-screen.md)),
        where two runs of one recipe lay some 2 points apart, and level on fourteen decks, 49.85%
        ± 0.14% (1). So attention, −0.46 ± 0.75 on the lists, is the first to read again.
      - *What acts on the training*: the readings from nothing are the better guide, better than
        those of gen 2's champions. An entropy bonus of 0.03 gave +1.41 ± 0.33 points from nothing
        (6) and −0.00 ± 0.19 on six champions continued from batch seven
        ([2026-12-03](../experiments/2026-12-03-entropy-bonus.md)). The two differ in the start as
        well as in the decks, so they do not say which made the difference; from nothing the bonus
        stays. The critic that sees the hidden cards was never read on one deck, and the search as
        a teacher would find one deck's positions coming back more often.
      - *How finely a champion tells.* Continued from 960 updates to 1,920, six champions tell
        apart some 0.4 points, 4.4 hours of the CUDA machine an arm. Made from fresh weights, two
        runs of one recipe lay 1.9 ± 0.4 points apart head to head
        ([2026-10-24](../experiments/2026-10-24-four-decks.md)). So how far two champions from
        nothing land from each other is read first, and it says how many a lever needs.
      - *Luck is made small, not picked* (agreed on 2026-12-23). A recipe is judged by runs from
        different seeds landing near each other, in points and in the play they learn, never by its
        best run: keeping the better of two gains half their gap for twice the training. The two
        seeds a deck are this test's; gen 3's champions are made once each, one clearly under its
        like made again. The networks of every list come together as they train: two seeds of one
        recipe make the same first choice at 85.1% of the same decisions at 500 updates and 89.3%
        at 4,000, where one seed under two recipes tells no more than nothing shared (85.2%, 85.1%).
        On single decks they stood up to 7 points apart without the larger entropy bonus
        ([2026-12-13](../experiments/2026-12-13-dials-second-seed.md)).
    - **What to read first**: a champion from nothing against the network of every list after as
      many duels, on that deck's pairings, by the same recipe. That is what learning every deck at
      once costs, read rather than supposed. The design: a common deck and a rare one, two seeds
      each, 4,000 updates, a quarter of that network's duels.
    - **Made with their start held in the other seat** (read on 2026-12-29, [the
      record](../experiments/2026-12-25-what-changes-the-play.md)). A Blackwings champion
      continued so ends level with the plain one at 4,000 updates, in strength (0.0 ± 0.3 points)
      and in large mistakes (0.556 a game for 0.560), at 1.4 times the updates an hour.
    - **Begun from the best network there is** (read on 2026-12-30 and 2026-12-31, [the
      record](../experiments/2026-12-29-a-champion-that-reads.md)). Begun from the network that
      reads the cards, 3.8 points ahead of the older one, the Blackwings' champion ends 3.0 ahead
      of the older one's, 56.1% for 53.1, with 0.48 large mistakes a game for 0.56 over two
      searches, the fewer all in the Main Phase and none at the chain windows. Practice with a
      theme adds about as much to either, so what is gained in the network of every list is
      gained in each champion.

32. **Pilots opposite while the network is young: no.** Proposed on 2026-12-24, read on 2026-12-25
    ([the record](../experiments/2026-12-24-early-pilots.md)): in half of its duels they leave the
    network where it would be without (−0.25 ± 0.68 at 4,000 updates), in all of them behind (−2.69 ±
    0.69), with the same habits. Nor do they come out playing more sensibly: a style they share while
    the pilots are there is all but gone 2,000 updates later, and plainly wasteful plays are as many
    (−0.02 ± 0.03 a game after half, +0.07 ± 0.03 after all). The recipe stays without pilots. What was
    tested:
    - From nothing the network meets only itself for its first 2,000 updates, when both sides play
      close to random at first, and a waste neither side punishes may stay. Pilots would sit opposite
      there, as opponents and never as teachers, and leave when the first past self comes.
    - They come in at 100 updates. From the first one a network from nothing won 42 of its first
      56,160 duels against them, and a duel always lost teaches next to nothing; after 100 against
      itself it won 10% of them at once, and 19.5% from 50 updates later.
    - Three arms on the decks of the eight better pilots: none, all or half of the duels against
      pilots. With pilots alone the network could trade one set of habits for another; half says
      whether it does.
    - `train --early-pilots DUELS ENTER LEAVE GONE`. The deals, the decks and the seats stay those of
      the run without pilots.
    - Gen 3's own decks have few pilots, so a first phase on the pilots' decks, or pilots written
      for the largest kinds, would have been needed. Neither is.

33. **The whole card pool's decks in gen 3's pool.** Agreed on 2026-12-25 that they belong there in
    time, and again on 2026-12-30: the tournament lists are what the tests are made on.
    - What there is: 552 decks of 113 themes, 3,726 of the pool's 4,066 cards, four or five lists a
      theme so that a network learns the theme and not one deck; built from the decks the pool's cards
      come from, by the ban lists of the time. They answer 30's "decks built for breadth". Each has a
      pilot of its theme ([their record](../experiments/2026-12-24-decks-for-the-whole-pool.md)).
    - Why it is needed: with them the network of the 613 lists wins 31.8 ± 0.7% against gen 1's, with
      the 613 themselves 63.0 ± 0.7%. Longer training mends little of it: two doublings gain
      6.7 ± 1.1 points with its own lists and 1.2 ± 1.0 with these. Against the new decks' own
      pilots it wins 37.3 ± 0.8%, gen 1's network 55.6 and gen 2's 57.8.
    - Read on 2026-12-25 ([the first test](../experiments/2026-12-25-wider-pool.md)): that network
      went on for 4,000 updates with 396 of them beside the 613, and gained 15.8 ± 0.9 points with the
      decks learned (12.9 with every list alike in place of every kind), 12.2 ± 0.8 with 13 themes
      it never met. Against the decks' own pilots it is level with gen 1's network (54.5 ± 0.8 and
      55.6).
    - The duels are shared by the kind: better with every group of new decks, by 1.9 to 2.9 points,
      and 2.6 ± 0.8 behind on the tournament lists, mostly where both decks are of the ten largest
      kinds.
    - For as long on the 613 alone the recipe's own run gains 2.1 ± 0.7 with them and 1.2 ± 0.7 with the
      new decks.
    - Open: whether those come back in a longer run, and how far it goes. That run is put off (the order,
      under [Where gen 3 starts](#where-gen-3-starts)).

34. **A run read and played by the mean of its last checkpoints: yes.** Measured on 2026-12-25.
    - The mean of the last six, weight by weight, one every 500 updates, is 1.4 ± 0.3 points over the
      last one, at 16,000 updates and at 32,000, with lists trained on and lists never met
      ([its record](../experiments/2026-12-25-mean-of-the-last-checkpoints.md)). Gens 1 and 2 were
      made that way; gen 3's readings so far are of single checkpoints.
    - It costs no training, and takes away some of the luck of where a run ends.
    - Less in a run that still rises: +0.5 ± 0.3 by the last three of [the wider
      pool's](../experiments/2026-12-25-wider-pool.md) 4,000 updates.
    - It mends no mistakes: at those a search found, the mean gives the same answer in 85%.
    - **Several runs at once, to be distilled into one: no.** Measured on 2026-12-26. Four
      networks of 16,000 updates, each of a recipe a little apart (the entropy arm's,
      `attention`, `rows` and both dials), asked together at every decision, the answer of the
      highest mean chance taken, win 65.0% against batch seven on the tournament lists (9,808
      games) for 62.5, 63.4, 62.7 and 62.5% alone: 2.3 points over their mean, and 1.5 ± 0.5
      under the one run of 32,000 updates, 66.6%. What is each network's own chance is worth some
      three points in all, less than one doubling of its duels: four runs cost as much as two
      doublings of one.

35. **The surest decisions left out of the learner's pass.** Proposed and read on 2026-12-26, neither
    taken nor dropped ([its record](../experiments/2026-12-26-the-surest-decisions-left-out.md)).
    - A ring's updates take as long as its learner's passes, and over half of the decisions trained on
      had their answer drawn at 0.95 or over: they hold 0.07% of what moves the answers. One in eight
      of them trained on, counted for eight, halves the pass (`train --thin-sure`).
    - Expected: the same strength at as many updates, 1.25 to 1.35 times the pace. The duels are then
      what the ring waits for.
    - A champion made with it wins 0.6 ± 0.3 points less after as many updates (50.6 for 51.2% at
      2,000), at 1.25 times the pace: level by the hour. Larger minibatches may give that pace for
      nothing, and are read first (`batch-1024`, from nothing).

36. **Duels ended once they are decided.** Thought through on 2026-12-26, not built.
    - A duel stopped at the first command or chain window whose value is over a bound, the value there
      taken as its result for both seats, and a share of the duels played to their ends so that the
      value stays true.
    - The value can be trusted with it. In 448 duels as training plays them it is what it says at every
      size (the result's slope on it is 1.04), at the first decision over 0.8 it says 0.84 where
      0.82 ± 0.03 comes of it, and what the same seat thought before adds nothing to it.
    - What it saves, every duel ended so: 33% of the decisions at 0.8, 26% at 0.85, 18% at 0.9.
    - What it costs: those decisions are not empty. In 5,991 searched games they hold 23% of the
      judged lead at 0.8 for 37% of the decisions, 16% for 30% at 0.85, 10% for 23% at 0.9. A decision
      kept holds only 1.2 times as much as one of all, less with a fifth of the duels played out.
    - So it buys some 1.15 times, half of what the bare speed would say, and risks how it closes out
      or saves a duel. After 35, and only if the duels are then what the ring waits for.

37. **Muon for the layers' matrices.** Proposed on 2026-12-26, taken into the recipe from nothing
    on 2026-12-27 ([its record](../experiments/2026-12-26-what-learns-faster.md)).
    - Adam's step in a champion's layers lies along few directions: ten of 192 hold half to three
      quarters of its squares. Muon steps as far along every one, so that what few decisions ask
      for moves the weights as what most ask for does (`train --optimizer muon`).
    - Elsewhere it learns rare classes better than Adam, and language models in about half the
      computing. In self-play by PPO one report found it far ahead once its settings were swept.
    - Tried from nothing first, for an hour at two sizes of its steps, beside the recipe. As
      large as Adam's: 40.1% for the recipe's 38.0 at 1,000 updates, as 1.2 times the duels would
      give, by one run. It holds: 48.8% for 45.1 at 2,000, 55.1 for 52.2 at 4,000, there as 1.33
      times the duels would give, and 1.22 times as fast an hour.
    - Next: a champion made with it, from the network Adam trained, and what else is tried from
      nothing tried with it. Then a long run of what holds together.

38. **How the network is stepped, swept from nothing.** Proposed on 2026-12-26, its first runs
    read ([its record](../experiments/2026-12-26-what-learns-faster.md)).
    - The rate, the minibatch, one pass over each update's duels and Adam are gen 1's and gen
      2's, chosen on networks already trained; none was tried from nothing.
    - There an hour tells two recipes apart by what 1.2 times the duels are worth, where a
      champion takes a day to. One change at a time, those ahead put together, then a long run of
      the whole.
    - What the weights move is learning at first and mostly chance later: from some 4,500 updates
      on each 500 updates' movement is unlike the 500 before. A rate high at first that falls
      over the run is built (`train --learning-rate-decay`) and read from nothing with the
      others.
    - Read: three times the rate, constant, is level. Minibatches of 1,024 learn as much a duel,
      and with three threads that prepare them and the duels' threads giving way to the network's
      (`--minibatch-builders 3`, `--pool-yields`) a ring's updates come 1.14 times as fast.
    - With Muon, an answer's credit reckoned at a λ of 0.8 for 0.95 is 5.1 ± 0.6 points ahead at
      1,000 updates, the most of any change, and level at 4,000 (-0.2 ± 0.5): a head start, not
      taken. The value's part in the loss at a fifth is 2.0 ± 0.5 behind, minibatches of 1,024
      1.9 ± 0.5. An hour drops what is behind; only 4,000 updates take anything.

39. **The layers normalised.** Proposed on 2026-12-26, dropped the same day ([its
    record](../experiments/2026-12-26-what-learns-faster.md)).
    - Nothing in the network is normalised but the attention's layers (20). When it begins, the
      cards on the table and those a question is about are 4% of what reaches the state's first
      layer and the kind of question three quarters; after 16,000 updates they are four fifths.
      ATK, DEF and whose card it is begin as quiet in a card's own encoding.
    - What each layer gives normalised (`train --layer-norm`, format 22), and the cards' mean:
      the parts begin in balance, and a step counts for as much late as early. An hour from
      nothing says no: 33.2% for the recipe's 38.0 at 1,000 updates, as 0.57 times the duels
      would give. The parts might still be brought in at an even size with no layer changed.
    - The cards' rows begin as large numbers drawn at random and hardly move: at ten times the
      rate, or begun small, more of what is learned of a card would lie in its row. Gen 1 gained
      +0.6 on new cards by it and lost 0.8 on the old. Tried from nothing beside.

40. **The riskiest decisions practised: no.** Built on 2026-12-25, its first champion read on
    2026-12-26 ([its record](../experiments/2026-12-25-what-changes-the-play.md)).
    - At the decisions a small reader scores likeliest to be a large mistake, the likeliest
      answers are each played on in the duel's own deal to the next turn, both seats at their
      first choice, and pushed by how far each lies ahead of the first choice there (`train
      --branch-aimed`).
    - Practised on Main Phase commands alone it does not pay: a first search found 0.075 ± 0.041
      large mistakes fewer a game, a second on other deals none, 0.040 ± 0.028 over both, at the
      same strength. The next pushes a look's two answers alone and practises chain windows too.
      Its updates take 2.4 times as long, so what the plain champion does with as much time is
      the yardstick (`longer`).
    - What a push must not do is move the answers nobody tried: measured from the mean of all of
      them, stronger pushes had a run fall apart within eighty updates. In pairs only the two
      answers a look compared are moved.
    - One look believed teaches three times what it does with every good look confirmed in other
      deals, for the same plays.
    - **Not taken (2026-12-27).** In pairs, whole at 60 points, chain windows practised too, it
      leaves 0.100 ± 0.027 large mistakes fewer a game with Blackwings and 0.072 ± 0.046
      with X-Sabers; plain training for as many hours leaves 0.06 fewer with Blackwings. As
      a finish of 1,000 updates after 8,000 plain ones it takes away nothing.

41. **Specialists of pairings, distilled into a deck's champion: no.** Read on 2026-12-27, two
    ways. A specialist of one pairing is no better a start for a champion: its lead of 17.0
    points is 2.7 ± 0.8 after 1,000 updates of self-play, as the plain champion learns the
    pairing by itself ([2026-12-26](../experiments/2026-12-26-a-specialist-made-a-champion.md)).
    And six specialists of the Blackwings against whole kinds gain 4.2 ± 0.5 points in 240
    updates each, where one champion against every list gains 4.6 in 4,000 updates and 6.4 in
    8,000, and err no less than it
    ([2026-12-26](../experiments/2026-12-26-specialists-of-two-themes.md)). The fast gain of an
    exploiter comes of meeting the same two lists again and again. A chosen pairing or two for a
    champion's worst opponents stays open.

42. **A correction for waste: taken.** Read on goat's lists on 2026-12-30 and on gen 3's on
    2026-12-31 ([its record](../experiments/2026-12-30-a-correction-for-waste.md)): where two
    answers bring a turn to the same end but for what one of them spent, in nearly all of the
    ways the hidden cards may lie, the network is taught the one that spends less. After 2,000
    updates it wastes a third less on goat's lists and half as much on gen 3's, with the newest
    design. It costs no strength, does not hold its cards, and on gen 3's lists gives no good use
    of them up. It is no stronger for it, and makes no fewer large mistakes (0.55 a game for 0.58
    over two searches). Reading the tables a turn later would find little more. Given for 2,000
    updates at the end of a long run instead, it costs nothing either but sheds less, a fifth to
    a third: it is there from early on. It is needed to the end and whole
    ([2027-01-01](../experiments/2027-01-01-when-the-correction-stops.md)): 2,000 updates after
    it stops the waste is back, and with a third of its checks half of it is. The look-ahead
    keeps its own rule for the same: with it on both sides the corrected network plays level with
    the plain one (50.2 ± 1.4% of 960 duels, 2027-01-01), and that rule has three eighths fewer
    plays to take back.

43. **An opponent that sees the cards: no.** Read on 2026-12-30 on goat's lists ([its
    record](../experiments/2026-12-30-an-opponent-that-sees-the-cards.md)). Shown the other
    player's hand and what they Set for 4,000 updates, a trained network wins no more than its
    twin that is not (+0.8 ± 1.5 points) and makes as many of the same mistakes, though the cards
    change one answer in eight. Whether one trained with the sight from nothing makes more of it
    is not known.

44. **A push away from the usual turns: no.** Decided and read on 2026-12-31 ([its
    record](../experiments/2026-12-31-pushed-from-its-usual-turns.md)): no change so far made
    another player of the network, and a stronger network that plays the same turns makes the
    same mistakes. Two ways were tried on the tournament lists, for 2,000 updates each: a price
    on a turn that ends as an ordinary network ends it (`train --usual-penalty`, at 0.2 and at
    0.8), and unusual turns played in the duel and paid by its result alone (`train
    --odd-share`). Each repeats the large mistakes as often as plain training, is no stronger and
    makes no fewer of its own. Gen 3 starts with the recipe as it stands.

45. **A bonus for openness that shrinks as a duel is decided: no.** `decided`, read on a
    Blackwings champion on 2026-12-31 ([its
    record](../experiments/2026-12-25-what-changes-the-play.md)): the champion is surer once a
    duel is decided, wastes as much (0.245 turns a game for 0.255) and plays the same otherwise.

46. **Shown what elimination tells: no.** Agreed on 2027-01-01 ([its
    record](../experiments/2027-01-01-shown-what-elimination-tells.md)). The full view forgets a
    card shown in the other hand once another leaves that hand unseen; what a player still knows
    then, by elimination, it does not name: one more card in the hand at 7% of the decisions, a
    Set card at 2%. Shown to the third preview, which never trained with it, it gained nothing.
    Trained with it from nothing to 4,000 updates a network is no stronger (61.1% for 62.0
    against batch seven, 49.8 ± 0.4% against the one without): the final gen 3's input stays as
    it is.

47. **The card a play takes, asked too.** Counted on 2027-01-01 ([its
    record](../experiments/2027-01-01-the-wrong-card-picked.md)): no search here asked which card
    an effect takes or which comes from the Deck, and the wrong one costs the third preview some
    5 points a duel. The look-ahead at play asks it now and wins by it: 1.5 ± 0.7 points a seat on
    the lists of 2010-11, 2.6 ± 0.7 on goat's. So the check for waste in training and the count
    of large mistakes should ask it as well.

## An extension of a generation, not a priority

- **A search at play.**
  - Ataraxos's form (arXiv 2511.07312): the other player's hidden cards dealt by a belief
    network, the network playing both seats in each world dealt, and one step toward what
    the search finds, held near the network. It needs nothing the seat does not see. Its
    belief network could be the belief head read at play (3, noted on 2026-12-14).
  - The network search, dealt from the opponent's real list and played out by the
    opponent's own network, found about nine points a game
    ([2026-11-29](../experiments/2026-11-29-network-search.md)).
  - Decided on 2026-12-03: an extension of a generation, not a priority. It would make a
    much stronger opponent, which has its worth, but not a stronger network, and a
    stronger network is the goal.

## Settled on batch seven's line, to test again from nothing

Agreed on 2026-12-11. Each of these was read on batch seven's line or on a copy of the
pilots, starts the copies made sure
([2026-12-11](../experiments/2026-12-11-lineage-sureness.md)), and gen 3 starts from
nothing (27). A change that acts through exploration or through credit has little to act
on where most answers are never sampled. So each is to be tested again from nothing,
among the changes gen 3 tests there: the run from nothing gives them the development
machine's card once its second seed ends
([its record](../experiments/2026-12-11-from-nothing-tournament-lists.md)). The
entropy bonus's reading (6) is of the same kind: if the network search finds a network
from nothing sure against answers that win, it is read beside the floor before gen 3's
recipe settles (agreed on 2026-12-12). It was read from nothing before the search, on
2026-12-13, and paid where on batch seven's line it had not. On batch seven's line they stand.

- **Champions twice as wide:** +0.24 ± 0.22 points at 960 updates, at 1.7 times the
  card's time ([2026-11-25](../experiments/2026-11-25-wide-champions.md)). Read again
  from nothing in [Width and a card's row](../experiments/2026-12-12-width-and-card-rows.md).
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
  ([2026-10-22](../experiments/2026-10-22-privileged-critic.md)). Offline
  ([the value's cap](../experiments/2026-12-15-value-cap-offline.md), 2026-12-16), the hidden
  cards add nothing to one mean on little data, where that critic stood, and 0.044 of r² to
  two layers of attention at 300,000 duels: its reading was its shape's and its data's.
  With attention, from nothing on gen 3's recipe: +0.75 ± 0.75 at 16,000 updates, not told
  apart ([2026-12-21](../experiments/2026-12-21-attention-with-sighted-critic.md), read on
  2026-12-23; 1).
- **The search as a teacher:** not one, by its gate
  ([2026-11-30](../experiments/2026-11-30-search-teacher-gate.md)).

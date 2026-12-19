# What the seat has seen, kept; and a head that guesses the rest, from nothing

**Status:** COMPLETED

**Proposed:** 2026-12-17: gen 3's items 4 and 3 ([gen 3's candidates](../docs/gen-3-candidates.md)),
each read from nothing on gen 3's recipe against the entropy arm, before gen 3's long run fixes its
network and its input. Agreed the same day: both arms as proposed, the kept view's cost in speed
counted as a cost beside its cost at play (read before its arm), and the two invariants below.

**Last updated:** 2026-12-17 (proposed); 2026-12-17 (agreed, the kept view's cost in speed
counted); 2026-12-18 (both arms built; readings 1 and 2; the head's probe); 2026-12-19 (reading 3:
`kept` not told apart from the entropy arm at 4,000, costing nothing in speed, so gen 3's seat
keeps what it has seen; the side reading's tool mended before it read, and again once its first
full run had started deals apart; the side reading: where a kept identity is shown, the arm's
first choice is another without it at 2.3%); 2026-12-19 (readings 4 and 5: `belief` under the
entropy arm at every point, −5.99 ± 0.76 at 16,000, so gen 3's network trains without the head;
its gradient reached the network at some three times the share the probe fixed); 2026-12-20
(a lighter push left for later, read only should it be wanted)

The questions:
- Does a network from nothing play better when its seat is shown the other player's cards it
  saw and can still tell apart, as a person keeps them?
- Does it play better when it learns, in training only, to guess the other player's hidden
  cards?

## Why

- **The seat forgets what a person keeps.** Over all71's four held updates (264,111 decisions),
  a seat was not shown a card it had seen at 23.2% ± 0.7% of its decisions: at 18.0% a card in
  the other player's hand, at 7.0% one face-down on the field; at none in the first turn and at
  27.9% from the eleventh ([the review of the learning](2026-11-10-learning-review.md)). That
  count is an upper bound: every card seen counted, whether or not a person could still tell
  which it was. What showing them is worth was never measured.
  - Against: the kept cards may tell little. Beside the hand, a card of the other player's is
    shown other than face-up by a few Spells and Traps made to, rarely played. A card shown in the
    hand, searched or drawn by an effect that shows it, is lost once a card leaves the hand
    unseen, most often Set. And most cards of a hand cannot answer the seat's plays: the hand
    traps can, and Quick-Play Spells in their owner's own turn. Reading 1 counts what is kept.
- **Where it is lost**, in the policies' projection (`crates/ygo-policies-ocgcore/src/projection.rs`
  at 9dde4bd):
  - The projection keeps a card's identity once the seat was shown it, wherever the seat can
    follow it: a monster turned face-down, a Set card that an effect revealed and left in place,
    a card bounced to the hand and Set from its place there before any shuffle. But the view
    tells a card on the field only face-up: the other player's face-down cards are shown without
    their identity, whatever the projection holds.
  - A shuffle of the other player's hand rebuilds the hand from the shuffle's message, whose codes
    the seat is not told: the cards it knew there are forgotten, though the hand still holds them
    in another order. The input reads no card's place in a pile, so a kept card shown on any of
    the hand's cards tells the network all a person keeps.
- **A head that guesses the rest.** What the seat cannot tell apart is a chance: a card shuffled
  into the Deck, a hand that a card left unseen. A head beside the policy that guesses the other
  player's hidden cards asks the network's trunk to learn what the cards seen say of the cards not
  seen: the archetype, what was searched, what was Set and when. Its targets are hidden cards, in
  training only, never given to the network when it ranks its answers (agreed in principle on
  2026-12-14, gen 3's item 3).
  - For: Ataraxos (arXiv 2511.07312) predicts the other player's hidden pieces from what the
    player knows, though there in a network of its own, trained after the policy. And offline the
    hidden cards told two layers of attention 0.044 of r² more of a result at 300,000 duels
    ([the value's cap](2026-12-15-value-cap-offline.md)): there is something in them for a reader
    that can use it.
  - Against: heads beside the policy have not paid here, a head of how cards work +0.3 ± 0.2
    ([2026-09-08](2026-09-08-engine-transition-prediction.md)) and a critic that sees the hidden
    cards +0.1 ± 0.2 ([2026-10-22](2026-10-22-privileged-critic.md)). Both were read on batch
    seven's line, from starts the copies had made sure; from nothing a head acts while the
    network forms.
- **Read now.** Each changes what gen 3's long run starts from, its input or its network. A network
  made from nothing carries no weights over, so both are settled before that run begins.

## What is kept

What the seat keeps of the other player's cards, as made clear on 2026-12-14:

1. **Seen, and followed since: known.** A card of the other player's the seat was shown (face-up,
   revealed by an effect, or in a known place of its hand) keeps its identity while the seat can
   follow each of its moves, as the projection keeps it now. The view shows it, face-down where
   it lies face-down.
2. **Shuffled where it is: known to be there.** After the other player's hand is shuffled, the
   cards the seat knew in it are still in it, and are shown on the hand's cards in any order. A
   card that enters the hand shown joins them. A card that leaves it shown (face-up, or to the
   Graveyard) takes its own identity off them if it was one of them, and leaves the rest. A card
   that leaves it unseen (Set, returned to the Deck, banished face-down) may be one of them: then
   they are dropped.
3. **Shuffled away: a chance.** A card shuffled into the Deck, and face-down cards shuffled among
   their zones, are dropped: a chance, the head's to guess.
4. **The rest as now.** The other player's Extra Deck is told by its size alone. The seat's own
   cards are every one known.

## Protocol

### Built before either arm runs

- **The kept view.** In the policies' projection, a second observation of a seat
  (`Projection::observation_kept`) showing what is kept by the rules above, from the seat's
  redacted messages alone. Every seat that plays now keeps the observation it has: the pilots,
  and every network made before. A network is shown the kept view only where its checkpoint says
  it was trained on it (its metadata), so the readings' opponents (batch seven, gen 2's student
  and champions, the pilots) play as they do now. No array of the input changes: the code a card
  carries is its kept identity.
- **The kept view's checks**, before any training:
  - Every identity it shows is the card's: at every decision of each seat over some hundreds of
    the pool's duels, against the projection fed the duel unredacted (`observation_whole`). A
    face-down card's exactly; a shuffled hand's as a part of the hand's cards.
  - Nothing is kept that the seat was not given: a second account of the rules above, kept in the
    test from the seat's redacted messages alone and written apart from the projection's,
    agrees with the kept view at every decision of the same duels.
  - Everything else is the same: the bench's digests (`tests/test_environment.py`), the pool's
    duels, and the observation of every seat not trained on the kept view.
  - How often a decision's answer picks one of the other player's hand cards unseen, where a kept
    card's place in the hand would be a guess. Should it be more than rare, the kept hand is not
    shown at such decisions.
- **The head.** Beside the policy and the value, from the network's state to a score for each
  card of the run's lists (the 648 cards of the 613 lists), one distribution for each of the
  other player's three groups of hidden cards: its hand, its face-down monsters, its face-down
  Spells and Traps. The input tells no card's order or zone, so the hidden cards of a group are
  alike to the network: each is a draw of its group's distribution, and its loss is that draw's
  cross-entropy, summed over the decision's hidden cards, beside the policy's and the value's
  losses at a fixed weight.
  - Its targets are the other player's cards the seat is not shown at the decision, taken from
    the duel with nothing hidden and handed by the pool beside each decision (their codes and
    groups, not a second packing). The policy's input is the same with them or without
    (`tests/test_pool.py`).
  - Its weight is fixed before the arm runs: in a probe of 50 updates on the entropy arm's
    network, the weight at which the head's gradient's norm stands at a quarter of the policy
    loss's, recorded here before the arm.
  - It is never read at play. The policy and the value read nothing of it, and a test holds the
    answers and the value the same with the head's weights changed. A checkpoint keeps it for
    training; nothing that plays computes it, and the exporter leaves it out.
  - On a network whose cards attend to each other, the head would read each hidden card's own
    token. That is the combined run's to carry (below), should both be taken.

### The arms

Each from seed B's network, on gen 3's recipe (the entropy bonus at 0.03), everything else the
entropy arm's, read against the entropy arm, as the rows, attention and screens' arms are: one
change at a time on one base (`experiments/commands/from-nothing-arms.sh`, `ENTROPY=0.03`). The
changes gen 3 takes are read together in one run before its long run, proposed beside, to be
agreed with that run's design.

- **`kept`**: the kept view, in training and at play. A defect's fix, read as a screen of 4,000
  updates of the learner, as the answers' fix is.
- **`belief`**: the head, the view as now. A change that must pay: 16,000 updates of the learner.

## Readings, fixed before it runs

1. **How often the kept view tells more**, before any arm: on the entropy arm's network at 16,000
   updates against batch seven held, on the readings' deals, the share of the seat's decisions at
   which it is shown a kept identity, by group (the hand, face-down monsters, face-down Spells and
   Traps) and by turn, beside the learning review's upper bound of 23.2%.
2. **The kept view's cost in speed**, before its arm: the pool playing the same duels with the kept
   view's bookkeeping and without (the policies' pin with it and the pin before it), the network
   reading the view as now in both, so that the duels are the same: the entropy arm's network at
   4,000 updates against itself, 2,000 duels a block on the readings' deals, four blocks of each
   alternated on one machine's cores. The time a decision takes to play, and the share the kept
   view adds to it, its error from the blocks' spread; more blocks where the error leaves 1% open.
   No array of the input changes, so the learner's work is the same.
3. **`kept` at play**: at its first choice, less the entropy arm at 500 to 4,000 updates, pairing
   by pairing on the same deals, each suite alike, with the error of one run against one (some
   0.75 points), the verdict at 4,000. Beside it, at 4,000: at the decisions where a kept identity
   is shown, how often the arm's first choice changes when it is hidden.
4. **`belief` at play**: the same at 500 to 16,000 updates, the verdict at 16,000; its drawn
   answers at 4,000, 8,000 and 16,000 beside, without a verdict.
5. **The head's own numbers**, beside, without a verdict: its cross-entropy for each hidden card
   on held duels, against each card's share of the copies in the run's lists, by group and by
   turn; and its gradient's norm against the policy loss's, each update.

## What it decides

- **`kept`**, a defect's fix, is taken unless it costs, at play or in speed (agreed on
  2026-12-17). At play: under the entropy arm at 4,000 by twice the error or more (between twice
  and three times, confirmed by a second run), the view stays as it is. In speed: adding 1% or
  more to the time a decision takes to play (reading 2), it must pay as a change does, over the
  entropy arm at 4,000 by twice the error, then on to 16,000 and a second seed before gen 3 takes
  it, as AdamW's screen. Costing at neither, gen 3's seat keeps what it has seen.
- **`belief`** must pay. Over the entropy arm at 16,000 by twice the error, some 1.5 points
  (between twice and three times, confirmed by a second seed, seed 2020), gen 3's network trains
  with the head. Not told apart, or under, it does not. The head stays built for its uses at play
  (gen 3's item 3: the names a seat gives, the worlds a search at play deals), each designed on its
  own.

## The invariants it changes

Agreed with this record on 2026-12-17, before anything is built; `AGENTS.md` says so as each is
built:

- **The network's input** (`AGENTS.md`): built only from what a pilot is given, and the identity of
  a card the seat cannot see never enters it. The kept view gives a network more than a pilot is
  given: the identities the seat was shown and can still tell apart, by the rules above, decided
  by the policies' projection from the seat's redacted messages alone. Nothing the seat was not
  shown.
- **The hidden cards in training** (`AGENTS.md`): beside the critic of 2026-10-22, the head's
  targets, the other player's hidden cards as a loss's targets in training only, never the
  policy's input.

## Cost

- **Building**: the kept view and its checks in the policies, a commit there pinned here, the
  pool's duels the same; the head, its targets from the pool and its checks here. The arms wait
  for their checks.
- **`kept`**: its cost in speed, an hour or two of one machine's cores before it runs; as the
  entropy arm, some five hours of the CUDA machine's card for 4,000 updates, or
  a night of the development machine's; its measures some hours more.
- **`belief`**: as the entropy arm's 16,000 updates, some 20 hours of the CUDA machine's card, more
  by the head's targets and loss, read on the card before it runs; its measures some hours more.
- Both after the reads now queued.

## Built

- **The kept view** (2026-12-17), in the policies' projection at b7acba6, pinned here
  (`Projection::observation_kept`), from the seat's redacted messages alone:
  - A card the seat can follow keeps its identity, as before, and the kept view shows it where
    the seat's view hid it: face-down on the field, with its printed data, not its current ATK and
    DEF.
  - A shuffle of the other player's hand keeps the identities known in it (`Side::kept`), shown
    on the hand's unknown cards in order. A card shown entering the hand is known as before. One
    that leaves it shown, or is told where it lies (confirmed, chained, its data sent), takes its
    own identity off them; one that leaves it unseen drops them all, as does a hand whose size
    changes unseen; and they are dropped where they outnumber the hand's unknown cards.
  - Face-down cards shuffled among their zones (`ShuffleSetCard`) are lost to it
    (`Card::lost`) until one is told again. The seat's view follows them through the shuffle by
    the engine's message, which tells where each went and which no person is told: one so
    followed and then returned to the other player's hand shows its identity there. Left as it
    was, the view every pilot and network before plays with.
- **The seat** (`crates/ygo-env`): a caller's seat whose setup says `kept` is shown the kept view
  (`Table::kept`), its decision built from it: a card the engine's question names without its
  code takes the kept one, as the seat's view gives one it holds. A pilot asked alongside it for a
  label reads the same view; neither arm reads labels. A seat of any other control that keeps is
  refused.
- **The trainer**: `train --seat-view kept`, checkpoint format 20, its metadata's `seat_view`.
  The learner's seat keeps, so do its past selves', and a held network's where its checkpoint
  says it was trained on it; every network before and the pilots are shown what they were. A
  measure seats a checkpoint as it says; the exporter refuses one (`tests/test_kept_view.py`).
  The arm: `ARMS=kept ENTROPY=0.03 LAST=4000` (`experiments/commands/from-nothing-arms.sh`).
- **The checks**:
  - The projection's own tests of each rule, in the policies.
  - A second account of the rules (`crates/ygo-env/src/kept_check.rs`), written apart from the
    projection and kept from each seat's redacted messages alone, over 400 of the pool's duels
    (seeds from 12,017, the decks drawn from the pool, both seats kept and each answered by its
    pilot): at all 65,075 decisions, the kept view the seat's view but for the other player's
    hidden cards; every identity it shows the card's in the duel with nothing hidden (a zone's
    slot by slot, the hand's as a part of its cards); the field slot by slot and the hand whole
    the account's, but at 114 decisions where a card of the seat's own had gone to the other
    player's hand, which the account cannot tell from theirs, and there the hand as a part.
  - In those duels the kept view shows more than the seat's at 7,008 decisions (10.8%): at
    5,403 in the hand, at 1,688 on the field. Pilots' duels, not reading 1.
  - No answer picked a card of the other player's hand the seat's view did not name, at any of
    the 65,075: the kept hand is shown at every decision.
  - Everything else the same at the new pin: the bench's digests (`tests/test_environment.py`),
    the environment's tests and the trainer's, the policies' own.
- **Reading 1's count**: `evaluate-suite --count-kept`, at each of the network's decisions what
  its kept view would name beyond what it is shown, by group and by span of turns
  (`KeptCount`, `SeatSetup::count_kept`), summed in each case's summary; the network plays as it
  was trained, the count shows it nothing, and the checks hold it to their own at every decision.
  Told by `tools/kept_cards.py`.
- **Reading 2's measure**: `tools/kept_speed.py`, the blocks as fixed above, each in a process of
  its own on one build of the environment, the duels' digests compared between the builds.
- **The head's targets** (2026-12-18, `crates/ygo-env`): a setup's `hidden` tells beside each of a
  caller's decisions the other player's cards it does not show its seat (`Event::hidden`,
  `hidden_cards`), from the same duel with nothing hidden: of the hand, its cards less those the
  seat's view names, in the order of their codes; of their monster and Spell and Trap zones, each
  face-down card the view does not name, with the identity at its place; each with its group.
  The view subtracted is the one the seat is shown, as now or kept. The pool keeps them under
  the decision's row, codes and groups, no second packing (`Pool::batch_hidden`,
  `DuelPool.hidden`).
- **The head** (`ygo_training/belief_head.py`, `train --belief-head --belief-head-weight W`): two
  layers from the network's state, for each group a distribution over the cards of the lists
  the run plays (the 648 cards of the 613 lists; the pool's decks' as well where some of its
  duels are against them) and one entry for any other card. Its loss is each hidden card's
  cross-entropy under its group's distribution, summed over the decision's, the mean over the
  minibatch's decisions; its gradient reaches the network at W (`card_head.scaled`), and the head
  learns as much whatever W, on an Adam of its own at 3e-4, its gradient clipped to 1. It is
  kept beside each checkpoint (`belief-head-N.pt`), and a ring hands it on with the network,
  its weights and Adam's moments in the same pass (`Ring.before` and `after`). Reading 5's
  numbers, each update: the head's loss by group and its hidden cards a decision; and at the
  update's first minibatch, the norm of the gradient the head would give the network at a weight
  of 1, the norm of the policy loss's as the total takes it, their ratio and their cosine
  (`belief_head_gradient_norm`, `belief_head_policy_gradient_norm`, `belief_head_gradient_ratio`,
  `belief_head_gradient_cosine`).
- **The head's checks**:
  - Over 200 of the pool's duels each way, both seats callers given their first answer, shown
    the view as now and then the kept view (`crates/ygo-env/src/hidden_check.rs`): at every
    decision, each group's hidden cards as many as the cards of it the seat is not shown, each
    the card's identity in the duel with nothing hidden (the hand's as a part of its cards);
    107,618 cards told with the view as now, 106,584 with the kept view; and the seat's
    decisions the same with them told and without.
  - The network's input the same with them or without (`tests/test_pool.py`); the loss as
    defined, the network given none of the head's gradient at a weight of 0 and that share of it
    at another, the answers and the value the same whatever the head's weights, a ring handing
    it on, and a run teaching it, keeping it beside its checkpoints and going on with it
    (`tests/test_belief_head.py`).
- **The head's probe**, fixed before it runs (`experiments/commands/belief-probe.sh`,
  `tools/belief_probe.py`): from the entropy arm's network at 4,000 updates (the development
  machine's ring, model 999), 50 updates of one run alone on the arm's recipe, the head beside at a
  weight of 0, so that the network learns as the entropy arm's would; then the same without the
  head, from the same training seed. The past selves are left out of both: the entropy arm's
  folder holds checkpoints past 4,000. The arm's W is a quarter of the median, over the 50
  updates, of the policy loss's gradient's norm over the head's. Beside it, the head's cost: the
  time an update takes with it against without. The arm: `ARMS=belief BELIEF_WEIGHT=W
  ENTROPY=0.03` (`experiments/commands/from-nothing-arms.sh`), the head begun anew.
- **Reading 3's side reading**, fixed before it runs (2026-12-18,
  `experiments/commands/kept-read.sh`, `tools/kept_read.py`): the kept arm's network at 4,000
  updates against itself at its first choice on 2,000 of the readings' deals (seed 2012), each deal
  played in two pools at once, the seats shown their kept view in one and the view as now in the
  other, each seat with its own questions, trail and history. Both are given the answer chosen
  from the kept view, carried to the other pool as what it is (its kind, its card's place and
  side, its members), not by its number: the two seats can be offered different answers, as a
  command given at the same position earlier in the turn is not offered again, and the position
  is the view the seat is shown. A duel where the answer is not offered in the view as now, or
  where the two pools are then asked different questions, is followed apart from there and no
  longer read. At each decision read where the two views differ: whether the first choice from
  the view as now is another, and half the sum of the two distributions' differences over the
  answers; by kind of decision and by span of turns. Beside it, the same of the entropy arm's
  network at 4,000, never shown the kept identities. Where the two views are the same, the two
  first choices are counted apart: none, on the tool's trial (68 deals, the entropy arm's network).
  Mended on 2026-12-19, before it read anything, its first run having stopped at its own check that
  duels followed together end alike. Two causes, found on 200 of the deals: in the kept pool the
  pilot asked alongside the seat for the zone a card goes to is shown the kept view too, and placed
  a card elsewhere (3 duels, each a zone of the same player's same location, none of them asked of
  the network); and an answer among answers the seat cannot tell apart, two copies of a card in a
  Deck, was carried as the first of them, not as the same one (one duel departed so, and 14 more
  were followed apart from such an answer, no longer read). Such answers are now carried in their
  order. Each duel's record tells where the two pools' engine answers first part; where that comes
  before the network's answers parted, the duel departed there, and the reading is told over every
  decision read, as fixed, and beside it over those before their duel departed.
  Mended again on 2026-12-19, its first full run's reading set aside: of the kept arm's 2,000
  duels it followed 1,434 apart, 1,416 of them asked in one pool and not the other. A pool holds
  256 duels in flight, and a deal waiting for a slot starts when a duel of its thread ends; a duel
  followed apart does not end in the same round in both pools, so every deal after it on that
  thread started apart. The deals are now played so many at a time as a pool holds, all started
  together in both pools, the next only once these have ended: on 600 of the deals, 9 duels
  followed apart.
- **Reading 5's measure**, fixed before it runs (2026-12-18, `experiments/commands/belief-read.sh`,
  `tools/belief_read.py`): the belief arm's network at 4,000, 8,000 and 16,000 updates, its head
  beside, on 2,000 duels of the run's own dealing (its lists and pairs, against itself at its first
  choice, its past selves left out), from rollouts of its schedule it never reaches (from the index
  1,000,000): each hidden card's cross-entropy under the head's distribution for its group, beside
  two guesses that read nothing, each card's share of the copies in the run's lists, and that share
  among the cards that can be where the card lies (the Main Deck's for the hand, the monsters' for a
  face-down monster, the Spells' and Traps' for a face-down Spell or Trap); by group and by span of
  turns. The gradients: over the ring's four runs' metrics, the medians of the policy loss's
  gradient's norm over the head's and of their cosine, by spans of 500 of the learner's updates.
  Held duels of the run's own lists, as the head guesses among their cards: on the readings' deals,
  of the pool's decks, the probe's head read worse than an even guess. On the run's own, its 50
  updates gave 4.25 a card on 100 held duels against 4.31 in its training, the lists' shares 5.50
  and the shares where the card lies 4.98.

## Read

- **Reading 1** (2026-12-18): the entropy arm's network at 16,000 updates (the development
  machine's ring, `dials/entropy/seed-2016/r3`, model 3,999) against batch seven held, both at their
  first choice, on the readings' pairings (seed 2012, 4,624 games). Of its 348,974 decisions, the
  kept view names a card its own view does not at 14.9% ± 0.7% (the error from the spread of the
  suite's 17 cases):
  - at 11.8% ± 0.7% one of the other player's hand, at 3.4% ± 0.3% one of their face-down
    monsters, at none their face-down Spells and Traps; 0.141 hand cards and 0.038 monsters a
    decision;
  - by turns: 0.1% in the first, 7.0% in the second, 14.5% in the third and fourth, 18.0% in the
    fifth and sixth, 17.1% from the seventh to the tenth, 16.6% from the eleventh.

  Some two thirds of the learning review's upper bound in the hand (18.0%) and half of it on the
  field (7.0%), a bound read on other networks and duels. No face-down Spell or Trap is ever told
  apart: a card is Set from a hand whose places the seat no longer knows, and leaves it unseen.
  The kept view tells more of the other player's hand at about one decision in eight.
- **Reading 2** (2026-12-18): the entropy arm's network at 4,000 updates (the development
  machine's ring, model 999) against itself at its first choice on the readings' deals (seed
  2012), four blocks of 2,000 duels, each block played by the environment at the pin before the
  kept view (9aee4175, the policies at 9dde4bd) and at the pin with it (42af2eb5, b7acba6), the
  builds alternated block by block, 305,737 decisions a block. The duels' digests are the same
  between the builds. A decision takes 54.3 µs of the library's threads before and 54.5 µs with
  it, +0.43% ± 0.25%; 67.9 µs and 68.0 µs of the pool's whole step, all but the network's calls,
  +0.19% ± 0.25% (each error from the spread of the four blocks' pairs). Both are under 1% by
  twice their error: by the rule agreed, the kept view costs nothing in speed, and `kept` is
  decided at play (reading 3).
- **Reading 3, `kept` at play** (2026-12-19): the kept arm less the entropy arm, its answers at
  their first choice, pairing by pairing on the same deals, each suite alike
  (`analysis/gen-3/from-nothing/arms_play.py kept`): −0.79 ± 0.28 points at 500 updates,
  −0.69 ± 0.29 at 1,000, +1.06 ± 0.31 at 2,000 and −0.10 ± 0.31 at 4,000, ± 0.74 to 0.75 with the
  spread of runs, within its error at every point. At 4,000, suite by suite: +0.48 ± 0.69 against
  the pilots, +0.17 ± 0.80 against batch seven, −0.71 ± 0.73 against gen 2's student, +0.15 ± 0.67
  against its champions and −0.59 ± 0.52 on the lists. Against batch seven 38.2% ± 1.2 (−84 ± 9
  Elo), the entropy arm 38.0% ± 1.2 (−85 ± 9), the same marks: the pilots reached at 2,000 and
  passed at 4,000, neither has reached gen 1 nor gen 2's student or champions. Its drawn answers,
  beside, without a verdict: −0.78 ± 0.37 (± 0.78 with the spread of runs). Not under the entropy
  arm by twice the error, and costing nothing in speed (reading 2): by the rule agreed, **gen 3's
  seat keeps what it has seen.**
- **Reading 3's side reading** (2026-12-19): the kept arm's network at 4,000 updates against
  itself at its first choice on 2,000 of the readings' deals, each deal played in two pools, the
  seats shown the kept view in one and the view as now in the other. 32 duels were followed apart
  (26 at an answer not offered in the view as now, 5 asked different questions, 1 asked in one
  pool only) and 42 departed, each at a card's zone, an answer not asked of the network. Of the
  336,057 decisions read, the views differ at 52,985 (15.8%); there the first choice from the
  view as now is another at 2.3% (1,217), the two distributions 0.020 apart (half the sum of their
  differences), 0.36% of all the network's decisions. Over the 333,894 decisions before their duel
  departed, 2.2% and 0.019. By kind, the first choice is another at 4.1% of the Main Phase's
  commands, 3.8% of the Battle Phase's, 5.3% of the cards' selections, 0.9% of the positions and
  0.5% at the chain windows; by turns, at 3.8% in the second and 2.1% to 2.4% from the third.
  Where the views are the same, the two first choices part at 2 of 283,072 decisions.
  - Beside it, the entropy arm's network at 4,000, never shown a kept identity: the views differ
    at 41,452 of 300,724 decisions (13.8%), its first choice another at 2.9% (1,188), the
    distributions 0.027 apart; at 4.8% of the Main Phase's commands, 4.3% of the Battle Phase's,
    5.3% of the selections and 0.9% at the chain windows. 25 duels were followed apart and 32
    departed, each at a zone it was not asked; where the views are the same, the first choices
    part at 3 of 259,272 decisions.

  At 4,000 updates the kept arm's network changes its first choice for what it keeps no more
  often than a network never trained on it changes for the same identities, new to it: it makes
  little of them yet, as its play tells (reading 3).
- **The head's probe** (2026-12-18): from the entropy arm's network at 4,000 updates, 50 updates
  of one run alone on the arm's recipe with the head beside at a weight of 0, then 50 without it
  from the same training seed, on the development machine; the two runs' losses the same at every
  update, so the network learned as without the head. At each update's first minibatch, the
  policy loss's gradient's norm over the head's at a weight of 1: a median of 0.210 (0.261 over
  the first half of the updates, 0.173 over the second; from 0.108 to 4.83), the two gradients'
  cosine -0.001. The arm's weight, a quarter of the median: **W = 0.0525**.
  - The head's loss: 3.29 hidden cards a decision, 14.45 a decision over the first half and 14.19
    over the second, 4.39 and 4.31 a card against 6.48 for an even guess over its 649 entries;
    a card of the hand 4.83 and 4.70, a face-down monster 3.73 and 3.57, a face-down Spell or
    Trap 3.45 and 3.35.
  - Its cost: an update 10.20 s with it against 9.37 s without, +8.8%; play 4.38 s against 4.30
    s, +1.9%, the hidden cards told beside each decision; the learner's update 4.00 s against
    3.26 s, +22.6%.
- **Reading 4, `belief` at play** (2026-12-19): the belief arm less the entropy arm, their answers
  at their first choice, pairing by pairing on the same deals, each suite alike
  (`analysis/gen-3/from-nothing/arms_play.py belief`), with the spread of runs ± 0.74 to 0.76:
  −6.19 ± 0.29 points at 500 updates, −4.57 ± 0.30 at 1,000, −3.77 ± 0.32 at 2,000, −5.04 ± 0.33
  at 4,000, −6.68 ± 0.32 at 8,000 and **−5.99 ± 0.33 at 16,000**, under it at every point by
  five to nine times the error of one run against one. At 16,000, suite by suite: −5.93 ± 0.73
  against the pilots, −6.68 ± 0.77 against batch seven, −5.00 ± 0.82 against gen 2's student,
  −6.06 ± 0.81 against its champions and −6.27 ± 0.54 on the lists. Against batch seven 37.6% ±
  1.1 (−88 ± 8 Elo), the entropy arm 44.3% ± 1.2 (−40 ± 9); the pilots reached at 4,000 and
  passed at 8,000, where the entropy arm reached them at 2,000 and passed them at 4,000; neither
  has reached batch seven. Its drawn answers, beside, without a verdict: −4.80 ± 0.39 at 4,000,
  −5.91 ± 0.39 at 8,000 and −6.28 ± 0.40 at 16,000 (± 0.79 with the spread of runs). Under the
  entropy arm at 16,000: by the rule agreed, **gen 3's network trains without the head.**
- **Reading 5, the head's own numbers** (2026-12-19, `experiments/commands/belief-read.sh`):
  - On 2,000 held duels of the run's own dealing at each point, each hidden card's cross-entropy
    under the head's distribution for its group, beside the lists' shares and the shares where
    the card lies (an even guess 6.48): 3.06, 3.04 and 3.09 a card at 4,000, 8,000 and 16,000
    updates (1,135,797, 1,330,753 and 1,135,329 hidden cards, some 3.4 a decision), the lists'
    shares 5.48 to 5.50, the shares where the card lies 4.96 to 5.01. All it learned it had by
    4,000 updates. At 16,000, by group: a card of the hand 3.38 (5.42 where it lies), a
    face-down monster 1.91 (5.36), a face-down Spell or Trap 2.62 (3.97). By turns: 5.11 in the
    first (5.18 where it lies), 3.49 in the second (5.00), 3.09 in the third and fourth, 2.77 in
    the fifth and sixth, 2.69 from the seventh to the tenth and 2.54 from the eleventh (4.84). The
    network's state tells much of what the other player holds, once some of their cards are seen.
  - The gradients, over the ring's four runs' 16,000 updates: the policy loss's gradient's norm
    over the head's at a weight of 1, a median of 0.0655 (by spans of 500 updates, 0.063 over
    the first, 0.076 over the next, then 0.059 to 0.072, falling slowly to the end); their
    cosine a median of +0.002 (from −0.028 to +0.033 at the first and ninth deciles), the two
    gradients unrelated in direction throughout. At W = 0.0525 the head's gradient reached the
    network at some 0.8 of the policy loss's (0.69 to 0.89 by span), not the quarter the probe
    fixed: the probe read a head new over 50 updates on the entropy arm's network at 4,000, its
    ratio falling as it learned (0.261 over its first half, 0.173 over its second), and the run's
    from nothing stood at 0.063 from its first 500 updates. The arm read the head at some three
    times the push agreed; a lighter push was not read.

## Conclusion

- **`kept`, taken**: at 4,000 updates not told apart from the entropy arm at play (−0.10 ± 0.75
  points) and costing nothing in speed (+0.19% ± 0.25% of a decision's time), gen 3's seat keeps
  what it has seen (`train --seat-view kept`, format 20).
- **`belief`, not taken**: under the entropy arm at every point from 500 updates to 16,000 (−5.99 ±
  0.76 points at 16,000), gen 3's network trains without the head. The head itself guesses the other
  player's hidden cards some 1.9 nats a card better than where each card can lie, learned by 4,000
  updates. Its gradient reached the network at some 0.8 of the policy loss's rather than the quarter
  agreed, unrelated in direction to it; what a lighter push would do was not read, and on 2026-12-20
  it was left for later, read only should it be wanted: a head beside the policy is not expected to
  move play much either way. The head stays built (`train --belief-head`) for its uses at play, each
  designed on its own; at a weight of 0 it learns beside a network that learns as without it (the
  probe).

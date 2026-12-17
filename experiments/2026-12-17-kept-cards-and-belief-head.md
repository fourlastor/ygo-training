# What the seat has seen, kept; and a head that guesses the rest, from nothing

**Status:** FUTURE

**Proposed:** 2026-12-17: gen 3's items 4 and 3 ([gen 3's candidates](../docs/gen-3-candidates.md)),
each read from nothing on gen 3's recipe against the entropy arm, before gen 3's long run fixes its
network and its input. Agreed the same day: both arms as proposed, the kept view's cost in speed
counted as a cost beside its cost at play (read before its arm), and the two invariants below.

**Last updated:** 2026-12-17 (proposed); 2026-12-17 (agreed, the kept view's cost in speed
counted)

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

Nothing yet.

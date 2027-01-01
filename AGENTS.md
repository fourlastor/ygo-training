# Project context

This repository trains neural players for Yu-Gi-Oh! duels. `ocgcore` is the
rules authority: the duel environment presents the engine's requests, submits
the chosen response, and reflects the engine's messages. Do not duplicate
legality checks outside the engine.

The duels are run by the crates of the `native/ygo-policies` submodule: its
engine build, card data, scripts, decks and pilots. `crates/ygo-env` adds what
training needs on top (a seat that stops at a decision, a pilot asked
alongside, recorded duels played again, the same seat in a room of EDOPro)
and `ygo_training` is the trainer.
That submodule knows nothing about training, and should not: what the trainer
needs from a duel belongs in `crates/ygo-env`.

What turns a seat's question into the model's input is a second submodule,
`native/ygo-model-input`: a public repository of its own, shared with other
projects that seat a checkpoint (a web client, for one). `crates/ygo-env`
uses its two crates, and its modules of the same names only pass them on.
That repository is the input's one definition: the trainer has no packing
of its own. A change of the input is a commit in that repository with its
vectors written again (`tools/model_input_vectors.py`), and the new revision
pinned here.

## Training work

For PPO, imitation, or checkpoint work, read
[`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) before changing the
model, tensorization, observations, or experiment protocol. It is a
newest-first index; detailed records live under
[`experiments/`](experiments/). Read the single `ACTIVE`
experiment before acting, and inspect linked historical or invalidated records
when they affect the work.

There must be exactly one active experiment. Each experiment belongs in its
own Markdown file under `experiments/`, containing its status,
hypothesis, protocol, evidence, and conclusion or current next step. When
starting a new experiment, first move the previous active record to
`HISTORICAL`, `COMPLETED`, or `INVALIDATED`, create the new `ACTIVE` record,
and add it at the top of the newest-first index. Do not append experiment
details directly to `EXPERIMENT_LOG.md`.

Keep the relevant experiment record and index current when training work
produces a material finding, changes the trusted protocol, invalidates earlier
evidence, promotes or withdraws a checkpoint, or changes a representation or
evaluation invariant. Do not record transient debug output, unverified
suspicions, routine run progress, or every intermediate checkpoint; record
them only after they affect an experimental decision or become reproducible.

Current representation invariants:

- OCGCore still supplies the complete set of legal answers. Do not filter
  losing battle targets, or anything else, to give the network the tactical
  answer. Six things only are kept from it: hand shuffling and the
  cancelling of a selection are never offered, which prevents no-progress
  loops; nor, for the same reason, is a command of the Main or the Battle
  Phase, or an activation at a chain window, that the seat gave at the same
  position earlier in the turn, which brought it back there (Lyla,
  Lightsworn Sorceress under Skill Drain; `Trail::offered` in
  `native/ygo-model-input/seat/src/trail.rs`, decided on
  2026-10-15 and, for chain windows, 2026-10-16); nor, where the seat may
  decline it, the activation of a monster's effect while it is face-up on
  the field with its effects negated, as the engine's status of the card
  tells (`STATUS_DISABLED`; the same `Trail::offered`, decided
  on 2026-10-22: Destructotron under Fiendish Chain, its cost paid each
  time by a Psychic Counter, looped where no position came back); the zone
  a card goes to is its pilot's choice, or drawn at random by a seat that
  has none (`Trail::zone`, decided on 2026-12-22 for the full view, which no
  pilot sits beside, and on 2026-12-28 for any network seated `alone`;
  never the first free zone, which would crowd one side of the field); a
  decision with a single answer
  takes it; and a card is named only from the pool's cards, the policies'
  `data/wc2011.lflist.conf` in the order of their codes
  (`announce::nameable`, decided on 2026-11-12): no deck of the pool holds
  another, and the database's some 14,500 names are too many for a
  network's answers. Passing a chain window, answering no and finishing a selection
  remain answers.
- The network's input is built only from what a pilot is given at the same
  decision: the `Observation` and `Decision` of a ygo-policies seat, through
  `native/ygo-model-input/seat/src/view.rs`. Visibility is decided before
  that, by the policies' own redaction and projection. The trainer adds printed card data and scales
  numbers; it must not add anything a seat does not see. The identity of a
  card the seat cannot see never enters the input. One exception, by the
  decision of 2026-10-22, never the policy's: a critic used in
  training only (`ygo_training/critic.py`) reads beside the seat's view
  the same decision with nothing hidden but the Decks' order, and with the
  next cards of each Deck where asked (a setup's `whole`, the `Sight` of
  `crates/ygo-env/src/seat.rs`, `DuelPool.batch(whole=True)`). The
  policy's input is the same with it or without
  (`tests/test_pool.py`), and nothing that plays holds the critic.
  So, by the decision of 2026-12-17, may a head used in training only
  (`ygo_training/belief_head.py`): the other player's cards a decision
  does not show its seat, with their identities from the same duel with
  nothing hidden (a setup's `hidden`, `DuelPool.hidden`), are its loss's
  targets, never the policy's input. Its gradient reaches the network at
  a fixed weight; it is kept beside a checkpoint, never in one, and the
  answers and the value are the same whatever its weights
  (`tests/test_belief_head.py`).
  A network may be shown more of the other player's cards than a pilot
  is, by the decision of 2026-12-17: what its seat keeps of them, the
  cards it was shown and can still tell apart, as the policies'
  projection keeps them from the seat's redacted messages alone
  (`Projection::observation_kept`; a setup's `kept`, the `Table::kept`
  of `crates/ygo-env/src/seat.rs`). A network is shown it only where its
  checkpoint says it was trained on it (`train --seat-view kept`,
  format 20); every other seat, a pilot's among them, is shown what it
  was. Nothing the seat was not shown enters it, and a second account of
  the same rules holds the two together
  (`crates/ygo-env/src/kept_check.rs`).
  Or it may be shown all a player can tell of the duel, by the decision of
  2026-12-22: with the cards its seat keeps, what was done to each card and
  by it, what was activated this turn, what lies under a monster or holds
  to it, the words and the counts on a card or a player, what was declared
  or rolled, and an option or a declaration as what it is, but neither the
  seat's own remaining Deck nor a known top of a Deck. It is kept from the
  messages and the refreshes the seat is given, and nothing else (the
  `Account` of `native/ygo-model-input/seat/src/account.rs`; a setup's
  `full`), and shown only where a checkpoint says its network was trained
  on it (`train --seat-view full`, format 21); no pilot sits beside such a
  seat. The arrays of every other network are what they were. What the
  account says is held to the engine's own word
  (`crates/ygo-env/src/told_check.rs`): keep that check.
  For one trial, by the decision of 2027-01-01, a network may be shown as
  well the other player's cards that follow for certain, by elimination, from
  those its seat was shown (a setup's `certain`, `train --seat-view certain`,
  format 25; `crates/ygo-env/src/recall.rs`, held to the duel by
  `recall_check.rs` beside it). Such a network is seated in no room and
  exported nowhere, and the view is taken out again unless the trial pays
  (`experiments/2027-01-01-shown-what-elimination-tells.md`).
- The environment plays the duel `policy-bench` plays. Two pilots seated in it
  reproduce the bench's digest of every question and answer; keep that test.
  A list brought in from outside the pool (`YGO_EXTRA_DECKS`) may carry a
  rule, the `.lua` beside it, which the engine runs for its seat before the
  duel starts, as a game runs a setup of its own (decided on 2026-12-06).
  The pool's decks have none, and their duels are the bench's
  (`tests/test_environment.py`); a duel's record keeps its rules.
  A duel of another format is played by the engine's own rules for it, where
  `YGO_DUEL_RULES` names one (`goat`, 2026-12-28); unset, as for the pool and
  every measure of it, the rules are the bench's.
- A pilot may cheat for our training and our measures only, by the decision of
  2026-12-27 (`crates/ygo-env/src/cheat.rs`; a setup's `cheat`): it may see the
  other player's hidden cards and be dealt what it needs, to bait and punish a
  network. It never plays where other people do: no pilot or model that is
  released or deployed, in a room of EDOPro, in a game or on a site, cheats or
  is given what a cheat sees. The cheat stays in this repository, out of
  ygo-policies and its bench, whose pilots are fair. It changes nothing of what
  a network is shown: the network it plays against sees what it always does.
  One opponent of a site is excepted, by the decision of 2026-12-29: a network
  that looks ahead from the hidden cards as they truly lie (`cheats` of
  `crates/ygo-ahead`), under a name that says it cheats, on a page that says
  what it sees.
  A network may be trained to cheat too, as an opponent to train and to measure
  against, by the decision of 2026-12-30: its seat is shown the duel with
  nothing hidden but the Decks' order (`train --seat-view sighted`, format 24;
  a setup's `sighted`). The same holds for it: it plays nowhere where other
  people do, it is seated in no room and exported nowhere, and the network it
  plays against is shown what it always is (`crates/ygo-env/tests/duels.rs`,
  `tests/test_sighted.py`).
- A network may look ahead before it answers where people play
  (`crates/ygo-ahead`, a page's module; decided on 2026-12-29). It may know
  the other player's list, the cards its seat was shown and what follows from
  those for certain (`crates/ygo-env/src/recall.rs`), and nothing else of
  theirs: for every play what its seat cannot see is dealt again, and the
  engine's chance drawn again, and of the other player's earlier answers,
  which their network reads in a play, only those its seat saw are left
  (`Trail::keep_what_was_seen`, 2026-12-30). With other hidden cards every
  play turns out the same, to the last bit
  (`crates/ygo-ahead/tests/ahead.rs`): keep that test.
- An attack and its target are two decisions of one transaction. A
  transaction is a command and the selections it leads to, until the other
  seat has something to answer, and the optimizer treats it as one action.
  Targets are only ever those the engine offers.
- Zone numbers do not reach the trainer: a place in the full view's arrays
  is a row among the decision's cards. Battle position does: face-up
  Attack, face-up Defense and face-down determine the relevant statistic.
- A card is shown with its current ATK and DEF, each with its own scaling,
  beside its printed data. One encoder of a card where it lies serves the
  state, the decision's context and the answers.
- A card printed again under another passcode, an alternate artwork or a
  reprint, is read as the card it prints, its code and its printed data
  (`Features::with_printings` in
  `native/ygo-model-input/input/src/features.rs`, decided on 2026-12-08):
  a card whose alias has its name, and lies fewer than 20 codes from it or
  is printed and worded as it is. A card only named as another keeps its
  own. The eleven printings the pool plays (`LEARNED_PRINTINGS`) and every
  token are read as they are, as gen 1 and 2 learned them, and no duel of
  the pool is read otherwise (`crates/ygo-env/tests/printings.rs`).
- From checkpoint format 16 a model may be told more of a card than its
  input gives, by the code the input carries, from a table its checkpoint
  carries (`ygo_training/card_table.py`, `data/card-descriptions.npz`):
  its description, a fixed vector of its printed text, added to its
  identity; and its identity hidden, in training for a share of the cards
  drawn each update, at play for every card the model was not trained on.
  Neither tells the network anything a seat does not see: a card the seat
  cannot see has the code 0, which has no description and is never hidden.
  No array of the input changes.
- The model's input has one definition, in `native/ygo-model-input`
  (`input/src/pack.rs`; decided on 2026-10-16). The library
  builds every array the model reads, for the duels of its pool and for any
  decision it is handed (`Environment.pack`, `Environment.batch`), as does
  whatever else seats a checkpoint. Python describes the arrays
  (`ygo_training/schema.py`, held to the library's by
  `tests/test_packed.py`) and builds none of them. That repository's vectors
  are the library's own output, and an input changed by mistake fails its
  tests and `tests/test_model_input_vectors.py`. Nothing else constructs
  model input.
- In a room of EDOPro the model is shown a decision as an episode shows
  it, and what an episode answers without it is answered there the same
  way. The seat is the policies' own, with their client around it, and the
  bookkeeping of a seat is one code for both
  (`native/ygo-model-input/seat/src/trail.rs`), as is the policy of a seat
  at such a table (`caller.rs` beside it), which other projects seat a
  checkpoint with. `crates/ygo-env/tests/edopro.rs` holds the two together:
  keep that test.
- A recorded duel is imitated or measured on only when it plays again with
  the digest it was recorded with. At other revisions of the engine, the
  scripts, the card database or the pilots its answers can all still be
  accepted while the questions differ; keep that check, the champion
  recordings' (`ygo_training/champion_records.py`), which a copy makes as
  it plays them again (`PpoTrainer._recorded_copy_games`).

The current checkpoint format, production representation, permitted training
seeds, and active experiment are canonical in
[`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) and its single
linked `ACTIVE` experiment record. Do not duplicate those changing facts in
this file or infer them from an older experiment. Read both records before
starting or resuming training or loading a checkpoint as a training seed.
Training checkpoints and full run artifacts normally reside on the CUDA
training machine and are not expected in the development checkout. Verify
completion and evaluation evidence from that machine before treating a run as
a result.

Held-out argmax evaluation is the model-selection evidence. Sampled training
rollouts are diagnostics and are not directly comparable to held-out rates.

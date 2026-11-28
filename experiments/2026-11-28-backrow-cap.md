# A cap on the champions' backrow

**Status:** FUTURE

**Proposed:** 2026-11-28, from what the pairing exploiters change. Its design was written and
agreed that day, before it ran. Its reading is told without a mark.

**Last updated:** 2026-11-28 (proposed and agreed)

Whether a gen 2 champion would play better against batch seven if it kept spells and traps in
hand rather than set them, tried by a rule at play, with no training.

## Why

- The largest kind of departure of the pairing exploiters from batch seven is keeping spells
  and traps in hand ([How fast the pairing exploiters learn, and what they change](2026-11-28-pairing-exploiters-curve.md)):
  - ending the turn where batch seven sets one, +1.46 points a game;
  - setting a spell where it activates one, +0.94;
  - entering the Battle Phase where it activates a card, +0.81.
- Five of the six victims' decks there hold Heavy Storm or Giant Trunade beside Mystical Space
  Typhoon, cards that punish spells and traps set, and so do many of the pool's decks.
- Where setting fewer cards pays against most opponents, a champion kept from setting more
  than a few should win more, and a habit is found that a network could be taught out of.
- The rule is a measure only, as `tools/deck_replays.py --refuse` is. Every answer the engine
  offers stays offered in training and at play.

## Design

- **The champions**: the sixteen of the seventh round, one of each cluster, made by the
  recipe from the fifth round (`runs/cluster-champions/DECK-clusters-mean/960.pt`): `game-0226`,
  `game-0348`, `game-0106`, `game-0153`, `game-0179`, `game-0449`, `game-0104`, `game-0446`,
  `game-0471`, `game-0413`, `game-0140`, `game-0207`, `game-0125`, `game-0307`, `game-0391`,
  `game-0008`.
- **Measured**: each on its deck's suite against batch seven at its first choice, as its own
  measure was made (`analysis/many-teachers/champions/DECK/suite.json`: 16 games against each
  deck of the pool it meets, 64 against each held out), by `tools/backrow_cap.py play`, three
  times:
  - **uncapped**, which must be the champion's own measure there game for game: the tool
    plays the games evaluate-suite plays;
  - **a cap of 1** and **a cap of 2**: at each decision of the champion's seat where its own
    spell and trap zones hold that many face-down cards or more, as its view shows them, its
    answers that set a spell or trap are taken away, where another answer is left. It takes
    its first choice among the others. Each decision where the cap changes its answer is a
    bite.

## What is told (fixed before it runs, without a mark)

- For each cap, the champion's gain over itself uncapped, by opponent on the same deals: the
  decks it meets each cluster alike and those held out each alike (as a champion's gain is
  read, `tools/deck_clusters.py gain`), each champion and the sixteen pooled, each alike.
- The bites a game.
- Beside, the champions' own gain over batch seven on the same suites.

## What it decides

- **A gain**: the champions' setting of spells and traps costs them across the pool, a habit a
  network could be taught out of. What follows is decided on the numbers. A rule at play would
  be another of the answers the representation keeps from the network, beside its six; a
  network could instead be taught toward it.
- **No gain, or a loss**: the exploiters' keeping cards in hand is play of their pairings, not
  a rule of the format that a cap on the backrow stands for.

## Where and when

On the development machine's card, on 2026-11-28: 48 measures of some 10,000 games each,
through MPS with four threads a measure. By reckoning, some forty minutes.

Made by `experiments/commands/backrow-cap.sh`, read by `tools/backrow_cap.py report`
(`tests/test_backrow_cap.py`).

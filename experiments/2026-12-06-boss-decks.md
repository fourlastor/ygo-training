# One network for a game's boss decks, trained in the duels the game sets up

**Status:** FUTURE

**Proposed:** 2026-12-06, for a game that seats our networks: seven boss decks of one
theme, nearly alike, each with a rule the game runs for the boss's seat before the duel
starts. Agreed the same day, its design and reading fixed below before it runs, on the
development machine's queue once the new decks' champions are made.

**Last updated:** 2026-12-06 (agreed)

The question:
- Does one network, trained from a champion on the bosses' decks in the duels the game
  sets up, play them better than it did at its start and better than batch seven, both on
  the same deals?

## Why

- **A boss is a specialist by design.** The seven decks share most of their cards and
  differ by a few, so one network can serve all seven, and it plays nothing else: a
  specialist start fits it, as a deck's champion does in the pool.
- **The game's duels are not the pool's.** Each boss plays with its rule, which brings a
  card of the game's own onto the field and changes the duel as the turns go on, and
  always from the same seat. No network has met such duels. The rule changes what the
  network observes and nothing of its input: the network only plays duels that have it.
- **A champion's gain is learned and measured against the whole pool**, batch seven in the
  other seat. The bosses meet persons who bring decks of their own; the pool's 546 decks
  stand for them, as they do for the champions.

## Design

- **The decks**: the seven boss lists, each with its rule beside it (`NAME.lua` beside
  `NAME.ydk`), and the game's card that our databases lack; all kept outside the
  repository, seated through `YGO_EXTRA_DECKS` and `YGO_EXTRA_CARDS`
  ([docs/commands.md](../docs/commands.md)). The pool's decks have no rule; their duels
  are as they were (`tests/test_environment.py`).
- **The seat**: the boss sits in seat 1, second, in every duel and every game
  (`--learner-seat 1`), as the game seats it. Both sides start with 8,000 Life Points.
- **The start**: `game-0365`'s champion of gen 2 (the mean at 960 updates, clusters arm,
  `HELD=1`): of the decks whose champion is made, the one sharing the most cards with the
  bosses' lists. Three decks share more and have no champion yet.
- **Training**: the champions' recipe (`experiments/commands/boss-decks.sh`): 960 updates
  of 520 duels at a rate of 1e-4. Every duel a boss deck in seat 1 against a deck of the
  pool in seat 0 played by batch seven held at its first choice; each boss alike, each of
  the pool's 16 clusters alike, each deck of a cluster alike, the decks the champions'
  recipe holds out among them. Only the boss's seat is learned from. The mean of the last
  six checkpoints, 60 updates apart, at 480 and at 960 updates.
- **Measure**: each boss deck against each of the pool's 546 decks, 4 deals a pairing, the
  boss in seat 1 and batch seven in seat 0 at its first choice: 15,288 games a network,
  on the same deals for each. Played by the start, by batch seven itself and by the means
  at 480 and 960.

## Reading

`tools/boss_decks.py report`: a network's score in the bosses' games (a draw half a game),
each boss deck's mean over its opponents, each cluster alike, with its standard error over
them; the seven decks pooled. Each mean's gain over the start and over batch seven on the
same deals is read as the champions' are (`tools/deck_clusters.py`): over three points by
two standard errors, **gains**; under one point by two, **does not**; otherwise **not
told apart**.

What follows, as proposed when it was agreed:
- Where the mean at 960 gains over batch seven, the network is the bosses' player.
- Where it gains over its start but not over batch seven, the training paid and the start
  did not: a start nearer the bosses' cards, or batch seven's network itself, is tried
  before it is seated.
- Where it does not gain over its start, the game's duels are not learned in 960 updates
  from a champion, and what the rule changes is looked at before training longer.
- The reading at 480 tells whether 960 updates are needed for the bosses that follow.

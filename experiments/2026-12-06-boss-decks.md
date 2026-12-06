# One network for a game's boss decks, trained in the duels the game sets up

**Status:** COMPLETED

**Proposed:** 2026-12-06, for a game that seats our networks: seven boss decks of one
theme, nearly alike, each with a rule the game runs for the boss's seat before the duel
starts. Agreed the same day, its design and reading fixed below before it runs, on the
development machine's queue once the new decks' champions are made.

**Last updated:** 2026-12-07 (read: the mean at 960 gains over batch seven, +10.6 ± 0.4
points, and over its start, +17.0 ± 0.4; it is the bosses' player, released as
`model/earthbound-bosses`)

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

## Results (read on 2026-12-07)

The run at `310f628c`, the engine at `0b056d1` (ygo-policies `f6c347c`): the Set of a
monster that has no way to be Set ends there, and a run at the engine before it ended in
that crash and is not read. Each network on the same 15,288 deals, the seven decks pooled,
each cluster of opponents alike (`tools/boss_decks.py report`;
`analysis/boss-decks/report.txt`), in points:

| Network | Score | Over its start | Over batch seven |
|---|---|---|---|
| The start, `game-0365`'s champion | 56.6% ± 0.5 | | |
| Batch seven | 63.0% ± 0.5 | | |
| The mean at 480 | 72.3% ± 0.5 | +15.7 ± 0.4, gains | +9.3 ± 0.4, gains |
| The mean at 960 | 73.7% ± 0.5 | +17.0 ± 0.4, gains | +10.6 ± 0.4, gains |

- **Every deck gains** at 960, over its start and over batch seven. Six of the seven gain
  between +6.8 ± 1.0 and +9.4 ± 1.0 points over batch seven, from 69.6% to 77.9% taken
  together (+8.3 ± 0.4). The seventh, the weakest deck at every network, gains
  +24.5 ± 1.3, from 23.8% to 48.4%: the largest gain is where batch seven played worst.
- **The start was the weakest network.** The champion of the deck that shares the most
  cards with the bosses' lists scored 6.4 points under batch seven in their games.
- **Most of it by 480 updates.** The mean at 480 has 0.88 of the 960's gain over batch
  seven; the mean at 960 over that at 480 is +1.3 ± 0.3 points, not told apart, each
  deck between +0.9 and +2.3.
- **Clean games.** At every network at most 3 of a deck's 2,184 games were cut at the
  answers' limit or drawn. The weakest deck's wins by its opponent's deck-out are 83 of
  its 1,040 at 960 (68 of 515 for batch seven): its gain is not won by running the
  opponent out of cards.

Told beside, from the game's own boss check on 2026-12-07 (30 duels on the same seeds
each way, the boss in seat 1 with its rule, against the game's starter deck): the weakest
deck's gain is the network bringing out its Immortal, Earthbound Immortal Wiraqocha
Rasca, which that deck must Tribute Summon from the hand. With the network it was on the
field by the boss's third turn in 16 of the 30 duels and at some point in 25; with batch
seven in 2 and 3.

## Conclusion

**The network is the bosses' player.** As fixed when it was agreed, the mean at 960 gains
over batch seven, and it is the one seated: `runs/boss-decks/bosses-3-mean/960.pt`, in
seat 1 with each boss's rule, handed to the game on 2026-12-07 and released as
[earthbound-bosses](../models/earthbound-bosses.md) (`model/earthbound-bosses`). Its scores are against the
pool's decks played by batch seven, which stand for the persons the bosses meet, not
against the game's own opponents.

For the bosses that follow:
- 480 updates bring 0.88 of the gain over batch seven; a network the game seats keeps 960,
  as the networks that are released do.
- The training paid from a start 6.4 points under batch seven. Whether batch seven itself,
  or a champion nearer the bosses' cards, is the better start is not tested.

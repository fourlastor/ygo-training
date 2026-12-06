# earthbound-bosses: the seven Earthbound boss decks of Sands of the Duel in one network

A network that plays the seven boss decks of the game Sands of the Duel, each built
around an Earthbound Immortal, in the duels the game sets up: before each duel the game
runs a rule of the boss's own for its seat, which brings a card of the game's onto the
field and changes the duel as its turns go on. It starts from `game-0365`'s champion of
gen 2, the champion of the pool's deck that shares the most cards with the bosses'
lists, and goes on with the champions' recipe
([its record](../experiments/2026-12-06-boss-decks.md)): 960 updates of PPO at 1e-4,
each of 520 duels, every duel a boss deck in seat 1, second, against one of the pool's
546 decks played by [pool-batch-seven](pool-batch-seven.md) at its first choice, each
boss alike and each of the pool's sixteen clusters of decks alike. Only the boss's seat
is learned from.

- **The checkpoint:** format 15, the board read as `mean-pool`, 7,243,755 weights, as
  many as `pool-batch-seven`'s. It is the mean of the weights of the last six
  checkpoints, 60 updates apart, at the 960th update (step 84,720).
- **Trained on** 499,200 of the bosses' duels, after those that made its start.
- **Measured** by its first choice, each boss deck against each of the pool's 546
  decks played by `pool-batch-seven`, 4 deals a pairing, the boss in seat 1 with its
  rule: 15,288 games, each cluster of opponents alike, on the same deals for each
  network. It scores 73.7% ± 0.5%, where `pool-batch-seven` playing the bosses scores
  63.0% and its start 56.6%: +10.6 ± 0.4 points over `pool-batch-seven` and
  +17.0 ± 0.4 over its start. Every boss gains: six by +6.8 to +9.4 points over
  `pool-batch-seven`, 77.9% taken together, and the weakest, the deck of Earthbound
  Immortal Wiraqocha Rasca, from 23.8% to 48.4%, not by its opponents' deck-outs. The
  mean at the 480th update had 0.88 of the gain.

It is for those seven decks alone, in seat 1 and with their rules: it was never trained
in seat 0, without the rules or on other decks. Its scores are against the pool's
decks, which stand for the players the bosses meet, not against the game's own decks.

## The files

- `earthbound-bosses.pt`: the network for this repository's tools, its weights and what
  describes them. Its duels need the bosses' lists, their rules and the game's card,
  which are the game's and not in this repository; the tools seat them where
  `YGO_EXTRA_DECKS` and `YGO_EXTRA_CARDS` name their folders
  ([the commands](../docs/commands.md)).
- `earthbound-bosses.safetensors`, `earthbound-bosses.json` and
  `earthbound-bosses.outputs.json`: the network for a project that seats it without
  PyTorch: its weights, how it reads its input, and what it answers to the decisions of
  [ygo-model-input](https://github.com/fourlastor/ygo-model-input)'s vectors, to check
  a port against (`tools/export_checkpoint.py`).
- `SHA256SUMS`, for `sha256sum --check`.

## License

The weights are licensed under the Apache License 2.0, as the code is. Playing them
needs the duel engine and the card scripts, which are licensed under the GNU Affero
General Public License v3 ([the README](../README.md)).

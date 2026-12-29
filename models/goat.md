# goat: four decks of the 2005 format, at four ages

One network at 1,000, 2,000, 4,000 and 8,000 updates of its learner, made from nothing on
twelve tournament lists of the goat format (April to August 2005): three each of Chaos Turbo,
Warrior, Goat Control and Reasoning Gate. It learned against itself and its own earlier
checkpoints only. No pilot, no recording and no other network taught it or played against it.
It is a test of how far a network goes when it meets few cards and few decks very often, and
of what a person who knows the format makes of it.

- **The checkpoints:** format 15, the board read as `mean-pool`, each one checkpoint and no
  mean of several.
- **Trained on** 520 duels an update, 4.16 million in all, by PPO at 1e-4 with an entropy bonus
  of 0.03, the weights moved by Muon
  ([the record](../experiments/2026-12-28-goat-from-nothing.md)).
- **Its rules:** EDOPro's for the format: Master Rule 1 with the rulings of 2005, and the cards
  at their old wording where the format has one. It knows no other rules.
- **Its cards:** the twelve lists hold 92. It has met no other in training, and is no opponent
  for a deck of another season.
- **Measured** by its first choice, every list against every list from both seats, 2,304 games:

| Network | Updates | Duels learned from | Against ygo-policies' `generic` pilot | Against the network before it |
|---|---|---|---|---|
| `goat-1000` | 1,000 | 0.52 million | 86.2% | 61.2% (the one at 500) |
| `goat-2000` | 2,000 | 1.04 million | 89.9% | 62.1% |
| `goat-4000` | 4,000 | 2.08 million | 90.9% | 55.7% |
| `goat-8000` | 8,000 | 4.16 million | 92.2% | 52.1% |

Each share is given to about 1.0 point, those against the pilot to 0.7. The pilot plays any
deck and knows nothing of these four.

## The files

These networks have no release: they are on Hugging Face alone, in
[fourlastor/ygo-model-releases](https://huggingface.co/fourlastor/ygo-model-releases), under
`goat/`, for a project that seats them without PyTorch.

- `goat-N.safetensors`, `goat-N.json` and `goat-N.outputs.json`, N the updates: the network's
  weights, how it reads its input, and what it answers to the decisions of
  [ygo-model-input](https://github.com/fourlastor/ygo-model-input)'s vectors, to check a port
  against (`tools/export_checkpoint.py`).
- `models/hub-only.json` holds their checksums.

## License

The weights are licensed under the Apache License 2.0, as the code is. Playing them
needs the duel engine and the card scripts, which are licensed under the GNU Affero
General Public License v3 ([the README](../README.md)).

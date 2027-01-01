# gen-3-preview-3: a network that reads the cards before it answers, and wastes fewer of them

The third preview of the third generation, made from nothing on the 613 tournament lists of
the 2010-2011 season. It learned against itself and its own earlier checkpoints only. No pilot,
no recording and no other network taught it or played against it. It stands beside
[gen-3-preview](gen-3-preview.md) and [gen-3-preview-2](gen-3-preview-2.md) and replaces
neither. It is a step on the way: the generation's own release is still to come.

What differs from the second preview:

- **It reads the cards before it answers.** Each of the answers a decision offers looks at the
  cards of the duel one by one, and at the other answers, before it is scored. The older
  networks score an answer beside one summary of all those cards.
- **It is shown all a player can tell of the duel.** Besides what lies open now: the cards it
  was shown earlier and can still tell apart, what was done to a card, what was activated this
  turn, the counters and words on a card, what was declared or rolled. It is not shown the
  other player's hidden cards, nor the order of a Deck: nothing a person in its seat could not
  know.
- **It was taught to waste less.** Over its last 1,000 updates, where two answers of a turn
  leave the same table and one of them has spent more for it, it was taught the other
  ([the record](../experiments/2026-12-30-a-correction-for-waste.md)). Over 600 deals it
  wastes a play for certain in 0.31 turns a game, where the same network before those updates
  did in 0.48.
- **It learned from half the duels,** its weights moved by Muon
  ([the record](../experiments/2026-12-26-what-learns-faster.md)).
- **Its file is smaller:** 11 MB, for 29 MB.

The checkpoint:

- Format 23, the board read as `mean-pool`, 17,000 updates of its learner, one checkpoint and
  no mean of several.
- **Trained on** 8.84 million duels, 520 an update, by PPO at 1e-4 with an entropy bonus of
  0.03.
- **Its cards:** the 613 lists hold 596 cards. It has met no other in training.
- **Measured** by its first choice, every deal played from both seats:

| Against | with | `gen-3-preview-3` | `gen-3-preview-2` |
|---|---|---|---|
| `gen-3-preview-2` | the tournament lists | 52.1% | |
| [pool-batch-seven](pool-batch-seven.md) | the tournament lists | 67.5% | 66.6% |
| ygo-policies' `generic` pilot | the tournament lists | 87.2% | 86.3% |
| [pool-batch-seven](pool-batch-seven.md) | seventeen decks it never played | 47.3% | 47.0% |
| those decks' own pilots | the same seventeen | 60.0% | 59.5% |

The first share is given to about 0.5 points, and the two last differences to about 1. Both are
measured against the pilots as they are since 25 December 2026; the 63.7% on the second preview's
own card is against the weaker ones of before.

It plays the tournament decks of its season best, and decks of other cards less well. It still
makes large single mistakes, about one in every two games.

## The files

- `gen-3-preview-3.pt`: the network for this repository's tools, its weights and what
  describes them. Played with `python -m ygo_training evaluate-suite gen-3-preview-3.pt
  --suite ...`, or seated in a room of EDOPro with `python -m ygo_training edopro
  gen-3-preview-3.pt --learner DECK`, the deck one of the table's
  ([the commands](../docs/commands.md)).
- `gen-3-preview-3.safetensors`, `gen-3-preview-3.json` and `gen-3-preview-3.outputs.json`: the
  network for a project that seats it without PyTorch: its weights, how it reads its input,
  and what it answers to the decisions of
  [ygo-model-input](https://github.com/fourlastor/ygo-model-input)'s vectors, to check a
  port against (`tools/export_checkpoint.py`).
- `SHA256SUMS`, for `sha256sum --check`.

**A program that seats the older networks does not seat this one.** Its seat has to be a `full`
one of ygo-model-input, and the forward pass has to read what `gen-3-preview-3.json` names under
`reading`. A page can also hand it the whole duel and get the engine's response back, with or
without a look ahead: [`crates/ygo-ahead`](../crates/ygo-ahead/README.md). It has no ONNX file:
a program that plays by one stays with [gen-3-preview-2](gen-3-preview-2.md).

## License

The weights are licensed under the Apache License 2.0, as the code is. Playing them
needs the duel engine and the card scripts, which are licensed under the GNU Affero
General Public License v3 ([the README](../README.md)).

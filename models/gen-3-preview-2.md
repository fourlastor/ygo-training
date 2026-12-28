# gen-3-preview-2: the third generation's early network, trained twice as long

The same run as [gen-3-preview](gen-3-preview.md) taken on from 16,000 to 32,000 updates of
its learner: from nothing, on the 613 tournament lists of the 2010-2011 season, against
itself and its own earlier checkpoints only. No pilot, no recording and no other network
taught it or played against it. It is stronger than the first and still a step on the way:
the generation's own release is still to come.

- **The checkpoint:** format 15, the board read as `mean-pool`, 32,000 updates of its
  learner, one checkpoint and no mean of several.
- **Trained on** 16.64 million duels, 520 an update, by PPO at 1e-4 with an entropy bonus of
  0.03 ([the run's second half](../experiments/2026-12-19-recipe-to-32000.md)).
- **Its cards:** the 613 lists hold 596 cards. It has met no other in training.
- **Measured** by its first choice, every deal played from both seats: on the tournament
  lists, 66.6% against [pool-batch-seven](pool-batch-seven.md), where gen-3-preview wins
  62.4%. On seventeen of the policies' own decks, which it never played in training, 47.0%
  against that network (44.3%) and 63.7% against the decks' pilots (62.7%).

It plays the tournament decks of its season best, and decks of other cards less well. It still
makes large single mistakes, nearly as many as the first; what they are and why they stay is
studied in [the records](../experiments/2026-12-23-can-the-network-tell-its-mistakes.md).

## The files

- `gen-3-preview-2.pt`: the network for this repository's tools, its weights and what
  describes them. Played with `python -m ygo_training evaluate-suite gen-3-preview-2.pt
  --suite ...`, or seated in a room of EDOPro with `python -m ygo_training edopro
  gen-3-preview-2.pt --learner DECK`, the deck one of the table's
  ([the commands](../docs/commands.md)).
- `gen-3-preview-2.onnx`: the network for ONNX Runtime, from C#, Python, JavaScript or C++, with
  a guide to its inputs and its answers:
  [Using a network in a program of your own](../docs/using-a-network.md).
- `gen-3-preview-2.safetensors`, `gen-3-preview-2.json` and `gen-3-preview-2.outputs.json`: the
  network for a project that seats it without PyTorch: its weights, how it reads its input,
  and what it answers to the decisions of
  [ygo-model-input](https://github.com/fourlastor/ygo-model-input)'s vectors, to check a
  port against (`tools/export_checkpoint.py`).
- `SHA256SUMS`, for `sha256sum --check`.

## License

The weights are licensed under the Apache License 2.0, as the code is. Playing them
needs the duel engine and the card scripts, which are licensed under the GNU Affero
General Public License v3 ([the README](../README.md)).

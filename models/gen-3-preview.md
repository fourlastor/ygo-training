# gen-3-preview: an early network of the third generation

A network of the third generation as its recipe stood in December 2026, trained from
nothing on the 613 tournament lists of the 2010-2011 season, against itself and its own
earlier checkpoints only: no pilot, no recording and no other network taught it or played
against it. It is a step on the way, released so that others can play against it: the same
run taken further is stronger, and the generation's own release is still to come.

- **The checkpoint:** format 15, the board read as `mean-pool`, 16,000 updates of its
  learner, one checkpoint and no mean of several.
- **Trained on** 8.32 million duels, 520 an update, by PPO at 1e-4 with an entropy bonus of
  0.03 ([the run](../experiments/2026-12-13-both-dials-long-run.md), its entropy arm;
  [the recipe taken further](../experiments/2026-12-19-recipe-to-32000.md)).
- **Its cards:** the 613 lists hold 596 cards. It has met no other in training.
- **Measured** by its first choice, every deal played from both seats: on the tournament
  lists, 62.4% against [pool-batch-seven](pool-batch-seven.md). On seventeen of the
  policies' own decks, which it never played in training, 44.3% ± 1.2 against that network
  and 62.7% ± 1.3 against the decks' pilots
  ([beside the attention run](../experiments/2026-12-16-attention-from-nothing.md)).

It still makes large single mistakes, ones a search finds and the network does not; what they
are and why they stay is studied in
[the records](../experiments/2026-12-23-can-the-network-tell-its-mistakes.md).

## The files

- `gen-3-preview.pt`: the network for this repository's tools, its weights and what
  describes them. Played with `python -m ygo_training evaluate-suite gen-3-preview.pt
  --suite ...`, or seated in a room of EDOPro with `python -m ygo_training edopro
  gen-3-preview.pt --learner DECK`, the deck one of the table's
  ([the commands](../docs/commands.md)).
- `gen-3-preview.safetensors`, `gen-3-preview.json` and `gen-3-preview.outputs.json`: the
  network for a project that seats it without PyTorch: its weights, how it reads its input,
  and what it answers to the decisions of
  [ygo-model-input](https://github.com/fourlastor/ygo-model-input)'s vectors, to check a
  port against (`tools/export_checkpoint.py`).
- `SHA256SUMS`, for `sha256sum --check`.

## License

The weights are licensed under the Apache License 2.0, as the code is. Playing them
needs the duel engine and the card scripts, which are licensed under the GNU Affero
General Public License v3 ([the README](../README.md)).

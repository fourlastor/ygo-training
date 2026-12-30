# goat-preview-2: a goat network that reads the cards before it answers

A second network of the goat format (April to August 2005), made from nothing on the same
twelve tournament lists as [goat](goat.md)'s: three each of Chaos Turbo, Warrior, Goat Control
and Reasoning Gate. It learned against itself and its own earlier checkpoints only. No pilot,
no recording and no other network taught it or played against it. It stands beside the four
older networks and replaces none. It is a preview: a step on the way, not the end of it.

What differs from the older ones:

- **It reads the cards before it answers.** Each of the answers a decision offers looks at the
  cards of the duel one by one, and at the other answers, before it is scored. The older
  networks score an answer beside one summary of all those cards.
- **It is shown all a player can tell of the duel.** Besides what lies open now: the cards it
  was shown earlier and can still tell apart, what was done to a card, what was activated this
  turn, the counters and words on a card, what was declared or rolled. It is not shown the
  other player's hidden cards, nor the order of a Deck: nothing a person in its seat could not
  know.
- **Its file is smaller:** 11 MB, for 29 MB.

Everything else is as it was: the lists, the rules, the duels an update, how it is taught.

- **The checkpoint:** format 23, the board read as `mean-pool`, 8,000 updates of its
  learner, one checkpoint and no mean of several.
- **Trained on** 4.16 million duels, 520 an update, by PPO at 1e-4 with an entropy bonus of
  0.03, the weights moved by Muon
  ([the record](../experiments/2026-12-28-goat-from-nothing.md)).
- **Its rules:** EDOPro's for the format: Master Rule 1 with the rulings of 2005, and the cards
  at their old wording where the format has one. It knows no other rules.
- **Its cards:** the twelve lists hold 92. It has met no other in training, and is no opponent
  for a deck of another season.
- **Measured** by its first choice, every list against every list from both seats, 2,304 games
  each, a draw counted as half a win ([goat](goat.md)'s table counts wins alone):

| Against | `goat-preview-2` | `goat-8000` |
|---|---|---|
| ygo-policies' `generic` pilot | 94.4% | 92.3% |
| `goat-8000` | 60.0% | |
| itself at 4,000 updates | 53.4% | 52.4% |

Each share is given to about 1.0 point, those against the pilot to 0.5. The pilot
plays any deck and knows nothing of these four.

It still makes large mistakes, answers that another of the same decision beats by 10 points of
the chance to win or more when both are played on: 0.43 a game against itself, where
`goat-8000` makes 0.57.

## The files

This network has no release: it is on Hugging Face alone, in
[fourlastor/ygo-model-releases](https://huggingface.co/fourlastor/ygo-model-releases), under
`goat-preview-2/`, for a project that seats it without PyTorch.

- `goat-preview-2.safetensors`, `goat-preview-2.json` and `goat-preview-2.outputs.json`: the
  network's weights, how it reads its input, and what it answers to the decisions of
  [ygo-model-input](https://github.com/fourlastor/ygo-model-input)'s vectors, to check a port
  against (`tools/export_checkpoint.py`).
- `models/hub-only.json` holds their checksums.

**A program that seats the older networks does not seat this one.** Its seat has to be a `full`
one of ygo-model-input, and the forward pass has to read what `goat-preview-2.json` names under
`reading`. `seat_view` is `full` for it in `releases.json`, so that a page can leave it out. A
page can also hand it the whole duel and get the engine's response back, with or without a look
ahead: [`crates/ygo-ahead`](../crates/ygo-ahead/README.md). It has no ONNX file.

## License

The weights are licensed under the Apache License 2.0, as the code is. Playing them
needs the duel engine and the card scripts, which are licensed under the GNU Affero
General Public License v3 ([the README](../README.md)).

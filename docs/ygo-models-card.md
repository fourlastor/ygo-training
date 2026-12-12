---
license: apache-2.0
tags:
- reinforcement-learning
- game-ai
- yu-gi-oh
---

# ygo-models

Networks that play Yu-Gi-Oh! duels, trained by
[ygo-training](https://github.com/fourlastor/ygo-training). What a network is
shown of a duel, and how that becomes its input, is defined by
[ygo-model-input](https://github.com/fourlastor/ygo-model-input).

## What is here

- `genN/DECK/`: generation N's champion of a deck, a network trained to play
  that deck.
  - `DECK.pt`: the network.
  - `DECK.ydk`: the deck it plays.
  - `run.json`: the settings of its training.
- `genN/students/`: networks that play every deck, each beside the settings
  of its training (`NAME.run.json`).

## Generations

### Gen 1

A champion for each of the 71 decks of
[ygo-policies](https://github.com/fourlastor/ygo-policies), each deck with a
scripted pilot. Each champion is a network of 7M weights trained for its deck
alone, from scratch: 240 updates imitating its deck's pilot, then 720 of PPO,
520 duels an update, half against itself and half against the pilots of
thirteen decks. Its file is the run's last checkpoint, with the optimizer's
state.

Students:

- `seventy-one-champions`: one network of the 71 decks, from scratch. It
  imitated the champions' recorded duels for 11,360 updates, then played
  21,900 updates of PPO against itself, about a quarter of the duels in
  mirrors.
- `batch-seven`: `seventy-one-champions` trained on by PPO as decks of the
  era's video games joined the pool, in seven batches, with distillation
  keeping what it knew of the earlier decks. Gen 2's champions start from it.

### Gen 2

A champion for each deck of the pool, 512 in all, added as they are made.
Each starts from `batch-seven` and is trained by PPO for 960 updates of 520
duels, every duel against itself: its deck in one seat, and in the other a
deck of the pool, drawn so that every cluster of alike decks comes up as
often. From the fifth round of champions on, `batch-seven` plays the other
seat at its first choice and only the champion's seat learns
(`self_play_held` in `run.json`). Its file is the mean of the run's last six
checkpoints, 60 updates apart.

Students are the champions distilled into one network of every deck. At each
decision of a deck that has a champion, the student is taught that champion's
chances over the answers: in duels it plays itself, or, for the `-record`
ones, in a record of the champions' own duels. Each starts from
`batch-seven`, widened to its size, and learns for 4,096 updates, `512-37m`
for 8,192. A name tells how many champions taught it and its size: 7M (a
card's identity 96 wide, a decision 192), 16M (192 and 384), 37M (384 and
768).

`512-37m`, taught by all 512 champions, is gen 2's network. Against
`batch-seven` at its first choice, on the decks of the pool, it keeps 0.875
of what each deck's champion gains over `batch-seven`.

## Using them

Each `.pt` is a PyTorch checkpoint of ygo-training, format 15:
`ygo_training.checkpoints.load_inference_model(path)` builds its network, and
`tools/export_checkpoint.py` writes it as safetensors for a seat without
PyTorch. A `.pt` file is a pickle: load only files you trust.

A `.ydk` file is a deck list in the format of YGOPro and EDOPro.

## License

The networks are licensed under the Apache License 2.0, as the code of
ygo-training is. The duel engine and the card scripts they were trained with
are licensed under the AGPL-3.0 and are not part of these files.

Yu-Gi-Oh! and the names of its cards are trademarks of Konami. This project
is not affiliated with or endorsed by Konami, and holds none of the game's
artwork.

---
license: apache-2.0
tags:
- reinforcement-learning
- game-ai
- yu-gi-oh
---

# ygo-model-releases

The released networks of [ygo-training](https://github.com/fourlastor/ygo-training),
networks that play Yu-Gi-Oh! duels, laid out for a page or a program that loads one
directly: every network of every
[release](https://github.com/fourlastor/ygo-training/releases), the same files with the
same checksums as the release's own, and one list of them. What a network is shown of a
duel, and how that becomes its input, is defined by
[ygo-model-input](https://github.com/fourlastor/ygo-model-input).

## What is here

- `releases.json`: every network, newest release first, and after them those of no
  release. Each entry names its release
  (`release`; the release's tag is `model/RELEASE`), the release's title (`title`), when
  it was published (`published`), its page on GitHub (`url`), the network (`network`),
  the SHA-256 of its weights (`sha256`) and what its seat is shown (`seat_view`): `shown`,
  what lies open, or `full`, all a player can tell of the duel, which a program has to be
  able to show it. One that is not leaves such a network out.
- `RELEASE/NETWORK.safetensors`: the network's weights.
- `RELEASE/NETWORK.json`: how it reads its input.
- `RELEASE/NETWORK.outputs.json`: what it answers to the decisions of ygo-model-input's
  vectors, to check a port against.

Each release's page holds its card, which says what its networks play and how they were
trained and measured, and each network's `NETWORK.pt`, for ygo-training's own tools.
This repository follows the releases: a network is added here when its release is made.
A few networks have no release and are here alone, for a page that seats them: their
`url` is their card in ygo-training.

## License

The weights are licensed under the Apache License 2.0, as ygo-training's code is.
Playing them needs the duel engine and the card scripts, which are licensed under the
GNU Affero General Public License v3.

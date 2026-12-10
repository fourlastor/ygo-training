# ladder-champions: the decks of Beat the Model's ladder, each by its champion of gen 2

One network for each deck of Beat the Model's ladder that has a champion of gen 2,
named after its deck and released to be played against outside the ladder: in its
deck's mirror, or by any other deck. The ladder plays
[pool-batch-seven](pool-batch-seven.md), the network each of these champions starts
from.

- **The checkpoints:** format 15, the board read as `mean-pool`, 7,243,755 weights
  each, as many as `pool-batch-seven`'s. Each is the mean of the weights of its run's
  last six checkpoints, 60 updates apart, at the 960th update (step 83,760).
- **How each was made**, by gen 2's recipe for a champion: from `pool-batch-seven`,
  960 updates of PPO, each of 520 duels, its deck in one seat and in the other a deck
  of the pool, drawn so that every cluster of alike decks comes up as often, played by
  `pool-batch-seven` at its first choice. Only the champion's seat learns.

In the ladder's order:

| Deck | Its list | Files |
|---|---|---|
| Pyramid of Light | `Pyramid of Light.ydk` | `pyramid` |
| Spellcasters | `14 - Spellcaster's Command.ydk` | `spellcaster` |
| Crystal Beasts | `12 Crystal Beast - Rainbow.ydk` | `crystal` |
| Cyber | `Power Surge.ydk` | `cyber` |
| Fabled | `Fabled Encore.ydk` | `fabled` |
| Dark World | `Gates Unopened.ydk` | `dark-world` |
| Blackwing | `Blackwing Assassin.ydk` | `blackwing` |
| Quickdraw Plant | `Quickdraw Plants.ydk` | `quickdraw-plant` |
| Gravekeepers | `Gravekeeper's Tomb.ydk` | `gravekeeper` |
| Agents | `Heaven's Dispatch.ydk` | `agents` |
| Machina | `Machina Gadgets.ydk` | `machina` |
| Verdict | `Claudi-oh's Verdict.ydk` | `verdict` |

Of the ladder's three other decks, Six Samurai joins this release when its champion
is made. Toon and Fortune Lady will have none: they are two of the 32 decks gen 2
holds out, to measure its students on decks they were not taught.

## Playing one

In the lobby of Beat Claudi-oh, the page for duels against this repository's released
networks, a network of this release plays by default the deck it is named after, and the
player picks their own, the same deck for the mirror. In EDOPro a
champion joins a room hosted in LAN mode as a player with its deck,
`python -m ygo_training edopro machina.pt --learner machina`, by the rules of
training's duels: Master Rule 1, 8000 Life Points, a hand of five and one draw a turn.
How to check an installation is in [the commands](../docs/commands.md).

## The files

For each network, by its name:

- `NAME.pt`: the network for this repository's tools (`evaluate-suite`, `edopro`), its
  weights and what describes them.
- `NAME.safetensors`, `NAME.json` and `NAME.outputs.json`: the network for a project
  that seats it without PyTorch: its weights, how it reads its input, and what it
  answers to the decisions of
  [ygo-model-input](https://github.com/fourlastor/ygo-model-input)'s vectors, to check
  a port against (`tools/export_checkpoint.py`).
- `SHA256SUMS`, one for the release, for `sha256sum --check`.

## License

The weights are licensed under the Apache License 2.0, as the code is. Playing them
needs the duel engine and the card scripts, which are licensed under the GNU Affero
General Public License v3 ([the README](../README.md)).

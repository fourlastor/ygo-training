# A network that looks ahead, for a page

A released network answers a decision at once. This module lets it look ahead first: the six
likeliest answers, and doing nothing where it is none of them (the turn ended, a chain window
passed), are each played on, by the network's first choices at both seats, to its next decision two
turns later, in up to 32 worlds, and another answer is given where it turned out clearly better. It
is the search the trainer reads its networks by (`tools/network_search.py`, its screen), built for
WebAssembly with the engine, the pilots' account of a duel and the network in it.

It looks ahead from a command, a chain window, a question of yes or no, and a card picked among those
offered: an effect's target, the monster attacked, the card taken from the Deck or the Graveyard. Of
several picked at once it weighs the first. Where a card the seat cannot see is among them, a Set
monster for one, the worlds are dealt at the command that led to the pick and its plays go on from
there: dealt at the pick, the engine would still hold the card that truly lay there.

**Fair, unless it is opened to cheat.** It knows the other player's list. Their hand, their Set
cards and the order of both Decks are dealt again for every world, so that none of them is known,
nor how a coin will fall. What it was shown of them and can still tell apart it remembers, as a
person does, though the network itself is not shown it again: a card added to the hand in the open
stays in the hand of every world, wherever in it, and a monster turned face-down stays the one it
was. So it goes on by elimination where that is certain: a card Set among the Spells and Traps was
no monster, and the last card of a hand, shown before, is the one Set now. In a play the network
answers for the other player too, and reads their earlier answers as its own: it is given those
that were seen, the commands of cards in the open, and not which cards they Set or what they
declined, which would tell it of the true ones.

Opened with `cheats`, every play goes on from the hidden cards as they truly lie, and only the
engine's chance is drawn again: a page that offers that says so to the person. The other player's
answers in a play are then drawn by the network's odds. At its first choices every world would be
nearly the same play, the cards being known, and an answer that pays against that one reply alone
would look certain to pay.

## Building it

```bash
crates/ygo-ahead/build.sh FOLDER
```

It needs Rust with the target `wasm32-unknown-emscripten`, an Emscripten on the `PATH`, and the
submodules (`git submodule update --init --recursive`). The folder gets `ahead_engine.js` and
`ahead_engine.wasm`, and beside them `ahead.js` with its types, `rule.js`, `engine.js` and
`worker.js`.

## Using it

```js
import { Ahead } from "./ahead.js";

const ahead = await Ahead.open({
  spawn: () => new Worker(new URL("./worker.js", import.meta.url), { type: "module" }),
  workers: 3,
  module: new URL("./ahead_engine.js", import.meta.url).href,
  wasm, // an ArrayBuffer: ahead_engine.wasm
  cards, scripts, weights, // and so are these: cards.json, scripts.bin, the network's .safetensors
  cheats: false,
  rule: {}, // or { lead: 0.05 }: what this network does better by
});
const told = await ahead.think(saved, { seat, seconds: 5, signal });
if (told) answer(told.index);
```

`saved` is the duel so far as text: a record (`seed`, `flags`, `decks`, `start_lp`, `start_hand`,
`draw_count` and `responses`, each a player and its bytes in hexadecimal), or a saved game that holds
one as `duel`, by the engine's rules its `flags` name: goat's are 34226374444. One that names other
`rules` is refused. It is not parsed on the way, since JavaScript would round its seed.
`seat` is the network's, 0 going first, seated without a pilot: its zones are drawn.

The network is any that `tools/export_checkpoint.py` writes: one of the first released kind
(checkpoint format 15), or one whose file says in its header how else it reads its input. `open`
rejects a file it cannot read. `ahead.told` tells of the network opened whether it is shown all a
player can tell of the duel (`--seat-view full`), as its own seats show it here; a host that shows
its seats less cannot ask such a network itself, and has `answer` do it:

```js
const { response, after, looked } =
  await ahead.answer(saved, { seat, looks: true, seconds: 5, signal });
```

`answer` gives the engine's own response to every question of the seat, whatever it asks: a
command, a chain window, one step after another of a selection, a zone. `response` is its bytes as
a record's `responses` hold them, `after` how many of those the record held. With `looks` the
network looks ahead first where `think` would, and `looked` is what that told, or `null`; without,
it answers at once and in one worker, in about a millisecond. It is never `null`: out of time it is
the network's own answer. The same record and seat are given the same bytes, a drawn zone too,
unless the time cut a look short. It rejects as `think` does, and where the seat is asked nothing.

`think` gives `null` where the question is not one to look ahead from, where the time was up before the
duel was taken up, or, unless it cheats, where the engine holds a hidden card in its place (a Set
monster that was attacked, a card a chain uses), which the worlds that can be dealt would give away,
or where an unseen card is among those to pick from and the other player answered something since the
command: the network's own answer stands. Otherwise `index` is the answer, by its place
among the `choices` the network is shown, and `kind` what kind of decision it was. It rejects where it
failed, or where `signal` was aborted. The same duel is always answered alike, whatever the number of
workers, unless `seconds` cut it short. A worker keeps the duel where it was asked last, and follows
only what was answered since.

Give `wasm`, fetched once by the page. Left out, every worker fetches `ahead_engine.wasm` beside
`module` by itself, and where several do so at once Chromium's cache may fail all but one, so that
`open` rejects.

A worker takes 95 MB once it is open, and 160 to 220 MB after three games: a phone may do better with
one.

`rule` holds what is another for this network than in the module's own rule (`RULE` in `rule.js`):
`lead`, how much better than the network's own an answer must turn out, on the value's scale from -1
to 1 (0.1 unless given, five points in a hundred), `errors`, by how many standard errors, `worlds`
and `kept`; `tidy` and `behind`, of an answer that does not lead so but leaves the network's own table
and more as the turn ends, in every world: a card kept, damage dealt, the duel won
([`board.rs`](../ygo-env/src/board.rs)). Such an answer is taken unless it turned out worse, and `tidy`
in what is told is then true. Of two answers that lead, the one that leaves more is taken in the same
way, where it does in `spared` of the worlds and leaves less in none. `tidy: 0` leaves the rule without
both. `ahead.rule` tells the whole of it.

The weights, the cards and the scripts must be those the network plays with: a card without a script
does nothing in a play.

## Testing it

```bash
cargo test --release -p ygo-ahead
node --test crates/ygo-ahead/tests/rule.test.mjs
node crates/ygo-ahead/tests/page.mjs FOLDER DATA WEIGHTS [DUELS]
```

The first needs a release's files where `tools/model_release.py` leaves gen-3-preview-2's, or those
of another network: in the folder `AHEAD_RELEASE` names for its forward pass, the weights that
`AHEAD_WEIGHTS` names for its duels. The last runs the built module in Node on a page's
`cards.json` and `scripts.bin`, and tells its times and its memory. Both hold the fair look-ahead
to this: with other hidden cards every play turns out the same, to the last bit.

This crate is under the GNU Affero General Public License v3 or later, as the engine it is built with.

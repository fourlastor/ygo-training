# Using a network in a program of your own

A released network is a function. You describe one decision of a duel, it gives a score to every
legal choice, and the highest score is what it would play. This page is for putting that
function behind a bot, a dashboard or a page: what to load, what to feed it, how to read the
answer, and how to check you got it right.

You don't need this repository to run a network, only the files below.

## The files

From [the release](https://github.com/fourlastor/ygo-training/releases/tag/model/gen-3-preview-2):

- `gen-3-preview-2.onnx`: the network, for [ONNX Runtime](https://onnxruntime.ai) (C#, Python,
  JavaScript, C++, Java). A processor is enough.

From this repository:

- [`examples/decisions.json`](../examples/decisions.json): three decisions, each with its
  description, the exact inputs made of it, and what the network answers.
- [`examples/ask_network.py`](../examples/ask_network.py): asks the network those three.

## Try it first

```sh
pip install numpy onnxruntime
python ask_network.py gen-3-preview-2.onnx decisions.json
```

```
a chain window: activate a card or pass (it gives itself 41% to win)
   96.8%  Pass
    3.2%  Activate Rainbow Life
```

The same in C# (`Microsoft.ML.OnnxRuntime` from NuGet):

```csharp
using var session = new InferenceSession("gen-3-preview-2.onnx");
var inputs = new List<NamedOnnxValue> {
    NamedOnnxValue.CreateFromTensor("phase", new DenseTensor<long>(new long[] { 3 }, new[] { 1 })),
    NamedOnnxValue.CreateFromTensor("scalars", new DenseTensor<float>(scalars, new[] { 1, 24 })),
    // ... all 45 inputs, by name
};
using var results = session.Run(inputs);
float[] logits = results.First(r => r.Name == "logits").AsEnumerable<float>().ToArray();
float value = results.First(r => r.Name == "value").AsEnumerable<float>().First();
```

## Reading the answer

- `logits`: one score a choice, in the order you gave the choices. The network plays the
  highest, the first of them on a tie.
- **Chances:** a softmax of the scores, `exp(score) / sum of exp(scores)`.
- `value`: from -1 to 1. `(value + 1) / 2` is the chance it gives itself of winning the duel.
  It is best read at the start of a play, not halfway through picking targets.

**Rules on top.** Either let a rule pick the choice and skip the network, or add a number to a
choice's score before you take the highest: +2.3 makes a choice ten times as likely against
the others, -2.3 ten times less. The second keeps the network's judgement where it is sure.

## When to ask it

Ask at every decision with two choices or more, including each step of picking cards.

- **Picking cards goes one card at a time.** Each step offers one `Toggle` a card that can still
  be picked, and `Finish` once enough are picked. Mark the cards picked so far as `selected`
  and count the steps in `step`.
- **Don't ask which zone** a card goes to. Pick one yourself.
- **Leave out** cancelling a selection and shuffling the hand. The network never saw them.
- **Leave out repeats:** a command or an activation it already gave this turn that brought the
  duel back to exactly the same position. Otherwise it can loop. Passing always stays.
- **Leave out** activating a face-up monster whose effects are negated, unless it must.

## Describing a decision

The description is called a view. `examples/decisions.json` has three, and the exact definition
is [`view.rs`](https://github.com/fourlastor/ygo-model-input/blob/main/input/src/view.rs).
Everything is told from the side of the player who decides: player 0 is itself, 1 the opponent.

**Only put in what that player may see.** A hidden card has the code 0. The network was trained
that way, and it plays worse, not better, on anything else.

| Field | What it holds |
|---|---|
| `turn`, `turn_player`, `phase` | turns of both players counted together from 1; 0 its own turn, 1 the other's |
| `life_points` | its own, then the opponent's |
| `piles` | how many cards in Deck, hand, Graveyard, banished, Extra Deck, each its own then the opponent's |
| `summon_used` | the turn player has used this turn's Normal Summon or Set |
| `cards` | every card on the field, in both hands, both Graveyards and both banished piles, and its own Extra Deck. Nothing of the Decks or of the opponent's Extra Deck. The order doesn't matter |
| `chain` | the links of the chain, oldest first: the card's code, whose it is, its place in `cards` (`source`, -1 if it is not there) and the places of its targets |
| `events` | the card being responded to, such as a monster being Summoned |
| `acting` | while a play is being carried out, its card: the attacker when a target is asked, the card activated when a cost or target is asked |
| `question` | its `kind`, `hint` (what a selection is for), `minimum` and `maximum` cards, `forced` (a chain window that may not be passed), `triggers` (only trigger effects are offered), `subject` (the card a question names, or 0) |
| `choices` | what may be answered: `kind`, `card`, `members` (for `Toggle`, the same card again), `description` (the engine's number of the effect, or 0) |
| `history` | its own last 32 answers this duel, oldest first, only those the network was asked for |
| `step` | which step of the same selection this is, from 0 |
| `coin_toss` | heads and tails just tossed, or null |

A card of `cards`: `controller`, `location`, `code`, `position` (0 off the field), `attack`,
`defense` and `level` as they are now, `can_attack`, `battles` (damage calculations this turn),
`counters`, `coin` (1 tails, 2 heads, for cards that keep a coin's result), and whether it is
`selected`, `attacking`, `attacked`, the `event`, `chained` (its effect is on the chain) or
`targeted` by the chain.

### The numbers

| | |
|---|---|
| location | 1 Deck, 2 hand, 3 Monster Zone, 4 Spell & Trap Zone, 5 Graveyard, 6 banished, 7 Extra Deck, 8 under a monster, 9 other |
| position | 1 face-up Attack (and a face-up Spell or Trap), 2 face-down (a Set Spell or Trap), 4 face-up Defense, 8 face-down Defense |
| phase | 1 Draw, 2 Standby, 3 Main 1, 4 Battle start, 5 Battle Step, 6 Damage, 7 damage calculation, 8 Battle, 9 Main 2, 10 End |
| question | 1 Main Phase, 2 Battle Phase, 3 chain window, 4 yes or no, 5 option, 6 battle position, 7 pick cards, 8 pick or unpick cards, 9 pick cards for a sum (levels, Tributes), 11 order, 12 announce, 13 counters, 14 other |
| choice | 1 Normal Summon, 2 Special Summon, 3 change position, 4 Set a monster, 5 Set a Spell or Trap, 6 activate, 7 attack, 8 to the Battle Phase, 9 to Main Phase 2, 10 end the turn, 12 pass, 13 yes, 14 no, 15 option, 16 face-up Attack, 18 face-up Defense, 19 face-down Defense, 21 pick this card, 22 finish, 25 order, 26 announce, 27 counters, 28 other |
| hint (the engine's hint number) | 0 none, 1 Release (500), 2 discard (501), 3 destroy (502), 4 banish (503), 5 to the Graveyard (504), 6 return to the hand (505), 7 add to the hand (506), 8 to the Deck (507), 9 Summon (508), 10 Special Summon (509), 11 Set (510), 12 Fusion Material (511), 13 Synchro Material (512), 14 Xyz Material (513), 15 Tribute (531), 16 face-up (514), 17 face-down (515), 18 Attack (516), 19 Defense (517), 20 equip (518), 21 control (520), 22 attack target (549), 23 target (551), 24 effect (550), 25 confirm (526), 26 any other |

## From the view to the inputs

Two ways:

1. **Use the Rust crate** that made the network's own training inputs:
   [ygo-model-input](https://github.com/fourlastor/ygo-model-input), its `input` folder. It
   reads the view as JSON, builds anywhere (Windows and WebAssembly included) and hands back
   every array. Nothing to get wrong.
2. **Write it yourself** from the tables below, with
   [`pack.rs`](https://github.com/fourlastor/ygo-model-input/blob/main/input/src/pack.rs) as the
   reference. It is about 300 lines in any language.

There are 45 inputs. The first dimension of each is the batch: 1 for one decision. Below, `n` is
the number of cards, `a` of choices, `m` the most cards any choice picks (at least 1), and `h`
the answers in the history (at least 1, a row of zeros when there are none).
At most 160 cards, 64 picked cards and 32 past answers fit; no ordinary duel has more.

### A card, wherever it appears

Four groups hold cards: `state_` (n rows: `cards`), `context_` (7 rows), `action_` (a rows: each
choice's `card`) and `action_member_` (a × m rows: each choice's `members`). Each group has the
same seven arrays. A choice without a card has a row of zeros.

| Array | Type | |
|---|---|---|
| `..._card` | int64 | the passcode, 0 if hidden |
| `..._location`, `..._position`, `..._controller` | int64 | as numbered above |
| `..._categories` | int64, 8 | from the card database: 1 monster, 2 Spell, 3 Trap; attribute; race; level or rank (at most 15); its four archetype codes (`setcode`, 16 bits each, the low 12 bits kept). Attribute and race are the place of their bit, counted from 1 |
| `..._numeric` | float32, 17 | ATK / 4000 and DEF / 4000 as they are now (-1 for "?"), then 0 or 1 for: Normal, Effect, Ritual, Fusion, Synchro, Tuner monster; Normal, Continuous, Equip, Field, Quick-Play, Ritual Spell; Normal, Continuous, Counter Trap |
| `..._status` | float32, 13 | known (0 if hidden), level / 12, can attack, battles / 3, counters / 10, coin tails, coin heads, selected, attacking, attacked, event, chained, targeted |

A hidden card is all zeros but for its location, position, controller and what is seen happening
to it. A card named by a choice that is not among `cards` (one in the Deck, say) has its
printed data, its printed ATK and DEF, and a status of 1 followed by zeros. An alternate artwork
uses the passcode of the original card.

The 7 rows of `context_`: the last link of the chain, the link before it, the attacker, the
attack's target, the event, the question's subject, the acting card. `context_mask` says which
of them are there.

### The rest

| Input | Type and shape | |
|---|---|---|
| `state_lengths` | int64, [1] | n |
| `history_lengths` | int64, [1] | how many answers the history holds: 0 for none, 32 at most |
| `phase`, `decision_kind`, `decision_hint` | int64, [1] | as numbered above |
| `scalars` | float32, [1, 24] | below |
| `action_mask` | bool, [1, a] | true for each choice |
| `action_kind` | int64, [1, a] | the choice's kind |
| `action_scalars` | float32, [1, a, 8] | has a card; must be picked; low 16 bits of its `value` / 16; next 16 bits / 16; number of `members` / 8; index of the effect / 15 (the description's low 20 bits); 1 if the description names a card's effect (any higher bit set); 1 |
| `action_member_value` | int64, [1, a, m] | the picked card's `value` (what it counts for in a sum) |
| `action_member_order` | float32, [1, a, m] | its place / 64 |
| `action_member_mask` | bool, [1, a, m] | true where there is one |
| `history_card`, `history_location`, `history_kind` | int64, [1, h] | each past answer's card, where it lay, and the choice's kind |
| `history_scalars` | float32, [1, h, 2] | index of the effect / 15; 1 |

`scalars`, in order: its Life Points / 8000, the opponent's / 8000, turn / 100, links in the chain /
16, opponent's hand / 10, its Deck / 60, opponent's Deck / 60, 1, turn player (1 its own, -1 the
other's, 0 unknown), its Extra Deck / 15, opponent's / 15, its hand / 10, its Graveyard / 60,
opponent's / 60, its banished / 60, opponent's / 60, `summon_used`, `minimum` / 10, `maximum` / 10,
`forced`, `triggers`, heads / 3, tails / 3, `step` / 10.

Except for Life Points, the turn, the chain and the piles, a divided number stops at 1: counters
of 14 are 1, not 1.4. ATK and DEF stop at 10,000.

## Checking it

1. **The network:** feed it the `inputs` of `examples/decisions.json`. `logits` and `value` must
   match to about 0.001.
2. **Your inputs:** build them from each `view` there and compare them with `inputs`, array by
   array. The card database is EDOPro's `cards.cdb`, table `datas`.
3. **More decisions:** ygo-model-input's
   [`decisions.json`](https://github.com/fourlastor/ygo-model-input/blob/main/input/vectors/decisions.json)
   has 130 views with a checksum of every array, and the release's `gen-3-preview-2.outputs.json`
   what the network answers to each, in the same order.

A mistake here doesn't crash: the network just plays oddly. If it makes plays no player would,
suspect the inputs first.

## What it knows

It learned from the tournament decks of 2010-2011, 596 cards, under Master Rule 1 with 8000 Life
Points. Those are where it is strongest. It will play any deck you describe, but on a card it
never met it only has the printed data to go by. It is not told what a card's text says.

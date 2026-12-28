# Rules over a network

A network answers every decision of a duel by itself. A file of rules sits on top of it: at each
decision your rules are asked first, and where none of them answers, the network's own choice is
played. So you write only the plays you want changed, and the network does the rest.

## Setting up

You need Linux (on Windows: WSL 2, which nobody has tried yet), Rust, a C++ compiler,
[uv](https://docs.astral.sh/uv/) and git.

```sh
git clone https://github.com/fourlastor/ygo-training
cd ygo-training
git submodule update --init --recursive
cargo build --release
uv sync
```

Then a network: `gen-3-preview-2.pt` from
[its release](https://github.com/fourlastor/ygo-training/releases/tag/model/gen-3-preview-2),
which plays the tournament decks of 2010-2011 best. No graphics card is needed.

## A first rule

A file of rules is Python. Every function in it whose name begins with `rule_` is a rule:

```python
def rule_stop_a_lost_attack(position):
    """Don't go on with an attack when every monster left beats the attacker."""
    if not position.attack_again or not position.their_monsters:
        return None                      # not my business: leave it to the network
    if all(m.strength > position.attacker.attack for m in position.their_monsters):
        return position.find("No")
    return None
```

- Return one of the position's choices to play it, or `None` to leave the decision alone.
- Rules are asked from the top of the file down. The first that returns a choice decides.
- [`examples/rules.py`](../examples/rules.py) holds this one and another, ready to run.

## Does it help?

```sh
uv run python -m ygo_training rules gen-3-preview-2.pt my_rules.py --deck blackwing --games 200
```

plays the network with your rules against the same network without them, each deal from both
seats, then the same deals again with no rules at all. It prints:

- how much more often the side with the rules won, and how sure that is (`+4.0 ± 1.5 points`:
  trust it when the first number is at least twice the second);
- for each rule, how often it changed a play and how those duels went with it and without;
  and the same for the duels where its change was the first. With many rules, read the second:
  until a duel's first change its two games are the same game, so only there do the two rates
  speak of the same positions. A rule that speaks late, when a duel is nearly won or lost,
  looks better or worse than it is in the count of all its duels;
- the first few plays each rule changed, with the position (`--show 10` for more).

`--deck` is the deck your side plays and `--against` the deck opposite; give either several
times for several decks. The policies' own decks go by their names (`blackwing`, `machina`,
`gravekeeper`, ...). The network's strongest are the 613 tournament lists it learned on, which
come with the repository. Name their folder first:

```sh
export YGO_EXTRA_DECKS=$PWD/data/decks/tournament-lists-2011
uv run python -m ygo_training rules gen-3-preview-2.pt my_rules.py --deck tl-00156 --against tl-00103
```

| | | | |
|---|---|---|---|
| Blackwings | `tl-00156` | X-Sabers | `tl-00151` |
| Plants | `tl-00003` | Six Samurai | `tl-00002` |
| Gladiator Beasts | `tl-00118` | Infernity | `tl-00270` |
| Agents | `tl-18138` | Lightsworn | `tl-00154` |
| Gravekeepers | `tl-00009` | Machina Gadgets | `tl-00103` |

A `.ydk` file of your own put in that folder, or in a folder named instead of it, is a deck too,
by its name without `.ydk`.

200 duels take about two minutes on four processor threads (`--threads`). A rule that comes up in
one duel of fifty needs many duels before it shows: read the plays it changed first.

## Playing against it yourself

Host a room in EDOPro in LAN mode, under Master Rule 1, 8000 Life Points, a hand of five and
one draw a turn, then:

```sh
uv run python -m ygo_training edopro gen-3-preview-2.pt --learner blackwing \
  --rules my_rules.py --verbose
```

`--verbose` prints every decision and which rule made it. More on rooms is in
[the commands](commands.md#edopro).

## What a rule is given

Only what the network's own seat can see. A card face-down on the other side, or in their
hand, has the name `None`. Rules can't look at it, and the network can't either.

| `position.` | |
|---|---|
| `choices` | everything that may be played now; the engine has already left out what is illegal |
| `network` | the choice the network would make |
| `find(kind, name)` | the likeliest choice of a kind, of a card by name if you give one, or `None` |
| `but(choice, ...)` | the network's best choice other than these |
| `kind` | the question: `Idle` (Main Phase), `Battle`, `Chain`, `YesNo`, `Option`, `Position`, `SelectCards`, `SelectToggle`, `SelectSum`, ... |
| `turn`, `my_turn`, `phase` | `phase` is `Draw`, `Standby`, `Main1`, `BattleStart`, `Battle`, `Main2`, `End`, ... |
| `life`, `their_life` | Life Points |
| `hand`, `monsters`, `backrow`, `graveyard` | your side's cards |
| `their_monsters`, `their_backrow`, `their_graveyard` | the other side's |
| `count(pile, mine=True)` | how many cards in a `deck`, `hand`, `graveyard`, `banished` or `extra` |
| `chain` | the cards of the chain being built, first link first |
| `attacker`, `attack_again` | the monster attacking; whether the question is if its attack goes on |
| `summon_used` | whether this turn's Normal Summon is spent |
| `memory` | a `dict` that lasts the duel, for a plan over several turns |

A card has `name`, `mine`, `attack`, `defense` (as they are now), `strength` (its ATK or DEF, by
its position), `level`, `position`, `in_attack`, `face_down`, `counters` and `targeted`.

A choice has `kind`, `cards`, `card` (the first of them), `chance` (how likely the network is to
play it, 0 to 1) and `names("Card Name")`. The kinds: `NormalSummon`, `SpecialSummon`,
`SetMonster`, `SetSpellTrap`, `ChangePosition`, `Activate`, `Attack`, `EnterBattle`,
`EnterMain2`, `EndTurn`, `Pass`, `Yes`, `No`, `Option`, `Cards`, `Toggle`, `Finish`,
`PositionFaceUpAttack`, `PositionFaceUpDefense`, `PositionFaceDownDefense` and a few rarer ones.

Things to know:

- A play is often several decisions: activating a card is one, each target or material another.
  A rule that activates a card may need a second that picks its target.
- Which zone a card goes to is not asked.
- A choice you can't find in `choices` isn't legal at that moment, or is one of the few the
  engine's seat never offers (cancelling a selection, repeating a play that changed nothing).
- `print(position)` inside a rule shows the position in one line.

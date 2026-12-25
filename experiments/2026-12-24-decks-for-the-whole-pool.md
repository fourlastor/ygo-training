# Decks for the whole card pool, and pilots for them

**Status:** COMPLETED on 2026-12-25 (no player trained; the decks and their pilots are on the policies'
`main`, acf3262, which the trainer's pin holds since the same day)

**Last updated:** 2026-12-25

## The question

Gen 3's lists are tournament decks, and strength gathers on few cards: the 613 hold 596 of the 4,066
cards the game's list names. A network made on them learns neither the other cards nor how to play
against other kinds of decks ([gen 3's candidates](../docs/gen-3-candidates.md), 30). Can decks be made
that cover the pool and are still worth playing, each theme in several builds, so that a network would
learn the theme and not one list? Can they have pilots of their own? And how badly does a network of
the tournament lists play them?

## What there was

| | Decks | Cards of the pool in them |
|---|---:|---:|
| tournament lists | 613 | 596 |
| and the 71 hand-made decks | 684 | 1,132 |
| and the games' own decks | 1,168 | 3,298 |
| in no deck | | 768 |

The games' own decks have themes and little strength: gen 1's network wins 28% with them (the median)
against 40 of our decks, played by itself.

## The decks

552 lists of 113 themes, four to six of most.

- **Begun from the games' decks**, by their themes, in three rounds: fifty themes, fifty more, then the
  cards still in no deck, as further builds of a theme that has a use for them.
- **A theme's builds share a core** of 15 to 30 cards and win in different ways.
- **Few of the Spells and Traps everything plays:** at most six copies of the thirty that tournament lists
  have in common. The pool has some 1,500 others.
- **Ban lists:** 511 are legal under the game's own, 17 under the TCG's of March 2010, 24 under that of
  September 2011. None holds a card forbidden on every list of the period.
- **None asks for a card's name** (Mind Crush, Prohibition): a network cannot use them.
- **Each was built by one agent and read again by another**, which mended the lists itself. The second
  fifty went from 30% to 36% in that reading, by the judge below.
- **The judge** is gen 1's 7M network in both seats against 40 decks. The median is 35%, where the games'
  own versions of the first themes have 28%. It is a second opinion and no more: it undervalues decks
  that need long combinations, and cards it never met.

Tournament lists, hand-made decks and these hold 3,726 of the 4,066 cards. Of the other 340, 285 were
judged not worth a place in any deck, 40 are banned on both of the lists used, and 15 were left out by
their builders.

Three lists were taken for hardly playable from the judge's reading alone, and only one of them is among
the weakest. By three measures put together (its pilot, gen 1's network against the pilots, two networks
with these lists against each other: 48, 48 and 16 games a list) `level-warriors-and-mages-allure-queen`
is the last of the 552, with 8, 19 and 19%, and `space-ships-boss-rush` the 17th from the bottom, while
`dark-scorpions-robbery` is among the best hundred: 48% with its pilot. Some twenty others stand as low as
the first two, so that no list needs to be built again before it is trained on.

They lie in the policies' repository (`themes/`, with a page that says what each theme does). Which list
is of which theme: `data/deck-clusters/new-decks-2026-12-25.json`.

## The pilots

One pilot plays every list of its theme. It says only what it knows better than what stands below it: the
cards many themes share, then the pilot that takes any deck (`Generic`). Written in two passes over all
themes, 37 of them a second time, each read on deals its author had not seen.

Share won against twelve hand-made decks and their pilots, none of them used while the pilots were
written: 26,495 deals nobody had seen, the same for the first three (the themes' pilots now over the
one that takes any deck: +13.0 ± 0.3; over their first pass: +1.3 ± 0.1). 505 lists do better than with
the pilot that takes any deck, 18 no different, 29 worse, none of them by two errors.

| | Won with the 552 lists |
|---|---:|
| the pilot that takes any deck | 16.5% |
| the themes' pilots, first pass | 28.2% |
| the themes' pilots now | **29.5%** |
| gen 1's network, same lists, same opponents, other deals | 35.0% |

What paid, by what it was worth where it was tried:

- **A plan for the whole turn** where a deck makes Synchro Monsters: which Summons lead to which monster,
  before the first is made. Dragunity went from 8% to 46%. It became a planner that several themes share
  (+3.0 ± 1.0, +1.7 ± 1.0 and +1.4 ± 0.8 on three of them).
- **Keeping a card for later.** A shared rule could not be kept from spending what the deck's own plan was
  waiting with. A pilot may now hide a play from every rule for one decision (`leaves`).
- **Knowing its own Deck.** The pilots looked for cards that had long been drawn. A seat that knows its
  list counts what is left of it (`Ctx::left`).
- **Standing up.** The network Summons and attacks where the pilots Set, face-up in 21% of the cases in
  which they laid a monster down. Three rules taken from what it does, for pilots that know their list:
  1400 ATK is an attacker whatever its DEF; a small body that holds better than it hits is Set on the
  first turn; a monster that arrives with a battle to win does not lie down before what else stands there.
  +0.7 ± 0.1 over all lists, 17% of the duels changed.
- **Nothing:** recruiters run into larger monsters on purpose (0.0 ± 0.2, half a duel's worth of what the
  network does), a monster that beats one of theirs stood up before a larger one, small ones stood up
  beside a larger one of ours.

**Mended on the way.** Writing them showed faults in the hand-made pilots of the 71 decks. Of nine looked
into, five were mended, each read on 2,000 deals not used before against the twelve decks of its trials
and against twelve others:

| | Trials' decks | Others |
|---|---:|---:|
| Gem-Knights fuse only where the Fusion Monster has something to do | +6.9 ± 1.0 | +2.8 ± 0.9 |
| Gishki Summon who searches before the Ritual | +2.1 ± 0.6 | +1.1 ± 0.6 |
| Harpie Queen is discarded for the field only where another Lady follows | +1.3 ± 0.6 | +1.2 ± 0.5 |
| Gravekeeper's Visionary costs one Tribute, not two | +0.3 ± 0.2 | +0.6 ± 0.2 |
| Ojamagic goes first at the hand limit too | 0.0 | +0.4 ± 0.2 |

The other four do nothing wrong with the cards of their own list. The remaining 66 pilots play every duel
as before (840 deals of all 71 decks, by digest), and no theme's pilot that stands on a mended one plays
differently for it.

**Card scripts mended too.** The new lists play cards that no deck of the pool held, and seven scripts could
ask their question of a card no longer there, which ends the duel: most often because a cost took the only
target along. 304,704 duels between random players met four of them in 30 duels (Skill Successor, Arcane
Archer of the Forest, Nordic Relic Gungnir and the procedure all Equip Cards share), and the 4.2 million
duels of [the pool made wider](2026-12-25-wider-pool.md) the other three, once each (Magna-Slash Dragon,
Blackwing - Bombardment, Safe Zone). They are mended in the policies, `acf3262`. What still fails is a duel
that fills its memory, once in each of the two.

## How a network of the tournament lists plays them

The network of the 613 lists at 16,000 updates (`taken`) against gen 1's 7M network, which learned the
games' decks and the hand-made ones. Both hold the same two decks, each pair both ways round:

| Decks | Won | Games |
|---|---:|---:|
| the 613 tournament lists | 63.0 ± 0.7% | 4,912 |
| the 552 new lists | 31.8 ± 0.7% | 4,416 |

It falls with what it never met: 36.1, 32.0, 31.2 and 28.1% by quarters of the share of a deck's cards
that `taken` was not trained with. What gen 1's network did not meet changes nothing.

**Longer training mends little of it.** The same games by two runs on the 613 lists at several ages:
`taken`, and the recipe's long run, the same ring with the input of before.

| Run | Updates | The 613 tournament lists | The 552 new lists |
|---|---:|---:|---:|
| `taken` | 4,000 | 53.2 | 29.1 |
| | 8,000 | 58.8 | 31.8 |
| | 16,000 | 63.0 | 31.8 |
| the long run | 16,000 | 63.6 | 30.2 |
| | 32,000 | 66.1 | 31.4 |

Each ± 0.7. `taken` gains 4.2 ± 0.8 points from 8,000 to 16,000 updates with the lists it trains on, and
0.0 ± 0.7 with the others. The long run gains 2.5 ± 0.7 and 1.2 ± 0.7 from 16,000 to 32,000. That makes
6.7 ± 1.1 and 1.2 ± 1.0 over the two doublings, and what reaches the new lists goes to the quarter of them
nearest to what the networks know (+2.7 ± 1.5 and +2.4 ± 1.6; with the other three quarters −0.9 ± 0.8
and +0.8 ± 0.9).

Corrected on 2026-12-25: the long run's 32,000 updates had stood here as an age of `taken`. At the same
age `taken`, with the input of now, is 1.7 ± 0.8 points above the long run with the new lists and level
with the tournament's (−0.6 ± 0.7). One run each: a hint that this input carries further, no more.

So strength on tournament lists says little of strength on the pool. A generation made on them alone would
stay behind the one before it on most decks, and training it longer would hardly change that: other decks
have to be in its duels.

## What follows

- [The pool made wider](2026-12-25-wider-pool.md): that network goes on for 4,000 updates with 396 of the
  new lists beside the 613.
- **The pilots** are opponents that no network was trained with, for measuring.
  [Seated opposite a young network](2026-12-24-early-pilots.md) they do not pay.

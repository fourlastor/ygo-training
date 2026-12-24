# Better pilots, to sit opposite early

Status: COMPLETED (the pilots are better, not ones that reward restraint more; they are on the
policies' `main` and the trainer's pin holds them)

## The question

[Whether the network is too eager with its cards](2026-12-24-too-eager-with-its-cards.md) asks whether
the pilots, seated opposite while the network is young, would teach it restraint. How well they
could depends on how well they play, and that is not fixed: the pilots are rules, and rules can be
improved. Can one night of work on eight decks make pilots that play better and waste fewer cards?

## What is known

- **The pilots carry the habit themselves.** At the same chain windows they activate slightly more often
  than the networks do.
- **October's pass**, eleven decks in some two days: +22 points on Cyber, +5 to +17 on six others, but
  +3.7 on Dragunity, +2.5 on Gladiator and under 1 on Lightsworn. On strong decks single answers were
  worth a point or two each.
- **Rules come in plans.** Cyber's gain was one plan of three parts: +4.6 and +2.1 points in its
  halves, +13.7 with both, +16.7 with the summons that feed them. A rule of Zombie's read +1.9 ± 2.0
  alone and was kept at +2.8 with the three it belonged to. A rule tried by itself and dropped for
  reading nothing may have been a part of something.
- **A plain hold loses.** The eight pilots without Trap Hole, Bottomless Trap Hole and Mirror Force win
  8.5 ± 1.6 points less (400 deals against the recipe's network).
- **What the shared rules lack.** Bottomless Trap Hole and Trap Hole are used at every Summon they work
  on, Mirror Force at every attack; nothing asks what the target is worth, whether another card of
  the chain already takes it, whether a monster of ours beats it anyway, whether a cheaper card would
  do, or whether it leaves by itself at the end of the turn. Rogue Duelist's AI, a generalist for the
  cards of 2004-05 shaped by its players' reports, has a rule for each but the last.

## The decks

Eight: enough for 64 pairings of different kinds of play, few enough for each to get an eighth of the
night and 200 of the 1,600 deals of a screen. All of them hold many cards that can be used at the
wrong moment, and seven are among the kinds the tournament lists are made of (278 of 613 lists). None
wins by a condition of its own. The last three columns are the network's share against the deck's
pilot, 128 games each a point, October's pilots, the eight decks on both sides:

| Deck | Traps, quick effects | Tournament lists | 500 | 2,000 | 16,000 |
|---|---:|---:|---:|---:|---:|
| six-samurai | 14 | 40 | 33% | 35% | 48% |
| machina | 17 | 20 | 27% | 34% | 45% |
| macro-dd | 14 | 0 | 33% | 45% | 52% |
| gravekeeper | 12 | 23 | 44% | 53% | 64% |
| agents | 14 | 27 | 34% | 45% | 59% |
| blackwing | 15 | 44 | 40% | 51% | 66% |
| gladiator | 15 | 31 | 48% | 52% | 66% |
| x-saber | 11 | 93 | 59% | 65% | 72% |
| together | | 278 | 39.6% | 47.5% | 58.7% |

## How the pilots are improved

By one agent, in a copy of the policies of its own: the pinned revision with the two improvements never
taken in (`a13f70b`, `cbc71f0`). Those are the pilots it starts from, and what everything is measured
against. The pin and the trainer's pilots stay as they are.

- **Where to look:** every use of a card at a chain window played on beside a pass, in fresh worlds, by
  what it was used on (`uses.py`): waste measured directly, whether or not the network shares it;
  single answers where the network would do otherwise, both played on (`where_it_leaks.py`); whole kinds
  of decisions, or the cards of a candidate plan, handed to the network alone, together and all but
  each (`handover.py`, October's way of finding its plans); the rules Rogue Duelist's AI has and ours
  lack; a strong player's notes on these decks.
- **An idea of how to judge a use**, from a written description of another duel game's AI (no code of it
  read): by the board it leaves and not by the card it hits, the rest of the battle projected with the
  play and without it and the two boards compared on several counts. Our shared rules look at the one
  monster in front of them. It is tried beside plain prices, which are the better rule if they do as
  well.
- **Cards known from the other side.** Each deck's pilot knows its own cards; of the opponent's, the
  shared rules hold what 344 monsters do when probed alone and what some cards are worth removing, and
  nothing plays differently because a named card stands there. Over 2,400 duels between the pilots
  (`facing.py`) a card is cancelled 0.29 times a game, 0.10 of them by a card in plain sight, nearly all
  of these by Legendary Six Samurai - Shi En (0.68 a game against its deck). What a use is worth does not
  tell one monster from another beyond their ATK and beyond chance (2,384 uses), so no price is fitted to
  single monsters: they are written from what the card does, and measured as a plan.
- **Every rule has a name** that turns it on, so that one build measures any of them alone or together.
- **A plan is measured as a whole**, then without each of its rules. No rule is dropped for reading
  nothing alone: it waits on a shelf, and is tried again with what has been kept since.
- **The loop:** a build in 40 seconds; 1,600 deals to screen, half a minute; 6,400 to confirm on deals no
  rule was chosen on, two minutes; and the pilots' own paired bench. Kept: over nothing by two standard
  errors against the recipe's network at 16,000 updates, and not under nothing by two against the pilots.
- Rules that hold cards back with a reason and read nothing either way are kept apart: they may still
  make a better early opponent.

## Closing readings, fixed before any rule was written

On deals the agent never saw (seeds from 900,000), the pilots it started from and the ones it ends with
on the same deals, the network's side playing the same eight decks:

1. **Better pilots**: 9,600 deals against the recipe's network at 16,000 updates. The gain over nothing by
   two standard errors. Under 2 points it is told as small.
2. **Better in general, not against this one network**: the same against the network at 2,000 updates and
   against gen 2, 4,800 deals each. Over nothing by two standard errors against both.
3. **They reward restraint more**: the chain dial of the other record on the eight decks, the network at
   2,000 updates against the old pilots and against the new. The slope towards patience against the new
   over the one against the old by two standard errors of the difference.
4. Told without a mark: each deck's gain; the share of their chain windows at which the pilots use a
   card, before and after; what is lost at windows where they spend and the network would hold.

The first two say whether a run against them is a fair test of the idea; the third says whether they are
more likely than October's to teach what they are wanted for.

## What the night gave

Some six hours of one agent's work: 65 builds, 181 rules under a name of their own, their plans played
again on thirty sets of deals they were not chosen on. The policies' `main` holds them all at `94d9dd6`
and ends at `4a75682`, where the rules that were tried and not kept are gone: the same play in 18,368
games, digest for digest, its 384 tests passing.

What was kept, points of the pilots' share on fresh deals of the decks concerned, 3,200 or 6,400 a
plan, against the recipe's network at 16,000 updates and against the pilots of the start:

| Decks | The plan | The network | The pilots |
|---|---|---:|---:|
| all | a card about to be lost is used first (six rules) | +0.53 ± 0.14 | +0.55 ± 0.21 |
| all | Solemn Warning also on the Summon that would open the field (three) | +0.41 ± 0.15 | +0.41 ± 0.22 |
| all | the attack that ends the duel comes before anything else | +0.17 ± 0.08 | +0.17 ± 0.08 |
| all | nothing is revived under Necrovalley | +0.20 ± 0.09 | |
| three | a monster is weighed by the ATK it has once it stands | +0.56 ± 0.16 | +0.64 ± 0.35 |
| Agents | an Agent is Summoned before Master Hyperion banishes it | +5.88 ± 0.58 | +5.77 ± 1.82 |
| Agents | the Agents work first (five) | +2.41 ± 0.51 | +3.02 ± 1.31 |
| Agents | Earth finds Hyperion for what she falls to, and three more | +1.41 ± 0.40 | 0.00 ± 1.17 |
| Agents | Trishula (five) | +0.56 ± 0.28 | -0.55 ± 0.67 |
| X-Saber | Emmersblade first, and ten more | +6.16 ± 0.77 | +4.67 ± 1.79 |
| X-Saber | XX-Saber Gottoms only over a bigger monster | +1.59 ± 0.36 | +2.20 ± 0.95 |
| Machina | Gearframe rides the best Machine, bodies wait (nine) | +4.44 ± 0.69 | 0.00 ± 1.46 |
| Machina | what Duality and Gearframe look for (three) | +1.09 ± 0.46 | +1.10 ± 1.17 |
| Gladiator | Hoplomus as the wall, Test Tiger kept, Murmillo mended (six) | +3.94 ± 0.84 | +1.65 ± 2.36 |
| Gladiator | Test Tiger after the attacks, Bestiari for Gyzarus (five) | +2.78 ± 0.54 | +4.40 ± 2.01 |
| Gladiator | the partner that makes Gyzarus is Summoned (three) | +1.97 ± 0.55 | +1.37 ± 1.53 |
| Six Samurai | Shi En before any other Summon, and five more | +2.41 ± 0.48 | +0.55 ± 1.10 |
| Six Samurai | they stand up where they count (five) | +1.53 ± 0.40 | +1.65 ± 1.34 |
| Blackwing | Jin fights, bodies wait (four) | +2.16 ± 0.48 | +2.20 ± 1.02 |
| Blackwing | Sirocco without a Tribute only to win a battle, Blizzard waits (five) | +1.34 ± 0.51 | +0.82 ± 1.32 |
| Macro | Gravekeeper's Servant is known for the lock it makes | +1.84 ± 0.25 | +0.55 ± 0.55 |
| Macro | D.D. Survivor attacks, Return for a Monarch | +0.78 ± 0.35 | +2.20 ± 0.77 |
| Gravekeeper | its answers are kept for what is worth them (eleven) | +1.59 ± 0.65 | +2.75 ± 1.60 |

- **What paid best was reading whole lost games for plain errors**: a monster that destroyed itself
  because the pilot still had another card's target in mind; cards that take one out of a Graveyard
  played under Necrovalley; Kageki weighed by his printed 200 ATK where he has 1,700; 65 turns without
  an attack under a lock no pilot knew.
- **Rules do come in plans.** Six of these paid only as a whole. Gravekeeper's eleven never told from
  nothing one by one, and two groups of them had failed; Six Samurai's last plan holds three rules that
  had failed as a plan of their own.
- **A screen flatters.** The first plan, prices for the shared traps, read +1.4 ± 0.6 on the deals it was
  chosen on and +0.4 ± 0.3 on 6,400 others, and was not kept.
- **A use judged by the board it leaves** lost, -0.9 ± 0.5: the plain prices did as well or better.
- **Knowing the other side's cards** paid for the two locks alone. The cheapest card sent first at
  Shi En read -0.1 ± 0.1, and a monster weighed by what its text still has to give -0.2 ± 0.3.
- **The network's own way, put into a pilot's plan, gave nothing** the four times it was tried. A pilot's
  parts fit each other.
- With some thirty plans played again, one or two of the weakest that passed may be chance.

## The closing readings

The pilots of the start and of the end on the same deals, seeds from 900,001:

| | Deals | Before | After | Gain |
|---|---:|---:|---:|---:|
| the recipe's network at 16,000 updates | 9,600 | 40.9% | 47.7% | +6.84 ± 0.43 |
| the same at 2,000 updates | 4,800 | 53.0% | 60.2% | +7.29 ± 0.61 |
| gen 2 | 4,800 | 34.9% | 39.9% | +4.98 ± 0.58 |

1. **Better pilots: met.**
2. **Better in general: met**, against both.

By deck, against the network at 16,000 and at 2,000 updates and against gen 2:

| Deck | 16,000 | gain | 2,000 | gen 2 |
|---|---:|---:|---:|---:|
| Agents | 41.7 to 53.0% | +11.3 ± 1.2 | +7.8 ± 1.7 | +8.3 ± 1.7 |
| X-Saber | 23.2 to 33.2% | +10.0 ± 1.3 | +10.7 ± 2.1 | +5.5 ± 1.6 |
| Gladiator | 36.9 to 44.2% | +7.2 ± 1.5 | +8.7 ± 2.2 | +5.8 ± 2.1 |
| Machina | 52.6 to 58.5% | +5.9 ± 1.3 | +7.3 ± 1.6 | +3.3 ± 1.8 |
| Gravekeeper | 38.5 to 43.9% | +5.4 ± 1.2 | +6.3 ± 1.7 | +5.7 ± 1.6 |
| Blackwing | 33.3 to 38.8% | +5.4 ± 1.2 | +5.8 ± 1.7 | +6.7 ± 1.5 |
| Macro | 52.7 to 57.5% | +4.8 ± 0.9 | +5.3 ± 1.2 | +0.3 ± 1.1 |
| Six Samurai | 48.0 to 52.6% | +4.6 ± 1.0 | +6.3 ± 1.4 | +4.2 ± 1.4 |

3. **They reward restraint more: not met.** One step towards patience at chain windows is worth
   −1.28 ± 0.17 points to the network at 2,000 updates against the pilots of the start and the same
   against those of the end, −0.01 ± 0.18 apart. A run against them is a fair test of whether pilots
   teach better play, not of whether they teach restraint
   ([is the network too eager with its cards?](2026-12-24-too-eager-with-its-cards.md)).
4. The share of their chain windows was not counted. What they hold and have on the field, less the
   other side's, as their own second to sixth turns begin, went from between −0.04 and +0.16 cards to
   between +0.23 and +0.42, where the network at 16,000 updates in that seat has +0.35 to +0.57. They
   waste less. It does not make waste dearer to who plays them.

Beside the marks, by the agent's own measures: against the pilots of the start 49.6 to 55.8%, +6.2 ± 0.7
(2,912 deals); the pilots of the 63 other decks, which share the general rules, +1.0 ± 0.2 against the
eight's first pilots, none under nothing by two standard errors.

The trainer's pin moved to them the same day (`4a75682`), before anything was trained against pilots.

## Where it lies

`analysis/gen-3/better-pilots/` (ignored): `BRIEF.md`, the measures, the copy of the policies they were
written in, `LOG.md` with every rule tried (its commits are those of `main` under other names: the merge
wrote them again, file for file) and `closing/` with
the closing readings, and October's own record, which was never merged here.

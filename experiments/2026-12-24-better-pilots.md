# Better pilots, to sit opposite early

Status: FUTURE (the pilots are being improved; the closing readings come after, on deals kept aside)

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

## Where it lies

`analysis/gen-3/better-pilots/` (ignored): `BRIEF.md`, the measures, the copy of the policies (branch
`better-pilots`), `LOG.md` with every rule tried, and October's own record, which was never merged here.

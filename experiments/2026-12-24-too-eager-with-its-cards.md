# Is the network too eager with its cards?

**Status:** FUTURE (a measurement on finished networks; it trains none)

**Proposed:** 2026-12-24, halfway through the twenty duels a person plays against the recipe's
network ([can the network tell its mistakes?](2026-12-23-can-the-network-tell-its-mistakes.md)).

**Last updated:** 2026-12-24 (what the measures at hand say; the test designed and its readings
fixed before it ran)

The question: a person who plays the recipe's network finds good sequencing beside wasted cards,
traps and quick effects above all, much as gen 2 plays, and thinks that being over-eager is what
holds it back most: it costs little against a network that plays alike, so that neither its
training nor its search, both against itself, would show it. Would the same network win more if it
were slower to spend its cards, and against whom?

## What is known

- **Gen 2's line learnt patience late, and went on learning it.** `game-0104`'s champion passed
  29.1 chain windows a game at 960 updates and 38.8 at 15,360, about 2.4 more a doubling, while it
  won 1.75 points more a doubling ([a champion sixteen times as
  long](2026-11-28-champion-extended.md)). It activated at 4.9% of its windows at 1,920 updates
  and at 3.9% at 15,360. One deck.
- **Exploiters of gen 1 learnt mostly patience**: traps and quick effects held past the first
  window that allows them, spells held, attacks declined
  ([what the exploiters found](2026-11-25-exploiters-found.md)).
- **From nothing it does not show yet.** At its first choice, over the same 1,496 games, the
  recipe's network activates at 14.6% of its windows at 1,000 updates, 15.6% at 16,000 and 16.8%
  at 32,000. Seed B, at gen 2's entropy bonus, stands at 14.8% and 14.3% at 1,000 and 16,000.
  X-Sabers' champion from nothing goes from 7.5% at 1,000 to 9.5% at 8,000, over 9,808 games and
  more a point.
- **The larger bonus shows in the training duels, hardly at first choice.** There, its answers
  drawn, the recipe's network activates at 13.6% of its windows at 16,000 updates and seed B at
  9.4%; a flatter policy acts sooner ([the entropy bonus](2026-12-03-entropy-bonus.md)). At first
  choice the two are 15.6% and 14.3%.
- **The search's corrections at chain windows go mostly the other way**, an activation where the
  network passed ([is passing a wrong belief?](2026-12-18-pass-or-activate.md)). The search plays
  the network against itself.

## Design

The recipe's network (the entropy arm of seed 2016 at 16,000 updates) plays the same deals several
times, one kind of its answers made more or less likely each time: the scores of those answers are
moved by a fixed step before its first choice is taken. Nothing legal is added or taken away. A
step of 1 is a factor of 2.7 in the odds.

- **chain**: Pass moved, wherever a chain window may be passed.
- **main**: every activation in its own Main Phase moved.
- **attack**: every attack moved.

Each at two steps and one step to each side, 4,000 games a setting. Its deck is one of the 613
tournament lists. Opposite sit, in turn: itself as it plays, on another list; gen 2's network, on
another list; the policies' pilots, on the seventeen decks of the from-nothing suites. The pilots
are the only players here of another style than a network's.

`tilt.py`, beside the separability scripts.

## Readings, fixed before it ran

For each dial and opponent, the slope: points won for each step towards patience, by a line through
the four settings, game by game on the same deals, with its standard error over the games.

1. **Too eager** against an opponent: its chain slope is over 0 by two standard errors. **Too
   sparing**: under 0 by two. Otherwise the amount it spends is about right for how it judges.
2. **Hidden by playing alike**: the chain slope against gen 2 or the pilots is over the one against
   itself by two standard errors of their difference.
3. **How much it is worth**: the best setting of the four over its plain play. Under a point
   against every opponent, how readily it spends is not what holds it back, and the wasted cards
   are a matter of which card on what.
4. Told beside, without a mark: the same of the other two dials.

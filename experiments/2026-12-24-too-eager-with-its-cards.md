# Is the network too eager with its cards?

**Status:** COMPLETED (a measurement on finished networks; it trained none)

**Proposed:** 2026-12-24, halfway through the twenty duels a person plays against the recipe's
network ([can the network tell its mistakes?](2026-12-23-can-the-network-tell-its-mistakes.md)).

**Last updated:** 2026-12-24 (read: it is not too eager. Against itself it spends about the right
amount, against gen 2 and the pilots too little; no setting of its patience is worth a point. The
pilots, before their improvement or after, would not teach it restraint)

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
- **From nothing it does not show yet.** At its first choice, over the same 47,904 games a point,
  the recipe's network activates at 11.1% of its windows at 1,000 updates, 9.9% at 2,000, 10.6% at
  16,000 and 10.9% at 32,000. Seed B, at gen 2's entropy bonus, stands at 9.6%, 10.0% and 9.2% at
  the first three. X-Sabers' champion from nothing goes from 7.5% at 1,000 to 9.5% at 8,000, over
  9,808 games and more a point.
- **The larger bonus shows in the training duels more than at first choice.** There, its answers
  drawn, the recipe's network activates at 13.6% of its windows at 16,000 updates and seed B at
  9.4%; a flatter policy acts sooner ([the entropy bonus](2026-12-03-entropy-bonus.md)). At first
  choice they are 10.6% and 9.2%, 4.09 activations a game against 3.80.
- Those figures were put right the same night, before anything was read from the test: the ones
  first written here, 14.3 to 16.8%, were of the first deck of each suite alone.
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

## The habit's beginning (added the same night, before it ran)

The question behind it: until its first past self, at 2,000 updates, the recipe's network meets only
itself, at first close to random play. A card wasted then may go unpunished and the habit stay. Would
the pilots, seated opposite in that phase as opponents and not as teachers, punish it?

What bears on it:

- **With the pilots' decks on both sides the network passes them at about 2,000 updates**: 40.2% at
  500, 44.9% at 1,000, 50.6% at 2,000, 55.3% at 4,000 and 62.7% at 16,000 (4,624 games a point), on
  decks it never trained on. The tournament lists have no part in it.
- **An early habit lasts.** Gen 1's line began as copies of the pilots, and one of their rules still
  showed two generations on ([where gen 3 starts](../docs/gen-3-candidates.md), 27). That line is
  found over-eager as well.
- **What the network spends and its pilot would hold does not change with training.** Each deck's pilot
  asked beside the network in 340 games against the pilots: a chain window where only the network
  activates comes 1.31 times a game at 500 updates, 1.30 at 1,000, 1.20 at 2,000, 1.27 at 4,000 and at
  16,000, 1.23 at 32,000. Gen 1 stands at 0.82 and gen 2 at 0.83.
- **The pilots are not the more patient.** At the same windows they activate at 14 to 20%, the
  networks at 12 to 18%; where only the pilot activates comes 1.4 to 2.1 times a game.

Two tests, on the recipe's network at 1,000, 2,000 and 16,000 updates, the pilots' seventeen decks on
both sides:

- `tilt_own.py`: the chain dial as above, on the same deals against itself and against the pilots.
- `where_the_pilot_holds.py`: windows where the network activates and its deck's pilot would pass, and
  the other way about, 200 of each a network, from its games against the pilots. Both answers are
  played on to the end in 24 fresh worlds, the other seat its deck's pilot or the network itself.

**Which pilots.** Changed the same night, before anything of this part was read. The trainer's pin has
the pilots' rules of October, and two sets of improvements made since were never taken in. This part,
and the pilots of the first part, are played with both:

- **Set monsters attacked from 600 ATK and not from 1,900** (policies `a13f70b`). It bears on the
  question: a pilot that leaves a Set monster alone rewards waiting, and a copy of such pilots had
  learned to wait behind them.
- **Rules of eleven decks, found against October's network** (`cbc71f0`, [the improved
  pilots](2026-10-23-improved-pilots.md)). Three of the seventeen decks here are among them: Zombie,
  Gladiator and Lightsworn.

They were built beside the pin, which stays (`improved-pilots/` beside the scripts has the patch and the
library); their 357 tests pass. The network's own games are the same with either build in 218 of 240;
in the other 22 the winner, the turns and the counts of its answers are the same, and in the one
followed decision by decision only the zone of a card differed, which its pilot chooses. The networks
at 2,000 and 16,000 updates play October's pilots as well, on the same deals, to tell what the
improvements change. The counts above are of October's pilots. The readings hold for the pilots
played: pilots changed again mean both tests played again.

Readings, fixed before they ran:

5. **The pilots would teach restraint early**: at 1,000 and 2,000 updates pooled, the chain slope
   against the pilots is over the one against itself by two standard errors of the difference; or at
   the windows where only the network activates, passing is worth more against the pilot than against
   itself by two standard errors.
6. **The pilots know better there**: at those windows passing pays against the pilot by two standard
   errors. Under 0 by two, what they would hold is better spent.
7. Neither: seated opposite, the pilots would not teach it restraint, whatever else they may teach.

## What was found

Points won for each step towards patience at chain windows, on the same 4,000 deals a setting. Under 0,
spending sooner pays.

| The network at 16,000, on the tournament lists | Each step | Best of the four settings |
|---|---:|---:|
| against itself | −0.30 ± 0.18 | −0.53 ± 0.49 (one step sooner) |
| against gen 2 | −0.95 ± 0.18 | −0.03 ± 0.45 (one step sooner) |
| against the pilots | −1.00 ± 0.16 | +0.30 ± 0.38 (one step sooner) |

| On the pilots' decks, both sides | Against itself | Against the pilots | The difference |
|---|---:|---:|---:|
| after 1,000 updates | −0.57 ± 0.19 | −1.06 ± 0.18 | −0.50 ± 0.25 |
| after 2,000 | −0.77 ± 0.19 | −0.91 ± 0.18 | −0.14 ± 0.25 |
| after 16,000 | −0.57 ± 0.17 | −0.37 ± 0.16 | +0.20 ± 0.23 |

1. **Too eager: not met, against anyone.** Against gen 2 and the pilots the network is too sparing by
   the mark; against itself the amount it spends is about right.
2. **Hidden by playing alike: not met.** Against others patience is worth less than against itself, not
   more: −0.64 ± 0.25 for gen 2, −0.70 ± 0.24 for the pilots.
3. **Worth under a point against every opponent.** How readily it spends its cards at chain windows is
   not what holds it back. The wasted cards a person sees are a matter of which card on what.
4. The other two dials, without a mark, were given up after three settings of the Main Phase's, against
   itself. None beats plain play: one step towards holding −1.20 ± 0.52, two −1.40 ± 0.65, one towards
   activating sooner −0.76 ± 0.50.
5. **The pilots would teach restraint early: not met.** The slope against them is under the one against
   itself, −0.32 ± 0.18 at 1,000 and 2,000 pooled. At the windows where only the network spends, holding
   is worth −0.34 ± 0.34 more against the pilot than against itself.
6. **The pilots know better there: not met.** Holding what the pilot would hold is worth +0.10 ± 0.43
   against it at 1,000 and 2,000 pooled, −1.60 ± 0.85 at 16,000.
7. **So it stands.** Seated opposite, these pilots would not teach it restraint, whatever else they may
   teach. Better pilots do not change that: against those of the same night's work a step towards
   patience is worth −1.28 ± 0.17 at 2,000 updates, the same as against those before
   ([better pilots](2026-12-24-better-pilots.md)).

Where only the pilot spends, holding costs the young network (−2.03 ± 0.67 against itself at 1,000 and
2,000): what it passes up there it should have used. At 16,000 that is gone.

## What it bears on

- The habit a person names is real play and not an amount. A lever on how often it acts, a lower entropy
  bonus late or a price on spending, has nothing to gain here.
- [Pilots opposite early](2026-12-24-early-pilots.md) could not be argued for by restraint. What was
  left, which card they punish and habits no dial here moves, was tried the next day and gave nothing.

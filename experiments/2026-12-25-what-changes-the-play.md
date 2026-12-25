# What changes how the network plays? One change at a time to a theme's champion

**Status:** FUTURE (its first arms begin on 2026-12-25)

**Agreed:** 2026-12-25, the day it was proposed: as many ways as there are time for, to find one that
makes the network play better, before gen 3 settles whether it trains champions or one network of all the
decks.

**Last updated:** 2026-12-25 (designed, its readings fixed)

The networks of every deck leave their searches a large mistake in some three duels of four, a decision
whose other answer is ten points or more better, and spend cards a person would keep. What changes that?

## What is known

- **The mistakes are exceptions.** The usual answer is right at 105 decisions of 106, and nothing a
  network holds or is shown tells the others from them beyond three pairs of four
  ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)). Neither the entropy bonus between 0.01
  and 0.03, nor the network's width, its attention, its critic, more of the search's games to imitate, nor
  pilots for opponents left fewer.
- **Practice does, slowly.** With one list from nothing, by the searches at 4,000, 8,000 and 16,000
  updates: 0.58, 0.50 and 0.38 large mistakes a game with Heralds, 0.75, 0.68 and 0.59 with X-Sabers, where
  the network of every list has 0.74 and 0.75 at 16,000
  ([2026-12-22](2026-12-22-champion-from-nothing.md)). A theme's champion begun from that network has 0.56
  for 0.67 with Blackwings and 0.69 for 0.75 with X-Sabers after 4,000
  ([2026-12-24](2026-12-24-theme-champion.md)).
- **Six agents were asked,** each from one side (a coach reading thirty mistakes, the learning, the
  planning, the style, a sceptic, the code): `analysis/gen-3/panel-2026-12-25/`. None found a fault in how
  it learns. What they agree on:
  - A large mistake and a wasted card are two things. Of the 411 with Blackwings 171 are a card it should
    have used, 88 one it should have kept, the rest another card or another order. The search sees little
    of the waste, the same network sitting in both its seats.
  - The duels it learns in are not those it plays: with its answers drawn, 10 a game are not its first
    choice, and its own Main Phase is played to the end in 41% of its turns, in 25% of those of four
    commands or more.
  - Once a duel is all but decided its answers are near random: no answer changes the result there.
- **A champion's change is read beside another network's.** At the 871 large mistakes of the network both
  themes' champions began from, the odds of the better answer rose with 4,000 updates of the theme by 0.46
  ± 0.11 more than where the other answer is no better. With as many updates of every deck (the wider
  pool's, begun from the same network) they rose by 0.27 ± 0.11 more: 0.19 ± 0.14 apart, not told apart.
  Any later network leaves some of its start's own errors behind.

## Protocol

- **The champion of Blackwings, made again with one change.** Begun from the network of every list at
  16,000 updates (`taken`), 4,000 updates of its learner, seed 2016: the lists, the opponents, the deals
  and the recipe of the plain champion ([2026-12-24](2026-12-24-theme-champion.md)), which it is read
  beside.
- **Measured** as that one was, on the same deals: at 500, 1,000, 2,000 and 4,000 updates, the recipe's
  network at 32,000 updates in the other seat with each of the 613 lists.
- **Searched** at 4,000 as that one was, on the same deals: a game against each list.
- **Asked** what it would play at 1,000 and at 4,000 at every decision of `taken`'s search.
- What pays with Blackwings is made with X-Sabers, beside that theme's plain champion.

Launcher: `experiments/commands/what-changes-the-play.sh`.

## The arms

Each written here, with what is expected of it, before it runs.

- **`calm`: less left to chance.** The entropy bonus at 0.004 for 0.03, answers drawn at a temperature of
  0.5 for 1, past selves at their first choice. In duels nearer to those it plays, a line of several steps
  and a card held back should pay what they are worth. Three of the six agents name it. Against it: with
  the bonus at 0.01 and at 0.03 two networks from nothing leave their searches as much and act as often at
  their first choice. Little is expected at the mistakes; it is the waste it is for.
- **`full`: shown all a player can tell.** `train --seat-view full`, begun from the same network made to
  read it, which plays as it did. The champion from nothing with this view
  ([2026-12-23](2026-12-23-champion-with-the-full-view.md)) is put off for it: at a quarter less time, and
  beside a champion that has been searched. A tenth of the mistakes at most is expected.
- **`fast`: a learning rate of 3e-4** for 1e-4. If practice is what lowers the mistakes and is slow, does
  a larger step make it faster? The rate is the one settled for PPO in October, on one deck, and has not
  been tried on a champion begun from a strong network.
- **`drills`: the riskiest decisions played out,** being built. December's update
  ([2026-12-17](2026-12-17-every-answer-a-turn-on.md)) with three changes: the decisions are the ones a
  detector is surest are mistakes, of the champion's seat alone, and not drawn at random; the likeliest
  answers alone are played on; and they are played on at the first choice. December's met some 6 large
  mistakes an update, this one would meet some 90.

## Readings, fixed before any arm runs

1. **Fewer large mistakes?** Those a game in its search, less the plain champion's 0.56, game by game on
   the 613 deals (an error of some 0.045):
   - *It pays:* 0.10 or more under it, and by two standard errors. It is then made with X-Sabers, and taken
     where the two themes together are 0.10 or more under their plain champions and by three errors.
   - *It does not:* less than 0.05 under it.
   - *Perhaps:* between. It and the plain champion are searched again on other deals (of seed 7012), and
     read once more on all 1,226 games.

   One theme alone settles nothing: of ten arms that change nothing, chance would show one that pays about
   one time in eight.
2. **Is it as strong?** Points won of the measure at 4,000, less the plain champion's 51.4%, on the same
   deals. *No weaker:* not under it by 1.5 points or more. An arm that is weaker by more is not taken,
   whatever its mistakes. *Stronger:* by 2.0 or more, told as a gain of its own.
3. **Its style,** told without a mark, from the same games: the plainly wasteful plays a game
   ([2026-12-24](2026-12-24-early-pilots.md)), how often its first choice is followed once the duel is
   decided, and at chain windows how often it acts and how often what it uses does nothing.
4. **For `drills`, an early look.** At 1,000 updates, over `taken`'s large mistakes less its other
   decisions, the change of the better answer's odds beside the plain champion's at 1,000: stopped there
   unless it is 0.10 or more over it.

## Cost

An arm takes some six hours of the CUDA machine or five of the development machine: 4.3 or 3.5 to train,
half an hour to measure, an hour to search. `drills` trains at a bit over half that pace.

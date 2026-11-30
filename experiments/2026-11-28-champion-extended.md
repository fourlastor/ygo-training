# A champion sixteen times as long

**Status:** COMPLETED

**Proposed:** 2026-11-28, after [A cap on the champions' backrow](2026-11-28-backrow-cap.md)
was read. Its design was written and agreed that day, before it ran. Its reading is told
without a mark.

**Last updated:** 2026-11-30 (its deck-out wins read: the champion beating stall decks, its
passivity kept to those matchups; read on 2026-11-29: about 1.75 points a doubling from 960 to
15,360 updates, against the decks met and those held out alike, with no bend; closed)

Whether a champion goes on gaining as it has, about a point for each doubling of its
training, when it is trained sixteen times as long: to 15,360 updates, some 15,500 duels
against each deck it meets, as many as a pairing exploiter had played in its one pairing
after 30 updates.

## Why

- A champion plays 960 updates of 520 duels, 499,200 duels, against the 514 decks of the
  pool it meets (its own among them, none of the 32 held out), each cluster alike: 31,200
  against each cluster's decks, so 612 to 1,642 against each deck, 891 at the median,
  as its cluster is larger or smaller.
- A pairing exploiter gains 10.92 ± 0.31 points in its pairing after 240 updates, 124,800
  duels there, and 4.33 after 30 updates, 15,600 duels
  ([How fast the pairing exploiters learn, and what they change](2026-11-28-pairing-exploiters-curve.md)).
  What it learns stays in its pairing
  ([How far the pairing exploiters' gain carries](2026-11-28-pairing-exploiters-breadth.md)).
- A champion's gain over batch seven grows with the logarithm of its length
  ([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md)):
  - from 120 to 960 updates, +1.2, +1.1 and +1.0 points a doubling, the sixteen
    champions of the first round pooled;
  - from 960 to 2,040, +1.0 ± 0.3, nine champions trained past 960 by the recipe before
    the fifth round; each of them from +0.1 to +3.7.
- No champion was trained past 2,040 updates. A gain that goes on at a point a doubling
  costs a doubling of a champion's training for each point. One that grows faster, as
  its duels against each deck reach the thousands from which the exploiters learn their
  pairings, would make longer champions worth their cost.

## Design

- **The champion**: `game-0104`'s, of the seventh round, made by the recipe from the fifth
  round (batch seven held in the other seat at its first choice, the champion's own seat
  alone learned from; `cluster-champions.sh` with `HELD=1`). Its gain over batch seven at
  960 updates, +5.23 ± 0.52 points against the decks met, each cluster alike, is near the
  seventh round's median (+4.9).
- **The run** goes on from its 960th update, its last checkpoint with the optimizer's state,
  to 15,360 by the same recipe, nothing else changed:
  - `cluster-champions.sh` at the commit the run was made at (`8c4d8cec`);
  - the same duels, 520 an update against the same decks drawn the same way, the same
    rate, seed and schedules (none depends on how long a run is to be).
  - It runs alone on the card with 24 engine threads, where the run was made six at a time
    with 4 each. That changes how its duels in flight finish, not the recipe.
- **Measured** at 1,920, 3,840, 7,680 and 15,360 updates, by the mean of the last six
  checkpoints there, 60 apart, as at 960. Each mean plays its deck's suite against batch
  seven at its first choice, on the deals of its measure at 960
  (`analysis/many-teachers/champions/game-0104/`: 16 games against each of the 514 decks
  met, 64 against each of the 32 held out, 10,272 games), with the same threads and slots.

## What is told (fixed before it runs, without a mark)

At each point, against the decks met each cluster alike and against those held out each
deck alike, as a champion's gain is read (`tools/deck_clusters.py gain`):
- its gain over batch seven;
- its gain over itself at 960, paired by opponent on the same deals;
- what it adds over the point before it, paired the same way.

Beside: the doublings before, +1.2, +1.1 and +1.0 points from 120 to 960 and +1.0 ± 0.3
from 960 to 2,040.

## What it decides

- **About a point a doubling, to the end**: a champion's length buys its gain at the same
  rate far past 960 updates, a doubling of its training for each point.
- **More, growing with the length**: past some length a champion learns faster, as the
  exploiters learn a pairing from thousands of its duels. Longer champions are then to be
  weighed against more of them.
- **Less, or nothing**: a champion's play of its deck stops gaining past some length.

The reading says which of these the measures stand nearest to. It does not fix a mark.
One deck tells of one deck: over the doubling past 960 the ten champions trained past it
added from +0.1 to +3.7 points.

## Where and when

On the development machine's card, from 2026-11-28: 14,400 updates alone on the card, by
reckoning some 650 an hour, about a day; each point is measured beside the training of the
next. The run keeps the six checkpoints of each mean, its latest and those a duel the engine
stopped was played with.

Made by `experiments/commands/champion-extended.sh`, read by
`tools/champion_extended.py report` (`tests/test_champion_extended.py`).

## Results (read on 2026-11-29)

Each point is the mean of the last six checkpoints there, against batch seven on the deals of
the measure at 960, in points. Each gain over another point is paired by opponent on the same
deals.

| Updates | Over batch seven, decks met | Held out | Over the point before, met | Held out | Over itself at 960, met | Held out |
| --- | --- | --- | --- | --- | --- | --- |
| 960 | +5.23 ± 0.52 | +5.40 ± 1.14 | | | | |
| 1,920 | +7.34 ± 0.58 | +7.03 ± 1.33 | +2.11 ± 0.48 | +1.64 ± 1.08 | +2.11 ± 0.48 | +1.64 ± 1.08 |
| 3,840 | +8.35 ± 0.60 | +8.28 ± 1.05 | +1.01 ± 0.50 | +1.25 ± 1.07 | +3.12 ± 0.51 | +2.88 ± 1.03 |
| 7,680 | +11.06 ± 0.65 | +10.01 ± 1.31 | +2.71 ± 0.55 | +1.73 ± 0.79 | +5.83 ± 0.56 | +4.61 ± 1.13 |
| 15,360 | +12.14 ± 0.66 | +11.62 ± 1.32 | +1.08 ± 0.56 | +1.61 ± 1.14 | +6.91 ± 0.57 | +6.23 ± 1.42 |

- **About the same each doubling, to the end.**
  - The four doublings from 960 add +6.91 ± 0.57 points against the decks met, 1.73 a
    doubling.
  - A line through the five points rises 1.75 a doubling, and every point lies within half a
    point of it.
  - The first two doublings add +3.12 ± 0.51, the last two +3.79 ± 0.56.
  - One by one the doublings alternate, +2.11, +1.01, +2.71 and +1.08. Each is within about
    two standard errors of 1.75, and nothing rises or falls along them.
- **The decks held out gain as much**: +6.23 ± 1.42 over 960, about 1.6 a doubling.
- **No faster learning once a deck's duels reach the thousands.** At 15,360 updates the
  champion has played 9,800 to 26,300 duels against each deck it meets, 14,300 at the median.
  That is about as many as a pairing exploiter plays in its one pairing in 30 updates (15,600),
  which gain it 4.33 points there. The champion's gain kept the same pace past that point.
- **This deck gains faster than the pool's champions did over their first doubling.** It
  added +2.11 from 960 to 1,920. The nine champions trained past 960 before the fifth round
  added +1.0 ± 0.3 there, each from +0.1 to +3.7. Its pace is its deck's. Whether others
  keep theirs as long is not told.

Beside the reading, how the games ended, on the suite against the decks met (8,224 games):

| Updates | Wins | Of them by the other's deck-out | Losses by its own deck-out | Passes at chain windows, a game |
| --- | --- | --- | --- | --- |
| batch seven | 2,601 | 81 | 153 | 27.06 |
| 960 | 3,051 | 175 | 105 | 29.08 |
| 1,920 | 3,212 | 205 | 114 | 32.73 |
| 3,840 | 3,298 | 249 | 116 | 34.51 |
| 7,680 | 3,507 | 299 | 105 | 36.83 |
| 15,360 | 3,606 | 330 | 100 | 38.82 |

- Of the 555 more wins from 960 to 15,360, 155 were by the other player's deck-out, 28%. The
  share was 21% from batch seven to 960, and 27% from 960 to 7,680.
- Against the decks held out (2,048 games), the wins rose by 127 from 960 to 15,360, and the
  deck-out wins from 26 to 41, 12%.
- The champion's passes at chain windows rose from 29.1 a game at 960 to 38.8 at 15,360,
  about 2.4 a doubling.

## The deck-out wins (read on 2026-11-30)

Whether the champion's deck-out wins come from a stall that works only against batch seven:
waiting a game out, which an opponent who used the time would punish.

They lie in the slowest matchups. By the length of batch seven's own games with `game-0104`
(its measure before the champion), on the deals of the measure:

| Batch seven's games with `game-0104` | Decks | Games | Deck-out wins, 960 → 15,360 | Wins, 960 → 15,360 | Turns a game, 960 → 15,360 |
| --- | --- | --- | --- | --- | --- |
| under 14 turns | 308 | 4,928 | 37 → 40 | 1,613 → 1,883 | 11.4 → 11.8 |
| 14 to 16 | 79 | 1,264 | 7 → 20 | 522 → 615 | 14.4 → 15.0 |
| 16 to 18 | 51 | 816 | 16 → 35 | 336 → 396 | 16.7 → 17.4 |
| 18 to 20 | 26 | 416 | 17 → 21 | 188 → 210 | 18.9 → 19.7 |
| 20 to 22 | 11 | 176 | 6 → 24 | 81 → 109 | 20.4 → 22.0 |
| 22 or more | 39 | 624 | 92 → 190 | 311 → 393 | 27.9 → 31.9 |

- The 39 slowest are stall decks: Destiny Board, stone walls behind Canyon, Machina behind
  Draining Shield and Sakuretsu Armor, turtles behind Messenger of Peace and Gravity Bind,
  burn and lock with D.D. Borderline and Nightmare Wheel. Against them the whole gain from 960
  is deck-out wins. Against the 308 fastest the deck-out wins did not grow, while the wins
  rose by 270.
- Five of the 15,360's deck-out wins against the slowest, each on a deal it lost at 960, were
  played again and watched, each decision beside the answers offered and both networks'
  probabilities (`analysis/deckout-games`). The stall decks' cards stop or punish attacks,
  and the champion stopped attacking into them. The other Deck ran out by batch seven's own
  draw spells (Destiny Board) or by draws the champion forced in the other four: Card
  Destruction while the other player's hand outnumbered its Deck, Cyber Jar, Morphing Jar.
  Batch seven misplayed in them: Destiny Boards Set and activated after the Spirit Messages
  they need were in the Graveyard, a Time Machine bringing back the champion's monster.
- The attacks it declines lose against batch seven. In the search's games, one against each
  deck met ([A search with the network as its judge](2026-11-29-network-search.md)), at Battle
  Phase commands where the champion declined an attack on offer, attacking instead, played on
  by both networks in the same worlds, lost on average: against the 39 slowest, −5.0 ± 1.2
  points where the network gave the attack under 5% and −1.0 ± 1.4 where it gave 5% to 50%;
  against the others −7.0 ± 0.9 and −2.9 ± 1.0. At 960 it was −1.6 to −6.2 alike.
- It declines more of them against the slowest than it did: 35% of the attacks on offer at
  15,360 (at 138 of 395 Battle Phase commands), 23% at 960 (73 of 318). Against the others,
  11% at both (351 of 3,160; 361 of 3,293). On the same decisions of the watched games, the
  960 attacked where the 15,360 does not: Elemental HERO Dark Neos against a Destiny Board that
  could no longer win, 88% to 98% at 960 and under 10% from 3,840; Elemental HERO Flare Neos
  against two Draining Shields, Sakuretsu Armor and Waboku, 99.9% at 960 and 0.5% at 15,360.
- The size of its Deck does not make them. `game-0104` holds 42 cards and 29 of the 39
  slowest decks 40. Batch seven, playing `game-0104` in the same matchups, won 37 deck-outs
  against those 40-card decks and lost 48; the champion at 15,360 won 141 and lost 6. Against
  the ten of 42 cards or more it wins by the other player's deck-out as often: 49 of 160
  games, 31%, against 141 of 464, 30%.
- The trainer's returns are not discounted (`gamma` 1.0 in `ygo_training/ppo.py`): a win on
  turn 38 counts as one on turn 21. Where the champion is sure of a game (it rated its chances
  at 95% to 100% in the watched games), nothing in its training makes it end the game sooner.
  In one it held for two turns a Card Destruction that would have decked the other player.

This reads as the champion learning to beat stall decks, whose cards punish an attack and gain
nothing from time: it stops attacking into them and runs their Decks out, much of it by draws
it forces, helped by batch seven's misplays. Its passivity stays in those matchups. Agreed on
2026-11-30 as no cause for concern while it stays there, since persons seldom play such decks.
It would show spreading as the attacks declined against the other decks rising above 11% of
those on offer, or as deck-out wins growing against the decks whose games with batch seven
last under 14 turns.

## Conclusion

A champion's gain goes on growing with the logarithm of its training to sixteen times the
recipe's length. `game-0104`'s added about 1.75 points each doubling from 960 to 15,360
updates, against the decks met and those held out alike, with no bend up or down. Of the three
readings it stands nearest the first: a champion's length buys its gain at the same rate far
past 960 updates, a doubling of its training for each step. For this deck the step is about
1.75 points; for the pool's champions through 2,040 updates it was about one. Nothing here
suggests that a champion learns faster once its duels against each deck reach the thousands
from which the exploiters learn a pairing. About a quarter of the gain against the decks met
is in games won by the other player's deck-out, a share that held from 960 on. Against the
decks held out it is about an eighth. Those wins are the champion beating stall decks, its
passivity kept to those matchups (read on 2026-11-30, above).

Next step: whether a look ahead at the champion's own decisions finds what the longer training
found, at 960 and at 15,360 updates
([A search with the network as its judge](2026-11-29-network-search.md)).

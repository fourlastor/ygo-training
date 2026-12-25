# Pilots opposite while the network is young

**Status:** COMPLETED (2026-12-25)

**Proposed:** 2026-12-24, its three arms the same day.

**Last updated:** 2026-12-25 (both seeds read: half the duels against pilots end level with none, all
of them end behind; the recipe stays without pilots; and they come out playing alike, no more sensibly,
with as many large mistakes for a search to find)

The question: a network from nothing meets only itself until it has a past self to meet, at 2,000
updates, and at first both sides play close to random. Do pilots opposite in that phase, as
opponents and never as teachers, leave it with better habits? Or does it only swap the habits of
playing itself for those of playing pilots?

## Conclusion

- **Pilots do not pay, in either share.** Against three strong networks at 4,000 updates, half of the
  training after the pilots left, the arm with half its duels against them stands −0.25 ± 0.68 from the
  baseline, not told apart; the arm with all of them −2.69 ± 0.69, both seeds under: they harm.
- **They teach nothing of their own.** Neither arm gained more against pilots than against networks it
  never met, and neither moved a habit: what it plays at chain windows, sets, activates and attacks with
  is the baseline's within what two seeds differ by.
- **What they cost is experience.** A duel against a pilot teaches from one seat. After as many
  decisions both arms are level with the baseline (−0.05 ± 0.64 and −0.69 ± 0.64), and both close in
  once the pilots are gone.
- **They come out playing alike, not more sensibly.** While the pilots are there the networks that meet
  them share a style, in the Battle Phase above all, and it is not the pilots'. 2,000 updates after they
  left it is all but gone, and plainly wasteful plays are as many as without them after half the duels
  and slightly more after all ([asked after](#asked-after-do-they-play-more-sensibly-or-alike)).
- **The recipe stays without pilots.** Whatever makes the network waste cards, meeting only itself at
  the start is not it, as far as these counts tell: others opposite changed none of them for good.

## What is known

- **Cards are wasted**, traps and quick effects above all, in the eyes of a person who plays the
  recipe's network ([is it too eager?](2026-12-24-too-eager-with-its-cards.md)). A waste that the
  other side, playing alike, does not punish may stay. The amount it spends is not the fault: these
  pilots reward patience no more than the network itself does. What they could still teach is which
  card to spend on what.
- **An early habit lasts.** Gen 1's line began as copies of the pilots, and one of their rules still
  showed two generations on ([where gen 3 starts](../docs/gen-3-candidates.md), 27). That was
  imitation. Here nothing of the pilots is copied.
- **The pilots are better than they were.** Those of eight decks win 6.84 ± 0.43 points more against
  the recipe's network than a day before, 60.2% where it stands at 2,000 updates and 47.7% at 16,000
  ([better pilots](2026-12-24-better-pilots.md)). That network never trained on their decks; one
  that does should pass them sooner.
- **The decks have to be the pilots' own.** On the tournament lists only the generic pilot could
  sit there, and lists built for persons on one side and pilots' decks on the other would be a second
  difference.
- **A network from nothing learns next to nothing from pilots.** Put opposite from its first update,
  in every duel, they won all but 42 of its first 56,160, in 108 updates. It won 6, 14 and 22 of
  their thirds: it learns, very slowly. A duel is scored only by who wins it, so one always lost
  blames every play alike, and once the network expects to lose, losing is no news: the spread of the
  credit was 0.003, against 0.3 to 0.45 in duels against itself, where one side always wins.

## Protocol

- **Eight decks, both seats:** Six Samurai, Machina, Macro, Gravekeepers, Agents, Blackwing,
  Gladiator and X-Sabers, any two of them in a duel, every ordered pairing as often.
- **Three arms, by the share of an update's 520 duels in which the pilot of the deck opposite plays
  it, from 100 to 2,000 updates of the learner:** none (the baseline), all of them, half of them.
  Before, every arm meets only itself; from 2,000 on every arm is the baseline: itself, and past
  selves in 104 of the duels. The pilots leave as the first past self comes.
  - *Why from 100.* From the first update there is next to nothing to learn from them (above). After
    100 updates against itself the network won 10% of its duels against them at once and 19.5% from 50
    updates later, where it still stood at 200 (a ring of two, pilots in every duel). Half the duels
    could have them from the start, the others giving wins enough; both arms begin alike so that only
    the share differs.
  - *Why two shares.* With pilots alone the network has nothing else to play for, and could trade
    one set of habits for another; with half, a play has to do against both.
- **All else as the champions:** the recipe with the changes gen 3 takes, 7M, a ring of four, to 4,000
  updates, 2.08 million duels, a checkpoint every 500. The arms of one seed begin from the same
  weights and are dealt the same duels with the same decks in the same seats; who sits opposite is
  what differs (`train --early-pilots DUELS ENTER LEAVE GONE`, `ygo_training/schedules.py`).
- **Two seeds, 2016 and 2020,** a machine each, so that the three arms of a seed are made on the same
  one. The baseline first, then all, then half.
- **The pilots of the night of 2026-12-24,** which the policies' pin holds (`4a75682`), so that the
  training and every measure have the same ones.
- **A duel against a pilot teaches less.** The network learns from one seat of it, from both of one
  against itself, and one it loses early is short. So the arms are read after as many duels, which is
  what training costs, and beside it after as many decisions, as each run's training counted them
  (`training.json`).
- **Measured** at the first choice, each of the eight decks against each, 64 games a pairing, 4,096
  against each opponent, on the same deals for every network. Opposite sit three networks no arm
  trains on, read as one: gen 1, gen 2's student and the recipe's at 32,000 updates; the decks' own
  pilots; and the baseline of the same seed. At 2,000, 3,000, 3,500 and 4,000 updates; every 500
  against the recipe's network alone.

Launcher: `experiments/commands/early-pilots.sh`. Report: `tools/early_pilots_report.py`.

## Readings, fixed before it runs

An error is the games', by the pairings' differences on the same deals, with how far apart two runs
made alike land, from the arms' own pairs of seeds, never under half a point a run. Other pairs of
networks from nothing lay about a point apart, which makes a lead of some 2.5 points told and one of
1 not.

1. **Whether pilots pay.** Each arm less the baseline against the three networks, at 4,000 updates,
   half of the training after the pilots left.
   - Over by two errors, both seeds over: they pay. How gen 3 could have them comes up for a decision,
     its decks having none (below).
   - Under by two errors, both seeds under: they harm.
   - Otherwise not told apart: the recipe stays without pilots, which is simpler and owes them
     nothing.
2. **Whether it learnt to play or to beat pilots.** An arm's lead over the baseline against the
   pilots less its lead against the three, at 2,000 updates and again at 4,000. Over by two errors:
   a part of what it learnt is about pilots alone; at 4,000, that part stayed.
3. **As many decisions,** without a mark: each arm at 4,000 beside the baseline at the point, of 2,000,
   3,000, 3,500 and 4,000, by which it had learnt from the nearest to as many. Behind after as many
   duels and level here, pilots cost what they do not teach; ahead here and level there, they teach
   better and too little of it, and more duels in the first phase come up.
4. **Its habits,** without a mark, beside the baseline's at 2,000 and at 4,000 and the seeds' own
   distance: how often it acts where a chain window may be passed; what it sets, activates and
   attacks with; how often it answers as its deck's pilot would. An arm that moves these and wins no
   more has swapped one habit for another.
5. **Restraint,** without a mark: what a step towards patience at chain windows is worth to each arm at
   2,000 and at 4,000, against the three and against the pilots, by the dial of
   [the tests of restraint](2026-12-24-too-eager-with-its-cards.md). Less than to the baseline: it
   spends less that it should have kept.
6. **Its mistakes,** without a mark, and only for an arm told from the baseline by 1: what the search
   finds a game in it and in the baseline at 4,000, both searched on the same deals as the champions
   were, and how many large mistakes a game. Better habits leave it less to find. An arm that wins more
   and leaves as much has gained something else.

All against half, and the arm that leads, are told by the same table.

## Results

Win rate against the three networks read as one, and against the decks' own pilots, 4,096 games an
opponent; before 2,000 updates and at 2,500 only the recipe's network was met.

| | Seed | 2,000 | 3,000 | 3,500 | 4,000 |
|---|---|---|---|---|---|
| No pilots, the three | 2016 | 44.8 | 47.6 | 48.9 | 48.9 |
| | 2020 | 43.7 | 47.1 | 49.3 | 49.8 |
| Half, the three | 2016 | 40.4 | 45.8 | 46.8 | 49.4 |
| | 2020 | 42.2 | 45.5 | 47.3 | 48.8 |
| All, the three | 2016 | 38.5 | 42.8 | 45.6 | 47.0 |
| | 2020 | 38.4 | 43.5 | 44.8 | 46.3 |
| No pilots, the pilots | 2016 | 51.8 | 55.1 | 55.7 | 55.6 |
| | 2020 | 51.2 | 54.1 | 55.7 | 57.7 |
| Half, the pilots | 2016 | 48.2 | 53.2 | 53.6 | 55.9 |
| | 2020 | 50.6 | 52.9 | 55.7 | 55.7 |
| All, the pilots | 2016 | 46.6 | 51.0 | 52.7 | 55.1 |
| | 2020 | 46.3 | 52.5 | 53.5 | 54.8 |

Less the baseline of the same seed, both seeds together (the seeds in brackets):

| | 2,000 | 3,000 | 3,500 | 4,000 |
|---|---|---|---|---|
| Half, the three | −2.97 ± 0.94 (−4.4, −1.5) | −1.67 ± 0.63 (−1.8, −1.6) | −2.13 ± 0.62 (−2.2, −2.1) | −0.25 ± 0.68 (+0.5, −1.0) |
| All, the three | −5.79 ± 1.01 (−6.3, −5.3) | −4.22 ± 0.63 (−4.9, −3.6) | −3.95 ± 0.65 (−3.4, −4.5) | −2.69 ± 0.69 (−1.9, −3.5) |
| Half, the pilots | −2.08 ± 1.19 | −1.50 ± 0.96 | −1.06 ± 1.05 | −0.83 ± 0.99 (+0.3, −2.0) |
| All, the pilots | −5.09 ± 1.21 | −2.82 ± 0.99 | −2.59 ± 1.03 | −1.68 ± 1.04 (−0.5, −2.9) |

1. **Whether pilots pay.** Half: not told apart. All: they harm.
2. **Whether it learnt to beat pilots.** An arm's lead against the pilots less its lead against the
   three: half +0.90 ± 0.68 at 2,000 and −0.58 ± 0.73 at 4,000, all +0.70 ± 0.75 and +1.01 ± 0.76. Not
   told at either point: the arms did not even learn to play against pilots better than against others.
3. **As many decisions.** Half at 4,000, from 221.2 million decisions a run, against the baseline at
   3,500, from 234.0 million: −0.05 ± 0.64. All, from 181.7 million, against the baseline at 3,000, from
   199.2 million: −0.69 ± 0.64. Behind after as many duels and level here: pilots cost what they do not
   teach.
4. **Its habits.** Against the three at 4,000, seeds 2016 and 2020:

   | | None | Half | All |
   |---|---|---|---|
   | Acts at chain windows, % | 7.3, 9.4 | 8.6, 8.8 | 8.5, 9.0 |
   | Cards used there a game | 3.42, 3.41 | 3.45, 3.39 | 3.35, 3.48 |
   | Sets a game | 4.90, 4.74 | 4.52, 4.60 | 4.90, 4.67 |
   | Activations in its Main Phase | 2.95, 3.00 | 2.90, 2.91 | 2.92, 2.73 |
   | Attacks | 4.61, 4.83 | 4.75, 4.83 | 4.74, 4.68 |
   | Answers as its pilot, % | 75.2, 75.6 | 76.6, 76.2 | 75.9, 75.9 |

   Nothing moved by more than two seeds of one arm differ, or by enough to matter. At 2,000, as the
   pilots leave, the arms with them play somewhat shorter duels (10.7 turns against 11.7 for all) and
   use somewhat fewer cards at chain windows (3.1 against 3.4); by 4,000 that is gone.
5. **Restraint.** What a step towards patience at chain windows is worth, in points, both seeds together
   (`analysis/gen-3/early-pilots/restraint`):

   | | None | Half | All |
   |---|---:|---:|---:|
   | Against the three, at 2,000 | −1.02 ± 0.24 | −0.86 ± 0.24 | −1.96 ± 0.22 |
   | at 4,000 | −1.97 ± 0.24 | −1.84 ± 0.24 | −1.67 ± 0.23 |
   | Against the pilots, at 2,000 | −1.22 ± 0.41 | −0.90 ± 0.42 | −1.34 ± 0.36 |
   | at 4,000 | −1.32 ± 0.39 | −1.71 ± 0.40 | −2.25 ± 0.41 |

   As the pilots leave, the arm with nothing but pilots has less to gain from patience than the baseline
   (−0.94 ± 0.32 against the three): it spends less that it should have kept. By 4,000 updates that is gone
   (+0.30 ± 0.32), and all three act as often, 3.5 times a game. Half of the duels taught none (+0.15 and
   +0.13 ± 0.32), and against the pilots no arm is told from the baseline.
6. **Its mistakes.** Not searched: the only arm told from the baseline is the one that loses, and what
   a search would find in it decides nothing. (Searched all the same for what was asked after: 9.)

## Asked after: do they play more sensibly, or alike?

Asked on 2026-12-25, with the strength read: the counts of reading 4 tell how often a network does a
thing, not whether it was a sensible one. Two readings on the networks at 2,000 and at 4,000 updates,
fixed before they ran; none has a part in the verdict above. Each network plays the same deals of the
eight decks, 256 of them, against gen 1's network, the recipe's at 32,000 updates and the decks' pilots
(`analysis/gen-3/early-pilots/principled`).

7. **Do they play alike?** At every decision of those games all six networks of an age are asked, and
   the deck's pilot. *Pilots left a style* where the networks that met them give the same answer as
   each other, across seeds, more often than as the baselines across seeds, by a point and by two
   errors. Otherwise they play as alike as two seeds do. Beside it, *closer to the pilots* where both
   seeds of an arm answer as the pilot more often than both of the baseline.
8. **Do they play more sensibly?** Plays that are plainly wasteful are counted by what the seat saw and
   the engine did next: an attack into a monster it can see is stronger, with nothing in hand or Set to
   turn it; a card that takes one of its own, a removal aimed at a card already spent in the chain, two
   at the same card; a card used at a chain window that left it a card down and changed nobody's life
   points; a sweep that destroys more of its own; free attacks left against an empty field; a turn ended
   with no monster and one in hand to put down. *More sensible* where the total a game is under the
   baseline's by two errors, both seeds under; *less* the other way about.
9. **What the search finds in each,** the reading 6 above for every arm: the large mistakes a game, on
   the same deals. A card's work, after the champions'.

**Readings 7 and 8, read on 2026-12-25** on 9,216 games. The count of removals aimed at a card of one's
own was amended after a first look: 560 of its 777 were by four cards meant for a monster of their own
player's (two Unions that equip, a search, a boost). Neither verdict turns on it.

| | at 2,000 updates | at 4,000 updates |
| --- | --- | --- |
| Same answer, two networks that met pilots | 90.0% | 89.6% |
| Same answer, one that did and a baseline, other seed | 87.5% | 88.7% |
| the difference | **+2.46 ± 0.12** | +0.84 ± 0.12 |
| Same answer, the two baselines | 89.3% | 88.9% |
| As the pilot: none, by seed | 75.9%, 74.9% | 75.8%, 75.9% |
| as the pilot: half | 75.8%, 74.1% | 76.5%, 75.8% |
| as the pilot: all | 75.1%, 75.4% | 75.5%, 75.4% |
| Wasteful plays a game: none, by seed | 0.83, 0.80 | 0.76, 0.73 |
| wasteful plays: half | 0.79, 0.90 | 0.72, 0.73 |
| wasteful plays: all | 0.88, 0.79 | 0.79, 0.84 |
| half less none | +0.028 ± 0.029 | −0.021 ± 0.026 |
| all less none | +0.018 ± 0.033 | **+0.067 ± 0.027** |

- **A style while they are there, and hardly one after (7).** At 2,000 updates, with the pilots just
  gone, the networks that met them agree with each other by more than the point asked for, most of all
  in the Battle Phase (90.5% against 84.5%). At 4,000 the difference is under the point: as alike as two
  seeds. It was never the pilots' own style: no arm answers as the pilot more often than the baseline.
- **No more sensible (8).** After half the duels the wasteful plays are the baseline's. After all of
  them they are more, by both seeds and 2.5 errors, half of it attacks into a stronger monster
  (+0.037 ± 0.012 a game).
- **What the count is worth.** On the same deals, in the same seat: gen 1's network 0.66 ± 0.03, the
  decks' pilots 0.75 ± 0.04, the baseline after 500 updates 0.97 ± 0.04. So it tells a young network from
  a grown one, over a span of about 0.3, of which a difference of 0.05 would have shown. By it a network
  at 4,000 updates wastes no more than the pilots do, and in another way: the pilots hardly ever attack
  into a stronger monster (0.02 a game against 0.09) and more often end a turn with an empty field and a
  monster in the hand (0.13 against 0.05). It sees only the plainest waste; a card spent on the wrong
  target is the search's to find (9).

**Reading 9, read the same day.** Each network at 4,000 updates searched in 512 games among the eight
decks, the recipe's network after 32,000 updates in the other seat, on the same deals:

| | None | Half | All |
| --- | --- | --- | --- |
| Won by its own play, by seed | 52.0%, 54.3% | 51.4%, 49.6% | 48.0%, 50.0% |
| won with the search | 67.2%, 66.0% | 64.8%, 64.3% | 65.2%, 59.2% |
| Large mistakes a game | 0.63, 0.50 | 0.64, 0.60 | 0.65, 0.56 |
| of them at chain windows | 0.22, 0.16 | 0.21, 0.20 | 0.22, 0.17 |
| large mistakes, less none's | | +0.053 ± 0.033 | +0.037 ± 0.031 |
| what the search gains, less none's | | +0.6 ± 1.9 | −0.3 ± 1.8 |

- **As many large mistakes (9).** Both arms stand on the side of more, neither told from the baseline; an
  eighth fewer would have been. They are of the same kinds too: a third at chain windows, three in four
  of those a pass where a card should have been used. The two seeds of the baseline differ by more
  (0.13 ± 0.04) than any arm from it.

**What it does not say.** Eight decks, 7M, pilots until 2,000 updates and read at 4,000. The arm with
all its duels against pilots was still closing in, 3.1 points in the last 2,000 updates, and might come
level with more; nothing suggests it would pass. Pilots stronger than the network at 2,000 updates by
more than these (they win about half) were not tried.

## If they pay

They do not; what follows was written before.

Gen 3's decks are tournament lists, and only a few of its kinds have a pilot. Three ways, none
chosen: gen 3 begins from a network made so on the pilots' decks; pilots are written for the largest
kinds, as this night's were; or the finding is about the first phase alone, and what the pilots
gave it is sought in opponents of another kind.

## Cost

Some four hours a run, less with pilots, whose seats ask nothing of the network: three runs and their
measures in a night, on each of two machines.

# Pilots opposite while the network is young

**Status:** FUTURE (built, agreed and queued on 2026-12-24, after the champions' second seeds)

**Proposed:** 2026-12-24, its three arms the same day.

**Last updated:** 2026-12-24 (the arms, the launcher and the report; the pilots come in at 100
updates; the readings fixed before anything runs)

The question: a network from nothing meets only itself until it has a past self to meet, at 2,000
updates, and at first both sides play close to random. Do pilots opposite in that phase, as
opponents and never as teachers, leave it with better habits? Or does it only swap the habits of
playing itself for those of playing pilots?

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

## If they pay

Gen 3's decks are tournament lists, and only a few of its kinds have a pilot. Three ways, none
chosen: gen 3 begins from a network made so on the pilots' decks; pilots are written for the largest
kinds, as this night's were; or the finding is about the first phase alone, and what the pilots
gave it is sought in opponents of another kind.

## Cost

Some four hours a run, less with pilots, whose seats ask nothing of the network: three runs and their
measures in a night, on each of two machines.

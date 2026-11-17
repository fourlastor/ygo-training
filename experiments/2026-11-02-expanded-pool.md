# The expanded pool: from seventy-one decks to the cards around them

**Status:** COMPLETED (closed on 2026-11-17: its batches took the games' usable lists
but two, and the experiments made beside it were given records of their own)

**Proposed:** 2026-11-01

**Activated:** 2026-11-02, when
[A network of the seventy-one decks](2026-10-28-seventy-one-champions.md) was read
and closed. Its design and readings are to be fixed before anything is built.

**Last updated:** 2026-11-17 (closed; the experiments made beside it moved word for word
to records of their own, a pointer left where each began)

The goal since 2026-10-24 has been a champion of all seventy-one decks and then the
pool around them. The first is released as
[seventy-one-champions](../models/seventy-one-champions.md). This record is the
second: a network that plays well beyond the decks it was made on.

## What there is to build on

- **The pool**: the 4,065 cards of the World Championship 2011 list, its 53 banned
  cards counted in: a model should know a card whatever the list of the day says,
  as agreed on 2026-11-02, and Heavy Storm, banned there and so in none of the
  seventy-one decks, is in half of the Decks below. The seventy-one decks hold 956
  of the 4,065, and 92.1% of the slots of the 2010 and 2011 tournament lists gathered
  in `analysis/meta-decks-2011`, counted in the pool (`tools/played_cards.py` reads
  them at the pool's limits).
- **What the games of the era field**: the opponents of the World Championship
  games of 2009 to 2011 and of the six Tag Force games, as Yugipedia's character
  pages list them, read through its API on 2026-11-02. 3,094 Decks of 40 to 60 cards
  are tied to a game by the pages themselves, what they hold of other games, Tag
  Force Special among them, and of the real world left out; 3,005 are different, of
  which 89 Turbo Decks, set aside for their Speed Spells, and 71 of Tag Force 6 with
  Xyz monsters. The lists stay in `analysis/wc-opponents/`, which no commit tracks.
  They come from the games and may be used, as agreed on 2026-11-02; the games'
  character names may not, in anything tracked.
  The seventy-one decks hold 62.2% of the World Championship Decks' slots in the
  pool and 57.1% of all of them, where they hold 92.1% of the tournament lists'. A
  World Championship Deck is held at 62% at the median, and 15% of them share half
  their main deck with one of ours, where 71% of the tournament lists do.

  | Added in turn | New cards | The pool held |
  |---|---|---|
  | The seventy-one decks | 956 | 23.5% |
  | World Championship 2009 to 2011 | 1,801 | 67.8% |
  | Tag Force 4 to 6 | 517 | 80.5% |
  | Tag Force 1 to 3 | 367 | 89.6% |
  | Turbo Decks | 18 | 90.0% |
  | Tournament lists | 6 | 90.2% |

  400 cards are in no Deck: 121 Spells, 114 Traps, 110 Effect, 46 Normal and 9 other
  monsters. Of the pool's cards 2,346 are in at least 5 of the Decks, 1,444 in at
  least 10. Each Deck chosen for the new cards it brings, the pool held and the
  Decks' slots held go from 23.5% and 57.1% to 38.5% and 72.6% with 25, 47.9% and
  81.3% with 50, 61.0% and 89.2% with 100, 75.1% and 96.6% with 200, 86.2% and 99.7%
  with 400; 523 bring all that the Decks hold. Chosen for the slots they bring, 25
  Decks hold 77.4% of the slots and 33.7% of the pool, and the two meet by 200.
  The games go past the pool too: Tag Force 6 has 5,311 cards and World Championship
  2011 4,231, by Yugipedia's counts. The standing Decks hold 833 cards outside the
  list, 691 of them in the card database, 4.6% of their slots, both older cards and
  newer ones.
- **The lists**: 278 of those 515 lists are complete, and 199 of them share at least
  half their main deck with a deck of the pool
  ([One deck, or one deck with its variants](2026-10-22-deck-variants.md), which
  stays FUTURE until this record decides whether it is the first step). Its sketch,
  agreed on 2026-10-26: real lists only, the copy on the decks' own lists and every
  game of PPO on variants, staged from one deck up. Not built: the conversion of
  the lists into `.ydk` files, and training on several lists of a deck.
- **What a network does with what it never met**: a network loses little to a list
  with cards it never trained on, some 2 points a copy
  ([Darker Than Black](2026-10-19-darker-than-black.md)), and much to a deck it never
  played, 18.8 points over training on it
  ([thirty-one decks](2026-10-18-thirty-one-decks.md)). The description of a card
  told it nothing measurable ([card descriptions](2026-10-17-card-descriptions.md)).
- **Adding to a network**: `decklight`, a public project on the same game, reports
  distilling new specialists into a network with a term to the network itself on
  everything else, which would add decks without copying all of them again: 85% of
  the specialists' gains kept and the earlier decks unchanged, from a weak base and
  against its own previous release. Not tried here.

- **Where the network stands on a Deck it never met**: the twelve Decks that bring
  the most new cards, 316 between them, chosen from the 1,907 different lists whole
  in the pool, each against the thirteen decks' pilots on 32 deals from both seats,
  nothing trained (`analysis/game-decks-probe.py`, 9,984 games an arm, none failed):
  `seventy-one-champions` wins 19.9% and the policies' generic pilot 14.4%, 5.5 ± 0.4
  points under it, the deals paired, over it by two standard errors on eight of the
  twelve and under it on none. So the generic pilot has nothing to teach it there.

## How the pool is taken on

The cost of a network grows with its decks and not with their pairings. PPO of the
seventy-one decks played some 1,200 duels of each pairing that was no mirror and
gained 7.6 points over all of them, where one matchup alone takes hundreds of
thousands: it learns decks and cards, not matchups. So the decks are taken on in
batches of some fifty, most duels with a new deck in one seat and the other drawn
from all of them, and with no share kept for the mirrors. Both seats of a duel teach
the network, so that the older decks go on being trained, at a share that falls as
the pool grows. Each batch gives a network to keep, and the batches stop when what
they add flattens. How many games a new deck takes from where the network stands
has never been measured, and it sets all of this.

What that thin spread cost was read on 2026-11-03: `seventy-one-champions` against
`fourteen-decks` on the fourteen decks, each against each, 32 deals from both seats,
12,544 games. Both had the same copy, 160 updates a deck, and some 321,000 games a
deck of PPO, the fourteen at 9,257 duels of each pairing and the seventy-one at 1,205.
`fourteen-decks` wins 52.0% ± 0.4%, 51.6% ± 0.5% with Cyber in neither seat, and plays
each of the fourteen decks better than the other does, from Crystal Beasts by 0.8
points to Cyber by 10.4, each ± 2.3. It leads against the pilots on all fourteen, by
2.5 points on average. The two are level in the mirrors against the champions (49.1%
and 49.4%) and against a deck neither met (56.6% and 56.7% of the 640 deals of each of
thirteen decks). So the spread cost about two points of a head to head, on matchups
the narrower network saw 7.7 times as often, against the 57 decks it gained. Giving
all 71 decks that volume of each pairing would take some 49 million duels, 10 to 11
days on the CUDA machine.

## The first batch test (design and readings fixed on 2026-11-02, before anything was built)

- **Decks**: the first twelve of the games' Decks by the new cards they bring,
  `game-0001` to `game-0012`, 316 new cards; the next twelve held out. The games'
  character names go nowhere tracked.
- **Run**: PPO from `seventy-one-champions` at 1e-4, with its optimizer fresh, 520
  duels an update at the settings of `fast`, every duel against itself and none
  against a pilot, for 4,320 updates, some 12 hours. Three quarters of the duels have
  a new deck in one seat and any of the 83 decks in the other, a quarter are between
  the old decks: 37 games a new deck and 8.4 an old deck an update. A checkpoint
  every 60 updates. Its first start was stopped after some 20 updates, before it
  counted for anything: `allocate_weighted_pairs` gave every duel left over to the
  largest remainders, so that of pairs each with less than a duel to its share the
  largest took them all, 55 games a new deck, 5 an old deck and none between old
  decks. A pair's share is now its whole duels and one more with the chance of what
  is left of it, which keeps the weights' proportions over the updates. By the same
  rule the mirrors of the seventy-one decks had 27.3% of their duels and not a
  quarter.
- **Measured** after 540, 1,080, 2,160 and 4,320 updates, some 20,000, 40,000, 80,000
  and 160,000 games a new deck, each by the mean of its last six kept checkpoints,
  and at the start by `seventy-one-champions` itself: each new deck against the
  frozen network at each of the 71 decks, 64 games a pairing from both seats (4,544
  a deck, `eval_suites/first-batch-pairings-checkpoint.json`), and every ordered
  pairing of the 71 decks head to head against the frozen network, 4 games each
  (20,164 games). Against the frozen network because these decks have no pilot or
  champion to be read against, and it plays the 71 decks at a level that does not
  move.

Readings:

1. *A new deck learns from here*: the mean over the twelve of each deck's share
   against the frozen network after 2,160 updates, less its share at the start, the
   deals paired: **learns** when at least 5 points by two standard errors, **does
   not** when at most 2 points by two standard errors, otherwise **not decided**.
2. *How many games a deck takes*: the fewest of the first three points whose gain is
   within 2 points of the last point's by two standard errors, the deals paired, sets
   a batch's budget. Where none is, the decks are still rising at 160,000 games.
3. *The old decks hold*: the trained network head to head against the frozen one on
   the 71 decks' pairings after 4,320 updates: **hold** when at least 49% by two
   standard errors, **slip** when at most 49% by two standard errors, otherwise **not
   decided**.

Told beside them, without a mark, after 4,320 updates: the next twelve Decks against
the frozen network as the first twelve, trained on nothing, to tell whether what was
learnt carries over; the old mirrors head to head against their champions, 128 deals
from both seats; the new decks against the thirteen decks' pilots, beside the 19.9%
they start from; the hours.

If the new decks learn and the old ones hold, the batches go on at reading 2's budget.
If the old decks slip, their share goes up, or a term holding the network to itself
on them is tried, as `decklight` reports. If the new decks do not learn, the
champions' recipe is tried on them.

## The first batch test: results (read on 2026-11-03)

The run took 10.1 hours on the CUDA machine and its measure 54 minutes, from
`seventy-one-champions` (`analysis/expanded-pool/first-batch/report.txt`).

1. *A new deck learns*: **learns**, +9.2 ± 0.2 points against the frozen network
   after 2,160 updates, from 16.4%. Each of the twelve gains, from +2.2
   (`game-0009`) to +21.2 (`game-0005`).
2. *How many games a deck takes*: **2,160 updates**, some 80,000 games a new deck,
   within 2 points of the last point's +10.5 ± 0.2 after 4,320; 540 updates (+5.4)
   and 1,080 (+7.6) are not.
3. *The old decks hold*: **not decided**, 49.6% ± 0.4% head to head against the
   frozen network after 4,320 updates, 49.4% to 49.6% at every point along the run.

Beside them:

- The next twelve Decks, trained on nothing, gained 1.3 ± 0.1 points from 12.1%:
  what the network learns of a deck carries little to one it does not train.
- The new decks against the thirteen decks' pilots: 32.2% from 20.9%, +11.2 ± 0.3.
- The old mirrors head to head against their champions: 44.1%, where
  `seventy-one-champions` stood at 50.4%, the lowest `deckout` and `reptilianne` at
  30.9%. The weights gave the 71 mirrors 0.35% of the duels, some 110 a mirror over
  the run, and they fell as the fourteen decks' did with no share of their own
  (44.9%).
- 220 duels of some 2.25 million failed, every one with `game-0001` or `game-0012`
  in a seat: Fake Feather 117, Beast Rising 89, seven other cards 14 between them.
  Beast Rising reads its target without checking there is one (line 45 of
  `c84962466.lua`); Fake Feather takes the first card of an empty group (line 40 of
  `c22628574.lua`) and at line 51 finds no Effect where it kept one.

The rules fixed with the readings cover neither new decks that learn while the old
ones are not decided nor the mirrors' fall, told beside without a mark.

## The first batch (design and readings fixed on 2026-11-03, before anything was built)

- **Start**: the first batch test's network, the mean of its last six kept checkpoints
  after 4,320 updates (step 37,440), its twelve Decks old decks from here.
- **Decks**: the next fifty of the games' Decks by the new cards they bring,
  `game-0013` to `game-0063` but `game-0037`, 718 new cards; the next twelve,
  `game-0064` to `game-0076` but `game-0065`, held out. The old decks are 83, the
  seventy-one and `game-0001` to `game-0012`. `game-0037` and `game-0065` each hold a
  card that names a card, Cloak and Dagger and Archfiend's Oath, as 7 of the 484 lists
  do: the question offers 4,096 answers, and the pool pads every decision in flight to
  the widest of them. The first start, with `game-0037`, ran out of the GPU's memory
  in its first update on 2026-11-03. Those lists wait until the pool asks such a
  question apart.
- **Run**: PPO at 1e-4 with its optimizer fresh, 520 duels an update at the settings
  of `fast`, every duel against itself: a quarter in the mirrors of all 133 decks, as
  the fourteen decks' `quarter` arm kept its mirrors, and of the rest three quarters
  with a new deck in one seat and any other deck in the other, a quarter between two
  old decks. An update gives a new deck 9.98 games, an old one 6.52 and a mirror 0.98
  duels, so that 8,040 updates give a new deck some 80,000 games, the test's budget:
  some 19 hours. A checkpoint every 60 updates (`experiments/commands/pool-batch.sh`).
- **Measured** after 4,020 and 8,040 updates, each by the mean of its last six kept
  checkpoints, and at the start by the network it starts from: each new deck against
  that network frozen at each of the 83 old decks, 32 games a pairing from both seats,
  and every ordered pairing of the old decks head to head against it, 8 games each
  (55,112 games); after 8,040, each of the seventy-one mirrors head to head against its
  champion, 128 deals from both seats (`eval_suites/pool-batch-one-*.json`,
  `tools/pool_batch_report.py`).

Readings, at 8,040 updates:

1. *The new decks learn*: the mean over the fifty of each deck's share against the
   frozen network, less at the start, the deals paired: **learns** when at least 5
   points by two standard errors, **does not** when at most 2 points by two standard
   errors, otherwise **not decided**.
2. *The old decks hold*: head to head against the frozen network on the old decks'
   pairings: **hold** when at least 49% by two standard errors, **slip** when at most
   49% by two standard errors, otherwise **not decided**.
3. *The mirrors come back*: the seventy-one mirrors against their champions, from
   44.1% at the start: **kept** when their mean is at least 48% by two standard errors
   and none is at most 45% by two standard errors, **lost** when the mean is at most
   48% by two standard errors or one is at most 45% by two standard errors, otherwise
   **not decided**.

Told beside them, without a mark: the same at 4,020 updates; the twelve held out
against the frozen network as the new decks, at the start and the end; the new decks
against the thirteen decks' pilots, at the start and the end; the hours.

If the mirrors do not come back, the batch is played again from
`seventy-one-champions` with all sixty-two Decks and the same share in the mirrors,
some 26 hours.

## Beside the batches: card identities (2026-11-03 and 2026-11-04)

In a record of its own since 2026-11-17: [Card identities beside the
batches](2026-11-03-card-identities.md).

## The first batch: results (read on 2026-11-04)

The run took 20.3 hours on the CUDA machine and its measure an hour
(`analysis/expanded-pool/batch-one/report.txt`).

1. *The new decks learn*: **learns**, +8.7 ± 0.1 points against the frozen network
   after 8,040 updates, from 17.4%. Every one of the fifty gained, from +0.2
   (`game-0019`) to +28.5 (`game-0040`); five gained under two points: `game-0019`,
   `game-0046` +0.4, `game-0025` +0.6, `game-0054` +1.6 and `game-0034` +1.8.
2. *The old decks hold*: **hold**, 49.5% ± 0.2% head to head against the frozen
   network.
3. *The mirrors come back*: **lost**, 45.7% ± 0.3% against their champions from 44.1%.
   Five are at most 45% by two standard errors, `deckout` 29.7%, `destiny-hero`
   33.2%, `heroes` 37.1%, `gusto` 37.9% and `monarch` 37.9%, and none is at least 50%
   by two. Deck by deck, 47 of the 71 stand higher than with the test's network.

Beside them:

- At 4,020 updates: the new decks +7.4 ± 0.1, the old decks 49.2%. The second half
  added 1.3 points.
- The twelve held out, trained on nothing: +1.0 ± 0.2 points from 13.5%.
- The new decks against the thirteen decks' pilots: 29.5% from 19.4%, +10.2 ± 0.2.
- A quarter of the duels over 133 mirrors gave each 0.98 duels an update, some 7,900
  over the run. The fourteen decks' quarter arm gave each of its mirrors some 9.3 an
  update and kept them (49.1%).
- The run stopped twice on the engine, at updates 3,871 and about 4,300: a duel that
  filled its 256 MB arena aborted the process when it was destroyed. It went on each
  time from its last checkpoint. The engine was mended (the fork's `da75a41` and
  `f0710af`, the policies' `5a0cc20`, `1c793600` here): a full arena now ends its duel
  and nothing else. From update 5,002 the run went on at `430b2ca8` without arenas, 11%
  slower (9.96 s an update against 8.9 to 9.06 s), and from 5,192 at `7306db2d` with
  the mended arenas (8.61 s). Every game is the same on the three engines except where
  a duel fills an arena: the policies' round robin of all pilots, 19,880 games, and
  the bench's games for moving the pin have the same digests. After the mending, three
  duels filled their arenas and ended there: `game-0048` against `game-0051`,
  `game-0021` against `game-0040` and `game-0055` against `game-0048`.
- 688 duels of some 4.2 million failed: Planet Pollutant Virus 553 (`game-0050`),
  Beast Rising 109 (`game-0001`), Fake Feather 14 (`game-0012`); two each for
  Batteryman Fuel Cell's other effect, Pyro Clock of Destiny and Orbital Bombardment;
  one each for Mind Control, Raging Cloudian and Lightforce Sword; and the three full
  arenas. The scripts are collected through the experiment and mended together at its
  end, as agreed on 2026-11-03.

The new decks learn and the old decks hold, but the mirrors do not come back: a
quarter of the duels over 133 mirrors raised them 1.6 points in 8,040 updates. As the
design fixed, the batch is played again from `seventy-one-champions` with all
sixty-two Decks and the same share in the mirrors.

## The batch again, in two arms (design and readings fixed on 2026-11-04, before anything was built)

The first batch lost the mirrors, and its design has the batch played again from
`seventy-one-champions` with all sixty-two Decks and the same share in the mirrors.
Beside it runs an arm that holds the old decks by distillation and not by their duels.
A quarter of the duels over 133 mirrors gave each 0.98 duels an update, and a pool of
the games' Decks would need ever more of them for the same (agreed on 2026-11-04).

- **Start**: `seventy-one-champions` (step 33,120), its mirrors at 50.4%.
- **Decks**: new, the sixty-two of the first batch test and the first batch,
  `game-0001` to `game-0063` but `game-0037`; old, the seventy-one; held out, the
  same twelve.
- **Runs**: PPO at 1e-4 with its optimizer fresh, 520 duels an update at the settings
  of `fast`, every duel against itself, 9,000 updates, a checkpoint every 60. The cards'
  identity tables are as the fast arm reads: at ten times the learning rate where it
  learns faster and the old decks are no worse, at the same rate otherwise. One arm
  after the other on the CUDA machine, some 23 hours each.
  - **`quarter`**: the first batch's weights, a quarter of the duels in the mirrors of
    all 133 decks and of the rest a quarter between two old decks. Between two old
    decks that is 167 duels an update, 0.98 for an old mirror; a new deck plays 8.85
    games an update, some 79,650 over the run.
  - **`distilled`**: the old decks' duels, their mirrors and their pairings, at 0.4 of
    `quarter`'s weights, what that leaves going to the new decks' pairings. Between
    two old decks that is 67 duels an update, 0.39 for an old mirror; a new deck plays
    11.2 games an update. At each decision of an old deck's seat in a duel between two
    old decks, the divergence of the network's answers from those of
    `seventy-one-champions`, frozen, is added to PPO's loss with the weight PPO gives a
    transaction.
- **Measured** after 4,500 and 9,000 updates by the mean of the last six kept
  checkpoints, and at the start by `seventy-one-champions`, as the first batch was
  (`eval_suites/pool-batch-replay-*.json`); the seventy-one mirrors after 9,000.

Readings, at 9,000 updates, for each arm unless said:

1. *The mirrors are kept*: the seventy-one mirrors against their champions: **kept**
   when their mean is at least 48% by two standard errors and none is at most 45% by
   two, **lost** when the mean is at most 48% by two or one is at most 45% by two,
   otherwise **not decided**.
2. *The old decks hold*: head to head against the frozen network on the old decks'
   pairings: **hold** when at least 49% by two standard errors, **slip** when at most
   49% by two, otherwise **not decided**.
3. *The new decks learn*: the mean over the sixty-two of each deck's share against the
   frozen network, less at the start, the deals paired: **learns** when at least 5
   points by two standard errors, **does not** when at most 2 points by two, otherwise
   **not decided**.
4. *`distilled` against `quarter` on the new decks*: `distilled`'s gain less
   `quarter`'s, the deals paired: **more** when at least +1.0 point by two standard
   errors, **not more** when at most +0.3 points by two, otherwise **not decided**.

Told beside them, without a mark: the same at 4,500 updates; the twelve held out and
the new decks against the thirteen decks' pilots, at the start and the end;
`distilled`'s divergence from `seventy-one-champions` at its old decks' decisions along
the run; the hours.

If `distilled` keeps the mirrors and holds the old decks, the batches after take its
term and its share. If only `quarter` does, the quarter stays. If neither does, the
mirrors need more, designed then. The fast arm stops at 4,020 whatever it reads.

## The batch again: `quarter`'s results (read on 2026-11-05)

`quarter` ran on the CUDA machine from 2026-11-04 18:54 at `db4f9130`, 22.3 hours and
its measure an hour more (`analysis/expanded-pool/replay-quarter/report.txt`). Its
updates gave a new deck 8.84 games and an old one 6.93, as designed.

1. *The mirrors are kept*: **lost**, 45.1% ± 0.3% against their champions. Seven are
   at most 45% by two standard errors, `deckout` 35.9%, `destiny-hero` 36.3%, `venom`
   36.3%, `zombie` 36.7%, `dragunity` 38.3%, `infernity` 38.7% and `blackwing` 39.5%,
   each ± 2.3% to 2.9%, and none is at least 50% by two.
2. *The old decks hold*: **not decided**, 49.1% ± 0.2% head to head against the frozen
   network.
3. *The new decks learn*: **learns**, +8.9 ± 0.1 points against the frozen network
   after 9,000 updates, from 14.7%. Every one of the sixty-two gained, from +0.7
   (`game-0019`) to +23.4 (`game-0045`); five gained under two points, `game-0019`,
   `game-0025` +0.9, `game-0055` +1.1, `game-0046` +1.7 and `game-0054` +1.8.

Beside them:

- At 4,500 updates: the new decks +7.6 ± 0.1, the old decks 48.5%.
- The twelve held out, trained on nothing: +1.6 ± 0.2 points from 10.4%.
- The new decks against the thirteen decks' pilots: 29.2% from 18.6%, +10.7 ± 0.2.
- The mirrors deal by deal on the check's deals, against the mean of the last thirteen
  kept checkpoints of `seventy-one-champions` at 20,160 updates, the nearest that
  measure has (50.8% there): `quarter` −5.6 ± 0.4 points, sixty-eight of the
  seventy-one lower; the first batch −5.0 ± 0.4; the first batch test −6.6 ± 0.4.
  `quarter` against the first batch, −0.6 ± 0.4 (`tools/mirror_pairs.py`).
- 635 duels of some 4.7 million failed: Planet Pollutant Virus 445, Beast Rising 137,
  Fake Feather 35, Pyro Clock of Destiny 4, Mind Control 2, Lightforce Sword and
  Orbital Bombardment one each; new since the first batch, one each, Enemy Controller
  (`gusto` against `gladiator`, two old decks), Ally of Justice Unlimiter, Fog Control
  and Armed Sea Hunter; and six duels that filled their arenas and ended there.

A quarter of the duels over 133 mirrors does not keep them. From
`seventy-one-champions` they fell to where the first batch brought them back to from
the first batch test's 44.1%, some five points under their champions; the share fits
as the level it holds the mirrors at whatever the start, which the two runs do not
show. The new decks learn as in the first batch. By the design the quarter does not
stay: `distilled` reads whether its term keeps the mirrors, and if it does not either,
the mirrors need more, designed then.

## The batch again: `distilled`'s results (read on 2026-11-06)

`distilled` ran on the CUDA machine from 2026-11-05 18:21 at `db4f9130`, 23.3 hours, 9.3
seconds an update against `quarter`'s 8.9, and its measure some 50 minutes more
(`analysis/expanded-pool/replay-distilled/report.txt` and `compare.txt`). Its updates
gave a new deck 11.21 games and an old mirror 0.39 duels, as designed, and distilled some
11,400 decisions each.

1. *The mirrors are kept*: **kept**, 50.6% ± 0.3% against their champions. None is at
   most 45% by two standard errors. The lowest are `deckout` 41.0% ± 3.0%, `dragunity`
   43.4% ± 2.7%, `fortune-lady` 43.4% ± 2.3%, `ojama` 44.1% ± 2.7% and `arcana` 44.5% ±
   2.5%. The highest are `volcanic` 60.9% and `gem-knight` 58.6%.
2. *The old decks hold*: **hold**, 50.5% ± 0.2% head to head against the frozen network.
3. *The new decks learn*: **learns**, +9.2 ± 0.1 points against the frozen network
   after 9,000 updates, from 14.7%. Every one of the sixty-two gained, from +0.8
   (`game-0025`) to +22.4 (`game-0040`); five gained under two points, `game-0025`,
   `game-0019` +1.0, `game-0046` +1.5, `game-0054` +1.5 and `game-0034` +1.8.
4. *`distilled` against `quarter` on the new decks*: **not decided**, +0.3 ± 0.1 points,
   +9.2 against +8.9.

Beside them:

- At 4,500 updates: the new decks +8.2 ± 0.1, the old decks 50.3%.
- The old decks head to head, against `quarter`'s: +1.4 ± 0.2 points, 50.5% against
  49.1%.
- The mirrors deal by deal on the check's deals, against `seventy-one-champions` at
  20,160 updates (50.8% there): −0.1 ± 0.3 points, thirty of the seventy-one lower;
  against `quarter`, +5.5 ± 0.4 points, two lower (`tools/mirror_pairs.py`).
- The twelve held out, trained on nothing: +1.5 ± 0.2 points from 10.4%, as `quarter`'s
  (−0.0 ± 0.2).
- The new decks against the thirteen decks' pilots: 29.7% from 18.6%, +11.1 ± 0.2.
- The divergence from `seventy-one-champions` at the old decks' decisions: 0.0008 at
  the first update, 0.020 over the first thousand, 0.029 over the last, still rising
  slowly (0.0285 over updates 5,001 to 6,000).
- 838 duels of some 4.7 million failed (`tools/failed_duels.py`): Planet Pollutant
  Virus 606, Beast Rising 161, Fake Feather 47, Lightforce Sword and Ally of Justice
  Unlimiter two each, Orbital Bombardment one; new since `quarter`, Evil HERO Infernal
  Gainer two (`game-0038`), and one each Mei-Kou, Master of Barriers (`spellcaster`, an
  old deck, against `game-0018`), Great Shogun Shien (`six-samurai`, an old deck,
  against `game-0001`) and the union procedure (`proc_union.lua:143`, `game-0002`
  against `game-0061`); and fourteen duels that filled their arenas and ended there.

The term keeps what the duels did not. With 0.39 duels an old mirror an update against
`quarter`'s 0.98, the mirrors stay deal by deal where `seventy-one-champions` had them,
and the old decks stay a little over even against it, at some 5% more time an update.
The new decks learn as in `quarter`; the reading does not tell apart the 27% more games
a new deck had. By the design, the batches after take the term and the share.

## Batch two (design and readings fixed on 2026-11-06, before anything was built)

`distilled` kept the mirrors and the old decks while the new decks learnt, so batch two
takes its term and its share (agreed on 2026-11-06).

- **Start**: `distilled`'s mean at 9,000 updates (step 42,120).
- **Decks**: new, fifty: `game-0064`, `game-0066` to `game-0092` and `game-0094` to
  `game-0115`, among them the twelve held out until now; `game-0065` and `game-0093`
  each hold a card that names a card, a question of 4,096 answers. Old, 133: the
  seventy-one and the sixty-two of the batch again, `game-0001` to `game-0063` but
  `game-0037`. Held out: `game-0116` to `game-0127`.
- **Run**: PPO at 1e-4 with its optimizer fresh, 520 duels an update at the settings of
  `fast`, every duel against itself, 6,840 updates, a checkpoint every 60, the cards'
  identity tables at the network's rate. The first batch's weights, a quarter of the
  duels in the mirrors of all 183 decks and of the rest a quarter between two old decks,
  with the old decks' duels at 0.4 of them and what that leaves going to the new decks'
  pairings: a new deck plays 11.77 games an update, some 80,500 over the run, an old deck
  3.39, an old mirror 0.28 duels, and 76.8 duels an update are between two old decks. At
  each decision of an old deck's seat in a duel between two old decks, the divergence of
  the network's answers from the start's, frozen, is added to PPO's loss with the weight
  PPO gives a transaction. Some 18 hours on the CUDA machine.
- **Measured** after 3,420 and 6,840 updates by the mean of the last six kept
  checkpoints, and at the start by the start (`eval_suites/pool-batch-two-*.json`); the
  seventy-one mirrors after 6,840. With 133 old decks the measure takes some two hours.

Readings, at 6,840 updates:

1. *The mirrors are kept*: the seventy-one mirrors against their champions: **kept**
   when their mean is at least 48% by two standard errors and none is at most 45% by
   two, **lost** when the mean is at most 48% by two or one is at most 45% by two,
   otherwise **not decided**.
2. *The old decks hold*: head to head against the start, frozen, on every ordered
   pairing of the 133 old decks: **hold** when at least 49% by two standard errors,
   **slip** when at most 49% by two, otherwise **not decided**.
3. *The new decks learn*: the mean over the fifty of each deck's share against the
   start, less at the start, the deals paired: **learns** when at least 5 points by two
   standard errors, **does not** when at most 2 points by two, otherwise **not
   decided**.

Told beside them, without a mark: the same at 3,420 updates; the old decks' share for
the seventy-one and for the sixty-two game Decks apart; the twelve held out and the new
decks against the thirteen decks' pilots, at the start and the end; the divergence along
the run; the hours.

If all three are met, the batches go on the same way. If the mirrors or the old decks
are not kept, what changes is designed then.

## Batch two's results (read on 2026-11-07)

Batch two ran on the CUDA machine from 2026-11-06 19:46 at `2c7f2b5d`, 18.2 hours, 9.6
seconds an update, and its measure some two and a half hours more
(`analysis/expanded-pool/batch-two/report.txt`). Its updates gave a new deck 11.78 games
and an old one 3.39, as designed.

1. *The mirrors are kept*: **lost**, on one mirror alone. Their mean is 50.2% ± 0.3%
   against their champions, but `deckout` is at most 45% by two standard errors, 37.1% ±
   2.9%. The next lowest are `arcana` 42.2% ± 2.4%, `rock-block` 43.0% ± 2.5%,
   `dragunity` 43.4% ± 2.6% and `burn` 43.8% ± 1.9%. The highest are `karakuri` 58.6%
   and `ice-barrier` 57.0%.
2. *The old decks hold*: **hold**, 50.2% ± 0.1% head to head against the start, frozen,
   on every ordered pairing of the 133 old decks (141,512 games).
3. *The new decks learn*: **learns**, +8.9 ± 0.1 points against the start after 6,840
   updates, from 30.4%. Every one of the fifty gained, from +2.3 (`game-0107` and
   `game-0067`) to +29.9 (`game-0085`).

Beside them:

- At 3,420 updates: the new decks +7.7 ± 0.1, the old decks 50.3%.
- The old decks at 6,840 by the two decks of a pairing: both of the seventy-one 50.0% ±
  0.2%, both game Decks 50.5% ± 0.3%, one of each 50.2% ± 0.2%. Told by the deck the
  network plays, as the report told them until `ad031e77`, the seventy-one stood at
  63.3% and the game Decks at 35.2%. That split shows what the seventy-one are worth
  against the game Decks, whichever network plays them.
- The mirrors deal by deal on the check's deals (`tools/mirror_pairs.py`):
  - Against `seventy-one-champions` at 20,160 updates (50.8% there): −0.5 ± 0.3 points,
    thirty-seven of the seventy-one lower.
  - Against `distilled`: −0.4 ± 0.3, thirty-three lower.
  - The most lost against `seventy-one-champions` are `cyber`, −11.3 ± 3.7 (`distilled`
    −6.2), and `volcanic`, −8.2 ± 3.4.
- Scored as reading 1 scores them, `seventy-one-champions`' own check has two mirrors
  at most 45% by two standard errors: `deckout` 38.7% ± 2.9% and `rock-block` 40.2% ±
  2.4%. `distilled` has none; its `deckout` stood at 41.0% ± 3.0%.
  - Deal by deal, batch two's `deckout` is −0.8 ± 3.2 points from
    `seventy-one-champions`' and −3.1 ± 2.9 from `distilled`'s.
  - The reading scores a draw as lost to both networks. `deckout`'s mirror drew 19 of
    its 256 games here and 15 for each of the other two networks; the other seventy
    mirrors drew 13 between them.
- The twelve held out, trained on nothing: +1.4 ± 0.2 points from 33.5%.
- The new decks against the thirteen decks' pilots: 33.5% from 24.9%, +8.6 ± 0.2.
- The divergence from the start at the old decks' decisions: 0.0008 at the first update
  and 0.015 over the first thousand. Over the last 840 it was 0.023, still rising slowly
  (0.0226 over updates 5,001 to 6,000).
- 257 duels of some 3.56 million failed (`tools/failed_duels.py`).
  - Ninety-two filled their arenas and ended there. Eighty-five of them had `game-0085`
    in a seat, fifty-seven of those against `game-0043`. They came at an even rate from
    the first thousand updates on. `game-0085` plays traps that become monsters
    (Embodiment of Apophis, Metal Reflect Slime, Zoma the Spirit) beside Solemn Wishes
    and Fairy Box.
  - Cards seen before: Planet Pollutant Virus 88, Beast Rising 33, Mind Control 18, Fake
    Feather 3, and one each for Pyro Clock of Destiny, Mei-Kou, Master of Barriers and
    Orbital Bombardment.
  - With `game-0070`, every one at an effect that is not there: Great Shogun Shien 5,
    and four other Six Samurai cards 6 between them.
  - New since `distilled`: Lord British Space Fighter 4 (`game-0080`), Neo Flamvell
    Shaman 2 (`game-0109`), and one each for Domino Effect (`game-0019`) and Fire
    Princess (`burn`, an old deck). One duel ended on a recursive event trigger.

The new decks learn and the old decks hold, as in `distilled`. The mirrors stay where
`seventy-one-champions` had them, −0.5 ± 0.3 points deal by deal. Reading 1 is lost on
its floor alone: `deckout` at 37.1%, where `seventy-one-champions`' own check stands at
38.7% and fails the same floor, as its `rock-block` does. One mirror's 128 deals carry
some three points of error, so a mirror that `seventy-one-champions` plays at 38% to 41%
can fall under the floor in one run and not in the next. `distilled`'s `deckout`, at
41.0%, did not. By the design, what changes is designed now, before anything else is
built.

## Batch three (design and readings fixed on 2026-11-07, before anything was built)

Batch two learnt its new decks and held the old ones, and its mirrors stayed where
`seventy-one-champions` had them deal by deal. Batch three goes on the same way, with two
changes, agreed on 2026-11-07. Reading 1 is read against `seventy-one-champions` deal by
deal, with no floor on any one mirror, since its own check fails one. The old decks are
measured at the end alone.

- **Start**: batch two's mean at 6,840 updates (step 48,960).
- **Decks**:
  - New, fifty: `game-0116` to `game-0165`, among them the twelve held out until now.
  - Old, 183: the seventy-one and the 112 game Decks of the batches before, `game-0001`
    to `game-0115` but `game-0037`, `game-0065` and `game-0093`.
  - Held out: `game-0166` to `game-0179` but `game-0167` and `game-0171`, which each
    hold a card that names a card.
- **Run**: as batch two's, over all 233 decks.
  - PPO at 1e-4 with its optimizer fresh, 520 duels an update at the settings of `fast`,
    every duel against itself, a checkpoint every 60, the cards' identity tables at the
    network's rate.
  - The first batch's weights, the old decks' duels at 0.4 of them and what that leaves
    going to the new decks' pairings. At each decision of an old deck's seat in a duel
    between two old decks, the divergence from the start's answers, frozen, is added to
    PPO's loss.
  - 7,200 updates. A new deck plays 11.10 games an update, some 80,000 over the run, an
    old deck 2.65 and an old mirror 0.22 duels; 79.8 duels an update are between two old
    decks. Some 19 hours on the CUDA machine.
- **Measured** at the start by the start, and after 3,600 and 7,200 updates by the mean of
  the last six kept checkpoints (`eval_suites/pool-batch-three-*.json`).
  - After both: each new deck against the start at each old deck.
  - After 7,200 alone: every ordered pairing of the 183 old decks head to head against
    the start, and the seventy-one mirrors against their champions.
  - At the start and after 7,200: the twelve held out, and the new decks against the
    thirteen decks' pilots.
  - Some three and a half hours.

Readings, at 7,200 updates:

1. *The mirrors are kept*: the seventy-one mirrors against their champions, deal by deal
   against `seventy-one-champions`' check at 20,160 updates on its deals, a draw half a
   win (`tools/mirror_pairs.py`): **kept** when the difference is at least −2 points by
   two standard errors, **lost** when at most −2 points by two, otherwise **not
   decided**. By this reading batch two's mirrors were kept (−0.5 ± 0.3), the first
   batch's and `quarter`'s lost (−5.0 ± 0.4 and −5.6 ± 0.4).
2. *The old decks hold*: head to head against the start, frozen, on every ordered
   pairing of the 183 old decks: **hold** when at least 49% by two standard errors,
   **slip** when at most 49% by two, otherwise **not decided**.
3. *The new decks learn*: the mean over the fifty of each deck's share against the
   start, less at the start, the deals paired: **learns** when at least 5 points by two
   standard errors, **does not** when at most 2 points by two, otherwise **not
   decided**.

Told beside them, without a mark: the new decks at 3,600 updates; the old decks by the
two decks of a pairing; the mirrors' mean against their champions and the lowest, and
deal by deal against batch two's; the twelve held out and the new decks against the
thirteen decks' pilots, at the start and the end; the divergence along the run; the
hours.

If all three are met, the batches go on the same way. If the mirrors or the old decks
are not kept, what changes is designed then.

## Batch three's results (read on 2026-11-08)

Batch three ran on the CUDA machine from 2026-11-07 17:06 at `62d1fd06`, 19.4 hours, 9.7
seconds an update, and its measure 2.2 hours more (`analysis/expanded-pool/batch-three/report.txt`).
Its first updates gave a new deck 11.08 games and an old one 2.65, as designed.

1. *The mirrors are kept*: **not decided**, −1.7 ± 0.3 points deal by deal against
   `seventy-one-champions`' check, forty-eight of the seventy-one lower. Against their
   champions they stand at 49.0% ± 0.3%. The most lost are `cyber` −14.5, `reptilianne`
   −8.6, `scrap` −7.8, `chaos` −7.0 and `macro-dd` −6.6; the most won `gishki` +4.7 and
   `gemini` +3.9.
2. *The old decks hold*: **hold**, 50.2% ± 0.1% head to head against the start, frozen,
   on every ordered pairing of the 183 old decks (267,912 games).
3. *The new decks learn*: **learns**, +6.9 ± 0.1 points against the start after 7,200
   updates, from 39.2%. Every one of the fifty gained, from +0.9 (`game-0152` and
   `game-0150`) to +23.1 (`game-0151`); three gained under two points, those two and
   `game-0154` +1.3.

Beside them:

- At 3,600 updates: the new decks +6.0 ± 0.1.
- The old decks at 7,200 by the two decks of a pairing: both of the seventy-one 49.9% ±
  0.2%, both game Decks 50.4% ± 0.2%, one of each 50.2% ± 0.1%.
- The mirrors deal by deal against each network before (`tools/mirror_pairs.py`):
  - `distilled` against `seventy-one-champions`: −0.1 ± 0.3 points.
  - Batch two against `distilled`: −0.4 ± 0.3.
  - Batch three against batch two: −1.2 ± 0.3, forty-eight lower.
  - `cyber` has fallen at each: −6.2, −11.3 and −14.5 against `seventy-one-champions`.
- The fall does not follow the cards a deck shares with the new decks. A mirror's change
  against batch two and the share of its deck's cards that the fifty new decks also
  hold correlate at +0.03. The third of the seventy-one sharing least, 0% to 42% of
  their cards, fell 1.2 points; the third sharing most, 62% to 93%, fell 1.1.
- The lowest mirrors against their champions: `deckout` 36.7%, `rock-block` 39.8%,
  `macro-dd` and `reptilianne` 42.2%, `dragunity` 42.6%.
- The twelve held out, trained on nothing: +1.0 ± 0.1 points from 36.6%.
- The new decks against the thirteen decks' pilots: 38.1% from 31.5%, +6.6 ± 0.2.
- The divergence from the start at the old decks' decisions: 0.0007 at the first update,
  0.013 over the first thousand and 0.021 over the last, level since some 5,000.
- 186 duels of some 3.74 million failed (`tools/failed_duels.py`).
  - Fifty-three filled their arenas and ended there, fifty-one of them with `game-0085`
    in a seat, fifty of those against a new deck.
  - Cards seen before: Planet Pollutant Virus 75, Beast Rising 25, Neo Flamvell Shaman
    4, Pyro Clock of Destiny 3, Fake Feather 3 and Orbital Bombardment 1, which
    `game-0117` holds too.
  - New since batch two: Gozen Match 8 and Rivalry of Warlords 7, both with
    `game-0099` at line 71 of their scripts; Star Blast 3 (`game-0013`); one each for
    Level Up! (`game-0095`) and Second Booster (`game-0110`). Two duels ended on a
    recursive event trigger.

The new decks learn and the old decks hold head to head against the start, but the
seventy-one mirrors fell 1.2 points from batch two's, and in all lie 1.7 points under
`seventy-one-champions`. The divergence holds each batch to its own start, so what a
batch loses in the mirrors stays lost in the batches after it. The new decks start
higher than batch two's (39.2% against 30.4%) and gain less, +6.9 against +8.9: the
start knows more of their cards. By the design, what changes is designed now, before
anything else is built.

## Batch four (design and readings fixed on 2026-11-08, before anything was built)

Batch four goes on as batch three with one change, agreed on 2026-11-08. In a duel between
two of the seventy-one, their decisions are held to `seventy-one-champions`, frozen,
instead of to the start, as `distilled` held them. Every other duel between two old decks
is held to the start as before. Since the hold no longer follows each batch's start, what
the seventy-one lose cannot carry into the next batch.

- **Start**: batch three's mean at 7,200 updates (step 56,160).
- **Decks**:
  - New, fifty: `game-0166` to `game-0217` but `game-0167` and `game-0171`, among them
    the twelve held out until now.
  - Old, 233: the seventy-one and the 162 game Decks of the batches before, `game-0001`
    to `game-0165` but `game-0037`, `game-0065` and `game-0093`.
  - Held out: `game-0218` to `game-0229`.
- **Run**: as batch three's, over all 283 decks.
  - PPO at 1e-4 with its optimizer fresh, 520 duels an update at the settings of `fast`,
    every duel against itself, a checkpoint every 60, the cards' identity tables at the
    network's rate.
  - The first batch's weights, the old decks' duels at 0.4 of them and what that leaves
    going to the new decks' pairings.
  - At each decision of an old deck's seat in a duel between two old decks, the
    divergence from a frozen network's answers is added to PPO's loss, at the weight PPO
    gives a transaction. Where both decks are of the seventy-one, the network is
    `seventy-one-champions` (`runs/seventy-one-champions/ppo-mean/21900.pt`, step
    33,120, the one `distilled` began from and was held to); otherwise it is the start.
  - 7,440 updates. A new deck plays 10.67 games an update, some 79,400 over the run, an
    old deck 2.17 and an old mirror 0.18 duels. Of the 81.8 duels an update between two
    old decks, 16.6 are between two of the seventy-one. Some 20 hours on the CUDA
    machine.
- **Measured** as batch three's, at the start by the start and after 3,720 and 7,440
  updates by the mean of the last six kept checkpoints (`eval_suites/pool-batch-four-*.json`):
  the old decks and the mirrors after 7,440 alone. Some three hours.

Readings, at 7,440 updates, as batch three's:

1. *The mirrors are kept*: the seventy-one mirrors against their champions, deal by deal
   against `seventy-one-champions`' check at 20,160 updates on its deals, a draw half a
   win (`tools/mirror_pairs.py`): **kept** when the difference is at least −2 points by
   two standard errors, **lost** when at most −2 points by two, otherwise **not
   decided**.
2. *The old decks hold*: head to head against the start, frozen, on every ordered
   pairing of the 233 old decks: **hold** when at least 49% by two standard errors,
   **slip** when at most 49% by two, otherwise **not decided**.
3. *The new decks learn*: the mean over the fifty of each deck's share against the
   start, less at the start, the deals paired: **learns** when at least 5 points by two
   standard errors, **does not** when at most 2 points by two, otherwise **not
   decided**.

Told beside them, without a mark: the new decks at 3,720 updates; the old decks by the
two decks of a pairing; the mirrors' mean against their champions and the lowest, and
deal by deal against batch three's; the twelve held out and the new decks against the
thirteen decks' pilots, at the start and the end; the divergence from each frozen network
along the run; the hours.

If all three are met, the batches go on the same way. If the mirrors or the old decks
are not kept, what changes is designed then.

## Batch four's results (read on 2026-11-09)

Batch four ran on the CUDA machine from 2026-11-08 15:09 at `5c0ef6eb`, 19.9 hours, 9.6
seconds an update, and its measure 3.0 hours more (`analysis/expanded-pool/batch-four/report.txt`).
Its first updates gave a new deck 10.68 games and an old one 2.17, as designed.

1. *The mirrors are kept*: **kept**, −0.9 ± 0.3 points deal by deal against
   `seventy-one-champions`' check, forty of the seventy-one lower. Against their
   champions they stand at 49.8% ± 0.3%. The most lost are `cyber` −11.7, `scrap` −8.2,
   `spirit` −7.4, `nordic` −7.0 and `chaos` −5.9; the most won `venom` +5.9 and `gusto`
   +4.7.
2. *The old decks hold*: **hold**, 50.2% ± 0.1% head to head against the start, frozen,
   on every ordered pairing of the 233 old decks (434,312 games).
3. *The new decks learn*: **learns**, +6.0 ± 0.1 points against the start after 7,440
   updates, from 43.8%. Every one of the fifty gained, from +0.6 (`game-0189`) to
   +22.2 (`game-0208`); five gained under two points: `game-0189`, `game-0169` and
   `game-0178` +1.2, `game-0168` and `game-0213` +1.9.

Beside them:

- At 3,720 updates: the new decks +5.3 ± 0.1.
- The old decks at 7,440 by the two decks of a pairing: both of the seventy-one 50.0% ±
  0.2%, both game Decks 50.3% ± 0.1%, one of each 50.2% ± 0.1%.
- The mirrors deal by deal against each network before (`tools/mirror_pairs.py`):
  - Batch four against batch three: +0.7 ± 0.3 points, twenty-six of the seventy-one
    lower.
  - Against `seventy-one-champions`, network by network: `distilled` −0.1, batch two
    −0.5, batch three −1.7, batch four −0.9, each ± 0.3.
  - `cyber` against `seventy-one-champions`: −6.2, −11.3, −14.5 and now −11.7.
- The lowest mirrors against their champions: `deckout` 37.5%, `arcana` 41.8%,
  `rock-block` 42.2%, `dragunity` 44.1%, `herald` 44.5%.
- The divergence at the old decks' decisions in duels between two old decks, some
  14,400 an update, 2,850 of them the seventy-one's in their duels with each other:
  - From the start: 0.010 over the first 500 updates and 0.018 over the last 500,
    where batch three's went from 0.011 to 0.021.
  - The seventy-one's from `seventy-one-champions`: 0.060 over the first ten updates,
    0.054 by the hundredth, 0.058 from the 250th to the 1,000th and 0.056 over the
    last 1,440.
- The twelve held out, `game-0218` to `game-0229`, trained on nothing: +0.1 ± 0.1
  points from 46.0%.
- The new decks against the thirteen decks' pilots: 40.3% from 34.9%, +5.4 ± 0.2.
- 461 duels of some 3.87 million failed (`tools/failed_duels.py`).
  - 298 filled their arenas and ended there: 243 with `game-0195` in a seat, a deck of
    Cyber Dragon, DNA Surgery and Chimeratech, and 50 with `game-0085`. They come at a
    steady rate, 91, 66, 61 and 80 over the run's four quarters, not as a habit learnt.
  - Cards seen before: Planet Pollutant Virus 54, Beast Rising 24, Fake Feather 17,
    Rivalry of Warlords 16, now with `game-0188` too, Pyro Clock of Destiny 2 and
    Orbital Bombardment 1; one recursive event trigger.
  - New: Gauntlet Warrior 23 (`game-0201`), Dark Diviner 13 (`game-0211`), Mind Control
    8 (`game-0216`; `game-0050` holds it too), and one each of The Lady in Wight
    (`game-0200`), Serial Spell (`game-0212`), Ally of Justice Unlimiter (`game-0217`)
    and Enemy Controller (`gladiator`).

With the seventy-one held to `seventy-one-champions` in their duels with each other, the
mirrors are kept, 0.7 points over batch three's and 0.9 under `seventy-one-champions`.
No arm without that hold ran beside it, so how much of the rise the hold made is not
measured; the divergence from `seventy-one-champions` at those decisions fell little,
from 0.060 to 0.056. The new decks learn and the old decks hold, as in every batch since
`distilled`. Each batch's new decks start higher and gain less: 30.4% and +8.9 points in
batch two, 39.2% and +6.9 in batch three, 43.8% and +6.0 here, and the next twelve stand
at 46.0% before any training, the start knowing more of their cards each time. The decks
trained on now hold 2,869 of the pool's 4,065 cards, 70.6%, where they held 2,675
(65.8%) after batch three; the next fifty lists bring 129 more, to 73.8%. All three
readings are met, so by the design the batches go on the same way.

## Batch five (design and readings fixed on 2026-11-09, before anything was built)

Batch five goes on as batch four, agreed on 2026-11-09, with nothing changed but its
decks and its length.

Its first attempt, from 2026-11-09 14:29 at `946abdbc` with `game-0218` to `game-0267`
new, stopped after nine updates: the engine read an attacker that was gone (step 9 of a
battle, `processor.cpp:2147`), and the process with it. Last Turn, in `game-0233`, can be
activated after an attack is declared; its `Duel.ForceAttack` plays a battle of its own
inside that one, which clears the attacker when it ends, and the battle it was played in
goes on without one. Upstream's engine has the same code. Last Turn is the only card of
the pool that forces an attack and `game-0233` the only list that holds it, so
`game-0233` is left out, as the lists with a card that names a card are, agreed on
2026-11-09; with it go the only two cards it alone brings, Last Turn and Jowgen the
Spiritualist. The engine's fault waits for the experiment's end with the scripts that
failed. The attempt's folder is set aside in `runs/expanded-pool/aborted-2026-11-09` on
the CUDA machine.

- **Start**: batch four's mean at 7,440 updates (step 63,600).
- **Decks**:
  - New, fifty: `game-0218` to `game-0268` but `game-0233`, among them the twelve held
    out until now.
  - Old, 283: the seventy-one and the 212 game Decks of the batches before, `game-0001`
    to `game-0217` but `game-0037`, `game-0065`, `game-0093`, `game-0167` and
    `game-0171`.
  - Held out: `game-0269` to `game-0280`.
- **Run**: as batch four's, over all 333 decks.
  - PPO at 1e-4 with its optimizer fresh, 520 duels an update at the settings of `fast`,
    every duel against itself, a checkpoint every 60, the cards' identity tables at the
    network's rate.
  - The first batch's weights, the old decks' duels at 0.4 of them and what that leaves
    going to the new decks' pairings.
  - At each decision of an old deck's seat in a duel between two old decks, the
    divergence from a frozen network's answers is added to PPO's loss, at the weight PPO
    gives a transaction: `seventy-one-champions`' where both decks are of the
    seventy-one, otherwise the start's.
  - 7,680 updates. A new deck plays 10.36 games an update, some 79,600 over the run, an
    old deck 1.84 and an old mirror 0.16 duels. Of the 83.2 duels an update between two
    old decks, 13.5 are between two of the seventy-one. Some 21 hours on the CUDA
    machine.
- **Measured** as batch four's, at the start by the start and after 3,840 and 7,680
  updates by the mean of the last six kept checkpoints (`eval_suites/pool-batch-five-*.json`):
  the old decks and the mirrors after 7,680 alone. The old decks' pairings grow to
  640,712 games, and the measure to some four and a half hours.

Readings, at 7,680 updates, as batch four's:

1. *The mirrors are kept*: the seventy-one mirrors against their champions, deal by deal
   against `seventy-one-champions`' check at 20,160 updates on its deals, a draw half a
   win (`tools/mirror_pairs.py`): **kept** when the difference is at least −2 points by
   two standard errors, **lost** when at most −2 points by two, otherwise **not
   decided**.
2. *The old decks hold*: head to head against the start, frozen, on every ordered
   pairing of the 283 old decks: **hold** when at least 49% by two standard errors,
   **slip** when at most 49% by two, otherwise **not decided**.
3. *The new decks learn*: the mean over the fifty of each deck's share against the
   start, less at the start, the deals paired: **learns** when at least 5 points by two
   standard errors, **does not** when at most 2 points by two, otherwise **not
   decided**.

Told beside them, without a mark: the new decks at 3,840 updates; the old decks by the
two decks of a pairing; the mirrors' mean against their champions and the lowest, and
deal by deal against batch four's; the twelve held out and the new decks against the
thirteen decks' pilots, at the start and the end; the divergence from each frozen network
along the run; the hours.

If all three are met, the batches go on the same way. If the mirrors or the old decks
are not kept, what changes is designed then.

## Beside the batches: the network under PPO, a screen (2026-11-09 and 2026-11-10)

In a record of its own since 2026-11-17: [The network under PPO: a screen beside the
batches](2026-11-09-network-screen.md).

## Batch five's results (read on 2026-11-10)

Batch five ran on the CUDA machine from 2026-11-09 14:49 at `a6166be6`, 20.3 hours, 9.5
seconds an update, and its measure 3.9 hours more (`analysis/expanded-pool/batch-five/report.txt`).
Its first updates gave a new deck 10.31 games and an old one 1.85, as designed, all 333
decks seated and `game-0233` in none.

1. *The mirrors are kept*: **kept**, −1.1 ± 0.4 points deal by deal against
   `seventy-one-champions`' check, forty-five of the seventy-one lower. Against their
   champions they stand at 49.6% ± 0.3%. The most lost are `cyber` −8.6, `spirit` −7.4,
   `chaos` −7.0, `nordic` and `volcanic` −6.6; the most won `gusto` +8.6, `gishki` and
   `naturia` +5.5.
2. *The old decks hold*: **hold**, 50.1% ± 0.1% head to head against the start, frozen,
   on every ordered pairing of the 283 old decks (640,712 games).
3. *The new decks learn*: **not decided**, +4.6 ± 0.1 points against the start after
   7,680 updates, from 45.4%: under 5 points by two standard errors, over 2 by two.
   Every one of the fifty gained, from +0.8 (`game-0231`) to +16.8 (`game-0225`); nine
   gained under two points, the least `game-0231` +0.8, `game-0232` +1.0 and `game-0240`
   +1.1.

Beside them:

- At 3,840 updates, half the games: the new decks +4.0 ± 0.1, seven eighths of the end's
  gain.
- The old decks at 7,680 by the two decks of a pairing: both of the seventy-one 50.1% ±
  0.2%, both game Decks 50.2% ± 0.1%, one of each 50.1% ± 0.1%.
- The mirrors deal by deal against each network before (`tools/mirror_pairs.py`):
  - Batch five against batch four: −0.1 ± 0.3 points, thirty-six of the seventy-one
    lower.
  - Against `seventy-one-champions`, network by network: `distilled` −0.1, batch two
    −0.5, batch three −1.7, batch four −0.9, batch five −1.1, each ± 0.3 or 0.4.
  - `cyber` against `seventy-one-champions`: −6.2, −11.3, −14.5, −11.7 and now −8.6.
- The lowest mirrors against their champions: `deckout` 34.4%, `pyramid` 43.0%,
  `dragunity` and `infernity` 43.4%, `macro-dd` 44.5%.
- The divergence at the old decks' decisions in duels between two old decks, some
  14,500 an update, 2,300 of them the seventy-one's in their duels with each other:
  - From the start: 0.009 over the first 500 updates and 0.017 over the last 500, where
    batch four's went from 0.010 to 0.018.
  - The seventy-one's from `seventy-one-champions`: 0.052 over the first ten updates,
    0.056 over the first hundred, 0.059 from the 250th to the 1,000th and 0.060 over the
    last 1,440.
- The twelve held out, `game-0269` to `game-0280`, trained on nothing: +0.4 ± 0.1 points
  from 54.4%.
- The new decks against the thirteen decks' pilots: 41.4% from 37.3%, +4.1 ± 0.2.
- 296 duels of some 3.99 million failed (`tools/failed_duels.py`).
  - 88 filled their arenas and ended there: 47 with `game-0195` in a seat, 27 with
    `game-0085` and 13 with `game-0262`, new in this batch; 21, 21, 24 and 22 over the
    run's four quarters.
  - Cards seen before: Fake Feather 106, at its two lines, now with `game-0261` too;
    Planet Pollutant Virus 49, Beast Rising 25, Neo Flamvell Shaman 6, now with
    `game-0218` too, Gauntlet Warrior 4, Pyro Clock of Destiny and Lord British Space
    Fighter 2 each, and one each of Mind Control, Serial Spell, Rivalry of Warlords and
    Orbital Bombardment; one recursive event trigger.
  - New: Human-Wave Tactics 7 (`game-0073`), and one each of Nettles (`game-0230`) and
    Shock Troops of the Ice Barrier (`game-0221`).

The mirrors are kept and the old decks hold, as in batch four. The new decks gain less
again: 30.4% and +8.9 points in batch two, 39.2% and +6.9 in batch three, 43.8% and +6.0
in batch four, 45.4% and +4.6 here, ending at 39.3%, 46.1%, 49.8% and 50.0% against the
start. The next twelve stand at 54.4% before any training. The decks trained on now hold
2,997 of the pool's 4,065 cards, 73.7%. Of the 484 game lists usable as they stand, 214
are left after batch five's, the twelve held out among them; they bring some 260 cards
more, to about 80%: the next fifty some 96, the next hundred some 146. The third reading
is not decided, so by the design the batches do not go on the same way by themselves:
batch six is designed with the second session's readings beside these.

## Beside the batches: two measurements of a review of the learning (2026-11-10)

In a record of its own since 2026-11-17: [Two measurements of a review of the
learning](2026-11-10-learning-review.md).

## Batch six, in two arms (design and readings fixed on 2026-11-10, before anything was built)

Batch six goes on as batch five with three changes, agreed on 2026-11-10:

- a hundred new decks instead of fifty, at the same length;
- the third reading's mark at 3 points: the new decks now start near 45% and end near
  50% against the start;
- two arms, one of them given the board as its cards at its start. The second session
  did not show the switch for one deck; the arms ask it of the pool's network, so that
  whether the switch is kept is decided on their results.

- **Start**: batch five's mean at 7,680 updates (step 71,280).
  - `pooled`: as it is.
  - `switched`: given the board as its cards with `board_fusion` at zero
    (`tools/switch_board.py`), so that it answers as `pooled`'s start does.
- **Decks**:
  - New, a hundred: `game-0269` to `game-0369` but `game-0335`, the twelve held out
    until now among them; of the lists usable as they stand, those that bring the most
    new cards.
  - Old, 333: the seventy-one and the 262 game Decks of the batches before, `game-0001`
    to `game-0268` but `game-0037`, `game-0065`, `game-0093`, `game-0167`, `game-0171`
    and `game-0233`.
  - Held out: `game-0370` to `game-0381`.
- **Run**: as batch five's, over all 433 decks.
  - The two arms are the same but for the shape of their start: the same seed and
    weights, and the same frozen networks held to, batch five's mean and
    `seventy-one-champions`, each answering in its own shape.
  - 7,680 updates. A new deck plays 5.65 games an update, some 43,400 over the run,
    half of batch five's; an old deck plays 1.43 and an old mirror 0.12 duels. Of the
    79.0 duels an update between two old decks, 10.3 are between two of the
    seventy-one.
  - Some 20 hours an arm on the CUDA machine, `pooled` first.
- **Measured** as batch five's, each arm into its own folder, but the new decks' pairings
  are played at 16 games each instead of 32: twice the decks, the same games.
  - `switched` takes `pooled`'s measures at 0, its start answering the same, except the
    pilots' suite, which it plays itself. Those games must be the same, game by game, or
    the switch is not what it was taken for.
  - Some 5 hours for `pooled`'s measure and 4 for `switched`'s.
- **Head to head**: after both, the two arms' means at 7,680 updates.
  - Each of the 433 decks plays 32 others drawn at random (seed 2012), two games each,
    one from each seat.
  - Each game is played once with each arm in the learner's seat: 27,712 deals, a
    deal's two games together.
  - The same at 3,840 updates, told beside.

Readings, at 7,680 updates. The first three are each arm's own, as batch five's but the
third's mark:

1. *The mirrors are kept*: as batch five's.
2. *The old decks hold*: as batch five's, on every ordered pairing of the 333 old decks.
3. *The new decks learn*: the mean over the hundred of each deck's share against the
   start, less at the start, the deals paired: **learns** when at least 3 points by two
   standard errors, **does not** when at most 1 point by two, otherwise **not decided**.
4. *The switch*: `switched` head to head against `pooled`: **pays** when it wins at least
   51% of the deals by two standard errors, **harms** when at most 49% by two, otherwise
   **not shown**.

Told beside them, without a mark:

- for each arm, what batch five's told;
- the two arms' differences, deal by deal, on the measures they share: the new decks
  against the start, the old decks, the twelve held out, the pilots, and the mirrors
  against their champions;
- the head to head at 3,840 updates;
- the hours.

Which arm the pool goes on from is decided on these results, as agreed on 2026-11-10.

On 2026-11-11 `game-0379`, one of the twelve held out, was left out of the held out:
`pooled`'s held-out measure at 0 failed on it.
- Its three Flame Rulers each count as two tributes for a FIRE monster, and it plays
  Level 10 FIRE monsters.
- The policies' decision (`ygo-policies-ocgcore`) builds a tribute selection as a
  selection of cards, one tribute a card. Where the one card is the only way to pay both
  tributes, the selection offers no answer and the round fails.
- Some two dozen trained decks hold such a card, `fish` and `arcana` among the
  seventy-one, and none has failed a round in the batches. Where such a card is offered
  beside other monsters, the seat cannot give it alone: it gives as many cards as
  tributes, one more than the engine takes, the pilots as the network. Every comparison of
  the experiment shares it.
- The fault waits for the experiment's end with the scripts that failed, as agreed on
  2026-11-11, and `game-0379` stays out of the batches until then. Its fix changes those
  decks' questions, so it moves the policies' pin and may cost the digest of a champion
  recording that holds such a selection.

The held out are eleven, the same for both arms. A held-out measure made on other decks
is set aside and played again (`experiments/commands/pool-batch-six.sh`). `pooled`'s
first task fails at the end of its measure, so a task of its own finishes the measure
before `switched` runs.

On 2026-11-11 at 23:15 `switched` stopped at its 590th update on such a selection, in a
duel the failed round did not name. From `ba221814` a selection the seat's rules leave no
answer ends its duel there, as a card's failed script does:
- the duel is kept with its record among the run's failed duels;
- in training it counts as a duel cut off, a loss to the seats that train;
- in a measure it counts as a draw cut off.

`pooled` met none in its run or its measures, so it plays the same either way.
`switched` goes on from its last checkpoint at that commit, and the head to head after
it.

## Batch six: `pooled`'s results (read on 2026-11-11)

`pooled` ran on the CUDA machine from 2026-11-10 16:46 at `2138255d`, 22.6 hours, 10.6
seconds an update. Its measure took some six hours more, the held out played again by a
task of its own at `0368d3f4` (`analysis/expanded-pool/batch-six-pooled/report.txt`). Its
first updates were as designed: a new deck 5.64 games an update and an old one 1.43, all
433 decks seated and `game-0335` in none, some 12,700 decisions an update distilled and
1,500 of them held to `seventy-one-champions`.

1. *The mirrors are kept*: **not decided**, −1.3 ± 0.4 points deal by deal against
   `seventy-one-champions`' check, forty-six of the seventy-one lower: above −2 points,
   but not by two standard errors. Against their champions they stand at 49.4% ± 0.3%.
   The most lost are `cyber` −8.6, `volcanic` −7.8, `x-saber` −7.0, `blackwing` and
   `scrap` −6.6; the most won `dark-world`, `gishki` and `gusto` +5.1.
2. *The old decks hold*: **hold**, 50.2% ± 0.1% head to head against the start, frozen,
   on every ordered pairing of the 333 old decks (887,112 games).
3. *The new decks learn*: **learns**, +3.7 ± 0.1 points against the start after 7,680
   updates, from 51.8%. None of the hundred lost ground and twenty-nine gained under two
   points, the least `game-0323` +0.0, `game-0352` +0.1 and `game-0356` +0.3, the most
   `game-0306` +9.6, `game-0337` +12.3 and `game-0365` +14.0.

Beside them:

- At 3,840 updates, half the games: the new decks +3.1 ± 0.1, five sixths of the end's
  gain.
- The old decks at 7,680 by the two decks of a pairing: both of the seventy-one 50.3% ±
  0.2%, both game Decks 50.3% ± 0.1%, one of each 50.1% ± 0.1%.
- The mirrors deal by deal against batch five's: −0.2 ± 0.3 points, forty of the
  seventy-one lower. Against `seventy-one-champions`, batch by batch from batch four:
  −0.9, −1.1 and −1.3, each ± 0.3 or 0.4; `cyber` −8.6, as in batch five.
- The lowest mirrors against their champions: `deckout` 38.7%, `blackwing` 41.4%,
  `herald` 42.2%, `macro-dd` 43.4%, `gladiator` 44.1%.
- The divergence at the old decks' decisions in duels between two old decks, some
  13,500 an update, 1,780 of them the seventy-one's in their duels with each other:
  - From the start: 0.010 over the first 500 updates and 0.019 over the last 500, where
    batch five's went from 0.009 to 0.017.
  - The seventy-one's from `seventy-one-champions`: 0.061 over the first ten updates and
    over the first hundred, 0.064 from the 250th to the 1,000th and 0.067 over the last
    1,440, where batch five's went from 0.052 to 0.060.
- The eleven held out, trained on nothing: +0.4 ± 0.1 points from 50.6%.
- The new decks against the thirteen decks' pilots: 47.5% from 44.0%, +3.5 ± 0.1.
- 490 duels of some 3.99 million failed (`tools/failed_duels.py`).
  - 151 filled their arenas and ended there: 53 with `game-0195` in a seat, 44 with
    `game-0085`, 24 with `game-0289`, 18 with `game-0304` and 13 with `game-0340`, new in
    this batch, and 12 with `game-0262`; 33, 35, 38 and 45 over the run's four quarters.
  - Planet Pollutant Virus 239, now with `game-0321` too, against 49 in batch five.
  - Cards seen before: Fake Feather 39, at its two lines, Beast Rising 21, Neo Flamvell
    Shaman 10, Pyro Clock of Destiny, Mind Control and Rivalry of Warlords 4 each,
    Orbital Bombardment 2 and Gauntlet Warrior 1.
  - New: Infestation Wave 5 (`game-0293`), Ultimate Obedient Fiend 3 (`game-0273`),
    Compulsory Evacuation Device 2 (`six-samurai`), and one each of Mei-Kou, Master of
    Barriers (`spellcaster`), Lightforce Sword (`game-0020`), Gozen Match (`game-0319`),
    The Six Samurai - Yariza (`game-0070`) and Exiled Force (`game-0354`).

The 433 decks of the batch, the same in both arms, hold 3,149 of the pool's 4,065
cards, 77.5%, from 2,997 after batch five, counted as then: the names in their main and
extra decks. The 113 usable lists not yet taken would bring 120 more, to 3,269 (80.4%),
and the nine kept out until the fixes held for the experiment's end 19 that no other
list holds, to 3,288 (80.9%).

The old decks hold and the new decks learn by the batch's mark. The mirrors are not
decided. They stand where batch five left them (−0.2 ± 0.3), but against
`seventy-one-champions` the batches since batch four read −0.9, −1.1 and −1.3, and the
seventy-one's divergence from it rose again. The new decks start higher and gain less:
45.4% and +4.6 points in batch five, 51.8% and +3.7 here, ending at 55.5% against the
start. `switched`'s readings and the head to head were read on 2026-11-13 (below).

## Beside the batches: the board as its cards from scratch, at fourteen decks (2026-11-12 to 2026-11-14)

In a record of its own since 2026-11-17: [The board as its cards from scratch, at
fourteen decks](2026-11-12-fourteen-tokens.md).

## Beside the batches: the copy's width and rate, at seventy-one decks (2026-11-12)

In a record of its own since 2026-11-17: [The copy's width and rate, at seventy-one
decks](2026-11-12-copy-width-rate.md).

## Batch six: `switched`'s results and the head to head (read on 2026-11-13)

`switched` ran on the CUDA machine from 2026-11-11 21:25 at `0368d3f4` and, from its
590th update, from 23:39 at `d323c925`, which holds `ba221814` (above). Its 7,680 updates
took 24.0 hours, 11.2 seconds an update against `pooled`'s 10.6: the board as its cards
costs the run 6%. Its measure ended on 2026-11-13 at 02:16
(`analysis/expanded-pool/batch-six-switched/report.txt`) and the head to head at 02:56
(`experiments/commands/pool-batch-six-arms.sh`,
`analysis/expanded-pool/batch-six-arms/report.txt`). Over the whole run its mix was
`pooled`'s: all 433 decks seated and `game-0335` in none, a new deck and an old one as
many games an update, and some 13,500 decisions an update distilled, 1,780 of them held
to `seventy-one-champions`. Its first updates were as designed: by the 30th the board's
fusion had grown from zero to 0.94 in norm.

1. *The mirrors are kept*: **not decided**, −1.3 ± 0.4 points deal by deal against
   `seventy-one-champions`' check, forty-four of the seventy-one lower, as `pooled`'s.
   Against their champions they stand at 49.3% ± 0.3%. The most lost are `cyber` −10.9,
   `garden` and `volcanic` −7.8, `karakuri` and `nordic` −7.0; the most won `gishki`
   +6.2, `gusto` and `naturia` +5.1.
2. *The old decks hold*: **hold**, 50.2% ± 0.1% head to head against the start, frozen.
3. *The new decks learn*: **learns**, +3.5 ± 0.1 points against the start after 7,680
   updates, from 51.8%. The least `game-0352` +0.1, `game-0356` and `game-0323` +0.4, the
   most `game-0292` +9.3, `game-0337` +12.2 and `game-0365` +13.9.
4. *The switch*: **not shown**. `switched` wins 50.0% ± 0.1% of the 27,712 deals head to
   head against `pooled` at 7,680 updates (50.05% ± 0.12%), within three tenths of a point
   of even by two standard errors.

Beside them:

- The head to head at 3,840 updates: 49.9% ± 0.1%.
- `switched` less `pooled`, deal by deal at 7,680 updates:
  - the new decks against the start −0.18 ± 0.05 points: `switched` learns them a fifth
    of a point less;
  - the old decks −0.02 ± 0.03, the eleven held out −0.01 ± 0.11;
  - the new decks against the pilots −0.07 ± 0.12;
  - the mirrors against their champions −0.05 ± 0.30, thirty-four of the seventy-one
    lower.
- `switched`'s start played the pilots' 83,200 games at 0 as `pooled`'s did, every one:
  given the board as its cards with `board_fusion` at zero, it answered as the network it
  came from.
- At 3,840 updates the new decks +3.1 ± 0.1, as `pooled`'s.
- The mirrors deal by deal against batch five's: −0.3 ± 0.3 points, forty-three of the
  seventy-one lower. The lowest against their champions: `deckout` 35.5%, `malefic`
  42.6%, `rock-block` 43.0%, `pyramid` 43.4%, `blackwing` 44.1%.
- The divergence at the old decks' decisions, read as `pooled`'s:
  - from the start, 0.0105 over the first 500 updates and 0.0194 over the last 500,
    against `pooled`'s 0.0101 and 0.0189;
  - the seventy-one's from `seventy-one-champions`, 0.061, 0.062, 0.065 and 0.068 over
    the same four stretches as `pooled`'s 0.061, 0.061, 0.064 and 0.067.
- The eleven held out, trained on nothing: +0.3 ± 0.1 points from 50.6%.
- The new decks against the thirteen decks' pilots: 47.5% from 44.0%, +3.4 ± 0.1.
- 468 duels of some 3.99 million failed (`tools/failed_duels.py`).
  - 132 filled their arenas and ended there: 45 with `game-0195` in a seat, 29 with
    `game-0085`, 21 with `game-0304`, 17 with `game-0289` and 10 with `game-0262`; 32,
    34, 30 and 36 over the run's four quarters.
  - Planet Pollutant Virus 241.
  - Cards seen before: Fake Feather 32, at its two lines, Beast Rising 27, Neo Flamvell
    Shaman 7, Pyro Clock of Destiny and Infestation Wave 5 each, Mind Control and Rivalry
    of Warlords 3 each, Ultimate Obedient Fiend and Batteryman Fuel Cell 2 each, and one
    each of six more.
  - New: Diamond-Dust Cyclone (`game-0053`) and Gravi-Crush Dragon (`game-0302`), one
    each.
  - The selection with no answer at the 590th update (`game-0186`), cut off as
    `ba221814` does; there was no other.

The two arms are not told apart. Head to head the switch is not shown, and on the
measures they share `switched` is behind by a fifth of a point on the new decks alone,
at 6% more time an update. Switched into the pool's trained network, as into Cyber's,
the board as its cards is not shown to pay. Whether it pays made from scratch is asked of
the fourteen decks ([The board as its cards from scratch](2026-11-12-fourteen-tokens.md)).

## Batch seven (design and readings fixed on 2026-11-13, before anything was built)

The pool goes on from `pooled`, agreed on 2026-11-13 on batch six's results. Batch seven
goes on as `pooled` with three changes, agreed the same day:

- its new decks are every usable list not yet taken, so none is held out: the games'
  lists end with it, but for the nine kept out until the fixes held for the experiment's
  end;
- half batch six's length: in every batch so far the new decks took 84% to 88% of their
  gain in the first half of the updates;
- the third reading's mark at 2 points: batch six's new decks had gained 3.1 points by
  its 3,840th update, from 51.8%, and these lists each bring one card that the lists
  before them in the order do not, and play fewer games.

- **Start**: `pooled`'s mean at 7,680 updates (step 78,960).
- **Decks**:
  - New, 113: `game-0370` to `game-0484` but `game-0379` and `game-0397`, the eleven held
    out until now among them. They bring 120 cards that no deck of the batches before
    holds.
    - `game-0397` holds Archfiend's Oath, a card that names a card, and is left out as
      the six lists before it that hold one are.
    - `game-0379` stays out until the double-tribute fix (above).
  - Old, 433: the seventy-one and the 362 game Decks of the batches before, `game-0001`
    to `game-0369` but `game-0037`, `game-0065`, `game-0093`, `game-0167`, `game-0171`,
    `game-0233` and `game-0335`.
  - Held out: none.
- **Run**: as `pooled`'s, over all 546 decks.
  - Held to the same two frozen networks: at an old deck's decisions in a duel between
    two old decks, the start, and in a duel between two of the seventy-one,
    `seventy-one-champions`.
  - 3,840 updates. A new deck plays 4.88 games an update, some 18,700 over the run,
    where batch six's had played some 21,700 by its 3,840th update; an old deck plays
    1.13 and an old mirror 0.10 duels. Of the 80.2 duels an update between two old
    decks, 7.8 are between two of the seventy-one.
  - Some 11 hours on the CUDA machine.
- **Measured** as `pooled`'s, at the start by the start and after 1,920 and 3,840
  updates by the mean of the last six kept checkpoints, the old decks and the mirrors
  after 3,840 alone (`eval_suites/pool-batch-seven-*.json`).
  - With no deck held out, there is no held-out measure.
  - The new decks' pairings grow to 782,864 games at each point and the old decks' to
    1,499,912, the measure to some seven hours.

Readings, at 3,840 updates, as batch six's but the third's mark:

1. *The mirrors are kept*: as batch six's, deal by deal against
   `seventy-one-champions`' check.
2. *The old decks hold*: as batch six's, on every ordered pairing of the 433 old decks.
3. *The new decks learn*: the mean over the 113 of each deck's share against the start,
   less at the start, the deals paired: **learns** when at least 2 points by two
   standard errors, **does not** when at most 1 point by two, otherwise **not
   decided**.

Told beside them, without a mark: what `pooled`'s told but the held out; the new decks at
1,920 updates; the mirrors deal by deal against `pooled`'s; the failed duels; the hours.

The batch's 546 decks hold 3,269 of the pool's 4,065 cards (80.4%), counted as before.
The nine lists kept out hold 19 more that no other list holds. What follows the batch is
decided on its results and the fourteen decks'.

## Beside the batches: the seventy-one's copy twice as wide (2026-11-14 to 2026-11-16)

In a record of its own since 2026-11-17: [The seventy-one's copy twice as
wide](2026-11-14-seventy-one-wide.md).

## Batch seven's results (read on 2026-11-14)

Batch seven ran on the CUDA machine from 2026-11-14 00:11 at `5b645ced`. Its 3,840
updates took 12.0 hours, 11.2 seconds an update against `pooled`'s 10.6, and its measure
10.8 more, to 22:57, where some seven were reckoned
(`analysis/expanded-pool/batch-seven/report.txt`). The pairings at 1,920 updates ran out
of the card's memory beside the other measures and were played again alone after them,
2.9 of those hours. Over the whole run its mix was as designed: all 546 decks seated and
none of the nine left out, a new deck 4.88 games an update and an old one 1.13, and some
14,200 decisions an update distilled, 1,370 of them held to `seventy-one-champions`.

1. *The mirrors are kept*: **not decided**, −1.5 ± 0.4 points deal by deal against
   `seventy-one-champions`' check, forty-four of the seventy-one lower: above −2 points,
   but not by two standard errors. Against their champions they stand at 49.2% ± 0.3%.
   The most lost are `cyber` −9.8, `scrap` −7.8, `reptilianne` and `volcanic` −7.4 and
   `machina` −7.0; the most won `gemini` and `gishki` +2.7, `rock-block` +3.9 and `gusto`
   +5.1.
2. *The old decks hold*: **hold**, 50.08% ± 0.04% head to head against the start, frozen,
   on every ordered pairing of the 433 old decks (1,499,912 games).
3. *The new decks learn*: **learns**, +2.77 ± 0.04 points against the start after 3,840
   updates, from 50.1%. One of the 113 lost ground, `game-0402` −0.1, and fifty gained
   under two points, the least after it `game-0459` +0.2 and `game-0381` and `game-0462`
   +0.4; the most `game-0481` +9.2, `game-0460` +9.7 and `game-0467` +13.7.

Beside them:

- At 1,920 updates, half the games: the new decks +2.17 ± 0.04, 78% of the end's gain,
  where every batch before had taken 84% to 88% of its gain by its half. Batch six's new
  decks had gained 3.1 points by their 3,840th update.
- The old decks at 3,840 by the two decks of a pairing: both of the seventy-one 49.9% ±
  0.2%, both game Decks 50.1% ± 0.0%, one of each 50.0% ± 0.1%.
- The mirrors deal by deal against `pooled`'s at 7,680: −0.2 ± 0.3 points, thirty-four of
  the seventy-one lower. Against `seventy-one-champions`, batch by batch from batch four:
  −0.9, −1.1, −1.3 and −1.5, each ± 0.3 or 0.4; `cyber` −9.8, after −8.6 in batches five
  and six.
- The lowest mirrors against their champions: `deckout` 37.1%, `dragunity` 41.0%,
  `gladiator` 43.0%, `reptilianne` 43.4%, `blackwing` 44.1%.
- The divergence at the old decks' decisions in duels between two old decks, some 14,200
  an update, 1,370 of them the seventy-one's in their duels with each other:
  - From the start: 0.010 over the first 500 updates and 0.017 over the last 500, where
    `pooled`'s went from 0.010 to 0.019.
  - The seventy-one's from `seventy-one-champions`: 0.064 over the first ten updates,
    0.067 over the first hundred, 0.071 from the 250th to the 1,000th and 0.073 over the
    last 1,440, where `pooled`'s went from 0.061 to 0.067.
- The new decks against the thirteen decks' pilots: 46.2% from 43.8%, +2.5 ± 0.1.
- 502 duels of some 2.0 million failed (`tools/failed_duels.py`).
  - 408 filled their arenas and ended there. 334 had `game-0484` in a seat, 56 of them
    its mirror: a list of Cyber Dragon, DNA Surgery and Chimeratech, as `game-0195` is,
    which had 24. They are 1.8% of `game-0484`'s games, at a steady rate over the run's
    four quarters, 90, 83, 88 and 73, and lasted 31 turns and 876 decisions at the
    median.
  - Planet Pollutant Virus 48.
  - Cards seen before: Fake Feather 10, at its two lines, Beast Rising 7, Neo Flamvell
    Shaman 4, Mind Control and Rivalry of Warlords 3 each, Lord British Space Fighter
    and The Lady in Wight 2 each, now in `game-0391` and `game-0384`, and one each of
    Infestation Wave, Gozen Match, Gauntlet Warrior and a recursive event trigger.
  - New: Spell Gear 11 (`game-0463`).

The old decks hold and the new decks learn by the batch's mark. The mirrors are not
decided. They stand where `pooled` left them (−0.2 ± 0.3), but against
`seventy-one-champions` the batches since batch four read −0.9, −1.1, −1.3 and −1.5, and
the seventy-one's divergence from it rose again, from 0.064 to 0.073. The new decks
started at 50.1%, under batch six's 51.8%, and gained less in as many updates: +2.8
points, where batch six's had +3.1 at 3,840. With batch seven the games' usable lists are
all taken but the nine kept out until the fixes held for the experiment's end. The
batch's 546 decks hold 3,269 of the pool's 4,065 cards (80.4%).

## The fixes held for the experiment's end (agreed on 2026-11-14 and 2026-11-15)

It was agreed on 2026-11-14, on batch seven's results, to mend the failures collected
through the batches while the seventy-one's copy twice as wide runs, and to move the pins
when it ends. Two choices of the engine's were agreed on 2026-11-15: a script function
called again while a call of it waits goes on, and a duel has 1 GB of the engine's
memory. The fixes are on the policies' `pool-fixes` (`716a042`), the engine's
`pool-fixes` (fourlastor/ygopro-core, `3de4f9d`) and this repository's branch
`fixes`, none of them on `main` yet:

- A tribute is paid by the cards' tribute values, as the engine takes it, so a card worth
  two pays alone: `game-0379`'s Flame Ruler waited on it, and `game-0186`'s Double Coston
  was the selection with no answer of `switched`'s 590th update.
- A battle forced in the course of another gives it back its attacker and target (Last
  Turn, `game-0233`).
- A card is named only from the pool's cards, in the order of their codes, and a decision
  that names one goes to the network apart: a sixth thing kept from the legal answers, in
  AGENTS.md (`game-0037`, `game-0065`, `game-0093`, `game-0167`, `game-0171`, `game-0335`
  and `game-0397`).
- 34 of CardScripts' scripts are played mended, the union procedure among them, each held
  line by line to the script it mends.
- A Trap Monster the rules give back to a player with no Spell & Trap Zone left is
  destroyed, as a monster that finds no Monster Zone is.
- A script function called again while a call of it waits begins another, its coroutines
  kept in a stack, where the engine refused the call as a recursive event trigger and
  began the waiting one anew with no player.
- A duel has 1 GB of the engine's memory, where it had 256 MB, and a thread keeps a block
  for its next duel only where its duel used 256 MB or less.

Played again from their records with all of them, 5,020 of the 5,041 duels the
experiment's eleven logs lost play on: 3,795 of the 3,796 lost to a script or the guard,
and 1,225 of the 1,245 lost to a full arena, 818 of them past 256 MB. The 21 left end at
their full arena: 18 fusion searches past 1 GB (Overload Fusion's for Chimeratech
Overdragon in `game-0195` and `game-0484`, Dragon's Mirror's in `game-0333`) and three
loops of the rules (White Night Dragon's cost sending the Snatch Steal that took it,
twice, and Fire Princess's gains of Life Points set off by each other). The tests of the
engine, the policies and this repository pass at the new pins.

Played again at the new pins, a chunk of each kind, the recordings of 69 of the
seventy-one champions are the games recorded. `arcana`'s and `fish`'s stop at a decision
their recorded answer no longer fits, where a card worth two tributes now pays alone:
they are made again before a copy from recordings. The decisions that name a card are
shown on the CUDA machine's card before a run seats the lists that hold them.

## The pins moved to the fixes (2026-11-16)

The branch `fixes`, brought onto `main` once the wide copy was read (`c483db99`), puts
the policies at `716a042` and the engine at `3de4f9d`; its tests pass there (869). The
CUDA machine runs at it since 19:08 on 2026-11-16.

- **The recordings of `arcana` and `fish`** were made again there, by the same
  champions (their weights' fingerprints the same) and the same deals, 96,000 games each
  in 43 and 10 minutes; those of the old pins are kept beside them on the CUDA machine.
  The other sixty-nine play again as recorded (above).
- **The lists that hold a card that names a card**, seated on the CUDA machine's card
  before any run (`experiments/commands/named-cards-check.sh`: sixteen updates of a batch
  from batch seven's network, the nine lists kept out until the fixes its new decks, at
  batch seven's settings): 1,975 decisions that name a card, 77 to 156 an update, each
  given to the network apart (`wide_decisions` in a run's metrics), no duel lost, the
  card's memory at 1.33 GB at most. But an update took 44 seconds where batch seven's
  took 11: the duels' arrays copied out of the pool in 17.4 seconds against 0.6, and
  answered in 15.0 against 1.7, the pool padding every decision of a round to the widest
  before it is copied, as much as 4,000 answers; the training pass itself 6.6 seconds
  against 5.5.
- Agreed on 2026-11-16: **the seven lists that hold such a card are left out for good**
  (`game-0037`, `game-0065`, `game-0093`, `game-0167`, `game-0171`, `game-0335` and
  `game-0397`). The pool's lists hold five such cards (Archfiend's Oath in three, Mind
  Crush in two, Cloak and Dagger, D.D. Designator and Great Phantom Thief in one each; of
  the pool's eight, Dark Designator, Prohibition and Question are in none), and the seven
  lists bring 15 cards no list trained on holds, some 0.4% of the pool. A name chosen from
  some four thousand is worth next to nothing without knowing the other player's Deck,
  and the network would see a few such decisions an update over five cards. The fix that
  names from the pool's cards and gives the decision to the network apart stays, so a
  duel that holds one is played right.

## After the batches: champions against the pool's clusters (2026-11-16 and 2026-11-17)

In a record of its own since 2026-11-17: [Champions against the pool's
clusters](2026-11-16-champions-against-clusters.md).

## After the batches: bigger updates (from 2026-11-17)

In a record of its own since 2026-11-17: [Bigger updates: twice the duels an
update](2026-11-17-bigger-updates.md).

## After the batches: champions of a cluster's decks (from 2026-11-17)

In a record of its own since 2026-11-17: [Champions of a cluster's
decks](2026-11-17-champions-of-clusters.md).

## Closed (2026-11-17)

Seven batches took the usable Deck lists of the World Championship and Tag Force games'
opponents into the network, from `seventy-one-champions` to batch seven's network
(released as [pool-batch-seven](../models/pool-batch-seven.md)): the decks trained on hold
80.4% of the pool's 4,065 cards, where the seventy-one held 23.5%. The new decks learned in
every batch, each batch's starting higher and gaining less, from +8.7 points in the first
to +2.8 in the seventh; the old decks held, 50.08% ± 0.04% head to head in the seventh;
the seventy-one's mirrors, lost with no term of their own, were kept by distilling their
duels with each other towards `seventy-one-champions` and then not decided, −1.5 ± 0.4
points against it in the seventh. The fixes held for its end were made, and the pins
moved to them on 2026-11-16. Left out: the seven lists that name a card, for good; and
`game-0233` and `game-0379`, three cards no list trained on holds, which the fixes now let
play and are to be taken with what follows.

The experiments made beside it, recorded here until 2026-11-17, have records of their own:
[Card identities beside the batches](2026-11-03-card-identities.md),
[The network under PPO: a screen beside the batches](2026-11-09-network-screen.md),
[Two measurements of a review of the learning](2026-11-10-learning-review.md),
[The board as its cards from scratch, at fourteen decks](2026-11-12-fourteen-tokens.md),
[The copy's width and rate, at seventy-one decks](2026-11-12-copy-width-rate.md),
[The seventy-one's copy twice as wide](2026-11-14-seventy-one-wide.md) and
[Champions against the pool's clusters](2026-11-16-champions-against-clusters.md). What
follows the batches is champions of the pool by cluster
([Champions of a cluster's decks](2026-11-17-champions-of-clusters.md)), and whether one run
can be shared by several machines ([Bigger updates](2026-11-17-bigger-updates.md)).

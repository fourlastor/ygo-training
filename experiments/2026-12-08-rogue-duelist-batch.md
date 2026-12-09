# Rogue Duelist's decks, a batch from batch seven

**Status:** FUTURE

**Proposed:** 2026-12-04, as the first step of a network for Rogue Duelist's game: its decks
first, in plain duels, by gen 1's batch recipe from batch seven's network; the game's own rules
(relics, curses) later, as inputs of their own; their AI a yardstick only, never an opponent in
training. Its design and readings fixed below and agreed on 2026-12-08, before it runs: on the
development machine's card after the self-play tail's trial, while the distillation of every
deck runs on the CUDA machine. Agreed on 2026-12-09: before the tail's trial instead, so the
batch can be offered to that game sooner; the trial's reading is needed only by the
distillation's end.

**Last updated:** 2026-12-09 (what follows a gain: persons first, then networks fitted to their players;
before the self-play tail's trial on the development machine's card)

The question:
- Does a batch of Rogue Duelist's decks, taught to batch seven's network as batch seven was
  taught its new decks, play those decks better than batch seven against that game's own AI?

## Why

- **Rogue Duelist** (github.com/Thronior/ygo-rogue-duelist) is a game whose computer opponents
  play decks of 2004 and 2005 cards, by an AI of rules of its own, of another family than our
  networks ([Another family's AI, on a yardstick](2026-12-01-outside-ai-yardstick.md)).
- **Batch seven's network was never trained on their decks.** On 2026-11-28 it won
  62.7 ± 1.0% of 2,450 games against their AI on 35 of their decks.
  - Their bridge then read a card file that lacked 142 cards the game plays, Monster Reborn
    among them: their AI saw those cards by number only and never played them.
  - Their bridge reads the game's own card pool since (at e5b5b6e). So batch seven is measured
    again here, beside the new network, against their AI as it now plays.
- **A champion's gain carries to their AI whole.** Three of their decks' champions gained
  +17.8 points against it and +16.0 against batch seven
  ([New decks' champions against Rogue Duelist's AI](2026-12-06-new-deck-champions-against-the-ai.md)).
  The students of the 256 champions kept about a tenth of that
  ([Champions of new decks](2026-12-06-new-deck-champions.md)): their decks need training of
  their own.
- **Their decks**: 209 lists at e5b5b6e (2026-12-07), 1,260 cards.
  - Every card is in the engine's database and scripted.
  - 504 of the cards are in no list of the pool (1,741 copies).
  - Two lists hold a card that names a card: Prohibition in one; Great Phantom Thief and Mind
    Crush in the other. The pool left its seven such lists out for good on 2026-11-16
    ([The expanded pool](2026-11-02-expanded-pool.md)).

## Design

- **The decks.** Their lists are `data/decks` of their repository at the commit fetched just
  before the run (209 at e5b5b6e).
  - They are staged outside the repository under neutral names, `rd-0001` on
    (`tools/rogue_duelist_decks.py stage`), as their files' names are characters'. A list
    keeps its name from one fetch to the next.
  - The generic pilot plays them and places their cards.
  - **New decks**: every list but those that hold a card that names a card, left out as the
    pool's are (`tools/rogue_duelist_decks.py trained`). That is 207 at e5b5b6e, all but
    `rd-0032` and `rd-0083`. The list is fixed with the commit at the run's first part.
  - **Old decks**: the seventy-one and the 475 game decks batch seven trained, 546 in all.
- **The recipe** is batch seven's (`experiments/commands/pool-batch.sh`), from batch seven's
  network (`runs/expanded-pool/batch-seven-mean/3840.pt`) at 1e-4:
  - 520 duels an update, each against itself;
  - a quarter of them in the mirrors, 0.1875 between two old decks, and the rest with a new
    deck in one seat;
  - the old decks' duels at 0.4 of their weights;
  - each decision of an old deck's seat, in a duel between two old decks, held to batch
    seven's answers, or to `seventy-one-champions`' in a duel between two of the seventy-one.
  - A new deck meets another new deck in 43% of its games.
- **Plain duels**: 8,000 life points each and none of their game's rules (relics, curses, the
  anti-streak draw), as the pool's duels are.
- **Length**: 6,660 updates, the first checkpoint (every 60) from 6,640.
  - A new deck plays some 18,800 games, as many as batch seven's new decks played in its
    3,840 updates (18,742).
  - At 3,840 updates, half a batch's length, a new deck has some 10,900.
  - Agreed on 2026-12-08 over half a batch, although batch seven's first half had given its
    new decks 84–88% of their gain.
- **Where**: the development machine's card, in parts of at most three hours on its queue,
  each going on from the last checkpoint (`experiments/commands/rogue-duelist-batch.sh`,
  `PARTS=run TO=...`). Their clone stays at the run's commit until their AI has played.
- **The measures**, by the same script:
  - *Against their AI*, on the processor:
    - The players are batch seven's network and the batch's at 6,660 updates (the mean of
      its last six checkpoints), each at its first choice, with the generic pilot placing
      its cards. The other side is their AI, through their bridge at the run's commit.
    - The decks are those their game fields as its computer opponents
      (`data/decks/index.json`). That is 136 lists at e5b5b6e, with `rd-0032` and `rd-0083`
      among them.
    - Every ordered pairing of those decks is played twice, once with each side first, on
      seeds 2012 and 2013 (`tools/outside_duels.py play`). Both networks play the same
      deals: 36,992 games a network at 136 decks.
  - *Against batch seven*, on the card:
    - Each trained deck plays batch seven's network at 64 lists drawn at random for it
      (seed 2012), two games each from both seats (`evaluate-suite`, seed 2012).
    - Batch seven plays it at the start, and the batch's network at 3,840 and 6,660
      updates: 26,496 games a point.
  - The pool's own decks are not measured (agreed on 2026-12-08): the network is for their
    game.

## Readings

`tools/rogue_duelist_report.py`, fixed on 2026-12-08 before anything was built:

1. *Against their AI*: the network's share of the games won against their AI, draws as half,
   less batch seven's on the same deals.
   - Each deck their game fields is taken as ours, with its games against all of theirs.
   - Those decks count alike, and the standard error is over them.
   - Over zero by two standard errors, it **gains**; under zero by two, it **loses**;
     otherwise it is **not told apart**.
2. *Their decks learn*: the mean over the trained decks of their share against batch seven at
   6,660 updates, less at the start, with the deals paired.
   - At least 2 points by two standard errors, they **learn**; at most 1 point by two, they
     **do not**; otherwise **not decided** (batch seven's marks).

What follows, as proposed when it was agreed:
- **Gains**: the network plays their decks better than batch seven against their own AI. It is
  the start of the next step, their game's rules as inputs of their own, and of a batch at
  each fetch of the decks they add.
- **Not told apart or loses, where their decks learn**: what the batch teaches against our own
  networks does not carry to their AI on their decks, against what the champions showed. Why
  is read before the next step.
- **Where their decks do not learn**: the recipe does not teach these decks. Why (the new
  cards, the pilot) is read before anything else.

Agreed on 2026-12-09, beyond the gain:
- **Persons first.** Where it gains, the network is offered to their game as its AI, as it is,
  its rules unseen. Its duels against their players, millions within weeks, are its measure
  against persons.
- **Then the players' replays of those duels:**
  - played again in our engine with their digests;
  - split by player, or by upload batch where no player is told;
  - fitted into two networks imitating their players, built the same way:
    - one an opponent in training, among the pool's opponents and never the only one;
    - the other, from the other half, used only to measure: the held-out network, as
      AutoTavern's exam libraries were never trained against
      ([arXiv 2610.33845](https://arxiv.org/abs/2610.33845)).
- **Their game's rules as inputs of their own** stay a step of their own.

Told beside, without a mark:
- each network's share against their AI, in all and where our side began;
- the two lists that name a card, untrained, against their AI;
- the gain against batch seven at 3,840 updates, and its share of the last point's gain (what
  half the games give);
- the decks that gained most and least;
- the games their AI could not finish, left out;
- the hours.

## Next step

Built and tried on 2026-12-08 on the processor: two updates of eight duels from batch seven's
network, in two parts with the second going on from the first, then the measure, their AI and
the report on a few decks.

It waits for its place on the development machine's card, after the self-play tail's trial.
Before it begins, their repository is fetched again, since their decks are being updated, and
the lists are staged and checked again (`tools/rogue_duelist_decks.py stage --check`).

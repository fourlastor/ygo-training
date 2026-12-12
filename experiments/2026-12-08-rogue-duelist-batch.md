# Rogue Duelist's decks, a batch from batch seven

**Status:** COMPLETED

**Proposed:** 2026-12-04, as the first step of a network for Rogue Duelist's game: its decks
first, in plain duels, by gen 1's batch recipe from batch seven's network; the game's own rules
(relics, curses) later, as inputs of their own; their AI a yardstick only, never an opponent in
training. Its design and readings fixed below and agreed on 2026-12-08, before it runs: on the
development machine's card after the self-play tail's trial, while the distillation of every
deck runs on the CUDA machine. Agreed on 2026-12-09: before the tail's trial instead, so the
batch can be offered to that game sooner; the trial's reading is needed only by the
distillation's end.

**Last updated:** 2026-12-11 (read: it gains against their AI, and their decks learn)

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
- **At 4bd2264** (2026-12-09), fetched for the run on 2026-12-10: 216 lists, 7 of them new and
  6 changed, 1,292 cards, 510 of them in no list of the pool (1,781 copies).
  - One new list, `rd-0215`, holds a card of their game's own, which no database of the
    engine's has: the engine cannot play it.

## Design

- **The decks.** Their lists are `data/decks` of their repository at the commit fetched just
  before the run (209 at e5b5b6e; 216 at 4bd2264, the run's).
  - They are staged outside the repository under neutral names, `rd-0001` on
    (`tools/rogue_duelist_decks.py stage`), as their files' names are characters'. A list
    keeps its name from one fetch to the next.
  - The generic pilot plays them and places their cards.
  - **New decks**: every list but those that hold a card that names a card, left out as the
    pool's are (`tools/rogue_duelist_decks.py trained`). That is 207 at e5b5b6e, all but
    `rd-0032` and `rd-0083`. The list is fixed with the commit at the run's first part.
  - Nor does it train a list the engine cannot play, with a card not in its database or one
    with no script that needs one (`trained`, from 2026-12-10). At 4bd2264 that leaves out
    `rd-0215` as well: the run trains 213 of the 216.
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
      among them, and 141 at 4bd2264, the run's, without `rd-0215`.
    - Every ordered pairing of those decks is played twice, once with each side first, on
      seeds 2012 and 2013 (`tools/outside_duels.py play`). Both networks play the same
      deals: 36,992 games a network at 136 decks, 39,762 at 141.
  - *Against batch seven*, on the card:
    - Each trained deck plays batch seven's network at 64 lists drawn at random for it
      (seed 2012) from the lists the engine plays, two games each from both seats
      (`evaluate-suite`, seed 2012). At 4bd2264 that is 215 of the 216, all but `rd-0215`.
    - Batch seven plays it at the start, and the batch's network at 3,840 and 6,660
      updates: 26,496 games a point at 207 trained decks, 27,264 at the run's 213.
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

Agreed on 2026-12-11, for the batch after this one:
- **Their decks only, held from batch to batch.** This batch holds the pool's decks, as batch
  seven's recipe does, but a network for their game needs only their decks kept: the hold
  that counts is of their decks, from one batch to the next. This batch's readings are on
  their decks only, and it runs as designed.
- **The next batch**, at the next fetch of their lists, from the network offered to their
  game, this batch's or its twin's (below):
  - new decks: the lists new or changed since this batch's commit;
  - old decks: this batch's lists unchanged, held to that network, as batch seven held the
    pool's decks to its start;
  - the pool's decks and `seventy-one-champions` left out. Their cards are not their game's,
    yet they take 43% of this batch's seats, and a new deck meets one of them in 57% of its
    games, mirrors aside.
  - `experiments/commands/pool-batch.sh` always counts the seventy-one among the old decks:
    it needs a switch to leave them out.
- **Its readings**: this batch's for its new decks, and the hold: the network head to head
  against the one it starts from, frozen, on this batch's lists, with batch seven's marks. It
  has a record of its own when it is designed.
- **First, this batch's twin with their decks alone**, agreed the same day
  ([its record](2026-12-11-rogue-duelist-theirs-alone.md)): whether the pool's decks and their
  hold cost their lists anything at the same games a list. The better of the two is offered
  to their game.
- **Later**, not designed: as opponents of their lists in training, the decks their players
  bring, which the players' replays hold.

Told beside, without a mark:
- each network's share against their AI, in all and where our side began;
- the two lists that name a card, untrained, against their AI;
- the gain against batch seven at 3,840 updates, and its share of the last point's gain (what
  half the games give);
- the decks that gained most and least;
- the games their AI could not finish, left out;
- the hours.

## Results

Read on 2026-12-11 (`analysis/rogue-duelist/batch-one/report.txt`), after 17.3 hours of
updates:

1. *Against their AI*: it **gains**, +5.0 ± 0.5 points over batch seven on the 141 decks
   their game fields, on the same deals: 57.2% won against 52.2%, and 61.2% against 56.3%
   where our side began. Their AI finished every game.
2. *Their decks learn*: they **learn**, +4.2 ± 0.2 points against batch seven at 6,660
   updates, the deals paired. At 3,840 updates it was +4.1 ± 0.2, 97% of the gain.

Told beside:
- The two lists that name a card, never trained, against their AI: `rd-0032` 70.9% for batch
  seven and 77.0% for the network, `rd-0083` 19.9% and 25.5%.
- Against their AI, the decks that gained most: `rd-0086` +27.0, `rd-0109` +26.2, `rd-0103`
  +25.2; least: `rd-0045` −6.0, `rd-0062` −2.8.
- Against batch seven, most: `rd-0100` +35.9, `rd-0127` +23.4, `rd-0003` +22.7; least:
  `rd-0019` and `rd-0038` −5.5.
- Read afterwards, against November's match: of its 35 decks, the 33 their game still fields,
  in the games where both sides play them. Batch seven wins 55.5% of them against their AI as
  it plays now, where it won 62.7% in November, when their AI could not play 142 of its cards;
  the network wins 60.5%, the same +5.0 points.
- Read afterwards, beside their AI's own play: their AI against itself on the same deals
  (`tools/outside_duels.py play --itself`, the part `itself`) wins 51.6% for our side, not
  half, and 56.0% in the mirrors. Every pairing is played on the same two seeds, and a seed
  fixes the shuffle, so its tilt adds up over the decks: the side that begins wins 52.1% under
  2012 and 55.3% under 2013, and our side begins under 2013. Their AI plays a deal alike
  whichever side is ours: 22 of its games played again with the two roles swapped were each
  the same game. Against their AI's own play on the same deals, batch seven is +0.7 ± 0.9
  points and the network +5.6 ± 0.8: +2.8 ± 1.2 with the 42 decks of their game's tier 1,
  +8.0 ± 1.8 with tier 2's 39, +7.4 ± 1.5 with tier 3's 40, +5.5 ± 4.0 with tier 4's 9 and
  +1.6 ± 1.6 with the 11 it leaves untiered. A share against their AI on these deals is read
  against their AI's own, not against half; the network over batch seven was always on the
  same deals and stands.
- Each deck's mirror on 64 deals (seeds 2012 to 2075, half with each side first), the three
  players on the same deals (`analysis/rogue-duelist/batch-one/mirrors/`): their AI against
  itself 50.1%, the tilt gone with 64 seeds; batch seven 52.2%, +2.1 ± 1.1 points over their
  AI's own play; the network 59.5%, +9.4 ± 1.0 over it and +7.3 ± 0.7 over batch seven. By
  two errors the network is over their AI with 44 decks and under it with 5, and under batch
  seven with none. It trails their AI with the weakest decks: the seven tutorial decks
  (`rd-0147` to `rd-0153`, untiered), where batch seven won as little as 9.4% (`rd-0152`,
  their AI 53.1%) and the network gained most (+29.7 there) yet stays at or under their AI
  on all seven (by two errors on `rd-0149`, −15.6, and `rd-0152`, −14.1); and two of tier 1
  (`rd-0087` −9.4, `rd-0199` −14.1) and one of tier 4 (`rd-0096` −12.5).
- Read afterwards, the decks the network plays worse than their AI against the 141, 282 games
  each, the steadier reading of a deck than its mirror: under their AI by two errors with 4,
  over it with 63. Three of the four win by something other than attacking: `rd-0100`, a
  flip-control lock (Gravity Bind, Level Limit - Area B, Wall of Revealing Light, Threatening
  Roar), −21.3 ± 2.7, their AI winning 91.5% with it; `rd-0015`, damage by tributing
  (Ectoplasmer, Cannon Soldier), −21.3 ± 3.4; `rd-0035`, Exodia Necross, its pieces sent to
  the graveyard, −17.0 ± 3.1, with which their AI never wins by Exodia and the network wins 25
  of its 46 by it. The fourth, `rd-0205`, a plain beatdown deck, −7.4 ± 2.9. Of the mirrors'
  lowest, only `rd-0035` is under their AI against the 141. The other decks with a card that
  wins the duel are played better than their AI: the three that draw into Exodia, +3.1 to
  +15.6, more of their wins by Exodia (batch seven decked itself out in 58 of `rd-0103`'s 282
  games, the network in 9), and the three with Destiny Board, +2.9 to +31.6, their AI never
  winning by the Board. By the count of stall cards in a deck the network's lead holds: +4.6
  with none or one, +4.4 with six or more. How each game was won, the engine's reason, is kept
  since 8ba165dc (`analysis/rogue-duelist/batch-one/reasons/`, ten decks played again, each
  game the stored one).
- Read afterwards, how sure the network is of its lines with those three, against their AI's
  own play of them: the network's decisions traced (`tools/outside_duels.py --trace`,
  a7b97b60), their AI's recorded games played again and its decisions scored by the network
  (`analysis/rogue-duelist/batch-one/trace/`, every game the stored one). With each, one route
  gets next to no probability. With `rd-0035` it is Exodia Necross's setup, its pieces sent to
  the graveyard: 43% of their AI's picks for Painful Choice are Exodia pieces and 61% of its
  discards for Graceful Charity, where the network gives them 0.68% and 0.00% and in its own
  games picks 1% and discards none, discarding Exodia Necross instead (0.61 a game) and
  setting Contract with Exodia face-down (1.03). Their AI activates Contract with Exodia 0.78
  times a game and attacks with Exodia Necross 2.47 times, the network 0.02 and 0.05, though
  where their AI could activate it the network would at 39%. With `rd-0015` the network is the
  one on a route: it activates Ectoplasmer 4.64 times a game, at 80% where it may, tributing
  its own monsters, their AI 0.45 times, summoning and attacking instead. With `rd-0100` it
  attacks with Swarm of Scarabs and Des Lacooda less than half as often as their AI, flips
  Golem Sentry and Swarm of Scarabs about twice as often, and activates Wall of Revealing
  Light 0.45 times a game against 0.78, never where their AI does (0.0%). Answers the network
  gives under 2% are as common among their AI's decisions with decks the network plays
  better (5.2% with `rd-0103`, 11.3% with `rd-0096`; 5.7% to 12.7% with the three): what
  tells the three apart is which answers they are, those of the route their AI wins by.
- The same moves were next to zero already in batch seven, the batch's start. Their AI's games
  were scored again by batch seven and by the batch at 239, 479, 959, 1,919, 3,839 and 6,659
  updates, and batch seven's own games with the three decks were traced (every game the stored
  one).
  - In its own games batch seven picks Exodia pieces for Painful Choice 0.06 times a game (the
    batch 0.03, their AI 1.84). It activates Contract with Exodia 0.06 times (0.02; 0.78) and
    discards Exodia Necross for Graceful Charity 0.56 times (0.61; 0.01).
  - With `rd-0015` batch seven plays the batch's line: Ectoplasmer 4.50 times a game against
    4.64, and 58.2% against the 141 against 58.9%.
  - With `rd-0100` it activates Wall of Revealing Light 0.40 times a game (0.45; 0.78).
  - Where their AI makes them, batch seven gives Wall of Revealing Light 0.00% and Exodia pieces
    discarded for Graceful Charity 0.01%, as the batch does at every point of its run.
- The batch lowered one of these moves: their AI's piece picks for Painful Choice, from 6.2% in
  batch seven (median 0.1%) to 0.8% by 479 updates and 0.7% at the end. Over the same run the
  deck's wins by drawing Exodia rose from 9 to 25 of 282, a route that keeps the pieces in hand.
  The other cards their AI picks there stay at 3.7 to 4.6%.
- It moved one toward their AI: `rd-0100`'s attacks with Swarm of Scarabs and Des Lacooda, from
  2.07 times a game in batch seven's games to 3.49 (their AI 8.32), while its share rose from
  54.3% to 70.2%.
- The cards were in batch seven's pool:
  - Wall of Revealing Light in 18 of its game decks, Painful Choice in 3, Graceful Charity in 5;
  - Contract with Exodia and Exodia Necross in one, `game-0147`, which draws into Exodia;
  - no list with both Painful Choice and Exodia.
- So the batch's recipe did not make these routes improbable: they already were at its start,
  and 18,800 games a list did not find them.

The network plays their decks better than batch seven against their own AI, and better than
their AI plays them itself (+5.6 points, +9.4 in their mirrors, where batch seven is +0.7 and
+2.1), and half its updates gave nearly all of that; the tutorial decks it still plays worse
than their AI does. Which network their game is offered, this one or a twin
that trains their lists alone, is decided by
[the twin's readings](2026-12-11-rogue-duelist-theirs-alone.md): read on 2026-12-12, the
twin, ahead of this network by both, plays their decks at least as well in 57% of its hours.

## Next step

Built and tried on 2026-12-08 on the processor: two updates of eight duels from batch seven's
network, in two parts with the second going on from the first, then the measure, their AI and
the report on a few decks.

Running on the development machine's card from 2026-12-10, before the self-play tail's trial
as agreed on 2026-12-09: the run in five parts on its queue, then the measure. Their
repository was fetched again at 4bd2264 and the lists staged and checked
(`tools/rogue_duelist_decks.py stage --check`). The twelve lists new or changed at that commit
played batch seven's network against their AI at that commit first, each against each, 288
games without a failure. Their AI and the report follow on the processor.

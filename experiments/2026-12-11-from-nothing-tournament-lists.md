# A network from nothing, on the tournament lists of 2010-11

**Status:** FUTURE

**Proposed:** 2026-12-11, as the first stage of the run from nothing that gen 3 starts with
([gen 3's candidates](../docs/gen-3-candidates.md), 27): the trial on a small pool of strong
decks proposed on 2026-12-10. Its measure and its deciding reading were agreed on 2026-12-10,
the rest of its design on 2026-12-11.

**Last updated:** 2026-12-11 (agreed and built; DuelingMeta's top cuts added; the search's
reading added)

The question:
- How many duels does a network from nothing, trained by self-play on the lists of
  2010-11's official tournaments, take to pass the pilots, to reach gen 1's strength and to
  reach gen 2's, read on the pool's own lists of the same archetypes, where gen 1 and gen 2
  are at home?

## Why

- **The pilots' rules show two generations on.** Dark Hole on a lone monster is their shared
  rule: 69 of the 79 that Machina's champion of gen 2 played came with its own field empty,
  as the rule has it (25).
- **A copy of rules leaves a policy sure of its answers.** The search found four fifths of
  its gain behind answers the network gives under 5% (6).
- **The copy saves little.** ygo-agent's trainer, from nothing on our card, passed our
  Blue-Eyes pilot in its mirror after 28,000 games
  ([2026-10-10](2026-10-09-ppo-with-a-head-that-predicts.md)).
- **A network from nothing starts without a leaning.** Measured on 2026-12-10
  (`analysis/blank-bias-2026-12-10/`): five seeds' policies have a uniform choice's entropy
  to three decimals.
- **The decks teach.** A deck that cannot come back from a lost card does not punish a play
  that wastes one, and the pool's usual opponent is a game deck (26). This run trains only on
  decks built to win, each placed at an official event.
- **Gen 1 and gen 2 stay out of its training.** It plays no duel against them and is taught
  nothing by them, so that it does not become their exploiter (agreed on 2026-12-10).

## Design

- **Training decks**, agreed on 2026-12-11. They come from `analysis/meta-decks-2011/decks.json`,
  the 515 lists gathered on 2026-10-19 for [the deck variants' record](2026-10-22-deck-variants.md).
  - 284 are whole: every Main and Extra Deck card resolved, of legal size, and every card in
    the engine's database, with a script where it needs one.
  - 279 are distinct once printings are read as their cards.
  - 227 come from official events. That is 197 from 14 YCS events, 18 from WCQs and
    national championships, 3 from the World Championship, 1 from the Asian Championship
    and 8 from regionals.
  - Left out: 52 lists of local, shop and community events, and of an online event on a
    simulator. Their strength is unknown.
  - Then 18 lists that hold a card that names a card (Mind Crush in 17, Cloak and Dagger in
    one), left out as the pool's are since 2026-11-16
    ([the expanded pool](2026-11-02-expanded-pool.md)): such a question offers some four
    thousand answers, and an update that holds them took four times as long.
  - That leaves **209 lists** from the collection. Of the 227, 102 placed in a top 8 and most
    of the rest in a top 16 or 32.
  - 48 of the 227 run Xyz monsters (late 2011), which no deck of the pool does. The input
    shows an Xyz monster's materials (`Location::Overlay`).
  - Checked against their sources on 2026-12-11: 23 lists drawn at random from 19 pages, on
    all 8 sites. Each was found on its page with every card and count as the page has it,
    and its placing as stated.
  - Staged under neutral names outside the repository, `tl-NNNNN` by the record's number
    (`tools/tournament_lists.py stage`), with no player's name, and read through
    `YGO_EXTRA_DECKS`.
- **Added the same day: DuelingMeta's top cuts** (www.duelingmeta.org), agreed on 2026-12-11.
  The site keeps the top cuts of the circuit's events with each deck's list as passcodes.
  - Checked against the collection first, on the site's 27 events from April 2010 to October
    2011. 183 of the 209 lists are on the site card for card at the same event, and 11 more within 1 to 4 cards of the same player's list there.
    Fourteen come from events the site does not hold (the World and the Asian Championship,
    WCQs of South Korea and South America, a national championship, regionals), and one is an
    Orlando top 16 it lacks.
  - The collection is uneven by event. It has nothing from January to August 2010 or from
    October 2011 on, and 7 of the 32 lists of the top cut of YCS San Jose 2010, as of YCS
    Philadelphia 2010.
    Against the site's top cuts its lists hold Plant Synchro twice as often (25% against
    13%) and X-Saber (10% against 18%) and Infernity (1% against 6%) less.
  - The site's 31 events of 2010-11 played in person: the Shonen Jump Championships of Los
    Angeles, Nashville and Edison, 22 YCS events and 6 WCQs, from January 2010 to December
    2011; the 660 lists of their top cuts.
  - Through the same steps after the collection's: 650 whole, 649 the engine plays, 432
    distinct from every list before them, all official, and 404 once 28 holding Mind Crush
    are left out.
  - Fetched and staged by `tools/tournament_lists.py fetch` and `stage --duelingmeta`, each
    `tl-NNNNN` by the site's number of the deck (from 2,981; the collection's end at 515).
  - That makes **613 lists**.
  - Every list is staged with no player's name and read through `YGO_EXTRA_DECKS`. Each
    seat draws any list alike: the field of those events as played. The lists nearest the
    pool's Quickdraw Plant are 103 of the 613 (17%).
- **Network**: 7M, batch seven's shape (mean-pool, format 15), built from nothing
  (`train --init-seed`).
- **Self-play only.** Every duel is the learner against itself, both seats learned
  (`--self-play-duels` as many as `--duels`), any two lists (`--self-play-pairs all`).
  - The latest network sits in both seats, as decided on 2026-10-11 and as ygo-agent's
    trainer does.
  - Earlier checkpoints enter training only if a later one is found to lose to an earlier
    one, as a change to agree.
- **Recipe**: PPO at 1e-4 (the rate here since 2026-10-11, and ygo-agent's from nothing),
  one pass, 520 duels an update, minibatches of 512, the entropy bonus at 0.01, and the
  batches' settings for speed.
- **Two seeds**: A (2012) on the CUDA machine and B (2016) on the development machine's card.
  A ring's runs take its seed and the next three as their training seeds, so B's are clear of
  A's.
  - Each runs as a ring of four (`ring.sh`), unless the ring timing finds its learner no
    faster than a lone run.
  - A goes to 80 million duels (153,848 updates, a multiple of the ring's four), gen 1's cost
    by the count of 2026-12-10.
    It goes past that only to 256,000 updates, and only if its gain from 64,000 to 128,000
    against the first opponent not yet reached is larger than the gap left to it. It stops
    early once past gen 2's student and the champions.
  - B goes to 16,000 updates (8.3 million duels). It tells how far two runs from nothing
    differ, at the points both made.
  - The development machine's card then goes to the changes gen 3 tests from nothing, in a
    record of their own.

## Readings

The points are 500, 1,000, 2,000, and so on, doubling to 128,000 updates (0.26 to 66.6
million duels), and 153,848 (80 million). At each, the network plays its checkpoint at that
update at its first choice. The deals are fixed: the same at every point and for both seeds,
and for each pairing the same whoever plays the other seat.

1. **Where gen 1 and gen 2 are at home** (agreed on 2026-12-10): the pool's own lists of the
   archetypes the training lists play.
   - 17 decks, with how many of the 613 lists are nearest each (`tools/tournament_lists.py
     nearest`, by the Jaccard index of the Main Decks' cards). The network never trains on
     these decks.
   - The 14 agreed with the collection's 209 lists: Quickdraw Plant (103), X-Saber (92),
     Blackwing (41), Six Samurai (40), Gladiator (31), Machina (27), Agents (26), Lightsworn
     (26), Gravekeeper (23), Monarch (14), Scrap (10), Chaos (9), Zombie (6) and Macro D.D.
     (2).
   - Three more agreed on 2026-12-11 with the site's lists, by the same rule and the site's
     labels of the lists. Infernity (27, every one an Infernity list), the pool's Frog deck
     `game-0040` (8, Frog lists) and its Dragon deck `game-0232` (7, Dragon lists by both
     sources; with the 209 it had been left out as nearest by staples).
   - Not read on: pool decks the lists are nearest by staples or a shared engine rather than
     by archetype. These are Verdict (43), Tele-DAD (21), Flamvell (5), Iron Chain (5),
     `game-0447` (5), Nordic (4), and 25 more with three or fewer.
   - Every ordered pairing of the 17, mirrors too (289), 16 games each, 8 from each seat:
     4,624 games against each opponent, 272 against each champion.
   - The opponents:
     - batch seven, gen 1 (`runs/expanded-pool/batch-seven-mean/3840.pt`);
     - gen 2's student, the distillation of every deck, 37M wide
       (`runs/gen2-students-512/37m/student-mean/8192.pt`), read once it is measured;
     - gen 2's champions, each on its own deck (`runs/cluster-champions/DECK-clusters-mean/960.pt`),
       in the pairings where the other seat plays that deck;
     - the pilots, each deck's own.
2. **Beside, without a mark.**
   - Against batch seven on the training lists: each list against 8 others drawn by this
     record's seed, a game from each seat (9,808 games).
   - The network against itself at the point before, on the same deals.
3. **Beside, once: what its sureness costs** (agreed on 2026-12-11, after
   [batch seven's sureness](2026-12-11-batch-seven-sureness.md)).
   - When: at the first point where seed A has reached gen 2's champions (the mark below), or
     at its last point if it never does.
   - The deck: of the 17, the one whose champion the network's rate against is nearest half
     at that point.
   - The network search (`tools/network_search.py`, as on 2026-11-29) on the network at that
     point and on gen 2's champion of the deck. Each plays the deck against batch seven held,
     one game against each deck the champion met on its measure's deals.
   - Read for each: L, the leads judged in fresh worlds, a game; and F, the share of L behind
     answers the network gave under 5%. For `game-0104`'s champion F was 79%, at 960 updates
     and at 15,360 ([2026-11-29](2026-11-29-network-search.md)).
   - An F about the champion's says PPO makes the sureness whatever the start, and a start
     from nothing does not escape it. An F well under it says the start brought it. Told
     without a mark: one deck tells of one deck.

A rate is the network's share of the games, a draw counted as half, each pairing alike. Its
standard error is the spread of the pairings' shares about it, over the square root of their
number.

## Marks, fixed before the run

- **Reached**: the first point whose rate against the opponent is 50% or more.
- **Past**: the first point at which 50% lies two standard errors below its rate.
- The duels to a mark lie between that point and the one before.
- *The pilots*: passing them is what the copy saves at this scale.
- *Gen 1*: batch seven.
- *Gen 2*: gen 2's student, with its champions beside it, gen 2 at its best on each deck.
- *Two runs*: at each point both seeds made, A's rate against batch seven less B's, the deals
  paired. This is the spread a change from nothing must exceed.
- *Earlier checkpoints*: a point that loses to the one before by two standard errors
  (reading 2) brings earlier checkpoints as opponents to agreement.

## What it costs

- The ring timing sets its pace (`experiments/commands/ring-timing.sh`, on the CUDA machine
  once the distillation of every deck is measured).
- At the expected 0.3 to 0.4 million duels an hour for a learner, A takes 8 to 11 days and
  B about a day.
- The readings are some 20,000 games a point.
- The search's reading: some 6 hours of a card for each of its two networks, once.

## Built

- `tools/tournament_lists.py`: DuelingMeta's events fetched (`fetch`), the selection from
  both sources, the staging under neutral names (`stage`, `--duelingmeta`), the pool decks
  nearest each list (`nearest`), and the readings' suites (`suites`). A champion's suite is
  played on the deals its pairings have against the other opponents.
- `experiments/commands/from-nothing.sh`: the run (`run`, to LAST updates of the learner;
  with HOURS a part stops after so many hours, so a queue's chain of parts makes it whatever
  its pace), its measures at the points it has made (`measure`; an opponent not there yet,
  such as the student, is measured by a later part) and the report (`report`).
- `tools/from_nothing_report.py`: the rates, their standard errors and the marks; with
  `--other`, the two runs.
- Tests: `tests/test_tournament_lists.py`, `tests/test_from_nothing_report.py`.

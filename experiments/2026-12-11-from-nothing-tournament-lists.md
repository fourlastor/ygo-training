# A network from nothing, on the tournament lists of 2010-11

**Status:** FUTURE

**Proposed:** 2026-12-11, as the first stage of the run from nothing that gen 3 starts with
([gen 3's candidates](../docs/gen-3-candidates.md), 27): the trial on a small pool of strong
decks proposed on 2026-12-10. Its measure and its deciding reading were agreed on 2026-12-10,
the rest of its design on 2026-12-11.

**Last updated:** 2026-12-18 (the lists committed as staged); 2026-12-12 (agreed and built;
DuelingMeta's top cuts added; the search's reading added; past selves, confirmed marks, Elo,
drawn answers and exploiters added before the run, agreed on 2026-12-12; the search's reading on
seed B too, at 16,000, agreed on 2026-12-12 once seed B had made 4,000 updates; what follows a
costly sureness, the floor and a larger entropy bonus, agreed the same day; L by the gap to the
first choice told beside L and F, added the same day; seed A held, agreed the same day, until
[the pass lever from nothing](2026-12-12-pass-lever-from-nothing.md) and seed B's search have
read; seed A not made on this recipe, agreed on 2026-12-13 once the dials of sureness had read;
the lists neither side trained on read beside the others, agreed the same day; seed B's readings
to 16,000 recorded, and its search read, on 2026-12-14: F 81.8% against the champion's 72.3%)

**Held (agreed on 2026-12-12):** seed A does not begin until the pass lever from nothing and
seed B's network search have read: whether the chain windows with nothing to answer make a
network from nothing sure, and whether its sureness costs, are understood before the longer
runs are made. Seed B goes on to 16,000 updates and its search.

**Not made on this recipe (agreed on 2026-12-13):** both
[dials of sureness](2026-12-12-sureness-dials-from-nothing.md) made a run from seed B's start
less sure and stronger by 4,000 updates, so seed A's 16,000 updates and more are not spent on the
recipe as it stands. A long run of seed B's recipe and seed with both dials, to 16,000 updates
and read against seed B there, takes its place on the CUDA machine
([its record](2026-12-13-both-dials-long-run.md)). Seed A's seed, 2012, serves as the dials'
second seed, to 4,000 updates with and without them
([its record](2026-12-13-dials-second-seed.md); read on 2026-12-14, their gain is the recipe's).
Seed B's readings here stand as they were fixed.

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
  - 48 of the 227 run Xyz monsters (late 2011), which no deck of the pool does. The input has a
    place for an Xyz monster's materials (`Location::Overlay`), but nothing fills it: a seat is
    not shown them (found on 2026-12-22; this record said it was).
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
  - The lists themselves are committed as staged in `data/decks/tournament-lists-2011` since
    2026-12-18, the same files on both machines (`tests/test_tournament_lists.py`);
    `lists.tsv` and the sources, which name players, stay outside the repository.
- **Network**: 7M, batch seven's shape (mean-pool, format 15), built from nothing
  (`train --init-seed`).
- **Self-play, with its past selves.** Every duel is the learner against itself, both seats
  learned (`--self-play-duels` as many as `--duels`), any two lists (`--self-play-pairs
  all`), but in 104 of each update's 520 one of its past selves holds the other seat (agreed
  on 2026-12-12: in a game of hidden cards, self-play alone can go round through strategies
  rather than grow stronger).
  - Otherwise the latest network sits in both seats, as decided on 2026-10-11 and as
    ygo-agent's trainer does. Then, half of every update was still against the pilots, on
    one deck, for 960 updates. This run has no fixed opponent in training, 613 lists, and
    runs 160 times as long.
  - A past self is the learner's checkpoint every 2,000 of its updates (about a million
    duels), from 2,000 on: 76 by seed A's end, 8 by seed B's. At doublings, the newest past
    self from 64,000 to 128,000 updates would be the one at 64,000, soon beaten every time.
  - Each update's 104 duels meet one, drawn by (1 − x)², x the learner's recent share of the
    points against it (a draw half; a mean in which a result weighs a 128th less with each
    later one, from a half), so that the selves it beats fall away by themselves. A tenth of the updates
    draw alike, which keeps the old shares current and catches an old self that wins again.
    OpenAI Five gave a fifth of its games to past selves, chosen by their quality.
  - A past self draws its answers at temperature 1, each seeded by its duel and its place
    there (`held_draw_seed`): it plays as it played when it was trained, not as a fixed
    player the learner could learn to beat by rote.
  - Only the learner's own seat is learned in those duels: a tenth fewer learned decisions
    an update. The selves are the learner's kept checkpoints; a ring's four runs meet the
    same ones, each keeping its own shares in its checkpoints' description (`past_selves`).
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
    early once past gen 2's student and the champions, both marks confirmed.
  - B goes to 16,000 updates (8.3 million duels). It tells how far two runs from nothing
    differ, at the points both made.
  - The development machine's card then goes to the changes gen 3 tests from nothing, in a
    record of their own.

## Readings

The points are 500, 1,000, 2,000, and so on, doubling to 128,000 updates (0.26 to 66.6
million duels), and 153,848 (80 million). At each, the network plays its checkpoint at that
update at its first choice. The deals are fixed: the same at every point and for both seeds,
and for each pairing the same whoever plays the other seat.

Every rate is told in Elo beside its points, 400 log10(r / (1 − r)), its error by the slope
there (agreed on 2026-12-12). Points compress near the ends: five points from half are 35
Elo, five from 85% are 80. Gains compared across baselines, and their ratios, are taken in
Elo.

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
   - Against batch seven and gen 2's student on lists neither side trained on (agreed on
     2026-12-13): the 50 lists of the collection left out only as unofficial, none naming a
     card (`tools/tournament_lists.py stage-unseen`), staged outside the repository as the
     training lists are and named only for these measures. They were played from October 2010
     to July 2011, 46 at local events (35 of them at two in Japan) and 4 at an event played on
     a simulator. Each against every other, 4 games, two from each seat (9,800 games).
     - Both sides know their cards as well: 95.6% of their cards' copies are of cards the
       training lists hold, 95.7% of cards batch seven's pool holds. The pool's 17 decks read
       on hold 92.8% of cards the training lists hold, and the training lists 93.4% of cards
       the pool holds.
     - They are built as the training lists are. A list's Jaccard index (its Main and Extra
       Deck's cards) with its nearest training list is 0.65 at the median, against 0.80 for a
       training list with its nearest other; with its nearest deck of the pool, 0.40, where
       the training lists lie from the pool. So the reading tells how much of the network's
       lead on its training lists comes from having trained on those lists, not where it
       stands on decks foreign to both.
     - No set at hand is foreign to both and known as well by both. Rogue Duelist's decks,
       the boss decks of Sands of the Duel and the two decks without a card that names a card
       among the nine kept out of batch seven's pool lie far from both, but batch seven knows
       80% to 94% of their cards' copies against 28% to 51%. The 32 decks held out of gen 2's
       champions and student are not foreign to gen 1: batch seven trained on them, and the
       student began from it.
   - Against `fourteen-decks` at home, on the five of its decks the network knows (agreed on
     2026-12-13): the network of fourteen decks made by October's recipe, each deck's
     champion from its pilot's copy, the fourteen copied into one network from scratch, then
     PPO on its fourteen decks alone ([its card](../models/fourteen-decks.md)). It took some
     10.4 million duels in all, the pilots' copies included, where the network has 8.32
     million at 16,000 updates.
     - The decks: Blackwing, Lightsworn, Infernity, Gladiator Beasts and Monarchs, the five
       of its fourteen whose cards' copies the training lists hold 89.6% to 98.2% of (65.4%
       over the fourteen, none of Crystal Beasts'). All five are among the 17 read on, and
       archetypes the network trained on: their Jaccard index with its nearest training list
       is 0.33 to 0.51.
     - Every ordered pairing of the five, mirrors too (25), 128 games each, 64 from each
       seat, the network's deck against `fourteen-decks`' (3,200 games), at each point
       (`experiments/commands/from-nothing-fourteen.sh`, `eval_suites/from-nothing-fourteen.json`;
       OUT/POINT/fourteen.json, the column `fourteen` of `tools/from_nothing_report.py`).
     - Beside it, once: batch seven against `fourteen-decks` on the same deals, knowing
       every card of the five (OUT/fourteen-batch-seven.json): gen 1's broad network against
       the specialist at its home.
     - It tells how a network made for a few decks fares at home against the network from
       nothing, at about its duels.
   - The other way round, at the network's home (agreed the same day): `fourteen-decks`
     against the network and against batch seven on five of the lists the network trained
     on, one of each of the five archetypes. Each is the list, of the ten nearest
     `fourteen-decks`' deck of its archetype by the Jaccard index of their cards, whose card
     copies `fourteen-decks` trained with most.
     - The lists: tl-26403 (Blackwing), tl-26401 (Lightsworn), tl-25926 (Infernity),
       tl-00128 (Gladiator Beasts) and tl-00376 (Monarchs, with frogs). `fourteen-decks`
       trained with 76.4% to 94.7% of their copies, batch seven with 92.7% to 100%, the
       network with all.
     - The same 25 pairings, games and seats at each point
       (`eval_suites/from-nothing-fourteen-lists.json`, the lists from LISTS;
       OUT/POINT/fourteen-lists.json, the column `fourteen-lists`), and batch seven against
       `fourteen-decks` on the same deals once beside (OUT/fourteen-lists-batch-seven.json).
     - With the first, it tells whether the two homes weigh the same: what the network
       loses at the home of `fourteen-decks`, beside what it gains at its own.
   - Both told by pairing too (agreed the same day), at the last point measured: each
     pairing's share for the network and for batch seven, and by deck its share in the
     network's seat, in the other's and in both, in which the deck's own strength cancels.
     Beside each deck, the share of its card copies each network never trained with
     (`tools/card_knowledge.py`, OUT/fourteen-known.json): the network trained on the
     lists, `fourteen-decks` on its fourteen decks, batch seven on the decks of its
     clusters (`data/deck-clusters/batch-seven.json`). It tells how much the cards a network
     does not know weigh on its result: at the home of `fourteen-decks` they are all the
     network's, at the network's nearly all those of `fourteen-decks`.
   - Kept as a cheap reading of every run on the lists, the dials' and the long run's too
     (agreed the same day): a run's own measures alone, two a point of some two minutes each,
     `RUN` and `OUT` naming a run that is not a seed's. Batch seven's readings against
     `fourteen-decks` and the cards each network knows are the same for every run on the
     lists: made once (SHARED, analysis/gen-3/from-nothing/fourteen, seed B's readings of
     batch seven) and copied into each run's OUT.
   - On ground neither trained on (agreed the same day): the network against `fourteen-decks`
     on every ordered pairing of the 50 lists unseen, 4 games each (the unseen readings'
     suite; OUT/POINT/fourteen-unseen.json, the column `fourteen-unseen`), and batch seven
     against it on the same deals once (SHARED). It has no home, but it is not even in cards:
     `fourteen-decks` trained with 61.8% of their copies on average (29.1% to 87.5%), the
     network with 95.3% and batch seven with 95.7%. So it is read through the fit below.
   - The fit of the cards each side knows (agreed the same day): a deck's share in both seats
     against the share of its copies unknown to `fourteen-decks` less that unknown to the
     network, its slope pooled within the readings, each its own level, and each reading's
     share at equal cards, with the mean of the two homes'. It splits a lead into what the
     cards each side knows give and the rest: the play, and on the homes any difference in
     what each gets from its home, which this design cannot tell apart.
   - The network against itself at the point before, on the same deals.
   - The learner against each past self it met, update by update (`past_self_won` and
     `past_self_ended` in the run's metrics): a cycle shows there long before a doubling.
3. **Beside, once a seed: what its sureness costs** (agreed on 2026-12-11, after
   [batch seven's sureness](2026-12-11-batch-seven-sureness.md); on seed B too, agreed on
   2026-12-12).
   - When: on seed A, at the first point where it has reached gen 2's champions (the mark
     below), or at its last point if it never does; on seed B, at its last point, 16,000
     updates.
   - Why seed B too: at 4,000 updates it was already as sure as batch seven at the decisions
     that told where batch seven's sureness was made (the pilots' games of
     [its line's reading](2026-12-11-lineage-sureness.md), read once on 2026-12-12,
     `analysis/gen-3/from-nothing/sureness/`). Its likeliest answer had 99.9% or more at
     39.2% of them, batch seven's at 39.7%, and on the decks of the archetypes it trains on
     5.5 ± 1.3 points more often than batch seven's; some 10 points more at each doubling of
     its updates from 500. Being sure is not being wrong: whether it costs is the search's to
     tell, and on seed B it tells days after the run rather than at seed A's mark.
   - The deck: of the 17, the one whose champion the network's rate against is nearest half
     at that point, each pairing alike as the readings take them (the first in the order of
     their names at a tie).
   - The network search (`tools/network_search.py`, as on 2026-11-29) on the network at that
     point and on gen 2's champion of the deck. Each plays the deck against batch seven held,
     one game against each deck the champion met on its measure's deals. A champion's search
     is made once: where the two seeds read the same deck, they share it.
   - Read for each: L, the leads judged in fresh worlds, a game; and F, the share of L behind
     answers the network gave under 5%. For `game-0104`'s champion F was 79%, at 960 updates
     and at 15,360 ([2026-11-29](2026-11-29-network-search.md)).
   - Told beside them (added on 2026-12-12, before the search ran): L by the answer's gap
     to the first choice and by the kind of decision, which tells what a bounded score
     would reach ([gen 3's candidates](../docs/gen-3-candidates.md), 6;
     `analysis/network-search/scripts/score_cap_gaps.py`).
   - An F about the champion's says PPO makes the sureness whatever the start, and a start
     from nothing does not escape it. An F well under it says the start brought it. Told
     without a mark: one deck tells of one deck.
   - What follows (agreed on 2026-12-12): an F about the champion's, on either seed, is
     addressed in gen 3 before its recipe settles: by the floor
     ([gen 3's candidates](../docs/gen-3-candidates.md), 6), the form built, and by a
     larger entropy bonus beside it, agreed the same day. The bonus cost a champion at 0.05
     and bought nothing at 0.03 ([2026-12-03](2026-12-03-entropy-bonus.md)), but from a
     champion the copies had made sure, where it moves least what the network is sure
     against; from nothing it acts while the sureness forms. Each is an arm from nothing,
     designed once the search reads and before either runs. Well under it on both, the
     floor stays aside.
4. **Its drawn answers** (agreed on 2026-12-12). In a game of hidden cards the trained
   policy is a mixture, and its first choice another player, one that never varies.
   - When: at the points of its confirmed marks, and at 32,000, 64,000 and 128,000 updates
     and the end.
   - What: the network drawing its answers at temperature 1 against the four marked
     opponents of reading 1, on the same deals, batch seven, the student and the champions
     drawing theirs too, the pilots as they are. Each answer is seeded by its duel and its
     place among its seat's (`evaluate-suite --temperature`, `--opponent-temperature`), so
     that a game plays again the same.
   - Told beside the first choice's rates: whether any falls on the other side of half, the
     network then ranked otherwise against that opponent.
   - The first choice stays the reading: it is the player persons meet, EDOPro's seat
     playing it. A network from nothing should be flatter than batch seven, its two players
     further apart; if it plays better drawing, how releases play becomes a question.
5. **Its exploitability** (agreed on 2026-12-12). A rate against fixed opponents cannot tell a
   strong network from one that is good against them. What an exploiter finds bounds from
   below how far a network is from play no one can exploit.
   - The pairings: six ordered pairings of the 17 decks, never a deck against itself, drawn by
     this record's seed (2012) among those where batch seven, playing both decks, wins from a
     quarter to three quarters of the games with the victim's deck (its own games of reading
     1's pairings, both orders pooled), so that an exploiter has room either way (the rule of
     [2026-12-01](2026-12-01-longer-champion-exploiters.md)). Six, as there: an exploiter's
     gain stays in its pairing ([2026-11-28](2026-11-28-pairing-exploiters-breadth.md)), and
     the pairings' gains varied from 7.1 to 12.4 points against batch seven.
   - The exploiters: one for each victim and pairing, each starting as batch seven, whatever
     it exploits. An exploiter started from a network the copies made sure would explore
     little, and its victim's line would look sturdier than it is, in the very comparison
     this run is for. Each plays every duel of 60 updates of 520 against its victim, held at
     its first choice as persons meet it, in its pairing alone, at 1e-4 and training seed
     2012, its own seat alone learned from. Sixty updates found 0.60 of what 240 find
     ([2026-11-28](2026-11-28-pairing-exploiters-curve.md)).
   - Measured with batch seven beside as its start, against its victim on 4,096 deals of its
     pairing, half from each seat. An exploiter's gain is what it wins more than its start,
     deal by deal, in Elo and in points; the six pooled, each alike, are the victim's
     exploitability.
   - The victims: batch seven and gen 2's student, once, as anchors; the network at the
     points of its confirmed marks and at 32,000, 64,000 and 128,000 updates and the end,
     for each seed.
   - Told beside the anchors', without a mark: less or more by three standard errors, to
     confirm from two to three. A falling number is the nearest to evidence of play no one
     can exploit.

A rate is the network's share of the games, a draw counted as half, each pairing alike. Its
standard error is the spread of the pairings' shares about it, over the square root of their
number.

## Marks, fixed before the run

- **Reached**: the first point whose rate against the opponent is 50% or more.
- **Past**: the first point at which 50% lies two standard errors below its rate.
- **Confirmed** (agreed on 2026-12-12): a point that meets a mark on the fixed deals is
  measured again, at the same point, on a second fixed set of deals, the same for both seeds;
  the mark holds only where both meet it. Where the second deals do not, the next point that
  meets it is confirmed in its turn. Read at every doubling, a first point that passes gets
  several chances to pass by luck. Confirming at the next point would wait a doubling,
  64,000 updates after 64,000.
  - The second deals are those of the seed 5,000 above the first, so that no game of theirs
    is dealt as one of the first.
  - The early stop takes only confirmed marks.
- The duels to a mark lie between that point and the one before.
- *The pilots*: passing them is what the copy saves at this scale.
- *Gen 1*: batch seven.
- *Gen 2*: gen 2's student, with its champions beside it, gen 2 at its best on each deck.
- *Two runs*: at each point both seeds made, A's rate against batch seven less B's, the deals
  paired. This is the spread a change from nothing must exceed.
- A point that loses to the one before by two standard errors (reading 2) is told, without
  a mark: the past selves are in training from 2,000 updates on.

## Seed B to 16,000 updates (readings 1, 2, 4 and 5)

Seed B's ring made 16,000 updates, 8.32 million duels, on the development machine, measured at
each point and read on 2026-12-13 (`analysis/gen-3/from-nothing/seed-2016/report.txt`,
`exploit/report.txt`). Seed A was not made (above): nothing here is paired with a second run,
and the exploiters' anchors, to be made once on seed A's machine, were not made.

**1. Where gen 1 and gen 2 are at home.** The network's share, %:

| Point | Duels | The pilots | Batch seven | Gen 2's student | Gen 2's champions |
| --- | --- | --- | --- | --- | --- |
| 500 | 0.26M | 38.8 ± 1.3 | 21.6 ± 0.9 | 18.8 ± 0.9 | 18.2 ± 0.9 |
| 1,000 | 0.52M | 45.5 ± 1.3 | 26.6 ± 1.0 | 24.1 ± 0.9 | 23.4 ± 0.9 |
| 2,000 | 1.04M | 49.5 ± 1.3 | 31.6 ± 1.1 | 28.2 ± 1.0 | 27.8 ± 1.0 |
| 4,000 | 2.08M | 53.5 ± 1.3 | 35.2 ± 1.2 | 32.2 ± 1.0 | 31.6 ± 1.1 |
| 8,000 | 4.16M | 58.0 ± 1.3 | 40.4 ± 1.2 | 37.4 ± 1.2 | 36.5 ± 1.1 |
| 16,000 | 8.32M | 60.8 ± 1.3 | 43.4 ± 1.2 | 41.1 ± 1.2 | 39.6 ± 1.1 |

- **The pilots: reached and past at 4,000 updates**, between 1.04 and 2.08 million duels,
  confirmed on the second deals (53.7 ± 1.4).
- **Gen 1 and gen 2: no mark by 16,000.** Against batch seven the network gained 5.0, 5.0, 3.6,
  5.2 and 3.0 points a doubling. At 16,000 it stands 46 ± 9 Elo under batch seven, 63 ± 8
  under the student and 73 ± 8 under the champions.

**2. Beside, without a mark.** The network's share, %:

| Against | 500 | 4,000 | 16,000 |
| --- | --- | --- | --- |
| Batch seven, on the training lists | 29.3 | 50.1 | 61.3 ± 0.5 |
| Batch seven, on the lists unseen | 26.8 | 45.9 | 56.4 ± 0.6 |
| Gen 2's student, on the lists unseen | 24.4 | 43.9 | 53.6 ± 0.6 |
| `fourteen-decks`, at its home | 17.1 | 32.4 | 39.6 ± 2.0 |
| `fourteen-decks`, at the network's home | 34.9 | 55.4 | 67.0 ± 1.8 |
| `fourteen-decks`, on the lists unseen | 45.8 | 66.1 | 73.3 ± 0.5 |

- On lists neither side trained on, the network leads batch seven by 6.4 points, against 11.3
  on its own training lists: some two fifths of that lead come from having trained on them.
- Batch seven against `fourteen-decks` on the same deals: 48.8 ± 1.6 at its home, 57.7 ± 1.9
  at the network's, 69.7 ± 0.5 on the lists unseen.
- **The cards each side knows.** A deck's share rises 0.20 ± 0.03 points for each point more
  of its copies unknown to `fourteen-decks` than to the network (batch seven's 0.24 ± 0.03).
  At equal cards the network has 40.8 ± 2.0 at the home of `fourteen-decks`, 64.3 ± 1.8 at its
  own and 66.6 ± 1.1 on the lists unseen, the two homes 52.6 ± 1.3; batch seven 48.8, 55.1 and
  61.6, the homes 51.9 ± 1.3. The two homes weigh about alike, and at equal cards the network
  plays `fourteen-decks` as batch seven does.
- **The point before**: the network won 57.2%, 54.1%, 53.8%, 54.6% and 52.7% against the point
  before it, from 1,000 to 16,000. No point lost to the one before.

**4. Its drawn answers**, the networks against it drawing too and the pilots as they are,
beside the first choice's shares:

| Against | 4,000 | 16,000 |
| --- | --- | --- |
| The pilots | 52.1, against 53.5 | 60.3, against 60.8 |
| Batch seven | 37.5, against 35.2 | 45.1, against 43.4 |
| Gen 2's student | 35.0, against 32.2 | 43.1, against 41.1 |
| Gen 2's champions | 32.6, against 31.6 | 41.0, against 39.6 |

None falls on the other side of half. Drawing costs the network up to a point and a half
against the pilots, who do not draw, and it gains 1 to 3 points against the networks, which
draw too: drawing costs them more than it costs the network.

**5. Its exploitability**, six exploiters from batch seven against the network held, their
gains pooled:

| | 4,000 | 16,000 |
| --- | --- | --- |
| Pooled gain | +5.5 ± 0.3 points (+52 ± 3 Elo) | +5.6 ± 0.3 points (+46 ± 3 Elo) |
| The six pairings | +4.2 to +6.4 | +2.5 to +7.5 |

Not falling from 4,000 to 16,000. Without the anchors, it is not told beside them.

## Seed B's search (reading 3, read on 2026-12-14)

Seed B's network at 16,000 updates and gen 2's champion of `quickdraw-plant`, the deck whose
champion the network's rate against was nearest half (46.3%), each searched against batch seven
held on the champion's 514 deals (`analysis/gen-3/from-nothing/seed-2016/search/16000/`, the
champion's in `analysis/gen-3/from-nothing/search/`; L by the gap to the first choice in
`score-cap-gaps.txt` beside the network's):

| | Seed B at 16,000 | Gen 2's champion |
| --- | --- | --- |
| Won, plain and searched | 75.6%, 88.3% | 81.7%, 89.9% |
| L, points a game | +12.78 ± 1.01 | +7.68 ± 0.74 |
| F | 81.8% | 72.3% |
| The first choice left | 969 of 38,618 decisions searched | 679 of 35,619 |
| L where the answer taken lies more than 3 below the first choice in log chance | 80.0% | 69.7% |
| The same, more than 10 | 39.0% | 34.1% |
| L at the Main Phase's commands; at the chain windows | +9.54; +2.74 | +6.17; +1.32 |

- **F is not under the champion's but some ten points over it.** By the reading as fixed, PPO
  makes the sureness whatever the start, and a start from nothing does not escape it. One deck
  tells of one deck.
- The network leaves more than the champion, and more of it behind answers it gave under 5%. Of
  its L at the Main Phase, +3.01 lies where its first choice was a Normal Summon (+1.90 for the
  champion), and at the chain windows +1.80 where it was to pass (+0.79).
- What follows as agreed, the floor and a larger entropy bonus as arms from nothing, was not
  waited for: the [dials of sureness](2026-12-12-sureness-dials-from-nothing.md) ran from seed
  B's start beside it, and [the long run of both dials](2026-12-13-both-dials-long-run.md) is
  searched at 16,000 by the value's screen alone, beside seed B's network searched again the same
  way (changed on 2026-12-14).
- Beside the search, the screens by a value two and three turns on confirm
  [the value screen's](2026-12-12-value-screen.md) rule (read there).

## What it costs

- The ring timing sets its pace (`experiments/commands/ring-timing.sh`, on the CUDA machine
  once the distillation of every deck is measured).
- At the expected 0.3 to 0.4 million duels an hour for a learner, A takes 8 to 11 days and
  B about a day.
- The readings are some 20,000 games a point.
- A confirmation: the marked opponent's games again at its point, 4,624 (for the champions,
  all seventeen).
- The drawn answers: some 18,500 games at each of their points.
- The exploiters: about an hour of a card for each victim (six at once, 31,200 duels each,
  then twelve measures of 4,096 games), some ten hours over seed A's run.
- The past selves: a tenth fewer learned decisions an update; no checkpoint beyond those kept
  every 500 updates.
- The search's reading: some 6 to 13 hours of the development machine for each network
  searched, two a seed where the seeds read different decks. `game-0104`'s champion took
  6.1 and 10.0 on 2026-11-29; in a trial of seed B at 2,000 updates, the games played on
  from its decisions were half again as long.

## Built

- `tools/tournament_lists.py`: DuelingMeta's events fetched (`fetch`), the selection from
  both sources, the staging under neutral names (`stage`, `--duelingmeta`), the pool decks
  nearest each list (`nearest`), and the readings' suites (`suites`). A champion's suite is
  played on the deals its pairings have against the other opponents. The lists left out only
  as unofficial staged apart (`stage-unseen`) and their suite (`unseen-suite`), added on
  2026-12-13.
- `experiments/commands/from-nothing.sh`: the run (`run`, to LAST updates of the learner;
  with HOURS a part stops after so many hours, so a queue's chain of parts makes it whatever
  its pace), its measures at the points it has made with the confirmations and the drawn
  answers (`measure`; an opponent not there yet, such as the student, is measured by a later
  part), the exploiters (`exploit`; the anchors once, `ANCHORS=` on the other seed's
  machine) and the reports (`report`).
- The past selves: `ygo_training/past_selves.py`, `train --past-selves LEARNER` with
  `--past-self-duels`, `--past-self-every`, `--past-self-first`, `--past-self-uniform` and
  `--past-self-temperature`; a ring's learner checks that their checkpoints are kept.
- `evaluate-suite --temperature`: the network measured draws its answers, each seeded by its
  duel and its place (`pool.measured_draw_seed`).
- `tools/from_nothing_report.py`: the rates, their standard errors and Elo, the marks and
  their confirmation (`--to-confirm`, `--marked`), the drawn answers; with `--other`, the two
  runs.
- `tools/from_nothing_exploiters.py`: the exploiters' pairings (`draw`) and each victim's
  exploitability (`report`).
- `experiments/commands/from-nothing-search.sh`: the search's reading at a point, the deck
  chosen from the point's champion measures (`deck.txt`), then the network's search and the
  champion's (`network`, `champion`), each with its report.
- Tests: `tests/test_tournament_lists.py`, `tests/test_from_nothing_report.py`,
  `tests/test_from_nothing_exploiters.py`, `tests/test_past_selves.py`, and in
  `tests/test_pool.py` a measured network that draws.

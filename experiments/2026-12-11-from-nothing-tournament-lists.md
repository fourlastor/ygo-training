# A network from nothing, on the tournament lists of 2010-11

**Status:** FUTURE

**Proposed:** 2026-12-11, as the first stage of the run from nothing that gen 3 starts with
([gen 3's candidates](../docs/gen-3-candidates.md), 27): the trial on a small pool of strong
decks proposed on 2026-12-10. Its measure and its deciding reading were agreed on 2026-12-10,
its training decks and the decks it is read on on 2026-12-11. The rest of its design waits
for agreement.

**Last updated:** 2026-12-11 (proposed)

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
  - 102 placed in a top 8; most of the rest in a top 16 or 32.
  - 48 run Xyz monsters (late 2011), which no deck of the pool does. The input shows an Xyz
    monster's materials (`Location::Overlay`).
  - Checked against their sources on 2026-12-11: 23 lists drawn at random from 19 pages, on
    all 8 sites. Each was found on its page with every card and count as the page has it,
    and its placing as stated.
  - Staged under neutral names outside the repository, with no player's name, and read
    through `YGO_EXTRA_DECKS`.
  - Each seat draws any list alike: the field of those events as played. The lists nearest
    the pool's Quickdraw Plants are 52 of the 227 (23%).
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
- **Two seeds**: A (2012) on the CUDA machine and B (2013) on the development machine's card.
  - Each runs as a ring of four (`ring.sh`), unless the ring timing finds its learner no
    faster than a lone run.
  - A goes to 80 million duels (153,846 updates), gen 1's cost by the count of 2026-12-10.
    It goes past that only to 256,000 updates, and only if its gain from 64,000 to 128,000
    against the first opponent not yet reached is larger than the gap left to it. It stops
    early once past gen 2's student and the champions.
  - B goes to 16,000 updates (8.3 million duels). It tells how far two runs from nothing
    differ, at the points both made.
  - The development machine's card then goes to the changes gen 3 tests from nothing, in a
    record of their own.

## Readings

The points are 500, 1,000, 2,000, and so on, doubling to 128,000 updates (0.26 to 66.6
million duels), and 153,846 (80 million). At each, the network plays its checkpoint at that
update at its first choice. The deals are fixed: the same at every point and for both seeds.

1. **Where gen 1 and gen 2 are at home** (agreed on 2026-12-10): the pool's own lists of the
   14 archetypes the training lists play.
   - The decks, with how many training lists are nearest each: Quickdraw Plant (52), Six
     Samurai (23), X-Saber (21), Gravekeeper (18), Agents (15), Blackwing (14), Machina (9),
     Gladiator (7), Scrap (6), Monarch (5), Chaos (4), Zombie (3), Macro D.D. (2) and
     Lightsworn (2). That is 181 of the 227 lists. The network never trains on these decks.
   - Not read on: pool decks the lists are nearest by staples or a shared engine rather than
     by archetype. These are Verdict (13), Tele-DAD (4), Iron Chain (4), `game-0232` (4) and
     Malefic (3).
   - Every ordered pairing of the 14, mirrors too (196), with 8 deals from both seats: 3,136
     games against each opponent.
   - The opponents:
     - batch seven, gen 1 (`runs/expanded-pool/batch-seven-mean/3840.pt`);
     - gen 2's student, the distillation of every deck (`runs/gen2-students-512`, its mean
       at 8,192 updates);
     - gen 2's champions, each on its own deck (`runs/cluster-champions/DECK-clusters-mean/960.pt`),
       in the pairings where the other seat plays that deck;
     - the pilots, each deck's own.
2. **Beside, without a mark.**
   - Against batch seven on the training lists: each list against 8 others drawn by this
     record's seed, from both seats (3,632 games).
   - The network against itself at the point before, on the same deals.

A rate is the network's share of the games, a draw counted as half. Its standard error is
over the pairings, each with its games, resampled.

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

## To build once agreed

- `tools/tournament_lists.py`: the selection, the staging under neutral names, the pool
  decks nearest each list, and the readings' suites.
- `experiments/commands/from-nothing.sh`: the run, its measures at the points and the
  report, in parts for the queues.
- `tools/from_nothing_report.py`: the rates, their standard errors and the marks.
- Tests, and a smoke run on the processor.

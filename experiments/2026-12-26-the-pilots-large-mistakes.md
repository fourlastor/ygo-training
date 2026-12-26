# Do the pilots make as many large mistakes as the network?

**Status:** COMPLETED (2026-12-26: they make more, 1.84 large mistakes a game for the network's 0.72 in the
same games, and at the network's own they seldom know better)

**Asked:** 2026-12-26, once changes to how the network learns had left its large mistakes where they were.

The networks leave a search 0.6 to 0.75 decisions a game whose other answer is ten points or more better,
and the stronger ones fewer ([2026-12-25](2026-12-25-what-changes-the-play.md)). That was read among
networks alone, all taught the same way. Is it much for a player? The policies' pilots play by rules
written by hand: do they make as many, and the same ones?

What is known does not answer it. October's search of a Blackwing pilot left its answer 1.4 times a game,
0.34 to 0.38 of them ten points or more behind in worlds the choice had not seen, but it left alone the
decisions of an open chain and those facing a Set monster, and both seats were pilots
(`analysis/search/`, `analysis/search-imitation/`). On gen 3's lists the pilots win some 32 points less
than the network.

## Protocol

- **The player.** The pool's pilots of Blackwing, as improved on 24 December
  ([2026-12-24](2026-12-24-better-pilots.md)), and of X-Sabers, each with the tournament's list its theme's
  champion was searched with (`tl-00156`, `tl-00151`).
- **The games.** Those the network of every list was searched in, `taken` at 16,000 updates: the same deals
  (seed 2012), the same 613 lists opposite in the hands of the recipe's network at 32,000 updates. 200 of
  each deck's 613, by one shuffled order, or as many as there is time for.
- **The judge.** The same for both: `taken` plays on from every answer in both players' games, its value
  read two turns on, 8 and 32 worlds, the answer taken judged beside the player's own in 32 fresh ones. The
  pilot's answer stands where the network's first choice stood, beside the network's likeliest five
  (`tools/network_search.py play --pilot DECK`).

What a pilot would do next is not in it. An answer that is good only if its own plan goes on is judged by a
player that has another. So beside the count, what the pilot wins with its answers put right is told, its
own play going on between them.

## Readings, fixed before the first game was read

1. **As many?** Large mistakes a game, both decks together, less the network's own in the same games: *as
   many* within 0.1 either way, *more* or *fewer* beyond it and by two errors. Expected: more, 1.0 to 1.5 a
   game for its 0.7.
2. **What they cost:** the points the pilot wins with them put right, beside the network's some 17.
3. **Which ones:** by kind of decision, and how often the network's first choice is the better answer
   there, told without a mark.
4. **Whether a pilot knows better where the network errs,** told without a mark: at the network's own large
   mistakes, how often the pilot's answer is the search's, beside how often it is where the network is right.

## What was read

160 games, 80 with each deck: all of those begun in an hour and three quarters but one, the longest, which
had not ended.

| | the pilots | the network, in the same games | less |
|---|---|---|---|
| large mistakes a game | 1.84 | 0.72 | +1.12 ± 0.18 |
| Blackwings | 1.38 | 0.71 | +0.66 ± 0.19 |
| X-Sabers | 2.30 | 0.73 | +1.58 ± 0.30 |
| Main Phase commands | 1.23 | 0.41 | +0.83 ± 0.16 |
| chain windows | 0.54 | 0.26 | +0.28 ± 0.08 |
| Battle Phase commands | 0.06 | 0.04 | +0.02 ± 0.02 |
| games won, its own answers | 25.6% | 44.4% | -18.8 ± 4.8 |
| games won, put right | 48.1% | 63.1% | -15.0 ± 4.5 |

1. **More**, two and a half times as many, as expected. Three times as many in the Main Phase, twice at the
   chain windows.
2. Put right they win the pilots 22.5 ± 4.0 points for the network's 18.8 ± 4.0. Judged one by one they
   would be worth 53 points a game to the pilots, for the network's 17.5, which gains what is judged: a
   good answer that a pilot does not follow up is worth less in its hands than in the network's that judged
   it.
3. At 142 of the pilots' 294 large mistakes the better answer is the network's own first choice. At 174 of
   them the network gave the pilot's answer a chance under 5%.
4. **No, a pilot does not know better where the network errs.** Read on every game of the two decks that
   plays again with a pilot beside, 439 and 325 of 613. At the network's 474 large mistakes there the pilot
   answers as the network does at 52.5%, with the search's answer at 22.6% and with some other at the rest.
   At the chain windows the two err together three times in four (77% with Blackwings, 65% with X-Sabers),
   in the Main Phase at 37 and 39%. Where the network's choice stood the pilot agrees with it at 82%: 51%
   of the Main Phase's commands, 94% of the chain windows. Where it answers otherwise, 18 and 20% of the
   decisions, its answer lies 2.2 ± 0.2 and 2.5 ± 0.2 points behind.

## What it says

0.7 a game is not many beside rules written by hand with care, and is many beside what the search shows can
be played. Half of the network's large mistakes are the obvious play, which the rules make too: they are
where the usual answer is wrong for once, and neither knows it. So nothing in the pilots would mend them,
not as teachers and not as a second opinion; they were no use as opponents to a young network either
([2026-12-24](2026-12-24-early-pilots.md)).

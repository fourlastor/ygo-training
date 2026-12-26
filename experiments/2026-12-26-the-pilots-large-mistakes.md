# Do the pilots make as many large mistakes as the network?

**Status:** FUTURE (its games are being searched)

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

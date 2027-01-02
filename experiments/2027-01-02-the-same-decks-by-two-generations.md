# The same few decks, learned by both generations

**Status:** FUTURE (queued)

**Proposed and agreed:** 2027-01-02.

**Last updated:** 2027-01-02

Is gen 3 a step in quality over gen 2, or the same play with other decks? Each was read mostly where one of
them was at home: gen 3 learned the tournament lists of 2010-11, gen 2 the decks of the pool. Here gen 3's
recipe, unchanged, learns five of gen 2's decks from nothing, and meets gen 2's own champions of them.

## What is known

- **The networks of many decks.** Gen 3's second preview wins 57.2% against gen 2's student of 37M on lists
  neither trained on, and 44.3% on gen 2's own pairings ([2026-12-19](2026-12-19-recipe-to-32000.md)).
  Lists neither trained on lie nearer to gen 3's: read where both sides' training is equally near, a
  network that won 53.6% there won 47.0 ± 1.9% ([2026-12-11](2026-12-11-from-nothing-tournament-lists.md)).
  The third preview has not met gen 2's student.
- **Their mistakes.** At the large mistakes of a gen 3 network with `quickdraw-plant`, another network of
  its recipe makes the same one 75.2 ± 2.3% of the time and gen 2's champion of the deck 58.9 ± 2.6%
  ([2026-12-15](2026-12-15-past-selves-first-choice.md)).

## Protocol, fixed before it runs

The launcher is [same-decks-two-generations.sh](commands/same-decks-two-generations.sh).

**The decks:** `blackwing`, `gladiator`, `machina`, `quickdraw-plant` and `six-samurai`, strong decks of
five ways to play, each with a champion of gen 2. Five decks make 15 matchups, so a run of a few hours
gives each some 170,000 duels; gen 3's network of many decks had about 4,800 for two of its 60 kinds.

**The run:** gen 3's recipe from nothing, itself and its past selves in the other seat and no other
network: 4,000 updates of 520 duels, then 1,000 with the correction for waste, as the third preview was
made.

**Gen 2's side:** its champion of each deck, begun from gen 1's network of the whole pool and trained for
960 updates of 520 duels with that deck alone, against the pool's other decks.

**Read, in this order:**

1. *The networks of many decks.* The third preview against gen 2's student on the tournament lists, on the
   lists neither trained on and on gen 2's pairings, over two sets of deals; and the student's wasted plays
   over the 600 deals of ten tournament lists on which gen 3's networks were counted. Told, without a mark.
2. *Strength.* The run's end with each deck against each, 200 games a pairing over two sets of deals, every
   deck opposite played by gen 2's champion of it. **Stronger** from 52% on, beyond twice the error;
   **level** between 48 and 52%; else weaker. Beside it, both against gen 2's student on the same deals,
   and the run at 500, 1,000, 2,000 and 4,000 updates, which tells when it passes them.
3. *Large mistakes.* With `quickdraw-plant` and `blackwing`, the search by the agreed screen over the same
   500 deals in the run's end and in gen 2's champion, the student opposite; those of ten points or more.
   **Fewer** where the run makes a fifth fewer, beyond twice the error.
4. *The same mistakes?* At the large mistakes of each, how often the other makes the same one, beside the
   75% and the 59% above. **The same play** at 70% or more.
5. *Wasted plays* of both with the five decks over the same 600 deals, the student opposite. Told: only gen
   3's recipe has a correction for waste.

**What it says.** A step in quality: fewer large mistakes, and no weaker. The same play on other decks: as
many large mistakes, and mostly the same ones, whoever wins.

**Winning alone does not tell.** The run sees each matchup far more often than gen 2's champions did, which
learned against the whole pool, and that alone should win games. So strength is read beside the mistakes,
not for them; weaker or level in spite of it would tell plainly against the recipe.

*Expected:* 53 to 58% against gen 2's champions at the end, passing them before 4,000 updates; a tenth to a
fifth fewer large mistakes, three in five of them shared; half the waste.

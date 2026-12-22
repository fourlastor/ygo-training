# The search imitation at 16M: the same searched games, a network twice as wide

**Status:** FUTURE

**Proposed and agreed:** 2026-12-22, once [the search's leads](2026-12-22-leads-without-the-list.md)
were found to hold without the other player's list: the labels were fair, so something else kept
the corrections from new games.

**Last updated:** 2026-12-22 (designed, built and tried at tiny scale; its readings fixed before
it runs)

The question: taught the same searched games as many times, does a network twice as wide carry
more of the search's corrections to games it never saw than the 7M network did?

## Why

- **What is left to hold the corrections off.**
  [The search imitation from nothing](2026-12-21-search-imitation-from-nothing.md) taught a 7M
  network 24,849 corrections 32 times each. At the large mistakes it was taught it takes the
  search's answer first at 10.5%, the same games uncorrected at 4.0%; in new games the difference
  is a third of that, +2.22 ± 0.99 points. The trunk was not what held them off, and the leads
  stand in worlds dealt without the list. What is left is the network's room, a correction kept
  only by giving up something else at a position like it, and the games themselves: 20,000 of
  them, where the 613 lists make some 376,000 ordered pairings.
- **Room has counted where one network plays many decks, and not where it plays one.** Taught the
  same duels of gen 2's 256 champions, a student of 16M kept 0.78 of their gains and one of 37M
  0.85 ([2026-11-17](2026-11-17-champions-distilled.md)); a champion, one deck, was not told apart
  at twice the width (+0.24 ± 0.22 points, [2026-11-25](2026-11-25-wide-champions.md)). These
  students play every list.
- **It is cheap beside what it stands for.** The 16M network from nothing on gen 3's recipe is
  held, two to three days of a card
  ([2026-12-12](2026-12-12-width-and-card-rows.md)); two students taught are some 8 hours.

What it does not tell apart: the state's width and a card's identity widen together; each network
is one start; the rate and the passes are the 7M's, fitted to neither; and it reads imitation, not
PPO, where the wider network would also choose what it plays.

## Protocol

- **The games taught, unchanged.** The 20,000 searched games of the search-taught start (chunks 0
  to 19), corrected at a least lead of 2 points, in the same order 32 times, 500 an update with 20
  of the teacher's own.
- **Two students of 16M,** embedding 192 and hidden 384, 15,731,883 weights, from the initial
  weights seed 2016 gives a network of that width; everything else as the 7M students were taught:
  `searched`, half the target on the search's answer at each correction, and `replayed`, the same
  games and seat uncorrected; 1,280 updates, 3e-4 in minibatches of 256, a checkpoint every pass;
  the two at once on the CUDA machine. A card's identity stays two halves, as the 7M students',
  though gen 3 takes a row each (not told apart from it, −0.59 ± 0.75 points at 16,000): only the
  width differs.
- **The 7M students asked beside,** their checkpoints of the same passes at the same decisions, so
  that every reading is what the corrections teach at 16M less what they teach at 7M.
- **A second thousand games held out.** Chunk 98: 1,000 games of the teacher searched against
  itself as in every chunk, on deals of their own (seed 7198), taught to none. The difference of
  two pairs errs by some ± 1.4 points on the first held-out games alone (631 large mistakes, read
  between the 7M pair's own points) and by some ± 1.0 on the two together.
- **Built.** `tools/every_answer.py told --between ONE=CONTROL:OTHER=CONTROL` tells one pair's
  difference less another's, decision by decision, the error by game
  (`tests/test_every_answer_tool.py`). `experiments/commands/search-taught-start.sh` makes a branch
  begun from nothing another network with `BRANCH_NETWORK`, and tells the pairs `BETWEEN`;
  `experiments/commands/search-imitation-from-nothing.sh` asks another run's students beside its own
  with `AGAINST`; every default as before, each setting the 7M's command gives checked the same.
  `experiments/commands/search-imitation-16m.sh` gives them this design, then reads the two sets of
  new games together (`READINGS/gate/new.txt`) and the two chunks taught
  (`READINGS/gate/taught.txt`).
- **Tried at tiny scale,** beside the 7M command's own trial (six searched games, three passes, two
  of three duels an update). Both students made at 15,731,883 weights; their decisions'
  fingerprints the same at every update, each other's and the 7M students'; asked to stop at 5
  updates and launched again, both went on to 9. The first trial of that was refused: a run goes on
  only when told its checkpoint's widths, so the options are now given at every launch. The gate
  asked networks of both widths at the same decisions and told every pair and every difference of
  pairs; three games searched as a chunk of their own, with the held-out games' settings.

## Readings, fixed before it runs

1. **The mark: room, in new games.** At the large mistakes (the search's lead 10 points or more)
   of the two held-out sets together, at 32 passes: the share at which `searched`'s first choice is
   the search's answer less `replayed`'s, at 16M, less the same at 7M, the error clustered by game.
   - Over by two standard errors: **room is part of what keeps the corrections from new games.**
   - Under by two: the wider network carries fewer of them.
   - Otherwise **not told apart**, told with the most that twice the width could still add (two
     standard errors above).

   The points before 32 passes (1, 2, 4, 8 and 16) are its course, not a second way to pass.
2. **The games taught.** The same difference at the large mistakes of chunks 0 and 19 together, by
   the same marks; the 7M pair stands at +6.51 ± 0.82 points there, 1,352 mistakes.
3. **What the two say together.**
   - More in new games: room is part of the limit where one network plays every list, and the 16M
     network from nothing, held, comes back for a decision.
   - More in the games taught alone: the wider network has the lessons by heart, and the number and
     the variety of the games are the limit, which neither width nor passes answer.
   - Neither: twice the width is not what is missing at this many passes.
4. **The gate, beside.** The 7M students' own rule on the two held-out sets together: `searched`
   over `replayed` by three standard errors, with another first choice than the teacher's no more
   than 1 point more often at the decisions the search kept; told for each width. No ring runs by
   it: PPO at 16M is a decision of its own.
5. **Beside, without a mark.**
   - The chance each gives the search's answer, by the same differences (the 7M pair +2.33 ± 0.38
     points on the first held-out games), the share under 0.1%, and the sureness at the decisions
     the search kept. A softer network moves the chance without moving the choice, so it is no
     mark.
   - How well each width imitates the teacher: how often `replayed` gives another first choice than
     the teacher's at the decisions the search kept (6.32% ± 0.16 at 7M).
   - By how many of the 613 lists are like the searched seat's own (at least half the Main Deck
     shared), whether a correction carries further where much of the taught play was of decks like
     it. Looked at after the fact for the 7M pair on the first held-out games: the third of the
     mistakes with the most lists alike less the third with the fewest +0.93 ± 0.91 points of
     chance and +2.42 ± 2.65 of the first choice, not told apart; in the games taught −0.06 ± 0.75
     of chance.
   - At play, before PPO: each 16M student less the 7M student of its name on the readings'
     suites, pairing by pairing on the same deals (some ± 0.23 points, the seven suites alike).

## Cost

- The second held-out set: some 1.6 hours of the CUDA machine, as each chunk took.
- The students: the 7M's took 12.2 seconds an update, both at once, 4.8 of it the pass; a pass at
  16M costs some three times as much, so some 22 seconds an update and 8 hours.
- The gate and the measures: 26 networks asked over four sets of games where the 7M's asked 16 over
  three, then each student measured, some two hours.

# The search imitation at 16M: the same searched games, a network twice as wide

**Status:** COMPLETED

**Proposed and agreed:** 2026-12-22, once [the search's leads](2026-12-22-leads-without-the-list.md)
were found to hold without the other player's list: the labels were fair, so something else kept
the corrections from new games.

**Last updated:** 2026-12-23 (read: in new games not told apart from 7M; in the games taught the
wider network keeps more of the corrections; the 16M network from nothing ruled out the same day)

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

## Read (2026-12-23)

The second held-out thousand, the two students, the gate and their measures ran on the CUDA
machine at 47ec3d5b. The teacher asked again gave the search's first choice at every decision of
the four sets of games. The readings: `analysis/gen-3/search-taught/fresh-16m/gate/new.txt` (the
two held-out thousands together), `gate/taught.txt` (chunks 0 and 19), each set's own `told.txt`,
`gate/pass-activate.txt` and `gate/by-likeness.txt` (`scripts/by_likeness_16m.py`), and at play
`fresh-16m/students-play.txt`. The two students' checkpoints were deleted the same day, once
read; their logs and metrics stay under `runs/gen-3/search-taught/fresh-16m`.

1. **The mark: not told apart in new games.** At the 1,342 large mistakes of the two held-out
   sets, at 32 passes, `searched` takes the search's answer first more often than `replayed` by
   +1.56 ± 0.67 points at 16M and +1.42 ± 0.72 at 7M: +0.15 ± 0.91 more at 16M. The most that
   twice the width could still add is 2.0 points. From the fourth pass to the sixteenth the course
   leans the other way, no point of it told apart. The second thousand games also bring the 7M
   pair's own figure down, from +2.22 ± 0.99 on the first alone.
2. **The games taught: more at 16M.** At the 1,352 large mistakes of chunks 0 and 19, +10.65 ±
   0.94 at 16M against +6.51 ± 0.82: +4.14 ± 1.09, 3.8 standard errors, growing from the fourth
   pass on.

   | `searched` less `replayed`, the search's answer first, points | 1 pass | 2 | 4 | 8 | 16 | 32 |
   |---|---|---|---|---|---|---|
   | New games, 16M | −0.52 ± 0.55 | +0.60 ± 0.64 | +0.30 ± 0.63 | −0.30 ± 0.65 | +0.60 ± 0.65 | +1.56 ± 0.67 |
   | New games, 7M | −0.37 ± 0.53 | +0.07 ± 0.63 | +1.49 ± 0.70 | +1.27 ± 0.72 | +2.09 ± 0.69 | +1.42 ± 0.72 |
   | New games, 16M less 7M | −0.15 ± 0.81 | +0.52 ± 0.83 | −1.19 ± 0.95 | −1.56 ± 0.90 | −1.49 ± 0.93 | **+0.15 ± 0.91** |
   | Games taught, 16M | +0.52 ± 0.59 | +1.78 ± 0.61 | +3.11 ± 0.71 | +3.77 ± 0.75 | +6.51 ± 0.78 | +10.65 ± 0.94 |
   | Games taught, 7M | +1.11 ± 0.59 | +1.85 ± 0.59 | +1.41 ± 0.65 | +2.59 ± 0.65 | +3.11 ± 0.72 | +6.51 ± 0.82 |
   | Games taught, 16M less 7M | −0.59 ± 0.80 | −0.07 ± 0.81 | +1.70 ± 0.92 | +1.18 ± 0.92 | +3.40 ± 0.96 | **+4.14 ± 1.09** |

3. **What the two say together: the wider network has the lessons by heart.** By the reading
   fixed before it ran, the number and the variety of the games are the limit, which neither
   width nor passes answer. New games keep a fifth of what the corrections teach in the games
   taught at 7M and a seventh at 16M.
4. **The gate, beside: passed at neither width.** `searched` over `replayed` on the two sets
   together by 2.3 standard errors at 16M and 2.0 at 7M, of the three asked; at the decisions the
   search kept, another first choice than the teacher's +0.33 ± 0.07 and +0.38 ± 0.07 points more
   often, within the limit.
5. **Beside, without a mark.**
   - *The chance of the search's answer.* In new games +1.87 ± 0.29 points at 16M and +2.14 ±
     0.27 at 7M (−0.27 ± 0.34 more at 16M); in the games taught +9.93 ± 0.36 and +6.24 ± 0.30
     (+3.70 ± 0.35). On the first held-out thousand the search's answer is under 0.1% at 4.1% of
     the large mistakes for `searched` and 14.6% for `replayed`, at 7M 4.4% and 14.1%; the chain
     windows answered at 99.9% or more are 21.2% and 31.1%, at 7M 19.1% and 29.7%. Twice the
     width softens the distribution as much and moves the choice as little.
   - *The wider network imitates its teacher more closely.* `replayed` leaves the teacher's first
     choice at 5.85 ± 0.11% of the held-out decisions the search kept, at 7M 6.19 ± 0.11%
     (−0.33 ± 0.07).
   - *At play* the same: less its 7M twin, the seven suites alike at the first choice,
     `replayed` +0.71 ± 0.22 points and `searched` +0.79 ± 0.23; drawn, the four suites alike,
     +1.44 ± 0.38 and +1.97 ± 0.37. Both stay under the teacher, a 7M network (−1.40 ± 0.23 and
     −1.62 ± 0.23). At 16M `searched` less `replayed` is −0.21 ± 0.22 at the first choice and
     −1.55 ± 0.35 drawn, as at 7M: the corrections win no games.
   - *Decks alike carry a correction no further.* In new games, the third of the mistakes where
     the most lists are like the seat's own (56 to 109 of the 613) less the third where the
     fewest are (1 to 25): −0.41 ± 1.67 points at 16M, +1.82 ± 1.90 at 7M. A rough reading, but a
     deck with several times the taught play of decks like it is not seen to keep more of its
     corrections in new games, so that more games of the same kind are not shown to be the
     answer either.
6. **What it cost.** The held-out thousand 2.7 hours, the students 4.5 at 12.6 seconds an update,
   the gate and the measures 1.3. A pass at 16M took 5.3 seconds against 4.7 at 7M, two students
   at once, not the three times expected from the width record's probe, which was taken beside a
   ring at work.

## Conclusion

Twice the width is not seen to carry the search's corrections further into new games: it learns
the games taught better, 11 of a hundred large mistakes against 7, and new games no better, under 2
at either width, with 2 more at most. By the readings fixed before it ran the games are the limit,
not the network's room, and the 16M network from nothing is not brought back. It was ruled out the
same day ([2026-12-12](2026-12-12-width-and-card-rows.md)): at this scale its longer passes and
larger checkpoints buy nothing. What twice the width does give is a closer imitation of the
teacher, 0.7 points at play, as gen 2's wider students kept more of their champions; a student of
many champions is where a wider network would come back, then likely at 37M.

With the labels fair ([2026-12-22](2026-12-22-leads-without-the-list.md)), the trunk and the
passes read ([2026-12-21](2026-12-21-search-imitation-from-nothing.md)) and the width read here,
what is left is the games themselves: from 20,000 of them a correction is learned as that
position's answer far more than as a rule for others. Whether PPO on one deck teaches such answers
where these lessons did not is what the champions from nothing read
([2026-12-22](2026-12-22-champion-from-nothing.md), what the search still finds in them).

# Are a strong person's plays better where the network would do otherwise?

**Status:** FUTURE (written on 2026-12-28, before any play is judged)

**Proposed:** 2026-12-28. A competitive player won 29 of the 31 games they finished against the first
generation's network, and gave up four more. What they say its mistakes are, the searches mostly bear out.
Where the network errs Claude Sonnet 5.6 chooses better, but by working it out at the table, and its own
duels hold about as many large mistakes ([2026-12-28](2026-12-28-does-another-player-know-better.md)). The
player is writing rules of play over a network of gen 3: how much of what they do would a network gain by,
play by play?

## Question

At the decisions of their own games where gen 3's network would do otherwise, does their play win more than
its play? Are the plays it holds unlikely the good ones? And how much of their winning is their deck and
their hands?

## Protocol

- **The decisions.** All 35 games, the ones given up among them, played again in our engine from their
  deals. Of the 3,246 decisions of the player's where what they answered is known, those where the first
  choice of the recipe's network at 32,000 updates (`gen-3-preview-2`, the one the rules are written over)
  is another answer: 784, in all 35 games. By the chance that network gives their play: 63 under 1%, 85 of
  1 to 5%, 239 of 5 to 20%, 397 over 20%.
- **The plays.** At each, their play, the network's first choice and, beside, its likeliest answer that is
  neither, played on to the end in the same 64 fresh worlds: what the player's seat could not see dealt
  again. That network plays on at both seats, at its first choice. Then once more in 32 worlds with the
  first generation's 7M network opposite, the one they played.
- **The network in their seat.** From the player's first decision of each game, in 128 fresh worlds, the
  network at 32,000 in their seat, with their deck and opening hand, against the first generation's.
- What plays on is the network. A play that needs a plan over the next turns is worth less in its hands
  than in the player's, as it was for the pilots and for Sonnet: these readings are the least their plays
  are worth. In the games themselves the first generation's network was asked for its cards' zones, as it
  was not in training, worth 1.2 ± 0.4 points to its opponent.
- The programs and the games stay out of the repository: they are a person's games. Here are rates and
  counts.

## Readings, fixed before any play is judged

In points of winning chance, the error over the 35 games.

1. **Their play less the network's first choice**, over the 784: *better* at +1.0 or more and by two
   errors; *worse* at −1.0 or less and by two errors; else *as good*. Beside it the network's likeliest
   other answer less its first, what a play it did not choose costs. *Expected:* theirs 1 to 2 under, the
   other 4 under.
2. **By the chance the network gives their play**: under 1%, 1 to 5%, 5 to 20%, over 20%, by the same
   marks. *Expected:* the less likely, the worse; under 5%, 3 or more under.
3. **Large finds**: their play 10 points or more ahead in half of the worlds and by 3.09 errors, and 10 or
   more ahead in the other half too. *Expected:* 20 to 40, about one a game. They can be handed to the
   player as places for a rule.
4. **The network in their seat**, beside the 29 won of all 35. *Expected:* 60 to 70%: they win by some 15
   points or more what their deck and hands do not.

## What it decides

- Their plays *better*, or a large find a game or more: single plays of theirs teach the network something.
  Rules taken from them are worth distilling, and their games are asked for as they play more.
- *As good* or *worse*, with few large finds, and the network far under them in their seat: what wins their
  games is not in one play at a time but in what they do with it after. Then what is wanted of the rules is
  plans over several turns, and a network of another style is not to be had from single corrected
  decisions, theirs or a search's.
- *As good* or *worse*, and the network near them in their seat: their deck and hands won much of it, and
  the first generation's play is what they beat. Nothing is planned on their games until they have played
  gen 3.

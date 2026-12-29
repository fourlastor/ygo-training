# Are a strong person's plays better where the network would do otherwise?

**Status:** COMPLETED (read on 2026-12-28; its readings were fixed before any play was judged)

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

## What was read

779 of the 784 decisions could be judged; at the others a play could not be dealt again. Points of winning
chance, the error over the 35 games.

| at their play's chance | decisions | theirs less the first choice | the network's other less its first |
|---|---|---|---|
| under 1% | 63 | +1.0 ± 1.8 | −2.2 |
| 1 to 5% | 85 | −0.9 ± 0.9 | +0.1 |
| 5 to 20% | 237 | +0.0 ± 0.4 | −1.6 |
| over 20% | 394 | +0.4 ± 0.3 | −2.4 |
| **all** | 779 | **+0.21 ± 0.19** | −1.74 ± 0.53 (561) |

1. Their play is *as good* as the network's first choice where the two differ, at every chance the network
   gives it, where 1 to 2 points under was expected of all and 3 or more of those under 5% (−0.1 ± 0.9).
   The network's own next choice costs 1.7 points there, so theirs is no play picked at random: it is 2.1 ±
   0.6 better than that. With the first generation's network opposite it is the same, +0.22 ± 0.24.

2. That holds of the plays the network all but never makes, too: how unlikely it finds a play says nothing
   of whether a strong person's play is a good one.

3. *Large finds:* four, in three games, where 20 to 40 were expected; as clearly the other way, the
   network's first choice ahead of theirs, five.

4. *The network in their seat* wins 63.2 ± 4.6% from their first decision, as expected, where they won 29
   of 35, 83%: some 20 points more, 8 to either side by chance.

## Conclusion

What they do better is not in any one play. They differ from the network at 22 decisions a game, and at
+0.2 each those would come to some five points of the twenty, were they to add up. Each was judged with the
network playing on after it, and so a play that is the first of a plan is judged without the plan. What is
left is what single decisions cannot show: plays that are worth something only together, a line held over
turns, what one opponent's habits allow a person who has met them before; and chance, in 35 games. So the
second of the three holds: what is wanted of their rules is plans over several turns. Correcting the
network at single decisions toward theirs would teach it other plays as good as its own, not better ones.
That is another style at no cost in strength, which is worth something of its own as an opponent or a
teacher, and is not a cure for the large mistakes.

## One plan looked at whole (2026-12-29)

In a goat game of the same person's, a mirror of Goat Control, the play that recurs is Tsukuyomi over their
own Thousand-Eyes Restrict, so that it takes another monster: on five of the six turns it could be done,
for ten turns. The goat network after 8,000 updates would have opened every one of the five otherwise, and
the search finds theirs better on four, by 6 to 17 points, and worse on one, by 1. In 576 games of its own
with the three Goat Control lists the network does it on 111 of 207 such turns. On the 96 where it does
not, going on with it is worth no more than what it did (−0.6 ± 0.9 points a turn, 91 of them judged, 96
worlds each; 10 or more ahead at 5, behind at 9). So it knows the play and does not leave it too often: the
person chose a game where it was right, turn after turn.

## The same deals handed over (2026-12-29)

The person's 35 games of the older ladder were handed over to `gen-3-preview-2` in their seat at the start
of each of their own turns, the Decks in their order and gen 1 opposite, and played to the end. At first
choice it wins 23 of the 35 from the person's first turn, the person won 29. At the 17 moments where the
person held a trap the network would use (11 games), the person went on to win at 16; the network from
there wins at 11 with the trap held and at 10 with it used: one play of each on the very deal, so no
measure, but it is not the trap that parts them.

With the answers of both seats drawn, 24 plays from each turn of the 29 won games: in 9 of them there is a
turn from which the network wins fewer than half. The largest steps over one turn of the person's are from
2 of 24 to 21, from 8 to 23 and from 6 to 19. Read play by play, each is several choices that go together:
a weaker monster attacks first and draws Mirror Force before the second is Summoned, and Bottomless Trap
Hole lets the turn's first monster by for the one that matters; a revived Cyber Dragon takes the other
player's Machina Fortress as material where the network pays its hand for the same removal; Monster Reborn
takes a monster the other player cannot take back in response. They are chosen as the games the person won,
so luck flatters them.

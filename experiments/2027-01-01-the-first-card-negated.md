# Does a network throw away an effect it has once a turn?

**Status:** COMPLETED: it gives the negate to the first card it can, and that is mostly right

**Proposed and read:** 2027-01-01. In a game on the site gen 3's second preview would have negated Upstart
Goblin with Legendary Six Samurai - Shi En, whose negate can be used once a turn, with Shien's Smoke Signal
still in the other player's hand; with the true cards known it stood some 31 points worse for it
([2026-12-29](2026-12-29-a-network-that-looks-ahead-at-play.md)). No count of wasted plays sees such a
thing: no card is lost by it. This asks whether it is a habit, and what it costs.

**Last updated:** 2027-01-01

## Protocol

Gen 3's third preview in both seats of the mirror of the one list with the card (`tl-00002`), first
choices. *How often:* 480 duels, every window in which the negate was offered. *For how much:* 240 duels;
the first card of a turn that the network would negate is negated and let through, each played on to the
duel's end in 12 worlds, the cards its seat cannot see dealt again and the same for both, 288 cases in all.
Errors are over the duels. No mark was fixed: it is a first look.

## Results

**It is a habit.** The first card offered was negated in 98.0% of 608 turns, at a mean chance of 92%, and
all 51 of those offered after one let through. Smoke Signal, Giant Trunade, Gateway of the Six and the
traps always, Mystical Space Typhoon at 99%, Upstart Goblin in 7 of 7; only Royal Oppression less, 72.5%.

**It is mostly right.** To negate the first card is worth 6.7 ± 1.3 points over letting it through: 4.0 ±
1.4 in the other player's turn, 10.1 ± 2.2 in its own. Letting it through was ahead by ten points and two
errors in 3 of the 288, negating it in 31.

| the card | cases | negated less let through, points |
| --- | --- | --- |
| Mirror Force | 17 | +37.7 ± 8.8 |
| Dimensional Prison | 52 | +14.3 ± 3.3 |
| Gateway of the Six | 12 | +12.5 ± 5.5 |
| Double-Edged Sword Technique | 25 | +9.3 ± 4.6 |
| Giant Trunade | 20 | +4.2 ± 3.5 |
| Shien's Smoke Signal | 50 | +3.3 ± 1.5 |
| Six Samurai United | 25 | -1.3 ± 2.7 |
| Mystical Space Typhoon | 50 | -3.0 ± 2.1 |

## Conclusion

The first card is the right one nearly always, since what follows is not known and most of this deck's
cards are worth the negate. What there is to gain is small: a Typhoon let through, if anything. So this is
no target for the training. Two limits: after a card let through the same network plays on, and gives the
negate to the next card whatever it is; and it is one card of one deck, where Upstart Goblin came up too
seldom to be judged by itself. The position the question came from is one where the cards held decided it,
which its seat could not see: with them dealt again the two answers stood level there too.

# Does an answer pay when it is held, and not only passed once?

Status: FUTURE

## Why

A strong person's 35 games of the older ladder were asked of every generation again, at the moments a trap
against a monster (Bottomless Trap Hole, Mirror Force, Torrential Tribute, Dimensional Prison, the Solemn
cards and their like) could be used and could be passed: 141 of them. Where the person used it, 45 times,
the networks would have at 78 to 89%. Where the person held it, 96 times, they would have used it at 20 to
24%, gen 1's as much as the newest one that reads the cards. With Bottomless Trap Hole the person used 9 of
17 chances and gen 3's network after 32,000 updates would have used 17, at a chance near one: it goes on the
first monster that comes, and the person let two copies of Machina Gearframe by for Caius the Shadow Monarch.
Three of the nine plays of the networks a strong person criticised are of this kind
([2026-12-28](2026-12-28-a-strong-persons-plays.md)).

Judged one by one, the person's choices to pass where the network would use a card are worth no more and no
less (−0.2 ± 0.6 points each, 132 of them). But such a judgement plays on with the network in the person's
seat, and that network uses the card at the next chance: what is measured is one pass, not a card held. The
training may be blind to it in the same way, as an answer of a chance near one is never seen held for two
turns.

## Protocol

- **The moments.** Duels of `gen-3-preview-2` (the older recipe at 32,000 updates) against itself on lists
  drawn from the 613, at first choice. Every chain window where it uses one of twelve such cards and could
  pass, in 300 games.
- **The play-outs.** From each, both seats at first choice, to the end, in the same 24 fresh worlds, four
  ways: it is used; it is passed once; it is passed and not used again before two turns on; it is passed and
  not used before a monster stands opposite with 400 ATK more than any did, or four turns have gone.
- `analysis/gen-3/holding/hold.py` on a processor; some 60,000 plays.

## Readings, fixed before it runs

Points of winning a moment, their errors over the games they come from.

1. **Is one pass a poor measure of holding?** *Yes* where two turns, or waiting for a better monster, is 1.0
   or more ahead of passing once, by two errors. *No* where both are under 0.5. *Expected:* 0.3 and 0.5;
   yes, one chance in four.
2. **Does the network spend them on the wrong monsters?** *Yes* where, on a monster of 1,800 ATK and four
   stars or less, holding is 1.0 or more ahead of using it, by two errors. *Expected:* between −1 and +1.
3. **Is there a part to learn?** At the moments where holding is 10 points or more ahead over half of the
   worlds, what it is worth over the other half; no mark.

What follows. *Yes* to the first: a run that practises holding a card is worth designing, as neither the
training nor the search can see what it pays. *No* to both: in this network's hands an answer is worth most
at once, and what the person does with a held card lies in what they do next, not in the holding.

## Read on 2026-12-29

All 636 moments, in 239 of the 300 games, 24 worlds each. At its own moments the network would have used
the held card again within the two turns, or before the better monster, so the ways do differ: it was kept
from the card 12,940 times in the one and 17,498 in the other.

| points of winning a moment | moments | passed once | held two turns | held for a better monster |
| --- | --- | --- | --- | --- |
| every moment, less using it | 636 | −7.1 ± 0.7 | −10.5 ± 0.8 | −11.7 ± 0.8 |
| on a monster of 1,800 ATK and four stars or less | 351 | −6.0 ± 0.9 | −9.3 ± 1.1 | −9.9 ± 1.0 |
| on another monster | 230 | −9.1 ± 1.2 | −12.2 ± 1.4 | −14.4 ± 1.6 |
| every moment, less passing once | 636 | | −3.4 ± 0.4 | −4.5 ± 0.4 |

1. **No: one pass does not hide what holding pays.** Holding for longer is worse than passing once, by
   eight errors and more. The expectation, 0.3 and 0.5 ahead, had the wrong sign.
2. **No: it does not spend them on the wrong monsters**, by this mark: on the cheap ones using it at once
   is 6 to 10 points better than holding it. No card stands out the other way: Bottomless Trap Hole −7.8 ±
   1.6 for one pass, Solemn Warning −6.2 ± 1.3, Mirror Force −10.4 ± 2.1; Dust Tornado alone costs nothing
   (−0.3 ± 1.3). Gadgets, Machina Gearframe and others whose work is done at the summon are 15 moments,
   −6.4 ± 3.5.
3. **There is a small part to learn, and it is one pass.** Over half the worlds a pass is 10 points or more
   ahead at 10% of the moments, worth +6.9 there over the other half; two turns 9% and +6.2, a better
   monster 8% and +9.0. Taking the best of the three ways over half the worlds (13%), the pass keeps +4.7 ±
   1.8 and the longer holds +0.5 ± 2.0.

So no run that practises holding a card is designed. What it leaves open: both seats are the network, which
may not know what to do with a card it held, and these are the moments the network chose, not the person.

## The person's own moments

Set after the above was read, and fixed before it runs: the same four ways at the moments of the strong
person's 35 games, those where they held such a card (91) and those where they used it (45), 48 worlds
each, the same network at both seats. Dust Tornado is left out: it alone could be used at 240 more, and
holding it costs nothing.

4. **Do they pick the moments?** *Yes* where at the ones they held, holding two turns less using it is 5
   points or more above the network's −10.5, by two errors. Those where the network would have used the
   card are told apart from the rest, as the network's own moments are all of that kind. *Expected:* yes,
   three chances in four; no, for the part where the network would have used it, two in three.
5. **Does holding pay there?** *Yes* where two turns, or a better monster, is 2 points or more ahead of
   using it, by two errors. *Expected:* between −3 and +1; yes, one in six.

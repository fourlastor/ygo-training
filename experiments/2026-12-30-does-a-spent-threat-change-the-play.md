# Does a network play otherwise once a threat is known to be spent?

**Status:** COMPLETED

**Proposed:** 2026-12-30

**Completed:** 2026-12-30

**Last updated:** 2026-12-30

A person plays by elimination: has the other side spent its Heavy Storm, its Mirror Force, what can still
destroy or steal a monster, which cards did its searches show, how many cards has it in hand, and with none
there they commit more. Does a network? Nothing was trained, and no reading was fixed beforehand. How large
the change should be is not known, so this tells what a network does, not whether it is right.

## How it was asked

At its own turn's commands and battles in duels against itself, where the other Graveyard holds a Spell or
Trap, that one card is made another and the network asked again, nothing else changed: a card that was a
threat, beside harmless ones. And the other hand is made to hold none to four cards, all unseen. Asked
again unchanged, every decision came out as it was.

## What it does

Points of a chance in 100, the threat spent less a harmless card spent; errors over duels are 0.1 or less.

| | goat network, 8,000 updates | gen 3, 32,000 | gen 3 whose answers read the cards, 16,000 |
| --- | --- | --- | --- |
| Heavy Storm spent: Sets, one Set already | +1.0 | −0.2 | −0.4 |
| Mirror Force spent: attacks into Set cards | +0.5 | 0.0 | +0.1 |
| Mirror Force spent: Summons beside a monster | +1.6 | +0.1 | −0.1 |
| Torrential Tribute spent: the same | +1.4 | −0.1 | +0.2 |
| Mirror Force spent: its chance of winning | +1.9 | +1.1 | +2.0 |

The other hand empty, less three cards in it:

| | goat network, 8,000 updates | gen 3, 32,000 | gen 3 whose answers read the cards, 16,000 |
| --- | --- | --- | --- |
| its chance of winning | +19.1 ± 0.6 | +20.3 ± 0.8 | +20.6 ± 1.0 |
| Sets, one Set already | +5.9 ± 0.4 | −1.3 ± 0.7 | −2.3 ± 0.7 |
| Summons beside a monster | −0.9 ± 0.9 | −1.9 ± 0.7 | −0.3 ± 0.7 |
| attacks, no Set card there | −1.9 ± 0.6 | −3.7 ± 0.6 | −4.6 ± 0.7 |

**The networks of gen 3 see that they are better off, and play as before.** An empty hand opposite is worth
20 points to them and moves no kind of play by more than 5. A spent threat moves theirs by half a point at
most, and as often against what it should. **The goat network does play by elimination, a little:** each
threat spent moves the play it threatens the right way, by 1 to 1.6 points on some 30. Its decks are twelve
lists of four kinds, and every one holds a Heavy Storm.

**Reading each card apart is not what is missing.** The network whose answers read every card of the state,
the Graveyards' among them, reacts no more than the one whose board is a mean over some 35 cards.

## What speaks against making much of it

- One copy not yet seen lies in the other hand or Set at about one such decision in ten, by the cards left,
  and of gen 3's lists 39% held a Heavy Storm and 62% a Mirror Force at these decisions, which the network
  is not told. Little may be the right amount for one card. An empty hand is no such small matter.
- A chance of a single answer was read, not what a turn comes to.
- In its chance of winning two harmless cards lie up to 1.9 points apart, so the numbers there are of that
  order.

**What gen 3 cannot do at all.** In the view it was trained on a card of the other hand has no name once it
was shown: of 2,504 decisions not one named any. The full view does name them, and the runs with it are
under way.

## What it leaves

How much the play should change: the same positions played on with the threat still among the cards dealt
and without it. If the better play moves and the network's does not, it is a mistake with a name. Tools:
`analysis/gen-3/elimination/{spent,hands,read}.py` and their `.sh`, a minute and a half a network
(git-ignored).

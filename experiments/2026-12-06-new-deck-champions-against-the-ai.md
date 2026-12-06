# New decks' champions against Rogue Duelist's AI, both sides on decks they know

**Status:** COMPLETED

**Proposed:** 2026-12-06, the day the champions of
[Champions of new decks](2026-12-06-new-deck-champions.md) were begun: their three decks are
decks of Rogue Duelist's own computer opponents, so the AI of that game can meet each
champion on decks it was made to play, the first match in which both sides play decks they
know. Agreed the same day, its design and reading fixed below before it ran, on the
development machine. Read the same day.

**Last updated:** 2026-12-06 (read: the champions' gain carries to the AI whole; neither student keeps it)

The question:
- Does what a champion gains over batch seven on its deck, learned with batch seven in the
  other seat, carry to a player of another family on that player's own decks?

## Why

- **A champion learns against batch seven.** Every champion of the pool is trained with
  batch seven's network in the other seat and measured against it. Part of its gain could be
  that family's habits rather than its deck's play; our readings could not tell the two
  apart, the players our networks meet sharing batch seven's lineage.
- **Rogue Duelist's AI is of another family**, rules of its own from WindBot's. Batch
  seven's network wins against it what its strength against a third player foretells
  ([Another family's AI, on a yardstick](2026-12-01-outside-ai-yardstick.md)).
- **Here both sides know their decks.** In November's match the AI played its own decks
  and batch seven played decks it was never trained on. The three new decks are the AI's
  own, and each now has a champion. Batch seven, playing the first of them (`rd-0001`) against
  the AI's 35 tier-3 decks, won 47.1% ± 6.0% of 70 games, where
  it won 62.7% with all 35: one of its weakest decks there.
- **What an exploiter learns carried about half to a player of another family**, the deck's
  own pilot ([What the exploiters found](2026-11-25-exploiters-found.md)). A champion's gain
  has not been measured that way.

## Design

- **Our side**: each new deck (`rd-0001` to `rd-0003`) played at its first choice, the
  generic pilot placing its cards, by its own champion (the mean at 960 updates), by batch
  seven's network and by `37m-record` and `16m-record`.
- **The other side's decks**: Rogue Duelist's 35 tier-3 decks of November's match and its two
  tier-4 decks among the new ones, 37 decks (`rd-0001` among the 35). Their lists are kept
  outside the repository, their names being characters'.
- **Against the AI**: each of our decks against each of the 37 played by the AI through its
  bridge (`tools/outside_duels.py play`, the AI's decks given apart from ours by
  `--their-decks`), 32 deals a pairing, half with each side first, seeds 2012 to 2043. The
  AI answers by its seed alone, so each of our networks meets it on the same deals: 1,184
  games a deck and network.
- **Against batch seven**: the same decks of ours against the same 37 played by batch seven
  at its first choice (`evaluate-suite`, the lists seated by name through
  `YGO_EXTRA_DECKS`), 32 games a pairing, half with each side first, seed 2012; each network
  on the same deals.
- `experiments/commands/new-deck-champions-ai.sh` makes all of it; the match against the AI
  on the processor, the one against batch seven on the card.

## Reading

`tools/new_deck_outside.py`: a network's gain is its share of the games won less batch
seven's on the same deals, each of the AI's 37 decks alike, with its standard error over
them; the three decks pooled.

1. *The champion against the AI*: its gain over batch seven, over zero by two standard errors
   (**gains**), under zero by two (**loses**), otherwise **not told apart**.
2. *What carries*: its gain against the AI less three quarters of its gain against batch
   seven, taken deck by deck of the AI's, over zero by two standard errors (**carries**); less
   half of it, under zero by two (**does not carry**); otherwise **not told apart**. Read
   where its gain against batch seven on these decks is over zero by two.
3. *A student against the AI*, each of `37m-record` and `16m-record`: its gain less three
   quarters of the champion's, both against the AI on the same deals, over zero by two
   (**keeps it**); less half of it, under zero by two (**does not**); otherwise **not told
   apart**. Read where the first reading gains.

What follows, as proposed when it was agreed:
- Where it carries, a champion learns its deck's play and not batch seven's habits, and its
  gain measured against batch seven speaks for other players too.
- Where it does not carry, part of a champion's gain is particular to batch seven's family:
  our readings overstate what champions gain against other players, and a measure against a
  player of another family goes beside them where it can.
- Otherwise not decided on three decks.

Told beside, without a mark: each network's share against the AI and against batch seven,
deck by deck, beside November's 62.7%; the games the AI could not finish, left out.

## Results (read on 2026-12-06)

Each network's gain over batch seven on the same deals, against the AI and against batch
seven on the same decks of the AI's, each of the AI's 37 decks alike
(`analysis/new-deck-champions/against-the-ai/report.txt`; the students against batch seven
from the same measures). Every game against the AI finished. In points:

| Deck | Champion, against the AI | Champion, against batch seven | `37m-record`, against the AI | `16m-record`, against the AI |
|---|---|---|---|---|
| `rd-0001` | +11.3 ± 1.9 | +11.1 ± 1.9 | +2.3 ± 1.2 | +2.4 ± 1.6 |
| `rd-0002` | +7.8 ± 1.1 | +7.1 ± 1.0 | +3.2 ± 1.1 | +0.7 ± 0.9 |
| `rd-0003` | +34.2 ± 2.2 | +30.0 ± 2.3 | −1.9 ± 1.5 | +8.5 ± 2.3 |
| The three pooled | +17.8 ± 1.0 | +16.0 ± 1.0 | +1.2 ± 0.7 | +3.9 ± 1.0 |

1. *The champion against the AI*: **gains**, +17.8 ± 1.0 points over batch seven.
2. *What carries*: **carries**. On these decks the champions gain +16.0 ± 1.0 points against
   batch seven, over zero by two standard errors, so the reading holds.
   - Their gain against the AI less three quarters of that is +5.7 ± 1.0, and less half of it
     +9.7 ± 0.9.
   - On every deck they gain as much against the AI as against batch seven, or more.
3. *A student against the AI*: **does not**, for both.
   - `37m-record` gains +1.2 ± 0.7 points. Less three quarters of the champions' gain that is
     −12.1 ± 0.8, and less half of it −7.7 ± 0.7.
   - `16m-record` gains +3.9 ± 1.0: −9.4 ± 0.9 and −5.0 ± 0.9.

Told beside, without a mark: each network's share of the games won, each of the AI's decks
alike.

| Deck | Against | Batch seven | Champion | `37m-record` | `16m-record` |
|---|---|---|---|---|---|
| `rd-0001` | the AI | 55.2% | 66.6% | 57.5% | 57.7% |
| | batch seven | 47.0% | 58.0% | 47.8% | 48.1% |
| `rd-0002` | the AI | 84.5% | 92.2% | 87.7% | 85.1% |
| | batch seven | 76.0% | 83.1% | 76.3% | 75.5% |
| `rd-0003` | the AI | 36.6% | 70.8% | 34.6% | 45.1% |
| | batch seven | 32.9% | 62.9% | 35.6% | 39.5% |

- **Every network wins more against the AI than against batch seven, with every deck.**
  Batch seven with `rd-0001` won 55.2% against the AI here. In November's match it won
  47.1% ± 6.0% of 70 games with that deck, and 62.7% with all 35 decks.
- **Against batch seven the students gain as little as against the AI:** +1.2 ± 0.8 points
  (`37m-record`) and +2.4 ± 0.8 (`16m-record`). On the pool's decks they gained +1.5 and +2.5
  ([Champions of new decks](2026-12-06-new-deck-champions.md)).

## Conclusion

**Carries, and whole.** The three champions gain as much against a player of another family,
on that player's own decks, as against batch seven: +17.8 points against +16.0.
- As proposed when it was agreed: a champion learns its deck's play, not batch seven's
  habits, and its gain measured against batch seven speaks for other players too.
- Neither student keeps the champions' gain against the AI, as neither kept it against batch
  seven. A deck brought in needs its own champion against other players too.

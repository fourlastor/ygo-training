# Another family's AI, on a yardstick

**Status:** FUTURE

**Proposed:** 2026-12-01, and agreed the same day before it ran, its readings fixed with it.

**Last updated:** 2026-12-01 (proposed and agreed)

The question: does batch seven's network win as much against a duel AI of another family as
its strength against a third player foretells?

## Why

- Batch seven's network, at its first choice, won 62.7 ± 1.0% of 2,450 duels against the CPU
  opponent of Rogue Duelist on that game's 35 strongest decks, cards of 2004 and 2005, and won
  with 31 of the 35 (measured on 2026-11-28 by `tools/outside_duels.py`). That AI scores every
  answer by rules of its own, from WindBot's, and is of no family of our networks.
- That rate alone does not say how much of the network's strength carried to the other
  family: the AI's strength is on no scale of ours.
- What an exploiter of a pairing learns carries almost whole to other players of our
  networks' family, and about half to the deck's own pilot, a player of another
  ([What the exploiters found](2026-11-25-exploiters-found.md)).
- The network had played 92% of the copies of those decks' cards. On 2026-12-01, across the
  35 decks, its rate fell some 1.2 ± 0.65 points with each copy of a card it never played.

## Design

- **The decks**: the 35 decks of the earlier match, every ordered pairing, each twice with
  the seats swapped, on the seeds 2012 and 2013, as that match was played.
- **The players**:
  - batch seven's network (`runs/expanded-pool/batch-seven-mean/3840.pt`) at its first
    choice, the policies' generic pilot placing its cards, as before;
  - Rogue Duelist's AI, through its EDOPro bridge, as before;
  - the policies' generic pilot, the third player, against whom both are measured.
- **The matches**, 2,450 games each:
  - the network against the AI, the match of 2026-11-28, kept;
  - the pilot against the AI;
  - the network against the pilot.
- **The model**: a game's result is logistic in our side's player less the other's, our
  side's deck less the other's, and the first seat; and a gap where the network meets the AI.
  It is fitted on the games of all three matches. The gap is how much more, in the logit, the
  network wins against the AI than the players' and decks' strengths foretell. Its standard
  error comes from the 35 decks drawn again 2,000 times, each game weighed by how often both of
  its decks are drawn.
- A card the network never played hurts it alike against the pilot and the AI, so the cards
  do not enter the gap.

## Readings (fixed before it runs)

- **Less than its strength**: the gap under zero by two standard errors. The network wins
  less against the other family's AI than its strength foretells: part of it does not carry.
- **More than its strength**: the gap over zero by two standard errors.
- **As its strength**: neither.

Told beside, without a mark: each match's share; the three players' strengths and the first
seat's; the network's share against the AI beside the one foretold; the gap in Elo.

The model holds where strengths add. Where the AI beats the pilot by a style the network does
not share, or the reverse, the gap holds that too: a reading of more or less can be of the
pilot against the AI, not of the network alone.

## Where and when

On the development machine, after [Distillation on the teachers' duels](2026-12-01-teacher-driven-distillation.md),
on the processor and giving way to other work there: two matches of 2,450 duels, some ten to
twenty minutes each.

Made by `tools/outside_duels.py` (`play --against pilot`, where the other side is the pilots
in place of the outside AI; `yardstick`), tested in `tests/test_outside_duels.py`.

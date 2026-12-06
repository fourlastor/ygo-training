# Champions of new decks, against the 256 students

**Status:** COMPLETED

**Proposed:** 2026-12-06, as a fairer yardstick of what a network brings to a deck it was
never trained on than batch seven alone: a champion trained from batch seven on such a deck,
against the students of the 256 champions
([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md),
its section on the students from the record), on decks every card of which a deck of the 256
teachers holds, so that cards never seen are not part of the answer. Agreed the same day, its
design and reading fixed below before it ran, on the development machine. Read the same day.

**Last updated:** 2026-12-06 (read: neither student keeps a new deck's champion's gain; its
champions are also set against Rogue Duelist's AI on that game's own decks:
[New decks' champions against Rogue Duelist's AI](2026-12-06-new-deck-champions-against-the-ai.md))

The question:
- On a deck no network was trained on, made only of cards the 256 champions played, how much
  of its own champion's gain over batch seven does a student of those champions already
  have?

## Why

- **A champion gains on any deck.** Batch seven trained on every deck of the pool, and a
  champion of 960 updates from it still gains on its own deck: the 256 teachers +6.11 ± 0.03
  points pooled, 3.1 points their deviation from deck to deck. That a new deck's champion
  beats batch seven says little of the new deck by itself.
- **The students are the fairer yardstick.** On the decks they were taught, the students
  from the 256 champions' record keep most of the champions' gains: `37m-record` 0.85 and
  `16m-record` 0.78. On the pool's other decks, not taught, both gain about half a point over
  batch seven (+0.51 ± 0.18 and +0.47 ± 0.19); those decks' champions were not measured
  beside them.
- **What carries to a new deck is not known.**
  - In networks of 13 to 22 decks, training on a deck was worth 18.8 points over holding it
    out ([Thirty-one decks](2026-10-18-thirty-one-decks.md)), but a deck held out there was a
    whole archetype, mostly of cards never trained on.
  - A list of Blackwing never seen, nine or twelve of its forty copies cards never trained
    on, was played at the rate of the list trained on
    ([Darker Than Black](2026-10-19-darker-than-black.md)).
  - In the expanded pool the decks added to training gained some nine points against the
    frozen network (+9.2 ± 0.2, +8.7 ± 0.1; [The expanded pool](2026-11-02-expanded-pool.md)),
    but those decks brought cards of their own too.
- **The decks to come are new lists of known cards**: persons' decks on the site
  ([Games against persons](2026-11-27-series-against-persons.md)), and decks put together for
  a game from a pool of some four thousand cards. Whether each needs a champion of its own,
  or a student of many champions plays it already, is what this measures.

## Design

- **The decks.** Three of the decks of the computer opponents of Rogue Duelist (a browser
  game; its lists public, github.com/Thronior/ygo-rogue-duelist, `data/decks` at 1ee0ce2),
  each of them a deck whose every card of the Main and Extra Decks is in a deck of the 256
  teachers, by the card or a printing of it. Their file names there are characters' names:
  here they are `rd-0001` to `rd-0003`, their lists kept outside the repository and seated
  from the folder `YGO_EXTRA_DECKS` names (`ygo_training/environment.py`).
  - `rd-0001`, a deck that stalls and burns, life points gained feeding it (Fire Princess,
    Solemn Wishes, Gravity Bind): 40 copies, 25 cards.
  - `rd-0002`, a control deck of the 2005 format's cards with a Pyramid Turtle engine: 40
    copies and 11 in the Extra Deck, 40 cards.
  - `rd-0003`, an Exodia deck: 40 copies, 24 cards.
  - How often the teachers played those cards: the median card of each is in 8, 4 and 3 of
    the teachers' decks, and 11 of 40, 20 of 51 and 21 of 40 copies are of cards one or two
    of them hold (the five pieces of Exodia among those of `rd-0003`).
  - Each is placed in the cluster of the pool's deck that shares most of its Main Deck
    (`game-0266`, `game-0088` and `exodia`, 35%, 35% and 25%: clusters 13, 4 and 1), which
    sets only the weight of its mirror among its opponents.
- **The champions.** The pool champions' recipe, unchanged
  (`experiments/commands/cluster-champions.sh`, `HELD=1`): from batch seven's network at
  1e-4, 960 updates of 520 duels, batch seven at its first choice in the other seat and only
  the deck's own seat learned from; the other seat's decks every deck of the pool not held
  out, the deck itself among them, each cluster alike; seed 2012. The champion is the mean of
  its last six checkpoints, 60 updates apart, at 960. Each deck's opponents are drawn and its
  suite made with that deck alone added to the pool: no new deck meets another.
- **The measure.** Each deck's suite as the 256 teachers' were (`tools/deck_clusters.py
  suite`): 16 games against each deck of the pool met, the mirror among them, and 64 against
  each of the 32 held out, batch seven at its first choice in the other seat. Four networks,
  each at its first choice, on the same deals: batch seven itself, the champion,
  `37m-record` and `16m-record` (each the mean at 4,096 updates read on 2026-12-05).
  `experiments/commands/new-deck-champions.sh` makes all of it.

## Reading

Read as the 256 students were (`tools/deck_clusters.py new-decks-report`, with the
distillation's functions): a network's gain on a deck is its share of the games won against
the decks met less batch seven's on the same deals, each cluster alike, with its standard
error over the opponents; the three decks pooled.

1. *The student on a new deck*, each of `37m-record` and `16m-record`, by the distillation's
   marks: its gain keeps three quarters or more of the champions' gains by two standard
   errors (**keeps it**), half or less by two (**does not**), otherwise **not told apart**.

What follows, as proposed when it was agreed:
- Where `37m-record` keeps it, a student of many champions plays a new deck of cards it was
  taught about as well as that deck's own champion: a deck brought in, a person's or one made
  for a game, is seated with the pool's student, and needs no champion of its own while its
  cards are the pool's.
- Where it does not, what a champion adds is the deck's own play more than its cards': a deck
  brought in is played well once it is trained on, by a champion of its own and a
  distillation.
- Otherwise three decks do not decide it, and more decks of the same kind are the step left.

Told beside, without a mark:
- each deck alone: the champion's gain and each student's, and the share it keeps;
- the champions' gains on the new decks beside the 256 teachers' on their own (their mean,
  their deviation and how many of them each new deck's champion's gain exceeds), as a sign of
  whether batch seven plays a new deck of known cards further from what a champion reaches
  than it plays the pool's;
- the students' gains on the new decks beside their gains on the rest of the pool.

## Results (read on 2026-12-06)

Each network's gain over batch seven on each deck's deals, the decks met each cluster alike,
and its share of the champion's gain (`analysis/new-deck-champions/report.txt`), in points:

| Deck | Champion at 960 | `37m-record` | Its share | `16m-record` | Its share |
|---|---|---|---|---|---|
| `rd-0001` | +9.0 ± 0.7 | +1.4 ± 0.5 | 0.15 | +2.2 ± 0.5 | 0.24 |
| `rd-0002` | +7.6 ± 0.5 | +2.2 ± 0.5 | 0.28 | +0.6 ± 0.5 | 0.08 |
| `rd-0003` | +26.0 ± 0.7 | +1.1 ± 0.6 | 0.04 | +4.8 ± 0.6 | 0.19 |
| The three pooled | +14.2 ± 0.4 | +1.5 ± 0.3 | 0.11 | +2.5 ± 0.3 | 0.18 |

1. *The student on a new deck*: **does not**, for both.
   - `37m-record` keeps 0.11 of the champions' gains. Its gain less three quarters of theirs
     is −9.1 ± 0.3 points, and less half of theirs −5.6 ± 0.3.
   - `16m-record` keeps 0.18: −8.1 ± 0.3 and −4.6 ± 0.3.
   - On every deck each keeps under a third.

Told beside, without a mark:
- **The champions gain more on the new decks than the 256 teachers did on their own.** The
  teachers gained +6.1 points on average, with a deviation of 3.1. `rd-0001`'s champion gains
  more than 88% of them, `rd-0002`'s more than 75%, and `rd-0003`'s more than every one.
  Batch seven plays a new deck of known cards further from what a champion reaches than it
  plays the pool's, the Exodia deck most of all.
- **The students gain more on the new decks than on the pool's decks they were not taught.**
  On those they gained +0.51 ± 0.18 and +0.47 ± 0.19 (read on 2026-12-05); here +1.5 and
  +2.5. That is little beside what each deck's own champion finds.
- **No order between the two students is read.** The smaller gains more on `rd-0001` and
  `rd-0003`, the larger on `rd-0002`; no mark was set between them.

## Conclusion

**Does not, for both students.** A student of the 256 champions keeps a tenth to a fifth of a
new deck's champion's gain. On the decks it was taught it keeps 0.85 (`37m-record`) and 0.78
(`16m-record`). What a champion adds is the deck's own play more than its cards'.
- As proposed when it was agreed: a deck brought in, a person's or one made for a game, is
  played well once it is trained on, by a champion of its own and a distillation. A student
  of many champions does not play it as its own champion does, though every card of it was
  taught.
- **Next step.** The same champions are read against Rogue Duelist's AI, on that game's own
  decks ([New decks' champions against Rogue Duelist's AI](2026-12-06-new-deck-champions-against-the-ai.md)).

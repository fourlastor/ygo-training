# The curve of the new decks' champions

**Status:** COMPLETED

**Proposed:** 2026-12-06, once the 256 champions' students were read on decks they were not
taught: how fast a champion learns a deck no network was trained on, from the checkpoints at
320 and 640 updates the three champions of
[Champions of new decks](2026-12-06-new-deck-champions.md) kept when they were made. Agreed
the same day, its design and reading fixed below before it ran, on the development machine.
Read the same day.

**Last updated:** 2026-12-06 (read: 0.85 of a new deck's champion's gain is there by 320 updates, sooner than the pool's champions'; agreed: a champion made only for a test may stop at 320)

The question:
- How much of a new deck's champion's gain over batch seven is there at a third and at two
  thirds of its 960 updates, and is a new deck of known cards learned on the curve the pool's
  decks are?

## Why

- **What a champion adds is its own deck's play.** On a deck they were not taught, a new list
  or the pool's own, the 256 champions' students keep a tenth to a fifth of that deck's own
  champion's gain; on the decks they were taught they keep some four fifths. The champions'
  gain carries to opponents no network met and to another family's AI
  (`docs/gen-3-candidates.md`, 13). How fast that play is learned is not known for a new deck.
- **The pool's decks have a curve.** The sixteen champions of 2026-11-18, each single
  checkpoint on its deck's suite, reached 0.45, 0.64 and 0.83 of their gain at 960 updates by
  120, 240 and 480
  ([Champions distilled](2026-11-17-champions-distilled.md), its section on how short a
  champion can be). The new decks' champions gained more than the pool's champions on their
  own decks (+14.2 points against +6.1 on average), on decks batch seven never played.
- **It is the baseline of a further question.** A champion started from a student, gaining
  sooner than one from batch seven, would be a sign that the decks a network was taught make
  it learn another deck faster, though it does not play that deck better. That champion is
  read against this curve; nothing of it is designed.
- **It costs no training.** The three champions kept their checkpoints at 320, 640 and 960
  updates beside the six their mean is made of.

## Design

- **The networks.** Each new deck's champion (`rd-0001` to `rd-0003`) at its single
  checkpoints of 320, 640 and 960 updates (`runs/new-deck-champions/DECK-clusters`, versions
  83119, 83439 and 83759), beside its mean of the last six checkpoints at 960, the champion as
  made, measured before.
- **The measure.** Each checkpoint on its deck's suite against batch seven at its first choice,
  on the deals its mean, batch seven and the students were measured on: 16 games against each
  deck of the pool met and 64 against each of the 32 held out, seed 2012.
  `experiments/commands/new-deck-curve.sh` makes it, one deck at a time with that deck's
  checkpoints (`new-deck-champions.sh`'s part for the students), into
  `analysis/new-deck-champions/curve` beside links to the measures made before: nine measures
  of 4 to 8 minutes each, three at a time.

## Reading

Told without a mark, as the pool's champions' lengths were: by itself it decides nothing.
- The curve: each point's gain over batch seven, each cluster alike, the three decks pooled,
  and its share of the single checkpoint's at 960; what the mean adds
  (`tools/deck_clusters.py lengths-report`).
- Each point's share of the gain of the champion as made, paired deal by deal, with its gain
  less three quarters and less half of the champion's (`new-decks-report`, the distillation's
  figures).
- Beside: the pool's sixteen champions' curve; the students' gains on these decks (+1.5 and
  +2.5 points) beside the champion's at 320; each deck alone.

What follows, as proposed when it was agreed:
- The curve is the baseline against which a champion started from a student is read, if one
  is made.
- Where a new deck's champion holds most of its gain by 320 updates, a shorter champion for a
  deck brought in is weighed on these figures, as the pool's champions' length was weighed on
  theirs.

## Results (read on 2026-12-06)

Each checkpoint's gain over batch seven on its deck's deals, the decks met each cluster
alike, and its share of the gain of the champion as made, the mean at 960
(`analysis/new-deck-champions/curve/report.txt` and `lengths.txt`), in points:

| Deck | 320 updates | 640 updates | 960 updates | The mean at 960 |
|---|---|---|---|---|
| `rd-0001` | +6.6 ± 0.6 (0.73) | +8.1 ± 0.6 (0.89) | +9.0 ± 0.6 (1.00) | +9.0 ± 0.7 |
| `rd-0002` | +6.0 ± 0.5 (0.79) | +6.6 ± 0.5 (0.87) | +7.5 ± 0.5 (0.99) | +7.6 ± 0.5 |
| `rd-0003` | +23.5 ± 0.7 (0.90) | +25.5 ± 0.7 (0.98) | +26.2 ± 0.7 (1.01) | +26.0 ± 0.7 |
| The three pooled | +12.0 ± 0.4 (0.85) | +13.4 ± 0.4 (0.94) | +14.2 ± 0.4 (1.00) | +14.2 ± 0.4 |

- Paired deal by deal against the champion as made, the checkpoint at 320 updates is
  +1.4 ± 0.3 points over three quarters of its gain and +4.9 ± 0.3 over half; at 640,
  +2.8 ± 0.2 and +6.3 ± 0.3.
- The single checkpoints' curve: 0.84 of the gain at 960 by 320 updates, 0.94 by 640. The
  checkpoint at 960 adds +2.2 ± 0.5 points to that at 320 and +0.8 ± 0.5 to that at 640
  (errors as if measured apart, which overstates them). The mean adds nothing over the single
  checkpoint at 960.

Told beside:
- **Sooner than the pool's champions.** The pool's sixteen reached 0.64 of their gain by 240
  updates and 0.83 by 480, of +5.9 points; they were made before a champion's other seat was
  held to batch seven, a change not told apart from it. The new decks' champions reach 0.84
  by 320, of a gain more than twice as large.
- **The students beside the curve.** On these decks `37m-record` gains +1.5 points and
  `16m-record` +2.5: an eighth and a fifth of what each deck's champion has at 320 updates.

## Conclusion

**Most of it early.** A new deck's champion has 0.85 of its gain at a third of its length, 0.94
at two thirds, every deck at least 0.73 at a third. What batch seven lacks on a deck of known
cards is learned sooner than what the pool's champions add to theirs. 320 updates are 166,400
of the deck's duels.
- As proposed when it was agreed: a shorter champion for a deck brought in is weighed on these
  figures. One of 320 updates would hold some 0.85 of the gain at a third of the updates.
- The curve is the baseline against which a champion started from a student is read, if one
  is made (`docs/gen-3-candidates.md`, 13).
- Agreed the same day: a champion made only for a test's reading, and not kept for further work,
  may stop at 320 updates; the champions that teach, or are released, keep 960. A pool deck's
  champion holds less of its gain by then (the pool's sixteen, some 0.7 between 240 and 480), so
  such a test compares its arms at the same length, or counts what the rest would add.


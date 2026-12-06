# The curve of the new decks' champions

**Status:** FUTURE

**Proposed:** 2026-12-06, once the 256 champions' students were read on decks they were not
taught: how fast a champion learns a deck no network was trained on, from the checkpoints at
320 and 640 updates the three champions of
[Champions of new decks](2026-12-06-new-deck-champions.md) kept when they were made. Agreed
the same day, its design and reading fixed below before it runs, on the development machine.

**Last updated:** 2026-12-06 (agreed)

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

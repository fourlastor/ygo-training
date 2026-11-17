# The seventy-one's copy twice as wide

**Status:** COMPLETED (read on 2026-11-16; given a record of its own on 2026-11-17)

**Proposed:** 2026-11-14

**Activated:** 2026-11-14, beside [The expanded pool](2026-11-02-expanded-pool.md),
whose record held it until 2026-11-17. **The design and readings were fixed before
anything was built.**

**Last updated:** 2026-11-17 (moved here word for word from the expanded pool's record,
which held it until then)

## The seventy-one's copy twice as wide (design and readings fixed on 2026-11-14, before anything was built)

The board as its cards is not made from scratch
([The board as its cards from scratch](2026-11-12-fourteen-tokens.md)), but the copy's
width and rate ([The copy's width and rate](2026-11-12-copy-width-rate.md)) leave another reason to make the seventy-one so. At twenty updates a deck, twice
the width and a third of the rate from halfway each fitted the teachers' answers better
and played the teachers better; whether the gains last to a copy's end, and whether the
two add up, was not measured. It was agreed on 2026-11-14 to make the seventy-one's copy
with both, in full, and to go on to PPO only where it is stronger than
`seventy-one-champions`' copy (`taught`). The fourteen decks would not tell: there
today's width fits each deck as well as twice the width does at seventy-one, 95.20% of
the teachers' answers at ten to twenty updates a deck against 95.30%.

- **The copy**, `wide`: one network of the seventy-one decks from scratch, made from
  their recordings as `taught` was: seed 2012, the same recorded games in the same
  order, 11,360 updates of 520 duels, 160 a deck, 260 in the mirrors with both seats
  imitated and 260 against the thirteen decks' pilots, in minibatches of 256 with no
  duels in flight, every game seen once and its result at four of its positions; a
  checkpoint every 142 updates. Two changes, the copy's width and rate:
  - twice as wide, a card's identity 192 wide and a decision 384;
  - at 3e-4 to its 5,680th update, halfway, and at 1e-4 after it, from the same state
    and on the same games.
- **Where and when**: on the CUDA machine's queue at high priority after batch seven,
  before the pins move, since a copy from recordings stops at the first game that plays
  again with another digest. `taught` took 35.3 hours there, 11.2 seconds an update, 6.4
  of them learning. The width's cost alone on that card is not known: by reckoning some
  36 to 44 hours, and the measure some 2.
- **Measured** at its last checkpoint, after 11,360 updates:
  - head to head against `taught`'s last checkpoint on the pairings of
    `seventy-one-champions`' checks (every ordered pairing of the seventy-one, 4 games
    each), each game played once with each copy in the learner's seat: 20,164 deals;
  - each copy as those checks measured `taught` before PPO: head to head against each
    teacher in its mirror on 128 deals from both seats, and against `all71` on the
    checks' pairings, the two copies played now on the same deals;
  - head to head against each teacher in its mirror on every deal of its suite, 2,048
    from both seats, beside `taught`'s on the same deals (measured on 2026-10-30, 46.9%);
  - the share of the teachers' answers at the decisions imitated, each deck alike, update
    by update against `taught`'s on the same games: over the first half, where only the
    width differs, over the second, and over the last twenty updates a deck.

Reading, with the marks of batch six's head to head and of the fourteen decks made from
scratch:

1. *The wide copy*: `wide` against `taught` head to head is **stronger** when it wins at
   least 51% of the deals by two standard errors, **weaker** when at most 49% by two,
   otherwise **not decided**.

What follows was agreed on 2026-11-14. PPO goes on from `wide` only where it is
**stronger**, after the fixes held for the experiment's end, its design fixed when the
copy is read. Otherwise the route from scratch is dropped.

Told beside it, without a mark: the checks against `taught`'s deal by deal, the mirrors
and the pairings against `all71`; the teachers head to head, deal by deal against
`taught`'s; the fit over each half and at the end, whether each change's gain lasts; the
seconds an update and the hours.

## The seventy-one's copy twice as wide: results (read on 2026-11-16)

The copy ran on the CUDA machine from 2026-11-14 22:57 at `77765b6d`: 11,360 updates in
42.6 hours, 13.5 seconds an update against `taught`'s 11.2 (35.3 hours), its rate falling
to 1e-4 at its 5,680th update as designed, on the same games. Its measure ended at 18:41
on 2026-11-16 (`analysis/seventy-one-wide/report.txt` on the CUDA machine).

1. *The wide copy*: **not decided**. `wide` wins 51.3% ± 0.2% of the 20,164 deals head to
   head against `taught` (51.29% ± 0.17%): over even by some eight standard errors, but
   0.05 points short of the mark of 51% by two.

Told beside it:

- The checks, deal by deal against `taught`'s: against each teacher in its mirror,
  `wide` 48.2% and `taught` 47.1%, +1.1 ± 0.3 points; against `all71` on the checks'
  pairings, 47.4% and 45.7%, +1.7 ± 0.3.
- Against each teacher in its mirror on every deal of its suite, 145,408 deals: `wide`
  48.5% ± 0.1%, `taught` 46.9% ± 0.1%, +1.6 ± 0.1 points deal by deal.
- The teachers' answers, update by update against `taught`'s on the same games: over the
  first half, where only the width differs, 95.78% against 95.24% (+0.54 points); over
  the second, after the rate fell, 97.16% against 96.22% (+0.94); over the last twenty
  updates a deck, 97.25% against 96.30% (+0.94). Both gains last to the copy's end; with
  no copy of the width alone over the second half, what each change adds there is not
  told apart.

By what was agreed on 2026-11-14, PPO goes on from `wide` only where it is stronger: the
route from scratch is dropped. Twice the width and a third of the rate from halfway make
a copy of the seventy-one that plays its teachers 1.6 points better and `taught` 1.3, for
a fifth more time an update.

## Closed (2026-11-17)

Not decided: the copy twice as wide, with a third of the rate from halfway, won 51.3% ± 0.2% of the deals against `seventy-one-champions`' copy, 0.05 points short of the mark, so PPO was not made from it and the route from scratch was dropped, as agreed; it plays its teachers 1.6 ± 0.1 points better, for a fifth more time an update. Closed on 2026-11-17, when the experiments made beside the expanded pool were given records of their own.

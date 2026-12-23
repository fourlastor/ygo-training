# A student eight times as wide, from the 256 champions' record

**Status:** COMPLETED

**Proposed:** 2026-12-05, once the students from the 256 champions' record were read
([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md),
its section on them), as a way to find where the student's width stops paying. Agreed the same
day, its design and reading fixed below before it runs, on the CUDA machine.

**Last updated:** 2026-12-08 (read: keeps more, +0.21 ± 0.02 points over `37m-record`, 0.89
of the champions' gains against 0.85; a probe of where imitation stops paying, not a width to
ship, as agreed on 2026-12-07; agreed after the reading: the student of every deck at `37m`;
closed)

The question:
- On the 256 champions' record, does a student eight times as wide as batch seven's network
  keep more of the champions' gains than `37m-record`, four times as wide?

## Why

- **Width has paid at every step tried.**
  - At 128 decks, 16,640 duels a deck: the network of batch seven's width kept 0.69 of the
    gains and the one twice as wide 0.84.
  - At 256 decks, 8,320 duels a deck: twice as wide 0.78 and four times 0.85, from the same
    record.
- **It pays less each time.** The share of the gains a student misses fell by about half from
  the first width to twice it at 128 decks (0.31 to 0.16), and by about a third from twice to
  four times at 256 (0.22 to 0.15). The two scales had different duels a deck, so this does
  not place a ceiling.
- **The number of decks does not seem to be what binds.** At the same duels a deck, the
  student twice as wide kept as much of 256 teachers' gains as of 128's (0.81 each,
  +0.02 ± 0.04 points paired by deal). Width may pay by what a student learns from each duel
  rather than by how many decks it holds.
- **Width has been cheap here.** Beside each other on one card, `37m-record` took some 31
  seconds an update and `16m-record` some 28: the duels take most of an update.
- **The answer sets the width of the student of every deck**, taught from a record (agreed on
  2026-12-05). With some 514 decks and 4,096 updates, each deck would have 4,160 duels.

## Design

- **The student, `95m`.** Batch seven's network eight times as wide: a card's identity 768
  wide and a decision 1,536, 94,529,835 weights. It is made by `tools/widen_checkpoint.py`
  under seed 2012, as `37m-record`'s start was.
  - Checked on the development machine's card, on 200 of the record's deals with every seat
    at its first choice: 199 games played as batch seven plays them, and the scores of their
    34,890 decisions within 7.3e-4 of batch seven's.
  - The other game parted from batch seven's at a near tie: batch seven's two best answers
    there scored 3e-5 apart.
  - On the CUDA machine, the network made there is checked against this one's weights
    (`experiments/commands/teachers-256.sh`, `95m`).
- **Its distillation is `37m-record`'s.** Taught from the same record of the 256 champions'
  duels, on the same deals. Seed 2012, 520 duels an update, 4,096 updates, 8,320 duels a deck;
  distillation alone at 1e-4, minibatches of 512, one pass. It has the card to itself, where
  the two record students shared it.
- **Measured as the others were**, at 2,048 and 4,096 updates. The measure is on the 256
  decks' suites against batch seven's network at its first choice, and on a deck of each
  cluster of the rest, its duels in two groups.

## Reading

At 4,096 updates:

1. *The student*, by the marks of the champions' distillation: the 256 decks pooled, it keeps
   three quarters or more of the champions' gains by two standard errors (**keeps it**), half
   or less by two (**does not**), otherwise not told apart. The rest of the pool is no more
   than half a point under the start by two (**holds**), half a point under or more by two
   (**slides**), otherwise not told apart.
2. *The width*: `95m` against `37m-record` on the same deals, paired deck by deck. It **keeps
   more** where the share of the gains it keeps is higher by two standard errors, **keeps
   less** where lower by two, otherwise **not told apart**. The rest of the pool is compared
   the same way.

What follows, as proposed when it was agreed:
- Where it keeps more, width still pays at this length, and the student of every deck is
  made at least this wide.
- Otherwise, some 0.85 of the gains is what this length gives the width that pays. The
  student of every deck is then made four times as wide, and more duels a deck are the lever
  left.

Told beside, without a mark:
- both readings at 2,048 updates, and `95m` at 2,048 against `37m-record` at 4,096;
- the share each of the three students from the record misses;
- `95m`'s seconds an update and hours, alone on the card.

## Read on 2026-12-08

`95m` made its 4,096 updates alone on the CUDA machine's card in 56.2 hours of updates, some 49
seconds an update. It was measured as `16m-record` and `37m-record` were, its duels in two
groups, on the same deals; the start and the champions are the same games for all three. The
champions' gain is +6.11 ± 0.03 points, the 256 decks pooled.

- **Reading 1: keeps it.** +0.83 ± 0.02 points over three quarters of the champions' gain and
  +2.36 ± 0.02 over half, 0.89 of the gains, 0.85 to 0.91 by cluster. The rest of the pool
  **holds**, +0.16 ± 0.18 points over its start.
- **Reading 2, the width: keeps more.** `95m` is +0.21 ± 0.02 points over `37m-record`, 0.89 of
  the gains against 0.85 (+0.035 ± 0.004). On the rest of the pool, not told apart
  (−0.35 ± 0.18).
- Told beside:
  - At 2,048 updates `95m` keeps it (0.84 of the gains, +0.53 ± 0.02 over three quarters), the
    rest +0.21 ± 0.18 (holds). The width is +0.21 ± 0.02 points over `37m-record` at 2,048
    (+0.034 ± 0.004); on the rest −0.22 ± 0.17.
  - `95m` at 2,048 updates against `37m-record` at 4,096: −0.09 ± 0.03 points
    (−0.014 ± 0.004). Half the distillation at eight times batch seven's width keeps less than
    the whole of it at four times. On the rest −0.30 ± 0.18.
  - The share of the gains each student from the record misses at 4,096 updates: `16m-record`
    0.22, `37m-record` 0.15, `95m` 0.11. The second widening took off a quarter of what was
    missed, where the first took off a third, with 2.6 times the weights where the first had
    2.3.
  - `95m` against `16m-record`: +0.66 ± 0.03 points (+0.107 ± 0.004).
  - `16m-record` and `37m-record` shared the card, some 28 and 31 seconds an update; `95m` had it
    alone, so the three give no clean ratio of cost.

## Conclusion

Width still pays at 8,320 duels a deck, by less at each step: +0.44 points from `16m-record` to
`37m-record`, +0.21 from `37m-record` to `95m`. What a student keeps by imitation at this
length does not stop at 0.85; it is above 0.89.

What the design set to follow, the student of every deck made at least this wide, was
superseded before the reading. On 2026-12-07 it was agreed that `95m` is a probe of where
imitation stops paying, not a width to ship. A game that seats a network ships it with
everything else in a few hundred megabytes, and `95m`'s network alone is 378 MB in 32-bit
floats. The student of every deck was then to be made at a width between `16m` and `37m`,
chosen with the size a game can ship. Agreed on 2026-12-08, after the reading: `37m`. The step
past it gives a fifth of a point for a much longer training.

Its rest of the pool, 0.35 points under `37m-record`'s and not told apart, is the one reading
that went the other way. It rests on sixteen decks.

From 2026-12-23 the CUDA machine keeps `95m`'s checkpoints after 2,048 and 4,096 updates and its
means alone: those between, which nothing read, were deleted.

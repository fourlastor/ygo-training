# A student eight times as wide, from the 256 champions' record

**Status:** FUTURE

**Proposed:** 2026-12-05, once the students from the 256 champions' record were read
([Champions distilled on-policy into the pool's network](2026-11-17-champions-distilled.md),
its section on them), as a way to find where the student's width stops paying. Agreed the same
day, its design and reading fixed below before it runs, on the CUDA machine.

**Last updated:** 2026-12-05 (agreed; on the CUDA machine's queue ahead of its lots of
champions)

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

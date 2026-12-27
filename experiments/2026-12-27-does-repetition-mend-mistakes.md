# Does meeting the same two lists again and again mend a network's large mistakes?

**Status:** FUTURE (design and readings fixed on 2026-12-27, before either part is made)

**Proposed:** 2026-12-27, after [specialists of whole pairings](2026-12-26-specialists-of-two-themes.md)
did not pay where [December's exploiters](2026-12-26-what-exploiters-carry.md) had.

The one training so far that cut the large mistakes well past what its strength foretells is the
exploiter's: one list against one other, 240 updates, 0.77 to 0.44 a game, 0.21 ± 0.05 fewer at even
standings. A specialist of a whole kind against another, some 1,200 to 4,100 pairs of lists, made none
fewer there. What differed between them is how often a pair of lists comes back: some 125,000 duels of the
one pair for 30 to 100 of each. But the decks, the start and the network opposite differed too, so
repetition itself is not told apart yet.

Gen 1 holds a cleaner comparison. [Its network of Blackwing alone](2026-10-14-more-decks.md) played half
its duels in the mirror against itself, some 540,000 of them with one list on both sides, and its network
of thirteen decks as many duels in all and some 5,900 of that mirror. Head to head in the mirror the first
won 70.9%; outside it the two were four or five points apart. It rose from 30.5% to 57.1% in its first 120
updates, some 34,000 duels of the mirror, to 70.1% at 720, and no further. Their large mistakes were never
counted: the search that counts them came in December.

## Protocol

- **1. The large mistakes of the mirror.** `decks-01` after 120, 720 and 1,920 updates of its PPO and
  `decks-13` after 1,920, each folded for the Blackwing mirror, play 400 games of it with `decks-13`
  opposite, on the same deals, and are searched as every network of gen 3 was. Nothing is trained. Both
  sides learned as they played themselves, as a champion does and an exploiter does not.

- **2. A champion that meets few lists** (`narrow`). The Blackwing list `tl-00156` against one list of each
  of the 26 kinds of five lists or more, the one in its kind's middle, and itself for its own kind; each
  alike, 4,000 updates from the network of every list, both seats learned from, everything else the plain
  theme champion's. Some 80,000 duels a pair, over twice what brought most of the mirror's rise, where the
  plain champion has some 27,000 pairs and 80 duels of each. Measured and searched as the plain champion
  was, and both of them searched on 832 games against the 26 lists, 16 a list on the deals of each of two
  seeds.

- `experiments/commands/repetition.sh`, `tools/narrow_pairings.py`. The first part on the development
  machine and the second on the CUDA machine.

## Readings, fixed before either is made

1. **The mirror, narrow beside broad:** `decks-01`'s large mistakes a game at 1,920 updates less
   `decks-13`'s, at `decks-13`'s standings, as the first wins far more and a duel further won has less to
   lose. *Repetition mends them* at 0.10 or more fewer and by two errors; *it does not* at less than 0.05
   fewer; between them, *perhaps*. Its counts at 120 and 720 beside them, without a mark: whether what it
   mends comes as early as its strength did. Expected: 0.15 fewer; two chances in three that it mends them.

2. **The narrow champion against the lists it met:** its large mistakes a game less the plain champion's at
   4,000, on the same 832 games and at even standings. The marks are the first reading's. Expected: 0.10
   fewer; two chances in five that it mends them, as 26 lists share one network that one pair had alone.

3. **Against all the lists, 587 of 613 never met:** the same on the plain champion's own search. *It
   carries* where half or more of the second reading's is left, *it does not* at a fifth or less. An
   exploiter whose opponent's list was changed within its kind kept two thirds of its points. Read only
   where the second is not *it does not*.

4. **Strength,** without a mark: the points of `tl-00156` against the lists met, against the others, and of
   the other Blackwing lists, which it never held, less the plain champion's.

Where the second and the third come out, a deck's champion would meet few lists, and what is asked next is
how many of its own and of the others' it can hold before the gain is gone. Where the first says no,
repetition between two learners is not what mended the exploiters, and the second is read with that in mind
but made all the same, as it is the one that meets the field. One seed each: a reading at a mark's edge
asks for another.

## Results so far (2026-12-27)

**1. The mirror alone.** 400 games of the Blackwing mirror each. The network of thirteen decks makes 0.80
large mistakes a game, the one of the mirror alone after 1,920 updates 0.42, and 0.49 at the other's
standings: 0.31 ± 0.07 fewer. *Repetition mends them*, by three times the mark and twice what was expected.
Its strength came first and its mistakes went later:

| Mirror duels so far | Wins against the thirteen decks' | Large mistakes a game | At even standings, less the thirteen decks' |
| --- | --- | --- | --- |
| 34,000 (120 updates) | 57.1% | 0.81 | -0.02 ± 0.06 |
| 200,000 (720) | 70.1% | 0.48 | -0.26 ± 0.07 |
| 540,000 (1,920) | 70.9% | 0.42 | -0.31 ± 0.07 |

After 34,000 duels it had won most of what it would and erred as before; the mistakes went somewhere
between there and 200,000, while the points rose by 13 more. Written before the second part is read: its
champion meets each pair some 80,000 times, between the two, so that a *no* at 4,000 updates may be one of
length, and 8,000 updates would make it 160,000.

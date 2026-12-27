# Specialists of two themes: what do 240 updates on one pairing gain beside a champion of them all?

**Status:** COMPLETED (read on 2026-12-27: it does not pay)

**Proposed:** 2026-12-26, after the second reading of
[what an exploiter carries](2026-12-26-what-exploiters-carry.md).

A deck's champion meets every other deck at once and gains slowly. December's exploiters, of one list
against one, gained 15 points in 240 updates, and nine tenths of it held against a network they had never
met; but two thirds or less of it held with other lists of the same kinds, and none with both changed.
Trained on whole kinds a specialist has to learn the pairing and not the lists. If it still gains fast, a
deck could be taught by specialists of its pairings, distilled into one network; if it gains no faster than
a champion does, that route is closed, however well one list learns to beat another.

## Protocol

- **Six specialists of the Blackwings** (kind 3, 44 lists), one for each of the six largest other kinds:
  X-Sabers (kind 1, 93 lists), plants with Tengu (2, 69), Six Samurai (4, 40), Debris Dragon with Ryko (5,
  34), Gladiator Beasts (6, 31) and Infernity (7, 29). The kinds are half of the tournament lists together.

- **Each trained** from the network of every list at 16,000 updates, which the [theme
  champion](2026-12-24-theme-champion.md) began from too: any Blackwing list against any list of its one
  kind, each pair alike, 520 duels an update, 480 updates; that same network in the other seat of every
  duel at its first choice, and only the specialist's seat learned from, as December's exploiters were
  made. Everything else is the recipe's. Six at a time on one card.

- **Measured** after 60, 240 and 480 updates on the champion's own suite and deals: 32 Blackwing lists,
  eight of them met by neither, against all 613, two games each, the recipe's network at 32,000 opposite,
  which no specialist met. So each is read in its pairing and in every other beside its start and beside
  the champion at 4,000 and 8,000.

- **Searched** at 240 and 480 updates, on the games of the champion's own search against its kind
  (`tl-00156`, 296 games for the six): the same deals on which the start and the champion at 4,000 and
  8,000 were searched.

- `experiments/commands/theme-specialists.sh`, `tools/theme_specialists_report.py`; on the development
  machine.

What they stand beside, on these six kinds:

| | X-Sabers | Plants | Samurai | Debris | Gladiators | Infernity | Mean | Large mistakes a game |
|---|---|---|---|---|---|---|---|---|
| The start wins | 48.0 | 45.0 | 39.5 | 49.5 | 59.0 | 54.0 | | 0.682 |
| The champion at 4,000 | +5.8 | +5.3 | +5.4 | +4.3 | +5.4 | +1.7 | +4.6 | 0.544 |
| The champion at 8,000 | +7.6 | +7.1 | +6.6 | +6.7 | +7.0 | +3.2 | +6.4 | 0.470 |

## Readings, fixed before any is made

1. **The gain in the pairing at 240 updates**, the mean of the six. The 26 kinds of five lists or more at
   240 updates each would take some 6,200 updates, somewhat less than the champion's 8,000, and distilling
   champions kept about four fifths of what they had gained. *It pays* at 8.0 points or more and ahead of
   the champion's 6.4 by two errors, over the pairings; *it does not* under 6.4; between them, *perhaps*.
   At 60 updates and at 480 it is told without a mark: at 60 the 26 cost what 1,560 updates of the champion
   do, which had gained some 2.7 points here by then.

2. **On lists it never met:** the gain with the eight new Blackwing lists beside the one with the 24 it
   learned, without a mark. The other seat's lists were all met, as the champion met them.

3. **Large mistakes a game at 240 updates**, less the champion's 0.470 at 8,000 on the same deals. *They
   err less* at 0.10 or more under and by two errors, *they do not* at less than 0.05 under, *perhaps*
   between them: then both are searched on the deals of seed 7012 too. The same at 480, told.

4. **What they lose elsewhere:** the points against the lists of every other kind less the start's, without
   a mark; December's exploiters lost 5.7 there after 240 updates.

Where the first reading pays, how specialists would be chosen and distilled is designed next, and nothing
more is trained before that is agreed. Where it does not, specialists of whole pairings are not a way to a
deck's champion; a chosen pairing or two for a champion's worst opponents stays open. One seed: a reading
at the edge of a mark asks for a second.

**Expected:** some 2 points at 60 updates, 5 at 240 and 7 at 480; one chance in three that it pays. About
as many large mistakes as the champion at 4,000, and one chance in five that they are fewer than at 8,000.
Some 3 points lost elsewhere.

## What came of it

Points gained in the pairing, the errors over the six pairings:

| | X-Sabers | Plants | Samurai | Debris | Gladiators | Infernity | Mean | Large mistakes a game |
|---|---|---|---|---|---|---|---|---|
| Specialists at 60 | +0.2 | +1.8 | +3.0 | +0.2 | +2.8 | +0.4 | +1.4 ± 0.5 | |
| Specialists at 240 | +5.7 | +3.4 | +3.9 | +4.7 | +5.4 | +2.4 | +4.2 ± 0.5 | 0.524 |
| Specialists at 480 | +5.5 | +4.2 | +8.2 | +5.0 | +7.9 | +6.2 | +6.2 ± 0.7 | 0.527 |
| The champion at 4,000 | +5.8 | +5.3 | +5.4 | +4.3 | +5.4 | +1.7 | +4.6 | 0.544 |
| The champion at 8,000 | +7.6 | +7.1 | +6.6 | +6.7 | +7.0 | +3.2 | +6.4 | 0.470 |

1. **It does not pay.** 4.2 ± 0.5 points at 240 updates, under the mark of 6.4 and 2.1 ± 0.4 behind the
   champion at 8,000. Twenty-six kinds at 240 updates each would take some 6,200 updates to gain what the
   one champion gains in 4,000, before a student loses its share. At 60 updates they gain 1.4 ± 0.5, where
   the champion had some 2.7 for the same bill; at 480 they gain 6.2 ± 0.7, the champion's 8,000, for one
   and a half times its updates.

2. **They learn the kinds and not the lists:** +3.4 points at 240 updates with the eight Blackwing lists
   they never met, +4.5 with those they did; +6.3 and +6.1 at 480.

3. **They do not err less.** 0.524 large mistakes a game at 240 updates, 0.054 ± 0.055 more than the
   champion at 8,000 on the same 296 deals, and 0.527 at 480. At even standings, the start's, they make
   0.05 ± 0.07 fewer than the start at 240 and 0.01 ± 0.07 fewer at 480; the practice in pairs with chain
   windows makes 0.23 ± 0.06 fewer there on the same deals.

4. **What they lose elsewhere:** 0.8 ± 0.2, 1.2 ± 0.5 and 2.1 ± 0.7 points at 60, 240 and 480 updates, less
   than December's 5.7.

December's exploiters gained 15 points in the same 240 updates with one list on each side, and made fewer
large mistakes at even standings too. With whole kinds on both sides, some 1,200 to 4,100 pairs of lists,
both are gone but for what a champion gains as well. So what made them fast was meeting the same two lists
again and again, not a single opposing style: a pairing of kinds is nearly as wide to learn as the field
is. The gain of a narrow pairing is real play, but it is bought list by list, and does not come cheaper by
the kind.

## Conclusion

Specialists of whole pairings are not a way to a deck's champion: one champion against every list learns
the same for less. No further kinds are trained this way and no distilling of them is designed. Open, and
not queued: a chosen pairing or two for a champion's worst opponents. One seed a pairing; the reading is
four errors from its mark.

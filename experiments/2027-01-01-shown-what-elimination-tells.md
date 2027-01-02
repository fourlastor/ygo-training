# Does a network play better when it is shown what elimination tells?

**Status:** COMPLETED: it does not pay, shown to a network that never trained with it or from its first
update; the view is taken out again

**Proposed:** 2027-01-01. The full view keeps a card of the other player's for as long as the seat can tell
it apart: one added to the hand in the open, until a card leaves that hand unseen. A player goes on from
there by elimination. A card Set among the Spells and Traps was no monster, so the monster shown is still
in the hand; and where all the hand was known, the one Set now is known too. The look-ahead already deals
its worlds so (`crates/ygo-env/src/recall.rs`); the network is shown none of it. This asks whether it plays
better for being shown.

**Last updated:** 2027-01-02

## Why it matters

The input of the final gen 3 is fixed when its first run starts. What it is not shown then, no champion
made from it is shown either.

## How often there is anything to tell

Over duels of the third preview against itself on ten tournament lists, a share of its decisions (errors
over duels):

| at | share of decisions |
| --- | ---: |
| a card in the other hand named by the full view | 13.5 ± 1.1% |
| one more in the hand named by elimination | 7.1 ± 0.8% |
| a Set card named by elimination | 2.0 ± 0.3% |
| a Set card that *may* be one the seat was shown, which neither names | 6.2 ± 0.7% |

It lies very unevenly: in one of the ten lists, tl-00103, elimination tells something at 35% of the
decisions, in the other nine at 0 to 9%.

## Shown to a network that never trained with it: nothing gained

The third preview played 1,620 deals three times over, once as it is and once with either seat shown those
cards. It went another way in 30.2% of the duels, and won 0.34 ± 0.23 points less often. That does not
settle the question. In its training a card named in a hand was forgotten once another left that hand
unseen, so it has never met one that stays known, and need not know what to make of it.

## Protocol

The newest design from nothing again, `muon+reading+full`, with that one change: its seats, its past
selves' among them, are shown the cards that follow for certain as well (`train --seat-view certain`,
checkpoint format 25, the same arrays). The same first weights, lists and deals, seed 2016, to 4,000
updates:

```bash
CHANGES=muon+reading+certain LAST=4000 POINTS="4000 2000 1000 500" \
  bash experiments/commands/from-nothing-changes.sh
```

It is read beside `muon+reading+full` of the same updates ([2026-12-26](2026-12-26-what-learns-faster.md))
in two ways: each against batch seven on the tournament lists, as every run there is, and the two against
each other on those lists at 4,000, two seeds of 9,808 games.

What it is shown is held to the duel in `crates/ygo-env/src/recall_check.rs`: every card it is told is
where it is told to be.

## Marks, fixed before the run

The lead is the mean of the two: its share against batch seven less the other's at 4,000, and its share
against the other less 50.

- *It pays* at 1.0 or more: the final gen 3 is shown it, and the mark for a Set card that may be one the
  seat was shown gets a run of its own.
- *It does not* under 1.0: the input stays as it is, and the view is taken out again.

Two runs of one recipe lie some 0.4 points about their mean at that age, so a lead of a point is about two
errors, and a true gain of half a point would be missed. That is accepted: a gain that small is not worth a
second view to keep up.

Told beside, with no mark: the leads at 500, 1,000 and 2,000, and the games of tl-00103 alone.

*Expected:* between −0.7 and 0.7; *it pays*, one chance in eight.

## Result

Against batch seven on the tournament lists, 9,808 games a point, in percent:

| updates | shown it | without | lead |
| ---: | ---: | ---: | ---: |
| 500 | 41.08 | 40.52 | +0.57 ± 0.70 |
| 1,000 | 49.86 | 49.68 | +0.18 ± 0.71 |
| 2,000 | 57.35 | 56.17 | +1.18 ± 0.71 |
| 4,000 | 61.12 | 61.97 | −0.86 ± 0.69 |

Against each other at 4,000 the one shown it wins 49.84 ± 0.36% of 19,616 games. The mean of the two leads
is −0.51: **it does not pay.** The list where elimination tells most, tl-00103, has 16 games a suite, too
few to say anything.

So the final gen 3's input stays as it is, and a Set card that may be one the seat was shown gets no run of
its own. The view came out of the code on 2027-01-02; the run's revision, 9e05ad51, has it, and format 25
is not used again. The look-ahead goes on dealing its worlds by what elimination tells, which it does
without the network being shown it.

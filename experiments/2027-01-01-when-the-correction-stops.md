# Does the network stay tidy when the correction for waste stops, or is asked for less of it?

**Status:** FUTURE: its runs are queued

**Proposed:** 2027-01-01. Taught the tidier of two answers, the network of gen 3's newest design wastes a
third to a half less ([2026-12-30](2026-12-30-a-correction-for-waste.md)). What that does is done after
some 2,000 updates: after 4,000 it stands no lower, and the sure pairs its checks find have stood at 20 in
a thousand since the first 1,500. But the checks go on, and they are dear: in the rehearsal on the whole
pool ([2026-12-31](2026-12-31-the-whole-pool-from-nothing.md)) a run makes some 700 updates an hour with
them on the development machine, where the same design on the tournament lists alone makes some 1,000
without. This asks whether they can be stopped, or thinned, once they have done their work.

**Last updated:** 2027-01-01

## Why it matters

The final gen 3 is a run of 32,000 updates on every deck and then a champion for each theme. If a network
keeps its tidiness without the correction, the long run needs it for its first part only, and a champion
begun from it perhaps not at all. If it loses it again within 2,000 updates, the correction is a part of
the recipe to its end, and the question is how little of it is enough.

## Protocol

Both runs begin from the corrected network after 2,000 updates of the correction, 6,000 in all (0.277 ±
0.023 turns a game with a play surely wasted), and go on for 2,000 updates with everything else as it was
(`experiments/commands/lists-tidy.sh`, seed 2016, `muon+reading+full`, the tournament lists):

- *Stopped.* No correction (`DESIGN=muon+reading CHANGE=full`).
- *Thinned.* A third of it: one decision in 100 checked in place of three (`SHARE=0.01`), a pair at the
  same weight of 10.

They are read beside two networks of the same age, 8,000 updates in all: the corrected one, whose
correction went on at 0.03 (0.337 ± 0.034), and the plain one, which never had any (0.517 ± 0.039). Each is
counted over the same 600 deals by the same count (`tools/wasted_plays.py`), and plays both on the
tournament lists, two seeds of 9,808 games.

One thing differs besides the correction: both begin with a new optimizer, as the corrected run itself did
at 4,000, where the network they are read beside went on with its own.

## Marks, fixed before the runs

- *It stays tidy:* at 0.39 turns a game or fewer, three quarters of the plain network's.
- *It goes back:* at 0.46 or more, nine tenths of it. Between the two it goes back in part.
- *Strength:* no worse than 48.5% against the corrected network of its age.
- *Pace:* updates an hour of each, on the same machine, beside the corrected run's.

The error of one count is some 0.035, so a network between the marks is told from neither side; then the
runs go on for 2,000 more before anything is taken from them.

*Expected:* stopped, it goes back in part (one in two), stays (three in ten) or goes back whole (one in
five): nothing in the duels themselves taught it to be tidy before, and the plain run stood at 0.5 from
4,000 updates to 16,000. Thinned, it stays (two in three).

## What it decides

*Stays, stopped:* the final run is corrected for its first part only, and the champions begin without it.
*Goes back, and thinned it stays:* a third of the checks after the first part. *Neither:* the correction
stays whole to the end, at its price.

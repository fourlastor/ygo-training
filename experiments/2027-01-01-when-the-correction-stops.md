# Does the network stay tidy when the correction for waste stops, or is asked for less of it?

**Status:** COMPLETED: stopped, it goes back; with a third of the checks, in part; they stay whole

**Proposed:** 2027-01-01. Taught the tidier of two answers, the network of gen 3's newest design wastes a
third to a half less ([2026-12-30](2026-12-30-a-correction-for-waste.md)). What that does is done after
some 2,000 updates: after 4,000 it stands no lower, and the sure pairs its checks find have stood at 20 in
a thousand since the first 1,500. But the checks go on, and they are dear: in the rehearsal on the whole
pool ([2026-12-31](2026-12-31-the-whole-pool-from-nothing.md)) a run makes some 700 updates an hour with
them on the development machine, where the same design on the tournament lists alone makes some 1,000
without. This asks whether they can be stopped, or thinned, once they have done their work.

**Last updated:** 2027-01-02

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

## Stopped, it goes back

After 2,000 updates without the correction, over the same 600 deals (errors over the deals):

| | stopped | corrected at 6,000, where it stopped | corrected at 8,000 | plain at 8,000 |
| --- | --- | --- | --- | --- |
| turns a game with a play surely wasted | 0.492 ± 0.048 | 0.277 ± 0.023 | 0.337 ± 0.034 | 0.517 ± 0.039 |
| games with one | 33.7% | 23.0% | 24.5% | 34.5% |
| turns a game with a win not taken | 0.385 ± 0.029 | 0.285 | 0.288 | 0.330 |
| cards in hand as its own turns end | 1.599 ± 0.036 | 1.704 | 1.772 | 1.681 |

It is over the mark of 0.46, and stands 0.026 ± 0.058 under the plain network and 0.154 ± 0.056 over the
corrected one of its age. One game of the 600 holds 24 of its 295 turns. With no game counted for more than
three, which was looked at after the count was seen, it is 0.452 ± 0.029 for 0.483 and 0.300: a hair under
the mark, and still 0.94 ± 0.07 of the plain network's and 1.51 ± 0.15 of the corrected one's. The games
with a wasted play, which one game cannot move, say the same. So it has gone back, or as good as.

*Strength and pace.* It wins 49.2 ± 0.4% against the corrected network of its age and 50.6 ± 0.4% against
the plain one, 19,616 games each: no worse by the mark. Without the checks the run made some 833 updates an
hour for 555 with them.

So nothing in the duels holds a network to what the correction taught it: the duels neither punish the
waste nor reward its absence by enough to be learned from. The correction belongs at the end of a run, and
where a champion goes on from a corrected network, at the end of the champion's. One run and one seed.

## With a third of the checks, it goes back in part

The same start, the same 2,000 updates and the same 600 deals, one decision in 100 checked:

| | thinned | less corrected at 6,000 | less corrected at 8,000 | less stopped | less plain at 8,000 |
| --- | --- | --- | --- | --- | --- |
| turns a game with a play surely wasted | 0.390 ± 0.031 | +0.113 ± 0.034 | +0.053 ± 0.040 | −0.102 ± 0.047 | −0.127 ± 0.044 |
| the same, no game for more than three | 0.372 ± 0.027 | +0.095 ± 0.032 | +0.072 ± 0.032 | −0.080 ± 0.036 | −0.112 ± 0.038 |
| turns a game with a win not taken | 0.385 ± 0.027 | +0.100 ± 0.035 | +0.097 ± 0.036 | 0.000 ± 0.039 | +0.055 ± 0.036 |

It stands on the mark itself, 234 turns in 600 games, so by the letter it stays tidy, with nothing to
spare. But it wastes more than where it began, by three errors, and passes by as many wins as the run
without any correction. So it is told as in part: a third of the checks holds about a half to two thirds of
what all of them hold.

*Strength and pace.* It wins 49.6 ± 0.4% against the corrected network of its age and 50.8 ± 0.4% against
the plain one, 19,616 games each. On the CUDA machine it made some 715 updates an hour, for 833 without the
checks and 555 with all of them.

The networks it is read beside were counted with the policies at an earlier revision, before two mends of
what a projection shows; those change what is shown in 2 duels of 800, too few to matter here.

## Conclusion

The correction stays whole wherever the network is to come out tidy. Over a base run of 16,000 updates the
checks cost some ten hours more on the CUDA machine, by the paces above, and a third of them would give
back about six: not worth what is lost. Whether a run may leave them out of its middle and have them again
at its end was not tried. The thinned run is not carried 2,000 updates further, as the protocol has it for
a network between the marks: no answer of it would change this. One run and one seed.

# A champion begun from the network whose answers read the cards

**Status:** COMPLETED (2026-12-31)

**Last updated:** 2026-12-31

**Proposed:** 2026-12-29, from [what learns faster](2026-12-26-what-learns-faster.md): that network errs
less in duels of its own.

The question: does a champion begun from the network whose answers read the cards keep what that network
has over the older one, in strength and in fewer large mistakes, or does practice with one theme bring both
to the same place?

## What is known

- **The network it begins from is ahead.** At 8,000 updates it wins 64.2% against batch seven on the
  tournament lists for the older recipe's 62.6 at 16,000, and makes 0.58 ± 0.03 large mistakes a game among
  them for 0.66 at even standings.
- **The champion it stands beside.** The Blackwings' champion begun from the older recipe's network at
  16,000 updates (`taken`) goes from 47.3% to 53.1% in 4,000 updates, and from 0.670 large mistakes a game
  to 0.559 ([a champion for a theme](2026-12-24-theme-champion.md)). Two champions of one recipe lie about
  half a point and 0.045 large mistakes a game apart.
- **The goat networks' mistakes stopped falling at 4,000 updates** where they no longer gained ([goat from
  nothing](2026-12-28-goat-from-nothing.md)): with few lists the older kind of network may have an end of
  its own, and there a better start would be worth nothing.

## Protocol

- **The run.** `experiments/commands/theme-champion.sh` with `muon+reading` of seed 2016 at 16,000 updates
  as its start, `--answer-layers 2` and nothing else changed: the Blackwings' 44 lists in one seat, 4,000
  updates, Adam at 1e-4 as every champion of the series, the kept view.
- **Its opponent.** The champion whose start is held in the other seat ([one change at a
  time](2026-12-25-what-changes-the-play.md), `held`) is read first. If it is taken by its own mark, this
  one is made that way too and read beside it; if not, both seats are the champion's and it is read beside
  the plain champion. It is one change from the champion it is read beside either way. *Taken on
  2026-12-29:* its start is held, and it is read beside `held` (0.556 large mistakes a game, 53.1%).
- **What is measured.** The theme's 24 lists against the recipe's network at 32,000 updates, at 500, 1,000,
  2,000 and 4,000; the search of 613 games with tl-00156 at 4,000 and of its start, on the deals of the
  others; what it would play at the older network's searched decisions.

## Readings, fixed before it runs

1. **Large mistakes a game at 4,000 updates,** at even standings, less those of the champion it is read
   beside: *pays* at 0.10 or more under and by two errors, as every arm of that series; *does not* at less
   than 0.05 under; between, neither is said. *Expected:* 0.05 to 0.10 under; it pays, one chance in three.
2. **How much of its start it keeps.** Its lead in strength over the other champion at 4,000 beside its
   start's over the other's start, on the same deals: *kept* at three quarters or more of it, *brought to
   the same place* at a quarter or less. *Expected:* a start 3 to 5 points ahead, and between half and
   three quarters of that kept.
3. **Its own fall.** Its large mistakes at 4,000 less its start's, beside −0.11 for the plain champion. No
   mark: one run of each cannot tell less than some 0.06 apart.

What follows. Champions of gen 3 begin from a network that reads in any case, as the change is taken.
*Pays* with its start kept: the better network carries through to its champions, and what is tried next is
the network. *Brought to the same place:* champions end where the older ones do whatever they begin from,
and more of them make no other player.

## Cost

Some 600 to 700 updates an hour on the CUDA machine, so about six and a half hours, two searches of an hour
and the measures: nine hours; six and a half with its start held. It took five hours and fifty minutes, at some
1,160 updates an hour.

## Read (2026-12-30): it pays, and keeps its start's lead

With the 24 lists it trained on against the recipe's network at 32,000 updates, on the same deals as the
champion it stands beside; large mistakes in 613 games with tl-00156:

| | begun from the network that reads | begun from the older one (`held`) | |
| --- | --- | --- | --- |
| the start | 51.1% | 47.3% | +3.8 ± 0.4 |
| 500 updates | 52.2% | 49.3% | +2.9 ± 0.3 |
| 1,000 | 52.6% | 50.4% | +2.2 ± 0.2 |
| 2,000 | 54.4% | 51.9% | +2.5 ± 0.3 |
| 4,000 | 56.1% | 53.1% | +3.0 ± 0.3 |
| large mistakes a game, the start | 0.553 | 0.670 | |
| at 4,000 | 0.455 | 0.556 | |

1. **It errs less: *pays*,** by this search. At 4,000 updates 0.118 ± 0.043 fewer large mistakes a game at
   even standings (0.101 ± 0.040 as counted), for a mark of 0.10 and two errors. One chance in three was
   given. Two thirds of it is in the Main Phase's commands, 0.21 for 0.27; the chain windows give 0.22 for
   0.24. It meets the mark by little, and the champion that practised in pairs, which met it by more, had
   0.05 more on other deals ([2026-12-25](2026-12-25-what-changes-the-play.md)): this one is searched on
   those deals too.
2. **Its start's lead is *kept*:** 3.0 of 3.8 points, 0.81 ± 0.10 of it, for a mark of three quarters. By
   the error it could lie under the mark one time in four; it is far from a quarter.
3. **Its own fall is a champion's as before:** 0.10 fewer than its start as counted, 0.071 ± 0.043 at even
   standings, beside 0.11.

So practice with one theme adds about as much to either network, and does not bring them to one place. What
the better network has over the older one its champion has too. It is the strongest of the Blackwings'
champions made so far: the plain one has 54.7% after 8,000 updates. What is worth trying next, by what was
fixed above, is the network a champion begins from. It says nothing of another way of playing: 0.455 large
mistakes a game are still made. One theme, one seed.

**A second search, its reading fixed before it runs.** The champion once more on the deals of seed 7012,
beside the plain champion's second search (the held one was searched once, and is level with it). Over
both, 1,226 games: *pays* stands at 0.10 or more under and by two errors; between 0.05 and 0.10 it is
*fewer, by less than the first search said*; under 0.05 the first was luck. *Expected:* between, 0.08 to
0.10. The second reading, its strength, does not hang on it.

## The second search (read on 2026-12-31): fewer, by less than the first said

On the deals of seed 7012 it makes 0.506 large mistakes a game for the plain champion's 0.558. Over both
searches, 1,226 games, the held champion's first and the plain one's second beside it:

| Large mistakes a game | begun from the network that reads | beside it | less |
| --- | --- | --- | --- |
| as counted | 0.480 | 0.557 | 0.077 ± 0.028 |
| at even standings | 0.471 | 0.557 | 0.086 ± 0.028 |
| Main Phase commands | 0.210 | 0.269 | 0.060 ± 0.019 |
| chain windows | 0.241 | 0.246 | 0.004 ± 0.019 |

By what was fixed it is *fewer, by less than the first search said*: past 0.05, short of the 0.10 that
*pays* asks. Some 15 in 100 of the large mistakes are gone, by three errors, where the first search had
said 21. What is gone is gone from the Main Phase, in both searches alike (0.207 and 0.212 for 0.274 and
0.264). The chain windows, when to answer and when to wait, are as before: the first search's small lead
there does not come again. The champion's strength and what it keeps of its start's lead stand as read.

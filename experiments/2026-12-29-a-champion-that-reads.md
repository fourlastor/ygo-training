# A champion begun from the network whose answers read the cards

**Status:** FUTURE (written on 2026-12-29, before it runs; it begins when the network it starts from has
its 16,000 updates)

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
and the measures: nine hours; six and a half with its start held.

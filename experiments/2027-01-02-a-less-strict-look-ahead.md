# A look-ahead that asks for less proof

**Status:** FUTURE (the first match is being played)

**Proposed:** 2027-01-02, asking what of the search's strength is still left unused.

**Last updated:** 2027-01-02

The network that looks ahead at play gives another answer than its own where it leads by 3.09 standard
errors and by five points in a hundred ([2026-12-29](2026-12-29-a-network-that-looks-ahead-at-play.md)).
That bar is the search's own, chosen in December to measure mistakes that are surely mistakes. At play a
doubtful change costs little where it is wrong, and much is left where it is not made. Does a lower bar win
more?

## What is known

- **By duels played to their end.** December's check of what a value screen finds
  ([2026-12-12](2026-12-12-value-screen.md)), on a champion of gen 2's kind, two turns on, in points a
  game:

| errors asked for | least lead 2 points |
| ---: | ---: |
| 3.09 | +11.0 ± 1.1 |
| 2.33 | +13.1 ± 1.2 |
| 1.645 | +15.1 ± 1.4 |

  With gen 3's seed B and `quickdraw-plant`, +17.5 ± 1.4 at 3.09 and +21.4 ± 1.6 at 1.645.
- **By the network's value, in worlds the choice did not use.** The searches of the plain network of
  today's recipe at 6,000 and at 8,000 updates (1,200 games), each answer chosen by half of its 32 worlds
  and read in the other half:

| errors, least lead | changes a game | worth each | the wrong way | points a game |
| --- | ---: | ---: | ---: | ---: |
| 3.09, 5 (as it plays) | 0.80 | +14.4 | 2% | +11.5 ± 0.6 |
| 3.09, 2 | 1.12 | +11.1 | 2% | +12.4 ± 0.6 |
| 2, 2 | 2.38 | +8.5 | 6% | +20.3 ± 0.7 |
| 1.5, 2 | 3.45 | +7.2 | 10% | +24.7 ± 0.8 |
| 1, 2 | 4.77 | +6.0 | 14% | +28.5 ± 0.9 |

  The value two turns on says more of a small lead than the duel's end bears out (of the answers the
  searches took, those ahead by 3 to 5 points were worth 2.1 ± 0.4 by results), so the last rows promise
  more than they would keep.
- **The least lead alone hides little.** Of what those searches' answers are worth by results, 14.9 points
  a game, the ones ahead by five or more hold 14.1.

## Protocol, fixed before it runs

- **The match.** The third preview against itself on the ten tournament lists, both looking ahead with
  their picks and by the tidier answer as on the site since 2027-01-02, 8 worlds and the best two on to 32:
  one by the bar it has, the other by 1.645 errors and a least lead of 2 points. 480 deals of a seed no
  match used (103000), each played twice, the seats exchanged.
- **Read** by the looser side's share of the games, its error by the deal. Ahead by two errors: *it pays*,
  and the same match is made on goat with its second preview before it is proposed for the site. Behind by
  two errors: *out*. Between: 480 deals more, and then out unless it is ahead by two errors over both.
- **Beside it:** how many answers each side changes a game, and how long it takes.

*Expected:* 53 to 56% for the looser side; nine in ten that it is ahead.

What it cannot tell: whether a person finds it harder to beat, or its plays odder. Both sides are one
network, and the looser one makes more changes that are wrong.

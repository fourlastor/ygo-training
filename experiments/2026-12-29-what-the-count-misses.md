# What the count of large mistakes misses

Status: FUTURE

## Why

The network whose answers read the cards gained 2.5 ± 0.5 points against batch seven from 8,000 to 16,000
updates, and in duels against itself makes as many large mistakes at both ages, 0.582 and 0.586 a game at
even standings ([2026-12-26](2026-12-26-what-learns-faster.md)). The points came from somewhere: either
other decisions carry them, or the count is not the same measure for both.

## Read on 2026-12-29

**On ground that is neither's, the whole gain is there.** At 71,086 decisions of the older recipe's
searched games the later age's first choices are worth 2.60 ± 0.58 points a game more than the earlier's:
1.20 ± 0.25 where the search had changed the older network's answer, 1.40 ± 0.52 where it had found nothing
to change. By kind 1.81 ± 0.45 come from the Main Phase, 0.71 ± 0.34 from chain windows, none from the
Battle Phase (−0.03 ± 0.13).

**In each other's own duels neither looks the stronger by its owner's judgement.** Each age was asked at
every searched decision of the other's thousand games (`analysis/gen-3/plays-alike/cross.py`; 18 of some
134,000 first choices fall otherwise on a processor, and 34 games were let go part of the way):

| | the 16,000 one in the 8,000 one's duels | the 8,000 one in the 16,000 one's duels |
|---|---|---|
| Makes the owner's large mistakes again | 70.7 ± 1.9% | 71.9 ± 1.8% |
| Its answers less the owner's, points a game | −7.10 ± 0.66 | −11.47 ± 0.76 |
| Of it where the search changed the owner's answer | +3.16 ± 0.33 | +2.28 ± 0.29 |
| Of it where the search changed nothing | −10.26 ± 0.63 | −13.75 ± 0.73 |

Judged by plays that go on as the owner plays, on positions the owner came to, another network's choices
look worth some nine points a game less than they are, whichever is the stronger. Half the difference of
the two columns, 2.2 ± 0.5 points, is the later age's lead once that is taken off, and 1.7 ± 0.5 of it lies
where the search found nothing. An answer is worth most in the hands that chose it: a comparison of
networks by one's own searched duels favours that one.

## With the opponent that was there

Strength is measured against batch seven, the large mistakes against the network itself. Searched with
batch seven in the other seat, both in the game and in every play that goes on from a decision, the
mistakes are those of the very duels the strength is counted in, and the other seat is the same for both
ages.

Fixed on 2026-12-29, before any of it runs:

1. **The two ages against batch seven**, the same thousand deals, each searched by the agreed screen
   (`OPPONENT` in `experiments/commands/own-duels.sh`). Large mistakes a game at even standings, the later
   age less the earlier: *the count sees the gain* at 0.06 fewer or more and by two errors; *it does not*
   under 0.03; between, neither. *Expected:* 0.02 to 0.04 fewer; seen, one chance in four. Beside it,
   without a mark: the points a game in large mistakes and in all the search finds.
2. **The strong person's traps again, with gen 1 opposite**
   ([2026-12-29](2026-12-29-holding-an-answer.md)): the same 136 moments and 48 worlds, batch seven in the
   seat it held in those games. At the 17 where the person held and the network would use: *the other seat
   hid what holding was worth* where holding two turns less using it stands 5 points or more over the −7.2
   of that reading and by two errors, or over 0 by two errors. *Expected:* −8 to −2; hidden, one chance in
   five.

### The second, read on 2026-12-29

None of the 136 lost. Points of winning a moment, holding two turns less using it:

| | moments | gen 3 opposite | gen 1 opposite, as it was | more by |
|---|---|---|---|---|
| The person held it | 91 | +9.7 ± 3.2 | +13.8 ± 2.9 | +4.1 ± 1.3 |
| and the network would use it | 17 | −7.2 ± 5.4 | −2.2 ± 4.0 | +5.0 ± 3.0 |
| and the network would hold it | 74 | +13.6 ± 2.8 | +17.5 ± 2.7 | +3.9 ± 1.4 |
| The person used it | 45 | −13.8 ± 3.6 | −14.0 ± 3.8 | −0.1 ± 1.6 |

**Not told by the mark**, nearer to it than was expected: at the 17 moments holding stands 5.0 points
higher, by 1.7 errors, and is level with using the card. Over all the person held, holding is worth 4.1 ±
1.3 points more against the opponent that was there, and where they used it nothing changes. So the other
seat does matter: with the wrong one a person's patience was judged too low. It is still not worth more
than what the network would have done, with the network going on in their seat.

*Why gen 1 opposite is the harder one there: the ladder's decks are the pool's, which gen 3 never met. With
gen 1 in the person's seat too, 8 worlds, passing once at the 17 is worth +0.7 ± 5.6 points against using,
and at all they held +12.2 ± 2.7 ([2026-12-28](2026-12-28-a-strong-persons-plays.md)).*

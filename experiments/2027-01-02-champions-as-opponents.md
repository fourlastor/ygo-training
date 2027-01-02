# The other decks' champions as a champion's opponents

**Status:** FUTURE (built; 60 champions cost 28% of the pace, 160 do not fit on the card yet; it runs once gen
3's champions stand at 4,000 updates)

**Proposed and agreed:** 2027-01-02.

**Last updated:** 2027-01-02

Gen 3's champions are to be made in two passes: every theme's to 4,000 updates, then all of them on to
8,000. Once the first pass is over every theme has a network that plays it well. Do the champions come out
stronger where those play the other seat in the second pass, in place of the one network of many decks?

## What is known

- **Against: a stronger opponent made no stronger champion.** A network some five points stronger, held in
  the other seat, left gen 2's champions where they were: −0.21 ± 0.13 points over six decks after 960
  updates ([2026-11-27](2026-11-27-stronger-opponent.md)).
- **For: a network of many decks hardly plays the themes it never met.** Gen 3's third preview wins 8.5% of
  its games with Morphtronics, which it never met, where that theme's champion wins 46.0% after 4,000
  updates ([2027-01-01](2027-01-01-what-a-champion-costs.md)). With a base that learns some fifty themes of
  some hundred and sixty, most of what a champion meets would be played so. November's six decks met none
  of these.
- **Not expected: another style.** Champions begun from one network answer as it does at nine decisions in
  ten, whatever was changed about how they learn ([2026-12-25](2026-12-25-what-changes-the-play.md)).

## What was built

`train --deck-champions FILE` ([deck_champions.py](../ygo_training/deck_champions.py)): in the duels whose
other seat is held, the champion of the deck dealt there plays it, at its first choice, and the network
held plays the decks that have none. Nothing else of a duel changes. All the champions asked in a round
answer in one call, their weights stacked; only those asked are taken, one asked far more often than the
others more than once. `CHAMPIONS` of [champion-costs.sh](commands/champion-costs.sh) gives a run the file,
and a run may take it up as it goes on.

## Protocol, fixed before it runs

1. **Speed, now** ([champions-as-opponents.sh](commands/champions-as-opponents.sh)). A ring as the
   champions' own, with no champion opposite, with one for each of the 60 kinds of tournament lists, and
   with 160, as many as gen 3 may have themes: updates an hour, and the card's memory. Any champions serve,
   since what they answer costs the same. *To be used at all they may cost a third of the pace at the
   most;* past that it is made faster first.
2. **The comparison, once the first pass is over.** Two to four themes, half of them of the base's own and
   half it never met, go on from 4,000 to 8,000 updates twice: against the base held, and against the
   champions of the first pass. Each theme needs one of the two runs in any case.
3. **What is read.** Each champion's games at 8,000 against the other themes, on the same deals: played by
   their champions of the first pass, which is the level those decks are played at; and by gen 3's second
   preview, as every champion so far. At even strength, 25 times the logarithm of the odds.
4. **Its reading,** over the themes together, in the games against the champions: one point or more ahead,
   the rest of the second pass is made against the champions; less than half a point, against the base,
   which is faster; between the two, what it costs in time decides, at what those hours are worth in
   further updates.

*Expected:* nothing to tell apart with the base's own themes, one to three points with the others.

The games against the champions are `evaluate-suite --opponent-champions FILE`, the same file: each deck of
the other seat played by its own champion, and `--opponent-checkpoint` the decks that have none. `MEET` of
[champion-costs.sh](commands/champion-costs.sh) measures a theme's champions so.

## Speed, read on 2027-01-02

On the CUDA machine, a ring of four, 160 updates each, the later half read:

| champions opposite | updates an hour | the model's calls, an update of a run | the card's memory at most |
| ---: | ---: | ---: | ---: |
| none | 1,280 | 4.0 s of 11.3 | 3.6 GB |
| 60 | 917 | 9.2 s of 15.7 | 8.6 GB |
| 160 | - | - | does not fit in 12 GB |

**60 champions cost 28% of the pace, within the third allowed; 160 do not fit.** Each takes some 21 MB in
every one of the ring's four runs.

**So they are met in groups** (`train --champions-met N`, built the same day): an update's duels meet `N`
of them, the next update's the next `N`, all of them once before any again. The held seats are dealt the
group's decks, as many duels to each champion, which also gives every theme an equal share; the card holds
three groups, for the duels still in flight, and the others wait in the machine's memory. With groups of
ten, 160 champions are all met every 16 updates, some 250 times in the 4,000 of a second pass. What it may
cost is that an update's duels are of fewer themes. Its speed is read next, at ten and at twenty of 160,
and the larger group that stays within the third is taken.

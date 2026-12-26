# Does a network taught by champions keep their better play, or their wins alone?

**Status:** FUTURE

**Agreed:** 2026-12-25, among the tests of what makes the network play better
([2026-12-25](2026-12-25-what-changes-the-play.md)).

**Last updated:** 2026-12-26 (designed, its readings fixed; the library of its searches)

Gen 3 may be made of champions taught to one larger network (`docs/gen-3-candidates.md`, 31). That their
wins survive it is known: gen 2's students kept 0.8 to 0.9 of their teachers' gains
([2026-11-17](2026-11-17-champions-distilled.md)). Whether their better play does is not.

## Why it could go either way

- **The mistakes are few and look like their neighbours.** A large mistake, a decision whose other answer
  is ten points or more better, is one decision in a hundred, and nothing the network of every list holds
  or is shown tells it from the others beyond three pairs of four
  ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)). A student could copy the champion's
  habits, which win most of its games, and miss its exceptions.
- **But a teacher says what no duel does.** Training by results moves the better answer a little, and only
  when it is drawn, one time in thirteen. A teacher gives its chances at every decision, and where it plays
  the exception the push is as large as anywhere the two differ.

## Protocol

- **The student** begins as the network of every list at 16,000 updates (`taken`, 7M) and is taught and
  nothing else for 512 updates of 520 duels: no policy loss and no entropy bonus, its value on the duels'
  results as ever.
- **Its teachers** are two champions of one list, trained from nothing for 16,000 updates
  ([2026-12-22](2026-12-22-champion-from-nothing.md)), those with the largest falls: Heralds (`tl-25772`),
  0.74 large mistakes a game for the network of every list and 0.38 for the champion, and X-Sabers
  (`tl-00151`), 0.75 and 0.59. A theme's champion begun from that network has fallen by 0.11 and 0.06, too
  little to tell a share of. Every duel has one of the two lists in a seat, half of them each, against the
  others as its champion met them: 133,000 duels a list. The seat of that list is held to its champion's
  chances, every other to the network it began from.
- **Measured** at 32, 128 and 512 updates on each champion's own suite, the recipe's network at 32,000
  updates in the other seat.
- **Searched** at 512 with each list, a game against each of the 613 lists, on the deals of the searches of
  the first network and of the champions, and with the library those were made with, the policies' pin of
  then (`SEARCH_LIBRARY`): their duels play again only with it, and what the pin has changed since would
  lie between the student and them.
- **Asked,** with the champion, what it would play at every decision of the first network's searches.

Launcher: `experiments/commands/taught-by-champions.sh`; read by `tools/taught_by_champions.py report`.

## Readings, fixed before it runs

1. **How much of the fall in large mistakes does it have?** From the first network to the champions they
   fell by 0.36 ± 0.05 a game with Heralds and 0.16 ± 0.05 with X-Sabers. The student's own fall over
   theirs, the two lists together, with an error of some 0.18:
   - *It keeps the better play:* 0.6 or more.
   - *It loses it:* 0.3 or less.
   - *It keeps a part:* between.
2. **How much of the points won does it have?** Told beside it, by the measures at 512 (+21.8 points for
   Heralds' champion, +7.9 for X-Sabers'). Under 0.6 of them it was taught too little for the first reading
   to say anything: it goes on to 2,048 updates and is read there.

If it keeps it, whatever lowers a champion's mistakes reaches the network that is played, and champions are
a way to better play as well as to more wins. If it loses it, the last network must learn that itself, and
what lowers mistakes has to be done there.

*Expected:* a part, about half. The exceptions are told to it often, but it has to tell them from their
neighbours by itself, as its teachers learned to in 8.3 million duels of one list.

## Cost

About an hour of a machine to teach, a few minutes to measure and two hours to search.

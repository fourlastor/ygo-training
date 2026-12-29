# How well does a network play a format of few cards and four decks?

**Status:** FUTURE (written on 2026-12-28, before anything was trained; trained, measured and searched at
every age on 2026-12-29; persons have not played it yet, and a second run, of the newer network, is to
come)

**Proposed:** 2026-12-28. Every network of gen 3 comes to the same large mistakes, about seven in ten
games, whatever was changed in how it learns. It learns 613 lists of 596 cards at once: 375,769 pairings,
some twenty duels of each in 16,000 updates. Goat, the format of April to August 2005, is played with far
fewer cards and a handful of decks, and is the one a competitive player knows best and has written rules of
play for.

## Question

Trained from nothing on twelve lists of four goat decks, so that every matchup is met tens of thousands of
times, does the network still make as many large mistakes? How soon does it stop gaining? And how does it
do against a strong person who plays the format?

## Protocol

- **The lists.** Three each of Chaos Turbo, Warrior, Goat Control and Reasoning Gate, the decks proposed
  for a first test as the format's main ones, from the top cuts of the 65 goat events DuelingMeta
  (https://www.duelingmeta.org) lists with 64 players or more or played in person, 863 decks:
  `tools/goat_lists.py lists` takes each deck's best finishes, of two alike the one of the larger event,
  where six cards or more of the Main Deck are other than in each list taken before. Nine of the twelve won
  their event. They hold 92 different cards. No Side Deck.
- **The rules.** EDOPro's own for the format: `DUEL_MODE_GOAT`, Master Rule 1 with the rulings of 2005
  (`YGO_DUEL_RULES=goat`), its list of allowed cards, and the 208 cards it allows at their old wording, 19
  of them in the twelve lists, each a card of its own to the network (`tools/goat_lists.py cards`,
  `YGO_EXTRA_CARDS`). All twelve lists are legal there.
- **The run.** From nothing on seed 2016, 8,000 updates of 520 duels of the network against itself, both
  seats learned from, from 2,000 updates a fifth against its past selves: 4.16 million duels, some 58,000
  of two different lists and 520,000 of two different decks (`experiments/commands/goat.sh`). The network
  is of the kind and size of `gen-3-preview`, learned as that was but with Muon
  ([2026-12-26](2026-12-26-what-learns-faster.md)): the site below plays that kind today. The answers that
  read the cards learn faster and would need a forward pass written there first: they are for a second run,
  should this one be worth one. Kept after 500, 1,000, 2,000, 4,000 and 8,000.
- **The readings.** At each of those: every list against every list, 16 games a pairing, 2,304 in all,
  against the generic pilot; and against the checkpoint before it. After 1,000, 2,000, 4,000 and 8,000
  updates the network search looks for large mistakes, answers another beats by ten points or more in fresh
  worlds, in 576 games of the network against itself, four of every pairing.
- **Persons.** The networks of 1,000, 2,000, 4,000 and 8,000 updates are made opponents on a site where
  persons play, each side with one of the twelve lists.

## Readings, fixed before the run

- **Large mistakes at 8,000 updates**, counted by the thousand decisions searched, as goat duels are longer
  (120 decisions for 95 in the games of one network of the tournament lists at both seats): beside the 9.6
  of `gen-3-preview` against itself among the tournament lists, 11,811 in 18,008 games or 0.66 a game, by
  the same screen. *Practice was missing* at 4.8 or fewer, half as many; *it was not* at 7.7 or more, four
  fifths; between, neither is said. *Expected:* 4.8 or fewer, one chance in three; 7.7 or more, one in
  three. One pair of lists met 540,000 times once brought 0.80 a game down to 0.42; a champion held to 26
  opponents' lists came no lower than the plain one
  ([2026-12-27](2026-12-27-does-repetition-mend-mistakes.md)).
- **When it stops gaining:** a doubling is worth little where the later checkpoint wins under 52% of the
  2,304 games against the earlier. *Expected:* 60% or more to 2,000, 55 to 60% to 4,000, 52 to 56% to
  8,000.
- **Against a strong person** who plays the format: they won 29 of the 31 games they finished against the
  first generation's network, 94%. *A hard time* where they win 28 or fewer of 40 against the network of
  8,000 updates, 70%, some seven points to either side by chance; *as before* at 36 or more; between,
  neither is said. Fewer games are read by the same shares. Nothing is expected beforehand: no network of
  ours has met a person at a format of their choice. The games are kept to look for what beats the network,
  and a record holds only counts of them.

## Evidence so far

Trained as written, at 957 to 1,030 updates an hour by the wall. Every list against every list from both
seats, 2,304 games by first choice, in %:

| Updates | Against the generic pilot | Against the network before it |
|---|---|---|
| 1,000 | 86.2 ± 0.7 | 61.2 ± 1.0 (the one at 500) |
| 2,000 | 89.9 ± 0.6 | 62.1 ± 1.0 |
| 4,000 | 90.9 ± 0.6 | 55.7 ± 1.0 |
| 8,000 | 92.2 ± 0.6 | 52.1 ± 1.0 |

- **When it stops gaining:** every doubling came out where it was expected. The last lies at the mark of a
  doubling that is worth little, 52.1 ± 1.0 beside 52: most of what this recipe learns of twelve lists it
  has learned by 4,000 updates, 2.1 million duels. Against the four pilots that keep the decks' plans it
  still gains 3.3 ± 1.1 from 4,000 to 8,000, to 66.0% ([the plan's
  record](2026-12-28-does-the-goat-network-follow-the-plan.md)).
- **Large mistakes at 8,000 updates: neither is said.** The search of 576 games, 46,165 decisions, finds
  331 of them: 7.17 ± 0.42 per thousand decisions beside 9.63, where 4.8 was *practice was missing* and 7.7
  *it was not*. A game holds 0.575 ± 0.035 beside 0.656, as a goat game is longer. Taken at the same
  standings, seven bands of the chance to win, it is 7.35 beside 10.89, 0.68 ± 0.04 of gen 3's (3,000 of
  its games): a third fewer. The whole of the search's answers is worth 12.9 ± 0.9 points a game to it,
  16.5 to gen 3's network.
- **They are of the same kinds.** 71% in the Main Phase, 27% at chain windows, for 60 and 34% of gen 3's;
  21% are a pass where a card should have been used. It is less stubborn in them: it was sure of the wrong
  answer, 95% or more, in 17% for gen 3's 33%, and gave the better one a chance under 1% in 25% for 39%. By
  the deck, per thousand decisions: Warrior 5.3 ± 0.8, Chaos Turbo 6.7 ± 0.7, Goat Control 7.6 ± 0.8,
  Reasoning Gate 9.6 ± 1.1.
- **They stop falling where it stops gaining.** The same search of the younger networks, 576 games each, on
  the same deals: per thousand decisions 13.34 ± 0.64 after 1,000 updates, 10.21 ± 0.58 after 2,000, 7.18 ±
  0.44 after 4,000 and 7.17 ± 0.42 after 8,000; a game 0.894, 0.738, 0.549 and 0.575, some 0.04 each. At
  the standings of the last, a game holds 0.28 ± 0.07 fewer after 2,000 updates than after 1,000, 0.26 ±
  0.06 fewer after 4,000 than after 2,000, and 0.00 ± 0.05 fewer after 8,000 than after 4,000. Another two
  million duels of the same twelve lists mended nothing: what is left at 4,000 is not for want of practice
  with this network, learned this way.
- **The four networks** are published for the site ([models/goat.md](../models/goat.md)).

## The network gen 3 would take, on the same ground

Written on 2026-12-29, before it is trained. The network above is of the first kind of gen 3. The one gen
3's recipe has come to is told everything a player can tell of the duel and has answers that read the cards
([2026-12-26](2026-12-26-what-learns-faster.md)): it learns the tournament lists sooner, and nobody knows
yet whether it ends lower, as no run of either has reached its end there. Here the first kind has, at 0.55
to 0.58 large mistakes a game, within four hours. So the newer kind is trained on the same twelve lists,
deals and seed: what separates the two at 4,000 updates is not practice.

- **The run.** `experiments/commands/goat.sh` with `--card-rows cards --member-values levels --effect-index
  kinds --seat-view full --answer-layers 2` besides Muon and the entropy of 0.03, to 4,000 updates, into
  `runs/gen-3/goat/newer/seed-2016`; measured as the first and against the first's networks at 4,000 and
  8,000 updates; searched after 4,000 and 2,000, 576 games each on the same deals.
- **Large mistakes a game at 4,000 updates**, at even standings, beside the first kind's 1,152 games after
  4,000 and 8,000 taken together. *It ends lower* where it makes 0.10 fewer or more, and by two errors; *it
  ends where the other does* where it makes less than 0.05 fewer; between, neither is said and it goes on
  to 8,000. *Expected:* 0.03 to 0.08 fewer; lower by the mark, one chance in three.
- **Strength** against the first kind over the 2,304 games. *Expected:* 54 to 58% against the one of 4,000
  updates, 52 to 56% against the one of 8,000.
- **What it decides.** Lower: the way the network reads the game sets how much it errs once it has learned,
  and gen 3 is made with the newer kind whatever its champions are. The same: the newer kind is quicker,
  not better, and what is left lies in how a network of ours is taught.

## What it decides

- *Practice was missing:* narrow training comes before a better recipe, and gen 3 is made of champions of a
  few lists each, however many that takes.
- *It was not:* the mistakes are the recipe's, seen here in the smallest setting, where a change of it
  takes hours to judge and a strong person can say what is wrong.
- Either way it is the network a competitive player's rules for the format are tried over: the same network
  with them and without, on the same deals.

# How well does a network play a format of few cards and four decks?

**Status:** FUTURE (written on 2026-12-28, before anything was trained; trained to 8,000 updates and
measured by its strength on 2026-12-29, the search for its large mistakes not read yet)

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
- **The four networks** are published for the site ([models/goat.md](../models/goat.md)).

## What it decides

- *Practice was missing:* narrow training comes before a better recipe, and gen 3 is made of champions of a
  few lists each, however many that takes.
- *It was not:* the mistakes are the recipe's, seen here in the smallest setting, where a change of it
  takes hours to judge and a strong person can say what is wrong.
- Either way it is the network a competitive player's rules for the format are tried over: the same network
  with them and without, on the same deals.

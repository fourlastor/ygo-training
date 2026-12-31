# How well does a network play a format of few cards and four decks?

**Status:** FUTURE (written on 2026-12-28, before anything was trained; trained, measured and searched at
every age on 2026-12-29, and played by two persons the same day; a second run, of the newer network, read
at 4,000 updates the same day and at 8,000 on 2026-12-30: it errs less)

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

### Read at 4,000 updates (2026-12-29): stronger, and between the marks

| updates | against the pilots | the age before | the first kind at 4,000 | the first kind at 8,000 |
|---|---|---|---|---|
| 500 | 89.5 (80.6) | | 39.3 | 37.5 |
| 1,000 | 91.2 (86.2) | 57.9 | 47.8 | 45.0 |
| 2,000 | 93.1 (89.9) | 56.9 | 54.3 | 50.3 |
| 4,000 | 94.1 (90.9) | 54.3 | 58.7 | 55.8 |

Wins in 100 of 2,304 games, ± 1.0; in brackets the first kind's at the same updates. It has the strength of
the first kind's last age after a quarter of its updates, and ends above it, a little more than was
expected beside the one of 4,000.

**Large mistakes:** 290 in 576 games, 6.63 ± 0.44 per thousand decisions for the first kind's 7.18 and
7.17. At even standings 0.49 ± 0.03 a game for 0.56 ± 0.03 over the first kind's two ages: 0.07 ± 0.04
fewer. That is under the 0.10 that says it ends lower and over the 0.05 that says it does not, so neither
is said, as expected, and it goes on to 8,000 updates.

*At 2,000 updates*, searched after: 344 in 576 games, 7.63 ± 0.43 per thousand decisions for the first
kind's 10.21, and at even standings 0.60 a game for 0.82, 0.22 ± 0.06 fewer. After half the updates it
errs nearly as little as the first kind ever does; by 4,000 most of that lead is gone, the first kind
having caught up. What is known of it so far is that it learns sooner, not that it ends lower.

**Marks at 8,000**, written before it goes on. Its 1,152 games after 4,000 and 8,000 beside the first
kind's 1,152, at even standings, ± 0.035. *It ends lower* where it makes 0.07 fewer or more, by two errors,
and 0.05 fewer or more at 8,000 alone; *it ends where the other does* where it makes less than 0.05 fewer
at 8,000 alone; between, a small difference, told as such, and no further run is made for it. *Expected:*
0.05 to 0.08 fewer; lower by the mark, two chances in five. From here its passes are asked only of what
their minibatches hold ([commands](../docs/commands.md), "A pass asked of what is there"): the same sums
but for their last digits.

### Read at 8,000 updates (2026-12-30): it ends lower

After 8,000 updates it wins 94.4% against the pilots, 53.4% against itself at 4,000, 63.0% against the
first kind at 4,000 and 60.0% against it at 8,000 (2,304 games each, ± 1.0 and 0.5 against the pilots, a
draw counted as half): the first kind's whole last doubling brought it 52.1%, wins alone counted.

**Large mistakes:** 250 in 576 games, 5.5 per thousand decisions, for the first kind's 331. Counted at both
sides' standings together, the error by deals:

| the newer kind | beside the first kind | large mistakes a game | |
|---|---|---|---:|
| 4,000 and 8,000 together | 4,000 and 8,000 together | 0.459 for 0.575 | -0.116 ± 0.031 |
| 8,000 | 4,000 and 8,000 together | 0.423 for 0.583 | -0.161 ± 0.037 |
| 8,000 | 8,000 | 0.427 for 0.588 | -0.162 ± 0.043 |

By the marks *it ends lower*: 0.07 fewer by two errors over both ages, and 0.05 fewer at 8,000 alone, were
asked for. It was expected in two chances of five. Beside itself at 4,000 it makes 0.091 ± 0.042 fewer,
where the first kind made no fewer after its last doubling: with each answer reading the cards, and its
seat shown all a player can tell, practice goes on mending its play where it had stopped. What the search
still finds to better in its duels has fallen with it, from 12.2 points of its games to 7.6.

It is one run of one start, counted in each network's own duels by its own judgement, which is no even
ground between two networks ([2026-12-29](2026-12-29-what-the-count-misses.md)); the direct games, 60.0%,
say the same without it. By what it decides, gen 3 is made with the newer kind whatever its champions are.
It is published as [goat-preview-2](../models/goat-preview-2.md). With both looking ahead as they do where
people play, it wins 57.7 ± 1.9% ([2026-12-29](2026-12-29-a-network-that-looks-ahead-at-play.md)).

## Two persons against it (read on 2026-12-29, and corrected the same day)

Twenty-nine finished games against the network of 8,000 updates. The strong person who plays the format won
six of six: five with a Chaos Turbo list, one with Goat Control. A player who knows the game but neither
the format nor its decks lost the first seven, all with one Chaos Turbo list, then won 3 of the next 8 and
4 of the last 8. The forty games the mark above asked for are too many to ask of anyone: it is dropped, and
what was decided in these games is judged instead. Each game plays again in the engine to its recorded end.

*The first reading, and what was wrong with it.* The first twelve games were judged by playing the
likeliest answers on to the end of the duel, the network in both seats, 12 worlds dealt afresh and 96 more
where another answer led by 5 points; and every answer that is not the network's first choice was set
beside that choice over 128 worlds. It gave the strong person +14.0 ± 6.3 points a game for all they did
otherwise and the other player −12.9 ± 5.4, 4 large mistakes to 10, and this record said that the worth of
all differing choices tells the two apart and the count of large mistakes does not. In 128 worlds more the
same choices are worth −0.4 ± 6.3 and −9.9 ± 5.3: the strong person's gain was luck, the other's loss was
not. And the count was short: answers the network gives less than 3 times in 1,000 were not tried.

*Judged by the search instead.* The search every duel of gen 3 is read by (six answers, the network's value
two turns on, then 32 worlds to the end) judges a choice as the longer way does: over 252 choices the two
agree at 0.96 once chance is allowed for, at a tenth of the computing, and its error for one choice is ±
0.6 points where the longer way's is ± 2.1. By it:

| | won | what the choices other than the network's first are worth, points a game | large mistakes a game |
|---|---|---|---|
| the strong person, six games | 6 | +4.9 ± 2.3 (without the sixth −1.4 ± 2.7) | 1.8 |
| the other player, games 1 to 7 | 0 | −9.4 ± 1.6 | 1.0 |
| games 8 to 15 | 3 | −6.6 ± 2.3 | 1.0 |
| games 16 to 23 | 4 | −6.3 ± 1.6 | 1.2 |

The errors are those of the dealt worlds alone: from one game to the next the worth moves by some 20
points, so none of these rows is told from the next. Large mistakes tell nobody apart: of those either way
found in the first twelve games ten of each person's are 10 points or more in fresh worlds, in five games
and in seven.

*What it leaves open.* The worth of all of a person's differing choices, added up, is how much more they
would win than the network in their seat, plans over several turns included, so long as they know no more
of the hidden cards than a fair deal gives. The network in the strong person's seats, from the hands they
were dealt, would win 44 in 100 of the six (48 worlds a game), and their choices add some five points to
that by this count: six of six would then come about one time in 90. Luck is not a likely answer. What is
left is what no world dealt afresh can price, reading what the other side holds or knowing how this network
plays. The other player won more as the games went on while the worth of their choices hardly moved. What
did move is the cards they kept ([2026-12-29](2026-12-29-a-credit-for-cards-kept.md)).

In the first twelve games the second player ended 19 of 51 turns with an empty hand, the strong person 2 of
33. A lead in cards is no sign the network misses, however: over 16,980 searched games of gen 3 a card
more, in hand and on the field, goes with 7 to 9 points where nothing else is known, and with 0.5 to 1.4
beside the network's own estimate.

**A declaration made blind.** The network of this kind is not told which type of monster an answer names,
where a card asks for one to be declared: the answers for Tribe-Infecting Virus, in seven of the twelve
lists, look alike to it. A copy that always names the type that costs the other side most wins +0.2 ± 0.2
points more over 3,024 duels against the network, 43.4% for 40.3% in the 175 the choice touches. It is not
mended apart: the network gen 3 would take is told the types. Nor does the search see such a mistake: it
asks commands, chain windows, battles and questions of yes or no, never a declaration.


## What it decides

- *Practice was missing:* narrow training comes before a better recipe, and gen 3 is made of champions of a
  few lists each, however many that takes.
- *It was not:* the mistakes are the recipe's, seen here in the smallest setting, where a change of it
  takes hours to judge and a strong person can say what is wrong.
- Either way it is the network a competitive player's rules for the format are tried over: the same network
  with them and without, on the same deals.

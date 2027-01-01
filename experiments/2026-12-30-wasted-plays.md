# Which plays of the network does another answer show to be wasted?

**Status:** COMPLETED

**Proposed:** 2026-12-30

**Last updated:** 2027-01-01

A person who plays the network, with the look-ahead or without it, sees plays that give a card away for
nothing. Nothing here prices such a play. Against a network that plays alike a card is worth a point or
two of winning ([2026-12-30](2026-12-30-what-tells-who-is-ahead.md)), under what the look-ahead changes a
play for, and rules against waste gained nothing in a match against the network
([2026-12-28](2026-12-28-rules-over-a-network.md)). This asks for a count that needs no estimate of
winning: the plays another answer makes pointless. Nothing is trained.

## How it is asked

`tools/wasted_plays.py`. The network plays a game against itself by its first choices. At each of its
decisions each other answer it was offered, its six likeliest, is played in the very same duel, dealt and
drawn alike, the network at both seats by its first choices after it. The two lines are set side by side
with nothing hidden at the first decision of a later turn, or by their results where one ends the duel
before that.

- **A play is wasted** where the other answer leaves the same table but for more of the seat's own: a card
  still in its hand or on its field, Life Points, or a card or Life Points of the other player's taken.
  Three ways of holding two tables together are counted. *Exact*: every card in the same place, position,
  ATK, DEF and counters, and a card held in one line only has gone in the other. *Placed*: the same, but
  for position and numbers. *Cards*: the same cards held, wherever. The last two are too loose to name a
  play wasted (a monster Set is no worse than one Summoned that attacked for 100); they tell how near the
  tables are.
- **A play only put off** to later in the same turn leaves the same table. Where the network gives its
  answer again after the other one, the line is played once more with that answer kept from it until the
  turn's end.
- **What the seat could know.** The one duel tells what a play came to: a monster brought back into a Set
  card that destroys it is wasted there, and was a fair risk. Each marked play is asked again in eight
  other worlds, what its seat cannot see dealt again at the decision, both answers played on in each. A
  play wasted in every one is wasted whatever the other player holds.
- Plays are counted by turns, a turn once however many of its decisions are marked, for both seats of a
  game together.

Network `gen-3-preview-2` on ten tournament lists (those of the rules' record), every pair of them in turn.
Each line is the duel played again by its record up to the decision: exact, and slow (a minute and a
third a game on one core, the other worlds with it). The pool shows no table of a duel playing on from a
decision it saved, so nothing here is played in place.

## A first look

200 games of seeds 1000 to 1199, without the other worlds: 34,032 decisions, 74,706 lines of another answer
and 19,606 more with the play kept from the seat.

| the other answer's table | exact | placed | cards |
| --- | --- | --- | --- |
| the same | 22.5% | 27.2% | 36.4% |
| the network's own leaves more | 15.1% | 21.1% | 26.5% |
| **the other answer leaves more** | **1.3%** | 2.0% | 2.9% |
| each has what the other lacks | 61.1% | 49.8% | 34.2% |

**Tables the same but for resources are common**: two lines in five are the same table or differ by
resources alone, and where they differ the network's play is the better one eleven times in twelve.

Turns a game with a play marked, exact: **1.68**, in 150 of the 200 games.

| what the other answer leaves more of | turns a game |
| --- | --- |
| a card of its own kept | 0.72 |
| a win that turn, not taken | 0.34 |
| more damage dealt, nothing else changed | 0.26 |
| its own Life Points kept | 0.23 |
| a card of the other player's taken | 0.17 |
| a loss that turn, not avoided | 0.09 |

Among them, by name: attacks into a face-up monster of a higher DEF (Thunder King Rai-Oh, Naturia Beast,
XX-Saber Boggart Knight), Waboku passed at the first attack and used at a later one, Kalut passed where it
ends the duel, Book of Moon and Bottomless Trap Hole spent where a pass leaves the same table, Monster
Reborn on a monster that is gone again by the turn's end.

## Readings fixed before the second sample

Seeds 2000 to 2199, never played, with eight other worlds for each marked play.

1. **The counts hold.** *Expected:* 1.1 to 1.5 turns a game by the table, 0.25 to 0.45 with a win not
   taken.
2. **How much of it the seat could know.** *Expected:* of the marked plays a third to a half are wasted
   in every other world; most of the wins not taken and of the Life Points given, a quarter of the cards.
   No reading before this one bears on it.
3. **Whether it serves as a measure.** It does where plays by the table that are wasted in every other
   world come to 0.2 turns a game or more, forty turns in 200 games, enough to tell two networks apart.
   Under 0.05 the plays a person calls pointless are not of this kind, or do not come up against itself.

## What the second sample said

200 games of seeds 2000 to 2199: 32,967 decisions, 73,609 lines and 19,426 more with the play kept. The other
answer leaves more in 1.5% of the lines, the network's own in 15.2%, the same table in 22.7%.

| what the other answer leaves more of, exact | turns a game | wasted in every other world | in three of four or more |
| --- | --- | --- | --- |
| a card of its own kept | 0.76 | 0.33 | 0.45 |
| a win that turn, not taken | 0.42 | 0.23 | 0.28 |
| more damage dealt, nothing else changed | 0.28 | 0.10 | 0.14 |
| its own Life Points kept | 0.27 | 0.17 | 0.21 |
| a card of the other player's taken | 0.18 | 0.07 | 0.10 |
| a loss that turn, not avoided | 0.10 | 0.04 | 0.04 |
| **by the table, together** | **1.42** | **0.65** | 0.86 |
| all | 1.84 | 0.88 | 1.14 |

1. **The counts hold**: 1.42 turns a game by the table and 0.42 with a win not taken, both as expected.
2. **Two marked plays in five are wasted whatever the other player holds**: of 1,301 asked again, 40% in
   every other world, 55% in three of four or more, 15% in none. As expected overall, not in its parts:
   half of the turns with a win not taken and three in five of those with Life Points given, where most
   was expected, and two in five of those with a card, where a quarter was.
3. **It serves as a measure**: 0.65 turns a game by the table are wasted in every other world, against a
   mark of 0.2, in 87 of the 200 games.

The network is sure of these plays: where one is wasted in every world its chance of it is 72% at the
median, and 96% or more for a quarter. A win was left in 85 turns of 64 games, and the game lost after it
in 11; one that every world gives in 45 turns of 35 games, the game lost after it in 6. Two were followed
answer by answer and are what the count says: Kalut passed at 98% with Dark Armed Dragon attacking a
player at 900 Life Points, and a Synchro Summon chosen over a Dark Armed Dragon whose three effects and
attack ended the duel.

By name, wasted in every world: attacks into a face-up monster of a higher DEF (Blackwing - Bora the Spear,
Dark Grepher, Green Gadget), Shrink and Mirror Force spent where a pass leaves the same table, Shrink and
Waboku passed at the window that saves the Life Points and used at a later one, a turn ended or a monster
Summoned after the battle where the attack was free.

## What it decides

- **Tables the same but for resources are common**, two lines in five, and the count needs nothing else.
- **A seat wastes a play it could have known wasted once in three games** by the table (0.68 turns a game
  for the two seats), a card of its own in half of those, and leaves a win every world gives once in
  nine. A match against itself prices the first at a point or two, and the look-ahead changes a play
  for no less than five.
- It is a count to hold a network or a change to, and at each such decision it names an answer that is
  better for certain. Whether a network learns from those is not asked here, and nothing was trained.

## Mended before more is counted

Both samples above were counted before these, and are counted again.

- **The seats remember what they were shown** (a seat's `remembers`, with the elimination of 1cbe0891).
  Without it a world dealt again could hold a hand its seat knew to be impossible, and a play was asked
  whether it is wasted against cards that cannot be there.
- **A first choice is the earliest answer within rounding of the highest.** Two copies of a card are
  scored alike but for rounding, which differs with the decisions a decision is asked beside, so a game
  was not played alike in two batches.
- **Options and declarations are counted apart.** The plain view shows their answers alike, exactly
  even, and the first offered is taken: a waste there is the view's, not the play's.
- **A line is the duel played again by its record** up to the decision, the network's from there, in
  place of the game's own choices given again one by one. Four decisions a game are given the game's own
  answer again as a control: each has to leave the game's table.
- The tool reads a file of recorded games and judges one seat's answers as they were given, a person's
  among them, and writes such a file of its own games with their marked plays.

## The same 200 games counted again

Seeds 2000 to 2199 with all of the above: 33,038 decisions, 73,684 lines and 19,467 more with the play kept.
These are the counts to go by.

| what the other answer leaves more of, exact | turns a game | wasted in every other world | in three of four or more |
| --- | --- | --- | --- |
| a card of its own kept | 0.76 | 0.33 | 0.47 |
| a win that turn, not taken | 0.43 | 0.23 | 0.29 |
| more damage dealt, nothing else changed | 0.28 | 0.11 | 0.14 |
| its own Life Points kept | 0.27 | 0.18 | 0.21 |
| a card of the other player's taken | 0.18 | 0.07 | 0.09 |
| a loss that turn, not avoided | 0.10 | 0.04 | 0.04 |
| **by the table, together** | **1.42** | **0.68** | |
| all | 1.84 | 0.92 | 1.18 |

- **The mending moved little.** By the table and in every other world 0.68 turns a game, in 90 of the 200
  games, for 0.65 in 87; of 1,322 marked plays 42% are wasted in every world, for 40%. The tie rule alone
  moved nothing: 1.85 turns a game for 1.84.
- **A decision:** of a thousand looked at, 27.0 hold a marked play and 11.0 one wasted in every other
  world; by the table 16.6 and 6.9.
- Options and declarations left out: 75 lines, 2 of them marked.
- **The control:** of 800 lines given the game's own answer again, 798 leave the game's table. Every
  decision of thirteen of the games given its own answer again: 2,124 of 2,140, and the sixteen are one
  turn of one game, where Infernity Break or Infernity Barrier is Set at scores a rounding apart. Such a
  line reads as apart, never as better.
- Attacks that only cost Life Points are what they look like, seen on the board: Garoth, Lightsworn
  Warrior into a face-up Infernity Necromancer of 2,000 DEF, twice in one game at a chance of 100% and
  91%; Grandmaster of the Six Samurai into Gachi Gachi Gantetsu of 2,200 DEF at 96%.

In these games a pilot places a seat's cards; where people play the network the zones are drawn. No answer
is the pilot's, but the games are not the site's in that.

## What the look-ahead does with them

The look-ahead people play (`crates/ygo-ahead`, the fair rule: eight worlds, the best two on to 32, an
answer taken at 3.09 errors and a lead of 5 points) was asked at the marked decisions of these games and
at as many that are not marked, drawn at random, by its own program, which reads the games and the
decisions and not which of them are marked. Fixed before the file was read: the share of the marked
decisions at which it gives another answer than the wasted one, beside the share of the unmarked ones at
which it leaves the network's answer. It looks ahead from commands, attacks, chain windows and yes or no:
1,662 of the 1,772 decisions.

| decisions | it gives another answer |
| --- | --- |
| not marked | 25 of 861, 2.9 ± 0.6% |
| marked | 139 of 798, 17.4 ± 1.3% |
| **marked, and wasted in every other world** | **96 of 333, 28.8 ± 2.5%** |

- Of the 96 it leaves, 82 go to an answer that is better in every world, each of them one that is better
  with nothing held from the seat afterwards: where there is such an answer it takes one at 82 of 303. A
  better answer was among the six it looks at in 324 of the 333: it sees the answer, and does not find it
  5 points of winning better, or not surely.
- By where: the Main Phase 41 of 141, the battle 20 of 79, chain windows 34 of 106. By what, of all the
  marked: a win that turn not taken 49 of 253, a card of its own kept 44 of 238, its Life Points kept 10 of
  113, more damage 13 of 85, a loss not avoided 15 of 74, a card of the other player's taken 8 of 35.

**The look-ahead finds these plays, ten times as often as it changes any other, and leaves seven in ten of
them.**

**What such a play costs**, read by the look-ahead's own record
([2026-12-29](2026-12-29-a-network-that-looks-ahead-at-play.md)), with no reading fixed beforehand: at the
303 marks with an answer better in every world and nothing held, both answers were played on two turns in
64 fresh worlds. The better answer is ahead by 6.1 ± 1.1 points of winning on average, by more than two
errors at 254 and behind at 15, by 4.6 points at most: the comparison of tables is sound. The 95 the
look-ahead answers otherwise cost 16.2 ± 1.9 points each, the 208 it leaves 1.6 ± 0.2. By what the other
answer leaves: a loss avoided 13.6 ± 5.8, a win taken 8.7 ± 2.3, a card of its own kept 5.8 ± 1.0, more
damage 2.0 ± 0.9, Life Points kept 1.4 ± 0.4.

So the look-ahead mends the costly ones, and those it leaves are cheap, and plain to see for a person. A
network that wastes none of them has to learn it, or the look-ahead has to take such an answer for the
table's sake: its plays pass the turn's end, where the tables can be compared for nothing.

**Where more is not better.** The comparison knows nothing of a Graveyard or an empty hand that is a
resource: Dark Armed Dragon's three DARK monsters, Judgment Dragon's four names, a hand Infernity wants
empty. Of the 96 marks that keep a card in every world Infernity has 22, Infernity Archfiend the commonest
card kept. And the tables are taken at the first decision shown in a later turn, which may lie in another
phase in the two lines; taken at the turn's change they would not.

## What it costs

A core-minute a game as it stands, half a core-second a decision judged: some 35 decisions are played for
each one judged, and each line plays the duel again from its deal. A self-play update of the trainer is 520
duels at some 6 ms of the whole machine each, its learning with it. Played in place, judging every decision
of a duel would cost about 35 duels, 0.2 s of the machine, the save points not counted: one duel in 350
judged adds a tenth to a run, one in 35 doubles it. It pays for a count that goes along with a run, or for
some thousands of judged decisions an update's duels apart, and not for every decision.

As a reward it has a cheap way to be earned, to be looked at before anything else: a network that
activates and Sets less wastes less, whatever that does to its play. A reward for cards kept was earned
that way and dropped ([2026-12-29](2026-12-29-a-credit-for-cards-kept.md)).

## Along a run: readings fixed before it is counted

Whether the count falls along a run whose strength is known. The same 200 deals, seeds 2000 to 2199, for
each of six checkpoints of seed 2016 beside `gen-3-preview-2` (32,000 updates of the first recipe):

| recipe | checkpoints, by updates |
| --- | --- |
| the recipe of `gen-3-preview-2` (from nothing, the entropy dial) | 1,000, 4,000, 16,000 |
| the design that reads the cards, as strong as the first at twice the updates | 8,000, 16,000 |
| the same with the full view | 4,000 |

Counted a game and also a decision, in a thousand decisions looked at, since games differ in length. The
count that is read: plays marked by the table and wasted in every other world.

1. **It falls along the first recipe.** *Expected:* at 1,000 updates at least twice the count of 32,000 a
   decision, at 4,000 between the two, at 16,000 from 1 to 1.5 times.
2. **Equal strength, equal count.** *Expected:* the reading design at 8,000 within a quarter of the first
   recipe at 16,000, and at 16,000 within a quarter of 32,000.
3. **Wins left that every world gives fall with it.** *Expected:* as the first.
4. The full view at 4,000 is told, with nothing expected: its seat is shown more, and what it remembers is
   what it is shown.

**The count is dropped as a measure** where it does not fall from 1,000 updates to 32,000 by more than a
quarter a decision, which is what two samples of one network may differ by, or where it rises with
strength. A count that weak play does not raise measures how settled a network's follow-ups are, not how
well it plays: the lines of both answers are played on by the same network.

## Along a run: what was counted

The strengths are the games won against batch seven on the tournament lists: the first recipe's from its
run's own measures (`analysis/gen-3/from-nothing/dials/entropy/seed-2016/`, 9,808 games a checkpoint), the
others' as [2026-12-26](2026-12-26-what-learns-faster.md) has them. The errors are of the 200 deals drawn again, the
same deals for all seven, a ratio pair by pair.

| network | updates | strength | wasted for certain, turns a game | in a thousand decisions | times the first at 32,000 | games with one | a win every world gives, a game |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the first recipe | 1,000 | 38.3% | 1.56 ± 0.10 | 13.6 ± 1.1 | 1.97 ± 0.30 | 150 | 0.16 ± 0.03 |
| | 4,000 | 53.0% | 1.01 ± 0.08 | 9.4 ± 0.8 | 1.36 ± 0.18 | 126 | 0.17 ± 0.03 |
| | 16,000 | 62.4% | 0.78 ± 0.11 | 8.3 ± 1.8 | 1.21 ± 0.28 | 90 | 0.14 ± 0.03 |
| | 32,000 | 66.6% | 0.68 ± 0.07 | 6.9 ± 0.9 | | 90 | 0.23 ± 0.04 |
| reading the cards | 8,000 | 64.2% | 0.60 ± 0.07 | 5.3 ± 0.7 | 0.77 ± 0.13 | 72 | 0.15 ± 0.03 |
| | 16,000 | 66.8% | 0.59 ± 0.10 | 5.2 ± 1.2 | 0.76 ± 0.18 | 69 | 0.14 ± 0.03 |
| the same with the full view | 4,000 | 62.0% | 0.43 ± 0.05 | 3.3 ± 0.5 | 0.48 ± 0.09 | 64 | 0.24 ± 0.04 |

1. **It falls along the first recipe, by half.** At 1,000 updates 1.97 ± 0.30 times the count of 32,000 a
   decision for the 2 expected, which is at the mark and neither met nor missed, and 2.32 ± 0.28 times a
   game; at 4,000 and at 16,000 as expected. Most of the fall is before 4,000 updates, and 200 games do
   not tell 16,000 from 32,000.
2. **Equal strength is not equal count.** The reading design at 8,000 has 0.64 ± 0.14 of the count of the
   first recipe at 16,000, which is 1.8 points weaker, and was expected within a quarter; at 16,000 it has
   0.76 ± 0.18 of the first at 32,000, level in strength, within a quarter by its edge. It leaves a quarter
   to a third fewer of these than its strength accounts for, as it makes an eighth fewer large mistakes in
   duels of its own. Its networks also learned with Muon and the first recipe's with Adam: the fewer are of
   the two together, and this does not say which.
3. **Wins left do not fall.** Those every world gives are as many at 1,000 updates as at 16,000, and more
   at 32,000; all the wins not taken that turn are 0.41, 0.40, 0.33 and 0.43 a game. A win in the other
   answer's line is one the same network has to play out, and a weaker one plays out fewer: this is the
   count that weak play does not raise. **Wins not taken are kept as a list of plays, and dropped as a
   count** to hold a network to.
4. The full view at 4,000 has the fewest by every count, half the first recipe's at 32,000 a decision and
   0.63 ± 0.12 of the reading design's at 8,000 without the view; by the games with one it lies near the
   reading design, 64 for 72 and 69. One checkpoint of one seed.

**The count of plays wasted by the table is kept**: it falls by half from 1,000 updates to 32,000 and does
not rise with strength within a recipe. It is not a count of strength, and between designs it says
something strength does not. A few games make much of it: one of 200 has 70 of the 295 decisions of the
first recipe at 16,000 (a monster that attacks into a higher DEF turn after turn), another 43 of the 195
of the reading design at 16,000. The games with at least one such play are the steadier count.

## A strong person's games, both players counted (2027-01-01)

Whether waste is what parts a strong person from the network was not known: all counts above are of the
network against itself. Said before this one was made: a network that clearly wastes more speaks for waste as
the main thing to mend, and one that wastes about as much does not. Counted are 71 games of one person
against the gen 3 networks where people play, most with the look-ahead, 35 of them against the one that sees
the hidden cards. At each choice given at a command, a chain window or a yes or no, the network's five
likeliest others are held to it in two worlds dealt at the decision, and those that leave the same table and
more in both in six others; wasted is a choice beaten in all eight. After either answer `gen-3-preview-3`
plays on at both seats, whoever gave it. 9,450 choices are read, and 199 were not.

| | games | turns with a wasted play, a game | games with one | wasted in a thousand choices |
| --- | ---: | ---: | ---: | ---: |
| the person | 71 | 0.25 ± 0.06 | 24% | 3.7 |
| the network | 71 | 0.28 ± 0.07 | 21% | 5.9 |
| the network, before the look-ahead's rule for waste | 25 | 0.48 ± 0.15 | 32% | 9.2 |
| the network, since that rule | 46 | 0.17 ± 0.06 | 15% | 3.4 |
| the person, in those 46 | 46 | 0.26 ± 0.07 | 26% | 3.8 |

**About as much:** the person 0.03 ± 0.07 fewer a game, game by game. So waste of this kind is not what
parts the two, and since the look-ahead has its rule for it the network shows no more of it than the
person. What the count can lay on the person wrongly is a play whose follow-up the network does not make;
it sees no bad trade on either side, as said below. 20 and 24 wasted plays are too few to tell the kinds
apart.

## Conclusion

- Tables alike but for resources are common, and the count needs no estimate of winning. The network
  people play wastes a play it could have known wasted in 0.68 turns a game, in 45% of its games against
  itself.
- Such a play costs 6.1 points of winning on average. The look-ahead already answers otherwise at the
  costly three in ten; the seven it leaves cost 1.6 points each and are plain to see.
- The count falls as a network learns, and the designs taken for the next generation leave fewer at like
  strength: reading the cards, learned with Muon, a quarter to a third fewer, of the two together; the full
  view fewer again in its one checkpoint.
- It names an answer that is better for certain at each such decision, at a core-minute a game. Nothing
  was trained on them. As a reward it has a cheap way to be earned, and is not proposed as one.

## What it cannot see

- **It counts too little, and seldom too much.** Played on in fresh worlds, 15 of 303 answers marked better
  for certain were behind, by 4.6 points at most. An answer that is better only with a follow-up the network
  does not play is not seen: both lines are played on by its own first choices. In a person's turns a
  first step can look worse by such a check and the step after it better.
- A card given for something the table does not show at the turn's end, or for something worth less than
  the card. Those tables differ, and the play is not marked.
- A card whose place in the Graveyard is its use is told by its text alone, roughly.
- **An effect that lands after the turn the tables are compared at is marked, wrongly.** Time Seal, a card
  of the goat format, skips the Draw Phase of the other player's next turn. Activated in the other
  player's turn it skips the same draw as one kept to the seat's own turn, yet at the next turn's first
  decision its table is the other's less the card. A card-reading goat network at 8,000 updates activates
  it in the other player's turn 104 times in 600 games against itself, 63 of them in the End Phase: 86 are
  marked by the table and 68 in every world dealt again, a fifth of its 340 turns with a play surely
  wasted, which are 272 with those left out. A count of a format is read with its cards of that kind left
  out. On gen 3's lists none of that size was found: of the 111 activations surely wasted in 600 games of
  the reading recipe's network at 16,000 updates the nearest is Cold Wave, four of its 31.

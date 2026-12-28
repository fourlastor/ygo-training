# Does the network hold what would tell its large mistakes from the rule?

**Status:** COMPLETED

**Proposed and agreed:** 2026-12-23, once PPO's own credit was read to point at the search's answers
all along a run that moved to the mistakes ([its record](2026-12-23-credit-along-the-run.md)). A
measurement: no player is trained.

**Last updated:** 2026-12-24 (read whole and closed: nothing that looks at the position alone tells the
large mistakes from the rule; nearly half of what they cost lies in what the same network would do next,
most of it in the same turn. Asked after: the search's answers pay against other networks opposite as
well, 80 to 97% of what they pay against this one, and a bit over half against hand-written pilots;
persons punished batch seven's mistakes about as hard as it would itself; and against a person in the
other seat, in twenty duels, 69 ± 20% of what the search's plays gain still stood two turns on. Put right
on 2026-12-25: it was 84 ± 22% beside play-outs with other cards)

The question: at the moment a network makes a large mistake, does what it works from hold what tells
that decision from the many where the same answer is right? If it does, the policy does not use what
the network knows, and more or other lessons could make it. If it does not, no lesson at that layer
can, and what is wanted is what the network is shown or how it reads it.

## Why

- **It has been supposed, not read.** The credit is right at the mistakes and the odds move away from
  the search's answers all the same, there as at ordinary decisions. From that it was concluded that
  the network does not tell the exceptions from the rule. That is one way to explain it; the other is
  that it tells them and other lessons win.
- **The two ask for different things.** More of such positions to train on helps a policy that can
  tell them. What the network is shown, or a network that reads it otherwise, helps one that cannot.
- **It costs minutes.** The searches are made: 18,028 games of the recipe's network at 16,000 updates
  against itself among the 613 lists ([the search-taught start's](2026-12-19-search-taught-start.md)),
  some 1.2 million decisions searched and 12,000 large mistakes. At each decision up to six answers
  were played on in 8 or 32 worlds, those the search kept as those it left.

## What is compared

- **A mistake:** a decision where the search left the network's first choice for an answer judged ten
  points or more ahead in fresh worlds.
- **Decisions like it:** up to eight, of other games, that offered the same two answers by their kind
  and their card, the same one the first choice, with a deck of the same kind (60 of them), on the
  same player's turn and a turn alike (1, 2, 3 and 4, 5 and 6, 7 to 9, later). The rule, two ways:
  - *agreed:* the search kept the first choice;
  - *right by as much:* it kept it, and in its own worlds the first choice was ten points or more
    ahead of the other answer. A large mistake can only be made while the duel is open, so against the
    first group a classifier can look successful by telling that much is at stake. Against this group
    it has to tell which way.
- **What a classifier is given:**
  - the policy's own odds of the two answers, a number: what the policy makes of it already;
  - the layers the policy's score works from: the state (192 numbers) and the two answers' vectors
    (192 each);
  - the layer before the state: the cards' mean, the history, the question (752);
  - the input itself, each card where it lies as a word.
- **How it is read:** a logistic regression fitted within the sets, so that nothing a set has in common
  counts; fitted on four fifths of the games and read on the others, five times over. The number is how
  often it scores the mistake over a decision like it: 50% is guessing.
- **What it is worth, in points a game.** The same layers read by a small network taught the search's
  leads, those of every candidate at every decision of 13,000 games, whichever way they went. In 4,000
  other games it is followed wherever it puts another answer over the first choice, and what the
  search's own worlds say of that answer there is added up. The policy's own numbers (the chances and
  the value) read the same way are the baseline. That takes in what a set of pairs leaves out: that
  the exceptions are few, and what is lost where a decision only looks like one.

## Readings (fixed on 2026-12-23, before any of it was read)

1. **Is it in there?** Against the decisions right by as much, the linear classifier on the state and
   the answers, beside the odds alone:
   - *In there, unused:* 75% or more, and over the odds by ten points or more.
   - *Not in there:* not over the odds by two standard errors, or under 55%.
   - *Partly:* between.
2. **What is it worth?** The read-out of the same layers, in points a game over the first choice:
   - *Worth going after:* three points or more, what a doubling of the training gives.
   - *Little there:* under one and a half.
   - *Some:* between. The search itself is judged to gain some 14.
3. **Where is it lost?** Told, without a mark: the same two from the layer before the state and from
   the input, and a whole network taught the same leads from the input.

What each would point to:

- *In there and worth going after:* the policy's answers are taught apart from what the network knows:
  its head taught the leads, or duels begun at such positions.
- *Not at the state but in the input:* the network loses it on the way: how it reads the board.
- *In neither:* what the network is not shown, or more games than there are to learn it from. How the
  number grows with the games taught tells the two apart.

## What it holds: the first three, read on 2026-12-23

`analysis/gen-3/separability`: `data`, what was kept of each decision; `out`, what is told here;
`scripts`. 18,008 of the 18,028 games play again to their digests: 1,225,946 decisions with another
answer played on, 11,811 of them large mistakes. 5,505 have decisions like them right by as much, 7,809
decisions like them that the search agreed with.

How often the mistake is scored over a decision like it; 50% is guessing:

| What is read | Right by as much | Agreed | Passing alone: right by as much | agreed |
| --- | --- | --- | --- | --- |
| the policy's own odds | 69.3 ± 0.5% | 53.9 ± 0.4% | 71.3 ± 0.7% | 57.0 ± 0.7% |
| the value | 55.1 ± 0.6% | 63.3 ± 0.4% | 55.1 ± 0.8% | 61.4 ± 0.7% |
| the state | 66.4 ± 0.5% | 70.6 ± 0.4% | 74.5 ± 0.6% | 76.2 ± 0.6% |
| the state and the answers | 66.4 ± 0.5% | 70.6 ± 0.4% | 74.4 ± 0.6% | 76.3 ± 0.6% |
| the same, by a network of two layers | 71.1 ± 0.5% | 73.1 ± 0.4% | | |
| the last layer before the score | 72.6 ± 0.5% | 72.4 ± 0.4% | | |
| the odds, the value and the state | 73.8 ± 0.5% | | 77.5 ± 0.6% | 77.9 ± 0.5% |
| the layer before the state, the answers | 66.1 ± 0.5% | 66.1 ± 0.4% | | |
| the input as words | 60.0 ± 0.6% | | | |

1. **Not in there.** The state and the answers tell less than the policy's own odds. Beside the odds and
   the value the state adds 4.4 ± 0.5 points: the policy makes use of nearly all the network holds.
   - The comparison decides it. Against the decisions the search agreed with, the state leads the odds by
     16.7 ± 0.6 points, at passing alone by 19.2 ± 0.8: that would have been read as knowledge unused.
     What it tells there is that much is at stake. With as much at stake it leads at passing by 3.1 ±
     0.8.
   - Matched on the phase and the chain's length besides (4,843 mistakes) the odds tell 67.5 ± 0.6%, the
     state and the answers 63.3 ± 0.6%, all of them 71.5 ± 0.5%.
2. **Little there.** In the 4,025 games the search gains 15.7 ± 0.4 points a game, at 1.87 decisions. A
   small network taught the leads of 13,000 games from the state and the answers loses 1.60 ± 0.24 where
   it is followed, from the last layer 1.43 ± 0.18; followed only where it reads two, four or eight
   points ahead it gains nothing either. Taught outright to gain, it never leaves the first choice.
   - A large mistake is one decision in 106. Where the first choice is right the likeliest other answer
     costs 5.3 points, where it is wrong the search's is worth 23.5: a correction has to be right one
     time in 5.4. Given all of it, a detector of the mistakes names 10.6% right of as many as there
     are, and 15.5% of the 200 it is surest of (by the kind of the decision alone 4.7% and 4.5%).
3. **Where it is lost: at no layer.** The one before the state tells no more. A whole network taught the
   same leads from the input does no better, and better with more games:

   | Taught the leads | Leads explained | Pairs right by as much | Followed, points a game |
   | --- | --- | --- | --- |
   | a read-out of the network's layers, 13,000 games | 0.39 | 68.0 ± 1.1% | −1.6 ± 0.2 |
   | the network itself, 13,000 games | 0.36 | 68.8 ± 1.1% | −9.9 ± 0.4 |
   | the network itself, 3,000 games | 0.31 | 65.7 ± 1.1% | −13.2 ± 0.5 |
   | one from nothing, 13,000 games | 0.25 | 64.5 ± 1.1% | −21.1 ± 0.6 |

   A perfect reading would explain 0.84: the rest is the noise of eight worlds. So what the search finds
   is not to be had from this many games by teaching it, and the input is not cleared by it either.

**Its value does not see them either.** The credit probe's plays
([2026-12-23](2026-12-23-credit-at-the-mistakes.md)) hold what the network's value said along the duel
after each of the two answers. How far ahead it puts the better one, in points of winning:

| The seat's transactions later | 1 | 2 | 3 | 5 | 10 | the end |
| --- | --- | --- | --- | --- | --- | --- |
| the champion, 454 mistakes | +0.2 ± 0.5 | +2.3 ± 0.6 | +3.8 ± 0.6 | +7.1 ± 0.7 | +9.5 ± 0.9 | +11.3 ± 1.3 |
| 199 decisions it had right | +3.9 ± 0.7 | +4.2 ± 0.7 | +3.8 ± 0.8 | +3.8 ± 0.8 | +4.6 ± 1.1 | +4.3 ± 1.5 |
| `taken`, 453 mistakes | −1.2 ± 0.5 | +1.7 ± 0.6 | +3.8 ± 0.7 | +5.9 ± 0.7 | +8.4 ± 0.9 | +9.3 ± 1.2 |
| 198 decisions it had right | +3.7 ± 0.7 | +3.7 ± 0.7 | +3.8 ± 0.8 | +4.0 ± 0.9 | +4.2 ± 1.0 | +5.8 ± 1.4 |

Where it chooses right it sees the whole of it at once. At a large mistake it sees nothing until the duel
is played on. The value is taught by the duels' results alone, by no chance and no odds, and misses the
same: it is not the policy's lesson that fails there.

## Why not? Three measures more (agreed on 2026-12-23, their readings fixed before any was read)

Three reasons are left: the network is not shown something, one look is too little to work it out, or it
has met too few such positions. On the same games, no player trained:

4. **Does any finished network see them?** Those at hand that read the same input, asked at the 5,505
   mistakes and the 26,515 decisions like them where the usual answer was right by as much: how often
   their first choice is the search's answer at the first (*finds*), and how often it is that same
   answer at the second, where it is wrong (*errs*). The lineage's own: the same run at other points and
   the other arms at 16,000 updates, one with attention across the cards among them. And networks from
   elsewhere: gen 2's student, 37M weights, taught by 512 champions, which takes some 46% from a network
   from nothing of 16,000 updates on lists neither trained on; and batch seven's. (Batch seven was named
   as two networks here, of 37M and of 16M: they are one, made wider without a change of its answers.)
   - *The lineage's own mistakes:* gen 2's student finds the answer at 40% or more, and errs no more than
     ten points above the lineage's arms.
   - *Any network's:* it finds it at no more than ten points above the arms.
   - *Between.*
5. **Does another shape read more from the same games?** The trained network's encoding of each card,
   before they are averaged, with the answers, the question and the history, read by a network taught
   the search's leads of 13,000 games: every card weighed alike, as the network does it (*averaged*);
   the cards and the answers related to one another by attention, in one, two and four layers
   (*related*); four layers of two and a half times the width (*bigger*). Read on the 4,025 others.
   - *The shape is the limit:* a related or a bigger one tells five points more of the pairs right by as
     much than the averaged one, and by two standard errors, or gains a point a game where followed.
   - *It is not:* none tells two points more.
   - *Between.*
6. **Is it what the network is not shown?** The same decisions shown as the champions' networks see
   them (`kept`) and with all a player can tell (`full`), 99% of the games playing again with a pilot
   placing the cards as they were placed, in a build of the library for this alone. A network of the
   champions' shape taught the leads from nothing on each, two seeds a view.
   - *It is:* the full view tells three points more of the pairs, and by two standard errors.
   - *It is not:* under one and a half points more, and two standard errors above it under five.
   - *Between.*

## Read on 2026-12-23: the three measures more

### 4. Any network's mistakes

| Asked at the same decisions | finds | makes the same mistake | errs | tells the pairs by its odds |
| --- | --- | --- | --- | --- |
| its own run at 4,000 updates | 11.4 ± 0.4% | 78.4 ± 0.6% | 6.4 ± 0.3% | 64.2 ± 0.5% |
| at 8,000 | 7.9 ± 0.4% | 84.8 ± 0.5% | 3.1 ± 0.2% | 65.5 ± 0.5% |
| at 32,000 | 12.9 ± 0.5% | 79.4 ± 0.5% | 2.3 ± 0.2% | 73.1 ± 0.5% |
| the eight other arms at 16,000 | 10.6 to 13.0% | 76.8 to 81.6% | 2.5 to 5.1% | 66.6 to 71.1% |
| batch seven | 13.0 ± 0.5% | 75.0 ± 0.6% | 6.3 ± 0.3% | 62.7 ± 0.5% |
| gen 2's student of 256 champions | 13.1 ± 0.5% | 75.2 ± 0.6% | 6.2 ± 0.3% | 63.2 ± 0.5% |
| gen 2's student of 512 | 13.0 ± 0.5% | 75.3 ± 0.6% | 5.6 ± 0.3% | 64.3 ± 0.5% |

(The network the mistakes are of makes all of them and tells 69.3 ± 0.5% by its odds.)

- Gen 2's student finds the answer no more often than the lineage's best arm: *any network's*. The
  mistakes were picked by this network's being wrong, so one that errs elsewhere would find most of them
  for that alone. It does not: it plays the same.
- All fourteen others make the same mistake at 42% of them, and at 62% none finds the search's answer.
- Together the fifteen tell 76.3 ± 0.5% of the pairs by their odds and values, 7.0 ± 0.5 over this
  network's own odds; gen 1's and gen 2's add 1.8 ± 0.4 to what its own say. No lineage at hand has what
  another could learn.

### 5. Not the shape

Each taught the leads from the same 13,000 games, asked on the same 269,860 decisions of 4,025 others:

| Shape | Leads explained | Pairs right by as much | Against the averaged one of its width |
| --- | --- | --- | --- |
| cards averaged, as today | 0.379 | 67.2 ± 1.1% | |
| cards related, one layer | 0.389 | 69.0 ± 1.0% | +1.8 ± 0.8 |
| cards related, two layers | 0.386 | 66.8 ± 1.1% | −0.3 ± 0.7 |
| cards related, four layers | 0.381 | 67.8 ± 1.1% | +0.7 ± 0.8 |
| cards averaged, the wider pair's | 0.374 | 66.6 ± 1.1% | |
| cards related, 8.1M weights | 0.366 | 67.8 ± 1.1% | +1.2 ± 0.7 |

- None tells two points more of the pairs, none gains where it is followed (−0.7 to −1.6 points a game):
  *it is not*. More layers do not tell more than one.

### 6. Not what it is not shown

| Taught the leads from nothing, two seeds each | Leads explained | Pairs right by as much | Followed, points a game |
| --- | --- | --- | --- |
| shown what it keeps (`kept`) | 0.24, 0.25 | 63.9, 62.7 ± 1.1% | −21.1, −20.9 ± 0.6 |
| shown all a player can tell (`full`) | 0.25, 0.26 | 64.8, 62.2 ± 1.1% | −21.1, −20.4 ± 0.6 |

- On the same 268,039 decisions of 4,006 games, the two of each view read together, the full view tells
  0.3 ± 0.9 points *fewer* of the pairs (by seed +0.9 ± 1.0 and −0.5 ± 0.9): *it is not*.
- It explains 0.85 ± 0.16 more of a hundred parts of the leads' spread; the two seeds of the kept view
  are 1.0 apart.
- Beside it, without a mark: the layers of the `taken` network at 16,000 updates, which is shown what it
  keeps, taught the same leads as it is and made wider to read the full view, two seeds each. 67.2 ±
  1.1% of the pairs as it is and 67.9 ± 1.1% with the full view, +0.7 ± 0.4; as much of the leads
  explained (−0.02 ± 0.11 of a hundred parts).

### Beside: more games, and where the mistakes are

**More searched games** teach the read-out of the state and the answers when not to follow, and nothing
of where the mistakes are (read on the same 4,025 games):

| Games taught | Leads explained | Pairs right by as much | Followed, points a game | Mistakes it answers as the search |
| --- | --- | --- | --- | --- |
| 1,000 | 0.32 | 64.7 ± 1.1% | −5.7 ± 0.3 | 5.0% |
| 2,000 | 0.35 | 67.0 ± 1.1% | −4.3 ± 0.3 | 3.9% |
| 4,000 | 0.37 | 67.8 ± 1.1% | −3.5 ± 0.3 | 4.2% |
| 8,000 | 0.38 | 67.5 ± 1.1% | −2.3 ± 0.3 | 4.2% |
| 13,000 | 0.39 | 68.0 ± 1.1% | −1.6 ± 0.2 | 3.6% |

The whole network, its layers taught too, gains a little: from 3,000 games to 13,000, 65.7 to 68.8% of
the pairs and 12.4 to 13.1% of the mistakes.

**It does know where much is at risk.** A detector of the mistakes given the kind of the decision, the
odds, the value and the state puts a mistake over a decision drawn at random 85% of the time. Looked for
only where it is surest, the search would keep:

| Of the decisions | 1% | 5% | 10% | 20% | 30% | 50% |
| --- | --- | --- | --- | --- | --- | --- |
| the search's gain | 13% | 38% | 55% | 74% | 85% | 95% |
| its plays | 2% | 11% | 20% | 35% | 47% | 66% |

Without the state 8, 31, 47, 62, 75 and 90% of the gain. So a search, or practice at such positions,
could be aimed at a third of the cost; which of them are the mistakes is what cannot be told.

### Asked after: are the vectors far enough apart, and what do they hold?

Whether what the network works from could tell such positions apart at all. Distances are in the state's
192 numbers, each by its own spread; any two decisions of the kinds the mistakes come at lie 17.7 apart.

**Far enough apart: yes.** 2,679 mistakes have a twin in their own game: the same two answers, the same
one the first choice, right there by as much.

| Cards that differ | Twins | The state apart, of any two | The odds tell the mistake |
| --- | --- | --- | --- |
| none | 140 | 36% | 72.1 ± 3.8% |
| one | 504 | 54% | 72.4 ± 2.0% |
| two | 283 | 57% | 77.4 ± 2.4% |
| three or four | 529 | 67% | 71.1 ± 2.0% |
| five to eight | 598 | 71% | 73.9 ± 1.8% |
| nine or more | 625 | 78% | 74.7 ± 1.7% |
| of another game (all 5,505) | | 83% | 69.3 ± 0.5% |

For its choice to turn the state must move 2.8 (16% of any two); at 95% of the twins it has moved
further than that, another way. It leans the right way at three twins in four, by far too little: the
log odds of the search's answer are −4.9 at the mistake and −8.2 at its twin (medians).

**What they hold: a summary, not which cards.** The state is made from 752 numbers (the cards' average,
the question, the counts, the history). Whether a given card is in a given place, told between two
decisions of the same deck list, one with it there and one without, by a line fitted on other games; 50%
is guessing:

| | The counts alone | The cards' average (172) | All it is made from (752) | The state (192) |
| --- | --- | --- | --- | --- |
| my hand | 71.0% | 97.7% | 97.8% | 77.7% |
| my monsters | 69.1% | 95.6% | 97.9% | 82.6% |
| my Spells and Traps | 70.1% | 98.0% | 98.8% | 77.8% |
| my Graveyard | 78.8% | 80.5% | 85.1% | 72.9% |
| their monsters | 71.6% | 98.2% | 98.3% | 85.9% |
| their face-up Spells and Traps | 75.0% | 98.9% | 98.8% | 84.3% |
| their Graveyard | 79.0% | 87.1% | 88.1% | 75.1% |

- Averaging the cards keeps them; the step to the state drops them. A network of two layers reads hardly
  more from the state than a line does (78.5, 84.2, 78.2, 73.8, 87.2, 86.0 and 76.1%).
- Neither training nor room: the same run's state holds as little at 4,000 and at 32,000 updates, and
  gen 2's student, whose state is 768 numbers, 81 to 86% of hands and fields. A plain cut to the 192
  widest directions would keep 85 to 92% of them.
- The value, the kind of the question, the phase and the counts make up 45% of the state's spread.
- *Not shown to be what hides the mistakes.* At the 361 twins one or two cards apart where the state
  tells the card that differs the odds tell the mistake 71.2 ± 2.4% of the time, at the 93 where it does
  not 78.5 ± 4.3%.

### Asked after: could a pilot's rules tell them, and what is being missed?

Some thirty pairs of positions were read as a player would, then what separates them was put to the
test.

**Where they are.** 79% of the 11,811 large mistakes come on the seat's own turn: 61% of all are its
Main Phase, where another play was better, 11% cards passed on, 4% its Battle Phase. 14% are cards
passed on in the other player's turn; 7%, on either, are cards activated that should have been kept.

Of the passes where the choice is worth ten points or more either way, 1.6% are wrong. By the moment:

| The seat passes when | Wrong | Of the wrong passes | Of the passes |
| --- | --- | --- | --- |
| on its own turn, the other player has just answered it | 9.9% (220 of 2,226) | 7% | 1% |
| the other player has just Summoned, their Main Phase | 6.1% (541 of 8,844) | 18% | 5% |
| it is its own Draw Phase | 4.4% (525 of 12,053) | 18% | 6% |
| the other player has just activated, their turn | 4.2% (458 of 10,850) | 15% | 6% |
| anything else | 0.8% (1,218 of 155,960) | 41% | 82% |

A lethal attack coming is not what is missed: 17 of the 767 wrong passes of the other player's Main
Phase with no chain open are of that kind.

**A pilot's rules find the moments, not the answer.** Ninety facts the writer of a pilot would work out
(who can defeat whom, what each side can Synchro or Xyz Summon, what was just Summoned, whose card a
chain ends with and what it points at), boosted trees over them, taught on four fifths of the games and
asked on the fifth which of two like positions is the mistake:

| Of 5,505 mistakes, each beside decisions right by as much | Told |
| --- | --- |
| the facts | 67.5 ± 0.5% |
| the facts, and each card's own record | 68.7 ± 0.5% |
| the network's own odds | 69.3 ± 0.5% |
| all the network holds | 73.5 ± 0.5% |
| all of it, and the facts | 74.9 ± 0.5% |

The surest rule a small tree finds, on games kept aside, marks passes of which 13% are wrong. Answering
wherever it says so loses 15 points of winning each time.

**What tells them is the rest of the turn.** Both answers were played on in four fresh worlds, the other
seat always this network, the rest of the seat's own answers by it or by gen 2's 37M; 198 mistakes and
79 decisions right by as much. The search's answer less the first choice, in points of winning:

| The rest of the turn by | The rest of the duel by | Mistakes | Right decisions |
| --- | --- | --- | --- |
| this network | this network | +17.9 ± 2.0 | −17.4 ± 4.0 |
| this network | gen 2's | +17.2 ± 1.8 | −14.2 ± 4.0 |
| gen 2's | this network | +11.5 ± 2.0 | −16.8 ± 4.2 |
| gen 2's | gen 2's | +9.5 ± 1.9 | −15.8 ± 3.6 |

- A right decision is right whoever plays on. Of what a mistake costs nearly half hangs on who plays on,
  and most of that on who plays the rest of the same turn: 7.1 ± 1.5 points, against 1.4 ± 1.7 for the
  duel from there. It is so on the other player's turn as on its own (6.8 ± 3.1 and 7.1 ± 1.8).
- So the network has the plays that make the better answer good, and makes them once it has begun; it
  does not begin. Of 127 mistakes of the Main Phase, in 45% its own first choice still follows later in
  the turn when the better answer is played first: a step left out, not a choice between two.
- With the recipe's network of 32,000 updates in the seat for the whole duel the mistakes are worth
  +12.8 ± 2.0, right decisions −21.2 ± 3.4: a stronger player of the same line makes up for part of them
  too.
- The boards at the end of the next turn, one answer's against the other's, tell a mistake from a right
  decision in 88 ± 2% of pairs, those of the turn itself in 82 ± 3%; with gen 2's in the seat 78% both.
  The mistakes were found by playing on, so that it tells them is no surprise; that a turn is enough is.
- One case: it faces Trishula with Reborn Tengu on the field, Giant Trunade Set, Monster Reborn and One
  for One in hand. It opens with Giant Trunade and its turn ends on Brionac. With Monster Reborn first,
  on the other player's Genex Neutron, it goes on to make a Trishula of its own and Catastor, judged 34
  ± 9 points better. It gives that opening 0.01%.

### Asked after: is it that the better play is seldom tried?

The better play's chance is 2.1% at the median mistake, under 1% at 41% of them and over 10% at 28%. If
it is learned from being tried, further training should move the odds most where it is tried most. How
far the log odds of the search's answer against the first choice have moved at the 5,505 mistakes, less
the same at the decisions like them right by as much. Networks of the same training, seven arms at
16,000 updates, show what picking the mistakes where this network is wrong does by itself:

| Its chance at 16,000 updates | Mistakes | The arms, 16,000 | The same run, 32,000 | What the training adds |
| --- | --- | --- | --- | --- |
| under 0.1% | 1,543 | +0.78 ± 0.06 | +1.45 ± 0.08 | +0.67 ± 0.08 |
| 0.1 to 1% | 1,133 | +0.62 ± 0.06 | +1.21 ± 0.09 | +0.59 ± 0.08 |
| 1 to 5% | 1,008 | +0.70 ± 0.07 | +1.24 ± 0.09 | +0.54 ± 0.09 |
| 5 to 15% | 802 | +0.63 ± 0.08 | +1.15 ± 0.10 | +0.53 ± 0.10 |
| 15 to 50% | 1,019 | +0.79 ± 0.07 | +1.27 ± 0.09 | +0.47 ± 0.09 |

- **It is not.** 16,000 updates more add half a unit at every level, no more where the better play is
  tried one time in three than where under one in a thousand. What they teach there comes from
  elsewhere, and trying the play by force is not what is wanting.
- It is slow. The median one of them lacks 4.3 units, the middle half 2.0 to 7.2. The choice turns only
  where it was near: at 15 to 50% the better play now comes first at 43.1% of them against the arms'
  37.9% (+5.2 ± 1.5), below that no more often than the arms'. Right decisions are kept better at every
  level (1.7% turned wrong against 2.5%).

### Asked after: is it the opponent?

The search plays its answers on with this network in both seats, so that a better play might be one only
because the search knows how this opponent answers. The other seat was given to other players, the
seat's own answers still this network's: 899 of the search's 33,942 changed answers drawn at random,
each and the first choice it replaces played on in four fresh worlds to the end. The pilots are the
list's own kind's in half of the play-outs, the general one in the rest. The judge had given the changed
answers +8.7 points each. In points of winning:

| The seat's own answers by | The other seat's by | First choice | The search's | Gained | In log odds |
| --- | --- | --- | --- | --- | --- |
| this network | this network | 47.5 | 56.5 | +9.0 ± 0.9 | 0.36 ± 0.04 |
| this network | the same run at 32,000 | 45.5 | 54.2 | +8.7 ± 0.9 | 0.35 ± 0.03 |
| this network | batch seven | 56.3 | 64.0 | +7.6 ± 0.8 | 0.32 ± 0.04 |
| this network | gen 2's 37M | 55.1 | 62.3 | +7.2 ± 0.8 | 0.30 ± 0.04 |
| this network | hand-written pilots | 72.1 | 77.1 | +5.0 ± 0.8 | 0.26 ± 0.04 |
| gen 2's 37M | gen 2's 37M | 51.1 | 54.6 | +3.4 ± 0.8 | 0.14 ± 0.03 |

- **It is not, against any network.** 80 to 97% of what the search's answers gain stands with another
  network opposite, and the judge is confirmed: fresh worlds give +0.3 ± 0.8 more than it did.
- **Against the pilots a bit over half stands,** 4.1 ± 1.0 points less. The network wins 72% of those
  duels at its first choice already, which leaves less to gain; in log odds, where that does not count,
  it is 0.10 ± 0.05 less, about a quarter. The answers may lean a little towards an opponent that
  plays as the network does.
- **Who plays the seat's own answers on counts for more than who sits opposite:** with gen 2's 37M in
  both seats +3.4, where with it opposite alone +7.2.
- Those judged ten points or more ahead (+23.6) gain +20.9 ± 1.7 with this network opposite, +17.4 to
  +18.5 with the others and +10.0 ± 1.4 with the pilots.

### Asked after: do persons punish them?

A mistake against the network's own play may be none against a person who does not see it. Batch
seven's 7M network met persons on the web client: 146 of the recorded games
([the ladder's](2026-11-27-series-against-persons.md)), those of its stall deck left aside, all told
again as they were played. Its own search was asked at its decisions there, 7,599 in 137 games, the
network in both seats as in the searched games. Where the search would have answered otherwise, 571
times, both answers were judged in 32 fresh worlds, and the game that was played was set beside them:
what the network's value says of it two turns on.

| Points of winning, two turns on | All 571 changes | The 206 the screen put ten points or more ahead |
| --- | --- | --- |
| the better answer over the one given, the network in both seats | +8.8 ± 1.0 | +16.8 ± 1.6 |
| the game with the person, over the same answer with the network opposite | +2.4 ± 0.9 | +2.1 ± 1.3 |
| the same at the decisions the search left alone | +1.3 ± 0.6 | +1.3 ± 0.6 |
| of the better answer's lead, what the person let the network keep | 13 ± 11% | 5 ± 8% |

- **Persons punish them about as the network would,** on their own turn as on the network's (9 ± 13% and
  16 ± 14% kept).
- It is read from the network's own value, two turns on. By who won in the end 14 ± 53% is kept: too few
  games to say.
- It says what the mistakes cost against persons. What the better answer would have gained against them
  no recorded game shows.

### Asked after: does the better answer hold against a person?

What no recorded game shows, a person can: seated across from the network in duels under way, from
right after its own play or right after the search's, and not told which. The person plays a
Blackwing list, a deck they know, against the network the games were searched with. Of the positions
judged 40 points or more apart that left something to play, twenty where the real cards turn a loss
into a win were taken, judged again in 64 fresh worlds: ten are handed out after its own play, where it
wins 27% of those worlds against itself, and ten after the search's, 74%. Three more are practice.

Fixed on 2026-12-23 before the first of the twenty is played, the three of practice won by the person:

- *By who wins:* the network's share from the search's play less its share from its own, +47 ± 18 points
  if the search is right about this person, 0 if the play does not matter.
- *By how the duels stand two turns on,* as in the persons' games above, for a person who wins nearly
  all whatever the play: what the network's value says of them from the search's play less from its
  own, as a share of the same difference in its own play-outs from those positions. A duel over by then
  counts as it ended. *It holds:* two standard errors over nothing. *It does not:* under half, and two
  standard errors under the whole. *Otherwise* not told.

All twenty were played, and **it holds**:

| The duel goes on from | The network won | In its own play-outs | Its chance two turns on | In its own play-outs |
| --- | ---: | ---: | ---: | ---: |
| its own play | 2 of 10 | 27% | 26% | 30% |
| the search's | 6 of 10 | 74% | 61% | 73% |
| the search's less its own | +40 | +47 | +35 | +42 |

- *Two turns on* 84 ± 22% of the difference still stood, 19 of the 20 duels not over by then: 69 ± 20%
  once set beside the same cards (below).
- *By who won,* +40 points where +47 ± 18 were to be expected. Twenty duels say little by themselves:
  luck alone would split them so one time in twelve. The search's account of them is 9.7 times as
  likely as one share for both plays.
- *Beside the persons' recorded games:* there a mistake cost about what the network's own play said it
  would, here the better play gains about what it said. What the search says a large mistake is worth
  does not hang on the network answering itself.
- In seven of the twenty the network's own play was to pass where the search used a card.
- **Put right on 2026-12-25: the play-outs above are with other cards.** They are of fresh worlds, and the
  twenty were picked where the real cards turn a loss into a win, which are the cards the person played
  against. Played on by the network in both seats with the cards as they lay, the duels stand at 25% and
  76% two turns on, 51 points apart where the person's stand 35: 69 ± 20% held, and by the reading fixed it
  holds still. By who won, the network against itself loses all ten from the one play and wins all ten from
  the other, being picked so: 40 of those 100 points are left against the person
  (`analysis/gen-3/separability/scripts/two_turns_on_same_cards.py`).
- One person, one deck of theirs, and positions picked for a play that decides the duel with the cards
  as they really lay. The chance two turns on is the network's own word.

## What it says

- **Nearly half of what a large mistake costs lies in what the same network would do with the better
  play, most of that before the turn is out.** It makes those plays once the first of them is made for
  it, and seldom makes that first one: its chance is 2.1% at the median mistake, under 1% at 41% of them
  and over 10% at 28%. It judges a play without what it would itself do next. That is read from what the
  mistakes are, not from why they are learned: the measures here do not say what in the training leaves
  it so.
- **Nothing that looks at the position alone tells them from the rule** by enough to be followed: not
  the network's layers, nor any other network at hand, nor another shape taught the search's leads, nor
  all a player can tell, nor the rules a pilot could be given. It fits that the search's answers,
  taught, did not carry over to new games ([2026-12-22](2026-12-22-search-imitation-16m.md)); that they
  failed for this reason is not shown.
- **Playing on tells them, and within a turn or two.** The search does no more than that, and reads the
  same network's value there.
- **They are not mistakes against itself alone.** What the search's answers gain stands at 80 to 97% with
  another network opposite and at a bit over half with hand-written pilots, and persons punished batch
  seven's about as it would itself. Against a person in the other seat, 69 ± 20% of what the better plays
  gain still stood two turns on.
- **What is known to move them is more of the plain training,** slowly: half a unit of the log odds in
  16,000 updates, where the median one lacks four; as fast where the better play is hardly ever tried as
  where it is tried often. So no more exploring is asked for, as PPO's own credit said before
  ([2026-12-23](2026-12-23-credit-along-the-run.md)).
- **Where they are likely is known** well enough to aim at: a tenth of the decisions holds 55% of what
  the search gains, a fifth 74%.

What it leaves to try, none of it agreed: duels begun at such decisions, for more of the lessons that
move them in as many duels; a network that takes several passes before it answers; the search itself,
aimed.

## Answers given by habit (2026-12-28)

A person who beat the first generation's network named attacks it let go on into a stronger monster. Are
there more questions it always answers alike? In all 18,008 searched games, the answers it was offered 300
times or more, by their words: how often each was its first choice, and what the search found where it
chose otherwise, judged again in fresh worlds. Looked for in the games themselves, with no reading fixed
before.

- **Such habits cost little.** What it answers the same way 95 times in 100 or oftener holds 1.7% of all
  the search gains (16.5 points a game), and what it takes less than once in 200 another 1.6%. Large
  mistakes are not habits: they lie where it does now one thing and now another.
- **It lets an attack go on whatever stands there now.** The engine asked whether to go on with an attack
  317 times with no chain open, and it went on 316 times. At 28 of them every monster there was stronger
  than the attacker: stopping was worth 12.0 ± 2.3 points.
- **It spends a defence that works once on the first attack that comes.** Gorz, summoned at the first
  damage taken, 99.6 times in 100; and XX-Saber Fulhelmknight, which stops one attack while it is face-up,
  every time. Where no monster of the attacker's side is stronger than the one attacking, waiting is worth
  0.12 ± 0.06 and 0.31 ± 0.12 points a time. Where a stronger one stands beside it, 2.25 ± 0.35 (616 times,
  in one of seven of which the search waited) and 1.90 ± 0.60 (169 times). Over every card and effect used
  on an attack: 0.33 ± 0.03 for 1.02 ± 0.11, 0.18 points a game in all.

The two are of one kind: a comparison between two cards of the board, the attacker and what stands before
it or beside it. The network has them only within the mean of all the cards.

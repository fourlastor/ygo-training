# Can a network be pushed from its usual turns to others that are as good or better?

**Status:** COMPLETED: neither way makes another player of it, nor a better one; both are closed

**Proposed:** 2026-12-31. The network plays a better turn than its usual one once in 200 tries. Two ways to
have it leave the usual turn more often: a price on ending a turn as an ordinary network ends it, and
unusual turns tried and paid by the duel's result alone.

**Last updated:** 2026-12-31

## Question

Does a network trained so play another way than the plain one of its recipe and age, making fewer of the
same large mistakes, and is it as strong or stronger for it?

## What is known

- Of 598 turns searched whole, the best of the turns the network draws itself is worth 3.31 ± 0.37 points
  more than the turn of its first choices, where the unseen cards are dealt again. It draws that turn once
  in 200, its usual one once in 12. One decision put right gives 2.37 ± 0.31 of it
  ([2026-12-28](2026-12-28-do-winning-lines-hold.md)).
- A lead of 3 points is as large as the error of some 280 duels' results from one position. A network that
  tries the turn once in 200 would have to come back there more than 50,000 times to see it.
- Its unlikely answers forced one at a time cost 2.7 points and changed nothing else
  ([2026-12-26](2026-12-26-what-learns-faster.md)), and counted ten times over in a champion 3.3 points
  ([2026-12-25](2026-12-25-what-changes-the-play.md)).
- A reward for cards kept was earned by leaving a trap in the hand
  ([2026-12-29](2026-12-29-a-credit-for-cards-kept.md)). A price has to be read for its cheapest way first.
- The correction for waste halves what the network wastes and leaves its large mistakes as they were
  ([2026-12-30](2026-12-30-a-correction-for-waste.md)). It is in neither arm here: one change at a time.
- Networks that read the cards part by themselves from the older one's mistakes as they train. So
  *different* is told beside a plain network of the same recipe and age, never by a fixed number.

## A price on the usual end (`train --usual-penalty`)

At one in eight of the learner's own turns, drawn by the duel's seeds, the turn is played four times over
from its first command, in the duel as it is dealt, by ordinary networks in the learner's seat: the network
the run began from, and once the run has kept one, its own latest past self, two plays each. The other seat
answers as it would. Then the duel goes on with the learner's own turn, and the tables are compared as the
turn ends: how much the learner's holds that each ordinary one does not, against how much the ordinary ones
hold that the others do not. The turn's decisions are credited with the difference, at a price. An ordinary
network would earn nought by it on the whole, wherever it stood. Neither what came before the turn nor the
value is told of it, and what the plays saw goes to the credit alone, never to a network.

What counts as new on a table: a monster of its own, by its name; a Spell or Trap of its own face-up; a
monster of the other player's gone; damage, half a card for each 1,000, a card at most. Two such are a turn
wholly unlike.

### The cheapest ways to earn it

Written down before any of it was built, since a network finds them if they are there.

| the cheap way | what stands against it |
| --- | --- |
| The same plays in another order, another zone, another copy of a card, another battle position | Only the end of the turn is read, by names; zones and battle positions are not in it |
| The whole hand Set: every card a new one on the table, and the cheapest way of all | A Spell or Trap Set counts for nothing, and a monster Set for no more than the same one Summoned. The first draft counted them; seen before a line of it was run |
| Playing less: a card held, the turn passed | Less on the table is not new. The hand is not counted at all |
| Cards spent for nothing, which would fill the Graveyard with new names | Its own Graveyard and banished cards are not counted |
| Walking into the other player's Traps, whose cards then go | Of theirs only monsters gone from the field count |
| Whichever monster is not the usual one, every turn | Not stopped at once. The ordinary turns come to be played by its own past self too, so that half of it stops paying within some hundred updates; the other half goes on paying for being away from where it began. **Read:** the strength, and the monsters Summoned |
| More turns, each with its price | A turn's credit goes to that turn's own decisions, not to those before it. **Read:** the length of duels |
| Not winning where the ordinary networks win, a table being newer than a duel that is over | A turn in which the duel ends, in its own play or in an ordinary one, is not counted |
| Toying once the duel is decided | No turn begun with a value past 95 or under 5 points of winning chance is counted |
| Playing plainly worse, and different for it | The price is off while the learner scores under 48% in its training duels against the network it began from. **The weak point:** a plain network gains some points over its start in as many updates, so 48% leaves room to lose them all. **Read:** the strength beside the plain network as old |

*What it comes to, tried on 311 turns of the network the run begins from:* a turn is new by 0.23 beside the
ordinary ones, those by 0.22 beside each other: nought on the whole, as it should be. 43% of its turns end
as all four ordinary ones do. At a price of 0.2 the credit of a turn spreads by 0.04 about nought, beside
0.36 for PPO's own advantages, and a turn wholly unlike the usual one earns at most 10 points of winning
chance where it is priced: a point and a quarter for every turn, priced or not.

## Unusual turns tried (`train --odd-share`)

At one in eight of the learner's own turns, drawn by the duel's seeds, eight turns are run through from the
first command: one of its first choices, seven drawn from its own chances at a temperature of 2. They are
run through in another world, what the seat cannot see dealt again: in the duel's own, a turn that a hidden
Trap undoes would be left aside for what no player knows, and the network taught that such turns are safe.
The one that ends least like the others is then played in the duel, answer by answer as the line had it.
Left aside are those that end like the turn of first choices, and those that the network's value, read as
the next turn begins, puts more than 5 points under it. A command the duel does not offer ends the line,
and the network goes on by itself; a question the line did not meet is the network's. A turn begun with a
value past 95 or under 5 points is left alone.

Being unusual is never paid. The odd turn's decisions are learned from the duel's result as any others, by
the chance the network gave them. What came before it is not judged by it: both seats' credit is cut there,
as if the duel had stopped at the value of that position, and the value is not taught by the turn itself.
So there is nothing to earn, and nothing to cheat; the worst is that nothing changes.

*The first dose was too weak to tell anything.* One turn in sixteen, eight runs at the network's own
chances: a turn is then tried at most one and a half times as often as the network already plays it, since
it is found among as many of its own draws. PPO sees some 6,000 of its own turns an update without it, the
unusual ones among them. So the share is doubled and the runs are drawn at a temperature of 2, which costs
nothing. Counted on some 330 turns of the network the run begins from, run through at each:

| the runs drawn at | a turn was tried in | the turn tried, by the network's own chances, in the middle | the usual one |
| --- | ---: | ---: | ---: |
| a temperature of 1 | 75% | once in 276 | once in 16 |
| 1.5 | 83% | once in 848 | once in 13 |
| 2 | 83% | once in 1,962 | once in 17 |

At 2 four in ten of the runs that end otherwise lie more than 5 points under the usual turn, for three in
ten at 1: they are left aside. The turns tried are other plays and not a hand put down: they leave 2.05
cards in the hand for the usual turns' 1.87, 1.42 monsters for 1.32 and 1.44 cards Set for 1.70.

## Protocol

*The runs* (`experiments/commands/lists-pushed.sh`), on the 613 tournament lists of 2011 that gen 3 is for:
the newest design (Muon, answers that read the cards, the full view) from its own network after 4,000
updates, for 2,000 updates and then for 4,000, once with each way; beside that run's plain networks after
6,000 and 8,000. One change at a time: the correction for waste is in neither. In its first 2,000 updates
neither meets past selves, as every run begun from another; the one with a price meets the network it began
from in 26 of its 520 duels an update, which its switch reads.

*What it costs.* Timed on one run of a ring's four alone, beside another program on the card: an update's
games take 1.5 to 1.7 times as long with a price and 2.2 to 2.7 times with unusual turns, most of it the
engine's; the pass takes as long as before. In a ring a part of that is hidden behind the other runs'
passes: its pace is read in the run's first minutes.

*What each update tells.* With a price: how new its turns are and the ordinary ones, how many end as all of
them do, its share against the network it began from and whether the price is on. With unusual turns: how
many were tried, their chance and the usual turn's, and the advantage they came to, so whether they won
more than the network expected.

*The measures*, after 1,000 and 2,000 updates, then 3,000 and 4,000:

- *Strength:* 2,452 games against each of the two plain networks, over two seeds of the lists' suite.
- *Play:* the answers of each network to the same 5,000 searched decisions. The plain one after 6,000 makes
  63.7 ± 0.4% of the large mistakes again and keeps 97.5 ± 0.1% of what was right; after 8,000 62.5 ± 0.5%
  and 97.6 ± 0.1%. A younger network of another recipe makes 58.6% again and keeps 92.6%: that is weaker
  play, not another.
- *Own large mistakes a game* over 600 of its duels searched twice, on two sets of deals, read together.
- *The cheap ways:* cards in the hand as its own turns end, the length of duels, cards and effects played,
  monsters Summoned and cards Set.

## Readings, fixed before the runs

Beside the plain network trained as long.

1. **Is it another player?** *It is* where it makes at least 5 points fewer of the large mistakes again and
   keeps what is right within a point of the plain one's. Fewer than 2 points: *it is not*.
2. **Is it as strong?** *As strong* at 48.5% or more; *stronger* at two errors over 50 or more, 52.0%.
3. **Does it err less of its own?** *Less* at 0.10 large mistakes a game under and by two errors, over the
   two searches; *no less* under 0.05.
4. **Was the price cheated on?** *It was* where, against the plain network, its duels last a fifth longer,
   it ends its turns with 0.3 cards more or fewer in hand, or Sets a third more; or where the price was off
   for more than a fifth of its updates.

*Expected.* With a price: another player one in two, stronger one in fifteen. With unusual turns: another
player one in six, stronger one in ten.

*What is decided.*

- *Another player and as strong:* it is what the last network of gen 3 was waiting for. It is taken, with
  the correction for waste, and tried from nothing before that.
- *Another player and weaker:* once more at half the price, or for unusual turns with those allowed 2
  points under the usual one and not 5.
- *Not another player:* once more at twice the price; unusual turns are not tried again.
- *Cheated:* the way found is closed, and that is its second try.

Two tries at most each. With neither taken gen 3 goes on with the plain recipe and the correction, and the
way to another play is the look-ahead's.

## A price of 0.2, after 2,000 updates (2026-12-31): as strong, and the same player

| | with the price, 6,000 | plain, 6,000 | plain, 8,000 |
| --- | ---: | ---: | ---: |
| the large mistakes made again | 64.3 ± 0.4% | 63.7 ± 0.4% | 62.5 ± 0.5% |
| what was right kept | 97.4 ± 0.2% | 97.5 ± 0.1% | 97.6 ± 0.1% |
| its games against that one (19,616 each, ± 0.4) | | 50.2% | 48.5% |

1. *Not another player.* It makes the same mistakes as often as the plain network of its age, where 5
points fewer were asked.

2. *As strong*, and no stronger.

3. *It errs no less of its own.* Over two searches of 600 games each, at the same standings, it makes 0.654
large mistakes a game for the plain network's 0.602: 0.052 ± 0.034 more, where 0.10 fewer were asked. The
first search has 0.021 ± 0.050 more and the second 0.079 ± 0.046.

4. *Nothing cheated.* In 600 duels against the plain network on ten of the lists it ends its turns with
0.07 ± 0.06 cards fewer in hand, with 0.05 ± 0.05 monsters more, and Sets 0.05 ± 0.02 more a turn, 6%; its
duels against itself last 12.1 turns for the plain one's 13.2. The price was off in 2 updates of 100.

*Why.* The price moved next to nothing. A turn of its own was new by 0.246 beside the ordinary ones in its
first 400 updates and by 0.254 in its last, those by 0.227 and 0.245 beside each other: what little it came
to do otherwise its own past self did too. By its size that could be told before. A turn wholly unlike the
usual one earned 1.25 points of winning chance, the turns not priced counted in, and one unlike it by a
tenth an eighth of a point, where a large mistake is ten points and more.

## The second price is 0.8, not 0.4 (written on 2026-12-31, before it is run)

The readings asked for twice the price. Twice next to nothing would leave the same doubt, whether the way
is closed or the dose too small, and it is the last try. At 0.8 a turn wholly unlike the usual one earns 5
points, enough to give up a turn as good for another nearly so, and still under what a large mistake costs.
The run on to 4,000 updates at 0.2 is not made; its time goes to this one. All else is as it was: the
start, 2,000 updates, the measures, the readings and the switch at 48%, which is now likelier to be used.

*What is decided then.* Not another player, or cheated: the way is closed. Another and as strong: as the
readings say. Another and weaker: 0.4 is run, as the half that case asks for, and nothing after it.
*Expected:* another player, one in four; as strong besides, one in fifteen; the price off for more than a
fifth of its updates, one in three.

## The first run of unusual turns broke, and its repair (2026-12-31)

The run with `--odd-share 0.125` stopped itself after 320 of its 2,000 updates: a gradient was no longer a
number. It had been spoilt since update 164. Until then no update's gradient had a norm over 5.6, in any of
the ring's four; in the second half of the run 35 of 40 lines of the metrics hold one over 10 in one of
them at least, up to 7 x 10^16. Its networks are not measured, and nothing is gone on from them.

*Why.* An answer is learned from by how much likelier it has become than when it was played. Where it won,
PPO stops counting at a fifth more; where it lost, it never stops. An answer the network plays by itself is
as rare in its duels as its chance, and the two make up for each other. A turn drawn at a temperature of 2
is not: an answer with a chance of one in a million is played now and then, loses, and if the network's
other steps have meanwhile raised it to one in a hundred it counts ten thousand times. That one answer is
then the whole of the update. It is how the floor of 2026-11-30 broke
([2026-12-03](2026-12-03-floor-by-chance.md)), and should have been seen before this run. The trials of the
code were too short to show it.

*What is changed*, both in `usual.py`'s words: no answer under one in a thousand by the network's own
chances is drawn for a run, nor followed in the duel (`train --odd-least 0.001`); and a decision of an odd
turn that came out under what was expected counts three times its advantage at most, the bound of the
floor's repair (`ppo.DUAL_CLIP`). The floor's other rule, that a loser counts only by its chance, is not
taken: a winner would then count more than a loser as good as it, and being unusual would be paid.

*What it does to the turns tried:* next to nothing. Of the same 335 turns run through, one is tried in 82%
for 83%; in the middle the network plays it once in 1,458 times for once in 1,962.

## A price of 0.8, after 2,000 updates (2026-12-31): the same player still, and the way is closed

| | with the price, 6,000 | plain, 6,000 | plain, 8,000 |
| --- | ---: | ---: | ---: |
| the large mistakes made again | 63.5 ± 0.5% | 63.7 ± 0.4% | 62.5 ± 0.5% |
| what was right kept | 97.5 ± 0.1% | 97.5 ± 0.1% | 97.6 ± 0.1% |
| its games against that one (19,616 each, ± 0.4) | | 49.7% | 48.3% |

1. *Not another player.*

2. *As strong*, and no stronger.

3. *It errs no less of its own.* Over two searches of 600 games each, read as those of the first price
were, it makes 0.587 large mistakes a game for the plain network's 0.566: 0.021 ± 0.031 more, where 0.10
fewer were asked. The first search has 0.029 ± 0.042 fewer and the second 0.070 ± 0.045 more. The plain
network's rate is of the same searches as beside the first price; it differs from the 0.602 there because
each pair is read at the standings of its own two networks' games.

4. *Nothing cheated.* In 600 duels against the plain network on ten of the lists it ends its turns with
0.17 ± 0.06 cards fewer in hand and Sets 0.03 ± 0.02 more a turn; its duels against itself last 12.0 turns
for the plain one's 13.2. The price was off for 1 update in 70.

*Why.* The price was there to be earned, and hardly was. Of its turns 39% ended just as an ordinary one in
the first 400 updates and 36% in the last; a turn of its own was new by 0.253 beside the ordinary ones, and
at the end by 0.267, where those went from 0.211 to 0.237 beside each other. Four times the price moved the
turn's end by a hundredth more than the first had. What is priced is where a turn ends, and that is paid to
all its decisions alike; whether a dearer price still, or a longer run, would come to more is not known,
and two tries were what was given to it.

## Unusual turns, after 2,000 updates (2026-12-31): the same player, and no stronger

| | with unusual turns, 6,000 | plain, 6,000 | plain, 8,000 |
| --- | ---: | ---: | ---: |
| the large mistakes made again | 64.3 ± 0.5% | 63.7 ± 0.4% | 62.5 ± 0.5% |
| what was right kept | 97.7 ± 0.1% | 97.5 ± 0.1% | 97.6 ± 0.1% |
| its games against that one (19,616 each, ± 0.4) | | 49.2% | 47.8% |

The mended run ended with every update calm: no gradient of the four runs had a norm over 1.2, and the
bound held 1 loser in 200.

1. *Not another player.* By the readings unusual turns are not tried again.

2. *As strong* by the mark, and no stronger.

3. *It errs no less of its own.* Over two searches of 600 games each it makes 0.624 large mistakes a game
for the plain network's 0.561: 0.063 ± 0.034 more, where 0.10 fewer were asked. The first search has none
apart (0.002 ± 0.046 fewer) and the second 0.128 ± 0.046 more.

4. *Nothing cheated.* Against the plain network it ends its turns with as many cards in hand (0.01 ± 0.07
fewer) and Sets as often (0.01 ± 0.02 less a turn); its duels against itself last 11.3 turns for 13.2.

An unusual turn was tried in 72% of the turns that were run through. By the network's own value the one
tried ended 0.06 better than its usual turn, some three points of winning chance, those far under it having
been left out; in the duels they came out as the value had expected (0.01 under it, and over it in half of
them). So they cost the network little and taught it nothing new.

## What it comes to (2026-12-31)

Neither is taken. Three runs of 2,000 updates each, two of the price and one of the unusual turns, repeat
the large mistakes as often as plain training does (63.5 to 64.3% for 63.7), keep what was right, are no
stronger (49.2 to 50.2% against the plain network of their age) and make no fewer large mistakes of their
own. Nothing was cheated on. The price did not move where a turn ends, and the turns tried came out as the
network's value had said they would, so there was nothing in them to learn from.

What was not tried: a longer run, a price over 0.8, a start from nothing, and a network's turns judged by
anything but its own duels. By the readings gen 3 goes on with the plain recipe and the correction for
waste, as far as that stands ([its record](2026-12-30-a-correction-for-waste.md)), and the way to another
play is the look-ahead's.

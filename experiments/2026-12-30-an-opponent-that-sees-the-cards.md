# An opponent that sees the cards

Status: COMPLETED

## Why

Every network so far comes to much the same large mistakes, whatever deck it plays and wherever it begins:
a run begun from a copy of pilots who made half of them made two thirds after a thousand updates of
self-play, as one from nothing does ([2026-12-29](2026-12-29-a-start-from-pilots.md)). Opponents have not
changed it. Pilots are too weak to punish ([2026-12-24](2026-12-24-early-pilots.md)); exploiters gain by
playing their own list better, not by the holes of the one they beat
([2026-12-26](2026-12-26-exploiters-in-training.md)); and a pilot that sees the hidden cards gains 3 points
by it, not knowing what to do with them ([2026-12-27](2026-12-27-a-pilot-that-cheats.md)).

A strong player does know. Looking ahead from the hidden cards as they truly lie the network wins 82.8 ±
3.5% against itself where looking ahead from cards dealt again it wins 64.1 ± 4.2% (192 games each, the
module of the site, `crates/ygo-ahead`). That one is far too slow to train against. A network that is shown
the hidden cards is as fast as any other.

## The seat

`train --seat-view sighted`, checkpoint format 24 (`SeatSetup::sighted`): the network's seat is shown its
decisions as the training-only critic is told them, with nothing hidden but the Decks' order, in the arrays
every network reads. So a trained network can go on from its own weights (`tools/widen_checkpoint.py
--seat-view sighted`). The other seat is shown what it always is, and the duel is the same to its digest.
It cheats, so it is for training and its measures only: it is refused a seat in a room of EDOPro and is
exported nowhere, and no world is dealt for a search of its own.

## What is run

On goat's twelve lists, where a run is short. Both arms go on from the network from nothing after 8,000
updates, that network held in the other seat, a ring of four with Muon, 2,000 updates of 520 duels:

- *sighted*: it sees the hidden cards;
- *blind*: it does not. Any network trained against one fixed opponent learns to beat it; what the sight is
  worth is the difference of the two.

The sighted network never meets another that sees. Two that see everything would play a game without hidden
cards, in which a Set card surprises nobody, and could grow used to each other without playing better.
Against one opponent that stays as it is the danger is another: to learn that one's habits and nothing
more. So both arms are also measured against a network neither has met, goat's newer kind after 4,000
updates ([2026-12-28](2026-12-28-goat-from-nothing.md)).

Neither is anybody's opponent yet. What it does is read first.

**Before it has learned the sight harms it.** The network from nothing given the cards to see, its weights
untouched, wins 10.6 ± 1.3% of 576 games against itself without them. Seated opposite at those mistakes, it
loses more of them however they went on: the other side goes on to win 79.9% of the games after its
mistake, 46.1% with the ordinary network opposite, and 86.6 for 60.6% after the search's play. Such inputs
it met seldom, a card shown and returned to the hand. So it has much to make up first, and both arms are
given 2,000 updates.

## Marks

Fixed on 2026-12-30, before either runs, for both after 2,000 updates, and looked at after 1,000:

1. **What seeing is worth.** Games won against the network from nothing at 8,000 updates (2,304), *sighted*
   less *blind*: *a player that uses it* at 10 points or more; *not one* under 4. *Expected:* 8 to 15.
   Beside it, whether that is strength or the one opponent's habits: the same difference against the
   network neither has met. *Strength* where it keeps two thirds of it or more; *habits* at a third or
   less.
2. **Whether it punishes.** At that network's 331 large mistakes in its own searched duels, what the
   mistake costs beside the search's play, played on to the end in 32 worlds, with each opposite. A cost in
   games shrinks where one side wins nearly all, so it is counted in the log of the odds, common to all the
   mistakes (Mantel and Haenszel's; 0.74 ± 0.05 with the plain network opposite, 0.80 ± 0.07 times that
   with one that has learnt nothing of its sight): *it punishes* where the mistake costs 1.25 times as much
   or more with *sighted* opposite as with *blind*, by two errors; *it does not* under 1.10. *Expected:*
   1.0 to 1.2; punishes, one chance in four.
3. **Whether it plays otherwise.** At the searched decisions of that network, each asked in its own view:
   how often it answers otherwise and how many of the large mistakes it makes again, beside *blind*.
   *Another way of playing* at 1.25 times as often or more and 8 points fewer of the mistakes. *Expected:*
   yes, two chances in three: it knows what the mistakes run into.

## What it decides

- It uses the sight, and punishes or plays otherwise: a candidate for an opponent. The network from nothing
  goes on with it in a share of its duels beside one that goes on without, and the marks of the credit for
  cards kept are read on it: whether it plays another way, errs less, and at what cost.
- It uses the sight and does neither: it wins by its own cards' better use, as an exploiter does, and is no
  opponent.
- It does not use it: nothing is trained against it.

One danger is known before: an opponent that always knows cannot be bluffed nor surprised, and a network
that meets nothing else would learn not to try. So it would sit in a share of the duels only.

## The first two arms: their training is at fault (2026-12-30)

The arm that does not see is there to say what training against one fixed opponent gives by itself. It was
to win a little more than half; it loses strength instead. Its training games against the held network fall
from 41% won in its first 160 updates to 34% between 720 and 960 (its answers drawn, the held network's at
first choice), and at first choice it wins 45.5% of 2,304 games against its own start after 500 updates and
47.0% after 1,000. Its policy moves three times as far an update as at the end of the run it was begun from
(an approximate KL of 0.032 for 0.011), in fewer than half the steps of the optimizer (72 for 159, one seat
learning), and its answers spread (an entropy of 0.59 for 0.51).

It never regains its start's strength in the 2,000 updates, though its steps grow smaller again after the
first thousand (an approximate KL of 0.017 in the last 200, 38% of the training games). Games won of 2,304,
and the arm that sees beside it:

| updates | *blind*: against its start | the newer kind | the generic pilot | *sighted*: against its start | the newer kind | the generic pilot |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 45.5% | 40.9% | 91.0% | 39.8% | 35.1% | 87.4% |
| 1,000 | 47.0% | 42.4% | 90.9% | 43.2% | 38.0% | 90.6% |
| 2,000 | 46.9% | 40.9% | 90.6% | 45.9% | 41.5% | 90.8% |

Two things meet there for the first time: Muon and a held opponent. The Blackwings champion with its start
held ([2026-12-25](2026-12-25-what-changes-the-play.md)), stepped by Adam, moved evenly (0.0046 an update)
and won more all along (50 to 55% of its training games); Muon has trained networks against themselves
only. Which of the two does it, and why, is not known. A network that cannot hold its own strength in this
training cannot show what its sight is worth either, so nothing is concluded from what the sighted arm
does.

## Both arms again, with Adam (written on 2026-12-30, before they run)

The same start, held network, 2,000 updates, measures and marks, with Adam at 1e-4 as every champion with
its start held (`NETWORK="--entropy-coefficient 0.03"`, `runs/gen-3/goat/sees-adam`), the blind arm first.
One condition comes before the marks: the training is *sound* where the blind arm wins 50% or more of its
2,304 games against its start after 1,000 and after 2,000 updates; where it is not, the marks are not read
and the training is looked into. *Expected:* sound, four in five, at 52 to 55%; and by what the first try
shows, less of the sight than was expected before it: *a player that uses it* one chance in three, *it
punishes* one in ten, *another way of playing* one in four.

## With Adam the blind arm does not gain either (2026-12-30)

After 500 and 1,000 updates the blind arm wins 48.1 and 49.3 ± 1.0% of its 2,304 games against its start.
The condition asked for 50% after 1,000: the training is not sound, the marks are not read, and the sighted
arm is not run.

In training, where it draws its answers and the held network takes its first choice, it won 39.0 ± 0.3% of
the games of the first 200 updates and 40 to 41% from the 600th on: what it is trained at gained one or two
points, and its first choices none. With Muon the same games went from 41.3% down to 33.4% and back to
38.2%. Two things may stand in the way, and a third may be all there is to it:

- *It draws too freely.* Drawing costs it some ten points against a network that does not. The bonus on
  entropy, 0.03, keeps it so: in self-play both seats pay for it alike, here one alone does.
- *Its steps are too large.* Its odds move by 0.010 to 0.016 an update (KL) and lead nowhere, where the
  Blackwings champion with its start held moved by 0.005 and gained.
- *There is little left to learn.* The network after 8,000 updates wins 52.4% against itself after 4,000,
  on twelve lists it has always played.

Two runs of 1,000 updates, each the blind arm with Adam and one thing changed, take the time of the sighted
arm: *bonus*, `--entropy-coefficient 0.01` (`runs/gen-3/goat/sees-bonus`), and *steps*, a learning rate of
3e-5 (`runs/gen-3/goat/sees-steps`). Each is read by its 2,304 games against the start after 1,000 updates
(± 1.0): *it mends the training* at 52% or more, *it does not* under 50.5%, and between them nothing is
said. Beside it the games of its training: where *bonus* wins three points more of them than the arm above
and its first choices do not gain, drawing freely was not what held it back. *Expected:* *bonus* mends it
one chance in four, *steps* one in five. Where neither does, the third is the likeliest, and what sight is
worth is to be measured from a network with more left to learn.

The blind arm with Adam went on to its 2,000 updates and comes back to its start's level, no higher (2,304
games a cell, ± 1.0):

| updates | against its start | the newer kind | the generic pilot |
| ---: | ---: | ---: | ---: |
| 500 | 48.1 | 43.4 | 91.4 |
| 1,000 | 49.3 | 45.4 | 92.0 |
| 2,000 | 50.2 | 45.1 | 92.2 |

## Smaller steps hold the start's strength (2026-12-30)

Both trials ran their 1,000 updates. Games won of 2,304 against the start (± 1.0), against the generic
pilot (± 0.6), and in training over the updates 800 to 1,000 (± 0.2):

| the blind arm with Adam | against its start, 500 | 1,000 | the generic pilot, 1,000 | in training |
| --- | ---: | ---: | ---: | ---: |
| as it ran | 48.1 | 49.3 | 92.0 | 40.4 |
| *bonus*, 0.01 on entropy | 47.6 | 47.2 | 92.1 | 44.5 |
| *steps*, a rate of 3e-5 | 51.3 | 51.4 | 93.1 | 43.9 |

*Bonus* does not mend it. It wins four points more of its training games and its first choices none:
drawing freely was not what held it back. *Steps* falls between the marks, 51.4 where 52 was asked for and
50.5 excluded, so by them nothing is said. Its odds move less than half as far an update (KL 0.0045 for
0.0107), and it is the first of the four that is not weaker than its start at either point.

## Both arms go on by smaller steps (written on 2026-12-30, before they run)

It meets the condition the arms were given, half of its games after 1,000 updates, so the arms are run so.
But a network given the sight has first to make up what the sight costs it, 10.6% for 50, and steps a third
as large would spend the run on that. The first two arms have paid it: after 2,000 updates with Muon the
one that sees wins 45.9% against the start and the one that does not 46.9%. Each goes on from there
(`AFTER` of `experiments/commands/goat-sees.sh`, `runs/gen-3/goat/sees-on`) for 2,000 updates with Adam at
3e-5, the network from nothing held in the other seat as before. They have had the same training but for
the sight.

The training is *sound* where the blind arm wins 49% or more against the held network after 1,000 and after
2,000 updates, two points and more over where it goes on from; the marks above are then read after 2,000,
unchanged. *Expected:* sound, three in four; *a player that uses its sight*, 10 points over the blind arm
or more, one in seven, and under 4 points, *not one*, one in two: after 2,000 updates the two were one
point apart.

## The sight is worth nothing to it (2026-12-30)

Both arms ran their 2,000 updates by smaller steps. The training is sound: the blind arm wins 49.8% against
the held network after 1,000 updates and 52.3% after 2,000, where 49 was asked for at both. Games won of
2,304 a cell, a draw counted as half; the error of a difference is 1.5, and 0.8 against the generic pilot:

| | updates | *blind* | *sighted* | difference |
| --- | ---: | ---: | ---: | ---: |
| the held network | 500 | 52.1 | 49.5 | -2.6 |
| | 1,000 | 49.8 | 51.2 | +1.4 |
| | 2,000 | 52.3 | 53.1 | +0.8 |
| the newer kind at 4,000 | 500 | 45.5 | 44.4 | -1.1 |
| | 1,000 | 44.9 | 46.3 | +1.5 |
| | 2,000 | 46.0 | 47.2 | +1.2 |
| the generic pilot | 500 | 92.4 | 91.8 | -0.6 |
| | 1,000 | 92.0 | 92.3 | +0.3 |
| | 2,000 | 92.8 | 92.5 | -0.3 |

By the first mark it is *not one* that uses its sight: 0.8 ± 1.5 points where 10 were asked for and under 4
says no. By what this decides, nothing is trained against it.

It does not follow that seeing the cards is worth nothing. The look-ahead that plays on from the hidden
cards as they lie wins more than the one that deals them again
([2026-12-29](2026-12-29-a-network-that-looks-ahead-at-play.md)). What was measured is what 4,000 updates
of this training make of the sight in a network that had learned to play without it.

## It reads the cards and makes little of them (2026-12-30)

A likely explanation was that the network had learned to pass over what it was shown. It was put to the
test at the searched decisions of the held network (45,657 of 573 duels): each arm was asked in its own
view, and *sighted* once more in the held network's view, where the hidden cards are not told.

| asked at the same decisions | *blind* | *sighted* | *sighted*, the cards not told |
| --- | ---: | ---: | ---: |
| answers otherwise than the held network | 11.7 ± 0.3% | 13.5 ± 0.3% | 14.9 ± 0.3% |
| makes its large mistake again (329) | 70.2 ± 2.8% | 68.7 ± 2.6% | 66.0 ± 2.6% |
| answers otherwise than *sighted* | 12.4 ± 0.3% | | 12.3 ± 0.3% |
| squared error of who wins (ends at -1 and 1) | 0.625 | 0.616 | 0.651 |

So it does not pass over them: without the cards it answers one decision in eight otherwise, and its
estimate of who wins moves by 0.15 on a scale from -1 to 1. With them it is no better off than *blind*:
against how the duels ended, the squared error of its estimate is 0.616 for 0.625 (-0.008 ± 0.007, each
fitted by a line of its own), where taking the cards from it costs it 0.035 ± 0.010. It has come to lean on
the cards without telling much more from them than *blind* tells without.

The third mark, whether it plays otherwise, is read from the same answers: it leaves the held network's
answer 1.15 times as often as *blind* does, where 1.25 was asked for, and makes 1.5 points fewer of its
large mistakes again (error near 2.6 on each share), where 8 were: *no other way of playing*. What was
expected, two chances in three, was the opposite. The second mark, whether it punishes, was not measured,
as by the first nothing is trained against it.

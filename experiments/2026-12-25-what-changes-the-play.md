# What changes how the network plays? One change at a time to a theme's champion

**Status:** FUTURE (its first arms begin on 2026-12-25)

**Agreed:** 2026-12-25, the day it was proposed: as many ways as there are time for, to find one that
makes the network play better, before gen 3 settles whether it trains champions or one network of all the
decks.

**Last updated:** 2027-01-02 (`calm` is weaker, with more large mistakes, and not taken; `drills` does not
pay, its first search's gain gone on other deals; an early look does not foretell a search; arms are
screened at 2,000 updates by their strength, those of how it learns read from nothing first)

The networks of every deck leave their searches a large mistake in some three duels of four, a decision
whose other answer is ten points or more better, and spend cards a person would keep. What changes that?

## What is known

- **The mistakes are exceptions.** The usual answer is right at 105 decisions of 106, and nothing a
  network holds or is shown tells the others from them beyond three pairs of four
  ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)). Neither the entropy bonus between 0.01
  and 0.03, nor the network's width, its attention, its critic, more of the search's games to imitate, nor
  pilots for opponents left fewer.
- **Practice does, slowly.** With one list from nothing, by the searches at 4,000, 8,000 and 16,000
  updates: 0.58, 0.50 and 0.38 large mistakes a game with Heralds, 0.75, 0.68 and 0.59 with X-Sabers, where
  the network of every list has 0.74 and 0.75 at 16,000
  ([2026-12-22](2026-12-22-champion-from-nothing.md)). A theme's champion begun from that network has 0.56
  for 0.67 with Blackwings and 0.69 for 0.75 with X-Sabers after 4,000
  ([2026-12-24](2026-12-24-theme-champion.md)).
- **Six agents were asked,** each from one side (a coach reading thirty mistakes, the learning, the
  planning, the style, a sceptic, the code): `analysis/gen-3/panel-2026-12-25/`. None found a fault in how
  it learns. What they agree on:
  - A large mistake and a wasted card are two things. Of the 411 with Blackwings 171 are a card it should
    have used, 88 one it should have kept, the rest another card or another order. The search sees little
    of the waste, the same network sitting in both its seats.
  - The duels it learns in are not those it plays: with its answers drawn, 10 a game are not its first
    choice, and its own Main Phase is played to the end in 41% of its turns, in 25% of those of four
    commands or more.
  - Once a duel is all but decided its answers are near random: no answer changes the result there.
- **Practice does not touch the waste past the first 8,000 updates.** Cards used at a chain window for
  nothing, a game, with the Blackwings list on the same 613 deals (each ± 0.04), the recipe's network after
  32,000 updates in the other seat. A card counts where its use leaves its player a card down and changes
  nobody's life points. Book of Moon does so by its nature, whatever it saves, and is told apart:

  | | updates | cards for nothing | but Book of Moon | its share of the games |
  | --- | --- | --- | --- | --- |
  | The recipe's network | 2,000 | 1.10 | 0.73 | 29% |
  | | 4,000 | 1.12 | 0.72 | 40% |
  | | 8,000 | 0.99 | 0.55 | 45% |
  | | 16,000 | 0.97 | 0.57 | 49% |
  | | 32,000 | 1.01 | 0.57 | 53% |
  | The champion's start, `taken` | 16,000 | 1.02 | 0.56 | 49% |
  | The plain Blackwings champion | 4,000 more | 1.01 | 0.57 | 55% |

  It goes on winning more, by other things. After Book of Moon come Icarus Attack, Bottomless Trap Hole and
  Kalut, some 0.1 a game each. What practice did lower are Royal Oppression (0.08 to 0.02) and Mystical
  Space Typhoon (0.07 to 0.03).
- **Nor does a champion's patience, however long it is trained.** Gen 2's long champion of one deck, its
  start held in the other seat, at 15,360 updates and beside that start, 800 games each with gen 1's
  network in the other seat: it wins 42% for 30%, acts at 3.7% of its chain windows for 5.7% and attacks
  into a stronger monster half as often (0.05 a game for 0.10). It spends as many cards for nothing, 0.43
  ± 0.02 a game for 0.42, and of what it uses at the windows as large a part does nothing, 29% for 26%.
- **Nor is it by spending less that a network comes to win.** Six exploiters of a network from nothing,
  each after 240 updates of one pairing with it held in the other seat
  ([2026-12-21](2026-12-21-exploiters-from-the-network.md)), beside that network in their place, 300 games
  a pairing: they win 15.6 ± 1.3 points more, and spend 0.05 ± 0.02 fewer cards for nothing a game of its
  0.53. All the plainly wasteful plays together are as many, 0.02 ± 0.03 more than its 0.89. And the
  champion of one Heralds list from nothing, which after 16,000 updates wins 24 ± 2 points more with it
  than the network of every list and leaves its search half as many large mistakes, spends 0.12 ± 0.05 more
  cards for nothing, 0.96 for 0.84.
- **Persons spend as many.** The 146 games persons played to their end against gen 1's network, with decks
  of their choosing ([2026-11-27](2026-11-27-series-against-persons.md)), were each played again with a
  network in the person's seat, the same deal and the same deck. Cards for nothing a game: the persons 0.35
  ± 0.05, gen 1's network 0.30 ± 0.06, gen 2's student 0.31 ± 0.05; of what each uses at its chain windows
  13%, 12% and 13% does nothing. Of the other plainly wasteful plays none is rarer with the persons but the
  attack into a stronger monster, 0.01 a game for 0.05 ± 0.02 and 0.03 ± 0.02. Three persons played 110 of
  the games. In the duels taken over by hand
  ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)) it is the same: 8 of the 45 uses did
  nothing, and 6 of the 40 of the recipe's network in that seat from the same positions. So this count is
  not what sets a network's play apart from a person's, and an arm that lowers it has not shown by that
  that it plays better. It is blind to a card spent on something at the wrong time.
- **Two champions made alike lose little to chance.** The mean of the weights of two of X-Sabers, made with
  one list from the same network for 1,000 updates on two seeds, wins 48.7% where they win 48.4 and 48.5. An
  arm that would take that noise out at the end, by a lower learning rate, is not made; one that begins at
  a higher rate for it is (`fast+falling`, 26 December).
- **A champion's change is read beside another network's.** At the 871 large mistakes of the network both
  themes' champions began from, the odds of the better answer rose with 4,000 updates of the theme by 0.46
  ± 0.11 more than where the other answer is no better. With as many updates of every deck (the wider
  pool's, begun from the same network) they rose by 0.27 ± 0.11 more: 0.19 ± 0.14 apart, not told apart.
  Any later network leaves some of its start's own errors behind.

## Protocol

- **The champion of Blackwings, made again with one change.** Begun from the network of every list at
  16,000 updates (`taken`), 4,000 updates of its learner, seed 2016: the lists, the opponents, the deals
  and the recipe of the plain champion ([2026-12-24](2026-12-24-theme-champion.md)), which it is read
  beside.
- **Measured** as that one was, on the same deals: at 500, 1,000, 2,000 and 4,000 updates, the recipe's
  network at 32,000 updates in the other seat with each of the 613 lists.
- **Searched** at 4,000 as that one was, on the same deals: a game against each list.
- **Asked** what it would play at 1,000 and at 4,000 at every decision of `taken`'s search.
- What pays with Blackwings is made with X-Sabers, beside that theme's plain champion.
- **Screened at 2,000 updates,** from the second arm of the CUDA machine on: changed on 26 December, when
  `calm` alone had been measured, for the reasons under *How early an arm can be told*. An arm is stopped
  there and its strength read beside the plain champion's 51.2% after as many. One that is 0.5 points or
  more over it goes on to 4,000, to its search and all that is fixed below, the farthest ahead first; one
  that is not ends there. `rare` and `margin`, made for the mistakes and for the cards, go on unless they
  are 0.5 or more under it. `drills` and `longer` are made whole. So twice as many changes are tried in the
  same hours; a change worth two points at 4,000 passes some four times in five, one worth nothing one time
  in four.
- **Read from nothing first,** from 26 December on: `fast`, `twice`, `rare`, `margin` and `muon`, changes
  of how it learns that can be made without a network to begin from. An hour there tells what a day tells
  here ([2026-12-26](2026-12-26-what-learns-faster.md)). What is behind there by its marks is not made
  here.

Launcher: `experiments/commands/what-changes-the-play.sh`; the first two readings and the early look are
read by `tools/what_changes_the_play_report.py`.

## The arms

Each written here, with what is expected of it, before it runs.

- **`calm`: less left to chance.** The entropy bonus at 0.004 for 0.03, answers drawn at a temperature of
  0.5 for 1, past selves at their first choice. In duels nearer to those it plays, a line of several steps
  and a card held back should pay what they are worth. Three of the six agents name it. Against it: with
  the bonus at 0.01 and at 0.03 two networks from nothing leave their searches as much and act as often at
  their first choice. Little is expected at the mistakes; it is the waste it is for.
- **`tempered`: `calm` without its smaller bonus.** Answers drawn at 0.5 and past selves at their first
  choice, the entropy bonus left at 0.03. The temperature divides the scores the network is trained on as
  well as those it draws from, so it can undo it by scores twice as far apart: the bonus sets where the
  chances come to rest, the temperature where they begin. In `calm` the drawn answers' entropy fell from
  0.40 to 0.25 at once, which is the temperature's doing, and to 0.15 in the 3,000 updates after; the plain
  champion's lies at 0.39 all along. It was to be made only where `calm` pays, to tell which of its parts
  did it. `calm` learned less, and `tempered` is screened all the same: whether it is the smaller bonus
  that costs.
  *Expected:* the entropy climbs back towards 0.39, and it stands nearer to the plain champion than `calm`
  did.
- **`settled`: less left to chance at the end alone.** The plain champion's last 1,000 updates made again,
  from its 3,000, the entropy bonus lowered over them on a straight line from 0.03 to 0.003 (`train
  --entropy-decay`, built on 2026-12-14 and never run). A small bonus from the start costs `calm` a third
  of what the plain champion learns. What it is meant to give may be had without that where most is learned
  already: duels nearer to those the network plays, in which an answer a little better shows. Past selves
  sit in its duels from 500 of these updates on. Its strength is read after them beside the plain
  champion's 53.1% at 4,000: 0.5 points or more ahead, it is searched, and made with X-Sabers. *Expected:*
  within a point of it either way; that it is ahead by so much, one chance in five.
- **`full`: shown all a player can tell.** `train --seat-view full`, begun from the same network made to
  read it, which plays as it did. The champion from nothing with this view
  ([2026-12-23](2026-12-23-champion-with-the-full-view.md)) is put off for it: at a quarter less time, and
  beside a champion that has been searched. A tenth of the mistakes at most is expected.
- **`fast`: a learning rate of 3e-4** for 1e-4. If practice is what lowers the mistakes and is slow, does
  a larger step make it faster? The rate is the one settled for PPO in October, on one deck, and has not
  been tried on a champion begun from a strong network.
  *Not made as a champion:* level from nothing, 38.6% for 38.0% after 1,000 updates (26 December, [the runs
  from nothing](2026-12-26-what-learns-faster.md)); `decided` takes its place.
- **`fast+falling`: 3e-4 at first, falling to 3e-5** on a straight line over the run (`train
  --learning-rate-decay`; written in on 26 December). What a champion's weights do is mostly chance: two
  alike but for their seed share a fifth to two fifths of what they move in their first 500 updates, and a
  tenth to a fifth in the next ([2026-12-26](2026-12-26-what-learns-faster.md)). Yet that chance costs it
  nothing yet: the mean of the plain champion's checkpoints at 3,000, 3,500 and 4,000 updates, which takes
  much of it out, wins 0.05 ± 0.26 points more than the last alone. So a larger step should be affordable,
  and a fall at the end takes out what more of chance it brings. Of a run that ends at 2,000 updates: one
  that is ahead is made anew over 4,000. *Expected:* a point ahead at 2,000; two chances in five that it is
  0.5 or more ahead.
- **`twice`: two passes over each update's duels** for one. The same question as `fast`, asked otherwise:
  more learned of each duel. In a ring the runs' passes wait for one another, so its updates come at about
  half the pace (put right on 26 December: written first as a fifth more time). Settled at one pass from
  nothing, where duels are cheap beside a pass; a champion has another balance to strike. If either makes
  practice faster, both should show some of it. *Made only where `fast` is ahead* (26 December): to the
  first order a second pass moves the weights as far as one at twice the rate does, for twice the time.
- **`longer`: no change but time.** The plain champion gone on for 4,000 updates more, as it was made, to
  8,000. Practice is the one thing known to lower the mistakes, and gen 2's champions learnt patience late
  ([2026-12-24](2026-12-24-too-eager-with-its-cards.md)). It is the yardstick of the others: a change that
  pays has to pay more than the same hours of practice, `fast`, `twice` and `drills` above all. It has no
  mark of its own. *Expected,* by the champions of one list: 0.05 to 0.10 fewer large mistakes a game than
  at 4,000, a point or two more of its games, and as many cards for nothing.
- **`margin`: a card is worth something at the end.** Three tenths of the reward are no longer the duel's
  result but how many more cards than the other player a seat has left when it ends, in the hand and on the
  field, tokens not counted: a tenth of that share for each, up to ten. So each card is worth two points of
  winning, a fair trade nothing, and no margin is worth a result.
  - *Why.* Holding a card pays the network nothing by its own playouts. Where it first acts at a chain
    window, passing instead would cost it 5 to 6 points on the whole, but only 0.4 ± 0.2 where the card is
    Mystical Space Typhoon and 0.3 ± 0.1 where it is Kalut: kept, the card would be spent as cheaply a turn
    later. A habit like that holds itself up, and learning that moves one decision at a time has nothing to
    move it by. With a price on the card the wait pays before the better use of it is learned. And in a
    duel all but decided both seats still have something to play for. Programs that play Go are taught by
    points as well as by wins for the same reason.
  - *What speaks against it.* A dial of patience set at play was worth a loss, 0.3 points a step against
    the network itself and about one against others
    ([2026-12-24](2026-12-24-too-eager-with-its-cards.md)). Nothing it held back had a use the network had
    learned; here it learns the use with the price.
  - *Expected:* fewer cards spent for nothing than the plain champion's 1.0 a game (0.7 or so), its first
    choice followed more surely once a duel is decided, large mistakes about as many, and no weaker. That
    it is stronger by 2.0 points: one chance in four.
  - *Read with this in mind:* the search chooses by the network's own value, three tenths of it margin
    here; what judges the answers it takes plays each duel to its end and counts results alone.
- **`decided`: the entropy bonus shrinks as a duel is decided.** Added on 26 December. An answer is worth
  what it changes in the chance of winning, and that shrinks as the duel's end is settled: where the seat
  puts the end at V, from -1, lost, to 1, won, an answer that moves the odds as far moves the chance by 1 −
  V² of what it does in an even duel. The bonus does not shrink. In a duel all but lost, or won, it
  outweighs what any answer is worth, and the network plays near random there. Here it counts 1 − V² of
  itself, a tenth at the least (`train --decided-entropy 0.1`, V the seat's own estimate at the
  transaction's first decision): whole in an even duel, and as much sureness asked of an answer that moves
  the odds as far, wherever the duel stands.
  - *Why.* Once a duel is decided the network gives its first answer a chance of 0.70 to 0.77, where gen
    1's gives 0.95: hence much of what looks senseless to a person, its own cards destroyed and monsters
    sent into stronger ones. A third of a duel's decisions lie where V is 0.8 or beyond. Both seats of its
    training duels play so: what follows a seat fallen behind is near random, and a way back is seldom met
    and seldom answered.
  - *What speaks against it:* a smaller bonus everywhere cost `calm` a third of what it learned; and a
    search that counts winning chances sees nothing where they hardly move.
  - *Expected:* its first answer followed oftener once the duel is decided, by 0.10 or more; some 0.1 fewer
    cards for nothing a game; large mistakes about as many; within half a point of the plain champion's
    strength at 2,000 updates. That it is 0.5 or more ahead there: one chance in four. It goes on to 4,000
    and its search unless it is 0.5 or more under, as `margin` does, for it is the play once a duel is
    decided that it is for.
- **`released`: and then the result alone.** The last 1,000 updates of `margin` made again, from its
  3,000, the reward the duel's result as for every other network. A habit that holds itself up in one form
  may do so in the other: where both seats keep their cards for a better use, keeping them may be what
  wins, and no price is needed any more. Or the old habit comes back with the old reward, and is what these
  duels teach. Past selves sit in its duels from 500 of these updates on, every 500, as it has none older.
  Made only where `margin` saves cards (reading 5). *Expected:* that it keeps more than half of what was
  saved, one chance in two; and if so that it is the stronger of the two.
- **`rare`: a rarely drawn answer counts for what it earned.** PPO moves an answer's score by what it
  earned times how often it is drawn. The better play at a large mistake is drawn one time in thirteen, so
  it is a thirteenth as quick to be learned as the habit was. Here each push counts one over the chance its
  answer was drawn at, ten times at most, over the minibatch's mean (`train --rare-weight 10`): some five
  times as much at such a chance, half as much where the network is sure. The entropy bonus's push on each
  answer counts the same, so the chances come to rest where they would have
  (`tests/test_rare_weight.py`). It costs no time. NeuRD (https://arxiv.org/abs/1906.00190) and ACH, whose
  threshold alone was tried here ([2026-12-12](2026-12-12-sureness-dials-from-nothing.md)), move the scores
  so.
  - *What speaks against it:* the lesson comes faster and so does its noise, an update's draws being worth
    half as many. And where the habit is right the rare answers' losses are counted up alike: if a mistake
    stays because the network takes it for its neighbours, not because its lesson is rare, nothing changes.
    What was found on [2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md) points there: 16,000
    updates more moved the better play's odds as far where it was drawn less than one time in a thousand as
    where it was one time in three.
  - *Expected:* the better answers' odds at `taken`'s mistakes rise further than the plain champion's by
    1,000 updates already (reading 4's figure, here without a mark); 0.05 fewer large mistakes, as many
    cards for nothing, up to a point weaker. That it pays: one chance in eight.
- **`muon`: its layers' matrices stepped by Muon.** Adam's steps in a champion lie along few directions,
  what most decisions ask for; Muon's go as far along every one (`train --optimizer muon`, its steps as
  large as Adam's). The exceptions are what the champions miss, and this is a lever on how much they count
  that gives up nothing of the rest. Against it: the network a champion begins from was trained by Adam for
  16,000 updates, and elsewhere such a network gains less by the change than one trained by Muon
  throughout. *Expected:* 0.5 points or more ahead at 2,000 updates, one chance in four; fewer large
  mistakes than its strength brings, one in eight.
  - *Made whole* (27 December, before it ran). From nothing it learned 1.33 times as much from each duel at
    4,000 updates, 1.22 an hour ([2026-12-26](2026-12-26-what-learns-faster.md)), so it is not stopped at
    2,000: it goes to 4,000 and its search. What is asked first is whether champions can be made with it. A
    doubling is worth 1.5 points to a champion of this age, so 1.33 times the duels are worth 0.6, about
    what two alike champions lie apart: one run can hardly show the gain, only a loss. So beside the marks
    below: *champions are made with it* unless it is 0.5 points or more weaker than the plain champion at
    4,000 updates or has 0.05 or more large mistakes a game above it; *faster for champions too* at 1.0 or
    more ahead. *Expected now:* 0.6 points ahead; 1.0 or more, one chance in three; not taken, one in six.
- **`held`: its start in the other seat, held as it is.** Gen 2's recipe
  ([2026-11-26](2026-11-26-champion-other-seat.md)): the network it began from sits in the other seat of
  every duel, at its first choice, and the champion's seat alone is learned from. In strength the two were
  not told apart. It says whether what is read in these arms is the champion's or comes of both seats
  growing alike, and it learns of half the decisions, so its updates are quicker. *Expected:* large mistakes
  and cards for nothing as the plain champion's, by what gen 2's long one shows above. One chance in eight
  that it pays. The last of these to be made.
- **`drills`: the riskiest decisions played out.** December's update
  ([2026-12-17](2026-12-17-every-answer-a-turn-on.md)) with three changes. The decisions are not drawn at
  random: they are the champion's own seat's, and of those the 5% likeliest to be a large mistake. Their
  four likeliest answers alone are played on, one of two copies of a card. And both seats play on at their
  first choice, to the seat's next turn. Each answer's score is then moved by its lead over the first
  choice, a whole push at 30 points for December's 10, since a lead has a spread of some 24.
  - *The reader that picks them* (`data/risky-decisions.npz`, 1,537 weights, `tools/risky_decisions.py`) is
    taught on the 13,000 searched games of
    [2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md), and reads what the network says and
    nothing else: how far its next two answers are behind, the first's chance, the value, how many answers
    there are, the turn, the kind of the decision. The 5% it is surest of hold 30% of the large mistakes of
    the games it was not taught, 28% of those of `taken` with Blackwings and 31% with X-Sabers: one in 14
    to 21 of them is one, for one in 100 of all. The cut is set again each update, by the scores of the one
    before.
  - *What it meets:* some 2,000 decisions an update, and among them about 100 large mistakes, for 6 or 7 of
    December's. A better play is among the four likeliest at 89% of the large mistakes with Blackwings, 85%
    with X-Sabers, and training alone tries some 26 of them an update.
  - *Its weight,* 3, by a trial of a few updates: the term's gradient about two thirds of the policy
    loss's, for a tenth in December, and as unrelated to it in direction. The answers played on take 1.8
    times the decisions the duels themselves do.
  - *Expected:* fewer large mistakes, if they are many small lessons that practice teaches; none fewer, if
    nothing the network reads tells them from their neighbours, for then the pushes at the mistakes and at
    their neighbours cancel. One chance in three.
- **`sooner`, with `drills` only (`drills+sooner`): each answer read at the next turn's first decision,
  whosever it is.** `drills` plays an answer on to its own seat's next decision a turn on, most often
  through the whole of the other player's turn. The other seat's network is the same one, so its value
  there, turned round, tells the answer's worth as well (`train --branch-either`); only a past self's does
  not. By what was found below on where a play is best read, that reading goes with an answer's lead in the
  search at 0.59 for 0.53, for a fifth fewer decisions. Made only where `drills` pays. *Expected:* a little
  faster, and 0.02 to 0.05 fewer large mistakes than `drills`, which one arm cannot tell apart; its early
  look should be the better one by some 0.1.
- **`confirmed`, with `drills` only (`drills+sooner+confirmed`): a good look believed only where other
  deals bear it out.** Added on 26 December before the search of `drills` was made. An answer that looks 10
  points or more ahead of the first choice in the duel's own world is played on again beside it in three
  others, what the seat cannot see dealt afresh in each, and pushed by its mean lead there alone, up or
  down, three times as hard; one that looked behind is pushed by that look, a third as hard; one a little
  ahead is left alone (`train --branch-confirm 3`). Reckoned on the answers played on below, the pushes of
  a decision are together no larger than those of `drills`, but:
  - the better answer at a truly large mistake is pushed up by 0.81 on average for 0.27, every other
    answer by as little as now (−0.09);
  - what is pushed up is truly 6.7 points better than the first choice, for 1.2 worse;
  - it takes a quarter more plays, each a fifth shorter.
  - *Expected:* if better evidence of each is what the large mistakes want, this is where it shows: 0.05
    to 0.10 fewer of them than `drills`, and fewer right choices undone. One chance in three that it
    pays. Made whatever `drills` comes to, as `drills` pays or not by pushes most of which are luck;
    where neither pays, practice at this dose is not the way.
  - *It fell apart within its first eighty updates (below), and is not made again:* it was reckoned by how
    far its pushes lean alone, without what they cost and how much they scatter, and by those it teaches a
    third of what one look does for the same plays. The option was taken out of the trainer the same day.
- **`pairs`, with `drills` only: a push moves its answer and the first choice, and no other.** Added on 26
  December, once `drills` was read and `confirmed` had fallen apart. `drills` measures an answer's score
  from the mean of the decision's, so that a push down raises every answer that was not played on, and one
  up lowers them. In pairs (`train --branch-pairs`) the two answers a look compared are moved apart, half
  each, and the others stay. Each look is believed, as with `drills`, and its push is whole at 60 points
  ahead or behind and not at 30, with twice the weight: a small lead's push stays as large, a great one's
  is no longer cut.
- **`windows`, with `drills` only: each kind of decision picked among its own.** Added the same day.
  `drills` practises Main Phase commands alone, as one cut over all decisions picks no others, and mends
  those alone. Here the riskiest 16% of the Main Phase's commands and the riskiest 5% of the chain windows
  are played on (`train --branch-kinds 0.16 0 0.05 0`), 3.3 and 1.8 a duel, picked by a reader that is told
  the duel's numbers beside what the network says (`data/risky-by-kind.npz`: of the games it was not
  taught, those hold half the Main Phase's large mistakes and a quarter of the windows'). The Battle
  Phase's are too few to practise for what they cost.
  - *The arm made is `drills+sooner+pairs+windows`, one run for all of it:* practice hardly carries from
    one kind of decision to the other (below), so its Main Phase tells of the pushes in pairs, beside
    `drills`, and its windows of being practised. It plays on as many decisions as `drills`.
  - *Read* as every arm at 4,000 updates, and told by kind beside the plain champion and `drills`, and
    whole beside `longer`, as its updates take more than twice as long as the plain ones.
  - *Watched* as it begins, and stopped where an update moves its answers by a KL of over 0.03 or their
    entropy falls under 0.25 (0.0055 and 0.44 with `drills`).
  - *Expected:* 0.06 to 0.12 fewer large mistakes a game in the Main Phase and 0.02 to 0.05 fewer at the
    windows. Two chances in five that it pays.

## Readings, fixed before any arm runs

1. **Fewer large mistakes?** Those a game in its search, less the plain champion's 0.56, game by game on
   the 613 deals (an error of some 0.045):
   - *It pays:* 0.10 or more under it, and by two standard errors. It is then made with X-Sabers, and taken
     where the two themes together are 0.10 or more under their plain champions and by three errors.
   - *It does not:* less than 0.05 under it.
   - *Perhaps:* between. It and the plain champion are searched again on other deals (of seed 7012), and
     read once more on all 1,226 games.

   Whether it pays more than time does is told beside `longer`.

   One theme alone settles nothing: of ten arms that change nothing, chance would show one that pays about
   one time in eight.
2. **Is it as strong?** Points won of the measure at 4,000 with the lists it trained on, less the plain
   champion's 53.1%, on the same deals. *No weaker:* not under it by 1.5 points or more. An arm that is
   weaker by more is not taken, whatever its mistakes. *Stronger:* by 2.0 or more, told as a gain of its
   own; and, added on 26 December before any arm but `calm` was measured, made with X-Sabers too, as large
   mistakes go with strength (below).
3. **Its style,** told without a mark, from the same games: the plainly wasteful plays a game
   ([2026-12-24](2026-12-24-early-pilots.md)), how often its first choice is followed once the duel is
   decided, and at chain windows how often it acts and how often what it uses does nothing.
4. **For `drills`, an early look.** At 1,000 updates, over `taken`'s large mistakes less its other
   decisions, the change of the better answer's odds beside the plain champion's at 1,000: stopped there
   unless it is 0.10 or more over it.
5. **For `margin`, whether it saves cards.** The cards for nothing a game of reading 3, a card used at a
   chain window that leaves its player a card down and changes nobody's life points, less the plain
   champion's 1.0: *it does* where they are 0.15 or more fewer and by two errors, and those that are not
   Book of Moon 0.08 or more fewer than its 0.57 as well: a price on cards would spare that one whatever it
   is good for. Added on the same day, before that arm ran. It says whether `released` is made and no more:
   persons spend as many (above), so whether the arm plays better is for readings 1 and 2.

## What came of them

### `calm`: weaker, not taken

Points won of the measure with the 24 lists it trained on, on the same deals as the plain champion's; both
begin at 47.3:

| Updates | the plain champion | `calm` | |
| --- | --- | --- | --- |
| 500 | 48.7 | 48.5 | -0.3 ± 0.3 |
| 1,000 | 50.6 | 49.3 | -1.2 ± 0.3 |
| 2,000 | 51.2 | 50.6 | -0.6 ± 0.3 |
| 4,000 | 53.1 | 51.2 | -1.9 ± 0.3 |

It learned a third less. What the draws hide of an answer's worth (below) they pay back by what they try.
By reading 2 it is not taken.

Nor does it play better. Its search finds 0.65 large mistakes a game for the plain champion's 0.56, 0.090 ±
0.043 more on the same deals, as many as in the network both began from (0.67); 0.065 ± 0.028 of them at
chain windows. The search gains it 11.6 points, the plain champion 13.5 (-2.0 ± 2.5): it ends lower as
well. So by reading 1 it does not pay, though of all the early looks its own spoke best for it.

### `drills`, the early look: it goes on

At 1,000 updates the better answer's odds have risen at `taken`'s 411 large mistakes by 0.42 ± 0.15 more
than where its first choice is as good, the plain champion's by 0.17 ± 0.11: 0.25 ± 0.15 over it, for a
mark of 0.10. It plays the better answer first at 15.3% of them, the plain champion at 9.5% after as many
updates, and at 15.3% after 4,000.

For orientation, the same figure for each at every age there was, all asked at the same decisions, and
after it how often each plays the better answer first at the 411 and how often a third one:

| Updates | the plain champion | `calm` | `drills` |
| --- | --- | --- | --- |
| 500 | +0.08 ± 0.10; 11.2, 6.3% | +0.50 ± 0.11; 10.5, 6.1% | +0.52 ± 0.15; 14.1, 10.5% |
| 1,000 | +0.17 ± 0.11; 9.5, 7.1% | +0.54 ± 0.13; 10.0, 5.6% | +0.42 ± 0.15; 15.3, 11.9% |
| 1,500 | +0.42 ± 0.14; 13.9, 5.4% | +0.57 ± 0.14; 11.2, 7.5% | +0.55 ± 0.17; 14.8, 13.1% |
| 2,000 | +0.10 ± 0.14; 14.1, 6.1% | +0.61 ± 0.15; 11.7, 8.0% | +0.52 ± 0.17; 18.7, 12.7% |
| 2,500 | | +0.73 ± 0.16; 14.1, 8.0% | |
| 3,000 | +0.33 ± 0.14; 16.5, 7.3% | +0.76 ± 0.16; 14.4, 7.8% | |
| 3,500 | | +0.68 ± 0.17; 15.3, 7.8% | |
| 4,000 | +0.40 ± 0.15; 15.3, 7.8% | +0.56 ± 0.17; 14.6, 9.5% | |

The two do not say the same of `calm`. Its scores lie about a sixth farther apart than the plain
champion's, its bonus being smaller, so part of its lead in odds is scale. By what is played first, over
the four ages from 500 to 2,000 and beside the plain champion at the same age, `calm` has the better answer
1.3 ± 0.8 points less often and a third one 0.6 ± 1.0 more, `drills` the better one 3.6 ± 1.2 more and a
third one 5.8 ± 1.3 more. A search judges first choices, so this is the nearer to it, and it speaks for
`drills` alone.

- One look says little by itself: the plain champion's own goes up and down by 0.2 to 0.3 from one
  checkpoint to the next.
- `calm`, which costs nothing, is as far as `drills` after as many updates. Both are at 500 where the plain
  champion is at 4,000, and neither has gone further since.
- What `drills` does it does everywhere it practises: the other answer's odds rise by 1.6 at the large
  mistakes and by 1.2 where it is no better, the plain champion's by 0.9 and 0.5 after 4,000 updates.

Its strength on the measure's own deals: 51.3% at 1,000 updates for the plain champion's 50.6%, 0.8 ± 0.3
ahead, and 51.8% at 2,000 for 51.2%, 0.5 ± 0.3 ahead. An update of it takes about twice as long, and in as
many hours the plain champion makes 4,000, with 53.1%. So it is not its strength that can speak for it, but
fewer large mistakes than its strength brings.

### `drills`, its first search: perhaps; a quarter fewer in the Main Phase, which alone it practises

Its search at 4,000 updates finds 0.485 large mistakes a game for the plain champion's 0.560, 0.075 ± 0.041
fewer on the same 613 deals. By reading 1 that is *perhaps*: both are searched again on the deals of seed
7012. It is no weaker by reading 2, 52.9% for 53.1% (-0.2 ± 0.4), after 50.0, 51.3 and 51.8% at 500, 1,000
and 2,000 updates for 48.7, 50.6 and 51.2%. So the fewer mistakes are not strength's, and it is the first
arm of which that can be said. The search gains it as much, 13.4 points for 13.5 (-0.2 ± 2.3).

By the kind of the decision, large mistakes a game:

| | `drills` | the plain champion | less |
| --- | --- | --- | --- |
| Main Phase commands | 0.219 | 0.299 | -0.080 ± 0.029 |
| Chain windows | 0.228 | 0.232 | -0.003 ± 0.026 |
| Battle Phase commands | 0.029 | 0.026 | +0.003 ± 0.009 |
| Yes or no | 0.008 | 0.003 | +0.005 ± 0.004 |

All of it lies in the Main Phase, a quarter of what the plain champion has there, and the Main Phase is all
that is practised. Of the 2,009 decisions the reader picks in `taken`'s games 1,980 are Main Phase
commands, a fifth of all of them and with them half of their 193 large mistakes; 29 are chain windows, one
in 900, with none of the 151 large mistakes there; none is a Battle Phase command. One Main Phase command
in 52 is a large mistake and one window in 166, so one cut over all of them never comes to the windows.

As far as one search could tell, practice mended the kind of decision it was given and left the others as
they were. This was looked for once the whole was read, so it was a lead and no reading, for the second
search to bear out. The next arm practises windows too (`windows`).

### `drills`, its second search: it does not pay

On the deals of seed 7012 it leaves 0.553 large mistakes a game where the plain champion leaves 0.558,
0.005 ± 0.038 fewer. On all 1,226 games it is 0.040 ± 0.028 fewer, 0.52 for 0.56: by reading 1 *it does
not*. The first search's gain was mostly its deals'.

| Large mistakes a game, less the plain champion's | first deals | deals of 7012 | all |
| --- | --- | --- | --- |
| Main Phase commands | -0.080 ± 0.029 | -0.002 ± 0.028 | -0.041 ± 0.020 |
| Chain windows | -0.003 ± 0.026 | -0.007 ± 0.025 | -0.005 ± 0.018 |
| All | -0.075 ± 0.041 | -0.005 ± 0.038 | -0.040 ± 0.028 |

- The lead of the Main Phase is not borne out: a seventh fewer over both, at two errors, and none of it on
  the second deals.
- What it leaves there it leaves for less: the search changes 0.78 Main Phase commands a game for 0.88
  (-0.105 ± 0.034), and those it judges 20 points or more better as often as before (0.109 for 0.118,
  -0.009 ± 0.013). Its push was whole at 30 points, so the greatest got no more than the middling.
- Its style is the plain champion's: 1.28 ± 0.05 wasteful plays a game for 1.30 ± 0.05.
- Its updates took more than twice as long, for as much strength (52.9% for 53.1%). `drills` is not made
  with X-Sabers. The arm that pushes in pairs, whole at 60 points, and practises windows goes on to its own
  reading; what is expected of it stands as it was written, before this was known.

### Practice in pairs, with chain windows: its first search says that it pays

`drills+sooner+pairs+windows` trained steadily to 4,000 updates (a KL of 0.0067 and 0.009 at most, its
entropy 0.36 or more). Its search finds 0.434 large mistakes a game for the plain champion's 0.560 on the
same 613 deals:

| Large mistakes a game, less | All | Main Phase | Chain windows |
| --- | --- | --- | --- |
| the plain champion's, at 4,000 | −0.126 ± 0.039 | −0.077 ± 0.029 | −0.051 ± 0.025 |
| those of `drills` | −0.051 ± 0.038 | +0.003 ± 0.025 | −0.047 ± 0.024 |
| those of `longer`, at 8,000 | −0.060 ± 0.036 | −0.042 ± 0.027 | −0.023 ± 0.022 |
| the start's | −0.237 ± 0.042 | −0.113 ± 0.030 | −0.109 ± 0.027 |

By reading 1 *it pays*. Both kinds lie where they were expected, the windows at the far end of it: they are
what it has over `drills`' own first search, whose Main Phase it equals. It is no weaker: 54.1% for 53.1%,
+1.0 ± 0.3, ahead at each of its four points; what the search still gains is 10.6 points for 13.5.

Two cautions. `drills` had 0.075 fewer in its first search and 0.005 in its second, so this one is searched
on the deals of seed 7012 as well before it is believed, though its mark does not ask for that. And its
training took 9.6 hours, about what the plain champion's 8,000 updates take: for the same hours it has
0.060 ± 0.036 fewer large mistakes than `longer`, not yet told apart, and `longer` is the stronger by some
half a point. It is made with X-Sabers, as reading 1 has it.

Its style is the plain champion's, over 613 games of each: 1.22 ± 0.05 plainly wasteful plays a game for
1.30 ± 0.05, 0.95 cards for nothing for 1.01, 7.0% of its chain windows acted in for 7.2%. The plays it
mends are not the visibly wasteful ones, as with every arm before it.

**At even standings** (a check made on 27 December, without a mark: a network that wins more meets more
decisions where nothing costs ten points). With each network's rate taken at the start's own spread of
standings, seven bands of what the search says of the first choice, the start's 0.670 large mistakes a game
become 0.621 after 4,000 plain updates (−0.049 ± 0.042), 0.582 after 8,000 (−0.089 ± 0.047) and 0.485 with
this practice (−0.185 ± 0.044): 0.136 ± 0.043 under the plain champion and 0.096 ± 0.044 under `longer`.
About half of what plain training seems to mend is its duels being further won; of the practice's, a fifth.

**Its second search: fewer again, by less** (27 December, the deals of seed 7012). 0.484 large mistakes a
game for the plain champion's 0.557, −0.073 ± 0.038; over all 1,226 games 0.459 for 0.559:

| Large mistakes a game, less, over both | All | Main Phase | Chain windows |
| --- | --- | --- | --- |
| the plain champion's, at 4,000 | −0.100 ± 0.027 | −0.066 ± 0.020 | −0.033 ± 0.018 |
| those of `drills` | −0.060 ± 0.027 | −0.025 ± 0.018 | −0.029 ± 0.018 |
| those of `longer`, at 8,000 | −0.037 ± 0.026 | −0.034 ± 0.019 | −0.009 ± 0.018 |

*It pays*, on the very edge of the mark; at the plain champion's standings it is −0.081 ± 0.027. So the
practice does mend play, some 18% of the large mistakes, where a doubling of the training mends 11%. But
for the same hours it is little ahead of that doubling: 0.037 ± 0.026 fewer large mistakes, not told apart,
and 0.3 ± 0.2 points weaker over the theme's lists (53.6 for 53.9%). As it stands it buys other play and
hardly more of it. What it has to show with X-Sabers is therefore read beside twice the training there too,
and its cost, two and a half times an update's, is the first thing to bring down.

### Practice as a finish: is it quick, and does it add to a longer training?

Added on 2026-12-27, before either is made. The practice takes two and a half times an update's time, so
what matters is how few updates of it are enough. At the start's own mistakes the odds of the better answer
had risen by 0.86 ± 0.20 after 1,000 updates of it and by 0.92 ± 0.23 after 4,000, where the plain
champion's had by 0.17 and 0.40: it may have done nearly all it does by the first quarter. Such odds have
not foretold a search before, so it is searched:

- **The practised champion at 1,000 updates,** on the deals of seed 2012: `PARTS=search SEARCHED=1000`.
  *Quick* at 0.52 large mistakes a game or fewer, two thirds of the way from its start's 0.670 to its own
  0.434 there after 4,000; *not quick* above 0.60, about where plain training alone would have it.
  Expected: 0.55.

- **`finish`:** 1,000 updates of the practice from the end of `longer`, the plain champion's 8,000
  (`ARM=finish+drills+sooner+pairs+windows`), some three hours, searched on both sets of deals. Beside
  `longer`'s 0.496 large mistakes a game over the 1,226 games: *a finish is enough* at 0.06 or more under
  and by two errors, as much as the next doubling would bring for a third of its time; *it is not* at less
  than 0.03 under; between them, *perhaps*. It must be no more than 0.5 points weaker than `longer` over
  the theme's lists. Expected: 0.05 fewer; two chances in five that it is enough.

Where a finish is enough, champions are trained plainly and practised at their end. Where it is not, the
practice is kept only if X-Sabers show more of it than Blackwings did.

**The practised champion at 1,000 updates (read on 27 December): between the marks, where it was
expected.** Over the 613 games of seed 2012 it leaves 0.542 large mistakes a game: 0.129 ± 0.042 fewer than
its start (0.670), 0.108 ± 0.040 more than it does itself at 4,000 (0.434), and as many as the plain
champion at 4,000 (0.560). So a quarter of its updates made rather more than half of its fall, and brought
it in some two and a half hours to where plain training comes in nearly five. That is quicker at first than
more plain training, not nearly all of what it does: the odds at the start's own mistakes, which had risen
by as much at 1,000 updates as at 4,000, foretold too much once more. 0.077 ± 0.027 of the fall are at the
chain windows and 0.052 ± 0.031 in the Main Phase, and the search gains it 11.9 points for the start's
17.3. At the plain champion's own standings the two are level (−0.020 ± 0.042). Of `finish` it says that
1,000 updates are not too few to move anything; whether they move a champion that has already had 8,000 is
its own question.

**`finish` (read on 27 December): it is not enough.** After its 1,000 updates of the practice the champion
of 8,000 leaves 0.485 large mistakes a game over the 1,226 games for the 0.496 it began with: 0.011 ± 0.026
fewer, under the 0.03 below which it is not. The two sets of deals disagree on the sign, 0.454 for 0.494 on
seed 2012 and 0.517 for 0.498 on seed 7012, and at the same standings nothing at all is left (−0.001 ±
0.027). The chain windows may have a little less (−0.027 ± 0.017), the Main Phase has as much as before
(−0.001 ± 0.019). It is 0.58 ± 0.24 points stronger than `longer` over the theme's 32 lists, 54.5% for
53.9%, no more than a doubling's 1.5 points would give a run on its way through one. Its updates were as
even as the practised champion's own.

So the practice's quick start was not the practice's alone: from the every-list network the first 1,000
updates as a champion were part of that fall, and there was no search of the plain champion there to take
away. Begun where a champion has already had its 8,000 updates, the practice has next to nothing to add in
1,000. What is left of it is the whole run of 4,000, 0.037 ± 0.026 under twice the training for the same
hours and 0.3 ± 0.2 points weaker, which is hardly told apart from none. By the rule above it is kept only
if X-Sabers show more of it than Blackwings did.

**The practice with X-Sabers (read on 27 December): less than with Blackwings, and it is not taken.** After
its 4,000 updates the champion leaves 0.622 large mistakes a game over the 613 games of seed 2012 for the
plain X-Sabers champion's 0.693: 0.072 ± 0.046 fewer, *perhaps* by its own mark. At the same standings half
of that is left (0.037 ± 0.047). The Main Phase has 0.042 ± 0.034 of it, the chain windows 0.016 ± 0.024,
and the search gains it as much as the plain one (15.7 points and 14.8). It is 0.7 ± 0.3 points stronger at
4,000 updates and level at 1,000 and 2,000.

The two themes together have 0.09 fewer, under the 0.10 at which it would be taken, and X-Sabers show less
of it than Blackwings, which by the rule above ends it. Another search on seed 7012, as *perhaps* asks for,
would have to find 0.13 fewer there to change that, and is not made. What the practice does is real and
small: for two and a half times the hours of an update it takes off about what those hours of plain
training would.

### `longer`, its first search: as expected of it, a tenth of the mistakes for a doubling

Gone on from 4,000 updates to 8,000, the plain champion wins 53.8% of the measure with the lists it trained
on at 6,000 and 54.7% at 8,000, for 53.1% at 4,000: 1.5 ± 0.3 points more. Its search finds 0.49 large
mistakes a game for 0.56, 0.065 ± 0.037 fewer, 0.034 ± 0.028 of them commands of the Main Phase and 0.028 ±
0.024 at chain windows; what the search gains it is as much as before, 13.2 points for 13.5. Both lie where
they were expected, and by reading 1 it is *perhaps*: searched again on the deals of seed 7012.

Its style is the plain champion's, over 613 games of each: 1.38 ± 0.06 plainly wasteful plays a game for
1.30 ± 0.05, 1.02 ± 0.04 cards used for nothing for 1.01 ± 0.04, and an action at as many of its chain
windows (7.2%). What the doubling mended is not waste.

The champions of one list lost as much from 4,000 updates to 8,000: X-Sabers 0.747 to 0.679, Heralds 0.582
to 0.504. So three champions of three say the same, 9 to 13% of the large mistakes gone for a doubling. A
change that pays the series' mark of 0.10 has to do half as much again as that, and `drills` with 0.040 ±
0.028 fewer over both its searches did less for about as many hours.

**Its second search says the same** (27 December, the deals of seed 7012): 0.50 large mistakes a game for
0.56, −0.060 ± 0.037; over all 1,226 games −0.063 ± 0.026, 0.032 ± 0.020 of them in the Main Phase and
0.024 ± 0.018 at the windows. By the marks still *perhaps*, and for a yardstick that is the answer: a
doubling of the training is worth 0.06 large mistakes a game, about a ninth of them, and 1.5 points.

**The same with X-Sabers** is queued behind the screens (added on 2026-12-26, before it is made): their
champion of 93 lists from 4,000 updates to 8,000, on the deals of its own search. It sets the price of a
doubling for a second theme, beside which a change made with X-Sabers is read. Expected: some 1.5 points
more strength, and 0.62 large mistakes a game for its 0.69 at 4,000, a tenth fewer.

Withdrawn on 2026-12-28, before it was made: the practice it was to be read beside is not taken.

### Are the large mistakes right for the duels it trains in? A third of the lead goes, no more

The network learns in duels whose answers both seats draw, at a temperature of 1; its search and every
measure judge it by first choices. If a large mistake were the right answer in duels as noisy as those, no
practice in them would mend it. So both answers of `taken`'s 871 large mistakes (411 with Blackwings, 460
with X-Sabers), and of 400 decisions it gets right by as much, were played to the duel's end in worlds
dealt afresh, eight each with Blackwings and four with X-Sabers, both seats `taken`'s: at its first choice,
drawn at 0.5 and drawn at 1. The better answer's lead, in points of winning, an error by decision:

| | first choices | drawn at 0.5 | drawn at 1 | left at 0.5 | left at 1 |
| --- | --- | --- | --- | --- | --- |
| at its large mistakes | 17.6 ± 0.9 | 14.3 ± 0.9 | 12.1 ± 0.9 | 82 ± 5% | 69 ± 5% |
| where it is right | 22.8 ± 1.4 | 22.5 ± 1.4 | 20.3 ± 1.5 | 99 ± 6% | 89 ± 6% |

- They are mistakes in its own duels too: two thirds of what they cost is there to be learned. The noise is
  not why they stay.
- It takes more from them than from what the network gets right, 20 ± 8% of the lead more. That is what
  `calm` can win back, some 40% of it at the temperature it draws at.
- The first four worlds with Blackwings alone showed the lead halved, and nothing lost where the network is
  right. Four more and X-Sabers do not bear that out: a first reading that stands out shrinks.

### Where along a play an answer's worth is told best

For the next version of `drills`, should this one pay. Of 2,009 decisions its reader picks in `taken`'s
games with Blackwings, 5,997 answers were played on in the duel's own world and the network's value read at
several places, each beside that answer's lead in the search. Read at its own first decision a turn on, as
`drills` does, the two go together at 0.53, for 20 decisions a play. At either player's first decision a
turn on they do at 0.59, for 16: 1.7 times as telling a decision spent. Two turns on, 0.47 for 36; at the
duel's end hardly, for 139.

Nor is there a shorter way. At the very next decision the two hardly go together (0.07), and at the 146
large mistakes among those answers the value then favours the mistake two times in three; at the other
player's first decision, some five on, 0.46, but still the wrong way at two in five of them. So what the
network thinks of an answer just given shares the mistake, and a head that learned each answer's worth from
there, or a look one answer ahead, would teach it back. It takes a turn of play to tell.

### Practice helps beyond what it practises, within the same kind of decision

The reader picks 4.9% of the decisions of 498 of the start's games, 96 of their 371 large mistakes among
them. Beside the plain champion at the same age, over the four ages from 500 to 2,000, `drills` plays the
better answer first 4.7 ± 2.6 points more often at those 96 and 3.7 ± 1.4 at the others. By kind (told
apart on 26 December, once its search was read): 6.7 ± 2.8 points more often at the 97 Main Phase commands
not picked, 1.8 ± 1.5 at the 151 chain windows. So what it learns carries over to other decisions of the
Main Phase, and hardly to the windows; its search says the same (above). At the decisions picked where the
start's choice was right, its first choice is another at 32 to 35%, the plain champion's at 15 to 18%.
Whether those are good its own search tells: the start's plays, which call every champion worse than it is
(below), do not.

### One play tells a worse answer, hardly a better one

`drills` plays each answer on once. Of the same 5,997 answers, by what that one play said of each (its
value a turn on less the first choice's, in points of winning) and how far ahead of the first choice the
answer is in the search:

| The one play says | of the answers | truly ahead by | by ten points or more |
| --- | --- | --- | --- |
| 15 or more behind | 11% | -19.6 ± 0.8 | 2% |
| 5 to 15 behind | 14% | -7.9 ± 0.3 | 1% |
| within 5 | 61% | -1.9 ± 0.1 | 2% |
| 5 to 15 ahead | 8% | -1.6 ± 0.4 | 7% |
| 15 to 30 ahead | 4% | +0.2 ± 1.0 | 18% |
| 30 or more ahead | 1.5% | +0.8 ± 1.9 | 23% |

An answer better by ten points is one in 34 of those played on, and one play's luck is as wide as the
answers lie apart (14.5 points for 12.4). So where it says an answer is far better, luck says so more often
than not, and the push up that follows teaches nothing on the whole; where it says far worse it is right.
What `drills` can teach so is what to leave, not what to find. Four plays, each in another deal of what the
seat cannot see, can tell: where their mean is 30 or more ahead the answer is ahead by 19.6 ± 1.8, by 20 to
30 5.9 ± 0.7 (95,100 answers of the searches). So `confirmed` plays every answer that looks 10 points or more
ahead in three more deals, and the first choice beside it.

What a practice so made teaches, reckoned on those same answers (each scheme's looks from the plays, what an
answer is truly worth from the search's other deals; a push is 1 at 30 points):

| | plays a decision | what it pushes up is truly | mean push at a large mistake's better answer | at the others | the pushes' squares |
| --- | --- | --- | --- | --- | --- |
| `drills` | 4.0 | −1.2 | +0.27 | −0.09 | 0.41 |
| `sooner` | 4.0, shorter | −1.4 | +0.25 | −0.10 | 0.35 |
| `sooner+confirmed` | 5.0, shorter | +6.7 | +0.81 | −0.09 | 0.38 |

### `confirmed` fell apart within eighty updates: its pushes moved the answers nobody had tried

`drills+sooner+confirmed` was stopped after its first eighty updates. By tens of updates, an update moved
its answers by a KL of 0.005, 0.010, 0.014, 0.020, 0.030, 0.077, 0.93 and 31, and their entropy went from
0.44 to 0.14. At the last the scores of a Main Phase command lay 2,435 apart where they had lain 3.8 (the
standard deviation over a decision's answers, the mean of some 400 decisions), and its first choice was the
start's at 48% of the Main Phase's commands and 22% of the Battle Phase's.

Its pushes up outweighed those down, some 340 an update for 170 to 200. A push up was measured from the
mean of the decision's legal answers, so each one lowered every answer that had not been played on,
whatever it was worth. Only a push down had a floor. So the kinds of answer that are seldom among the four
likeliest fell without end: a change of position by 12,800, an attack by 12,200, a Set by 2,960.

`drills` has the same fault turned round, held by what is learned from the duels: its pushes down outweigh
those up (580 to 700 an update for 440 to 480), and raise the answers not played on. The scores of its Main
Phase commands lie 2.4 to 2.7 apart at 500, 2,000 and 3,500 updates, for the plain champion's 3.8 to 4.1.

**The forms of a push beside each other, by the practice alone.** The recipe's network at 16,000 updates
was taught nothing but the practice on the recorded searches of
[2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md): 1,500 steps of 32 of its 19,900 riskiest
Main Phase commands, a decision's looks drawn from the search's own deals. Read on 2,500 of the riskiest
commands of 999 other games:

| the push | the evidence | first choices moved | points of winning lost there | entropy (0.79 before) | scores' spread (3.8 before) |
| --- | --- | --- | --- | --- | --- |
| from the mean of all (`drills`) | one look | 95% | 7.6 ± 0.3 | 0.28 | 8.0 |
| from the mean of all | good looks confirmed | 40% | 1.4 ± 0.1 | 1.21 | 2.1 |
| in pairs, the less the farther the pair already lies its way | good looks confirmed | 35% | 1.4 ± 0.2 | 1.90 | 1.0 |
| in pairs | good looks confirmed | 18% | 0.6 ± 0.1 | 0.80 | 3.6 |
| in pairs | one look | 14% | 0.5 ± 0.1 | 0.78 | 3.6 |

None teaches these games anything: so few decisions met again and again teach their own luck, and nothing
here holds the network to what it knows, as its duels do. What the table tells is what each form does
beside its lesson. In pairs it does the least, and leaves the scores as spread as they were. The two that
measure from the mean, and the one whose pushes fade, undo the network's own order of its answers.

### One look teaches the most for its price

What a push teaches is what it tells of an answer's worth beyond what the network says of it already, for
the plays it takes, its scatter counted. On the answers played on above, and on 1,067 of the riskiest chain
windows played on the same way: the push and the answer's true lead (the mean of five other deals of the
search) each less what the answer's own chance foretells, their correlation, and its square times the
answers for 1,000 plays:

| the push | Main Phase: r | for 1,000 plays | windows: r | for 1,000 plays |
| --- | --- | --- | --- | --- |
| one look at its own seat's next decision, whole at 30 points (`drills`) | 0.40 ± 0.02 | 111 | 0.49 ± 0.03 | 124 |
| one look at either seat's, whole at 30 (`sooner`) | 0.44 ± 0.02 | 140 | 0.45 ± 0.04 | 106 |
| the same, whole at 60 | 0.49 ± 0.02 | 170 | 0.49 ± 0.04 | 124 |
| good looks confirmed in three deals, three times as hard, the others a third (`confirmed`) | 0.28 ± 0.02 | 44 | 0.24 ± 0.03 | 24 |
| good looks confirmed, all as hard, the others whole | 0.50 ± 0.02 | 143 | 0.50 ± 0.03 | 99 |
| every answer in two deals | 0.52 ± 0.02 | 95 | 0.55 ± 0.03 | 80 |

So `confirmed` was the worst of them, and the table before it, which counts how far the pushes lean and not
how they scatter, misled. One look at the next turn's first decision, its push whole only at 60 points,
tells the most for its plays, a fifth shorter than those to its own seat's: the arm `pairs` pushes so. A
window's look tells as much as a Main Phase command's.

### The value it learns from is true

In 448 duels of the start against itself as training plays them, answers drawn at 1, the result goes up
with the value it was given by 1.04 for 1, at every size of it; nothing the same seat thought at its four
decisions before adds to it, so it does not swing too far at what has just happened either. That holds at
the first decision of a transaction, the only one it is taught at. At the selections that follow one its
value is untrained and says nothing (a slope of 0.04), and nothing reads it there.

### The use of a card is not spread too thin

A quarter of the large mistakes is passing where a card should be used. A card can be used at many windows
of a turn, and a network that means to use it at one of them, no matter which, may pass at each as its
first choice and so never use it. That is not what happens. In 938 of the recipe's searched games, at the
window where a play drawn from its chances would more often than not have used the card by then and its
first choice is still to pass, using it is worth 1.24 ± 0.15 points less than passing. So no rule at play
is made of it.

### An early look does not foretell a search

A network could be scored without a game or a search of its own: at the positions another was searched at,
what does it play first, and what is that worth by the plays that search made? Thirteen searches there were
could tell, of seven networks with X-Sabers and six with Heralds, on the same deals. Each network was asked
at every decision of every other's, and what that says of two of them, 120 pairs, held beside their
strength, measured in other games, and beside their own searches.

| Points of strength between the two | 0–4 | 4–10 | 10–30 |
| --- | --- | --- | --- |
| pairs | 28 | 40 | 52 |
| the stronger puts more of the other search's large mistakes right | 71% | 68% | 62% |
| the stronger's first choices are worth more by its plays | 79% | 95% | 94% |
| the one of fewer large mistakes' are | 50% | 85% | 94% |

- **How many of another's large mistakes it puts right,** the early look's figure by first choices, tells
  little of either: networks of one run repeat each other's mistakes, and that is most of what it sees.
- **What its first choices are worth** tells networks four points or more apart, for which the measure of
  strength takes a quarter of an hour and errs by 0.3 points, where this errs by 1.2.
- **It does not tell a champion from its start.** By `taken`'s plays, their first eight worlds, every
  champion is worse than `taken`: the plain one of Blackwings by 1.5 to 3.1 points a game at its six ages,
  that of X-Sabers by 3.7 and 2.7, `calm` and `drills` by 2.6 to 3.2. Their measures say they are some five
  points stronger. The plays are gone on with, and judged, by `taken`, and other choices do not fit its
  habits.

`calm` led the plain champion by the odds at every age, and is weaker. So the early look stays what it was
fixed for, the stop of `drills`, and nothing else is read from it.

### Large mistakes go with strength, and of every kind alike

Nineteen networks are searched and measured in other games as well, on five suites. Each less its suite's
mean, ten points of strength go with 0.094 ± 0.017 fewer large mistakes a game (r = -0.84) and 2.5 ± 0.4
points less judged lead. They lie off that line by 0.052, for a search's own error of 0.037.

| Large mistakes a hundred games, 14 networks of three decks | the weakest and the strongest with X-Sabers | with Heralds | ten points stronger |
| --- | --- | --- | --- |
| another act of the Main Phase was better, of another kind | 21.5, 17.5 | 19.9, 11.4 | -13 ± 4% |
| passed at a window where a card was better | 19.7, 15.8 | 7.5, 5.9 | -12 ± 7% |
| acted where moving on was better | 12.4, 6.7 | 12.7, 5.4 | -17 ± 6% |
| another act of the same kind was better | 10.4, 7.2 | 7.3, 3.6 | -17 ± 3% |
| used a card at a window where passing was better | 3.8, 4.1 | 8.8, 3.4 | -15 ± 8% |
| all | 79.6, 58.9 | 66.7, 38.0 | -15 ± 3% |

- **No kind is a blind spot** that practice leaves alone, and none goes first. All of them go slowly: what
  the search finds falls by a quarter of what the network gains.
- **The search is near a ceiling.** Networks that win 43 to 58% of these games by themselves all win 60 to
  67% with it.
- **Reading 1 asks a great deal:** 0.10 fewer is what ten points of strength bring, and the plain champion
  gained six. A change that does not aim at the mistakes is told by its strength, sooner and ten times as
  finely; one that aims at them, as `drills` and `rare` do, pays where it lies under that line, and only a
  search can say so.

### How early an arm can be told

By strength. Sixteen runs from nothing, one lever apart, were measured by the same three opponents at 500,
1,000, 2,000 and 4,000 updates. Leaving out the one that lay five points under the others, a lead at 1,000
says next to nothing of the lead at 4,000 (r = 0.21). At 2,000 it does (0.69): of the pairs two points or
more apart 88% stand in the same order at 4,000, 1.8 of 2.4 points apart, and of those one to two points
apart 69%. So an arm is read at 2,000, and what is ahead goes on.

### `muon` (read on 2026-12-28)

**A champion learns no better with Muon, and is not made with it.** Against the plain champion's shares it
is 1.5 ± 0.3 points ahead at 500 updates, 0.9 ± 0.3 at 1,000, 0.5 ± 0.4 at 2,000, and 0.6 ± 0.3 behind at
4,000 (52.6% for 53.1%): past the 0.5 points under which champions were to be made with it. Its large
mistakes are the plain champion's, 0.57 a game for 0.56 over both searches (+0.01 ± 0.03).

So what Muon gives a network from nothing, a third more learnt a duel at 4,000 updates, it gives a champion
only at the start. A network from nothing is still made with it, a champion begun from the every-list
network with Adam.

### `decided`, the early look (2026-12-28): level, and it goes on

Against the plain champion's shares it is 0.5 ± 0.2 points ahead at 500 updates, 0.6 ± 0.3 behind at 1,000
and 0.2 ± 0.3 ahead at 2,000 (51.5% for 51.2%), within the half point expected of it. It is not 0.5 or more
under, so it goes on to 4,000 updates and its search, where its play once a duel is decided is read.

### `held`, the early look (2026-12-29): ahead by the mark, in seven tenths of the time, and it goes on

Its start in the other seat of every duel, held as it is, and the champion's own seat alone learned from.
Against the plain champion's shares it is 0.6 ± 0.3 points ahead at 500 updates, 0.1 ± 0.3 behind at 1,000
and 0.6 ± 0.4 ahead at 2,000 (51.9% for 51.2%): over the half point that sends an arm on, by about what two
alike champions lie apart. It learns from half as many decisions an update and makes 1,197 updates an hour
on the CUDA machine for 849, 1.41 times as many.

So it goes on to 4,000 updates and its search, under the readings fixed for every arm. One more is fixed
now, before it goes on, as it is the quicker: *champions are made with it* where at 4,000 updates it is
less than 0.5 points weaker than the plain champion and has less than 0.05 large mistakes a game more,
since a champion then costs seven tenths of the hours. *Expected:* level in both, and taken for its pace,
one chance in two; its opponent stays where it began while the champion grows, so it may fall behind from
here.

### `held` at 4,000 updates (2026-12-29): the same champion in seven tenths of the time, taken

Level with the plain champion in both: 53.1% against the recipe's network at 32,000 updates for 53.1% (0.0
± 0.3), and 0.556 large mistakes a game for 0.560 (0.003 ± 0.041 fewer at even standings). What its search
gains is the same too, 13.7 points for 13.5. It made 1,189 updates an hour over the whole run, 1.4 times
the plain champion's pace. By the rule fixed before it went on, champions of gen 3 are made with their
start held in the other seat. It is no answer to how a champion plays, only to what one costs: 26 themes of
8,000 updates come to some seven tenths of the hours they did.

### `rare`, the early look (2026-12-31): well behind, dropped

Against the plain champion's shares it is 1.5 ± 0.3 points behind at 500 updates, 2.9 ± 0.4 at 1,000 and
3.3 ± 0.4 at 2,000 (47.9% for 51.2%): further back at every reading, and by far more than the half point
under which it would have gone on all the same. It gains 0.7 points from 500 to 2,000 updates where the
plain champion gains 2.5: it learns less, not later. What speaks against it above, that the draws' noise is
counted up with their lesson, is enough to explain it. With the two ways of making a network from nothing
try its unlikely answers ([2026-12-26](2026-12-26-what-learns-faster.md)) it is the third that gives the
rare answers more weight, and none pays.

### `decided` at 4,000 updates (2026-12-31): surer once a duel is decided, and nothing else moves

It wins 52.6% against the recipe's network at 32,000 updates, the plain champion 53.1% (−0.5 ± 0.4), and
makes 0.028 ± 0.041 more large mistakes a game at even standings, 0.59 for 0.56; what its search gains is
the same, 13.2 points for 13.5. Both as expected. So is what it was made for. The chance it gives its
likeliest answer, over the decisions searched in 613 games each, by the value of what that answer leaves:

| the seat's value | plain champion | `held` | `decided` |
| --- | ---: | ---: | ---: |
| under −0.8 | 0.804 ± 0.010 | 0.815 | 0.917 ± 0.005 |
| −0.8 to −0.4 | 0.893 | 0.901 | 0.923 |
| −0.4 to 0.4 | 0.882 ± 0.003 | 0.893 | 0.903 ± 0.003 |
| 0.4 to 0.8 | 0.905 | 0.907 | 0.932 |
| 0.8 and over | 0.826 ± 0.006 | 0.852 | 0.939 ± 0.003 |

Once a duel is all but decided it follows its first answer 0.11 oftener, and as surely as in any other.
Where people play a network gives its first answer always, so what they would see of it is only whether
that answer is a better one there. That is what is left to read: the plays surely wasted a game, by the
count of [the correction's record](2026-12-30-a-correction-for-waste.md), beside the plain champion's. It
is taken for the champions where it wastes less by two errors, and left where it does not: strength speaks
half a point against it, if anything.

**Counted (2026-12-31): it wastes no less, and is left.** Each champion's own list against the ten
tournament lists, the network they began from opposite, 600 deals shared by the two, its own plays alone
counted: a play surely wasted in 0.245 ± 0.026 turns a game for the plain champion's 0.255 ± 0.023, 0.010 ±
0.031 fewer. In a thousand decisions with the duel all but won it wastes 2.1 ± 0.6 for 3.9 ± 0.9, short of
two errors, and with it all but lost or open as many. It leaves more wins on the table that are there in
every world dealt, 0.12 turns a game for 0.08 (0.040 ± 0.018 more). So the champions' bonus stays as it is.

### `tempered`, the early look (2027-01-01): ahead by the mark, and it goes on

Answers drawn at 0.5 and past selves at their first choice, the entropy bonus as it was. Against the plain
champion's shares it is 0.3 ± 0.4 points ahead at 500 updates, 0.1 ± 0.3 behind at 1,000 and 0.54 ± 0.34
ahead at 2,000 (51.8% for 51.2%): over the half point that sends an arm on, by no more than what two alike
champions lie apart, as with `held`. `calm`, with the smaller bonus besides, was behind it at every one of
these points: so it is the smaller bonus that cost `calm` its strength, not the temperature.

As expected, the network undoes the temperature: the drawn answers' entropy is 0.34 over its first 400
updates, 0.38 over the next and 0.39 from 800 on, where the plain champion's lies all along. So from there
it trains in duels as much left to chance as the plain champion's, and what it may still differ in is its
past selves. It goes on to 4,000 updates and its search, under the readings fixed for every arm.
*Expected:* level with the plain champion in both, four chances in five.

### `settled`, `full` and `margin` (2027-01-02): none goes on

| Updates | the plain champion | `full` | `margin` | `settled` |
| --- | --- | --- | --- | --- |
| 500 | 48.7% | +0.2 ± 0.3 | +0.5 ± 0.3 | |
| 1,000 | 50.6% | −0.3 ± 0.3 | −0.3 ± 0.3 | |
| 2,000 | 51.2% | +0.47 ± 0.31 | −0.1 ± 0.4 | |
| 4,000 | 53.1% | | | −0.9 ± 0.3 |

- **`settled` is weaker.** The entropy bonus lowered over the last 1,000 updates costs nearly a point; it
  was to be half a point ahead to be searched. With `calm`, less left to chance has now cost strength from
  the start and at the end.
- **`full` stops just under its half point.** Nothing hangs on it: gen 3's network is shown all a player
  can tell from its first update, by what it was worth from nothing
  ([2026-12-26](2026-12-26-what-learns-faster.md)).
- **`margin` is as strong, and spares one card.** By the protocol it was to go on unless half a point
  under. It was looked at first, and ends here, which is a departure decided with this in hand.

The look: 800 deals of a Blackwings list against a list of another kind, each network at its first choice
against gen 3's second preview, and the first 150 deals' 29,696 decisions asked of the others ([the same
reading](2027-01-01-what-a-champion-costs.md) as of the champions' two beginnings). `margin` answers as the
plain champion does in 92.4 ± 0.3%, as often as the plain champion at 4,000 (92.6) and `tempered` (93.1)
do. It ends its turns with 1.78 ± 0.05 cards in hand for 1.74 ± 0.04. What it was made to spare it spares
in one card, Kalut: used 29 times in 100 duels, where the plain champion uses it 41 times and the other
four here 39 to 45. Book of Moon it uses 39 times for 45, which is within what the others do, 37 to 47. And
it wins no more by it, and the correction for waste, which gen 3 has since, halves the waste at no cost in
strength without a price on the cards ([2026-12-30](2026-12-30-a-correction-for-waste.md)). So neither its
4,000 nor `released` is made.

**Every one of these champions plays the same game.** All pairs asked, `plain` at 2,000 and 4,000,
`margin`, `tempered` and `settled`, answer alike in 91 to 93%, which is what a network does with itself
2,000 updates later. Dials of how a champion learns move its strength by a point and its play by less.

## Cost

An arm takes some six hours of the CUDA machine or five of the development machine: 4.3 or 3.5 to train,
half an hour to measure, an hour to search. A screen takes 2.5 or two. `drills` trains at a bit over half
that pace. Leaving the surest decisions out of the learner's pass may make every arm faster
([2026-12-26](2026-12-26-the-surest-decisions-left-out.md)). On a processor of eight cores a measure of the
24 lists takes some 25 minutes, on the same deals.

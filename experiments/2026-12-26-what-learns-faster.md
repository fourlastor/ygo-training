# What learns faster? One change at a time, an hour from nothing

**Status:** FUTURE (its first runs begin on 2026-12-26; `muon` ahead at 4,000 updates too and taken, `fast`
and `batch-1024` level, `bonus-0.06` perhaps, `normed` behind; the others are made with Muon, and of them
`muon+lambda-0.8`, far ahead at 1,000, is level at 4,000 and not taken, `muon+full`, level there too, is
taken for what it shows, `muon+batch-1024`, `muon+value-0.1`, `muon+value-2`, `muon+reading+attending` and
`muon+reading-1` are behind, `muon-0.8`, between the marks, goes on, and `muon+reading`, 5.6 ahead at 4,000
as well, 1.50 times as fast an hour, is taken, and at 8,000 is past the older recipe at 16,000 (64.2% for
62.6) and errs less in duels of its own: 0.58 large mistakes a game for 0.66, and at 16,000 is level with
the older recipe at 32,000 (66.8% for 66.6) and makes fewer of its mistakes again, 61% for 74%; shown all a
player can tell besides, `muon+reading+full`, it is 1.2 ahead of that at 4,000 and taken, and at 16,000 is
level with it, 67.5% for 66.8, and errs as often, 0.58 a game; made to try its unlikely answers,
`muon+floor-0.03`, it is 2.7 behind `muon` at 4,000 and plays no other way)

**Proposed:** 2026-12-26, beside [the series of one change at a time to a
champion](2026-12-25-what-changes-the-play.md): a champion's large mistakes shrink as it grows stronger,
all kinds alike, so whatever makes a network learn faster makes it play better for the same hours, and a
champion is a slow place to find it.

## What is known

- **A run from nothing tells more an hour.** A champion begun from the every-list network gains one or two
  points with each doubling of its duels, and two runs of one recipe lie half a point apart: a change that
  learns 1.3 times as fast would show as half a point after two and a half hours. From nothing a doubling
  is worth seven points at the start: 31.2% of the games against batch seven on the tournament lists after
  500 updates, 38.3% after 1,000, 45.0% after 2,000 (the entropy arm of
  [2026-12-12](2026-12-12-sureness-dials-from-nothing.md)). The same change shows as two and a half points
  after an hour.
- **How far alike runs lie apart, and what an early lead is worth.** The runs from nothing made so far,
  each less the entropy arm at the same updates on the same deals, in points (the deals' error is 0.5):

  | Run | 500 | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 |
  | --- | --- | --- | --- | --- | --- | --- |
  | `taken` (rows of its own a card, levels, kinds, the kept view) | +0.8 | −0.3 | +0.2 | −0.8 | +0.9 | +0.2 |
  | `rows` | +0.4 | −0.7 | +1.5 | −0.4 | −0.1 | +0.4 |
  | `answers` | +0.4 | −0.3 | +0.7 | −0.2 | | |
  | `kept` | −0.2 | +0.1 | +1.9 | −0.6 | | |
  | `adamw` | +1.0 | +0.1 | −0.4 | −0.9 | | |
  | `attention` | +0.9 | +0.7 | +0.6 | −0.9 | +1.1 | +1.0 |
  | `taken-sighted` | +1.9 | +1.1 | +1.0 | −0.4 | +1.0 | +1.3 |
  | both dials, seed 2016 | −0.2 | −0.4 | +2.1 | +0.1 | +0.3 | +0.1 |
  | both dials, seed 2012 | −1.8 | +0.4 | +1.4 | +0.2 | | |
  | the entropy bonus first, then both | −0.7 | 0.0 | +1.5 | −0.2 | +1.0 | |
  | the entropy bonus at 0.01, seed 2016 | −1.9 | −1.7 | −1.2 | −2.9 | −2.0 | −1.1 |
  | the entropy bonus at 0.01, seed 2012 | −2.5 | −1.7 | −1.9 | −2.5 | | |
  | the threshold on the scores alone (`ach`) | −3.1 | −2.9 | −0.4 | −0.8 | +0.1 | −1.1 |
  | passes taken out of chain windows (`pass-lever`) | −0.3 | −0.4 | −2.0 | −3.1 | | |
  | the belief head's push (`belief`) | −7.6 | −5.8 | −4.9 | −7.1 | −8.3 | −6.3 |

  The ten whose changes came to little lie 0.4 points about their mean at 1,000 updates and at 4,000, 0.9
  at 500 and at 2,000 (0.7 all together, the deals' share of it included). What was far behind at the end
  was behind after an hour, but for `pass-lever`, whose harm came later; `ach` was behind after an hour and
  nearly caught up. None was far ahead, early or late. Of small differences the early ones say little of
  the later (from 1,000 to 4,000 updates r is 0.44 without `belief`): what an hour can find is a large one.

- **How a network from nothing is stepped was never tried from nothing.** The rate (1e-4), the minibatch
  (512 decisions), one pass over each update's duels and Adam itself are gen 1's and gen 2's, chosen on
  networks already trained; the arms above changed the bonus, the network and its input.
- **What the weights move is learning at first, and mostly chance later** (measured on 2026-12-26 on the
  checkpoints kept). In the entropy arm's run from nothing, what the layers move in 500 updates is as alike
  to what they moved in the 500 before as 0.20 after 1,000 updates, 0.16 after 1,500, 0.08 after 2,500,
  0.02 after 4,500, and from 8,500 on it is −0.02 to −0.06: they undo a little of what they did. Two
  champions of one list alike but for their seed share 39% (Heralds) and 23% (X-Sabers) of what they move
  in their first 500 updates, 22% and 10% in the next 500; two of Blackwings with one change between them
  19, 9, 7 and 5% in four times 500. The rest is each one's own chance. What they share lies in no few
  directions: in every tenth of a matrix's it is a like part of the movement. In play the chance costs a
  champion little so far: the mean of two seeds' weights after 1,000 updates won 0.3 points more than each.
- **The layers the answers and the value both read are held by the value, hardly by the answers, and by
  either less and less** (measured on 2026-12-26 on `taken` after 500, 4,000 and 16,000 updates: the
  gradient of each term of the loss on 16 groups of 65 duels it plays against itself, in the measure of
  Adam's steps; what the groups share is what every minibatch of that moment pushes alike, the rest is
  chance). Of a step's length in those layers the value's steady push is 13%, 4.4% and 1.4% (12% at 500 on
  1,040 other duels), the answers' 1.6%, 1.9% and none that can be told (1.0% at most), and the entropy
  bonus's, against it, 2.4%, 1.4% and 0.8%. In the layers only the answers read theirs is 4.0%, 1.9% and
  none that can be told, the bonus's 4.5%, 1.5% and 0.5%. An extra push there as large as the value's, for
  another end, the head that guesses the hidden cards, had cost 5.8 points after 1,000 updates and 7.1
  after 4,000. These are pushes of the moment, not where the weights go: over the 500 updates after the
  first of these, their movement was as alike as 0.04 to the value's and 0.03 to 0.06 to the answers', and
  over the next 500 to neither. So most of a push answers what the steps before it had moved by chance; the
  answers' part of these layers has little to bring it back. Of the squares of a step there the value's
  part is a half after 500 updates, 12% after 4,000 and 4% after 16,000.
- **The weights grow as a walk at random does, and a larger rate mostly makes them larger** (measured on
  2026-12-26 on `taken`'s checkpoints). A layer's weights, in the middle of ten layers, are 0.053 of a unit
  in size after 500 updates, 0.061 after 1,000, 0.099 after 4,000 and 0.174 after 16,000: 1.25 times as
  large with the doubling to 2,000 and 1.36 with the last, where steps whose directions have nothing to do
  with one another would make 1.41, and in the state's first layer eight times what they began with. So a
  step is a third as large beside them after 16,000 updates as after 1,000, though no rate falls; what an
  update moves the answers by falls less, from 0.0079 to 0.0054 of divergence, as the network grows surer.
  And a network of such layers answers alike whatever the size of its weights, up to how sure it is: once
  the walk has outgrown what it began with, three times the rate gives larger weights that turn hardly
  faster. `fast`'s own are 1.5 to 2.2 times as large as the recipe's after 500 updates. It would explain
  why no rate, minibatch or decay tried has told anything (a champion at 3e-5 −0.45 ± 0.18, its minibatches
  of 128 +0.04 ± 0.19, AdamW from nothing −0.42 ± 0.75 with weights 43% smaller), and it says what to
  expect of the changes here, written before the first is read: `fast` level after 1,000 updates, or a
  little under; `batch-1024` level a duel. A change of which directions the steps take (`muon`), of what
  the layers are given (`normed`) or of the credit is another matter.
- **Adam's steps lie along few directions.** In the X-Sabers champion of
  [2026-12-24](2026-12-24-theme-champion.md) after its 4,000 updates, the step Adam would take in each
  matrix of its layers has half to three quarters of its squares in ten directions of 192, a quarter in the
  largest alone (`state.0` 24 and 55%, `state.2` 30 and 72%, `value.0` 27 and 68%, `score.0` 19 and 58%,
  `action.0` 11 and 49%, the LSTM's 18 and 49%, 7 and 35%). What most decisions ask for has those; what few
  ask for has the rest.
- **Muon steps as far along every direction.** It takes the momentum of a matrix's gradients and brings its
  singular values near one (https://kellerjordan.github.io/posts/muon/). Beside Adam it learns the rare
  classes of a heavy tail better and the common ones as well (https://arxiv.org/abs/2509.26030), and
  language models need about half the computing with it, at steps whose numbers have a root mean square of
  0.2 of the rate (https://arxiv.org/abs/2502.16982); Adam's own in the champion above come to 0.18 to
  0.23. In self-play by PPO, PufferLib reports little difference at first and a large one once its settings
  were swept (https://puffer.ai/blog.html). A network trained by Adam takes a change to Muon less well than
  one trained by it throughout (https://arxiv.org/abs/2605.10468): from nothing is where to try it first.
  Of the programs that reached a champion's play by this kind of training, the newest took Adam for Stratego
  and Hanabi and Muon, at 4e-4 and four passes, for the card game dou dizhu
  (https://arxiv.org/abs/2511.07312, its Table S27).
- **What reaches the network's first layers is out of balance when it begins** (measured on 2026-12-26 on
  duels it plays against itself). Nothing in the network is normalised. Of what varies from one decision to
  the next and reaches the state's first layer, the kind of decision, its phase and its hint are three
  quarters in a network that has learned nothing, the cards' mean and the cards the question is about 2%
  each; after 16,000 updates of `taken` they are 8%, 48% and 31%. In a card where it lies, its printed
  numbers (ATK and DEF among them) are under half a percent at first and its controller 1%; after 16,000
  updates 9% and 33%. What tells that a card may attack, was chosen or holds counters stays under half a
  percent throughout, though its weights grow the most. What a layer gives is a tenth of a unit in size at
  first and grows as it trains: the state's second layer 0.09 after 500 updates, 0.21 after 4,000, 0.58
  after 16,000, 4.1 in gen 1's network. Few units are dead, an eighth of a layer's at most (in gen 1's
  network 160 of the 192 its value is read from); but nine tenths of what the state varies by lies in 7
  directions of 192 after 500 updates, 20 after 4,000, 30 after 16,000.
- **A card is known by a number drawn at random.** Its row begins with numbers of one unit in size, and a
  step moves them a ten-thousandth. Of the 59 cards in a hundred of the 613 lists or more, the rows moved
  by 22% of their length between 500 and 16,000 updates, and any two are as unlike as two drawn at random:
  what is learned of a card is learned in the layers all cards share. At ten times the rate gen 1's rows
  took half of what was learned of new cards, for +0.6 ± 0.1 points on them and −0.8 ± 0.2 on the old
  ([2026-11-03](2026-11-03-card-identities.md)).

## Protocol

Gen 3's recipe from nothing (`taken` of `experiments/commands/from-nothing-arms.sh`: seed 2016, a ring of
four, 520 duels an update on the tournament lists of 2010-11), made again from the same first network with
one change, for 1,000 updates: 0.52 million duels, about an hour. Its checkpoints after 500 and 1,000 play
batch seven on the tournament lists at their first choice, every list against eight others, 9,808 games, on
the deals `taken` was measured on. `experiments/commands/from-nothing-changes.sh` makes them, its changes
those of the champions' series (`experiments/commands/changes.sh`), and `tools/learns_faster_report.py`
reads them.

The recipe itself is made once more so (`recipe`), at the revisions the changes are made at: `taken` is
older than the pilots', the scripts' and the pool's last changes. A change is read beside the mean of the
two.

**How many times as fast.** The recipe's shares at its points make a curve over the logarithm of the
updates; the updates at which it reaches the change's share, over the change's own, is how many times as
fast the change learns a duel. That times the ratio of their updates an hour, on one machine, is how many
times as fast it learns an hour: seven points a doubling, so 1.2 times is 1.8 points.

### Its readings, fixed before the first runs

At 1,000 updates, less the recipe's mean there, the time its updates take counted in (1.25 times the pace
is worth 2.2 points):

- **ahead**, 2.0 points or more: it goes on to 4,000 updates here, and is taken into the recipe where it is
  still 1.2 times as fast an hour there, beside `taken`; a champion is made with it;
- **level**, less than 1.0 either way: not taken;
- **perhaps**, between the two: it goes on to 2,000 and is read there by the same marks;
- **behind**, 2.0 or more under: dropped. As `ach` showed, that says nothing of a long run.

Two runs read so lie 0.8 apart by chance, so a change that does nothing reads as ahead one time in a
hundred. What is ahead is then put together, and the whole read by the same marks before a long run is made
of it: 16,000 updates beside `taken`'s 62.6%.

A larger rate goes farther along what the duels say and leaves more chance in the weights, nine times the
squares at three times the rate, and a mean of checkpoints takes that chance out where a run has had the
time to make it. So the runs keep a checkpoint every 100 updates, and each is read a second time, by the
mean of its checkpoints after 600 to 1,000 updates beside the recipe's own mean of the same (the launcher's
part `mean`): `fast`, `muon-0.8` or whatever else steps farther, ahead by that alone, goes on with its rate
falling at the end.

### The changes, and what is expected of each

- **`muon`** and **`muon-0.8`** (`train --optimizer muon --muon-size 0.8`): the matrices of the layers
  stepped by Muon (17 weights, 0.89 million numbers), the tables, the biases and the layers that give one
  number by Adam as before. At 0.2 of the rate its steps are as large as Adam's, and the largest direction
  moves some seven times less far; at 0.8 it moves half as far as Adam's and all the others farther. One
  chance in three that one of the two is ahead.
- **`twice`**: two passes over each update's duels. One chance in three to be ahead by the duel, one in
  eight by the hour, as its pass takes twice as long. Made only where `fast` is ahead: to the first order it
  moves the weights as far as one pass at twice the rate, for twice the time.
- **`fast`**: a rate of 3e-4. A minibatch is some three duels, a few hundredths of them signal, so the
  weights drift with what the duels say and wander with what they do not, both by the rate: while the
  network is far from where it is going, a larger one goes there in fewer duels. One chance in four; 1e-3
  (`rate-1e-3`) follows where it is ahead.
- **`fast+falling`**: 3e-4 lowered on a straight line over the run to 3e-5 (`train --learning-rate-decay`):
  in all as far as 1.65 times the recipe's rate goes, and little chance left in the weights at its end. One
  chance in three. Where it is ahead a rate that falls over a whole run is what follows, from nothing and
  for a champion.
- **`batch-1024`** (added on 26 December): minibatches of 1,024 decisions for 512, at 1.41e-4 for 1e-4, the
  rate at which half as many steps, each half as noisy, go as far a duel by what they learn and by chance.
  A step's time is mostly the processor's, launching the card's work, so a pass of half the steps takes
  some two thirds of its time, and a ring's updates should come 1.25 to 1.3 times as fast: what leaving out
  the surest decisions brings ([2026-12-26](2026-12-26-the-surest-decisions-left-out.md)), with every
  decision kept. For champions minibatches of 128 were level with 512
  ([2026-11-29](2026-11-29-step-fork.md)). Three chances in five to be ahead, by its pace alone.
- **`value-0.1`** (`train --value-coefficient 0.1`): the value's part in the loss at a fifth. Its own
  layers step as far with any part, since Adam sizes its steps itself; in the shared ones its push then is
  about as large as the answers', and theirs goes a quarter farther. What these layers learn first would be
  what the answers ask for. Against it: the value's is the one clear signal a young network has, and after
  16,000 updates there is little left to turn down. One chance in five; where it is behind, 2.0 is made,
  which keeps the value's push up as it fades.
- **`bonus-0.06`**: the entropy bonus at twice its size. From nothing 0.01 and 0.03 were tried, and 0.03
  was 1.7 points ahead after 1,000 updates and 2.9 after 4,000
  ([2026-12-12](2026-12-12-sureness-dials-from-nothing.md)); for a trained champion 0.05 was too much. One
  chance in six.
- **`rare`**: an answer's push counted one over the chance it was drawn at, ten times at most. One chance
  in five.
- **`margin`**: three tenths of the reward is the cards left over at the duel's end. A nearer signal while
  the duels are won by chance: one chance in three to be ahead here, and less that it lasts.
- **`lambda-0.8`** (`train --duel-gae-lambda 0.8`): an answer's credit reckoned over some five of its
  seat's transactions for twenty, the value's return with it. An update is nearly all noise: at 0.95 its
  step was a fortieth signal in October's mix of 71 decks, and at 1 it had a third as much of it a duel
  ([2026-10-22](2026-10-22-update-signal.md)). At 0.8 it had 3.8 times as much offline, for a champion that
  learned no faster by it over 1,200 updates ([2026-12-01](2026-12-01-fresh-agent.md)). Against it: a
  credit so near trusts the value, which knows nothing at first. One chance in four; should it be ahead,
  0.9 and 0.65 are made too.
- **`upgo`** (`train --upgo`): a transaction's credit goes on along what followed it for as long as each
  answer went at least as well as was expected. It came nearest of three settings tried in October, 1.9 ±
  0.8 points over for one deck copied from its pilot, under that reading's mark
  ([2026-10-16](2026-10-16-training-differences.md)). One chance in five.
- **`normed`** (`train --layer-norm`, checkpoint format 22): what each layer before a ReLU gives normalised
  over the layer, and the cards' mean as the state reads it. The cards are then 44% of what reaches the
  state's first layer before any training, and nine tenths of what the state varies by lies in some 60
  directions. It makes steps count for more while the weights are small, and less as they grow. PPO's usual
  recipe normalises what a network reads (https://arxiv.org/abs/2006.05990), and the networks of the
  strongest programs of this kind what their layers give (https://arxiv.org/abs/2511.07312). Two chances in
  five; the largest risk is that steps at the same rate are too large for it.
- **`reading`** (`train --answer-layers 2`, checkpoint format 23; added on 26 December): before it is
  scored each answer reads every card of the state apart, and every other answer, over two layers of
  attention with four heads. Until now an answer has its own cards and one mean of all the others: which
  monster stands opposite, or what lies Set beside it, reaches it blurred. What it reads is added to it by
  weights that begin at 0, so the network begins as the recipe's and answers as it does, and a trained one
  can be given it. Cards that read each other and are then averaged gave nothing that could be told at
  16,000 updates, at 1.45 times the time ([2026-12-16](2026-12-16-attention-from-nothing.md)). Answers that
  read the field's cards by a single head led early from nothing for one deck, 58.4% and 53.7% head to
  head, less after twice the training, and not at all at fourteen decks
  ([2026-11-09](2026-11-09-network-screen.md), [2026-11-12](2026-11-12-fourteen-tokens.md)). And taught the
  search's leads of 13,000 games from a trained network's own encoding of the cards, answers and cards
  related to one another by attention told no more of them than a mean does, +1.8 ± 0.8, −0.3 ± 0.7 and
  +0.7 ± 0.8 points of the pairs in one, two and four layers
  ([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)): what more games would teach such a
  network is what a run can say. One chance in five to be ahead, two in five that it is level; as what it
  is for, the answer that is right for one board and wrong for its like, is learned late, its mark is
  `full`'s: unless it is behind it goes on to 4,000. It is read by the duel, its cost apart: on a processor
  a step of it takes 1.56 times the recipe's (cards that read each other 1.59, layers normalised 1.08),
  most of it on places that hold no answer, 34 to a decision that has four, and those can be left out
  should it pay. Where it is ahead at 4,000 a champion is made with it.
- **`rows`** (`train --identity-learning-rate-scale 10`): the cards' rows at ten times the rate. One chance
  in six, from what it gave gen 1.
- **`full`** (`train --seat-view full`, checkpoint format 21; added on 26 December): shown from its first
  update all a player can tell of the duel, what was done to each card and by it, what was activated this
  turn, what lies under a monster, with no pilot beside the seat to place its cards. It is to be taken for
  being right, unless it costs ([2026-12-23](2026-12-23-champion-with-the-full-view.md)), and here its cost
  can be read: there is more to learn to read, while the network decides 15% sooner and trains on a
  decision 10% sooner ([gen 3's candidates](../docs/gen-3-candidates.md), 22). Three chances in five that
  it is level a duel, one in five each that it is ahead or behind. Its mark is its own: unless it is behind
  it goes on to 4,000, and is taken into what follows where it is not 1.0 points or more behind there.

`twice`, `fast`, `rare` and `margin` are also arms of the champions' series, each two and a half hours
there; read here first, only what is not behind is made there.

## What was read

| change | 500 updates | 1,000 updates | less the recipe there | read as |
|---|---|---|---|---|
| `fast` | 33.7% | 38.6% | +1.7 ± 0.5, +0.5 ± 0.5 | level: not taken |
| `batch-1024` | 30.3% | 38.6% | -1.7 ± 0.5, +0.6 ± 0.5 | level by its play |
| `muon` | 32.0% | 40.1% | +0.0 ± 0.5, +2.1 ± 0.5 | ahead, and at 4,000 too (below): taken |
| `bonus-0.06` | 31.8% | 39.3% | -0.2 ± 0.5, +1.3 ± 0.5 | perhaps: goes on to 2,000 |
| `normed` | 28.3% | 33.2% | -3.7 ± 0.5, -4.8 ± 0.5 | behind: dropped |

The errors are of the games alone; two runs of one recipe lie 0.85 apart by chance at 500 updates and some
0.6 at 1,000. The recipe here is `taken` alone until its second run is made.

**Three times the rate learns no faster (`fast`).** Ahead by 1.7 points at 500 updates, by 0.5 at 1,000:
what it gains it gains at the start, as larger weights would have it. Its updates move the answers half as
far again (an approximate KL of 0.011 for 0.0075), clip more (10% for 8%), and its gradients are half as
large. The mean of its checkpoints of 600 to 1,000 updates won 37.4 ± 0.5%, to be read beside the recipe's.
`rate-1e-3` is not made.

**Nor do minibatches twice as large (`batch-1024`), nor does it learn less.** Behind by 1.7 points at 500
updates, ahead by 0.6 at 1,000, with half the steps. The mean of its checkpoints of 600 to 1,000 won 36.7 ±
0.5%. It saves the card's steps: on the development machine a ring makes 1.08 times as many updates an hour
with them (below).

**Muon learns more from each duel, by the first look (`muon`).** Level at 500 updates, 2.1 ± 0.5 points
ahead at 1,000, where 2.0 is the mark for *ahead*; the mean of its checkpoints of 600 to 1,000 won 38.2 ±
0.5%, to be read beside the recipe's. Ahead by 2.1 points is 1.2 times as much learned from each duel. It
made 1,076 updates an hour where `batch-1024` made 1,066 on the same machine; the recipe's own pace there
is not measured yet. One run, just over the mark, where alike runs lie 0.6 apart: it goes on from its last
checkpoint to 4,000 updates.

**And it holds to 4,000 updates: Muon is taken.**

| updates | `muon` | the recipe | less the recipe | times as fast a duel |
|---|---|---|---|---|
| 500 | 32.0% | 32.0% | +0.0 ± 0.5 | 1.00 (0.90 to 1.13) |
| 1,000 | 40.1% | 38.0% | +2.1 ± 0.5 | 1.22 (1.11 to 1.35) |
| 2,000 | 48.8% | 45.1% | +3.7 ± 0.5 | 1.43 (1.30 to 1.58) |
| 4,000 | 55.1% | 52.2% | +2.9 ± 0.5 | 1.33 (1.21 to 1.47) |

The mark was 1.2 times as fast an hour at 4,000, and it is just over it, at 1.22: over the same 4,000
updates its own come 0.92 times as fast as the recipe's did on that machine. Beside the other changes made
at its revisions, over their first 1,000, it is some 0.97. The recipe here is `taken`, older than the last
changes of the pilots and the scripts; `fast` and `batch-1024`, made at the same revisions as `muon` and
level at 1,000, say that those changes are not what it gains by. It is one run, and 2.9 points are some
five times what two alike runs lie apart. A champion is made with it ([its
arm](2026-12-25-what-changes-the-play.md)).

**From here on the changes are made with Muon** (decided on 27 December, before any of them ran). It is in
the recipe now, and what is ahead without it might be only what it already gives: `rare` and `rows` too are
for what few decisions ask for. So those not made yet are made as `muon+rare`, `muon+rows`, `muon+margin`,
`muon+upgo`, `muon+reading`, `muon+full`, `muon+value-0.1`, `muon+lambda-0.8`, and `muon+bonus-0.06` to
2,000 updates in place of `bonus-0.06`; each is read beside `muon`'s own curve above by the same marks
(`tools/learns_faster_report.py --beside muon`). In place of the recipe made once more, `muon` is made once
more, from another first network (seed 2020), and a change is read beside the mean of the two. In place of
`fast+falling` comes `muon+batch-1024`: half the steps, 1.08 to 1.14 times the updates an hour, level
without Muon. *Expected of it:* level a duel, two chances in three, and then taken for its pace. The
chances written above for the others stand, but for `rare` and `rows`, one in eight each now. `muon-0.8` is
made as it was to be.

**A bonus twice as strong learns a little more, perhaps (`bonus-0.06`).** Level at 500 updates, 1.3 ± 0.5
points ahead at 1,000, between the marks: it goes on from there to 2,000. Its answers stay more open, their
entropy 0.96 for 0.62 by the end, and its updates move them a little less (a KL of 0.0069 for 0.0076). The
mean of its checkpoints of 600 to 1,000 won 38.3 ± 0.5%, to be read beside the recipe's.

**Normalised layers learn much less (`normed`).** Behind by 3.7 points at 500 updates and by 4.8 at 1,000,
as if it had met 0.57 times the duels, and the mean of its checkpoints of 600 to 1,000 won no more, 33.2%.
Two chances in five were given it to be ahead. Its steps are not too small: its updates move the answers
further than the recipe's (a KL of 0.0098 for 0.0075) with gradients a third larger, and it ends with more
open answers (an entropy of 0.70 for 0.62) and a value that explains less of the results (0.28 for 0.30).
So a larger rate would not mend it; a smaller one might, but five points are more than any rate has moved
here. That steps at this rate are too large for it was the risk written down beforehand. Another reading is
that a normalised layer no longer tells how much of a thing there is, only which, where counts and ATK
decide much; nothing here tells the two apart. It is not joined to any other change, and no champion is
made with it.

### What a ring's pace follows

A ring of four from nothing's network on the development machine, 76 updates of each after its first ones
(`experiments/commands/ring-pace.sh`), updates an hour:

| the duels' threads | threads that build a pass's minibatches | minibatches of | updates an hour | |
|---|---|---|---|---|
| 24 | 1 | 512 | 1,057 | |
| 24 | 3 | 512 | 1,060 | |
| 36 | 1 | 512 | 1,047 | |
| 36, giving way to the network's (`--pool-yields`) | 3 | 512 | 1,117 | 1.06 times |
| 36, giving way | 3 | 1,024 | 1,210 | 1.14 times |

More threads alone bring nothing there: the card's passes hold the ring back. The four runs make theirs in
turn, one takes 3.4 s, and a round of the ring, one pass of each, 13.6. With the duels' threads giving way
a pass is a twentieth shorter, with half the steps a seventh. The CUDA machine, of 20 threads, gives the
same picture: 906 updates an hour with 24 threads and three builders, 946 with 36 giving way (1.04 times),
1,054 with minibatches of 1,024 besides (1.16 times). Both machines' runs are made with 36 giving way from
here on.

**With Muon, minibatches twice as large learn less (`muon+batch-1024`, read on 2026-12-28).** Beside `muon`
it is 1.8 ± 0.5 points behind at 500 updates (30.2%) and 1.9 ± 0.5 at 1,000 (38.2%); by the mean of its
checkpoints of 600 to 1,000, 2.5 ± 0.5 (35.7% for 38.2%). It makes 1,259 updates an hour, some 1.14 times
as many as minibatches of 512 do there, which is worth 1.3 points: not enough to make up for it. It is not
taken, and minibatches stay at 512. Muon's steps have a length of their own, so half as many of them go
half as far; a longer step was not tried with them.

**All a player can tell of the duel costs nothing to learn from (`muon+full`, read on 2026-12-28).** Beside
`muon` it is level a duel: 31.8% at 500 updates (−0.3 ± 0.5) and 40.2% at 1,000 (+0.1 ± 0.5); by the mean
of its checkpoints of 600 to 1,000, 37.8% for 38.2% (−0.4 ± 0.5). Its ring reports 1,379 updates an hour.
By its own mark it goes on to 4,000, where it is taken into what follows unless it is 1.0 points or more
behind.

**An answer's credit reckoned over fewer of its seat's transactions teaches far more (`muon+lambda-0.8`,
read on 2026-12-28).** Beside `muon` it is 4.9 ± 0.5 points ahead at 500 updates (36.9%) and 5.1 ± 0.6 at
1,000 (45.2%); by the mean of its checkpoints of 600 to 1,000, 5.2 ± 0.5 (43.4% for 38.2%). That is 1.5
times as much learned from each duel, and the largest gain of any change read here, some eight times what
two alike runs lie apart. One chance in four was given it. Its ring reports 1,253 updates an hour. It is
ahead with 13 of the 14 kinds of deck that hold the most lists at 1,000 updates and level with the other.

What differs in training, over the last 100 of the 1,000 updates, `muon` first: the credits spread half as
wide before they are normalised (0.40 for 0.20); its answers are surer, their entropy 0.63 for 0.41; its
updates move them somewhat more (a KL of 0.0090 for 0.0126); the value explains the duels' results about as
well (0.30 and 0.31); and it is asked at chain windows half as often again (18,400 decisions an update for
26,900, passing at 13,700 and 22,400), with duels as long. The last would be so if it kept its Set cards
for longer; that is not measured yet.

By the mark it goes on to 4,000 updates, and 0.9 and 0.65 are made, as was written beforehand. Against its
lasting: a short credit leans on the value, and for a trained champion of the second generation λ 0.8 gave
+0.26 ± 0.34 at 240 updates ([2026-12-01](2026-12-01-fresh-agent.md)). *Expected:* at 4,000 it is still 1.2
times as fast an hour, three chances in five; 0.9 lies between 0.95 and 0.8, three in four; 0.65 is ahead
of 0.8 by 1.0 or more, one in four. A neighbour that is 1.0 or more ahead of 0.8 at 1,000 goes on to 4,000
beside it; otherwise 0.8 is the one to take. A champion is made with what is taken.

**The value's part in the loss at a fifth learns less (`muon+value-0.1`, read on 2026-12-28).** Behind
`muon` by 1.2 ± 0.5 points at 500 updates (30.9%) and by 2.0 ± 0.5 at 1,000 (38.1%); by the mean of its
checkpoints, by 2.6 ± 0.5 (35.6%). It is dropped, and `muon+value-2` is made, as was written beforehand.
*Expected of it:* one chance in four to be ahead, one in two that it is level.

**The lead of `muon+lambda-0.8` is a head start, gone by 4,000 updates (read on 2026-12-28).** It is not
taken.

| Updates | `muon` | `muon+lambda-0.8` | Ahead by | As much as so many times the duels |
|---|---|---|---|---|
| 500 | 32.0% | 36.9% | +4.9 ± 0.5 | 1.5 |
| 1,000 | 40.1% | 45.2% | +5.1 ± 0.6 | 1.5 |
| 2,000 | 48.8% | 51.2% | +2.4 ± 0.5 | 1.3 |
| 4,000 | 55.1% | 54.9% | -0.2 ± 0.5 | 1.0 |

Its answers stay surer all along (entropy 0.35 for 0.51 over the last 100 updates of 4,000) and its updates
move them ever further (a KL of 0.019 for 0.008, where at 1,000 it was 0.013 for 0.009). So the mean of the
last six checkpoints of each (3,500 to 4,000 updates) was measured too: it gains more by it, 56.3% for its
54.9 (+1.3 ± 0.5) where `muon` gains 0.6 ± 0.5 (55.7%), and is 0.6 ± 0.5 ahead there. A part of what it
lost is its steps' own unrest, but no more than that part: 1.7 points would be 1.2 times as fast.

*What it says of this series.* A lead of five points at 1,000 updates, some eight of its errors, was worth
nothing at 4,000, as sixteen earlier runs had it (a lead at 1,000 goes with the lead at 4,000 at r = 0.21).
So an hour drops what is behind, and takes nothing: only 4,000 updates do. 0.65 and 0.9 are not made, as
0.8 is not taken; nor are `rare`, `margin`, `rows` and `upgo` from nothing, whose hour would settle
nothing, two of which are tried on a champion in any case. `muon` once more on another seed, `reading`,
`full`, `muon-0.8`, `value-2` and the stronger bonus stay.

**Muon with steps four times as large learns a little more, perhaps (`muon-0.8`, read on 2026-12-28).**
Level at 500 updates beside `muon` (33.1%, +1.0 ± 0.5), 1.9 ± 0.5 points ahead at 1,000 (42.0%) and 2.0 ±
0.5 by the mean of its checkpoints of 600 to 1,000 (40.2%): at the mark for *ahead* or just under it, and
1.05 times as fast by the hour on the CUDA machine. Its updates move the answers more, a KL of 0.013 to
0.015 for 0.006 to 0.010. As an hour takes nothing, it goes on to 4,000 updates, last in that machine's
order, and is read at 2,000 and there beside `muon` and its second seed. *Expected:* as with λ 0.8, whose
updates moved the answers more too, the lead is gone by 4,000, two chances in three.

**The value's part in the loss doubled learns much less (`muon+value-2`, read on 2026-12-28).** Behind
`muon` by 4.1 ± 0.5 points at 500 updates (27.9%) and by 5.3 ± 0.5 at 1,000 (34.8%), as 0.64 times the
duels; by the mean of its checkpoints of 600 to 1,000, by 5.2 ± 0.5 (33.0%). Its value foretells the result
no better (0.30 of the outcome's variance explained over its last 50 rows, for `muon`'s 0.31 there). It is
dropped. With a fifth behind too, the value's part stays at 0.5.

**Answers that read the cards learn far more from each duel (`muon+reading`, read on 2026-12-28).** The
furthest ahead of any change at 1,000 updates, and by more there than at 500:

| Updates | `muon` | `muon+reading` | Ahead by | As much as so many times the duels |
|---|---|---|---|---|
| 500 | 32.0% | 40.9% | +8.9 ± 0.5 | 2.14 (1.98 to 2.32) |
| 1,000 | 40.1% | 49.9% | +9.8 ± 0.6 | 2.25 (2.02 to 2.51) |

By the mean of its checkpoints of 600 to 1,000 it is ahead by 9.7 ± 0.6 (47.9% for 38.2). It makes 830
updates an hour on the CUDA machine where `muon` made 1,071 over its first 1,000, so by the hour it learns
1.74 times as fast. One chance in five was given it to be ahead.

Unlike λ 0.8's, its lead does not come with surer answers: over its last 50 rows their entropy is 0.67 for
`muon`'s 0.64, and its value explains as much of the results (0.31 of the variance for 0.31). Its updates
move the answers more, most of all early (a KL of 0.013 for 0.006 over rows 50 to 100, 0.012 for 0.010 over
the last 50). As an hour takes nothing, it goes on to 4,000 updates, first in the CUDA machine's order, and
is read at 2,000 and there. *Its mark there,* written before it goes on: 1.2 times as fast an hour is, at
this pace, some 1.55 times as much from each duel, four points over `muon`'s 55.1%. *Expected:* ahead by
the duel, three chances in four; by those four points, one in two. Taken or not, it is then asked the 400
decisions of [the other player's](2026-12-28-does-another-player-know-better.md): no change yet has made a
network that tells its mistakes from their matches better than the others, and this one is built to read
the board anew for each answer.

**Two more, on top of it (written on 2026-12-28, before either is made).** Cards that read each other gave
nothing that could be told at 16,000 updates ([2026-12-16](2026-12-16-attention-from-nothing.md)), but
there an answer still had one mean of them, the very thing `reading` leaves out: what the cards had read of
each other was averaged away again. That record held the answers reading such cards to be its second half,
and it was never made. Both are made with Muon and read beside `muon+reading`, by the marks above, an hour
each on the CUDA machine once `muon+reading` has its 4,000 updates; is that no longer ahead of `muon`
there, neither is made.

- **`muon+reading+attending`**: the cards read each other over two layers first (`train
  --board-representation attended-mean`), and the answers, and the state's mean, read those. What a Set
  card or a monster is worth hangs on what lies beside it, and an answer would read it already told so.
  Against it: the answers' second look can join two cards by itself, a learner has more to learn before it
  gains, and a training step takes some 1.5 times as long as `reading`'s on a processor, twice the
  recipe's. *Expected:* level, one chance in two; ahead by 2.0, one in four. It goes on to 4,000 only where
  it is ahead, as it costs more.
- **`muon+reading-1`**: one layer in place of two, the cards and the other answers looked at once. It tells
  whether the second look is what gains, and is the cheaper. Within 1.0 of `muon+reading` it goes on to
  4,000 beside it, to be taken in its place where it is level there. *Expected:* 2 to 3 points behind; one
  chance in three that it is level.

**`muon+reading+attending`, read on 2026-12-28: behind, and dropped.** It won 38.4% at 500 updates and
47.6% at 1,000, for the 40.9 and 49.9 of `muon+reading`: 2.5 ± 0.5 and 2.3 ± 0.6 points under it on the
same games, the mean of its checkpoints of 600 to 1,000 1.5 ± 0.5 under, at 549 updates an hour for 830. It
is 7.9 ± 0.5 ahead of `muon`, all of it and more what the answers' own reading brings. Asked the searched
decisions, it is not another player either: 64.3 ± 0.5% of the large mistakes made again and 95.5 ± 0.2% of
the right plays kept, for 64.4 and 95.1 of `muon+reading` at that age. That is an hour from nothing:
whether the cards' reading of each other would pay later is not said.

**`muon+reading-1`, read on 2026-12-28: behind by more than its mark, and not taken on.** It won 40.3% at
500 updates and 48.7% at 1,000, for 40.9 and 49.9: 0.6 ± 0.5 and 1.3 ± 0.5 points under `muon+reading` on
the same games, where 1.0 was the most allowed at 1,000; the mean of its checkpoints of 600 to 1,000 is 0.3
± 0.5 under. It made 877 updates an hour for 830, 0.96 times as fast in all. It is 9.0 ± 0.5 ahead of
`muon` for the two layers' 10.2: the first look brings nearly all of the gain, and the second costs little
enough to stay. Asked the searched decisions, it makes 65.3 ± 0.4% of the large mistakes again and keeps
95.8 ± 0.2% of the right plays, for 64.4 and 95.1: the same player.

**The recipe from another first network (read on 2026-12-28).** `muon` made once more on seed 2020 won
31.9% at 500 updates and 39.3% at 1,000, for 32.0 and 40.1 on seed 2016: 0.17 ± 0.52 and 0.74 ± 0.54 points
under it on the same deals, the mean of its checkpoints of 600 to 1,000 37.0 for 38.2 (1.22 ± 0.51 under).
Two first networks lie no farther apart than two alike runs of one. Beside the mean of the two at 1,000,
39.7%, `muon+reading` is 10.2 ± 0.5 ahead (2.35 times as fast a duel, 1.81 an hour), `muon-0.8` 2.3 ± 0.5
and `muon+full` 0.5 ± 0.5: no reading above changes.

**What `muon+reading` is asked at 4,000 besides (written on 2026-12-28, before it gets there).** Gen 3's
network of 16,000 updates spends a defence that works once on the first attack that comes, whatever
stronger monster stands beside the attacker ([answers given by
habit](2026-12-23-can-the-network-tell-its-mistakes.md)). An answer that reads the cards apart can compare
the two. At the 1,351 such decisions of Gorz in the searched games, `muon` and `muon+reading` at 4,000 are
asked how likely each is to wait where a stronger attacker stands there and where none does. No mark hangs
on it; it says whether what the answers read is put to that use. *Expected:* `muon` waits as seldom in
both; `muon+reading` clearly oftener where a stronger one stands, one chance in three so early.

**What `muon+reading` plays otherwise after its hour (read on 2026-12-28, no mark fixed before).** Seven
networks were asked the same decisions of the 18,008 searched games: 71,086 drawn at random of those with
more than one answer, the 11,690 large mistakes, and 11,511 where the searched network's own choice was
better by ten points or more than all else tried. The search has played on every answer it held likely, so
what each network would choose there has a worth: known at 99% of them. It is worth in the hands of the
searched network, one of the older recipe at 16,000 updates.

| Network | Alike with `muon` at 1,000 | Alike with it at 2,000 | A decision's worth, points | Same large mistake | The better play there | Right kept |
|---|---|---|---|---|---|---|
| `muon+reading`, 1,000 | 80.5% | 82.3% | −0.433 ± 0.014 | 64.4% | 16.0% | 95.1% |
| `muon`, 1,000 | | 84.8% | −0.682 ± 0.017 | 58.6% | 18.9% | 92.6% |
| `muon`, 1,000, seed 2020 | 82.4% | 80.7% | −0.826 ± 0.019 | 56.0% | 20.4% | 89.4% |
| `muon-0.8`, 1,000 | 84.6% | 84.5% | −0.513 ± 0.014 | 62.4% | 16.9% | 94.8% |
| `muon`, 2,000 | 84.8% | | −0.460 ± 0.014 | 65.5% | 15.8% | 94.9% |
| `muon`, 4,000 | 79.1% | 85.3% | −0.288 ± 0.012 | 69.1% | 14.6% | 96.6% |
| the older recipe, 16,000, another run | 76.7% | 80.6% | −0.116 ± 0.009 | 73.4% | 12.9% | 98.3% |

- **It is the same play, learned sooner.** It parts from `muon` at 1,000 at 19.5% of the decisions, where
  `muon` from another first network parts at 17.6%; and by the worth of its
  play, the mistakes and what is kept it stands where `muon` stands at 2,000.
- **What it has over `muon` at 1,000 is spread over everything**: 0.25 ± 0.02 points a decision; 0.43 ±
  0.04 at commands of the Main Phase, 0.21 ± 0.03 of the Battle Phase, 0.16 ± 0.02 at chain windows; early
  turns and late, a Set card opposite or none. Its commonest change is to pass where `muon` used a card,
  worth 3.11 ± 0.19 points each.
- **Over `muon` at 2,000 it has a little where there is much to compare**: +0.13 ± 0.04 points a decision
  with five answers or more in its own Main Phase, −0.02 ± 0.02 at chain windows, +0.02 ± 0.01 over all.
- **The named habits are untouched, in all seven.** Gorz is held at none to 0.2% of the attacks where a
  stronger attacker waits, its chance 0.2 to 1.3%; Fulhelmknight never; an attack into stronger monsters
  only is stopped at none to two of 29. Seeing the two cards apart does not teach a play that is hardly
  ever tried.
- **The more a network learns, the more of the large mistakes it shares**: 58.6, 65.5 and 69.1% along
  `muon`'s run, 73.4% for the older recipe's other run, while it keeps more of what is right. The mistakes
  are chosen as those of a trained network, so an untrained one shares fewer by being elsewhere; but that
  three recipes come to the same ones says they are where this training leads, not a run's chance.
- **In its own duels too.** On 640 deals of the tournament lists against batch seven it won 54.5%, `muon`
  at 1,000 41.9 and 40.8 on its two seeds, `muon` at 2,000 50.0 (4.5 ± 2.2 under it). Its turns, summons,
  Set cards and cards used are those of `muon` at 2,000 to within a tenth of each; it attacks 6% oftener
  and ends its turn from the Battle Phase oftener, 0.6 times in ten turns for 0.2, where the two seeds of
  `muon` lie at 0.7 and 0.05.

Each network made from here on is asked the same questions (minutes on a processor): whether it leaves the
way the others go, to fewer of the same mistakes at as much of the right kept, is told there long before a
champion's search. By that, `muon+reading` is so far a faster way to the same player.

**A bonus twice as strong, with Muon, falls behind (`muon+bonus-0.06`, read on 2026-12-28).** 32.9, 40.6
and 47.3% at 500, 1,000 and 2,000 updates: 1.0 ± 0.5 and 0.9 ± 0.5 points over `muon`, then 1.5 ± 0.5 under
it. It is not taken. It was asked the same decisions, with two more:

| Network | A decision's worth, points | Same large mistake | The better play there | Right kept |
|---|---|---|---|---|
| `muon+bonus-0.06`, 1,000 | −0.985 ± 0.020 | 58.5% | 19.7% | 87.6% |
| `muon+bonus-0.06`, 2,000 | −0.770 ± 0.017 | 61.3% | 18.1% | 90.1% |
| `muon+full`, 1,000 | −0.649 ± 0.017 | 57.8% | 18.7% | 92.9% |
| `muon+lambda-0.8`, 4,000 | −0.315 ± 0.012 | 64.8% | 17.3% | 96.1% |

More tries at other plays cost it right ones and spare it hardly any of the mistakes: at 2,000 updates it
leaves the right play twice as often as `muon` (9.9% for 5.1) and repeats 61.3% of the mistakes for 65.5.
The named habits stand: it holds Gorz at none of the attacks where a stronger attacker waits, its chance
1%. `muon+full` stands where `muon` does. `muon+lambda-0.8`, level with `muon` at 4,000 in strength, is the
one that parts from its way: it repeats some 4 points fewer of the mistakes and finds the better play some
3 oftener, and leaves the right play a little oftener, 3.9% for 3.4. There are eighteen decisions it was
right at to one large mistake, so that is no fewer large mistakes in all.

**A network shown all a player can tell of the duel is as strong at 4,000 updates, and is taken
(`muon+full`, read there on 2026-12-28).** Beside `muon` it wins 49.0% for 48.8 at 2,000 updates (+0.1 ±
0.5) and 55.5% for 55.1 at 4,000 (+0.3 ± 0.5), level at every point as at 500 and 1,000. By its own mark,
not 1.0 or more behind, it goes into gen 3's recipe from here on: for what it mends of the seat's blind
spots, not for strength. Nor is it another player. Asked the searched decisions at 4,000 it makes 68.8% of
the large mistakes again for `muon`'s 69.1, takes the better play at 13.8% for 14.6 and keeps 97.0% of the
right answers for 96.6.

**Answers that read the cards are taken (`muon+reading`, read at 4,000 updates on 2026-12-28).** The mark
was some four points over `muon` there, 1.2 times as fast an hour.

| Updates | `muon` | `muon+reading` | Ahead by | As much as so many times the duels | An hour |
|---|---|---|---|---|---|
| 500 | 32.0% | 40.9% | 9.0 ± 0.5 | 2.16 | 1.73 |
| 1,000 | 39.7% | 49.9% | 10.2 ± 0.5 | 2.35 | 1.89 |
| 2,000 | 48.8% | 55.8% | 7.0 ± 0.6 | 2.16 | 1.74 |
| 4,000 | 55.1% | 60.8% | 5.6 ± 0.5 | 1.87 | 1.50 |

At 4,000 it is past the older recipe's every-list network at 8,000 (59.2%). The lead grows smaller with the
duels, in points and as so many times the duels both: some of it is a sooner start, and how much is left
later is what its run to 8,000 tells. The runs that waited for this lead are made.

**Its play at 4,000.** The same searched decisions:

| Network | A decision's worth, points | Same large mistake | The better play there | Right kept |
|---|---|---|---|---|
| `muon+reading`, 2,000 | −0.243 ± 0.011 | 67.0% | 15.3% | 97.0% |
| `muon+reading`, 4,000 | −0.166 ± 0.009 | 67.2% | 15.7% | 97.8% |
| `muon`, 4,000 | −0.288 ± 0.012 | 69.1% | 14.6% | 96.6% |
| the older recipe, 16,000, another run | −0.116 ± 0.009 | 73.4% | 12.9% | 98.3% |

From 2,000 to 4,000 updates it shares no more of the large mistakes (67.0 and 67.2%) while it keeps more of
what is right, where along `muon`'s run both grew together: it makes some four points fewer of them than a
network whose play is worth as much would, between `muon` at 4,000 and the older recipe. That is a first
sign of leaving the others' way, a small one and with no mark fixed for it, and two other readings do not
bear it out. At the 400 decisions put to a language model it finds 8.5% of the better plays and tells a
mistake from its match by 6.5 ± 2.2, where our other networks lie from 5.0 to 12.5; and Gorz is held at
0.6% of the attacks where nothing stronger waits and at none where it does, where clearly oftener was given
one chance in three. Its large mistakes in duels of its own, from the search of its 8,000 updates, decide
it.

**Four runs for the night (written on 2026-12-28, before any is made, and before `muon+reading` and
`muon+full` are read at 4,000).**

- **`muon+reading+full`**, to 4,000 updates on the development machine: answers that read each card, and
  cards that carry all a player can tell of them. Neither was tried with the other: the full view gave
  nothing where an answer reads the mean of the cards (0.5 ± 0.5 at 1,000), and most of what it adds is
  said of one card, what was done to it and by it, which a mean blurs. It is read beside `muon+reading` at
  4,000: taken unless 1.0 or more behind, since the full view mends the seat's blind spots, and *ahead* at
  2.0. *Expected:* level, three chances in five; ahead, one in four. It is not made if `muon+reading` is no
  longer ahead of `muon` at 4,000.
- **`muon+floor-0.03`** (`train --floor 0.03`), to 4,000 updates on the development machine: at three in a
  hundred of the decisions the search searches, the answer is drawn evenly among the network's second to
  sixth likeliest, and one that loses is learned from by the small chance the network gave it
  ([2026-12-03](2026-12-03-floor-by-chance.md)). The habits the search finds against it are answers it all
  but never tries; a larger bonus made it try everything and cost it right ones, for hardly a mistake less.
  This tries as much and leaves its own chances as sharp. It was built for a champion and never run from
  nothing. It is read for its play before its strength, by the searched decisions, beside `muon` at 4,000
  (69.1% of the large mistakes made again, 96.6% of the right answers kept): *another play* where it makes
  4 points or more fewer of them and keeps the right ones within 1.0; and by its strength it is not to be
  3.0 or more behind. *Expected:* no other play, three chances in four; 1 to 2 points behind.
- **`muon+reading` from seed 2020**, to 4,000 updates on the development machine: whether its lead is the
  recipe's or the first network's. *Expected:* within 1.5 points of seed 2016's at 4,000, nine chances in
  ten. Not made if `muon+reading` is no longer ahead there.
- **`muon+reading` on to 8,000 updates**, on the CUDA machine: beside `taken`, 59.2% at 8,000 and 62.6% at
  16,000. *Expected:* as strong as `taken` at 16,000 or more, three chances in five. A network as strong as
  the searched one, made another way, is then the one to search: at even standings its large mistakes a
  game say what these decisions of another's games cannot, whether it errs less in duels of its own. Not
  made if its lead is gone at 4,000.

**`muon+reading` at 8,000 updates (read on 2026-12-29).** 64.23% against batch seven on the lists' suite:
3.5 ± 0.5 over its own 4,000, 5.0 ± 0.6 over `taken` at 8,000 and 1.6 ± 0.5 over `taken` at 16,000, with
half its duels. The older recipe at 32,000 has 66.6. This stretch went at some 655 updates an hour.

At the same searched decisions it now leaves the others' way more plainly:

| Network | A decision's worth, points | Same large mistake | The better play there | Right kept |
|---|---|---|---|---|
| `muon+reading`, 4,000 | −0.166 ± 0.009 | 67.2% | 15.7% | 97.8% |
| `muon+reading`, 8,000 | −0.150 ± 0.010 | 64.5 ± 0.4% | 17.7 ± 0.4% | 98.0 ± 0.1% |
| `taken`, 16,000 | −0.116 ± 0.009 | 73.4 ± 0.4% | 12.9 ± 0.3% | 98.3 ± 0.1% |

The networks whose answers read the mean of the cards make more of these mistakes the longer they learn;
this one now makes fewer, 8.9 points under `taken` at nearly as many right answers kept. But they are the
mistakes of a network made as `taken` was, which shares its ways: another network may only have its own in
their place.

**Its own duels are searched to tell (written before the search is made).** 1,000 games of it against
itself among the tournament lists, by the agreed screen, on the deals of the first thousand searched games
(`experiments/commands/own-duels.sh`), beside all 17,000 of those of the older recipe at 16,000 updates,
0.66 large mistakes a game. Taken at that network's standings, its own a game less those: *it errs less* at
0.07 or more under and by two errors; *no less* where it is under by less than 0.035; between, neither is
said. The older network's games were played before the card scripts were last mended. *Expected:* 0.02 to
0.06 under; 0.07 or more, one chance in three.

**It errs less in duels of its own (read on 2026-12-29).** By the mark fixed before the search, met by
little:

| | `muon+reading`, 8,000 | The older recipe, 16,000 | Less |
|---|---|---|---|
| Games searched | 1,000 | 17,000 | |
| Large mistakes a game, at the older's standings | 0.582 ± 0.026 | 0.658 ± 0.007 | −0.076 ± 0.027 |
| Points in them, a game | 13.96 ± 0.69 | 15.82 ± 0.19 | −1.86 ± 0.72 |
| Points in all the search finds, a game | 14.93 ± 0.77 | 16.59 ± 0.20 | −1.66 ± 0.80 |

As counted it makes 0.597 ± 0.028 a game, in 65.4 decisions a game for 67.3. By pairs of games with the
thousand on the same deals the difference is −0.066 ± 0.037. Every kind of decision has its part: 17.8 per
thousand for 19.1 in the Main Phase, 5.6 for 6.3 at chain windows, 2.9 for 3.1 in the Battle Phase. And it
is less sure of the wrong answer where it errs: it gives it 95% or more in 26 ± 2% of its large mistakes
for some 32%, and the better play less than 1% in 30 ± 2% for some 40% (three of the older network's
thousands).

So the mistakes it no longer shares with the older network did not all come back as others of its own. It
is an eighth fewer, not another player: seven in eight are still there, at 1.6 points more strength and
half the duels.

**And it goes on to 16,000 updates (written on 2026-12-29, before it does).** The older recipe gained 3.4
points from 8,000 to 16,000 updates and 4.0 to 32,000, where it has 66.6. *It learns on as that one did* at
3.0 or more over its own 8,000. *Expected:* 67 to 68%, level with the older recipe at 32,000 or past it,
four chances in five; and the share of the older network's large mistakes it makes again no higher than at
8,000 (64.5%), three in five.

**Its own duels are searched once more at 16,000 (written before it is there).** The same thousand deals
beside the same 17,000 games, at their standings: *it errs a fifth less* at 0.13 or more under 0.658 and by
two errors; *no less than at 8,000* where it is under by less than 0.076; between, it goes on falling by
too little to tell with a thousand games. *Expected:* 0.09 to 0.14 under; a fifth, two chances in five.

**At 16,000 updates (read on 2026-12-29): as strong as the older recipe at 32,000, and it makes other
mistakes.** 66.79% against batch seven on the lists' suite: 2.5 ± 0.5 over its own 8,000, so under the mark
of 3.0 for learning on as the older recipe did, and a little under what was expected of it; 4.2 ± 0.5 over
`taken` at 16,000, and level with the older recipe at 32,000, 0.2 ± 0.5 over it, with half its duels.

At the same searched decisions, now beside a network as strong as it:

| Network | Strength | A decision's worth, points | Same large mistake | The better play there | Right kept |
|---|---|---|---|---|---|
| `muon+reading`, 8,000 | 64.2% | −0.150 ± 0.010 | 64.5 ± 0.4% | 17.7 ± 0.4% | 98.0 ± 0.1% |
| `muon+reading`, 16,000 | 66.8% | −0.111 ± 0.009 | 61.2 ± 0.4% | 19.9 ± 0.4% | 98.2 ± 0.1% |
| `taken`, 16,000 | 62.6% | −0.116 ± 0.009 | 73.4 ± 0.4% | 12.9 ± 0.3% | 98.3 ± 0.1% |
| the older recipe, 32,000 | 66.6% | −0.080 ± 0.008 | 73.6 ± 0.4% | 13.7 ± 0.3% | 98.7 ± 0.1% |

- **It goes on leaving the others' way.** It makes 61.2% of these mistakes again, for 64.5 at 8,000: no
  higher, as was expected at three in five. The older recipe makes 73.4% of them in another run and 73.6%
  in the searched one trained on to 32,000 updates, and `muon` made more of them the longer it learned.
- **But the worth of its play is no better there.** −0.111 for the older recipe's −0.080: it leaves the
  right play a little oftener, 1.8% for 1.3, and right decisions are many. The older recipe's network at
  32,000 is the searched network itself, trained on, which helps it here; what stands against that is a
  duel of its own.
- **A named habit gives way, and in both.** Where a stronger attacker waits beside the one that attacks
  (628 decisions) it holds Gorz back at 28.5%, and at 1.5% of the 716 where none does. At 8,000 it did so
  at 1.9 and 1.3%, and the searched network at none. The older recipe at 32,000 holds it at 30.1 and 2.0%.
  So this patience is not beyond what they are shown nor a matter of the way they read: it comes with some
  66% of strength, and it comes suddenly, within one doubling. Fulhelmknight's is not there yet in either
  (none of 173).
- At the 400 decisions put to a language model it finds 12.5% of the better plays and tells a mistake from
  its match by 9.0 ± 2.7; at 4,000 it was 8.5 and 6.5 ± 2.2, and the older recipe at 32,000 has 11.0 and
  8.5 ± 2.3.

**Its own duels at 16,000 (read on 2026-12-29): no fewer large mistakes than at 8,000.** By the marks fixed
before, not a fifth less, and under what was expected:

| | 8,000 updates | 16,000 updates |
|---|---|---|
| Large mistakes a game, at the older's standings | 0.582 ± 0.026 | 0.586 ± 0.028 |
| Less the older recipe at 16,000 (0.658) | −0.076 ± 0.027 | −0.071 ± 0.029 |
| Points in them less that recipe's, a game | −1.86 ± 0.72 | −2.15 ± 0.76 |
| What the search adds at play, points | 17.0 ± 1.4 | 14.9 ± 1.5 |

As counted it makes 0.637 ± 0.030 a game in 69.1 decisions; the two ages of it are 0.007 ± 0.034 apart at
even standings. That does not say the doubling's 2.5 points came elsewhere: on a third network's decisions
the later age's choices are worth 2.6 ± 0.6 points a game more, all of it at choices 10 or more points
apart, and a count made in a network's own duels, by its own play, does not show it
([2026-12-29](2026-12-29-what-the-count-misses.md)). The goat networks were level in theirs from 4,000
updates on. That it goes on parting from the older network's mistakes, 61.2% made again for 64.5, means
others of its own have come in their place.

**All a player can tell, shown to answers that read the cards (`muon+reading+full`, read on 2026-12-29):
taken, a little ahead.** On the same games as `muon+reading`:

| Updates | `muon+reading` | `muon+reading+full` | Ahead by | As much as so many times the duels |
|---|---|---|---|---|
| 500 | 40.9% | 40.5% | −0.4 ± 0.5 | 0.97 (0.90 to 1.04) |
| 1,000 | 49.9% | 49.7% | −0.2 ± 0.5 | 0.98 (0.91 to 1.06) |
| 2,000 | 55.8% | 56.2% | +0.4 ± 0.5 | 1.05 (0.92 to 1.21) |
| 4,000 | 60.8% | 62.0% | +1.2 ± 0.5 | 1.27 (1.04 to 1.55) |

By its marks it is taken (not 1.0 behind) and not *ahead* (2.0). The lead comes late and has grown at each
reading; where the answers read the mean of the cards the same view gave 0.3 ± 0.5 at 4,000. Two runs of
one recipe lie 0.4 points about their mean at that age, so one run does not settle that it grows. It made
775 updates an hour on the development machine.

Asked the searched decisions, with no mark fixed, it makes 65.2 ± 0.4% of the older network's large
mistakes again for the 67.2 of `muon+reading` at that age, plays the better answer in 16.7 ± 0.3% of them
for 15.7, and keeps 97.2 ± 0.2% of the right ones for 97.8; a decision of its choosing is worth −0.193 ±
0.010 points for −0.166. It goes its own way a little sooner, and for right answers as well as for wrong
ones.

**It goes on to 16,000 updates (written on 2026-12-29, before it does)**, on the development machine after
the goat run and `muon+floor-0.03`. This is gen 3's recipe with all that was taken, so it is the network
champions would begin from, and the one to say whether the late lead is real. Its first 4,000 were made
before the view's last mending, by which a card an effect puts face-down is no longer told as Set (9 of
501,049 face-down cards among these lists and the pool's); the rest is made with it. Read beside
`muon+reading` at 8,000 (64.2%) and at 16,000: *the view pays with these answers* at 2.0 or more ahead at
16,000, *level* under 1.0, between them perhaps. *Expected:* 1 to 2 points ahead; 2.0 or more, one chance
in three.

At 16,000 its own duels are searched like the others', the same thousand deals beside the same 17,000 games
at their standings. *It errs a fifth less* at 0.13 or more under 0.658 and by two errors; and beside
`muon+reading` at 16,000, pair by pair, *the view lowers them* at 0.07 or more under and by two errors.
*Expected:* 0.09 to 0.15 under the older recipe; lower than `muon+reading`'s by the mark, one chance in
six.

**`muon+reading+full` at 16,000 updates (read on 2026-12-31): level with `muon+reading`, and the strongest
network of the 7M size made from nothing so far.** On the same games:

| Updates | `muon+reading` | `muon+reading+full` | Ahead by |
|---|---|---|---|
| 8,000 | 64.2% | 64.6% | +0.4 ± 0.5 |
| 16,000 | 66.8% | 67.5% | +0.7 ± 0.5 |

Under 1.0, so by the mark *level*: the late lead at 4,000 did not grow, and the 1 to 2 points expected are
not there. What the view shows costs nothing and buys at most a point; it stays for what it shows. It
gained 2.6 ± 0.5 points from 4,000 to 8,000 and 2.9 ± 0.5 from there to 16,000, no slower at the end. It is
4.9 ± 0.5 over `taken` at 16,000 and 0.9 ± 0.5 over the older recipe at 32,000, with half its duels.

At the searched decisions, with no mark fixed, it goes further the way `muon+reading` went: 60.0 ± 0.5% of
the large mistakes made again for 61.2, the better answer in 21.6 ± 0.4% of them for 19.9, and 97.5 ± 0.1%
of the right ones kept for 98.2; a decision of its choosing is worth −0.126 ± 0.010 points for −0.111.

**Its own duels, searched the same day: as many large mistakes as `muon+reading` makes.** 0.580 ± 0.029 a
game at the older recipe's standings for that one's 0.658, −0.078 ± 0.030: fewer by two errors, not by a
fifth, and by pairs of games −0.068 ± 0.037. Points in them 13.5 ± 0.7 a game for 15.8. Beside
`muon+reading` at 16,000 on the same thousand deals −0.003 ± 0.040, so *the view lowers them* is not met
either: what a player can tell besides was not what the mistakes were for want of. With `muon+reading` at
8,000 and at 16,000 that makes three searches of this recipe between 0.58 and 0.59: past 8,000 updates it
goes on winning more and errs as often in its own duels. As counted it makes 0.622 ± 0.028 a game in 67.1
decisions, 18.0 per thousand in the Main Phase, 5.8 at chain windows and 3.7 in the Battle Phase.

**`muon+floor-0.03` at 4,000 updates (read on 2026-12-31): no other play, and weaker.** On the CUDA machine
in the end, at 1,250 updates an hour. 32.4, 39.9, 47.1 and 52.4% against batch seven on the lists' suite at
500, 1,000, 2,000 and 4,000 updates, for the 32.0, 40.1, 48.8 and 55.1 of `muon`: level at first, then 1.7
± 0.5 and 2.7 ± 0.6 behind, 0.74 times as fast a duel. At the searched decisions:

| Network | A decision's worth, points | Same large mistake | The better play there | Right kept |
|---|---|---|---|---|
| `muon`, 2,000 | −0.460 ± 0.014 | 65.5 ± 0.4% | 15.8 ± 0.3% | 94.9 ± 0.2% |
| `muon`, 4,000 | −0.288 ± 0.012 | 69.1 ± 0.4% | 14.6 ± 0.3% | 96.6 ± 0.2% |
| `muon+floor-0.03`, 2,000 | −0.485 ± 0.014 | 62.8 ± 0.5% | 18.0 ± 0.4% | 94.0 ± 0.2% |
| `muon+floor-0.03`, 4,000 | −0.396 ± 0.013 | 65.3 ± 0.4% | 16.6 ± 0.3% | 94.8 ± 0.2% |

It makes 3.8 points fewer of the large mistakes again where 4 were asked, and keeps 1.8 fewer of the right
answers where 1.0 was allowed: by the marks no other play, as was expected. At these decisions it answers
as `muon` does after 2,000 updates, wrong ones and right ones alike; what it was made to try it does not
keep where it is better more than where it is worse. In strength it is inside its limit of 3.0, and further
behind than the 1 to 2 points expected. With the bonus twice as strong, behind at 2,000, both ways of
making a network from nothing try its unlikely answers one at a time are read, and neither pays.

**`muon+reading` from another first network (read on 2027-01-01): its strength is the recipe's.** Made once
more on seed 2020, against batch seven on the same deals of the lists' suite:

| Updates | Seed 2016 | Seed 2020 | The second less the first |
|---|---|---|---|
| 500 | 40.9% | 39.9% | −1.0 ± 0.6 |
| 1,000 | 49.9% | 49.4% | −0.5 ± 0.5 |
| 2,000 | 55.8% | 55.7% | −0.1 ± 0.5 |
| 4,000 | 60.8% | 60.7% | −0.1 ± 0.5 |

Within the 1.5 points expected at 4,000, as `muon`'s two starts were at 1,000: the lead of answers that
read the cards was no luck of the first network's.

The searched decisions say how far two starts of one recipe lie apart in play. The second makes 66.0 ± 0.4%
of the large mistakes again for the first's 67.2, takes the better play at 16.3% for 15.7 and keeps 97.6%
of the right answers for 97.8. `muon`'s two starts lay 2.6 apart at 1,000 updates (58.6 and 56.0%). So a
change read on one seed by its share of the same mistakes has to move it by more than some two points to
say anything: the 4 points asked of `muon+floor-0.03` were well clear of that, and [the two
pushes](2026-12-31-pushed-from-its-usual-turns.md), within 0.6 of the plain network, lie inside it.

**Against the pilots, measured together (read on 2027-01-01): what it is taught from is not what it can
play against.** None of these networks ever met a pilot. Each at its first choice against the pilots as
they are since 2026-12-25, when they were made better: with their own seventeen decks, 4,624 games; with
the same decks against gen 1's network, 4,624; and with the 613 lists against the generic pilot, 9,808. Gen
3's second preview is the older recipe at 32,000 updates, its third `muon+reading+full` at 16,000 with
1,000 more corrected for waste.

| network | the pilots, with their decks | gen 1's, with those decks | the generic pilot, with the lists |
|---|---|---|---|
| `muon` at 4,000 | 51.4% | 39.0% | 79.3% |
| `muon+reading` at 4,000 | 56.0% | 43.3% | 82.8% |
| at 8,000 | 58.8% | 45.7% | 84.9% |
| at 16,000 | 59.8% | 46.0% | 86.5% |
| `muon+reading+full` at 4,000 | 56.9% | 43.9% | 83.9% |
| at 8,000 | 58.0% | 44.7% | 85.5% |
| at 16,000 | 59.1% | 46.6% | 87.1% |
| the older recipe at 16,000 | 57.8% | 44.3% | 84.4% |
| at 32,000 (the second preview) | 59.5% | 47.0% | 86.3% |
| the third preview | 60.0% | 47.3% | 87.2% |

The errors, over the decks and beside the second preview, are some 1.0, 1.0 and 0.4 points. The newer
design stands at 16,000 updates where the older does at 32,000, here as on its own lists, and is no weaker
against players it never met. The shares against the pilots recorded before 2026-12-25, as the second
preview's 63.7%, are against the weaker ones and not to be read beside these.

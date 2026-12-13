# Two dials of sureness from nothing: a larger entropy bonus, and ACH's threshold

**Status:** COMPLETED

**Proposed:** 2026-12-12, once ygo-agent's released network was read at the same kinds of
decision, and agreed the same day: two arms of seed B's run from nothing beside
[the pass lever's](2026-12-12-pass-lever-from-nothing.md), the bonus at 0.03 and the threshold
at 5, run on the CUDA machine after the lever's arm is measured. Not waiting for seed
B's network search: they are read whatever it finds.

**Last updated:** 2026-12-13 (both arms run to 4,000 updates and read the same day: both less sure
than seed B at every kind of decision, and both over it at play at 4,000 updates, the bonus at every
point and the threshold from behind; a long run of the dials in seed A's place agreed the same day, with
gates at 4,000 and 8,000 updates, and the dials from a second seed beside it)

The questions:
- Does a larger entropy bonus, the one at which our policy rests as ygo-agent's does, keep a
  network from nothing from growing sure at the chain windows, and what does it cost at play?
- Does ACH's threshold, which stops pushing a decision once its answer's score lies far enough
  above the others', keep it from growing sure there, at no cost at play?

## Why

- **Seed B grew sure at the chain windows.** On the fixed decisions of
  [the lineage reading](2026-12-11-lineage-sureness.md), the share of chain windows where seed B
  gives the other answers together under one in a million rose from 2% to 17% from 1,000 to
  4,000 updates, the median of their chance to 10^-3.1, while passing its first choice went
  from 82% to 84.5%: depth, not breadth (`analysis/gen-3/from-nothing/sureness/`).
- **Another recipe grows the same.** ygo-agent's released network (22,750M steps, its own
  engine wrapper, trainer and network), read on 2026-12-12 in 256 games against itself with
  our bands of the others' chance (49,715 decisions; scripts and rows in
  `analysis/gen-3/from-nothing/sureness/scripts/` and `.../ygo-agent/`): at its chain windows
  the others' chance has a median of 10^-3.8, its first choice is at 99.9% or more at 61.0% of
  them and the others under one in a million at 22.0%; over all its decisions the median is
  10^-1.8, its Main Phase 10^-1.1 and yes or no 10^-6.6. Two recipes make the same spike at
  the same windows, so the windows play their part, not our recipe alone.
- **Its trainer's settings.** By its history: advantages not normalized (off since Cleanba's
  PPO was brought in on 2024-03-27; Cleanba's own normalizes them), an entropy bonus of 0.01,
  GAE at λ 0.95 and one pass in the release's commit. It carries ACH's threshold as an option, never
  set for its runs, and the weights confirm it: 28.8% of the release's chain windows of two
  answers are more than 12 apart in score, which a threshold of 2 to 6 cannot train. Its code
  of regularized Nash dynamics is never called.
- **Its trainer's curve.** The same trainer at those settings, from scratch on the Blue-Eyes
  mirror for ten hours on the CUDA machine on 2026-10-09 (206.6 million steps, about 980,000
  games: [the record of that night](2026-10-09-ppo-with-a-head-that-predicts.md)), was read the
  same way at each of its 15 checkpoints on 2026-12-12 (`.../ygo-agent/curve-*.jsonl`). At its
  chain windows its first choice at 99.9% or more went from 12.1% of them at 1.0M steps to 68.1%
  at 5.2M, 78.8% at 41.9M and 78.9% at 206.6M; the others under one in a million from none to
  24.2%, 47.2% and 61.2%; their median from 10^-1.6 to 10^-4.2, 10^-5.6 and 10^-7.1. The spike
  comes within the first 5M steps, before the network passes the pilot (6.7M), and deepens long
  after its rate against the pilot stops rising (83 to 84% from 82.8M). The three released
  networks, of 11,300M to 22,750M steps, are looser (61.0 to 64.3%, 22.0 to 27.8%, 10^-3.8 to
  10^-4.1). At the rest the entropy arm takes, then, ygo-agent's windows grew deeper than seed
  B's at 4,000 updates (17%, 10^-3.1). A bonus bounds an answer by its gap: an answer ten points
  of winning chance under the first rests at 10^-8.7 at their bonus, as deep as their windows
  went. The entropy arm is expected to leave the windows less deep where the gaps are small, not
  to keep the spike away; the threshold bounds a decision whatever its gap.
- **Where an entropy bonus lets a policy rest.** With the bonus at c, a softmax policy's
  gradient rests where each answer's chance goes as exp(A/c), A in the units the advantages
  are in. For two answers the push on their gap z is p(1 − p)(ΔA − c z): it rests at
  z = ΔA / c, and slowly, as p(1 − p) goes to nothing. Ours are normalized within an update:
  the raw advantages' spread is about 0.31 at seed B's 4,000 updates (rewards of ±1,
  `duel_raw_advantage_std`), so our 0.01 rests as 0.0031 would on raw advantages, three times
  colder than ygo-agent's 0.01. At rest, a gap of one point of winning chance between two
  answers leaves the other at 10^-0.9 of the first in theirs and at 10^-2.8 in ours; five
  points leave it at 10^-4.3 in theirs. The bonus that rests as theirs does is 0.01 / 0.31,
  about 0.032.
- **The bonus was read only on a network already sure.** On a champion
  ([2026-12-04](2026-12-03-entropy-bonus.md)): 0.05 cost −1.27 ± 0.21 points, 0.03
  −0.00 ± 0.19 with its entropy at 0.58 against 0.34. That champion began from batch seven's
  copy, whose sureness the copies had made. The candidates list keeps it to be read again from
  nothing (`docs/gen-3-candidates.md`, 6).
- **ACH bounds the push, not the network.** ACH (Fu et al. 2022, the actor-critic of Tencent's
  Mahjong player, https://openreview.net/forum?id=DTXZqTNV5nW) gates each decision of its
  loss: no push higher on an answer whose score already lies a threshold above the mean of
  the legal answers' scores when it won, nor lower on one that far below it when it lost.
  The arm takes the gate alone: under the threshold PPO pushes as it did. With two answers a
  decision rests at a gap of at most twice the threshold: at 5, the other answer keeps at least e^-10 of the
  chance, one in 22,026, 10^-4.3. It is the bounded score the candidates list proposed on
  2026-12-12 (`C tanh(s / C)` at C = 5, the same gap of 10) moved from the network into the
  loss: the network's scores are not capped, only no longer pushed past the threshold by the
  decision itself. Pushes from other decisions through the shared network can still carry a
  score past it.

## Design

- **Two arms, seed B's run each with one change.** The run from nothing's recipe and seed B's
  start (`experiments/commands/from-nothing.sh`, seed 2016, its network, the lists, a fifth of
  the duels against past selves, PPO at 1e-4, 520 duels an update, a ring of four), as the
  pass lever's arm has it but without the lever, in training or at play, and with no chain
  window withheld:
  - **entropy**: the bonus at 0.03 rather than 0.01 (`train --entropy-coefficient 0.03`), its
    rest about ygo-agent's.
  - **ach**: ACH's threshold at 5 (`train --logits-threshold 5`), the middle of the 2 to 6 its
    option names.
- **ACH's threshold, as built** (`joint_ppo_loss_components` in `ygo_training/ppo.py`,
  `tests/test_logits_threshold.py`): a decision's answer's score at the rollouts' temperature,
  less the mean of its legal answers' scores (the places with no answer left out), at or above
  the threshold where its transaction's advantage is zero or more, or at or under its negative
  where it is under zero: its probability's gradient is stopped. Its part of the transaction's
  ratio stays, so the loss's value, PPO's clip and the approximate KL are as they were, and the
  transaction's other decisions are pushed as before. ACH's own loss has a ratio for each
  decision and its own form of the step (the score in place of the log-probability, divided by
  the old chance); the arm keeps PPO's joint surrogate and adds the threshold alone, a second
  change left aside. The share of the decisions held is logged at each update, overall
  (`logits_held`) and at the first decisions of the chain windows, the Main and Battle Phases
  and yes or no (`kind_*_held`).
- **To 4,000 updates of the learner** (2.1 million duels), its checkpoints at 500, 1,000,
  2,000 and 4,000: seed B's four points on the fixed decisions, and the lever's.
- **On the CUDA machine, one after the other** (`experiments/commands/from-nothing-dials.sh`,
  `ARMS=entropy` then `ARMS=ach`): each ring alone with the machine's 20 threads, as the pass
  lever's arm ran. Both rings at once, each with 10 threads through one MPS server as first
  planned, do not fit in the machine's 91 GB: each of the eight runs holds some 12 GB. The duels
  are the recipe's; the threads change only their pace.
- **Read at play** on the readings' suites as seed B is at each point: against batch seven,
  the pilots, the student, gen 2's champions, on the lists and against its own point before;
  the drawn answers at 4,000. No exploiters.

## Readings, fixed before it runs

1. **Sureness by kind, the chain windows first.** On the lineage reading's fixed decisions
   (the pilots' set, batch seven's beside it), at each arm's four points beside seed B's at
   the same decisions: at the chain windows, the share where the arm gives the other answers
   together under one in a million, the share where its first choice is at 99.9% or more, and
   the median of the others' chance; then the same at the Main Phase's commands, at the battle
   decisions with an attack offered and at yes or no. An arm is **less sure** at a kind where
   its share under one in a million at 4,000 updates is under seed B's by more than twice the
   difference's standard error, the game the unit; **as sure** otherwise. For the ach arm the
   chain windows of two answers are read apart: none can be pushed under 10^-4.3 there, so any
   share under one in a million is carried from other decisions; its held shares at 4,000
   updates beside them.
2. **Activations at the chain windows, by what is at hand.** On the same decisions: the share
   of chain windows each arm activates at, overall (seed B 9% at 4,000 updates, 52% at its
   start) and at the opponent's attack by card, for the free-chain cards Waboku, Call of the
   Haunted, Compulsory Evacuation Device and Book of Moon, with Swift Scarecrow and Battle
   Fader as the control, beside seed B's and the pilots' shares at the same windows. A card is
   read **nearer the pilots** in an arm where the arm's distance from the pilots' share is
   under seed B's by more than twice its standard error.
3. **At play, at 4,000 updates.** Each arm's readings beside seed B's at the same point, every
   opponent of the suites pooled and each apart. The arm **pays** where it is over seed B by
   more than twice the difference's standard error, **costs** where it is under by as much,
   and is **not told apart** otherwise. The other points are read the same way, as a curve.

## Results (read on 2026-12-13)

Both arms ran on the CUDA machine as designed, one after the other, each to 4,000 updates of the
learner (2.08 million duels) with its setting in every run of its ring, neither with the lever nor a
window withheld. Readings 1 and 2 are on the lineage reading's 1,856 pilots' games of 67 decks played
again, each decision scored by seed B's points and each arm's, every game's decisions the same in all
(`analysis/gen-3/from-nothing/sureness/dials-arms.txt`, `scripts/read_dials.py`; the arms' scores
`dials-seed-2016-pilots.jsonl`). Their errors come from resampling the games, a step between two
networks on the same draws, and every verdict holds as well with the decks resampled. Each run's own
games beside them are its metrics over its last hundred updates up to each point
(`dials-own-games.txt`, `scripts/own_games.py`). Reading 3 pairs each arm with seed B pairing by
pairing on the same deals, both measured on the same engine, scripts, card database and pilots
(`analysis/gen-3/from-nothing/dials/paired-play.txt` and `by-deck.txt`, from `../paired_play.py` and
`../by_deck.py`, each arm's results in `dials/ARM/seed-2016/`). The numbers are at 4,000 updates unless
told.

1. **Both less sure at every kind of decision.**
   - At the chain windows the other answers together are under one in a million at 0.5% of them in
     the entropy arm and 5.8% in the ACH arm, against seed B's 17.2% (−16.7 ± 0.8, −11.3 ± 0.7;
     batch seven 25.8%). The first choice is at 99.9% or more at 15.1% and 39.4% of them against
     52.2%, and the others' median is 10^-0.9 and 10^-2.2 against 10^-3.1.
   - The entropy arm's windows hardly deepen after 500 updates: their median goes 10^-0.6, 10^-0.7,
     10^-0.8 and 10^-0.9 at the four points, seed B's 10^-1.2, 10^-1.9, 10^-2.3 and 10^-3.1. The ACH
     arm's share under one in a million levels off near 6% from 1,000 updates (3.8%, 5.2%, 5.8%),
     where seed B's goes from 2.2% and 4.7% to 17.2% between 2,000 and 4,000. Early the ACH arm was
     the surer: at 500 updates its first choice was at 99.9% or more at 17.7% of the windows, seed B's
     at 9.6% (+8.1 ± 0.8).
   - At the chain windows of two answers, which the threshold keeps from being pushed past 10^-4.3
     by their own push, the ACH arm still has 6.9% under one in a million, seed B 19.3%: carried there
     from other decisions through the network they share. Over its last hundred updates its threshold
     held 27.7% of the chain windows' first decisions and 20.5% of all decisions.
   - Elsewhere, the others under one in a million: at the Main Phase's commands 0.0% and 0.1% against
     4.5% (both −4.4 ± 0.2), at the battle decisions with an attack offered 0.2% and 0.0% against
     10.8%, at yes or no 20.9% and 38.9% against 61.6% (−40.7 ± 1.4, −22.7 ± 1.2), where the threshold
     held 41.7%.
   - The threshold reaches beyond the collapse. It is on an answer's score less the mean of its legal
     answers' scores, which answers with no chance pull down, so at a decision of many answers it holds
     well short of sure: at the Main Phase it held 11.5% of the decisions, while the arm's first choice
     was at 99.9% or more at 1.6% of the fixed ones.

2. **Activating at the chain windows: the entropy arm more, the ACH arm as seed B; at the opponent's
   attack the control moves as far as the free-chain cards.**
   - At the fixed chain windows the entropy arm's mean chance of activating is 28.2%, the ACH arm's
     15.6% and seed B's 16.6% (+11.6 ± 0.7, −1.0 ± 0.5); batch seven's 14.6%, and the pilots activate
     at 11.1% of them. In their own games the entropy arm activates at 15.9% of its chain windows, the
     ACH arm at 9.8% and seed B at 9.0%, each at about half at its start.
   - At the opponent's attack, each card's mean chance of being activated in the entropy arm, the ACH
     arm and seed B, beside the pilots' share there and its offers: Waboku 44.1%, 22.7% and 14.9%
     (the pilots 61.6%, 112 offers), Call of the Haunted 39.4%, 15.7% and 21.5% (85.8%, 134),
     Compulsory Evacuation Device 35.7%, 30.3% and 33.1% (57.6%, 66), Book of Moon 36.0%, 27.1% and
     27.8% (45.4%, 388). By the reading's rule the entropy arm is nearer the pilots at Waboku, Call of
     the Haunted and Book of Moon and not told apart at Compulsory; the ACH arm is nearer at Waboku,
     further at Call of the Haunted (+5.9 ± 1.3) and not told apart at the other two.
   - The control moved as far: Swift Scarecrow 46.9% and 49.2% against seed B's 30.7% (the pilots
     66.7%), Battle Fader 70.8% and 59.1% against 85.9% (59.5%), each nearer the pilots in both arms
     by more than twice its error. What moved at the opponent's attack is the arms' sureness in
     general, each chance further from its edge, not a habit of the free-chain cards' windows.

3. **At play both pay at 4,000 updates: the entropy arm at every point, the ACH arm from behind.**
   Each arm less seed B, pairing by pairing on the same deals, each suite alike, in points of winning
   chance:
   - The entropy arm: +1.75 ± 0.28 at 500 updates, +1.06 ± 0.31 at 1,000, +1.23 ± 0.32 at 2,000 and
     +2.42 ± 0.32 at 4,000. At 4,000, against the pilots +1.71 ± 0.76 (to confirm; on the second
     deals, where the pilots' mark is confirmed, +2.18 ± 0.78), batch seven +2.81 ± 0.75, the student
     +3.18 ± 0.74, gen 2's champions +1.54 ± 0.78 and on the lists +2.89 ± 0.54. It reached the
     pilots' mark at 2,000 updates, seed B at 4,000.
   - The ACH arm: −1.79 ± 0.29 at 500, −0.93 ± 0.30 at 1,000, +0.30 ± 0.31 at 2,000 and +2.36 ± 0.32
     at 4,000. At 4,000, against the pilots +2.60 ± 0.79 (on the second deals +1.12 ± 0.82), batch
     seven +2.08 ± 0.70, the student +2.77 ± 0.76, gen 2's champions +2.29 ± 0.76 and on the lists
     +2.09 ± 0.55. Against its own point before it gained more than seed B at each doubling: 58.4%,
     57.2% and 54.9% at 1,000, 2,000 and 4,000 updates, seed B 57.2%, 54.1% and 53.8%, the entropy
     arm 56.0%, 56.2% and 54.4%.
   - Seed B gained about five points on each suite from 4,000 to 8,000 updates, so either arm's gain
     at 4,000 is about half that doubling.
   - Both gain in the same decks. Of the 17 decks the network plays against the pilots and the
     networks, both gain most with Scrap, X-Saber, Gravekeeper and Gladiator (the entropy arm 6.5 to
     7.7 points, the ACH arm 3.9 to 6.9) and both lose with game-0040 (−3.2 ± 1.1, −2.4 ± 0.9); their
     gains by deck correlate at 0.90. At 2,000 updates neither had those gains. The lever's arm, a run
     from the same start beside the same seed B, correlates with each at 0.5 and gains 0.7 to 1.8
     points with those four decks.
   - With their answers drawn both are under seed B at 4,000: the entropy arm by 3.04 ± 0.40, the
     ACH arm by 4.23 ± 0.41, at every suite.

One run of each arm: the errors tell that these networks differ from seed B's, not that a dial alone
made the difference. The lever's arm, a run from the same start with a change not told apart at
play, stood within 0.4 points of seed B at every point.

## Conclusion

Both dials kept a network from nothing from growing as sure as seed B at every kind of decision, and
both made it stronger at its first choice, which EDOPro plays, by about half a doubling of its
training at 4,000 updates. They came to it by different roads. The bonus was ahead from 500 updates,
before seed B was sure anywhere, so its gain there is not the collapse's: it keeps every decision
softer, and its self-play activates at more of its chain windows. The threshold, whose self-play
activates as seed B's does, was behind while seed B was still unsure and passed it between 2,000 and
4,000 updates, as seed B's chain windows under one in a million went from 4.7% to 17.2%; there both
arms came to their gains, in the same decks, which the lever's arm does not share. Read together, by
4,000 updates seed B's sureness had begun to cost it. One run of each, and a threshold that reaches
beyond the collapse, make that the likeliest reading rather than one shown. What they gain is in the
first choice: drawn, both play worse than seed B, and that is the noise they train with.

## What follows

- Both arms are candidates for gen 3's runs from nothing, and both paid, where the design asked of a
  candidate only that it not cost.
- Agreed on 2026-12-13, once both had been read at play: seed A is not made on the recipe as it
  stands, 16,000 updates and more on a recipe gen 3 would not keep. In its place, a long run of seed
  B's recipe and seed with the dials, to 16,000 updates, read against seed B there as a long ablation.
  - Both dials together: the bonus for its early gain, the threshold as the bound that holds where the
    bonus's does not, for the bonus bounds an answer by its gap and the threshold whatever the gap.
  - The bonus constant in this first long run; whether and when to lower it is read from its curve
    (the trainer has no schedule for it yet).
  - Read at seed B's points: its play paired with seed B's, its sureness on the fixed decisions (seed
    B's 8,000 and 16,000 scored too), the threshold's held share over the run, its 4,000 point against
    both arms, and the network search at 16,000 as on seed B.
  - Its design and readings were agreed the same day, with gates at 4,000 and 8,000 updates before
    it goes on: [the long run of both dials](2026-12-13-both-dials-long-run.md). Beside it, the dials from
    seed A's start with a control of their own, to 4,000 updates:
    [the dials from a second seed](2026-12-13-dials-second-seed.md).
- What each dial adds over the long run is not in that reading: it reads both together against
  neither. Either arm can go on from its 4,000 updates if that is wanted.

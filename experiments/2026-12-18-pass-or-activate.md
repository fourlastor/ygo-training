# Is passing a wrong belief? The search's chain-window activations played out in the duel's own world

**Status:** COMPLETED

**Proposed:** 2026-12-18, once the searches' large mistakes at the chain windows were read by
lineage and point, and agreed the same day with its readings fixed before it ran.

**Last updated:** 2026-12-18 (designed and built; readings fixed before it ran; read the same
day: a wrong belief in its own play)

The question: at the chain windows where the network search found passing a large mistake, does
the activation the search took beat Pass when both are played to the end in the duel's own world,
against batch seven as the search played it, and in the duels the network's training plays,
against itself with both seats drawing? If it does there, passing is a wrong belief the network's
own duels could correct and its training does not; if only against batch seven, it is not a
wrong belief of its training.

## Why

- **The activation sinks with training, under the bonus as without.** On quickdraw-plant's 514
  deals against batch seven, the searches by the agreed screen (seed 2012) find Pass→Activate
  mistakes of 10 points or more at the chain windows, the network's median chance of the
  activation there: the entropy arm (the bonus at 0.03) 3.2% at 2,000 updates, 1.5% at 4,000
  and 0.45% at 8,000; the run of both dials 0.22% at 16,000; seed B (0.01) under 0.01% at
  16,000. A game lost, 0.47, 0.51 and 0.60, 0.46 and 0.44 such mistakes: they do not shrink.
  At the large mistakes of every kind the bonus keeps the search's answer within reach (seed B
  under 0.1% at 56% of them, the bonus's networks at 9% to 22%), but not at these windows. A
  bonus keeps an answer by its gap (the dials record: it rests at a gap of the advantage over
  the bonus); it does not correct the gap.
- **The search's leads are the search's.** It judges an answer in fresh worlds, the hidden
  cards and the engine's chance dealt again from what the seat sees, both seats at their first
  choice, and takes those 10 points or more ahead: its leads carry the dealer's worlds, the
  selection's noise and batch seven's play. In the duel's own world the value a turn on kept
  0.40 of the judged lead ([the gate](2026-12-17-one-world-gate.md)), its decisions in part
  chosen by the value it read.
- **The network never trains against batch seven.** Its duels are against itself and its past
  selves, drawing. The search with the network itself held at 8,000 found these mistakes at 0.44
  a game lost, against 0.60 with batch seven held.

## The windows

- **The large mistakes:** of the seven searches against batch seven held (the entropy arm at
  2,000, 4,000 and 8,000 updates; the arm with past selves at their first choice at 2,000 and
  8,000; seed B at 16,000; the run of both dials at 16,000), every chain window where the
  network's first choice was Pass and the search's answer an activation judged 10 points or
  more ahead in fresh worlds: some 500.
- **The kept windows**, beside: 30 of each search's chain windows where it kept Pass with an
  activation among its candidates, drawn, the likeliest activation played.
- **The search against itself** at 8,000, beside: its large mistakes and 30 kept windows.

## The play

- At each window, Pass and the activation each played on to the end in the duel's own world:
  the hidden cards as they are, nothing dealt again, the engine's chance going on as it would.
  Four ways:
  - `held-first`: batch seven in the other seat, both seats at their first choice, one play an
    answer, as the search plays its own;
  - `held-drawn`: batch seven, both seats drawing from their networks' chances, 16 plays an
    answer, the same draws for both answers;
  - `itself-first`: the network in both seats from the decision on, at its first choice;
  - `itself-drawn`: the network in both seats, drawing, 16 plays an answer: the duels its
    training plays, from a duel batch seven played to there.
  The search against itself is played the first two ways, which are its last two.
- A window's lead: the activation's mean result less Pass's, in points of the searching seat's
  chance to win (a draw a half), a draw's two plays paired. Its mean over the windows, the error
  with a game's windows taken together.
- Every play made in place (`tools/in_place.py`, which now plays drawn plays as well: after the
  answer, both seats drawing by a seed of the decision, the draw and the play's decisions so far,
  the same for every answer played on from it). The searched duels played again by the searches'
  records, kept where they come to the recorded digest; the two searches at 16,000, made before
  their duels were recorded, played again from their deals by their answers found anew (both
  seats at their first choice but at the decisions searched, where the search's answer is
  given), kept where every decision searched comes again at its place with as many answers
  offered and the duel ends with the search's result and turns.
- The tool: `tools/pass_or_activate.py` (`play`, `report`), on the development machine's
  processor. Tried on 14 windows of the entropy arm at 8,000 and of seed B at 16,000 (2 draws),
  and on 40 of the entropy arm at 4,000 (16 draws): none failed, every game played again, its
  first choice asked again alike at every decision searched (seed B's eight games found anew
  among them, 482 of 482). `tests/test_pass_or_activate.py`: through the pool, drawn plays the
  same however a game's plays are dealt to its duels.

## Readings (fixed on 2026-12-18, before it ran)

On the large mistakes of the seven searches against batch seven, each way's lead L:

1. **A wrong belief in its own play:** L(`itself-drawn`) above zero by three standard errors.
   Passing at these windows loses in the duels the network's training plays: the signal is in
   its own duels and its updates do not take it, a learning problem, which an update such as
   [every answer's](2026-12-17-every-answer-a-turn-on.md) is built for.
2. **Batch seven's alone:** L(`itself-drawn`) not above zero by two standard errors, and
   L(`held-first`) above zero by three: the activations pay against batch seven at its first
   choice, not in the network's own play; not a wrong belief of its training.
3. **The search's alone:** L(`itself-drawn`) not above zero by two standard errors, and
   L(`held-first`) not above zero by three: the search's leads do not survive the duel's own
   world.
4. Otherwise **weak** (L(`itself-drawn`) above zero by two to three standard errors), decided
   then.

Told beside, without a mark: `held-drawn` and `itself-first`, which tell the opponent's part from
the drawing's; each search; the seat's own turn and the other's; the activation's chance; the
cards; the judged lead against `held-first`'s; the kept windows; the search against itself.

## Result (read on 2026-12-18, on the development machine's processor)

Every window played, none failed or strayed: 505 large mistakes, 210 kept windows, and the search
against itself's 35 and 30. Every searched game was played again, its first choices asked again
alike (one of 6,570 differed in the arm with past selves at 8,000; none of the others').

**Reading 1, a wrong belief in its own play.** At the 505 large mistakes the activation leads Pass
by, in points of the seat's chance to win:

| | first choice | drawing |
|---|---|---|
| batch seven in the other seat | +16.9 ± 2.4 | +13.3 ± 1.2 |
| the network itself | +13.3 ± 2.1 | **+9.0 ± 1.1** |

`itself-drawn` is above zero by 8.4 standard errors, `held-first` by 7.2.

Told beside:

- **Against itself the lead is some two thirds of what it is against batch seven,** drawing (+9.0
  against +13.3) and at first choice (+13.3 against +16.9): batch seven's play makes passing
  cost more, but passing loses in the network's own play too.
- **Each search** (`itself-drawn`): the entropy arm +9.7 ± 2.3, +11.3 ± 2.7 and +10.5 ± 2.7 at
  2,000, 4,000 and 8,000; the arm with past selves at their first choice +11.7 ± 2.4 and
  +6.7 ± 3.5 at 2,000 and 8,000; seed B +6.6 ± 3.5 and the run of both dials +3.3 ± 3.1 at
  16,000.
- **The seat's own turn** +7.6 ± 1.6 (219 windows), **the other's** +10.0 ± 1.5 (286).
- **By the network's chance of the activation:** under 0.1% +8.8 ± 2.2 (137), 0.1% to 1%
  +7.8 ± 2.0 (143), 1% to 5% +11.3 ± 2.9 (68), 5% or more +9.2 ± 1.9 (157).
- **The cards** (`itself-drawn`): Enemy Controller +9.3 ± 2.2 (117), Book of Moon +8.4 ± 2.4
  (102), Compulsory Evacuation Device +5.2 ± 2.4 (81), Solemn Warning +16.9 ± 4.0 (50), Call of
  the Haunted +4.4 ± 3.5 (38), Tytannial, Princess of Camellias +17.1 ± 5.3 (31), Effect Veiler
  +27.7 ± 8.9 (16). Mystical Space Typhoon's do not hold: −2.3 ± 3.2 (33), −6.1 ± 7.5 against
  batch seven at its first choice.
- **The kept windows:** the activation behind Pass every way, −3.8 ± 3.3, −3.9 ± 1.5,
  −2.9 ± 2.2 and −3.5 ± 1.2 (210): the plays tell the search's mistakes from the windows it kept.
- **The search against itself** at 8,000: its 35 large mistakes +8.6 ± 8.6 at first choice and
  +13.4 ± 4.0 drawing; its kept windows −6.7 ± 4.7 and −0.8 ± 1.6.
- **The judged lead** in fresh worlds was +25.7 at the large mistakes; `held-first` keeps 0.66 of
  it.
- **Windows ahead, even and behind,** the activation's result against Pass's: drawing with itself
  50.7%, 25.9% and 23.4%; at batch seven's first choice 24.6%, 67.9% and 7.5%.

## Conclusion

Passing at these windows is a wrong belief of the network's own play, not batch seven's alone. In
the duels its training plays, the network in both seats drawing, the activation is worth some 9
points of winning at the windows where the search found the mistake, and the chance the network
gives it sinks with training all the same. The signal is in its own duels and its updates do not
take it: a learning problem, which an update such as
[every answer's](2026-12-17-every-answer-a-turn-on.md) is built for. Batch seven's play makes it
costlier by about half again.

Its limit: the windows are quickdraw-plant's against the suite's decks, the pool's and the games',
with the network or batch seven at the other seat. The duels its training plays on the tournament
lists are not among them.

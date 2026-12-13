# A search with the network as its judge

**Status:** COMPLETED

**Proposed:** 2026-11-29, while [A champion sixteen times as long](2026-11-28-champion-extended.md)
ran, when the question was what exploration that counters a network's confidence might find.
Its design was agreed that day, before it was built. It was amended and agreed again the same
day, before anything ran, after a review of the champions' growth
(`reports/2026-11-29 champion growth (Fable panel).md`). The changes: the answers taken are
judged in fresh worlds, the leads are read decision by decision, chain windows and yes-or-no
questions are searched too, and the rules below are fixed.

**Last updated:** 2026-12-13 (a value's screen beside the search finds leads its test cannot
tell: its nine points a game are a floor; the readings stand). On 2026-12-12 an engine fault of
the worlds dealt was found and mended: it could hide a gain in two games of each search, never
make one. Read on
2026-11-30: a look ahead finds about nine points a game at 960 and at 15,360 alike, four fifths
of it behind answers the network gives under 5%; a floor worth an arm and a teacher worth its
next gate; closed.

The questions:
- Does a look ahead at a champion's own decisions find better play than its first choice, in
  worlds where what its seat cannot see is dealt again?
- How much does it find, and behind answers the network gives what chance?
- Is it what longer training found?

Whether the gain lies behind answers the network is sure against decides two things. One is
whether exploration that counters the network's confidence is worth an arm. The other is
whether a search as its teacher is.

## Why

- `game-0104`'s champion gained about two points a doubling of its training from 960 to 7,680
  updates, with no bend ([A champion sixteen times as long](2026-11-28-champion-extended.md)).
  Each point costs twice the one before.
- The review asked what might make a step of gain cost less than a doubling. It found one
  mechanism that could change the slope rather than shift the curve: answers learned from
  whatever chance the network gives them, either by a floor on the chance of the others or by
  a search as teacher. Either pays only if a real share of the worth that remains lies behind
  answers the network is sure against. Nothing had measured that.
- A champion explores only by its sampling and the trainer's entropy bonus, 0.01 at every
  decision. That bonus's push fades as an answer grows sure, so nothing tries the answers it
  is sure against. Earlier evidence:
  - Where the network's other answers were played from the same positions, about one in 20
    to 25 ended the game otherwise. As credit, that carried about 22 times less signal a duel
    than the head's ([The credit offline](2026-10-23-credit-offline.md)).
  - UPGO, which leans on a learner's own better paths, was not told apart twice
    ([Three of ygo-agent's training settings](2026-10-16-training-differences.md),
    [Thirteen decks on the new input](2026-10-16-thirteen-decks.md)).
- A search that plays each answer of a decision on in worlds, the network then playing both
  seats, tells how much better play lies one decision past the network's own. That is the
  improvement a look ahead gives a policy, which AlphaZero trains on.
- The searches tried before played their worlds with pilots:
  - against the network, the generic search lost (the network won 54.8%) and the specialist
    one was not told apart ([The staged search against the network](2026-10-23-search-against-network.md));
  - imitating the search's games on a pilot did not make a better player
    ([Imitating the search](2026-10-05-search-imitation.md)).

  A search whose worlds the network plays out has not been tried.
- The value head is not the judge. Its difference between two answers follows their worth at
  0.16, and at 0.01 where the policy hesitates. One pair of games played on at the first
  choice follows it at 0.75 there ([The credit offline](2026-10-23-credit-offline.md)).

## Design

- **The seat**: `game-0104`'s champion at its first choice, against batch seven held at its
  first choice, the seat it trains in and is measured in. Two arms: the mean of the
  champion's last six checkpoints at 960 updates, and the same at 15,360.
- **The games**: one game against each of the 514 decks of its suite's case against the decks
  met.
  - The deals are those of its measure (seed 2012), each deck's by its place among the decks,
    so that the seats take turns.
  - Each game is played twice: at the champion's first choice (the plain game, which should end
    as in the measure), and with its seat searched.
- **What is searched**: each Main or Battle Phase command, chain window and yes-or-no question
  of the champion's seat with two answers or more, the first decision of its transaction,
  copies of a card counted once.
  - A decision where a card is banished face-down unknown to the seat is not searched, since a
    world leaves that card where it is.
  - Chain windows and yes-or-no questions are where longer training changed the play most. On
    its suite's 8,224 games against the decks met, its passes at chain windows rose from 29.1 a
    game at 960 to 36.8 at 7,680. It declined 0.36 yes-or-no questions a game at 7,680, and
    none at the start.
- **The worlds** are dealt as the policies' staged search deals them
  (`ygo_policies_search::worlds::HiddenWorlds`, through `Episode::deal` in `crates/ygo-env`).
  - Dealt again: the order of the seat's Deck, and the other player's Deck, hand, Set Spells
    and Traps and the Set monsters the seat does not know, each from the cards that can be
    there.
  - A card the seat's view knows stays where it is, and the engine's chance is drawn again.
  - Every answer of a decision is played in the same worlds.
  - A world the engine will not deal has no result: the game played on ends there. The engine
    refuses to move a Set monster that has been touched since it was Set, or a card something
    points at; and a face-down banished card the seat does not know is never dealt. These
    worlds are counted apart.
- **Played on**: from the decision with the answer, the champion at its seat and batch seven at
  the other, both at their first choice, to the end of the game. A win counts 1, a loss 0, a
  draw or a game the limit stops a half.
- **Stages**:
  1. The champion's six likeliest answers, in 8 worlds each.
  2. The first choice and the two best of those that did better than it, to 32 worlds.
  3. The first choice is left only for an answer that leads it over the same worlds by 1.645
     standard errors: the one that leads most.
- **Judged in fresh worlds**: where the first choice was left, the answer taken and the first
  choice are played again in 32 worlds no stage dealt. The answer's lead there is what the
  search found at the decision; the worlds that chose the answer, of several, flatter it.
- **A game's gain**: the gain of one way of playing over another is the sum, along its own
  games, of the other's advantages of its answers. So the leads judged in a searched game,
  summed, tell its gain over the first choice. The plain and searched games' results tell the
  same far more coarsely, about ±2.4 points over 514 pairs.
- **Beside the 960's search**: the 15,360's first choice at each decision searched.
- **Limits**:
  - one step, each answer followed by the network's own play;
  - the worlds deal the other player's cards from its own Deck list, and that seat is played by
    batch seven, the measure's own opponent;
  - the other seat remembers its own earlier answers, as played.

The tool is `tools/network_search.py` (`play`, `report`, `decide`), run by
`experiments/commands/network-search.sh` at the lowest priority.

## What is told (fixed before it runs)

For each champion:
- **The leads judged in fresh worlds**, summed game by game: their mean a game with its
  standard error, the game the unit. Also split by the chance the network gave the answer
  taken (under 1%, 5%, 20% and 50%, or more), by the kind of decision, and given for each 1,000
  games played on.
- **Every other answer's lead** over the first choice in the 8 worlds every answer was played
  in, by its chance, with no threshold.
- **The searched games' rate** against the plain games', game by game.
- **The decisions searched** a game, and the share where the first choice was left, by kind;
  the kinds of the first choice and of the answer taken.
- **How many plain games ended as in the measure.**
- **The games played on**, and of them those the engine stopped and the worlds it could not
  deal.

For the 960's search, beside the 15,360's first choice:
- at the decisions where the search left the first choice, how often it took the 15,360's;
- where it kept it, how often the 15,360 plays the same;
- where the 15,360 plays another, how often the search took it.

## What it decides (fixed before it runs)

L is the lead a game judged in fresh worlds, the 960's unless named. F is the share of the
960's L in answers the network gave under 5%. Over zero means over zero by two standard
errors.

- **A floor worth an arm**: F at least a half, and L over zero. Exploration that tries the
  answers the network is sure against has something to find. The arm would be several decks
  read at several lengths, its forced answers learned from at full weight.
- **A teacher worth its next gate**: L at least 2 points a game and over zero, and the 15,360's
  L at least half the 960's. The next gate is whether a champion fitted to the search's answers
  in half the games gives them at the other games' decisions.
- **A shift only**: the 15,360's L under a quarter of the 960's, with the 960's L over zero.
  What the search finds, longer training finds too.
- **Route closed**: L under 1 point a game and not over zero. One look ahead with the network's
  own play finds nothing better, and neither a floor nor a teacher is built.
- **Not decided**: none of these.

`tools/network_search.py decide` reads them. One deck tells of one deck.

## Results (read on 2026-11-30)

Each champion's 514 games against batch seven held, one against each deck met on its measure's
deals, in points. L is judged in 32 fresh worlds at each decision where the first choice was
left, summed game by game.

| | 960 | 15,360 |
| --- | --- | --- |
| Plain games won | 37.5% | 43.1% |
| Searched games won | 45.7% | 51.8% |
| Searched over plain, game by game | +8.17 ± 1.87 | +8.75 ± 1.90 |
| L, a game | +9.32 ± 0.93 | +8.83 ± 0.94 |
| Of L in answers under 5% (F) | 79% | 79% |
| Of L in answers under 1% | 68% | 64% |
| Decisions searched, a game | 61.1 | 68.7 |
| The first choice left | 1,071 (3.4%) | 1,262 (3.6%) |
| Games holding a decision left | 376 | 391 |

- **The look ahead finds as much at 15,360 as at 960.** The long champion's L is 95% of the short
  one's. The searched games' results say the same more coarsely: 8.2 and 8.8 points over the
  plain games.
- **Behind answers the network is sure against.**
  - L by the chance of the answer taken, points a game:

    | Chance | 960 | 15,360 |
    | --- | --- | --- |
    | under 1% | +6.31 (789) | +5.68 (928) |
    | 1–5% | +1.06 (105) | +1.28 (140) |
    | 5–20% | +0.95 (111) | +1.46 (124) |
    | 20–50% | +1.00 (66) | +0.42 (70) |
  - Where the search left the first choice, the network had given that first choice over 99%
    at 467 of 1,071 decisions (960) and 571 of 1,262 (15,360).
  - The worlds that chose an answer flattered it four to five times: a lead of 17.8 points a
    decision there, 4.5 judged in fresh worlds (960); 17.2 and 3.6 (15,360).
  - Every other answer, in the 8 worlds every answer was played in, trails the first choice:
    under 1%, −3.9 points a decision (52,891 answers) and −4.8 (57,269); 1–5%, −1.0 and −0.8;
    5–20%, −0.5 and −0.4; 20–50%, −0.5 and −0.3.
- **Mostly in the Main Phase.**
  - L by kind, points a game:

    | Kind | 960 | 15,360 |
    | --- | --- | --- |
    | Main Phase command | +7.01 (761) | +7.50 (940) |
    | Chain window | +1.61 (211) | +0.97 (221) |
    | Battle Phase command | +0.53 (89) | +0.30 (95) |
    | Yes or no | +0.17 (10) | +0.06 (6) |
  - The commonest changes:
    - at chain windows, activating where the network passed (191 and 204);
    - in the Main Phase, setting a Spell or Trap where it activated, entered the Battle Phase or
      ended the turn, and setting a monster where it summoned or activated.
- **Not what longer training found.**
  - At the 960's decisions where the search left the first choice, the 15,360 plays the answer
    taken 92 times in 1,071.
  - Where the search kept it, the 15,360 plays the same 24,879 times in 30,358.
  - Of the 5,775 decisions where the 15,360 plays otherwise than the 960, the search took the
    15,360's answer at 92.
- **Checks.**
  - The plain games ended as in the measure 514 of 514 times at both lengths.
  - Played on:

    | | 960 | 15,360 |
    | --- | --- | --- |
    | Games played on | 1,322,800 | 1,495,536 |
    | A game searched | 2,574 | 2,910 |
    | Stopped by the engine | 15,301 | 26,608 |
    | Of them, a world it could not deal | 14,893 (1.1%) | 26,382 (1.8%) |

    None came to another decision.
  - L per 1,000 games played on: +3.62 and +3.04.

Beside the reading, on the same deals:
- The searched 960 is not told apart from the plain 15,360: +2.63 ± 2.24 points, game by game.
- The searched 15,360 leads the searched 960 by +6.13 ± 2.16, about as much as the plain 15,360
  leads the plain 960 (+5.54 ± 2.18 on these games).
- Of the searched games' net extra wins, +1.0 of +42.0 (960) and +9.0 of +45.0 (15,360) are
  against the 39 decks whose games with batch seven seated in `game-0104` average 22 turns or
  more. Against those decks the 15,360's gain over the 960 is all in wins by the other player's
  deck-out.

What it decides, by the rules fixed before it ran:
- **A teacher worth its next gate:** L is 2 points a game or more and over zero, and the 15,360's
  L is at least half the 960's.
- **A floor worth an arm:** F is at least a half, and L is over zero.
- Not a shift only, since the 15,360's L is 95% of the 960's. The route is not closed.

### An engine fault in the worlds dealt

Found on 2026-12-12, when the search of the 960 champion with chain windows withheld stopped at
its game against `game-0292`, and mended in the engine's 9d96da8 (the policies' 9dde4bd). The
exchange of hidden cards that deals a world brought the duel up to date as a card's move does.
Where a face-up card had outlived its own destruction, that queued its destruction again, and
the destruction ran before the waiting decision once it was answered and set its answer to 0.
The card was Earthbound Immortal Ccarayhua, protected by Hardened Armed Dragon, with no face-up
Field Spell. At such a decision every answer tried played as the same one, the first activation,
Normal Summon or no, so no answer led and the first choice stayed; where 0 was no answer, the
engine refused it and the search stopped. Of each champion's 514 games, only those against
`game-0292` and `game-0365`, which hold both cards, could meet it, and both searches ran to their
ends. The fault could hide a gain in those two games, never make one: the readings above stand.

## Conclusion

One look ahead, the network then playing both seats in worlds where what the seat cannot see is
dealt again, finds about nine points a game of better play for `game-0104`'s champion. It finds
as much after sixteen times the training as after the recipe's 960 updates. Four fifths of it
lies behind answers the network gives under 5%, two thirds under 1%, often against a first
choice it holds above 99%. A policy gradient moves such answers in proportion to their chance,
and the recipe's exploration does not try them. Longer training did not find them: it changed
other decisions, and on the same deals the search's gain adds to training's. One look ahead at
960 updates plays about as well as sixteen times the training. By the rules fixed before it ran,
both a floor on the network's confidence and the search as its teacher are worth their next
steps. One deck tells of one deck.

A later check (2026-12-13, [A value in place of a play's end](2026-12-12-value-screen.md)) read
the 960 search again with the champion's value two and three turns on beside it. Judged the same
way, in fresh worlds and by plays to the end, its screens find 1.55 to 1.85 times this lead at the
search's own bar. The extra lies mostly in many small leads where the search kept the first choice:
over 32 worlds of results, its test passes only leads of about 13 points. So the nine points are a
floor on what the network leaves, not all of it. The share under 5% stays near four fifths.

Next step: two designs, each to be agreed before anything runs.
- The teacher's gate: whether a champion fitted to the search's answers in half the games gives
  them at the other games' decisions. Its labels cost about 2,600 to 2,900 games played on for
  each game searched.
- The floor's arm: several decks read at several lengths, the answers it forces learned from at
  full weight.

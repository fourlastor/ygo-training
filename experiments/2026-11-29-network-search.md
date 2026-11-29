# A search with the network as its judge

**Status:** FUTURE

**Proposed:** 2026-11-29, while [A champion sixteen times as long](2026-11-28-champion-extended.md)
ran, when the question was what exploration that counters a network's confidence might find.
Its design was agreed that day, before it was built. It was amended and agreed again the same
day, before anything ran, after a review of the champions' growth
(`reports/2026-11-29 champion growth (Fable panel).md`). The changes: the answers taken are
judged in fresh worlds, the leads are read decision by decision, chain windows and yes-or-no
questions are searched too, and the rules below are fixed.

**Last updated:** 2026-11-29 (proposed and agreed; amended and agreed the same day)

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

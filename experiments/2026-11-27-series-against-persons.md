# A series against persons

**Status:** FUTURE

**Proposed:** 2026-11-27. Its protocol was written before any game was played, to be
confirmed before the first.

**Last updated:** 2026-11-27 (proposed; the site's agreed rules added: surrenders, errors,
zones; the six decks named, the most played in the format's tournaments)

How the network fares against persons who play the format: a rate with a stated error,
the first measure of the network that is not relative to another network or a pilot.

## Why

- Every measure so far sets the network against itself, another network, or the decks'
  pilots. The exploiters bound from below how far it is from play no one can exploit
  ([Exploiters of the pool's network](2026-11-24-pool-exploiters.md)), but none of that
  says where persons sit.
- A deal's par does not shorten a series appreciably
  ([A deal's par](2026-11-24-deal-par.md)). Read plainly, a series takes some 80 to 100
  games to tell 60% from 50% by two standard errors. A deal dealt twice, once from each
  seat, takes away a fifth to two fifths of the variance of its two games.
- The consultation on absolute strength
  (`reports/2026-11-24 absolute strength (Fable consultation).md`, kept beside the
  repository) recommended a small series against players of the format: decks assigned
  from a short list, both seats, its protocol fixed before play.

## Protocol (written on 2026-11-27, to be confirmed before the first game)

- **The network**: the release that plays the format's decks when play begins, named
  here and in the deal list before the first game. Today that is `seventy-one-champions`.
  It answers at its first choice, through the web client's seat, the policy a checkpoint
  is seated with.
  - It chooses the zones its cards go to as well (agreed for the site on 2026-11-27). In
    training and in every measure here the deck's pilot chooses them, and the network
    never learnt to; in this format a zone seldom changes a duel.
  - Where the network gives no answer, the game stops with an error. The pilot never
    answers in its place.
- **The decks**: the six of the 71 tournament decks most played in the format's
  tournaments (`analysis/meta-decks-2011`: 432 lists of 70 events, September 2010 to
  September 2011). They are counted by the lists that hold at least half of the pool's own
  list of the deck, so that players meet the version they know:
  - `quickdraw-plant` (47 lists),
  - `six-samurai` (29),
  - `blackwing` (25),
  - `gravekeeper` (20),
  - `agents` (18),
  - `machina` (10).

  They may be changed before the first game, where the format's players ask for others.
- **The deals**: a list drawn before play, each one a pairing of two of the six decks
  (mirrors included) and an engine seed, the pairings in equal shares. Each deal is
  played twice, with its whole order the same in both games, by two different persons:
  - once with the person in the first seat, the network in the second;
  - once with the network in the first seat and the person in the second.

  A person is never handed both games of one deal. The decks come with the deal: no
  person chooses one.
- **What counts**:
  - A game that ends by the rules, with a win, a loss or a draw, and whose saved record
    plays again to the same duel (`tools/web_client_duels.py`, byte for byte).
  - Kept out of the rate, each counted beside apart from the others and from losses:
    - a game the person surrenders;
    - a game the person leaves;
    - a game stopped by an error.

    Its half of the deal goes back to be handed to another person: at once for a
    surrender or an error, after two hours for a game left unfinished.
  - At most ten counted games for any one person, so that the rate is not one person's.
- **The reading**, once, at 100 counted games:
  - The rate is the network's share of a deal's counted games, each deal alike, a draw
    half; its standard error is over the deals.
  - The network is **ahead** of the persons where its rate is over 50% by two standard
    errors, **behind** where under 50% by two, and otherwise **not told apart**.
- **Told beside, without a mark**:
  - the rate by deck, by seat, and by a person's first game against later ones, to see
    whether persons learn the network's habits;
  - the surrendered, abandoned and stopped games, and the network's rate with every
    surrender counted as the person's loss;
  - the same deals played by the network against the decks' pilots, and by the pilots
    against each other. Persons and pilots are then compared on identical deals.
- **What is kept of a person**:
  - a random id made by the browser, never an account or an address;
  - for each game, its record, its deal and seat, and its place among that id's games.

  The site says so before the first game, and says what the records are used for. Nothing
  of a person goes into a file of this repository: the analysis keeps rates and counts.

## Where and when

On a site of its own next to the public one, published apart from it; then read here.
Played when the persons who will play it have agreed to.

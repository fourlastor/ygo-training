# Games against persons

**Status:** COMPLETED

**Proposed:** 2026-11-27, as a series on decks assigned to persons. Rewritten the same day,
before any game was played: the games persons play on a site of its own, on decks of their
own, each saved as it comes.

**Last updated:** 2026-12-09 (after the reading: a stall deck beats the ladder, which holds
no deck that races it; the ladder stays as it is, and such a deck's games are read apart).
Read at 100 counted games and closed on 2026-12-07: on the same deals and decks the network
plays as the persons do; its 17 of 100 is the ladder's rungs, the persons' decks and the
deals they kept; the ladder stays as it is

How the network fares against persons who play the format: the first measure of the network
that is not relative to another network or a pilot.

## Why

- Every measure so far sets the network against itself, another network, or the decks'
  pilots. The exploiters bound from below how far it is from play no one can exploit
  ([Exploiters of the pool's network](2026-11-24-pool-exploiters.md)), but none of that
  says where persons sit.
- The consultation on absolute strength
  (`reports/2026-11-24 absolute strength (Fable consultation).md`, kept beside the
  repository) recommended a small series against players of the format, its protocol fixed
  before play.
- Read plainly, telling 60% from 50% by two standard errors takes some 80 to 100 games. A
  deal's par does not shorten that appreciably ([A deal's par](2026-11-24-deal-par.md)).
- Persons handed assigned decks only test the network. The site gives them a game of their
  own instead: a ladder of the network's decks from the weakest to the strongest, climbed
  with a deck of their own, a lost game played again on a new deal. The ladder is the
  site's. Only its games are read here.

## Design (rewritten on 2026-11-27, before any game was played)

- **The network**: batch seven's (`runs/expanded-pool/batch-seven-mean/3840.pt`), at its
  first choice, through the web client's seat, the policy a checkpoint is seated with. It
  is the same in every game saved under this record.
  - Trained against all 546 decks of the pool, it has met 3,291 of the format's 4,066
    cards. The 71 tournament decks alone hold 955 of them.
  - It sees what its seat sees, never the person's deck list or hand.
  - It chooses the zones its cards go to as well. In training and in every measure here
    the deck's pilot chooses them, and the network never learnt to; in this format a zone
    seldom changes a duel.
  - Where it gives no answer, the game stops with an error. The pilot never answers in its
    place.
- **The network's decks**: fifteen of the 71 tournament decks. The site orders them by
  batch seven's own rate with each against the 71: 568 games a deck, both seats played by
  batch seven (`analysis/deck-clusters/matchups-3840.json`).
  - In that order: `toon` 12.0%, `pyramid` 19.0%, `spellcaster` 22.5%, `fortune-lady`
    26.4%, `crystal` 34.3%, `cyber` 41.1%, `fabled` 49.3%, `dark-world` 55.5%,
    `blackwing` 59.5%, `quickdraw-plant` 60.9%, `gravekeeper` 63.2%, `agents` 68.1%,
    `six-samurai` 71.7%, `machina` 74.6%, `verdict` 76.8%.
  - Among them are the six most played in the format's tournaments
    (`analysis/meta-decks-2011`), and `verdict`, made as the site's boss deck.
  - They may be changed; each game's record names its decks.
- **The persons' decks**: their own, of the format's list (the policies'
  `data/wc2011.lflist.conf`, 4,066 cards with its limits; an alternate art counts as its
  card). A deck has 40 to 60 cards in the Main Deck, at most 15 in the Extra Deck, and no
  Side Deck. The network names cards only from that list (`announce::nameable`).
- **The deals**: a seed the site draws for each game, never reused and never chosen by a
  person, and the seat drawn with it, either seat alike.
- **What is saved of each game**:
  - both deck lists, the seed, the network and every answer: the game's record, which must
    play again to the same duel (`tools/web_client_duels.py`, byte for byte);
  - the seat and the result: a win, a loss or a draw by the rules; or a game the person
    surrendered, one left unfinished, or one stopped by an error, each told apart from the
    others and from losses;
  - a random id made by the browser, never an account or an address, and the game's place
    among that id's games. One person's games are not independent of each other; the id
    lets a reading's standard error be taken over persons.

  The ladder's runs, rungs and scores stay on the site. Before the first game the site
  says what is saved and what the records are used for. Nothing of a person goes into a
  file of this repository: the analysis keeps rates and counts.
- **What counts**: a game that ends by the rules and whose record plays again to the same
  duel. The surrendered, unfinished and stopped games are counted beside it, apart from
  any rate.

## Reading (fixed on 2026-11-28, before any person's game was read)

Read once, when 100 games are counted. Read earlier, the record says so and why. It is told
without a mark.

- **Counted**: the games of persons that end by the rules and whose record plays again to
  the same duel (`tools/web_client_duels.py`, byte for byte). A person is a browser id.
  - The runs made in testing the site are left out, named by their browser ids in a list
    kept outside the repository's files.
  - Surrendered, unfinished and stopped games are counted beside, apart from any rate.
  - Each surrendered game is told beside with the person's chances where it stopped, by
    the network's value head: at the person's last decision, the network asked at their
    seat as if it played their deck, and at the network's last decision, its own chances
    told as the person's; the median of each over the surrendered games
    (`tools/web_client_reading.py stopped`). A biased view, the network's of a duel it
    plays, the more so with a deck it never trained on, but one that has followed how
    duels go. Added on 2026-12-04 ([Looked at before the reading](#looked-at-before-the-reading)).
- **What the persons' decks carry**, told beside without a mark
  (`tools/web_client_reading.py seated`). The network sits in the person's place with their
  deck, at its first choice at both seats, with no pilot at either, as the site seats it.
  Added on 2026-12-05 ([Looked at before the reading](#looked-at-before-the-reading)).
  - On the same deals: each counted game played again from its seed, its Decks in their
    order. Each person alike, with its standard error over persons: the network's rate in
    their seats, and the persons' less it, game by game. Beside, how many games both won, the
    person alone, the network alone and neither; and how the network fares on the deals of
    the surrendered games.
  - On new deals: each pairing of a person's deck, as a list, and the network's deck it met,
    played on 32 deals of its own, each from both seats. Each person alike: the network's
    rate with their decks at the rungs they played; the persons' rate less it; and it less
    the 71 tournament decks' against the same decks, one less the network's rates above.
  - By deck: the share of its cards the network never met, in none of the 546 decks it was
    trained against; whether it is a deck of the pool, three quarters of its Main Deck or
    more (`matched`); the network's rate with it less the 71's. The pool's decks and the
    persons' own lists, each deck alike. A person's own list is no deck the network trained
    on, so its rate with one tells how far it learnt cards rather than decks; a list's own
    strength is known only by that rate.
- **The network's rate**: its share of the counted games won, each person alike, with its
  standard error over persons. Beside, the same by the network's deck and by the seat it
  played.
- **Where the games turn**: in every counted game, the person's decisions where the
  network's first choice is another answer and the two answers' playouts are a sixth of
  them apart or more (`tools/web_client_reading.py what-if`: 64 playouts of each answer,
  the network then at both seats). They are counted by kind of decision: an attack, a
  summon, a set, an activation, a pass, any other. Each is told with the playouts the
  person's answer won and the network's, beside by the network's deck.
  - The network plays the person's deck in those playouts, cards it never met among them.
    What a playout says of a person's answer is what it is worth as the network plays on,
    not as the person would.

## Looked at before the reading

On 2026-12-04, before 100 games were counted, the games of one person were looked at, most of
which had ended in a surrender: to see whether the deals had left them no game. No rate of
the network was read.

Two things were agreed the same day. The chances where a surrendered game stopped are told
beside it ([Reading](#reading-fixed-on-2026-11-28-before-any-persons-game-was-read)). How the
surrenders are counted is kept as fixed: one person's habit is not every person's.

On 2026-12-05, before 100 games were counted, the persons' results so far were looked at by
the network's deck: to see whether persons beat the network on the whole, with decks of their
own. Agreed the same day: what their decks carry is told beside
([Reading](#reading-fixed-on-2026-11-28-before-any-persons-game-was-read)), the network
seated with them on the same deals and on new ones.

## Where and when

On a site of its own next to the public one, published apart from it; then read here.

## Results (read on 2026-12-07)

The first 100 counted games by the time they ended, the 100th on 2026-12-07: 13 persons,
with 43, 20, 15 and 9 games, and 13 between the other nine. All of them, and the 29
surrendered beside them, play again to the same duel, byte for byte. No run was named a
test of the site, and none was left out. Beside the rate: 29 games surrendered and 9 left
unfinished; none stopped by an error.

**The network's rate**: 17 of the 100 games, each person alike 6.7% ± 3.5. By seat: second
12 of 55 (each person alike 11.3% ± 4.9, 10 persons), first 5 of 45 (7.6% ± 6.3, 9
persons). By the network's deck, the ladder's rungs in order:

| Rung | The network's deck | Games | Persons | The network won | Each person alike |
|---|---|---|---|---|---|
| 1 | `toon` | 28 | 13 | 0 | 0% |
| 2 | `pyramid` | 16 | 7 | 0 | 0% |
| 3 | `spellcaster` | 10 | 5 | 2 | 6.7% ± 6.7 |
| 4 | `fortune-lady` | 8 | 4 | 1 | 12.5% ± 12.5 |
| 5 | `crystal` | 9 | 4 | 4 | 29.2% ± 17.2 |
| 6 | `cyber` | 5 | 4 | 0 | 0% |
| 7 | `fabled` | 4 | 4 | 1 | 25.0% ± 25.0 |
| 8 | `dark-world` | 4 | 3 | 1 | 16.7% ± 16.7 |
| 9 | `blackwing` | 3 | 3 | 1 | 33.3% ± 33.3 |
| 10 | `quickdraw-plant` | 3 | 2 | 2 | 50.0% ± 50.0 |
| 11 | `gravekeeper` | 1 | 1 | 0 | |
| 12 | `agents` | 5 | 1 | 4 | |
| 13 | `six-samurai` | 1 | 1 | 0 | |
| 14 | `machina` | 2 | 1 | 1 | |
| 15 | `verdict` | 1 | 1 | 0 | |

44 of the games are at the first two rungs, 76 at the first six; the top five rungs hold
10 games of one person.

**The deals the persons kept.** A game lost or surrendered on the ladder is played again on
a new deal, so a surrender deals again. The 29 surrendered games came from seven persons,
22 of them from one, and 21 were at the first two rungs. The network in the persons' seats
with their decks (`seated`), pooled:

| Deals | The network in the persons' seats | The same pairings, 64 new duels each |
|---|---|---|
| The 100 counted | 83 of 100 | 74.9% |
| The 29 surrendered | 12 of 29 | 71.9% |
| The 129 together | 73.6% | 74.2% |

The site's deals were ordinary; those played to their end were the easier ones, some 8
points easier, pooled, than their pairings on new deals. Where the surrendered games
stopped, the person's chances by the network's value head (`stopped`, each told for 25 of
the 29, the rest stopped before that seat answered): a median of 0.38 at the person's last
decision, 0.37 at the network's last, told as the person's.

**What the persons' decks carry** (`seated`), each person alike, standard errors over
persons, differences in points:

| | |
|---|---|
| The persons, the counted games | 93.3% ± 3.5 |
| The network in their seats, the same deals | 93.1% ± 3.8 |
| The persons less the network, game by game | +0.2 ± 2.0 |
| The network with their decks, new deals at the same rungs | 77.7% ± 4.6 |
| The persons less it | +15.6 ± 4.9 |
| The 71 tournament decks against the same rungs | 79.2% ± 3.8 |
| The network with their decks less the 71's | −1.5 ± 4.8 |

- On the same deals, game by game: both won 74, the person alone 9, the network alone 9,
  neither 8; pooled, each won 83 of the 100. The 18 deals whose results differ are at
  rungs 3 to 14, six of them at the fifth (`crystal`), and come from four of the 13
  persons. At the first two rungs both won every deal.
- The persons' 29 decks: 24 lists of the pool, four of them variants (88% to 98% of a pool
  list's Main Deck), and 5 lists of their own. The network had met every card of every deck in
  training, but for 8% of one list of their own. Its rate with a deck less the 71's
  against the same rungs, each deck alike: the pool's lists −2.2 ± 3.4 points, the
  persons' own −2.6 ± 7.8.

**Where the games turn** (`what-if`). All 100 games play whole as recorded. In every game
the network's first choice was another answer at some of the person's Main and Battle
Phase commands: 1,311 branches in all, 90 of them, in 34 games, a sixth of the playouts
apart or more. Chance alone, were both answers of each branch equally good, would mark
about 12 (each branch's 128 playouts pooled): the marked differences are real on their
deals. The playouts keep the duel's deal, its Decks' order and the engine's seed, so a
branch tells which answer won more on that deal's own draws, as the network played on.

| The person's answer | Branches | A sixth apart | The network's better | The person's better | Playouts won where marked: the person's, the network's |
|---|---|---|---|---|---|
| An attack | 146 | 1 | 0 | 1 | 94%, 61% |
| A summon | 210 | 26 | 11 | 15 | 63%, 61% |
| A set | 173 | 12 | 6 | 6 | 55%, 54% |
| An activation | 151 | 12 | 4 | 8 | 66%, 54% |
| A pass | 604 | 35 | 14 | 21 | 57%, 49% |
| Any other | 27 | 4 | 2 | 2 | 55%, 58% |
| All | 1,311 | 90 | 37 | 53 | 60%, 54% |

- The person's answer was the better in 53 of the 90, the network's in 37: not told apart
  from half (sign test, p = 0.11).
- Over all 1,311 branches, marked or not, the persons' answers won 83.3% of their playouts
  and the network's 82.8%: +0.4 ± 0.2 points each game alike, +0.6 ± 0.3 each person
  alike.
- By the network's deck, the network's better and the person's: `crystal` 7 and 9, `toon`
  5 and 7, `fortune-lady` 6 and 2, `blackwing` 2 and 6, `pyramid` 2 and 5, `spellcaster`
  3 and 3, `agents` 3 and 3, `quickdraw-plant` 3 and 2, `machina` 1 and 4, `cyber` 1 and
  3, `dark-world` 2 and 2, `verdict` 1 and 3, `gravekeeper` 1 and 2, `fabled` 0 and 2. No
  deck stands out.
- Looked at after these counts, not fixed before: where the person passed and the network
  would have set a spell or trap, activated a card, summoned or attacked (360 branches),
  the pass was the better in 18 of the 24 marked (sign test p = 0.02, not corrected for a
  slice chosen after the counts). It is the patience the exploiters learnt
  ([What the exploiters found](2026-11-25-exploiters-found.md)). Where both answers
  passed, mostly the person ending the turn where the network would have gone on to Main
  Phase 2 (244 branches), the network's was the better in 8 of the 11 marked.

## Conclusion

**On the same deals and decks, the network plays as the persons do.** In their seats, with
their decks, it won the same 83 of the 100 deals (+0.2 ± 2.0 points each person alike);
where they answered otherwise than its first choice, their answers fared no better and no
worse in its playouts (53 to 37 of the marked, not told apart; +0.6 ± 0.3 points over all
the branches). No difference between the persons' play and the network's was found. It
rests on few deals and few persons: the 18 deals whose results differ split 9 to 9, which
leaves the persons' share of them anywhere from about a quarter to three quarters, and
they come from four persons, at rungs 3 to 14.

**The network's 17 of 100 measures the ladder more than the network.** Three things make
it, none of them play:
- the rungs: 44 of the games were at the network's two weakest decks, where the persons
  won all 44 and so did the network in their seats;
- the persons' decks: strong lists of the format, which carry about what the 71
  tournament decks carry against the same rungs (−1.5 ± 4.8 points);
- the deals they kept: a surrendered game is dealt again, and the 29 surrendered deals
  were hard (the network in their seats won 12) where the 100 played out were easy (83,
  against 74.9% for the same pairings on new deals). The 129 together were as the site
  deals them (73.6% against 74.2%).

**The ladder stays as it is**, agreed on 2026-12-07 once this reading was seen. It is a
tool rather than a game played in earnest, and what it brings out of persons' habits, a
deal surrendered to be dealt again among them, is worth finding and is taken into account
when it is read: the same-deal comparison first, the deals kept told beside. That the
network in the persons' seats wins as they did on the same deals is a result in itself.

**Not agreed, a way on.** The same-deal comparison is the measure of persons' play the site
gives, and told firmly it needs many deals where play decides, from many persons. The
replays of Rogue Duelist's players against its AI would give it at scale, should they come:
the network in each player's seat on the same deal
([Another family's AI, on a yardstick](2026-12-01-outside-ai-yardstick.md)).

## After the reading: a stall deck (2026-12-09)

Two runs up the whole ladder, on 2026-12-07 and 2026-12-08, were one person's with one list
of their own: Exodia behind stall cards and a draw engine, no deck of the pool, 7.5% of its
cards never met. Their 69 games all play again byte for byte, and each of their 29 wins
came by Exodia. Read as the 100 were (`tools/web_client_reading.py seated` and
`stopped`):

- **On the same deals, the person played their list far better than the network.** Of the
  games played to their end they won 14 of 24 in the first run and 15 of 20 in the second,
  the network in their seat 7 and 7. The deals whose results differ went 17 to the person
  and 2 to the network; 17 to 6 with the surrendered deals counted as the person's losses.
- **The network plays such a list poorly.** With it, on new deals at the same rungs, it won
  0.24 in each run, where the 71 tournament decks win 0.48 against the same decks.
- **What was surrendered was the openings without stall cards.** The 25 surrendered games
  stopped at turns 3 to 5, at a median of 0.04 by the network's value head at its last
  decision, and in their seat the network won 4 of those deals. The person's losses played
  out came by life points between turns 5 and 20. Fabled, rung 7, took 12 of the first
  run's 40 games.

Why the ladder lets a stall deck through, measured with the pool's Countdown, a stall deck
with an alternate win, against gen 1 at the ladder's seat (`evaluate-suite
--opponent-checkpoint runs/expanded-pool/batch-seven-mean/3840.pt`, seed 2012, on the
processor):

- **On the ladder's 15 decks**, 128 games against each, from both seats: its pilot won
  0.841 ± 0.008, and the network with it 0.715 ± 0.010, the pilot +0.126 ± 0.011 on the
  same deals, where the 71 decks win 0.51. Machina and Verdict, the two strongest rungs,
  won 0.07 and 0.05 of their games against its pilot; Fabled, its hardest rung, 0.43. A
  run with no loss would come about 6 times in 100. The ladder decks' own pilots won 0.06
  against it: the network does better than they (+0.10 on the same deals) and still loses
  five games in six.
- **On each of the 71 decks**, 64 games against each: its pilot won 0.744 ± 0.006, and lost
  more than it won against seven decks: five that race it, Destiny Board's (its pilot won
  0.06 of those games), Exodia's (0.13) and the three burn decks, Chain Reaction (0.25), A
  Bitter Cure (0.25) and Burn Princess (0.42); Herald's Veto (0.31), whose Herald can
  negate Final Countdown; and Ice Barrier, about even (0.48). None of them is a rung of the
  ladder. The pool's Exodia, by its pilot, won 0.633 ± 0.007, its lowest against Fabled
  (0.22).

**The ladder stays as it is**, agreed on 2026-12-09: few stall players are expected. What
it means for the readings, agreed the same day: a deck that counters a style the ladder
lacks makes a person's rate a measure of the ladder's decks, and the person's surrenders
bias it the most with a stall deck, whose games its opening decides. Such a deck's games are
read apart: beside their rate, the deck's own against the ladder, in the network's hands
and by its pilot where it has one, and the same-deal comparison with the surrendered deals
counted. With a stall list the network never trained on, the same-deal comparison tells how
it plays that list, not how strong it is as the ladder's opponent.

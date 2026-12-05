# Games against persons

**Status:** FUTURE

**Proposed:** 2026-11-27, as a series on decks assigned to persons. Rewritten the same day,
before any game was played: the games persons play on a site of its own, on decks of their
own, each saved as it comes.

**Last updated:** 2026-12-05 (what the persons' decks carry told beside: the network seated
with them, added after the results so far were looked at before the reading)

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

# Does the network tell a card to give up from a card to play?

**Status:** COMPLETED (a measurement on a finished network; it trained none)

**Proposed:** 2026-12-24, from the twenty duels a person played against the recipe's network
([can the network tell its mistakes?](2026-12-23-can-the-network-tell-its-mistakes.md)): it seemed to
pay for Allure of Darkness with its best card.

**Last updated:** 2026-12-24 (read whole: it picks well, and little is left at the picks)

The question: where a card has to be given up, banished, discarded or Tributed, the worst should go;
where one is wanted, the best should come. To the network both are one card out of a few. If it did not
tell them apart it would give up what it should keep.

And nothing had looked. The search that finds some 17 points a game in this network
([2026-12-19](2026-12-19-search-taught-start.md)) weighs the Main Phase, the Battle Phase, chain windows
and yes or no. It never weighs which card is picked, so what is left there was not known.

## What the network is told

With each pick, what it is for (to discard, to banish, to Tribute, to destroy, to add to the hand, to
Summon, and so on) and which card asks. The label does not say whose loss it is: Allure's own price and
an effect that banishes a card of the other player's both read *banish*, and only where the cards lie
tells them apart.

## How it is read

The recipe's network (the entropy arm of seed 2016 at 16,000 updates) in both seats, on the 613 lists,
in 16,921 of the games its search played, whose exact answers are kept: 421,480 picks, some 17 a game,
15 of them among cards that differ. The search left each as the network's first choice.

- **What it takes:** each card, how often it is taken over how often it was offered, against a pick at
  random; and whether the cards it gives up are the reverse of those it wants, by rank.
- **What the label does:** the same decision asked again with only the label changed.
- **What it is worth:** every different card offered played on to the end from fresh worlds, the network
  in both seats.

Fixed before the first play-out was read:

- *It pays with the wrong card* where its pick does worse than a card offered drawn at random, by two
  standard errors. If it could not tell a price from a prize, that is what the prices would show.
- *It picks well* where its pick does better than one at random by two standard errors.
- *What is left,* without a mark: the card that does best in half the worlds, judged in the other half,
  less its pick. A floor, as with so few worlds the best card is often missed.

All of it is worth what it is in this network's own hands afterwards: a card it never uses well is cheap
to it.

## What was found

### What it takes

- **It does not pay with its best card.** What it pays from the hand and what it adds to the hand run
  against each other: rank correlation −0.49 ± 0.07 over 151 cards, where one half of the games against
  the other gives +0.97.
- **Allure of Darkness,** 1,172 picks among different cards. Taken as the price, of the times it was
  offered: D.D. Crow 100%, Vayu 92%, Necro Gardna 90%, Plaguespreader Zombie 78%, *Sirocco 58%* (36% at
  random), Dark Armed Dragon 42%, Kalut 34%, Bora 12%, Gorz 10%, Gale and Blizzard 5%, Caius 3%, Shura and
  Chaos Sorcerer never.
- **Sirocco is what the person saw.** It goes 1.6 times as often as at random, and yet is added to the
  hand twice as often as at random. A person who knows the deck calls it the card that wins games. This
  network brings its effect into play in only a third of the turns it could.
- **Cards already in the Graveyard are the weak place.** Those it banishes from there as a price are not
  the reverse of those it Summons from there (+0.03 ± 0.14 over 55 cards) nor of those it adds to the hand
  (+0.47 ± 0.16 over 40).

### What the label does

300 picks a kind; asked again unchanged, it takes the same card every time. How often it takes another:

| The pick, as it is | Read as | Another card |
|---|---|---:|
| banish from its Graveyard, a price | Special Summon | 42% |
| Special Summon from its Graveyard | banish | 41% |
| add from its Graveyard | banish | 51% |
| add from the Deck | to the Graveyard | 55% |
| Special Summon from the Deck | to the Graveyard | 44% |
| pay from the hand | add to the hand | 13% |
| destroy a card of theirs | any other | at most 18% |

So it reads the label, and where a price and a prize come from the same place the label turns the choice
as often as not. From the hand it hardly matters: a card asked for from there is nearly always a price.

### What it is worth

One pick a game, drawn among all of its kind; every different card offered, six at most, played on in as
many fresh worlds. In points of the chance to win, ± a standard error over the picks; how often a game
holds one counts both seats.

| The pick | A game | Picks × worlds | Over a random one | Left a pick | Left a game |
|---|---:|---:|---:|---:|---:|
| banish from the hand for Allure | 0.07 | 299 × 32 | +1.31 ± 0.43 | +1.32 ± 0.51 | +0.09 ± 0.04 |
| discard from the hand | 0.37 | 299 × 16 | +2.97 ± 0.51 | +0.25 ± 0.52 | +0.09 ± 0.19 |
| banish from its Graveyard, a price | 0.60 | 293 × 16 | +0.66 ± 0.24 | +0.27 ± 0.33 | +0.16 ± 0.20 |
| Tribute a monster of its own | 0.71 | 294 × 16 | +2.61 ± 0.43 | +0.30 ± 0.40 | +0.21 ± 0.28 |
| add from the Deck to the hand | 1.80 | 296 × 16 | +3.84 ± 0.57 | +0.74 ± 0.60 | +1.33 ± 1.09 |
| Special Summon from the Deck | 1.38 | 251 × 16 | +3.53 ± 0.61 | +0.07 ± 0.59 | +0.10 ± 0.81 |
| Special Summon from its Graveyard | 0.91 | 295 × 16 | +3.32 ± 0.52 | +0.04 ± 0.45 | +0.04 ± 0.41 |
| destroy a card of theirs | 1.25 | 298 × 16 | +5.78 ± 0.60 | -0.46 ± 0.53 | -0.58 ± 0.66 |
| the monster to attack | 1.72 | 284 × 16 | +2.00 ± 0.46 | +0.59 ± 0.43 | +1.02 ± 0.75 |
| target a card of theirs | 0.81 | 297 × 16 | +5.12 ± 0.70 | +0.34 ± 0.45 | +0.27 ± 0.36 |
| a Synchro Material | 0.52 | 296 × 16 | +0.51 ± 0.24 | -0.08 ± 0.19 | -0.04 ± 0.10 |

Together what is left is +2.70 ± 1.82 points a game over both seats, in eleven kinds that make up ten of
its 15 picks a game among cards that differ.

- **No price is paid with the wrong card.** For each of the four its pick is worth more than one at
  random, by more than two standard errors: it picks well, by the mark. So it does at the seven others.
- **Little is left at the prices:** together 0.6 ± 0.4 points a game over both seats, where the search
  finds some 17 at one seat's other decisions.
- **Half of what is left at any pick is at one kind,** the card it adds from its Deck: +1.33 ± 1.09.
- **Sirocco too.** Where Allure took it, any other card given up instead would have cost 2.9 ± 1.7
  points more: in this network's hands it is the cheap card.

## What it says

- It tells a price from a prize, and reads the label to do so. What looked like paying with its best card
  is a card it never learned to use: Sirocco is cheap in the hands of a network that brings its effect
  into play in a third of the turns it could.
- What it lacks there is practice with the card, not a sign in its input. A champion of one deck gets
  that practice, and what the search still finds in it is among the readings of
  [a champion from nothing](2026-12-22-champion-from-nothing.md).
- The search need not weigh the picks. What they leave is small beside what it finds where it looks, and
  is not told from nothing at two standard errors. If one kind is ever looked at again, it is the card
  added from the Deck.
- All of this holds for the network's own play afterwards. A card worth much to a better player and
  little to this one reads as cheap here, as Sirocco did.

## Where it lies

`analysis/gen-3/card-picks/` (ignored): `README.md`, the scripts and `out/`.

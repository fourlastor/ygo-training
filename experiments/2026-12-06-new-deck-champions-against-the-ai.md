# New decks' champions against Rogue Duelist's AI, both sides on decks they know

**Status:** FUTURE

**Proposed:** 2026-12-06, the day the champions of
[Champions of new decks](2026-12-06-new-deck-champions.md) were begun: their three decks are
decks of Rogue Duelist's own computer opponents, so the AI of that game can meet each
champion on decks it was made to play, the first match in which both sides play decks they
know. Agreed the same day, its design and reading fixed below before it runs, on the
development machine.

**Last updated:** 2026-12-06 (agreed)

The question:
- Does what a champion gains over batch seven on its deck, learned with batch seven in the
  other seat, carry to a player of another family on that player's own decks?

## Why

- **A champion learns against batch seven.** Every champion of the pool is trained with
  batch seven's network in the other seat and measured against it. Part of its gain could be
  that family's habits rather than its deck's play; our readings could not tell the two
  apart, the players our networks meet sharing batch seven's lineage.
- **Rogue Duelist's AI is of another family**, rules of its own from WindBot's. Batch
  seven's network wins against it what its strength against a third player foretells
  ([Another family's AI, on a yardstick](2026-12-01-outside-ai-yardstick.md)).
- **Here both sides know their decks.** In November's match the AI played its own decks
  and batch seven played decks it was never trained on. The three new decks are the AI's
  own, and each now has a champion. Batch seven, playing the first of them (its file there
  `tea-gardner-tier-3`) against the AI's 35 tier-3 decks, won 47.1% ± 6.0% of 70 games, where
  it won 62.7% with all 35: one of its weakest decks there.
- **What an exploiter learns carried about half to a player of another family**, the deck's
  own pilot ([What the exploiters found](2026-11-25-exploiters-found.md)). A champion's gain
  has not been measured that way.

## Design

- **Our side**: each new deck (`rd-0001` to `rd-0003`) played at its first choice, the
  generic pilot placing its cards, by its own champion (the mean at 960 updates), by batch
  seven's network and by `37m-record` and `16m-record`.
- **The other side's decks**: Rogue Duelist's 35 tier-3 decks of November's match and its two
  tier-4 decks among the new ones, 37 decks (`rd-0001` among the 35). Their lists are kept
  outside the repository, their names being characters'.
- **Against the AI**: each of our decks against each of the 37 played by the AI through its
  bridge (`tools/outside_duels.py play`, the AI's decks given apart from ours by
  `--their-decks`), 32 deals a pairing, half with each side first, seeds 2012 to 2043. The
  AI answers by its seed alone, so each of our networks meets it on the same deals: 1,184
  games a deck and network.
- **Against batch seven**: the same decks of ours against the same 37 played by batch seven
  at its first choice (`evaluate-suite`, the lists seated by name through
  `YGO_EXTRA_DECKS`), 32 games a pairing, half with each side first, seed 2012; each network
  on the same deals.
- `experiments/commands/new-deck-champions-ai.sh` makes all of it; the match against the AI
  on the processor, the one against batch seven on the card.

## Reading

`tools/new_deck_outside.py`: a network's gain is its share of the games won less batch
seven's on the same deals, each of the AI's 37 decks alike, with its standard error over
them; the three decks pooled.

1. *The champion against the AI*: its gain over batch seven, over zero by two standard errors
   (**gains**), under zero by two (**loses**), otherwise **not told apart**.
2. *What carries*: its gain against the AI less three quarters of its gain against batch
   seven, taken deck by deck of the AI's, over zero by two standard errors (**carries**); less
   half of it, under zero by two (**does not carry**); otherwise **not told apart**. Read
   where its gain against batch seven on these decks is over zero by two.
3. *A student against the AI*, each of `37m-record` and `16m-record`: its gain less three
   quarters of the champion's, both against the AI on the same deals, over zero by two
   (**keeps it**); less half of it, under zero by two (**does not**); otherwise **not told
   apart**. Read where the first reading gains.

What follows, as proposed when it was agreed:
- Where it carries, a champion learns its deck's play and not batch seven's habits, and its
  gain measured against batch seven speaks for other players too.
- Where it does not carry, part of a champion's gain is particular to batch seven's family:
  our readings overstate what champions gain against other players, and a measure against a
  player of another family goes beside them where it can.
- Otherwise not decided on three decks.

Told beside, without a mark: each network's share against the AI and against batch seven,
deck by deck, beside November's 62.7%; the games the AI could not finish, left out.

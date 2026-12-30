# An opponent that sees the cards

Status: FUTURE

## Why

Every network so far comes to much the same large mistakes, whatever deck it plays and wherever it begins:
a run begun from a copy of pilots who made half of them made two thirds after a thousand updates of
self-play, as one from nothing does ([2026-12-29](2026-12-29-a-start-from-pilots.md)). Opponents have not
changed it. Pilots are too weak to punish ([2026-12-24](2026-12-24-early-pilots.md)); exploiters gain by
playing their own list better, not by the holes of the one they beat
([2026-12-26](2026-12-26-exploiters-in-training.md)); and a pilot that sees the hidden cards gains 3 points
by it, not knowing what to do with them ([2026-12-27](2026-12-27-a-pilot-that-cheats.md)).

A strong player does know. Looking ahead from the hidden cards as they truly lie the network wins 82.8 ±
2.7% against itself where looking ahead from cards dealt again it wins 64.1 ± 3.5% (192 games each, the
module of the site, `crates/ygo-ahead`). That one is far too slow to train against. A network that is shown
the hidden cards is as fast as any other.

## The seat

`train --seat-view sighted`, checkpoint format 24 (`SeatSetup::sighted`): the network's seat is shown its
decisions as the training-only critic is told them, with nothing hidden but the Decks' order, in the arrays
every network reads. So a trained network can go on from its own weights (`tools/widen_checkpoint.py
--seat-view sighted`). The other seat is shown what it always is, and the duel is the same to its digest.
It cheats, so it is for training and its measures only: it is refused a seat in a room of EDOPro and is
exported nowhere, and no world is dealt for a search of its own.

## What is run

On goat's twelve lists, where a run is short. Both arms go on from the network from nothing after 8,000
updates, that network held in the other seat, a ring of four with Muon, 2,000 updates of 520 duels:

- *sighted*: it sees the hidden cards;
- *blind*: it does not. Any network trained against one fixed opponent learns to beat it; what the sight is
  worth is the difference of the two.

The sighted network never meets another that sees. Two that see everything would play a game without hidden
cards, in which a Set card surprises nobody, and could grow used to each other without playing better.
Against one opponent that stays as it is the danger is another: to learn that one's habits and nothing
more. So both arms are also measured against a network neither has met, goat's newer kind after 4,000
updates ([2026-12-28](2026-12-28-goat-from-nothing.md)).

Neither is anybody's opponent yet. What it does is read first.

**Before it has learned the sight harms it.** The network from nothing given the cards to see, its weights
untouched, wins 10.6 ± 1.3% of 576 games against itself without them. Seated opposite at those mistakes, it
loses more of them however they went on: the other side goes on to win 79.9% of the games after its
mistake, 46.1% with the ordinary network opposite, and 86.6 for 60.6% after the search's play. Such inputs
it met seldom, a card shown and returned to the hand. So it has much to make up first, and both arms are
given 2,000 updates.

## Marks

Fixed on 2026-12-30, before either runs, for both after 2,000 updates, and looked at after 1,000:

1. **What seeing is worth.** Games won against the network from nothing at 8,000 updates (2,304), *sighted*
   less *blind*: *a player that uses it* at 10 points or more; *not one* under 4. *Expected:* 8 to 15.
   Beside it, whether that is strength or the one opponent's habits: the same difference against the
   network neither has met. *Strength* where it keeps two thirds of it or more; *habits* at a third or
   less.
2. **Whether it punishes.** At that network's 331 large mistakes in its own searched duels, what the
   mistake costs beside the search's play, played on to the end in 32 worlds, with each opposite. A cost in
   games shrinks where one side wins nearly all, so it is counted in the log of the odds, common to all the
   mistakes (Mantel and Haenszel's; 0.74 ± 0.05 with the plain network opposite, 0.80 ± 0.07 times that
   with one that has learnt nothing of its sight): *it punishes* where the mistake costs 1.25 times as much
   or more with *sighted* opposite as with *blind*, by two errors; *it does not* under 1.10. *Expected:*
   1.0 to 1.2; punishes, one chance in four.
3. **Whether it plays otherwise.** At the searched decisions of that network, each asked in its own view:
   how often it answers otherwise and how many of the large mistakes it makes again, beside *blind*.
   *Another way of playing* at 1.25 times as often or more and 8 points fewer of the mistakes. *Expected:*
   yes, two chances in three: it knows what the mistakes run into.

## What it decides

- It uses the sight, and punishes or plays otherwise: a candidate for an opponent. The network from nothing
  goes on with it in a share of its duels beside one that goes on without, and the marks of the credit for
  cards kept are read on it: whether it plays another way, errs less, and at what cost.
- It uses the sight and does neither: it wins by its own cards' better use, as an exploiter does, and is no
  opponent.
- It does not use it: nothing is trained against it.

One danger is known before: an opponent that always knows cannot be bluffed nor surprised, and a network
that meets nothing else would learn not to try. So it would sit in a share of the duels only.

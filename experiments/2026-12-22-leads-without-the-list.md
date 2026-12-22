# The search's leads without the other player's list: do its large mistakes stand in worlds dealt from what the seat knows?

**Status:** FUTURE

**Proposed and agreed:** 2026-12-22, once the search imitation from nothing
([its record](2026-12-21-search-imitation-from-nothing.md)) had read its gate and not passed it.

**Last updated:** 2026-12-22 (built and tried; the marks fixed)

The question: a network search deals the worlds it tries its answers in from the other player's
own hidden cards, so it knows their list, which its seat does not. At its large mistakes, is its
answer still ahead when the worlds are dealt from every list the other player could be holding by
what the seat was shown?

## Why

- **The search knows more than what it teaches can.** A world of a decision deals again the other
  player's Deck, hand and Set cards, each from the cards that are theirs (`Episode::deal` in
  `crates/ygo-env`): no answer is tried against a list they do not hold. The searched games are
  among the 613 tournament lists, and at a held-out large mistake more than one of them fits
  what the seat was shown at 60%: 2 to 5 at 26%, 6 to 30 at 23%, more than 30 at 11%. An answer
  ahead against the list held and not against the others that fit is one the network has no way
  to learn from what it sees, and no reason to give.
- **Two imitations of its answers did not carry to new games.** From the trunk, each correction
  taught once, +0.79 ± 0.69 points of the held-out large mistakes over the same games taught
  uncorrected ([the search-taught start](2026-12-19-search-taught-start.md)); from nothing, each
  taught 32 times, +2.22 ± 0.99, under the mark, where in the games taught it was +6.5. Labels
  that need the list would look so.
- **What speaks against it.** The large mistakes are no more common where many lists fit: 0.96 ±
  0.02% of the decisions searched where one does, 0.83 ± 0.03% where more than 30 do, over nine
  of the twenty chunks of searched games and the held-out ones (10,015 games, 6,578 large
  mistakes; `analysis/gen-3/search-taught/fresh/lists-that-fit.txt`). Nor were the corrections
  taken on better where one list fits: from nothing +2.85 ± 1.45 points there, +1.33 ± 2.32
  where more than 30 do. Neither says whether the leads themselves stand.

## Protocol

- **The mistakes.** The 631 large mistakes of the search-taught start's held-out games (the
  search's answer judged 10 points or more ahead of the network's first choice in 32 fresh
  worlds), in 431 games: the entropy arm's learner at 16,000 updates against itself.
- **Both answers played on to the end again,** both seats at their first choices, in 32 worlds
  the search never dealt, two ways, the worlds' seeds the same for both answers and both ways:
  - `own`: from the other player's own list, as the search deals them. The mistakes were picked
    for their judged lead, which flatters it; these worlds, new, say what it is.
  - `fitting`: each from a list drawn among the 613 that fit, the player's own among them.
- **A list fits** where its Main and Extra Decks have as many cards as the other player's, whose
  piles are open to both; it holds every card of theirs the seat was shown up to the decision, as
  often as it was shown them at once, with those it can still tell apart after (the kept view of
  gen 3); and it has enough others for the cards they have Set. Lists are drawn by how many ways
  their Main Decks' cards could have been those shown (the product, over the cards shown, of the
  ways to choose as many of the list's copies); a card of the Extra Deck, there from the start,
  tells only that the list has it.
- **The deal from another list** (`Episode::deal_from`): the hidden cards of the other player,
  their Extra Deck's among them, are replaced before the world is dealt by the ones that list
  would hide there, the list less every card of theirs the seat knows where it is; the seat is
  shown the same.
- **Built and checked.** `crates/ygo-env/src/relist.rs` and `relist.cpp`, a card replaced in the
  engine by one made for it, through the engine's own exchange of two hidden cards and its checks;
  the pool deals a world from a named deck's list. Checked in eight duels: the player's own list
  with every hidden card made anew is the world the search deals, 120 worlds played on to the same
  ends, answers drawn by what each does (made anew, the engine lists the same options in another
  order; 2 worlds it would not deal). From the lists of the pool's commonest size, 406 worlds: the
  seat shown the same, the other player's cards the list's, every duel played to its end; 701
  others refused, 699 for a card shown that the list does not hold and 2 for a Set monster the
  engine would not move, as in any world. `tools/without_the_list.py` plays and
  tells; `tests/test_without_the_list.py` holds the lists that fit, the leads and their errors,
  and the pool's worlds of a named list.

## Readings, fixed before it runs

1. **The mark: the open mistakes.** Where the player's own list has a half of the chance or less
   among the lists that fit (55% of the mistakes), the mean lead `fitting` over the mean lead
   `own`, the error by games:
   - 0.8 or more: the leads hold without the list. The labels were fair and something else kept
     them from new games; the larger network taught the same searched games is the next to weigh.
   - 0.5 or less: half or more of the lead is the list's. Nothing more is taught from a search
     that deals its worlds so: they are dealt from the lists that fit first.
   - between: partly; only the corrections whose list is nearly known, or judged again in worlds
     of the lists that fit, are fit to teach.
   Within two errors of a mark it is not told apart from it, and the searched games' own large
   mistakes, some 13,000 over the twenty chunks, are there to be added.
2. **Beside, without a mark.** The share over all 631: how much of what the search teaches is
   there for the seat to know. The leads by how many lists fit, by turn and by kind. And the leads
   at the mistakes whose correction the student taught from nothing took where its control did not
   (`searched` and `replayed` at 32 passes).

The marks were first drafted for all the mistakes together. At 40% of them one list fits, where
the two ways are the same by design, and over all the player's own list has 53% of the chance, so
that share could hardly come under a half: the mark was moved to the open ones from that count,
before the run. The tool had been tried by then on the first 40 mistakes, all of turns 1 and 2, in
8 worlds: +13.1 ± 3.2 points from the player's own list, +5.6 ± 3.7 from those that fit.

What it does not tell:

- mistakes the search missed for knowing the list: an answer ahead over the lists that fit and not
  against the one held;
- a person's knowledge of the lists: they are drawn among the 613 the network was trained on, each
  as likely before a card is shown, and what the other player did not do is not counted against
  any;
- both networks remember the game as it was played, the other player's its own first hand, as in
  the search's worlds; a card made for a world counts what its text follows from the decision on.

## Cost

Some 59,500 plays to the end, 11 million decisions: about half an hour of the development
machine's card beside the run there.

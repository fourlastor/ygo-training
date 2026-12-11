# Batch seven's sureness, on the cards it trained and on cards it never saw

**Status:** COMPLETED

**Proposed:** 2026-12-11, after [the Rogue Duelist batch's](2026-12-08-rogue-duelist-batch.md)
trace found the moves of the routes their AI wins by next to zero already in batch seven, its
start. The question was whether a network trained from batch seven inherits its sureness only on
the cards batch seven trained, or on every card. It was agreed the same day to measure where the
sureness comes from even where no move is known to be better, and to read beside it whether the
champions' gains follow how well batch seven knew their decks' cards.

**Last updated:** 2026-12-11 (read; why new cards' sureness is released more, read after)

The questions:
- Is batch seven as sure against moves of cards it never trained as against moves of cards it
  trained, and does training from it undo either more readily?
- Does a champion's gain over batch seven follow how well batch seven knew its deck's cards?

## Why

- With `rd-0035`, `rd-0100` and `rd-0015`, the moves the batch gives next to no probability
  were so already in batch seven. Their cards were in its pool, in one to eighteen of its decks
  each ([the batch's record](2026-12-08-rogue-duelist-batch.md)).
- The network search found four fifths of `game-0104`'s champion's lost value behind answers it
  gives under 5%, at 960 updates and at 15,360 alike
  ([2026-11-29](2026-11-29-network-search.md)). Every card of those games was in batch seven's
  training. No champion whose sure answers were measured has a card batch seven never trained.
- Two readings were set before the measure:
  - If the sureness is learned on the cards batch seven trained, a deck of new cards escapes it,
    and what limits a champion is the sureness of its start on the cards it knows.
  - If it reaches cards batch seven never saw, it spreads through what the network learned of
    situations and kinds of move, and a start from batch seven carries it to any deck.

## Design

- **Cards batch seven trained**: every card of the Main and Extra Decks of its 546 decks, the
  seventy-one and 475 game decks. The nine it left out (`game-0037`, `0065`, `0093`, `0167`,
  `0171`, `0233`, `0335`, `0379`, `0397`) are not among them. A printing counts as its
  original.
  - Batch seven is format 15 and carries no card's description.
  - A card it never trained is read by an identity row still as initialized: the rows' norm is
    6.97 at batch seven for those cards, 6.88 for rows no card uses.
  - The batch moved those rows by 1.48, against 0.78 for trained cards' rows.
- **The moves**: Rogue Duelist's AI on both seats, against the 141 fielded lists on the batch's
  deals, two games a pairing.
  - The lists are the 38 of the 141 that hold 15 or more copies of cards batch seven never
    trained: 775 of their 1,561 copies.
  - 10,716 games, each the same game as in the batch's reading.
  - Every second game was played again with the AI's seat observed. Its decisions whose answer
    is a card number 108,548: 56,781 moves of trained cards, 51,767 of cards never trained.
- **The networks**: batch seven, the start, and the batch at 6,660 updates (the mean), which
  trained these lists some 18,800 games each.
- **Read**:
  - The share of the AI's moves a network gives under 1%, by the card's origin. The trained
    moves are weighted to the never-seen moves' mix of card type and kind of move.
  - Of batch seven's moves under 1%, the share still so in the batch, by how many of batch
    seven's decks hold the card.
  - Errors come from resampling the 38 lists.
  - The AI's moves are not always better ones. This measures where the sureness comes from and
    how readily training moves it, not what it costs.
- **Champions**:
  - The 113 champions of game decks of gen 2 measured at 960 updates against batch seven on the
    same deals: `analysis/many-teachers/champions`, `students-untaught-decks/champions`,
    `cluster-champions`, `champion-held` and `wide-champions/standard`.
  - Each champion's gain is read over its met decks, each cluster alike. It is set against how
    many of batch seven's decks hold each copy of its deck. Every champion's deck is one of
    batch seven's, so familiarity varies, never novelty.
- The scripts are kept with their output in `analysis/rogue-duelist/batch-one/scripts/`
  (`bias_run.sh`, `score_ai.py`, `bias_read.py`, `errors.py`, `champions.py`). The output is in
  `analysis/rogue-duelist/batch-one/bias/`.

## Results (read on 2026-12-11)

- **At the start, cards batch seven never trained are as affected as those it trained.**

  | Moves under 1%, at the never-seen moves' mix | Never seen | Trained | Difference |
  | --- | --- | --- | --- |
  | Batch seven | 17.5% | 15.7% | +1.9 ± 1.9 |
  | The batch at 6,660 | 14.7% | 14.2% | +0.5 ± 1.7 |

  - With some kinds of move batch seven is surer against a card it never saw:
    - activating a spell, 26.9% under 1% against 13.0%;
    - Normal Summoning an effect monster, 39.1% against 17.0%;
    - activating an effect monster's effect, 19.3% against 6.0%.
  - Training brings these down: 15.8%, 27.2% and 16.6% in the batch.
- **Training undoes it more readily on cards batch seven did not know.** Of batch seven's moves
  under 1%, the batch keeps 61.2% on cards never trained and 77.2% on trained cards (+16.0 ±
  3.6). The share kept rises with how many of batch seven's decks hold the card:

  | Decks holding the card | Kept under 1% |
  | --- | --- |
  | none | 61.2 ± 3.1% |
  | 1 | 67.1 ± 5.0% |
  | 2–5 | 71.2 ± 3.1% |
  | 6–20 | 74.6 ± 3.3% |
  | 21 or more | 89.2 ± 1.5% |

  - Training also makes new sureness: 4.8% of the never-seen cards' moves and 2.5% of the
    trained cards' moves that batch seven gave 1% or more go under 1% in the batch.
  - The moves most often under 1% at both points include activations of staples their AI plays
    at moments the networks do not: Dust Tornado, 1,364 of 1,549, a card of 21 or more of batch
    seven's decks; Good Goblin Housekeeping and Jar of Greed. Setting normal monsters batch
    seven never saw face-down is another: Pharaonic Protector, Golgoil, The Wandering Doomed.
- **The champions' gains do not follow familiarity.**
  - The 113 gain +6.15 points on average, from +0.7 to +16.5. They spread 3.0 points against a
    mean error of 0.5.
  - Correlation of the gain with each measure of familiarity (n = 113; two errors is 0.19):

    | Measure of familiarity | r | Spearman |
    | --- | --- | --- |
    | Share of copies of cards no other deck of batch seven's holds | −0.17 | −0.05 |
    | Share held by three or fewer decks | −0.07 | |
    | Mean log of the decks holding each copy | +0.06 | |
  - By thirds of the first measure, the gains are +6.36, +6.50 and +5.61. The decks batch seven
    knew least gained no more.

## Why new cards' sureness is released more (read on 2026-12-11)

Two reasons were put forward after the reading, both from a network's chances at a decision
summing to one. The first is that a card's move is sure against where another answer at the
same decision takes nearly all the chance. The second is that a card given a fair chance at
other decisions is tried there and learned (`bias_theory.py`).

- **The decision's own first choice: a third of the gap.**
  - 38.8% of the trained cards' moves batch seven gave under 1% are at decisions whose first
    choice it gave 99.9% or more. For cards it never trained the share is 13.3%.
  - At those decisions the batch releases 6.7% and 13.6% of them.
  - Weighted to the never-seen moves' place among the levels of the first choice, the trained
    cards' release is 27.6% instead of 22.8%, a third of the gap to 38.8%.
  - Within each level, cards never trained are released more: 25.4% against 39.1% where the
    first choice has 50–90%, 34.5% against 43.8% where it has 90–99%.
- **Being tried elsewhere: not a reason.**
  - Batch seven gives trained cards 5% or more at more of their other offers than cards it never
    trained: half or more of their offers for 39.1% of the trained moves, against 7.9%.
  - Release falls as that share rises, from 45.9% for trained cards offered so at 5–15% of their
    other offers to 17.7% at half or more.
- What is left is likely the card's identity being learned: the batch moved the identity rows of
  cards batch seven never trained twice as far as trained cards' rows. This is not measured
  apart, since a card whose chances change has its row moved by the same training.

## Conclusion

Batch seven's sureness is not bound to the cards it trained. Before any training on them, it is
as often sure against moves of cards it never saw as against moves of cards it knows, and surer
against playing new spells and effect monsters. So a start from batch seven carries its sureness
to any deck, and a deck of new cards does not escape it. Where training moves it differs: the
batch released two fifths of batch seven's sureness on the cards it never saw, and a tenth on
cards in 21 or more of its decks. The more a card was trained, the less 18,800 games of PPO move
its sureness. Whether that sureness is right is not measured here. A champion's gain does not
follow how well batch seven knew its deck's cards, so familiar cards' stiffness does not show as
a smaller gain.

Next step, proposed, not agreed: the network search on the from-nothing network and on gen 2's
champion of one deck once the network reaches the champion on it
([the from-nothing record](2026-12-11-from-nothing-tournament-lists.md)). The share of its found
value behind answers under 5% tells whether PPO makes the sureness whatever the start.

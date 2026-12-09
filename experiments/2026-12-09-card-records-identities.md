# What a card's record tells of its learned identity, beside its text

**Status:** COMPLETED (read on 2026-12-09)

**Proposed:** 2026-12-09, as the next reading of the card-script records
([gen-3 candidates](../docs/gen-3-candidates.md), item 11, What the scripts do), on the
processor while the card trains gen 2.

**Agreed:** 2026-12-09, the reading as item 11 names it: the records turned into vectors, and
whether they predict a gen-2 student's learned identity of a card better than its text's
vector does, on cards held out by archetype. Its design and marks were fixed the same day,
before any predictor was fitted.

**Last updated:** 2026-12-09 (read the same day: closed)

The questions:
- Does a card's record tell what training wrote into the card's identity, beyond its printed
  data and its text?
- Does it tell it as well as the text, or better?

## Why

- Format 16 places a vector of a card's text beside its identity. At thirteen decks it was
  not told apart in play on the decks outside training: +0.5 ± 0.5
  ([2026-10-17](2026-10-17-card-descriptions.md)). A card never trained on costs some 2.1
  points a main-deck copy ([2026-10-19](2026-10-19-darker-than-black.md)).
- The records of the pool's scripts are made and checked against the engine's declarations
  (`tools/card_records.py`, 8fc80404). They keep what an effect asks, who chooses among
  what, and what it does, not words. A table could hold them in place of the text's vector,
  or beside it.
- An arm at the pool's scale costs a student's run. What a network learns of a card it
  trained on is in its identity, so a table worth an arm should tell some of that for cards
  of archetypes it is not fitted on. This reading costs minutes on the processor.

## Design

- **The network.** `37m-record` at 4,096 updates, the gen-2 student taught by the 256
  champions from the record (`runs/gen2-students-256-record/37m/student-mean/4096.pt`).
  It is batch seven's network four times as wide (`tools/widen_checkpoint.py`).
- **The row.** A card's identity is two rows, of the low and the high 16 bits of its
  passcode. The high row is shared by passcode blocks (2.8 pool cards a row), so only the
  low row is read. In this network it is 192 numbers:
  - its first 48 began as batch seven's did, drawn at seed 2012 at batch seven's width
    (`PolicyValueNet()`), and kept what batch seven learnt;
  - the other 144 were drawn at seed 2012 at the student's width
    (`PolicyValueNet(384, 768)`) when it was widened.

  Both draws were checked before the design was fixed. The widened start equals batch
  seven's rows and the wider draw to the last bit. Every row batch seven left untouched,
  the student left untouched too.
- **The cards.** The pool's cards (the 4,066 of
  `native/ygo-policies/data/wc2011.lflist.conf`) that meet all of the following:
  - the low row is the card's own: no other card of the pool shares the low 16 bits
    (3,801);
  - training moved it (3,050);
  - the card's record holds at least one effect (2,907);
  - the card has a text vector (2,877: 1,776 monsters, 617 Spells, 484 Traps).
- **The target.** What training wrote into a card's row, as the card's token reads it.
  - The movement is the row less its untrained value.
  - Less what the untrained key predicts of it. Training partly undoes the key's own
    reading: through the card encoder, the movement's cosine with the key's reading is
    −0.15 on average over the cards trained, against 0.00 with the cards shuffled. A key
    is a random draw, so that part is noise to any feature of the card. It is removed by
    one linear map of the key (192 by 192), fitted by least squares on the sample's cards.
  - Then read through the first layer of the placed-card encoder, its weights from the
    192 columns of the low row: 460 numbers.

  These properties of the target were read before it was fixed, with no predictor fitted.
  The encoder reads trained and untrained keys with the same spread (a variance of 2,119.7
  over the trained cards and 2,119.7 over untrained ones). The movement's reading has about
  a third of that variance (756.6).
- **The features.**
  - **P, printed data**, from the card database, as the input carries it apart from set
    codes: each flag of the card's type; its attribute and race, one-hot; its level, rank
    or rating, one-hot to 13; ATK and DEF in thousands, with a flag for each of them that
    is `?`.
    - Set codes are left out. A held-out card's archetype is in no fitted card.
  - **T, the text**: the card's row of `data/card-descriptions.npz`, 256 numbers (128 main
    directions of the texts' words, 128 of voyage-4-nano), as format 16 adds it.
  - **R, the record**: the card's record in `analysis/card-records/records.jsonl`, as
    `card_records.py record` made it at 8fc80404, made a bag of names by this recipe.
    - Each effect gives:
      - its type, each bit of it, its event, and the type and event together;
      - where it is registered;
      - each bit of its category, range, property and second property;
      - each function it has (condition, cost, target, operation, value);
      - the procedure that made it, and whether the engine made it;
      - its count limit and whether that has a code;
      - its target range's two sides;
      - its value: every call named in it, or that it is a number.
    - Each question its runs asked gives every call named in it.
    - Each outcome gives how it ended, and each of its events:
      - its kind;
      - an action: its name, and with it every call named in what it acts on;
      - an operation info: its category;
      - a pick: what it is for, and every call named in what it picks among;
      - an effect made as it resolves: where it is put, and the effect itself as a
        declared effect gives it, marked as made;
      - any other: every call named in it.
    - Wherever a zones call appears, it also gives the locations of both sides.
    - Each filter gives every predicate named in its terms.
    - The card itself gives each action its script takes as it is made (EnableReviveLimit
      and the like), each procedure it is given, and which kinds of names and series it
      lists, without the names.

    Numbers are not kept, apart from bits, events, locations and the two sides of a range.
    A card or set code named in a record is not kept either.

    A name is counted once each time it appears, and weighted by 1 + log of its count and
    by its inverse document frequency over the pool's records. Each card's vector has
    length one. It is reduced to 256 numbers by the leading directions of the pool's
    records (truncated SVD), and each number is set to mean 0 and spread 1 over the
    records, as the text's are. The SVD is fitted on every record of the pool, as the
    text's directions were fitted on every text: it sees no target.
- **The fits.**
  - Ridge regression of the target on each feature set, each feature standardized on the
    fitted cards.
  - Its strength is chosen within the fitted cards, by five grouped folds, from 10^-1 to
    10^5 in half decades. The choice is the one with the least squared error over all 460
    outputs.
  - The feature sets fitted: P, T, R, P+T, P+R and P+T+R.
- **The folds.** Ten, by group:
  - a card of an archetype (its first set code's archetype, 12 bits) is grouped with its
    archetype: 151 archetypes hold 1,233 of the cards;
  - a card of none is grouped with the cards of its name, a printing with its card.

  Groups are dealt to folds largest first, each to the fold with the fewest cards, ties
  broken at seed 2012. Each card is predicted by the fit that did not see its group.
- **R².** 1 less the total squared error over the 460 outputs, over the total variance
  around the mean of the cards read.
- **Errors.** By bootstrap over the groups: 2,000 draws at seed 2012. Each R² and each
  difference is read on a draw's cards with the predictions fixed. The standard error is
  the draws' spread. Differences are paired. The luck of the folds' deal is not in the
  errors; it is told beside.

## What is told (fixed before it runs)

- R² of P, T, R, P+T, P+R and P+T+R, with their errors.
- The two differences of the marks, G and D, and what the text adds to the printed data,
  R²(P+T) − R²(P).
- The same by kind: monsters, Spells and Traps.
- **Retrieval.** For each card, the rank of its own target among all the cards' targets,
  by cosine with its prediction, both less the cards' mean target. Told as the median
  rank, and the share of cards whose own target is in the first ten, for P+T, P+R and
  P+T+R.
- Two other targets, each read the same way:
  - the movement without the key's part removed;
  - the whole row, key and movement.
- The four sums on four more deals of the groups to folds (seeds 2013 to 2016).
- How much of the movement's reading the key predicts.

None of these decides.

## What it decides (fixed before it runs)

1. **The record beside the text.** G = R²(P+T+R) − R²(P+T). The bar is τ, a tenth of what
   the text adds to the printed data, or 0.005 if that is larger:
   τ = max(0.005, 0.1 × (R²(P+T) − R²(P))).
   - **Adds:** G is over zero by two standard errors, and G ≥ τ.
   - **Adds nothing:** G is under τ by two standard errors.
   - **Not decided:** neither.
2. **The record in place of the text.** D = R²(P+R) − R²(P+T).
   - **Better:** D is over zero by two standard errors.
   - **Worse:** D is under zero by two standard errors.
   - **As good:** neither.

What follows from them:
- **1 adds, or 2 better:** the records are worth a card table. The next step makes them into
  one, beside the text where 1 adds, and in its place where 2 is better and 1 does not
  add. An arm at the pool's scale is then designed and agreed before it runs.
- **1 adds nothing, and 2 as good or worse:** the records' route to a card table is closed
  on this evidence, and no arm holds them. The records stay for what else they serve.
- **Otherwise:** not decided, and no arm is run on this reading alone.

## What a result would mean

- It reads what one network wrote into the rows of cards it trained on, on archetypes it
  is not fitted on. A record that tells it better than the text is a reason for an arm,
  not a result in play. The text's vector told some of it too, and still was not told
  apart in play at thirteen decks.
- What a card's row learns includes what its decks do with it, which neither its text
  nor its record says.
- Much of what a network knows of a card is in how its trunk reads the random key. No
  feature predicts that part. On 2026-11-03, putting new cards' rows back to their
  untrained values cost 0.4 ± 1.0 points of a 10.1-point gain, and drawing their keys
  afresh cost 6.3 ([card identities](2026-11-03-card-identities.md)). A record that tells
  the rows nothing could still help a network that reads it from the start.
- The recipe for R is one of many. A record that adds nothing by this recipe may add by
  another. A recipe tuned after reading would decide nothing.

## Where and when

On the development machine's processor: cores 12 to 23 by day, at the lowest priority,
with its threads capped. It plays no duel and uses no card. It is made by
`tools/card_identities.py`, whose parts are tested apart (`tests/test_card_identities.py`).

## Results (read on 2026-12-09)

`tools/card_identities.py` read it on the processor in a few minutes
(`analysis/card-identities/37m-record.json`).

- **The cards.** 2,877, as the design counted them, in 1,795 groups: 151 archetypes hold
  1,233 of the cards, and the rest are grouped by name. The pool's 3,836 records hold 2,956
  names.
- **The target.** The key predicts 0.090 of the movement's reading. What is left has a
  variance of 683.4 over the cards, against 751.4 for the movement whole and 2,516.7 for
  the whole row.
- **R², the movement less the key's part:**

  | Set | R² |
  | --- | --- |
  | P | 0.0029 ± 0.0007 |
  | T | 0.0156 ± 0.0010 |
  | R | 0.0115 ± 0.0008 |
  | P+T | 0.0166 ± 0.0011 |
  | P+R | 0.0132 ± 0.0011 |
  | P+T+R | 0.0210 ± 0.0015 |

  The text adds +0.0137 ± 0.0009 to the printed data, the record +0.0103 ± 0.0008.
- **Reading 1, the record beside the text: not decided.** G = +0.0044 ± 0.0006. It is
  over zero by seven standard errors and a third of what the text adds. It is under the
  bar of 0.005, which is the floor here (a tenth of the text's gain is 0.0014), and it is
  not under the bar by two standard errors.
- **Reading 2, the record in place of the text: worse.** D = −0.0034 ± 0.0008.
- **What follows, as fixed:** not decided, and no arm is run on this reading alone.

Told beside, deciding nothing:
- **The other targets.**
  - The movement whole reads the same: G +0.0039 ± 0.0006, D −0.0035 ± 0.0008.
  - The whole row is under 0.004 for every set: G +0.0014 ± 0.0002, D −0.0008 ± 0.0003.
    The random key's reading alone has a variance of 2,119.7 of the row's 2,516.7.
- **By kind:**
  - monsters (1,776): G +0.0052 ± 0.0008, D −0.0021 ± 0.0009;
  - Spells (617): G +0.0026 ± 0.0012, D −0.0057 ± 0.0017;
  - Traps (484): G +0.0040 ± 0.0013, D −0.0050 ± 0.0018.
- **Retrieval.** A card's own target is among the first ten for 1.5% of the cards from P+T,
  1.6% from P+R and 1.9% from P+T+R, against 0.35% by chance. The median ranks are 815,
  887 and 766 of 2,877, against 1,439 by chance.
- **The four other deals of the folds** give G +0.0042 to +0.0044, D −0.0029 to −0.0037,
  and P+T+R 0.0197 to 0.0210.
- **The strengths chosen** are 10^4 at every fold of every set but one fold of T (10^3.5),
  inside the grid.

## Conclusion

- What training wrote into a card's row is almost all unexplained by what the card is.
  On archetypes held out, its printed data, text and record together explain 2.1% of it,
  and the printed data alone 0.3%. A linear reading of these descriptions finds no layout
  of the rows by what cards say or do.
- The record tells about three quarters of what the text does, and a little beside it:
  too little to decide by the marks, and less than the text in its place.
- No arm is run on this reading. It neither opens nor closes the records' route to a card
  table: the target was weak for every description. That fits the reading of 2026-11-03,
  that what a network learns of a card is mostly in how its trunk reads the key. Whether a
  table helps a network that reads it from the start is a question only an arm answers,
  as it was for the text.

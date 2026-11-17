# The copy's width and rate, at seventy-one decks

**Status:** COMPLETED (read on 2026-11-12; given a record of its own on 2026-11-17)

**Proposed:** 2026-11-12

**Activated:** 2026-11-12, beside [The expanded pool](2026-11-02-expanded-pool.md),
whose record held it until 2026-11-17, on a rented card. **The design and readings were
fixed before anything was built.**

**Last updated:** 2026-11-17 (moved here word for word from the expanded pool's record,
which held it until then)

## The copy's width and rate, at seventy-one decks (design and readings fixed on 2026-11-12, before anything was built)

`seventy-one-champions`' copy fitted each of the fourteen decks less well than the
fourteen decks' copy did, on the same teachers at the same updates a deck: 46.4% head to
head against them where the other had 48.4%. Its record left open what limits it, the
network's size or a rate held at 3e-4 through five times the steps. Counted over the
fourteen decks' decisions, each deck alike as that record counts, the two copies' share of
the teachers' answers is level to ten updates a deck, the seventy-one's copy ahead at
first. It falls behind after that: 94.70% against 95.20% at 10 to 20 updates a deck,
95.38% against 96.14% at 20 to 40, and the gap goes on widening. The seventy-one's copy
stands at 94.80% over all its decks at 10 to 20.

The network has never been a variable but for its board, and its width is not yet an
option. It becomes one with this test (`train --embedding-dim --hidden-dim`): a
checkpoint of other widths says so, and whatever plays one builds the network it says. A
checkpoint of today's widths is described as before.

- **The arms**, four at once on a rented card. Each copies the seventy-one from their
  recordings from scratch as `seventy-one-champions`' copy did: seed 2012, the same
  recorded games in the same order, 520 duels an update, 260 in the mirrors with both
  seats imitated and 260 against the thirteen decks' pilots, minibatches of 256 with no
  duels in flight, every game seen once and its result at four of its positions; a
  checkpoint every 142 updates.
  - `control`: as that copy, at 3e-4. It also shows whether the card plays that copy's
    updates again.
  - `wide`: twice as wide: a card's identity 192 wide and a decision 384
    (today 96 and 192).
  - `narrow`: half as wide: 48 and 96.
  - `slow`: `control` from its checkpoint after ten updates a deck (710 updates), on at
    1e-4, a third of the rate, from the same state and on the same games after it.
- **Length**: twenty updates a deck, 1,420 updates; `slow` the last 710 of them.
- **Measured** from each run's own metrics, with no game played for it: the share of the
  teachers' answers the network picks at the decisions it imitates, each deck alike, over
  ten to twenty updates a deck (updates 711 to 1,420). Each arm is read against `control`
  update by update, the two imitating the same games, by the mean difference and two
  standard errors of its means over the window's ten stretches of 71 updates.

Readings, the same for each of `wide`, `narrow` and `slow` against `control`. The mark is
half of the gap between the two copies over that window:

1. it **fits better** when it picks the teachers' answers at least 0.25 points more often
   by two standard errors, and **fits worse** when at least 0.25 points less by two;
   otherwise it is **not a lever at this length**.

Read together: `wide` fitting better says the width holds the copy back at seventy-one
decks, and more so for the pool's hundreds. `narrow` not fitting worse says today's width
has room to spare. `slow` fitting better says a rate lowered as the copy goes fits each
deck better. What follows is decided on the results, beside those of the fourteen decks
made from scratch.

Agreed on 2026-11-12 while the copies ran, before any reading: where any of the three is
not a lever at this length, the four copies go on to forty updates a deck (2,840
updates) on the same card, each from where it stands, and are read again by the same rule
over twenty to forty updates a deck (updates 1,421 to 2,840). The mark is then half the
gap between the two copies there, 0.38 points (95.38% against 96.14%), and the readings at
twenty updates a deck are told beside. Otherwise the card is stopped once what it made is
here.

Told beside them, without a mark:

- on the fourteen decks alone, each arm and `control` beside the fourteen decks' copy over
  the same window: how much of the gap a change closes;
- `control` against `seventy-one-champions`' copy update by update, whether the rented
  card plays its updates again;
- where an arm fits better or worse, its last checkpoint head to head against the teachers
  in the fourteen decks' mirrors, on the CUDA machine afterwards;
- the seconds an update and the hours.

**Where**: an RTX 4090 of Runpod's Secure Cloud, $0.89 an hour on 2026-11-12, with 32
threads or more, the four at once. By reckoning some 8 to 10 hours: on the CUDA machine
an update of that copy took 12.5 seconds, 6.9 of them training on its card. The copies
use the seventy-one's recordings, which play only at today's pins, so it runs before the
fixes move them. Nothing of it runs on the CUDA machine but the head to head beside.

## The copy's width and rate: results (read on 2026-11-12)

The four copies ran at once on a rented RTX 4090 with 16 threads (none with 32 was free),
18.4 to 18.8 seconds an update each, some 7.3 hours a copy and 7.6 hours of the card
(`experiments/commands/copy-width-rate.sh`). Over ten to twenty updates a deck (updates
711 to 1,420), each deck alike, update by update against `control` on the same games,
two standard errors from the means of ten stretches of 71 updates:

1. `wide` **fits better**: 95.43% of the teachers' answers against `control`'s 94.82%,
   +0.61 ± 0.01 points.
2. `narrow` **fits worse**: 93.67%, −1.15 ± 0.01 points.
3. `slow` **fits better**: 95.27%, +0.45 ± 0.02 points.

Each was decided at twenty updates a deck, so the copies did not go on to forty, and the
card was stopped once what it made was here: the metrics and the report in
`analysis/copy-width-rate/`, each copy's last checkpoint in `runs/copy-width-rate/`.

Beside them, without a mark:

- On the fourteen decks alone, over the same window: `control` 94.72%, `wide` 95.30%,
  `narrow` 93.58%, `slow` 95.22%, and the fourteen decks' copy 95.20% at the same updates
  a deck. Twice the width closes the gap between the two copies and goes 0.10 points past
  it; a third of the rate from halfway closes it.
- `control` less `seventy-one-champions`' copy, update by update over all 1,420 updates:
  +0.02 ± 0.00 points. The rented card plays that copy's updates again but for that, not
  bit for bit.
- Twice the width cost the card no time with four copies on it: 18.8 seconds an update
  against `control`'s 18.5. Its checkpoint is 182 MB against 85 MB.
- Each copy's last checkpoint (update 1,420) head to head against the teachers in the
  fourteen decks' mirrors, each deck's suite of 2,048 deals at seed 2012 from both
  seats, 229,376 games with none failed. Played on the development machine's processor,
  whose suites play the CUDA machine's games (measured on 2026-10-10) and where the
  teachers are too, instead of waiting for the CUDA machine
  (`experiments/commands/copy-width-rate-heads.sh`). `control` 42.6% ± 0.2%, `wide`
  44.9%, `narrow` 39.3%, `slow` 43.2%. Less `control`, deal by deal:
  - `wide` +2.32 ± 0.19 points, ahead on thirteen of the fourteen decks, from −0.3
    (Heroes) to +4.2 (Gladiator);
  - `narrow` −3.37 ± 0.20 points, behind on all fourteen, from −0.3 (Crystal) to −7.3
    (Heroes);
  - `slow` +0.55 ± 0.17 points, from −1.0 (Monarch) to +1.9 (Dragunity).

  At twenty updates a deck, an eighth of a copy: `seventy-one-champions`' copy had 46.4%
  against the same teachers after 160.

As the design reads them: the width holds the copy back at seventy-one decks, and by
that reading more so at the pool's hundreds; today's width has no room to spare; and a
rate lowered as the copy goes fits each deck better. All three are the share of the
teachers' answers in the games imitated, and the head to head goes the same way: the
closer fit plays the teachers better, by 2.3 points twice as wide and 0.6 at the lower
rate, and half as wide plays them 3.4 points worse. Whether the gains last to a copy's
end, and whether the two add up (`wide` was not tried at another rate), is not measured.
What follows is decided on these results beside those of the fourteen decks made from
scratch.

## Closed (2026-11-17)

At twenty updates a deck the seventy-one's copy fits the teachers' answers better twice as wide (+0.61 ± 0.01 points) and with a third of its rate from halfway (+0.45 ± 0.02), and worse half as wide (−1.15 ± 0.01); head to head against the teachers, twice as wide wins 2.32 ± 0.19 points more of its deals, the lower rate 0.55 ± 0.17 more and half as wide 3.37 ± 0.20 fewer. What followed: [The seventy-one's copy twice as wide](2026-11-14-seventy-one-wide.md). Closed on 2026-11-17, when the experiments made beside the expanded pool were given records of their own.

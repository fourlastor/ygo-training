# Champions of a cluster's decks

**Status:** ACTIVE

**Proposed:** 2026-11-17

**Activated:** 2026-11-18, when [Bigger updates](2026-11-17-bigger-updates.md) was read
and closed; its runs had begun on the CUDA machine after the bigger updates' measure, in
the night. **The design and readings were fixed and confirmed before anything was
built.**

**Last updated:** 2026-11-18 (active; its second champion stopped five times by the
card's memory beside the first and gone on alone; moved word for word from the expanded
pool's record on 2026-11-17, where it was fixed)

## Champions of a cluster's decks (design and readings fixed on 2026-11-17, before anything was built)

Whether one network trained with every deck of a cluster in the learner's seat plays
them better against the pool, and keeps for a deck what a champion of that deck alone
gains: champions of the pool's 546 decks one by one would take some 900 hours of the
card, champions of its 16 clusters a few dozen. What a champion learns against decks of
a cluster carries to that cluster's decks it never met ([Champions against the pool's
clusters](2026-11-16-champions-against-clusters.md)); whether what it learns playing decks of a cluster carries among them
is what is asked here. Agreed on 2026-11-17, the design and readings confirmed before
anything was built.

- **Two champions of a cluster**, of the clusters of `game-0482` (1: 44 decks, 39 of
  them game Decks with `countdown`, `deckout`, `destiny-board`, `exodia` and `nurse`) and
  of `game-0086` (2: 43, 41 game Decks with `destiny-hero` and `ojama`); `game-0213`'s
  cluster is left, its champion having gained 2.5 points, too little to compare with.
  PPO from batch seven's network (its mean at 3,840 updates) at 1e-4 for 1,920 updates
  of 520 duels, the network in both seats, at the champions' settings, a checkpoint
  every 60: in the learner's seat a deck of the cluster, each alike, never the two held
  out; in the other a deck of the pool, each cluster alike and each deck of a cluster
  alike, never one held out. A deck of the cluster plays some 1/40 of the duels its own
  champion played. Both at once through MPS (`experiments/commands/champions-of-clusters.sh`),
  a run stopped by the card's memory going on from its last checkpoint.
- **Measured** against the start playing the other seat at its first choice, the same
  deals for every network, by the start, each champion's mean of its last six
  checkpoints at 960 and 1,920 updates and, on the test deck, the morning's champion of
  that deck (`clusters`, its mean at 960): each cluster's test deck on the morning's
  suite (16 games against each deck met, 64 against each held out); seven more of the
  cluster's decks drawn at random (seed 2012) and the cluster's two held out, never
  played by its champion in either seat, at 4 games against each deck of the pool.
- A deck's **gain** is its share of the games won less the start's against the decks
  met, each cluster alike, as in the champions against the clusters.

Readings, fixed before anything was built:

1. *A champion of a cluster plays its decks better*: its gain at 1,920 updates over the
   decks it trained that are measured, the test deck and the seven drawn, the two
   clusters pooled: **gains** at 2 points or more by two standard errors; **does not**
   at 0.5 or less by two; otherwise not told apart.
2. *As much as a deck's own champion*: on each test deck, the champion of its cluster at
   1,920 updates against the champion of that deck, the deals paired, the two decks
   pooled: **keeps it** when its gain is three quarters of the deck's champion's or more
   by two standard errors; **does not** at half of it or less by two; otherwise not told
   apart.

Told beside them: both at 960 updates, as many as a deck's own champion played; each
deck's gain; the gain of the decks held out, which their cluster's champion never
played; the hours.

What follows: gains and keeps it, champions of the pool's clusters, some 16 runs instead
of 546; gains and does not keep it, longer runs or smaller clusters; does not gain,
champions deck by deck or another route.

Run on the CUDA machine from 00:51 on 2026-11-18, both champions at once through MPS. The
champion of cluster 1 ended its 1,920 updates; that of cluster 2 was stopped by the
card's memory five times beside it, from 02:53 to 07:08, at 1,737 updates, and its tries
ran out. Taken up again at 10:16 with one run at a time: cluster 2's champion goes on
alone from its last checkpoint, then the measure and the report. Neither champion's
duels change; only cluster 2's seconds an update are not all of the two at once.

**Current next step:** cluster 2's champion alone to its end, then the measure and the
report, on the CUDA machine; [Champions distilled on-policy](2026-11-17-champions-distilled.md)
is queued after them.

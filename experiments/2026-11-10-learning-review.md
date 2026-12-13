# Two measurements of a review of the learning

**Status:** COMPLETED (recorded on 2026-11-10; given a record of its own on 2026-11-17)

**Proposed:** 2026-11-09

**Activated:** 2026-11-09, beside [The expanded pool](2026-11-02-expanded-pool.md),
whose record held it until 2026-11-17, on the development machine. **The critic's two
readings were fixed before its fit.**

**Last updated:** 2026-12-13, where its code is kept (moved here word for word on
2026-11-17 from the expanded pool's record, which held it until then)

## Beside the batches: two measurements of a review of the learning (recorded on 2026-11-10)

A review of what could improve the learning, made on 2026-11-09 beside batch five,
measured two things on the development machine. Neither trains anything. Their code was
not committed then: it is kept in the history as two patches, added by 956226eb and taken
out of the tree by the commit after it, `measures.patch` on 88155c63 and
`ygo-policies.patch` on the policies at 5a0cc20b (how to apply them, in 956226eb's
message).

- **What a seat has seen and is not shown.** Over all71's four held updates (264,111
  decisions), a seat is not shown a card it has seen at 23.2% ± 0.7% of its decisions:
  - at 18.0% a card in the other player's hand, 0.25 of its 2.43 unseen hand cards at
    a decision;
  - at 7.0% a card face-down on the field;
  - at none in the first turn and at 27.9% from the eleventh.

  The count is an upper bound: every card seen counts, whether or not a person could
  still tell which it is. What showing them would be worth is not measured. The count
  needs a mark kept on each card through the policies' projection, a patch of that
  repository's which is not taken.
- **An attending reader for the critic that sees the hidden cards**
  ([Privileged critic](2026-10-22-privileged-critic.md)): two readings, fixed before
  the fit, of a critic whose cards attend to each other, hands and face-down cards
  among them, against the policy's head. Fitted warm on the same games, 200 updates
  from all71's last checkpoint, read on 2,080 held duels. Neither is met.
  - Over every held decision the head explains 0.404 of a result, the attending
    critic 0.002 ± 0.005 more (the mark: 0.10 more by two standard errors), and the
    critic of that record fitted again 0.012 ± 0.006 more. At 400 updates the same:
    0.004 ± 0.009 and 0.011 ± 0.009.
  - Ranking two answers played on from one position (2,000 decisions, four pairs
    each), the head follows their worth at 0.163 ± 0.035 and the attending critic at
    0.189 ± 0.036: 0.026 ± 0.013 more, where the mark was twice the head's.

  Nothing follows for the CUDA machine.

## Closed (2026-11-17)

A seat is not shown a card it has seen at 23.2% ± 0.7% of its decisions, an upper bound, and what showing them would be worth was not measured. An attending reader for the critic that sees the hidden cards explains no more of a result than the head (+0.002 ± 0.005) and ranks two answers no better by the mark (+0.026 ± 0.013): neither reading is met. Nothing followed for the CUDA machine. Closed on 2026-11-17, when the experiments made beside the expanded pool were given records of their own.

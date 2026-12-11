# Where batch seven's sureness was made: its line at the same decisions

**Status:** COMPLETED

**Proposed:** 2026-12-11, after [batch seven's sureness](2026-12-11-batch-seven-sureness.md)
was read: its sureness reaches cards it never saw, so where it came from bears on any training
that starts from it or from a copy. Agreed the same day as a question of timing. Either the
copies made batch seven's next-to-nothing answers so unlikely, by imitating deterministic
answers, or PPO did. The stage at which the sureness appears tells which. Also agreed that
day: the pilots play the decisions.

**Last updated:** 2026-12-11 (read; no copy of the pilots to start from, agreed after it)

The question: at which stage of batch seven's line did its answers become near-certain, the
copies of deterministic first choices or PPO?

## The line

1. Each deck's pilot: a set of rules, the same answer in the same position.
2. Each deck's copy of its pilot: 240 updates of 520 duels, some 125,000 duels, imitating the
   pilot's answers ([the champions](../models/champions.md)).
3. Each deck's champion: 720 updates of PPO from its copy.
4. The seventy-one's copy, from scratch: 11,360 updates imitating the champions' recorded
   first choices ([2026-10-28](2026-10-28-seventy-one-champions.md)).
5. PPO from that copy, 21,760 updates. The mean of its last checkpoints is
   `seventy-one-champions`.
6. The expanded pool's batches, each from the one before
   ([2026-11-02](2026-11-02-expanded-pool.md)):
   - `distilled`, then batches two to six (`pooled`);
   - PPO over hundreds of new decks, the old decks held to the batch's start.
7. Batch seven: 3,840 updates from `pooled`.

## Design

- **The games**: 67 of the 71 decks, each against itself and the thirteen decks a champion
  trained against, one game from each seat, 1,856 games. The deck's seat is watched.
  - The four left out are Blackwing, Cyber, Infernity and Lightsworn. Their champions were
    made in earlier runs, which keep no copy beside them.
  - A decision with one answer is taken. The zone a card goes to is the pilot's, as in
    training.
- **Two sets of decisions** from those games:
  - *The pilots' set*: the pilots on both seats, 134,940 decisions.
  - *Batch seven's set*: batch seven on the watched seat by its first choices, against the
    other deck's pilot, 152,174 decisions. The pilots' decisions lie nearest the copies' own
    games, and this set checks that they do not make the later networks look less sure.
- **The networks**, each shown every decision of a set:
  - each deck's pilot copy and champion, on that deck's decisions only;
  - the seventy-one's copy after 142, 284, 710, 1,420, 2,840, 5,680 and 11,360 updates;
  - its PPO after 160, 2,080, 5,680, 10,720, 16,000 and 21,760 updates, and
    `seventy-one-champions`;
  - the batches' means, `distilled` at 9,000 and batches two to six;
  - batch seven at 3,840.
- **Read**: each answer's probability, to 0.01 of a power of ten.
  - The share of decisions whose likeliest answer has 99.9% or more.
  - Of the other answers, the share under 0.1%, and the share under one in a million.
  - The answer given (the pilot's or batch seven's): how often it is under 1%, and how often
    it is the likeliest.
  - Errors come from resampling the 67 decks. A step between two networks is read on the
    same draws.
- **Beside**: the trainer's logs, the policy's mean entropy on each stage's own games.
- **Files**:
  - Scripts and output in `analysis/lineage-sureness/`: `scripts/lineage_score.py`,
    `scripts/read_lineage.py`, `report-pilots.txt` and `report-batch-seven.txt`.
  - The checkpoints, copied without their optimizers, in `runs/lineage/`.

## Results (read on 2026-12-11)

Every decision, the pilots' set with batch seven's in brackets:

| Network | Likeliest 99.9% or more | Others under 0.1% | Others under one in a million |
| --- | --- | --- | --- |
| Pilot copies | 69.9% (63.3%) | 81.8% (79.9%) | 53.3% (51.0%) |
| Champions | 62.5% (62.0%) | 75.7% (76.7%) | 45.4% (46.1%) |
| Seventy-one's copy, 142 | 37.4% (38.4%) | 51.0% (53.5%) | 5.6% (6.2%) |
| 1,420 | 51.5% (52.2%) | 66.6% (68.7%) | 22.5% (24.4%) |
| 11,360 | 59.5% (59.1%) | 74.4% (75.7%) | 36.1% (37.7%) |
| Its PPO, 160 | 60.6% (60.9%) | 75.9% (77.6%) | 43.4% (45.2%) |
| 21,760 | 53.7% (56.5%) | 67.6% (69.6%) | 41.6% (42.6%) |
| `seventy-one-champions` | 54.6% (57.6%) | 68.0% (70.4%) | 41.8% (43.4%) |
| Batch seven | 39.7% (42.3%) | 53.9% (55.8%) | 18.5% (18.8%) |

- **The copies made it.**
  - The pilot copies, 240 updates of a deterministic teacher, are the surest networks of the
    line.
  - The seventy-one's copy, from scratch, grew surer throughout its training.
- **It kept growing after the copy had stopped learning to choose.**
  - From 1,420 updates to 11,360, the copy picked the pilot's answer no more often (84.2%,
    84.4%), nor batch seven's (86.0%, 86.1%).
  - Over the same updates its sureness rose:
    - decisions at 99.9% or more, +8.0 ± 0.4 points (+7.0 ± 0.4);
    - other answers under one in a million, +13.7 ± 0.5 (+13.3 ± 0.5).
  - The trainer's imitation loss fell from 0.718 to 0.158 in the first 1,420 updates. It was
    about 0.13 from 2,840 on.
- **PPO softened moderate sureness and kept the deepest.**

  | From the copy's end to PPO's end | Points |
  | --- | --- |
  | Likeliest at 99.9% or more | −5.8 ± 1.2 (−2.7 ± 1.1) |
  | Others under 0.1% | −6.8 ± 1.0 (−6.1 ± 0.9) |
  | Others under one in a million | +5.5 ± 1.3 (+4.8 ± 1.3) |

  - The rise under one in a million came in PPO's first 160 updates: +7.3, +7.5. After them
    the share fell back a little.
  - By the question's kind:
    - At chain windows, where the question is whether to activate, the share under one in a
      million nearly doubled: 28.9% to 53.7% (32.8% to 58.4%), most of it by 5,680 updates.
    - In the Main Phase it ended level: 39.9% to 41.6%.
    - In the Battle Phase it ended lower: 37.6% to 24.4%.
  - The logs agree on the mean. The policy's entropy on its own games rose under PPO at
    every stage:
    - the champions, 0.144 to 0.156;
    - the seventy-one, 0.174 to 0.211;
    - across the batches, 0.243 to 0.310.
- **The batches loosened it most.**
  - From `seventy-one-champions` to batch seven, every batch was a step:
    - decisions at 99.9% or more, −14.9 ± 0.4 points (−15.4 ± 0.7);
    - other answers under one in a million, −23.3 ± 0.7 (−24.6 ± 0.7).
  - Batch seven is about as sure as the seventy-one's copy was after a few hundred updates,
    and less sure than any later network of its line.
- **The champions' PPO also loosened their pilot copies**:
  - at 99.9% or more, −7.4 ± 1.5 (−1.4 ± 1.3);
  - under one in a million, −7.9 ± 1.6 (−4.8 ± 1.6).
- **The two sets agree throughout.** Batch seven is no surer at its own decisions than at
  the pilots'.

## Conclusion

The answers batch seven gives next to nothing were made improbable by imitation: copies of
deterministic first choices. The longer a copy trained past the point where it stopped
learning to choose, the more improbable they became. PPO did not make them. On the decks it
trained, it softened moderate sureness and left the deepest where it was, deepening it at
chain windows. Spread over hundreds of new decks, PPO loosened the sureness most. This
measures where the sureness was made, not what it costs.

Agreed on 2026-12-11, after the reading:
- No copy of the pilots to start from. At today's speed the time it saves does not pay for
  the sureness it leaves.
- Gen 3 starts from nothing, not from gen 2, whose networks carry this sureness. Gen 2 stays
  what the run from nothing is read against.
- Imitation stays for distillation. There a student learns its teachers' probabilities
  (`_teacher_cross_entropy` in `ygo_training/optimization.py`), which draws it to their
  sureness and not past it. Both copies of this line imitated first choices.

Next step: the run from nothing, with no copy
([its record](2026-12-11-from-nothing-tournament-lists.md)).
- Its network search reading tells whether PPO alone makes sureness that costs, chain
  windows first.
- Its duels to each mark, beside what gen 1 took, tell whether a start without a copy
  learns faster: an answer that is never sampled is never explored.

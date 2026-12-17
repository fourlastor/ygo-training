# One world, one transaction: a gate for every answer's value

**Status:** COMPLETED

**Proposed:** 2026-12-17, from a consultation held outside the repository on an update to take the
place of the search's labels: at a decision, each answer offered played on in a copy of the duel,
the value read there taken as that answer's advantage, every answer's at once in place of the one
drawn. Agreed the same day with this gate, its readings fixed before it was built.

**Last updated:** 2026-12-17 (read: it stops there; COMPLETED); 2026-12-17 (designed and built;
readings fixed before it ran)

The question: does the value of each answer, played on in the duel's own world to the seat's next
transaction and read there, rank the answers usefully enough that an update from it would carry
what the search finds? If it does not, the update is not built.

## The update it gates (not built)

- At a decision, each answer played on from a copy of the duel in its own world (the hidden cards
  as they are, nothing dealt again), both seats drawing their answers with the same draws for
  every answer, and the seat's value read where the answer's transaction is over. Each value is one
  sample of what the answer leads to, as a duel played is one; the update averages the advantages
  over duels. The best answer of each world is never imitated: that would learn how often an answer
  is best in some world, not what it is worth where the seat cannot tell the worlds apart.
- Two corrections to the update as proposed, agreed the same day:
  - **The push of a rare answer.** Weighted as a policy gradient weighs, an answer's push its
    chance times its advantage, every answer's advantage at once is the mean of the sampled
    update: less noise, the same direction. An answer at 0.1% gets 0.1% of the push whether drawn
    or not, and PPO's clip (0.2) holds a drawn rare answer to 1.2 times its chance an update. To
    move an answer the network almost never plays the push is not weighted by its chance: a logit
    moved by its advantage (NeuRD), or a target of the chances times the exponential of the
    clipped advantage, fitted by KL (Muesli). The clip keeps one world from turning an answer.
  - **Where the value is read.** With one world and one step the value head judges alone. The
    credit offline ([2026-10-23](2026-10-23-credit-offline.md)) read `all71`'s head at the seat's
    next decision after each answer, in the duel's own world: it followed what the answers were
    worth at 0.16 ± 0.03, at 0.01 ± 0.06 where the policy hesitated. The value screen
    ([2026-12-12](2026-12-12-value-screen.md)) read a turn or two on over the search's worlds and
    found 0.90 to 1.37 of the search's lead. The value is read at the end of the answer's
    transaction, the trainer's own unit (`Trail::asked`: a command or a chain window opens a
    transaction, and what it leads to stays in it until the other seat answers): the first
    decision of the seat's next transaction. There the trainer's value head is taught
    (`values[root_positions]` in `ygo_training/ppo.py`) and read for the credit
    (`transaction_roots`), and nowhere else: a value read within a transaction, at the selection
    of a target after an attack, is the head's output where it was never taught.

## The gate

- **The decisions.** The four searches of [past selves at their first choice](2026-12-15-past-selves-first-choice.md):
  the entropy arm and `entropy-first`, at 2,000 and 8,000 updates, on `quickdraw-plant`'s 514
  deals against batch seven held, by the agreed screen. Each searched duel is played again from
  its deal by its recorded answers, both seats', to the decision. The decisions a screened search
  leaves are those its screen chose by the value two turns on over its worlds: the gate reads what
  one world and one transaction lose of them, not whether the head sees a lead no screen would.
- **The pairs.**
  - A hit: at every decision the search left whose answer was judged in fresh worlds, the
    search's answer and the first choice; a hit where the search's answer is read above.
  - A false alarm: at every decision it kept where its screen read an answer 10 points or more
    behind the first choice (the mean of the two answers' values at its horizon, over the worlds
    both were played in), one such answer drawn and the first choice; an alarm where that answer
    is read above.
  - A tie counts half.
- **The play.** Each answer of a pair given in the duel's own world, and the duel played on with
  both seats drawing from their networks' chances, the same draws for both answers. The seat's
  value, (v + 1) / 2 as the search reads it, is read at four points: its next decision; the first
  decision of its next transaction (the reading's point); the first decision of another of its
  transactions with no chain open; and its first decision a turn on. Where the duel ends first,
  its result is read instead.
- **The tool.** `analysis/gen-3/from-nothing/dials/one_world_gate.py` (`play`, `report`), on the
  development machine's processor. Tried on 24 pairs of the entropy arm's search at 8,000: none
  failed, the first choice asked again at the decision the search's at all 24, in 2 seconds.

## Readings (fixed on 2026-12-17, before it ran)

At the first decision of the seat's next transaction: on the large mistakes (decisions left, the
search's answer judged 10 points or more ahead in fresh worlds; 1,515 in the four searches) the
share of hits H, and on the decisions kept the share of false alarms F.

1. **Ranks usefully:** H two thirds or more, and H − F above zero by three standard errors. The
   update is designed.
2. **Stops there:** H 55% or less, or H no more than F. The update is not built.
3. Otherwise **weak**, and decided then.

Told beside, without a mark: the other three points; the decisions by kind and by the first
choice's sureness (0.999 or more); each search; the one world's lead in points against the judged
lead; how far each point is played on, and how often a chain is open at the transaction's point.

## Read on 2026-12-17

On the development machine's processor, the four searches at once
(`analysis/gen-3/from-nothing/dials/one-world-gate/`, `report.txt`): 45,578 pairs in some 19
minutes, none failed, the first choice asked again at the decision the search's at 45,577 of them.

**It stops there.** At the first decision of the seat's next transaction the search's answer is
read above the first choice at 46.1% ± 1.3 of the 1,515 large mistakes, under a coin's half; an
answer the screen read 10 points or more behind is read above it at 14.9% ± 0.2 of the 39,371
decisions kept (H − F +31.3 ± 1.3 points). There the one world's lead of the search's answer is
−0.03 ± 0.28 points a large mistake, against +23.3 judged in fresh worlds. The update is not built.

Told beside, without a mark:

- **Each search alike**, 44.6% to 47.9%; the leads judged 20 points or more alike, 47.4% ± 2.0 of
  652.
- **By kind at the transaction's point.** The Main Phase's commands 42.3% ± 1.5 (1,074), the chain
  windows 53.0% ± 2.5 (389), the Battle Phase's 77.3% ± 6.3 (44); where the first choice was at
  0.999 or more, 40.2% ± 5.1 (92).
- **The other points.**
  - At the seat's next decision 47.3%, its false alarms 31.7%, twice the transaction's: a value
    read within a transaction, where the head is not taught, errs both ways.
  - With no chain open 48.4%; a chain was open at 17.0% of the transaction's points.
  - A turn on 71.2% ± 1.2, false alarms 15.1% ± 0.2. The one world's lead there keeps 0.40 of the
    judged lead (+9.35 ± 0.51 points), and follows the judged leads of the 6,207 decisions left at
    a correlation of 0.21. Each kind is at 67% to 73% there, the first choice at 0.999 or more at
    65.8% ± 4.9.
  - The decisions left were chosen by the screen's value two turns on over the search's worlds,
    so the value a turn on reading them as the search does is in part the screen's own choice.
- **How far each point is played on.** The transaction's point a median of 2 decisions (a mean of
  2.8), a turn on a median of 12 (14.6); the duel ended before every point was read in 4.3% of the
  branches.

## Conclusion

Stops there. The value where an answer's transaction is over does not see what the search finds:
no better than a coin at the large mistakes, a lead of nothing in points, the Main Phase's
commands under a coin. It sees what loses (false alarms at 15%). Between the transaction's end and
a turn on, the value comes to read the search's answers as the search does (0.71 of the large
mistakes, 0.40 of the lead): about a turn is what the head needs played out before it judges an
answer. An update from every answer's value played a turn on would be another design, some five
times the plays of one by the transaction (a median of 12 decisions an answer against 2), its gate
on decisions a search found by its results rather than by the head; whether to design it is not
decided. For the same reason a screen of the search read where the candidate's transaction ends
would likely not screen: the lead it would read there is nothing on average, in any number of
worlds.

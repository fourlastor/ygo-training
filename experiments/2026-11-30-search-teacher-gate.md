# The search as a teacher: its gate

**Status:** COMPLETED

**Proposed:** 2026-11-30, as the next step that
[A search with the network as its judge](2026-11-29-network-search.md) set for a teacher, its
rules having found one worth its next gate. Both next steps were taken up that day, and this
design was agreed that day, before it ran.

**Last updated:** 2026-11-30 (read the same day: not a teacher; closed)

The question: does a champion fitted to the search's answers in half the games give them at
the decisions of the other half? That is, do the search's answers teach something beyond the
positions they were found at?

## Why

- One look ahead, with the network playing on in worlds dealt again, finds about nine points a
  game of better play for `game-0104`'s champion. It finds as much at 15,360 updates as at 960,
  and longer training does not find it. Four fifths of the gain lies behind answers the network
  gives under 5%.
- A teacher would hand those answers to training. Its labels are dear: about 2,600 to 2,900
  games played on for each game searched, so 514 searched games cost about three times a
  champion's whole training. They are also noisy: the worlds that chose an answer flattered it
  four to five times, against fresh worlds.
- [Imitating the search](2026-10-05-search-imitation.md), with the policies' search and up to
  7,680 searched games, gave the search's answer at 9% of its departures in games it had not
  seen, 15% of those it decided most firmly, and no more wins than its control.
- The labels this gate needs exist already: every decision the network search searched, at
  both lengths.

## Design

- **The labels.** The searched decisions of both arms (`analysis/network-search/960.json`,
  `15360.json`). At each, the answer the search took, kept or left, and the network's first
  choice.
  - What each decision showed the network is found again by playing each searched game anew:
    both networks at their first choice, the search's answers at its decisions, in order.
  - Each decision is checked against the record: its first choice and its number of answers.
    A game that departs from the record is left out and counted.
- **The halves.** The 514 games are split by the parity of their place in the suite: the even
  half is fitted, the odd half is held out. There is one game a deck, so the halves hold
  different opponents.
- **The fit.** Each champion is fitted to its own arm's labels: the 960 to the 960's, the
  15,360 to the 15,360's.
  - The fit covers every searched decision of the even half, the answer taken as its target,
    with cross-entropy on the policy alone.
  - It starts from the mean checkpoint the search used, with Adam at the recipe's rate of 1e-4
    and minibatches of 256 decisions.
  - It stops at the first epoch where 90% of the even half's left decisions have the search's
    answer as their first choice, or after 200 epochs.
  - Copies of one card where they lie alike count as one answer, as the search counts them.
- **Read on the odd half.**
  - H: of the decisions where the search left the first choice, the share where the fitted
    champion's first choice is the search's answer. The unfitted champion gives it at none.
  - C: of those same decisions, the share where its first choice is some other answer.
  - D: of the decisions where the search kept the first choice, the share where the fitted
    champion's first choice is no longer that answer.
- **Played, beside.** Each fitted champion plays its deck's suite against batch seven at its
  first choice, on the deals of its measure: 16 games against each of the 514 decks met, 64
  against each of the 32 held out. It is set beside the unfitted champion on the same deals,
  paired by opponent, and read for the odd half's decks apart.

## What is told (fixed before it runs)

- For each length, the fit itself: the epochs, and the shares H, C and D on the even half.
- On the odd half:
  - H, C and D, each with its standard error;
  - H by the chance the unfitted champion gave the search's answer (under 1%, 1–5%, 5–20%,
    20–50%) and by the kind of decision;
  - H where the fresh worlds judged the search's answer ahead of the first choice, and where
    they did not;
  - the probability the fitted champion gives the search's answer, beside the unfitted one's.
- Played: the fitted champion's lead over the unfitted one, against the decks met, against
  the odd half's decks and against those held out.
- The games that departed from the record.

## What it decides (fixed before it runs)

The 960's reading decides; the 15,360's is told beside it.

- **A teacher worth designing into training.** All three:
  - H is at least 10%;
  - H is over both C and D by two standard errors;
  - the fitted champion is not behind the unfitted one in play by two standard errors.

  The search's answers then carry to positions the fit never saw. How a teacher would run in
  training, and where its labels would come from, is a design of its own.
- **Not a teacher.** H is under 5%, or within two standard errors of C or of D. Fitting to the
  answers does not carry them past the positions fitted, and the teacher is not built.
- **Not decided.** Neither of these.

## Where and when

On the development machine, beside the CUDA machine's rounds; it needs no long run.
- Playing the 1,028 searched games anew, on the processor as the search did: some minutes.
- The fits, two of them: minutes.
- The suite measures: some five minutes a checkpoint on the card.

It is made by `tools/search_teacher.py` (`labels`, `fit`, `read`, `played`), whose parts are tested
apart from the machine (`tests/test_search_teacher.py`).

## Results (read on 2026-11-30)

- **The labels.** Both searches were played anew decision by decision: 31,429 searched
  decisions at 960 and 35,326 at 15,360. Every first choice and every game's end was as
  recorded, and no game departed. The halves:

  | | Even half (fitted): left / all | Odd half (held out): left / all |
  | --- | --- | --- |
  | 960 | 586 / 16,600 | 485 / 14,829 |
  | 15,360 | 686 / 18,982 | 576 / 16,344 |

- **The fits.** With the recipe's clip of the gradient's norm at 1, the fit stopped after 111
  epochs (960) and 137 (15,360). Even on the half it was fitted to, the search's answers came
  slowly: the 960 gave them at 10% of the left decisions after 20 epochs and at 32% after 50.
  At the stop the fitted half read H 90.1%, C 1.9%, D 0.1% (960), and 90.5%, 2.0%, 0.1%
  (15,360).
- **Read on the odd half,** which the fits never saw:

  | | 960 | 15,360 |
  | --- | --- | --- |
  | H | 3.9% ± 0.9 | 5.6% ± 1.0 |
  | C | 12.6% ± 1.5 | 14.4% ± 1.5 |
  | D | 10.4% ± 0.3 | 11.9% ± 0.3 |
  | H, the answer under 1% | 1.1% (359) | 1.9% (415) |
  | H, 1–5% | 6.1% (49) | 9.7% (72) |
  | H, 5–20% | 10.6% (47) | 14.8% (61) |
  | H, 20–50% | 23.3% (30) | 28.6% (28) |
  | H where the fresh worlds judged the answer ahead / not ahead | 5.3% / 2.3% | 7.5% / 3.5% |
  | The chance of the search's answer, fitted / unfitted | 5.2% / 3.3% | 5.5% / 3.2% |

  - The fitted champion gives the search's answer less often than it gives some other new
    answer (C), and less often than it leaves a first choice the search kept (D).
  - What carries is mostly where the network already half gave the answer. Under 1%, where
    four fifths of the search's gain lies, it carries at 1% to 2%.
- **Played.** The fitted champion against the unfitted one, paired by opponent on the deals of
  its measure, in points:

  | | 960 | 15,360 |
  | --- | --- | --- |
  | The decks met, each cluster alike | −2.90 ± 0.51 | −3.93 ± 0.55 |
  | The odd half's decks | −3.19 ± 0.71 | −4.42 ± 0.82 |
  | The even half's decks | −2.60 ± 0.76 | −3.72 ± 0.75 |
  | The decks held out | −3.12 ± 1.07 | −4.05 ± 1.24 |

- **What it decides,** by the rules fixed before it ran: **not a teacher.** At 960, H is
  3.9%, under 5%, and under both C and D. The 15,360 reads alike.

## Conclusion

A champion fitted to the search's answers in half its games does not give them at the other
half's decisions. The fit learns the answers it is shown only slowly and by heart. Elsewhere it
moves the network's first choice at about a tenth of the decisions where the search kept it,
and it plays some three points worse. The little that carries lies where the network already
gave the search's answer a fair chance, not behind the answers it is sure against, where the
search found most of its gain. With the labels a search of the 514 games gives, some 600 a
half, the search's answers teach nothing that reaches positions not fitted. By the rules fixed
before it ran, the teacher is not built. Like
[Imitating the search](2026-10-05-search-imitation.md), it gives the search's answers at a few
percent of unseen departures, and no more wins.

Next step: none for the teacher. The answers the network is sure against are left to
[A floor on the network's confidence](2026-11-30-confidence-floor.md), queued after the step
fork.


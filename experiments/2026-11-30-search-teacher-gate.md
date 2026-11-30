# The search as a teacher: its gate

**Status:** FUTURE

**Proposed:** 2026-11-30, as the next step that
[A search with the network as its judge](2026-11-29-network-search.md) set for a teacher, its
rules having found one worth its next gate. Both next steps were taken up that day, and this
design was agreed that day, before it ran.

**Last updated:** 2026-11-30 (proposed and agreed)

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

It is made by `tools/search_teacher.py` (`labels`, `fit`, `read`), whose parts are tested
apart from the machine.

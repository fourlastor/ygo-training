# Do a hundred rules of play over the network gain for one deck?

**Status:** COMPLETED (read on 2026-12-28; its readings were fixed in 83c48e14, before the last match)

**Proposed:** 2026-12-28. A competitive player is writing rules of play over gen 3's network, as they did
over WindBot until it won against them now and then
([2026-12-28](2026-12-28-a-strong-persons-plays.md)). What sets that apart from our pilots is how many
rules there are, some hundreds, and how good. The first of the two can be tried here without them: about a
hundred rules for one deck, each sensible by the cards, written quickly and measured together.

## Question

Over the recipe's network at 32,000 updates (`gen-3-preview-2`), do about a hundred rules for Blackwings,
written from the cards' texts, the deck's common knowledge and the searched games, win more together than
the network alone? And which kinds of rule pay?

## Protocol

- **The player.** The rules layer of 67339fda (`docs/rules.md`): at each decision of its seat the rules of a
  file are asked in order, the first that answers decides, and where none does the network's first choice
  stands. A rule sees what the seat sees. Three files were measured: of 90 rules and of 79
  (`rules/blackwing-first.py` and `rules/blackwing-second.py`, which lie in ade1d8f6 and were taken out
  after it) and `rules/blackwing.py` (65, the last match's).
- **A match.** `python -m ygo_training rules`, the tournament list `tl-00156` against ten lists in turn
  (`tl-00156`, `tl-00151`, `tl-00003`, `tl-00002`, `tl-00118`, `tl-00270`, `tl-18138`, `tl-00154`,
  `tl-00009`, `tl-00103`: Blackwings, X-Sabers, Plants, Six Samurai, Gladiator Beasts, Infernity, Agents,
  Lightsworn, Gravekeepers, Machina Gadgets), 2,000 duels a seed, each deal from both seats, the network at
  its first choice in both; then the same deals without the rules. The error is over the deals.
- **Each rule's count.** The tool counted a rule's duels wherever it changed a choice. With many rules
  that count misleads: a rule that speaks late speaks where the rules before it have brought the game,
  which the game without them never saw (over three matches of the 90 rules the counts summed to 71 duels
  won more, the matches to 32 fewer). In this branch the tool also counts each rule only where its change
  is the duel's first, where the two games are still one game; those counts sum to the match's result.
- **Before whole duels.** Every rule was first asked the 111,332 decisions of the 1,313 searched games of
  Blackwing lists (played by the recipe's network at 16,000 updates): where it would leave that network's
  first choice, what the search's first eight worlds say of the answer it takes. That network plays on in
  those, so a rule whose worth lies in what follows it is not valued; it is a screen, not the judge.
- **Seeds.** Rules were written, mended and dropped on seeds 100 to 800. The last match is on seeds 9000 to
  9700, never played before: 16,000 duels of `rules/blackwing.py` as it stands in this commit.
- The programs of the screen are scratch and stay out of the repository. Nothing here is from a person's
  games or notes.

## What the tuning seeds said

In points of winning chance.

| rules | seeds | duels | worth |
| --- | --- | --- | --- |
| 12 (the first, mostly from the searched games) | 100 | 2,000 | −0.4 ± 0.5 |
| 90 | 200, 300, 400 | 6,000 | −0.5 ± 0.5 |
| 79 | 200 to 800 | 14,000 | +0.2 ± 0.3 |

- In all 105 rules were written and 65 are left. Twenty-four went because the searched games spoke
  against them, by their leads or by the places read one by one (seven of those never reached a match),
  and sixteen after the 14,000 duels, by the fair count. Several of those dropped undid something the
  network does on purpose: it attacks
  with Vayu into a stronger monster to put it into the Graveyard, summons Blizzard with nothing to revive
  as a Tuner for the same turn, and holds a Normal Summon until after the Battle Phase or over the turn
  (summoning before the Battle Phase instead, where it would not: −5.4 ± 0.5 by the searches, 439 places).
- By the fair count over the 14,000 duels the rules that stood out as paying were restraint and picks:
  Bottomless Trap Hole kept from a monster one of mine beats (152 duels, 78.9% won for 61.2%), what Pot of
  Duality takes (Black Whirlwind before the summon: 33 duels, 78.8% for 27.3%; a monster where there is
  none: 103, 32.0% for 19.4%), Gale's halving aimed at what stands in the way (77, 31.2% for 15.6%),
  Mystical Space Typhoon on a set card with an empty hand (136, 77.9% for 66.9%). The plainest harm: no
  Blizzard without a revival (204 duels, 29.4% for 46.1%), Black Whirlwind fetching Gale against a wall
  (47, 19.2% for 70.2%), Icarus Attack chained where its Tribute is being lost anyway (190, 47.4% for
  55.3%). These were chosen on the same duels they are counted on: the last match says what is left of
  them.
- **The searches do not hand over rules.** Their better answers lie mostly at chain windows, a held Book
  of Moon or Icarus Attack above all (some 2.7 points a game of the 16 they find). Asked three ways, they
  name no situation: among windows where the network holds the card, no fact of the board nor pair of
  facts makes playing it ahead in both halves of the games; by name, my card against their card, no pair
  comes up often enough to be told from nothing (the best 0.1 point a game, eight places); and the
  network's second choice is behind its first in every class of decision, also where it gives it 35 to
  50%.

## Readings, fixed before the last match

Over the 16,000 duels of seeds 9000 to 9700, in points, the error over the deals.

1. **The 65 rules' worth.** *A gain* where it is ahead by two errors; *worth the while* at +2.0 or more, a
   fifth of what the search adds at play; *harm* where it is behind by two errors; else *not told apart*.
   *Expected:* +0.3 to +1.0, a gain but not worth the while: the dropping was done on duels that flatter
   it.
2. **Each rule where it is the first change**, listed with its duels; no mark. Beside it the five that
   paid most on the tuning seeds, together: Bottomless Trap Hole kept from what I beat, no attack that can
   only lose, Kalut for the last damage, Pot of Duality taking Black Whirlwind, Mystical Space Typhoon
   with an empty hand; there 100 duels won more of 14,000, 0.7 points. *Expected:* about half of that is
   left, 0.35 points.

## What the last match said

| rules | seeds | duels | with them | without | worth |
| --- | --- | --- | --- | --- | --- |
| 65 | 9000 to 9700 | 16,000 | 50.1% | 49.5% | **+0.57 ± 0.18** |

1. **A gain, not worth the while**: ahead by three errors, in every one of the eight seeds (+0.1 to
   +1.1), and under a third of the mark. As expected.
2. **The five named beforehand kept two thirds together, +0.48 points, but not one by one.** Kalut for the
   last damage (the first change of 928 duels: 99.4% won for 93.4%) and no attack that can only lose (869:
   44.8% for 39.5%) held and more; Bottomless Trap Hole kept from what I beat (164: 75.6% for 79.9%), Pot
   of Duality taking Black Whirlwind (55: 61.8% for 58.2%) and Mystical Space Typhoon with an empty hand
   (170: 48.2% for 60.0%) did not. A rule's own count is not to be trusted at some hundred duels, fair
   count or not: only sums are.

Read after the match, so no reading of it: **what gains is arithmetic of the Battle Phase.** The sixteen
rules about the damage that ends the duel, the battle that cannot be won and Kalut's 1,400 sum to +0.93
points by the fair count (the first change of 3,037 duels), and the other forty-five to −0.36 (3,122
duels). On the tuning seeds the same two kinds stood at +0.36 and −0.17, before the sixteen plainest
losers of the second kind were taken out: taking them out did not make that kind pay on fresh deals. The
network leaves a won duel unwon often enough to count: at a window where Kalut's 1,400 would end the duel
its first choice was another in 1,386 duels of 16,000, and of the 928 where that was the first change it
went on to win 93.4%. And it does on purpose much of what a rule would forbid: with
nothing opposite it sometimes holds a direct attack (the rule that takes every one: 93 duels, 29.0% won
for 54.8%), as a player does against a card that comes down on battle damage.

## The twelve rules of the Battle Phase alone

Set after the last match was read, and fixed before it is played: `rules/blackwing-battle.py`, twelve of
those sixteen (without the rule that takes every direct attack, the one that keeps a Trap from an attack
on a defender, 124 duels at 50.8% for 63.7%, and two that follow a Book of Moon no rule here plays), on
seeds 10000 to 10700, 16,000 duels. On the seeds they were chosen on they sum to +1.2 points.

3. **The twelve rules' worth**, by the marks of reading 1. *Expected:* +0.6 to +1.1, a gain; more than the
   65 gave, though the two matches are on other deals and no mark is set on that.

| rules | seeds | duels | with them | without | worth |
| --- | --- | --- | --- | --- | --- |
| 12 | 10000 to 10700 | 16,000 | 50.8% | 49.9% | **+0.94 ± 0.12** |

**A gain, not worth the while**, as expected: every seed between +0.8 and +1.1. Two rules carry it, and
both did the same in the match before, on other deals: Kalut played where its 1,400 end the duel (the
first change of 1,038 duels, 99.0% won for 93.0%; before, 928 duels, 99.4% for 93.4%), and Kalut kept where
its 1,400 do not turn the battle and the duel does not hang on it (339 duels, 41.3% for 28.0%; before, 266
duels, 45.1% for 30.4%). Together 108 duels won more of 16,000, 0.68 points of the 0.94. Of all the cards
of this deck the network errs plainly with one, and both ways: it holds it where it wins and spends it
where it changes nothing.

## What it decides

- *Worth the while*: rules written at this pace add to the network, and a set for each of the pool's main
  decks is a player to distil or to train against.
- *A gain* under that, or *not told apart*: a hundred sensible rules are not what the network lacks. Where
  it errs is not where a rule of this kind speaks, and what is asked of the competitive player's rules is
  knowledge this file does not hold: named cards of the lists they meet, and plans over turns. The rules
  that pay here are then offered as places to look, and the fair count goes to the tool.
- *Harm*: the same, and the tuning by first changes does not carry to fresh deals.

## Conclusion

A gain under the mark, twice. A hundred sensible rules are not what the network lacks: sixty-five of them
are worth half a point, a dozen of them nearly a point, and the forty-five that are not arithmetic of the
Battle Phase cost a third of a point between them. Most of what was written either says what the network
already does or forbids what it does on purpose, and the searched games name no situation for a rule to
speak in. On 2026-12-28 it was decided that rules of so small a gain are not used in training, neither
distilled nor played against. What stays of use is the count of a rule where it is a duel's first change,
now the tool's, and the two places the network errs with Kalut, as places to look.

One thing this match cannot see whichever way it falls: the opponent is the network. A rule that closes a
hole only a person provokes (an attack asked again after its target has gone, which the network goes on
with almost always) is worth nothing here and something against them.

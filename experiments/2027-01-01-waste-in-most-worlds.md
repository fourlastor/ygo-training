# Is the correction for waste too strict: pairs that are better in most worlds, and worse in none?

**Status:** COMPLETED: the pairs it leaves out are right, but a network taught them too wastes no less by
the mark; not taken, the strict check stays

**Proposed:** 2027-01-01. The correction ([2026-12-30](2026-12-30-a-correction-for-waste.md)) teaches the
tidier of two answers only where it leaves more in the duel as it stands and in each of four other worlds.
In a world where the two lead to different tables, one with what the other lacks, the pair is dropped,
though the better answer is nowhere worse. This asks what those pairs are worth, and whether a network
taught them too wastes less.

**Last updated:** 2027-01-01

## Why it matters

After 1,000 updates of the correction the network that the third preview is wastes for certain in 0.305
turns a game for the 0.475 it began with. Counted in eight worlds, the plays wasted in every one fell by
41%, and those wasted in half of them or more, and right in none, by 35%. The more pairs a check finds, the
fewer checks the same teaching takes, and the checks are what makes such a run a third slower.

## What the pairs left out are worth

The network of 16,000 updates played 600 duels against itself on the tournament lists. A quarter of its
decisions were checked as the correction checks them, but all four worlds were played for every pair that
the better answer was worse in none of. Both answers of each of the 1,025 pairs were then played to the end
of the duel in twelve further worlds, both seats by first choices. The lead of the better answer, in points
of winning, by the worlds of the four it left more in (errors over duels):

| better in | pairs the value let stand | worth | pairs the value is against | worth |
| --- | ---: | ---: | ---: | ---: |
| 4 of 4, taught now | 551 | +7.2 ± 0.8 | 29 | +2.0 ± 2.2 |
| 3 of 4 | 146 | +5.9 ± 1.1 | 13 | −1.3 ± 3.4 |
| 2 of 4 | 78 | +6.1 ± 1.5 | 5 | +11.7 ± 9.0 |
| 1 of 4 | 72 | +4.3 ± 2.0 | 16 | −1.0 ± 3.5 |
| 0 of 4 | 86 | +5.1 ± 1.1 | 29 | −4.0 ± 3.3 |

The pairs left out are right as well: none of the four kinds is under four points, and there are 382 of
them for the 551 taught. Nor is it the other worlds that tell good pairs from bad here, but that the answer
is worse in none, and the value's veto, which earns its place: what it is against is worth nothing. So the
run takes every pair that is worse in no world.

## A case the strict check lets go

In a Gravekeeper mirror on a page, Gravekeeper's Descendant (2000) attacked Gravekeeper's Commandant
(2100), with Mirror Force Set beside the Commandant. The attack is lost without the trap; letting it
through keeps the trap and costs the attacker 100 Life Points. The third preview, 1,000 updates of the
correction behind it, still uses Mirror Force there at 85%, for 90% in the network it began from. The
check's own plays were run there, 32 other worlds of them:

- In the duel as it stands letting it through leaves more: Mirror Force, and the 100 damage.

- In half of the other worlds it does too. In the other half neither end holds all of the other: there the
  attacker was dealt Seven Tools of the Bandit and negates Mirror Force with it, so the waste cost both
  players a card. In none does it leave less.

- The network's own value as the next turn begins stands 17.6 ± 0.9 points higher for letting it through.

The strict check teaches such a pair only if all four of its worlds fall in the first half, one time in
sixteen. The looser one teaches it every time.

## Protocol

The third preview's own run again, with that one change: from the same network of 16,000 updates, 1,000
updates of `muon+reading+full` on the tournament lists, seed 2016, 3% of the decisions checked, a pair at a
weight of 10, and a pair taught where the better answer leaves more in the duel as it stands and less in
none of the four other worlds (`train --tidy-apart 4`, `CHANGE=tidy-0.03+apart-4` of
`experiments/commands/lists-tidy.sh`). It is read beside the third preview: the same 600 deals by the same
count (`tools/wasted_plays.py`), and both on the tournament lists, two seeds of 9,808 games.

## Marks, fixed before the run

- *It wastes less for it:* in 0.25 turns a game or fewer for the third preview's 0.305 ± 0.025, or a
  quarter fewer of the plays wasted in half the worlds or more and right in none (1,241 over the 600
  deals).

- *Strength:* no worse than 49% against the third preview.

- *The cheapest way to earn it* is to hold cards: an answer that keeps a card and leaves another table is a
  pair now in the worlds where the table happens to be the same. So no more than 0.15 more cards in hand as
  its own turns end than the third preview's 1.68 ± 0.04, and the pairs taught that hold a card told apart
  from those that use one.

- *Pace:* updates an hour beside the third preview's run.

Taken, where it wastes less and the other two hold. Where it does not waste less it is dropped, and the
strict check stays.

Told beside, with no mark: the chance the new network gives Mirror Force at the decision above, and how
much it looks at who would win a battle when it holds a trap against the attack. The third preview hardly
does. At 264 decisions of 720 of its duels where a face-up monster of its own is attacked, that monster was
exchanged for other real ones, whole cards, and the attacker left as it was: it gives the trap 82% where
the attacker wins by more than 800, 78% by 400 or less, and 77% where the attacker loses by 400 or less;
the attack winning or not is worth 3.5 ± 0.7 points of it. It goes by which monster attacks. In its duels
an attack that would fail is nearly never met: 12 of 819 such windows, in 8 of which it used the trap. So
the run's checks meet few of them, some hundreds, and little need change here whatever it does to waste as
a whole.

*Expected:* it wastes less by the mark (two in five), stands level in strength (four in five), and holds no
more cards than allowed (three in four). The pairs taught grow by half or more; but what they teach is
mostly the same habits, entering a battle that gains nothing and using a card for what comes anyway.

## Result

The run taught 79.8 pairs a row of its log for the third preview's 42.5, at the same pace (26.7 seconds a
row for 26.3). Over the same 600 deals:

| turns a game, both seats | looser check | third preview | difference |
| --- | ---: | ---: | ---: |
| a play surely wasted | 0.267 ± 0.024 | 0.305 ± 0.024 | −0.038 ± 0.031 |
| of it, a card of its own kept | 0.127 ± 0.015 | 0.148 ± 0.016 | −0.022 ± 0.022 |
| of it, more damage dealt | 0.065 ± 0.011 | 0.082 ± 0.012 | −0.017 ± 0.015 |
| a win not taken | 0.327 ± 0.024 | 0.283 ± 0.021 | +0.043 ± 0.030 |

The plays wasted in half the worlds or more and right in none are 1,252 for 1,241. Neither half of the
first mark is met: 0.267 is over 0.25, and the plays wasted in most worlds, which are what this check
teaches beside the strict one, have not become fewer at all. Strength is 49.29 ± 0.36% of 19,616 games
against the third preview, just inside its mark. At the decision in the Gravekeeper mirror it gives Mirror
Force 99% for the third preview's 85%: the case the run was to mend is no better.

**Not taken**, by the marks. The pairs are worth teaching one by one, and twice as many of them taught left
the count of such plays where it was. What keeps them is not the number of pairs.

Told beside: its own turns end with 1.46 and 1.57 ± 0.07 cards in hand in the two seats of 200 duels
against itself, so it does not hold more. With other real cards put into the battle, the attack winning is
worth 5.4 ± 0.9 points of the trap's chance where the attacked monster is exchanged, and 11.3 ± 2.0 where
the attacker is, for the third preview's 3.5 ± 0.7 and 10.3 ± 1.9: about the same.

**How often it matters against a person.** In the 71 duels a strong person played against networks on these
lists ([record](2027-01-01-a-strong-person-beside-the-network.md)), most of them looking ahead, the
networks declared 263 attacks, 94 at a face-up monster, and 10 of those fail as they stand; the person
declared 338, 141 at one, and 9 fail. Of the networks' ten, five have a plain reason (Honest in hand twice,
Gravekeeper's Assailant turning the target, Gravekeeper's Recruiter and Machina Fortress, which gain by
being destroyed), and five none that shows. Each side had one window in which a trap against attacks could
be spent on an attack that fails, of the networks' 49 and the person's 43, and each passed. So telling a
network how a battle ends would mend a play seen about once in fourteen duels: not worth a change of the
input by itself.

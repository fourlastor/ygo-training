# Can something judge a position better than the network does?

**Status:** COMPLETED

**Proposed:** 2026-12-30

**Completed:** 2026-12-30

**Last updated:** 2026-12-30

A credit for cards in hand was earned by a shortcut ([2026-12-29](2026-12-29-a-credit-for-cards-kept.md)).
A reward for a better position needs something that tells one, and the network's value head tells what a
position is worth to the network, as it plays. Three places were looked at: what players write, what is
published, and the games already searched. No reading was fixed beforehand: this is a first look, and
nothing was trained.

## What players count

Four guides were read
([1](https://ygoprodeck.com/article/whos-the-beatdown-in-regards-to-goat-format-21860),
[2](https://ygoprodeck.com/article/goat-format-lessons-of-the-game-40945),
[3](https://ygoprodeck.com/article/card-advantage-part-two-digging-deeper-9501),
[4](https://beta.goatformat.com/articles/the-philosophy-of-greed)); two more refused, and one search found
nothing of the publisher's own. They count the cards in hand and on the field that still have a use, ask
whether the other side can deal the life points that are left in one turn, and keep the strongest answers
for late. They part on the Graveyard: one counts a card with a use there, one does not until it is used.
None gives a weight or a number to decide by.

## What is published

- **A reward that cannot be cheated on.** Paid as the change of some measure of the position, what is gained
  when it rises is given back when it falls, and the best play stays what it was, in games of several
  players too ([Lu, Schwartz and Givigi 2011](https://arxiv.org/abs/1401.3907), for games whose state is
  seen; hidden cards are not covered). Any other form may move it. The credit for cards kept was of another
  form. The price: such a reward can make learning faster, never teach another way of playing.
- **The network's own value as that measure** ([Adamczyk and others 2025](https://arxiv.org/abs/2501.00989))
  trains faster in their tests. PPO already measures an answer against the value of what follows, so little
  of it is new here.
- **Ideas read out of a network** ([Schut and others 2023](https://arxiv.org/abs/2310.16410)): the line a
  search chose is set beside the worse lines it left, and what tells them apart is kept where another
  network learns from it. Read in part, through a summary; whether the network is wrong is not tested
  there.

## What the searched games tell

In 16,980 games of gen 3's lists one seat was played by the network with the search, which wins 65.1% of
them where the network alone won 50.1% of the same deals. The first decision of each of that seat's own
turns, 94,956 of them, has the network's estimate of winning and what lies where. How much of the result
does each tell, on games left out of the fit?

| | of the result told | beside its estimate |
| --- | --- | --- |
| the network's estimate | **32.3%** | |
| 18 counts of cards, best ATK, life points, turn | 24.0% | −8.3 ± 0.3 |
| the same and every pair of them | 25.1% | −7.3 ± 0.4 |
| its estimate and the counts | 32.5% | **+0.18 ± 0.07** |
| its estimate, the counts and their pairs | 32.1% | −0.3 ± 0.2 |
| its estimate and the 192 numbers it holds inside | 32.3% | −0.1 ± 0.2 |

**No count of what lies on the table judges better than the network, or adds more than a sliver to it.**
What little there is has one pattern: cards. Beside its own estimate, one more card of one's own is worth
1.3 to 1.9 points, in hand or Set alike, a Spell or Trap of the other side's −2.4 ± 0.4, and an empty field
−3.3 ± 0.9; life points, ATK and Graveyards nothing that can be told. That it is too kind to the other
side's Set cards, by nearly two points each, was found before
([2026-12-26](2026-12-26-setting-every-trap.md)). An estimate with noise in it leaves such a remainder too,
so it does not show that the network thinks too little of cards.

*What it does not say.* The stronger player is the same network with a search, not another mind. Only what
lies there was counted, not which cards go together. And a judge of positions was asked, not of plays: the
large mistakes are two plays from one position, seldom told apart by the network
([2026-12-23](2026-12-23-can-the-network-tell-its-mistakes.md)).

## What it means

A reward made of counted advantage would be a worse judge than the one in place, and open to shortcuts
besides. What is worth looking for is what the better play leaves behind at the end of the turn that the
network's own does not, over the large mistakes the search has found: pairs of lines from one position, as
in the third paper.

Read again with `analysis/gen-3/judging-states/beyond_value.py`, half a minute (git-ignored).

## What a better play leaves at the end of the turn

The other way round: where the search left the network's play for a better one, how does the table differ
once the turn is over? Of the older recipe's network after 16,000 updates, 22,873 commands of its own Main
and Battle Phases were changed in 17,000 games, by 7.3 ± 0.2 points of the chance to win each, judged in
fresh worlds. Of 8,638 of them (every one in which the search ends the turn, and as many others, weighed
back to their true shares) both plays were played on by the network in six more worlds to the first
decision of the next turn.

| at the end of the turn | after the network's play | after the better play |
| --- | --- | --- |
| cards in its hand | 1.98 | +0.16 ± 0.01 |
| its Spells and Traps | 1.52 | −0.08 ± 0.01 |
| its monsters | 1.58 | +0.05 ± 0.01 |
| the other side's cards | 5.34 | −0.14 ± 0.01 |
| its lead in cards | −0.26 | +0.28 ± 0.01 |
| its own estimate of winning | 49.3% | +5.3 ± 0.1 |

| the better play's lead in cards | of the changes | of what they are worth |
| --- | --- | --- |
| better than after the network's | 36% | 52 ± 1% |
| the same | 50% | 32 ± 1% |
| worse | 14% | 16 ± 1% |

**No count of cards is a reward for the better play:** half of what the better plays are worth comes where
the lead in cards is the same or worse. A card more in hand is left by 26% of them and a card fewer by 16%,
and these are worth a fifth of the whole each. In the 7,255 large mistakes it is the other side that loses
cards (−0.30 ± 0.01) and life (−275 ± 13), the hand hardly differs (+0.08 ± 0.01).

**The network knows most of it by the end of its turn.** Its estimate there shows 73% of what the better
play is worth. It misjudges the play when it makes it, not the table the play leads to.

**Holding back is what it sees least.** Where the better play ends the turn, its estimate shows 52 ± 4% of
the worth, and 72 ± 3% where it Summons. A first look over the large mistakes alone had made it 9% where a
Set was better left undone, most of it from having picked them by their judged worth. *It does not see it*
had been fixed, before the second look, at half the share of a Summon or less by two errors; it is 0.72 ±
0.07 of it, so that is not said. Such plays are 19% of the changes and 9% of what all are worth.

Tools: `analysis/gen-3/judging-states/{turn_ends,turn_ends_read,turn_ends_all}.py` (git-ignored).

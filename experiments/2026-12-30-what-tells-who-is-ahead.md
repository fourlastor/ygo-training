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

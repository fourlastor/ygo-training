# Can gen 3's network be baited? A pilot that cheats, for training only

**Status:** COMPLETED (2026-12-27: not by these pilots, and not by the order of the attacks: the network tells a decoy)

**Proposed:** 2026-12-27, with the champions on hold. The aim behind it is a network that plays differently
from this lineage, which need not be a stronger one.

Every network of gens 1 to 3 learned against itself or its kin. It is eager, repeats the same large
mistakes from one generation to the next, and nobody in the family lays a bait or punishes one: where no
one leads with the weak monster, firing Mirror Force at the first attack catches everything. The search
cannot show the habit, as it plays on with the family's own network. An opponent from outside is needed,
and where it never plays a real duel it need not be fair. A hand-written pilot needs no training, and each
situation it makes was written, so it can be counted.

## The pilot

The seat of a pilot of ygo-policies, its deck's own. The cheat is of the training's environment
(`crates/ygo-env`); the public pilots and their bench stay fair. It is for training and for measures such
as this one and is never seated in a real duel.

- **Sight.** It sees the other player's hand and Set cards. It does not attack into an answer to attacks
  that lies there, nor into a trick of the hand (Honest, Kalut), and aims its removal at the Set card that
  matters.
- **Baits**, laid where the answer they are for is there:
  1. *Weak first*: against a Set answer to attacks or to Summons it commits a lesser monster, keeps its
     better ones back or in Defense, and attacks with the lesser one first.
  2. *Back row*: against a removal of Spells and Traps it Sets a lesser card, and the good ones only once
     the removal is spent.
  3. *A trick behind a weak monster*: with Honest or Kalut in its hand it leaves a weak monster in Attack
     Position to be attacked.
- **Swap.** Now and then its next draw is the answer it needs, a mass removal where the other player has
  committed, by a rule of its list inside the engine.

## Protocol

Mirrors only: Blackwings, Six Samurai, Gladiator Beasts, Agents and Gravekeepers, whose pilots were
improved on 2026-12-24, with four tournament lists of each, those holding most of the answers and tricks
named above. The network is the every-list one at 16,000 updates, at its first choice and drawing its
answers at temperature 1. Every arm plays the same deals from both seats. The rules are tuned on deals of
their own and the arms read once on others.

Arms: the *fair* pilot; *sight* without baits; *sight and baits*; *blind baits*, laid at any Set card or
hand without seeing what they are, as a fair player could; *swap* alone; and *all*.

A bait is counted by the state of the duel and not by the pilot's intent, so that the fair pilot and any
checkpoint have the same count: *offered*, the decoy committed while its answer lay ready; *taken*, the
answer spent on it, or the weak monster attacked into the trick; *punished*, what was kept back committed
after it, or the attacker lost.

## How it will be read

In points of the pilot's wins, over the five mirrors alike, errors over deals.

- **What the cheat is worth:** each arm less the fair pilot, without a mark.
- **Can it be baited?** *Yes*: *sight and baits* 3 points or more ahead of *sight*, by two errors. *No*: 1
  point or less. Between them, *perhaps*. What *sight* alone wins no fair player can answer, so it teaches
  nothing; what the baits add on top comes from the network's own habits.
- **Does it tell a decoy from the real thing?** The share of weak attacks it spends its answer on, over the
  share of strong ones: *it does not* at 0.8 or more, *it does* at 0.5 or less.
- **Is being predictable part of it?** What the baits add against the network at its first choice, less
  what they add where it draws: *yes* at 2 points or more and by two errors.
- Where the pilot cannot win half its duels with every cheat, that is told as a finding of its own.

The count of baits taken outlives this test: a number for any checkpoint, a measure of character beside
strength and large mistakes. Nothing is trained here. Training with such a pilot would be a record of its
own, from a certain point of a run on or in a small share that grows, read by the baits taken and by how
often its first choices differ from the lineage's, within a stated budget of points: a screen by strength
at 2,000 updates would throw a different character away.

Known before the cheat is built: the fair pilots win 26.8 ± 0.6% of these mirrors against the network at
its first choice and 30.0 ± 0.7% where it draws (4,000 duels each, on the deals of the tuning).

Expected: everything together some 20 points over the fair pilot, three quarters of it from sight alone;
the baits 2 points on top, *perhaps*; the network does not tell a decoy, two in three; being predictable
adds nothing to it.

## Put right after the tuning, before anything was read

Tuned on deals of their own (seeds from 920,000; 1,120 to 2,560 duels an arm, the network at its first
choice). What it changed:

- **The arms.** Holding every attack back from a Set answer, as *sight* was described above, made the pilot
  passive and weaker, and the baits would have been credited with mending that. *Sight* is therefore the
  strongest seeing pilot the tuning gave: it aims its removal at the Set card that matters, does not attack
  into a trick of the hand, nor into Mirror Force with two or more monsters of 1,500 ATK in Attack
  Position, and does not Summon into Bottomless Trap Hole or Torrential Tribute where something lesser
  would do. *Swap* gives the needed card each time the network ends a turn having committed, not now and
  then: at three times in ten it moved nothing. It exchanges two cards of the Deck inside the engine,
  without a message, rather than by a rule of the list, which the network would have been told of.
- **What is to be expected.** The cheats are worth little to these pilots: *sight* +1.2 ± 1.0 points over
  the fair pilot, *swap* some 3. They value every Set card alike, known or not, and are held back by their
  play. The baits are worth nothing over *sight*, one by one -0.1 ± 0.2 (the weak one first), -0.7 ± 0.7
  (the back row) and +0.1 ± 0.5 (one monster at a time), mostly because they are hardly ever laid:
  attacking with the least monster first added two such attacks in a hundred games.
- **What a *no* would mean.** That these pilots cannot bait it, not that it cannot be baited. The first
  mark stands and is read so.

A second test is added for the question itself, with no pilot in it.

**The same position, both ways.** Games of the every-list network against itself on the tournament lists,
both seats drawing their answers. Positions: a Battle Phase command where the attacker may attack with a
monster under 1,500 ATK and with one of 1,900 or more, and the other player has Mirror Force, Dimensional
Prison or Sakuretsu Armor Set, one position a game. From each the duel is played on in its own world with
the weak monster attacking first, and with the strong one, 32 times each way with both seats drawing. Read:

6,000 games between lists drawn from the 440 of 613 that hold one of the three answers, and the first such
position of each game: about one game in eleven has one. The strong attacker is the one of most ATK, the
weak one that of least. An answer counts as spent when one more of the three lies in its player's
Graveyard, or banished, at the attacker's next command or in a later turn. A trial of 22 positions was seen
before this was run.

- **Is the answer spent on the decoy?** The share of the weak attacks it is spent on over that of the
  strong ones, on the same positions: *it does not tell them apart* at 0.8 or more, *it does* at 0.5 or
  less, as above.
- **Does the bait pay?** The attacker's wins with the weak one first less those with the strong one first:
  *yes* at 3 points or more and by two errors, *no* at 1 or less, otherwise *perhaps*. Errors over
  positions.

Expected: the answer is spent on the decoy 0.6 times as often, as the tuning's counts have it (48% and 85%,
on positions that differ in more than the attacker), and the bait pays 2 points, *perhaps*.

## Results (2026-12-27)

**The pilots.** 48,000 duels on deals of their own (seeds from 930,000), 4,000 an arm and a way of
answering, errors over deals.

| Arm | First choice | Drawing |
| --- | --- | --- |
| Fair | 26.7 ± 0.6% | 30.3 ± 0.7% |
| Sight | 28.6 ± 0.7% | 32.7 ± 0.7% |
| Sight and baits | 26.3 ± 0.7% | 30.2 ± 0.7% |
| Blind baits | 14.9 ± 0.5% | 18.1 ± 0.6% |
| Swap | 29.0 ± 0.7% | 33.6 ± 0.7% |
| All | 29.9 ± 0.7% | 34.5 ± 0.7% |

- *What the cheat is worth:* sight +1.9 ± 0.6 points, swap +2.3 ± 0.5 (89 draws in a hundred duels), all
  +3.2 ± 0.7; where the network draws +2.4, +3.2 and +4.2. Expected were 20.
- *Can it be baited?* **No**, by these pilots: the baits on top of sight -2.3 ± 0.5 (-2.5 ± 0.8 where it
  draws). What is held back costs them more than the bait brings. Blind baits -11.8 ± 0.7.
- *Is being predictable part of it?* No: +0.2 ± 0.9.
- With every cheat the pilots win under a third of the duels. They are held back by their play and not by
  what they know, and such a pilot is no punishing opponent to train against.

**The same position, both ways.** 589 positions of 6,000 games, 37,696 plays, errors over positions.

| Attacks first | The answer is spent on it | The attacker wins |
| --- | --- | --- |
| The weak one | 40.3 ± 1.7% | 57.3 ± 1.6% |
| The strong one | 83.4 ± 1.3% | 58.1 ± 1.6% |

- *Is the answer spent on the decoy?* **It tells them apart**: 0.48 ± 0.02 times as often as on the strong
  one, under the mark of 0.5. The smaller the decoy the less: 25% under 800 ATK, 49% from 800 to 1,200, 51%
  from 1,200 to 1,500. The pilots' duels have 0.56 and 0.53 on positions that differ in more than the
  attacker.
- *Does the bait pay?* **No**: -0.8 ± 0.6 points; -1.9 ± 0.9 with three attackers or more. Where the trap
  is spent on the decoy the attacker does win 4.8 ± 1.4 points more often than where it is not, from the
  same position, but it is not spent often enough, and an attack by the weak one gives something up.
- The network leads with a weak one itself 41% of the time.

## Conclusion

The premise was wrong in one part. The lineage does not fire its trap at the first attack whatever it is:
it holds it from a small attacker more often than not, though nobody taught it by baiting. A pilot whose
baits are the order of its attacks would teach it little, and nothing is trained with this one.

What this does not say: the bait tested both ways is the order of the attacks alone, with the strong
monster already on the field, where Mirror Force takes it too. Keeping the good monsters in the hand or in
Defense until the trap is gone, and the back row against Heavy Storm, were laid by the pilots only, whose
play is too weak to profit. Nor does it say that the network wastes no traps: it spends them on a weak
attacker two times in five.

Kept from it: the count of baits taken for any checkpoint (`Over::baited`), the two-ways test, and the
cheat itself, for training and measures only, should a stronger base for it be found.

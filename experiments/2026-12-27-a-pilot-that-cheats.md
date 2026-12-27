# Can gen 3's network be baited? A pilot that cheats, for training only

**Status:** FUTURE (design and readings fixed on 2026-12-27, before the cheat is built)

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

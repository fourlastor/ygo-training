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

// Which answer is taken once the likeliest have been played on: the trainer's own rule
// (`tools/network_search.py`, SCREEN and its stages), which its networks are measured by, with a
// higher bar for how much an answer must lead by.

export const RULE = {
  /** Every answer is played on in the first worlds, those that go on in all of them. */
  worlds: [8, 32],
  /** How many answers go on beside the network's own: the best so far, of those ahead of it. */
  kept: 2,
  /** Another answer is taken where it leads by this many standard errors... */
  errors: 3.09,
  /**
   * ...and by this much: 0.1 of a value from -1 to 1, five points in a hundred. The trainer's
   * searches ask for two; of their 32,132 changes, those that lead by less than five are 26% and
   * bring 4% of the gain, and a quarter of them are worse than the network's own answer.
   */
  lead: 0.1,
  /**
   * Where none leads so, an answer that wastes less: one that leaves the network's own table and
   * more as the turn ends (a card kept, damage dealt, the duel won), in every world. How many such
   * answers go on after the first worlds, the best first; with 0 the turn's end is not looked at.
   */
  tidy: 2,
  /**
   * ...unless it turned out worse by this many standard errors: a table does not tell a card that
   * is wanted in the Graveyard, nor a hand that is better empty.
   */
  behind: 2,
};

/** RULE with what `other` gives in place of its own: the rule a network looks ahead by. */
export function ruled(other = {}) {
  const unknown = Object.keys(other).filter((name) => !(name in RULE));
  if (unknown.length) throw new Error(`the rule has no ${unknown.join(", ")}`);
  const given = Object.fromEntries(Object.entries(other).filter(([, value]) => value !== undefined));
  const rule = { ...RULE, ...given };
  const [few, all] = rule.worlds;
  const count = (value, least) => Number.isInteger(value) && value >= least;
  if (!count(few, 1) || !count(all, few) || !count(rule.kept, 1)) throw new Error("the rule's worlds or answers kept are not counts");
  if (!count(rule.tidy, 0)) throw new Error("the rule's tidy answers are not a count");
  if (![rule.errors, rule.lead, rule.behind].every((number) => number >= 0)) throw new Error("the rule's errors, lead or behind is not a number from 0");
  return rule;
}

const played = (value) => value !== null && value !== undefined;
const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;

/** The mean of `one` less `other` over the worlds both were played in, and its standard error. */
export function paired(one, other) {
  const gaps = one.flatMap((value, world) => (played(value) && played(other[world]) ? [value - other[world]] : []));
  if (gaps.length < 2) return { lead: gaps[0] ?? 0, error: Infinity, worlds: gaps.length };
  const lead = mean(gaps);
  const spread = gaps.reduce((sum, gap) => sum + (gap - lead) ** 2, 0) / (gaps.length - 1);
  return { lead, error: Math.sqrt(spread / gaps.length), worlds: gaps.length };
}

/** The answers that go on after the first worlds: `first` and the best ahead of it, or none. */
export function goingOn(results, first, kept = RULE.kept) {
  const base = results.get(first).filter(played);
  if (!base.length) return [];
  const ahead = [...results]
    .filter(([answer, values]) => answer !== first && values.some(played))
    .map(([answer, values]) => [answer, mean(values.filter(played))])
    .filter(([, value]) => value > mean(base))
    .sort(([one, a], [other, b]) => b - a || one - other)
    .slice(0, kept);
  return ahead.length ? [first, ...ahead.map(([answer]) => answer)] : [];
}

/** The answer taken: `first`, unless another leads it by the rule; of those, the one that leads most. */
export function taken(results, first, rule = RULE) {
  let best = { index: first, lead: 0, error: 0, worlds: 0 };
  for (const [answer, values] of results) {
    if (answer === first) continue;
    const told = paired(values, results.get(first));
    if (told.lead >= rule.errors * told.error && told.lead >= rule.lead && told.lead > best.lead) {
      best = { index: answer, ...told };
    }
  }
  return best;
}

/** The answers that left more than `first` as the turn ended in every world, the best first. */
export function tidier(results, stands, first) {
  const values = (answer) => results.get(answer).filter(played);
  return [...stands]
    .filter(([answer, told]) => answer !== first && told.length && told.every((one) => one === "better") && values(answer).length)
    .map(([answer]) => [answer, mean(values(answer))])
    .sort(([one, a], [other, b]) => b - a || one - other)
    .map(([answer]) => answer);
}

/**
 * Look ahead from a decision. `play(answer, world)` tells how a play turned out, `{ value, end }`:
 * how the seat stands, null where the world cannot be played, and how the turn ended. Undefined
 * where the time was up before it began. `stand(ends, to)` tells how each of the turn's ends stands
 * to the one in its place. Cut short in the first worlds it keeps to the network's own answer;
 * later it judges by the worlds it has.
 */
export async function lookAhead({ first, answers }, play, rule = RULE, stand = undefined) {
  const kept = { index: first, lead: 0, error: 0, worlds: 0, tidy: false };
  if (answers.length < 2) return kept;
  const [few, all] = rule.worlds;
  const results = new Map(answers.map((answer) => [answer, []]));
  const ends = new Map(answers.map((answer) => [answer, []]));
  const stage = async (going, from, to) => {
    const plays = [];
    for (let world = from; world < to; world++) {
      for (const answer of going) {
        plays.push(play(answer, world).then((told) => {
          results.get(answer)[world] = told?.value;
          ends.get(answer)[world] = told?.end;
        }));
      }
    }
    await Promise.all(plays);
  };
  await stage(answers, 0, few);
  if ([...results.values()].some((values) => Array.from(values).includes(undefined))) return kept;
  // Which of `them` left more than the network's own in every world both were played in.
  const more = async (them) => {
    if (!rule.tidy || !stand || !them.length) return [];
    const own = Array.from(ends.get(first));
    const both = (answer) => own.flatMap((end, world) => (end && ends.get(answer)[world] ? [world] : []));
    const pairs = them.flatMap((answer) => both(answer).map((world) => [answer, world]));
    const told = await stand(pairs.map(([answer, world]) => ends.get(answer)[world]), pairs.map(([, world]) => own[world]));
    if (!told) return [];
    const stands = new Map(them.map((answer) => [answer, told.filter((_, at) => pairs[at][0] === answer)]));
    return tidier(new Map(them.map((answer) => [answer, Array.from(results.get(answer))])), stands, first);
  };
  const others = answers.filter((answer) => answer !== first);
  const tidy = results.get(first).some(played) ? (await more(others)).slice(0, rule.tidy) : [];
  const ahead = goingOn(results, first, rule.kept);
  const going = [...new Set([first, ...ahead, ...tidy])];
  if (going.length < 2) return kept;
  await stage(going, few, all);
  const best = { ...taken(new Map(going.map((answer) => [answer, Array.from(results.get(answer))])), first, rule), tidy: false };
  if (best.index !== first) return best;
  for (const answer of await more(tidy)) {
    const told = paired(Array.from(results.get(answer)), Array.from(results.get(first)));
    if (told.worlds > 1 && told.lead >= -rule.behind * told.error) return { index: answer, ...told, tidy: true };
  }
  return best;
}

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
  if (!(rule.errors >= 0) || !(rule.lead >= 0)) throw new Error("the rule's errors or lead is not a number from 0");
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

/**
 * Look ahead from a decision. `play(answer, world)` tells how a play turned out, null where the
 * world cannot be played, and undefined where the time was up before it began. Cut short in the
 * first worlds it keeps to the network's own answer; later it judges by the worlds it has.
 */
export async function lookAhead({ first, answers }, play, rule = RULE) {
  const kept = { index: first, lead: 0, error: 0, worlds: 0 };
  if (answers.length < 2) return kept;
  const [few, all] = rule.worlds;
  const results = new Map(answers.map((answer) => [answer, []]));
  const stage = async (going, from, to) => {
    const plays = [];
    for (let world = from; world < to; world++) {
      for (const answer of going) {
        const values = results.get(answer);
        plays.push(play(answer, world).then((value) => { values[world] = value; }));
      }
    }
    await Promise.all(plays);
  };
  await stage(answers, 0, few);
  if ([...results.values()].some((values) => Array.from(values).includes(undefined))) return kept;
  const going = goingOn(results, first, rule.kept);
  if (!going.length) return kept;
  await stage(going, few, all);
  return taken(new Map(going.map((answer) => [answer, Array.from(results.get(answer))])), first, rule);
}

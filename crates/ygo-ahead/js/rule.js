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
  /**
   * An answer that leads so may itself waste a card for nothing. One that leads the network's own by
   * the same bar, and leaves more than it in this share of the worlds and less in none, is taken in
   * its place unless it turned out worse by `behind`. Not in every world: what is kept changes how
   * the other player's turn goes on, and two tables may then not compare.
   */
  spared: 0.75,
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
  if (!(rule.spared > 0 && rule.spared <= 1)) throw new Error("the rule's spared is not a share of the worlds");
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

/** The answers that lead `first` by the rule, the one that leads most first. */
export function leading(results, first, rule = RULE) {
  return [...results]
    .filter(([answer]) => answer !== first)
    .map(([answer, values]) => ({ index: answer, ...paired(values, results.get(first)) }))
    .filter(({ lead, error }) => lead > 0 && lead >= rule.errors * error && lead >= rule.lead)
    .sort((one, other) => other.lead - one.lead);
}

/** The answer taken: `first`, unless another leads it by the rule; of those, the one that leads most. */
export function taken(results, first, rule = RULE) {
  return leading(results, first, rule)[0] ?? { index: first, lead: 0, error: 0, worlds: 0 };
}

/**
 * The answers that left more than `first` as the turn ended, the best first: in every world, or in
 * `share` of them and less in none.
 */
export function tidier(results, stands, first, share = 1) {
  const values = (answer) => results.get(answer).filter(played);
  const more = (told) => told.filter((one) => one === "better").length >= share * told.length;
  return [...stands]
    .filter(([answer, told]) => answer !== first && told.length && more(told) && !told.includes("worse") && values(answer).length)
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
  // Which of `them` left more than the answer `than` in `share` of the worlds both were played in.
  const more = async (them, than = first, share = 1) => {
    if (!rule.tidy || !stand || !them.length) return [];
    const own = Array.from(ends.get(than));
    const both = (answer) => own.flatMap((end, world) => (end && ends.get(answer)[world] ? [world] : []));
    const pairs = them.flatMap((answer) => both(answer).map((world) => [answer, world]));
    const told = await stand(pairs.map(([answer, world]) => ends.get(answer)[world]), pairs.map(([, world]) => own[world]));
    if (!told) return [];
    const stands = new Map(them.map((answer) => [answer, told.filter((_, at) => pairs[at][0] === answer)]));
    return tidier(new Map(them.map((answer) => [answer, Array.from(results.get(answer))])), stands, than, share);
  };
  const others = answers.filter((answer) => answer !== first);
  const tidy = results.get(first).some(played) ? (await more(others)).slice(0, rule.tidy) : [];
  const ahead = goingOn(results, first, rule.kept);
  const going = [...new Set([first, ...ahead, ...tidy])];
  if (going.length < 2) return kept;
  await stage(going, few, all);
  const judged = new Map(going.map((answer) => [answer, Array.from(results.get(answer))]));
  const notBehind = (answer, than) => {
    const told = paired(judged.get(answer), judged.get(than));
    return told.worlds > 1 && told.lead >= -rule.behind * told.error ? told : undefined;
  };
  const [best, ...rest] = leading(judged, first, rule);
  if (best) {
    const spared = (await more(rest.map(({ index }) => index), best.index, rule.spared)).find((answer) => notBehind(answer, best.index));
    if (spared === undefined) return { ...best, tidy: false };
    return { ...rest.find(({ index }) => index === spared), tidy: true };
  }
  for (const answer of await more(tidy)) {
    const told = notBehind(answer, first);
    if (told) return { index: answer, ...told, tidy: true };
  }
  return kept;
}

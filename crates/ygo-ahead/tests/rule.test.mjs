// The rule that takes an answer, on plays made up: node --test crates/ygo-ahead/tests/rule.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { goingOn, lookAhead, RULE, ruled, taken, tidier } from "../js/rule.js";

/** Plays whose results `value(answer, world)` tells, and `end` how the turn ended, and how many were made. */
const told = (value, end = () => null) => {
  const made = [];
  const play = async (answer, world) => {
    made.push([answer, world]);
    const given = value(answer, world);
    return given === undefined ? undefined : { value: given, end: end(answer, world) };
  };
  return { made, play };
};
/** Ends that are numbers: the one that is more stands better. */
const stand = async (ends, to) => ends.map((end, at) => (end === to[at] ? "same" : end > to[at] ? "better" : "worse"));
const wavering = (world) => ((world * 7) % 5) / 50;

test("an answer that is no better leaves the network's own after the first worlds", async () => {
  const { made, play } = told((answer, world) => (answer === 3 ? 0.2 : 0.1) + wavering(world));
  assert.equal((await lookAhead({ first: 3, answers: [3, 0, 5] }, play)).index, 3);
  assert.equal(made.length, 24);
});

test("the one that leads most is taken, after all the worlds", async () => {
  const lead = { 3: 0, 0: 0.3, 5: 0.5, 7: 0.1 };
  const { made, play } = told((answer, world) => lead[answer] + wavering(world + answer));
  const best = await lookAhead({ first: 3, answers: [3, 0, 5, 7] }, play);
  assert.equal(best.index, 5);
  assert.equal(best.worlds, 32);
  assert.ok(Math.abs(best.lead - 0.5) < 0.02);
  // Four answers in 8 worlds, then the first and the two best ahead of it in 24 more.
  assert.equal(made.length, 32 + 72);
});

test("a lead that is small or not sure is not taken", () => {
  const same = Array(32).fill(0);
  assert.equal(taken(new Map([[1, same], [2, same.map(() => 0.09)]]), 1).index, 1);
  assert.equal(taken(new Map([[1, same], [2, same.map((_, world) => (world % 4 ? -0.3 : 1))]]), 1).index, 1);
  assert.equal(taken(new Map([[1, same], [2, same.map(() => 0.11)]]), 1).index, 2);
});

test("a world that cannot be played counts for neither answer", () => {
  const results = new Map([[1, [0, null, 0, 0]], [2, [0.5, 0.5, null, 0.5]]]);
  assert.deepEqual(taken(results, 1), { index: 2, lead: 0.5, error: 0, worlds: 2 });
  assert.deepEqual(goingOn(results, 1), [1, 2]);
  assert.deepEqual(goingOn(new Map([[1, [null]], [2, [1]]]), 1), []);
});

test("cut short in the first worlds it keeps to the network's own answer, later it judges by what it has", async () => {
  const value = (answer, world) => (answer ? 0.6 : 0) + wavering(world);
  const early = told((answer, world) => (world < 5 ? value(answer, world) : undefined));
  assert.equal((await lookAhead({ first: 0, answers: [0, 1] }, early.play)).index, 0);
  const late = told((answer, world) => (world < 12 ? value(answer, world) : undefined));
  const best = await lookAhead({ first: 0, answers: [0, 1] }, late.play);
  assert.deepEqual([best.index, best.worlds], [1, 12]);
});

test("a rule changed in part is the module's in the rest, and nothing else is taken for one", async () => {
  assert.deepEqual(ruled(), RULE);
  assert.deepEqual(ruled({ lead: 0.04, errors: undefined }), { ...RULE, lead: 0.04 });
  const wrong = [{ leads: 0.1 }, { lead: "much" }, { lead: -1 }, { worlds: [32, 8] }, { kept: 0 }, { tidy: -1 }, { behind: "far" }, { spared: 0 }, { spared: 2 }];
  for (const one of wrong) assert.throws(() => ruled(one));
  const { play } = told((answer, world) => (answer === 0 ? 0.06 : 0) + wavering(world) / 100);
  const about = { first: 3, answers: [3, 0] };
  assert.equal((await lookAhead(about, play, ruled())).index, 3);
  assert.equal((await lookAhead(about, play, ruled({ lead: 0.04 }))).index, 0);
});

test("an answer that leaves more in every world is taken though it leads by little", async () => {
  const about = { first: 3, answers: [3, 0, 5, 7] };
  const value = (answer, world) => (answer === 0 ? 0.02 : 0) + wavering(world);
  const { made, play } = told(value, (answer, world) => (answer === 0 || (answer === 5 && world !== 20) ? 2 : 1));
  const best = await lookAhead(about, play, RULE, stand);
  assert.deepEqual([best.index, best.tidy, best.worlds], [0, true, 32]);
  // The network's own, the one ahead that is tidier too, and the other tidier one.
  assert.equal(made.length, 32 + 72);
  assert.equal((await lookAhead(about, play, ruled({ tidy: 0 }), stand)).index, 3);
  assert.equal((await lookAhead(about, play, RULE)).index, 3);
  // One world of 32 in which it leaves no more is enough to leave it.
  const once = told(() => 0, (answer, world) => (answer === 5 && world !== 20 ? 2 : 1));
  assert.deepEqual((await lookAhead(about, once.play, RULE, stand)).index, 3);
});

test("an answer that leaves more is not taken where the duel goes worse by it", async () => {
  const about = { first: 3, answers: [3, 0] };
  const end = (answer) => (answer === 0 ? 2 : 1);
  const worse = told((answer, world) => (answer === 0 ? -0.05 - wavering(world) / 10 : 0), end);
  assert.equal((await lookAhead(about, worse.play, RULE, stand)).index, 3);
  // Not surely worse, it is.
  const unsure = told((answer, world) => (answer === 0 ? (world % 2 ? 0.2 : -0.21) : 0), end);
  assert.deepEqual([(await lookAhead(about, unsure.play, RULE, stand)).index], [0]);
});

test("one that leads is taken before one that leaves more", async () => {
  const lead = { 3: 0, 0: 0, 5: 0.4 };
  const { play } = told((answer, world) => lead[answer] + wavering(world), (answer) => (answer === 0 ? 2 : 1));
  const best = await lookAhead({ first: 3, answers: [3, 0, 5] }, play, RULE, stand);
  assert.deepEqual([best.index, best.tidy], [5, false]);
});

test("of two that lead alike, the one that wastes less is taken", async () => {
  const lead = { 3: 0, 0: 0.39, 5: 0.4 };
  const about = { first: 3, answers: [3, 0, 5] };
  const value = (answer, world) => lead[answer] + wavering(answer === 5 ? world + 1 : world);
  // The one that leads most spends a card: what the other keeps does not compare in three worlds.
  const apart = async (ends, to) => ends.map((end, at) => (end.held === to[at].held ? "same" : end.world < 3 ? "apart" : end.held > to[at].held ? "better" : "worse"));
  const end = (answer, world) => ({ held: answer === 5 ? 1 : 2, world });
  const best = await lookAhead(about, told(value, end).play, RULE, apart);
  assert.deepEqual([best.index, best.tidy, best.worlds], [0, true, 32]);
  // It tells its lead over the network's own answer, as any other that is taken does.
  assert.ok(Math.abs(best.lead - 0.39) < 0.02);
  const other = async (given, rule = RULE, ends = end) => (await lookAhead(about, told(given, ends).play, rule, apart)).index;
  assert.equal(await other(value, ruled({ tidy: 0 })), 5);
  assert.equal(await other(value, ruled({ spared: 1 })), 5);
  // Not where it left less in a world, where it does surely worse, nor where it does not lead the network's own.
  assert.equal(await other(value, RULE, (answer, world) => ({ held: answer === 5 ? 1 : world === 9 ? 0 : 2, world })), 5);
  assert.equal(await other((answer, world) => (answer === 5 ? 0.6 : 0) + value(answer, world)), 5);
  assert.equal(await other((answer, world) => (answer === 0 ? (world % 2 ? 1 : -0.6) : answer === 5 ? 0.25 : 0)), 5);
});

test("the tidier ones are told the best first, and none of a world that told nothing", () => {
  const results = new Map([[1, [0.1, 0.1]], [2, [0.3, 0.3]], [4, [0.5, null]], [6, [1, 1]]]);
  const stands = new Map([[1, ["better", "better"]], [2, ["better", "better"]], [4, ["better"]], [6, ["better", "apart"]], [8, []]]);
  assert.deepEqual(tidier(results, stands, 3), [4, 2, 1]);
  const most = new Map([[1, ["better", "apart", "better", "better"]], [2, ["better", "worse", "better", "better"]], [4, ["better", "apart"]]]);
  assert.deepEqual(tidier(results, most, 3, 0.75), [1]);
});

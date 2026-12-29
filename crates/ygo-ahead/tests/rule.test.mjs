// The rule that takes an answer, on plays made up: node --test crates/ygo-ahead/tests/rule.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { CHEATING, goingOn, lookAhead, taken } from "../js/rule.js";

/** Plays whose results `value(answer, world)` tells, and how many were made. */
const told = (value) => {
  const made = [];
  return { made, play: async (answer, world) => { made.push([answer, world]); return value(answer, world); } };
};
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
  assert.equal(taken(new Map([[1, same], [2, same.map(() => 0.03)]]), 1).index, 1);
  assert.equal(taken(new Map([[1, same], [2, same.map((_, world) => (world % 4 ? -0.3 : 1))]]), 1).index, 1);
  assert.equal(taken(new Map([[1, same], [2, same.map(() => 0.05)]]), 1).index, 2);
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

test("with the true cards an answer that chance does not touch is played twice", async () => {
  const { made, play } = told((answer) => (answer ? 0.5 : 0));
  assert.equal((await lookAhead({ first: 0, answers: [0, 1, 2] }, play, CHEATING)).index, 1);
  assert.equal(made.length, 6);
  const chance = told((answer, world) => (answer ? 0.5 + wavering(world) : 0));
  const best = await lookAhead({ first: 0, answers: [0, 1] }, chance.play, CHEATING);
  assert.deepEqual([best.index, best.worlds, chance.made.length], [1, 16, 18]);
});

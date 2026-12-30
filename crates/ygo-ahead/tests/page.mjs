// The built module as a page uses it, in Node, over the duels of tests/games.json:
//
//   node crates/ygo-ahead/tests/page.mjs BUILT DATA WEIGHTS [DUELS]
//
// BUILT is the folder build.sh wrote, DATA the page's folder with cards.json and scripts.bin,
// WEIGHTS a release's .safetensors. DUELS, where given, is a file of records as games.json is, of
// duels the network of WEIGHTS played against itself by its responses alone: each is held to them,
// byte for byte. It tells the times and the memory as well.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import { Ahead } from "../js/ahead.js";
import { Engine } from "../js/engine.js";

const [built, data, weightsAt, duelsAt] = process.argv.slice(2).map((path) => resolve(path));
const read = (path) => { const bytes = readFileSync(path); return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length); };
const module = pathToFileURL(join(built, "ahead_engine.js")).href;
const files = { wasm: read(join(built, "ahead_engine.wasm")), cards: read(join(data, "cards.json")), scripts: read(join(data, "scripts.bin")), weights: read(weightsAt) };
const games = JSON.parse(readFileSync(new URL("./games.json", import.meta.url), "utf8"));
const cut = (game, answers) => JSON.stringify({ ...game, responses: game.responses.slice(0, answers) });
const questions = games.flatMap((game) => game.responses.map(([seat], at) => ({ record: cut(game, at), seat, at })));
const megabytes = (bytes) => `${Math.round(bytes / 1048576)} MB`;

/** A worker of Node's as a page's. */
const spawn = () => {
  const worker = new Worker(new URL("./worker.mjs", import.meta.url));
  const page = { postMessage: (message) => worker.postMessage(message), terminate: () => worker.terminate() };
  worker.on("message", (message) => page.onmessage({ data: message }));
  worker.on("error", (error) => page.onerror(error));
  return page;
};

const table = async (cheats) => {
  const { default: create } = await import(module);
  const engine = await Engine.load(create);
  engine.open(new Uint8Array(files.cards), new Uint8Array(files.scripts), new Uint8Array(files.weights), cheats);
  return engine;
};

// The hidden cards: dealt otherwise they change nothing where it is fair, and something where it cheats.
for (const cheats of [false, true]) {
  const engine = await table(cheats);
  let plays = 0;
  let otherwise = 0;
  let unplayed = 0;
  let undealt = 0;
  for (const { record, seat, at } of questions.filter((_, index) => index % 7 === 0)) {
    const about = engine.position(record, seat);
    if (!about || about.answers.length < 2) continue;
    const all = () => about.answers.flatMap((answer) => [0, 1].map((world) => [engine.play(answer, world), JSON.stringify(engine.ended())]));
    const truth = all();
    try {
      engine.redeal(5);
    } catch (error) {
      // Where no world can be dealt only the cheat looks ahead.
      assert.ok(cheats && /cannot be dealt/.test(error.message), `after ${at} answers: ${error.message}`);
      undealt += 1;
      continue;
    }
    const others = all();
    plays += truth.length;
    otherwise += truth.filter(([value, end], index) => value !== others[index][0] || end !== others[index][1]).length;
    unplayed += truth.filter(([value]) => value === null).length;
  }
  assert.ok(plays > 100);
  assert.ok(cheats ? otherwise > plays / 4 : otherwise === 0, `${otherwise} of ${plays}`);
  console.log(`${cheats ? "cheating" : "fair"}: ${otherwise} of ${plays} plays turn out otherwise with other hidden cards, ${unplayed} could not be played, ${undealt} questions where no world can be dealt; ${megabytes(engine.memory)}`);
}

// One worker and three take the same answers; most questions are not looked ahead from.
const same = questions.filter((_, index) => index % 5 === 0);
for (const cheats of [false, true]) {
  const taken = [];
  for (const workers of [1, 3]) {
    const ahead = await Ahead.open({ spawn, workers, module, cheats, ...files });
    const told = [];
    for (const { record, seat } of same) told.push(await ahead.think(record, { seat }));
    const thought = told.filter((one) => one);
    const times = thought.map(({ seconds }) => seconds).sort((one, other) => one - other);
    const at = (share) => times[Math.min(times.length - 1, Math.floor(share * times.length))].toFixed(2);
    console.log(`${cheats ? "cheating" : "fair"}, ${workers} worker(s): ${thought.length} of ${told.length} questions looked ahead from, ${thought.filter(({ index, first }) => index !== first).length} answered otherwise; seconds: mean ${(times.reduce((sum, one) => sum + one, 0) / times.length).toFixed(2)}, half within ${at(0.5)}, nine in ten ${at(0.9)}, the longest ${at(1)}; ${megabytes(ahead.memory)}`);
    console.log(`  ${thought.filter(({ tidy }) => tidy).length} of them for what they leave as the turn ends`);
    taken.push(told.map((one) => one && [one.index, one.lead, one.worlds, one.tidy]));
    if (workers === 3 && !cheats) {
      const { record, seat } = same[told.findIndex((one) => one && one.seconds > 0.1)];
      const short = await ahead.think(record, { seat, seconds: 0.02 });
      assert.ok(short === null || (short.out && short.seconds < 0.5));
      const control = new AbortController();
      const given = ahead.think(record, { seat, signal: control.signal });
      setTimeout(() => control.abort(new Error("given up")), 20);
      await assert.rejects(given, /given up/);
      const [earlier, later] = [ahead.think(record, { seat }), ahead.think(record, { seat })];
      await assert.rejects(earlier, /another decision/);
      assert.ok((await later).index >= 0);
      await assert.rejects(ahead.think("{}", { seat }));
    }
    ahead.close();
  }
  assert.deepEqual(taken[0], taken[1]);
}
// Every question has a response, whatever it asks, in one worker of three.
{
  const ahead = await Ahead.open({ spawn, workers: 3, module, ...files });
  const times = [];
  let decided = 0;
  for (const { record, seat, at } of questions.filter((_, index) => index % 3 === 0)) {
    const began = performance.now();
    const { response, after, looked, about } = await ahead.answer(record, { seat, looks: false });
    times.push(performance.now() - began);
    assert.ok(/^([0-9a-f]{2})+$/.test(response) && after === at && looked === null);
    decided += about ? 1 : 0;
  }
  times.sort((one, other) => one - other);
  console.log(`a network ${ahead.told ? "told all a player can tell" : "shown what a pilot is"}: ${times.length} questions answered, ${decided} of them decisions, in ${times[times.length >> 1].toFixed(1)} ms, 99 of 100 under ${times[Math.floor(times.length * 0.99)].toFixed(1)} ms`);
  let taken = 0;
  for (const { record, seat, at } of questions.filter((_, index) => index % 11 === 0)) {
    const own = await ahead.answer(record, { seat, looks: false });
    const given = await ahead.answer(record, { seat });
    assert.deepEqual(given.about, own.about);
    const other = given.looked !== null && given.looked.index !== given.looked.first;
    assert.equal(given.response !== own.response, other, `after ${at} answers`);
    taken += other ? 1 : 0;
    await assert.rejects(ahead.answer(record, { seat: 1 - seat, looks: false }), /asked nothing/);
  }
  const { record, seat } = questions[0];
  await assert.rejects(ahead.answer(record, { seat, looks: false, signal: AbortSignal.abort(new Error("given up")) }), /given up/);
  assert.ok((await ahead.answer(record, { seat, seconds: 0 })).response, "out of time it answers all the same");
  console.log(`${taken} answers of a look ahead given in place of its own`);
  ahead.close();
}

if (duelsAt) {
  const engine = await table(false);
  let given = 0;
  for (const [index, duel] of JSON.parse(readFileSync(duelsAt, "utf8")).entries()) {
    for (const [at, [seat, response]] of duel.responses.entries()) {
      assert.equal(engine.respond(cut(duel, at), seat).response, response, `duel ${index}, after ${at} answers`);
      given += 1;
    }
  }
  console.log(`${given} responses of its own duels, each the same bytes`);
}
console.log("all as it should be");

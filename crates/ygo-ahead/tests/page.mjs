// The built module as a page uses it, in Node, over the duels of tests/games.json:
//
//   node crates/ygo-ahead/tests/page.mjs BUILT DATA WEIGHTS
//
// BUILT is the folder build.sh wrote, DATA the page's folder with cards.json and scripts.bin,
// WEIGHTS a release's .safetensors. It tells the times and the memory as well.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import { Ahead } from "../js/ahead.js";
import { Engine } from "../js/engine.js";

const [built, data, weightsAt] = process.argv.slice(2).map((path) => resolve(path));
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
    const all = () => about.answers.flatMap((answer) => [0, 1].map((world) => engine.play(answer, world)));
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
    otherwise += truth.filter((value, index) => value !== others[index]).length;
    unplayed += truth.filter((value) => value === null).length;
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
    taken.push(told.map((one) => one && [one.index, one.lead, one.worlds]));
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
console.log("all as it should be");

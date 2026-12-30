// One worker of the look-ahead. A page starts it as a module worker; `ahead.js` speaks to it.

import { Engine } from "./engine.js";

let engine;

const calls = {
  async open({ module, compiled, cards, scripts, weights, cheats }) {
    const { default: create } = await import(/* @vite-ignore */ module);
    engine = await Engine.load(create, compiled);
    const { told } = engine.open(new Uint8Array(cards), new Uint8Array(scripts), new Uint8Array(weights), cheats);
    return { memory: engine.memory, told };
  },
  position: ({ record, seat }) => engine.position(record, seat),
  play: ({ answer, world }) => ({ value: engine.play(answer, world), end: engine.ended() }),
  stands: ({ ends, to, seat }) => engine.stands(ends, to, seat),
  respond: ({ record, seat, answer }) => engine.respond(record, seat, answer),
  leave: () => engine.leave(),
};

export async function answer({ id, call, ...given }) {
  try {
    return { id, told: (await calls[call](given)) ?? null };
  } catch (error) {
    return { id, error: error instanceof Error ? error.message : String(error) };
  }
}

if (typeof self !== "undefined" && typeof self.postMessage === "function") {
  self.onmessage = async ({ data }) => self.postMessage(await answer(data));
}

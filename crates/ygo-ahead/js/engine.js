// The module `ahead_engine.wasm` with its calls as JavaScript has them: what one worker holds.

const decoder = new TextDecoder();
const encoder = new TextEncoder();

export class Engine {
  #module;

  /**
   * `create` is the default export of the built `ahead_engine.js`; `compiled` is `ahead_engine.wasm`
   * as a WebAssembly.Module, fetched from beside it where it is left out.
   */
  static async load(create, compiled) {
    const engine = new Engine();
    engine.#module = await create(compiled ? { instantiateWasm: (imports, begin) => begin(new WebAssembly.Instance(compiled, imports), compiled) } : {});
    return engine;
  }

  /** The memory the module holds, in bytes. */
  get memory() {
    return this.#module.HEAPU8.byteLength;
  }

  #given(bytes, call) {
    const at = bytes.map((some) => this.#module._malloc(some.length || 1));
    bytes.forEach((some, index) => this.#module.HEAPU8.set(some, at[index]));
    try {
      return call(...at);
    } finally {
      at.forEach((place) => this.#module._free(place));
    }
  }

  #told(length) {
    const at = this.#module._ahead_result();
    const told = JSON.parse(decoder.decode(this.#module.HEAPU8.slice(at, at + length)));
    if (told?.error !== undefined) throw new Error(told.error);
    return told;
  }

  /**
   * The page's `cards.json` and `scripts.bin` and a release's `.safetensors`, as bytes. With
   * `cheats` it plays on from the hidden cards as they truly lie. Told: `told`, whether its network
   * is shown all a player can tell of the duel.
   */
  open(cards, scripts, weights, cheats = false) {
    return this.#told(this.#given([cards, scripts, weights], (c, s, w) =>
      this.#module._ahead_open(c, cards.length, s, scripts.length, w, weights.length, cheats ? 1 : 0)));
  }

  /** The decision of `seat` where the answers of `record` (JSON text) end; null where it has none. */
  position(record, seat) {
    const bytes = encoder.encode(record);
    return this.#told(this.#given([bytes], (at) => this.#module._ahead_position(at, bytes.length, seat)));
  }

  /** How the seat stands after `answer` in a world, from -1 to 1; null where it cannot be played. */
  play(answer, world) {
    const value = this.#module._ahead_play(answer, world);
    if (value === 2) throw new Error("there is no duel to play on from");
    return Number.isNaN(value) ? null : value;
  }

  /** How the turn ended that the last play began in; null where that was not reached. */
  ended() {
    return this.#told(this.#module._ahead_ended());
  }

  /** How each of `ends` stands to the one of `to` in its place, for `seat`: "same", "better", "worse", "apart" or null. */
  stands(ends, to, seat) {
    const bytes = encoder.encode(JSON.stringify({ seat, ends, to }));
    return this.#told(this.#given([bytes], (at) => this.#module._ahead_stands(at, bytes.length)));
  }

  /**
   * The engine's response of `seat` where the answers of `record` end: `answer` of the decision
   * there, or what the network gives by itself.
   */
  respond(record, seat, answer = -1) {
    const bytes = encoder.encode(record);
    return this.#told(this.#given([bytes], (at) => this.#module._ahead_respond(at, bytes.length, seat, answer)));
  }

  /** Give the duel other hidden cards, for a test that nothing tells them from the true ones. */
  redeal(world) {
    this.#told(this.#module._ahead_redeal(world));
  }

  leave() {
    this.#module._ahead_leave();
  }
}

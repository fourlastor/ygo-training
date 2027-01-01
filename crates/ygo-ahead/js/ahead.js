// A network that looks ahead, for a page: its workers, and the plays shared out among them.
//
//   const ahead = await Ahead.open({
//     spawn: () => new Worker(new URL("./worker.js", import.meta.url), { type: "module" }),
//     workers: 4, module: new URL("./ahead_engine.js", import.meta.url).href, cards, scripts, weights,
//   });
//   const told = await ahead.think(record, { seat: 1, seconds: 2, signal });
//   // told?.index: the answer to give, among the decision's choices; null leaves it to the network
//   const { response } = await ahead.answer(record, { seat: 1, looks: true, seconds: 2, signal });
//   // the same for a host that asks at every question: the engine's own bytes, whatever it asked

import { lookAhead, ruled } from "./rule.js";

/** One worker, and the calls it has not answered yet. */
class Hand {
  #worker;
  #waiting = new Map();
  #last = 0;

  constructor(worker) {
    this.#worker = worker;
    worker.onmessage = ({ data }) => {
      const { resolve, reject } = this.#waiting.get(data.id) ?? {};
      this.#waiting.delete(data.id);
      if (data.error === undefined) resolve?.(data.told);
      else reject?.(new Error(data.error));
    };
    worker.onerror = (event) => this.#fail(new Error(event.message || "a worker of the look-ahead failed"));
  }

  #fail(error) {
    for (const { reject } of this.#waiting.values()) reject(error);
    this.#waiting.clear();
  }

  call(call, given = {}) {
    const id = ++this.#last;
    return new Promise((resolve, reject) => {
      this.#waiting.set(id, { resolve, reject });
      this.#worker.postMessage({ id, call, ...given });
    });
  }

  end() {
    this.#worker.terminate();
    this.#fail(new Error("the look-ahead is closed"));
  }
}

export class Ahead {
  #hands = [];
  #under; // the thought under way

  /** The rule it takes an answer by (`rule.js`): the module's, but for what it was opened with. */
  rule = ruled();

  /**
   * Start `workers` workers, each with an engine of its own. `module` is the address of the built
   * `ahead_engine.js`. The rest are bytes (ArrayBuffer): `wasm` the `ahead_engine.wasm` beside it,
   * compiled here once for them all, where each worker else fetches it by itself; `cards` and
   * `scripts` the page's `cards.json` and `scripts.bin`; `weights` the network's `.safetensors`.
   * With `cheats` it looks ahead from the hidden cards as they truly lie, the other player's hand
   * and Set cards and the order of both Decks, where it else deals them again for every play: the
   * person must know. The other player's answers in a play are then drawn by the network's odds.
   * `rule` changes the rule an answer is taken by, for a network that does better by another: any
   * of the parts of RULE in `rule.js`, the rest as they are there.
   */
  static async open({ spawn, workers = 1, module, wasm, cards, scripts, weights, cheats = false, rule }) {
    const ahead = new Ahead();
    ahead.rule = ruled(rule);
    const compiled = wasm && (await WebAssembly.compile(wasm));
    ahead.#hands = Array.from({ length: workers }, () => new Hand(spawn()));
    try {
      const opened = await Promise.all(ahead.#hands.map((hand) => hand.call("open", { module, compiled, cards, scripts, weights, cheats })));
      ahead.memory = opened.reduce((sum, { memory }) => sum + memory, 0);
      ahead.told = opened[0].told;
    } catch (error) {
      ahead.close();
      throw error;
    }
    return ahead;
  }

  /**
   * What the network answers at the decision where `record` ends, having looked ahead for
   * `seconds` at most. Null where it is not one to look ahead from, a chain window with nothing to
   * chain or an effect to choose for instance, or where the time was up before the duel was taken
   * up: the network's own answer is as good. An aborted `signal` rejects with its reason, and so
   * does a thought begun before this one was done.
   *
   * `record` is the duel so far as the JSON text it is kept as: a record, or a saved game that
   * holds one as its `duel`. Not an object: a seed is a number JavaScript cannot hold.
   *
   * Told: `index`, the answer; `first`, the one the network gives without looking ahead; `kind`,
   * `choices` and `turn` of the decision; `value`, how the network holds the duel to stand;
   * `lead`, how much better the answer turned out than `first` (0 where it is `first`); `tidy`,
   * whether it is taken for the more it leaves as the turn ends, than `first` or than another that
   * led it as well; `plays` made, `seconds` taken and whether the time ran `out`.
   */
  async think(record, { seat, seconds = Infinity, signal }) {
    this.#under?.abort(new Error("another decision came"));
    const own = new AbortController();
    this.#under = own;
    const stop = () => own.abort(signal.reason);
    if (signal?.aborted) stop();
    else signal?.addEventListener("abort", stop, { once: true });
    const began = performance.now();
    let out = false;
    let finish;
    // Whatever is still to be played when the time is up, or the thought is given up, is not.
    const over = new Promise((resolve) => { finish = resolve; });
    own.signal.addEventListener("abort", () => finish(), { once: true });
    if (own.signal.aborted) finish();
    const timer = Number.isFinite(seconds) ? setTimeout(() => { out = true; finish(); }, seconds * 1000) : undefined;
    let ended = false;
    over.then(() => { ended = true; });
    try {
      const todo = [];
      const idle = [];
      let plays = 0;
      const next = (hand) => {
        const task = ended ? undefined : todo.shift();
        if (!task) return void idle.push(hand);
        plays += 1;
        hand.call("play", task.given).then((value) => { task.resolve(value); next(hand); }, task.reject);
      };
      const positions = this.#hands.map((hand) => hand.call("position", { record, seat }));
      positions.forEach((position, index) => position.then(() => next(this.#hands[index]), () => {}));
      const about = await Promise.race([Promise.any(positions).catch(() => positions[0]), over]);
      own.signal.throwIfAborted();
      if (!about || about.answers.length < 2) return null;
      const play = (answer, world) => {
        const played = new Promise((resolve, reject) => { todo.push({ given: { answer, world }, resolve, reject }); });
        while (idle.length && todo.length && !ended) next(idle.pop());
        return Promise.race([played, over.then(() => undefined)]);
      };
      const stand = (ends, to) => Promise.race([this.#hands[0].call("stands", { ends, to, seat }), over.then(() => undefined)]);
      const told = await lookAhead(about, play, this.rule, stand);
      own.signal.throwIfAborted();
      const { first, kind, choices, turn, value } = about;
      return { ...told, first, kind, choices, turn, value, plays, seconds: (performance.now() - began) / 1000, out };
    } finally {
      clearTimeout(timer);
      ended = true;
      finish();
      signal?.removeEventListener("abort", stop);
      if (this.#under === own) this.#under = undefined;
    }
  }

  /**
   * The engine's own response of the network's seat to the question where `record` ends: every
   * question of that seat has one, whatever it asks, and none is null. With `looks` the network
   * looks ahead first where the question is one to look ahead from, as `think` does, for `seconds`
   * at most, and gives its own answer where the time is up; without, it answers at once, in one
   * worker. Rejects as `think` does, and where the seat is asked nothing there.
   *
   * The same record and seat are given the same response, a zone that is drawn among them, unless
   * the time cut a look short.
   *
   * Told: `response`, the bytes in hex as a record's `responses` hold them; `after`, how many of
   * those the record held; `looked`, what `think` told, or null where it did not look ahead or came
   * to nothing; `about`, the decision and the network's own answer to it, null where it had nothing
   * to decide.
   */
  async answer(record, { seat, looks = true, seconds = Infinity, signal }) {
    signal?.throwIfAborted();
    let looked = null;
    if (looks) looked = await this.think(record, { seat, seconds, signal });
    else this.#under?.abort(new Error("another decision came"));
    const told = await this.#hands[0].call("respond", { record, seat, answer: looked?.index });
    signal?.throwIfAborted();
    return { ...told, looked };
  }

  close() {
    this.#under?.abort(new Error("the look-ahead is closed"));
    this.#hands.forEach((hand) => hand.end());
    this.#hands = [];
  }
}

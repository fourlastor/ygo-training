export interface Told {
  /** The answer to give, by its place among the choices the network is shown. */
  index: number;
  /** The answer the network gives without looking ahead. */
  first: number;
  /** The decision, as a view of it numbers its kind (1 a command of the Main Phase, 2 of the Battle
   *  Phase, 3 a chain window, 4 yes or no), and how many choices it has. */
  kind: number;
  choices: number;
  turn: number;
  /** How the network holds the duel to stand for its seat, from -1 (lost) to 1 (won). */
  value: number;
  /** How much better `index` turned out than `first`, on the same scale: 0 where they are one. */
  lead: number;
  /** Its standard error, and the worlds it was told in. */
  error: number;
  worlds: number;
  /** The plays made, the seconds taken, and whether the time ran out. */
  plays: number;
  seconds: number;
  out: boolean;
}

export class Ahead {
  static open(options: {
    spawn: () => Worker;
    workers?: number;
    module: string;
    /** `ahead_engine.wasm` itself: without it every worker fetches it, which Chromium's cache may refuse. */
    wasm?: ArrayBuffer;
    cards: ArrayBuffer;
    scripts: ArrayBuffer;
    weights: ArrayBuffer;
    /** Look ahead from the hidden cards as they truly lie. False unless given. */
    cheats?: boolean;
  }): Promise<Ahead>;
  /** The memory of all its workers as they were opened, in bytes. */
  memory: number;
  /** `record`: the duel so far, as the JSON text it is kept as. */
  think(record: string, options: { seat: number; seconds?: number; signal?: AbortSignal }): Promise<Told | null>;
  close(): void;
}

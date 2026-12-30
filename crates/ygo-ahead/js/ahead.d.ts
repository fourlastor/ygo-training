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

/** What an answer other than the network's own is taken by. */
export interface Rule {
  /** Every answer is played on in the first worlds, those that go on in all of them: [8, 32]. */
  worlds: [number, number];
  /** How many answers go on beside the network's own: 2. */
  kept: number;
  /** Another answer is taken where it leads by this many standard errors: 3.09. */
  errors: number;
  /** ...and by this much, of a value from -1 to 1: 0.1, five points in a hundred. */
  lead: number;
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
    /** The parts of the rule that are another for this network; the rest are the module's. */
    rule?: Partial<Rule>;
  }): Promise<Ahead>;
  /** The memory of all its workers as they were opened, in bytes. */
  memory: number;
  /** The whole rule it goes by. */
  readonly rule: Rule;
  /** `record`: the duel so far, as the JSON text it is kept as. */
  think(record: string, options: { seat: number; seconds?: number; signal?: AbortSignal }): Promise<Told | null>;
  close(): void;
}

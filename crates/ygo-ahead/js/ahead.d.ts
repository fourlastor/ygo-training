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
  /** Whether `index` was taken for what it leaves as the turn ends: the network's table and more, or
   *  more than an answer that led by as much. */
  tidy: boolean;
  /** The plays made, the seconds taken, and whether the time ran out. */
  plays: number;
  seconds: number;
  out: boolean;
}

/** The network's response to a question of the engine. */
export interface Answered {
  /** The engine's own bytes in hex, as a record's `responses` hold them. */
  response: string;
  /** How many responses the record held when it was given. */
  after: number;
  /** What it came to where it looked ahead: null where it did not, or the time was up first. */
  looked: Told | null;
  /** The decision, with the network's own answer to it: null where it had nothing to decide, one
   *  answer alone or a zone that is drawn. */
  about: {
    seat: number;
    turn: number;
    kind: number;
    choices: number;
    first: number;
    value: number;
    /** Those it looks ahead at, where it does. */
    answers: number[];
  } | null;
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
  /** Where none leads so, how many answers that leave the network's own table and more as the turn
   *  ends go on after the first worlds, one of them to be taken: 2. With 0 the turn's end is not looked at. */
  tidy: number;
  /** ...unless it turned out worse by this many standard errors: 2. */
  behind: number;
  /** Of two answers that lead, the one that leaves more is taken, where it does in this share of the
   *  worlds and leaves less in none, unless it is so far behind: 0.75. */
  spared: number;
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
  /** Whether its network is shown all a player can tell of the duel, as its file says. */
  told: boolean;
  /** The whole rule it goes by. */
  readonly rule: Rule;
  /** `record`: the duel so far, as the JSON text it is kept as. */
  think(record: string, options: { seat: number; seconds?: number; signal?: AbortSignal }): Promise<Told | null>;
  /** The engine's response to any question of `seat`, having looked ahead or not. */
  answer(record: string, options: { seat: number; looks?: boolean; seconds?: number; signal?: AbortSignal }): Promise<Answered>;
  close(): void;
}

// `js/worker.js` in Node, for tests/page.mjs.
import { parentPort } from "node:worker_threads";
import { answer } from "../js/worker.js";

parentPort.on("message", async (data) => parentPort.postMessage(await answer(data)));

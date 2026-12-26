/**
 * Writes outputs/browser/bench/node.json.
 *
 *   node bench/node.ts [version ...]
 */
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import os from "node:os";
import { decodeBundle, modelFromBundle, verifyBundle } from "../src/index.ts";
import { EXPORTS, exportedModels } from "../test/helpers.ts";
import { compareWithPython } from "../test/parity.ts";
import { runWorkload } from "./workload.ts";

const one = process.argv.indexOf("--one");
const versions = one >= 0 ? [process.argv[one + 1]!] : process.argv.slice(2).length ? process.argv.slice(2) : exportedModels();
const runs: unknown[] = [];
if (one < 0) {
  for (const version of versions) {
    const out = execFileSync(process.execPath, ["--expose-gc", fileURLToPath(import.meta.url), "--one", version], { encoding: "utf-8", maxBuffer: 1 << 26 });
    runs.push(JSON.parse(out.slice(out.indexOf("{"))));
  }
}
for (const version of one >= 0 ? versions : []) {
  const path = `${EXPORTS}${version}.bin`;
  globalThis.gc?.();
  const before = process.memoryUsage();
  const t0 = performance.now();
  const file = readFileSync(path);
  const bytes = file.byteOffset === 0 && file.byteLength === file.buffer.byteLength ? file.buffer : file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
  const t1 = performance.now();
  const verify: number[] = [];
  for (let k = 0; k < 5; k++) {
    const t = performance.now();
    await verifyBundle(bytes);
    verify.push(performance.now() - t);
  }
  const t2 = performance.now();
  const model = modelFromBundle(decodeBundle(bytes));
  const t3 = performance.now();
  globalThis.gc?.();
  const after = process.memoryUsage();
  const d = model.draft({ "blue top": 0, "blue jungle": 1, "blue mid": 2, "blue adc": 3, "blue support": 4, "red top": 5, "red jungle": 6, "red mid": 7, "red support": 9 }, { patch: model.latestPatch, server: model.servers[0]! });
  const c0 = performance.now();
  model.candidates(d, "red adc");
  const coldCandidatesMs = performance.now() - c0;
  const parity = compareWithPython(model, JSON.parse(readFileSync(`${EXPORTS}${version}.parity.json`, "utf-8")));
  const work = runWorkload(bytes, model);
  const run = {
    version, bundleBytes: bytes.byteLength, tableBytes: model.tableBytes, format: model.header.source.format,
    load: { readFileMs: t1 - t0, verifyMs: verify.sort((a, b) => a - b), decodeMs: t3 - t2, coldCandidatesMs },
    memory: { arrayBuffersDelta: after.arrayBuffers - before.arrayBuffers, rssDelta: after.rss - before.rss, heapUsedDelta: after.heapUsed - before.heapUsed },
    parity, ...work,
  };
  process.stdout.write(JSON.stringify(run));
}
if (one < 0) {
const out = {
  environment: { runtime: `node ${process.version}`, v8: process.versions.v8, platform: `${os.platform()} ${os.release()}`, cpu: os.cpus()[0]?.model, cores: os.cpus().length, gcExposed: typeof globalThis.gc === "function" },
  command: "node --expose-gc bench/node.ts", date: new Date().toISOString(), runs,
};
mkdirSync(`${EXPORTS}bench`, { recursive: true });
writeFileSync(`${EXPORTS}bench/node.json`, JSON.stringify(out, null, 1) + "\n");
console.log(`wrote ${EXPORTS}bench/node.json`);
}

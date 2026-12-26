import { decodeBundle, modelFromBundle, verifyBundle, type DraftPicks, type ValueModel, type Draft } from "../../src/index.ts";
import { compareWithPython, type ParityFile } from "../../test/parity.ts";
import { runWorkload } from "../workload.ts";

interface UAMemory {
  bytes: number;
  breakdown: { bytes: number; types: string[] }[];
}

const perf = performance as Performance & { measureUserAgentSpecificMemory?: () => Promise<UAMemory>; memory?: { usedJSHeapSize: number } };

async function memory() {
  const ua = crossOriginIsolated && perf.measureUserAgentSpecificMemory ? await perf.measureUserAgentSpecificMemory() : null;
  return { uaBytes: ua?.bytes ?? null, jsHeapUsed: perf.memory?.usedJSHeapSize ?? null };
}

const PICKS: DraftPicks = { "blue top": 0, "blue jungle": 1, "blue mid": 2, "blue adc": 3, "blue support": 4, "red top": 5, "red jungle": 6, "red mid": 7, "red support": 9 };

function workerCheck(version: string, model: ValueModel, draft: Draft): Promise<object> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    w.onerror = (e) => reject(new Error(`worker failed: ${e.message}`));
    w.onmessage = (e: MessageEvent<{ loadMs: number; logOdds: number; candidates: Float64Array }>) => {
      const ours = model.candidates(draft, "red adc");
      const same = e.data.logOdds === model.logOdds(draft) && ours.every((x, i) => Object.is(x, e.data.candidates[i]));
      w.terminate();
      resolve({ loadMsIncludingFetchAndVerify: e.data.loadMs, identicalToMainThread: same });
    };
    w.postMessage({ url: `/outputs/browser/${version}.bin`, draft, slot: "red adc" });
  });
}

async function main() {
  const params = new URLSearchParams(location.search);
  const version = params.get("model") ?? "";
  const before = await memory();
  const t0 = performance.now();
  const bytes = await (await fetch(`/outputs/browser/${version}.bin`, { cache: "no-store" })).arrayBuffer();
  const t1 = performance.now();
  await verifyBundle(bytes);
  const t2 = performance.now();
  const model = modelFromBundle(decodeBundle(bytes));
  const t3 = performance.now();
  const draft = model.draft(PICKS, { patch: model.latestPatch, server: model.servers[0] ?? null });
  const c0 = performance.now();
  model.candidates(draft, "red adc");
  const coldCandidatesMs = performance.now() - c0;
  const after = await memory();
  const verifyMs: number[] = [];
  for (let k = 0; k < 5; k++) {
    const t = performance.now();
    await verifyBundle(bytes);
    verifyMs.push(performance.now() - t);
  }
  const parity: ParityFile = await (await fetch(`/outputs/browser/${version}.parity.json`, { cache: "no-store" })).json();
  const result = {
    version, run: Number(params.get("run")), bundleBytes: bytes.byteLength, tableBytes: model.tableBytes, format: model.header.source.format,
    environment: { userAgent: navigator.userAgent, crossOriginIsolated, hardwareConcurrency: navigator.hardwareConcurrency },
    load: { fetchMs: t1 - t0, firstVerifyMs: t2 - t1, decodeMs: t3 - t2, coldCandidatesMs, verifyMs: verifyMs.sort((a, b) => a - b) },
    memory: { before, after },
    parity: compareWithPython(model, parity),
    worker: await workerCheck(version, model, draft),
    ...runWorkload(bytes, model),
    keepAlive: model.version === version,
  };
  await fetch("/result", { method: "POST", body: JSON.stringify(result) });
  document.getElementById("status")!.textContent = "done";
}

main().catch((e: unknown) => fetch("/result", { method: "POST", body: JSON.stringify({ error: e instanceof Error ? e.stack : String(e) }) }));

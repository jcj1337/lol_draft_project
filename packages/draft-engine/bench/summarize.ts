/**
 * Writes outputs/browser/bench/report.md from browser.json and node.json.
 *
 *   node bench/summarize.ts
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { EXPORTS } from "../test/helpers.ts";
import type { ParityResult } from "../test/parity.ts";
import type { Timing } from "./workload.ts";

interface Run {
  version: string;
  error?: string;
  bundleBytes: number;
  tableBytes: number;
  format: number;
  load: { fetchMs?: number; readFileMs?: number; firstVerifyMs?: number; decodeMs: number; coldCandidatesMs: number; verifyMs: number[] };
  memory: { before?: { uaBytes: number | null; jsHeapUsed: number | null }; after?: { uaBytes: number | null; jsHeapUsed: number | null }; arrayBuffersDelta?: number };
  parity: ParityResult;
  worker?: { loadMsIncludingFetchAndVerify: number; identicalToMainThread: boolean };
  decode: Timing;
  ops: Timing[];
  nonFinite: number;
  environment?: { userAgent: string; crossOriginIsolated: boolean };
}

const read = (name: string) => (existsSync(`${EXPORTS}bench/${name}`) ? JSON.parse(readFileSync(`${EXPORTS}bench/${name}`, "utf-8")) : null);
const browser = read("browser.json"), node = read("node.json");

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
const range = (xs: number[], f: (x: number) => string) => `${f(Math.min(...xs))} to ${f(Math.max(...xs))}`;
const ms = (x: number) => x.toFixed(x < 1 ? 3 : 1);
const us = (x: number) => (x * 1000).toFixed(x * 1000 < 10 ? 2 : 1);
const mb = (x: number) => (x / 1e6).toFixed(1);
const exp = (x: number) => (x === 0 ? "0" : x.toExponential(1));

function byVersion(runs: Run[]): Map<string, Run[]> {
  const out = new Map<string, Run[]>();
  for (const r of runs) {
    if (r.error) continue;
    out.set(r.version, [...(out.get(r.version) ?? []), r]);
  }
  return out;
}

const lines: string[] = ["# Browser inference benchmark", ""];
lines.push("*Written by `node bench/summarize.ts` from `browser.json` and `node.json` in this folder. Rerun with `npx tsc -p tsconfig.bench.json && node bench/serve.ts --runs 5`, `node --expose-gc bench/node.ts` and this script, from `packages/draft-engine/`. Every operation is timed in batches of at least 4 ms, 25 samples per run, over 256 generated legal drafts on every patch; the tables give the median of the per-run medians and the range of the per-run medians across runs.*", "");

if (browser) {
  const groups = byVersion(browser.runs);
  const errors = (browser.runs as Run[]).filter((r) => r.error).length;
  const ua = (browser.runs as Run[]).find((r) => r.environment)?.environment;
  lines.push("## Browser", "");
  lines.push(`Measured ${browser.date.slice(0, 10)} in ${(ua?.userAgent.match(/Edg\/[\d.]+/) ?? ua?.userAgent.match(/Chrome\/[\d.]+/))?.[0] ?? "a Chromium browser"} headless, cross-origin isolated: ${ua?.crossOriginIsolated}. Machine: ${browser.environment.cpu}, ${browser.environment.cores} logical cores, ${mb(browser.environment.totalMemory)} MB of RAM. Runs with an error: ${errors}. The bundle is served from 127.0.0.1, so fetch time excludes the network.`, "");
  lines.push("### Loading and memory", "");
  lines.push("| Model | Format | Bundle MB | Runs | Fetch ms | SHA-256 check ms | Decode ms (first) | First candidates() ms | Typed arrays MB | Browser memory added MB | Worker: load ms, identical |");
  lines.push("|---|---|---|---|---|---|---|---|---|---|---|");
  for (const [v, rs] of groups) {
    const r0 = rs[0]!;
    const uaDelta = rs.flatMap((r) => (r.memory.after?.uaBytes != null && r.memory.before?.uaBytes != null ? [r.memory.after.uaBytes - r.memory.before.uaBytes] : []));
    const verify = rs.map((r) => median(r.load.verifyMs));
    lines.push(`| \`${v}\` | ${r0.format} | ${mb(r0.bundleBytes)} | ${rs.length} | ${ms(median(rs.map((r) => r.load.fetchMs!)))} (${range(rs.map((r) => r.load.fetchMs!), ms)}) | ${ms(median(verify))} (${range(verify, ms)}) | ${ms(median(rs.map((r) => r.load.decodeMs)))} | ${ms(median(rs.map((r) => r.load.coldCandidatesMs)))} | ${mb(r0.tableBytes)} | ${uaDelta.length ? mb(median(uaDelta)) : "n/a"} | ${ms(median(rs.map((r) => r.worker!.loadMsIncludingFetchAndVerify)))}, ${rs.every((r) => r.worker!.identicalToMainThread) ? "yes" : "NO"} |`);
  }
  lines.push("", "### Scoring, µs per call", "");
  const versions = [...groups.keys()];
  lines.push(`| Operation | ${versions.map((v) => `\`${v.split("-")[0]}\` median (range), p95`).join(" | ")} |`);
  lines.push(`|---|${versions.map(() => "---").join("|")}|`);
  const ops = [{ op: "decode bundle and build the model (warm)" }, ...groups.get(versions[0]!)![0]!.ops];
  ops.forEach((o, k) => {
    const cells = versions.map((v) => {
      const rs = groups.get(v)!;
      const t = rs.map((r) => (k === 0 ? r.decode : r.ops[k - 1]!));
      return `${us(median(t.map((x) => x.median)))} (${range(t.map((x) => x.median), us)}), ${us(median(t.map((x) => x.p95)))}`;
    });
    lines.push(`| ${o.op} | ${cells.join(" | ")} |`);
  });
  lines.push("", "### Parity with the Python engine, in the browser", "");
  lines.push("| Model | Drafts (complete, partial) | Largest difference: log-odds, probability, terms, heuristic SE, candidates, support SE | Count, NaN and term mismatches | Training-code test vectors: log-odds, probability |");
  lines.push("|---|---|---|---|---|");
  for (const [v, rs] of groups) {
    const worst = (k: keyof ParityResult["maxAbs"]) => Math.max(...rs.map((r) => r.parity.maxAbs[k]));
    const p = rs[0]!.parity;
    const mism = rs.reduce((a, r) => a + r.parity.countMismatches + r.parity.nanMismatches + r.parity.termMismatches, 0);
    lines.push(`| \`${v}\` | ${p.drafts.complete}, ${p.drafts.partial} | ${["logOdds", "probability", "termValue", "termSE", "candidates", "supportSE"].map((k) => exp(worst(k as keyof ParityResult["maxAbs"]))).join(", ")} | ${mism} | ${exp(Math.max(...rs.map((r) => r.parity.vectors.maxAbsLogOdds)))}, ${exp(Math.max(...rs.map((r) => r.parity.vectors.maxAbsProbability)))} |`);
  }
  lines.push("", "Browser memory added is `performance.measureUserAgentSpecificMemory()` after loading minus before, which counts the bundle's ArrayBuffer once: the tables are views of it, not copies.", "", "The test vectors hold the training code's float64 log-odds, so their difference is the float32 storage of the tables, the same as the Python engine's own self-check.", "");
}

if (node) {
  lines.push("## Node", "");
  lines.push(`Measured ${node.date.slice(0, 10)} on ${node.environment.runtime} (V8 ${node.environment.v8}), ${node.environment.cpu}. One run per model.`, "");
  lines.push("| Model | SHA-256 check ms | Decode ms (first) | ArrayBuffers added MB | candidates, one slot µs | same, one patch µs | all 10 slots µs | decompose µs | Parity: largest difference, mismatches |");
  lines.push("|---|---|---|---|---|---|---|---|---|");
  for (const r of node.runs as Run[]) {
    const mism = r.parity.countMismatches + r.parity.nanMismatches + r.parity.termMismatches;
    lines.push(`| \`${r.version}\` | ${ms(median(r.load.verifyMs))} | ${ms(r.load.decodeMs)} | ${mb(r.memory.arrayBuffersDelta ?? 0)} | ${us(r.ops[3]!.median)} | ${us(r.ops[4]!.median)} | ${us(r.ops[5]!.median)} | ${us(r.ops[9]!.median)} | ${exp(Math.max(...Object.values(r.parity.maxAbs)))}, ${mism} |`);
  }
  lines.push("");
}

writeFileSync(`${EXPORTS}bench/report.md`, lines.join("\n"));
console.log(lines.join("\n"));

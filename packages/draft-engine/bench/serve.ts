/**
 * Serves the compiled page and the exported bundles from 127.0.0.1 with cross-origin isolation (so timers are precise
 * and measureUserAgentSpecificMemory works), and writes outputs/browser/bench/browser.json.
 *
 *   npx tsc -p tsconfig.bench.json && node bench/serve.ts [--runs 5] [version ...]
 *
 * BROWSER=<path to msedge.exe or chrome> overrides the browser.
 */
import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import { EXPORTS, exportedModels } from "../test/helpers.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const SERVED = ["packages/draft-engine/build/", "packages/draft-engine/bench/browser/", "outputs/browser/"];
const TYPES: Record<string, string> = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".bin": "application/octet-stream" };
const BROWSERS = [
  process.env["BROWSER"],
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].filter((p): p is string => !!p && existsSync(p));

const args = process.argv.slice(2);
const runsAt = args.indexOf("--runs");
const RUNS = runsAt >= 0 ? Number(args.splice(runsAt, 2)[1]) : 5;
const versions = args.length ? args : exportedModels();
const browser = BROWSERS[0];
if (!browser) throw new Error("no Edge or Chrome found; set BROWSER");

let deliver: ((body: string) => void) | null = null;
const server = createServer((req, res) => {
  if (req.method === "POST" && req.url === "/result") {
    let body = "";
    req.on("data", (c: Buffer) => (body += c));
    req.on("end", () => {
      res.end("ok");
      deliver?.(body);
    });
    return;
  }
  const path = normalize(decodeURIComponent((req.url ?? "/").split("?")[0]!)).replace(/\\/g, "/").replace(/^\/+/, "");
  const file = join(ROOT, path);
  if (!SERVED.some((p) => path.startsWith(p)) || path.includes("..") || !existsSync(file)) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, {
    "Content-Type": TYPES[extname(file)] ?? "application/octet-stream",
    "Cache-Control": "no-store",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
  });
  res.end(readFileSync(file));
});
await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
const port = (server.address() as AddressInfo).port;

/** Edge's launcher exits after handing off, so the PID is not enough. */
function stop(child: ChildProcess, profile: string): void {
  if (child.exitCode === null) child.kill();
  if (process.platform === "win32") {
    const filter = `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*${profile.replace(/'/g, "''")}*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }`;
    spawnSync("powershell", ["-NoProfile", "-Command", filter], { stdio: "ignore" });
  } else spawnSync("pkill", ["-f", profile], { stdio: "ignore" });
}

async function run(version: string, n: number): Promise<unknown> {
  const profile = mkdtempSync(join(os.tmpdir(), "draft-engine-bench-"));
  const url = `http://127.0.0.1:${port}/packages/draft-engine/bench/browser/index.html?model=${version}&run=${n}`;
  const result = new Promise<string>((resolve, reject) => {
    deliver = resolve;
    setTimeout(() => reject(new Error(`run ${n} of ${version} timed out`)), 120_000);
  });
  const child = spawn(browser!, ["--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
    "--enable-blink-features=ForceEagerMeasureMemory", `--user-data-dir=${profile}`, url], { stdio: "ignore" });
  try {
    return JSON.parse(await result);
  } finally {
    deliver = null;
    stop(child, profile);
    await new Promise((r) => setTimeout(r, 1000));
    try {
      rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 });
    } catch (e) {
      console.warn(`left ${profile}: ${String(e)}`);
    }
  }
}

const results: unknown[] = [];
for (let n = 1; n <= RUNS; n++) {
  for (const version of versions) {
    const r = await run(version, n);
    results.push(r);
    const ok = r as { error?: string; ops?: { median: number }[]; load?: { fetchMs: number } };
    console.log(version, `run ${n}`, ok.error ?? `fetch ${ok.load?.fetchMs.toFixed(1)} ms, candidates ${((ok.ops?.[3]?.median ?? NaN) * 1000).toFixed(2)} µs`);
  }
}
server.closeAllConnections();
server.close();
const cpu = os.cpus();
mkdirSync(`${EXPORTS}bench`, { recursive: true });
writeFileSync(`${EXPORTS}bench/browser.json`, JSON.stringify({
  environment: { browser, platform: `${os.platform()} ${os.release()}`, cpu: cpu[0]?.model, cores: cpu.length, totalMemory: os.totalmem(), freeMemoryAtEnd: os.freemem(), loadAverage: os.loadavg() },
  command: `node bench/serve.ts --runs ${RUNS}`, date: new Date().toISOString(), runs: results,
}, null, 1) + "\n");

import { SLOTS, decodeBundle, decompose, modelFromBundle, scoreDraft, substitutions, type Draft, type SlotName, type ValueModel } from "../src/index.ts";

export interface Timing {
  op: string;
  median: number;
  p95: number;
  min: number;
  max: number;
  samples: number;
  opsPerSample: number;
}

export interface Workload {
  decode: Timing;
  ops: Timing[];
  checksum: number;
  nonFinite: number;
}

function quantile(sorted: number[], q: number): number {
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]!;
}

function summarize(op: string, perOp: number[], opsPerSample: number): Timing {
  const s = [...perOp].sort((a, b) => a - b);
  return { op, median: quantile(s, 0.5), p95: quantile(s, 0.95), min: s[0]!, max: s[s.length - 1]!, samples: s.length, opsPerSample };
}

/** Times fn in batches long enough (about 4 ms) that timer resolution does not matter. */
export function time(op: string, fn: (i: number) => number, sink: { sum: number; bad: number }, samples = 25): Timing {
  let reps = 1;
  for (;;) {
    const t = performance.now();
    for (let i = 0; i < reps; i++) fn(i);
    if (performance.now() - t > 4 || reps > 1 << 22) break;
    reps *= 2;
  }
  const perOp: number[] = [];
  for (let k = 0; k < samples; k++) {
    const t = performance.now();
    for (let i = 0; i < reps; i++) {
      const v = fn(i + k * reps);
      if (Number.isFinite(v)) sink.sum += v;
      else sink.bad++;
    }
    perOp.push((performance.now() - t) / reps);
  }
  return summarize(op, perOp, reps);
}

function stream(seed: number) {
  let s = BigInt(seed);
  return (n: number) => {
    s = (s * 6364136223846793005n + 1442695040888963407n) & 0xffffffffffffffffn;
    return Number((s >> 33n) % BigInt(n));
  };
}

export function drafts(model: ValueModel, n: number, visible: number, seed: number, patch?: string): Draft[] {
  const below = stream(seed), K = model.champions.length, out: Draft[] = [];
  for (let i = 0; i < n; i++) {
    const slots: SlotName[] = [...SLOTS];
    for (let j = slots.length - 1; j > 0; j--) {
      const r = below(j + 1);
      [slots[j], slots[r]] = [slots[r]!, slots[j]!];
    }
    slots.length = visible;
    const used = new Set<number>(), picks: Partial<Record<SlotName, number>> = {};
    for (const slot of slots) {
      let c = below(K);
      while (used.has(c)) c = below(K);
      used.add(c);
      picks[slot] = c;
    }
    out.push(model.draft(picks, { patch: patch ?? model.patches[i % model.patches.length]!, server: i % 5 === 4 ? null : model.servers[below(model.servers.length)]! }));
  }
  return out;
}

export function runWorkload(bytes: ArrayBuffer, model: ValueModel): Workload {
  const sink = { sum: 0, bad: 0 };
  const decode = time("decode bundle and build the model", () => modelFromBundle(decodeBundle(bytes)).tableBytes, sink, 15);
  const full = drafts(model, 256, 10, 1), four = drafts(model, 256, 4, 2), nine = drafts(model, 256, 9, 3);
  const onePatch = drafts(model, 256, 9, 3, model.latestPatch);
  const firstOpen = (d: Draft) => SLOTS.find((_, i) => d.picks[i] === null)!;
  const open = nine.map(firstOpen), openOne = onePatch.map(firstOpen);
  const at = <T>(xs: T[], i: number) => xs[i & 255]!;
  const sumFinite = (a: Float64Array) => {
    let s = 0;
    for (let x = 0; x < a.length; x++) if (a[x] === a[x]) s += a[x]!;
    return s;
  };
  const ops = [
    time("logOdds, complete draft", (i) => model.logOdds(at(full, i)), sink),
    time("logOdds, 4 visible picks", (i) => model.logOdds(at(four, i)), sink),
    time("scoreDraft, 4 visible picks", (i) => scoreDraft(model, at(four, i)).probability, sink),
    time("candidates, one open slot, 9 visible picks", (i) => sumFinite(model.candidates(at(nine, i), at(open, i))), sink),
    time("candidates, one open slot, 9 visible picks, one patch", (i) => sumFinite(model.candidates(at(onePatch, i), at(openOne, i))), sink),
    time("candidates, all 10 slots, complete draft", (i) => {
      let s = 0;
      for (const slot of SLOTS) s += sumFinite(model.candidates(at(full, i), slot));
      return s;
    }, sink),
    time("substitutions, one slot, complete draft", (i) => sumFinite(substitutions(model, at(full, i), SLOTS[i % 10]!).probability), sink),
    time("support, one open slot, 9 visible picks", (i) => sumFinite(model.support(at(nine, i), at(open, i)).heuristicSE), sink),
    time("terms, complete draft", (i) => model.terms(at(full, i)).length, sink),
    time("decompose, complete draft", (i) => decompose(model, at(full, i)).champions[0]!.total, sink),
  ];
  return { decode, ops, checksum: sink.sum, nonFinite: sink.bad };
}

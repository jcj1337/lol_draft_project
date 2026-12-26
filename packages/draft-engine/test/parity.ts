import { SLOTS, type SlotName } from "../src/draft.ts";
import type { Term, ValueModel } from "../src/model.ts";
import { sigmoid } from "../src/score.ts";

export interface PythonTerm {
  kind: "baseline" | "strength" | "pair";
  slots: string[];
  champions: string[];
  value: number;
  games: number | null;
  se: number | null;
}

export interface PythonCase {
  picks: (number | null)[];
  patch: string;
  server: string | null;
  log_odds: number;
  probability: number;
  terms: PythonTerm[];
  slot: SlotName;
  candidates: (number | null)[];
  support: { role_games: number[]; patch_games: number[]; fewest_pair_games: number[]; unseen_pairs: number[]; se: number[] };
}

export interface ParityFile {
  version: string;
  cases: PythonCase[];
  vectors: { picks: number[][]; patch: number[]; server: number[]; log_odds: number[] };
}

export interface ParityResult {
  cases: number;
  drafts: { complete: number; partial: number };
  maxAbs: { logOdds: number; probability: number; termValue: number; termSE: number; candidates: number; supportSE: number };
  countMismatches: number;
  nanMismatches: number;
  termMismatches: number;
  vectors: { n: number; maxAbsLogOdds: number; maxAbsProbability: number };
}

function termKey(model: ValueModel, t: Term): string {
  const name = (c: number) => model.champions[c]!.name;
  switch (t.kind) {
    case "baseline":
      return "baseline||";
    case "strength":
      return `strength|${t.slot}|${name(t.champion)}`;
    case "pair":
      return `pair|${t.slots.join(",")}|${t.champions.map(name).join(",")}`;
  }
}

export function compareWithPython(model: ValueModel, parity: ParityFile): ParityResult {
  const max = { logOdds: 0, probability: 0, termValue: 0, termSE: 0, candidates: 0, supportSE: 0 };
  let countMismatches = 0, nanMismatches = 0, termMismatches = 0, complete = 0;
  const bump = (k: keyof typeof max, a: number, b: number) => {
    const d = Math.abs(a - b);
    if (!(d <= max[k])) max[k] = Number.isNaN(d) ? Infinity : d;
  };
  for (const c of parity.cases) {
    const picks: Partial<Record<SlotName, number>> = {};
    c.picks.forEach((who, i) => {
      if (who !== null) picks[SLOTS[i]!] = who;
    });
    const d = model.draft(picks, { patch: c.patch, server: c.server });
    if (c.picks.every((p) => p !== null)) complete++;
    const z = model.logOdds(d);
    bump("logOdds", z, c.log_odds);
    bump("probability", sigmoid(z), c.probability);
    const terms = model.terms(d);
    if (terms.length !== c.terms.length) termMismatches++;
    terms.forEach((t, i) => {
      const p = c.terms[i];
      if (!p || termKey(model, t) !== `${p.kind}|${p.slots.join(",")}|${p.champions.join(",")}`) {
        termMismatches++;
        return;
      }
      bump("termValue", t.value, p.value);
      if (t.kind !== "baseline") {
        bump("termSE", t.heuristicSE, p.se ?? NaN);
        if (t.games !== p.games) countMismatches++;
      }
    });
    const cand = model.candidates(d, c.slot);
    cand.forEach((x, i) => {
      const p = c.candidates[i];
      if (p === null || p === undefined) {
        if (!Number.isNaN(x)) nanMismatches++;
      } else if (Number.isNaN(x)) nanMismatches++;
      else bump("candidates", x, p);
    });
    const s = model.support(d, c.slot);
    const counts: [Float64Array, number[]][] = [
      [s.roleGames, c.support.role_games], [s.patchGames, c.support.patch_games],
      [s.fewestPairGames, c.support.fewest_pair_games], [s.unseenPairs, c.support.unseen_pairs],
    ];
    for (const [ours, theirs] of counts) ours.forEach((x, i) => { if (x !== theirs[i]) countMismatches++; });
    s.heuristicSE.forEach((x, i) => bump("supportSE", x, c.support.se[i]!));
  }
  let vz = 0, vp = 0;
  const v = parity.vectors;
  v.picks.forEach((row, n) => {
    const picks: Partial<Record<SlotName, number>> = {};
    row.forEach((who, i) => (picks[SLOTS[i]!] = who));
    const d = model.draft(picks, { patch: model.patches[v.patch[n]!]!, server: model.servers[v.server[n]!]! });
    const z = model.logOdds(d), ref = v.log_odds[n]!;
    vz = Math.max(vz, Math.abs(z - ref));
    vp = Math.max(vp, Math.abs(sigmoid(z) - sigmoid(ref)));
  });
  return {
    cases: parity.cases.length,
    drafts: { complete, partial: parity.cases.length - complete },
    maxAbs: max, countMismatches, nanMismatches, termMismatches,
    vectors: { n: v.picks.length, maxAbsLogOdds: vz, maxAbsProbability: vp },
  };
}

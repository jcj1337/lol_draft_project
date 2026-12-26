/**
 * The value model of an additive pairwise artifact, a port of src/engine/value.py's PairwiseModel that does the same
 * float64 operations in the same order, so it returns the same numbers.
 */
import type { Bundle, BundleHeader, Champion, ModelKind } from "./bundle.ts";
import { EngineInputError, N_SLOTS, ROLES, SLOTS, parseSlot, slotIndex, type ChampionCode, type Draft, type Slot, type SlotIndex } from "./draft.ts";
import type { DraftContext, DraftPicks, HeuristicSE, Support, Term, ValueModel } from "./model.ts";

interface PairTerm {
  readonly rowSlot: SlotIndex;
  readonly columnSlot: SlotIndex;
  readonly table: number;
  readonly sign: 1 | -1;
}

interface Partner {
  readonly other: SlotIndex;
  readonly table: number;
  readonly sign: 1 | -1;
  readonly readsRow: boolean;
}

function plain(name: string): string {
  return name.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
}

function pairTerms(header: BundleHeader): PairTerm[] {
  const out: PairTerm[] = [];
  const slot = (n: number) => n as SlotIndex;
  const term = (rowSlot: number, columnSlot: number, table: number, sign: 1 | -1): PairTerm => ({ rowSlot: slot(rowSlot), columnSlot: slot(columnSlot), table, sign });
  header.rolePairs.forEach((rp, g) => {
    const a = ROLES.indexOf(rp.first), b = ROLES.indexOf(rp.second);
    if (a === b) out.push(term(a, 5 + a, g, 1));
    else if (rp.enemy) out.push(term(a, 5 + b, g, 1), term(5 + a, b, g, -1));
    else out.push(term(a, b, g, 1), term(5 + a, 5 + b, g, -1));
  });
  return out;
}

export class PairwiseModel implements ValueModel {
  readonly kind: ModelKind = "pairwise";
  readonly version: string;
  readonly header: BundleHeader;
  readonly champions: readonly Champion[];
  readonly patches: readonly string[];
  readonly servers: readonly string[];
  readonly latestPatch: string;
  readonly tableBytes: number;

  readonly #K: number;
  readonly #G: number;
  readonly #slope: number;
  readonly #S: Float32Array;
  readonly #T: Float32Array;
  readonly #patchStride: number;
  readonly #NS: Uint32Array;
  readonly #NT: Uint32Array;
  readonly #roleGames: Float64Array;
  readonly #codes: Map<string, ChampionCode>;
  readonly #pairs: readonly PairTerm[];
  readonly #partners: readonly (readonly Partner[])[];

  constructor(bundle: Bundle) {
    const h = bundle.header;
    this.header = h;
    this.version = h.version;
    this.champions = h.champions;
    this.patches = h.patches;
    this.servers = h.servers;
    this.latestPatch = h.patches[h.patches.length - 1]!;
    this.#K = h.champions.length;
    this.#G = h.rolePairs.length;
    this.#slope = h.slope;
    this.#S = bundle.strength;
    this.#T = bundle.pairs;
    this.#patchStride = bundle.pairsPerPatch ? this.#G * this.#K * this.#K : 0;
    this.#NS = bundle.strengthSupport;
    this.#NT = bundle.support;
    const K = this.#K, P = h.patches.length;
    this.#roleGames = new Float64Array(5 * K);
    for (let p = 0; p < P; p++) for (let x = 0; x < 5 * K; x++) this.#roleGames[x]! += this.#NS[p * 5 * K + x]!;
    this.#codes = new Map();
    for (const c of h.champions) for (const alias of [c.key, c.name]) this.#codes.set(plain(alias), c.code as ChampionCode);
    this.#pairs = pairTerms(h);
    this.#partners = SLOTS.map((_, s) =>
      this.#pairs
        .filter((t) => t.rowSlot === s || t.columnSlot === s)
        .map((t): Partner => (t.rowSlot === s ? { other: t.columnSlot, table: t.table, sign: t.sign, readsRow: true } : { other: t.rowSlot, table: t.table, sign: t.sign, readsRow: false })),
    );
    this.tableBytes = this.#S.byteLength + this.#T.byteLength + this.#NS.byteLength + this.#NT.byteLength + this.#roleGames.byteLength;
  }

  champion(nameOrKey: string): ChampionCode {
    const code = this.#codes.get(plain(nameOrKey));
    if (code === undefined) {
      throw new EngineInputError(`unknown champion ${JSON.stringify(nameOrKey)}; this model knows ${this.#K} champions of patches ${this.patches[0]} to ${this.latestPatch}`);
    }
    return code;
  }

  #code(who: string | number): ChampionCode {
    if (typeof who === "string") return this.champion(who);
    if (!Number.isInteger(who) || who < 0 || who >= this.#K) throw new EngineInputError(`champion code ${who} is outside the model`);
    return who as ChampionCode;
  }

  draft(picks: DraftPicks, context: DraftContext): Draft {
    const patch = this.patches.indexOf(context.patch);
    if (patch < 0) throw new EngineInputError(`patch ${JSON.stringify(context.patch)} is outside the model, which describes ${this.patches.join(", ")}`);
    const name = context.server ?? null;
    const server = name === null ? null : this.servers.indexOf(name);
    if (server === -1) throw new EngineInputError(`unknown server ${JSON.stringify(name)}; expected one of ${this.servers.join(", ")} or null`);
    const board: (ChampionCode | null)[] = new Array<ChampionCode | null>(N_SLOTS).fill(null);
    for (const [slot, who] of Object.entries(picks)) {
      if (who === undefined) continue;
      board[parseSlot(slot)] = this.#code(who);
    }
    return this.#checked({ model: this.version, picks: board, patch, server });
  }

  withPick(draft: Draft, slot: Slot, champion: ChampionCode | string | null): Draft {
    this.#valid(draft);
    const picks = draft.picks.slice();
    picks[slotIndex(slot)] = champion === null ? null : this.#code(champion);
    return this.#checked({ ...draft, picks });
  }

  #checked(d: Draft): Draft {
    this.#valid(d);
    return Object.freeze({ ...d, picks: Object.freeze(d.picks.slice()) });
  }

  /** Every scoring call checks its draft again, as value.py does: a Draft can arrive forged or through postMessage. */
  #valid(d: Draft): void {
    if (d.model !== this.version) throw new EngineInputError(`this draft was made by model ${d.model}, not ${this.version}; make it again with this model's draft()`);
    if (!Array.isArray(d.picks) || d.picks.length !== N_SLOTS) throw new EngineInputError(`a draft has ${N_SLOTS} slots`);
    if (!Number.isInteger(d.patch) || d.patch < 0 || d.patch >= this.patches.length) throw new EngineInputError(`patch code ${d.patch} is outside the model`);
    if (d.server !== null && (!Number.isInteger(d.server) || d.server < 0 || d.server >= this.servers.length)) {
      throw new EngineInputError(`server code ${d.server} is outside the model`);
    }
    for (let i = 0; i < N_SLOTS; i++) {
      const c = d.picks[i];
      if (c == null) continue;
      if (!Number.isInteger(c) || c < 0 || c >= this.#K) throw new EngineInputError(`champion code ${c} is outside the model`);
      for (let j = 0; j < i; j++) if (d.picks[j] === c) throw new EngineInputError(`${this.champions[c]!.name} is picked twice`);
    }
  }

  baseline(draft: Draft): number {
    return draft.server === null ? this.header.baseline.unknownServer : this.header.baseline.logOddsByServer[draft.server]!;
  }

  #pairBase(patch: number): number {
    return patch * this.#patchStride;
  }

  logOdds(draft: Draft): number {
    this.#valid(draft);
    const c = draft.picks, K = this.#K, S = this.#S, T = this.#T;
    const sBase = draft.patch * 5 * K, tBase = this.#pairBase(draft.patch);
    let total = 0;
    for (let s = 0; s < N_SLOTS; s++) {
      const who = c[s];
      if (who != null) total += (s < 5 ? 1 : -1) * S[sBase + (s % 5) * K + who]!;
    }
    for (const { rowSlot: i, columnSlot: j, table: g, sign } of this.#pairs) {
      const a = c[i], b = c[j];
      if (a != null && b != null) total += sign * T[tBase + (g * K + a) * K + b]!;
    }
    return this.baseline(draft) + this.#slope * total;
  }

  candidates(draft: Draft, slot: Slot): Float64Array {
    this.#valid(draft);
    const s = slotIndex(slot), K = this.#K, S = this.#S, T = this.#T;
    const out = new Float64Array(K);
    const sign = s < 5 ? 1 : -1, sBase = (draft.patch * 5 + (s % 5)) * K, tBase = this.#pairBase(draft.patch);
    for (let x = 0; x < K; x++) out[x] = sign * S[sBase + x]!;
    for (const p of this.#partners[s]!) {
      const who = draft.picks[p.other];
      if (who == null) continue;
      const base = tBase + p.table * K * K;
      if (p.readsRow) for (let x = 0; x < K; x++) out[x] = out[x]! + p.sign * T[base + x * K + who]!;
      else for (let x = 0, o = base + who * K; x < K; x++) out[x] = out[x]! + p.sign * T[o + x]!;
    }
    for (let x = 0; x < K; x++) out[x] = this.#slope * out[x]!;
    draft.picks.forEach((c, j) => {
      if (c != null && j !== s) out[c] = NaN;
    });
    return out;
  }

  support(draft: Draft, slot: Slot): Support {
    this.#valid(draft);
    const s = slotIndex(slot), r = s % 5, K = this.#K;
    const lambdaS = this.header.penalties.strength, lambdaT = this.header.penalties.pair;
    const roleGames = this.#roleGames.slice(r * K, (r + 1) * K);
    const patchGames = new Float64Array(K), fewest = roleGames.slice(), unseen = new Float64Array(K), variance = new Float64Array(K);
    for (let x = 0; x < K; x++) {
      patchGames[x] = this.#NS[(draft.patch * 5 + r) * K + x]!;
      variance[x] = 1 / (patchGames[x]! / 4 + lambdaS);
    }
    for (const p of this.#partners[s]!) {
      const who = draft.picks[p.other];
      if (who == null) continue;
      const base = p.table * K * K, lambda = lambdaT[p.table]!;
      for (let x = 0; x < K; x++) {
        const n = this.#NT[p.readsRow ? base + x * K + who : base + who * K + x]!;
        if (n < fewest[x]!) fewest[x] = n;
        if (n === 0) unseen[x]! += 1;
        variance[x] = variance[x]! + 1 / (n / 4 + lambda);
      }
    }
    const heuristicSE = new Float64Array(K);
    for (let x = 0; x < K; x++) heuristicSE[x] = this.#slope * Math.sqrt(variance[x]!);
    return { roleGames, patchGames, fewestPairGames: fewest, unseenPairs: unseen, heuristicSE };
  }

  terms(draft: Draft): Term[] {
    this.#valid(draft);
    const c = draft.picks, K = this.#K, slope = this.#slope, h = this.header;
    const sBase = draft.patch * 5 * K, tBase = this.#pairBase(draft.patch);
    const out: Term[] = [{ kind: "baseline", value: this.baseline(draft) }];
    for (let s = 0; s < N_SLOTS; s++) {
      const who = c[s];
      if (who == null) continue;
      const n = this.#NS[sBase + (s % 5) * K + who]!;
      out.push({
        kind: "strength", slot: SLOTS[s]!, champion: who,
        value: (s < 5 ? slope : -slope) * this.#S[sBase + (s % 5) * K + who]!,
        games: n, heuristicSE: (slope * (n / 4 + h.penalties.strength) ** -0.5) as HeuristicSE,
      });
    }
    for (const { rowSlot: i, columnSlot: j, table: g, sign } of this.#pairs) {
      const a = c[i], b = c[j];
      if (a == null || b == null) continue;
      const n = this.#NT[(g * K + a) * K + b]!;
      const rp = h.rolePairs[g]!;
      out.push({
        kind: "pair", relation: rp.enemy ? "matchup" : "synergy", sameRole: rp.first === rp.second,
        slots: [SLOTS[i]!, SLOTS[j]!], champions: [a, b],
        value: slope * sign * this.#T[tBase + (g * K + a) * K + b]!,
        games: n, heuristicSE: (slope * (n / 4 + h.penalties.pair[g]!) ** -0.5) as HeuristicSE,
      });
    }
    return out;
  }
}

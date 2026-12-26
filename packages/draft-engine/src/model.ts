import { decodeBundle, verifyBundle, type Bundle, type BundleHeader, type Champion, type ModelKind } from "./bundle.ts";
import type { ChampionCode, Draft, Slot, SlotName } from "./draft.ts";
import { PairwiseModel } from "./pairwise.ts";

/**
 * A rule-of-thumb scale for a term's sampling error, from the factorization penalties.
 * It is not a calibrated uncertainty of the ensemble's forecast. Show it as "thin evidence", never as an interval.
 */
export type HeuristicSE = number & { readonly __brand: "HeuristicSE" };

/** One contribution to blue's log-odds. The terms of a draft add up to its log-odds. */
export type Term =
  | { readonly kind: "baseline"; readonly value: number }
  | {
      readonly kind: "strength";
      readonly slot: SlotName;
      readonly champion: ChampionCode;
      readonly value: number;
      readonly games: number;
      readonly heuristicSE: HeuristicSE;
    }
  | {
      readonly kind: "pair";
      readonly relation: "synergy" | "matchup";
      /** two opponents in the same role, such as top against top or support against support */
      readonly sameRole: boolean;
      readonly slots: readonly [SlotName, SlotName];
      readonly champions: readonly [ChampionCode, ChampionCode];
      readonly value: number;
      /** training games behind the pair; 0 means its value is an estimate from the two champions, not a record */
      readonly games: number;
      readonly heuristicSE: HeuristicSE;
    };

/** Per champion, for one slot, in champion-code order. */
export interface Support {
  /** training games in the slot's role over every patch */
  readonly roleGames: Float64Array;
  /** training games in the slot's role on the draft's patch */
  readonly patchGames: Float64Array;
  /** the fewest training games behind any of its pairs with the visible picks (role games when none is visible) */
  readonly fewestPairGames: Float64Array;
  readonly unseenPairs: Float64Array;
  /** the rule-of-thumb error scale of candidates(); see HeuristicSE */
  readonly heuristicSE: Float64Array;
}

export interface DraftContext {
  /** one of the model's patches; the model describes no other */
  readonly patch: string;
  /** one of the model's servers; null or absent means the average server */
  readonly server?: string | null;
}

/** Picks by slot name, each a champion name, key or code. */
export type DraftPicks = Readonly<Partial<Record<SlotName, string | number>>>;

/**
 * Every score is for blue: for a red slot the best candidate has the most negative score. A model never ranks, filters
 * or knows about bans.
 */
export interface ValueModel {
  readonly kind: ModelKind;
  readonly version: string;
  readonly header: BundleHeader;
  readonly champions: readonly Champion[];
  readonly patches: readonly string[];
  readonly servers: readonly string[];
  readonly latestPatch: string;
  readonly tableBytes: number;
  champion(nameOrKey: string): ChampionCode;
  draft(picks: DraftPicks, context: DraftContext): Draft;
  withPick(draft: Draft, slot: Slot, champion: ChampionCode | string | null): Draft;
  baseline(draft: Draft): number;
  logOdds(draft: Draft): number;
  /** (K) the change in blue's log-odds from each champion in slot, given the other visible picks; NaN for a champion visible elsewhere */
  candidates(draft: Draft, slot: Slot): Float64Array;
  terms(draft: Draft): Term[];
  support(draft: Draft, slot: Slot): Support;
}

const READERS = {
  pairwise: (b: Bundle): ValueModel => new PairwiseModel(b),
} satisfies Record<ModelKind, (b: Bundle) => ValueModel>;

export function modelFromBundle(bundle: Bundle): ValueModel {
  return READERS[bundle.header.kind](bundle);
}

export interface LoadOptions {
  /** check the bundle's SHA-256 before reading it (default true); needs crypto.subtle */
  readonly verify?: boolean;
}

export async function loadModel(bytes: ArrayBuffer | ArrayBufferView, options: LoadOptions = {}): Promise<ValueModel> {
  if (options.verify ?? true) await verifyBundle(bytes);
  return modelFromBundle(decodeBundle(bytes));
}

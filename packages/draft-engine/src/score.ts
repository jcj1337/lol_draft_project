import { N_SLOTS, SLOTS, openSlots, slotIndex, type ChampionCode, type Draft, type Slot, type SlotName } from "./draft.ts";
import type { Term, ValueModel } from "./model.ts";

export function sigmoid(logOdds: number): number {
  return 1 / (1 + Math.exp(-logOdds));
}

/**
 * Blue's forecast for a draft. A partial draft is scored from its visible picks alone (an open slot counts as an
 * average pick), which docs/ENGINE_ARCHITECTURE.md §7 calls level 0. That method has not passed the hidden-slot
 * calibration test yet, so every partial score says it is provisional.
 */
export type DraftScore =
  | { readonly kind: "complete"; readonly logOdds: number; readonly probability: number }
  | {
      readonly kind: "partial";
      readonly logOdds: number;
      readonly probability: number;
      readonly visible: number;
      readonly open: readonly SlotName[];
      readonly method: "visible-terms";
      readonly provisional: true;
    };

export function scoreDraft(model: ValueModel, draft: Draft): DraftScore {
  const logOdds = model.logOdds(draft), probability = sigmoid(logOdds);
  const open = openSlots(draft);
  if (open.length === 0) return { kind: "complete", logOdds, probability };
  return { kind: "partial", logOdds, probability, visible: N_SLOTS - open.length, open, method: "visible-terms", provisional: true };
}

/** One visible champion's share of blue's log-odds: its strength and half of every pair it belongs to. */
export interface ChampionShare {
  readonly slot: SlotName;
  readonly champion: ChampionCode;
  readonly strength: number;
  readonly synergy: number;
  readonly matchup: number;
  readonly total: number;
}

/** A draft's log-odds for blue taken apart. baseline + strength + synergy + matchup is the log-odds, and so is baseline plus every champion's total. */
export interface Decomposition {
  readonly logOdds: number;
  readonly baseline: number;
  readonly strength: number;
  readonly synergy: number;
  readonly matchup: number;
  /** the part of matchup between two opponents in the same role; already inside matchup */
  readonly sameRoleMatchup: number;
  readonly champions: readonly ChampionShare[];
  readonly terms: readonly Term[];
}

export function decompose(model: ValueModel, draft: Draft): Decomposition {
  const terms = model.terms(draft);
  const shares = new Map<SlotName, { strength: number; synergy: number; matchup: number }>();
  let baseline = 0, strength = 0, synergy = 0, matchup = 0, sameRoleMatchup = 0;
  for (const t of terms) {
    switch (t.kind) {
      case "baseline":
        baseline += t.value;
        break;
      case "strength":
        strength += t.value;
        shares.set(t.slot, { strength: t.value, synergy: 0, matchup: 0 });
        break;
      case "pair": {
        if (t.relation === "synergy") synergy += t.value;
        else matchup += t.value;
        if (t.sameRole) sameRoleMatchup += t.value;
        for (const slot of t.slots) {
          const share = shares.get(slot)!;
          share[t.relation] += t.value / 2;
        }
        break;
      }
      default: {
        const unhandled: never = t;
        throw new Error(`unknown term ${JSON.stringify(unhandled)}`);
      }
    }
  }
  const champions = SLOTS.flatMap((slot, i): ChampionShare[] => {
    const share = shares.get(slot), champion = draft.picks[i];
    if (!share || champion == null) return [];
    return [{ slot, champion, ...share, total: share.strength + share.synergy + share.matchup }];
  });
  return { logOdds: model.logOdds(draft), baseline, strength, synergy, matchup, sameRoleMatchup, champions, terms };
}

/** The whole draft's log-odds and probability for blue with each champion in slot. NaN for a champion visible in another slot. */
export interface Substitutions {
  readonly slot: SlotName;
  readonly current: ChampionCode | null;
  readonly logOdds: Float64Array;
  readonly probability: Float64Array;
}

export function substitutions(model: ValueModel, draft: Draft, slot: Slot): Substitutions {
  const s = slotIndex(slot);
  const base = model.logOdds(model.withPick(draft, s, null));
  const logOdds = model.candidates(draft, s);
  const probability = new Float64Array(logOdds.length);
  for (let x = 0; x < logOdds.length; x++) {
    logOdds[x] = base + logOdds[x]!;
    probability[x] = sigmoid(logOdds[x]!);
  }
  return { slot: SLOTS[s]!, current: draft.picks[s] ?? null, logOdds, probability };
}

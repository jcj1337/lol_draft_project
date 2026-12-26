export const ROLES = ["top", "jungle", "mid", "adc", "support"] as const;
export const SIDES = ["blue", "red"] as const;
export const SLOTS = [
  "blue top", "blue jungle", "blue mid", "blue adc", "blue support",
  "red top", "red jungle", "red mid", "red adc", "red support",
] as const;
export const N_SLOTS = 10;

export type Role = (typeof ROLES)[number];
export type Side = (typeof SIDES)[number];
export type SlotName = (typeof SLOTS)[number];
export type SlotIndex = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9;
export type Slot = SlotName | SlotIndex;

export type ChampionCode = number & { readonly __brand: "ChampionCode" };

/**
 * Ten slots in SLOTS order, each a champion code or null, at one of the model's patches and servers.
 * It is a plain object, so it crosses a Worker boundary by structured clone.
 */
export interface Draft {
  readonly model: string;
  readonly picks: readonly (ChampionCode | null)[];
  readonly patch: number;
  readonly server: number | null;
}

/** Bad input from a caller: an unknown champion, slot, patch or server, a champion picked twice, another model's draft. */
export class EngineInputError extends Error {
  override name = "EngineInputError";
}

export function parseSlot(slot: string | number): SlotIndex {
  const i = typeof slot === "number" ? slot : (SLOTS as readonly string[]).indexOf(slot);
  if (!Number.isInteger(i) || i < 0 || i >= N_SLOTS) {
    throw new EngineInputError(`unknown slot ${JSON.stringify(slot)}; expected 0 to 9 or one of ${SLOTS.join(", ")}`);
  }
  return i as SlotIndex;
}

export function slotIndex(slot: Slot): SlotIndex {
  return parseSlot(slot);
}

export function sideOf(slot: Slot): Side {
  return slotIndex(slot) < 5 ? "blue" : "red";
}

export function roleOf(slot: Slot): Role {
  return ROLES[slotIndex(slot) % 5]!;
}

/** +1 for a blue slot, -1 for a red one: the sign a slot's own team gives to blue's log-odds. */
export function slotSign(slot: Slot): 1 | -1 {
  return slotIndex(slot) < 5 ? 1 : -1;
}

export function forSide(side: Side, blueValue: number): number {
  return side === "blue" ? blueValue : -blueValue;
}

export function openSlots(draft: Draft): SlotName[] {
  return SLOTS.filter((_, i) => draft.picks[i] === null);
}

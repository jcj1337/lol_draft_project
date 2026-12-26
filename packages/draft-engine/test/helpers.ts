import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { decodeBundle, modelFromBundle, type ValueModel } from "../src/index.ts";
import type { ParityFile } from "./parity.ts";

export const FIXTURES = fileURLToPath(new URL("./fixtures/", import.meta.url));
export const EXPORTS = fileURLToPath(new URL("../../../outputs/browser/", import.meta.url));

export function readBytes(path: string): Uint8Array {
  return new Uint8Array(readFileSync(path));
}

export function fixture(name: "synthetic-f1" | "synthetic-f2"): { bytes: Uint8Array; model: ValueModel; parity: ParityFile } {
  const bytes = readBytes(`${FIXTURES}${name}.bin`);
  return { bytes, model: modelFromBundle(decodeBundle(bytes)), parity: JSON.parse(readFileSync(`${FIXTURES}${name}.parity.json`, "utf-8")) };
}

export function exportedModels(): string[] {
  if (!existsSync(EXPORTS)) return [];
  return ["m6stack70-1619-1623-cdc26f8d", "m52f-shared-1619-1623-0bdbd875", "lr3-1619-1623-aeafc9cd"].filter(
    (v) => existsSync(`${EXPORTS}${v}.bin`) && existsSync(`${EXPORTS}${v}.parity.json`),
  );
}

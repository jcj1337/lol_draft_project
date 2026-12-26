import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { loadModel } from "../src/index.ts";
import { EXPORTS, exportedModels, fixture, readBytes } from "./helpers.ts";
import { compareWithPython, type ParityResult } from "./parity.ts";

const TOL = 1e-12;

function assertParity(r: ParityResult, vectorTolerance: number) {
  assert.equal(r.termMismatches, 0, "every term matches Python's in kind, slots, champions and order");
  assert.equal(r.countMismatches, 0, "every game count matches Python's exactly");
  assert.equal(r.nanMismatches, 0, "candidates are NaN exactly where Python's are");
  for (const [k, v] of Object.entries(r.maxAbs)) assert.ok(v <= TOL, `${k} within ${TOL} of Python, got ${v}`);
  assert.ok(r.vectors.maxAbsProbability <= vectorTolerance, `test vectors within ${vectorTolerance}, got ${r.vectors.maxAbsProbability}`);
  assert.ok(r.drafts.complete > 0 && r.drafts.partial > 0, "both complete and partial drafts were compared");
}

describe("parity with the Python engine", () => {
  for (const name of ["synthetic-f1", "synthetic-f2"] as const) {
    it(`${name}: every answer equals src/engine/value.py's`, () => {
      const { model, parity } = fixture(name);
      assertParity(compareWithPython(model, parity), 1e-15);
    });
  }

  const real = exportedModels();
  it("real exported models, when this machine has them", { skip: real.length === 0 && "no exported bundle in outputs/browser" }, async () => {
    for (const version of real) {
      const model = await loadModel(readBytes(`${EXPORTS}${version}.bin`));
      assert.equal(model.version, version);
      const r = compareWithPython(model, JSON.parse(readFileSync(`${EXPORTS}${version}.parity.json`, "utf-8")));
      assertParity(r, 1e-6);
    }
  });
});

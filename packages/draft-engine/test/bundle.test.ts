import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { BundleError, decodeBundle, loadModel, modelFromBundle, verifyBundle } from "../src/index.ts";
import { fixture } from "./helpers.ts";

const { bytes } = fixture("synthetic-f2");

function changed(at: number, byte: number): Uint8Array {
  const copy = bytes.slice();
  copy[at] = byte;
  return copy;
}

describe("the bundle", () => {
  it("decodes the header and the four tables with their shapes", () => {
    const b = decodeBundle(bytes);
    assert.equal(b.header.version, "synthetic-f2");
    assert.equal(b.header.kind, "pairwise");
    assert.equal(b.header.source.format, 2);
    assert.deepEqual(b.header.patches, ["9.0", "9.1", "9.2"]);
    assert.equal(b.strength.length, 3 * 5 * 14);
    assert.equal(b.pairs.length, 3 * 25 * 14 * 14);
    assert.equal(b.pairsPerPatch, true);
    assert.equal(b.support.length, 25 * 14 * 14);
    assert.equal(decodeBundle(fixture("synthetic-f1").bytes).pairsPerPatch, false);
  });

  it("views the bytes it was given instead of copying them", () => {
    const b = decodeBundle(bytes);
    assert.equal(b.pairs.buffer, bytes.buffer);
  });

  it("verifies its SHA-256 and refuses any changed byte", async () => {
    await verifyBundle(bytes);
    for (const at of [20, Math.floor(bytes.length / 2), bytes.length - 1]) {
      await assert.rejects(verifyBundle(changed(at, bytes[at]! ^ 1)), BundleError);
    }
    await assert.rejects(loadModel(changed(bytes.length - 40, bytes[bytes.length - 40]! ^ 1)), BundleError);
  });

  it("refuses another file, another container, a truncated file and an unknown kind", () => {
    assert.throws(() => decodeBundle(changed(0, 0x58)), /magic/);
    assert.throws(() => decodeBundle(changed(8, 2)), /container 2/);
    assert.throws(() => decodeBundle(bytes.subarray(0, 1000)), BundleError);
    const text = new TextDecoder().decode(bytes);
    const at = text.indexOf('"kind":"pairwise"') + 7;
    const other = bytes.slice();
    other.set(new TextEncoder().encode('"neuralxx"'), at);
    assert.throws(() => decodeBundle(other), /header field kind/);
  });

  it("reads bytes at an offset that typed arrays cannot view, by copying them", () => {
    const shifted = new Uint8Array(bytes.length + 1);
    shifted.set(bytes, 1);
    const a = modelFromBundle(decodeBundle(bytes)), b = modelFromBundle(decodeBundle(shifted.subarray(1)));
    const d = a.draft({ "blue mid": 3, "red mid": 7 }, { patch: "9.1", server: "S2" });
    assert.equal(b.logOdds(b.draft({ "blue mid": 3, "red mid": 7 }, { patch: "9.1", server: "S2" })), a.logOdds(d));
  });
});

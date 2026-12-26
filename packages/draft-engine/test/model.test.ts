import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  EngineInputError, SLOTS, decompose, forSide, roleOf, scoreDraft, sideOf, sigmoid, substitutions,
  type ChampionCode, type Draft, type SlotName, type ValueModel,
} from "../src/index.ts";
import { fixture } from "./helpers.ts";

const TOL = 1e-12;
const models = { f1: fixture("synthetic-f1").model, f2: fixture("synthetic-f2").model };

function draftOf(model: ValueModel, codes: (number | null)[], patch = model.latestPatch, server: string | null = model.servers[1]!): Draft {
  const picks: Partial<Record<SlotName, number>> = {};
  codes.forEach((c, i) => {
    if (c !== null) picks[SLOTS[i]!] = c;
  });
  return model.draft(picks, { patch, server });
}

const full = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const partial = [0, null, 2, null, 4, 5, null, 7, null, 9];

describe("the value model", () => {
  for (const [name, model] of Object.entries(models)) {
    it(`${name}: an empty draft is the server's baseline, and an unnamed server is the average one`, () => {
      assert.equal(model.logOdds(model.draft({}, { patch: model.latestPatch, server: "S2" })), model.header.baseline.logOddsByServer[1]);
      assert.equal(model.logOdds(model.draft({}, { patch: model.latestPatch })), model.header.baseline.unknownServer);
    });

    it(`${name}: swapping the teams negates everything but the baseline`, () => {
      for (const codes of [full, partial]) {
        const d = draftOf(model, codes), swapped = draftOf(model, [...codes.slice(5), ...codes.slice(0, 5)]);
        const base = model.baseline(d);
        assert.ok(Math.abs((model.logOdds(swapped) - base) + (model.logOdds(d) - base)) < TOL);
      }
    });

    it(`${name}: a candidate's score is the change from leaving its slot open, for every champion and slot`, () => {
      const d = draftOf(model, partial);
      for (let s = 0; s < 10; s++) {
        const open = model.logOdds(model.withPick(d, SLOTS[s]!, null));
        const cand = model.candidates(d, SLOTS[s]!);
        cand.forEach((x, c) => {
          const elsewhere = d.picks.some((p, j) => p === c && j !== s);
          if (elsewhere) return assert.ok(Number.isNaN(x), "a champion visible in another slot has no score");
          const rescored = model.logOdds(model.withPick(d, SLOTS[s]!, c as ChampionCode));
          assert.ok(Math.abs(open + x - rescored) < TOL, `slot ${s}, champion ${c}`);
        });
      }
    });

    it(`${name}: substitutions equal rescoring every substituted draft`, () => {
      const d = draftOf(model, full);
      const sub = substitutions(model, d, "red jungle");
      assert.equal(sub.current, 6);
      sub.logOdds.forEach((z, c) => {
        if (Number.isNaN(z)) return;
        const rescored = model.logOdds(model.withPick(d, "red jungle", c as ChampionCode));
        assert.ok(Math.abs(z - rescored) < TOL);
        assert.ok(Math.abs(sub.probability[c]! - sigmoid(rescored)) < TOL);
      });
      assert.ok(Math.abs(sub.logOdds[6]! - model.logOdds(d)) < TOL, "the current pick's substitution is the draft itself");
    });

    it(`${name}: a decomposition adds up two ways, by kind and by champion`, () => {
      for (const codes of [full, partial]) {
        const d = draftOf(model, codes);
        const parts = decompose(model, d);
        assert.ok(Math.abs(parts.baseline + parts.strength + parts.synergy + parts.matchup - parts.logOdds) < TOL);
        const byChampion = parts.champions.reduce((a, c) => a + c.total, parts.baseline);
        assert.ok(Math.abs(byChampion - parts.logOdds) < TOL);
        assert.equal(parts.champions.length, codes.filter((c) => c !== null).length);
        const sameRole = parts.terms.filter((t) => t.kind === "pair" && t.sameRole);
        assert.equal(sameRole.length, [0, 1, 2, 3, 4].filter((r) => codes[r] !== null && codes[r + 5] !== null).length);
      }
    });

    it(`${name}: a complete draft is scored plainly and a partial one says it is provisional`, () => {
      const c = scoreDraft(model, draftOf(model, full));
      assert.equal(c.kind, "complete");
      const p = scoreDraft(model, draftOf(model, partial));
      assert.equal(p.kind, "partial");
      if (p.kind === "partial") {
        assert.equal(p.provisional, true);
        assert.equal(p.visible, 6);
        assert.deepEqual(p.open, ["blue jungle", "blue adc", "red jungle", "red adc"]);
      }
    });
  }

  it("format 1 reads one pair table on every patch, format 2 one per patch", () => {
    const pairOnly = (m: ValueModel, patch: string) => {
      const d = draftOf(m, [0, null, null, null, null, 5, null, null, null, null], patch);
      return decompose(m, d).matchup;
    };
    assert.equal(pairOnly(models.f1, "9.0"), pairOnly(models.f1, "9.1"));
    assert.notEqual(pairOnly(models.f2, "9.0"), pairOnly(models.f2, "9.1"));
  });

  it("support counts games and names unplayed pairs, and its error scale is labelled heuristic", () => {
    const m = models.f2;
    const d = draftOf(m, partial);
    const s = m.support(d, "blue jungle");
    const terms = m.terms(m.withPick(d, "blue jungle", 11 as ChampionCode)).filter((t) => t.kind === "pair" && t.slots.includes("blue jungle"));
    const games = terms.map((t) => (t.kind === "pair" ? t.games : -1));
    assert.equal(s.fewestPairGames[11], Math.min(...games));
    assert.equal(s.unseenPairs[11], games.filter((g) => g === 0).length);
    assert.ok(s.heuristicSE.every((x) => x > 0));
  });

  it("refuses bad input with EngineInputError", () => {
    const m = models.f2;
    const d = draftOf(m, partial);
    assert.throws(() => m.champion("Nobody"), EngineInputError);
    assert.throws(() => m.draft({ "blue mid": 1, "red mid": 1 }, { patch: "9.0" }), /picked twice/);
    assert.throws(() => m.draft({}, { patch: "16.23" }), /outside the model/);
    assert.throws(() => m.draft({}, { patch: "9.0", server: "XX" }), /unknown server/);
    assert.throws(() => m.draft({ "blue mid": 99 }, { patch: "9.0" }), /outside the model/);
    assert.throws(() => m.candidates(d, "blue center" as SlotName), /unknown slot/);
    assert.throws(() => m.withPick(d, "blue jungle", 0 as ChampionCode), /picked twice/);
    assert.throws(() => models.f1.logOdds(d), /made by model synthetic-f2/);
  });

  it("checks every draft it is given again, so a forged or posted draft cannot read outside the tables", () => {
    const m = models.f2;
    const d = draftOf(m, partial);
    const forged = (change: Partial<Draft>): Draft => ({ ...d, ...change });
    assert.throws(() => m.logOdds(forged({ patch: 99 })), /patch code 99/);
    assert.throws(() => m.candidates(forged({ server: 7 }), 1), /server code 7/);
    assert.throws(() => m.terms(forged({ picks: [...d.picks.slice(0, 9), 999 as ChampionCode] })), /champion code 999/);
    assert.throws(() => m.support(forged({ picks: d.picks.slice(0, 9) }), 1), /10 slots/);
    assert.throws(() => m.logOdds(forged({ picks: [0, 0, null, null, null, null, null, null, null, null] as ChampionCode[] })), /picked twice/);
    assert.equal(m.logOdds(forged({})), m.logOdds(d));
  });

  it("finds champions by name or key, ignoring case, spaces and punctuation", () => {
    const m = models.f2;
    assert.equal(m.champion("champ 3"), 3);
    assert.equal(m.champion("CHAMP3"), 3);
    assert.equal(m.champion("Champ-3"), 3);
  });

  it("drafts are frozen and survive structured cloning, as they must to cross a Worker boundary", () => {
    const m = models.f2;
    const d = draftOf(m, partial);
    assert.ok(Object.isFrozen(d) && Object.isFrozen(d.picks));
    const copy = structuredClone(d);
    assert.equal(m.logOdds(copy), m.logOdds(d));
    assert.deepEqual(structuredClone(m.candidates(d, 1)), m.candidates(d, 1));
  });

  it("slot helpers give the side, role and a side's view of blue's numbers", () => {
    assert.equal(sideOf("red adc"), "red");
    assert.equal(roleOf(8), "adc");
    assert.equal(forSide("red", 0.25), -0.25);
    assert.equal(forSide("blue", 0.25), 0.25);
  });
});

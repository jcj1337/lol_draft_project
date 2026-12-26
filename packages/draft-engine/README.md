# @lol-draft/engine

Drafting-engine inference for browsers, Web Workers and Node, with no runtime dependencies and no framework. It loads a model bundle exported from a research artifact and answers the engine's questions: a draft's win probability for blue, the change each champion would make in a slot, and an exact breakdown into strengths, synergies and matchups.

The design, the mathematics and the benchmarks are in [`docs/architecture/08-browser-inference.md`](../../docs/architecture/08-browser-inference.md).

## Use

```ts
import { loadModel, scoreDraft, decompose, substitutions } from "@lol-draft/engine";

const bytes = await (await fetch("/models/m6stack70-1619-1623-cdc26f8d.bin")).arrayBuffer();
const model = await loadModel(bytes); // checks the SHA-256, then reads the tables in place

const draft = model.draft({ "blue mid": "Vex", "red mid": "Yasuo" }, { patch: "16.23", server: "EUW1" });
scoreDraft(model, draft);              // { kind: "partial", probability, provisional: true, open: [...] }
model.candidates(draft, "blue adc");   // Float64Array: change in blue's log-odds per champion code, NaN if taken
substitutions(model, draft, "red top"); // the whole draft's probability with each champion in that slot
decompose(model, model.withPick(draft, "blue adc", "Lucian")); // strengths, synergies, matchups, per-champion shares
```

- **Every number is for blue.** For a red slot, the best candidate has the most negative change. `forSide("red", x)` flips it.
- **Partial drafts are provisional.** An open slot counts as an average pick, a method not yet validated on hidden slots. `scoreDraft` says so in its result type.
- **`heuristicSE` is not a confidence interval.** It is a rule-of-thumb scale from the factorization's penalties, kept to flag thin evidence.
- **Bad input throws `EngineInputError`;** a damaged or foreign file throws `BundleError`.
- **A model never ranks, filters or knows about bans.** Those belong to the layer above it.

## In a Web Worker

The library touches no DOM. Fetch and load inside the Worker, then post drafts in and numbers out. A `Draft` is a frozen plain object and every result is a plain object or a typed array, so both cross the boundary by structured clone, and typed arrays can be transferred.

```ts
// worker.ts
import { loadModel, type Draft, type Slot } from "@lol-draft/engine";
const model = loadModel(await (await fetch("/models/m6stack70-1619-1623-cdc26f8d.bin")).arrayBuffer());
self.onmessage = async (e: MessageEvent<{ draft: Draft; slot: Slot }>) => {
  const scores = (await model).candidates(e.data.draft, e.data.slot);
  postMessage(scores, { transfer: [scores.buffer] });
};
```

## Develop

```
npm ci
npm run typecheck   # the library, its tests and the benchmarks
npm test            # node --test, on the committed synthetic bundles; real models too when exported locally
npm run build       # dist/: ES modules and .d.ts
```

The tests compare every output with the Python engine's (`src/engine/value.py`) on committed synthetic bundles in `test/fixtures/`, which `python -m scripts.phase2.export_bundle --fixtures` writes. With real bundles exported to `outputs/browser/` (`python -m scripts.phase2.export_bundle --version <version>`), the same test also checks them. Benchmarks: `npm run bench:node`, `npm run bench:browser` (headless Edge or Chrome) and `npm run bench:report`.

Node 22.18 or later runs the TypeScript sources directly. The only dev dependencies are `typescript` and `@types/node`.

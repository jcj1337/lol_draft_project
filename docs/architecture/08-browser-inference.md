# Browser inference

[Architecture overview](README.md) · previous: [Compression and export](07-compression-and-export.md) · next: none

| | |
|---|---|
| What it is | [`packages/draft-engine/`](../../packages/draft-engine/), a TypeScript library that loads a model bundle and scores drafts in a browser, a Web Worker or Node. It has no runtime dependencies and knows no website framework. |
| Selected production candidate, K4 (`m6stack70-1619-1623-cdc26f8d`) | **Runs it.** K4 is Phase 2A's provisional browser candidate ([D-197](../ROADMAP.md#12-decision-log)). Its bundle is 18,005,536 bytes. |
| Predictive benchmark, K4T | **Not supported.** K4T has no table form. A future reranker would implement the same `ValueModel` interface with a network runtime. |
| Engine's loaded model (`m52f-shared-1619-1623-0bdbd875`) | **Also runs**, with the LR3 fallback: any additive pairwise artifact, format 1 or 2, exports to a bundle the library reads. `outputs/models/index.json` is unchanged. |
| Status | Built and verified in Phase 2A. No website and no deployment exist. |

**The gist.** The library does in TypeScript exactly what [`src/engine/value.py`](../../src/engine/value.py) does in Python, the same float64 operations in the same order. So its answers equal Python's: log-odds, terms and candidates differ by 0 on 400 drafts per model, in Edge and in Node (**established**, §6). It reads the tables in place from the downloaded file, holds 18.1 MB for K4, and scores one open slot's 173 candidates in about 9.5 µs in Edge (**established**, §7). Speed and memory do not limit the product. Partial-draft scores are provisional, and the error scale it reports is a heuristic, not a calibrated uncertainty (§4).

## 1. Where it sits

```mermaid
flowchart LR
    art["Artifact folder<br/>07"] --> exp["src/engine/bundle.py<br/>Python export"]
    exp --> bin["Bundle<br/>version.bin"]
    bin -->|"fetch once"| lib["packages/draft-engine<br/>THIS DOCUMENT"]
    lib --> ui["Future website<br/>main thread or Worker"]
    py["src/engine/value.py<br/>reference engine"] -.->|"parity files"| lib
```

## 2. Intuition

A chess engine in a browser has to search, so it needs speed. A drafting engine here does not search. Every question it answers is a sum of at most 55 numbers read from tables: 10 strengths and 45 pair effects. Scoring every champion for one slot is ten rows of 173 numbers added together. A phone can do that faster than it can draw the result.

So the hard parts are not speed. They are:

- **Trust.** The browser must give the same numbers as the Python code that was validated. The library ports the arithmetic exactly and tests every output against Python's.
- **Honesty.** Partial drafts and the error scale are less validated than complete-draft forecasts. The result types say so, so no screen can show them as more than they are.
- **Replaceability.** A better model must arrive as a new file, not a rewrite. The library reads any additive pairwise model, and a different kind of model would implement the same four questions.

## 3. Architecture

### Modules

```mermaid
flowchart TD
    index["index.ts<br/>public exports"]
    bundle["bundle.ts<br/>decodeBundle, verifyBundle<br/>BundleError"]
    draft["draft.ts<br/>SLOTS, ROLES, Draft<br/>EngineInputError"]
    model["model.ts<br/>ValueModel, Term, Support<br/>loadModel, modelFromBundle"]
    pairwise["pairwise.ts<br/>PairwiseModel"]
    score["score.ts<br/>scoreDraft, decompose,<br/>substitutions"]
    index --> bundle
    index --> draft
    index --> model
    index --> score
    model --> bundle
    model --> pairwise
    pairwise --> draft
    score --> model
    score --> draft
```

| Module | Owns | Never does |
|---|---|---|
| [`bundle.ts`](../../packages/draft-engine/src/bundle.ts) | The file format: magic bytes, container version, header parsing into typed domain objects, section bounds, zero-copy views, the SHA-256 check | Score anything |
| [`draft.ts`](../../packages/draft-engine/src/draft.ts) | Slots, sides, roles, the `Draft` type and slot parsing | Know any champion |
| [`model.ts`](../../packages/draft-engine/src/model.ts) | The `ValueModel` contract, the result types, and a registry from the bundle's `kind` to its reader | Hold tables |
| [`pairwise.ts`](../../packages/draft-engine/src/pairwise.ts) | The arithmetic of an additive pairwise model, ported from `value.py` | Rank, filter or know about bans |
| [`score.ts`](../../packages/draft-engine/src/score.ts) | Answers built from any `ValueModel`: draft scores, decompositions, substitutions | Read tables directly |

### Loading

```mermaid
sequenceDiagram
    participant App as Website or Worker
    participant Lib as draft-engine
    participant Net as Static host
    App->>Net: fetch version.bin
    Net-->>App: ArrayBuffer, 18.0 MB for K4
    App->>Lib: loadModel(bytes)
    Lib->>Lib: verifyBundle: SHA-256 of all but the last 32 bytes
    Lib->>Lib: decodeBundle: magic, container 1, header, section bounds
    Lib->>Lib: Float32Array and Uint32Array views, no copy
    Lib->>Lib: modelFromBundle: registry by kind
    Lib-->>App: ValueModel
    App->>Lib: model.draft(picks, patch, server)
    Lib-->>App: frozen Draft, checked once
```

### Scoring one click

```mermaid
flowchart LR
    picks["Picks by slot<br/>names or codes"] --> d["model.draft<br/>checks champions, patch,<br/>server, duplicates"]
    d --> draftObj["Draft<br/>10 codes or null,<br/>patch, server, model version"]
    draftObj --> lo["logOdds<br/>baseline + slope × sum"]
    draftObj --> cand["candidates(slot)<br/>strength row + up to 9 pair rows"]
    draftObj --> terms["terms<br/>baseline, strengths, pairs"]
    lo --> sd["scoreDraft<br/>complete or partial, provisional"]
    cand --> sub["substitutions<br/>whole-draft score per champion"]
    terms --> dec["decompose<br/>strength, synergy, matchup,<br/>per-champion shares"]
```

### Web Workers

```mermaid
sequenceDiagram
    participant Main as Page
    participant W as Worker
    Main->>W: postMessage(url)
    W->>W: fetch, loadModel, verify
    Main->>W: postMessage(draft, slot)
    W->>W: candidates(draft, slot)
    W-->>Main: Float64Array, transferred
```

The library uses no DOM API, only `fetch` (the caller's), `TextDecoder`, typed arrays and `crypto.subtle`. A `Draft` is a frozen plain object, and every result is a plain object or a typed array, so they cross a Worker boundary by structured clone. The benchmark loads K4 in a real module Worker in Edge, posts a draft across, and checks that the Worker's log-odds and candidates are identical to the main thread's, bit for bit (§7).

## 4. Mathematics

The log-odds for blue of a draft `D` with visible picks `c_i`:

```math
\eta(D) = b(\text{server}) + s \left( \sum_{i \in \text{visible}} \sigma_i \, S_{p, r(i)}[c_i] + \sum_{(i,j) \in \text{visible pairs}} \sigma_{ij} \, T_{p, g(i,j)}[c_i, c_j] \right), \qquad P(\text{blue}) = \frac{1}{1 + e^{-\eta}}
```

A candidate `c` in slot `k` changes only the terms that touch `k`. The library computes this for all 173 champions at once:

```math
\Delta_k(c) = s \left( \sigma_k \, S_{p, r(k)}[c] + \sum_{j \ne k,\ j \text{ visible}} \sigma_{kj} \, T_{p, g(k,j)}[c, c_j] \right)
```

**Substitution.** The whole draft with `c` in slot `k` is the draft with `k` open plus `Δ_k(c)`:

```math
\eta(D_{k \leftarrow c}) = \eta(D_{k \leftarrow \varnothing}) + \Delta_k(c)
```

`substitutions()` uses this identity: one leave-the-slot-open score and one `candidates()` call give the whole-draft forecast for every champion, about 10 table rows instead of 173 drafts. The tests check it against rescoring every substituted draft to 10⁻¹².

**Decomposition.** The terms add up to `η` exactly. `decompose()` groups them into strength, synergy (ally pairs) and matchup (enemy pairs, with same-role matchups such as top against top also given apart), and gives each visible champion a share:

```math
\phi_i = s \, \sigma_i S_{p,r(i)}[c_i] + \tfrac{1}{2} \sum_{j : (i,j) \text{ visible}} s \, \sigma_{ij} T_{p,g(i,j)}[c_i, c_j], \qquad b + \sum_i \phi_i = \eta(D)
```

In a model whose value is a sum of single and pair terms, splitting each pair equally between its two champions is exactly each champion's Shapley value. That makes the share a principled answer to "how much did this champion contribute?", not an arbitrary rule.

**The heuristic error scale.** For a term with `n` training games and penalty `λ`, and for a candidate as the sum over its terms:

```math
h_{\text{term}} = \frac{s}{\sqrt{n/4 + \lambda}}, \qquad h_k(c) = s \sqrt{\frac{1}{n_S/4 + \lambda_S} + \sum_{j} \frac{1}{n_{kj}(c)/4 + \lambda_{g(k,j)}}}
```

These come from the factorization's penalties ([03](03-matrix-factorization.md)). For K4 they are the engine's penalties, copied into its manifest, because the 70 networks have none. Nobody has checked them against held-out errors. They flag thin evidence. They are **not** a confidence interval for the ensemble's forecast, and the library types them as `HeuristicSE` so a caller cannot pass one where a calibrated uncertainty is expected.

**Partial drafts.** An open slot contributes nothing. In the pick-weighted gauge that is about an average pick, level 0 of [ENGINE_ARCHITECTURE §7](../ENGINE_ARCHITECTURE.md#7-partial-drafts). That method has not passed the hidden-slot calibration test, and the engine's constant makes an empty draft about 0.38 points too favourable to blue ([02](02-baseline-and-calibration.md)). `scoreDraft()` therefore returns a partial result with `provisional: true` and the list of open slots.

| Symbol | Meaning | Shape or range |
|---|---|---|
| `b(server)` | Blue's log-odds on the server when the drafts are even; the unknown-server value when no server is given | 15 values, and 1 |
| `s` | Calibration slope, 1 for K4 | scalar |
| `p` | Patch index | 0 to 4 |
| `r(i)` | Role of slot `i` | 0 to 4 |
| `g(i, j)` | Role-pair table of slots `i` and `j` | 0 to 24 |
| `σ_i`, `σ_ij` | +1 or −1: blue picks add, red picks subtract; for an enemy pair the table is read from blue's side | ±1 |
| `S` | Strength table | (5 patches, 5 roles, 173) |
| `T` | Pair tables, per patch in format 2 | (5, 25, 173, 173) |
| `n`, `λ` | Training games behind a cell, and its table's penalty | counts, positive reals |

## 5. Shapes, sizes and the public interface

| K4 bundle part | Shape | Bytes |
|---|---|---|
| Header (JSON) | 173 champions, 5 patches, 15 servers, 25 role pairs, 25 penalties | 13,261 |
| `strength` f32 | (5, 5, 173) | 17,300 |
| `pairs` f32 | (5, 25, 173, 173) | 14,964,500 |
| `strength_support` u32 | (5, 5, 173) | 17,300 |
| `support` u32 | (25, 173, 173) | 2,992,900 |
| Whole file, with padding and digest | | 18,005,536 |
| Gzip level 9, brotli quality 9 | | 14,769,166 and 14,735,631 ([`compression.jsonl`](../../outputs/browser/bench/compression.jsonl)) |

The layout is in [07, The browser bundle](07-compression-and-export.md#the-browser-bundle). Float32 tables from neural networks barely compress, so transfer size is about 82% of the file.

| Call | Returns | Notes |
|---|---|---|
| `loadModel(bytes, { verify })` | `Promise<ValueModel>` | Checks the SHA-256 unless `verify: false` |
| `decodeBundle(bytes)`, `verifyBundle(bytes)` | `Bundle`, `Promise<void>` | The two halves of loading, for callers that want them apart |
| `model.draft(picks, { patch, server })` | `Draft` | Champion by name, key or code; `server` absent means the average server |
| `model.withPick(draft, slot, champion or null)` | `Draft` | Immutable update |
| `model.logOdds(draft)`, `model.baseline(draft)` | `number` | Blue's log-odds; the baseline alone |
| `model.candidates(draft, slot)` | `Float64Array(173)` | Change in blue's log-odds per champion; NaN where the champion is visible elsewhere |
| `model.terms(draft)` | `Term[]` | Baseline, strengths, pairs tagged synergy or matchup, with `games` and `heuristicSE` |
| `model.support(draft, slot)` | `Support` | Role games, patch games, fewest pair games, unseen pairs, heuristic error scale |
| `scoreDraft(model, draft)` | `DraftScore` | `{ kind: "complete" }` or `{ kind: "partial", provisional: true, open }` |
| `decompose(model, draft)` | `Decomposition` | Totals by kind and Shapley shares per champion |
| `substitutions(model, draft, slot)` | `Substitutions` | Whole-draft log-odds and probability per champion |

Errors are typed: `EngineInputError` for bad input (an unknown champion, slot, patch or server, a duplicate, or a draft made by another model), `BundleError` for a file the library cannot read. A `Draft` records the version of the model that made it. Every scoring call checks the draft again, as `value.py` does: the version, the patch and server codes, every champion code and duplicates. A draft can arrive forged or through `postMessage`, and champion codes belong to one model's table, so an unchecked draft could read outside the tables.

## 6. Training vs inference, and parity

| Exists only offline | Ships to the browser |
|---|---|
| Everything in [01](01-data-and-training.md) to [06](06-ensembles-and-stacking.md), the artifact's provenance and test vectors, the `shared` part of M5.2F | The bundle: tables, support counts, baseline, slope, penalties, champion, patch and server names |
| The Python reference engine, `src/engine/value.py` | Its arithmetic, ported line for line |

**How parity is checked.** `python -m scripts.phase2.export_bundle` scores generated drafts with the Python engine: 0 to 10 visible picks, every patch, named and unnamed servers, and one candidate slot per draft. It writes every answer to a parity file. [`test/parity.ts`](../../packages/draft-engine/test/parity.ts) replays each draft in TypeScript and records the largest difference of each kind. CI runs this on two committed synthetic bundles, formats 1 and 2. Locally, and inside Edge during the benchmark, it also runs on every exported real model.

**Established** ([`report.md`](../../outputs/browser/bench/report.md), five Edge runs and one Node run per model, 400 drafts per model of which 364 are partial):

| Model | Log-odds | Probability | Terms | Candidates | Heuristic SE | Count, NaN, term mismatches | Training-code test vectors |
|---|---|---|---|---|---|---|---|
| K4, `m6stack70-1619-1623-cdc26f8d` | 0 | 5.6 × 10⁻¹⁷ | 0 | 0 | 0 | 0 | 7.4 × 10⁻⁹ in probability |
| `m52f-shared-1619-1623-0bdbd875` | 0 | 1.1 × 10⁻¹⁶ | 0 | 0 | 0 | 0 | 6.2 × 10⁻⁹ |
| `lr3-1619-1623-aeafc9cd` | 0 | 1.1 × 10⁻¹⁶ | 0 | 0 | 0 | 0 | 6.6 × 10⁻⁹ |

The probability differences are the last bit of `exp`, which JavaScript and numpy round differently. The test vectors hold the training code's float64 log-odds, so their difference is the float32 storage of the tables, the same as Python's own self-check. The tests also check behaviour that Python does not export: substitution equals rescoring, decompositions add up two ways, swapping teams negates everything but the baseline, and every kind of bad input is refused. Two deliberate breaks in the scorer (dropping the slope, miscounting unseen pairs) each failed the suite.

## 7. Benchmarks

**Established**, from [`outputs/browser/bench/report.md`](../../outputs/browser/bench/report.md) (raw runs in `browser.json` and `node.json`). Headless Edge 159 with cross-origin isolation on the project machine (i5-11600K, 12 logical cores), five fresh-profile launches per model. The machine was at about 20% CPU load from other programs. Every operation is timed in batches of at least 4 ms, 25 samples per run, over 256 generated legal drafts on every patch. The table gives the median of the five run medians and their range. Fetch is from 127.0.0.1, so it excludes the network.

| K4 in Edge | Median | Range over 5 runs |
|---|---|---|
| Fetch 18.0 MB from localhost | 28.7 ms | 25.3 to 45.7 |
| SHA-256 check | 14.1 ms | 13.5 to 16.0 |
| First decode and model build | 2.1 ms | |
| First `candidates()` call, cold | 0.23 ms | |
| Browser memory added (`measureUserAgentSpecificMemory`) | 18.1 MB | |
| Worker: fetch, verify and load | 41.5 ms, identical answers in all 5 runs | |
| `logOdds`, complete draft | 1.09 µs | 1.02 to 1.22 |
| `scoreDraft`, 4 visible picks | 0.97 µs | 0.86 to 1.04 |
| `candidates`, one open slot, 9 visible, drafts across all patches | 9.48 µs | 8.73 to 12.2 |
| The same, every draft on one patch | 5.15 µs | 4.50 to 5.38 |
| `candidates`, all 10 slots | 82.4 µs | 77.0 to 97.4 |
| `substitutions`, one slot | 12.5 µs | 11.5 to 15.2 |
| `decompose`, complete draft | 8.98 µs | 8.37 to 11.2 |

**What limits it** (**inferred** from the comparison below, not profiled with hardware counters). Arithmetic does not. K4's one-slot time drops from 9.5 to 5.2 µs when every draft stays on one patch, close to the format-1 model's 4.7 µs. Drafts spread over five patches touch 15 MB of pair tables, and a candidate's row for a column partner is read with a stride of 173 floats, so each value is a separate cache line. A real user stays on one patch, so about 5 µs is the realistic number. The per-call draft check of §5 costs about 0.25 µs: `logOdds` took 0.84 µs before it and 1.09 µs after, the medians of two separate five-run sessions, so that figure is approximate. Either way it is about 10,000 times inside the 100 ms response budget of [ENGINE_ARCHITECTURE §8](../ENGINE_ARCHITECTURE.md#8-engine-acceptance-proposed).

**What it means for the product.** Loading is dominated by the download, not the library. 18 MB raw, or about 14.7 MB compressed, is a noticeable first load on a phone, and later visits can cache it. The SHA-256 check costs about 14 ms and can run in a Worker. Memory is the file itself, because the tables are views of it. None of these numbers limits Phase 2.

**Not measured.** A real network, a phone, Firefox and Safari, and memory pressure. These numbers come from one machine with other programs open.

## 8. Tradeoffs and alternatives

| Choice | Alternatives | Why this one | Decision |
|---|---|---|---|
| Inference in the browser, no server | A hosted Python service; a local Python page (the earlier plan of [ENGINE_ARCHITECTURE §5](../ENGINE_ARCHITECTURE.md#5-what-it-costs)) | No hosting cost or latency, works offline, and the work is microseconds. The cost is a second implementation, kept honest by parity files. | [D-197](../ROADMAP.md#12-decision-log) |
| One binary bundle per model | Fetch the artifact folder's files and recompute its manifest hash | One request, zero-copy views, one digest; the manifest hash would need Python's float formatting in JavaScript | [D-198](../ROADMAP.md#12-decision-log) |
| Float32 tables, byte for byte | Float16 or 8-bit quantized pairs, about 9 or 4.5 MB | Exact parity with the validated model. Quantization would need its own parity budget and a check that it moves no forecast meaningfully. | [D-200](../ROADMAP.md#12-decision-log), [OD-71](../ROADMAP.md#13-open-decisions) |
| Plain TypeScript loops | WebAssembly, WebGPU | Microsecond scoring leaves nothing for them to win, and they would complicate parity and the build | [D-199](../ROADMAP.md#12-decision-log) |
| Same operations, same order as Python | Any correct summation order | Bit-level parity becomes the test, instead of a tolerance that could hide a bug | [D-200](../ROADMAP.md#12-decision-log) |
| Branded `HeuristicSE`, `provisional: true` on partial scores | Plain numbers and a comment | The type system carries the warning to every screen that uses the value | [D-201](../ROADMAP.md#12-decision-log) |
| `ValueModel` interface plus a registry by `kind` | One class | A non-additive model, such as a K4T reranker with a network runtime, implements the same four questions and plugs in without touching `score.ts` or any caller | [D-199](../ROADMAP.md#12-decision-log) |
| Drafts carry their model's version and are checked on every call | Check once at creation and trust the object | Champion codes belong to one model's table, and a draft can cross a Worker boundary; a bad draft fails loudly instead of reading outside the tables. The check is ten integer comparisons. | [D-199](../ROADMAP.md#12-decision-log) |

**Not built, on purpose.** Bans, legality across turns, ranking, the support floor and explanations in words belong to the draft-state and recommendation layers of [ENGINE_ARCHITECTURE §1](../ENGINE_ARCHITECTURE.md#1-layers), which come next. A transposed copy of the pair tables might narrow the cross-patch gap at the cost of 15 MB more memory (**hypothesis**, untested; refuted if one-slot time across patches stays near 9 µs with it). Nothing needs it.

## 9. Read the code and evidence

1. [`src/engine/bundle.py`](../../src/engine/bundle.py): the format, written from an artifact.
2. [`packages/draft-engine/src/bundle.ts`](../../packages/draft-engine/src/bundle.ts): the same format, read and checked.
3. [`packages/draft-engine/src/draft.ts`](../../packages/draft-engine/src/draft.ts) and [`model.ts`](../../packages/draft-engine/src/model.ts): the data shapes and the contract.
4. [`packages/draft-engine/src/pairwise.ts`](../../packages/draft-engine/src/pairwise.ts): the arithmetic, beside [`src/engine/value.py`](../../src/engine/value.py).
5. [`packages/draft-engine/src/score.ts`](../../packages/draft-engine/src/score.ts): scores, decompositions, substitutions.
6. [`packages/draft-engine/test/`](../../packages/draft-engine/test/): parity, bundle and behaviour tests; [`tests/test_engine_bundle.py`](../../tests/test_engine_bundle.py) on the Python side.
7. [`scripts/phase2/export_bundle.py`](../../scripts/phase2/export_bundle.py): the exporter and the parity files.
8. [`packages/draft-engine/bench/`](../../packages/draft-engine/bench/): the workload, the Node and Edge runners, and the report.
9. [`outputs/browser/`](../../outputs/browser/): the export records and [`bench/report.md`](../../outputs/browser/bench/report.md).

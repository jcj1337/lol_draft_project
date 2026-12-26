# Architecture

*Written 2026-12-25 for Phase 2A ([roadmap §5](../ROADMAP.md#5-product-phases)). This folder explains the whole system as diagrams, equations and tables, one level of detail at a time. Start here. Each component document goes one level deeper and links to the code, the experiment records and the decisions behind it. Claims carry the project's labels: **established** (measured here, with a citation), **hypothesis**, **speculative**, **proposed** and **decided**.*

## How to read this folder

1. This page gives the system in one picture, the two models that matter (K4 and K4T), and where training ends and inference begins.
2. The [document index](#5-document-index) lists one document per component, in the order the data flows.
3. The [diagram index](#6-diagram-index) lists every diagram in the folder, so you can jump straight to a picture.

The research write-ups in [`docs/research/`](../research/) stay the primary record of how each result was reached. These documents describe what was built and selected, and link back to that record rather than repeat it.

## 1. What the engine is

A drafting engine scores a League of Legends champion select the way a chess engine scores a position. Given the ten picks (or some of them), a patch and a server, it returns blue's win probability, the change each candidate champion would make in an open slot, and an exact breakdown into champion strengths, synergies and matchups.

The eventual product is a client-side website with interactive drafting tools and a separate research section. It needs no inference server. A model is a set of lookup tables, about 18 MB, which the browser downloads once and scores locally in microseconds.

```mermaid
flowchart LR
    subgraph research["Research and training (Python, offline)"]
        db["Fixed dataset<br/>11.6M games, read-only"] --> fit["Fits<br/>factorization, 70 pair networks,<br/>attention benchmark"]
        fit --> stack["Ensemble and stack<br/>weights fitted on validation"]
        stack --> art["Model artifact<br/>outputs/models/version/"]
    end
    subgraph boundary["Export boundary"]
        art --> bundle["Browser bundle<br/>one 18 MB binary file"]
    end
    subgraph client["Inference (TypeScript, in the browser)"]
        bundle --> lib["packages/draft-engine<br/>typed-array scorer"]
        lib --> worker["Main thread or Web Worker"]
        worker --> site["Future website<br/>drafting tools, research blog"]
    end
```

Three rules keep the parts replaceable (roadmap principle 7, [§4](../ROADMAP.md#4-how-we-work)):

- **The artifact is the only thing that crosses from research to inference.** Training code can change freely as long as its export passes a parity check.
- **The inference library knows nothing about any website framework.** It takes bytes and returns numbers and plain objects, so React, a Web Worker or a test runner can all call it.
- **The website will hold no drafting logic.** It will call the library and display what it returns.

## 2. The models: K4 and K4T

Two architectures survived the ML investigation, which closed on 2026-12-25 ([D-195](../ROADMAP.md#12-decision-log)).

| | **K4**, the production candidate | **K4T**, the predictive benchmark |
|---|---|---|
| What it is | The engine's factorization model stacked with the averages of 70 neural pair networks in five configurations: a constant and 6 weights. Each network learns the whole draft effect on top of the server baseline, not a correction to the engine ([04](04-neural-pair-networks.md)) | K4 plus the three-seed average of an attention network: a constant and 7 weights |
| Where it lives | `outputs/models/m6stack70-1619-1623-cdc26f8d`, a format-2 artifact, and its browser bundle | A recipe, [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json): member fits and weights, no artifact |
| Validation log loss, cross-fitted | 0.680674 | 0.680553 |
| Gain over the engine's current model, nats × 10⁻³ per game | 0.663 [0.596, 0.731] | 0.784 [0.712, 0.857] |
| One slot's 173 candidates | 9.5 µs in Edge, 5.2 µs with every draft on one patch ([benchmark](08-browser-inference.md#7-benchmarks)) | About 27 ms, inferred, not measured ([M6 E13](../research/Q1.4_M6.md#e13-the-two-preserved-architectures)) |
| Exact explanations as a sum of terms | Yes | No |
| Runs in the browser today | **Yes**, through `packages/draft-engine` | No. It would need a network scorer. |
| Decision | [D-196](../ROADMAP.md#12-decision-log) | [D-194](../ROADMAP.md#12-decision-log) |

The gains are **established** on the validation fold ([M6 E9](../research/Q1.4_M6.md#e9-the-four-models), [`evaluate.json`](../../outputs/q1_4/m6/e/evaluate.json)). The engine in [`src/engine/`](../../src/engine/) still loads `m52f-shared-1619-1623-0bdbd875` until the acceptance look on the test fold ([OD-58](../ROADMAP.md#13-open-decisions), [OD-67](../ROADMAP.md#13-open-decisions)). Phase 2A uses K4 as the provisional browser candidate and replaces no selected artifact.

```mermaid
flowchart TD
    E["E: engine's draft part<br/>M5.2F shared tables, 03"]
    P50["P̄₅₀: 50 pair networks, width 64"]
    P32["P̄₃₂: 5 networks, width 32"]
    P128["P̄₁₂₈: 5 networks, width 128"]
    W1["P̄W1: 5 networks, decay 0.1"]
    W03["P̄W03: 5 networks, decay 0.03"]
    S3["S̄₃: 3 attention networks, 05"]
    K4["K4 = c + w_E·E + Σ w_q·P̄_q<br/>exported as tables, 07"]
    K4T["K4T = K4's components + w_S·S̄₃<br/>weights refitted jointly"]
    E --> K4
    P50 --> K4
    P32 --> K4
    P128 --> K4
    W1 --> K4
    W03 --> K4
    K4 -.->|"same six components"| K4T
    S3 --> K4T
```

**Why the production candidate is the weaker model.** K4T is 0.121 [0.092, 0.149] × 10⁻³ better (**established**, E10). That is below the project's priority bar `δ` = 0.1 × 10⁻³ at its lower bound. Adding attention changes the predicted winner in 2.9% of games and moves the probability by 0.59 points on average. It also costs exact explanations and about 700 times the scoring time, and it would need a network runtime in the browser. K4 keeps both properties because every component it averages is a sum of strengths and pairs, so the whole stack folds into one set of tables ([07](07-compression-and-export.md)).

### The ladder from counting to K4T

All on the same 1,146,704 validation games, in nats × 10⁻³ per game over the side-and-server baseline (log loss 0.693033). Rows 1 to 4 come from [M6 C14](../research/Q1.4_M6.md#c14-the-modelling-progression-from-counting-to-the-selected-blend), rows 5 and 6 from [M6 E9](../research/Q1.4_M6.md#e9-the-four-models).

| # | Model | Log loss | Gain | Exact explanations |
|---|---|---|---|---|
| 1 | Pair counting (`count_pairs`) | 0.684423 | 8.61 | yes |
| 2 | LR3, penalized logistic regression ([03](03-matrix-factorization.md)) | 0.681982 | 11.05 | yes |
| 3 | M5.2F, low-rank plus residual pairs, calibrated ([03](03-matrix-factorization.md)) | 0.681444 | 11.59 | yes |
| 4 | The engine's current model: M5.2F's shared part with a constant ([02](02-baseline-and-calibration.md)) | 0.681337 | 11.70 | yes |
| 5 | **K4** ([04](04-neural-pair-networks.md), [06](06-ensembles-and-stacking.md)) | **0.680674** | **12.36** | **yes, as tables** |
| 6 | K4T ([05](05-transformers.md)) | 0.680553 | 12.48 | no |

Most of the gain came early. Counting pairs gave 8.61, pooling and joint estimation 2.44, the factorization and the engine's constant 0.65, and averaging neural pair networks 0.66 more.

## 3. Training and inference

Everything above the export line runs once, offline, on the fixed dataset. Everything below it runs per click, in the browser, on tables.

```mermaid
flowchart TD
    subgraph offline["Training: Python, CPU and GPU, offline"]
        a["P0 arrays and Q1 selection<br/>01"] --> b["Train fold: 8,013,207 games<br/>validation fold: 1,146,704"]
        b --> c["Fit LR3 and M5.2F<br/>03"]
        b --> d["Train 70 pair networks<br/>04"]
        b --> e["Train attention networks<br/>05, benchmark only"]
        c --> f["Average and stack on validation<br/>06"]
        d --> f
        e -.-> g["K4T recipe<br/>benchmark.json"]
        f --> h["Fold weights into tables<br/>07"]
    end
    h --> i["Artifact folder<br/>manifest, hashes, parity vectors"]
    i --> j["Browser bundle<br/>src/engine/bundle.py"]
    subgraph online["Inference: TypeScript, per click"]
        j --> k["decodeBundle, verifyBundle"]
        k --> l["PairwiseModel<br/>logOdds, candidates, terms, support"]
        l --> m["scoreDraft, decompose,<br/>substitutions"]
    end
```

| Exists only at training time | Ships to inference |
|---|---|
| The dataset, the folds, the 70 network weights (10,662,240 parameters), the residual part `R` of M5.2F, the attention networks, every optimizer and tuning record | One strength table per patch, one pair table per patch and role pair, support counts, the server baseline, the slope, the penalties behind the heuristic error scale, and the champion, patch and server tables |

The test fold reaches neither side. No fitted model has read a test-fold outcome ([01](01-data-and-training.md)).

## 4. What the numbers mean, and what they do not

- **Every score is an association in past games** on patches 16.19 to 16.23 and the sampled players. It is not the effect of making a pick (roadmap §2). A model describes no other patch, and the engine refuses one.
- **Complete drafts are validated.** Their forecasts passed the reliability gates of [M5T §5.1](../research/Q1.4_M5T.md#5-acceptance) ([02](02-baseline-and-calibration.md)).
- **Partial-draft scores are provisional.** An open slot counts as an average pick (level 0 of [ENGINE_ARCHITECTURE §7](../ENGINE_ARCHITECTURE.md#7-partial-drafts)). That method has not passed the hidden-slot calibration test, and the library marks every partial score `provisional: true`.
- **The error scale is heuristic, not calibrated.** The support counts come with `1 / sqrt(games / 4 + penalty)`, a rule of thumb from the factorization's penalties. K4's networks have no penalties, and nobody has checked these numbers against held-out errors. The library names the field `heuristicSE`, with its own type, so no caller mistakes it for an interval on the ensemble's forecast.
- **An unplayed pair still has a value**, an estimate from its two champions. Its term says `games: 0`, and a display must say so.

## 5. Document index

| # | Document | What it covers | Selected (K4) | Benchmark (K4T) |
|---|---|---|---|---|
| 01 | [Data, splits and the training pipeline](01-data-and-training.md) | The fixed dataset, P0 arrays, the 15-minute rule, keyed-hash folds, reserved players, leakage safeguards, plans, ledgers and fingerprints | Its data | Its data |
| 02 | [Side-and-server baseline and calibration](02-baseline-and-calibration.md) | `b(server) + s·D(draft)`, the blue-side constant, K4's blend constant, calibration slope, reliability gates | Yes | Yes |
| 03 | [Matrix factorization](03-matrix-factorization.md) | LR3's 55 terms and 25 tables, the gauge, M5.1's low rank, M5.2F's shared `L` and residual `R`, why the engine ships `L` only | Component E | Component E |
| 04 | [Neural pair networks](04-neural-pair-networks.md) | Token embeddings, the pair mixer, antisymmetry by construction, the five configurations and 70 networks, parameter counts | 70 networks | 70 networks |
| 05 | [Transformers](05-transformers.md) | Tokens, relation bias, multi-head attention, pre-norm encoder blocks, readout, the attention average `S̄₃` | No | Component S̄₃ |
| 06 | [Ensembles and stacking](06-ensembles-and-stacking.md) | Seed averaging and `G∞ − b/N`, cross-fitting between validation halves, the K4 and K4T stacks, selection rules | The stack | The stack |
| 07 | [Compression and export](07-compression-and-export.md) | Why a pair network is exactly a table, folding weights into tables, artifact formats 1 and 2, hashes, parity, versions, the browser bundle | Its artifact | No table form |
| 08 | [Browser inference](08-browser-inference.md) | The TypeScript library, the bundle loader, scoring and decomposition, Worker use, parity with Python, browser benchmarks | Runs it | Future reranker |

## 6. Diagram index

Generated by `python -m tests.test_docs --index`; [`tests/test_docs.py`](../../tests/test_docs.py) fails when it is out of date.

<!-- diagram-index:start -->
| Document | Section | Diagram |
|---|---|---|
| [Data, splits and the training pipeline](01-data-and-training.md) | [Where it sits](01-data-and-training.md#where-it-sits) | flowchart |
| [Data, splits and the training pipeline](01-data-and-training.md) | [The data path](01-data-and-training.md#the-data-path) | flowchart |
| [Data, splits and the training pipeline](01-data-and-training.md) | [The plan, ledger and fingerprint machinery](01-data-and-training.md#the-plan-ledger-and-fingerprint-machinery) | flowchart |
| [Data, splits and the training pipeline](01-data-and-training.md) | [The plan, ledger and fingerprint machinery](01-data-and-training.md#the-plan-ledger-and-fingerprint-machinery) | sequenceDiagram |
| [Side-and-server baseline and calibration](02-baseline-and-calibration.md) | [Where it sits](02-baseline-and-calibration.md#where-it-sits) | flowchart |
| [Side-and-server baseline and calibration](02-baseline-and-calibration.md) | [Architecture](02-baseline-and-calibration.md#architecture) | flowchart |
| [Side-and-server baseline and calibration](02-baseline-and-calibration.md) | [Architecture](02-baseline-and-calibration.md#architecture) | flowchart |
| [Matrix factorization: LR3, low rank and the hybrid](03-matrix-factorization.md) | [Where it sits](03-matrix-factorization.md#where-it-sits) | flowchart |
| [Matrix factorization: LR3, low rank and the hybrid](03-matrix-factorization.md) | [The 55 terms of a draft](03-matrix-factorization.md#the-55-terms-of-a-draft) | flowchart |
| [Matrix factorization: LR3, low rank and the hybrid](03-matrix-factorization.md) | [The model ladder](03-matrix-factorization.md#the-model-ladder) | flowchart |
| [Matrix factorization: LR3, low rank and the hybrid](03-matrix-factorization.md) | [Training and inference of the engine's model](03-matrix-factorization.md#training-and-inference-of-the-engines-model) | flowchart |
| [Neural pair networks (M6-P)](04-neural-pair-networks.md) | [Where it sits](04-neural-pair-networks.md#where-it-sits) | flowchart |
| [Neural pair networks (M6-P)](04-neural-pair-networks.md) | [Token construction](04-neural-pair-networks.md#token-construction) | flowchart |
| [Neural pair networks (M6-P)](04-neural-pair-networks.md) | [The pair mixer](04-neural-pair-networks.md#the-pair-mixer) | flowchart |
| [Neural pair networks (M6-P)](04-neural-pair-networks.md) | [One network, from games to the engine](04-neural-pair-networks.md#one-network-from-games-to-the-engine) | flowchart |
| [Neural pair networks (M6-P)](04-neural-pair-networks.md) | [Seventy networks into K4](04-neural-pair-networks.md#seventy-networks-into-k4) | flowchart |
| [Transformers (M6-S and M6-R)](05-transformers.md) | [Where it sits](05-transformers.md#where-it-sits) | flowchart |
| [Transformers (M6-S and M6-R)](05-transformers.md) | [The whole network, training and use](05-transformers.md#the-whole-network-training-and-use) | flowchart |
| [Transformers (M6-S and M6-R)](05-transformers.md) | [One pre-norm encoder block](05-transformers.md#one-pre-norm-encoder-block) | flowchart |
| [Transformers (M6-S and M6-R)](05-transformers.md) | [One attention head with its relation bias](05-transformers.md#one-attention-head-with-its-relation-bias) | flowchart |
| [Transformers (M6-S and M6-R)](05-transformers.md) | [Where it plugs into K4T](05-transformers.md#where-it-plugs-into-k4t) | flowchart |
| [Ensembles and stacking](06-ensembles-and-stacking.md) | [Where it sits](06-ensembles-and-stacking.md#where-it-sits) | flowchart |
| [Ensembles and stacking](06-ensembles-and-stacking.md) | [K4: the production candidate](06-ensembles-and-stacking.md#k4-the-production-candidate) | flowchart |
| [Ensembles and stacking](06-ensembles-and-stacking.md) | [K4T: the predictive benchmark](06-ensembles-and-stacking.md#k4t-the-predictive-benchmark) | flowchart |
| [Ensembles and stacking](06-ensembles-and-stacking.md) | [Cross-fitting data flow](06-ensembles-and-stacking.md#cross-fitting-data-flow) | flowchart |
| [Compression and export](07-compression-and-export.md) | [Where it sits](07-compression-and-export.md#where-it-sits) | flowchart |
| [Compression and export](07-compression-and-export.md) | [The export pipeline](07-compression-and-export.md#the-export-pipeline) | flowchart |
| [Compression and export](07-compression-and-export.md) | [The artifact folder](07-compression-and-export.md#the-artifact-folder) | flowchart |
| [Compression and export](07-compression-and-export.md) | [The load-time checks](07-compression-and-export.md#the-load-time-checks) | flowchart |
| [Compression and export](07-compression-and-export.md) | [The browser bundle](07-compression-and-export.md#the-browser-bundle) | flowchart |
| [Compression and export](07-compression-and-export.md) | [`index.json`: selected and fallback](07-compression-and-export.md#indexjson-selected-and-fallback) | sequenceDiagram |
| [Browser inference](08-browser-inference.md) | [1. Where it sits](08-browser-inference.md#1-where-it-sits) | flowchart |
| [Browser inference](08-browser-inference.md) | [Modules](08-browser-inference.md#modules) | flowchart |
| [Browser inference](08-browser-inference.md) | [Loading](08-browser-inference.md#loading) | sequenceDiagram |
| [Browser inference](08-browser-inference.md) | [Scoring one click](08-browser-inference.md#scoring-one-click) | flowchart |
| [Browser inference](08-browser-inference.md) | [Web Workers](08-browser-inference.md#web-workers) | sequenceDiagram |
| [Architecture](README.md) | [1. What the engine is](README.md#1-what-the-engine-is) | flowchart |
| [Architecture](README.md) | [2. The models: K4 and K4T](README.md#2-the-models-k4-and-k4t) | flowchart |
| [Architecture](README.md) | [3. Training and inference](README.md#3-training-and-inference) | flowchart |
<!-- diagram-index:end -->

## 7. Repository boundaries

| Area | Path | Language | Depends on | Never depends on |
|---|---|---|---|---|
| Research and training | `src/` (except `src/engine/`), `scripts/`, `docs/research/`, `outputs/q1_*` | Python | numpy, torch for training | the inference library, the website |
| Reference engine and export | [`src/engine/`](../../src/engine/) | Python | numpy and the standard library | training code ([`tests/test_engine_artifact.py`](../../tests/test_engine_artifact.py) checks it) |
| Inference library | [`packages/draft-engine/`](../../packages/draft-engine/) | TypeScript | nothing at run time | any framework, any training code, the DOM |
| Website (future) | `apps/web/`, not created | | the inference library | training code, Python |
| Research publishing (future) | `apps/web/` research section, drawing on `docs/research/` and `docs/architecture/` | | the committed records and figures | rerunning experiments |

## 8. Decisions behind this architecture

| Decision | Where |
|---|---|
| Product-driven direction, research serves the product | [D-135](../ROADMAP.md#12-decision-log) |
| Engine layers and the artifact as the only boundary | [D-146](../ROADMAP.md#12-decision-log), [ENGINE_ARCHITECTURE.md](../ENGINE_ARCHITECTURE.md) |
| The engine ships M5.2F's shared part with a constant | [D-153](../ROADMAP.md#12-decision-log) |
| Show a pair's whole effect, never its shared and residual parts | [D-151](../ROADMAP.md#12-decision-log) |
| Format 2: pair tables per patch | [D-177](../ROADMAP.md#12-decision-log) |
| K4 is the production candidate, K4T the predictive benchmark | [D-196](../ROADMAP.md#12-decision-log), [D-194](../ROADMAP.md#12-decision-log) |
| Client-side inference, the browser bundle, the TypeScript library and its contracts | [D-197 to D-202](../ROADMAP.md#12-decision-log) |

## Glossary

| Term | Meaning |
|---|---|
| Log-odds | `log(p / (1 − p))`. Near even odds, 0.04 log-odds is about one point of win probability. |
| Nats × 10⁻³ per game | The unit of log-loss gains. A gain of 1 means the average log loss fell by 0.001. |
| Strength | A champion's term in its role on a patch, against the average pick in that role. |
| Synergy, matchup | A pair term between two champions on one team, or on opposite teams. A lane matchup is between the two players of one role. |
| Gauge | The convention that makes each term's average zero over the picks that actually happened, so an open slot adds about nothing ([03](03-matrix-factorization.md)). |
| Artifact | A versioned folder of tables, support counts, test vectors and a manifest with every file's hash ([07](07-compression-and-export.md)). |
| Bundle | One binary file holding an artifact's scoring tables for a browser ([08](08-browser-inference.md)). |
| Cross-fitting | Fitting weights on one half of the validation games and scoring on the other, then swapping ([06](06-ensembles-and-stacking.md)). |

# Browser inference benchmark

*Written by `node bench/summarize.ts` from `browser.json` and `node.json` in this folder. Rerun with `npx tsc -p tsconfig.bench.json && node bench/serve.ts --runs 5`, `node --expose-gc bench/node.ts` and this script, from `packages/draft-engine/`. Every operation is timed in batches of at least 4 ms, 25 samples per run, over 256 generated legal drafts on every patch; the tables give the median of the per-run medians and the range of the per-run medians across runs.*

## Browser

Measured 2026-12-26 in Edg/159.0.0.0 headless, cross-origin isolated: true. Machine: 11th Gen Intel(R) Core(TM) i5-11600K @ 3.90GHz, 12 logical cores, 17042.6 MB of RAM. Runs with an error: 0. The bundle is served from 127.0.0.1, so fetch time excludes the network.

### Loading and memory

| Model | Format | Bundle MB | Runs | Fetch ms | SHA-256 check ms | Decode ms (first) | First candidates() ms | Typed arrays MB | Browser memory added MB | Worker: load ms, identical |
|---|---|---|---|---|---|---|---|---|---|---|
| `m6stack70-1619-1623-cdc26f8d` | 2 | 18.0 | 5 | 28.7 (25.3 to 45.7) | 14.1 (13.5 to 16.0) | 2.1 | 0.230 | 18.0 | 18.1 | 41.5, yes |
| `m52f-shared-1619-1623-0bdbd875` | 1 | 6.0 | 5 | 9.2 (9.0 to 11.6) | 4.5 (4.4 to 4.7) | 1.7 | 0.205 | 6.0 | 6.1 | 16.8, yes |
| `lr3-1619-1623-aeafc9cd` | 1 | 6.0 | 5 | 11.4 (9.2 to 15.1) | 5.3 (4.4 to 5.6) | 2.0 | 0.220 | 6.0 | 6.1 | 19.0, yes |

### Scoring, µs per call

| Operation | `m6stack70` median (range), p95 | `m52f` median (range), p95 | `lr3` median (range), p95 |
|---|---|---|---|
| decode bundle and build the model (warm) | 86.7 (83.2 to 108.5), 128.8 | 89.5 (83.0 to 114.1), 147.8 | 92.5 (80.9 to 117.0), 156.1 |
| logOdds, complete draft | 1.09 (1.02 to 1.22), 1.71 | 0.93 (0.90 to 1.22), 1.09 | 0.99 (0.93 to 1.65), 1.81 |
| logOdds, 4 visible picks | 0.74 (0.70 to 0.93), 0.82 | 0.71 (0.69 to 0.82), 0.95 | 0.79 (0.72 to 0.99), 1.03 |
| scoreDraft, 4 visible picks | 0.97 (0.86 to 1.04), 1.42 | 0.84 (0.83 to 1.07), 1.17 | 0.99 (0.89 to 1.08), 1.35 |
| candidates, one open slot, 9 visible picks | 9.48 (8.73 to 12.2), 15.4 | 5.53 (5.35 to 7.30), 8.41 | 6.45 (5.56 to 7.06), 9.11 |
| candidates, one open slot, 9 visible picks, one patch | 5.15 (4.50 to 5.38), 6.54 | 4.67 (4.53 to 5.62), 7.36 | 5.56 (5.10 to 6.61), 10.3 |
| candidates, all 10 slots, complete draft | 82.4 (77.0 to 97.4), 130.2 | 50.6 (49.0 to 59.4), 74.3 | 58.9 (52.1 to 67.7), 82.3 |
| substitutions, one slot, complete draft | 12.5 (11.5 to 15.2), 15.0 | 11.3 (9.26 to 12.9), 15.6 | 13.2 (11.5 to 14.9), 17.9 |
| support, one open slot, 9 visible picks | 15.3 (14.8 to 20.8), 18.1 | 16.4 (15.4 to 17.8), 19.3 | 18.2 (16.3 to 20.7), 22.1 |
| terms, complete draft | 3.07 (2.92 to 6.28), 5.10 | 3.96 (2.85 to 4.78), 5.78 | 5.72 (3.95 to 9.49), 8.11 |
| decompose, complete draft | 8.98 (8.37 to 11.2), 12.9 | 8.40 (7.32 to 9.59), 11.2 | 11.0 (9.58 to 12.3), 12.4 |

### Parity with the Python engine, in the browser

| Model | Drafts (complete, partial) | Largest difference: log-odds, probability, terms, heuristic SE, candidates, support SE | Count, NaN and term mismatches | Training-code test vectors: log-odds, probability |
|---|---|---|---|---|
| `m6stack70-1619-1623-cdc26f8d` | 36, 364 | 0, 5.6e-17, 0, 0, 0, 0 | 0 | 2.9e-8, 7.4e-9 |
| `m52f-shared-1619-1623-0bdbd875` | 36, 364 | 0, 1.1e-16, 0, 0, 0, 0 | 0 | 2.5e-8, 6.2e-9 |
| `lr3-1619-1623-aeafc9cd` | 36, 364 | 0, 1.1e-16, 0, 0, 0, 0 | 0 | 2.7e-8, 6.6e-9 |

Browser memory added is `performance.measureUserAgentSpecificMemory()` after loading minus before, which counts the bundle's ArrayBuffer once: the tables are views of it, not copies.

The test vectors hold the training code's float64 log-odds, so their difference is the float32 storage of the tables, the same as the Python engine's own self-check.

## Node

Measured 2026-12-26 on node v24.19.0 (V8 13.6.233.17-node.51), 11th Gen Intel(R) Core(TM) i5-11600K @ 3.90GHz. One run per model.

| Model | SHA-256 check ms | Decode ms (first) | ArrayBuffers added MB | candidates, one slot µs | same, one patch µs | all 10 slots µs | decompose µs | Parity: largest difference, mismatches |
|---|---|---|---|---|---|---|---|---|
| `m6stack70-1619-1623-cdc26f8d` | 12.5 | 1.8 | 18.0 | 7.47 | 5.23 | 77.7 | 9.01 | 1.1e-16, 0 |
| `m52f-shared-1619-1623-0bdbd875` | 4.4 | 1.8 | 6.0 | 4.75 | 5.10 | 56.6 | 8.47 | 1.1e-16, 0 |
| `lr3-1619-1623-aeafc9cd` | 4.3 | 1.8 | 6.0 | 5.21 | 6.49 | 67.5 | 8.54 | 1.1e-16, 0 |

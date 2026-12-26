# League of Legends drafting engine

[![CI](https://github.com/jcj1337/lol_draft_project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jcj1337/lol_draft_project/actions/workflows/ci.yml)

The goal is a drafting engine for League of Legends that works like a chess engine: given the picks so far, it estimates each side's chance to win, ranks the champions that would help most, and explains every suggestion as exact contributions from champion strengths and champion pairs.

The project is also a study of machine learning, statistics and software architecture. Every model decision, failed experiment and negative result is recorded with its evidence.

## Status

**v0.1.0: the predictive model is complete.** Phase 1, the value model that scores a draft, closed after M6 checkpoint E. Model selection used the validation fold only. The frozen test-fold evaluation (stage 1.5) has not been run. Phase 2, an interactive drafting-engine prototype, comes next.

The [roadmap](docs/ROADMAP.md) holds the current status, the decision log and the open decisions.

## Data

All work uses one fixed dataset of 11,615,690 ranked games, played from 2026-09-24 to 2026-11-23 on patches 16.19 to 16.23. The games were found by crawling the match histories of Diamond+ and Emerald players. The dataset is not distributed with this repository, and no further data is collected (decision D-006).

The 11,450,376 games that lasted at least 15 minutes are split 70/10/20 into train, validation and test folds, using a keyed hash of each game's row id. Models see only the ten champions in their roles, the patch and the server. They never see player identity, rank or in-game performance.

## Key results

All figures are on the validation fold (1,146,704 games). The gain is the reduction in mean log loss below the side-and-server baseline, which predicts blue's win rate on each server, in 10⁻³ nats per game.

| Model | Description | Log loss | Gain |
|---|---|---|---|
| Side-and-server baseline | Blue's win rate per server | 0.69303 | — |
| Counting pairs | Per-patch champion strengths and pair cells, estimated by counting | 0.68442 | 8.61 |
| LR3 | Logistic regression on all 55 strength and pair terms per game, with group penalties | 0.68198 | 11.05 [10.77, 11.33] |
| M5.2F (calibrated) | Low-rank champion factors plus residual pair tables | 0.68144 | 11.59 |
| `m52f-shared`, the engine's current model | M5.2F without its residual tables, plus a side constant | 0.68134 | 11.70 |
| **K4, `m6stack70`, the production candidate** | The engine's model stacked with five averages of neural pair networks, 70 networks in all | 0.68067 | 12.36 |
| K4 + attention, the predictive benchmark | K4 plus a three-seed transformer average | 0.68055 | 12.48 |

Against the engine's current model, K4 gains 0.66 [0.60, 0.73] and K4 + attention 0.78 [0.71, 0.86] × 10⁻³ nats. Brackets are 95% intervals with player-clustered standard errors.

What this means:

- **Draft carries a real but small signal.** K4 picks the winner of 56.2% of validation games (AUC 0.588).
- **Strengths and pairs carry most of the measured signal.** No transformer beat the engine's pairwise model on its own. Networks helped only inside ensembles, by averaging estimators whose errors differ. Attention adds 0.12 × 10⁻³ nats to K4, about 1% of K4's gain. Whether that remainder is effects among three or more champions or pair effects that change by patch is unresolved (hypothesis H1.4).
- **K4 is the production choice** because it keeps the engine's speed and exact additive explanations. The attention benchmark is kept as a recipe ([`benchmark.json`](outputs/q1_4/m6/e/benchmark.json)). It is not deployed.

These results describe patches 16.19 to 16.23 and the sampled players. They are associational: champion picks are decisions, not randomized treatments.

## Architecture

```
drafts.sqlite              read-only, not distributed
   │   scripts/p0/         build, verify, audit
   ▼
P0 arrays                  memory-mapped NumPy, hashed manifest        src/dataset.py
   │   selection, folds    15-minute rule, keyed-hash split            src/selection.py, src/splits.py
   ▼
Training, evaluation       plans, ledger, fingerprints,                src/logistic.py, src/lowrank.py,
   │   scripts/q1_*/       player-clustered intervals                  src/transformer.py, src/evaluation.py
   ▼
Value-model artifacts      manifest, weights, parity vectors           outputs/models/
   │
   ▼
Engine                     scores drafts, ranks candidates,            src/engine/
                           explains contributions
```

The engine imports only NumPy and the standard library, and never imports training code. It loads a value model by version from a self-checking artifact, so a better model replaces the current one without changes to the application. [`ENGINE_ARCHITECTURE.md`](docs/ENGINE_ARCHITECTURE.md) describes the design.

Every reported number is tied to a command, a configuration and the dataset manifest. Real runs go through a plan and a ledger, and a stored result is reused only when its code, data and inputs are unchanged.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Library code: data loading, selection, splits, evaluation and the model families |
| `src/engine/` | The value-model artifact format and inference, independent of training |
| `scripts/` | Entry points, one folder per stage, run as `python -m scripts.<stage>.<name>` |
| `tests/` | Unit and integration tests on synthetic data, run by CI on every push |
| `outputs/` | Committed reports, records and model manifests. Large fits and weights are git-ignored and can be regenerated |
| `docs/` | Product, roadmap, architecture and one research report per stage |
| `legacy/` | Archived v1 and v2 models and the retired data collector |

## Documentation

| Document | Purpose |
|---|---|
| [`PRODUCT.md`](docs/PRODUCT.md) | Who the engine is for and what its first version must do |
| [`ROADMAP.md`](docs/ROADMAP.md) | Plan, progress, decision log and open decisions |
| [`ENGINE_ARCHITECTURE.md`](docs/ENGINE_ARCHITECTURE.md) | Engine design and the value-model interface |
| [`PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md) | Current code, data and models, and how to run every stage |
| [`CI.md`](docs/CI.md) | What continuous integration verifies |
| [`legacy/README.md`](legacy/README.md) | The archived models and collector, and where old paths moved |

Research reports, in order:

| Stage | Report |
|---|---|
| P0: dataset preparation and infrastructure | [`P0.md`](docs/research/P0.md) |
| 1.1 to 1.3: problem, data representation, evaluation protocol and counting benchmark | [`Q1.1.md`](docs/research/Q1.1.md), [`Q1.2.md`](docs/research/Q1.2.md), [`Q1.3.md`](docs/research/Q1.3.md) |
| 1.4: logistic regression | [`Q1.4.md`](docs/research/Q1.4.md) |
| 1.4, M5: low-rank and hybrid interaction models | [`Q1.4_M5.md`](docs/research/Q1.4_M5.md), [`Q1.4_M5T.md`](docs/research/Q1.4_M5T.md) |
| 1.4: the engine's model and the blue-side offset | [`Q1.4_engine_model.md`](docs/research/Q1.4_engine_model.md) |
| 1.4, M6: transformers, ensembles and stacking | [`Q1.4_M6.md`](docs/research/Q1.4_M6.md) |

[`FEASIBILITY_STUDY.md`](docs/FEASIBILITY_STUDY.md) is the original feasibility study, kept as a historical snapshot.

## Getting started

Python 3.13 on Windows:

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -t .
```

The tests run on synthetic data. Scripts that read games need the private dataset at `data/collector/drafts.sqlite`. [`PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md) §6 lists every command.

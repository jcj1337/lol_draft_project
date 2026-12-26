# Project overview

*Last updated 2026-12-25, after Phase 2A (roadmap D-197 to D-202), which made the engine's value model run in a browser and documented the architecture in [`architecture/`](architecture/README.md). The ML investigation closed after M6 checkpoint E (D-192 to D-196). The engine's value model exists in Python and in TypeScript. Its draft logic and interface do not. This file describes the code and data in use now. The earlier models, the retired collector and the overview that described them are in [`legacy/README.md`](../legacy/README.md). Where `docs/FEASIBILITY_STUDY.md` or an older roadmap entry cites "overview §N", it means a section of that archived overview.*

## 1. What we are building

**League of Legends** is a 5-versus-5 online game. Before each ranked game, the two teams take turns picking **champions** (playable characters) in a phase called **champion select** or the **draft**. There are about 170 champions, and each player plays one of five **roles** (positions).

The goal is a drafting engine, analogous to a chess engine, that suggests picks and bans and explains why they make sense. [`PRODUCT.md`](PRODUCT.md) says who it is for, [`ROADMAP.md`](ROADMAP.md) holds the plan, and [`ENGINE_ARCHITECTURE.md`](ENGINE_ARCHITECTURE.md) the design. The project is product-driven (D-135). Built so far: the data layer, the evaluation protocol, the fitted models, and the engine's versioned value model.

## 2. The fixed dataset and its arrays

The dataset is the 11,615,690 games in `data/collector/drafts.sqlite`, played from 2026-09-24 to 2026-11-23 on patches 16.19 to 16.23. The file is marked read-only. Roadmap §2 lists what it contains and what it never will. Two collectors built it, and both are now retired. Sections 4.2 and 4.3 of [`legacy/README.md`](../legacy/README.md) describe how they worked.

Stage P0 turned it into one NumPy array per field, in `data/arrays/`, which is git-ignored:

- `python -m scripts.p0.build` reads the database once, read-only, and writes the arrays and `data/arrays/manifest.json`. The manifest records:
  - the SHA-256 of the database and of every array;
  - the code tables (champion, patch, platform, and so on);
  - the integrity counts;
  - the code version, as a git commit and a hash of each code file.
- `python -m scripts.p0.build --verify` recomputes every hash and reports any difference.
- `python -m scripts.p0.audit` checks the arrays against the feasibility counts and writes [`outputs/p0/audit.md`](../outputs/p0/audit.md). That report covers integrity, reproductions, a profile and the coverage of players' histories.
- [`src/dataset.py`](../src/dataset.py) opens any field as a read-only memory map, as `load("champ")`. Its `FIELDS` table documents every field and when its value became known. The five classes are:
  - `draft`, known when champion select ends;
  - `identity`, which players took part;
  - `result`, known only after the game;
  - `collected`, recorded by the collector days later;
  - `audit`, collector bookkeeping that is never a model input and loads only with `audit=True`.

Per-game arrays have one row per game in SQLite rowid order, which is collection order, not time order. `champ` and `player` are (N, 10) arrays with columns blue top, jungle, mid, ADC and support, then red in the same order. Players are dense integer ids. Id *k* is position *k* in `player_hash`, the sorted 64-bit BLAKE2b hashes of the PUUIDs. [`research/P0.md`](research/P0.md) walks one game from its SQLite row to the arrays.

## 3. Q1's selection and record

Stage 1.2 defined which games Q1 analyses and what its models read. It stores no new data file. [`src/selection.py`](../src/selection.py) applies one rule to the P0 arrays:

- `mask()` keeps every game that lasted at least 15 minutes (`duration >= 900`), 11,450,376 of the 11,615,690 games.
- `load()` returns a `Games` record over those games, in rowid order. Its four arrays take 142 MiB:
  - `champ`, the draft: ten champion codes, blue top to support, then red;
  - `platform` and `patch`, the context;
  - `blue_win`, the target.
- `FIELD_USE` gives every P0 field one use in Q1: input, target, rule, metadata or unused. Only `champ`, `platform` and `patch` are inputs. Metadata such as `player` and `game_creation` is for splits and diagnostics. Align it with the record through `mask()`, as `dataset.load("player")[mask()]`.
- `swap()` exchanges the teams and flips the outcome. Tests use it to check the encoding. No dataset stores swapped copies.
- `role_counts()` and `rare_role()` define rare-role picks: a pick whose role holds under 1% of the champion's picks in the selection. A conventional draft is a game with none.

`python -m scripts.q1_2.select` writes the selection manifest, [`outputs/q1_2/selection.md`](../outputs/q1_2/selection.md) and `selection.json`. It pins the selection with the SHA-256 of the P0 arrays it reads and of the selection mask. It reconciles the counts with the feasibility study and the P0 audit, and recomputes every number in the Q1.2 brief. [`research/Q1.2.md`](research/Q1.2.md) explains each choice and walks one game from the arrays to its record.

## 4. Q1's splits and evaluation protocol

Stage 1.3 defined how every Q1 claim is tested. It fits no model. [`research/Q1.3.md`](research/Q1.3.md) holds the brief and the report.

- [`src/splits.py`](../src/splits.py) assigns games and players by keyed hashes. A keyed hash depends only on the value and a fixed key, so the split is the same on every machine and in every run. Like the selection, it stores no file.
  - `folds()` puts each selected game in train (70%), validation (10%) or test (20%) by its `rowid`: 8,013,207, 1,146,704 and 2,290,465 games.
  - `reserved_ids()` reserves 2% of player ids by their `player_hash`. `reserved_count()` gives each game's number of reserved ids, `k`.
  - `subsample()` gives nested training subsamples for the scaling ladder, one sequence per key.
  - `load()` returns a `Split` record aligned with `selection.load()`. `designs()` returns every fit the protocol defines, each as the games it trains on, tunes on and is scored on. Each exclusion is written there once: the primary fit, the leave-players-out fit, leave one server out with a matched-size control for KR, EUW1, VN2 and NA1, and the single-source fits inside the Diamond+-crawled games.
- [`src/evaluation.py`](../src/evaluation.py) turns per-game forecasts into estimates with intervals.
  - Per-game log loss, Brier score and term contributions. `gain()` gives `Δ` or a paired difference between two models.
  - A `Stat` holds an estimate and each game's influence on it. `mean`, `subset_mean`, `ratio`, `combine` and `slope` build every Q1 estimate from them. `estimate()` gives the player-clustered standard error, which counts every pair of games once per player id they share.
  - Calibration slope and intercept, reliability bins, the spread measures `σ_q`, `A_q` and `F_t`, accuracy, AUC and Bonferroni's `z`.
  - `leak_bracket()` extrapolates the leave-players-out slopes to ten unseen players. Its output is labelled exploratory.
  - Leakage checks: `relabelled()` for the test-label invariance check, `permuted()` for the permutation test, and `swap_violation()`.
  - The append-only test log. `log_test_evaluation()` records every evaluation on the test fold against the test plan, [`outputs/q1_3/test_plan.json`](../outputs/q1_3/test_plan.json). `read_test_log()` checks its hash chain, and `head()` gives the anchor a result row stores.
- `selection.load(removed=True)` returns the 165,314 games the 15-minute rule removes. Models are scored on them, never fitted.
- `scripts/q1_3/` writes the protocol's reports to `outputs/q1_3/`:
  - `splits.py` writes the split manifest, `splits.md` and `splits.json`, with the hashes that pin the split and the size of every design;
  - `coverage.py` recomputes how much the random split exposes the test players, the regional overlap, the two crawls' id namespaces and the variance inflation;
  - `variance_check.py` checks the clustered intervals' coverage on synthetic worlds;
  - `synthetic.py` validates the leave-players-out readout and the leakage checks on synthetic worlds whose leak is known;
  - `counting.py` holds the feasibility study's counting models on the protocol: per-patch strength cells and 25 role-pair residual groups, scored as `σ(α_server + s h)` (D-050). It also holds their exact leave-ten-players-out evaluation, which recounts each test game's 55 cells without the training games of its ten players (D-051);
  - `benchmark.py` is the benchmark run of D-046 to D-052. `--dry-run` rehearses it at full scale with coin flips in place of test outcomes. `--freeze` tunes on validation and writes the frozen plan, `outputs/q1_3/benchmark_plan.json`. A plain run checks its gates, reads the test fold once, logs every evaluation in `outputs/q1_3/test_log.jsonl` and writes `benchmark.json`. `--report` writes `benchmark.md` from it through `benchmark_report.py` without reading data.

The benchmark's results are in [`research/Q1.3.md`](research/Q1.3.md) (benchmark report) and [`outputs/q1_3/benchmark.md`](../outputs/q1_3/benchmark.md). The counting pair model improves on the side-and-server baseline by 8.69 × 10⁻³ nats, and exact leave-ten-players-out removal keeps 99.7% of its pair gain.

## 5. Stage 1.4's logistic-regression models

Stage 1.4 fits the first models of Q1's ladder that are not counts: four L2-regularized logistic regressions on the draft ([`research/Q1.4.md`](research/Q1.4.md)). A game's log-odds is the side-and-server log-odds plus a sum of signed coefficients, + for blue's terms and − for red's.

| Model | Terms per game | Coefficients seen in training |
|---|---|---|
| LR1 | 10 per-patch champion-role strengths | 4,310 |
| LR2 | LR1 and 20 ally pairs (10 role-pair tables) | 218,117 |
| LR2E | LR1, 5 lane matchups and 20 cross-role enemy pairs (15 tables) | 264,810 |
| LR3 | All 55 terms (25 tables) | 478,617 |

Pair tables are pooled across the five patches. Each table has its own penalty, a tuned multiplier κ times the empirical-Bayes value 1/(16 τ²) from the counting pair model. A sixth model, LR3 with one shared λ for every coefficient, measures what group penalties are worth.

- [`src/logistic.py`](../src/logistic.py) holds the encoding, the objective in sum form with its gradient and Hessian-vector product, and the gauge fix. Passes never store a feature matrix: each chunk of 32,768 games is encoded from the champion codes, one term row at a time, and gathers and scatters work one table slice at a time (D-065). Every pass gives the same bits on any thread count.
- [`scripts/q1_4/pooled.py`](../scripts/q1_4/pooled.py) is the pooled counting control. It takes `count_pairs`' one-step rule, applied to cells pooled across patches.
- [`scripts/q1_4/logistic.py`](../scripts/q1_4/logistic.py) loads the train and validation folds, never a test-fold outcome. It also holds the optimizers, the warm start and checkpoint A's counting controls and optimizer benchmark.
- [`scripts/q1_4/tune.py`](../scripts/q1_4/tune.py) is checkpoint B's full-scale fit and the tuning protocol. Fits are saved to `outputs/q1_4/fits/`, which is git-ignored at 6 MB per fit, and tuning replays its decisions over them, so a stopped run resumes.
- [`scripts/q1_4/evaluate.py`](../scripts/q1_4/evaluate.py) scores every selected model and the counting models on the validation fold, with player-clustered intervals, and writes the gauge-fixed coefficient analysis.
- [`scripts/q1_4/report.py`](../scripts/q1_4/report.py) writes the markdown reports from the JSON and reads no data. [`scripts/q1_4/pass_bench.py`](../scripts/q1_4/pass_bench.py) times the blocked pass against checkpoint A's.

M5.0, the SVD diagnostics of LR3's interaction tables ([`research/Q1.4_M5.md`](research/Q1.4_M5.md), checkpoint B):

- [`scripts/q1_4/spectral.py`](../scripts/q1_4/spectral.py) holds the matrix tools: lane tables as full antisymmetric matrices, main-effect removal, SVD with a fallback driver, real Schur factors, weighted low-rank approximation with weighted main effects, parallel-analysis nulls, principal angles and soft-thresholding.
- [`scripts/q1_4/svd.py`](../scripts/q1_4/svd.py) runs the ten diagnostics in resumable stages, with the six half-fold LR3 fits and nine strength refits saved to `outputs/q1_4/m5/fits/` (git-ignored). Stage results are cached in `outputs/q1_4/m5/stages/` and arrays in `artifacts/` (both git-ignored). It writes `outputs/q1_4/m5/svd.json`, the committed result of the 2026-12-19 run.
- [`scripts/q1_4/svd_report.py`](../scripts/q1_4/svd_report.py) writes `outputs/q1_4/m5/svd.md`, `verdicts.json` and the figures in `outputs/q1_4/m5/figures/` from the JSON, and reads no data.

M5.1 and M5.2, the low-rank and hybrid interaction models ([`research/Q1.4_M5.md`](research/Q1.4_M5.md) §4, §5 and checkpoints C1 and C2). Checkpoint C2 ran them on real data: the equivalence experiment and the optimizer benchmark on 1M games, and one full-scale M5.1 pilot fit. Nothing is tuned yet.

- [`src/lowrank.py`](../src/lowrank.py) holds the models. Each writes LR3's coefficient vector as a function of its own parameters and reuses LR3's pass, so `src/logistic.py` is unchanged. M5.1 builds every table from centred factors, `PQᵀ` or `PQᵀ − QPᵀ` for lanes. The convex hybrid M5.2 keeps LR3's tables under a spectral Huber penalty. The factorized hybrid M5.2F adds full residual tables to M5.1's factors. The module also holds singular value thresholding, the split of a fit into `L` and `R`, the optimality certificate and the preconditioner.
- [`scripts/q1_4/m5.py`](../scripts/q1_4/m5.py) is the harness: configurations, setups, starts, fits with mid-fit checkpoints and the restart protocol, the residual empirical Bayes estimator, and checkpoint C2's three stages, `equivalence`, `bench` and `full_fit`. Every fit and benchmark run is stored in `outputs/q1_4/m5/c2/fits/` (git-ignored) with a fingerprint of its data, games, spec, start, device, threads, code and library versions, and is reused only under an equal fingerprint. `--smoke` runs every stage on 3,000 games, and CUDA requested but missing stops a run unless `--allow-cpu-fallback`.
- [`scripts/q1_4/m5_torch.py`](../scripts/q1_4/m5_torch.py) is the same data pass on a torch device, for the GPU path. Importing it never imports torch. C2 measured it 1.2 to 1.5 times faster than 6 CPU threads, at about 2 GB of resident memory, so the CPU stays the default (D-113).
- [`scripts/q1_4/m5_pilot.py`](../scripts/q1_4/m5_pilot.py) compares the full-scale pilot with LR3, pooled counting and M5.0's compression; [`scripts/q1_4/m5_device.py`](../scripts/q1_4/m5_device.py) measures the full-scale pass per device and [`scripts/q1_4/m5_cuda_memory.py`](../scripts/q1_4/m5_cuda_memory.py) the host memory of each CUDA step; [`scripts/q1_4/m5_certificate.py`](../scripts/q1_4/m5_certificate.py) continues the H-F fit past its stop and [`scripts/q1_4/m5_summation.py`](../scripts/q1_4/m5_summation.py) tests the CPU/GPU gradient tolerance against a reordering of the games.
- Checkpoint C2.1 added the execution safeguards and the certificate record. [`scripts/q1_4/m5_guard.py`](../scripts/q1_4/m5_guard.py) holds the resource policies (D-121) and the watchdog, the pause file, execution plans, the persistent ledger and its gate (D-122). [`scripts/q1_4/m5_queue.py`](../scripts/q1_4/m5_queue.py) runs a plan's experiments in order, one process each, with exit codes 0 to 6. A real run of `m5.py` needs `--plan` and `--experiment`; plans are in [`scripts/q1_4/plans/`](../scripts/q1_4/plans/) (`d.json`, checkpoint D's draft; `c2.json`, C2's runs). `src/lowrank.certify` records each fit's stationarity, off-support optimality, balance and duality gap (D-119), and `m5_torch.gradient_bound` is the CPU/GPU gradient criterion (D-120). [`scripts/q1_4/m5_c21.py`](../scripts/q1_4/m5_c21.py) is C2.1's targeted verification and the arithmetic of checkpoint D's estimates.
- Checkpoint D1 added every remaining experiment (Q1.4_M5, checkpoint D1). [`scripts/q1_4/m5_d.py`](../scripts/q1_4/m5_d.py) holds D's stages: scopes (the training fold, the 500k pilot and their halves, each with its own setup, LR3 reference and fit store under `outputs/q1_4/m5/d/fits/`, git-ignored), and a `Study` that runs M5.1's sweep, selection and seeds, D-111's residual diagnostic, the H-C path, M5.2F and the half-fold fits as a replay over the store, so a later experiment rebuilds an earlier one's selections from stored fits. [`scripts/q1_4/m5_eval.py`](../scripts/q1_4/m5_eval.py) scores every comparator on validation with paired, clustered comparisons, calibrated variants, strata and selection optimism. [`scripts/q1_4/m5_m53.py`](../scripts/q1_4/m5_m53.py) builds M5.3's five residual definitions and [`scripts/q1_4/m5_residuals.py`](../scripts/q1_4/m5_residuals.py) analyses them. [`scripts/q1_4/m5_report.py`](../scripts/q1_4/m5_report.py) writes checkpoint D's report, figures and tables from the records and reads no data. `m5_guard.plan_fingerprints` makes a changed prerequisite invalidate its dependents transitively (D-131), and `m5_queue` adds `--status`, `--pause`, `--gpu-check` and `--resume`. A D run writes `outputs/q1_4/m5/d/<name>.json` and `d/stages/<name>/<stage>.json`. The GPU smoke run and the 500k pilot ran through [`scripts/q1_4/plans/d_pilot.json`](../scripts/q1_4/plans/d_pilot.json) (D-133); the pilot's record is `outputs/q1_4/m5/d/d1_pilot_500k.json`, its report `outputs/q1_4/m5/pilot/report/` (Q1.4_M5, checkpoint D1-P).

M5T, the targeted hybrid study ([`research/Q1.4_M5T.md`](research/Q1.4_M5T.md), D-140), chose the engine's value model: M5.2F, with LR3 as the fallback (D-148). It replaced checkpoints D2 and D3:

- [`scripts/q1_4/m5_replan.py`](../scripts/q1_4/m5_replan.py) reproduces the brief's numbers from stored fits. It fits nothing.
- [`scripts/q1_4/m5_t.py`](../scripts/q1_4/m5_t.py) holds the training stages: the 500k gates, the cross-fitted residual penalties, the staged search of M5.2F in its convex form, the LR3 control with revised penalties, the half-fold fits and the factorized cross-check.
- [`scripts/q1_4/m5_t_eval.py`](../scripts/q1_4/m5_t_eval.py) scores the models on validation, applies the selection rule of the brief's §5.1, analyses the shared and residual parts, and exports the artifacts.
- [`scripts/q1_4/plans/t.json`](../scripts/q1_4/plans/t.json) is its plan, with its own ledger in `outputs/q1_4/m5/ledger/t/`. The records are in `outputs/q1_4/m5/t/`, with the decision trail in `decisions.tsv`.
- [`scripts/q1_4/m5_t_split.py`](../scripts/q1_4/m5_t_split.py) takes the residual part apart and looks up the League examples, from stored fits, the exported model and the validation fold.
- [`scripts/q1_4/m5_t_report.py`](../scripts/q1_4/m5_t_report.py) writes `outputs/q1_4/m5/t/report.md` and the figures from the records, and reads no data.

The engine loads M5.2F without its residual part and with a constant on the baseline (D-153). [`scripts/q1_4/m5_engine.py`](../scripts/q1_4/m5_engine.py) explains the blue-side offset, builds that artifact from M5.2F's, checks it and names it in `outputs/models/index.json`. Its record and report are in `outputs/q1_4/m5/engine/`, and the write-up is [`research/Q1.4_engine_model.md`](research/Q1.4_engine_model.md).

M6, the transformer study ([`research/Q1.4_M6.md`](research/Q1.4_M6.md), D-158), closed at checkpoint E (D-192 to D-196), and with it the ML investigation (D-195). Checkpoint B trained all three networks at full scale, and no network replaces the engine's model. Checkpoint C averaged 20 seeds of neural pairs and exported the engine blended with their average as `outputs/models/m6blend20-1619-1623-699dae9d`, the proposed candidate for the acceptance look (OD-67). Checkpoint D trained 50 more pair networks of five configurations, and its pre-registered rule selected the engine stacked with one average per configuration, exported as `outputs/models/m6stack70-1619-1623-cdc26f8d`, now the production candidate in place of C's (D-196). Checkpoint E added checkpoint B's attention average to that stack from stored validation effects. The result, 0.121 × 10⁻³ better, is the predictive benchmark, kept as a recipe in `outputs/q1_4/m6/e/benchmark.json` (D-194). `index.json` still selects the engine's model. Its files:

- [`src/transformer.py`](../src/transformer.py) holds the networks, their parameters and a numpy forward pass, without torch. One mixer is attention, the other is limited to pairs of champions.
- [`scripts/q1_4/m6_torch.py`](../scripts/q1_4/m6_torch.py) is the torch pass and training loop, with checkpoints that resume to the same bits, and checkpoints A and B's GPU meter. [`scripts/q1_4/gpu_meter.py`](../scripts/q1_4/gpu_meter.py) replaces that meter from checkpoint C on: one file per session, so concurrent processes keep each other's time.
- [`scripts/q1_4/m6.py`](../scripts/q1_4/m6.py) lists every fit and runs the stages. [`scripts/q1_4/m6_eval.py`](../scripts/q1_4/m6_eval.py) holds the statistics, and [`scripts/q1_4/m6_report.py`](../scripts/q1_4/m6_report.py) renders the records in `outputs/q1_4/m6/`.
- [`scripts/q1_4/plans/m6a.json`](../scripts/q1_4/plans/m6a.json) is its plan. The fits and offsets are git-ignored.
- Checkpoint B (2026-12-25) trains all three networks on the full training fold. [`scripts/q1_4/m6b.py`](../scripts/q1_4/m6b.py) runs its stages: the search on held-out training games and the final seeds. [`m6b_folds.py`](../scripts/q1_4/m6b_folds.py) makes M6-R's five-fold offsets from M5T's own fitting code. [`m6b_eval.py`](../scripts/q1_4/m6b_eval.py) scores every fit and ensemble and measures scoring cost. [`m6b_export.py`](../scripts/q1_4/m6b_export.py) writes M6-P as per-patch pair tables with a parity check. [`m6b_report.py`](../scripts/q1_4/m6b_report.py) renders `outputs/q1_4/m6/b/report.md`. The plans are [`m6b.json`](../scripts/q1_4/plans/m6b.json) for the GPU stages and [`m6b_eval.json`](../scripts/q1_4/plans/m6b_eval.json) for the CPU stages.
- Checkpoint C (2026-12-25) averages 20 seeds of M6-P. [`scripts/q1_4/m6c.py`](../scripts/q1_4/m6c.py) runs its stages and reuses checkpoint B's first three seeds by fingerprint. [`m6c_eval.py`](../scripts/q1_4/m6c_eval.py) scores seed averages of every size over reproducible random subsets and applies the rules of §C3. [`m6c_export.py`](../scripts/q1_4/m6c_export.py) writes the selected blend as one format-2 artifact and checks it. [`m6c_report.py`](../scripts/q1_4/m6c_report.py) renders `outputs/q1_4/m6/c/report.md` and the learning curve. The plans are [`m6c.json`](../scripts/q1_4/plans/m6c.json) and [`m6c_eval.json`](../scripts/q1_4/plans/m6c_eval.json).
- Checkpoint D (2026-12-25) tests ensemble diversity: M6-P seeds to 50, and widths 32 and 128 and decays 0.1 and 0.03 with five seeds each. [`scripts/q1_4/m6d.py`](../scripts/q1_4/m6d.py) holds the configurations, trains them and reuses checkpoint C's 20 seeds by fingerprint. [`m6d_eval.py`](../scripts/q1_4/m6d_eval.py) applies the rules of §D3 with memory-mapped effects, and [`m6d_report.py`](../scripts/q1_4/m6d_report.py) renders `outputs/q1_4/m6/d/report.md` and its two figures. The plans are [`m6d.json`](../scripts/q1_4/plans/m6d.json) and [`m6d_eval.json`](../scripts/q1_4/plans/m6d_eval.json). [`m6d_export.py`](../scripts/q1_4/m6d_export.py) writes the selected candidate as one format-2 artifact, built from weighted groups of averaged networks, and checks it with checkpoint C's checks, under [`m6d_export.json`](../scripts/q1_4/plans/m6d_export.json). The fits first stopped at 16 of 50 (D-184), and [`m6d_interim.py`](../scripts/q1_4/m6d_interim.py) scored those as an exploratory reading under [`m6d_interim.json`](../scripts/q1_4/plans/m6d_interim.json), in `outputs/q1_4/m6/d/interim/` (D-185).
- Checkpoint E (2026-12-25) trains nothing. [`scripts/q1_4/m6e.py`](../scripts/q1_4/m6e.py) scores K4, C's candidate with attention and K4 with attention from D's and B's stored effects, applies the rules of §E3, measures how much the forecasts move (§E4), writes `outputs/q1_4/m6/e/evaluate.json` and the benchmark's recipe `benchmark.json`, and renders `report.md`. Its plan is [`m6e.json`](../scripts/q1_4/plans/m6e.json).

The engine's first code is in [`src/engine/`](../src/engine/) and imports only numpy and the standard library. [`artifact.py`](../src/engine/artifact.py) saves, loads and checks a versioned value-model artifact, in format 1 or, with pair tables per patch, format 2. [`value.py`](../src/engine/value.py) answers questions from one: a draft's log-odds, every candidate for an open slot, the additive breakdown and the support counts. [`ENGINE_ARCHITECTURE.md`](ENGINE_ARCHITECTURE.md) describes both.

## 5a. Phase 2A: the engine in the browser

Phase 2A (D-197 to D-202) made the value model run client-side, with no server. [`architecture/08-browser-inference.md`](architecture/08-browser-inference.md) is the full description, and [`architecture/README.md`](architecture/README.md) the overview of the whole system.

- [`src/engine/bundle.py`](../src/engine/bundle.py) writes an artifact's scoring tables as one binary bundle: magic bytes, a container version, a JSON header, 64-byte-aligned little-endian tables byte for byte, and a trailing SHA-256. Encoding is deterministic.
- [`scripts/phase2/export_bundle.py`](../scripts/phase2/export_bundle.py) exports a model to `outputs/browser/<version>.bin` (git-ignored), with `value.py`'s answers on 400 generated drafts in `<version>.parity.json` (git-ignored) and a committed record of sizes and hashes. `--fixtures` writes two small synthetic bundles and their parity files into the library's tests.
- [`packages/draft-engine/`](../packages/draft-engine/) is the TypeScript library: `decodeBundle` and `verifyBundle` read the file into typed-array views, `PairwiseModel` ports `value.py` operation for operation, and `scoreDraft`, `decompose` and `substitutions` build on its `ValueModel` interface. It has no runtime dependencies and no framework. Partial-draft scores carry `provisional: true`, and the error scale is typed `HeuristicSE`.
- Its tests compare every output with Python's: exact (0) for log-odds, terms and candidates on K4, the engine's model and LR3, and within 1.1 × 10⁻¹⁶ for probabilities. [`bench/`](../packages/draft-engine/bench/) measures loading, memory and scoring in Node and headless Edge; results are in [`outputs/browser/bench/report.md`](../outputs/browser/bench/report.md).
- [`tests/test_engine_bundle.py`](../tests/test_engine_bundle.py) checks the bundle from Python, and [`tests/test_docs.py`](../tests/test_docs.py) checks the architecture documents' links, anchors, diagrams and diagram index.

The results are in [`research/Q1.4.md`](research/Q1.4.md) (final report). On the validation fold, LR3 improves on the side-and-server baseline by 11.05 × 10⁻³ nats, against 10.62 for the pooled control and 8.61 for `count_pairs`. Every model selected the empirical-Bayes strength penalty and half the empirical-Bayes interaction penalties. These are validation numbers from models tuned on the same games; stage 1.5 takes the frozen test-fold look. In M5T, M5.2F reaches 11.59 after calibration, against 11.07 for calibrated LR3 ([`research/Q1.4_M5T.md`](research/Q1.4_M5T.md), report).

## 6. How to run everything

One-time setup, on Windows, from the project root:

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

| Task | Command |
|---|---|
| Build the arrays from the fixed dataset (about 10 minutes) | `.venv\Scripts\python -m scripts.p0.build` (`--force` to replace a build) |
| Check that the database and arrays are unchanged | `.venv\Scripts\python -m scripts.p0.build --verify` |
| Audit the arrays | `.venv\Scripts\python -m scripts.p0.audit` |
| Print one game from the database and from the arrays | `.venv\Scripts\python -m scripts.p0.show_game` |
| Apply Q1's selection and write its manifest (about 6 seconds) | `.venv\Scripts\python -m scripts.q1_2.select` |
| Write the split manifest (about 1 minute, 0.9 GB) | `.venv\Scripts\python -m scripts.q1_3.splits` |
| Recompute the split's coverage statistics (about 2 minutes, 1.0 GB) | `.venv\Scripts\python -m scripts.q1_3.coverage` |
| Check the clustered intervals on synthetic worlds (about 3 minutes; `--fast` for seconds) | `.venv\Scripts\python -m scripts.q1_3.variance_check` |
| Validate the leave-players-out readout on synthetic worlds (about 6 minutes; `--fast` for seconds) | `.venv\Scripts\python -m scripts.q1_3.synthetic` |
| Rehearse the benchmark run at full scale with coin flips for test outcomes (about 31 minutes, 1.4 GB) | `.venv\Scripts\python -m scripts.q1_3.benchmark --dry-run --out <scratch dir>` |
| Freeze the benchmark plan (about 4 minutes, 1.0 GB). Already done; rerunning changes the plan's hash | `.venv\Scripts\python -m scripts.q1_3.benchmark --freeze` |
| The benchmark scoring run (about 28 minutes, 1.4 GB). Done once on 2026-12-18; it refuses to run again | `.venv\Scripts\python -m scripts.q1_3.benchmark` |
| Rewrite `benchmark.md` from `benchmark.json` (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_3.benchmark --report` |
| Stage 1.4: the counting controls on validation (about 1 minute, 0.7 GB) | `$env:OPENBLAS_NUM_THREADS = "1"; .venv\Scripts\python -m scripts.q1_4.logistic --controls` |
| Stage 1.4: the optimizer benchmark on 1M games (about 2 hours, 1.1 GB) | `.venv\Scripts\python -m scripts.q1_4.logistic --bench` |
| Stage 1.4: the blocked pass against checkpoint A's (about 4 minutes, 0.9 GB) | `.venv\Scripts\python -m scripts.q1_4.pass_bench` |
| Stage 1.4: checkpoint B's full-scale LR3 fit (about 25 minutes, 1.1 GB) | `.venv\Scripts\python -m scripts.q1_4.tune --full-run` |
| Stage 1.4: tune every LR model; resumes from saved fits (hours) | `.venv\Scripts\python -m scripts.q1_4.tune --tune` |
| Stage 1.4: the validation evaluation and coefficient analysis | `.venv\Scripts\python -m scripts.q1_4.evaluate` |
| Stage 1.4: the diagnostics of the LR report's R14 (about 46 minutes, 1.1 GB) | `.venv\Scripts\python -m scripts.q1_4.diagnostics` |
| Stage 1.4: rewrite every report from its JSON (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.report` |
| Stage 1.4, M5.0: the SVD diagnostics, resumable with `--redo <stage>` (82 min, 1.15 GB) | `.venv\Scripts\python -m scripts.q1_4.svd` |
| Stage 1.4, M5.0: figures and report from `svd.json` (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.svd_report` |
| Stage 1.4, M5 checkpoint C2: its real runs through their plan, with the equivalence experiment gating the rest (Q1.4_M5 C21.13) | `.venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/c2.json` |
| Stage 1.4, M5 checkpoint C2: the pilot comparison (1 min) | `.venv\Scripts\python -m scripts.q1_4.m5_pilot` |
| Stage 1.4, M5 checkpoint C2.1: the targeted verification, one part at a time (seconds to 5 min each; Q1.4_M5 C21.13) | `.venv\Scripts\python -m scripts.q1_4.m5_c21 --part certificate` (also `gpu`, `counters`, `precision`, `efficiency`, `earlystop`, `eta`) |
| Stage 1.4, M5 checkpoint D: the plan's state, elapsed time and ETA, running nothing (the plan is a draft until approved) | `.venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/d.json --status` |
| Stage 1.4, M5 checkpoint D: pause before gaming, confirm the GPU is free, resume (Q1.4_M5 D1.8) | `... --pause`, `... --gpu-check`, `... --resume` on the same command |
| Stage 1.4, M5 checkpoint D: every D stage as a smoke run on 3,000 games, no plan needed (minutes) | `.venv\Scripts\python -m scripts.q1_4.m5 --smoke --stages pilot,m51_sweep,m51_select,m51_seeds,halves_m51,residual_diagnostic,hc_path,hf,halves_hybrid,evaluate,m53 --device cpu --name smoke` |
| Stage 1.4, M5 checkpoint D: the GPU smoke run and the 500k pilot (about 35 min on the GPU; D-133) | `.venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/d_pilot.json` |
| Stage 1.4, M5 checkpoint D: the pilot's report from its record (seconds) | `.venv\Scripts\python -m scripts.q1_4.m5_report --names d1_pilot_500k --dest outputs/q1_4/m5/pilot/report` |
| Stage 1.4, M5 checkpoint D: the report, figures and tables from the records (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.m5_report` (`--smoke` for smoke records) |
| Stage 1.4, M5 checkpoint C2: a record's report (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.m5 --report --name m5` |
| Check torch, CUDA and the GPU's architecture (C2 step 3) | `.venv\Scripts\python -m scripts.q1_4.m5_torch --check --device cuda` |
| Stage 1.4, M5T: the replan's measurements, one part at a time (seconds to half a minute each, 0.9 GB, fits nothing) | `$env:OPENBLAS_NUM_THREADS = "1"; .venv\Scripts\python -m scripts.q1_4.m5_replan --part attribution` (also `floor`, `convex`, `gates`, `gauge`, `engine`, `eta`) |
| Stage 1.4, M5T: the whole targeted study, resumable, with `--status`, `--pause` and `--gpu-check` as in checkpoint D | `$env:OPENBLAS_NUM_THREADS = "1"; .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/t.json --resume` |
| Stage 1.4, M5T: the residual part's pieces and the League lookups, after the plan has run (15 seconds, 0.9 GB, fits nothing) | `$env:OPENBLAS_NUM_THREADS = "1"; .venv\Scripts\python -m scripts.q1_4.m5_t_split` |
| Stage 1.4, M5T: the report and figures from the records (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.m5_t_report` |
| Stage 1.4: the blue-side offset and the engine's model, after the M5T plan (2 minutes, 1.2 GB, no model fit; `--report` rewrites the report in seconds) | `$env:OPENBLAS_NUM_THREADS = "1"; .venv\Scripts\python -m scripts.q1_4.m5_engine` |
| Stage 1.4, M6 checkpoint A: every stage in order; stored fits are reused and take no GPU time (about 25 minutes on the CPU, and 28 on the GPU from scratch) | `$env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"; .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/m6a.json` |
| Stage 1.4, M6: the report and figure from the records (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.m6 --stage report` |
| Stage 1.4, M6 checkpoint B: the GPU stages, then the CPU stages; stored fits and fold fits are reused (about 4 hours from scratch, of which 2.5 for the five fold fits) | `$env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"; .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/m6b.json`, then the same with `plans/m6b_eval.json` |
| Stage 1.4, M6 checkpoint B: the report and figures from the records (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.m6b --stage report` |
| Stage 1.4, M6 checkpoint C: the seeds on the GPU, then the evaluation and the export; stored fits are reused (about 30 minutes from scratch, 4 for the CPU stages) | `$env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"; .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/m6c.json`, then the same with `plans/m6c_eval.json` |
| Stage 1.4, M6 checkpoint C: the report and learning curve from the records (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.m6c --stage report` |
| Stage 1.4, M6 checkpoint D: the 50 new fits on the GPU, then the evaluation and the export; stored fits are reused (about 80 minutes from scratch, 9 for the CPU stages) | `$env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"; .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/m6d.json`, then the same with `plans/m6d_eval.json` and `plans/m6d_export.json` |
| Stage 1.4, M6 checkpoint D: the report and figures from the records (seconds, reads no data) | `.venv\Scripts\python -m scripts.q1_4.m6d --stage report` |
| Stage 1.4, M6 checkpoint D: the exploratory reading of the stored fits, then its report (about 6 minutes, then seconds) | `$env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"; .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/m6d_interim.json`, then `.venv\Scripts\python -m scripts.q1_4.m6d_report outputs/q1_4/m6/d/interim` |
| Stage 1.4, M6 checkpoint E: K4 and the transformer from stored effects, then the report (about 1 minute, then seconds) | `$env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"; .venv\Scripts\python -m scripts.q1_4.m6e --plan scripts/q1_4/plans/m6e.json --experiment e1_evaluate`, then `.venv\Scripts\python -m scripts.q1_4.m6e --report` |
| Run the tests, as CI does ([`CI.md`](CI.md)) | `.venv\Scripts\python -m unittest discover -s tests -t .` |
| Phase 2A: export a model as a browser bundle with its parity file (seconds, reads no data) | `.venv\Scripts\python -m scripts.phase2.export_bundle --version m6stack70-1619-1623-cdc26f8d` |
| Phase 2A: rewrite the library's synthetic test bundles (seconds) | `.venv\Scripts\python -m scripts.phase2.export_bundle --fixtures` |
| Phase 2A: the TypeScript library's type check, tests and build, from `packages/draft-engine/` | `npm ci`, then `npm run typecheck`, `npm test`, `npm run build` |
| Phase 2A: the benchmarks, from `packages/draft-engine/` (about 1 minute for 5 Edge runs of 3 models) | `npm run bench:node`, `npm run bench:browser`, then `npm run bench:report` |
| Phase 2A: regenerate the architecture overview's diagram index | `.venv\Scripts\python -m tests.test_docs --index` |
| Rerun the feasibility audit | `$env:PYTHONHASHSEED = "0"; .venv\Scripts\python scripts\feasibility_audit\extract.py data\collector\drafts.sqlite <outdir>`, then `analyze_games.py <outdir>` and the other analyses ([`FEASIBILITY_STUDY.md`](FEASIBILITY_STUDY.md) §2) |

## 7. Repository map

| Path | What it is |
|---|---|
| `src/` | Reusable library code. |
| `src/dataset.py` | The field registry and the loader for the P0 arrays (§2). The P0 manifest records its hash. |
| `src/selection.py` | Q1's selection rule, field uses, record, team swap and rare-role definition (§3). |
| `src/splits.py` | Q1's folds, reserved ids, nested subsamples and fitting designs (§4). |
| `src/evaluation.py` | Q1's losses, estimates, clustered intervals, metrics, leakage checks and test log (§4). |
| `src/champion_labels.py` | Hand-made champion labels: class, damage type, range and scaling. Q2 uses them only as a held-out probe (roadmap §8). |
| `src/engine/` | The engine's value-model artifact and inference, and the browser bundle's export, with no dependency on training code (§5, §5a). |
| `packages/draft-engine/` | The TypeScript inference library for browsers, Web Workers and Node, with its parity tests and benchmarks (§5a). The future website goes in `apps/web/`, not yet created (D-202). |
| `scripts/phase2/` | The bundle exporter and the parity files (§5a). |
| `scripts/` | Entry points, one folder per stage, run as `python -m scripts.<stage>.<name>`. |
| `scripts/p0/` | Build, verify and audit the P0 arrays, and print one game. The P0 manifest records the hash of `build.py`. |
| `scripts/q1_2/` | Write the Q1 selection manifest. |
| `scripts/q1_3/` | Write the split manifest and coverage report, run the synthetic validations, and the counting benchmark with its exact leave-ten-players-out evaluation (§4). |
| `src/transformer.py` | M6's draft networks in numpy (§5). |
| `src/logistic.py`, `src/lowrank.py`, `scripts/q1_4/` | Stage 1.4's models: the LR encoding and objective, the pooled control, the benchmark, tuning, evaluation and reports, M5.0's diagnostics, and M5's low-rank and hybrid models with their harness (§5). |
| `scripts/feasibility_audit/` | The read-only extraction and the analyses behind the feasibility study. |
| `tests/` | Unit and integration tests on synthetic data, local-only checks against the real data, and the check that active code never imports `legacy/` ([`CI.md`](CI.md)). |
| `outputs/p0/`, `outputs/q1_2/`, `outputs/q1_3/`, `outputs/q1_4/`, `outputs/feasibility_audit/` | Generated reports, manifests and logs. `outputs/q1_4/fits/` holds the fitted LR coefficients and is git-ignored, as are `outputs/q1_4/m5/fits/`, `outputs/q1_4/m5/artifacts/`, `outputs/q1_4/m5/c2/fits/`, `outputs/q1_4/m5/d/fits/` and `outputs/q1_4/m5/t/fits/`. `outputs/q1_3/test_plan.json` is the test plan, written by hand, with the benchmark's frozen evaluations added by `scripts/q1_3/benchmark.py --freeze`. `outputs/q1_3/test_log.jsonl` is the append-only log of every test-fold evaluation. |
| `outputs/models/` | Exported value models, one folder per version, and `index.json`, which names the engine's model and its fallback. The weight files are git-ignored; the manifests, which hold their hashes, are committed. |
| `outputs/browser/` | Browser bundles and their parity files (git-ignored), the export records, and `bench/` with the benchmark results and report (committed). |
| `data/collector/` | The fixed dataset `drafts.sqlite` (read-only), the collector log and old CSV exports. Git-ignored. |
| `data/arrays/` | The P0 arrays and their manifest. Git-ignored. |
| `docs/` | The product vision, the roadmap, the engine architecture, this overview, the frozen feasibility study, the CI guide, `research/`, which holds one brief and report per stage, and `architecture/`, the system's diagrams from the data to the browser. |
| `.github/workflows/ci.yml`, `requirements-ci.txt`, `requirements-ci-torch.txt` | Continuous integration and the packages its two jobs install. |
| `.claude/skills/verify-lol-draft/` | Drives the command-line tools end to end against scratch data. |
| `legacy/` | Archived v1 and v2 models and the retired collector ([`legacy/README.md`](../legacy/README.md)). Active code never imports it. |

A new stage puts reusable code in `src/`, entry points in `scripts/<stage>/`, tests in `tests/`, generated reports in `outputs/<stage>/` and its brief and report in `docs/research/<stage>.md`.

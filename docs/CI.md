# Continuous integration

*Added in P0 (D-020). The workflow is [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).*

Continuous integration (CI) reruns the test suite on a fresh GitHub-hosted Linux machine for every push and every pull request. It answers one question: does the code, as committed, pass its tests on a machine that has none of our data, keys, GPU or local setup? It does not answer whether the dataset is right or whether a result is good. Those checks need the real data and stay on the local machine.

## Run the same tests locally

From the project root:

```
.venv\Scripts\python -m unittest discover -s tests -t .
```

This is the command CI's first job runs. Phase 2A (2026-12-25) added 11: 7 in `tests/test_engine_bundle.py` and 4 in `tests/test_docs.py`, about 2 seconds together. Before them it ran 534 tests since M6's checkpoint D (2026-12-25), in 274 seconds on the project machine: checkpoint D added 18 in `tests/test_m6d.py`. It ran 516 at checkpoint C, which added 10 in `tests/test_m6c.py` and 4 format-2 cases in `tests/test_engine_artifact.py`. It ran 502 tests at M6's checkpoint B, in 271 seconds on the idle project machine and 416 while two GPU runs shared it. The 489 tests of M6's checkpoint A (2026-12-21) took about 290 seconds, one minute of it in the torch cases of `tests/test_m6.py`. Set `CUDA_VISIBLE_DEVICES=-1` to keep it off the GPU. It ran 471 tests with the engine's model (2026-12-21), twelve of them in `tests/test_m5_engine.py`, which take about 3 seconds. The 459 before them took about 231 seconds on one thread on the project machine. Do not run it while a `PAUSE` file exists in `outputs/q1_4/m5/`, because the file stops every in-process run that the tests start. At M5's checkpoint C2 it ran 304 tests: C2 added eight and moved the six torch cases into one test that runs them in a child process. The whole suite took 139 seconds on one thread on the project machine (2026-12-20). The 255 tests before C1 took 111 seconds on the project machine (2026-12-19), and C1's 46 new tests take about 30 seconds more on one thread (2026-12-20). Stage 1.4's 235 took 182 seconds while a tuning run held most of the CPU, and checkpoint A's 197 took about 81 seconds on an idle machine. `tests/test_tune.py` runs checkpoint B, the whole tuning protocol and the evaluation on one small synthetic dataset, which is most of the added time. `discover` finds every `tests/test_*.py` file. `-t .` makes the project root the import root, so tests import `src.dataset` and `scripts.p0.build` exactly as the code does.

Twelve tests run only locally as part of this command. CI's first job has no data, no torch, no matplotlib, no GPU and no Windows, so it reports them as skipped. The last two are launchers whose cases CI's second job runs directly:

- `test_m5_guard.Watchdog.test_the_windows_counters_read`, which needs Windows' memory counters;
- `test_m5_report.Report.test_figures_written_with_captions`, which needs matplotlib;
- the two tests in `tests/test_real_data.py`, which need `data/arrays/` and `data/collector/drafts.sqlite`;
- the three tests of `test_selection.RealSelection`, which need `data/arrays/` and the committed `outputs/q1_2/selection.json`;
- the three tests of `test_q1_3_reports.RealSplits`, which need `data/arrays/` and the committed `outputs/q1_3/splits.json`;
- `test_m5_torch.TorchCases`, which needs torch, installed in `.venv` (a CUDA build since checkpoint C2) but not in CI. It runs the six cases of `tests/m5_torch_cases.py` in a child process: four on the CPU device and two on CUDA, which skip where no GPU is present. Importing a CUDA build of torch commits about 0.9 GB of private memory on Windows, and in the shared test process that would push the peak-memory hard checks that later tests assert past 1,500 MB.
- `test_m6.Torch.test_every_torch_case_passes_in_a_child_process`, which runs `tests/m6_torch_cases.py` the same way, with CUDA hidden.

## What happens on every push

| Step | What it does | Why |
|---|---|---|
| Check out | Copies the commit into a new Ubuntu machine. | A clean machine has nothing we did not commit. |
| Set up Python 3.13 | Installs the same minor version as `.venv`. It caches downloaded packages between runs, keyed on `requirements-ci.txt`. | Different Python versions can behave differently. The cache avoids downloading numpy and scipy on every run. |
| Install test dependencies | `pip install -r requirements-ci.txt`, which is numpy and scipy, pinned to the versions in `.venv`. scipy joined in stage 1.4 for the L-BFGS and trust-region optimizers that `tests/test_logistic.py` checks (D-060). | The tests need nothing else. Installing the full `requirements.txt` (torch, xgboost, jupyter) would take minutes for no benefit. |
| Compile every Python file | `python -m compileall -q src scripts tests legacy` | Catches syntax errors in files no test imports, such as the archived code in `legacy/`. |
| Run the tests | The command above, with `-v` so the log names each test. | The actual check |

A run fails if any step fails. GitHub then marks the commit with a red cross, and a pull request shows the failure before it can be merged.

**A second job runs the tests that need torch** (since M6, D-163). It installs `requirements-ci-torch.txt`, the CPU build of `.venv`'s torch version, and runs `tests/m5_torch_cases.py` and `tests/m6_torch_cases.py`. The first job stays without torch and skips them. The CUDA cases still run only on the project machine: M5's with the local suite, M6's with `M6_CUDA_TESTS=1`, because they count against M6's GPU time budget.

**A third job checks the TypeScript inference library** (since Phase 2A, D-199). It works in `packages/draft-engine/`: Node 24 from `actions/setup-node`, `npm ci` from the lockfile (only `typescript` and `@types/node`), then `npm run typecheck` over the library, its tests and its benchmarks, `npm run build`, and `npm test`. The 26 tests compare the library with the Python engine on two committed synthetic bundles, formats 1 and 2, whose Python answers the first job regenerates and compares (`tests/test_engine_bundle.py`). Locally the same command also checks every exported real model in `outputs/browser/`, which CI does not have. Run it with `cd packages/draft-engine && npm ci && npm run typecheck && npm test`.

## The workflow file, line by line

```yaml
name: CI
```
The name shown in the GitHub **Actions** tab and next to each commit.

```yaml
on:
  push:
  pull_request:
```
The triggers. `push` runs on a push to any branch. `pull_request` runs on the merge result of a pull request, which can fail even when both branches pass alone.

```yaml
permissions:
  contents: read
```
The token the workflow receives can read the repository and nothing else. A future deployment job would ask for more, for itself only.

```yaml
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: true
```
Runs for the same branch or pull request share a group. A new push cancels the older run still in progress, because only the newest commit's result matters.

```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 10
```
One job named `test` on GitHub's current Ubuntu image. If a run hangs, it is stopped after 10 minutes. The tests themselves took 7 seconds in a Linux `python:3.13-slim` container on the project machine. Machine setup and the numpy and scipy installs add the rest. That timing predates stage 1.4, whose tests add about 45 seconds on the project machine.

```yaml
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.13"
          cache: pip
          cache-dependency-path: requirements-ci.txt
```
`uses:` runs a published action, here GitHub's own checkout and Python setup, pinned to their major version 7. `with:` passes the action its inputs.

```yaml
      - name: Install test dependencies
        run: python -m pip install -r requirements-ci.txt
```
`run:` executes a shell command. The other two `run:` steps compile and test, as described in the table.

## What CI verifies

Every test of the data layer uses synthetic data from [`tests/synthetic.py`](../tests/synthetic.py). That is a five-game database in which each game stands for one class of real data: different ban patterns, crawl sources, regions, patches, and durations on either side of 15 minutes.

| Tests | Failure they catch |
|---|---|
| `test_build.RoundTrip` | A field is decoded wrongly for some class of game, or the bookkeeping tables map to the wrong players. |
| `test_build.Codes` | Code tables sort as text (16.19 before 16.9), or depend on the order rows were inserted. |
| `test_build.Boundaries` | Processing in chunks and blocks changes the result. Every chunk size from 1 game upwards must give identical arrays. A limited build holds a different set of games than the start of a full build. A length check is off by one, tested at 4, 5 and 6 bans and at 77, 78 and 79 characters. |
| `test_build.Integrity` | A bad game goes unnoticed, for example a duplicate champion, a duplicate player, a champion both banned and picked, a 64-bit hash collision or conflicting champion names. The build reads a database with unmerged writes. A failed build leaves output that looks complete. `--verify` misses a changed array or a changed source file. |
| `test_build.Reproducibility` | A rebuild is not byte-identical. The player hash function changes, which would silently renumber every player. Player ids are not dense, or not shared across games. The build needs git. |
| `test_build.Registry` | A file exists without a registry entry, or with the wrong dtype. Bookkeeping fields load without the explicit flag (D-012). |
| `test_audit` | The audit misses a planted condition, or miscounts it. Each planted case has a known exact answer, such as the 900 s game that counts as 15 minutes and the 899 s game that doesn't. |
| `test_layout` | Code in `src/`, `scripts/` or `tests/` imports from `legacy/` (D-022). A planted snippet checks that the detector finds such imports. |
| `test_selection.Rule` | The 15-minute rule is off by one: the 899 s game must be dropped and the 900 s game kept. The record holds the wrong games, the wrong order, the wrong dtypes, or memory maps instead of arrays. |
| `test_selection.Fields` | A new P0 field is left without a Q1 use. A model input is added or removed without a decision-log entry. An input's value became known after the draft. |
| `test_selection.TeamSwap` | Swapping the teams in the raw game and encoding it differs from encoding the game and swapping the record. Swapping twice changes the record. A pick changes role, or the context changes. The signed strength incidences fail to change sign. A pair of slots changes class (lane, cross-role enemy or ally). |
| `test_selection.RareRole` | The rare-role boundary is off: a role with exactly 1% of a champion's picks is not rare, and 0.5% is. Shares ignore one side. Counting in blocks changes the counts. |
| `test_selection.Manifest` | The selection manifest miscounts per patch or per server, fails to reconcile with the P0 audit, or mis-scores the baselines when a group always or never wins. A changed P0 array passes the hash check. |
| `test_splits` | The keyed hash differs from SplitMix64's published outputs or from an independent pure-Python version, or depends on array order. Fold or reservation shares leave binomial tolerance. A subsample is not nested or not inside its pool. Any design lets a test game, a validation game, a game with a reserved id or a held-out server's game into a set it must not enter (Q1.3 §7). `splits.load` misaligns with the selection. `selection.load(removed=True)` is not the exact complement. |
| `test_evaluation` | A loss, gain or metric departs from its hand-computed value. The clustered variance fails to reduce to the independent formula without shared ids, miscounts games that share one or two ids, or loses its floor. An influence value disagrees with the jackknife, the HC0 sandwich or finite differences. The leak bracket misses a corner of the ρ square. Relabelling or permuting outcomes is not deterministic or not confined to its mask or group. The test log misses an edited, removed or reordered line, or an anchored last line. The clustered intervals cover off nominal on synthetic worlds (`scripts/q1_3/variance_check.py`, fast run). |
| `test_synthetic` | On synthetic worlds with a known leak (`scripts/q1_3/synthetic.py`, fast run), the leave-players-out slope finds a leak where none exists, misses a strong one, or its widened bracket misses the truth. A refit after relabelling the test outcomes changes any prediction, or a planted leak through all games' outcomes goes unnoticed. The permutation test fails, or misses a planted evaluation bug that scores training games. |
| `test_q1_3_reports` | The split manifest or coverage report fails on a synthetic build, or miscounts a fixture whose answers were derived by hand. Its brief-reproduction checks pass on data that cannot reproduce the brief. |
| `test_counting` | The counting models' tables, `τ²` or scores depart from a copy of the feasibility study's code. The side terms differ from the side-and-server baseline. A team swap fails to negate the draft part. Exact leave-ten-players-out removal, its per-id variant or its multiset variant differs from refitting from scratch without the removed games, on worlds with duos and shared cells. The count of removed games or the relations of shared games differ from a plain loop. A game whose players have no training game gets a nonzero shift. The calibration slope misses a planted slope. |
| `test_benchmark` | The benchmark run's patch-by-patch removal differs from `counting.exact_pass`, or its per-game losses from the shifts. The exact readout's leaks, `R_exact`, `Δ_new` or per-id leaks depart from direct computation. The term-level readout's estimate or influence values depart from `src.evaluation`'s subset means. H1.1's verdict rule misreads a case, including a non-positive pair gain. |
| `test_tune` | Checkpoint B, the tuning rules, the replay, the evaluation and the reports go wrong on a small synthetic dataset. Since checkpoint B of M5 (D-084), a larger LR model's validation loss above a smaller one's is a recorded diagnostic, never a hard check; a hard check compares penalized training objectives only for pairs of tight fits at matched penalties, and fails if the larger model's is higher. |
| `test_svd` | M5.0's matrix tools or its compression arithmetic go wrong ([`scripts/q1_4/spectral.py`](../scripts/q1_4/spectral.py), [`scripts/q1_4/svd.py`](../scripts/q1_4/svd.py)). A lane table is not antisymmetric, its singular values do not pair, or an even-rank truncation leaves the antisymmetric matrices. Centring misses a main effect. The real Schur factors miss the best even-rank approximation, are unbalanced, or change with a rounding-level change of the input. The weighted approximation fails to recover a planted noise-free main-effects-plus-low-rank matrix under uneven weights, fails to complete unobserved cells of an exact low-rank matrix, differs from SVD truncation under uniform weights, raises its objective, or does not move exactly with a gauge move. Parallel analysis misses its false-positive rate on pure noise or misses a planted disc game. Principal cosines, the soft-threshold residual, the one-cell noise variance or the split-half noise (half the difference of two half-data ridge estimates has the noise of a fit at twice the penalty) depart from their known values. Replacing a table by its change in group contributions differs from a full rescore, and compression is not gauge-invariant or not exact at full rank. |
| `test_lowrank` | M5's models go wrong ([`src/lowrank.py`](../src/lowrank.py)). A table differs from one built cell by cell, or the objective from a dense design matrix plus the penalties written out. A gradient differs from central differences. A team swap fails to negate the draft logit, or a lane table is not antisymmetric to the bit. Centring misses a main effect, or a factor rotation, a symplectic map of lane factors or a shift in the null space of the centring changes a prediction. A table exceeds its rank cap. Singular value thresholding is not the prox of the nuclear norm, or the spectral Huber penalty is not the minimized hybrid penalty, its gradient not `μR`, or its lane form not halved. A nested model fails to reduce to LR1, LR3 or M5.1. A converged convex hybrid misses its optimality conditions, the factorized hybrid at a rank that cannot bind misses the convex optimum by more than 10⁻⁸ nats per game, or the certificate passes a planted saddle. Planted low-rank tables are not recovered, or rank appears in a world without interactions. Five planted mutants of the module each go undetected. |
| `test_m5` | M5's harness goes wrong ([`scripts/q1_4/m5.py`](../scripts/q1_4/m5.py)). A configuration off the approved grids is accepted, or a penalty departs from its formula. A start is not the balanced truncation or not M5.0's compression, or random starts do not reproduce. A fit records the wrong provenance, a start from other games is accepted, or outcomes outside the training subset change a fitted bit. A resumed fit misses its checkpoint, its restart check or the uninterrupted fit's objective. A failed restart round is not rechecked, or a failed hard check fails to stop the later stages. The residual estimator departs from the pooled control at `L = 0`. Every C2 stage and the report run end to end on a synthetic arrays directory whose test-fold outcomes are 7. Since C2: a stored fit or benchmark run is reused, or a checkpoint resumed, when its code, data, games, spec, device or thread count differ, or a record without a fingerprint is reused; a rerun recomputes a stored unit or reads a stage file back; a smoke run passes more than 3,000 games to any data pass, reads the full-fold LR3, or accepts a larger subsample; CUDA requested but unavailable runs without `--allow-cpu-fallback` or records a CPU run as a GPU run; the full fit starts from an LR3 whose objective, gradient norm and validation loss on the training games do not reproduce its record. |
| `test_m5_torch` | Importing the GPU pass imports torch. Where torch is installed, in a child process, the torch pass on the CPU device or on CUDA departs from LR3's CPU pass by more than 10⁻¹² in `F` or 10⁻¹⁰ relative per gradient component, or two passes differ in any bit. |
| `test_m6` | M6's networks or rules go wrong ([`src/transformer.py`](../src/transformer.py), [`scripts/q1_4/m6_eval.py`](../scripts/q1_4/m6_eval.py)). A team swap fails to negate the draft effect, or an untrained network adds something. The pair control has an effect beyond pairs, or attention has none. The rule for full-scale training misreads a case. The split into pairs and the rest leaves something of a pure pair effect, or loses a planted three-champion effect. A composition count departs from a hand-counted draft. The GPU time meter loses time when a process dies, or does not stop at its limit. |
| `test_m6b` | M6 checkpoint B's bookkeeping goes wrong ([`scripts/q1_4/m6b.py`](../scripts/q1_4/m6b.py), [`m6b_folds.py`](../scripts/q1_4/m6b_folds.py), [`m6b_eval.py`](../scripts/q1_4/m6b_eval.py)). A training game lands in no fold or in folds of unequal size, or the folds follow the halves. A development game falls inside a smaller training subsample, so settings would be chosen on games a fit trained on. Two configurations of a search share a file name. An ensemble counts a component twice, or holds the residual without the factorization it corrects. |
| `test_m6b_export` | M6-P's per-patch pair tables ([`scripts/q1_4/m6b_export.py`](../scripts/q1_4/m6b_export.py)) stop reproducing the network on complete drafts, a team swap fails to negate them, or the patch axis loses the effects of a patch. |
| `test_m6c` | M6 checkpoint C goes wrong ([`scripts/q1_4/m6c_eval.py`](../scripts/q1_4/m6c_eval.py), [`m6c_export.py`](../scripts/q1_4/m6c_export.py), [`gpu_meter.py`](../scripts/q1_4/gpu_meter.py)): two concurrent GPU sessions drop each other's time, the budget ignores a session, the seed subsets change or repeat, the size rule or the `G∞ − b/N` fit is wrong, the blended tables stop equalling the weighted engine plus the mean network on complete drafts, or the gauge stops centring strengths on picks or keeping lanes antisymmetric. |
| `m6_torch_cases` (second job) | The torch pass departs from the numpy one. A repeated fit, or one interrupted twice and resumed, differs in any bit. Validation outcomes change a parameter. Attention fails to learn a planted three-champion effect, or the pair control learns it. Training on pure noise invents a large effect. |
| `test_engine_bundle` | The browser bundle loses or changes a number of the artifact, accepts a changed byte, another file or another container version, gives different bytes for the same artifact, or no longer matches the TypeScript library's committed fixtures. |
| `test_docs` | A link, heading anchor or line link in `docs/architecture/` points nowhere, a Mermaid block breaks GitHub's rules, a component document is not linked from the overview, or the overview's diagram index is out of date. |
| `packages/draft-engine` tests (third job) | Any output of the TypeScript library differs from the Python engine's by more than 10⁻¹² (log-odds, probability, terms, heuristic SE, candidates, support), a game count or NaN position differs, substitution differs from rescoring, a decomposition does not add up, a damaged or foreign bundle is accepted, bad input is not refused, or a draft does not survive structured cloning. |

## What CI cannot verify

- **The real data.** CI has no database. After any change to the build, run the build, `python -m scripts.p0.audit` and the local test command. `tests/test_real_data.py` checks one real game from every partition and boundary, and the audit checks all 11.6M. After any change to the selection, run `python -m scripts.q1_2.select` and the local test command. `test_selection.RealSelection` checks the real selection against the committed manifest. After any change to `src/splits.py`, run `python -m scripts.q1_3.splits` and the local test command. `test_q1_3_reports.RealSplits` checks the real fold assignment and reservation against the committed split manifest.
- **Windows-specific behaviour.** CI runs Linux. Two behaviours are tested only on the project machine: Windows refusing to delete a file that a memory map still holds open, which the build works around, and the Windows memory probe.
- **Scale.** Memory use and running time on 11.6M games show up only in a local full build. Each manifest records them.
- **Whether results are right.** Tests prove the code does what it was designed to do. They cannot show that the design answers the research question. That is what the stage briefs and reports are for.
- **Archived code.** CI only compiles `legacy/`. The verify skill runs the v2 recommender and the collector's offline commands locally, against scratch data.
- **Dependency drift.** If a package changes in `.venv` but not in `requirements-ci.txt`, CI tests a different environment from the one that produced the results.
- **Browsers.** The third job runs Node, not a browser. Parity in Edge, loading, memory and speed come from the local benchmark (`npm run bench:browser`), recorded in `outputs/browser/bench/`. The Mermaid diagrams were rendered once with mermaid 11 at Phase 2A, outside CI.
- **Anything before a push.** CI runs only on GitHub. Until a push, the local command is the only check.

## How future stages extend CI

- **Add a test file.** Name it `tests/test_<topic>.py`, and discovery runs it automatically. The workflow does not change.
- **Test with synthetic data that has known answers.** Q1.4 already plans synthetic drafts with planted effects, which a correct model must recover. Those are ideal CI tests: fast, deterministic, and they check behaviour, not implementation details.
- **Guard tests that need real data or a GPU** with `unittest.skipUnless`, as `tests/test_real_data.py` does. CI must never depend on them.
- **When a test needs a new package,** add it to `requirements-ci.txt` at the exact version installed in `.venv`. For PyTorch in Q1.4, install the CPU-only wheel in CI with `--index-url https://download.pytorch.org/whl/cpu`, because CI has no GPU.
- **Keep a run to a few minutes.** If a stage needs slower checks, add a second job or a scheduled workflow, so ordinary pushes stay fast.
- **Make tests deterministic.** Seed every random generator. Assert exact values where the computation is exact, and stated tolerances where it is floating point.
- **Never compare raw codes from two builds.** Codes are numbered per build. Compare decoded values, or check that the manifests match first.

## How this prepares for deployment

Nothing is deployed today. Roadmap §10, "Deployment and MLOps", describes what comes later. Three things in P0 are designed for it:

- Every built artifact carries a manifest that hashes its inputs and its code. A future model can carry the same kind of manifest, and that is what makes a version identifiable and a rollback exact.
- The same command runs locally and in CI. A future release workflow can require this workflow to pass before it builds anything.
- The workflow's token is read-only. Deployment would be a separate workflow, triggered by a release rather than by every push, with its own permissions.

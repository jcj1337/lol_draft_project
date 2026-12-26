# Data, splits and the training pipeline

[Architecture overview](README.md) · previous: none · next: [Baseline and calibration](02-baseline-and-calibration.md)

| | |
|---|---|
| What it is | The fixed dataset, the frozen arrays built from it, the one inclusion rule, the train, validation and test folds, the leakage safeguards, and the plan, ledger and fingerprint machinery that turns a training run into a committed record and an artifact. |
| Selected production candidate (K4, `m6stack70-1619-1623-cdc26f8d`) | Trained on the train fold and blended on the validation fold described here. Its manifest carries this pipeline's provenance: the P0 and selection hashes and the `test_outcomes` note. |
| Predictive benchmark (K4T, K4 + attention) | Same folds. K4T is a recipe in [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json), not an artifact. |
| Engine's loaded model (`m52f-shared-1619-1623-0bdbd875`) | Same folds. Named in [`index.json`](../../outputs/models/index.json). |
| At inference | Nothing from this document runs. Only the manifest's `dataset` and `training` blocks travel with an artifact. |

**The gist.** Every model in the project sees the same 11,450,376 games of at least 15 minutes. A keyed hash of each game's `rowid` puts 70% in train, 10% in validation and 20% in test. Models train on train and are tuned, blended and calibrated on validation. No fitted model has read a test-fold outcome. Real runs go through a plan, a gate and a ledger, so a result is reused only when its code, data and upstream results are unchanged.

## Where it sits

```mermaid
flowchart LR
    db["drafts.sqlite<br/>11,615,690 games<br/>read-only"] --> p0["P0 arrays<br/>memory-mapped .npy"]
    p0 --> sel["Selection<br/>duration ≥ 900 s"]
    sel --> spl["Splits<br/>train, validation, test"]
    spl --> fits["Fits<br/>LR3, M5.2F, M6"]
    fits --> rec["Records<br/>JSON, report.md"]
    rec --> art["Artifact<br/>outputs/models/version"]
    art --> eng["Engine and browser<br/>inference"]
```

This document covers everything left of the artifact. [Baseline and calibration](02-baseline-and-calibration.md) and [matrix factorization](03-matrix-factorization.md) describe what the fits are.

## Intuition

**One fixed dataset.** The project uses only the 11,615,690 matches in `data/collector/drafts.sqlite` (D-006). It never grows. So the test fold cannot be refreshed once it is spent, and every safeguard below exists to protect it.

**One game is one observation.** A game is stored once, blue first, as `(context, draft, outcome)`. The context is the server and the patch. The draft is ten champion codes, blue top to support, then red. The outcome is whether blue won (D-030). Swapped copies of games are never stored. They would force any side term to zero and shrink naive standard errors by about √2 with no new evidence ([Q1.2 §6](../research/Q1.2.md#6-side-and-the-team-swap)).

**One inclusion rule.** Keep a game if it lasted at least 900 seconds (D-031). Games that ended before 15 minutes are rare (165,314, or 1.42%) and abnormal: minute 15 holds 33 times as many endings as the average minute from 4 to 14, which fits the surrender vote opening at 15 minutes (speculative, [Q1.2 §3.1](../research/Q1.2.md#31-the-one-rule-at-least-15-minutes)).

**Why the split is a hash.** A game's fold comes from `u(rowid, key)`, a deterministic function of the game's own id. It does not depend on array order, the numpy version, the platform or `PYTHONHASHSEED`. A game keeps its fold on every machine and after any rebuild ([Q1.3 §14](../research/Q1.3.md#14-reproducibility-and-seed-management)). No split file is stored. The code is the split, and a manifest pins it with hashes (D-036, D-039).

**Why some players are reserved.** A forecast could learn people instead of champions. Suppose one player supplies 210 of the 20,000 training games with Udyr in the jungle and wins more than the average Udyr player. Those games pull the Udyr cell toward that person, and the model then "predicts from the draft" what it learned about them in their test games ([Q1.3 §2.1](../research/Q1.3.md#2-the-problem-every-game-has-ten-players)). A fully player-disjoint split would discard most games, because a game has ten players. So 2% of player ids are reserved, a refit excludes every game holding one, and the paired comparison measures the leak (D-040).

## Architecture

### The data path

```mermaid
flowchart TD
    subgraph train["Training (offline, Python)"]
        db["drafts.sqlite<br/>opened mode=ro"] -->|"scripts/p0/build.py<br/>one read-only pass"| arr["data/arrays<br/>30 .npy fields, 1.16 GiB<br/>manifest.json with SHA-256"]
        arr -->|"selection.mask<br/>duration ≥ 900"| games["Selected games<br/>11,450,376"]
        games -->|"splits.folds<br/>u(rowid, 0x513A)"| folds["train 8,013,207<br/>validation 1,146,704<br/>test 2,290,465"]
        folds -->|"q1_4 logistic.load<br/>non-test rows only"| data["Train and validation arrays<br/>champ, patch, platform, blue_win"]
        data --> fit["Fits under a plan<br/>CPU or GPU"]
        fit --> store["Fit store<br/>theta .npy + record .json"]
        store --> recs["Stage records<br/>outputs/q1_4/.../*.json"]
        recs --> exp["Export stage<br/>artifact.save"]
    end
    subgraph infer["Inference (engine)"]
        art["outputs/models/version<br/>tables + manifest"] --> eng["src/engine/value.py"]
    end
    exp --> art
    folds -.->|"test fold: no outcome read by any fit"| locked["test_log.jsonl<br/>10 entries, counting benchmark only"]
```

- **P0** ([`scripts/p0/build.py`](../../scripts/p0/build.py)) reads the database once and writes one memory-mapped array per field. [`src/dataset.py`](../../src/dataset.py#L35) is the registry. Each field is tagged `draft`, `identity`, `result`, `collected` or `audit`, so a later reader knows when its value became known. `load()` refuses audit fields without an explicit flag ([line 81](../../src/dataset.py#L81)).
- **Selection** ([`src/selection.py`](../../src/selection.py#L59)) is a mask, not a file. Its field registry `FIELD_USE` ([line 34](../../src/selection.py#L34)) admits three inputs, `champ`, `platform` and `patch`, and one target, `blue_win`.
- **Splits** ([`src/splits.py`](../../src/splits.py#L80)) assign folds and reserved ids from keyed hashes.
- **The training loader** ([`scripts/q1_4/logistic.py`](../../scripts/q1_4/logistic.py#L122)) reads every per-game field only at the selected rows whose fold is not test, then recomputes the fold of every row it read from that row's own `rowid` as a hard check ([line 136](../../scripts/q1_4/logistic.py#L136)).

### The plan, ledger and fingerprint machinery

Every real training run since checkpoint C2.1 belongs to a plan (D-122). The plan says what runs in what order. The ledger says what has run, under which fingerprint. The gate compares the two.

```mermaid
flowchart TD
    subgraph plan["Plan (scripts/q1_4/plans/*.json)"]
        p["experiments in order<br/>id, module, args<br/>code files, data files<br/>independent_of + rationale"]
    end
    p -->|"plan_fingerprints"| fp["Expected fingerprint per experiment<br/>entry SHA-256, code SHA-256<br/>data file SHA-256s<br/>fingerprints of what it requires"]
    led["Ledger (one JSON per experiment)<br/>state, fingerprint, pid<br/>exit code, failed checks, history"] --> g{"gate"}
    fp --> g
    g -->|"completed and current"| done["done: nothing runs"]
    g -->|"a requirement not current<br/>or a live process"| blocked["blocked: exit 3"]
    g -->|"stale or new"| run["child: python -m module<br/>--plan --experiment"]
    run --> wd["Watchdog<br/>memory, GPU, pause file<br/>fails closed"]
    wd -->|"limit or pause"| intr["interrupted: exit 4<br/>checkpoint saved"]
    run --> res["completed or failed<br/>written to the ledger"]
    res --> led
```

- **Fingerprints chain.** An experiment's fingerprint holds the SHA-256 of its plan entry, of the plan's code files, of each data file, and of the fingerprints of every experiment it requires ([`plan_fingerprints`](../../scripts/q1_4/m5_guard.py#L376)). A change upstream changes every fingerprint downstream. [`stale_reasons`](../../scripts/q1_4/m5_guard.py#L389) names what changed.
- **The gate holds across processes.** It reads the ledger from disk. A completed and current experiment is reported as done and does not rerun. A stale one reruns, and so does everything downstream ([`gate`](../../scripts/q1_4/m5_guard.py#L508)).
- **The queue** ([`scripts/q1_4/m5_queue.py`](../../scripts/q1_4/m5_queue.py)) runs a plan's experiments in order, one process each, and supports `--status`, `--pause` and `--resume`. A plan marked `draft` cannot run. [`plans/d.json`](../../scripts/q1_4/plans/d.json) is the only draft, kept as the record of the comprehensive M5 plan.
- **The watchdog** ([`Watchdog`](../../scripts/q1_4/m5_guard.py#L207)) samples memory every 10 s and interrupts the fit at a safe point when a limit is crossed or the pause file appears. A reading it needs and cannot get after five tries counts as a violation (D-141).

**Fit-level reuse.** Inside an experiment, each fit is stored with its own fingerprint: the dataset manifests, the SHA-256 of the training rowids, the spec, the start, the stopping rule, the device, the thread count, the code and the library versions ([`m5.fingerprint`](../../scripts/q1_4/m5.py#L420), [`reuse`](../../scripts/q1_4/m5.py#L435)). The store writes the vector first and the JSON last, with the vector's hash inside, so a crash never leaves a fit that looks complete ([`tune.Store`](../../scripts/q1_4/tune.py#L150)). M6 does the same for networks ([`m6b.fingerprint`](../../scripts/q1_4/m6b.py#L136)). Checkpoint D copied checkpoint C's 20 M6-P seeds into its own store only after the current code reproduced the fingerprints C had recorded, and stops before any training if one differs ([`copy_reused`](../../scripts/q1_4/m6d.py#L64)).

```mermaid
sequenceDiagram
    participant Q as m5_queue (runner)
    participant G as gate (m5_guard)
    participant C as child process
    participant W as Watchdog
    participant S as fit store
    participant L as ledger
    Q->>G: may experiment X run?
    G->>L: read X and its requirements
    G-->>Q: run
    Q->>C: python -m module --plan --experiment X
    C->>G: check the gate again
    C->>L: begin(X, fingerprint)
    C->>S: stored fit with equal fingerprint?
    S-->>C: reuse it, or fit and save
    loop every optimizer iteration
        C->>W: poll()
    end
    C->>L: finish(X, completed, exit 0)
    C-->>Q: exit code
```

### How a fit becomes a record and an artifact

1. A stage fits or reuses its units and writes one JSON record per stage, such as [`t3_tune.json`](../../outputs/q1_4/m5/t/t3_tune.json) or [`t6_evaluate.json`](../../outputs/q1_4/m5/t/t6_evaluate.json). Each record lists its hard checks.
2. A report script renders `report.md` from the records and reads no data, for example [`outputs/q1_4/m5/t/report.md`](../../outputs/q1_4/m5/t/report.md).
3. An export stage writes `outputs/models/<version>/` through [`artifact.save`](../../src/engine/artifact.py#L90), which never overwrites an existing version. The manifest copies the P0 and selection hashes, the training games' SHA-256, the code SHA-256 and the git commit ([`manifest_of`](../../scripts/q1_4/m5_t_eval.py#L534)).
4. The ledger records for the selected engine model's study are committed in [`outputs/q1_4/m5/ledger/t/`](../../outputs/q1_4/m5/ledger/t/t3_tune.json). The fit stores and the artifacts' binary tables are not committed. They are rebuilt from the plan.

## Mathematics

**The record.** One game is

```math
o_g = (x_g, d_g, y_g), \qquad x_g = (\mathrm{server}_g, \mathrm{patch}_g), \qquad d_g \in \{0, \dots, K-1\}^{10}, \qquad y_g \in \{0, 1\}.
```

**The keyed hash.** For a non-negative integer `x` and a key,

```math
u(x, \mathrm{key}) = \Big(\mathrm{splitmix64}\big(x \oplus \mathrm{splitmix64}(\mathrm{key})\big) \gg 11\Big) \cdot 2^{-53} \in [0, 1).
```

**Folds and reserved ids.**

```math
\mathrm{fold}(g) = \begin{cases} \mathrm{train} & u(\mathrm{rowid}_g, \mathtt{0x513A}) < 0.70 \\ \mathrm{validation} & 0.70 \le u < 0.80 \\ \mathrm{test} & u \ge 0.80 \end{cases}
\qquad
\mathrm{reserved}(p) \iff u(h_p, \mathtt{0x91A7E}) < f = 0.02.
```

A game can train the leave-players-out refit only when none of its ten ids is reserved. Ids are reserved independently, so

```math
P(k_g = 0) = (1 - f)^{10} = 0.98^{10} \approx 0.817.
```

The measured share is 81.8% (6,552,468 of 8,013,207 train-fold games, [`splits.md`](../../outputs/q1_3/splits.md)).

**The estimand.** Every model is judged by `Δ`, its mean log-loss improvement over the side-and-server baseline `q₀` on games not used to build either (D-024):

```math
\Delta(q) = \frac{1}{n}\sum_{g=1}^{n}\Big[\ell(q_0, y_g) - \ell(q, y_g)\Big], \qquad \ell(q, y) = -y\log q - (1-y)\log(1-q).
```

**Player-clustered uncertainty.** Games share players, so they are not independent. Every estimate carries per-game influence values `e_g`, and ([`src/evaluation.py`](../../src/evaluation.py#L1))

```math
\widehat{\mathrm{Var}} = \frac{\sum_p S_p^2 - 9\sum_g e_g^2}{n^2}, \qquad S_p = \sum_{g \ni p} e_g,
```

floored at the independent-games variance `Σ e_g² / n²`. Each game has ten distinct ids, so `Σ_p S_p²` counts each game ten times with itself. Subtracting `9 Σ e_g²` leaves it once.

| Symbol | Meaning | Shape or range |
|---|---|---|
| `o_g` | One game's record | |
| `x_g` | Context: server code and patch code | 15 servers, 5 patches |
| `d_g` | Draft: champion code per slot, blue top to support, then red | 10 codes in 0 to 172 |
| `y_g` | 1 if blue won | {0, 1} |
| `K` | Champion codes | 173 |
| `u(x, key)` | Keyed uniform hash | [0, 1), 53 bits |
| `⊕`, `≫` | Bitwise XOR, right shift | |
| `rowid_g` | The game's SQLite rowid | int64 |
| `h_p` | `player_hash`, BLAKE2b of the player's PUUID | uint64 |
| `f` | Share of player ids reserved | 0.02 |
| `k_g` | Reserved ids among the game's ten | 0 to 10 |
| `Δ(q)` | Mean log-loss gain over `q₀` | nats per game, reported × 10⁻³ |
| `q₀` | Side-and-server baseline forecast | see [02](02-baseline-and-calibration.md) |
| `e_g` | Game `g`'s influence value on an estimate | (n,) |
| `S_p` | Sum of `e_g` over the games of player id `p` | |

## Hyperparameters, shapes and counts

| Quantity | Value | Source |
|---|---|---|
| Games in the database | 11,615,690 | [`splits.json`](../../outputs/q1_3/splits.json) `p0.n_games` |
| P0 arrays | 30 fields, 1.16 GiB | [P0 report](../research/P0.md#what-was-built) |
| Inclusion rule | `duration ≥ 900` s | [`MIN_DURATION`](../../src/selection.py#L28) |
| Selected games | 11,450,376 | [`selection.json`](../../outputs/q1_2/selection.json), [`splits.md`](../../outputs/q1_3/splits.md) |
| Removed short games | 165,314 (1.42%) | [Q1.2 §3.1](../research/Q1.2.md#31-the-one-rule-at-least-15-minutes) |
| Model inputs and target | `champ`, `platform`, `patch`; `blue_win` | [`FIELD_USE`](../../src/selection.py#L34) |
| Fold bounds, fold key | 0.70, 0.80; `0x513A` | [`splits.py` L33 to L34](../../src/splits.py#L33) |
| Train, validation, test | 8,013,207 / 1,146,704 / 2,290,465 | [`splits.md`](../../outputs/q1_3/splits.md) |
| Largest patch-share difference between folds | 0.084 percentage points | [`splits.md`](../../outputs/q1_3/splits.md) |
| Reserve share, keys | 0.02; `0x91A7E` (plus `0x91A7F`, `0x91A80` for counting models) | [`splits.py` L35 to L37](../../src/splits.py#L35) |
| Leave-players-out training games | 6,552,468 (81.8% of train) | [`splits.md`](../../outputs/q1_3/splits.md) |
| Test games with 0, 1, 2, 3, 4 reserved ids | 1,873,989 / 380,067 / 34,512 / 1,828 / 69 | [`splits.md`](../../outputs/q1_3/splits.md) |
| Subsample keys | `0x5EED1`, `0x5EED2`, `0x5EED3` | [`SUBSAMPLE_KEYS`](../../src/splits.py#L38) |
| Held-out servers (secondary design) | KR, EUW1, VN2, NA1 | [`HELD_OUT_SERVERS`](../../src/splits.py#L39) |
| Patches, servers, champion codes | 5 (16.19 to 16.23), 15, 173 | [K4 manifest](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) |
| CPU process policy | commit under 1,500 MB, private working set under 1,200 MB, 3,000 MB free to start | [`CPU_POLICY`](../../scripts/q1_4/m5_guard.py#L71), D-121 |
| GPU process policy | commit under 4,600 MB, working set under 2,600 MB, dedicated GPU under 3,000 MB | [`GPU_POLICY`](../../scripts/q1_4/m5_guard.py#L72), D-121 |
| Watchdog sampling, missing-reading tries | every 10 s (GPU 60 s); 5 tries | [`m5_guard.py` L50 to L52](../../scripts/q1_4/m5_guard.py#L50) |
| Test-log entries | 10, all on 2026-12-18, all planned, all from the Q1.3 counting benchmark | [`test_log.jsonl`](../../outputs/q1_3/test_log.jsonl) |

## Training vs inference

| Exists only at training time | Ships with an artifact |
|---|---|
| `drafts.sqlite`, the P0 arrays and their manifest | The P0 manifest's hashes, copied into `dataset.p0` |
| The selection mask and the split, recomputed from code | `dataset.selection.mask_sha256` and the selected count |
| Train and validation outcomes | No outcome. Only fitted tables, support counts and constants |
| Plans, ledgers, fit stores, stage records | `training`: configuration, games, `games_sha256`, `code_sha256`, git commit, and for K4 the 70 networks' fingerprints |
| The test log and test plan | `dataset.test_outcomes`, a sentence saying how test outcomes were kept out |

The engine and the browser never see a game. They see tables whose provenance the manifest states. The `limits` field of every manifest says what the numbers are: "Associations in games of these patches and servers. Not the effect of making a pick, and no evidence for other patches."

## Results and status

- **Established.** Folds are balanced without stratification. No patch's share differs between folds by more than 0.084 percentage points ([`splits.md`](../../outputs/q1_3/splits.md)).
- **Established.** The test fold was read once, on 2026-12-18, by the Q1.3 counting benchmark under a frozen plan (D-046, D-052). Its ten log entries are all planned. No fitted model (LR3, M5.2F, M6, K4, K4T) has been scored on it (D-147, [roadmap status](../ROADMAP.md#status)).
- **Established.** The Q1.4 and M6 stages (`m6`, `m6b`, `m6c`, `m6d`) load their data through [`q1_4 logistic.load`](../../scripts/q1_4/logistic.py#L122), which skips test rows and hard-checks the fold of every row it read. The LR3, engine and K4 manifests each record this in `dataset.test_outcomes`.
- **Established, for counting models only.** Having seen the players barely helps. If each test game's ten players had never appeared in training, the counting pair model would keep 99.74% of its pair gain (`R_exact` = 0.9974 [0.9971, 0.9978], [Q1.3 benchmark report](../research/Q1.3.md#benchmark-report-od-11)). Higher-capacity models have no such measurement yet.
- **Established.** The 15-minute rule moves `Δ` by −0.114 [−0.123, −0.104] × 10⁻³ for the counting pair model ([Q1.3 benchmark report](../research/Q1.3.md#benchmark-report-od-11)).
- **Caveat, established.** The validation fold both tuned the models and scores them. Every selected model's validation number carries some selection optimism. The acceptance look on the test fold (OD-58) is the independent check.
- **Caveat, speculative.** The dataset is not untouched. The feasibility study computed statistics on all games before the split existed ([Q1.3 §7](../research/Q1.3.md#7-leakage-and-test-set-contamination)). No fresh games exist to measure what that costs.
- **Speculative.** Any claim about patches other than 16.19 to 16.23, or players outside the sampled ladders, needs data the dataset lacks.

## Tradeoffs and alternatives

| Choice | Alternative | Why this one | Decision |
|---|---|---|---|
| Random 70/10/20 game split by keyed hash | Fully player-disjoint split | A disjoint split at a useful size discards most games, because each has ten players | D-039 |
| Paired leave-players-out refit with 2% reserved ids | Plain comparison of games with and without reserved players | The paired slope is far more precise | D-040, D-049 |
| No stored split or selection file | Store fold arrays | One definition in code, pinned by hashes, cannot drift | D-036, D-039 |
| `duration ≥ 900` s and nothing else | Keep every game, or raise the threshold | Short games look abnormal. Raising it would remove stomps, which Q1 measures | D-031 |
| Each game once, blue first | Add swapped copies | Copies fake evidence and erase the side term | D-030 |
| No chronological or cross-patch evaluation | Train on early patches, test on later ones | User's instruction. Q1 says nothing about forward generalization | D-038 |
| Test fold allocation deferred | Split it now into acceptance and research halves | User's decision. The counting benchmark already read it | D-147 |
| Plans, ledger and gate for every real run | Run scripts by hand | A stale result can never feed a later stage silently | D-122 |
| Watchdog fails closed | Warn and continue on a missing reading | A broken sensor must not pass for a healthy one | D-141 |

## Read the code and evidence

1. [`src/dataset.py`](../../src/dataset.py#L35). The field registry and the read-only memory map.
2. [`src/selection.py`](../../src/selection.py#L28). The rule, the field roles and the team swap ([`swap`](../../src/selection.py#L71)).
3. [`src/splits.py`](../../src/splits.py#L73). `unit`, [`folds`](../../src/splits.py#L80), [`reserved_ids`](../../src/splits.py#L85), [`designs`](../../src/splits.py#L125).
4. [`scripts/q1_4/logistic.py` `load`](../../scripts/q1_4/logistic.py#L122). How training reads train and validation and nothing else.
5. [`src/evaluation.py`](../../src/evaluation.py#L1). The clustered variance, [`gain`](../../src/evaluation.py#L136), [`log_test_evaluation`](../../src/evaluation.py#L309) and [`read_test_log`](../../src/evaluation.py#L279), the hash-chained test log.
6. [`scripts/q1_4/m5_guard.py`](../../scripts/q1_4/m5_guard.py#L376). Fingerprints, the [ledger](../../scripts/q1_4/m5_guard.py#L448) and the [gate](../../scripts/q1_4/m5_guard.py#L508).
7. [`scripts/q1_4/m5_queue.py`](../../scripts/q1_4/m5_queue.py). The runner.
8. [`scripts/q1_4/m6d.py` `copy_reused`](../../scripts/q1_4/m6d.py#L64). Reuse across checkpoints by fingerprint.
9. Records: [`selection.json`](../../outputs/q1_2/selection.json), [`splits.json`](../../outputs/q1_3/splits.json), [`test_plan.json`](../../outputs/q1_3/test_plan.json), [`test_log.jsonl`](../../outputs/q1_3/test_log.jsonl), [`plans/t.json`](../../scripts/q1_4/plans/t.json), [`plans/m6d.json`](../../scripts/q1_4/plans/m6d.json).
10. Research: [P0](../research/P0.md#32-the-data-layer), [Q1.2 §3.1](../research/Q1.2.md#31-the-one-rule-at-least-15-minutes), [Q1.3 §4.1](../research/Q1.3.md#41-primary-benchmark-a-random-game-split-701020), [Q1.3 R2](../research/Q1.3.md#r2-how-games-are-assigned-to-training-validation-and-test), [Q1.3 R4](../research/Q1.3.md#r4-how-leakage-is-prevented), [Q1.4_M5 C21.5](../research/Q1.4_M5.md#c215-execution-safeguards).
11. Decisions: [D-006, D-024, D-030, D-031, D-036, D-038 to D-041, D-046, D-052, D-121, D-122, D-141, D-147](../ROADMAP.md#12-decision-log).

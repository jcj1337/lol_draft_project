# Compression and export

[Architecture overview](README.md) · previous: [Ensembles and stacking](06-ensembles-and-stacking.md) · next: [Browser inference](08-browser-inference.md)

| | |
|---|---|
| What it is | The offline step that turns a trained model into a versioned artifact folder the engine can load: float32 lookup tables, support counts, test vectors and a manifest with every file's hash. For K4 it rewrites 70 pair networks and the engine's model, with their stack weights, as one strength table and one pair table per patch, exactly. |
| Selected production candidate, K4 (`m6stack70-1619-1623-cdc26f8d`) | **Yes.** K4 is a format-2 artifact built by [`m6d_export.py`](../../scripts/q1_4/m6d_export.py) ([D24](../research/Q1.4_M6.md#d24-the-export-d37), [D-196](../ROADMAP.md#12-decision-log)). |
| Predictive benchmark, K4T (K4 + attention) | **No.** Attention networks are not sums of per-slot and per-pair terms, so K4T has no table form. It is kept as a recipe, [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json) ([E13](../research/Q1.4_M6.md#e13-the-two-preserved-architectures)). |
| Engine's loaded model (`m52f-shared-1619-1623-0bdbd875`) | **Yes.** It is a format-1 artifact written by [`m5_engine.py`](../../scripts/q1_4/m5_engine.py) and named by [`outputs/models/index.json`](../../outputs/models/index.json) ([D-153](../ROADMAP.md#12-decision-log)). |
| Experimental only | `m6blend20-1619-1623-699dae9d` (checkpoint C's candidate, superseded), `control-1619-1623-d6391a6c`, `m52f-1619-1623-5700af57`, and checkpoint B's `2-candidate` folder `m6p-1619-1623-b6af27ce`, which the engine cannot load. `lr3-1619-1623-aeafc9cd` is the fallback named by `index.json`. |

**The gist.** A pair network's output is a sum of one number per slot and one number per pair of slots, and each number depends only on the patch, the roles and the champions involved. So you can evaluate the network once for every possible (patch, role, champion) and every possible (patch, role pair, champion, champion), store the results, and never run the network again. Averages and weighted sums of such tables are again such tables. K4's 70 networks, the engine's model, a constant and 6 weights become 3,745,450 float32 numbers (14,981,800 bytes) that reproduce the 70 networks to 9.0 × 10⁻⁹ in probability, and score every candidate for a slot in 0.039 ms instead of 353 ms ([D24](../research/Q1.4_M6.md#d24-the-export-d37)).

## Where it sits

```mermaid
flowchart LR
    nets["Fitted networks<br/>04 pair networks"] --> ex["Compression and export<br/>this document"]
    eng["Engine's model tables<br/>03 matrix factorization"] --> ex
    w["Stack weights<br/>06 ensembles and stacking"] --> ex
    ex -->|"versioned folder"| art["outputs/models/version/"]
    art -->|"index.json names it"| py["Python engine<br/>src/engine"]
    art --> br["Browser engine<br/>08 browser inference"]
```

## Intuition

Take one term of a pair network: Lee Sin in blue's jungle next to Ahri in blue's mid on patch 16.21. The network turns each champion into a token vector that depends only on (patch, role, champion), multiplies the two tokens through a learned bilinear form for the relation "ally jungle, ally mid", and adds the result to blue's score. Nothing else in the draft can change that number. So it is one cell of a table: `T[16.21, (jungle, mid, ally), Lee Sin, Ahri]`. There are 173 champions, 5 patches and 25 role-pair tables, so the whole network is 3,741,125 such cells plus 4,325 single-champion strengths.

Two facts make this useful.

1. **It is exact.** The network has no step after the pairwise sum that could mix three champions. The table is not an approximation of the network. It is the same function, stored differently. The only difference is float32 rounding.
2. **Sums stay tables.** The mean of 50 networks' tables is the table of their mean. A weighted sum of five group means plus the engine's own tables is again one table per patch. So K4 costs the engine what one model costs, however many networks it averages.

An attention network does not have this property. Its token for Lee Sin depends on all ten champions through attention, so its output is not a sum over pairs, and no finite set of pair tables reproduces it. That is why K4T stays a recipe.

## Architecture

### The export pipeline

```mermaid
flowchart TD
    subgraph train["Training records (offline, git-ignored stores)"]
        rec["70 fit records<br/>spec JSON and parameters NPZ<br/>outputs/q1_4/m6/d/fits"]
        engart["Engine artifact<br/>m52f-shared-1619-1623-0bdbd875"]
        wts["Whole-fold c, w_E, w_g<br/>m5_t_eval.scales on 1,146,704 games"]
    end
    subgraph export["Export (offline, Python, CPU, float64)"]
        tab["m6b_export.tables per network<br/>S (5, 5, 173), T (5, 25, 173, 173)"]
        mean["m6c_export.mean_tables<br/>equal-weight mean per group"]
        wsum["m6d_export.weighted_tables<br/>Σ w_g × group mean"]
        bl["m6c_export.blend<br/>+ w_E × engine tables"]
        gauge["m6c_export.gauged<br/>pick-weighted gauge, patch by patch"]
        f32["Round to float32<br/>version = SHA-256 of S and T bytes"]
        save["artifact.save<br/>hashes, manifest, vectors, atomic write"]
        ver["m6c_export.verify<br/>parity, swap, terms, speed, size"]
    end
    subgraph infer["Inference (engine)"]
        folder["outputs/models/m6stack70-1619-1623-cdc26f8d"]
        load["artifact.load<br/>refuses any damaged folder"]
        model["value.PairwiseModel<br/>table lookups only"]
    end
    rec --> tab --> mean --> wsum --> bl
    engart --> bl
    wts --> wsum
    wts --> bl
    bl --> gauge --> f32 --> save --> folder
    folder --> ver
    folder --> load --> model
```

The format-1 exporters ([`m5_t_eval.stage_export`](../../scripts/q1_4/m5_t_eval.py#L671) and [`m5_engine.py`](../../scripts/q1_4/m5_engine.py#L415)) follow the same last three steps from a fitted coefficient vector `θ` instead of networks: gauge, `artifact.save`, verify.

### The artifact folder

```mermaid
flowchart TD
    root["outputs/models/"] --> idx["index.json<br/>selected and fallback"]
    root --> v["m6stack70-1619-1623-cdc26f8d/"]
    v --> man["manifest.json, 38,891 B<br/>codes, baseline, calibration,<br/>penalties, provenance, hashes"]
    v --> st["strength.f32, 17,300 B<br/>(5 patches, 5 roles, 173)"]
    v --> pr["pairs.f32, 14,964,500 B<br/>(5 patches, 25 role pairs, 173, 173)"]
    v --> ss["strength_support.u32, 17,300 B<br/>(5, 5, 173) training games"]
    v --> su["support.u32, 2,992,900 B<br/>(25, 173, 173) training games, pooled"]
    v --> vec["vectors.json, 14,902 B<br/>200 drafts and their log-odds"]
    man -.->|"SHA-256 of each file"| st
    man -.-> pr
    man -.-> ss
    man -.-> su
    man -.-> vec
```

Sizes are the files on disk. Git tracks `manifest.json`, `vectors.json` and `index.json`, and ignores the `.f32` and `.u32` arrays ([`.gitignore`](../../.gitignore), lines 39 and 40).

### The load-time checks

```mermaid
flowchart TD
    ld["artifact.load(folder)"] --> m1{"manifest.json<br/>readable JSON?"}
    m1 -->|"no"| err["ArtifactError"]
    m1 -->|"yes"| m2{"format is 1 or 2?"}
    m2 -->|"no"| err
    m2 -->|"yes"| m3{"manifest_sha256 equals the<br/>hash of the rest of the manifest?"}
    m3 -->|"no"| err
    m3 -->|"yes"| f1{"every listed file present<br/>and its SHA-256 matches?"}
    f1 -->|"no"| err
    f1 -->|"yes"| f2{"every shape equals the shape<br/>implied by patches, champions,<br/>role pairs and format?"}
    f2 -->|"no"| err
    f2 -->|"yes"| f3{"all required arrays listed?"}
    f3 -->|"no"| err
    f3 -->|"yes"| c1{"values finite, lane tables<br/>antisymmetric on every patch,<br/>lane support symmetric?"}
    c1 -->|"no"| err
    c1 -->|"yes"| c2{"slope positive, one baseline<br/>value per server?"}
    c2 -->|"no"| err
    c2 -->|"yes"| ok["Artifact: manifest, typed arrays, vectors"]
```

[`artifact.load`](../../src/engine/artifact.py#L134) runs these checks in this order. [`artifact.save`](../../src/engine/artifact.py#L90) runs the shape and value checks before it writes anything.

## Mathematics

### Why a pair network is exactly a table

The pair network of [`src/transformer.py`](../../src/transformer.py#L97) ([04](04-neural-pair-networks.md)) gives slot `i` a layer-normed token that depends only on the patch `t`, the slot's role `r_i` and its champion `c_i`:

```math
x(t, r, c) = \mathrm{LN}\big(V_c + R_r + RC_{r,c} + PC_{t,c};\ \gamma, \beta\big) \in \mathbb{R}^{d}
```

Each slot's score adds its own readout and one bilinear term per other slot, and the draft effect is blue's sum minus red's ([lines 115 and 116](../../src/transformer.py#L115)):

```math
u_i = w^\top x_i + \sum_{j \neq i} h_{\mathrm{rel}(i,j)}(x_i, x_j), \qquad h_\rho(a, b) = \sum_{k=1}^{F} (A^\top a)_k \, \rho_k \, (C^\top b)_k, \qquad f(D) = \sum_{i=0}^{4} u_i - \sum_{i=5}^{9} u_i
```

with `rel(i, j) = 25·[team_i ≠ team_j] + 5 r_i + r_j` ([line 32](../../src/transformer.py#L32)). Every quantity depends on a slot only through `(t, r_i, c_i)`, and nothing nonlinear follows the sum. Define the strength table and, for a role-pair group `g = (a, b, ε)` with `ε = 1` for enemies, the pair table ([`m6b_export.tables`](../../scripts/q1_4/m6b_export.py#L31)):

```math
S[t, r, c] = w^\top x(t, r, c), \qquad H^{\epsilon}_{ab}[t, c, c'] = h_{\rho(25\epsilon + 5a + b)}\big(x(t, a, c),\ x(t, b, c')\big)
```

```math
T[t, g, c, c'] = H^{\epsilon}_{ab}[t, c, c'] + (-1)^{\epsilon}\, H^{\epsilon}_{ba}[t, c', c]
```

Then, for any complete draft `D` on patch `t`,

```math
f(D) = \sum_{s=0}^{9} \sigma_s\, S[t, r_s, c_s] + \sum_{(i, j, g, \sigma) \in \mathcal{P}} \sigma\, T[t, g, c_i, c_j]
```

where `σ_s = +1` for blue slots and `−1` for red, and `𝒫` is the list of 45 pair terms in [`value._pair_terms`](../../src/engine/value.py#L72): each of the 5 lane tables once (blue's champion on the row), and each of the 10 enemy and 10 ally tables twice, once with blue's champion on the row and sign `+1`, once with red's and sign `−1`. For a lane (`a = b`, enemies) the formula gives `T = H − Hᵀ`, so lane tables are antisymmetric by construction, and swapping the teams negates `f` exactly.

### Folding the weights and the constant into the artifact

K4's stack ([06](06-ensembles-and-stacking.md)) is `η = α_s + c + w_E E + Σ_q w_q P̄_q`, where `q` runs over the five configuration groups (06 writes `g`; here `g` is a role-pair table). Each term is a pair model, so the tables add ([`m6d_export.py` lines 7 to 9](../../scripts/q1_4/m6d_export.py#L7)):

```math
S_{K4}[t] = \mathcal{G}_t\Big( w_E\, S_E[t] + \sum_q \frac{w_q}{|q|} \sum_{n \in q} S_n[t] \Big), \qquad T_{K4}[t, \cdot] = \mathcal{G}_t\Big( w_E\, T_E + \sum_q \frac{w_q}{|q|} \sum_{n \in q} T_n[t, \cdot] \Big)
```

```math
\alpha'_s = \alpha_s + c, \qquad \text{slope} = 1, \qquad \eta(d) = \alpha'_{s} + 1 \cdot \Big( \sum_s \sigma_s S_{K4}[t, r_s, c_s] + \sum_{\mathcal{P}} \sigma\, T_{K4}[t, g, c_i, c_j] \Big)
```

The engine's pair table `T_E` has no patch axis, so it is added to every patch. Because the weights are inside the tables and `c` is inside the baseline, the manifest records `calibration.slope = 1` and the engine does no extra arithmetic ([`m6c_export.manifest`](../../scripts/q1_4/m6c_export.py#L87)). K4's baseline is the engine's plus `c` = 0.000600 on every server, which [`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) shows as `intercept_in_baseline` 0.015605 = 0.015005 + 0.000600.

### The gauge

Many tables give the same log-odds on every complete draft. Adding `u_x` to every cell in row `x` of an ally table and subtracting `u_x` from champion `x`'s strength changes nothing, for example. The gauge `𝒢_t` picks one representative per patch ([`m6c_export.gauged`](../../scripts/q1_4/m6c_export.py#L51), [`logistic.gauge_fix`](../../src/logistic.py#L331)):

```math
(u, v) = \arg\min_{u, v} \sum_{x, y} n_{g,xy}\, \big(T_{g,xy} - u_x - v_y\big)^2, \qquad T_g \leftarrow T_g - u\mathbf{1}^\top - \mathbf{1}v^\top
```

`u` moves into role `a`'s strengths and `v` into role `b`'s, with a minus sign when `b` is on the enemy team. Lane tables use the antisymmetric version, `T_{xy} − u_x + u_y`. Last, each (patch, role) strength vector is centred on its pick-weighted mean. The weights `n` are the engine's pooled pair counts and each patch's strength counts ([`m6c_export.counts`](../../scripts/q1_4/m6c_export.py#L44)). After the gauge, a pair term is the pair's effect beyond its two champions' averages, and an open slot adds about an average pick. That keeps partial drafts and explanations meaning what they mean with the engine's current model ([D-178](../ROADMAP.md#12-decision-log)).

### Integrity and versions

```math
\texttt{manifest\_sha256} = \mathrm{SHA256}\big(\mathrm{JSON}_{\text{sorted keys, compact, ASCII}}(\text{manifest without manifest\_sha256})\big)
```

```math
\text{version} = \text{stem-1619-1623-} \mathrm{hex}_8\big(\mathrm{SHA256}(\texttt{strength.f32} \,\|\, \texttt{pairs.f32})\big) \quad \text{(format 2)}
```

Format-1 versions instead end in the first 8 hex digits of the SHA-256 of the float64 coefficient vector and its calibration numbers ([`m5_t_eval.py` line 686](../../scripts/q1_4/m5_t_eval.py#L686), [`m5_engine.py` line 415](../../scripts/q1_4/m5_engine.py#L415)). I recomputed the format-2 rule for both format-2 artifacts and it reproduces `699dae9d` and `cdc26f8d`.

### Variables

| Symbol | Meaning | Shape or range |
|---|---|---|
| `t` | Patch code, 16.19 to 16.23 | 0 to 4 |
| `r`, `a`, `b` | Role codes: top, jungle, mid, adc, support | 0 to 4 |
| `c`, `c'` | Champion codes | 0 to 172 |
| `K` | Champions | 173 |
| `x(t, r, c)` | Layer-normed token | (d,), `d` = 32, 64 or 128 |
| `V_c`, `R_r`, `RC_{r,c}`, `PC_{t,c}` | Champion, role, (role, champion) and (patch, champion) embeddings | (173, d), (5, d), (865, d), (865, d) |
| `γ`, `β` | Layer-norm scale and shift | (d,) |
| `w` | Readout | (d,) |
| `A`, `C` | The network's `left` and `right` matrices | (d, F), `F` = 2d (`ffn`) |
| `ρ` | Relation weights | (50, F) |
| `rel(i, j)` | Relation of slot `j` to slot `i` | 0 to 49 |
| `S` | Strength table | (5, 5, 173) |
| `T` | Pair tables | (5, 25, 173, 173) in format 2, (25, 173, 173) in format 1 |
| `g = (a, b, ε)` | Role-pair group: 5 lanes, 10 enemy, 10 ally | 25 groups |
| `𝒫` | Pair terms of a draft | 45 terms |
| `σ_s` | +1 for blue slots 0 to 4, −1 for red slots 5 to 9 | ±1 |
| `w_E`, `w_q`, `c` | Stack weights and constant, from [06](06-ensembles-and-stacking.md) | 6 weights, 1 constant |
| `q`, `n` | A configuration group of networks, a network in it | 5 groups, 70 networks |
| `f(D)` | A network's draft effect on draft `D`, in log-odds | real |
| `𝒢_t` | Pick-weighted gauge on patch `t` | operator |
| `n_{g,xy}` | Training games with champion `x` and `y` in group `g` | `support.u32` |
| `α_s`, `α'_s` | Engine's and artifact's baseline log-odds on server `s` | 15 servers |

## Hyperparameters, shapes and parameter counts

### The files of K4

| File | dtype | Shape | Bytes | Source |
|---|---|---|---|---|
| `strength.f32` | `<f4` | (5, 5, 173) | 17,300 | [`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) `files`, file size on disk |
| `pairs.f32` | `<f4` | (5, 25, 173, 173) | 14,964,500 | same |
| `strength_support.u32` | `<u4` | (5, 5, 173) | 17,300 | same; byte-identical to the engine's (same SHA-256) |
| `support.u32` | `<u4` | (25, 173, 173) | 2,992,900 | same; byte-identical to the engine's |
| `vectors.json` | JSON | 200 drafts | 14,902 | same |
| `manifest.json` | JSON | | 38,891 | same |
| **Folder** | | | **18,045,793** | [`d/export.json`](../../outputs/q1_4/m6/d/export.json) `checks.folder_bytes` |

A format-1 folder has `pairs.f32` of shape (25, 173, 173), 2,992,900 bytes, and totals 6,061,483 bytes for the engine's model. The original M5.2F artifact adds `shared.f32` of the same shape and totals 9,053,067 bytes. Arrays are little-endian and row-major ([`artifact.py` line 33](../../src/engine/artifact.py#L33)).

### Limits and checks

| Item | Value | Source |
|---|---|---|
| Formats read | 1, 2 | [`artifact.py` line 31](../../src/engine/artifact.py#L31) |
| Required manifest keys | version, model, champions, roles, patches, servers, role_pairs, baseline, calibration, penalties, dataset, training, validation | [`artifact.py` line 36](../../src/engine/artifact.py#L36) |
| Parity drafts, test vectors, timed runs | 10,000, 200, 500 | [`m6c_export.py` line 30](../../scripts/q1_4/m6c_export.py#L30), [`m5_t_eval.py` lines 44 and 46](../../scripts/q1_4/m5_t_eval.py#L44) |
| Parity limit, in probability | 10⁻⁶ | [`m6c_export.py` line 31](../../scripts/q1_4/m6c_export.py#L31) |
| Swap, terms, incremental and batch limits | 10⁻⁹ | same line |
| Empty draft equals the server baseline | 10⁻¹² | [`m6c_export.py` line 151](../../scripts/q1_4/m6c_export.py#L151) |
| All candidates for a slot, 95th percentile, one thread | 5 ms | [`m6c_export.py` line 31](../../scripts/q1_4/m6c_export.py#L31) |
| Strength and pair tables | 20,000,000 bytes | same line |
| Parity sample | `default_rng(0).choice` of 10,000 validation games without replacement | [`m6d_export.py` line 85](../../scripts/q1_4/m6d_export.py#L85) |

### Compression

| What | Numbers | As float32 | Source |
|---|---|---|---|
| One M6-P network (width 64) | 145,088 | 580,352 B | `transformer.size(transformer.init(Spec(mixer="pairs")))`, [`transformer.py` line 84](../../src/transformer.py#L84) |
| K4's 70 networks: 60 × width 64, 5 × width 32, 5 × width 128 | 10,662,240 | 42,648,960 B | same, per configuration ([`m6d.py` line 38](../../scripts/q1_4/m6d.py#L38)) |
| The engine's tables: strengths and format-1 pairs | 752,550 | 3,010,200 B | shapes in its manifest |
| **K4's tables: strengths and format-2 pairs** | **3,745,450** | **14,981,800 B** | shapes in K4's manifest |

- The components K4 adds up hold 11,414,790 numbers. Its tables hold 3,745,450, a ratio of 3.05 (my arithmetic). The ratio grows with the ensemble, because the tables do not grow at all.
- One network alone is smaller than its tables: 145,088 parameters against 3,745,450 cells, 26 times more. Tables pay off for ensembles and for speed, not for a single network.
- The real gain is computation. Scoring one slot's 173 candidates with the 70 networks takes 334 ms median and 353 ms at the 95th percentile on one CPU thread. The tables take 0.027 ms and 0.039 ms, about 9,000 times less ([`d/export.json`](../../outputs/q1_4/m6/d/export.json) `uncompressed_one_slot_ms` and `checks.speed`).
- The compression is lossless in real arithmetic. The tables are computed in float64 and stored in float32, and that rounding is the whole parity error.

## Training vs inference

| Exists only offline | Ships in the artifact |
|---|---|
| Network parameters (`.npz`) and specs, in git-ignored stores | Nothing of the networks |
| The float64 tables of each network and each group mean | One float32 strength table and one float32 pair table per patch |
| The cross-fitted weights and every score | The whole-fold constant and weights, recorded in `calibration.blend` and already folded into the tables and baseline |
| The engine's training penalties | Copied into `penalties`, marked as the engine's |
| The verification against the uncompressed ensemble | `vectors.json`: 200 drafts with the log-odds computed from the parts, so any reader can check itself |

**Standard errors are the engine's, not the ensemble's.** `value.Term` and `value.PairwiseModel.support` report an approximate standard error per term from `1 / (games / 4 + penalty)`. K4's manifest copies the engine's penalties and says so in `penalties.note`: "the engine's penalties, which give value.Term's approximate standard errors; the networks have none". Those numbers describe the factorization. They are not a calibrated uncertainty of K4's forecast, and no exported model has one yet.

**Support counts are pooled across patches.** Format 2 gives the pair tables a patch axis, but `support.u32` keeps one count table for all five patches ([`artifact._expected_shapes`](../../src/engine/artifact.py#L63)). A cell's count is the training games behind that pair on any patch.

**Partial drafts.** The networks score only complete drafts. The tables also score partial drafts, by leaving open slots out of the sum. In the pick-weighted gauge an open slot then means about an average pick. That reading comes from the gauge, not from the networks, and partial-draft scores stay provisional until they are validated.

## Results and status

### Parity of every artifact

**Established.** Largest probability difference between the artifact, read back by the engine, and the training code on 10,000 validation drafts:

| Artifact | Format | Reference | Parity | Record |
|---|---|---|---|---|
| `lr3-1619-1623-aeafc9cd` | 1 | LR3's coefficients | 9.0 × 10⁻⁹ | [`t8_export.json`](../../outputs/q1_4/m5/t/t8_export.json) |
| `control-1619-1623-d6391a6c` | 1 | the control's coefficients | 9.4 × 10⁻⁹ | same |
| `m52f-1619-1623-5700af57` | 1 | M5.2F's coefficients | 9.2 × 10⁻⁹ | same |
| `m52f-shared-1619-1623-0bdbd875`, the engine's model | 1 | `L` with the constant | 9.1 × 10⁻⁹ | [`engine/results.json`](../../outputs/q1_4/m5/engine/results.json) |
| `m6p-1619-1623-b6af27ce`, one network per check | 2-candidate | each of 3 numpy networks | 9.1 × 10⁻⁹ to 1.1 × 10⁻⁸ | [`b/report.md`](../../outputs/q1_4/m6/b/report.md) |
| `m6blend20-1619-1623-699dae9d` | 2 | engine + 20 numpy networks | 1.0 × 10⁻⁸ | [`c/export.json`](../../outputs/q1_4/m6/c/export.json) |
| **`m6stack70-1619-1623-cdc26f8d`, K4** | **2** | **engine + 70 numpy networks, grouped and weighted** | **9.0 × 10⁻⁹** | [`d/export.json`](../../outputs/q1_4/m6/d/export.json) |

Every value is about 100 times inside the 10⁻⁶ limit. For K4 the largest log-odds difference on those drafts is 4.1 × 10⁻⁸, and against the stored GPU effects on all 1,146,704 validation games it is 8.6 × 10⁻⁸.

### K4's export checks

**Established** ([D24](../research/Q1.4_M6.md#d24-the-export-d37), [`d/export.json`](../../outputs/q1_4/m6/d/export.json)).

| Check | Measured | Limit |
|---|---|---|
| Probability against the 70 uncompressed networks, 10,000 drafts | 9.0 × 10⁻⁹ | 10⁻⁶ |
| Team swap negates the draft part | 1.1 × 10⁻¹⁶ | 10⁻⁹ |
| Terms add up to the log-odds, complete and partial drafts | 0 | 10⁻⁹ |
| Incremental candidate scores against full rescoring | 1.4 × 10⁻¹⁷ | 10⁻⁹ |
| One draft against the batch path; empty draft against the baseline | 0; 0 | 10⁻⁹; 10⁻¹² |
| All candidates for a slot, one thread, median and 95th percentile | 0.027 ms, 0.039 ms (engine's model 0.042 ms) | 5 ms |
| All ten slots, median | 0.24 ms | |
| Strength and pair tables | 14,981,800 B | 20,000,000 B |
| Its own 200 test vectors | 7.4 × 10⁻⁹ | 10⁻⁶ |
| Exported twice | same bytes, same version, same folder | |
| Every artifact in `outputs/models` against its own vectors under the current code | 6 of 6, at most 7.4 × 10⁻⁹ | 10⁻⁶ |
| `index.json` | still selects `m52f-shared-1619-1623-0bdbd875` | |
| Python load (`artifact.load` and `PairwiseModel`) | 23.8 ms | |

I re-ran `artifact.load` on all six folders for this document. Every manifest hash, file hash, shape and structure check passed, and both format-2 version names match the hash of their table bytes.

**Memory in the Python engine** (computed from the code, not measured). `PairwiseModel` converts the strength and pair tables to float64 ([`value.py` line 97](../../src/engine/value.py#L97)), so K4 holds 29.96 MB of tables plus 3.01 MB of support counts. The format-1 engine model holds 9.03 MB, as its record measures ([`t8_export.json`](../../outputs/q1_4/m5/t/t8_export.json) `arrays_in_memory_mb`).

### Status

- **Decided.** Format 2 ([D-177](../ROADMAP.md#12-decision-log)), and K4 as the production candidate ([D-196](../ROADMAP.md#12-decision-log)).
- **Proposed.** The export construction of [D-178](../ROADMAP.md#12-decision-log) and [D-189](../ROADMAP.md#12-decision-log) waits for the user's review.
- **Not done.** No test-fold score exists for any artifact. `index.json` still selects the engine's format-1 model until the acceptance look ([OD-58](../ROADMAP.md#13-open-decisions)) and the switch ([OD-67](../ROADMAP.md#13-open-decisions)).

## The browser bundle

**Decided for Phase 2A** ([D-198](../ROADMAP.md#12-decision-log)). The artifact folder is the research boundary. The browser needs something slightly different: one request, no Python float formatting to reproduce, and tables it can read in place. [`src/engine/bundle.py`](../../src/engine/bundle.py) writes one binary file per artifact, and [`packages/draft-engine/src/bundle.ts`](../../packages/draft-engine/src/bundle.ts) reads it ([08](08-browser-inference.md)).

```mermaid
flowchart LR
    m["magic<br/>LOLDRAFT<br/>8 bytes"] --> v["container version<br/>u32 = 1"]
    v --> h["header length<br/>u32"]
    h --> j["header<br/>UTF-8 JSON"]
    j --> pad["spaces to the next<br/>64-byte boundary"]
    pad --> s1["strength<br/>f32"]
    s1 --> s2["pairs<br/>f32"]
    s2 --> s3["strength_support<br/>u32"]
    s3 --> s4["support<br/>u32"]
    s4 --> d["SHA-256 of every<br/>byte before it<br/>32 bytes"]
```

| Region of K4's bundle | Starts at byte | Bytes | Content |
|---|---|---|---|
| Fixed prefix | 0 | 16 | `LOLDRAFT`, container 1, header length 13,261, little-endian |
| Header | 16 | 13,261 | version, kind, source format and manifest hash, champions, patches, servers, role pairs, baseline, slope, penalties, limits, gauge, section table |
| `strength` (5, 5, 173) f32 | 13,312 | 17,300 | the artifact's `strength.f32`, byte for byte |
| `pairs` (5, 25, 173, 173) f32 | 30,656 | 14,964,500 | the artifact's `pairs.f32`, byte for byte |
| `strength_support` (5, 5, 173) u32 | 14,995,200 | 17,300 | byte for byte |
| `support` (25, 173, 173) u32 | 15,012,544 | 2,992,900 | byte for byte |
| Digest | 18,005,504 | 32 | SHA-256 of bytes 0 to 18,005,503 |
| **Total** | | **18,005,536** | [`m6stack70-1619-1623-cdc26f8d.record.json`](../../outputs/browser/m6stack70-1619-1623-cdc26f8d.record.json) |

- **Typed-array views, no copy.** Every section starts on a 64-byte boundary, so `new Float32Array(buffer, offset, n)` reads it in place. The tables a browser holds are the file it downloaded.
- **One digest covers everything.** A reader checks the header and the data with one `crypto.subtle.digest` call. The artifact's own manifest hash is not reused, because recomputing it means reproducing Python's JSON number formatting in JavaScript. The header carries `source.manifest_sha256`, so a bundle still names the exact artifact it came from.
- **What stays out.** `shared.f32`, because the engine shows a pair's whole effect ([D-151](../ROADMAP.md#12-decision-log)). `vectors.json` and the training provenance, which stay in the artifact. The Python engine's answers for the parity tests go in a separate `<version>.parity.json`.
- **Deterministic.** The same artifact always gives the same bytes. [`tests/test_engine_bundle.py`](../../tests/test_engine_bundle.py) checks the round trip, that any changed byte is refused, and that the committed TypeScript fixtures are what the exporter writes today.
- **Two version numbers.** The container version (1) changes only when the file layout changes, and a reader refuses any other. The model version is the artifact's, so switching models is switching files.
- **How a bundle reaches a build.** Like the artifact's `.f32` and `.u32` files, bundles are git-ignored and regenerated: `python -m scripts.phase2.export_bundle --version <version>` writes `outputs/browser/<version>.bin`, the parity file and a committed record that pins the bundle's SHA-256. Hosting it for a website is a later decision ([OD-70](../ROADMAP.md#13-open-decisions)).

## Tradeoffs and alternatives

| Choice | Alternative | Why this one | Decision |
|---|---|---|---|
| Export pair networks as exact tables | Run the networks in the engine | 353 ms per slot misses the 5 ms gate by a factor of about 70. Tables give the same function at the engine's speed, with exact per-term explanations. | [D-166](../ROADMAP.md#12-decision-log), [D-174](../ROADMAP.md#12-decision-log) |
| Format 2: a leading patch axis on `pairs.f32` | Format 1, which pools pairs across patches; B's `2-candidate` folder | The networks have patch-specific pair effects, and format 1 would drop them. The engine could not load B's folder. `save` still writes format 1 when there is no patch axis, so older artifacts are unchanged byte for byte. | [D-177](../ROADMAP.md#12-decision-log), [C4](../research/Q1.4_M6.md#c4-the-export) |
| Weights and constant folded in, slope 1 | Store weights beside the tables and combine at load | One code path for every artifact. A reader needs no extra step. | [D-178](../ROADMAP.md#12-decision-log), [D-155](../ROADMAP.md#12-decision-log) |
| The engine's pick-weighted gauge, patch by patch | The networks' own gauge | Partial drafts and explanations keep today's meaning. Complete drafts do not change. | [D-178](../ROADMAP.md#12-decision-log) |
| The engine's support counts and penalties | Network-specific counts or uncertainty | The games behind each cell are the same. The networks have no penalties, and the manifest says the standard errors are the engine's. | [D-178](../ROADMAP.md#12-decision-log) |
| A version named by a content hash, never overwritten | Version numbers, overwrite in place | Same content gives the same name, other content under that name raises, and a folder appears complete or not at all. | [ENGINE_ARCHITECTURE §3](../ENGINE_ARCHITECTURE.md#3-the-artifact) |
| `index.json` names selected and fallback | The engine picks the newest folder | Exports never change what the engine loads. Only an explicit `write_index`, which loads both versions first, does. | [D-153](../ROADMAP.md#12-decision-log), [D-196](../ROADMAP.md#12-decision-log) |
| Reuse `m6c_export.verify` with a grouped reference patched in | Edit `verify` to take a reference function | Editing it would outdate checkpoint C's and D's ledger records. | [D-189](../ROADMAP.md#12-decision-log) |

### `index.json`: selected and fallback

```mermaid
sequenceDiagram
    participant Exp as Exporter
    participant Art as artifact.py
    participant Idx as index.json
    participant Eng as Engine
    Exp->>Art: save(root, manifest, arrays, vectors)
    Art-->>Exp: new folder, index unchanged
    Note over Exp,Idx: Only an explicit decision writes the index
    Exp->>Art: write_index(root, selected, fallback)
    Art->>Art: load(selected) and load(fallback) must pass
    Art->>Idx: write .tmp, then atomic replace
    Eng->>Art: load_selected(root, which)
    Art->>Idx: read the name for which
    Art-->>Eng: the checked Artifact
```

[`write_index`](../../src/engine/artifact.py#L172) and [`load_selected`](../../src/engine/artifact.py#L183) are the whole mechanism. Today the index names `m52f-shared-1619-1623-0bdbd875` as selected and `lr3-1619-1623-aeafc9cd` as fallback. The checkpoint C and D exporters check that the index still names the engine's model after they run ([`m6d_export.py` line 123](../../scripts/q1_4/m6d_export.py#L123)).

## Read the code and evidence

Read in this order.

1. [`src/engine/artifact.py`](../../src/engine/artifact.py): the format description in the docstring, `FILES` (line 33), `manifest_sha` (line 58), `_expected_shapes` (line 63), `_check_values` (line 69), `save` (line 90), `load` (line 134), `write_index` (line 172), `load_selected` (line 183).
2. [`src/transformer.py` line 115](../../src/transformer.py#L115), the pair mixer, then [`scripts/q1_4/m6b_export.py` line 31](../../scripts/q1_4/m6b_export.py#L31), `tables`, which proves the table form, and `score` (line 52).
3. [`src/engine/value.py` line 72](../../src/engine/value.py#L72), `_pair_terms`, and [line 225](../../src/engine/value.py#L225), `log_odds_many`, which read the tables.
4. [`scripts/q1_4/m6c_export.py`](../../scripts/q1_4/m6c_export.py): `mean_tables` (line 35), `counts` (line 44), `gauged` (line 51), `blend` (line 64), `manifest` (line 87), `verify` (line 109), `compatibility` (line 171).
5. [`scripts/q1_4/m6d_export.py`](../../scripts/q1_4/m6d_export.py): `uncompressed` (line 43), `weighted_tables` (line 50), `stage_export` (line 58), the version (line 83), the save (line 113).
6. The format-1 exporters: [`m5_t_eval.verify_artifact`](../../scripts/q1_4/m5_t_eval.py#L607) and [`stage_export`](../../scripts/q1_4/m5_t_eval.py#L671), and [`m5_engine.py`](../../scripts/q1_4/m5_engine.py#L415).
7. [`src/logistic.py` line 331](../../src/logistic.py#L331), `gauge_fix`.
8. The tests: [`tests/test_engine_artifact.py`](../../tests/test_engine_artifact.py), [`tests/test_m6b_export.py`](../../tests/test_m6b_export.py), [`tests/test_m6c.py`](../../tests/test_m6c.py).
9. The records: [`outputs/models/index.json`](../../outputs/models/index.json), K4's [`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json), [`outputs/q1_4/m6/d/export.json`](../../outputs/q1_4/m6/d/export.json), [`outputs/q1_4/m6/c/export.json`](../../outputs/q1_4/m6/c/export.json), [`outputs/q1_4/m5/t/t8_export.json`](../../outputs/q1_4/m5/t/t8_export.json).
10. The design and research: [ENGINE_ARCHITECTURE §3](../ENGINE_ARCHITECTURE.md#3-the-artifact), [C4](../research/Q1.4_M6.md#c4-the-export), [C13](../research/Q1.4_M6.md#c13-the-exported-candidate), [D24](../research/Q1.4_M6.md#d24-the-export-d37), [E13](../research/Q1.4_M6.md#e13-the-two-preserved-architectures).
11. The decisions: [D-153, D-155, D-166, D-174, D-177, D-178, D-189, D-196](../ROADMAP.md#12-decision-log).

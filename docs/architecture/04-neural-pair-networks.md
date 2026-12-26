# Neural pair networks (M6-P)

[Architecture overview](README.md) · previous: [Matrix factorization](03-matrix-factorization.md) · next: [Transformers](05-transformers.md)

| | |
|---|---|
| What it is | A small neural network that scores a complete draft as ten champion strengths plus 45 pair effects. Each champion has one learned vector that every role, patch and pair shares. |
| Selected production candidate, K4 (`m6stack70-1619-1623-cdc26f8d`) | **Yes.** K4 is the engine's draft part plus the averages of 70 of these networks in five groups. The networks ship as exact per-patch tables, not as networks ([D-196](../ROADMAP.md#12-decision-log)). |
| Predictive benchmark, K4T | **Yes.** K4T holds the same 70 networks and adds the attention average of [05-transformers.md](05-transformers.md) ([D-194](../ROADMAP.md#12-decision-log)). |
| Engine's currently loaded model (`m52f-shared-1619-1623-0bdbd875`) | No. [`outputs/models/index.json`](../../outputs/models/index.json) still selects the factorization of [03-matrix-factorization.md](03-matrix-factorization.md). |
| Experimental only | The single networks, the checkpoint A pilots, and the residual variant trained on the engine's offset. |

In short, one M6-P network loses to the engine. The average of many networks beats it. A pair network is exactly a set of tables, so averaging 70 of them costs the engine nothing at scoring time.

## Where it sits

```mermaid
flowchart LR
  data["8,013,207 training games<br/>ten champions, patch, server, result"]
  base["Server baseline α<br/>see 02-baseline-and-calibration"]
  nets["70 neural pair networks<br/>M6-P family<br/>THIS DOCUMENT"]
  avg["Five group averages<br/>P̄₅₀, P̄₃₂, P̄₁₂₈, P̄W1, P̄W03"]
  eng["Engine draft part E<br/>see 03-matrix-factorization"]
  stack["K4 stack, constant + 6 weights<br/>see 06-ensembles-and-stacking"]
  tables["Per-patch tables, m6stack70<br/>see 07-compression-and-export"]
  att["Attention average S̄₃<br/>see 05-transformers"]
  k4t["K4T benchmark<br/>a recipe, not an artifact"]
  data --> nets
  base -->|"fixed offset in training"| nets
  nets --> avg --> stack
  eng --> stack
  stack --> tables
  stack -.-> k4t
  att -.-> k4t
```

## Intuition

**Why a neural model of pairs.** The engine's factorization ([03](03-matrix-factorization.md)) estimates its 25 role-pair tables with penalties cell by cell. A pair that is rarely played, such as an off-role Malphite support with a particular carry, has few games behind its cell. M6-P instead gives each champion one vector and builds every pair effect from those vectors. Games with Malphite top then teach the network something about Malphite support. That sharing is the reason it was expected to help on thin cells (**Hypothesis**, [M6 A5](../research/Q1.4_M6.md#a5-the-follow-up-attention-against-pairs), carried through [C12](../research/Q1.4_M6.md#c12-reliability)). It would be refuted if a version that shares nothing between role-pair tables did as well on the quarter of games with the least-played pairs. That test was never run.

**Why it was built at all.** It started as a control ([D-162](../ROADMAP.md#12-decision-log)). The transformer of [05](05-transformers.md) can express effects among three or more champions. M6-P has the same tokens and training but stops at pairs. Comparing the two separates "better pair estimates" from "effects beyond pairs". The control turned out to be the better model ([M6 A5](../research/Q1.4_M6.md#a5-the-follow-up-attention-against-pairs), [B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine)).

**What an embedding is.** An embedding table is a matrix with one learned row per category. Looking up champion 57 returns row 57, a vector of `D` numbers. Training moves the rows so that champions which behave alike in drafts end up with similar vectors. Nothing tells the network what "tank" or "engage" means. It learns whatever coordinates help predict wins.

**Why averaging many networks helps.** Every network trained with a different seed makes a slightly different error. The seeds' draft effects correlate at 0.953 ([M6 B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine)), so each seed carries some error of its own. Averaging removes that part and leaves the part they share. That is why one network loses to the engine and 20 seeds beat it (**Established**, [C9](../research/Q1.4_M6.md#c9-the-ensemble-size-curve)). The averaging and stacking rules are in [06-ensembles-and-stacking.md](06-ensembles-and-stacking.md).

## Architecture

### Token construction

Each of the ten slots becomes one vector `e_i`, the sum of four table rows. The slot order is fixed as blue top, jungle, mid, adc and support, then red in the same order, so a slot's role is `i mod 5` ([`transformer.py#L27`](../../src/transformer.py#L27), [`#L100`](../../src/transformer.py#L100)). The token holds no team marker.

```mermaid
flowchart LR
  c["Champion code c_i<br/>0 to 172"]
  r["Role r_i = i mod 5<br/>top, jungle, mid, adc, support"]
  t["Patch code t<br/>0 to 4, patches 16.19 to 16.23"]
  T1["champion table<br/>173 × D"]
  T2["role table<br/>5 × D"]
  T3["role_champion table<br/>865 × D<br/>row 173·r + c, starts at zero"]
  T4["patch_champion table<br/>865 × D<br/>row 173·t + c, starts at zero"]
  sum["Sum<br/>token e_i, D numbers"]
  c --> T1
  r --> T2
  c --> T3
  r --> T3
  c --> T4
  t --> T4
  T1 --> sum
  T2 --> sum
  T3 --> sum
  T4 --> sum
```

The two combination tables start at zero ([`transformer.py#L64-L65`](../../src/transformer.py#L64-L65)). A rare off-role pick therefore starts as "this champion" and moves away only as far as its games justify. The same holds for a champion on a patch with few games.

### The pair mixer

This is the part that makes M6-P a pair model. Slot `i`'s score `u_i` is a strength term plus one bilinear term for each of the nine other slots ([`transformer.py#L113-L116`](../../src/transformer.py#L113-L116)).

```mermaid
flowchart TD
  ei["Token e_i"] --> lni["LayerNorm, scale γ and shift β<br/>x_i, D numbers"]
  ej["Token e_j of another slot"] --> lnj["The same LayerNorm<br/>x_j"]
  lni --> str["Strength readout<br/>w · x_i"]
  lni --> left["Left projection<br/>A x_i, F numbers"]
  lnj --> right["Right projection<br/>C x_j, F numbers"]
  rel["Relation rel(i, j)<br/>same or other team, role of i, role of j<br/>one of 50"] --> rho["Row of ρ<br/>F numbers"]
  left --> prod["Σ_k (A x_i)_k · ρ_k · (C x_j)_k"]
  right --> prod
  rho --> prod
  prod --> sumj["Sum over the 9 slots j ≠ i"]
  str --> ui["u_i, one number"]
  sumj --> ui
```

The relation index is `25 · [different team] + 5 · role_i + role_j` ([`transformer.py#L32`](../../src/transformer.py#L32)). It has 50 values: 25 ordered role pairs within a team and 25 across teams. Five of the 50 rows of `ρ` never act in M6-P. They are the same-team pairs with equal roles, which only occur for a slot paired with itself, and the mixer excludes `j = i` (checked by enumerating [`RELATION`](../../src/transformer.py#L32) off its diagonal: 45 distinct values). Those rows stay at their zero start.

### One network, from games to the engine

```mermaid
flowchart LR
  subgraph train["Training (offline, Python, torch on the GPU)"]
    g["Training games<br/>champions (n, 10), patch (n), result (n)"]
    off["Offset α by server<br/>from the selected artifact"]
    net["Network f(d)<br/>tokens, pair mixer, signed sum"]
    loss["Mean log loss of σ(α + f)"]
    opt["AdamW, warmup then cosine<br/>7,824 steps of 4,096 games"]
    g --> net
    off --> loss
    net --> loss
    loss --> opt
    opt -->|"update"| net
  end
  subgraph keep["Kept per network"]
    npz["Parameters .npz<br/>git-ignored fit store"]
    rec["Record .json<br/>fingerprint, schedule, curves"]
  end
  subgraph infer["Inference (engine, from the artifact)"]
    tab["Per-patch tables<br/>strength (5, 5, 173)<br/>pairs (5, 25, 173, 173)"]
    look["Lookups<br/>10 strengths + 45 pairs"]
  end
  opt --> npz
  opt --> rec
  npz -->|"exact export, weighted with the other 69"| tab
  tab --> look
```

The engine never runs a network. The export turns every network into tables, the stack weights them, and the engine reads the weighted tables ([07-compression-and-export.md](07-compression-and-export.md)).

### Seventy networks into K4

K4 has five configurations of the same network. Within a configuration the members' log-odds effects are averaged with equal weights. Across configurations each average gets its own weight beside the engine's draft part `E` ([M6 D3](../research/Q1.4_M6.md#d3-selection-criteria-fixed-before-the-evaluation)). The group sizes are read from the artifact's manifest, `training.components.networks` ([`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json)).

```mermaid
flowchart LR
  n1["P: 50 networks<br/>width 64, decay 0.3<br/>seeds 1 to 50"]
  n2["P32: 5 networks<br/>width 32, decay 0.3<br/>seeds 101 to 105"]
  n3["P128: 5 networks<br/>width 128, decay 0.3<br/>seeds 201 to 205"]
  n4["W1: 5 networks<br/>width 64, decay 0.1<br/>seeds 301 to 305"]
  n5["W03: 5 networks<br/>width 64, decay 0.03<br/>seeds 401 to 405"]
  a1["P̄₅₀, equal-weight mean"]
  a2["P̄₃₂, equal-weight mean"]
  a3["P̄₁₂₈, equal-weight mean"]
  a4["P̄W1, equal-weight mean"]
  a5["P̄W03, equal-weight mean"]
  e["Engine draft part E"]
  k4["K4 log-odds<br/>α + c + w_E·E + Σ w_g·P̄_g"]
  n1 --> a1
  n2 --> a2
  n3 --> a3
  n4 --> a4
  n5 --> a5
  a1 -->|"−0.031"| k4
  a2 -->|"0.115"| k4
  a3 -->|"0.335"| k4
  a4 -->|"0.124"| k4
  a5 -->|"0.093"| k4
  e -->|"0.349"| k4
```

The edge labels are the exported whole-fold weights `w_g` and `w_E`, with constant `c` = 0.000600 ([`outputs/q1_4/m6/d/export.json`](../../outputs/q1_4/m6/d/export.json), key `weights`). The components correlate at 0.96 to 0.99, so a single weight describes a contrast, not a component's value ([M6 D23](../research/Q1.4_M6.md#d23-candidates-and-the-selection-d35-d36)). Width 128 gets most of the network weight and the 50-seed average almost none.

## Mathematics

**Token.**

```math
e_i = E^{\mathrm{champ}}_{c_i} + E^{\mathrm{role}}_{r_i} + E^{\mathrm{rc}}_{K r_i + c_i} + E^{\mathrm{pc}}_{K t + c_i}
```

**Normalized token** (LayerNorm over the `D` coordinates, [`transformer.py#L88-L90`](../../src/transformer.py#L88-L90)):

```math
x_i = \gamma \odot \frac{e_i - \mu(e_i)}{\sqrt{v(e_i) + \epsilon}} + \beta
```

**Slot score.** The strength term and the pair terms ([`transformer.py#L114-L116`](../../src/transformer.py#L114-L116)):

```math
u_i = w^{\top} x_i + \sum_{j \ne i} \sum_{k=1}^{F} (A x_i)_k \, \rho_{\mathrm{rel}(i,j),\,k} \, (C x_j)_k
```

**Draft effect and forecast.** The signed sum over teams ([`transformer.py#L117`](../../src/transformer.py#L117)) and the training objective ([`m6_torch.py#L169`](../../scripts/q1_4/m6_torch.py#L169)):

```math
f(d) = \sum_{i=0}^{9} s_i \, u_i, \qquad P(\text{blue wins} \mid d) = \sigma\big(\alpha_{\mathrm{server}} + f(d)\big)
```

```math
\mathcal{L} = \frac{1}{n} \sum_{g=1}^{n} \Big[ -y_g \log \sigma(z_g) - (1 - y_g) \log\big(1 - \sigma(z_g)\big) \Big], \qquad z_g = \alpha_{\mathrm{server}(g)} + f(d_g)
```

**Antisymmetry by construction.** Let `π` swap the teams, so slot `i` goes to `i + 5` and back. Tokens carry no team marker, and `rel(π i, π j) = rel(i, j)` because the relation only records whether two slots share a team. So `u_{π i}(π d) = u_i(d)`, while `s_{π i} = −s_i`. Hence

```math
f(\pi d) = -f(d)
```

exactly in real arithmetic, in one pass ([`tests/test_m6.py#L35`](../../tests/test_m6.py#L35)). Effects that depend on which side is blue live only in the baseline ([02](02-baseline-and-calibration.md)).

**Why a pair network is exactly a set of tables.** `x_i` depends only on the triple (patch, role, champion), so it can be tabulated as `x(t, r, c)`. Collect the terms that involve slots `i` and `j`:

```math
f(d) = \sum_i s_i \, S_t[r_i, c_i] + \sum_{i < j} \Big[ s_i \, g_{\mathrm{rel}(i,j)}(x_i, x_j) + s_j \, g_{\mathrm{rel}(j,i)}(x_j, x_i) \Big]
```

```math
S_t[r, c] = w^{\top} x(t, r, c), \qquad g_{q}(a, b) = \sum_k (A a)_k \, \rho_{q,k} \, (C b)_k
```

Each bracket depends only on the patch, the two roles, the team relation and the two champions. For allies `s_i = s_j`, so the bracket is a sum. For enemies `s_j = −s_i`, so it is a difference, which is what makes a cross-team table antisymmetric. That gives a strength table of shape (5 patches, 5 roles, 173) and a pair table of shape (5 patches, 25 role-pair groups, 173, 173), whose sum over a complete draft equals `f(d)` ([`m6b_export.py#L31`](../../scripts/q1_4/m6b_export.py#L31)). A weighted average of pair networks is again a pair model, so all 70 networks and the engine collapse into one pair of tables. A network with three-way effects has no such form ([05](05-transformers.md)). The export, its gauge and its parity checks are in [07-compression-and-export.md](07-compression-and-export.md).

| Symbol | Meaning | Shape or range |
|---|---|---|
| `d` | A complete draft: ten champions in slot order and a patch | |
| `i, j` | Slot indices, 0 to 4 blue, 5 to 9 red | 0 to 9 |
| `c_i` | Champion code in slot `i` | 0 to 172 (`K` = 173) |
| `r_i` | Role of slot `i`, `i mod 5` | 0 to 4 |
| `t` | Patch code, 16.19 to 16.23 | 0 to 4 |
| `s_i` | Team sign, +1 for blue, −1 for red ([`transformer.py#L30`](../../src/transformer.py#L30)) | ±1 |
| `E^champ` | `champion` table | 173 × `D` |
| `E^role` | `role` table | 5 × `D` |
| `E^rc` | `role_champion` table | 865 × `D` |
| `E^pc` | `patch_champion` table | 865 × `D` |
| `e_i` | Token, the sum of four rows | `D` |
| `μ(e)`, `v(e)` | Mean and variance of a token's coordinates | scalars |
| `ε` | LayerNorm constant, 10⁻⁵ ([`transformer.py#L33`](../../src/transformer.py#L33)) | scalar |
| `γ`, `β` | LayerNorm scale `norm` and shift `shift` | `D` each |
| `x_i` | Normalized token | `D` |
| `w` | Strength readout `readout`, starts at zero | `D` |
| `A` | Left projection, the transpose of the code's `left` (`D` × `F`) | `F` × `D` |
| `C` | Right projection, the transpose of the code's `right` (`D` × `F`) | `F` × `D` |
| `ρ` | Relation weights `rho`, start at zero | 50 × `F` |
| `rel(i, j)` | `25 · [team_i ≠ team_j] + 5 r_i + r_j` | 0 to 49 |
| `D` | Token width, `Spec.dim` | 32, 64 or 128 |
| `F` | Pair rank, `Spec.ffn` | 64, 128 or 256 |
| `u_i` | Slot score | scalar, log-odds |
| `f(d)` | Draft effect | scalar, log-odds |
| `α_server` | Fixed offset, the selected artifact's log-odds by server | scalar per server |
| `σ` | Logistic function | |
| `y_g`, `z_g` | Game `g`'s blue win (0 or 1) and its forecast log-odds | |
| `S_t`, `T_t` | Exported strength and pair tables on patch `t` | (5, 173) and (25, 173, 173) |
| `g_q(a, b)` | Bilinear pair score for relation `q` | scalar |
| `P̄_g` | Equal-weight mean of group `g`'s network effects | scalar per draft |
| `w_E`, `w_g`, `c` | K4's stack weights and constant | scalars |

## Hyperparameters, shapes and parameter counts

### Per configuration

| Setting | P | P32 | P128 | W1 | W03 | Source |
|---|---|---|---|---|---|---|
| Token width `D` (`dim`) | 64 | 32 | 128 | 64 | 64 | [`transformer.py#L40`](../../src/transformer.py#L40), [`m6d.py#L39-L42`](../../scripts/q1_4/m6d.py#L39-L42) |
| Pair rank `F` (`ffn`) | 128 | 64 | 256 | 128 | 128 | [`transformer.py#L43`](../../src/transformer.py#L43), [`m6d.py#L39-L42`](../../scripts/q1_4/m6d.py#L39-L42) |
| Weight decay `λ` | 0.3 | 0.3 | 0.3 | 0.1 | 0.03 | [`m6c.py#L45`](../../scripts/q1_4/m6c.py#L45), [`m6d.py#L40-L41`](../../scripts/q1_4/m6d.py#L40-L41) |
| Peak step size `η` | 10⁻³ | 10⁻³ | 10⁻³ | 10⁻³ | 10⁻³ | [`m6c.py#L45`](../../scripts/q1_4/m6c.py#L45) |
| Epochs | 4 | 4 | 4 | 4 | 4 | [`m6c.py#L45`](../../scripts/q1_4/m6c.py#L45) |
| Seeds | 1 to 50 | 101 to 105 | 201 to 205 | 301 to 305 | 401 to 405 | [`m6d.py#L39-L43`](../../scripts/q1_4/m6d.py#L39-L43), [`fits.json`](../../outputs/q1_4/m6/d/fits.json) |
| Networks in K4 | 50 | 5 | 5 | 5 | 5 | [`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) `training.candidate.groups` |
| Parameters per network | 145,088 | 68,448 | 322,944 | 145,088 | 145,088 | `transformer.size(transformer.init(spec, 1))`, run for this document; 145,088 also in [`latency.json`](../../outputs/q1_4/m6/b/latency.json) |
| of which token tables | 122,112 | 61,056 | 244,224 | 122,112 | 122,112 | the same run |
| Training time per fit, RTX 3060 | about 94 s | about 48 s | about 192 to 217 s | about 78 s | about 75 s | [M6 D8](../research/Q1.4_M6.md#d8-what-was-built-and-run), [D18](../research/Q1.4_M6.md#d18-what-ran) (stage totals divided by fits) |

### Common to every network

| Setting | Value | Source |
|---|---|---|
| Training games | 8,013,207, every training game | [M6 B3](../research/Q1.4_M6.md#b3-training-and-the-choice-of-settings), fit records |
| Batch | 4,096 games | [`networks.json`](../../outputs/q1_4/m6/b/networks.json) and [`fits.json`](../../outputs/q1_4/m6/d/fits.json), `batch_and_precision` |
| Steps per fit | 7,824 (1,956 per epoch × 4), 32,047,104 games seen | `8,013,207 // 4,096 × 4` ([`m6_torch.py#L197-L199`](../../scripts/q1_4/m6_torch.py#L197-L199)), matches the fit records |
| Schedule | Linear warmup over the first 5% of steps (391), then a cosine to zero | [`m6_torch.py#L30`](../../scripts/q1_4/m6_torch.py#L30), [`#L150-L152`](../../scripts/q1_4/m6_torch.py#L150-L152) |
| Optimizer | AdamW, betas (0.9, 0.999), gradient norm clipped to 1.0 | [`m6_torch.py#L30`](../../scripts/q1_4/m6_torch.py#L30), [`#L155-L159`](../../scripts/q1_4/m6_torch.py#L155-L159), [`#L172`](../../scripts/q1_4/m6_torch.py#L172) |
| Decay applies to | Every table and matrix, `readout` and `rho` included. Not to `norm` and `shift` | [`transformer.py#L79-L81`](../../src/transformer.py#L79-L81) |
| Precision | bfloat16 autocast in training. The pair mixer, readout, signed sum and loss run in float32. Scoring is float32 | [`m6_torch.py#L113`](../../scripts/q1_4/m6_torch.py#L113), [`#L128-L134`](../../scripts/q1_4/m6_torch.py#L128-L134), [`#L143-L147`](../../scripts/q1_4/m6_torch.py#L143-L147) |
| Stopping | None. The last step is the result | [`m6_torch.py#L4-L7`](../../scripts/q1_4/m6_torch.py#L4-L7), [M6 §5](../research/Q1.4_M6.md#5-training) |
| Offset during training | The selected artifact's server baseline, `log_odds_by_server` | [`m6b.py#L79`](../../scripts/q1_4/m6b.py#L79), [`#L283-L284`](../../scripts/q1_4/m6b.py#L283-L284) |
| Initialization | `champion` and `role` normal, std 0.1. `role_champion`, `patch_champion`, `rho` and `readout` zero, so `f = 0` before training. `left` and `right` normal, std `D^−½` | [`transformer.py#L64-L65`](../../src/transformer.py#L64-L65), [`#L75-L76`](../../src/transformer.py#L75-L76) |

The `layers` and `heads` fields of `Spec` are ignored by the pair mixer. The configurations were chosen at checkpoint B (P) on 500,000 held-out training games ([D-169](../ROADMAP.md#12-decision-log)) and at checkpoint D (the other four) as fixed diversity variants ([D-183](../ROADMAP.md#12-decision-log)).

### Where the parameters are, for P

| Tensor | Shape | Parameters |
|---|---|---|
| `champion` | 173 × 64 | 11,072 |
| `role` | 5 × 64 | 320 |
| `role_champion` | 865 × 64 | 55,360 |
| `patch_champion` | 865 × 64 | 55,360 |
| `left` (`Aᵀ`) | 64 × 128 | 8,192 |
| `right` (`Cᵀ`) | 64 × 128 | 8,192 |
| `rho` | 50 × 128 | 6,400 |
| `norm`, `shift`, `readout` | 64 each | 192 |
| **Total** | | **145,088** |

84% of the parameters are token tables. The pair mixer itself is 22,976 numbers.

**The whole ensemble.** K4's 70 networks hold 10,662,240 parameters, 42.6 MB as float32 (50 × 145,088 + 5 × 68,448 + 5 × 322,944 + 10 × 145,088, computed from the shapes). Their exact export is 14,981,800 bytes of tables ([`export.json`](../../outputs/q1_4/m6/d/export.json), `checks.table_bytes`). The tables are smaller than the networks they replace and are as exact as float32 allows.

**The noise budget.** Fitting `p` free parameters by maximum likelihood on `n` games costs about `p / 2n` nats on new games. At 8.0M games that is 0.06 × 10⁻³ per 1,000 parameters that training really uses ([M6 §2](../research/Q1.4_M6.md#2-the-intuition)). A network with 145,088 parameters can only beat the engine if decay, a short schedule and shared vectors keep most of them tied down. That is why the schedule is 4 epochs with decay 0.3 and not the 8 epochs with decay 0.1 of the first pilots ([M6 A3](../research/Q1.4_M6.md#a3-the-first-round-every-network-memorizes)).

## Training vs inference

| | Training only | Ships to the engine |
|---|---|---|
| Code | [`m6_torch.py`](../../scripts/q1_4/m6_torch.py) (torch), the stage scripts `m6b.py`, `m6c.py`, `m6d.py` | Nothing network-specific. `src/engine` scores any additive artifact |
| Parameters | 70 `.npz` files in the git-ignored fit stores under `outputs/q1_4/m6/*/fits` | Weighted per-patch tables `strength.f32` (5, 5, 173) and `pairs.f32` (5, 25, 173, 173) in `m6stack70-1619-1623-cdc26f8d` |
| State | AdamW moments, bfloat16 autocast, the server offsets, the GPU | None |
| Provenance | Each fit's record: fingerprint, schedule, spec, training curves | The manifest lists all 70 networks by name, group and fingerprint |
| Numpy reference | [`transformer.forward`](../../src/transformer.py#L97) runs any network without torch, for tests and the export | Not used at scoring time |

The networks cannot give the engine a value for a partial draft, because they score only complete drafts. The tables, moved to the engine's gauge, give partial drafts their meaning ([07](07-compression-and-export.md), [M6 C17](../research/Q1.4_M6.md#c17-what-remains-uncertain) item 6).

## Results and status

All gains are in nats × 10⁻³ per game on the 1,146,704 validation games, with player-clustered 95% intervals, positive when the named model is better. No test-fold outcome has been read.

| Model | Against the engine | Source |
|---|---|---|
| One P network, mean over seeds 1 to 3 | −0.126 [−0.230, −0.021] | [M6 B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine) |
| One P network, in the quarter of games with the least-played pairs | +0.543 [0.289, 0.797] | [M6 B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine) |
| Average of 20 P seeds, alone | 0.406 [0.305, 0.507] | [M6 C9](../research/Q1.4_M6.md#c9-the-ensemble-size-curve) |
| Engine + 20-seed average (checkpoint C's candidate) | 0.625 [0.560, 0.689] | [M6 C9](../research/Q1.4_M6.md#c9-the-ensemble-size-curve) |
| Five-seed averages alone: P, P32, P128, W1, W03 | 0.331, −0.032, 0.391, 0.349, 0.316 | [M6 D20](../research/Q1.4_M6.md#d20-configurations-at-five-seeds-d32-h-d2) |
| **K4**, engine + five group averages, cross-fitted | **0.663 [0.596, 0.731]**, log loss 0.680674 | [M6 E9](../research/Q1.4_M6.md#e9-the-four-models), [`e/evaluate.json`](../../outputs/q1_4/m6/e/evaluate.json) |

- **Established.** No single pair network replaces the engine. It loses overall and wins on rare pairs ([B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine)).
- **Established.** Seed averages follow `G∞ − b/N`. More seeds of P buy nothing measurable past about 30 ([D19](../research/Q1.4_M6.md#d19-the-seed-curve-through-50-d31-h-d1)).
- **Established.** Width 128 is the best pair network at full scale: 0.060 [0.011, 0.109] better than P at five seeds alone. Weaker decay ties P once averaged ([D20](../research/Q1.4_M6.md#d20-configurations-at-five-seeds-d32-h-d2)).
- **Established.** K4 beats checkpoint C's candidate by 0.039 [0.021, 0.057] and was selected by rules fixed before the evaluation ([D23](../research/Q1.4_M6.md#d23-candidates-and-the-selection-d35-d36), [D-190](../ROADMAP.md#12-decision-log)).
- **Established.** The export reproduces the 70 networks to 9.0 × 10⁻⁹ in probability on 10,000 drafts and scores one slot's candidates in 0.039 ms at the 95th percentile, against about 353 ms for the networks run directly ([D24](../research/Q1.4_M6.md#d24-the-export-d37)).
- **Established.** Pair networks have exactly zero three-way effects. A test plants a three-champion effect that attention learns and M6-P cannot ([`tests/m6_torch_cases.py#L128`](../../tests/m6_torch_cases.py#L128), [`tests/test_m6.py#L64`](../../tests/test_m6.py#L64)).
- **Hypothesis.** Shared champion vectors are why the networks do better on rare pairs. Refuted if a variant with separate vectors per role-pair table matched them on the thin quarter. Not run.
- **Speculative.** Whether these effects hold beyond patches 16.19 to 16.23 and the sampled players. The fixed dataset has no other patches.
- **Decided.** K4 is the production candidate and the model for the acceptance look ([D-196](../ROADMAP.md#12-decision-log)). The engine keeps loading `m52f-shared-1619-1623-0bdbd875` until that look and the switch decision (OD-67).

**The residual variant is experimental and was dropped.** The design of [M6 §3](../research/Q1.4_M6.md#3-the-networks) trained M6-P as a residual on the engine's out-of-fold log-odds. Only checkpoint A's pilots `P 1M` and `P 2M` did that ([`m6.py#L71-L72`](../../scripts/q1_4/m6.py#L71-L72)). They overfit badly under the first schedule: −14.87 [−15.20, −14.54] against the engine at 2M games ([A3](../research/Q1.4_M6.md#a3-the-first-round-every-network-memorizes)). From the follow-up `SP4` on, every pair network trains on the server baseline alone, and the engine enters the stack as its own component `E` instead.

## Tradeoffs and alternatives

| Choice | Alternative | What settled it |
|---|---|---|
| A model limited to pairs | Attention, which can learn three-way effects | Pairs export to tables with exact explanations and table speed. Attention adds 0.121 to K4 but fails the 5 ms gate and loses exact explanations ([D-166](../ROADMAP.md#12-decision-log), [D-182](../ROADMAP.md#12-decision-log), [D-196](../ROADMAP.md#12-decision-log), [05](05-transformers.md)) |
| Train on the server baseline, stack with the engine | A residual on the engine's offset | The residual attention network learned nothing at full scale ([B12](../research/Q1.4_M6.md#b12-the-residual-and-its-five-fold-offsets)). Stacking two estimators gains through averaging, which needs no signal in the engine's errors ([D-173](../ROADMAP.md#12-decision-log)) |
| One shared vector per champion | Separate tables per role pair, as the factorization does | Not decided by a test. The sharing is the leading explanation for the thin-quarter gain. The no-sharing control proposed at [A8](../research/Q1.4_M6.md#a8-recommended-experiments-for-one-night) was not run |
| Low-rank bilinear pairs, rank `F` | A full 173 × 173 table per relation | Rank 128 at width 64 has 22,976 mixer parameters. Free tables for the 50 relations would have about 1.5M cells (50 × 173 × 173) before any patch axis, and no sharing |
| Seeds and diversity, averaged | One larger, better-tuned network | Averaging turns a single network's loss into a gain at no scoring cost ([D-181](../ROADMAP.md#12-decision-log)). Width 128 adds more than extra seeds ([D22](../research/Q1.4_M6.md#d22-incremental-value-over-cs-candidate-d34-h-d3)) |
| Per-patch tables, format 2, 15 MB | Tables pooled over patches, 3 MB | Pooling would drop the patch effects that `patch_champion` learns and break the parity check ([D-177](../ROADMAP.md#12-decision-log)) |
| No early stopping, four epochs | Pick the best epoch on validation | Validation games never choose a stopping point ([M6 §5](../research/Q1.4_M6.md#5-training)) |

**A known weakness.** AdamW rescales each coordinate's step. A rare champion's row is not pulled back harder than a common one's, as the engine's per-cell penalties do ([M6 §3](../research/Q1.4_M6.md#3-the-networks)). Weight decay and the zero start of the combination tables are the only shrinkage.

## Read the code and the evidence

1. [`src/transformer.py`](../../src/transformer.py). The docstring, then [`init`](../../src/transformer.py#L54) for the shapes and [`forward`](../../src/transformer.py#L97), whose pair branch is [lines 113 to 117](../../src/transformer.py#L113-L117).
2. [`scripts/q1_4/m6_torch.py`](../../scripts/q1_4/m6_torch.py). [`Network`](../../scripts/q1_4/m6_torch.py#L94), [`learning_rate`](../../scripts/q1_4/m6_torch.py#L150), [`optimizer`](../../scripts/q1_4/m6_torch.py#L155), [`train_step`](../../scripts/q1_4/m6_torch.py#L162), [`fit`](../../scripts/q1_4/m6_torch.py#L190).
3. [`scripts/q1_4/m6b.py`](../../scripts/q1_4/m6b.py). [`GRID` and `FAMILIES`](../../scripts/q1_4/m6b.py#L77), [`Config`](../../scripts/q1_4/m6b.py#L86), the offsets at [line 283](../../scripts/q1_4/m6b.py#L283).
4. [`scripts/q1_4/m6c.py#L45`](../../scripts/q1_4/m6c.py#L45), the chosen configuration, and [`scripts/q1_4/m6d.py#L38`](../../scripts/q1_4/m6d.py#L38), the five configurations and their seeds.
5. [`scripts/q1_4/m6b_export.py#L31`](../../scripts/q1_4/m6b_export.py#L31), `tables`, the exact export of one network.
6. Tests: [`tests/test_m6.py`](../../tests/test_m6.py) (antisymmetry, zero start, no three-way effects), [`tests/m6_torch_cases.py`](../../tests/m6_torch_cases.py) (torch against numpy, resumable fits, the planted three-champion effect), [`tests/test_m6b_export.py`](../../tests/test_m6b_export.py).
7. Records: [`outputs/q1_4/m6/b/networks.json`](../../outputs/q1_4/m6/b/networks.json) (the search), [`outputs/q1_4/m6/d/fits.json`](../../outputs/q1_4/m6/d/fits.json) (the 70 fits), [`outputs/q1_4/m6/d/report.md`](../../outputs/q1_4/m6/d/report.md), [`outputs/q1_4/m6/d/export.json`](../../outputs/q1_4/m6/d/export.json), [`outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json).
8. Research: [M6 §3](../research/Q1.4_M6.md#3-the-networks), [B3](../research/Q1.4_M6.md#b3-training-and-the-choice-of-settings), [B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine), [C9](../research/Q1.4_M6.md#c9-the-ensemble-size-curve), [D2](../research/Q1.4_M6.md#d2-the-intuition), [D20](../research/Q1.4_M6.md#d20-configurations-at-five-seeds-d32-h-d2), [D23](../research/Q1.4_M6.md#d23-candidates-and-the-selection-d35-d36), [D24](../research/Q1.4_M6.md#d24-the-export-d37).
9. Decisions: [D-162, D-166, D-169, D-173, D-177, D-181, D-183, D-190, D-196](../ROADMAP.md#12-decision-log).

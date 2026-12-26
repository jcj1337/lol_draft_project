# Matrix factorization: LR3, low rank and the hybrid

[Architecture overview](README.md) · previous: [Baseline and calibration](02-baseline-and-calibration.md) · next: [Neural pair networks](04-neural-pair-networks.md)

| | |
|---|---|
| What it is | The engine's interpretable value model and its ancestors. LR3 is a penalized logistic regression on champion strengths and 25 pair tables. M5.1 writes each table as a low-rank matrix. M5.2F writes each table as a low-rank shared part `L` plus a residual `R`. |
| Selected production candidate (K4, `m6stack70-1619-1623-cdc26f8d`) | In it as component E, the engine's model, with weight 0.349 inside K4's tables. K4 also keeps the engine's support counts and penalties ([K4 manifest](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) `derived_from`). |
| Predictive benchmark (K4T, K4 + attention) | In it as component E ([`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json)). |
| Engine's loaded model (`m52f-shared-1619-1623-0bdbd875`) | This is it: M5.2F's strengths and shared part `L`, `R` dropped at inference, plus the baseline constant (D-153). |
| Fallback | LR3, `lr3-1619-1623-aeafc9cd` ([`index.json`](../../outputs/models/index.json)). |
| Experimental only | M5.1 (pilots and the half-fold fits that set the residual penalties), the pilot's M5.2, the control, and the full M5.2F artifact `m52f-1619-1623-5700af57` with `L + R`. |

**The gist.** A draft's log-odds is a sum of 55 numbers read from tables: 10 champion strengths and 45 pair effects. The pair effects come from 25 tables of 173 × 173, one per role pair. LR3 estimates every cell on its own, shrunk toward zero. M5.2F also lets a cell borrow from similar champions, by pulling each table toward a low-rank matrix. That gains 0.517 [0.472, 0.562] × 10⁻³ nats per game over LR3, most of it on rarely played pairs. The engine ships only the low-rank part, because the residual part added nothing reproducible.

## Where it sits

```mermaid
flowchart LR
    data["Train fold<br/>01"] --> lr3["LR3<br/>strengths + 25 tables"]
    lr3 --> m51["M5.1<br/>low-rank tables"]
    lr3 --> m52f["M5.2F<br/>L + R per table"]
    m52f -->|"drop R, add constant"| eng["Engine model<br/>m52f-shared"]
    eng --> k4["K4 blend<br/>component E"]
    nets["70 pair networks<br/>04"] --> k4
    eng --> engine["src/engine<br/>inference"]
```

## Intuition

**Strengths and pairs.** Malphite top has a win rate of his own: that is a strength, one per (patch, role, champion). Malphite top against Riven top is a lane matchup. Malphite against an enemy Zed, whose damage is all physical, is a cross-role enemy pair. Malphite's ultimate followed by Orianna's is an ally pair. LR3 gives each of these its own coefficient and adds them up.

**A table is a matrix.** All the top-against-enemy-jungle effects form one 173 × 173 matrix: rows are top laners, columns are enemy junglers. Most cells are thin. Lanes have 8,153 to 13,100 seen cells of 14,878 possible pairs, and only 1,652 to 8,713 cells per table have at least 100 games ([M5 §2.1](../research/Q1.4_M5.md#21-lr3s-interaction-tables-are-25-matrices-of-three-kinds)).

**Low rank lets a rare pair borrow.** If a table has rank `k`, each cell is an inner product `p_cᵀ q_d` of two k-vectors. Take Malphite top against a rarely played jungler `d`. LR3 says almost nothing, because that cell is shrunk to zero. A low-rank model says `p_Malphiteᵀ q_d`, where `q_d` was learned from how `d` did against every top laner. If `d`'s results resemble Sylas's, the model predicts a negative value for Malphite, as it is against Sylas ([M5 §2.2](../research/Q1.4_M5.md#22-what-low-rank-means-and-how-a-rare-pair-borrows)). The same idea predicts a user's rating of a film they have not seen.

**The hybrid keeps both.** M5.2F writes each table as `L + R`. `L` is low rank and carries the shared patterns. `R` is a full table under a ridge, which can hold whatever does not fit a pattern. Its prediction class is exactly LR3's. Its only advantage is a different pattern of shrinkage: strong shared directions are shrunk less, and thin cells are pulled toward `L` instead of toward zero ([M5 §2.7](../research/Q1.4_M5.md#27-the-hybrid-l--r-is-lr3-with-a-spectral-prior)).

## Architecture

### The 55 terms of a draft

```mermaid
flowchart TD
    d["Draft: 10 slots<br/>blue top to support, red top to support<br/>+ patch, server"] --> st["10 strength terms<br/>S[patch, role, champion]<br/>+ for blue, − for red"]
    d --> ln["5 lane terms<br/>A_r[blue_r, red_r]<br/>5 antisymmetric tables"]
    d --> xr["20 cross-role enemy terms<br/>X_ab[blue_a, red_b] − X_ab[red_a, blue_b]<br/>10 tables, each read twice"]
    d --> al["20 ally terms<br/>Y_ab[blue_a, blue_b] − Y_ab[red_a, red_b]<br/>10 tables, each read twice"]
    st --> sum["Draft part D<br/>sum of 55 signed terms"]
    ln --> sum
    xr --> sum
    al --> sum
    sum --> lo["log-odds = b(server) + slope × D"]
    b["Baseline b(server)<br/>02"] --> lo
    lo --> p["P(blue wins) = σ(log-odds)"]
```

The 25 role-pair groups are listed in [`GROUPS`](../../src/logistic.py#L50): 5 lanes, then the 10 enemy pairs `(a, b)` with `a < b`, then the 10 ally pairs. [`TERMS`](../../src/logistic.py#L68) gives the 45 pair terms in that order. The engine rebuilds the same 45 terms from the manifest's `role_pairs` in [`_pair_terms`](../../src/engine/value.py#L72).

### The model ladder

```mermaid
flowchart LR
    lr3["LR3<br/>each cell its own coefficient<br/>ridge λ_g per table"] -->|"replace each table by L = P̃Q̃ᵀ<br/>factor penalty γ_g"| m51["M5.1<br/>low rank only<br/>experimental"]
    lr3 -->|"β = L + R<br/>γ‖L‖_* + (μ/2)‖R‖²"| m52f["M5.2F<br/>selected, D-148"]
    m51 -->|"half-fold fits set μ^EB"| m52f
    m52f -->|"ship L only, D-153"| eng["Engine model<br/>m52f-shared"]
```

Every model writes LR3's coefficient vector `θ` as a function of its own parameters, so its data term is LR3's pass and its gradient is the pullback of LR3's ([`lowrank.py`](../../src/lowrank.py#L1), [`theta`](../../src/lowrank.py#L200)). The three ways to build a table are in [`FORMS`](../../src/lowrank.py#L61): `lowrank` (M5.1), `factorized` and `convex` (M5.2F's two solvers).

### Training and inference of the engine's model

```mermaid
flowchart TD
    subgraph train["Training (offline, Python, GPU for M5.2F)"]
        tf["Train fold<br/>8,013,207 games"] --> pass["LR3 pass<br/>55 signed terms per game<br/>752,550 columns"]
        pass --> obj["Convex objective<br/>log loss + (λ_S/2)‖S‖² + Σ Ω_g(β_g)"]
        obj -->|"L-BFGS from LR3's solution"| beta["Fitted θ: strengths S, tables β_g"]
        beta -->|"centre Π, then SVT at τ_g = γ_g/μ_g"| split["L_g = SVT(Πβ_gΠ)<br/>R_g = β_g − L_g"]
        beta -->|"gauge_fix, pick-weighted"| gs["Strengths in the engine's gauge<br/>R's champion averages included"]
        split -->|"gauge_fix"| gl["L in the engine's gauge<br/>shared.f32"]
        split --> glr["L + R in the engine's gauge<br/>pairs.f32 of m52f-5700af57"]
        gl -->|"m5_engine: pairs.f32 := shared.f32<br/>baseline += 0.0150"| out["m52f-shared-0bdbd875"]
        gs --> out
    end
    subgraph infer["Inference (engine)"]
        art["strength.f32 (5, 5, 173)<br/>pairs.f32 (25, 173, 173)"] --> look["10 + 45 table lookups"]
        look --> score["log-odds, candidates, terms"]
    end
    out --> art
```

## Mathematics

### LR3

For a draft with blue champions `u_r` and red champions `v_r` in role `r`, on patch `p` and server `s`,

```math
\eta = b_s + \sum_{r} \big(S_{p,r}[u_r] - S_{p,r}[v_r]\big) + \sum_{r} A_r[u_r, v_r] + \sum_{a<b} \big(X_{ab}[u_a, v_b] - X_{ab}[v_a, u_b]\big) + \sum_{a<b} \big(Y_{ab}[u_a, u_b] - Y_{ab}[v_a, v_b]\big).
```

That is 10 strength terms and 45 pair terms: 5 lanes, 2 × 10 cross-role enemy terms and 2 × 10 ally terms. Swapping the teams negates every term, so `η − b_s` is antisymmetric for any coefficients ([Q1.4 §2.2](../research/Q1.4.md#22-signed-features-make-the-model-antisymmetric)). A lane table is stored as its upper triangle `U`, lower champion code first, with a sign. The full matrix is `A = U − Uᵀ`.

The coefficients minimize the summed log loss plus one ridge per group ([`loss_grad`](../../src/logistic.py#L242), [`penalty_vector`](../../src/logistic.py#L299)):

```math
F(\theta) = \sum_{g \in \mathrm{train}} \Big[\log\big(1 + e^{\eta_g}\big) - y_g \eta_g\Big] + \frac{\lambda_S}{2}\lVert S \rVert^2 + \sum_{k=1}^{25} \frac{\lambda_k}{2}\lVert T_k \rVert^2,
\qquad
\lambda_S = \kappa_S \cdot 12.5, \quad \lambda_k = \frac{\kappa_{\mathrm{class}(k)}}{16\,\tau_{p,k}^2}.
```

`τ²_{p,k}` is the spread of true win rates in group `k`, estimated from the counting models on the train fold. A ridge is a Gaussian prior, and a cell with `n` games is shrunk by the factor `n / (n + 4λ)` ([Q1.4 §2.3](../research/Q1.4.md#23-l2-regularization-is-a-gaussian-prior)).

**The gauge.** Predictions do not change if a table gives a champion's average effect to his strength ([`gauge_fix`](../../src/logistic.py#L331)):

```math
\text{ally } (a,b):\ T[x,y] \mathrel{-}= u_x + v_y,\ S_a[x] \mathrel{+}= u_x,\ S_b[y] \mathrel{+}= v_y
\qquad
\text{enemy } (a,b):\ S_b[y] \mathrel{-}= v_y
\qquad
\text{lane } r:\ A[x,y] \mathrel{-}= u_x - u_y,\ S_r[x] \mathrel{+}= u_x.
```

The engine's gauge picks `u` and `v` by pick-weighted least squares, so every champion's pick-weighted row and column mean in a table is zero. A pair coefficient then reads as how games with that pair went beyond what the two strengths predict.

### M5.1, low rank

```math
L_{ab} = \tilde P_{ab}\tilde Q_{ab}^\top, \qquad L_r = \tilde P_r \tilde Q_r^\top - \tilde Q_r \tilde P_r^\top, \qquad \tilde P = \Pi_a P,\ \tilde Q = \Pi_b Q,\ P, Q \in \mathbb{R}^{K \times k}.
```

`Π_a` zeroes the rows of champions unseen in role `a` and subtracts the mean over the seen ones, so `L` cannot spend dimensions on strength ([`_project`](../../src/lowrank.py#L143), [`_table`](../../src/lowrank.py#L172)). The factor penalty is a nuclear-norm penalty on `L` at balanced factors ([M5 §2.6](../research/Q1.4_M5.md#26-factor-penalties-are-a-nuclear-norm-penalty)):

```math
\min_{PQ^\top = L} \tfrac12\big(\lVert P \rVert_F^2 + \lVert Q \rVert_F^2\big) = \lVert L \rVert_* = \sum_i \sigma_i(L),
\qquad
\gamma_k = \kappa_F\sqrt{\lambda_k^{\mathrm{EB}}}\ \text{(bipartite)},\quad \gamma_k = \kappa_F\sqrt{2\lambda_k^{\mathrm{EB}}}\ \text{(lane)}.
```

([`factor_gamma`](../../src/lowrank.py#L469).)

### M5.2F, the hybrid

```math
\beta_k = L_k + R_k, \qquad \mathrm{penalty}_k = \gamma_k \lVert L_k \rVert_* + \frac{\mu_k}{2}\lVert R_k \rVert_F^2 .
```

For a fixed `β`, the best split is singular value soft-thresholding of the centred table:

```math
L_k = \mathrm{SVT}_{\tau_k}\big(\Pi_a \beta_k \Pi_b\big) = U \,\mathrm{diag}\big(\max(\sigma_i - \tau_k, 0)\big)\, V^\top, \qquad \tau_k = \frac{\gamma_k}{\mu_k}, \qquad R_k = \beta_k - L_k.
```

So the penalty can be written on `β` alone, as a spectral Huber function, which makes the whole objective convex ([`omega`](../../src/lowrank.py#L262), [`_huber`](../../src/lowrank.py#L269)):

```math
\Omega_k(\beta) = \sum_i \omega(\sigma_i), \qquad \omega(\sigma) = \begin{cases} \mu_k \sigma^2 / 2 & \sigma \le \tau_k \\ \gamma_k \sigma - \gamma_k^2 / (2\mu_k) & \sigma > \tau_k \end{cases}
```

with the residual penalty `μ_k = κ_R μ_k^EB`, set by cross-fitted empirical Bayes from two half-fold M5.1 fits ([M5 §5.4](../research/Q1.4_M5.md#54-residual-penalties), D-093, D-142). Lanes count each unordered pair once, which halves both penalties. As `τ → ∞`, `L = 0` and the hybrid is LR3. As `μ → ∞`, `R = 0` and it is a nuclear-norm low-rank model.

**What `R` is.** `R` holds every singular direction of `β` below `τ` in full, plus a slice of size `τ` of every direction above it. It is not the orthogonal complement of `L` ([M5T R5](../research/Q1.4_M5T.md#r5-shared-and-residual-parts)).

**The engine's tables.**

```math
\mathrm{pairs}_k = \mathcal{G}(L)_k, \qquad \mathrm{strength} = \text{strengths of } \mathcal{G}(\theta),
```

where `𝒢` is the pick-weighted gauge fix. The strengths come from gauge-fixing the whole fit, so each champion's average pair effect, `R`'s included, sits in his strength. "Without `R`" means without `R`'s pair-specific part in this gauge ([engine model §2.1](../research/Q1.4_engine_model.md#21-what-changed)).

| Symbol | Meaning | Shape or range |
|---|---|---|
| `u_r`, `v_r` | Blue's and red's champion code in role `r` | 0 to 172 |
| `p`, `s` | Patch and server codes | 0 to 4, 0 to 14 |
| `b_s` | Baseline log-odds ([02](02-baseline-and-calibration.md)) | scalar |
| `S_{p,r}` | Strengths | (5 patches, 5 roles, 173) |
| `A_r` | Lane table, antisymmetric | 5 × (173, 173) |
| `X_ab` | Cross-role enemy table, row role `a`, column role `b` | 10 × (173, 173) |
| `Y_ab` | Ally table | 10 × (173, 173) |
| `T_k` | Any of the 25 pair tables | (173, 173), pooled over patches |
| `θ` | All coefficients in LR3's layout | 752,550 |
| `λ_S`, `λ_k` | Strength and table ridge penalties | 12.5; 69.5 to 3,087 |
| `κ` | Tuned multipliers of the empirical-Bayes penalties | powers of 2 |
| `τ²_{p,k}` | Spread of true effects in group `k`, probability scale | |
| `P`, `Q` | Factor matrices | (173, k) per table |
| `Π_a` | Centring projection over champions seen in role `a` | (173, 173) |
| `‖L‖_*` | Nuclear norm, sum of singular values | |
| `γ_k`, `μ_k` | Shared and residual penalties | 66.7 to 314.3; 358 to 7,309 |
| `τ_k` | Soft-threshold `γ_k / μ_k` | 0.043 to 0.186 log-odds |
| `β_k`, `L_k`, `R_k` | Fitted table, shared part, residual | (173, 173) each |
| `𝒢` | Pick-weighted gauge fix | |

## Hyperparameters, shapes and parameter counts

### Selected configurations

| Model | Configuration | Source |
|---|---|---|
| LR3 (fallback) | `κ_S = 1`, `κ_L = κ_X = κ_A = 1/2`, tight stop; preconditioned L-BFGS (D-063) | [LR3 manifest](../../outputs/models/lr3-1619-1623-aeafc9cd/manifest.json) `training.config` = `LR3_S+0_L-1_X-1_A-1_tight`; D-070 |
| M5.2F (selected, D-148) | `κ_F = 4`, `κ_R = 1`, `κ_S = 1`, convex form, no rank cap | [M5.2F manifest](../../outputs/models/m52f-1619-1623-5700af57/manifest.json) `training.config` = `M52F_k0_F+2_R+0_S+0`; [M5T R2](../research/Q1.4_M5T.md#r2-the-models-compared) |
| M5.1 half-fold fits | `k = 16`, `κ_F = 4`, `κ_S = 1`, fixed in advance | D-142, [M5T §3.2](../research/Q1.4_M5T.md#32-what-m52f-needs-from-m51) |
| Strength penalty, all three | `λ_S` = 12.5 | manifests, `penalties.strength` |

### Per-table penalties and ranks

`λ` is LR3's selected ridge. `γ`, `μ` and the rank are M5.2F's, from its manifest's `training.factor_penalty`, `training.mu_eb` and `training.ranks`. `μ` is also the engine's `penalties.pair`. `τ = γ/μ` is computed. `γ = 4·√(2λ)` holds for every bipartite table and `γ = 4·√(4λ)` for every lane, because `λ^EB = 2λ` at LR3's `κ = 1/2`.

| Table | Kind | LR3 `λ` | `γ` | `μ` | `τ` | Rank of `L` |
|---|---|---|---|---|---|---|
| top, top | lane | 69.5 | 66.7 | 358.1 | 0.186 | 56 |
| jungle, jungle | lane | 186.7 | 109.3 | 916.8 | 0.119 | 32 |
| mid, mid | lane | 86.8 | 74.5 | 425.4 | 0.175 | 46 |
| adc, adc | lane | 234.3 | 122.5 | 1,175.9 | 0.104 | 22 |
| support, support | lane | 178.0 | 106.7 | 931.0 | 0.115 | 30 |
| top, jungle | enemy | 414.9 | 115.2 | 1,364.7 | 0.084 | 36 |
| top, mid | enemy | 597.2 | 138.2 | 1,651.3 | 0.084 | 31 |
| top, adc | enemy | 751.2 | 155.0 | 2,266.5 | 0.068 | 22 |
| top, support | enemy | 1,121.3 | 189.4 | 3,197.7 | 0.059 | 22 |
| jungle, mid | enemy | 306.9 | 99.1 | 1,191.6 | 0.083 | 37 |
| jungle, adc | enemy | 463.1 | 121.7 | 1,843.4 | 0.066 | 25 |
| jungle, support | enemy | 326.2 | 102.2 | 1,364.5 | 0.075 | 34 |
| mid, adc | enemy | 607.4 | 139.4 | 2,208.9 | 0.063 | 24 |
| mid, support | enemy | 550.1 | 132.7 | 2,249.4 | 0.059 | 30 |
| adc, support | enemy | 208.2 | 81.6 | 871.5 | 0.094 | 32 |
| top, jungle | ally | 819.8 | 162.0 | 2,004.6 | 0.081 | 24 |
| top, mid | ally | 1,031.0 | 181.6 | 2,636.9 | 0.069 | 21 |
| top, adc | ally | 3,086.5 | 314.3 | 7,309.1 | 0.043 | 9 |
| top, support | ally | 3,087.3 | 314.3 | 4,837.2 | 0.065 | 10 |
| jungle, mid | ally | 430.3 | 117.3 | 1,497.9 | 0.078 | 31 |
| jungle, adc | ally | 816.7 | 161.7 | 1,643.1 | 0.098 | 14 |
| jungle, support | ally | 866.4 | 166.5 | 2,515.4 | 0.066 | 21 |
| mid, adc | ally | 772.8 | 157.3 | 1,551.0 | 0.101 | 17 |
| mid, support | ally | 1,470.5 | 216.9 | 3,408.1 | 0.064 | 15 |
| adc, support | ally | 188.7 | 77.7 | 488.9 | 0.159 | 27 |

Lanes and the bot-lane ally pair get the weakest penalties, so their true effects vary most. Top with the own ADC or support gets the strongest: those effects are nearly zero.

### Counts and sizes

| Quantity | Value | Source |
|---|---|---|
| Champion codes `K`, seen in every role | 173, all 173 in each role | manifest; computed from `strength_support.u32` |
| Columns allocated in LR3's layout | 752,550 = 4,325 strengths + 25 × 29,929 | [`Layout`](../../src/logistic.py#L78), computed |
| Usable lane cells | 74,390 = 5 × 173 × 172 / 2 | computed |
| Coefficients seen in training | 478,617 = 4,310 strengths + 474,307 pair cells | [Q1.4 summary](../research/Q1.4.md#summary); pair cells recomputed from `support.u32` |
| Nonzero terms per game | 55 | [Q1.4 §3.1](../research/Q1.4.md#31-the-data-shape) |
| M5.1 parameters at `k = 16` | 142,725 = 4,325 + 25 × 2 × 173 × 16 | [M5 §4.6](../research/Q1.4_M5.md#46-rank-convention-and-parameter-counts) |
| M5.2F parameters as fitted (convex form) | 752,550, laid out exactly as `θ` | [`lowrank.py` docstring](../../src/lowrank.py#L1) |
| Degrees of freedom of the 25 fitted `L` | 182,113 | computed: `r(K_a + K_b − r)` per bipartite table, `rK − r(r+1)/2` per lane, at the fitted ranks |
| Fitted ranks of `L` | 9 (top with ADC) to 56 (top lane), all 25 non-zero | M5.2F manifest `training.ranks` |
| Engine artifact tables | strength 4,325 and pairs 748,225 float32 values (3.0 MB of pairs) | engine manifest `files` |
| Engine artifact folder | 6.06 MB with support counts and test vectors; M5.2F's 9.05 MB | computed from file sizes |
| K4's pair tables, for comparison | 5 patches × 748,225 = 3,741,125 float32 values (15.0 MB) | K4 manifest `files` |

## Training vs inference

| Exists only at training time | Ships in `m52f-shared-1619-1623-0bdbd875` |
|---|---|
| The LR3 pass: 55 signed terms per game, lanes as signed upper triangles | Full tables: a lane is stored as its full antisymmetric matrix, row champion on the team it helps ([`artifact.py`](../../src/engine/artifact.py#L1)) |
| `θ` in the training gauge, where tables may hold strength | Gauge-fixed strengths and tables |
| `β`, its SVD, `τ`, and the split into `L` and `R` | `pairs.f32` = `L` only. `R` lives in the training record and in `m52f-1619-1623-5700af57`, whose `pairs.f32` is `L + R` and `shared.f32` is `L` |
| Penalties `λ`, `γ`, `μ` as optimization weights | `penalties` (`λ_S` and `μ`) as a rule of thumb for `support()`'s approximate error, `(games/4 + penalty)^(−1/2)` |
| The training games and their outcomes | `strength_support.u32` and `support.u32`: training games behind each cell |
| The convex solver on the GPU, L-BFGS, half-fold fits | Nothing to solve. Scoring is 55 lookups, and all candidates for a slot are one vector sum |

Pair tables have no patch axis in this artifact (format 1). Pairs were pooled over the five patches in training (D-055), so the engine reads the same pair table on every patch and the per-patch strengths. K4's tables do carry a patch axis (format 2, D-177), because its networks learn per-patch pair effects.

The approximate error the engine shows for a term is not a calibrated standard error. Against two half-fold fits it covers the sampling error 1.3 to 5 times over and misses what shrinkage removes ([engine model §3](../research/Q1.4_engine_model.md#3-the-error-shown-for-a-pair)). In K4 it is even further from the forecast's uncertainty, because the networks carry no penalties. It must not be presented as ensemble uncertainty.

## Results and status

All numbers are on the 1,146,704 validation games, which also tuned the models, in nats × 10⁻³ per game with player-clustered 95% intervals.

| Model | Validation log loss | Gain over side and server | Source |
|---|---|---|---|
| LR3, calibrated (fallback) | 0.681962 | 11.07 [10.80, 11.34] | [M5T R2](../research/Q1.4_M5T.md#r2-the-models-compared) |
| Control: LR3 with pooled penalties | 0.681955 | 11.08 [10.81, 11.35] | same |
| M5.2F, calibrated | 0.681444 | 11.59 [11.31, 11.87] | same |
| Engine model, M5.2F without `R`, with the constant | 0.681337 | | [engine model §2.3](../research/Q1.4_engine_model.md#23-the-comparison) |

- **Established.** M5.2F beats LR3 by 0.517 [0.472, 0.562] and the control by 0.511 [0.467, 0.554]. Revised penalties alone tie LR3, +0.007 [−0.003, 0.016]. So the gain comes from the low-rank form, not from better penalties ([M5T R4](../research/Q1.4_M5T.md#r4-full-scale-against-500k-and-where-the-gain-comes-from)).
- **Established.** The gain is largest on drafts of rarely played pairs: 0.963 [0.815, 1.110] in the quarter with the thinnest pairs, 0.243 [0.164, 0.321] in the thickest. Those quarters also hold different champions, which was not separated.
- **Established, indicative.** Putting M5.2F's tables into LR3 one set at a time gives 0.301 for the ten ally tables, 0.089 for the five lanes and 0.075 for the ten cross-role tables (raw, no refit).
- **Established.** Group penalties matter. LR3 beats a single shared penalty by 0.447 [0.382, 0.512] ([Q1.4 R3](../research/Q1.4.md#7-do-group-penalties-beat-one-shared-penalty)). Pooling pairs across patches is most of LR3's edge over per-patch counting ([Q1.4 R3](../research/Q1.4.md#1-how-much-does-pooling-interactions-across-patches-add)).
- **Established.** The convex and factorized solvers agree at full scale to 2 × 10⁻¹³ nats per game, `L` to 4 × 10⁻⁶ and every rank exactly, with the rank cap set to 48 (D-149, [M5T R7](../research/Q1.4_M5T.md#r7-verification)).
- **Established, exploratory, on the same validation games.** Dropping `R` helps: the engine model beats calibrated M5.2F by 0.108 [0.067, 0.148], of which 0.085 [0.047, 0.123] is from dropping `R`. Without `R` the raw slope is 1.004 instead of 0.930. The part of `R` outside the shared directions correlates 0.05 between half folds and adds −0.010 [−0.033, 0.012]. Because these games suggested the change, the acceptance look (OD-58) has to test it. This is the main open caveat of the engine's model.
- **Established.** Pairs under 1,000 training games are shrunk too much: the validation games would multiply `L` by 1.58 [1.32, 1.84] for pairs with 10 to 99 games ([M5T R5](../research/Q1.4_M5T.md#r5-shared-and-residual-parts)). What a better treatment would gain is not measured.
- **Established.** The engine artifact matches the formula to 9 × 10⁻⁹ in probability on 10,000 drafts and scores every champion for a slot in 0.03 ms ([engine model §2.4](../research/Q1.4_engine_model.md#24-the-rules-and-the-artifact)).
- **Hypothesis.** The hybrid needs data to help: a direction enters `L` only above the noise. At 500k games 8 tables had a non-zero `L`, at 8.0M all 25. It would be refuted if a larger dataset gave no more structure, which the fixed dataset cannot test beyond 8.0M games.
- **Not judged.** H1.3, H1.8 and H1.9 (M5.1 against LR3, and what residuals add) are deferred. M5.1 was tuned only in the 500k pilot, never at full scale, so it has no verdict.

## Tradeoffs and alternatives

| Choice | Alternative | Why this one | Decision |
|---|---|---|---|
| Per-patch strengths, pairs pooled across patches | Per-patch pairs | Pooling is most of LR3's gain over counting | D-055 |
| One ridge per role-pair group, empirical-Bayes scaled | One shared penalty | Implied penalties run from 12.5 to 6,175, so one shared penalty is wrong by a factor of up to 500 for some group | D-070, Q1.4 R3 |
| Coefficients reported after a gauge fix | Raw coefficients | Raw tables hid 43% of strength; the gauge changes no prediction | D-055 |
| Independent factorization per table (architecture A) | Shared champion-role embeddings across tables | Tables agree at only 54 to 71% of the split-half ceiling | D-092 |
| L2 residuals | L1 or elastic net | Residual tails were close to Gaussian in 21 of 25 groups | D-093 |
| Convex solver, rank read from the fit | Factorized solver with a rank cap | Same optimum, 80 passes against 261 at the gate | D-144 |
| M5.2F over LR3 and the control | LR3 alone | Passes every gate, beats both | D-143, D-148, D-152 |
| Show whole pair effects | Show shared and residual parts separately | `R` is mostly a slice of shared directions and does not reproduce | D-151 |
| Ship `L` without `R`, plus a constant | Ship M5.2F with its slope 0.926 | Better calibrated and better on validation, but exploratory | D-153, D-154 |
| Blend the engine's tables with 70 pair networks (K4) | Keep the engine's model alone | +0.664 [0.597, 0.731] with the same table format and speed | D-190, D-196, see [04](04-neural-pair-networks.md) |

## Read the code and evidence

1. [`src/logistic.py`](../../src/logistic.py#L1). The encoding ([`GROUPS`](../../src/logistic.py#L50), [`TERMS`](../../src/logistic.py#L68), [`_encode`](../../src/logistic.py#L128)), the objective ([`loss_grad`](../../src/logistic.py#L242)), the penalties ([`penalty_vector`](../../src/logistic.py#L299)) and the gauge ([`gauge_fix`](../../src/logistic.py#L331)).
2. [`src/lowrank.py`](../../src/lowrank.py#L1). [`FORMS`](../../src/lowrank.py#L61), [`theta`](../../src/lowrank.py#L200), [`svt`](../../src/lowrank.py#L245), [`_huber`](../../src/lowrank.py#L269), [`penalty`](../../src/lowrank.py#L295), [`decompose`](../../src/lowrank.py#L344), [`ranks`](../../src/lowrank.py#L368), [`factor_gamma`](../../src/lowrank.py#L469).
3. [`scripts/q1_4/m5_t_eval.py`](../../scripts/q1_4/m5_t_eval.py#L184). The split into `L` and `R` in the engine's gauge, [`manifest_of`](../../scripts/q1_4/m5_t_eval.py#L534) and [`arrays_of`](../../scripts/q1_4/m5_t_eval.py#L568).
4. [`scripts/q1_4/m5_engine.py`](../../scripts/q1_4/m5_engine.py#L22). Dropping `R` and adding the constant, [`candidate_manifest`](../../scripts/q1_4/m5_engine.py#L287).
5. [`src/engine/value.py`](../../src/engine/value.py#L160). How the 55 lookups score a draft, [`candidates`](../../src/engine/value.py#L174) and [`terms`](../../src/engine/value.py#L204).
6. Records: [LR3](../../outputs/models/lr3-1619-1623-aeafc9cd/manifest.json), [M5.2F](../../outputs/models/m52f-1619-1623-5700af57/manifest.json) and [engine](../../outputs/models/m52f-shared-1619-1623-0bdbd875/manifest.json) manifests, [`m5/t/report.md`](../../outputs/q1_4/m5/t/report.md), [`m5/t/split.json`](../../outputs/q1_4/m5/t/split.json), [`m5/engine/report.md`](../../outputs/q1_4/m5/engine/report.md).
7. Research: [Q1.4 §3.1](../research/Q1.4.md#31-the-data-shape), [Q1.4 §4.1](../research/Q1.4.md#41-identifiability-what-a-coefficient-means), [M5 §2.5](../research/Q1.4_M5.md#25-the-gauge-champion-strength-hides-in-tables-as-a-rank-2-pattern) to [§2.7](../research/Q1.4_M5.md#27-the-hybrid-l--r-is-lr3-with-a-spectral-prior), [M5 §4.1](../research/Q1.4_M5.md#41-the-model), [M5T §3.1](../research/Q1.4_M5T.md#31-one-model-two-solvers), [M5T R5](../research/Q1.4_M5T.md#r5-shared-and-residual-parts), [engine model §2](../research/Q1.4_engine_model.md#2-the-engines-model).
8. Decisions: [D-055, D-063, D-070, D-090 to D-093, D-140 to D-157](../ROADMAP.md#12-decision-log).

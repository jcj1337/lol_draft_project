# Ensembles and stacking

[Architecture overview](README.md) · previous: [Transformers](05-transformers.md) · next: [Compression and export](07-compression-and-export.md)

| | |
|---|---|
| What it is | The offline step that turns many trained networks and the engine's model into one forecast. Networks of one configuration are averaged with equal weights. The averages and the engine's draft part are then stacked: a logistic regression with a constant and one weight per component, fitted on validation games. |
| Selected production candidate, K4 (`m6stack70-1619-1623-cdc26f8d`) | **Yes.** K4 is this stack: the engine plus five configuration averages of 70 pair networks, a constant and 6 weights ([D-190](../ROADMAP.md#12-decision-log), [D-196](../ROADMAP.md#12-decision-log)). |
| Predictive benchmark, K4T (K4 + attention) | **Yes.** K4T is K4's stack with a seventh component, the three-seed attention average `S̄₃` ([D-194](../ROADMAP.md#12-decision-log)). It exists only as a recipe, [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json). |
| Engine's loaded model (`m52f-shared-1619-1623-0bdbd875`) | **No.** That model has one constant and no stack ([D-153](../ROADMAP.md#12-decision-log)). |
| Experimental only | Seed-size curves, the configuration comparison, the mixtures `Mix25` and `Mix50`, candidates K1 to K3, checkpoint B's ensembles, and checkpoint C's candidate `m6blend20-1619-1623-699dae9d` (exported, then superseded by K4). |

**The gist.** Averaging seeds of one network removes the error each seed has on its own and leaves the error they share, so the gain follows `G∞ − b/N`. Stacking different estimators removes part of the shared error too. Every weight is fitted on one half of the validation games and scored on the other half, then the halves swap, so the reported scores never judge a weight on the games that fitted it. K4 scores 0.680674 cross-fitted and K4T 0.680553, against 0.681337 for the engine's model alone ([E9](../research/Q1.4_M6.md#e9-the-four-models)).

## Where it sits

```mermaid
flowchart LR
    data["Fixed dataset<br/>training and validation folds"] --> nets["Trained networks<br/>04 pair networks, 05 attention"]
    data --> eng["Engine's model<br/>03 matrix factorization"]
    nets -->|"validation effects, one per game"| stack["Ensembles and stacking<br/>this document"]
    eng -->|"draft part E"| stack
    stack -->|"K4: constant and 6 weights"| export["07 Compression and export"]
    stack -->|"K4T: constant and 7 weights"| recipe["benchmark.json<br/>recipe only"]
    export --> engine["Engine and browser<br/>08 browser inference"]
```

## Intuition

A single neural pair network is a noisy estimate of the draft effect. Train the same network twice with different seeds and the two copies disagree a little on almost every draft: one thinks a Lee Sin with an Ahri is worth +0.04 log-odds, the other +0.03 (illustrative numbers). Part of that disagreement is noise from the seed (the starting weights and the order of the training batches). Averaging seeds cancels that part. It cannot cancel what every seed gets wrong in the same way, because every seed saw the same 8,013,207 training games and has the same architecture.

That is why the curve flattens. Twenty seeds of one configuration reach 94% of what infinitely many would reach alone ([C9](../research/Q1.4_M6.md#c9-the-ensemble-size-curve)). To go further you need estimators whose errors differ: the engine's factorization, a wider pair network, a network with weaker weight decay, or an attention network. Stacking gives each of them its own weight, and the fit finds the combination with the smallest error on held-out games.

The weights are fitted on outcomes, so they can overfit. Cross-fitting is the guard. Split the validation games into two fixed halves, fit the weights on half A and forecast half B, fit on B and forecast A, and score the forecasts that never saw their own games.

## Architecture

### K4: the production candidate

```mermaid
flowchart TD
    subgraph train["Training and stacking (offline, Python)"]
        p50["50 networks P<br/>width 64, decay 0.3<br/>seeds 1 to 50"] --> a50["P̄₅₀, equal-weight mean"]
        p32["5 networks P32<br/>width 32<br/>seeds 101 to 105"] --> a32["P̄₃₂"]
        p128["5 networks P128<br/>width 128<br/>seeds 201 to 205"] --> a128["P̄₁₂₈"]
        w1["5 networks W1<br/>decay 0.1<br/>seeds 301 to 305"] --> aw1["P̄_W1"]
        w03["5 networks W03<br/>decay 0.03<br/>seeds 401 to 405"] --> aw03["P̄_W03"]
        e["Engine's draft part E<br/>m52f-shared-1619-1623-0bdbd875"]
        a50 -->|"−0.031"| s["Stack η = α + c + w_E E + Σ w_g P̄_g<br/>c = 0.000600"]
        a32 -->|"0.115"| s
        a128 -->|"0.335"| s
        aw1 -->|"0.124"| s
        aw03 -->|"0.093"| s
        e -->|"0.349"| s
    end
    subgraph infer["Inference (engine, artifact)"]
        art["One format-2 artifact<br/>weights folded into tables, slope 1"] --> prob["P(blue wins) = σ(η)"]
    end
    s -->|"07 export"| art
```

The weights on the edges are K4's whole-fold weights from the artifact's manifest ([`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json), `calibration.blend`).

### K4T: the predictive benchmark

```mermaid
flowchart TD
    subgraph k4["K4's six components"]
        e["E, engine"]
        a50["P̄₅₀"]
        a32["P̄₃₂"]
        a128["P̄₁₂₈"]
        aw1["P̄_W1"]
        aw03["P̄_W03"]
    end
    subgraph att["Attention, checkpoint B"]
        m1["M6-S seed 1"] --> s3["S̄₃, equal-weight mean"]
        m2["M6-S seed 2"] --> s3
        m3["M6-S seed 3"] --> s3
    end
    e -->|"0.320"| t["Stack, c = 0.000570<br/>7 weights"]
    a50 -->|"−0.165"| t
    a32 -->|"−0.058"| t
    a128 -->|"0.365"| t
    aw1 -->|"0.098"| t
    aw03 -->|"0.069"| t
    s3 -->|"0.358"| t
    t --> rec["benchmark.json<br/>73 fit names, fingerprints,<br/>constant and weights"]
```

K4T is not exported. An attention network is not a sum of per-slot and per-pair terms, so it cannot become tables ([07](07-compression-and-export.md)). Its weights come from [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json).

### Cross-fitting data flow

```mermaid
flowchart TD
    subgraph offline["Offline scoring (Python, CPU)"]
        va["1,146,704 validation games<br/>stored effects per fit, float32"] --> split["Fixed halves<br/>u(index, 0x0E7A2) below 0.5"]
        split --> A["Half A"]
        split --> B["Half B"]
        A -->|"fit c and weights"| thA["θ_A"]
        B -->|"fit c and weights"| thB["θ_B"]
        thA -->|"forecast"| fB["Forecasts for B"]
        thB -->|"forecast"| fA["Forecasts for A"]
        fA --> cf["Cross-fitted forecasts<br/>every game scored by weights<br/>that never saw it"]
        fB --> cf
        cf --> sc["Log loss, paired differences,<br/>player-clustered 95% intervals,<br/>per-half differences"]
        sc --> rules["Selection rules<br/>D3.6, E3.2"]
        va -->|"fit once on all games"| whole["Whole-fold weights<br/>in sample"]
    end
    whole --> exp["Exported artifact or recipe"]
    rules -->|"chooses which candidate"| exp
```

Two weight sets exist for every model. The cross-fitted pair (θ_A, θ_B) produces the scores. The whole-fold set goes into the artifact. The section [What "in sample" means for the artifact](#what-in-sample-means-for-the-artifact) explains the difference.

## Mathematics

### Seed averaging and the `G∞ − b/N` curve

Write network `n`'s error in log-odds on a draft as a part its configuration shares and a part of its own:

```math
e_n = d + s_n, \qquad \mathrm{E}[s_n] = 0, \qquad \mathrm{Var}(s_n) = \sigma_s^2, \qquad s_n \perp s_m \ (n \neq m)
```

The average of `N` seeds has error

```math
\bar e_N = d + \frac{1}{N} \sum_{n=1}^{N} s_n, \qquad \mathrm{E}[\bar e_N^2] = \mathrm{E}[d^2] + \frac{\sigma_s^2}{N}
```

Equivalently, with error variance `V` and correlation `ρ` between two seeds' errors, `Var(ē_N) = V (ρ + (1 − ρ)/N)` ([C2](../research/Q1.4_M6.md#c2-the-intuition-why-an-average-of-seeds-should-follow-a--bn)). Near the true probability `p*`, the excess log loss of a forecast with log-odds error `e` is the Kullback-Leibler divergence, which is quadratic in `e`:

```math
\mathrm{E}[\ell(z^* + e)] - \mathrm{E}[\ell(z^*)] = \mathrm{KL}\big(p^* \,\|\, \sigma(z^* + e)\big) \approx \tfrac12 \, p^*(1 - p^*) \, e^2
```

Averaging over drafts gives an expected loss `a + b/N`. Measured as a gain over a fixed reference, it is

```math
G(N) = G_\infty - \frac{b}{N}, \qquad b \approx \tfrac12 \, \mathrm{E}\big[p^*(1 - p^*)\big] \, \sigma_s^2
```

[`m6c_eval.diminishing`](../../scripts/q1_4/m6c_eval.py#L56) and [`m6d_eval.fit_curve`](../../scripts/q1_4/m6d_eval.py#L49) fit `G∞` and `b` by least squares to the mean gain at each ensemble size.

In a blend with the engine, the seed average enters with weight `w_P`, so its seed noise enters the error multiplied by `w_P` and its variance multiplied by `w_P²`. At 20 seeds `w_P` = 0.608 and `w_P²` = 0.37, and the fitted blend `b` is 0.32 of the fitted alone `b` (0.184 / 0.584, [C9](../research/Q1.4_M6.md#c9-the-ensemble-size-curve)). The two ratios are close but not equal, because the weights also change with `N` (my arithmetic on the recorded values, not a project claim).

### The stack

For game `i` on server `s(i)`, each component is a draft effect in log-odds relative to the server baseline. The stack is a logistic regression with the baseline as a fixed offset:

```math
\eta_i = \alpha_{s(i)} + c + w_E E_i + \sum_{g \in \mathcal{G}} w_g \bar P_{g,i}, \qquad \bar P_{g,i} = \frac{1}{|g|} \sum_{n \in g} f_{n,i}, \qquad P(\text{blue wins}) = \sigma(\eta_i)
```

K4 uses `𝒢` = {P̄₅₀, P̄₃₂, P̄₁₂₈, P̄_W1, P̄_W03}. K4T adds S̄₃. The weights are unconstrained: they may be negative and need not sum to 1. [`m5_t_eval.scales`](../../scripts/q1_4/m5_t_eval.py#L387) fits `θ = (c, w_E, w_g)` by Newton's method on the log-likelihood, for at most 50 steps, stopping when no coordinate moves by more than 10⁻¹⁰.

### Cross-fitting

Let `A` and `B` be the two fixed halves of the validation games. Then

```math
\hat\theta_A = \arg\max_\theta \sum_{i \in A} \log L(y_i \mid \eta_i(\theta)), \qquad \hat\eta_i = \eta_i(\hat\theta_B) \ \text{for } i \in A, \qquad \hat\eta_i = \eta_i(\hat\theta_A) \ \text{for } i \in B
```

and a model's score is the mean log loss of `σ(η̂_i)` over all games ([`m6_eval.blended`](../../scripts/q1_4/m6_eval.py#L295)). The halves are `u(index, 0x0E7A2) < 0.5`, a keyed hash of each game's position in the validation fold ([line 298](../../scripts/q1_4/m6_eval.py#L298), [`splits.unit`](../../src/splits.py#L73)), the halves of [D-154](../ROADMAP.md#12-decision-log). No result chooses them.

### Paired differences and player-clustered intervals

Two models scored on the same games differ by the mean of a per-game loss difference. The improvement of model `b` over model `a` is

```math
\Delta = \frac{1}{n} \sum_{i=1}^{n} \big(\ell_{a,i} - \ell_{b,i}\big), \qquad \psi_i = (\ell_{a,i} - \ell_{b,i}) - \Delta
```

Games that share a player are not independent. [`evaluation.estimate`](../../src/evaluation.py#L121) sums each player's influence values over the ten slots and corrects for counting every game ten times:

```math
\widehat{\mathrm{Var}}(\Delta) = \frac{1}{n^2} \max\Big( \sum_{p} \Big( \sum_{i \ni p} \psi_i \Big)^2 - 9 \sum_i \psi_i^2, \ \sum_i \psi_i^2 \Big), \qquad \Delta \pm 1.96 \sqrt{\widehat{\mathrm{Var}}(\Delta)}
```

Each interval in this document is this 95% interval. Pairing makes nested comparisons precise: K4 and K4T share six of seven components, so their difference has an interval of about ±0.03 × 10⁻³ while each model's gain over the engine has one of about ±0.07 × 10⁻³ ([E10](../research/Q1.4_M6.md#e10-what-attention-adds-after-k4-e31-e32)).

### Multiple candidates

D3.6 compares four candidates, so their one-sided p-values pass Holm's step-down adjustment ([`m6d_eval.holm`](../../scripts/q1_4/m6d_eval.py#L35)). With p-values sorted ascending,

```math
\tilde p_{(k)} = \max_{j \le k} \min\big(1, (m - j + 1)\, p_{(j)}\big)
```

and a hypothesis is rejected when its adjusted `p̃` is below 0.05. Checkpoint E uses the same step across its two tested contrasts.

### Variables

| Symbol | Meaning | Shape or range |
|---|---|---|
| `y_i` | 1 if blue won game `i` | {0, 1} |
| `α_s` | The engine's baseline log-odds for server `s`, including its constant 0.0150 ([02](02-baseline-and-calibration.md)) | 15 servers |
| `E_i` | The engine's draft log-odds minus the baseline | real, per game |
| `f_{n,i}` | Network `n`'s draft effect on game `i` | real, per game |
| `P̄_g`, `S̄₃` | Equal-weight mean of a group's network effects | real, per game |
| `c` | The stack's constant | log-odds |
| `w_E`, `w_g` | Weights of the engine and of group `g` | unconstrained reals |
| `η_i` | Stacked log-odds for blue | real |
| `σ` | Logistic function, `1 / (1 + e^(−x))` | (0, 1) |
| `N` | Seeds averaged | 1 to 50 |
| `e_n`, `d`, `s_n` | A network's error, its shared part, its own part | log-odds |
| `σ_s²`, `V`, `ρ` | Seed-specific variance, error variance, correlation between seeds | ρ ≈ 0.953 for M6-P |
| `G(N)`, `G∞`, `b` | Gain over the engine at size `N`, its limit, its `1/N` coefficient | nats × 10⁻³ per game |
| `A`, `B` | The fixed validation halves | about 573,000 games each |
| `θ̂_A`, `θ̂_B` | Weights fitted on half A, on half B | 7 or 8 numbers |
| `ℓ_{a,i}` | Log loss of model `a` on game `i` | nats |
| `ψ_i` | Influence value of game `i` | nats |
| `p` | A player id, for clustering | 10 players per game |
| `m`, `p_(j)`, `p̃_(k)` | Number of tests, sorted p-values, Holm-adjusted p-values | m = 4 at D3.6, 2 at E3 |

## Hyperparameters, shapes and parameter counts

| Item | Value | Source |
|---|---|---|
| Validation games scored | 1,146,704 | [`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) `calibration.blend.fitted_on` |
| Halves key | `0x0E7A2` | [`m5_eval.py` line 31](../../scripts/q1_4/m5_eval.py#L31) |
| Newton steps, tolerance | 50, 10⁻¹⁰ | [`m5_t_eval.scales`](../../scripts/q1_4/m5_t_eval.py#L387) |
| Seed-curve sizes, checkpoint C | 1, 2, 3, 5, 10, 15, 20 | [`m6c_eval.py` line 23](../../scripts/q1_4/m6c_eval.py#L23) |
| Seed-curve sizes, checkpoint D | 1, 2, 3, 5, 10, 15, 20, 30, 40, 50 | [`m6d_eval.py` line 26](../../scripts/q1_4/m6d_eval.py#L26) |
| Random subsets per size, keys | 20; `0x4D36C` (C), `0x4D36D` (D) | [`m6c_eval.py` line 24](../../scripts/q1_4/m6c_eval.py#L24), [`m6d_eval.py` line 27](../../scripts/q1_4/m6d_eval.py#L27) |
| `τ`, more seeds worth a backlog entry | 0.01 × 10⁻³ | [`m6c_eval.py` line 25](../../scripts/q1_4/m6c_eval.py#L25) |
| `δ`, priority bar for attention | 0.1 × 10⁻³ | same line |
| Export margin `τ_x`, simplicity margin, `α` | 0.02 × 10⁻³, 0.005 × 10⁻³, 0.05 | [`m6d_eval.py` line 31](../../scripts/q1_4/m6d_eval.py#L31) |
| K4 members by configuration and seeds | P 1 to 50, P32 101 to 105, P128 201 to 205, W1 301 to 305, W03 401 to 405 | [`m6d.py` line 38](../../scripts/q1_4/m6d.py#L38) |
| K4 fitted numbers | 1 constant + 6 weights | [`m6d_eval.py` line 229](../../scripts/q1_4/m6d_eval.py#L229), [`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) |
| K4T fitted numbers | 1 constant + 7 weights, 73 fits | [`m6e.py` line 40](../../scripts/q1_4/m6e.py#L40), [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json) |
| Network parameters inside K4 | 10,662,240 (50 × 145,088 + 5 × 68,448 + 5 × 322,944 + 10 × 145,088) | `transformer.size(transformer.init(Spec(mixer="pairs", dim, ffn)))` per configuration, [04](04-neural-pair-networks.md) |
| Stored effect per fit | one float32 per validation game, memory-mapped | [`m6d_eval.Members`](../../scripts/q1_4/m6d_eval.py#L67) |

**K4's constant and weights**, whole fold, with the player-clustered intervals of [E11](../research/Q1.4_M6.md#e11-why-attention-adds-more-after-k4-e33):

| Component | K4 | K4T |
|---|---|---|
| `c` | 0.000600 | 0.000570 [−0.00321, 0.00435] |
| `E`, engine | 0.349 [0.314, 0.384] | 0.320 [0.285, 0.354] |
| `P̄₅₀`, width 64, decay 0.3 | −0.031 [−0.187, 0.125] | −0.165 [−0.322, −0.008] |
| `P̄₃₂`, width 32 | 0.115 [0.046, 0.185] | −0.058 [−0.131, 0.015] |
| `P̄₁₂₈`, width 128 | 0.335 [0.250, 0.420] | 0.365 [0.280, 0.450] |
| `P̄_W1`, decay 0.1 | 0.124 [0.035, 0.212] | 0.098 [0.009, 0.186] |
| `P̄_W03`, decay 0.03 | 0.093 [0.012, 0.173] | 0.069 [−0.012, 0.150] |
| `S̄₃`, attention | | 0.358 [0.316, 0.400] |
| Sum of the weights | 0.985 | 0.987 |

Sources: K4 from the artifact manifest and [`outputs/q1_4/m6/e/evaluate.json`](../../outputs/q1_4/m6/e/evaluate.json); K4T from [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json). The sums are my arithmetic. Per network, K4 gives each M6-P seed −0.0006, each width-32 seed 0.023 and each width-128 seed 0.067.

**Read the weights as contrasts, not as importance** (**Established** caveat, [D23](../research/Q1.4_M6.md#d23-candidates-and-the-selection-d35-d36)). The components correlate at 0.91 to 0.99, so the fit can trade one weight against another at almost no cost. M6-P's 50-seed average gets a weight near zero in K4 and a negative one in K4T, although it is a good model alone. The cross-fitted score is the number that accounts for fitting them.

## Training vs inference

| Exists only offline | Ships |
|---|---|
| Every network's parameters and its stored validation effects (git-ignored stores under `outputs/q1_4/m6/*/fits`) | Nothing of the networks themselves |
| The cross-fitted weights θ̂_A, θ̂_B and every score, interval and selection rule | The selected candidate's name, its cross-fitted scores and whole-fold weights in the manifest (`calibration.blend`) |
| K4T's stack, and the three attention networks it needs | Nothing. K4T stays a recipe ([D-194](../ROADMAP.md#12-decision-log)) |
| K4's whole-fold constant and 6 weights | Folded into K4's tables and baseline, so the artifact has slope 1 ([07](07-compression-and-export.md)) |

At inference no ensemble arithmetic runs. A weighted sum of pair models is one pair model, so the engine reads one strength table and one pair table per patch, exactly as it reads the single factorization today. K4T would be different: it needs a network scorer for the three attention networks, about 27 ms per slot on one CPU thread (**inferred** from 8.9 ms per network in B14, not measured, [E12](../research/Q1.4_M6.md#e12-how-much-the-forecasts-move-e4)).

### What "in sample" means for the artifact

The artifact's manifest says its blend was "fitted on all 1,146,704 validation games (in sample)". The selection used cross-fitted weights, two sets fitted on halves. The export refits the same model once on every validation game ([`m6d_export.py` line 73](../../scripts/q1_4/m6d_export.py#L73)) and folds that single set into the tables.

- The exported artifact is therefore not byte for byte the forecast that was scored. It differs by its constant and six weights.
- Scored on the validation games, the artifact reaches 0.680662, because the same games fitted its weights. The cross-fitted 0.680674 is the honest estimate. The difference, 0.012 × 10⁻³ nats per game, is the optimism of fitting 7 numbers in sample (**Established**, my subtraction of the two recorded values in [`manifest.json`](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json)). Checkpoint C's 3-number blend showed 0.007 ([C13](../research/Q1.4_M6.md#c13-the-exported-candidate)).
- The manifest stores both: `validation.log_loss` is in sample, and `calibration.blend.cross_fitted_scores` holds the cross-fitted ones. Its `validation.note` says "three blend numbers", a phrase inherited from checkpoint C's exporter. For K4 there are seven.
- The alternative, shipping the cross-fitted weights, would give two artifacts (one per half) rather than one. [D-178](../ROADMAP.md#12-decision-log) chose the whole-fold refit.
- The test fold has not been read. The acceptance look ([OD-58](../ROADMAP.md#13-open-decisions)) scores the candidate once on it and is the unbiased check.

## Results and status

### Seed averaging

**Established** ([D19](../research/Q1.4_M6.md#d19-the-seed-curve-through-50-d31-h-d1), [C9](../research/Q1.4_M6.md#c9-the-ensemble-size-curve)). Gains over the engine, nats × 10⁻³ per game, mean over 20 random subsets per size:

| Seeds | M6-P alone | Blended with the engine |
|---|---|---|
| 1 | −0.154 | 0.448 |
| 5 | 0.306 | 0.582 |
| 10 | 0.371 | 0.608 |
| 20 | 0.400 | 0.620 |
| 30 | 0.411 | 0.625 |
| 50 | 0.419 | 0.628 |

| Fit of `G∞ − b/N` | `G∞` | `b` | Residual RMS | Record |
|---|---|---|---|---|
| Checkpoint C, alone, sizes 1 to 20 | 0.433 | 0.584 | 0.004 | [`c/evaluate.json`](../../outputs/q1_4/m6/c/evaluate.json) `rules` |
| Checkpoint C, blended | 0.628 | 0.184 | 0.006 | same |
| Checkpoint D, alone, sizes 1 to 50 | 0.429 | 0.584 | 0.003 | [`d/evaluate.json`](../../outputs/q1_4/m6/d/evaluate.json) `seed_curve.fit` |
| Checkpoint D, blended | 0.627 | 0.186 | 0.005 | same |

- **The curve forecast new seeds.** Checkpoint C's blended fit, made before seeds 21 to 50 existed, forecast 0.622, 0.624 and 0.625 at 30, 40 and 50 seeds. Checkpoint D measured 0.625, 0.627 and 0.628. Fifty seeds beat twenty by 0.003 [−0.004, 0.011] blended (forecast 0.0055) and 0.013 [0.002, 0.024] alone (forecast 0.0175). H-D1 is not refuted, and `G∞ − b/N` is the project's planning rule for seed counts of one configuration.
- **The engine stays complementary.** Removing it from the 20-seed blend costs 0.219 [0.180, 0.257] ([C10](../research/Q1.4_M6.md#c10-the-engine-stays-complementary)). The seeds' errors correlate at 0.953, so no number of seeds removes what they share.

### Diversity and the stack

**Established** ([D20](../research/Q1.4_M6.md#d20-configurations-at-five-seeds-d32-h-d2), [D21](../research/Q1.4_M6.md#d21-heterogeneous-against-homogeneous-d33), [D22](../research/Q1.4_M6.md#d22-incremental-value-over-cs-candidate-d34-h-d3)).

- Width 128's five-seed average beats M6-P's by 0.060 [0.011, 0.109] alone. Added to checkpoint C's candidate, it gains 0.028 [0.013, 0.043] more than five further M6-P seeds. H-D3 holds for width 128 and fails for width 32 and both weaker decays.
- At matched size, a mixture of configurations beats more seeds of one: `Mix25` beats 25 M6-P seeds by 0.028 [0.015, 0.040] blended.

### The candidates and D3.6

D3.6 ([D3](../research/Q1.4_M6.md#d3-selection-criteria-fixed-before-the-evaluation), [`m6d_eval.select`](../../scripts/q1_4/m6d_eval.py#L57), the qualifying test at [line 256](../../scripts/q1_4/m6d_eval.py#L256)) qualifies a candidate if its improvement over checkpoint C's candidate (a) survives Holm's step across K1 to K4, one-sided at 5%, (b) reaches the export margin 0.02 × 10⁻³, (c) is positive in each validation half, and (d) passes the gates of M5T §5.1. Among qualifiers it takes the largest improvement, and within 0.005 × 10⁻³ of it the one with fewer fits, then fewer weights.

| Candidate | Fits | Weights | Cross-fitted log loss | Over C's candidate | Halves | Qualifies |
|---|---|---|---|---|---|---|
| K1, M6-P seeds 1 to 50 | 50 | 2 | 0.680710 | 0.003 [−0.004, 0.011] | 0.008 / −0.001 | no |
| K2, `Mix25` | 25 | 2 | 0.680683 | 0.030 [0.017, 0.043] | 0.042 / 0.018 | yes |
| K3, all 70 fits, equal weights | 70 | 2 | 0.680697 | 0.016 [0.008, 0.025] | 0.024 / 0.009 | no, below 0.02 |
| **K4, stacked** | 70 | 6 | **0.680674** | **0.039 [0.021, 0.057]** | 0.055 / 0.023 | **yes, selected** |

Source: [D23](../research/Q1.4_M6.md#d23-candidates-and-the-selection-d35-d36) and [`d/evaluate.json`](../../outputs/q1_4/m6/d/evaluate.json) `candidates`. K2 trails K4 by 0.009, more than the 0.005 simplicity margin, so K4 wins. The engine stays in K4's blend: removing it costs 0.168 [0.134, 0.202]. **Decided**: K4 is the production candidate ([D-196](../ROADMAP.md#12-decision-log)).

### K4T and E3.2

**Established** ([E9](../research/Q1.4_M6.md#e9-the-four-models), [E10](../research/Q1.4_M6.md#e10-what-attention-adds-after-k4-e31-e32)).

| Model | Fits | Weights | Cross-fitted log loss | Gain over the engine | Calibration slope |
|---|---|---|---|---|---|
| C, checkpoint C's candidate | 20 | 2 | 0.680713 | 0.625 [0.560, 0.689] | 1.000 [0.988, 1.012] |
| **K4, production candidate** | 70 | 6 | **0.680674** | 0.663 [0.596, 0.731] | 1.000 [0.988, 1.012] |
| CT, C + attention | 23 | 3 | 0.680606 | 0.731 [0.661, 0.801] | 1.000 [0.988, 1.012] |
| **K4T, predictive benchmark** | 73 | 7 | **0.680553** | 0.784 [0.712, 0.857] | 1.000 [0.988, 1.012] |

- Attention adds 0.121 [0.092, 0.149] to K4. The lower bound misses `δ` = 0.1, so attention gets no backlog priority under C3.6.
- E3.2 names K4T the benchmark: it beats CT by 0.053 [0.033, 0.073], positive in both halves (0.065 and 0.041), Holm-adjusted p 1.3 × 10⁻⁷.
- K4 absorbs none of attention's value: `A_C − A_K4` = −0.014 [−0.025, −0.004]. Why pair diversity and attention complement each other is a **hypothesis** ([E11](../research/Q1.4_M6.md#e11-why-attention-adds-more-after-k4-e33)): attention and M6-P share width 64 and their recipe, and the stack cancels that shared error by setting the smaller pair networks against width 128. It is refuted if attention's addition to `E + P̄₁₂₈` is no larger than its addition to C's candidate. That test was not run.
- Adding attention to K4 changes the predicted winner in 2.93% of games and moves the win probability by 0.59 percentage points on average.

### Uncertainty that this step does not produce

The stack yields a point forecast. It does not yield a calibrated uncertainty for that forecast. The penalties K4's manifest carries are the engine's, and the standard errors they imply are the factorization's approximations, marked as such in the manifest. They are not an uncertainty of the 70-network ensemble ([07](07-compression-and-export.md#training-vs-inference)).

## Tradeoffs and alternatives

| Choice | Alternative | Why this one | Decision |
|---|---|---|---|
| Equal weights within a configuration, one fitted weight per configuration | One weight per network (70 weights) | Seventy weights would overfit validation. At most seven fitted numbers keep the stack small. | [D3](../research/Q1.4_M6.md#d3-selection-criteria-fixed-before-the-evaluation), [D-183](../ROADMAP.md#12-decision-log) |
| Cross-fitting between two fixed validation halves | Weights fitted and scored on the same games | In-sample weights score their own games. The halves are fixed by a key, so no result chooses them. | [D-154](../ROADMAP.md#12-decision-log), [D-170](../ROADMAP.md#12-decision-log) |
| Stack in log-odds with a logistic fit | Averaging probabilities; a fixed equal-weight average (K3) | Log-odds averages stay pair models and export to tables. K3 qualified on significance but missed the 0.02 margin. | [D23](../research/Q1.4_M6.md#d23-candidates-and-the-selection-d35-d36), [D-190](../ROADMAP.md#12-decision-log) |
| More seeds of one configuration | Different widths and decays | The curve leaves about 0.009 × 10⁻³ after 20 seeds. Width 128 added more. | [D-181](../ROADMAP.md#12-decision-log), [D-190](../ROADMAP.md#12-decision-log) |
| Bagging (members on resampled games) | Seeds on all games | Each member would see fewer games, and a pair network is a stable estimator. Not run. | [D4](../research/Q1.4_M6.md#d4-alternatives-considered) |
| Whole-fold weights in the artifact | Cross-fitted weights, two artifacts | One artifact. The optimism is 0.012 × 10⁻³ and is reported. | [D-178](../ROADMAP.md#12-decision-log) |
| K4 in production, K4T as a recipe | K4T in production | K4T fails the 5 ms gate and loses exact explanations, for 0.121 × 10⁻³. | [D-196](../ROADMAP.md#12-decision-log), [D-194](../ROADMAP.md#12-decision-log) |
| Close the investigation | More attention seeds, a reranker study | No product decision waits on them. | [D-195](../ROADMAP.md#12-decision-log) |

**Limits** (**Speculative** beyond them). Every number is on validation games from patches 16.19 to 16.23 and the sampled players. K4 is the best of four candidates, so its 0.039 is biased upward by the selection (the winner's curse), and K4T contains that selection too ([D28](../research/Q1.4_M6.md#d28-what-remains-uncertain)). Width 128's advantage rests on five seeds.

## Read the code and evidence

Read in this order.

1. [Checkpoint C's intuition, `a + b/N`](../research/Q1.4_M6.md#c2-the-intuition-why-an-average-of-seeds-should-follow-a--bn) and [checkpoint D's intuition](../research/Q1.4_M6.md#d2-the-intuition) explain why averaging and diversity help.
2. [`scripts/q1_4/m6_eval.py` line 295](../../scripts/q1_4/m6_eval.py#L295), `blended`, is the cross-fitted stack, and [`scripts/q1_4/m5_t_eval.py` line 387](../../scripts/q1_4/m5_t_eval.py#L387), `scales`, is its Newton fit.
3. [`src/evaluation.py` line 121](../../src/evaluation.py#L121), `estimate`, gives the player-clustered intervals. [Line 136](../../src/evaluation.py#L136), `gain`, is the paired difference.
4. [`scripts/q1_4/m6c_eval.py`](../../scripts/q1_4/m6c_eval.py): `subsets` (line 30), `choose_size` (line 50) and `diminishing` (line 56).
5. [`scripts/q1_4/m6d_eval.py`](../../scripts/q1_4/m6d_eval.py): `holm` (line 35), `fit_curve` (line 49), `select` (line 57), `Members.average` (line 74), the candidates K1 to K4 (line 229) and the D3.6 test (line 256).
6. [`scripts/q1_4/m6e.py`](../../scripts/q1_4/m6e.py): the four models (line 40), `score` (line 93) and `recipe` (line 129), which writes `benchmark.json`.
7. The plans: [`m6c_eval.json`](../../scripts/q1_4/plans/m6c_eval.json), [`m6d_eval.json`](../../scripts/q1_4/plans/m6d_eval.json), [`m6e.json`](../../scripts/q1_4/plans/m6e.json).
8. The records: [`outputs/q1_4/m6/c/report.md`](../../outputs/q1_4/m6/c/report.md), [`outputs/q1_4/m6/d/report.md`](../../outputs/q1_4/m6/d/report.md), [`outputs/q1_4/m6/e/report.md`](../../outputs/q1_4/m6/e/report.md), [`evaluate.json`](../../outputs/q1_4/m6/e/evaluate.json), [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json).
9. The research sections: [B5](../research/Q1.4_M6.md#b5-ensembles-and-complementary-information), [C3](../research/Q1.4_M6.md#c3-selection-criteria-fixed-before-the-evaluation), [C9](../research/Q1.4_M6.md#c9-the-ensemble-size-curve), [D3](../research/Q1.4_M6.md#d3-selection-criteria-fixed-before-the-evaluation), [D12](../research/Q1.4_M6.md#d12-mixtures-and-candidates-exploratory), [D19 to D23](../research/Q1.4_M6.md#d19-the-seed-curve-through-50-d31-h-d1), [E2](../research/Q1.4_M6.md#e2-the-intuition), [E3](../research/Q1.4_M6.md#e3-criteria-fixed-before-the-evaluation), [E9](../research/Q1.4_M6.md#e9-the-four-models), [E10](../research/Q1.4_M6.md#e10-what-attention-adds-after-k4-e31-e32), [E13](../research/Q1.4_M6.md#e13-the-two-preserved-architectures).
10. The decisions: [D-170, D-176, D-178, D-181, D-183, D-190, D-193 to D-196](../ROADMAP.md#12-decision-log).

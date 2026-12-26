# Side-and-server baseline and calibration

[Architecture overview](README.md) · previous: [Data, splits and the training pipeline](01-data-and-training.md) · next: [Matrix factorization](03-matrix-factorization.md)

| | |
|---|---|
| What it is | The part of blue's log-odds that does not depend on the draft: one number per server, plus the constants that calibration fitted. Also the calibration rules and the reliability gates every candidate must pass. |
| Selected production candidate (K4, `m6stack70-1619-1623-cdc26f8d`) | In it. Its `baseline` block holds the 15 server values with the engine's constant and K4's blend constant already added. Its slope is 1. |
| Predictive benchmark (K4T, K4 + attention) | In it, as a recipe: the engine's server baseline plus its own constant ([`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json)). |
| Engine's loaded model (`m52f-shared-1619-1623-0bdbd875`) | In it. Its baseline holds the server values plus the constant 0.0150 (D-153, D-155). Its slope is 1. |
| Experimental only | The slope-corrected M5.2F and LR3 artifacts (slopes 0.926 and 0.957). LR3 stays the fallback. |

**The gist.** Every model in the project scores a draft as

```math
\mathrm{logit}\,P(\text{blue wins}) = b(\text{server}) + s \cdot D(\text{draft}).
```

`b` is blue's log-odds on that server when the two drafts are even. `D` is the draft part: strengths and pair effects, which flips sign when the teams swap. `s` is the calibration slope, 1 in both the engine's model and K4. `b` is the empirical log-odds of blue's win rate on the server's training games, plus a constant fitted on validation. The constant exists because the empirical rate already contains the average draft, and red's drafts have been slightly better.

## Where it sits

```mermaid
flowchart LR
    tr["Train fold<br/>8,013,207 games"] --> alpha["Empirical α per server<br/>blue's log-odds"]
    va["Validation fold<br/>1,146,704 games"] --> const["Constants<br/>engine a, K4 blend c"]
    alpha --> base["Manifest baseline<br/>15 servers + unknown"]
    const --> base
    draft["Draft part D<br/>strengths and pairs"] --> sum["b(server) + s × D"]
    base --> sum
    sum --> p["σ: win probability"]
```

[Matrix factorization](03-matrix-factorization.md) and the later component documents describe `D`. This document describes `b` and `s`.

## Intuition

**Why a baseline at all.** Blue wins 51.8% on JP1 and 49.5% on EUW1 in the training fold, whatever the drafts. That is context, not draft. The project measures how much the draft adds beyond side and server, so the baseline is fixed from the training games and never fitted together with the draft (D-024, D-055).

**Why a constant on top of it.** The baseline was measured on real games, where the drafts were already played. If red's drafts are better on average, blue's measured rate already includes that disadvantage. Adding the draft part then counts it a second time ([engine model §1.1](../research/Q1.4_engine_model.md#11-why-a-gap-has-to-appear)).

*Example.* Suppose blue would win 51% with even drafts, and the average draft costs blue 1 point. Blue's measured rate is 50%. A model that starts from 50% and then takes off a point for an average draft says 49% where blue wins 50%.

The fix is a constant that turns "blue's rate with average drafts" into "blue's rate with even drafts". In this dataset red's drafts are better by 0.0159 [0.0154, 0.0165] log-odds on average, and 80% of that is top lane against top lane: red's top laner has the better matchup in 56.0% of games ([engine model §1.4](../research/Q1.4_engine_model.md#14-where-reds-advantage-comes-from)). Red more often seeing blue's top pick first is the consistent reading. The data has no pick order, so that stays a hypothesis.

**What calibration means.** A forecast is calibrated when, among games given 60%, blue wins 60%. Fit `logit P(y = 1) = A + B · logit q` on held-out games. A calibrated forecast has intercept `A = 0` and slope `B = 1`. A slope below 1 means the forecast is overconfident: its draft part should be shrunk. The raw M5.2F needed `s = 0.926` for that reason. The engine's model, without M5.2F's residual part, needs none.

## Architecture

```mermaid
flowchart TD
    subgraph train["Training (offline, Python)"]
        trf["Train fold outcomes"] -->|"evaluation.baseline_rates<br/>pooled rate under 1,000 games"| rate["Blue's win rate per server"]
        rate -->|"log(r) − log(1 − r)"| alpha["Empirical α, 15 values"]
        alpha -->|"game-weighted mean"| unk["α for an unknown server"]
        vaf["Validation outcomes"] -->|"m5_engine: constant with slope fixed at 1<br/>cross-fitted between halves"| a["a = 0.015005"]
        vaf -->|"m6d: 6 weights + constant c<br/>in sample, whole fold"| c["c = 0.000600"]
        alpha --> e["Engine baseline α + a"]
        a --> e
        e --> k4["K4 baseline α + a + c"]
        c --> k4
    end
    subgraph infer["Inference (engine or browser)"]
        man["manifest.baseline<br/>log_odds_by_server[15]<br/>unknown_server"] --> b["b(server)"]
        b --> lo["log-odds = b + slope × D"]
        tab["strength and pair tables"] --> dd["D over the visible picks"]
        dd --> lo
        lo --> prob["σ(log-odds)"]
    end
    k4 --> man
```

**How the numbers were composed.** Each artifact inherits its parent's baseline and adds its own constant, so a reader that knows nothing of the constants still scores correctly (D-155).

```mermaid
flowchart LR
    lr3["LR3 and M5.2F artifacts<br/>baseline = α<br/>slopes 0.957, 0.926"] -->|"drop R, add a = 0.015005<br/>slope 1"| eng["m52f-shared<br/>baseline = α + a"]
    eng -->|"blend with 70 networks<br/>add c = 0.000600, slope 1"| k4["K4 m6stack70<br/>baseline = α + a + c"]
    eng -->|"recipe: + constant 0.000570<br/>+ attention component"| k4t["K4T benchmark<br/>not an artifact"]
```

- The empirical `α` comes from [`counting.py` line 139](../../scripts/q1_3/counting.py#L139), on top of [`baseline_rates`](../../src/evaluation.py#L142).
- The engine's constant goes into the baseline in [`candidate_manifest`](../../scripts/q1_4/m5_engine.py#L298).
- K4 adds `c` to every server value, the unknown server and the stored intercept in [`m6c_export.manifest`](../../scripts/q1_4/m6c_export.py#L94), which [`m6d_export`](../../scripts/q1_4/m6d_export.py#L9) reuses.
- At inference [`PairwiseModel.baseline`](../../src/engine/value.py#L157) returns the server's value, or `unknown_server` when the server is not given, and [`log_odds`](../../src/engine/value.py#L160) adds `slope × D`.

## Mathematics

**The empirical baseline.** For server `s` with `n_s` training games and `w_s` blue wins,

```math
r_s = \begin{cases} w_s / n_s & n_s \ge 1000 \\ \sum_{s'} w_{s'} / \sum_{s'} n_{s'} & \text{otherwise} \end{cases}
\qquad
\alpha_s = \log r_s - \log(1 - r_s).
```

On the training games this makes the mean baseline equal blue's win rate, 50.283% for both ([engine model §1.1](../research/Q1.4_engine_model.md#11-why-a-gap-has-to-appear)).

**The baseline in the manifest.**

```math
b_s = \alpha_s + a + c, \qquad b_\varnothing = \frac{\sum_s n_s \alpha_s}{\sum_s n_s} + a + c,
```

with `c = 0` for the engine's model. `b_∅` is used when the server is unknown ([`m5_t_eval.py` line 555](../../scripts/q1_4/m5_t_eval.py#L555)).

**The forecast.**

```math
\mathrm{logit}\,P(\text{blue} \mid d, s) = b_s + \sigma_{\mathrm{slope}} \cdot D(d), \qquad D(\mathrm{swap}(d)) = -D(d).
```

**Calibration.** On held-out games, fit by Newton's method ([`evaluation.calibration`](../../src/evaluation.py#L151))

```math
\mathrm{logit}\,P(y = 1) = A + B \cdot \mathrm{logit}\,q.
```

The engine's rule fits `a` and the slope together beside the baseline. The slope stays 1 when its 95% interval holds 1 ([`m5_engine.py` line 407](../../scripts/q1_4/m5_engine.py#L407)). Then `a` is refitted with the slope fixed at 1, on all validation games for the artifact and on each half for the held-out comparisons.

**Why the constant matches the offset.** On the training games `mean(y) = mean σ(α)` by construction. So any gap between `mean(y)` and `mean σ(α + D)` there equals the average draft contribution, whatever caused it. This is arithmetic, not evidence. The evidence is where the contribution comes from ([engine model §1.3](../research/Q1.4_engine_model.md#13-do-the-contributions-explain-the-offset)).

| Symbol | Meaning | Shape or range |
|---|---|---|
| `s` | Server code | 0 to 14 |
| `n_s`, `w_s` | Training games and blue wins on server `s` | counts |
| `r_s` | Blue's training win rate on `s`, pooled below 1,000 games | (0, 1) |
| `α_s` | Empirical baseline log-odds | 15 values, −0.0197 to 0.0713 |
| `a` | Engine constant, fitted on validation | 0.015005 log-odds |
| `c` | K4's blend constant, fitted with the blend weights | 0.000600 log-odds |
| `b_s` | Manifest baseline: blue's log-odds with even drafts | 15 values |
| `b_∅` | Baseline for an unknown server | 0.026940 (K4) |
| `D(d)` | Draft part: signed strengths and pair effects | log-odds |
| `σ_slope` | Calibration slope multiplying `D` | 1.0 in the engine model and K4 |
| `A`, `B` | Calibration intercept and slope on held-out games | calibrated: 0 and 1 |
| `q` | A forecast probability | (0, 1) |

## Values and gates

### The 15 server baselines in K4

`α` is the empirical log-odds. `b` is K4's stored value, `α + 0.015605`, where 0.015605 is the engine's 0.015005 plus K4's 0.000600. Probabilities are `σ(·)` with even drafts. All values are from the [K4 manifest](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) `baseline` block. The probabilities and the check that `b = α + a + c` to 10⁻¹⁷ were computed from it.

| Server | Training games | `α` | Blue, average drafts | `b` (K4) | Blue, even drafts |
|---|---|---|---|---|---|
| BR1 | 345,126 | −0.00663 | 49.83% | 0.00898 | 50.22% |
| EUN1 | 609,786 | −0.01524 | 49.62% | 0.00037 | 50.01% |
| EUW1 | 1,587,911 | −0.01967 | 49.51% | −0.00407 | 49.90% |
| JP1 | 213,818 | 0.07127 | 51.78% | 0.08687 | 52.17% |
| KR | 1,935,897 | 0.03511 | 50.88% | 0.05071 | 51.27% |
| LA1 | 243,865 | 0.00183 | 50.05% | 0.01743 | 50.44% |
| LA2 | 186,438 | −0.00388 | 49.90% | 0.01172 | 50.29% |
| ME1 | 116 | 0.01133 (pooled) | 50.28% | 0.02693 | 50.67% |
| NA1 | 951,392 | −0.01137 | 49.72% | 0.00424 | 50.11% |
| OC1 | 147,536 | 0.01358 | 50.34% | 0.02919 | 50.73% |
| RU | 21 | 0.01133 (pooled) | 50.28% | 0.02693 | 50.67% |
| SG2 | 217,163 | −0.00432 | 49.89% | 0.01129 | 50.28% |
| TR1 | 313,543 | 0.00550 | 50.14% | 0.02111 | 50.53% |
| TW2 | 175,909 | −0.01240 | 49.69% | 0.00320 | 50.08% |
| VN2 | 1,084,686 | 0.05617 | 51.40% | 0.07178 | 51.79% |
| Unknown server | | 0.01134 (game-weighted) | 50.28% | 0.02694 | 50.67% |

Training games per server are from [`splits.md`](../../outputs/q1_3/splits.md). ME1 and RU fall under the 1,000-game threshold ([`MIN_SERVER_GAMES`](../../src/evaluation.py#L36)), so they take the pooled rate.

### Constants and slopes

| Quantity | Value | Source |
|---|---|---|
| Side-and-server baseline alone, validation log loss | 0.693033 | [M5T R2](../research/Q1.4_M5T.md#r2-the-models-compared) |
| Side-and-server against the constant forecast, in sample | 0.10 × 10⁻³ nats | [roadmap, the mathematical frame](../ROADMAP.md#the-mathematical-frame-decided-d-024) |
| Engine constant `a`, all validation games | 0.015005 | [engine manifest](../../outputs/models/m52f-shared-1619-1623-0bdbd875/manifest.json) `baseline.intercept` |
| `a` fitted on half A, half B | 0.011364, 0.018638 | same, `calibration.cross_fitted` |
| `a` and slope fitted together | 0.0150 [0.0112, 0.0188] and 0.9993 [0.9871, 1.0116] | [engine model §2.2](../research/Q1.4_engine_model.md#22-no-slope-correction) |
| `a` that would undo the average draft, from drafts alone | 0.0162 [0.0157, 0.0168] | [engine model §1.3](../research/Q1.4_engine_model.md#13-do-the-contributions-explain-the-offset) |
| `a` on the 8.0M training games | 0.0160 | same |
| K4 blend constant `c` | 0.000600 | [K4 manifest](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json) `baseline.blend_constant` |
| K4 blend weights (engine, P, P32, P128, W1, W03) | 0.349, −0.031, 0.115, 0.335, 0.124, 0.093; sum 0.985 (computed) | same, `calibration.blend` |
| K4T constant on the engine's baseline | 0.000570 [−0.00321, 0.00435] | [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json) `constant_whole_fold` |
| Slope stored: engine model, K4 | 1.0, 1.0 | manifests, `calibration.slope` |
| Slope stored: M5.2F, LR3 (not loaded) | 0.9265, 0.9566 | [M5.2F](../../outputs/models/m52f-1619-1623-5700af57/manifest.json), [LR3](../../outputs/models/lr3-1619-1623-aeafc9cd/manifest.json) manifests |

**What slope 1.0 means in each artifact.** In the engine's model it means the fitted slope's interval held 1, so the draft part is used as fitted. In K4 the six blend weights scale each component and play the slope's role. They are already multiplied into the tables, so the stored slope is 1 and no reader applies a further multiplier (`calibration.applies_to` in the K4 manifest).

### The reliability gates

Every candidate since the targeted study must pass these gates on validation ([M5T §5.1](../research/Q1.4_M5T.md#51-choosing-between-m52f-and-lr3-proposed), D-143). The limits are constants in [`m5_t_eval.py` line 42](../../scripts/q1_4/m5_t_eval.py#L42), checked by [`model_gates`](../../scripts/q1_4/m5_t_eval.py#L114).

| Gate | Limit |
|---|---|
| Calibration slope | 95% interval inside [0.97, 1.03] |
| Reliability | 20 equal-count bins by forecast ([`reliability`](../../src/evaluation.py#L179)). No bin whose Wilson 95% interval lies wholly more than 1 point from its mean forecast |
| Thin support | Calibration slope in the quarter of games with the least-played pairs between 0.95 and 1.05 |
| Interior optimum, convergence | No penalty at a grid edge. Restart, stationarity and CPU rescoring checks pass |
| Artifact, speed | Within 10⁻⁶ of the training code on 10,000 drafts, team-swap antisymmetric, at most 20 MB; all candidates for a slot in 5 ms on one CPU thread |

| Model | Slope | Largest bin gap | Thin-quarter slope | Source |
|---|---|---|---|---|
| LR3, calibrated (fallback) | 1.003 [0.991, 1.016] | 0.82 points | 0.986 [0.962, 1.009] | [M5T R3](../research/Q1.4_M5T.md#r3-the-choice-by-the-rule-of-51) |
| M5.2F, calibrated | 1.003 [0.991, 1.015] | 0.70 points | 0.999 [0.976, 1.022] | same |
| Engine model, with its constant | 1.000 [0.987, 1.012] | 0.43 points, 12 of 20 bins above | 0.991 [0.968, 1.014] | [engine model §2.3](../research/Q1.4_engine_model.md#23-the-comparison) |
| K4, blended | 0.9998 [0.9879, 1.0118] | −0.40 points, no bin outside | 1.014 | [`evaluate.json`](../../outputs/q1_4/m6/d/evaluate.json) `candidates.K4.blend.gates` |

## Training vs inference

| Training only | Ships |
|---|---|
| Train-fold outcomes behind `α`, validation outcomes behind `a`, `c` and the weights | `baseline.log_odds_by_server` (15 values), `unknown_server`, `intercept`, `empirical_log_odds_by_server`, `blend_constant` |
| The cross-fitted halves and the gate statistics | `calibration.slope` (1.0) and the record of how it was chosen |
| The penalties behind the engine's approximate standard errors | `penalties`, as a rule of thumb only (below) |

A reader needs only `log_odds_by_server`, `unknown_server` and `slope`. The other fields are provenance.

## Results and status

- **Established.** The blue-side offset is explained in size by red's better drafts: they lower blue's mean forecast by 0.396 [0.382, 0.411] points against an observed offset of 0.366 [0.274, 0.458] ([engine model summary](../research/Q1.4_engine_model.md#summary)). The match in size is arithmetic. Where it comes from, top lane, is the finding.
- **Established.** The constant's held-out gain is 0.023 [0.008, 0.037] × 10⁻³ nats per game, cross-fitted between validation halves ([engine model §2.3](../research/Q1.4_engine_model.md#23-the-comparison)).
- **Established.** K4 and the engine's model pass every gate on validation (table above).
- **Decided.** One constant for every server and patch (D-154). KR would need 0.023 instead of 0.015, but a per-server constant would gain about 0.002 × 10⁻³, below anything a user would notice ([engine model §1.5](../research/Q1.4_engine_model.md#15-by-server-and-patch)).
- **Hypothesis.** Red's top-lane advantage comes from red picking top after seeing blue's top. It would be refuted by pick-order data showing no such order, which the dataset lacks.
- **Provisional, for partial drafts.** An open slot adds nothing to `D`. The constant is right for complete drafts and about 0.38 points too high for an empty one: with nothing picked, the engine says 50.66% on an average server, where blue wins 50.28%. A blue Malphite top alone is off by about 1 point ([engine model §5](../research/Q1.4_engine_model.md#5-what-this-means-for-phase-2)). Partial-draft scores stay provisional until a hidden-slot test validates them.
- **Not calibrated uncertainty.** `support()` reports `(games / 4 + penalty)^(−1/2)` per term. Its penalties are those of M5.2F's residual part, kept as a rule of thumb, and K4's 70 networks have none ([engine model §3](../research/Q1.4_engine_model.md#3-the-error-shown-for-a-pair), K4 manifest `penalties.note`). It is not a calibrated standard error of K4's forecast and must not be shown as one.

## Tradeoffs and alternatives

| Choice | Alternative | Why this one | Decision |
|---|---|---|---|
| Fixed baseline from training games, no free intercept | Fit the intercept with the draft | `Δ` then measures what the draft adds beyond side and server | D-024, D-055 |
| Pooled rate for servers under 1,000 training games | Per-server rate for ME1 (116) and RU (21) | Their rates would be noise | D-050, [Q1.3 §8](../research/Q1.3.md#8-fair-model-comparisons-and-hyperparameter-selection) |
| Constant stored inside `baseline` | A new calibration field | A reader that ignores a new field would silently be wrong | D-155 |
| One constant | A constant per server | Negligible gain, more numbers | D-154 |
| Slope kept at 1 when its interval holds 1 | Always fit the slope | Simpler, and the fitted slope was 0.9993 | D-154 |
| K4's constant fitted in sample with its weights | Cross-fitted constant | The artifact uses all validation games. Comparisons use the cross-fitted scores in `calibration.blend` | D-189, D-190, [M6 D24](../research/Q1.4_M6.md#d24-the-export-d37) |
| Side-specific pair effects to explain the offset | Keep the side-symmetric model | The offset needs only sides that pick differently | D-156 |

## Read the code and evidence

1. [`src/evaluation.py` `baseline_rates`](../../src/evaluation.py#L142) and [`calibration`](../../src/evaluation.py#L151).
2. [`scripts/q1_3/counting.py` line 139](../../scripts/q1_3/counting.py#L139). The logit of the rates.
3. [`scripts/q1_4/m5_engine.py`](../../scripts/q1_4/m5_engine.py#L22). The rules fixed before the run, the [slope test](../../scripts/q1_4/m5_engine.py#L407) and the [manifest](../../scripts/q1_4/m5_engine.py#L298).
4. [`scripts/q1_4/m6c_export.py` `manifest`](../../scripts/q1_4/m6c_export.py#L87). How K4 adds `c`.
5. [`scripts/q1_4/m5_t_eval.py` `model_gates`](../../scripts/q1_4/m5_t_eval.py#L114). The gates.
6. [`src/engine/value.py`](../../src/engine/value.py#L157). How the baseline enters scoring.
7. Records: [K4 manifest](../../outputs/models/m6stack70-1619-1623-cdc26f8d/manifest.json), [engine manifest](../../outputs/models/m52f-shared-1619-1623-0bdbd875/manifest.json), [`m5/engine/report.md`](../../outputs/q1_4/m5/engine/report.md), [`m6/d/evaluate.json`](../../outputs/q1_4/m6/d/evaluate.json), [`m6/e/benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json).
8. Research: [engine model](../research/Q1.4_engine_model.md#1-the-blue-side-offset), [M5T §5.1](../research/Q1.4_M5T.md#51-choosing-between-m52f-and-lr3-proposed), [M6 D23](../research/Q1.4_M6.md#d23-candidates-and-the-selection-d35-d36).
9. Decisions: [D-024, D-050, D-055, D-143, D-153 to D-156, D-189, D-196](../ROADMAP.md#12-decision-log).

# Transformers (M6-S and M6-R)

[Architecture overview](README.md) · previous: [Neural pair networks](04-neural-pair-networks.md) · next: [Ensembles and stacking](06-ensembles-and-stacking.md)

| | |
|---|---|
| What it is | A two-layer transformer over the ten picks of a draft. Each pick can attend to every other pick, so a pick's score can depend on all ten champions at once. |
| Selected production candidate, K4 (`m6stack70-1619-1623-cdc26f8d`) | **No.** K4 holds only pair networks ([04](04-neural-pair-networks.md)) and the engine's draft part. |
| Predictive benchmark, K4T | **Yes, as one component.** `S̄₃`, the average of three seeds of the chosen M6-S network, is K4T's seventh component ([D-194](../ROADMAP.md#12-decision-log)). K4T exists as a recipe, [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json), not as an artifact. |
| Engine's currently loaded model (`m52f-shared-1619-1623-0bdbd875`) | No. The engine has no network scorer. |
| Experimental only | Single M6-S networks, M6-R (the residual on the engine's log-odds, retired), the larger M6-S tried in the search, and every checkpoint A pilot. |

In short, attention finds a little information that the pair models lack, worth 0.121 × 10⁻³ nats per game on top of K4. It cannot be turned into tables. Its three networks are inferred to score one slot about 700 times slower than K4 (27 ms against 0.039 ms). It changes few forecasts. So it is kept as a benchmark, not shipped.

## Where it sits

```mermaid
flowchart LR
  data["8,013,207 training games"]
  base["Server baseline α<br/>see 02-baseline-and-calibration"]
  oof["Five-fold out-of-fold<br/>engine log-odds"]
  s["M6-S, attention on the baseline<br/>3 seeds, THIS DOCUMENT"]
  r["M6-R, attention residual<br/>experimental, retired"]
  sbar["S̄₃, equal-weight mean"]
  k4["K4 components<br/>E and five pair averages<br/>see 04 and 06"]
  k4t["K4T benchmark<br/>7 weights + constant"]
  eng["Engine artifact<br/>tables only"]
  data --> s
  data --> r
  base -->|"offset"| s
  oof -->|"offset"| r
  s --> sbar --> k4t
  k4 --> k4t
  k4 --> eng
```

There is no edge from attention to the engine artifact. That absence is the main architectural fact of this document.

## Intuition

**What attention does, from first principles.** A pair network ([04](04-neural-pair-networks.md)) adds up fixed pair scores. Malphite's value next to Yasuo is the same whatever the other eight picks are. Attention lets each pick decide how much to listen to each other pick, and that decision itself depends on the draft. Each slot computes three vectors from its current state:

- a **query**, "what am I looking for",
- a **key**, "what do I offer",
- a **value**, "what I pass on if someone listens".

Slot `i` compares its query with every slot's key. The comparisons become weights through a softmax, so they are positive and sum to one. Slot `i` then takes the weighted mean of the values. Because the weights are normalized over all ten slots, adding a third tank changes how much attention the first two receive. That is how the network can express "a third tank is worth less than the second", which no sum of pairs can ([M6 §1](../research/Q1.4_M6.md#1-what-we-are-trying-to-accomplish-and-why)).

**Why a relation bias instead of positions.** Language transformers add a position to each token. A draft has a different structure. Its ten slots are five roles on two teams. Each head adds a learned number `B_{h, rel(i, j)}` to every logit, one per relation of the 50 that [04](04-neural-pair-networks.md#the-pair-mixer) defines (same or other team, and the two roles). One head can learn to look at the lane opponent, another at its own jungler. Nothing says which team is blue. That keeps the model antisymmetric by construction ([D-159](../ROADMAP.md#12-decision-log)).

**Why it was studied.** It asks whether the draft holds effects beyond pairs that a product would need to model ([D-158](../ROADMAP.md#12-decision-log)). If attention clearly beat the pair models, Phase 2 would need a scorer that is not a sum of terms ([M6 §1](../research/Q1.4_M6.md#1-what-we-are-trying-to-accomplish-and-why)). It did not.

## Architecture

### The whole network, training and use

```mermaid
flowchart LR
  subgraph train["Training (offline, Python, torch on the GPU)"]
    g["Training games<br/>champions (n, 10), patch, result"]
    tok["Tokens e_i<br/>four tables, as in M6-P"]
    blocks["2 pre-norm encoder blocks<br/>4 heads × width 16, feed-forward 128"]
    ro["Final LayerNorm, readout w<br/>u_i per slot"]
    f["Signed sum<br/>f = Σ blue u_i − Σ red u_i"]
    loss["Mean log loss of σ(offset + f)<br/>AdamW, 7,824 steps"]
    g --> tok --> blocks --> ro --> f --> loss
  end
  subgraph keep["Kept"]
    npz["3 parameter files, M6-S seeds 1 to 3<br/>git-ignored fit store"]
    val["Stored validation effects<br/>one per seed"]
  end
  subgraph use["Use today (evaluation only)"]
    np["Numpy forward pass<br/>src/transformer.py"]
    stack["K4T stack<br/>from stored effects"]
  end
  loss --> npz
  loss --> val
  npz --> np
  val --> stack
```

The torch pass and the numpy pass compute the same function ([`tests/m6_torch_cases.py#L51`](../../tests/m6_torch_cases.py#L51)). Training writes the attention products in bfloat16, and the final normalization, readout, signed sum and loss in float32 ([`m6_torch.py#L113`](../../scripts/q1_4/m6_torch.py#L113), [`#L128-L134`](../../scripts/q1_4/m6_torch.py#L128-L134)). Checkpoint E scored K4T from the effects the fits stored, with no network run ([M6 E8](../research/Q1.4_M6.md#e8-what-ran)).

### One pre-norm encoder block

```mermaid
flowchart TD
  xin["Token states X<br/>10 × 64"]
  n1["LayerNorm 1<br/>norm1, shift1"]
  att["Multi-head attention<br/>qkv 64 × 192, 4 heads<br/>relation bias 4 × 50"]
  mg["Merge heads<br/>merge 64 × 64"]
  add1["Add to X"]
  n2["LayerNorm 2<br/>norm2, shift2"]
  up["up 64 × 128, plus up_shift"]
  gelu["GELU, tanh form"]
  down["down 128 × 64"]
  add2["Add to X"]
  xout["Token states X<br/>10 × 64, to the next block"]
  xin --> n1 --> att --> mg --> add1
  xin --> add1
  add1 --> n2 --> up --> gelu --> down --> add2
  add1 --> add2
  add2 --> xout
```

"Pre-norm" means each sublayer reads a normalized copy of the state and adds its output back to the unnormalized state ([`transformer.py#L106-L111`](../../src/transformer.py#L106-L111)). The residual path then carries the token unchanged through both blocks, and each block only adds a correction. The output matrices `merge` and `down` start small, with standard deviation `D^−½ / √(2L)` ([`transformer.py#L69-L73`](../../src/transformer.py#L69-L73)), so the untrained blocks barely perturb the tokens. There is no dropout.

### One attention head with its relation bias

```mermaid
flowchart LR
  hi["Normalized state of slot i"] --> q["Query q_i<br/>16 numbers"]
  hj["Normalized state of slot j<br/>all 10 slots, i included"] --> k["Key k_j<br/>16 numbers"]
  hj --> v["Value v_j<br/>16 numbers"]
  q --> dot["q_i · k_j / √16"]
  k --> dot
  rel["rel(i, j)<br/>team relation and two roles"] --> b["Bias B for head h at rel(i, j)<br/>learned, one per head and relation"]
  dot --> logit["Logit"]
  b --> logit
  logit --> sm["Softmax over the 10 slots j"]
  sm --> wsum["Σ_j a_ij v_j"]
  v --> wsum
  wsum --> out["Head output for slot i<br/>16 numbers, concatenated with 3 other heads"]
```

Each layer has its own bias table of shape (4 heads, 50 relations) ([`transformer.py#L67`](../../src/transformer.py#L67), [`#L71`](../../src/transformer.py#L71)). Heads 0 and 2 start with +1 on ally relations and −1 on enemy relations. Heads 1 and 3 start the other way round ([`transformer.py#L67`](../../src/transformer.py#L67), `TEAM_BIAS` = 1.0 at [`#L33`](../../src/transformer.py#L33)). Self-attention uses the same-team, same-role relations, so all 50 relations act here, unlike in M6-P.

### Pooling and readout

There is no summary token and no mean pooling. After the last block, each slot's state goes through a final LayerNorm and a dot product with `w`, giving one number `u_i` per slot ([`transformer.py#L112`](../../src/transformer.py#L112)). The draft effect is the blue slots' sum minus the red slots' sum ([`transformer.py#L117`](../../src/transformer.py#L117)). This signed sum is the pooling, and it is what makes the antisymmetry exact. The readout `w` starts at zero, so an untrained network outputs `f = 0` ([`tests/test_m6.py#L44`](../../tests/test_m6.py#L44)).

### Where it plugs into K4T

```mermaid
flowchart LR
  e["E, engine draft part"]
  p50["P̄₅₀"]
  p32["P̄₃₂"]
  p128["P̄₁₂₈"]
  w1["P̄W1"]
  w03["P̄W03"]
  s3["S̄₃, three M6-S seeds<br/>THIS DOCUMENT"]
  z["K4T log-odds<br/>α + c + Σ weight × component<br/>c = 0.00057"]
  e -->|"0.320"| z
  p50 -->|"−0.165"| z
  p32 -->|"−0.058"| z
  p128 -->|"0.365"| z
  w1 -->|"0.098"| z
  w03 -->|"0.069"| z
  s3 -->|"0.358"| z
```

The edge labels are K4T's whole-fold weights ([`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json), `weights_whole_fold` and `constant_whole_fold`, and [M6 E11](../research/Q1.4_M6.md#e11-why-attention-adds-more-after-k4-e33)). All seven weights are refitted jointly, so the six K4 weights differ from K4's own. A future reranker would therefore need a new export of the pair tables with these weights plus the three attention networks ([M6 E13](../research/Q1.4_M6.md#e13-the-two-preserved-architectures)). The stacking rules are in [06-ensembles-and-stacking.md](06-ensembles-and-stacking.md).

## Mathematics

**Tokens** are those of M6-P ([04](04-neural-pair-networks.md#mathematics)):

```math
x^{(0)}_i = E^{\mathrm{champ}}_{c_i} + E^{\mathrm{role}}_{r_i} + E^{\mathrm{rc}}_{K r_i + c_i} + E^{\mathrm{pc}}_{K t + c_i}
```

**Attention in layer** `ℓ`, head `h` ([`transformer.py#L106-L110`](../../src/transformer.py#L106-L110)):

```math
\big[\,Q \;\; K \;\; V\,\big] = \mathrm{LN}_1\big(X^{(\ell)}\big)\, W^{(\ell)}_{qkv}
```

```math
a^{(h)}_{ij} = \mathrm{softmax}_j\!\left( \frac{q^{(h)}_i \cdot k^{(h)}_j}{\sqrt{d_h}} + B^{(\ell)}_{h,\,\mathrm{rel}(i,j)} \right), \qquad o^{(h)}_i = \sum_{j=0}^{9} a^{(h)}_{ij} \, v^{(h)}_j
```

```math
\tilde{X} = X^{(\ell)} + \big[\, o^{(1)} \cdots o^{(H)} \,\big] W^{(\ell)}_{\mathrm{merge}}
```

**Feed-forward** ([`transformer.py#L111`](../../src/transformer.py#L111), GELU at [`#L93-L94`](../../src/transformer.py#L93-L94)):

```math
X^{(\ell+1)} = \tilde{X} + \mathrm{GELU}\big( \mathrm{LN}_2(\tilde{X})\, W^{(\ell)}_{\mathrm{up}} + b^{(\ell)}_{\mathrm{up}} \big)\, W^{(\ell)}_{\mathrm{down}}
```

```math
\mathrm{GELU}(z) = \tfrac{1}{2} z \Big( 1 + \tanh\big( \sqrt{2/\pi}\,( z + 0.044715\, z^3 ) \big) \Big)
```

**Readout, draft effect and forecast:**

```math
u_i = w^{\top} \mathrm{LN}_f\big(x^{(L)}_i\big), \qquad f(d) = \sum_{i=0}^{9} s_i \, u_i
```

```math
\text{M6-S: } P = \sigma\big(\alpha_{\mathrm{server}} + f(d)\big), \qquad \text{M6-R: } P = \sigma\big(z_{\mathrm{engine}}(d) + f(d)\big)
```

**Antisymmetry by construction.** Let `π` swap the teams. The tokens carry no team marker, and `rel(π i, π j) = rel(i, j)`. Attention with relation biases is equivariant to any permutation that preserves every relation, and the feed-forward and readout act on each slot alone. So `u_{π i}(π d) = u_i(d)`, while `s_{π i} = −s_i`, and

```math
f(\pi d) = -f(d)
```

in one forward pass ([`tests/test_m6.py#L35`](../../tests/test_m6.py#L35)). The usual alternative, `h(blue, red) − h(red, blue)`, needs two passes ([D-159](../ROADMAP.md#12-decision-log)).

**Why it cannot become tables.** Take three picks and an alternative for each, score all eight combinations and add them with alternating signs. Any sum of strengths and pair terms gives exactly zero. Attention does not, because the softmax normalizes over all ten slots and the GELU is nonlinear, so `u_i` depends on every champion jointly ([M6 §2](../research/Q1.4_M6.md#2-the-intuition), [`tests/test_m6.py#L64`](../../tests/test_m6.py#L64)). An exact table would need one entry per complete draft, 173¹⁰ per patch before any constraint. A pair projection of `S̄₃` leaves a remainder that validation games still value. Its multiplier is 0.143 [0.080, 0.205], and it is worth 0.007 [−0.001, 0.015] × 10⁻³ ([M6 B11](../research/Q1.4_M6.md#b11-effects-beyond-pairs)). That remainder holds three-way effects and pair effects that vary by patch, and the test cannot separate them (**Speculative** as to its nature).

| Symbol | Meaning | Shape or value |
|---|---|---|
| `X^(ℓ)` | Token states entering layer `ℓ` | 10 × `D` |
| `D` | Model width, `Spec.dim` | 64 |
| `H` | Heads per layer, `Spec.heads` | 4 |
| `d_h` | Head width, `D / H` ([`transformer.py#L103`](../../src/transformer.py#L103)) | 16 |
| `L` | Layers, `Spec.layers` | 2 |
| `F` | Feed-forward width, `Spec.ffn` | 128 |
| `LN_1`, `LN_2` | Per-layer LayerNorms, `norm1`/`shift1` and `norm2`/`shift2` | 64 + 64 each |
| `LN_f` | Final LayerNorm, `norm`/`shift` | 64 + 64 |
| `W_qkv` | Query, key and value projection, `qkv` | 64 × 192 |
| `q_i^(h)`, `k_j^(h)`, `v_j^(h)` | Head `h`'s slices of Q, K, V | 16 each |
| `B^(ℓ)` | Relation bias, `bias` | 4 × 50 |
| `rel(i, j)` | `25 · [team_i ≠ team_j] + 5 r_i + r_j` ([`transformer.py#L32`](../../src/transformer.py#L32)) | 0 to 49 |
| `a_ij^(h)` | Attention weight from slot `i` to slot `j` | 0 to 1, sums to 1 over `j` |
| `W_merge` | Head merge, `merge` | 64 × 64 |
| `W_up`, `b_up` | Feed-forward expansion, `up` and `up_shift` | 64 × 128, 128 |
| `W_down` | Feed-forward contraction, `down` | 128 × 64 |
| `w` | Readout, starts at zero | 64 |
| `u_i` | Slot score | log-odds |
| `s_i` | +1 for blue slots, −1 for red | ±1 |
| `α_server` | Server baseline, M6-S's offset | per server |
| `z_engine(d)` | The engine's log-odds, M6-R's offset. Out-of-fold from five fold fits on training games, the engine's own on validation games ([D-168](../ROADMAP.md#12-decision-log)) | per game |
| `S̄₃` | Mean of the three M6-S seeds' effects | log-odds |

## Hyperparameters, shapes and parameter counts

### The network

| Setting | Value | Source |
|---|---|---|
| Model width `D` | 64 | [`transformer.py#L40`](../../src/transformer.py#L40) |
| Layers `L` | 2 | [`transformer.py#L41`](../../src/transformer.py#L41) |
| Heads `H` | 4, which must be even and divide `D` | [`transformer.py#L42`](../../src/transformer.py#L42), [`#L49-L50`](../../src/transformer.py#L49-L50) |
| Head width | 16 | `D / H`, [`transformer.py#L103`](../../src/transformer.py#L103) |
| Feed-forward width | 128 | [`transformer.py#L43`](../../src/transformer.py#L43) |
| Relations | 50 | [`transformer.py#L31`](../../src/transformer.py#L31) |
| LayerNorm `ε` | 10⁻⁵ | [`transformer.py#L33`](../../src/transformer.py#L33) |
| Initial relation lean | ±1.0 | [`transformer.py#L33`](../../src/transformer.py#L33), [`#L67`](../../src/transformer.py#L67) |
| Initialization | Tokens std 0.1, combination tables zero. `qkv` and `up` std `D^−½` = 0.125. `merge` std 0.0625. `down` std 0.044. Readout zero | [`transformer.py#L64-L76`](../../src/transformer.py#L64-L76) |
| Parameters | **189,008** | `transformer.size(transformer.init(Spec(), 1))`, run for this document. Also [`latency.json`](../../outputs/q1_4/m6/b/latency.json) and [M6 §3](../research/Q1.4_M6.md#3-the-networks) |
| Parameters of the pair network at the same width, for comparison | 145,088 | the same run, [04](04-neural-pair-networks.md#where-the-parameters-are-for-p) |
| Larger network tried in the search | `D` 128, 4 layers, 8 heads, feed-forward 256: 773,568 parameters | [`m6b.py#L80`](../../scripts/q1_4/m6b.py#L80), the same run, [M6 B3](../research/Q1.4_M6.md#b3-training-and-the-choice-of-settings) |

### Where the 189,008 parameters are

| Part | Tensors | Parameters |
|---|---|---|
| Token tables | `champion` 173 × 64, `role` 5 × 64, `role_champion` 865 × 64, `patch_champion` 865 × 64 | 122,112 |
| One encoder block | `qkv` 12,288, `bias` 200, `merge` 4,096, `up` 8,192, `up_shift` 128, `down` 8,192, four LayerNorm vectors 256 | 33,352 |
| Two blocks | | 66,704 |
| Final LayerNorm and readout | `norm`, `shift`, `readout`, 64 each | 192 |
| **Total** | | **189,008** |

The attention network has 43,920 more parameters than the pair network at the same width (145,088). Most of either network is token tables.

### Training settings

| Setting | M6-S, chosen (in K4T) | M6-R, chosen (retired) | Source |
|---|---|---|---|
| Offset | Server baseline | Five-fold out-of-fold engine log-odds | [`m6b.py#L80-L81`](../../scripts/q1_4/m6b.py#L80-L81), [M6 B2](../research/Q1.4_M6.md#b2-five-fold-offsets-for-m6-r) |
| Search | Step size {1, 3} × 10⁻³ × decay {0.3, 1, 3} at 4 epochs, then 2 and 8 epochs, then the larger network | Step size {0.3, 1} × 10⁻³ × decay {1, 3, 10} at 2 epochs, then 1 and 4 epochs | [`m6b.py#L77-L81`](../../scripts/q1_4/m6b.py#L77-L81) |
| Chosen step size | 10⁻³ | 3 × 10⁻⁴ | [`networks.json`](../../outputs/q1_4/m6/b/networks.json) `families.S.chosen`, [`residual.json`](../../outputs/q1_4/m6/b/residual.json) `families.R.chosen` |
| Chosen decay | 0.3 | 10 | the same |
| Chosen epochs | 4 | 4 | the same |
| Seeds | 1, 2, 3 | 1, 2, 3 | [`m6b.py#L53`](../../scripts/q1_4/m6b.py#L53), `S3` members in [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json) |
| Batch, precision | 4,096, bfloat16 | 4,096, bfloat16 | `batch_and_precision` in [`networks.json`](../../outputs/q1_4/m6/b/networks.json) and [`residual.json`](../../outputs/q1_4/m6/b/residual.json) |
| Steps | 7,824 on 8,013,207 games, warmup 391 then cosine | the same | [`m6_torch.py#L150-L152`](../../scripts/q1_4/m6_torch.py#L150-L152), fit records |
| Optimizer | AdamW, betas (0.9, 0.999), clip 1.0, no decay on norms, shifts and biases | the same | [`m6_torch.py#L30`](../../scripts/q1_4/m6_torch.py#L30), [`transformer.py#L79-L81`](../../src/transformer.py#L79-L81) |
| Training time per fit | about 130 s alone, 300 to 370 s on a shared GPU | the same | [M6 B14](../research/Q1.4_M6.md#b14-cost-memory-explainability-and-fit-with-the-engine) |

Settings were chosen on 500,000 held-out training games, never on validation games ([D-169](../ROADMAP.md#12-decision-log)). The M6-S choice sat at the grid's lower edge, and one step further in each direction lost by 0.39 and 0.26 × 10⁻³ on the development games ([D-172](../ROADMAP.md#12-decision-log), [M6 B13](../research/Q1.4_M6.md#b13-training-and-validation-curves)).

### Scoring cost

| Measured, numpy, one CPU thread | Median | Source |
|---|---|---|
| One M6-S network, one slot's 173 candidates | 8.87 ms (95th percentile 9.20) | [`latency.json`](../../outputs/q1_4/m6/b/latency.json) |
| One M6-S network, all ten slots | 125 ms | the same |
| K4T's three attention networks, one slot | about 27 ms, **inferred** as 3 × 8.9, not measured | [M6 E12](../research/Q1.4_M6.md#e12-how-much-the-forecasts-move-e4), [E13](../research/Q1.4_M6.md#e13-the-two-preserved-architectures) |
| K4 as tables, one slot | 0.039 ms at the 95th percentile | [`d/export.json`](../../outputs/q1_4/m6/d/export.json), [M6 D24](../research/Q1.4_M6.md#d24-the-export-d37) |
| The base attention network on the RTX 3060 GPU, one slot, float32 | 1.7 ms | [`bench.json`](../../outputs/q1_4/m6/bench.json) `scoring`, [M6 A7](../research/Q1.4_M6.md#a7-cost), checkpoint A |

The product gate is 5 ms for one slot's candidates on one CPU thread ([M6 B4](../research/Q1.4_M6.md#b4-selection-criteria-fixed-before-the-evaluation)). One attention network already fails it.

## Training vs inference

| | Training only | Ships to the engine |
|---|---|---|
| M6-S | Torch, AdamW state, the server offsets, three `.npz` parameter files and their stored validation effects in the git-ignored store `outputs/q1_4/m6/b/fits` | Nothing |
| M6-R | The five fold fits of the engine's configuration and their offsets | Nothing |
| K4T | The recipe [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json): 73 member names, their fingerprints, the whole-fold constant and seven weights | Nothing. K4T is not scheduled for a test look ([M6 E17](../research/Q1.4_M6.md#e17-what-remains-uncertain)) |
| Numpy reference | [`transformer.forward`](../../src/transformer.py#L97) runs an attention network without torch | Not used by `src/engine` |

A browser or engine version of K4T would need a network scorer beside the table lookups, 567,024 attention parameters (3 × 189,008), and a fresh export of the pair tables with K4T's weights. None of that exists (**Proposed** only as a backlog direction, [D-182](../ROADMAP.md#12-decision-log), [D-195](../ROADMAP.md#12-decision-log)).

## Results and status

Gains are in nats × 10⁻³ per game on the 1,146,704 validation games, with player-clustered 95% intervals. No test-fold outcome has been read.

### Experimental results from checkpoints A and B

| Model | Result | Source |
|---|---|---|
| M6-S pilot, 2M games, first schedule (8 epochs, decay 0.1) | −12.89 [−13.21, −12.56] against the engine. It memorized its games | [M6 A3](../research/Q1.4_M6.md#a3-the-first-round-every-network-memorizes) |
| M6-R pilot, 2M games, first schedule | −7.42 [−7.66, −7.19] against the engine | [M6 A3](../research/Q1.4_M6.md#a3-the-first-round-every-network-memorizes) |
| Follow-up at 2M games: attention S4 against neural pairs SP4, each calibrated | −0.73 [−0.86, −0.59]. Pairs lead | [M6 A5](../research/Q1.4_M6.md#a5-the-follow-up-attention-against-pairs) |
| M6-S at full scale, mean over three seeds | −0.552 [−0.670, −0.434] against the engine | [M6 B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine) |
| M6-S three-seed average `S̄₃`, alone | +0.147 [0.026, 0.267] against the engine | [M6 B7](../research/Q1.4_M6.md#b7-summary) |
| M6-R at full scale | −0.001 [−0.003, 0.001]. Its effect is about 0.0005 log-odds and its seeds are uncorrelated | [M6 B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine), [B12](../research/Q1.4_M6.md#b12-the-residual-and-its-five-fold-offsets) |
| Larger M6-S (773,568 parameters), development games | 8.144 against the base's 11.151. Under-trained at these settings, not overfit | [M6 B13](../research/Q1.4_M6.md#b13-training-and-validation-curves), [B8](../research/Q1.4_M6.md#b8-what-was-built-and-run) |

### The benchmark component at checkpoint E

| Model | Result | Source |
|---|---|---|
| `S̄₃` added to K4 (K4 to K4T) | **0.121 [0.092, 0.149]**, Holm-adjusted p below 10⁻¹⁶ | [M6 E10](../research/Q1.4_M6.md#e10-what-attention-adds-after-k4-e31-e32) |
| `S̄₃` added to checkpoint C's candidate | 0.107 [0.080, 0.133] | the same |
| K4T against the engine | 0.784 [0.712, 0.857], log loss 0.680553 | [M6 E9](../research/Q1.4_M6.md#e9-the-four-models), [`benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json) |
| Forecasts that change winner when `S̄₃` joins K4 | 2.93% of games, new model right on 50.7% of them | [M6 E12](../research/Q1.4_M6.md#e12-how-much-the-forecasts-move-e4) |
| Change in win probability | mean 0.59 points, 99th percentile 2.15, maximum 14.8 | the same |

- **Established.** No attention network replaces the engine. M6-S loses per seed and fails the 5 ms gate. M6-R learns nothing on the best offsets the project can build ([B7](../research/Q1.4_M6.md#b7-summary), [D-173](../ROADMAP.md#12-decision-log)).
- **Established.** At full scale, the attention average trails the neural pair average by 0.104 [0.018, 0.190] ([B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine)).
- **Established.** Attention carries information the pair models lack. It adds 0.121 to K4, more than to checkpoint C's candidate, so K4 absorbs none of its value ([E11](../research/Q1.4_M6.md#e11-why-attention-adds-more-after-k4-e33)).
- **Established.** The lower bound 0.092 is below `δ` = 0.1, so attention research gets no priority by the rule fixed at checkpoint C ([E10](../research/Q1.4_M6.md#e10-what-attention-adds-after-k4-e31-e32)).
- **Hypothesis.** Attention and the width-64 pair networks share part of their error through their shared width, embeddings and recipe, and the stack cancels it against width 128. Refuted if attention's addition to `E + P̄₁₂₈` is no larger than its addition to checkpoint C's candidate. Not run ([E11](../research/Q1.4_M6.md#e11-why-attention-adds-more-after-k4-e33)).
- **Speculative.** More attention seeds would raise `S̄₃`'s value, as more seeds raised the pair average's ([E17](../research/Q1.4_M6.md#e17-what-remains-uncertain)).
- **Speculative.** A reranker would rarely change a recommendation. The forecast changes above are on complete drafts, and the networks define no value for a partial draft ([E12](../research/Q1.4_M6.md#e12-how-much-the-forecasts-move-e4)).
- **Decided.** K4 is the production candidate and K4T the predictive benchmark ([D-194](../ROADMAP.md#12-decision-log), [D-196](../ROADMAP.md#12-decision-log)). The ML investigation is closed ([D-195](../ROADMAP.md#12-decision-log)).

## Tradeoffs and alternatives

| Choice | Alternative | What settled it |
|---|---|---|
| Relation bias over 50 team-and-role relations | Position or team embeddings | Team embeddings would break antisymmetry. Roles already sit in the tokens ([D-159](../ROADMAP.md#12-decision-log)) |
| Antisymmetry in one pass | `h(blue, red) − h(red, blue)`, two passes | Half the cost, exact by construction ([D-159](../ROADMAP.md#12-decision-log)) |
| Two layers, 4 heads, width 64 | Larger networks | The noise budget, about `p / 2n` nats on new games, argues against size. The larger network lost by 3.0 on development games ([D-159](../ROADMAP.md#12-decision-log), [B8](../research/Q1.4_M6.md#b8-what-was-built-and-run)) |
| Attention written out | Torch's fused attention kernel | The fused kernel took 62% of a step on ten tokens. Writing it out raised training from 113,000 to 255,000 games per second ([M6 A2](../research/Q1.4_M6.md#a2-what-was-built), [`m6_torch.py#L122`](../../scripts/q1_4/m6_torch.py#L122)) |
| Residual on the engine (M6-R) | Standalone on the baseline (M6-S) | M6-R was the original priority. It learned nothing at full scale and was retired ([D-160](../ROADMAP.md#12-decision-log), [D-168](../ROADMAP.md#12-decision-log), [D-173](../ROADMAP.md#12-decision-log)) |
| Keep attention as a benchmark | Ship K4T | K4T fails the 5 ms gate and loses exact explanations for 0.121 ([D-166](../ROADMAP.md#12-decision-log), [D-196](../ROADMAP.md#12-decision-log)) |
| Defer joint pair and attention training | Train one model with both | A joint model is one estimator and may lose the averaging gain ([D-182](../ROADMAP.md#12-decision-log), [M6 B16](../research/Q1.4_M6.md#b16-joint-pair-and-attention-training)) |

## Read the code and the evidence

1. [`src/transformer.py`](../../src/transformer.py). The docstring, then [`init`](../../src/transformer.py#L54) (the attention branch at [lines 66 to 73](../../src/transformer.py#L66-L73)) and [`forward`](../../src/transformer.py#L97), whose attention branch is [lines 102 to 112](../../src/transformer.py#L102-L112).
2. [`scripts/q1_4/m6_torch.py`](../../scripts/q1_4/m6_torch.py). [`Network.__call__`](../../scripts/q1_4/m6_torch.py#L107), the written-out attention at [line 123](../../scripts/q1_4/m6_torch.py#L123), then [`fit`](../../scripts/q1_4/m6_torch.py#L190).
3. [`scripts/q1_4/m6b.py#L77`](../../scripts/q1_4/m6b.py#L77). `GRID` and `FAMILIES` hold the searches for M6-S and M6-R.
4. [`scripts/q1_4/m6e.py#L40`](../../scripts/q1_4/m6e.py#L40). `MODELS`, the four stacks of checkpoint E, and [`members`](../../scripts/q1_4/m6e.py#L62), where `S3` comes from.
5. Tests: [`tests/test_m6.py`](../../tests/test_m6.py) (antisymmetry, zero start, three-way effects present for attention), [`tests/m6_torch_cases.py`](../../tests/m6_torch_cases.py) (agreement with numpy, the planted three-champion effect at [line 128](../../tests/m6_torch_cases.py#L128)), [`tests/test_m6e.py`](../../tests/test_m6e.py).
6. Records: [`outputs/q1_4/m6/report.md`](../../outputs/q1_4/m6/report.md) (checkpoint A), [`outputs/q1_4/m6/b/networks.json`](../../outputs/q1_4/m6/b/networks.json), [`outputs/q1_4/m6/b/latency.json`](../../outputs/q1_4/m6/b/latency.json), [`outputs/q1_4/m6/b/report.md`](../../outputs/q1_4/m6/b/report.md), [`outputs/q1_4/m6/e/report.md`](../../outputs/q1_4/m6/e/report.md), [`outputs/q1_4/m6/e/benchmark.json`](../../outputs/q1_4/m6/e/benchmark.json).
7. Research: [M6 §3](../research/Q1.4_M6.md#3-the-networks), [A5](../research/Q1.4_M6.md#a5-the-follow-up-attention-against-pairs), [B3](../research/Q1.4_M6.md#b3-training-and-the-choice-of-settings), [B9](../research/Q1.4_M6.md#b9-single-networks-against-the-engine), [B11](../research/Q1.4_M6.md#b11-effects-beyond-pairs), [E2](../research/Q1.4_M6.md#e2-the-intuition), [E10](../research/Q1.4_M6.md#e10-what-attention-adds-after-k4-e31-e32), [E13](../research/Q1.4_M6.md#e13-the-two-preserved-architectures).
8. Decisions: [D-158, D-159, D-160, D-166, D-168, D-169, D-172, D-173, D-182, D-194, D-195, D-196](../ROADMAP.md#12-decision-log).

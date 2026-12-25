# M6 checkpoint D: records

*Rendered by `python -m scripts.q1_4.m6d --stage report` from the records in this folder. Log-loss differences in nats x 10^-3, positive when the second model is better, with player-clustered 95% intervals. Validation fold only; every forecast's constant and weights are cross-fitted between the validation halves (§C3).*

**Exploratory reading, not checkpoint D's evaluation.** exploratory: the fits stage stopped at 16 of 50 new fits (memory watchdog, 13:05); M6-P has seeds 1 to 20 only and P128 one seed, so P128 is left out. Not D3's evaluation: no selection, no export, no hypothesis verdict counts.

## Stages

| stage | seconds | peak commit MB | GPU meter total s | failed checks |
|---|---|---|---|---|
| evaluate | 322.0 | 877 |  | none |

![seed curve](figures/seed_curve.png)

![configurations](figures/configurations.png)

## D3.1 The seed curve through 20

Subsets drawn by default_rng(0x4d36d) from seeds 1 to 20.

| seeds | subsets | alone, mean | alone, SD | blend, mean | blend, SD | blend, nested, log loss | blend, nested, thin quarter |
|---|---|---|---|---|---|---|---|
| 1 | 20 | -0.147 [-0.246, -0.048] | 0.035 | 0.451 [0.404, 0.498] | 0.018 | 0.680875 | 1.024 [0.890, 1.158] |
| 2 | 20 | 0.140 [0.039, 0.240] | 0.024 | 0.529 [0.474, 0.584] | 0.014 | 0.680801 | 1.187 [1.042, 1.332] |
| 3 | 20 | 0.239 [0.139, 0.340] | 0.014 | 0.563 [0.504, 0.621] | 0.009 | 0.680769 | 1.246 [1.096, 1.396] |
| 5 | 20 | 0.312 [0.211, 0.413] | 0.012 | 0.587 [0.526, 0.648] | 0.008 | 0.680739 | 1.289 [1.135, 1.443] |
| 10 | 20 | 0.375 [0.273, 0.476] | 0.008 | 0.612 [0.548, 0.675] | 0.005 | 0.680723 | 1.294 [1.137, 1.451] |
| 15 | 20 | 0.396 [0.295, 0.497] | 0.004 | 0.620 [0.556, 0.685] | 0.003 | 0.680715 | 1.306 [1.148, 1.464] |
| 20 | 1 | 0.406 [0.305, 0.507] |  | 0.625 [0.560, 0.689] |  | 0.680713 | 1.309 [1.151, 1.467] |

| form | G_inf | b | left after 20 (b/20) | fit RMS |
|---|---|---|---|---|
| alone | 0.433 | 0.582 | 0.029 | 0.002 |
| blend | 0.628 | 0.183 | 0.009 | 0.005 |

## D3.2 Configurations at matched size

M6-P's row uses its seeds 1 to 5. G_inf and b are fitted to the means over every subset of the five seeds.

| configuration | form | single seed, mean | single seed, SD | five-seed average | five-seed minus M6-P's | G_inf | b | thin quarter, five-seed | gates |
|---|---|---|---|---|---|---|---|---|---|
| M6-P (width 64, decay 0.3) | alone | -0.126 | 0.015 | 0.331 [0.227, 0.435] |  | 0.442 | 0.569 | 1.133 [0.879, 1.388] | pass |
| M6-P (width 64, decay 0.3) | blend | 0.460 | 0.006 | 0.599 [0.536, 0.662] |  | 0.629 | 0.170 | 1.289 [1.135, 1.443] | pass |
| width 32 | alone | -0.511 | 0.028 | -0.032 [-0.144, 0.080] | -0.362 [-0.423, -0.301] | 0.086 | 0.598 | 0.655 [0.389, 0.920] | pass |
| width 32 | blend | 0.370 | 0.014 | 0.473 [0.417, 0.529] | -0.126 [-0.160, -0.092] | 0.495 | 0.127 | 1.021 [0.887, 1.154] | pass |
| decay 0.1 | alone | -0.283 | 0.022 | 0.349 [0.246, 0.452] | 0.018 [-0.027, 0.064] | 0.502 | 0.788 | 1.102 [0.850, 1.354] | pass |
| decay 0.1 | blend | 0.419 | 0.014 | 0.600 [0.537, 0.663] | 0.001 [-0.027, 0.029] | 0.636 | 0.221 | 1.259 [1.104, 1.415] | pass |
| decay 0.03 | alone | -0.382 | 0.049 | 0.316 [0.213, 0.419] | -0.015 [-0.063, 0.034] | 0.485 | 0.870 | 1.065 [0.812, 1.317] | pass |
| decay 0.03 | blend | 0.393 | 0.017 | 0.581 [0.518, 0.643] | -0.018 [-0.048, 0.012] | 0.617 | 0.229 | 1.230 [1.076, 1.384] | pass |

| form | ranking by single seed | by five-seed average | by G_inf |
|---|---|---|---|
| alone | P, W1, W03, P32 | W1, P, W03, P32 | W1, W03, P, P32 |
| blend | P, W1, W03, P32 | W1, P, W03, P32 | W1, P, W03, P32 |

### Prediction diversity

Correlation (lower triangle) and RMS difference x 10^3 (upper triangle) of the configurations' five-seed average effects; the diagonal is the mean correlation between single seeds of the configuration.

|  | P | P32 | W1 | W03 |
|---|---|---|---|---|
| P | 0.9532 | 72.335 | 53.975 | 57.682 |
| P32 | 0.9774 | 0.9493 | 80.502 | 82.264 |
| W1 | 0.9876 | 0.9731 | 0.9353 | 58.361 |
| W03 | 0.9859 | 0.9720 | 0.9856 | 0.9283 |

## D3.3 Heterogeneous against homogeneous

| ensemble | members | alone | blend | blend, log loss | blend, thin quarter | ambiguity, RMS member distance from the mean x 10^3 |
|---|---|---|---|---|---|---|
| Mix20 | 20 | 0.425 [0.324, 0.525] | 0.629 [0.564, 0.694] | 0.680708 | 1.329 [1.170, 1.488] | 85.837 |
| P20 | 20 | 0.406 [0.305, 0.507] | 0.625 [0.560, 0.689] | 0.680713 | 1.309 [1.151, 1.467] | 73.066 |

| comparison | alone | blend |
|---|---|---|
| Mix20 against P20 | 0.019 [-0.004, 0.041] | 0.005 [-0.010, 0.019] |

## D3.4 Incremental value over checkpoint C's candidate

Each row adds one five-member average with its own cross-fitted weight to C's candidate.

| added | gain over C's candidate | minus the control's | Holm-adjusted p, one-sided | diversity adds more than seeds |
|---|---|---|---|---|
| P32 | -0.000 [-0.001, 0.000] |  |  |  |
| W1 | 0.011 [0.002, 0.020] |  |  |  |
| W03 | 0.005 [-0.004, 0.013] |  |  |  |

## D3.5 and D3.6 Candidates for export

C's candidate, the reference: log loss 0.680713.

|  | candidate | fits | weights | log loss | improvement over C's | Holm p | halves | engine adds | gates | RMS log-odds from C's x 10^3 | against B's full ensemble | against C's candidate + B's attention | qualifies |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | M6-P seeds 1 to 20 | 20 | 2 | 0.680713 | 0.000 [0.000, 0.000] | 1 | 0.000 / 0.000 | 0.219 [0.180, 0.257] | pass | 0.00 | -0.085 [-0.117, -0.053] | -0.107 [-0.133, -0.080] | no |
| K2 | Mix20 | 20 | 2 | 0.680708 | 0.005 [-0.010, 0.019] | 0.523 | 0.014 / -0.005 | 0.205 [0.167, 0.242] | pass | 15.79 | -0.081 [-0.111, -0.050] | -0.102 [-0.129, -0.075] | no |
| K3 | every fit, 35 members | 35 | 2 | 0.680704 | 0.009 [0.001, 0.017] | 0.0408 | 0.016 / 0.003 | 0.200 [0.163, 0.237] | pass | 8.69 | -0.076 [-0.107, -0.045] | -0.097 [-0.123, -0.071] | no |
| K4 | stacked: 3 configuration averages | 35 | 5 | 0.680701 | 0.012 [0.001, 0.024] | 0.0513 | 0.022 / 0.003 | 0.190 [0.154, 0.226] | pass | 12.51 | -0.073 [-0.107, -0.039] | -0.094 [-0.123, -0.066] | no |

**No selection** (exploratory). D3.6's rule applied as a description would choose none.

- K1 weights on the whole fold, engine first: 0.387; 0.608
- K2 weights on the whole fold, engine first: 0.378; 0.620
- K3 weights on the whole fold, engine first: 0.375; 0.623
- K4 weights on the whole fold, engine first: 0.368; 0.300; -0.005; 0.184; 0.141

## Hypotheses

| hypothesis | evidence | verdict |
|---|---|---|
| H-D2 ensembles prefer weaker decay | {"best single seed": "P", "weaker decays beating 0.3 at five seeds": [], "0.3 beats both at five seeds": false} | inconclusive |
| H-D3 diversity adds more than seeds | {"supported for": []} | not tested: no seeds 21 to 25 |


# M6 checkpoint D: records

*Rendered by `python -m scripts.q1_4.m6d --stage report` from the records in this folder. Log-loss differences in nats x 10^-3, positive when the second model is better, with player-clustered 95% intervals. Validation fold only; every forecast's constant and weights are cross-fitted between the validation halves (§C3).*

## Stages

| stage | seconds | peak commit MB | GPU meter total s | failed checks |
|---|---|---|---|---|
| fits | 3684.1 | 3426 | 4973.3 | none |
| evaluate | 473.6 | 941 |  | none |
| export | 52.6 | 1426 |  | none |

## Fits

| name | configuration | seeds | training seconds in the stage's last run |
|---|---|---|---|
| P32 | width 32 | 101 to 105 | 0 |
| W1 | decay 0.1 | 301 to 305 | 0 |
| W03 | decay 0.03 | 401 to 405 | 0 |
| P128 | width 128 | 201 to 205 | 867 |
| P | M6-P (width 64, decay 0.3) | 1 to 50 | 2807 |

M6-P seeds 1 to 20 are checkpoint C's fits, reused by fingerprint (20 copied, none retrained). The last run trained 34 fits in 3674 s; fits stored by an earlier, interrupted run count 0 here and their seconds are in logs/fits.log.

![seed curve](figures/seed_curve.png)

![configurations](figures/configurations.png)

## D3.1 The seed curve through 50

Subsets drawn by default_rng(0x4d36d) from seeds 1 to 50.

| seeds | subsets | alone, mean | alone, SD | blend, mean | blend, SD | blend, nested, log loss | blend, nested, thin quarter |
|---|---|---|---|---|---|---|---|
| 1 | 50 | -0.154 [-0.253, -0.056] | 0.035 | 0.448 [0.401, 0.494] | 0.017 | 0.680875 | 1.024 [0.890, 1.158] |
| 2 | 20 | 0.141 [0.041, 0.241] | 0.025 | 0.529 [0.475, 0.584] | 0.015 | 0.680801 | 1.187 [1.042, 1.332] |
| 3 | 20 | 0.228 [0.128, 0.328] | 0.020 | 0.556 [0.498, 0.613] | 0.012 | 0.680769 | 1.246 [1.096, 1.396] |
| 5 | 20 | 0.306 [0.206, 0.407] | 0.012 | 0.582 [0.522, 0.643] | 0.008 | 0.680739 | 1.289 [1.135, 1.443] |
| 10 | 20 | 0.371 [0.270, 0.471] | 0.010 | 0.608 [0.545, 0.671] | 0.007 | 0.680723 | 1.294 [1.137, 1.451] |
| 15 | 20 | 0.388 [0.287, 0.489] | 0.005 | 0.615 [0.551, 0.678] | 0.003 | 0.680715 | 1.306 [1.148, 1.464] |
| 20 | 20 | 0.400 [0.300, 0.501] | 0.008 | 0.620 [0.556, 0.684] | 0.005 | 0.680713 | 1.309 [1.151, 1.467] |
| 30 | 20 | 0.411 [0.311, 0.512] | 0.003 | 0.625 [0.560, 0.690] | 0.002 | 0.680709 | 1.317 [1.159, 1.476] |
| 40 | 20 | 0.417 [0.316, 0.517] | 0.002 | 0.627 [0.562, 0.692] | 0.001 | 0.680709 | 1.318 [1.160, 1.477] |
| 50 | 1 | 0.419 [0.318, 0.520] |  | 0.628 [0.563, 0.693] |  | 0.680710 | 1.319 [1.160, 1.477] |

| form | G_inf | b | left after 50 (b/50) | fit RMS |
|---|---|---|---|---|
| alone | 0.429 | 0.584 | 0.012 | 0.003 |
| blend | 0.627 | 0.186 | 0.004 | 0.005 |

### Checkpoint C's fitted curve as a forecast

| form | seeds | C's curve | measured | measured minus forecast |
|---|---|---|---|---|
| alone | 30 | 0.413 | 0.411 | -0.002 |
| alone | 40 | 0.418 | 0.417 | -0.001 |
| alone | 50 | 0.421 | 0.419 | -0.002 |
| blend | 30 | 0.622 | 0.625 | 0.003 |
| blend | 40 | 0.624 | 0.627 | 0.003 |
| blend | 50 | 0.625 | 0.628 | 0.003 |

| form | 50 minus 20 seeds, nested, measured | C's forecast b(1/20 - 1/50) |
|---|---|---|
| alone | 0.013 [0.002, 0.024] | 0.018 |
| blend | 0.003 [-0.004, 0.011] | 0.006 |

## D3.2 Configurations at matched size

M6-P's row uses its seeds 1 to 5. G_inf and b are fitted to the means over every subset of the five seeds.

| configuration | form | single seed, mean | single seed, SD | five-seed average | five-seed minus M6-P's | G_inf | b | thin quarter, five-seed | gates |
|---|---|---|---|---|---|---|---|---|---|
| M6-P (width 64, decay 0.3) | alone | -0.126 | 0.015 | 0.331 [0.227, 0.435] |  | 0.442 | 0.569 | 1.133 [0.879, 1.388] | pass |
| M6-P (width 64, decay 0.3) | blend | 0.460 | 0.006 | 0.599 [0.536, 0.662] |  | 0.629 | 0.170 | 1.289 [1.135, 1.443] | pass |
| width 32 | alone | -0.511 | 0.028 | -0.032 [-0.144, 0.080] | -0.362 [-0.423, -0.301] | 0.086 | 0.598 | 0.655 [0.389, 0.920] | pass |
| width 32 | blend | 0.370 | 0.014 | 0.473 [0.417, 0.529] | -0.126 [-0.160, -0.092] | 0.495 | 0.127 | 1.021 [0.887, 1.154] | pass |
| width 128 | alone | -0.014 | 0.019 | 0.391 [0.287, 0.494] | 0.060 [0.011, 0.109] | 0.490 | 0.505 | 1.159 [0.906, 1.413] | pass |
| width 128 | blend | 0.494 | 0.011 | 0.627 [0.562, 0.692] | 0.028 [-0.003, 0.059] | 0.656 | 0.164 | 1.307 [1.148, 1.466] | pass |
| decay 0.1 | alone | -0.283 | 0.022 | 0.349 [0.246, 0.452] | 0.018 [-0.027, 0.064] | 0.502 | 0.788 | 1.102 [0.850, 1.354] | pass |
| decay 0.1 | blend | 0.419 | 0.014 | 0.600 [0.537, 0.663] | 0.001 [-0.027, 0.029] | 0.636 | 0.221 | 1.259 [1.104, 1.415] | pass |
| decay 0.03 | alone | -0.382 | 0.049 | 0.316 [0.213, 0.419] | -0.015 [-0.063, 0.034] | 0.485 | 0.870 | 1.065 [0.812, 1.317] | pass |
| decay 0.03 | blend | 0.393 | 0.017 | 0.581 [0.518, 0.643] | -0.018 [-0.048, 0.012] | 0.617 | 0.229 | 1.230 [1.076, 1.384] | pass |

| form | ranking by single seed | by five-seed average | by G_inf |
|---|---|---|---|
| alone | P128, P, W1, W03, P32 | P128, W1, P, W03, P32 | W1, P128, W03, P, P32 |
| blend | P128, P, W1, W03, P32 | P128, W1, P, W03, P32 | P128, W1, P, W03, P32 |

### Prediction diversity

Correlation (lower triangle) and RMS difference x 10^3 (upper triangle) of the configurations' five-seed average effects; the diagonal is the mean correlation between single seeds of the configuration.

|  | P | P32 | P128 | W1 | W03 |
|---|---|---|---|---|---|
| P | 0.9532 | 72.335 | 60.400 | 53.975 | 57.682 |
| P32 | 0.9774 | 0.9493 | 100.605 | 80.502 | 82.264 |
| P128 | 0.9853 | 0.9591 | 0.9587 | 61.148 | 64.400 |
| W1 | 0.9876 | 0.9731 | 0.9847 | 0.9353 | 58.361 |
| W03 | 0.9859 | 0.9720 | 0.9830 | 0.9856 | 0.9283 |

## D3.3 Heterogeneous against homogeneous

| ensemble | members | alone | blend | blend, log loss | blend, thin quarter | ambiguity, RMS member distance from the mean x 10^3 |
|---|---|---|---|---|---|---|
| Mix25 | 25 | 0.476 [0.377, 0.576] | 0.654 [0.588, 0.721] | 0.680683 | 1.371 [1.209, 1.534] | 85.548 |
| Mix50 | 50 | 0.459 [0.359, 0.559] | 0.646 [0.580, 0.712] | 0.680692 | 1.350 [1.189, 1.512] | 80.725 |
| P25 | 25 | 0.412 [0.311, 0.513] | 0.627 [0.562, 0.692] | 0.680711 | 1.315 [1.156, 1.473] | 73.470 |
| P50 | 50 | 0.419 [0.318, 0.520] | 0.628 [0.563, 0.693] | 0.680710 | 1.319 [1.160, 1.477] | 74.350 |

| comparison | alone | blend |
|---|---|---|
| Mix25 against P25 | 0.065 [0.045, 0.084] | 0.028 [0.015, 0.040] |
| Mix50 against P50 | 0.040 [0.030, 0.049] | 0.018 [0.012, 0.024] |

## D3.4 Incremental value over checkpoint C's candidate

Each row adds one five-member average with its own cross-fitted weight to C's candidate.

| added | gain over C's candidate | minus the control's | Holm-adjusted p, one-sided | diversity adds more than seeds |
|---|---|---|---|---|
| control: M6-P seeds 21 to 25 | 0.002 [-0.002, 0.006] |  |  |  |
| P32 | -0.000 [-0.001, 0.000] | -0.002 [-0.006, 0.002] | 0.803 | no |
| P128 | 0.030 [0.015, 0.045] | 0.028 [0.013, 0.043] | 0.000365 | yes |
| W1 | 0.011 [0.002, 0.020] | 0.009 [0.000, 0.019] | 0.074 | no |
| W03 | 0.005 [-0.004, 0.013] | 0.003 [-0.006, 0.012] | 0.528 | no |

## D3.5 and D3.6 Candidates for export

C's candidate, the reference: log loss 0.680713.

|  | candidate | fits | weights | log loss | improvement over C's | Holm p | halves | engine adds | gates | RMS log-odds from C's x 10^3 | against B's full ensemble | against C's candidate + B's attention | qualifies |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | M6-P seeds 1 to 50 | 50 | 2 | 0.680710 | 0.003 [-0.004, 0.011] | 0.178 | 0.008 / -0.001 | 0.209 [0.171, 0.246] | pass | 7.91 | -0.082 [-0.114, -0.050] | -0.103 [-0.130, -0.076] | no |
| K2 | Mix25 | 25 | 2 | 0.680683 | 0.030 [0.017, 0.043] | 1.56e-05 | 0.042 / 0.018 | 0.178 [0.143, 0.212] | pass | 14.23 | -0.056 [-0.088, -0.024] | -0.077 [-0.105, -0.049] | yes |
| K3 | every fit, 70 members | 70 | 2 | 0.680697 | 0.016 [0.008, 0.025] | 0.000116 | 0.024 / 0.009 | 0.192 [0.156, 0.228] | pass | 9.07 | -0.069 [-0.101, -0.037] | -0.090 [-0.117, -0.063] | no |
| K4 | stacked: 5 configuration averages | 70 | 6 | 0.680674 | 0.039 [0.021, 0.057] | 4e-05 | 0.055 / 0.023 | 0.168 [0.134, 0.202] | pass | 20.01 | -0.046 [-0.083, -0.010] | -0.068 [-0.100, -0.036] | yes |

**Selected:** K4 (stacked: 5 configuration averages), form blend

- K1 weights on the whole fold, engine first: 0.381; 0.614
- K2 weights on the whole fold, engine first: 0.357; 0.635
- K3 weights on the whole fold, engine first: 0.368; 0.626
- K4 weights on the whole fold, engine first: 0.349; -0.031; 0.115; 0.335; 0.124; 0.093

## Hypotheses

| hypothesis | evidence | verdict |
|---|---|---|
| H-D1 the curve follows C's fit, alone | measured 0.013 [0.002, 0.024], forecast 0.018 | not refuted |
| H-D1 the curve follows C's fit, blend | measured 0.003 [-0.004, 0.011], forecast 0.006 | not refuted |
| H-D2 ensembles prefer weaker decay | {"best single seed": "P", "weaker decays beating 0.3 at five seeds": [], "0.3 beats both at five seeds": false} | inconclusive |
| H-D3 diversity adds more than seeds | {"supported for": ["P128"]} | supported |


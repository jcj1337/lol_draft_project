# The blue-side offset and the engine's candidate model

Rendered by `python -m scripts.q1_4.m5_engine --report` from `results.json`. Log-odds are for blue. Intervals are player-clustered, 95%.

## 1. The offset

### Mean probabilities

| Model | Games | Blue wins | Baseline | With the draft | With the constant | Wins - baseline, points | Wins - forecast, points |
|---|---|---|---|---|---|---|---|
| shared | 1,146,704 | 50.254% | 50.284% | 49.888% | 50.254% | -0.030 [-0.123, +0.063] | +0.366 [+0.274, +0.458] |
| M5.2F, slope applied | 1,146,704 | 50.254% | 50.284% | 49.893% | 50.254% | -0.030 [-0.123, +0.063] | +0.361 [+0.269, +0.453] |
| LR3, slope applied | 1,146,704 | 50.254% | 50.284% | 49.891% | 50.254% | -0.030 [-0.123, +0.063] | +0.363 [+0.271, +0.455] |
| shared, training games | 8,013,207 | 50.283% | 50.283% | 49.892% |  | -0.000 | +0.391 |

### Average contribution to blue's log-odds and win probability

**shared**

| Part | Log-odds | Win probability, points | SD over games, log-odds | Training games | Half-fold fits A / B |
|---|---|---|---|---|---|
| Champion-role strengths | -0.0034 [-0.0038, -0.0030] | -0.086 [-0.096, -0.076] | 0.213 | -0.0032 | -0.0034 / -0.0034 |
| Allied synergies | +0.0004 [+0.0001, +0.0006] | +0.009 [+0.004, +0.014] | 0.114 | +0.0002 | +0.0003 / +0.0002 |
| Lane matchups | -0.0132 [-0.0135, -0.0130] | -0.328 [-0.335, -0.321] | 0.139 | -0.0133 | -0.0123 / -0.0123 |
| Cross-role enemy pairs | +0.0003 [+0.0001, +0.0006] | +0.009 [+0.002, +0.015] | 0.145 | +0.0005 | +0.0002 / +0.0002 |
| Total | -0.0159 [-0.0165, -0.0154] | -0.396 [-0.411, -0.382] | 0.312 | -0.0157 | -0.0152 / -0.0152 |

**M5.2F, slope applied**

| Part | Log-odds | Win probability, points | SD over games, log-odds | Training games | Half-fold fits A / B |
|---|---|---|---|---|---|
| Champion-role strengths | -0.0032 [-0.0035, -0.0028] | -0.080 [-0.089, -0.071] | 0.197 |  |  |
| Allied synergies | +0.0003 [+0.0001, +0.0006] | +0.009 [+0.003, +0.014] | 0.123 |  |  |
| Lane matchups | -0.0133 [-0.0136, -0.0130] | -0.330 [-0.337, -0.323] | 0.143 |  |  |
| Cross-role enemy pairs | +0.0004 [+0.0001, +0.0007] | +0.010 [+0.003, +0.017] | 0.152 |  |  |
| Total | -0.0157 [-0.0163, -0.0152] | -0.391 [-0.405, -0.377] | 0.310 |  |  |

**LR3, slope applied**

| Part | Log-odds | Win probability, points | SD over games, log-odds | Training games | Half-fold fits A / B |
|---|---|---|---|---|---|
| Champion-role strengths | -0.0032 [-0.0036, -0.0029] | -0.081 [-0.090, -0.072] | 0.203 |  |  |
| Allied synergies | +0.0001 [-0.0001, +0.0003] | +0.003 [-0.002, +0.008] | 0.108 |  |  |
| Lane matchups | -0.0130 [-0.0133, -0.0127] | -0.323 [-0.330, -0.316] | 0.142 |  |  |
| Cross-role enemy pairs | +0.0004 [+0.0001, +0.0006] | +0.009 [+0.002, +0.015] | 0.140 |  |  |
| Total | -0.0158 [-0.0164, -0.0152] | -0.393 [-0.407, -0.379] | 0.302 |  |  |

With a linear sigmoid the total would be -0.399 points.

### The offset, predicted and fitted (log-odds)

| Model | Fitted on outcomes | Undoes the average draft | Fitted - that (win rate against baseline) |
|---|---|---|---|
| shared | +0.0150 [+0.0112, +0.0188] | +0.0162 [+0.0157, +0.0168] | -0.0012 [-0.0050, +0.0026] |
| M5.2F, slope applied | +0.0148 [+0.0110, +0.0186] | +0.0160 [+0.0154, +0.0166] | -0.0012 [-0.0050, +0.0026] |
| LR3, slope applied | +0.0148 [+0.0111, +0.0186] | +0.0161 [+0.0155, +0.0166] | -0.0012 [-0.0050, +0.0026] |

Fitted on the 8,013,207 training games instead: +0.0160.

### Multiplier of each part, fitted together

| Part | Multiplier |
|---|---|
| constant | +0.016 [+0.012, +0.020] |
| Champion-role strengths | +0.966 [+0.948, +0.984] |
| Allied synergies | +1.072 [+1.039, +1.105] |
| Lane matchups | +1.067 [+1.040, +1.093] |
| Cross-role enemy pairs | +0.966 [+0.940, +0.992] |

### Enemy pairs: the teams' picks depending on each other, against side preferences

| Table | Average contribution, log-odds | Of it, from dependent picks |
|---|---|---|
| top lane | -0.0128 [-0.0129, -0.0126] | -0.0130 [-0.0132, -0.0129] |
| jungle lane | -0.0003 [-0.0004, -0.0002] | -0.0003 [-0.0004, -0.0002] |
| mid lane | +0.0001 [-0.0001, +0.0002] | +0.0001 [-0.0000, +0.0003] |
| adc lane | -0.0001 [-0.0002, -0.0000] | -0.0001 [-0.0002, -0.0000] |
| support lane | -0.0002 [-0.0003, -0.0001] | -0.0002 [-0.0003, -0.0001] |
| top vs enemy jungle | +0.0002 [+0.0001, +0.0002] | +0.0001 [-0.0000, +0.0002] |
| top vs enemy mid | -0.0000 [-0.0001, +0.0001] | -0.0000 [-0.0001, +0.0000] |
| top vs enemy adc | +0.0001 [+0.0000, +0.0001] | +0.0001 [+0.0000, +0.0001] |
| top vs enemy support | +0.0001 [+0.0001, +0.0002] | +0.0001 [+0.0001, +0.0002] |
| jungle vs enemy mid | +0.0001 [-0.0000, +0.0002] | +0.0001 [-0.0000, +0.0002] |
| jungle vs enemy adc | +0.0000 [-0.0001, +0.0001] | -0.0000 [-0.0001, +0.0001] |
| jungle vs enemy support | -0.0000 [-0.0001, +0.0001] | -0.0000 [-0.0001, +0.0001] |
| mid vs enemy adc | +0.0000 [-0.0000, +0.0001] | +0.0000 [-0.0000, +0.0001] |
| mid vs enemy support | -0.0000 [-0.0001, +0.0000] | -0.0000 [-0.0001, +0.0000] |
| adc vs enemy support | -0.0001 [-0.0002, +0.0000] | -0.0001 [-0.0002, +0.0000] |
| All enemy tables | -0.0129 [-0.0132, -0.0125] | -0.0133 [-0.0137, -0.0129] |

From side preferences: +0.0004 [+0.0004, +0.0005]. Strata are server and patch.

### Who gets the better lane matchup, from the picks alone (exploratory, added after the first run)

| Lane | Asymmetry of the pairings, 1 if none | Red's matchup is better | Blue's is better | Red's by over 0.1 log-odds | Blue's by over 0.1 |
|---|---|---|---|---|---|
| top | 4.51 | 55.98% | 44.02% | 14.19% | 8.71% |
| jungle | 1.11 | 50.18% | 49.82% | 2.60% | 2.52% |
| mid | 1.04 | 49.97% | 50.03% | 9.50% | 9.56% |
| adc | 1.02 | 50.06% | 49.94% | 0.34% | 0.32% |
| support | 1.04 | 50.13% | 49.87% | 2.72% | 2.67% |

| Top lane | Effect, log-odds | Red brings it into blue's | Blue brings it into red's | Games | Average contribution |
|---|---|---|---|---|---|
| Sylas into Malphite | +0.252 | 6.80% | 1.68% | 2,616 and 750 | -0.00041 |
| Malphite into Jayce | +0.145 | 9.65% | 4.37% | 3,597 and 1,378 | -0.00028 |
| Garen into Jax | +0.168 | 7.81% | 3.33% | 2,668 and 1,181 | -0.00022 |
| Dr. Mundo into Malphite | +0.253 | 3.84% | 1.24% | 1,478 and 555 | -0.00020 |
| Mordekaiser into Malphite | +0.198 | 5.07% | 1.93% | 1,948 and 862 | -0.00019 |
| Malphite into Tryndamere | +0.242 | 7.76% | 3.23% | 1,462 and 633 | -0.00018 |
| Jax into Yone | +0.137 | 5.39% | 2.92% | 2,804 and 1,385 | -0.00017 |
| Jax into Irelia | +0.206 | 5.42% | 2.05% | 1,356 and 555 | -0.00014 |
| Renekton into Ambessa | +0.117 | 8.92% | 3.80% | 2,120 and 769 | -0.00014 |
| Irelia into Jayce | +0.135 | 5.27% | 2.71% | 1,965 and 853 | -0.00013 |

A champion's average top-lane matchup by the side that plays it, log-odds for its own team, champions with at least 5,000 validation games on each side, the 12 with the largest gaps:

| Champion | Games | On blue | On red | Blue - red |
|---|---|---|---|---|
| Sylas | 13,944 | -0.048 | +0.041 | -0.090 |
| Malphite | 83,102 | -0.039 | +0.033 | -0.072 |
| Vayne | 17,379 | -0.037 | +0.029 | -0.066 |
| Irelia | 52,146 | -0.032 | +0.027 | -0.059 |
| Dr. Mundo | 38,290 | -0.030 | +0.028 | -0.058 |
| Jax | 69,647 | -0.022 | +0.022 | -0.044 |
| Illaoi | 31,244 | -0.023 | +0.020 | -0.043 |
| Gwen | 26,825 | -0.019 | +0.020 | -0.039 |
| Sion | 36,308 | -0.018 | +0.020 | -0.038 |
| Kayle | 25,640 | -0.019 | +0.017 | -0.035 |
| Tryndamere | 38,448 | -0.016 | +0.015 | -0.032 |
| Renekton | 65,300 | -0.016 | +0.015 | -0.031 |

| Strength by role, blue - red | Log-odds |
|---|---|
| top | -0.0014 [-0.0015, -0.0012] |
| jungle | -0.0006 [-0.0008, -0.0004] |
| mid | -0.0003 [-0.0004, -0.0001] |
| adc | -0.0004 [-0.0006, -0.0003] |
| support | -0.0007 [-0.0009, -0.0005] |

Average ally pair sum: blue +0.0001 [-0.0000, +0.0003], red -0.0002 [-0.0004, -0.0000].

Share of an omitted blue advantage that the draft part could have absorbed in training: Champion-role strengths 0.46%, Allied synergies 0.75%, Lane matchups 2.62%, Cross-role enemy pairs 0.98%, total 4.80%.

### By server

|  | Games | Blue wins | Baseline | Forecast | Average draft, log-odds | Offset fitted | Offset predicted | Left after the constant |
|---|---|---|---|---|---|---|---|---|
| BR1 | 49,622 | 49.803% | 49.834% | 49.588% | -0.0102 [-0.0130, -0.0075] | +0.0088 [-0.0090, +0.0265] | +0.0101 | -0.0062 |
| EUN1 | 87,074 | 49.382% | 49.619% | 49.219% | -0.0168 [-0.0188, -0.0147] | +0.0067 [-0.0069, +0.0203] | +0.0164 | -0.0083 |
| EUW1 | 227,633 | 49.576% | 49.508% | 49.141% | -0.0155 [-0.0168, -0.0142] | +0.0178 [+0.0092, +0.0264] | +0.0150 | +0.0028 |
| JP1 | 30,580 | 51.658% | 51.781% | 51.290% | -0.0184 [-0.0222, -0.0146] | +0.0151 [-0.0081, +0.0383] | +0.0201 | +0.0001 |
| KR | 277,480 | 50.841% | 50.878% | 50.310% | -0.0224 [-0.0236, -0.0212] | +0.0217 [+0.0142, +0.0293] | +0.0232 | +0.0067 |
| LA1 | 34,679 | 49.883% | 50.046% | 49.808% | -0.0097 [-0.0129, -0.0064] | +0.0031 [-0.0184, +0.0246] | +0.0097 | -0.0119 |
| LA2 | 26,499 | 49.949% | 49.903% | 49.769% | -0.0055 [-0.0093, -0.0018] | +0.0074 [-0.0176, +0.0323] | +0.0055 | -0.0076 |
| ME1 | 12 | 58.333% | 50.283% | 48.685% | -0.0644 [-0.2368, +0.1081] | +0.3979 [-0.7067, +1.5025] | +0.0654 | +0.3829 |
| NA1 | 135,949 | 49.714% | 49.716% | 49.409% | -0.0128 [-0.0145, -0.0111] | +0.0125 [+0.0012, +0.0237] | +0.0125 | -0.0025 |
| OC1 | 21,323 | 49.749% | 50.340% | 49.989% | -0.0141 [-0.0183, -0.0099] | -0.0098 [-0.0371, +0.0175] | +0.0144 | -0.0248 |
| RU | 6 | 33.333% | 50.283% | 47.313% | -0.1239 [-0.3663, +0.1186] | -0.5973 [-2.2008, +1.0061] | +0.1216 | -0.6123 |
| SG2 | 30,956 | 49.667% | 49.892% | 49.550% | -0.0141 [-0.0176, -0.0107] | +0.0048 [-0.0200, +0.0296] | +0.0140 | -0.0102 |
| TR1 | 44,805 | 50.302% | 50.138% | 49.781% | -0.0145 [-0.0175, -0.0115] | +0.0214 [+0.0024, +0.0403] | +0.0146 | +0.0064 |
| TW2 | 24,702 | 49.939% | 49.690% | 49.369% | -0.0135 [-0.0174, -0.0096] | +0.0234 [-0.0019, +0.0486] | +0.0132 | +0.0084 |
| VN2 | 155,384 | 51.384% | 51.404% | 51.044% | -0.0134 [-0.0150, -0.0118] | +0.0140 [+0.0037, +0.0243] | +0.0148 | -0.0010 |

Around one constant: chi-square 12.9 on 14 degrees of freedom, p = 0.538. Around each group's own prediction: chi-square 8.9 on 15 degrees of freedom, p = 0.883.

### By patch

|  | Games | Blue wins | Baseline | Forecast | Average draft, log-odds | Offset fitted | Offset predicted | Left after the constant |
|---|---|---|---|---|---|---|---|---|
| 16.19 | 326,188 | 50.192% | 50.237% | 49.865% | -0.0150 [-0.0160, -0.0139] | +0.0134 [+0.0064, +0.0204] | +0.0152 | -0.0016 |
| 16.20 | 331,615 | 50.370% | 50.257% | 49.887% | -0.0149 [-0.0160, -0.0138] | +0.0198 [+0.0128, +0.0267] | +0.0151 | +0.0048 |
| 16.21 | 271,115 | 50.306% | 50.289% | 49.860% | -0.0173 [-0.0185, -0.0161] | +0.0183 [+0.0106, +0.0259] | +0.0176 | +0.0033 |
| 16.22 | 187,454 | 50.098% | 50.369% | 49.924% | -0.0179 [-0.0193, -0.0165] | +0.0071 [-0.0022, +0.0164] | +0.0182 | -0.0079 |
| 16.23 | 30,332 | 50.158% | 50.509% | 50.151% | -0.0142 [-0.0178, -0.0106] | +0.0003 [-0.0228, +0.0234] | +0.0147 | -0.0147 |

Around one constant: chi-square 7.0 on 4 degrees of freedom, p = 0.134. Around each group's own prediction: chi-square 9.0 on 5 degrees of freedom, p = 0.109.

## 2. The candidate

Constants are cross-fitted between two halves of the validation games.

| Model | Log loss | Accuracy | Brier | AUC | Calibration slope | Calibration intercept |
|---|---|---|---|---|---|---|
| M5.2F, calibrated | 0.681444 | 56.078% | 0.244220 | 0.58579 | +1.003 [+0.991, +1.015] | +0.0148 [+0.0110, +0.0186] |
| M5.2F without R | 0.681359 | 56.067% | 0.244179 | 0.58610 | +1.000 [+0.988, +1.012] | +0.0150 [+0.0112, +0.0188] |
| M5.2F without R, with intercept | 0.681337 | 56.071% | 0.244168 | 0.58608 | +1.000 [+0.987, +1.012] | +0.0000 [-0.0038, +0.0038] |
| LR3, calibrated | 0.681962 | 55.953% | 0.244472 | 0.58397 | +1.003 [+0.991, +1.016] | +0.0149 [+0.0111, +0.0186] |
| M5.2F, slope and intercept | 0.681423 | 56.071% | 0.244210 | 0.58577 | +1.000 [+0.988, +1.012] | +0.0000 [-0.0038, +0.0038] |
| LR3, slope and intercept | 0.681939 | 55.960% | 0.244461 | 0.58395 | +1.000 [+0.988, +1.013] | +0.0000 [-0.0038, +0.0038] |
| M5.2F without R, slope and intercept | 0.681338 | 56.069% | 0.244168 | 0.58608 | +1.000 [+0.988, +1.012] | +0.0000 [-0.0038, +0.0038] |

### Reliability in 20 equal-count bins, win rate minus forecast in points

| Model | Mean | Largest | Bins above the forecast |
|---|---|---|---|
| M5.2F, calibrated | +0.361 | +0.70 | 19 |
| M5.2F without R | +0.366 | +0.65 | 20 |
| M5.2F without R, with intercept | +0.000 | +0.43 | 12 |
| LR3, calibrated | +0.363 | +0.82 | 20 |
| M5.2F, slope and intercept | +0.000 | -0.28 | 12 |
| LR3, slope and intercept | +0.000 | +0.47 | 10 |
| M5.2F without R, slope and intercept | +0.000 | +0.40 | 13 |

| Bin | Forecast | M5.2F, calibrated | M5.2F without R | M5.2F without R, with intercept | LR3, calibrated |
|---|---|---|---|---|---|
| 1 | 34.489% | +0.44 | +0.39 | +0.05 | +0.33 |
| 2 | 39.195% | +0.35 | +0.43 | +0.05 | +0.31 |
| 3 | 41.451% | +0.42 | +0.33 | -0.01 | +0.40 |
| 4 | 43.118% | +0.34 | +0.48 | +0.10 | +0.56 |
| 5 | 44.492% | +0.39 | +0.45 | +0.21 | +0.29 |
| 6 | 45.694% | +0.50 | +0.65 | +0.15 | +0.48 |
| 7 | 46.787% | +0.29 | +0.22 | -0.15 | +0.20 |
| 8 | 47.824% | +0.06 | +0.01 | -0.30 | +0.19 |
| 9 | 48.811% | +0.49 | +0.26 | -0.25 | +0.42 |
| 10 | 49.772% | +0.03 | +0.58 | +0.43 | +0.19 |
| 11 | 50.729% | +0.70 | +0.10 | -0.33 | +0.21 |
| 12 | 51.692% | -0.02 | +0.51 | +0.11 | +0.56 |
| 13 | 52.681% | +0.52 | +0.05 | -0.31 | +0.40 |
| 14 | 53.716% | +0.45 | +0.61 | +0.12 | +0.30 |
| 15 | 54.817% | +0.21 | +0.31 | +0.03 | +0.42 |
| 16 | 56.027% | +0.36 | +0.25 | -0.31 | +0.30 |
| 17 | 57.403% | +0.22 | +0.39 | +0.15 | +0.39 |
| 18 | 59.056% | +0.55 | +0.58 | +0.19 | +0.25 |
| 19 | 61.307% | +0.58 | +0.41 | +0.08 | +0.82 |
| 20 | 66.017% | +0.35 | +0.31 | -0.02 | +0.26 |

### The quarter of games with the least-played pairs (286,770 games)

| Model | Log loss | Accuracy | Brier | Calibration slope | Calibration intercept |
|---|---|---|---|---|---|
| M5.2F, calibrated | 0.679901 | 56.492% | 0.243471 | +0.999 [+0.976, +1.022] | +0.0123 [+0.0047, +0.0199] |
| M5.2F without R | 0.679794 | 56.462% | 0.243419 | +0.991 [+0.969, +1.014] | +0.0125 [+0.0049, +0.0200] |
| M5.2F without R, with intercept | 0.679785 | 56.463% | 0.243415 | +0.991 [+0.968, +1.014] | -0.0024 [-0.0100, +0.0052] |
| LR3, calibrated | 0.680863 | 56.222% | 0.243937 | +0.986 [+0.962, +1.009] | +0.0122 [+0.0046, +0.0197] |
| M5.2F, slope and intercept | 0.679891 | 56.465% | 0.243466 | +0.996 [+0.973, +1.019] | -0.0024 [-0.0100, +0.0052] |
| LR3, slope and intercept | 0.680855 | 56.206% | 0.243933 | +0.983 [+0.959, +1.006] | -0.0024 [-0.0100, +0.0051] |
| M5.2F without R, slope and intercept | 0.679785 | 56.461% | 0.243415 | +0.992 [+0.969, +1.014] | -0.0024 [-0.0100, +0.0052] |

### Paired differences in log loss, nats x 1e-3, positive when the first is better

| Comparison | All games | Least-played quarter |
|---|---|---|
| M5.2F without R, with intercept - M5.2F, calibrated | +0.108 [+0.067, +0.148] | +0.116 [+0.031, +0.201] |
| M5.2F without R - M5.2F, calibrated | +0.085 [+0.047, +0.123] | +0.106 [+0.026, +0.186] |
| M5.2F without R, with intercept - M5.2F without R | +0.023 [+0.008, +0.037] | +0.010 [-0.019, +0.038] |
| M5.2F without R, with intercept - LR3, calibrated | +0.625 [+0.559, +0.691] | +1.079 [+0.923, +1.234] |
| M5.2F, calibrated - LR3, calibrated | +0.517 [+0.472, +0.562] | +0.963 [+0.847, +1.078] |
| M5.2F without R, with intercept - M5.2F, slope and intercept | +0.086 [+0.048, +0.124] | +0.107 [+0.027, +0.187] |
| M5.2F without R, with intercept - LR3, slope and intercept | +0.603 [+0.539, +0.667] | +1.071 [+0.918, +1.224] |
| M5.2F without R, slope and intercept - M5.2F without R, with intercept | -0.001 [-0.003, +0.001] | -0.000 [-0.004, +0.003] |
| M5.2F without R, slope and intercept - M5.2F, calibrated | +0.107 [+0.066, +0.147] | +0.116 [+0.031, +0.200] |
| M5.2F without R, slope and intercept - LR3, calibrated | +0.624 [+0.558, +0.689] | +1.078 [+0.923, +1.234] |

### Constants

| Model | Fitted on A | Fitted on B | All validation games | 95% intervals |
|---|---|---|---|---|
| M5.2F, calibrated | +0.0000, 0.9326 | +0.0000, 0.9204 | +0.0000, 0.9265 | slope +0.9265 [+0.9150, +0.9379] |
| M5.2F without R | +0.0000, 1.0000 | +0.0000, 1.0000 | +0.0000, 1.0000 |  |
| M5.2F without R, with intercept | +0.0114, 1.0000 | +0.0186, 1.0000 | +0.0150, 1.0000 | intercept +0.0150 [+0.0112, +0.0188] |
| LR3, calibrated | +0.0000, 0.9631 | +0.0000, 0.9501 | +0.0000, 0.9566 | slope +0.9566 [+0.9445, +0.9686] |
| M5.2F, slope and intercept | +0.0112, 0.9344 | +0.0184, 0.9233 | +0.0148, 0.9288 | intercept +0.0148 [+0.0110, +0.0186]; slope +0.9288 [+0.9174, +0.9403] |
| LR3, slope and intercept | +0.0112, 0.9650 | +0.0185, 0.9534 | +0.0149, 0.9592 | intercept +0.0149 [+0.0111, +0.0187]; slope +0.9592 [+0.9471, +0.9712] |
| M5.2F without R, slope and intercept | +0.0114, 1.0049 | +0.0185, 0.9938 | +0.0150, 0.9993 | intercept +0.0150 [+0.0112, +0.0188]; slope +0.9993 [+0.9871, +1.0116] |

Slope correction needed: no. The artifact uses intercept +0.015005 and slope 1.

### Rules

| Rule | Passed |
|---|---|
| calibration slope | yes |
| reliability | yes |
| thin support | yes |
| interior optimum | yes |
| convergence | yes |
| gates of §5.1 | yes |
| not worse than the calibrated M5.2F | yes |
| not worse than LR3 | yes |
| artifact checks | yes |

Provisional engine model: `m52f-shared-1619-1623-0bdbd875`.

### Artifact

| Check | Value | Limit | Passed |
|---|---|---|---|
| artifact m52f-shared-1619-1623-0bdbd875: largest probability difference from the training code on 10,000 drafts | 9.14e-09 | at most 1e-06 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: team-swap antisymmetry of the draft part | 1.11e-16 | at most 1e-09 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: size in MB | 6.06 | at most 20 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: all candidates for a slot, 95th percentile in ms on one thread | 0.0357 | at most 5 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: incremental scores against full rescoring | 2.22e-16 | at most 1e-09 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: terms add up to the log-odds | 0 | at most 1e-09 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: one draft against the batch path | 0 | at most 1e-09 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: an empty draft gives the server's baseline | 0 | at most 1e-12 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: its own test vectors | 6.22e-09 | at most 1e-06 | yes |
| artifact m52f-shared-1619-1623-0bdbd875: an unplayed pair is reported as unseen, with 0 games | [1, 0] | [1, 0] | yes |

| Milliseconds, median (95th percentile) | M5.2F (its own record) | candidate |
|---|---|---|
| candidates | 0.026 (0.040) | 0.026 (0.036) |
| log_odds | 0.017 (0.028) | 0.017 (0.022) |
| terms | 0.067 (0.108) | 0.056 (0.074) |
| all ten slots | 0.231 (0.359) | 0.232 (0.282) |

## 3. The error shown for a pair

Sampling error of a pair effect, log-odds: half the RMS difference between the two half-fold fits, against the formula the engine uses.

| Training games | Pairs | Engine's formula | Measured, shared part | Measured, whole pair | RMS effect, shared part | RMS effect, whole pair |
|---|---|---|---|---|---|---|
| 1 to 9 | 186,874 | 0.0269 | 0.0030 | 0.0033 | 0.0116 | 0.0126 |
| 10 to 99 | 144,832 | 0.0268 | 0.0055 | 0.0063 | 0.0189 | 0.0207 |
| 100 to 999 | 90,772 | 0.0257 | 0.0101 | 0.0123 | 0.0306 | 0.0348 |
| 1,000 to 9,999 | 42,774 | 0.0206 | 0.0127 | 0.0160 | 0.0383 | 0.0437 |
| 10,000 or more | 9,055 | 0.0129 | 0.0096 | 0.0120 | 0.0357 | 0.0397 |

## 4. The run

21 of 21 hard checks pass. 116 s, peak 1187 MB of private memory.

# M6 checkpoint E: K4 and the transformer, from stored validation effects

Validation fold, every weight cross-fitted between its halves, differences paired by game with player-clustered 95% intervals. Log loss (nats) and Brier in 10^-3, accuracy in percent and its differences in percentage points. No test-fold outcome was read.

## Models

| model | log loss | gain over engine | thin quarter | accuracy % | Brier | AUC | calibration slope | gates | fits | weights |
|---|---|---|---|---|---|---|---|---|---|---|
| C | 680.713 | 0.625 [0.560, 0.689] | 1.309 [1.151, 1.467] | 56.234 | 243.864 | 0.5883 | 1.000 [0.988, 1.012] | passed | 20 | 2 |
| K4 | 680.674 | 0.663 [0.596, 0.731] | 1.380 [1.215, 1.545] | 56.224 | 243.845 | 0.5884 | 1.000 [0.988, 1.012] | passed | 70 | 6 |
| CT | 680.606 | 0.731 [0.661, 0.801] | 1.500 [1.328, 1.671] | 56.261 | 243.813 | 0.5887 | 1.000 [0.988, 1.012] | passed | 23 | 3 |
| K4T | 680.553 | 0.784 [0.712, 0.857] | 1.588 [1.407, 1.768] | 56.263 | 243.787 | 0.5888 | 1.000 [0.988, 1.012] | passed | 73 | 7 |

## Contrasts: improvement of the second model over the first

| contrast | models | log loss | Brier | accuracy pp | halves | thin quarter | one-sided p |
|---|---|---|---|---|---|---|---|
| attention adds to K4 | K4 to K4T | 0.121 [0.092, 0.149] | 0.058 [0.045, 0.072] | 0.039 [0.008, 0.071] | 0.115 / 0.127 | 0.208 [0.140, 0.275] | 4.11e-17 |
| K4T over CT | CT to K4T | 0.053 [0.033, 0.073] | 0.026 [0.016, 0.036] | 0.002 [-0.025, 0.029] | 0.065 / 0.041 | 0.088 [0.042, 0.134] | 1.27e-07 |
| K4 over CT | CT to K4 | -0.068 [-0.100, -0.036] | -0.033 [-0.048, -0.017] | -0.037 [-0.071, -0.003] | -0.049 / -0.086 | -0.119 [-0.194, -0.045] | 1 |
| attention adds to C | C to CT | 0.107 [0.080, 0.133] | 0.051 [0.038, 0.064] | 0.027 [-0.004, 0.057] | 0.104 / 0.110 | 0.191 [0.128, 0.253] | 2.46e-15 |
| K4 over C | C to K4 | 0.039 [0.021, 0.057] | 0.019 [0.010, 0.028] | -0.010 [-0.036, 0.015] | 0.055 / 0.023 | 0.071 [0.029, 0.113] | 1.33e-05 |

## Tests and rules

| hypothesis | one-sided p | Holm-adjusted | rejected at 5% |
|---|---|---|---|
| attention adds to K4 | 4.11e-17 | 8.22e-17 | yes |
| K4T over CT | 1.27e-07 | 1.27e-07 | yes |

- E3.1: attention retains complementary information after K4 (H-E1): yes. Priority under C3.6 (lower bound at least 0.100): no.
- E3.2: the predictive benchmark is K4T. The production candidate stays K4 (outputs/models/m6stack70-1619-1623-cdc26f8d).

## Absorption

A_C - A_K4, per game: -0.014 [-0.025, -0.004]. H-E2 supported: no. Share of attention's value K4 absorbs, point estimate: -13.4%.

S3's correlation with each component: E 0.9086, P50 0.9590, P20 0.9585, P32 0.9594, P128 0.9422, W1 0.9524, W03 0.9514.

## How much the forecasts move

| change | winner flips % | thin quarter % | flipped games | new model right on flips % | mean abs dp, pp | median | q90 | q99 | max | > 1 pp % | > 2 pp % | > 5 pp % | RMS log-odds | corr log-odds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adding attention to K4 | 2.93 | 3.17 | 33577 | 50.7 | 0.591 | 0.481 | 1.226 | 2.150 | 14.797 | 17.20 | 1.42 | 0.02 | 0.0317 | 0.99519 |
| adding attention to C | 2.80 | 3.07 | 32052 | 50.5 | 0.557 | 0.457 | 1.155 | 1.993 | 13.130 | 14.99 | 0.98 | 0.01 | 0.0297 | 0.99576 |
| K4 instead of C | 1.98 | 2.17 | 22698 | 49.7 | 0.381 | 0.313 | 0.796 | 1.340 | 3.184 | 4.41 | 0.04 | 0.00 | 0.0200 | 0.99807 |

## Whole-fold constant and weights

| model | constant | E | P20 | P50 | P32 | P128 | W1 | W03 | S3 |
|---|---|---|---|---|---|---|---|---|---|
| C | 0.001 [-0.003, 0.004] | 0.387 [0.353, 0.421] | 0.608 [0.577, 0.639] |  |  |  |  |  |  |
| K4 | 0.001 [-0.003, 0.004] | 0.349 [0.314, 0.384] |  | -0.031 [-0.187, 0.125] | 0.115 [0.046, 0.185] | 0.335 [0.250, 0.420] | 0.124 [0.035, 0.212] | 0.093 [0.012, 0.173] |  |
| CT | 0.001 [-0.003, 0.004] | 0.357 [0.323, 0.392] | 0.335 [0.289, 0.382] |  |  |  |  |  | 0.315 [0.275, 0.354] |
| K4T | 0.001 [-0.003, 0.004] | 0.320 [0.285, 0.354] |  | -0.165 [-0.322, -0.008] | -0.058 [-0.131, 0.015] | 0.365 [0.280, 0.450] | 0.098 [0.009, 0.186] | 0.069 [-0.012, 0.150] | 0.358 [0.316, 0.400] |

## Hard checks

| check | value | expected | ok |
|---|---|---|---|
| arrays whose SHA-256 differs from the P0 manifest | [] | [] | True |
| selection mask SHA-256 equals the Q1.2 selection manifest | e4a347907d65c2cb974841d5d9be447fd91f89b5358a17793d17b0867ed3f091 | e4a347907d65c2cb974841d5d9be447fd91f89b5358a17793d17b0867ed3f091 | True |
| test-fold games among the rows read for blue_win | 0 | 0 | True |
| checkpoint B's stored engine offsets match the engine's artifact | 9.087671060115099e-08 | at most 1e-6 | True |
| the engine model's validation loss against the recorded 0.681337 | 3.2952543838060677e-07 | at most 1e-6 | True |
| K4's gain against the engine reproduces outputs/q1_4/m6/d/evaluate.json | 0.0 | at most 1e-9 | True |
| C's gain against the engine reproduces outputs/q1_4/m6/c/evaluate.json | 0.0 | at most 1e-9 | True |
| CT's gain against the engine reproduces outputs/q1_4/m6/c/evaluate.json | 0.0 | at most 1e-9 | True |
| peak private commit under 1,500 MB (cpu policy, D-121) | 853 | under 1,500 | True |
| peak private working set under 1,200 MB, sampled (cpu policy, D-121) | None | under 1,200 | True |

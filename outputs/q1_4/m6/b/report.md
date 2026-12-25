# M6 checkpoint B: records

*Rendered by `python -m scripts.q1_4.m6b --stage report` from the records in this folder. Log-loss differences in nats x 10^-3, positive when the first model is better, with player-clustered 95% intervals. Validation fold only.*

![curves.png](figures/curves.png)
![ensembles.png](figures/ensembles.png)

## Stages

A replay under the final code rewrites a stage's readings; the rows marked as the run that did the work come from computed.json.

| stage | seconds | peak commit MB | peak working set MB | GPU meter total s | failed checks |
|---|---|---|---|---|---|
| folds | 115.8 | 2271 | 1724 | 10001.8 | none |
| networks | 17.3 | 2024 | 1635 | 4686.1 | none |
| residual | 994.0 | 4012 | 2436 | 10993.6 | none |
| edge | 615.2 | 3584 | 2127 | 5299.1 | none |
| latency | 20.1 | 695 | 930 |  | none |
| export | 3.3 | 790 | 930 |  | none |
| beyond | 795.8 | 796 | 930 |  | none |
| evaluate | 90.9 | 855 | 930 |  | none |
| folds, the run that did the work | 9829.2 | 4188 | 2502 | 9888.1 | none |
| networks, the run that did the work | 4607.2 | 4237 | 1904 | 4671.0 | none |

GPU meter, sessions reconstructed after a defect (m6_torch.Meter writes rows[index:] with the index a process ...): 16,226 s of process time against 18,000.

## Five-fold offsets

Configuration `M52F_k0_F+2_R+0_S+0`, fold key `0x4a1f5`.

| fold | games | LR3 seconds | M5.2F passes | M5.2F seconds | validation loss |
|---|---|---|---|---|---|
| 0 | 6408825 | 979 | 361.0 | 1384 | 0.681875 |
| 1 | 6409636 | 952 | 357.0 | 1243 | 0.681871 |
| 2 | 6410501 | 903 | 360.0 | 597 | 0.681828 |
| 3 | 6411922 | 883 | 370.0 | 621 | 0.681858 |
| 4 | 6411944 | 932 | 366.0 | 614 | 0.681846 |

| games | log loss | multiplier on the draft part | on strength | on ally | on lane | on cross_role |
|---|---|---|---|---|---|---|
| engine on its own training games | 0.676987 | 1.192 | 1.023 | 1.418 | 1.240 | 1.377 |
| out of fold, training games | 0.681569 | 0.999 | 0.965 | 1.084 | 1.052 | 0.974 |
| engine, validation | 0.681332 | 0.999 | 0.966 | 1.072 | 1.067 | 0.966 |
| mean of the folds, validation | 0.681370 | 1.023 | 0.970 | 1.130 | 1.099 | 1.016 |

The engine minus the mean of the folds on validation: 0.038 [0.021, 0.054]. Multiplier that training games put on the engine's gain over the folds: 7.248.

## Search, P

Chosen: **P, lr 0.001, decay 0.3, 4 epochs**, development gain 11.7073.

| step | fit | gain over the offset on 500,000 development games | seconds |
|---|---|---|---|
| grid of step size and decay | P, lr 0.001, decay 0.3, 4 epochs | 11.7073 | 69 |
| grid of step size and decay | P, lr 0.001, decay 1, 4 epochs | 11.7046 | 67 |
| grid of step size and decay | P, lr 0.001, decay 3, 4 epochs | 10.8298 | 67 |
| grid of step size and decay | P, lr 0.003, decay 0.3, 4 epochs | 11.6831 | 76 |
| grid of step size and decay | P, lr 0.003, decay 1, 4 epochs | 11.0436 | 84 |
| grid of step size and decay | P, lr 0.003, decay 3, 4 epochs | 9.6130 | 88 |
| training length at the best of the grid | P, lr 0.001, decay 0.3, 2 epochs | 11.5373 | 44 |
| training length at the best of the grid | P, lr 0.001, decay 0.3, 8 epochs | 11.1865 | 154 |
| the larger network at the best settings | P, lr 0.001, decay 0.3, 4 epochs, dim 128, ffn 256 | 11.6004 | 180 |
| the larger network at the best settings | larger minus base | -0.1069 (se 0.0735) | not adopted |

## Search, S

Chosen: **S, lr 0.001, decay 0.3, 4 epochs**, development gain 11.1511.

| step | fit | gain over the offset on 500,000 development games | seconds |
|---|---|---|---|
| grid of step size and decay | S, lr 0.001, decay 0.3, 4 epochs | 11.1511 | 130 |
| grid of step size and decay | S, lr 0.001, decay 1, 4 epochs | 10.9433 | 199 |
| grid of step size and decay | S, lr 0.001, decay 3, 4 epochs | 9.6466 | 306 |
| grid of step size and decay | S, lr 0.003, decay 0.3, 4 epochs | 10.9951 | 311 |
| grid of step size and decay | S, lr 0.003, decay 1, 4 epochs | 10.2501 | 306 |
| grid of step size and decay | S, lr 0.003, decay 3, 4 epochs | 8.9465 | 311 |
| training length at the best of the grid | S, lr 0.001, decay 0.3, 2 epochs | 10.6082 | 135 |
| training length at the best of the grid | S, lr 0.001, decay 0.3, 8 epochs | 10.6164 | 250 |
| the larger network at the best settings | S, lr 0.001, decay 0.3, 4 epochs, dim 128, ffn 256, heads 8, layers 4 | 8.1443 | 387 |
| the larger network at the best settings | larger minus base | -3.0068 (se 0.1506) | not adopted |

## Search, R

Chosen: **R, lr 0.0003, decay 10, 4 epochs**, development gain 0.0020.

| step | fit | gain over the offset on 500,000 development games | seconds |
|---|---|---|---|
| grid of step size and decay | R, lr 0.0003, decay 1, 2 epochs | -0.0022 | 61 |
| grid of step size and decay | R, lr 0.0003, decay 3, 2 epochs | 0.0007 | 61 |
| grid of step size and decay | R, lr 0.0003, decay 10, 2 epochs | 0.0010 | 61 |
| grid of step size and decay | R, lr 0.001, decay 1, 2 epochs | 0.0006 | 61 |
| grid of step size and decay | R, lr 0.001, decay 3, 2 epochs | -0.0003 | 60 |
| grid of step size and decay | R, lr 0.001, decay 10, 2 epochs | 0.0000 | 58 |
| training length at the best of the grid | R, lr 0.0003, decay 10, 1 epochs | -0.0008 | 32 |
| training length at the best of the grid | R, lr 0.0003, decay 10, 4 epochs | 0.0020 | 120 |

## Edge check (exploratory)

| family | fit | development gain | against the committed choice | seconds |
|---|---|---|---|---|
| P edge | P, lr 0.000333333, decay 0.3, 4 epochs | 11.3802 | -0.3271 (se 0.0732) | 210 |
| P edge | P, lr 0.001, decay 0.1, 4 epochs | 11.4878 | -0.2195 (se 0.0289) | 133 |
| S edge | S, lr 0.000333333, decay 0.3, 4 epochs | 10.7654 | -0.3857 (se 0.0930) | 126 |
| S edge | S, lr 0.001, decay 0.1, 4 epochs | 10.8922 | -0.2589 (se 0.0499) | 126 |

## The engine

Calibrated log loss 0.681338, with its constant only 0.681337. Accuracy 0.5607, Brier 0.244168, AUC 0.5861. Gates passed: True.

## Final fits

| fit | against engine, calibrated | constant only | thin quarter | multiplier | log loss | accuracy | Brier | AUC | slope | failed gates |
|---|---|---|---|---|---|---|---|---|---|---|
| P, lr 0.001, decay 0.3, 4 epochs | -0.116 [-0.231, -0.000] | -0.251 [-0.376, -0.126] | 0.552 [0.274, 0.830] | 0.900 | 0.681454 | 0.5602 | 0.244226 | 0.5856 | 1.000 | all pass |
| P, lr 0.001, decay 0.3, 4 epochs, seed 2 | -0.140 [-0.256, -0.025] | -0.278 [-0.403, -0.153] | 0.552 [0.274, 0.831] | 0.900 | 0.681478 | 0.5608 | 0.244238 | 0.5855 | 1.000 | all pass |
| P, lr 0.001, decay 0.3, 4 epochs, seed 3 | -0.121 [-0.237, -0.006] | -0.256 [-0.381, -0.130] | 0.525 [0.246, 0.803] | 0.900 | 0.681459 | 0.5606 | 0.244227 | 0.5857 | 1.000 | all pass |
| S, lr 0.001, decay 0.3, 4 epochs | -0.538 [-0.671, -0.404] | -0.744 [-0.890, -0.599] | 0.007 [-0.310, 0.324] | 0.878 | 0.681875 | 0.5594 | 0.244432 | 0.5840 | 1.000 | all pass |
| S, lr 0.001, decay 0.3, 4 epochs, seed 2 | -0.535 [-0.672, -0.398] | -0.693 [-0.840, -0.545] | -0.010 [-0.334, 0.314] | 0.892 | 0.681873 | 0.5595 | 0.244431 | 0.5840 | 1.000 | all pass |
| S, lr 0.001, decay 0.3, 4 epochs, seed 3 | -0.584 [-0.720, -0.449] | -0.747 [-0.893, -0.601] | 0.062 [-0.260, 0.385] | 0.890 | 0.681922 | 0.5594 | 0.244454 | 0.5839 | 1.000 | all pass |
| R, lr 0.0003, decay 10, 4 epochs | -0.005 [-0.009, -0.000] | -0.000 [-0.001, 0.000] | -0.000 [-0.009, 0.008] | -4.508 | 0.681342 | 0.5607 | 0.244170 | 0.5861 | 0.999 | all pass |
| R, lr 0.0003, decay 10, 4 epochs, seed 2 | 0.001 [-0.001, 0.003] | -0.000 [-0.000, 0.000] | 0.000 [-0.003, 0.003] | -0.771 | 0.681337 | 0.5607 | 0.244168 | 0.5861 | 1.000 | all pass |
| R, lr 0.0003, decay 10, 4 epochs, seed 3 | 0.001 [-0.001, 0.003] | 0.000 [-0.000, 0.001] | -0.000 [-0.004, 0.004] | 2.425 | 0.681337 | 0.5607 | 0.244168 | 0.5861 | 0.999 | all pass |

| configuration | chosen | seed mean against engine | thin quarter | seed SD | seed effect correlations | three-seed average | parameters | seconds per seed |
|---|---|---|---|---|---|---|---|---|
| P, lr 0.001, decay 0.3, 4 epochs | yes | -0.126 [-0.230, -0.021] | 0.543 [0.289, 0.797] | 0.013 | 0.953, 0.954, 0.953 | 0.251 [0.145, 0.357] | 145,088 | 94, 98, 98 |
| S, lr 0.001, decay 0.3, 4 epochs | yes | -0.552 [-0.670, -0.434] | 0.020 [-0.262, 0.302] | 0.028 | 0.911, 0.915, 0.912 | 0.147 [0.026, 0.267] | 189,008 | 301, 368, 372 |
| R, lr 0.0003, decay 10, 4 epochs | yes | -0.001 [-0.003, 0.001] | -0.000 [-0.005, 0.004] | 0.003 | -0.031, -0.082, -0.024 | -0.003 [-0.006, 0.001] | 189,008 | 144, 144, 144 |

## Rules of §B4

| configuration | rule | verdict | details |
|---|---|---|---|
| P, lr 0.001, decay 0.3, 4 epochs | M5T §5.1 against the engine (OD-66) | does not replace | gates True, speed True, artifact True, not_worse False, prediction False |
| S, lr 0.001, decay 0.3, 4 epochs | every gate and a seed-mean lower bound of at least epsilon (section 6) | does not replace | gates True, speed False, lower_bound -0.00067005189200826 |
| R, lr 0.0003, decay 10, 4 epochs | every gate and a seed-mean lower bound of at least epsilon (section 6) | does not replace | gates True, speed False, lower_bound -2.991991739626055e-06 |

## Ensembles

| ensemble | against engine | thin quarter | weights |
|---|---|---|---|
| Factorization + standalone attention | 0.645 [0.580, 0.711] | 1.317 [1.157, 1.477] | E 0.492 [0.464, 0.521]; S 0.524 [0.498, 0.551] |
| Factorization + neural pairs | 0.569 [0.507, 0.630] | 1.246 [1.096, 1.396] | E 0.446 [0.413, 0.478]; P 0.549 [0.519, 0.579] |
| Standalone attention + neural pairs | 0.486 [0.380, 0.592] | 1.386 [1.127, 1.644] | S 0.439 [0.402, 0.476]; P 0.519 [0.482, 0.555] |
| Residual attention + neural pairs | 0.569 [0.507, 0.630] | 1.246 [1.096, 1.396] | E + R 0.446 [0.413, 0.478]; P 0.549 [0.519, 0.579] |
| Residual attention + standalone attention | 0.645 [0.580, 0.711] | 1.317 [1.157, 1.477] | E + R 0.492 [0.464, 0.521]; S 0.524 [0.498, 0.551] |
| All components | 0.710 [0.641, 0.779] | 1.486 [1.317, 1.655] | E 0.385 [0.352, 0.418]; R -3.919 [-19.219, 11.382]; S 0.352 [0.314, 0.390]; P 0.271 [0.229, 0.313] |

| seed-averaged single | against engine |
|---|---|
| S | 0.147 [0.026, 0.267] |
| P | 0.251 [0.145, 0.357] |
| R | -0.003 [-0.006, 0.001] |

| removed from all components | loss increase |
|---|---|
| without E | 0.228 [0.189, 0.267] |
| without R | -0.004 [-0.007, -0.001] |
| without S | 0.145 [0.114, 0.176] |
| without P | 0.069 [0.047, 0.090] |

| components | correlation |
|---|---|
| E, R | 0.010 |
| E, S | 0.909 |
| E, P | 0.930 |
| R, S | 0.010 |
| R, P | 0.011 |
| S, P | 0.954 |

- attention - pairs, seed averages: -0.104 [-0.190, -0.018]
- attention + pairs - the better single (P): 0.235 [0.196, 0.275]
- joint training criterion: {'complementary': True, 'could compete': True, 'recommend': True}

## Effects beyond pairs

| network | multiplier on the rest | multiplier on its pair part | gain of the rest | share of variance | steps |
|---|---|---|---|---|---|
| S | 0.143 [0.080, 0.205] | 0.106 [0.094, 0.119] | 0.007 [-0.001, 0.015] | 0.032 | 415 |
| R | 540.564 [-553.246, 1634.374] | -3.264 [-18.563, 12.034] | -0.000 [-0.003, 0.002] | 0.000 | 261 |

## Scoring cost, numpy on one CPU thread

| configuration | one slot, ms | ten slots, ms | as tables, one slot, ms | parameters | bytes |
|---|---|---|---|---|---|
| P, lr 0.001, decay 0.3, 4 epochs | 2.04 | 24.8 | 0.22 | 145,088 | 14,981,800 |
| S, lr 0.001, decay 0.3, 4 epochs | 8.87 | 125.2 |  | 189,008 | 756,032 |
| R, lr 0.0003, decay 10, 4 epochs | 8.95 | 123.8 |  | 189,008 | 756,032 |

The engine's model, one slot: 0.022 ms.

## M6-P as per-patch tables

Candidate `m6p-1619-1623-b6af27ce` (14,981,800 bytes), candidate for review; not selected (outputs/models/index.json is unchanged).

| fit | parity, probability | parity, log-odds | antisymmetry |
|---|---|---|---|
| P, lr 0.001, decay 0.3, 4 epochs | 1.10e-08 | 4.42e-08 | 6.7e-16 |
| P, lr 0.001, decay 0.3, 4 epochs, seed 2 | 9.13e-09 | 3.82e-08 | 6.7e-16 |
| P, lr 0.001, decay 0.3, 4 epochs, seed 3 | 9.88e-09 | 4.08e-08 | 5.6e-16 |

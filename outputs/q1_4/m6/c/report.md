# M6 checkpoint C: records

*Rendered by `python -m scripts.q1_4.m6c --stage report` from the records in this folder. Log-loss differences in nats x 10^-3, positive when the first model is better, with player-clustered 95% intervals. Validation fold only; every forecast's constant and weights are cross-fitted between the validation halves (§B4).*

## Stages

| stage | seconds | peak commit MB | GPU meter total s | failed checks |
|---|---|---|---|---|
| seeds | 1515.3 | 3443 | 1520.8 | none |
| evaluate | 176.5 | 903 |  | none |
| export | 20.0 | 944 |  | none |

Seeds: 20 fits of `P, lr 0.001, decay 0.3, 4 epochs`; 3 reused from checkpoint B by fingerprint, 17 trained in 1483 s.

![ensemble size](figures/ensemble_size.png)

The engine: calibrated log loss 0.681338, with its constant only 0.681337.

## The ensemble-size curve

Subsets drawn by default_rng(0x4d36c); the interval is for the mean over a size's subsets, paired by game.

| seeds | subsets | alone, mean | alone, SD | alone, range | blend, mean | blend, SD | blend, range |
|---|---|---|---|---|---|---|---|
| 1 | 20 | -0.147 [-0.246, -0.048] | 0.035 | -0.230 to -0.106 | 0.451 [0.404, 0.498] | 0.018 | 0.410 to 0.481 |
| 2 | 20 | 0.135 [0.034, 0.235] | 0.025 | 0.076 to 0.176 | 0.527 [0.473, 0.582] | 0.015 | 0.492 to 0.554 |
| 3 | 20 | 0.232 [0.131, 0.333] | 0.016 | 0.201 to 0.259 | 0.558 [0.500, 0.616] | 0.010 | 0.539 to 0.576 |
| 5 | 20 | 0.316 [0.215, 0.417] | 0.007 | 0.302 to 0.327 | 0.590 [0.528, 0.651] | 0.005 | 0.582 to 0.596 |
| 10 | 20 | 0.377 [0.276, 0.478] | 0.007 | 0.364 to 0.388 | 0.613 [0.550, 0.677] | 0.005 | 0.605 to 0.620 |
| 15 | 20 | 0.395 [0.294, 0.497] | 0.005 | 0.389 to 0.405 | 0.620 [0.556, 0.684] | 0.003 | 0.616 to 0.627 |
| 20 | 1 | 0.406 [0.305, 0.507] |  | 0.406 to 0.406 | 0.625 [0.560, 0.689] |  | 0.625 to 0.625 |

### The nested subsets, seeds 1 to N

| seeds | form | against engine | thin quarter | log loss | accuracy | Brier | AUC | slope | gates | weights, whole fold (E, P) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 to 1 | seed average alone | -0.116 [-0.231, -0.000] | 0.552 [0.274, 0.830] | 0.681454 | 0.5602 | 0.244226 | 0.5856 | 1.000 | all pass | 0.900 [0.889, 0.911] |
| 1 to 1 | engine + seed average | 0.463 [0.407, 0.519] | 1.024 [0.890, 1.158] | 0.680875 | 0.5619 | 0.243943 | 0.5877 | 1.000 | all pass | 0.550 [0.520, 0.579]; 0.446 [0.419, 0.472] |
| 1 to 2 | seed average alone | 0.155 [0.046, 0.263] | 0.934 [0.671, 1.198] | 0.681183 | 0.5611 | 0.244094 | 0.5866 | 1.000 | all pass | 0.922 [0.911, 0.934] |
| 1 to 2 | engine + seed average | 0.536 [0.476, 0.596] | 1.187 [1.042, 1.332] | 0.680801 | 0.5620 | 0.243908 | 0.5880 | 1.000 | all pass | 0.477 [0.445, 0.508]; 0.518 [0.489, 0.547] |
| 1 to 3 | seed average alone | 0.251 [0.145, 0.357] | 1.053 [0.795, 1.311] | 0.681087 | 0.5615 | 0.244047 | 0.5870 | 1.000 | all pass | 0.930 [0.919, 0.941] |
| 1 to 3 | engine + seed average | 0.569 [0.507, 0.630] | 1.246 [1.096, 1.396] | 0.680769 | 0.5622 | 0.243892 | 0.5881 | 1.000 | all pass | 0.446 [0.413, 0.478]; 0.549 [0.519, 0.579] |
| 1 to 5 | seed average alone | 0.331 [0.227, 0.435] | 1.133 [0.879, 1.388] | 0.681007 | 0.5618 | 0.244007 | 0.5873 | 1.000 | all pass | 0.936 [0.924, 0.947] |
| 1 to 5 | engine + seed average | 0.599 [0.536, 0.662] | 1.289 [1.135, 1.443] | 0.680739 | 0.5623 | 0.243877 | 0.5882 | 1.000 | all pass | 0.418 [0.385, 0.451]; 0.577 [0.546, 0.607] |
| 1 to 10 | seed average alone | 0.380 [0.278, 0.482] | 1.156 [0.906, 1.406] | 0.680958 | 0.5618 | 0.243984 | 0.5875 | 1.000 | all pass | 0.942 [0.930, 0.953] |
| 1 to 10 | engine + seed average | 0.615 [0.551, 0.679] | 1.294 [1.137, 1.451] | 0.680723 | 0.5622 | 0.243869 | 0.5883 | 1.000 | all pass | 0.398 [0.365, 0.432]; 0.597 [0.566, 0.628] |
| 1 to 15 | seed average alone | 0.399 [0.298, 0.501] | 1.179 [0.930, 1.428] | 0.680938 | 0.5620 | 0.243974 | 0.5875 | 1.000 | all pass | 0.944 [0.932, 0.955] |
| 1 to 15 | engine + seed average | 0.622 [0.558, 0.687] | 1.306 [1.148, 1.464] | 0.680715 | 0.5624 | 0.243865 | 0.5883 | 1.000 | all pass | 0.390 [0.356, 0.424]; 0.605 [0.574, 0.637] |
| 1 to 20 | seed average alone | 0.406 [0.305, 0.507] | 1.185 [0.937, 1.434] | 0.680932 | 0.5619 | 0.243971 | 0.5876 | 1.000 | all pass | 0.944 [0.933, 0.956] |
| 1 to 20 | engine + seed average | 0.625 [0.560, 0.689] | 1.309 [1.151, 1.467] | 0.680713 | 0.5623 | 0.243864 | 0.5883 | 1.000 | all pass | 0.387 [0.353, 0.421]; 0.608 [0.577, 0.639] |

### What the engine adds to the seed average

| seeds | alone minus blend, loss |
|---|---|
| 1 to 1 | 0.579 [0.516, 0.641] |
| 1 to 2 | 0.382 [0.331, 0.432] |
| 1 to 3 | 0.318 [0.272, 0.364] |
| 1 to 5 | 0.268 [0.226, 0.311] |
| 1 to 10 | 0.235 [0.195, 0.275] |
| 1 to 15 | 0.223 [0.184, 0.262] |
| 1 to 20 | 0.219 [0.180, 0.257] |

### Seed variability

Single seeds alone against the engine: mean -0.147, SD 0.035, range -0.230 to -0.106. Mean correlation of the seeds' effects 0.9525.

## Rules of §C3

| rule | result |
|---|---|
| C3.1 size | N* = 20 |
| C3.2 diminishing returns, blend | G_inf 0.628, b 0.184, left after 20 seeds 0.009, worth more seeds: False, fit RMS 0.006 |
| C3.2 diminishing returns, alone | G_inf 0.433, b 0.584, left after 20 seeds 0.029, worth more seeds: True, fit RMS 0.004 |
| C3.3 blend or alone | engine adds 0.219 [0.180, 0.257]; form: blend |
| C3.4 gates, statistical part | True |
| C3.5 recommendation | against engine 0.625 [0.560, 0.689]; recommended: True |
| C3.6 attention gap | attention adds 0.107 [0.080, 0.133]; priority: False |

## References

| model | log loss | paired differences |
|---|---|---|
| three-seed blend (B15) | 0.680769 | candidate minus it 0.056 [0.036, 0.076] |
| B's full ensemble | 0.680628 | candidate minus it -0.085 [-0.117, -0.053]; against engine 0.710 [0.641, 0.779] |
| candidate + B's attention | 0.680606 | attention adds 0.107 [0.080, 0.133]; against engine 0.731 [0.661, 0.801] |

## Hypotheses

| hypothesis | result |
|---|---|
| H-C1 the seed average improves with size | twenty minus three, alone 0.155 [0.122, 0.189]; refuted False |
| H-C2 the engine stays complementary at 20 seeds | engine adds at 20 0.219 [0.180, 0.257]; refuted False |
| H-C3 more pair estimators approach B's full ensemble | 20-seed blend minus full ensemble -0.085 [-0.117, -0.053]; limit -7e-05; supported False |
| forecast (C2) | alone at 20: forecast 0.410, measured 0.406; blend at 20: forecast 0.620 to 0.650, measured 0.625 |

## The exported candidate

`m6blend20-1619-1623-699dae9d` in `outputs\models\m6blend20-1619-1623-699dae9d`, format 2, 18,035,118 bytes (14,981,800 of strength and pair tables). Seeds P, lr 0.001, decay 0.3, 4 epochs to seed 20, form blend. Weights fitted on all validation games: constant 0.000644, engine 0.387307, seed average 0.608011. outputs/models/index.json is unchanged.

| check | value |
|---|---|
| largest probability difference from the uncompressed ensemble on 10,000 validation drafts | 1.0256018034837666e-08 |
| team-swap antisymmetry of the draft part | 1.3877787807814457e-17 |
| strength and pair tables in bytes | 14981800 |
| all candidates for a slot, 95th percentile in ms on one thread | 0.053209939505904906 |
| incremental scores against full rescoring | 2.220446049250313e-16 |
| terms add up to the log-odds, complete drafts | 0.0 |
| terms add up to the log-odds, partial drafts | 0.0 |
| one draft against the batch path | 0.0 |
| an empty draft gives the server's baseline | 0.0 |
| its own test vectors | 5.120323831597773e-09 |
| exporting twice gives the same tables and version, and save() returns the same folder | [True, True] |

| scoring cost, one CPU thread | median ms | p95 ms |
|---|---|---|
| candidates | 0.0285 | 0.0532 |
| log_odds | 0.0193 | 0.0346 |
| terms | 0.0577 | 0.1182 |
| all ten slots | 0.2444 | 0.4492 |
| engine candidates | 0.0266 | 0.0501 |
| uncompressed: every seed's numpy network, one slot | 98.38 | 114.18 |

The artifact on all validation games, with in-sample weights: log loss 0.680706, accuracy 0.5625, Brier 0.243861, AUC 0.5883. Against the stored GPU effects: largest log-odds difference 8.10e-08.

| artifact | format | own test vectors, largest probability difference |
|---|---|---|
| control-1619-1623-d6391a6c | 1 | 6.65e-09 |
| lr3-1619-1623-aeafc9cd | 1 | 6.63e-09 |
| m52f-1619-1623-5700af57 | 1 | 6.62e-09 |
| m52f-shared-1619-1623-0bdbd875 | 1 | 6.22e-09 |
| m6blend20-1619-1623-699dae9d | 2 | 5.12e-09 |

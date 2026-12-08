# Channel importance for next-hour hypoglycaemia (short)

Channel-level explanation study from `xai-channel-analysis.ipynb`. Same GRU and tiny Transformer as in `glucose-demo.ipynb`. Question: how much each input channel matters, and which way of removing a channel is a fair importance score.

Label: hypoglycaemia in the next hour (minimum glucose below 70 mg/dL). Window: past hour on a 5-minute grid (12 steps). Channels:

| Index | Channel | What it is |
|---|---|---|
| 0 | glucose | CGM glucose, mg/dL |
| 1 | insulin | Insulin in the 5-minute bin, U |
| 2 | carbs | Carbohydrates in the 5-minute bin, g |

Two separate questions:

- **Model reliance.** What does the trained three-channel network use? Network fixed; one test channel is modified.
- **Data necessity.** Does a new network trained without that channel lose accuracy? Leave-one-channel-out (LOCO).

Delta AUPRC = variant − full model on the same patient fold. Negative means the ranking got worse.

## 1. Protocol

- Datasets: `generated-datasets/simglucose/simglucose.csv`, `generated-datasets/hupa/hupa.csv`, `generated-datasets/replaybg/replaybg.csv`.
- **GroupKFold(5) by patient** on all three datasets (ReplayBG: 21 twins, split by twin).
- GRU: 1 layer, 16 units, 30 epochs. Tiny Transformer: 1 layer, 2 heads, width 32, mean pool, 10 epochs. Same loss, optimiser, batch size, and seeds as the demo.
- Standardisation fit on training windows only. Inference in `eval` mode.
- Repeated methods (`permutation`, `temporal_shuffle`, `gaussian_noise`): 5 fixed seeds; fold row is their mean.

## Full 3-channel model: per fold + mean ± std

| Dataset | Model | Fold | Train, s | Infer, s |
|---|---|---|---|---|
| simglucose | GRU | 1 | 108.35 | 1.29 |
| simglucose | GRU | 2 | 82.86 | 0.22 |
| simglucose | GRU | 3 | 76.50 | 0.16 |
| simglucose | GRU | 4 | 86.96 | 0.15 |
| simglucose | GRU | 5 | 75.36 | 0.15 |
| simglucose | GRU | mean ± std | **86.0 ± 13.4** | **0.39 ± 0.50** |
| simglucose | Transformer | 1 | 40.98 | 0.42 |
| simglucose | Transformer | 2 | 32.97 | 0.28 |
| simglucose | Transformer | 3 | 34.84 | 0.25 |
| simglucose | Transformer | 4 | 47.45 | 0.25 |
| simglucose | Transformer | 5 | 38.51 | 0.30 |
| simglucose | Transformer | mean ± std | **38.9 ± 5.7** | **0.30 ± 0.07** |
| HUPA-UCM | GRU | 1 | 30.87 | 0.26 |
| HUPA-UCM | GRU | 2 | 72.18 | 0.08 |
| HUPA-UCM | GRU | 3 | 76.71 | 0.09 |
| HUPA-UCM | GRU | 4 | 78.32 | 0.15 |
| HUPA-UCM | GRU | 5 | 81.65 | 0.08 |
| HUPA-UCM | GRU | mean ± std | **67.9 ± 21.0** | **0.13 ± 0.08** |
| HUPA-UCM | Transformer | 1 | 21.63 | 0.63 |
| HUPA-UCM | Transformer | 2 | 35.19 | 0.15 |
| HUPA-UCM | Transformer | 3 | 36.91 | 0.12 |
| HUPA-UCM | Transformer | 4 | 44.51 | 0.16 |
| HUPA-UCM | Transformer | 5 | 41.79 | 0.13 |
| HUPA-UCM | Transformer | mean ± std | **36.0 ± 8.9** | **0.24 ± 0.22** |
| ReplayBG | GRU | 1 | 21.57 | 0.06 |
| ReplayBG | GRU | 2 | 18.07 | 0.05 |
| ReplayBG | GRU | 3 | 15.81 | 0.05 |
| ReplayBG | GRU | 4 | 19.40 | 0.03 |
| ReplayBG | GRU | 5 | 18.25 | 0.05 |
| ReplayBG | GRU | mean ± std | **18.6 ± 2.1** | **0.05 ± 0.01** |
| ReplayBG | Transformer | 1 | 6.95 | 0.08 |
| ReplayBG | Transformer | 2 | 12.98 | 0.06 |
| ReplayBG | Transformer | 3 | 9.73 | 0.08 |
| ReplayBG | Transformer | 4 | 7.67 | 0.07 |
| ReplayBG | Transformer | 5 | 8.08 | 0.05 |
| ReplayBG | Transformer | mean ± std | **9.1 ± 2.4** | **0.07 ± 0.01** |

### LOCO — train / infer, s per fold

**simglucose · GRU**

| Fold | full | drop insulin | drop carbs | glucose only | drop glucose |
|---|---|---|---|---|---|
| 1 | 108.35 / 1.29 | 62.66 / 0.11 | 95.05 / 0.16 | 57.66 / 0.11 | 77.80 / 0.15 |
| 2 | 82.86 / 0.22 | 85.35 / 0.15 | 80.99 / 0.13 | 74.11 / 0.13 | 77.77 / 0.12 |
| 3 | 76.50 / 0.16 | 113.58 / 0.19 | 77.83 / 0.18 | 74.36 / 0.08 | 71.37 / 0.15 |
| 4 | 86.96 / 0.15 | 87.38 / 0.14 | 90.74 / 0.12 | 84.36 / 0.11 | 77.73 / 0.13 |
| 5 | 75.36 / 0.15 | 77.49 / 0.15 | 74.64 / 0.14 | 78.39 / 0.09 | 73.82 / 0.11 |
| mean | 86.0 / 0.39 | 85.3 / 0.15 | 83.9 / 0.15 | 73.8 / 0.11 | 75.7 / 0.13 |

**simglucose · Transformer**

| Fold | full | drop insulin | drop carbs | glucose only | drop glucose |
|---|---|---|---|---|---|
| 1 | 40.98 / 0.42 | 45.76 / 0.25 | 40.04 / 0.26 | 37.05 / 0.26 | 38.33 / 0.37 |
| 2 | 32.97 / 0.28 | 36.27 / 0.23 | 37.34 / 0.25 | 35.25 / 0.34 | 36.87 / 0.36 |
| 3 | 34.84 / 0.25 | 36.86 / 0.26 | 41.27 / 0.27 | 35.98 / 0.20 | 41.18 / 0.32 |
| 4 | 47.45 / 0.25 | 36.05 / 0.22 | 39.90 / 0.20 | 41.11 / 0.20 | 36.05 / 0.18 |
| 5 | 38.51 / 0.30 | 34.23 / 0.22 | 37.76 / 0.19 | 40.82 / 0.21 | 37.48 / 0.21 |
| mean | 38.9 / 0.30 | 37.8 / 0.24 | 39.3 / 0.23 | 38.0 / 0.24 | 38.0 / 0.29 |

**HUPA-UCM · GRU**

| Fold | full | drop insulin | drop carbs | glucose only | drop glucose |
|---|---|---|---|---|---|
| 1 | 30.87 / 0.26 | 34.97 / 0.34 | 32.93 / 0.22 | 47.34 / 0.34 | 42.23 / 0.34 |
| 2 | 72.18 / 0.08 | 76.66 / 0.10 | 80.80 / 0.07 | 74.80 / 0.11 | 83.60 / 0.11 |
| 3 | 76.71 / 0.09 | 77.24 / 0.07 | 78.86 / 0.06 | 78.82 / 0.05 | 84.71 / 0.08 |
| 4 | 78.32 / 0.15 | 77.18 / 0.06 | 78.57 / 0.08 | 79.45 / 0.06 | 89.41 / 0.10 |
| 5 | 81.65 / 0.08 | 79.88 / 0.07 | 81.48 / 0.08 | 87.56 / 0.04 | 87.96 / 0.10 |
| mean | 67.9 / 0.13 | 69.2 / 0.13 | 70.5 / 0.10 | 73.6 / 0.12 | 77.6 / 0.14 |

**HUPA-UCM · Transformer**

| Fold | full | drop insulin | drop carbs | glucose only | drop glucose |
|---|---|---|---|---|---|
| 1 | 21.63 / 0.63 | 18.73 / 0.77 | 18.90 / 1.27 | 22.14 / 0.52 | 19.26 / 0.58 |
| 2 | 35.19 / 0.15 | 33.63 / 0.12 | 38.77 / 0.25 | 37.91 / 0.12 | 37.32 / 0.22 |
| 3 | 36.91 / 0.12 | 39.99 / 0.19 | 36.54 / 0.13 | 39.57 / 0.10 | 34.69 / 0.11 |
| 4 | 44.51 / 0.16 | 40.75 / 0.11 | 36.30 / 0.10 | 36.50 / 0.11 | 36.00 / 0.13 |
| 5 | 41.79 / 0.13 | 40.26 / 0.10 | 43.64 / 0.11 | 36.54 / 0.11 | 36.25 / 0.20 |
| mean | 36.0 / 0.24 | 34.7 / 0.26 | 34.8 / 0.37 | 34.5 / 0.19 | 32.7 / 0.25 |

**ReplayBG · GRU**

| Fold | full | drop insulin | drop carbs | glucose only | drop glucose |
|---|---|---|---|---|---|
| 1 | 21.57 / 0.06 | 19.21 / 0.04 | 20.37 / 0.04 | 16.97 / 0.02 | 17.71 / 0.04 |
| 2 | 18.07 / 0.05 | 20.51 / 0.05 | 18.31 / 0.04 | 17.64 / 0.02 | 18.07 / 0.06 |
| 3 | 15.81 / 0.05 | 17.74 / 0.03 | 17.15 / 0.03 | 20.38 / 0.02 | 16.47 / 0.03 |
| 4 | 19.40 / 0.03 | 21.70 / 0.03 | 17.30 / 0.02 | 28.00 / 0.03 | 33.04 / 0.03 |
| 5 | 18.25 / 0.05 | 17.40 / 0.03 | 24.19 / 0.04 | 17.28 / 0.16 | 17.49 / 0.03 |
| mean | 18.6 / 0.05 | 19.3 / 0.03 | 19.5 / 0.03 | 20.1 / 0.05 | 20.6 / 0.04 |

**ReplayBG · Transformer**

| Fold | full | drop insulin | drop carbs | glucose only | drop glucose |
|---|---|---|---|---|---|
| 1 | 6.95 / 0.08 | 13.02 / 0.05 | 8.70 / 0.07 | 7.76 / 0.06 | 9.59 / 1.04 |
| 2 | 12.98 / 0.06 | 17.96 / 0.05 | 8.29 / 0.06 | 9.12 / 0.05 | 9.18 / 0.05 |
| 3 | 9.73 / 0.08 | 8.52 / 0.06 | 9.37 / 0.06 | 8.19 / 0.07 | 8.25 / 0.08 |
| 4 | 7.67 / 0.07 | 10.49 / 0.08 | 7.82 / 0.06 | 9.65 / 0.05 | 13.23 / 0.06 |
| 5 | 8.08 / 0.05 | 8.95 / 0.06 | 12.24 / 0.05 | 8.27 / 0.04 | 7.63 / 0.05 |
| mean | 9.1 / 0.07 | 11.8 / 0.06 | 9.3 / 0.06 | 8.6 / 0.05 | 9.6 / 0.26 |

`infer_seconds` = wall time for the whole test fold. No per-epoch or peak-memory numbers in the XAI CSVs.

Post-hoc modifications (one channel at a time):

| Method | What happens |
|---|---|
| `occlusion_mean` | Replaced by training-set mean (zero after standardisation). |
| `occlusion_zero_raw` | Replaced by raw 0. For insulin/carbs: nothing delivered/eaten. For glucose: OOD stress test. |
| `permutation` | Whole 12-step trace swapped across test windows. |
| `temporal_shuffle` | 12 steps reordered inside the window; sum/mean/min kept. |
| `gaussian_noise` | Noise with that channel's training-set std added. |

LOCO subsets (retrained from scratch on the same fold):

| Subset | Channels kept | Removed |
|---|---|---|
| `full` | glucose, insulin, carbs | none |
| `drop_carbs` | glucose, insulin | carbs |
| `drop_insulin` | glucose, carbs | insulin |
| `glucose_only` | glucose | insulin + carbs |
| `drop_glucose` | insulin, carbs | glucose |

| Dataset | Windows | Patients | Hypo rate |
|---|---|---|---|
| simglucose | 28,868 | 28 | 31.6% |
| HUPA-UCM | 25,746 | 25 | 11.6% |
| ReplayBG | 6,579 | 21 | 8.5% |

Do not compare absolute AUPRC across datasets: rates differ.

## 2. Full-model baseline

Mean ± std AUPRC across five patient folds:

| Model | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|
| GRU | 0.937 ± 0.018 | 0.830 ± 0.096 | 0.826 ± 0.045 |
| Transformer | 0.931 ± 0.015 | 0.852 ± 0.084 | 0.841 ± 0.034 |

GRU matches the demo. Both models are far above the hypo rate on every dataset.

## 3. What moved the score

### Permutation

Delta AUPRC, permutation, mean ± std:

| Model | Channel | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | glucose | −0.606 ± 0.036 | −0.714 ± 0.077 | −0.738 ± 0.031 |
| GRU | insulin | −0.001 ± 0.002 | −0.003 ± 0.003 | −0.002 ± 0.003 |
| GRU | carbs | −0.008 ± 0.005 | −0.008 ± 0.011 | −0.000 ± 0.006 |
| Transformer | glucose | −0.604 ± 0.034 | −0.737 ± 0.065 | −0.753 ± 0.023 |
| Transformer | insulin | −0.002 ± 0.003 | −0.004 ± 0.004 | −0.003 ± 0.007 |
| Transformer | carbs | −0.013 ± 0.009 | −0.001 ± 0.002 | +0.012 ± 0.028 |

- Glucose dominates: drop ~0.60 on simglucose, ~0.71–0.75 on HUPA-UCM and ReplayBG; rank correlation of probabilities falls to ~0.00–0.05.
- Insulin and carbs: deltas inside fold noise; Spearman > 0.96; Prob_MAE ~0.01–0.03.
- Mean occlusion and raw zero on insulin/carbs give the same null result.

### Gaussian noise

| Model | Channel | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | insulin | −0.099 ± 0.046 | −0.111 ± 0.039 | −0.007 ± 0.006 |
| GRU | carbs | −0.084 ± 0.023 | −0.075 ± 0.039 | −0.065 ± 0.031 |
| Transformer | insulin | −0.018 ± 0.020 | −0.111 ± 0.062 | −0.032 ± 0.034 |
| Transformer | carbs | −0.025 ± 0.032 | −0.092 ± 0.078 | −0.029 ± 0.014 |

- Noise moves insulin/carbs; permutation of the same channels does not.
- Noise is a stability stress test, not a fair importance score for sparse event channels.
- Raw zero on glucose: AUPRC drop similar to mean occlusion, but Prob_MAE much larger (e.g. 0.77 vs 0.22 on HUPA-UCM GRU).

### Time order (glucose)

| Model | Modification | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | permutation | −0.606 ± 0.036 | −0.714 ± 0.077 | −0.738 ± 0.031 |
| GRU | temporal shuffle | −0.182 ± 0.059 | −0.352 ± 0.019 | −0.115 ± 0.019 |
| Transformer | permutation | −0.604 ± 0.034 | −0.737 ± 0.065 | −0.753 ± 0.023 |
| Transformer | temporal shuffle | −0.117 ± 0.039 | −0.300 ± 0.043 | −0.168 ± 0.023 |

- Level/identity of glucose does most of the work; time order still matters (most on HUPA-UCM, least on ReplayBG for GRU).
- GRU vs Transformer: same channel ranking; small gaps on time shuffle only.
- Time shuffle of insulin/carbs: Delta AUPRC < 0.01.

### LOCO

| Model | Subset | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | full | 0.937 ± 0.018 | 0.830 ± 0.096 | 0.826 ± 0.045 |
| GRU | drop insulin | 0.938 ± 0.018 | 0.837 ± 0.091 | 0.826 ± 0.044 |
| GRU | drop carbs | 0.938 ± 0.019 | 0.836 ± 0.092 | 0.824 ± 0.044 |
| GRU | glucose only | 0.937 ± 0.019 | 0.835 ± 0.089 | 0.837 ± 0.048 |
| GRU | drop glucose | 0.515 ± 0.108 | 0.140 ± 0.053 | 0.122 ± 0.056 |
| Transformer | full | 0.931 ± 0.015 | 0.852 ± 0.084 | 0.841 ± 0.034 |
| Transformer | drop insulin | 0.933 ± 0.018 | 0.850 ± 0.092 | 0.840 ± 0.040 |
| Transformer | drop carbs | 0.931 ± 0.019 | 0.853 ± 0.091 | 0.859 ± 0.041 |
| Transformer | glucose only | 0.933 ± 0.019 | 0.854 ± 0.086 | 0.861 ± 0.040 |
| Transformer | drop glucose | 0.476 ± 0.080 | 0.139 ± 0.049 | 0.117 ± 0.052 |

Delta AUPRC for `drop_glucose`:

| Model | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|
| GRU | −0.422 ± 0.099 | −0.690 ± 0.071 | −0.704 ± 0.030 |
| Transformer | −0.455 ± 0.078 | −0.713 ± 0.055 | −0.724 ± 0.050 |

- Drop insulin / carbs / both: AUPRC stays at full-model level. Glucose-only is enough.
- Drop glucose: large loss. On HUPA-UCM / ReplayBG, insulin+carbs alone are near no-skill. On simglucose they still reach ~0.48–0.52 (schedule signal).
- Permutation and LOCO agree on insulin/carbs (unused and unnecessary). On HUPA/ReplayBG they also agree on glucose. On simglucose: permutation drop 0.61 vs LOCO drop 0.42 — the trained net is glued to glucose; a new net can recover some score from the meal schedule.

![Post-hoc Delta AUPRC](/media/xai-posthoc-delta-auprc.png)

![Permutation versus LOCO](/media/xai-loco-vs-permutation.png)

![Time order versus channel identity](/media/xai-temporal-vs-magnitude.png)


## 4. What this gives for XAI

- Reference ranking: glucose >> insulin ≈ carbs ≈ 0. Local methods (SHAP, IG, attention) that disagree are unfaithful for these nets.
- Reliance (permutation) and necessity (LOCO) mostly agree: use glucose; do not need insulin/carbs. Simulator exception: reliance on glucose > uniqueness of glucose as signal.
- Fair channel check: permutation / time shuffle. Zero-fill and large noise are sensitivity probes, not importance scores.
- Practical: for this next-hour label, glucose-only matches the 3-channel model. That does not say insulin/meals are irrelevant physiologically — only that their logged columns add no ranking gain once CGM is in the window.

  ## Plan to do

Reuse xai pipeline; replace GroupKFold with time_split (80/20, drop patients with test tail < 24 windows).


  

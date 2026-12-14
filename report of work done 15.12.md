# Channel importance on a chronological time split (short)

Same channel study as `docs/xai-channel-results.md`, on the per-patient time split from `glucose-demo.ipynb` instead of `GroupKFold(5)`. Notebook: `xai-channel-timesplit.ipynb`. Question: do insulin and carbohydrates start to matter once the network has seen the earlier days of the same person?

Label: hypoglycaemia in the next hour (minimum glucose below 70 mg/dL). Window: past hour on a 5-minute grid (12 steps). Channels:

| Index | Channel | What it is |
|---|---|---|
| 0 | glucose | CGM glucose, mg/dL |
| 1 | insulin | Insulin in the 5-minute bin, U |
| 2 | carbs | Carbohydrates in the 5-minute bin, g |

Two separate questions:

- **Model reliance.** Network fixed; one test channel is modified.
- **Data necessity.** A new network trained without that channel (LOCO).

`Delta AUPRC` = variant − full model on the same cut. One cut per dataset, so there is no fold standard deviation. For stochastic probes the spread across 5 seeds is usually under 0.01 AUPRC.

## 1. Protocol

- Datasets: `generated-datasets/simglucose/simglucose.csv`, `generated-datasets/hupa/hupa.csv`, `generated-datasets/replaybg/replaybg.csv`.
- **Time split:** sort by patient and time; first 80% of each patient's windows train, last 20% test; drop a patient if the test tail is shorter than 24 windows.
- GRU: 1 layer, 16 units, 30 epochs. Tiny Transformer: 1 layer, 2 heads, width 32, mean pool, 10 epochs. Same loss, optimiser, batch size, and seed as the demo. Inference in `eval` mode.
- Extra probe vs the GroupKFold run: `within_patient_permutation` (swap a channel only inside one patient's test windows).

| Method | What happens |
|---|---|
| `occlusion_mean` | Replaced by training-set mean (zero after standardisation). |
| `occlusion_zero_raw` | Replaced by raw 0. For insulin/carbs: nothing delivered/eaten. For glucose: OOD stress test. |
| `permutation` | Whole 12-step trace swapped across all test windows. |
| `within_patient_permutation` | Same swap, only among windows of the same patient. |
| `temporal_shuffle` | 12 steps reordered inside the window; sum/mean/min kept. |
| `gaussian_noise` | Noise with that channel's training-set std added. |

| Dataset | Train | Test | Patients | Dropped | Test hypo rate |
|---|---|---|---|---|---|
| simglucose | 23,100 | 5,768 | 28 | 0 | 33.0% |
| HUPA-UCM | 20,595 | 5,151 | 25 | 0 | 12.4% |
| ReplayBG | 5,189 | 1,295 | 20 | 1 | 8.8% |

Do not compare absolute AUPRC across datasets: rates differ.

## 2. Full-model baseline

| Model | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|
| GRU | 0.948 | 0.854 | 0.809 |
| Transformer | 0.943 | 0.877 | 0.864 |

GRU matches the time column of `media/auprc-protocols.csv`. Transformer matches simglucose; HUPA-UCM is 0.877 against 0.880 in that file, ReplayBG 0.864 against 0.854, because this run scores the Transformer in `eval` mode.

Full-model fit time: simglucose GRU 61 s, Transformer 54 s; HUPA-UCM GRU 48 s, Transformer 25 s; ReplayBG GRU 13 s, Transformer 6 s.

## 3. What moved the score

### Permutation

Delta AUPRC, pooled permutation:

| Model | Channel | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | glucose | −0.605 | −0.731 | −0.717 |
| GRU | insulin | −0.002 | −0.009 | −0.003 |
| GRU | carbs | −0.014 | −0.003 | +0.002 |
| Transformer | glucose | −0.600 | −0.755 | −0.774 |
| Transformer | insulin | −0.002 | −0.007 | +0.002 |
| Transformer | carbs | −0.015 | −0.001 | +0.000 |

- Glucose dominates: drop ~0.60 on simglucose (64% of AUPRC), ~0.72–0.77 on HUPA-UCM and ReplayBG (86–90%). Spearman of probabilities falls to ~0.06 / ~0.00 / ~0.00.
- Insulin and carbs: deltas of a few thousandths; Spearman > 0.95; Prob_MAE ~0.01–0.03.
- Mean occlusion and raw zero on insulin/carbs give the same null result.

### Within-patient permutation (glucose)

| Model | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|
| GRU | −0.355 | −0.702 | −0.681 |
| Transformer | −0.347 | −0.726 | −0.740 |

- On simglucose a within-person swap is milder than a pooled swap (−0.35 against −0.60): virtual days look alike.
- On HUPA-UCM and ReplayBG it is almost as destructive as the pooled swap. One hour is not a copy of that person's other hours.
- Insulin and carbs stay null. Mixing other people's doses was not hiding within-person reliance.

### Gaussian noise

| Model | Channel | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | insulin | −0.100 | −0.118 | −0.008 |
| GRU | carbs | −0.103 | −0.159 | −0.079 |
| Transformer | insulin | −0.014 | −0.191 | −0.029 |
| Transformer | carbs | −0.004 | −0.138 | −0.027 |

- Noise moves insulin/carbs; permutation of the same channels does not.
- Noise is a stability stress test, not a fair importance score for sparse event channels.
- Raw zero on glucose: AUPRC drop similar to mean occlusion, but Prob_MAE much larger (HUPA-UCM GRU 0.753 vs 0.236).

### Time order (glucose)

| Model | Modification | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | permutation | −0.605 | −0.731 | −0.717 |
| GRU | temporal shuffle | −0.155 | −0.337 | −0.094 |
| Transformer | permutation | −0.600 | −0.755 | −0.774 |
| Transformer | temporal shuffle | −0.095 | −0.268 | −0.179 |

- Level/identity of glucose does most of the work. Time order matters most on HUPA-UCM and least on ReplayBG for the GRU. Spearman after a glucose time shuffle stays in 0.72–0.91.
- Same channel ranking for GRU and Transformer.
- Time shuffle of insulin/carbs: Delta AUPRC under 0.02.

### LOCO

| Model | Subset | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | full | 0.948 | 0.854 | 0.809 |
| GRU | drop insulin | 0.948 | 0.863 | 0.806 |
| GRU | drop carbs | 0.947 | 0.866 | 0.808 |
| GRU | glucose only | 0.947 | 0.861 | 0.824 |
| GRU | drop glucose | 0.599 | 0.172 | 0.127 |
| Transformer | full | 0.943 | 0.877 | 0.864 |
| Transformer | drop insulin | 0.943 | 0.877 | 0.866 |
| Transformer | drop carbs | 0.943 | 0.847 | 0.871 |
| Transformer | glucose only | 0.942 | 0.879 | 0.871 |
| Transformer | drop glucose | 0.436 | 0.171 | 0.113 |

Delta AUPRC for `drop_glucose`:

| Model | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|
| GRU | −0.350 | −0.682 | −0.681 |
| Transformer | −0.507 | −0.706 | −0.751 |

- Drop insulin / carbs / both: AUPRC stays at the full-model level. Glucose-only is enough.
- HUPA-UCM Transformer `drop_carbs` is −0.030, but `glucose_only` on the same cut is +0.002. One split, not a new ranking.
- Drop glucose: large loss. HUPA-UCM 0.17 against a 12.4% rate. ReplayBG 0.11–0.13 against 8.8%. simglucose still has a schedule signal (GRU 0.599, Transformer 0.436), far below the glucose model.

![Post-hoc Delta AUPRC](/media/xai-timesplit-posthoc-delta-auprc.png)

![Permutation versus LOCO](/media/xai-timesplit-loco-vs-permutation.png)

![Time order versus channel identity](/media/xai-timesplit-temporal-vs-magnitude.png)


## 4. Time split vs GroupKFold(5)

| Model | Protocol | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | GroupKFold | 0.937 ± 0.018 | 0.830 ± 0.096 | 0.826 ± 0.045 |
| GRU | time split | 0.948 | 0.854 | 0.809 |
| Transformer | GroupKFold | 0.931 ± 0.015 | 0.852 ± 0.084 | 0.841 ± 0.034 |
| Transformer | time split | 0.943 | 0.877 | 0.864 |

Permutation Delta AUPRC, glucose:

| Model | Protocol | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | GroupKFold | −0.606 ± 0.036 | −0.714 ± 0.077 | −0.738 ± 0.031 |
| GRU | time split | −0.605 | −0.731 | −0.717 |
| Transformer | GroupKFold | −0.604 ± 0.034 | −0.737 ± 0.065 | −0.753 ± 0.023 |
| Transformer | time split | −0.600 | −0.755 | −0.774 |

LOCO AUPRC without glucose:

| Model | Protocol | simglucose | HUPA-UCM | ReplayBG |
|---|---|---|---|---|
| GRU | GroupKFold | 0.515 ± 0.108 | 0.140 ± 0.053 | 0.122 ± 0.056 |
| GRU | time split | 0.599 | 0.172 | 0.127 |
| Transformer | GroupKFold | 0.476 ± 0.080 | 0.139 ± 0.049 | 0.117 ± 0.052 |
| Transformer | time split | 0.436 | 0.171 | 0.113 |

- Driver-blindness survives. Seeing the same person's past does not make raw insulin or carbohydrate impulses necessary or used. Cross-patient heterogeneity is not why these networks ignore the logs at a 1-hour horizon.
- The only personal-history lift is simglucose GRU without glucose: 0.515 ± 0.108 to 0.599 (about one GroupKFold standard deviation, still far below 0.948). The Transformer does not rise (0.476 to 0.436). HUPA-UCM and ReplayBG without glucose stay near the test rate on both protocols.
- Glucose time-shuffle keeps the old pattern: largest on HUPA-UCM, smallest on ReplayBG GRU.
- `glucose_only` matches `full` on both protocols.

![GroupKFold against time split](/media/xai-protocol-comparison-gkf-vs-time.png)

## 5. What this gives for XAI

- Reference ranking is unchanged: glucose, then a gap, then insulin ≈ carbs ≈ 0. A local method (SHAP, IG, attention) that disagrees is unfaithful on this split too.
- Fair checks: pooled permutation, within-patient permutation, time shuffle, and LOCO. Zero-fill and large noise are sensitivity probes.
- Next modelling step is unchanged. Raw impulses do not buy AUPRC once the past hour of CGM is in the window, even for a known patient. A processed dose (IOB/COB), a longer horizon, or local explanations are the open questions. Another pass over these raw columns is not.

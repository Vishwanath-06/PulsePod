# PulsePod — Research & Benchmark Log (v2 Multi-Class & Multi-Label)

This directory contains the reproducible preprocessing, training, and benchmarking pipeline behind **PulsePod v2**, replacing the legacy binary beat-level prototype with leak-free, clinically grounded multi-class and multi-label pipelines across **MIT-BIH** and **PTB-XL**.

## Pipeline Overview

| Step | Notebook | Purpose | Split Protocol (Zero Patient Leakage) |
| --- | --- | --- | --- |
| 1 | `01_eda_and_split_verification.ipynb` | Audits PhysioNet MIT-BIH v1.0.0 & PTB-XL v1.0.1, verifies `MLII` lead indices (fixing record `114` ch1 swap), filters non-beat `.atr` artifacts, and checks multi-label co-occurrence. | Verifies zero patient overlap before preprocessing |
| 2 | `02_preprocess_datasets.ipynb` | Applies 4th-order zero-phase Butterworth bandpass filtering (`0.5–40 Hz`), per-beat/per-lead z-score normalization, padded `288`-sample MIT-BIH beat windows (`360 Hz`) + causal RR features, and `100 Hz` 12-lead PTB-XL tensors. | Exports leak-free `float32` splits + `preprocessing_summary.json` |
| 3 | `03_train_mitbih_aami_v2.ipynb` | **Track A (Beat Arrhythmia):** Trains `ECGResNet1D`, chronological intra-patient `ECG_CNNLSTM`, and `ECG_SNN` (`snntorch`, 16 steps) with 8 patient-invariant RR features, true random crops (no `np.roll` wrap), and tempered class weights `(1.0, 2.5, 1.5, 1.2)`. | de Chazal inter-patient **DS1** (18 Train / 4 Val) → **DS2** (22 Test, 49,684 beats; paced records excluded) |
| 4 | `04_train_ptbxl_multilabel.ipynb` | **Track B (Clinical & Wearable Screening):** Trains `PTBXLResNet1D` (SE-ResNet), `PTBXL_CNNLSTM` (Conv1D + BiLSTM + Attention), and `PTBXL_SNN` (12 steps) with `BCEWithLogitsLoss` on both `12-lead` and `Lead-II` inputs. | Official patient-stratified `strat_fold`: **Folds 1–8** Train / **Fold 9** Val + threshold tuning / **Fold 10** Test (2,163 records) |
| 5 | `05_benchmark_comparison.ipynb` | Aggregates both JSON benchmark logs, profiles real CPU streaming latency across all 8 exported checkpoints, and renders comparison charts. | Read-only evaluation over exported artifacts |

---

## Track A — MIT-BIH AAMI 4-Class (`N, S, V, F`) Inter-Patient DS2 Results

| Model | Params | Train_Min | DS2_Acc | NSV_F1 | Macro_F1 | N_F1 | S_F1 | V_F1 | F_F1 | S_Se/+P | V_Se/+P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ECG_SNN | 31610 | 3.4300 | 0.9260 | 0.8024 | 0.6080 | 0.9617 | 0.6130 | 0.8325 | 0.0248 | 0.524/0.738 | 0.940/0.747 |
| Ensemble_3Model | 331250 | 8.0600 | 0.9581 | 0.7858 | 0.5916 | 0.9806 | 0.4555 | 0.9214 | 0.0089 | 0.333/0.722 | 0.947/0.897 |
| Ensemble_CNNLSTM+SNN (0.95/0.05) | 230526 | 7.0200 | 0.9570 | 0.7757 | 0.5961 | 0.9797 | 0.4187 | 0.9286 | 0.0575 | 0.305/0.665 | 0.933/0.924 |
| ECG_CNNLSTM | 198916 | 3.5900 | 0.9569 | 0.7754 | 0.5959 | 0.9797 | 0.4186 | 0.9279 | 0.0575 | 0.306/0.660 | 0.932/0.924 |
| ECGResNet1D | 100724 | 1.0400 | 0.9305 | 0.6999 | 0.5249 | 0.9719 | 0.3966 | 0.7311 | 0.0000 | 0.304/0.571 | 0.959/0.591 |

## Track B — PTB-XL 5-Superclass (`NORM, MI, STTC, CD, HYP`) Multi-Label Fold 10 Results

| Model | Mode | Params | Train_Min | Macro_AUROC | Macro_AUPRC | Macro_F1 | Subset_Acc | NORM | MI | STTC | CD | HYP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ensemble_3Model_12lead | 12lead | 1775933 | 11.4900 | 0.9151 | 0.7875 | 0.7244 | 0.5821 | 0.9444 | 0.9256 | 0.9373 | 0.9241 | 0.8444 |
| Pair_CNNLSTM+SNN_12lead (0.80/0.20) | 12lead | 767144 | 7.9100 | 0.9147 | 0.7842 | 0.7218 | 0.5908 | 0.9440 | 0.9248 | 0.9352 | 0.9239 | 0.8456 |
| PTBXL_CNNLSTM_12lead | 12lead | 635102 | 2.9900 | 0.9137 | 0.7801 | 0.7199 | 0.5834 | 0.9432 | 0.9226 | 0.9331 | 0.9250 | 0.8444 |
| PTBXLResNet1D_12lead | 12lead | 1008789 | 3.5800 | 0.9060 | 0.7726 | 0.7093 | 0.5515 | 0.9382 | 0.9169 | 0.9319 | 0.9191 | 0.8237 |
| PTBXL_SNN_12lead | 12lead | 132042 | 4.9200 | 0.9042 | 0.7694 | 0.7049 | 0.5650 | 0.9376 | 0.9148 | 0.9296 | 0.9112 | 0.8279 |
| Pair_CNNLSTM+SNN_lead_II (0.65/0.35) | lead_II | 756584 | 4.7500 | 0.8506 | 0.6672 | 0.6364 | 0.4757 | 0.9032 | 0.8262 | 0.8775 | 0.8750 | 0.7708 |
| PTBXL_CNNLSTM_lead_II | lead_II | 629822 | 1.2600 | 0.8496 | 0.6652 | 0.6360 | 0.4591 | 0.9032 | 0.8239 | 0.8754 | 0.8737 | 0.7719 |
| Ensemble_3Model_lead_II | lead_II | 1760093 | 5.9600 | 0.8496 | 0.6655 | 0.6322 | 0.4669 | 0.9023 | 0.8259 | 0.8797 | 0.8720 | 0.7680 |
| PTBXLResNet1D_lead_II | lead_II | 1003509 | 1.2100 | 0.8412 | 0.6525 | 0.6181 | 0.4434 | 0.8971 | 0.8175 | 0.8783 | 0.8591 | 0.7541 |
| PTBXL_SNN_lead_II | lead_II | 126762 | 3.4900 | 0.8404 | 0.6526 | 0.6200 | 0.4623 | 0.8964 | 0.8176 | 0.8729 | 0.8626 | 0.7524 |

## Edge Deployment & Real-Time CPU Latency Profile

| Track | Model | Role | Params | Size_KB | Primary_Metric | CPU_p50_ms | CPU_p95_ms | RT_Budget_ms | RT_Headroom_x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MIT-BIH | ECG_SNN | edge_low_power_primary | 31610 | 144.8000 | NSV-F1=0.8024 | 29.3600 | 36.5100 | 800.0000 | 27.2000 |
| MIT-BIH | ECG_CNNLSTM | high_accuracy_clinical_sequence | 198916 | 799.3000 | NSV-F1=0.7754 | 3.8000 | 5.2000 | 800.0000 | 210.5000 |
| PTB-XL (12lead) | PTBXLResNet1D_12lead | clinical_12lead_ensemble_member | 1008789 | 3991.1000 | AUROC=0.9060 | 3.9700 | 4.7700 | 10000.0000 | 2518.9000 |
| PTB-XL (12lead) | PTBXL_CNNLSTM_12lead | clinical_12lead_primary | 635102 | 2513.1000 | AUROC=0.9137 | 8.4000 | 9.3900 | 10000.0000 | 1190.5000 |
| PTB-XL (12lead) | PTBXL_SNN_12lead | clinical_12lead_edge_snn | 132042 | 534.5000 | AUROC=0.9042 | 25.0600 | 33.8900 | 10000.0000 | 399.0000 |
| PTB-XL (lead_II) | PTBXLResNet1D_lead_II | wearable_leadII_ensemble_member | 1003509 | 3970.6000 | AUROC=0.8412 | 3.8000 | 4.3200 | 10000.0000 | 2631.6000 |
| PTB-XL (lead_II) | PTBXL_CNNLSTM_lead_II | wearable_leadII_primary | 629822 | 2492.5000 | AUROC=0.8496 | 8.7900 | 9.4900 | 10000.0000 | 1137.7000 |
| PTB-XL (lead_II) | PTBXL_SNN_lead_II | wearable_leadII_edge_snn | 126762 | 514.0000 | AUROC=0.8404 | 26.1600 | 30.3600 | 10000.0000 | 382.3000 |

## Key Findings

1. **Neuromorphic SNN Efficiency:** On Track A, the `31.6k`-parameter `ECG_SNN` (`148 KB`) achieved the highest single-model clinical `NSV-F1` (`0.8024`) and 4-class Macro-F1 (`0.6080`)—generalizing better across unseen patients than a 3× larger `ECGResNet1D`. On Track B, `PTBXL_SNN` (`~130k` params, `~530 KB`) matched `1.0M`-parameter `PTBXLResNet1D` within `0.002` AUROC across both 12-lead and Lead-II modes.
2. **Chronological Context Matters:** Fixing cross-patient shuffling and enforcing strict intra-patient 10-beat sequences lifted `ECG_CNNLSTM` to `95.69%` DS2 accuracy and `0.9279` V-beat F1; on PTB-XL, `PTBXL_CNNLSTM` led both 12-lead (`0.9137` AUROC) and Lead-II (`0.8496` AUROC).
3. **Quantified 12-Lead vs. Single-Lead Gap:** Moving from 12-lead clinical ECG to single-lead wearable (`Lead II`) reduces Macro-AUROC from `0.9137` to `0.8496`, driven primarily by `MI` (`0.923 → 0.824`) and `HYP` (`0.844 → 0.772`), which depend on precordial leads `V1–V6`.

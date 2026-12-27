<div align="center">

# PulsePod
### End-to-End Deep, State-Space & Neuromorphic ECG Diagnostics — From Inter-Patient Arrhythmia Tracking to Calibrated 12-Lead Screening, Multi-Site External Validation & O(1) Causal Streaming
**Deep Learning • Structured State-Space Models (S4D) • Native-Time Spiking-S4D • SRAM-Aware Energy & INT8 PTQ • Zero-Shot Multi-Hospital Validation • 60 FPS Live Monitor**

[![Python](https://img.shields.io/badge/Python-3.10%2B-1A73E8?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![snnTorch](https://img.shields.io/badge/snnTorch-0.9.4%2B-0284C7)](https://snntorch.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Release](https://img.shields.io/github/v/release/Vishwanath-06/PulsePod?label=Release&color=059669&style=flat)](https://github.com/Vishwanath-06/PulsePod/releases/latest)
[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/vishwanath-06/pulsepod?utm_source=readme&utm_medium=badge)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A)](LICENSE)

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#evolution-v1--v2--v3--v4--v41">Evolution</a> •
  <a href="#live-60-fps-dashboard">Live App</a> •
  <a href="#v4-benchmarks--controlled-neuromorphic-studies">Benchmarks &amp; Ablations</a> •
  <a href="#zero-shot-external-validation-physionet-2021-n--55496">External Validation</a> •
  <a href="#energy-sram-accounting-calibration--triage">Energy, SRAM &amp; Triage</a> •
  <a href="#architecture--pipeline">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#project-structure">Structure</a>
</p>

> **Disclaimer:** PulsePod is an academic and engineering research prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient care.

</div>

---

## Overview

**PulsePod** is a reproducible, leak-free cardiac ECG classification, neuromorphic benchmarking, and causal edge-streaming framework spanning **MIT-BIH**, **PTB-XL**, and **3 unseen PhysioNet Challenge 2021 hospital cohorts (55,496 12-lead ECGs)** across three operational tracks with strict zero patient overlap between training, validation, and test splits:

1. **Track A — Beat-Level Arrhythmia Classification (MIT-BIH, AAMI EC57 4-Class: `N, S, V, F`):** Evaluated under the strict **de Chazal inter-patient protocol** (`DS1 → DS2`, 49,684 unseen test beats), combining beat morphology with 8 patient-invariant causal RR-interval features.
2. **Track B — 10-Second Multi-Label Clinical & Wearable Screening (PTB-XL + External PhysioNet 2021, 5 Superclasses: `NORM, MI, STTC, CD, HYP`):** Trained on official PTB-XL **Folds 1–8**, tuned/calibrated on **Fold 9**, evaluated once on **Fold 10** (2,163 records), and stress-tested zero-shot on **Chapman–Shaoxing** (10,247), **Ningbo** (34,905), and **Georgia** (10,344) across **12-lead clinical** and **single-lead (`Lead II`) wearable** tracks with pre-registered 5-seed and 10-seed controlled ablations.
3. **Track C — Real-Time O(1) Causal Streaming (`UniS4D` TorchScript JIT):** Sample-by-sample recurrent diagonal state-space execution with online 4th-order IIR filtering (`0.2–45 Hz`), constant **`~129 KB`** live state RAM, sub-millisecond CPU step latency, and exact FFT ↔ JIT mathematical parity (`max |FFT − JIT| ~ 1e-7`).

### Headline Highlights (v4.1)
* **Cross-Family SOTA Ensembles (`CNN + SSM + Spiking-SSM`):**
  * **12-Lead Clinical (`Ens_12L_S4+A3+S3TTA`):** **`0.9351 ± 0.0003`** PTB-XL Fold-10 Macro-AUROC across 3 seeds (`0.40 BiS4D + 0.51 Inception1D + 0.09 Spiking-S4D`), transferring zero-shot to **`0.9284 / 0.9371`** on Chapman–Shaoxing and **`0.9306 / 0.9392`** on Ningbo (Primary / Broad SNOMED mappings).
  * **Lead-II Wearable (`Ens_L2_L1+L2+LS3`):** **`0.8624 ± 0.0012`** PTB-XL Fold-10 Macro-AUROC across 3 seeds (`0.55 Inception1D + 0.405 CNN-LSTM + 0.045 Spiking-S4D`), topping **5/6** external Lead-II site × label-map evaluations (`0.9003` Chapman Primary, `0.8663` Ningbo Primary, `0.8062` Georgia Primary).
* **Pre-Registered Fair 2×2 & 10-Seed Neuromorphic Validation:**
  * **12-Lead Fair 2×2 (`n=5` seeds, equal Fold-9 HP grid):** Training recipe (`2.5s + 7-crop TTA` vs. `full 10s`) drives **`+0.0043–0.0055`** AUROC (`p < 0.001`)—over 2× the architecture gap. Under `2.5s+TTA7`, `Spiking-S4D` beats `MultiScale-SNN` (**`0.9277` vs. `0.9253`**, `Δ = +0.0024`, 5/5 wins, patient-bootstrap `p = 0.005`); on full 10s they are statistically tied (`0.9222` vs. `0.9210`, `p = 0.240`).
  * **Lead-II 10-Seed Matched Study (`n=10` seeds, 35 epochs, zero drops):** `LS3_SpikingS4D` significantly outperforms `L3_MultiScaleSNN` (**`0.8543 ± 0.0030` vs. `0.8503 ± 0.0016`**, `Δ = +0.0040`, 8/10 wins, paired `t = +3.02`, `p = 0.0145`, `CD +0.0070`, `HYP +0.0087`, `ECE_Post 0.0264 vs. 0.0315`), and holds **6/6** externally across all 3 unseen hospitals.
* **Spike-Free ReLU Twins, SRAM-Aware 45 nm Accounting & Lossless INT8 PTQ:**
  * Replacing LIF spikes with matched-parameter ReLU twins isolates the exact binary spiking tax: **`−0.0022`** AUROC on S4D (`0.9277` vs. `0.9299`, `−20.3%` est. compute) and **`−0.0031`** on MultiScale (`0.9253` vs. `0.9285`, `−29.2%` est. compute), while spiking improves raw pre-scaling ECE on **4/5 seeds** in both families.
  * **SRAM-Aware Accounting Reveal:** Adding 45 nm local SRAM weight/state accesses reverses the FP32 `T=12` SNN vs. CNN advantage (`MultiScale-SNN T=12` jumps from `0.0710 → 0.1474 mJ`, exceeding its more accurate `T=1` ReLU CNN twin at `0.1072 mJ`). Meanwhile, **zero-training crop reduction (`k=7 → k=3`)** on dense-stem `Spiking-S4D` cuts estimated compute by **57%** (`0.2571 → 0.1102 mJ`) with only **`−0.0010`** AUROC loss—strictly outperforming depthwise-stem retraining (`0.9199` at `0.1056 mJ`). **INT8 PTQ is lossless** (`|Δ| ≤ 0.0001` across all 9 evaluated configs).
* **Calibration, Triage & O(1) Causal Wearable Streaming:** Fold-9 temperature scaling lowers ECE with zero AUROC drift and transfers zero-shot across external sites with aligned prevalence. Routing the top 20% highest-entropy ECGs to a cardiologist lifts automated Fold-10 AUROC to **`>0.943`** (12-Lead) and **`>0.870`** (Lead-II). `UniS4DStreamer` (TorchScript JIT) executes in **`~651 µs`/sample** on single-thread CPU (`~15×` faster than 100 Hz real time) in **`~129 KB`** live state RAM.

---

## Evolution: v1 → v2 → v3 → v4 → v4.1

| Release | Scope & Datasets | Signal & Split Protocol | Key Models & Verified Held-Out Result | Dashboard & Runtime |
| :--- | :--- | :--- | :--- | :--- |
| **`v1.0`** *(archived)* | Binary Normal vs. Abnormal beats (MIT-BIH + PTB-XL, 61,126 test beats) | `187`-sample NeuroKit2 windows, stratified beat split | 2-layer CNN (`87%`), 50-step SNN (`85%`), CNN-LSTM (`75%`) | Beat-by-beat `st.rerun()` Matplotlib simulator |
| **`v2.0`** | **Track A:** MIT-BIH AAMI 4-class (`N, S, V, F`)<br>**Track B:** PTB-XL 5-superclass (`12L` & `L2`) | Zero patient leakage: de Chazal `DS1 → DS2`; official PTB-XL `1–8 / 9 / 10`; `0.5–40 Hz`, per-lead z-score | **MIT-BIH:** `ECG_SNN` **`0.8024` NSV-F1**, `ECG_CNNLSTM` **`95.69%` Acc**<br>**PTB-XL v2:** `0.9137` 12L / `0.8496` L2 AUROC | Self-contained `.pt` deploy bundles |
| **`v3.0`** | **Track A (v2)** + **Track B v3** (`12L` & `L2`) | **`GlobalMV`** train-fitted mV scaling + `0.2–45 Hz` filter + `2.5s` multi-crop & 7-crop TTA | **PTB-XL 12L:** `Inception1D` **`0.9315`**, `MultiScaleSNN` **`0.9193`**, Ens **`0.9336`** (`HYP +0.0625`)<br>**PTB-XL L2:** Ens **`0.8619`** | 60 FPS HTML5 Canvas Monitor (`src/inference_v3.py`) |
| **`v4.0`** | **Tracks A + B + C** (`BiS4D`, `UniS4D`, `Spiking-S4D`) | Pure-PyTorch **S4D**, native-time **Spiking-S4D**, Fold-9 temp scaling, entropy triage, **3-seed stability** | **12L Ens:** **`0.9351 ± 0.0003`** AUROC (`ECE 0.027`)<br>**L2 Ens:** **`0.8624 ± 0.0012`** AUROC<br>**UniS4D JIT:** O(1)/sample, **`~129 KB`** RAM | **3-View 60 FPS Live Monitor (`app.py` + `src/inference_v4.py`)** |
| **`v4.1`** *(current)* | **Pre-Registered Controlled Ablations (Items 1–4, Phase A2) + External PhysioNet 2021 (`N = 55,496`)** | 5-seed fair 2×2 & ReLU twins; 10-seed matched Lead-II; 45 nm Compute+SRAM & INT8 PTQ; zero-shot 3-hospital validation (Chapman, Ningbo, Georgia) | **Fair 2×2 (TTA7):** `Spiking-S4D` **`0.9277`** vs `MS-SNN` `0.9253` (`p=0.005`)<br>**Lead-II (n=10):** `LS3` **`0.8543`** vs `L3` `0.8503` (`p=0.0145`)<br>**External 12L Ens:** **`0.9284/0.9371`** Chapman, **`0.9306/0.9392`** Ningbo, **`0.8642`** Georgia | Reproducible Kaggle pipeline (`10a`–`10f`) + CRC-verified archives & frozen SNOMED maps |

---

## Live 60 FPS Dashboard

PulsePod pairs `src/inference_v4.py` with a zero-flicker, 60 FPS HTML5 Canvas workspace embedded inside Streamlit (`app.py`). All 16+ `.pt` checkpoints under `models/` are auto-discovered recursively with embedded scalers, Fold-9 thresholds, and per-class temperatures.

### View A — Beat Arrhythmia Monitor (MIT-BIH · AAMI 4-Class)
* **60 FPS Streaming Strip & Inference Gate:** Play/Pause, `0.5x / 1x / 2x / 5x` speed, `5s / 10s / 15s` window width, clinical pink ECG grid toggle, time scrubber, **Jump to Next Abnormal →**, and interactive beat tooltips.
* **Synchronized Live PyTorch Neural Telemetry (`forward_with_trace()`):** Real 12-neuron × 16-step LIF spike rasters + membrane potential $V(t)$ for `ECG_SNN`; 16-channel Conv1D energies + 10-beat causal LSTM hidden-state norms $\|h_t\|$ for `ECG_CNNLSTM`; live 2-model consensus bars for the ensemble.
* **Accumulating Analytics:** Live KPI counters (`N, S, V, F` + BPM), sliding RR Interval Tachogram, click-to-jump Flagged Beats table with CSV export, and live 4×4 Confusion Matrix.

### View B — 10-Second Diagnostic Screening (PTB-XL v4 · 12-Lead & Lead-II)
* **Auto-Wired Cross-Family Champion Ensembles:** Automatically surfaces **`★ Ensemble v4 12-Lead (S4+A3+S3TTA)`** and **`★ Ensemble v4 Lead-II (L1+L2+LS3)`** alongside every individual `BiS4D`, `Spiking-S4D`, `UniS4D`, `Inception1D`, `CNN-LSTM`, and `MultiScaleSNN` checkpoint.
* **Calibration & Selective Cardiologist Triage:** Sidebar **Fold-9 Temperature Calibration** toggle and **Entropy Referral Threshold** slider drive a live triage banner (`HIGH_CONFIDENCE_AUTO` / `MODERATE` / `HIGH_UNCERTAINTY_REFER`) displaying predictive entropy $H$ and cross-family epistemic variance.
* **Cross-Family Votes, Spiking Sparsity & 7-Crop TTA Scan:** Inspect per-family calibrated member votes (`CNN • SSM • Spiking-SSM`), native-time `Spiking-S4D` layer-wise LIF firing sparsity, live **`GlobalMV` vs. `PerLeadZ`** ablation deltas, and animated 7-crop TTA sweeps across both **Lead II** and **12-Lead 4×3 Grid** views.

### View C — Causal Streaming Monitor (`UniS4D` TorchScript JIT)
* **Zero-Lookahead Sample-by-Sample Execution:** Streams 100 Hz ECG samples through the online causal 4th-order IIR filter (`0.2–45 Hz`), `GlobalMV` scaler, and JIT-compiled `FastStreamingStep` kernel (`S2_UniS4D_Streaming` or `LS2_UniS4D_LeadII_Streaming`).
* **Real-Time Trajectories & Parity Verification:** Animates the causal ECG reveal alongside live 5-superclass probability trajectories ($t = 0 \to 10\text{s}$), live predictive entropy decay, constant state RAM (`~129 KB`), measured JIT `µs/sample` latency, and a one-click **Verify FFT ↔ JIT Parity** check.

### Live Dashboard Walkthrough

**Part 1 — Core 60 FPS Monitor (MIT-BIH SNN/CNN-LSTM + PTB-XL v3 GlobalMV & 7-Crop TTA)**

https://github.com/user-attachments/assets/da214702-b78e-43e2-b7db-f1cf8034b1e3

**Part 2 — PulsePod v4 Upgrade (BiS4D, Spiking-S4D, Calibration, Entropy Triage & O(1) UniS4D JIT Streaming)**

https://github.com/user-attachments/assets/abe443b3-7bbb-4b52-87d4-d8f9aadc35d4

---

## v4 Benchmarks & Controlled Neuromorphic Studies

### 1. Cross-Family Core Summary (PTB-XL Fold 10, `N = 2,163`)

| Track | Model / Ensemble | Family Mix | Macro-AUROC | Calibration (Raw → Temp-Scaled) | Highlight / Triage |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **12-Lead Clinical** | **`Ens_12L_S4+A3+S3TTA`** (`0.40 / 0.51 / 0.09`) | SSM + CNN + Spiking-SSM | **`0.9351 ± 0.0003`** *(3 seeds)* | ECE `0.034 → 0.027` · Brier `0.077 → 0.076` | 80% auto-triage: **`~0.943`** AUROC, `~0.801` F1 |
| **12-Lead Clinical** | `S4_BiS4D_GlobalMV_TTA` | Pure-PyTorch SSM | `0.9327 ± 0.0010` *(3 seeds)* | ECE `0.032 → 0.024` · Brier `0.078 → 0.077` | Beats `Inception1D` on `MI` (`+0.006, p=0.037`) |
| **12-Lead Clinical** | `SpikingS4D_TTA7` *(Item 1 tuned)* | Native-Time Spiking-SSM | **`0.9277 ± 0.0007`** *(5 seeds)* | ECE `0.0260 → 0.0229` · Brier `0.0811` | `k=3` crop rescore: `0.9252` at `0.1102 mJ` comp |
| **Lead-II Wearable** | **`Ens_L2_L1+L2+LS3`** (`0.55 / 0.405 / 0.045`) | CNN + RNN + Spiking-SSM | **`0.8624 ± 0.0012`** *(3 seeds)* | Fold-9 calibrated (`T` embedded) | 80% auto-triage: **`~0.870`** AUROC, `~0.654` F1 |
| **Lead-II Wearable** | `LS3_SpikingS4D_10s` *(Item 3)* | Native-Time Spiking-SSM | **`0.8543 ± 0.0030`** *(10 seeds)* | ECE `0.0319 → 0.0264` | Beats `L3_MultiScaleSNN` `8/10` seeds (`p=0.0145`) |
| **Causal Streaming** | `S2_UniS4D_Streaming` / `LS2_UniS4D_LeadII` | Causal UniS4D (JIT) | O(1)/sample · `~129 KB` RAM | Fold-9 calibrated (`T` embedded) | `max \|FFT − JIT\| ~ 1e-7`, `~651 µs`/sample |

![PTB-XL 12-Lead SSM & Spiking-S4D v4 Comparison](assets/ptbxl_12lead_ssm_v4_comparison.png)
![PTB-XL Lead-II SSM & Spiking-S4D v4 Comparison](assets/ptbxl_lead_ii_ssm_v4_comparison.png)

### 2. Pre-Registered Controlled Ablations (Items 1, 2 & 3 — PTB-XL Fold 10)

Every controlled study locked a pre-registered pass mark before training, tuned hyperparameters strictly on Fold 9, evaluated Fold 10 once, and paired models across identical random seeds with patient-level bootstrap 95% CIs (`2,000` resamples):

#### Item 1 — Fair 2×2 Architecture × Training Recipe (`n = 5` seeds: `42, 123, 777, 2024, 31337`)
Equal 3-trial Fold-9 hyperparameter sweeps selected `lr = 2e-3, wd = 5e-3` for all four arms (`35` epochs, patience `8`).

| Arm | Params | Fold-10 AUROC | Fold-10 F1 | HYP AUROC | ECE (Pre → Post) | Est. Comp (FP32) |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| **`SpikingS4D_TTA7`** (`2.5s + 7-crop`) | 221,544 | **`0.9277 ± 0.0007`** | **`0.7529 ± 0.0048`** | **`0.9052 ± 0.0023`** | `0.0260 → 0.0229` | `0.2571 mJ` |
| `MultiScaleSNN_TTA7` (`2.5s + 7-crop`) | 180,074 | `0.9253 ± 0.0010` | `0.7483 ± 0.0057` | `0.9040 ± 0.0016` | `0.0224 → 0.0212` | `0.0710 mJ` |
| `SpikingS4D_10s` (`Full 10s`) | 221,544 | `0.9222 ± 0.0012` | `0.7391 ± 0.0053` | `0.8996 ± 0.0035` | `0.0355 → 0.0294` | `0.1444 mJ` |
| `MultiScaleSNN_10s` (`Full 10s`) | 180,074 | `0.9210 ± 0.0014` | `0.7357 ± 0.0039` | `0.8964 ± 0.0032` | `0.0331 → 0.0271` | `0.0431 mJ` |

* **Key Finding (Scoped Win):** The training recipe effect (`+0.0055 ± 0.0014` on `Spiking-S4D`, `+0.0043 ± 0.0012` on `MultiScale-SNN`, both `p < 0.001`) dominates architecture choice. Under `2.5s + TTA7`, `Spiking-S4D` significantly beats `MultiScale-SNN` (**`Δ = +0.0024 ± 0.0010`**, 5/5 wins, patient-bootstrap 95% CI `[+0.0006, +0.0042]`, `p = 0.005`); on full 10s, the gap is non-significant (`+0.0012 ± 0.0020`, CI `[-0.0008, +0.0033]`, `p = 0.240`).

![Item 1 Fair 2x2 Architecture vs Recipe Interaction](assets/item1_fair_2x2_interaction.png)

#### Item 2 — Spike-Free ReLU Twins (`n = 5` seeds, locked `2.5s + TTA7`)

| Family Contrast (`Spiking − ReLU Twin`) | Spiking AUROC | ReLU Twin AUROC | Δ AUROC (PatBoot 95% CI, $p$) | Raw ECE_Pre Δ | Est. Compute Saved (FP32) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S4D** (`SpikingS4D` vs. `S4D_ReLU_Twin`) | `0.9277 ± 0.0007` | `0.9299 ± 0.0006` | **`−0.0022 ± 0.0010`** (`[-0.0039, -0.0004]`, `p=0.018`) | `−0.0021` *(4/5 better)* | `0.2571` vs `0.3226 mJ` (**`+20.3%`**) |
| **MultiScale** (`SNN T=12` vs. `CNN T=1`) | `0.9253 ± 0.0010` | `0.9285 ± 0.0010` | **`−0.0031 ± 0.0019`** (`[-0.0049, -0.0014]`, `p=0.001`) | `−0.0032` *(4/5 better)* | `0.0710` vs `0.1003 mJ` (**`+29.2%`**) |

* **Key Finding:** Binary spiking incurs a modest, consistent **`0.0022–0.0031`** AUROC tax (within the pre-registered `0.005` tolerance) while improving raw pre-scaling calibration on **4/5 seeds** in both families. However, see [SRAM-Aware Energy Accounting](#energy-sram-accounting-calibration--triage) below—including on-chip SRAM changes the `T=12` MultiScale efficiency conclusion.

![Item 2 Spike-Free ReLU Twins AUROC, Energy & Calibration](assets/item2_twins_auroc_energy_ece.png)

#### Item 3 — Lead-II 10-Seed Matched Neuromorphic Benchmark (`n = 10` seeds, 35 epochs, zero drops)

| Model (Lead-II, Full 10s, 35 Epochs) | Params | Macro-AUROC (`n=10`) | Macro-F1 (`n=10`) | CD AUROC | HYP AUROC | ECE (Pre → Post) | Est. Comp |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`LS3_SpikingS4D_10s`** | 212,216 | **`0.8543 ± 0.0030`** | **`0.6336 ± 0.0055`** | **`0.8706 ± 0.0037`** | **`0.7967 ± 0.0060`** | `0.0319 → 0.0264` | `0.1230 mJ` |
| `L3_MultiScaleSNN_35ep` | 170,746 | `0.8503 ± 0.0016` | `0.6282 ± 0.0035` | `0.8636 ± 0.0033` | `0.7880 ± 0.0041` | `0.0336 → 0.0315` | `0.0243 mJ` |

* **Key Finding (PASS):** Eliminating the v4 epoch confounder confirms a statistically significant Lead-II win for `LS3_SpikingS4D` (**`Δ = +0.0040 ± 0.0042`**, **8/10 seed wins**, paired `t = +3.02`, `p = 0.0145`, 95% Student-$t$ CI `[+0.0010, +0.0070]`, patient-bootstrap `p = 0.0050`), concentrated in conduction disorders (`CD +0.0070`), hypertrophy (`HYP +0.0087`), and post-temperature calibration (`ECE 0.0264` vs. `0.0315`), at `~5×` higher compute energy.

![Item 3 Lead-II 10-Seed Paired Comparison](assets/item3_leadii_10seed_paired.png)

![Paired DeLong Significance & Neuromorphic Spiking-S4D Domain Gap](assets/fig_v4_final_delong_and_gap.png)

---

## Zero-Shot External Validation (PhysioNet 2021, `N = 55,496`)

All frozen PTB-XL **Seed-42** checkpoints, `GlobalMV` scalers, Fold-9 decision thresholds, and Fold-9 temperatures were evaluated **zero-shot (zero refitting)** across three unseen PhysioNet Challenge 2021 v1.0.3 hospital cohorts (**PTB**, **PTB-XL**, **CPSC-2018**, and **INCART** strictly excluded; 52 Georgia recordings shorter than 10s excluded without stretching). Two frozen SNOMED-CT label definitions (`sha256: 07e3f01170c2b2e9`) were evaluated: **Primary** (strict diagnostic codes; classes with `<50` positives marked non-evaluable) and **Broad** (sensitivity check adding descriptive morphology codes such as abnormal Q-wave, ST depression, T-wave inversion, and LV high voltage).

### Multi-Site Zero-Shot Summary

| External Hospital Cohort | Total ECGs (Primary / Broad Scored) | Track | Labels | Eval Classes | Top Model | Top Macro-AUROC | PTB-XL Rank $\rho$ ($p$) | Frozen-$T$ ECE Improved |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Chapman–Shaoxing** | 10,247 (`4,986` / `8,564`) | 12-Lead | Primary | 3/5 (`NORM, STTC, CD`) | **`Ens_12L_S4+A3+S3TTA`** | **`0.9284`** | `0.673` (`0.033`) | **8/10** |
| **Chapman–Shaoxing** | 10,247 (`4,986` / `8,564`) | 12-Lead | Broad | 5/5 | **`Ens_12L_S4+A3+S3TTA`** | **`0.9371`** | `0.842` (`0.002`) | 6/10 |
| **Chapman–Shaoxing** | 10,247 (`4,986` / `8,564`) | Lead-II | Primary | 3/5 | `L1_Inception1D_TTA` (`Ens_L2 0.9003`) | **`0.9009`** | `0.771` (`0.072`) | **5/6** |
| **Chapman–Shaoxing** | 10,247 (`4,986` / `8,564`) | Lead-II | Broad | 5/5 | **`Ens_L2_L1+L2+LS3`** | **`0.8486`** | `0.943` (`0.005`) | **6/6** |
| **Ningbo First Hospital** | 34,905 (`16,315` / `28,927`) | 12-Lead | Primary | 5/5 | **`Ens_12L_S4+A3+S3TTA`** | **`0.9306`** | `0.673` (`0.033`) | 0/10 *(9/10 Brier ↓)* |
| **Ningbo First Hospital** | 34,905 (`16,315` / `28,927`) | 12-Lead | Broad | 5/5 | **`Ens_12L_S4+A3+S3TTA`** | **`0.9392`** | `0.794` (`0.006`) | 4/10 |
| **Ningbo First Hospital** | 34,905 (`16,315` / `28,927`) | Lead-II | Primary | 5/5 | **`Ens_L2_L1+L2+LS3`** | **`0.8663`** | `0.943` (`0.005`) | 1/6 |
| **Ningbo First Hospital** | 34,905 (`16,315` / `28,927`) | Lead-II | Broad | 5/5 | **`Ens_L2_L1+L2+LS3`** | **`0.8567`** | `0.829` (`0.042`) | **6/6** |
| **Georgia 12-Lead** | 10,344 (`8,443` / `9,399`) | 12-Lead | Primary | 4/5 (`MI` n=7 N/A) | `A4_CNNLSTM` (`Ens_12L 0.8642`) | **`0.8674`** | `0.547` (`0.102`) | **9/10** |
| **Georgia 12-Lead** | 10,344 (`8,443` / `9,399`) | 12-Lead | Broad | 5/5 | `A4_CNNLSTM` (`Ens_12L 0.8102`) | **`0.8120`** | `0.500` (`0.141`) | **10/10** |
| **Georgia 12-Lead** | 10,344 (`8,443` / `9,399`) | Lead-II | Primary | 4/5 | **`Ens_L2_L1+L2+LS3`** | **`0.8062`** | `0.943` (`0.005`) | **5/6** |
| **Georgia 12-Lead** | 10,344 (`8,443` / `9,399`) | Lead-II | Broad | 5/5 | **`Ens_L2_L1+L2+LS3`** | **`0.7717`** | `0.657` (`0.156`) | **6/6** |

### External Generalization Takeaways
* **Consistent Architectural Ordering (`6/6` External Replications):** Every core PTB-XL neuromorphic ordering transfers zero-shot across all 3 unseen hospitals and both label maps—**12-Lead `Item1_SpikingS4D_TTA7` beats `Item1_MultiScaleSNN_TTA7` 6/6** (`+0.0015` to `+0.0055`), **Lead-II `LS3_SpikingS4D` beats `L3_MultiScaleSNN` 6/6** (`+0.0039` to `+0.0109`), and both ReLU twins stay slightly ahead of their spiking twins (`+0.001–0.005`).
* **Transparent Diagnosis of External Shifts:**
  * *Georgia Broad `MI` drop (`0.864 → 0.810`):* Under Primary labels, Georgia contains only 7 MI ECGs (flagged N/A); under Broad labels, 98.5% of the 462 MI positives are isolated `"abnormal Q wave"` codes (`164917005`) rather than confirmed infarction, while `NORM/STTC/CD/HYP` remain strong (`0.81–0.91`).
  * *Ningbo Primary ECE (`~0.12–0.14` vs. Broad `~0.043–0.059`):* Strict Primary filtering shifts Ningbo base rates sharply (`STTC` rises to 59.3% of scored records; `MI` is 1.0%), illustrating that scalar temperature scaling corrects confidence scale (still improving Ningbo Primary Brier score on **9/10** models) but cannot correct large label-prevalence shifts without prior adjustment.

![Item 7 External Multi-Site Rank Preservation (Primary)](assets/item7_external_rank_preservation_primary.png)
![Item 7 External Primary vs Broad & Calibration](assets/item7_external_primary_vs_broad_and_calibration.png)

---

## Energy, SRAM Accounting, Calibration & Triage

### 45 nm CMOS Compute-Only vs. Compute + On-Chip SRAM & INT8 PTQ (Phase A2 & Item 4)
Using standard 45 nm CMOS constants (Horowitz 2014: `4.6 pJ` FP32 MAC, `0.9 pJ` FP32 AC, `5.0 pJ` 32-bit SRAM access; `0.23 pJ` INT8 MAC, `0.03 pJ` INT8 AC, `1.25 pJ` 8-bit SRAM; recurrent S4D states & LIF membranes kept in FP32):

| Model Configuration (`n=5` unless noted) | Params | FP32 AUROC | INT8 AUROC (`Δ`) | Est. Comp (FP32) | Est. Comp+SRAM (FP32) | Est. Comp+SRAM (INT8) | Key Takeaway |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | :--- |
| `S4D_ReLU_Twin (Dense, k7)` | 221,541 | **`0.9299 ± 0.0006`** | — | `0.3226 mJ` | `0.3910 mJ` | — | Highest single-S4D accuracy |
| `SpikingS4D (Dense, k7)` *(Item 1)* | 221,544 | `0.9277 ± 0.0007` | — | `0.2571 mJ` | `0.3258 mJ` | — | `-20.3%` comp / `-16.7%` +SRAM vs ReLU |
| **`S3_SpikingS4D (Dense, k3)`** *(Phase A2, n=3)* | 221,544 | **`0.9252 ± 0.0005`** | — | **`0.1102 mJ`** | — | — | **Best ≤0.11 mJ spiking point (`Δ=-0.0010` vs k7)** |
| `MultiScaleCNN_ReLU (T=1, k7)` | 180,069 | `0.9285 ± 0.0010` | — | `0.1003 mJ` | **`0.1072 mJ`** | — | **Beats `T=12` SNN once SRAM is counted** |
| `MultiScaleSNN (T=12, k7)` | 180,074 | `0.9253 ± 0.0010` | — | `0.0710 mJ` | `0.1474 mJ` | — | `T=12` weight reloads inflate SRAM (`+0.0764 mJ`) |
| `S4D_DW_ReLU_Twin (DW-stem, k7)` | 129,273 | `0.9268 ± 0.0011` | `0.9268 (-0.0000)` | `0.1711 mJ` | `0.2330 mJ` | `0.0653 mJ` | Lossless INT8 PTQ |
| `SpikingS4D_DW_LowE (DW-stem, k7)` | 129,276 | `0.9199 ± 0.0010` | `0.9199 (-0.0000)` | `0.1056 mJ` | `0.1678 mJ` | `0.0632 mJ` | DW-stem hurts spiking (`-0.0078`) > ReLU (`-0.0031`) |
| `SpikingS4D_DW_LowE (DW-stem, k3)` | 129,276 | `0.9184 ± 0.0014` | `0.9185 (+0.0001)` | `0.0453 mJ` | `0.0719 mJ` | `0.0271 mJ` | Sub-0.03 mJ INT8 total energy |
| `MultiScaleSNN_T4_LowE (T=4, k7)` | 180,074 | `0.9176 ± 0.0004` | `0.9176 (-0.0000)` | `0.0504 mJ` | `0.0763 mJ` | **`0.0109 mJ`** | Ultra-low INT8 energy (`0.0031 mJ` at `k=2`) |

* **Architectural Lesson:** Stripping cross-lead mixing via a depthwise-separable stem (`SpikingS4D_DW_LowE`) degrades spiking AUROC by `−0.0078` (more than twice the `−0.0031` drop on its ReLU twin), and firing-rate penalties (`fr_w ∈ {0.01, 0.1, 1.0}`) hurt Fold-9 AUROC while barely moving total SRAM-inclusive energy. Keeping the dense stem and trimming inference crops (`k=7 → k=3`, zero retraining) is strictly superior (`0.9252` at `0.1102 mJ` compute). Under INT8 PTQ, S4D recurrent state reads/writes dominate remaining energy (`0.0632` vs. `0.0653 mJ`), making stateful-SSM SRAM quantization an important next hardware target.

![Item 4 Compute-Only vs Compute+SRAM 45 nm Energy Pareto](assets/item4_compute_vs_sram_pareto.png)

![45 nm CMOS Energy vs Fold 10 Macro-AUROC Pareto Frontier](assets/fig_pareto_energy_auroc.png)

### Probability Calibration & Selective Cardiologist Triage
Per-class temperature scaling fitted strictly on Fold 9 aligns predicted probabilities with empirical positive frequencies without altering AUROC rankings, while predictive binary entropy $H$ separates well-calibrated automated cases from ambiguous recordings:

![Fold 10 Reliability Calibration Diagrams](assets/fig_reliability_calibration.png)
![Risk-Coverage Selective Cardiologist Triage Curves](assets/fig_risk_coverage_triage.png)

---

### Track A & Track B v2/v3 Foundation Benchmarks

<details>
<summary>Track A — MIT-BIH AAMI 4-Class (N, S, V, F) Inter-Patient DS2 Test (N = 49,684 beats)</summary>

| Model | Params | Size | CPU p50 | RT Headroom | DS2 Acc | NSV-F1 | Macro-F1 | N-F1 | S-F1 | V-F1 | F-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ECG_SNN`** *(Edge Primary)* | 31,610 | 144.8 KB | 29.36 ms | 27.2× | 92.60% | **0.8024** | **0.6080** | 0.9617 | **0.6130** | 0.8325 | 0.0248 |
| **`ECG_CNNLSTM`** *(10-Beat Seq)* | 198,916 | 799.3 KB | **3.80 ms** | **210.5×** | 95.69% | 0.7754 | 0.5959 | 0.9797 | 0.4186 | 0.9279 | **0.0575** |
| **`Ensemble_CNNLSTM+SNN` (`0.95/0.05`)** | 230,526 | 944.1 KB | ~33.2 ms | 24.1× | 95.70% | 0.7757 | 0.5961 | 0.9797 | 0.4187 | **0.9286** | **0.0575** |
| `Ensemble_3Model` | 331,250 | — | — | — | **95.81%** | 0.7858 | 0.5916 | **0.9806** | 0.4555 | 0.9214 | 0.0089 |
| `ECGResNet1D` | 100,724 | — | — | — | 93.05% | 0.6999 | 0.5249 | 0.9719 | 0.3966 | 0.7311 | 0.0000 |

![MIT-BIH v2 DS2 Confusion Matrices](assets/mitbih_v2_ds2_confusion_matrices.png)
![Training & Validation Learning Curves](assets/fig1_learning_curves.png)

</details>

<details>
<summary>Track B v2 → v3 Controlled GlobalMV Ablation (12-Lead & Lead-II, Fold 10, N = 2,163)</summary>

| Experiment | Track | Norm & Inference | Params | Size | CPU p50 | Macro-AUROC | Macro-F1 | HYP AUROC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_CNNLSTM_PerLeadZ` | 12-Lead | Per-Lead Z, 10s | 635,102 | 2.51 MB | 8.40 ms | 0.9137 | 0.7199 | 0.8444 |
| `v2_SNN_PerLeadZ` | 12-Lead | Per-Lead Z, 10s | 132,042 | 534.5 KB | 25.06 ms | 0.9042 | 0.7049 | 0.8279 |
| `A1_Inception1D_PerLeadZ` | 12-Lead | Per-Lead Z, 10s | 507,653 | 2.02 MB | — | 0.9136 | 0.7165 | 0.8378 |
| `A2_Inception1D_GlobalMV` | 12-Lead | **Global mV**, 10s | 507,653 | 2.02 MB | — | 0.9296 | 0.7487 | 0.9003 |
| **`A3_Inception1D_GlobalMV_TTA`** | 12-Lead | **Global mV + 7-Crop TTA** | 507,653 | 2.02 MB | 24.23 ms | **0.9315** | **0.7609** | **0.9033** |
| **`A4_CNNLSTM_GlobalMV`** | 12-Lead | **Global mV**, 10s | 635,102 | 2.51 MB | **6.16 ms** | 0.9235 | 0.7379 | 0.9030 |
| **`A6_LeanSNN_GlobalMV`** | 12-Lead | **Global mV**, 10s | **132,042** | **534.6 KB** | 22.92 ms | 0.9169 | 0.7263 | 0.8923 |
| **`A7_MultiScaleSNN_GlobalMV`** | 12-Lead | **Global mV**, 10s | **180,074** | **723.5 KB** | 26.87 ms | 0.9193 | 0.7382 | 0.8963 |
| `Ensemble_v3_A3+A4+A7` | 12-Lead | Global mV + TTA | 1,322,829 | 5.26 MB | ~57.3 ms | 0.9336 | 0.7654 | 0.9072 |
| **`L1_Inception1D_LeadII_GlobalMV_TTA`** | Lead-II | **Global mV + 7-Crop TTA** | 439,045 | 1.76 MB | 23.82 ms | **0.8592** | 0.6412 | **0.8032** |
| **`L2_CNNLSTM_LeadII_GlobalMV`** | Lead-II | **Global mV**, 10s | 629,822 | 2.49 MB | **6.47 ms** | 0.8587 | **0.6416** | 0.8029 |
| **`L3_MultiScaleSNN_LeadII_GlobalMV`** | Lead-II | **Global mV**, 10s | **170,746** | **687.3 KB** | 27.82 ms | 0.8504 | 0.6288 | 0.7853 |
| `Ensemble_LeadII_v3_L1+L2` | Lead-II | Global mV + TTA | 1,068,867 | 4.25 MB | ~30.3 ms | 0.8619 | 0.6480 | 0.8073 |

![PTB-XL 12-Lead v2 vs v3 Ablation](assets/ptbxl_v3_final_comparison.png)
![PTB-XL Lead-II v3 & Clinical-to-Wearable Domain Gap](assets/ptbxl_lead_ii_v3_comparison.png)
![PTB-XL Edge Efficiency Frontier](assets/fig2_wearable_gap_and_efficiency.png)

</details>

---

## Architecture & Pipeline

[![PulsePod Repository & Runtime Architecture](assets/architecture_diagram.png)](https://gitdiagram.com/vishwanath-06/pulsepod?utm_source=readme&utm_medium=badge)

<p align="center">
  <em>Click the diagram to open the interactive repository architecture map on <a href="https://gitdiagram.com/vishwanath-06/pulsepod?utm_source=readme&utm_medium=badge">GitDiagram</a>.</em>
</p>

<details>
<summary>View v4 Signal, Model & Streaming Routing Flowchart (Mermaid)</summary>

```mermaid
flowchart LR
    A["Raw ECG Input<br/>MIT-BIH 360 Hz / PTB-XL & PhysioNet 2021 100 Hz / CSV & NPY"] --> B{"Unified Router<br/>src/inference_v4.py"}

    B -->|"Track A: Beat-Level"| C["0.5-40 Hz Bandpass + R-Peak Align<br/>252-Sample Beats + 8 Causal RR Features"]
    C --> C1["ECG_SNN (31.6k · 16 LIF Steps)"]
    C --> C2["ECG_CNNLSTM (199k · 10-Beat Seq)"]

    B -->|"Track B: 10s Multi-Label"| D["0.2-45 Hz Bandpass + GlobalMV Scaling<br/>12-Lead Clinical or Lead-II Wearable"]
    D --> D1["BiS4D + 7-Crop TTA (SSM)"]
    D --> D2["Inception1D + 7-Crop TTA / CNN-LSTM"]
    D --> D3["Native-Time Spiking-S4D / MultiScaleSNN"]
    D1 & D2 & D3 --> D4["Cross-Family Ensemble<br/>Fold-9 Temp Scaling + Entropy Triage"]

    B -->|"Track C: O(1) Streaming"| S["Online Causal IIR 0.2-45 Hz + GlobalMV"]
    S --> S1["UniS4DStreamer (TorchScript JIT)<br/>~129 KB State · ~651 us/sample"]

    C1 & C2 & D4 & S1 --> E["app.py — 3-View 60 FPS Live Canvas Monitor<br/>Spike Rasters • Triage • TTA Sweep • Causal Stream"]
```

</details>

---

## Quick Start

### 1. Clone & Install

```bash
git clone [https://github.com/Vishwanath-06/PulsePod.git](https://github.com/Vishwanath-06/PulsePod.git)
cd PulsePod

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the 3-View 60 FPS Dashboard

```bash
streamlit run app.py
```

The app enforces a light clinical theme via `.streamlit/config.toml` and auto-discovers all exported MIT-BIH v2, PTB-XL v3/v4, and causal `UniS4D` `.pt` bundles under `models/`.

### 3. Programmatic Inference (`src/inference_v4.py`)

```python
import numpy as np
from src.inference_v4 import (
    MITBIHPredictor,
    PTBXLCrossFamilyEnsemble,
    UniS4DStreamer,
)

# 1. Track A — Beat-level arrhythmia classification (360 Hz single-lead)
mit = MITBIHPredictor("models/mitbih_v2/pulsepod_mitbih_snn_v2.pt")
beat_res = mit.predict_recording(signal_1d, fs=360.0, return_neural_trace=True)
print(beat_res["summary_counts"])

# 2. Track B — Calibrated 12-Lead Cross-Family Ensemble + Entropy Triage
ens = PTBXLCrossFamilyEnsemble.from_preset(
    "12lead_v4_champion",
    checkpoint_paths=[
        "models/ptbxl_12lead_v4/S4_BiS4D_GlobalMV_TTA_deploy.pt",
        "models/ptbxl_12lead_v3/A3_Inception1D_GlobalMV_TTA_deploy.pt",
        "research/reports/v4/checkpoints/S3_SpikingS4D_GlobalMV_TTA_deploy.pt",
    ],
)
res = ens.predict_ecg(ecg_12x1000, fs=100.0)
print(res["detected_superclasses"], res["probabilities"], res["triage"])

# 3. Track C — Real-Time O(1) Sample-by-Sample Causal Streaming (UniS4D JIT)
streamer = UniS4DStreamer("models/ptbxl_lead_ii_v4/LS2_UniS4D_LeadII_Streaming_deploy.pt")
print("FFT <-> JIT max_abs_err:", streamer.verify_parity(seq_len=1000))
for x_t in lead_ii_100hz_stream:
    pred = streamer.step(x_t, return_prediction=False)
print(streamer.readout())
```

---

## Project Structure

```text
PulsePod/
├── .streamlit/
│   └── config.toml                                 # Enforced clinical light-mode theme
├── app.py                                          # 3-View 60 FPS Live Monitor (MIT-BIH, PTB-XL v4, UniS4D JIT)
├── src/
│   ├── __init__.py
│   ├── inference_v4.py                             # Unified v4 engine: MIT-BIH, BiS4D, Spiking-S4D, Triage & UniS4D JIT
│   └── inference_v3.py                             # Legacy v3 inference backend
├── models/
│   ├── mitbih_v2/                                  # ECG_SNN (145 KB), ECG_CNNLSTM (799 KB) + DS2 manifest
│   ├── ptbxl_12lead_v3/                            # A3 Inception1D, A4 CNN-LSTM, A6 LeanSNN, A7 MultiScaleSNN
│   ├── ptbxl_12lead_v4/                            # S1 BiS4D, S2 UniS4D Streaming, S3 Spiking-S4D, S4 BiS4D TTA
│   ├── ptbxl_lead_ii_v3/                           # L1 Inception1D, L2 CNN-LSTM, L3 MultiScaleSNN
│   └── ptbxl_lead_ii_v4/                           # LS1 BiS4D TTA, LS2 UniS4D Streaming, LS3 Spiking-S4D
├── research/
│   ├── 01_eda_and_split_verification.ipynb         # PhysioNet audit & zero-leakage split verification
│   ├── 02_preprocess_datasets.ipynb                # Butterworth filtering, beat windowing & causal RR features
│   ├── 03_train_mitbih_aami_v2.ipynb               # Track A DS1 -> DS2 inter-patient training (SNN, CNN-LSTM)
│   ├── 04_train_ptbxl_multilabel.ipynb             # Track B v2 PerLeadZ baseline training
│   ├── 05_benchmark_comparison.ipynb               # Cross-track aggregation & CPU latency profiling
│   ├── 06_ptbxl_v3_ablation.ipynb                  # GlobalMV, Inception1D, 7-crop TTA & SEW-SNN ablation
│   ├── 06b_ptbxl_v3_snn_and_export.ipynb           # GlobalMV SNNs (A6/A7) & 12-lead v3 ensemble export
│   ├── 06c_ptbxl_lead_ii_v3.ipynb                  # Lead-II wearable v3 training & domain-gap benchmark
│   ├── 07-phase1-s4d-preflight.ipynb               # Pure-PyTorch S4D kernel, causal parity & preflight checks
│   ├── 07a-ptbxl-12lead-ssm.ipynb                  # Track B1 v4: 12-lead BiS4D, UniS4D & Spiking-S4D training
│   ├── 07b-ptbxl-lead-ii-ssm.ipynb                 # Track B2 v4: Lead-II wearable SSM & Spiking-S4D training
│   ├── 07c-v4-statistical-verification.ipynb       # Paired DeLong tests, bootstrap CIs & JIT streaming latency
│   ├── 08-spiking-s4d-tta-energy-calibration.ipynb # Spiking-S4D TTA, 45 nm CMOS SOP energy, Fold-9 temp scaling & triage
│   ├── 09a-multiseed-12lead.ipynb                  # 3-seed (42, 123, 777) 12-lead stability benchmark (18 runs)
│   ├── 09b-multiseed-lead-ii.ipynb                 # 3-seed (42, 123, 777) Lead-II stability benchmark (18 runs)
│   ├── 09c-multiseed-tables-and-latex.ipynb        # 36-run aggregation, deep ensembles & IEEE LaTeX Tables I-III
│   ├── 10a_phasea_crop_rescore.ipynb               # Zero-training multi-crop rescore (k=1,2,3,5,7) on 3-seed checkpoints
│   ├── 10b_item1_fair_2x2.ipynb                    # Pre-registered 5-seed fair 2x2 (Spiking-S4D vs MultiScale-SNN)
│   ├── 10c_item2_spike_free_twins.ipynb            # Pre-registered 5-seed spike-free ReLU twin ablation
│   ├── 10d_item3_leadii_10seed.ipynb               # Pre-registered 10-seed matched 35-epoch Lead-II study
│   ├── 10e_item4_low_energy_sram_int8.ipynb        # DW-stem, T=4 SNN, SRAM-aware 45 nm accounting & INT8 PTQ
│   ├── 10e_build_external_ecg_dataset.ipynb        # SHA-256 verified PhysioNet 2021 external cohort builder (N=55,496)
│   ├── 10f_item7_external_physionet2021.ipynb      # Zero-shot 3-hospital validation (Chapman, Ningbo, Georgia)
│   └── reports/
│       ├── v4/                                     # v4 checkpoints, 3-seed summaries, calibration, DeLong & triage tables
│       ├── v4_ext/                                 # Items 1-4 & Item 7 CSVs, JSON protocols, logs & verification plots
│       └── consolidated_benchmarks.json            # Track A/B v2 baseline logs
├── assets/                                         # Architecture diagram & all v2/v3/v4 benchmark figures
├── requirements.txt                                # Unified cross-platform dependencies
├── CITATION.cff
└── LICENSE
```

---

## Roadmap

* [x] **Zero-Shot Multi-Hospital External Validation (Completed in v4.1):** Benchmarked frozen PTB-XL checkpoints across 55,496 unseen 12-lead ECGs from Chapman–Shaoxing, Ningbo, and Georgia (PhysioNet Challenge 2021 v1.0.3).
* [x] **Controlled Neuromorphic Ablations & SRAM/INT8 Accounting (Completed in v4.1):** Completed fair 2×2, ReLU spike-free twins, 10-seed matched Lead-II, SRAM-inclusive 45 nm energy modeling, and lossless INT8 PTQ.
* [ ] **MIT-BIH Inter-Patient Rebuild (Item 5):** Patient-grouped CV inside DS1, patient-level macro metrics, and explicit ablation excluding records `201/202`.
* [ ] **Lead-II Out-of-Fold Knowledge Distillation (Item 6):** Distill single-lead wearable models using strictly out-of-fold 12-lead teacher probabilities.
* [ ] **12-Rhythm Multi-Task Head & Embedded Hardware Export:** Add explicit `AFIB/AFLT` rhythm heads and export `ECG_SNN`, `Spiking-S4D`, and `UniS4D` (`~129 KB` state RAM) to ONNX / NIR for quantized MCU and neuromorphic chip deployment.

---

<div align="center">
Built by <a href="https://github.com/Vishwanath-06">Vishwanath Tangella</a> • See <a href="CITATION.cff">CITATION.cff</a> for citation metadata
</div>

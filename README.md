<div align="center">

# PulsePod
### End-to-End Deep, State-Space & Neuromorphic ECG Diagnostics — From Inter-Patient Arrhythmia Tracking to Calibrated 12-Lead Screening & O(1) Causal Streaming
**Deep Learning • Structured State-Space Models (S4D) • Native-Time Spiking-S4D • Calibration & Triage • 60 FPS Live Monitor**

[![Python](https://img.shields.io/badge/Python-3.10%2B-1A73E8?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![snnTorch](https://img.shields.io/badge/snnTorch-0.9.4%2B-0284C7)](https://snntorch.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Release](https://img.shields.io/badge/Release-v4.0-059669)](https://github.com/Vishwanath-06/PulsePod/releases)
[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/vishwanath-06/pulsepod?utm_source=readme&utm_medium=badge)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A)](LICENSE)

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#evolution-v1--v2--v3--v4">v1 → v4 Evolution</a> •
  <a href="#live-60-fps-dashboard">Live App</a> •
  <a href="#v4-benchmarks--statistical-validation">v4 Benchmarks</a> •
  <a href="#energy-calibration--selective-triage">Energy &amp; Triage</a> •
  <a href="#architecture--pipeline">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#project-structure">Structure</a>
</p>

> **Disclaimer:** PulsePod is an academic and engineering research prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient care.

</div>

---

## Overview

**PulsePod** is a reproducible, leak-free cardiac ECG classification, neuromorphic benchmarking, and causal edge-streaming framework spanning **MIT-BIH** and **PTB-XL** across three operational tracks with strict zero patient overlap between training, validation, and test splits:

1. **Track A — Beat-Level Arrhythmia Classification (MIT-BIH, AAMI EC57 4-Class: `N, S, V, F`):** Evaluated under the strict **de Chazal inter-patient protocol** (`DS1 → DS2`, 49,684 unseen test beats), combining beat morphology with 8 patient-invariant causal RR-interval features.
2. **Track B — 10-Second Multi-Label Clinical & Wearable Screening (PTB-XL, 5 Superclasses: `NORM, MI, STTC, CD, HYP`):** Evaluated on the official patient-stratified split (**Folds 1–8** Train / **Fold 9** Validation, temperature calibration & threshold tuning / **Fold 10** Test, 2,163 records across 21,430 total ECGs) in both **12-lead clinical** and **single-lead (`Lead II`) wearable** tracks, verified across **3 random seeds (`42, 123, 777` — 36 runs)**.
3. **Track C — Real-Time O(1) Causal Streaming (`UniS4D` TorchScript JIT):** Sample-by-sample recurrent diagonal state-space execution with online 4th-order IIR filtering (`0.2–45 Hz`), constant **`~129 KB`** live state RAM, sub-millisecond CPU step latency, and exact FFT ↔ JIT mathematical parity (`max |FFT − JIT| ~ 1e-7`).

<!-- Replace with your GitHub user-attachments demo video URL on its own line -->

### Headline Highlights (v4.0)
* **Cross-Family SOTA Ensembles (`CNN + SSM + Spiking-SSM`, 3-Seed Verified):**
  * **12-Lead Clinical (`Ens_12L_S4+A3+S3TTA`):** **`0.9351 ± 0.0003`** Fold-10 Macro-AUROC across seeds `42 / 123 / 777` (weights `0.40 BiS4D + 0.51 Inception1D + 0.09 Spiking-S4D`), beating the v3 ensemble with statistically significant paired DeLong gains on `NORM` (`+0.002, p=0.009`) and `MI` (`+0.004, p=0.005`), and beating standalone `BiS4D` on `STTC` (`+0.004, p=0.004`) and `CD` (`+0.005, p=0.007`).
  * **Lead-II Wearable (`Ens_L2_L1+L2+LS3`):** **`0.8624 ± 0.0012`** Fold-10 Macro-AUROC across 3 seeds (weights `0.55 Inception1D + 0.405 CNN-LSTM + 0.045 Spiking-S4D`).
* **Native-Time `Spiking-S4D` on the 45 nm CMOS Energy Pareto Frontier:** Replacing frame-repeated SNNs with native-time LIF neurons coupled to diagonal SSM dynamics lifts single-model neuromorphic AUROC to **`0.926`** (12-Lead `S3_SpikingS4D_TTA`, beating `A7_MultiScaleSNN` on `MI +0.009 p=0.006`, `STTC +0.007 p=0.001`, and `HYP +0.010 p=0.020`) and **`~0.857`** (Lead-II `LS3_SpikingS4D`, beating `L3_MultiScaleSNN` on `CD +0.013 p=0.003` and `HYP +0.016 p=0.050`) at sub-millijoule 45 nm CMOS synaptic-operation energy.
* **Calibration & Predictive-Entropy Cardiologist Triage:** Fold-9 per-class temperature scaling reduces Expected Calibration Error (**ECE**) with zero AUROC drift (`0.032 → 0.024` on `S4_BiS4D_TTA`, `0.024 → 0.021` on `S3_SpikingS4D_TTA`, `0.034 → 0.027` on `Ens_12L_S4+A3+S3TTA`). Routing the top 20% highest-entropy ECGs to a cardiologist lifts automated Fold-10 Macro-AUROC to **`>0.943`** (`Macro-F1 ~0.801`) on 12-Lead and **`>0.870`** (`Macro-F1 ~0.654`) on Lead-II.
* **True O(1) Causal Wearable Streaming (`UniS4DStreamer`):** Pure-PyTorch `S4DKernel` + TorchScript JIT `FastStreamingStep` runs sample-by-sample in **`~651 µs`/sample** on single-thread CPU (`~15×` faster than 100 Hz real time) with **`129.3 KB`** (12-Lead) / **`129.0 KB`** (Lead-II) live state RAM and zero future lookahead.
* **Controlled `GlobalMV` Voltage Recovery (v3 Foundation):** Train-fitted dataset-level mV scaling (`0.2–45 Hz`) preserves absolute QRS voltage criteria, lifting `HYP` AUROC by **`+0.0625`** on `Inception1D` (`0.8378 → 0.9003`) and **`+0.0644`** on `LeanSNN` (`0.8279 → 0.8923`).

---

## Evolution: v1 → v2 → v3 → v4

| Release | Scope & Datasets | Signal & Split Protocol | Key Models & Best Held-Out Result | Dashboard & Runtime |
| :--- | :--- | :--- | :--- | :--- |
| **`v1.0`** *(archived)* | Binary Normal vs. Abnormal beats (unified MIT-BIH + PTB-XL, 61,126 test beats) | `187`-sample NeuroKit2 beat windows, stratified beat split | 2-layer Robust CNN (`87%`), 50-step SNN (`85%`), CNN-LSTM (`75%`) | Beat-by-beat `st.rerun()` Matplotlib simulator |
| **`v2.0`** | **Track A:** MIT-BIH AAMI 4-class (`N, S, V, F`)<br>**Track B:** PTB-XL 5-superclass (`12-lead` & `Lead II`) | Zero patient leakage: de Chazal `DS1 → DS2` (MIT-BIH); official `strat_fold 1–8 / 9 / 10` (PTB-XL); `0.5–40 Hz`, per-lead z-score | **MIT-BIH:** `ECG_SNN` **`0.8024` NSV-F1**, `ECG_CNNLSTM` **`95.69%` Acc**<br>**PTB-XL v2:** `0.9137` 12L / `0.8496` L2 AUROC | Self-contained `.pt` deploy bundles |
| **`v3.0`** | **Track A (v2)** + **Track B v3** (`12-lead` & `Lead II`) | **`GlobalMV`** train-fitted mV scaling + `0.2–45 Hz` filter + `2.5s` multi-crop training & 7-crop TTA | **PTB-XL 12L:** `Inception1D` **`0.9315`**, `MultiScaleSNN` **`0.9193`**, Ens **`0.9336`** (`HYP 0.9072`)<br>**PTB-XL L2:** Ens **`0.8619`** (`HYP 0.8073`) | 60 FPS HTML5 Canvas Monitor (`src/inference_v3.py`) |
| **`v4.0`** *(current)* | **Track A (MIT-BIH)** + **Track B (PTB-XL 12L & L2)** + **Track C (Causal Streaming)** | Pure-PyTorch **S4D** (`BiS4D` / `UniS4D`), **Native-Time `Spiking-S4D`**, Fold-9 temp scaling, entropy triage, **3-seed stability (`42, 123, 777`)** | **12L Ens (`S4+A3+S3TTA`):** **`0.9351 ± 0.0003`** AUROC (`ECE 0.027`)<br>**L2 Ens (`L1+L2+LS3`):** **`0.8624 ± 0.0012`** AUROC<br>**UniS4D JIT:** O(1)/sample, **`~129 KB`** state RAM | **3-View 60 FPS Live Monitor (`app.py` + `src/inference_v4.py`)** with Triage, Spiking Sparsity & UniS4D JIT Streamer |

---

## Live 60 FPS Dashboard

PulsePod v4 pairs `src/inference_v4.py` with a zero-flicker, 60 FPS HTML5 Canvas workspace embedded inside Streamlit (`app.py`). All 16+ `.pt` checkpoints under `models/` are auto-discovered recursively with embedded scalers, Fold-9 thresholds, and per-class temperatures.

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

## v4 Benchmarks & Statistical Validation

### 1. Cross-Family v4 Summary (PTB-XL Fold 10, 3-Seed Stability `42 / 123 / 777`)

| Track | Champion Model / Ensemble | Family Mix | 3-Seed Macro-AUROC | Calibration (Raw → Temp-Scaled) | 80% Auto-Coverage Triage |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **12-Lead Clinical** | **`Ens_12L_S4+A3+S3TTA`** (`0.40 / 0.51 / 0.09`) | SSM + CNN + Spiking-SSM | **`0.9351 ± 0.0003`** | ECE `0.034 → 0.027` · Brier `0.077 → 0.076` | AUROC **`~0.943`** · Macro-F1 **`~0.801`** |
| **12-Lead Clinical** | `S4_BiS4D_GlobalMV_TTA` | Pure-PyTorch SSM | Single-seed best SSM | ECE `0.032 → 0.024` · Brier `0.078 → 0.077` | — |
| **12-Lead Clinical** | `S3_SpikingS4D_GlobalMV_TTA` | Native-Time Spiking-SSM | `0.926` (seed 42; `HYP 0.906`) | ECE **`0.024 → 0.021`** · Brier `0.082 → 0.082` | Pareto-optimal neuromorphic point |
| **Lead-II Wearable** | **`Ens_L2_L1+L2+LS3`** (`0.55 / 0.405 / 0.045`) | CNN + RNN + Spiking-SSM | **`0.8624 ± 0.0012`** | Fold-9 calibrated (`T` embedded) | AUROC **`~0.870`** · Macro-F1 **`~0.654`** |
| **Causal Streaming** | `S2_UniS4D_Streaming` / `LS2_UniS4D_LeadII_Streaming` | Causal UniS4D (JIT) | O(1)/sample · `~129 KB` RAM | Fold-9 calibrated (`T` embedded) | `max \|FFT − JIT\| ~ 1e-7` |

> Full 3-seed per-model summaries (`mean ± std`), paired DeLong $p$-values, clinical operating points, and SOP energy tables are stored under [`research/reports/v4/`](research/reports/v4/).

![PTB-XL 12-Lead SSM & Spiking-S4D v4 Comparison](assets/ptbxl_12lead_ssm_v4_comparison.png)
![PTB-XL Lead-II SSM & Spiking-S4D v4 Comparison](assets/ptbxl_lead_ii_ssm_v4_comparison.png)

### 2. Paired DeLong Significance & Spiking-S4D Domain Gap (12-Lead vs. Lead-II)

* **Statistical Significance (Paired DeLong, Fold 10):** `S3_SpikingS4D_TTA` significantly outperforms both full-window `S3_SpikingS4D` (`NORM +0.005 p=0.002`, `MI +0.017 p<0.001`, `HYP +0.010 p=0.009`) and v3 `A7_MultiScaleSNN` (`MI +0.009 p=0.006`, `STTC +0.007 p=0.001`, `HYP +0.010 p=0.020`). On 12-Lead, `S4_BiS4D_TTA` beats `A3_Inception1D_TTA` on `MI` (`+0.006 p=0.037`), and `Ens_12L_S4+A3+S3TTA` beats the v3 champion ensemble on `NORM` (`+0.002 p=0.009`) and `MI` (`+0.004 p=0.005`).
* **Neuromorphic Domain Gap (`S3_SpikingS4D_TTA` `0.926` vs. `LS3_SpikingS4D_TTA` `0.855`):** `NORM` (`0.948 → 0.903, −0.045`), `CD` (`0.916 → 0.871, −0.045`), and `STTC` (`0.936 → 0.881, −0.055`) retain strong single-lead separability, whereas precordial-dependent `MI` (`0.923 → 0.831, −0.092`) and `HYP` (`0.906 → 0.791, −0.115`) drive the clinical-to-wearable gap.

![Paired DeLong Significance & Neuromorphic Spiking-S4D Domain Gap](assets/fig_v4_final_delong_and_gap.png)

---

## Energy, Calibration & Selective Triage

### 45 nm CMOS Energy–Accuracy Pareto Frontier
Event-driven synaptic operation (SOP) modeling on 45 nm CMOS places `A6_LeanSNN`, `A7_MultiScaleSNN`, and native-time **`S3_SpikingS4D_TTA`** (12-Lead) / **`LS3_SpikingS4D`** (Lead-II) directly on the energy–accuracy Pareto frontier—delivering competitive screening AUROC at an order-of-magnitude lower energy budget than dense multi-crop CNN and BiS4D models.

![45 nm CMOS Energy vs Fold 10 Macro-AUROC Pareto Frontier](assets/fig_pareto_energy_auroc.png)

### Probability Calibration (Fold-9 Temperature Scaling)
Per-class temperature scaling fitted strictly on Fold 9 aligns predicted probabilities with empirical positive frequencies on unseen Fold 10 records without altering AUROC rankings:

![Fold 10 Reliability Calibration Diagrams](assets/fig_reliability_calibration.png)

### Selective Cardiologist Triage (Risk–Coverage Curves)
Predictive binary entropy $H$ cleanly separates well-calibrated automated cases from ambiguous recordings across both 12-lead clinical and Lead-II wearable workflows, outperforming cross-family epistemic variance as a referral signal:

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
    A["Raw ECG Input<br/>MIT-BIH 360 Hz / PTB-XL 100 Hz / CSV & NPY"] --> B{"Unified Router<br/>src/inference_v4.py"}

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
│   └── reports/
│       ├── v4/
│       │   ├── checkpoints/                        # S3_SpikingS4D_GlobalMV_TTA & LS3_SpikingS4D_LeadII_TTA bundles
│       │   ├── figures/                            # Energy Pareto, calibration, risk-coverage triage, DeLong plots
│       │   ├── multiseed_12lead/                   # 3-seed 12-lead JSONs, summary & per-seed DeLong CSVs
│       │   ├── multiseed_lead_ii/                  # 3-seed Lead-II JSONs, summary & per-seed DeLong CSVs
│       │   ├── tables/                             # Calibration, operating points, SOP energy, DeLong & triage CSVs
│       │   ├── phase5_paper_report.json
│       │   └── sha256_manifest.json
│       └── consolidated_benchmarks.json            # Track A/B v2 baseline logs
├── assets/                                         # Architecture diagram & all v2/v3/v4 benchmark figures
├── requirements.txt                                # Unified cross-platform dependencies
├── CITATION.cff
└── LICENSE
```

---

## Roadmap

* **12-Rhythm Multi-Task Head (PTB-XL):** Extend the 5 diagnostic superclasses with explicit atrial fibrillation (`AFIB`), flutter (`AFLT`), and sinus arrhythmia rhythm heads.
* **Neuromorphic & Embedded Export:** Export `ECG_SNN` (`145 KB`), `Spiking-S4D` (`~863–899 KB`), and `UniS4D` (`~129 KB` state RAM) to ONNX / NIR for quantized MCU and neuromorphic hardware deployment.
* **External Cohort Validation:** Benchmark zero-shot generalization of the calibrated cross-family ensembles on Chapman–Shaoxing and CPSC-2018 12-lead datasets.

---

<div align="center">
Built by <a href="https://github.com/Vishwanath-06">Vishwanath Tangella</a> • See <a href="CITATION.cff">CITATION.cff</a> for citation metadata
</div>

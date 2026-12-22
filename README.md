<div align="center">

# PulsePod
### End-to-End Deep & Neuromorphic ECG Diagnostics — From Inter-Patient Arrhythmia Tracking to 12-Lead Clinical Screening
**Deep Learning • Spiking Neural Networks • Edge Latency Benchmarking • 60 FPS Live Neural Monitor**

[![Python](https://img.shields.io/badge/Python-3.10%2B-1A73E8?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![snnTorch](https://img.shields.io/badge/snnTorch-0.9.4%2B-0284C7)](https://snntorch.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Release](https://img.shields.io/badge/Release-v3.0-059669)](https://github.com/Vishwanath-06/PulsePod/releases)
[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/vishwanath-06/pulsepod?utm_source=readme&utm_medium=badge)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A)](LICENSE)


<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#evolution-v1--v2--v3">v1 → v3 Evolution</a> •
  <a href="#live-60-fps-dashboard">Live App</a> •
  <a href="#benchmarks--ablation-results">Benchmarks</a> •
  <a href="#architecture--pipeline">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#project-structure">Structure</a>
</p>

> **Disclaimer:** PulsePod is an academic and engineering research prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient care.

</div>

---

## Overview

**PulsePod** is a reproducible, leak-free cardiac ECG classification and edge-inference suite covering two distinct diagnostic tasks across **MIT-BIH** and **PTB-XL** without patient overlap between training, validation, and test splits:

1. **Track A — Beat-Level Arrhythmia Classification (MIT-BIH, AAMI EC57 4-Class: `N, S, V, F`):** Evaluated under the strict **de Chazal inter-patient protocol** (`DS1 → DS2`, 49,684 unseen test beats), combining beat morphology with 8 patient-invariant causal RR-interval features.
2. **Track B — 10-Second Multi-Label Clinical & Wearable Screening (PTB-XL, 5 Superclasses: `NORM, MI, STTC, CD, HYP`):** Evaluated on the official patient-stratified split (**Folds 1–8** Train / **Fold 9** Validation & threshold tuning / **Fold 10** Test, 2,163 records) across both **12-lead clinical** and **single-lead (`Lead II`) wearable** modes.

https://github.com/user-attachments/assets/da214702-b78e-43e2-b7db-f1cf8034b1e3

### Headline Highlights (v3.0)
* **SOTA-Tier 100 Hz PTB-XL 12-Lead Screening:** `Inception1D` (`507k` params, `2.02 MB`) with `GlobalMV` voltage preservation and 7-crop TTA reaches **`0.9315` Fold 10 Macro-AUROC** (`0.7609` Macro-F1); the Fold-9-tuned `Inception1D + CNN-LSTM + MultiScaleSNN` ensemble reaches **`0.9336` Macro-AUROC** (`0.8407` AUPRC, `0.7654` Macro-F1, `0.9072` `HYP`).
* **Controlled `GlobalMV` Voltage Recovery Discovery:** Replacing per-lead z-score normalization with train-set dataset-level mV scaling (`0.2–45 Hz`) preserved physiological QRS voltage criteria (e.g., Sokolow–Lyon criteria for hypertrophy), lifting **`HYP` AUROC by `+0.0625`** on `Inception1D` (`0.8378 → 0.9003`) and **`+0.0644`** on `LeanSNN` (`0.8279 → 0.8923`).
* **Neuromorphic SNN Edge Efficiency:**
  * On MIT-BIH DS2, the `31.6k`-parameter **`ECG_SNN` (`144.8 KB`)** leads all single models on clinical **`NSV-F1` (`0.8024`)** and `S`-beat F1 (`0.6130`).
  * On PTB-XL 12-Lead, **`A7_MultiScaleSNN_GlobalMV` (`180k` params, `723.5 KB`)** reaches **`0.9193` AUROC** and **`0.7382` Macro-F1**, matching 3.5× larger recurrent baselines while earning an active weight in the `0.9336` ensemble.
* **Real-Time CPU Headroom:** Every exported `.pt` bundle runs natively on CPU well inside real-time constraints (**`3.80–29.36 ms`** per beat on MIT-BIH = `27×–210×` headroom; **`6.16–27.82 ms`** per 10s ECG on PTB-XL = `359×–1,623×` headroom).
* **60 FPS Live Neural Monitor (`app.py`):** Hybrid Streamlit + HTML5 Canvas workspace streaming real PyTorch activations—LIF spike rasters, membrane potentials $V(t)$, Conv1D energies, 10-beat LSTM hidden-state norms, animated 7-crop TTA sweeps, and live `GlobalMV` vs. `PerLeadZ` ablation.

---

## Evolution: v1 → v2 → v3

| Release | Scope & Datasets | Signal & Split Protocol | Key Models & Best Held-Out Result | Dashboard |
| :--- | :--- | :--- | :--- | :--- |
| **`v1.0`** *(archived tag)* | Binary Normal vs. Abnormal beats (unified MIT-BIH + PTB-XL, 61,126 test beats) | `187`-sample NeuroKit2 beat windows, stratified beat split | 2-layer Robust CNN (`87%` acc), 50-step SNN (`85%`), CNN-LSTM (`75%`) | Beat-by-beat `st.rerun()` Matplotlib simulator |
| **`v2.0`** *(Track A + Track B baseline)* | **Track A:** MIT-BIH AAMI 4-class (`N, S, V, F`)<br>**Track B:** PTB-XL 5-superclass (`12-lead` & `Lead II`) | Zero patient leakage: de Chazal `DS1 → DS2` (MIT-BIH, fixed `MLII` index on rec `114`); official `strat_fold 1–8 / 9 / 10` (PTB-XL); `0.5–40 Hz`, per-lead z-score | **MIT-BIH:** `ECG_SNN` **`0.8024` NSV-F1**, `ECG_CNNLSTM` **`95.69%` Acc** (`95.81%` 3-model ens)<br>**PTB-XL v2:** `0.9137` 12-lead / `0.8496` Lead-II AUROC | Self-contained `.pt` bundles with embedded scalers & thresholds |
| **`v3.0`** *(current)* | **Track A (v2 retained)** + **Track B v3** (`12-lead` clinical & `Lead II` wearable) | **`GlobalMV`** train-fitted mV scaling + gentler `0.2–45 Hz` filter + `2.5s` multi-crop training & 7-crop TTA | **PTB-XL 12-Lead:** `Inception1D` **`0.9315`**, `MultiScaleSNN` **`0.9193`**, 3-way Ens **`0.9336`** (`HYP 0.9072`)<br>**PTB-XL Lead-II:** `Inception1D` **`0.8592`**, Ens **`0.8619`** (`HYP 0.8073`) | **60 FPS HTML5 Canvas + PyTorch Live Neural Monitor** (`app.py` + `src/inference_v3.py`) |

---

## Live 60 FPS Dashboard

PulsePod v3 pairs a unified PyTorch inference backend (`src/inference_v3.py`) with a zero-flicker, 60 FPS HTML5 Canvas frontend embedded inside Streamlit (`app.py`). Checkpoints under `models/` are auto-discovered recursively with all scalers, architecture kwargs, and Fold-9 thresholds loaded directly from each `.pt` bundle.

### View A — Real-Time Beat Arrhythmia Monitor (MIT-BIH)
* **60 FPS Streaming Strip & Inference Gate:** Play/Pause, `0.5x / 1x / 2x / 5x` speed, `5s / 10s / 15s` window width, clinical pink ECG grid toggle, live time scrubber, **Jump to Next Abnormal →**, and interactive beat hover tooltips.
* **Synchronized Live PyTorch Neural Telemetry (`forward_with_trace()`):**
  * **`ECG_SNN`:** Real 12-neuron × 16-step LIF Layer-4 spike train raster + mean membrane potential $V(t)$ against firing threshold $\theta = 1.0$.
  * **`ECG_CNNLSTM`:** Real 16-channel 1D-CNN beat morphology energies + 10-beat causal LSTM hidden-state norm trajectory $\Vert{}h_t\Vert{}$.
  * **`Ensemble`:** Live per-model softmax probability consensus bars (`ECG_CNNLSTM` + `ECG_SNN` → `CONSENSUS`).
* **Accumulating Clinical Analytics:** Live KPI counters (`N, S, V, F` + instantaneous BPM), sliding RR Interval Tachogram, click-to-jump Flagged Abnormal Beats table (`ALL / S / V / F` filter + CSV export), and live 4×4 Confusion Matrix.
* **Flexible Input:** Built-in DS2 test presets (loads real PhysioNet `.dat/.atr` records from `demo_data/mitbih/` if present, with a physiological synthesizer fallback) plus custom `.csv`/`.npy` uploads with NeuroKit2 / SciPy R-peak detection.

### View B — 10-Second Diagnostic Screening (PTB-XL v3)
* **Animated 7-Crop TTA Scan:** Sweeps a 2.5s window across the 10-second ECG (crops `1 → 7`), progressively updating multi-label superclass probability bars and the Diagnostic Scorecard (`Prob`, `Threshold`, `Margin`, `Detected / Below`) using real PyTorch per-crop predictions.
* **Live Preprocessing Ablation Toggle:** Switch live between **`v3 Global mV`** and **`v2 Per-Lead Z`** on any preset or uploaded ECG to observe the real-time `HYP` voltage shift.
* **Dual Strip Viewer:** Switch between **Lead II Live Strip** and **12-Lead Clinical Grid (4×3)** (automatically locked to Lead II when a wearable checkpoint is selected).

---

## Benchmarks & Ablation Results

### Track A — MIT-BIH AAMI 4-Class (`N, S, V, F`) Inter-Patient DS2 Test (`N = 49,684` beats)

| Model | Params | Size | CPU p50 | RT Headroom | DS2 Acc | NSV-F1 | Macro-F1 | N-F1 | S-F1 | V-F1 | F-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ECG_SNN`** *(Edge Primary)* | 31,610 | 144.8 KB | 29.36 ms | 27.2× | 92.60% | **0.8024** | **0.6080** | 0.9617 | **0.6130** | 0.8325 | 0.0248 |
| **`ECG_CNNLSTM`** *(Chronological 10-Beat)* | 198,916 | 799.3 KB | **3.80 ms** | **210.5×** | 95.69% | 0.7754 | 0.5959 | 0.9797 | 0.4186 | 0.9279 | **0.0575** |
| **`Ensemble_CNNLSTM+SNN` (`0.95/0.05`)** | 230,526 | 944.1 KB | ~33.2 ms | 24.1× | 95.70% | 0.7757 | 0.5961 | 0.9797 | 0.4187 | **0.9286** | **0.0575** |
| `Ensemble_3Model` | 331,250 | — | — | — | **95.81%** | 0.7858 | 0.5916 | **0.9806** | 0.4555 | 0.9214 | 0.0089 |
| `ECGResNet1D` | 100,724 | — | — | — | 93.05% | 0.6999 | 0.5249 | 0.9719 | 0.3966 | 0.7311 | 0.0000 |

<details>
<summary>View Track A DS2 Confusion Matrices & Learning Curves</summary>

![MIT-BIH v2 DS2 Confusion Matrices](assets/mitbih_v2_ds2_confusion_matrices.png)
![Training & Validation Learning Curves](assets/fig1_learning_curves.png)

</details>

---

### Track B1 — PTB-XL 12-Lead v2 → v3 Controlled Ablation (Fold 10 Test, `N = 2,163` records)

| Experiment | Norm & Inference | Params | Size | CPU p50 | Macro-AUROC | Macro-F1 | NORM | MI | STTC | CD | HYP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_ResNet1D_PerLeadZ` | Per-Lead Z, 10s | 1,008,789 | 3.99 MB | 3.97 ms | 0.9060 | 0.7093 | 0.9382 | 0.9169 | 0.9319 | 0.9191 | 0.8237 |
| `v2_CNNLSTM_PerLeadZ` | Per-Lead Z, 10s | 635,102 | 2.51 MB | 8.40 ms | 0.9137 | 0.7199 | 0.9432 | 0.9226 | 0.9331 | 0.9250 | 0.8444 |
| `v2_SNN_PerLeadZ` | Per-Lead Z, 10s | 132,042 | 534.5 KB | 25.06 ms | 0.9042 | 0.7049 | 0.9376 | 0.9148 | 0.9296 | 0.9112 | 0.8279 |
| `A1_Inception1D_PerLeadZ` | Per-Lead Z, 10s | 507,653 | 2.02 MB | — | 0.9136 | 0.7165 | 0.9446 | 0.9305 | 0.9314 | 0.9239 | 0.8378 |
| `A2_Inception1D_GlobalMV` | **Global mV**, 10s | 507,653 | 2.02 MB | — | 0.9296 | 0.7487 | 0.9477 | 0.9326 | 0.9398 | 0.9276 | 0.9003 |
| **`A3_Inception1D_GlobalMV_TTA`** | **Global mV + 7-Crop TTA** | **507,653** | **2.02 MB** | **24.23 ms** | **0.9315** | **0.7609** | **0.9504** | **0.9351** | **0.9407** | **0.9281** | **0.9033** |
| **`A4_CNNLSTM_GlobalMV`** | **Global mV**, 10s | 635,102 | 2.51 MB | **6.16 ms** | 0.9235 | 0.7379 | 0.9436 | 0.9222 | 0.9297 | 0.9188 | 0.9030 |
| **`A6_LeanSNN_GlobalMV`** | **Global mV**, 10s | **132,042** | **534.6 KB** | 22.92 ms | 0.9169 | 0.7263 | 0.9407 | 0.9085 | 0.9322 | 0.9106 | 0.8923 |
| **`A7_MultiScaleSNN_GlobalMV`** | **Global mV**, 10s | **180,074** | **723.5 KB** | 26.87 ms | **0.9193** | **0.7382** | 0.9445 | 0.9138 | 0.9296 | 0.9121 | 0.8963 |
| `Ensemble_v3_A3+A4` (`0.70/0.30`) | Global mV + TTA | 1,142,755 | 4.54 MB | ~30.4 ms | 0.9333 | 0.7624 | 0.9520 | 0.9372 | 0.9405 | 0.9303 | 0.9064 |
| **`Ensemble_v3_A3+A4+SNN`** (`0.65/0.262/0.087`) | **Global mV + TTA** | 1,322,829 | 5.26 MB | ~57.3 ms | **0.9336** | **0.7654** | **0.9524** | **0.9374** | **0.9407** | **0.9303** | **0.9072** |

![PTB-XL 12-Lead v2 vs v3 Ablation](assets/ptbxl_v3_final_comparison.png)

---

### Track B2 — PTB-XL Single-Lead Wearable (`Lead II`) v2 → v3 (Fold 10 Test, `N = 2,163` records)

| Experiment | Norm & Inference | Params | Size | CPU p50 | Macro-AUROC | Macro-F1 | NORM | MI | STTC | CD | HYP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_CNNLSTM_LeadII_PerLeadZ` | Per-Lead Z, 10s | 629,822 | 2.49 MB | 8.79 ms | 0.8496 | 0.6360 | 0.9032 | 0.8239 | 0.8754 | 0.8737 | 0.7719 |
| `v2_SNN_LeadII_PerLeadZ` | Per-Lead Z, 10s | 126,762 | 514.0 KB | 26.16 ms | 0.8404 | 0.6200 | 0.8964 | 0.8176 | 0.8729 | 0.8626 | 0.7524 |
| **`L1_Inception1D_LeadII_GlobalMV_TTA`** | **Global mV + 7-Crop TTA** | **439,045** | **1.76 MB** | 23.82 ms | **0.8592** | 0.6412 | **0.9066** | **0.8316** | 0.8822 | 0.8724 | **0.8032** |
| **`L2_CNNLSTM_LeadII_GlobalMV`** | **Global mV**, 10s | 629,822 | 2.49 MB | **6.47 ms** | 0.8587 | **0.6416** | 0.9057 | 0.8295 | **0.8824** | **0.8730** | 0.8029 |
| **`L3_MultiScaleSNN_LeadII_GlobalMV`** | **Global mV**, 10s | **170,746** | **687.3 KB** | 27.82 ms | 0.8504 | 0.6288 | 0.9022 | 0.8246 | 0.8777 | 0.8623 | 0.7853 |
| **`Ensemble_LeadII_v3_L1+L2`** (`0.60/0.40`)* | **Global mV + TTA** | 1,068,867 | 4.25 MB | ~30.3 ms | **0.8619** | **0.6480** | **0.9080** | **0.8341** | **0.8840** | **0.8760** | **0.8073** |

*\*Note: Fold-9 grid search over `(L1, L2, L3)` converged to `(0.60, 0.40, 0.00)`, so the `0.8619` wearable ensemble uses only `L1 + L2` at inference.*

![PTB-XL Lead-II v3 & Clinical-to-Wearable Domain Gap](assets/ptbxl_lead_ii_v3_comparison.png)

<details>
<summary>View Edge Efficiency Frontier (v2 Baseline Profiling)</summary>

![PTB-XL Edge Efficiency Frontier](assets/fig2_wearable_gap_and_efficiency.png)

</details>

---

## Architecture & Pipeline

[![PulsePod Repository & Runtime Architecture](assets/architecture_diagram.png)](https://gitdiagram.com/vishwanath-06/pulsepod?utm_source=readme&utm_medium=badge)

<p align="center">
  <em>Click the diagram to open the interactive repository architecture map on <a href="https://gitdiagram.com/vishwanath-06/pulsepod?utm_source=readme&utm_medium=badge">GitDiagram</a>.</em>
</p>

<details>
<summary>View Signal & Model Routing Flowchart (Mermaid)</summary>

```mermaid
flowchart LR
    A["Raw ECG Input<br/>MIT-BIH 360 Hz / PTB-XL 100 Hz / CSV & NPY"] --> B{"Track Router<br/>src/inference_v3.py"}

    B -->|"Track A: Beat-Level"| C["0.5-40 Hz Bandpass + R-Peak Align<br/>252-Sample Beats + 8 Causal RR Features"]
    C --> C1["ECG_SNN (31.6k · 16 LIF Steps)"]
    C --> C2["ECG_CNNLSTM (199k · 10-Beat Seq)"]

    B -->|"Track B: 10s Multi-Label"| D["0.2-45 Hz Bandpass + GlobalMV Scaling<br/>12-Lead Clinical or Lead-II Wearable"]
    D --> D1["Inception1D + 7-Crop TTA"]
    D --> D2["PTBXL_CNNLSTM (BiLSTM + Attn)"]
    D --> D3["MultiScaleSNN (k=7,15,31 · 12 Steps)"]

    C1 & C2 --> E["app.py — 60 FPS Live Canvas Monitor<br/>Spike Rasters • LSTM Norms • 7-Crop TTA Scan"]
    D1 & D2 & D3 --> E
```

</details>




---

## Quick Start

### 1. Clone & Install (Unified Environment)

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

### 2. Launch the Live 60 FPS Dashboard

```bash
streamlit run app.py
```

The app enforces a light clinical theme via `.streamlit/config.toml` and auto-discovers all exported `.pt` bundles under `models/`.

### 3. Programmatic Inference (`src/inference_v3.py`)

```python
import numpy as np
from src.inference_v3 import MITBIHPredictor, PTBXLPredictor

# Track A — Beat-level arrhythmia classification (360 Hz single-lead)
mit = MITBIHPredictor("models/mitbih_v2/pulsepod_mitbih_snn_v2.pt")
beat_res = mit.predict_recording(signal_1d, fs=360.0, return_neural_trace=True)
print(beat_res["summary_counts"])  # {'N': ..., 'S': ..., 'V': ..., 'F': ...}

# Track B — 10s 12-lead multi-label screening (100 Hz, GlobalMV + 7-crop TTA)
ptb = PTBXLPredictor("models/ptbxl_12lead_v3/A3_Inception1D_GlobalMV_TTA_deploy.pt")
ecg_res = ptb.predict_ecg(ecg_12x1000, fs=100.0, return_crop_probs=True)
print(ecg_res["detected_superclasses"], ecg_res["probabilities"])
```

---

## Project Structure

```text
PulsePod/
├── .streamlit/
│   └── config.toml                              # Enforced clinical light-mode theme
├── app.py                                       # 60 FPS Streamlit + HTML5 Canvas Live Neural Monitor
├── src/
│   ├── __init__.py
│   └── inference_v3.py                          # Unified MIT-BIH v2 & PTB-XL v3 inference + neural telemetry
├── models/
│   ├── mitbih_v2/                               # ECG_SNN (145 KB), ECG_CNNLSTM (799 KB) + DS2 manifest
│   ├── ptbxl_12lead_v3/                         # A3 Inception1D, A4 CNN-LSTM, A6 LeanSNN, A7 MultiScaleSNN
│   └── ptbxl_lead_ii_v3/                        # L1 Inception1D, L2 CNN-LSTM, L3 MultiScaleSNN
├── research/
│   ├── 01_eda_and_split_verification.ipynb      # PhysioNet audit & zero-leakage verification
│   ├── 02_preprocess_datasets.ipynb             # Butterworth filtering, beat windowing & RR features
│   ├── 03_train_mitbih_aami_v2.ipynb            # Track A DS1 -> DS2 inter-patient training
│   ├── 04_train_ptbxl_multilabel.ipynb          # Track B v2 PerLeadZ baseline training
│   ├── 05_benchmark_comparison.ipynb            # Cross-track aggregation & CPU latency profiling
│   ├── 06_ptbxl_v3_ablation.ipynb               # GlobalMV, Inception1D, TTA & SEW-SNN ablation
│   ├── 06b_ptbxl_v3_snn_and_export.ipynb        # GlobalMV SNNs (A6/A7) & 12-lead v3 ensemble export
│   ├── 06c_ptbxl_lead_ii_v3.ipynb               # Lead-II wearable v3 training & domain-gap benchmark
│   └── reports/                                 # Consolidated JSON/CSV benchmark logs
├── assets/                                      # Comparison charts, confusion matrices & dashboard demo
├── requirements.txt                             # Unified cross-platform dependencies
├── CITATION.cff
└── LICENSE
```

---

## Roadmap

* **12-Rhythm Multi-Task Head (PTB-XL):** Add explicit atrial fibrillation (`AFIB`), flutter (`AFLT`), and sinus arrhythmia detection alongside the 5 diagnostic superclasses.
* **Cross-Dataset Transfer Learning:** Pretrain the `Inception1D` / `MultiScaleSNN` backbone on PTB-XL's 15,000+ patients and fine-tune on MIT-BIH DS1 to push `S`-beat and `F`-beat inter-patient recall further.
* **Neuromorphic & Embedded Export:** Export `ECG_SNN` (`145 KB`) and `MultiScaleSNN` (`687–724 KB`) to ONNX / NIR for quantized MCU and neuromorphic accelerator benchmarking.

---

<div align="center">
Built by <a href="https://github.com/Vishwanath-06">Vishwanath Tangella</a> • See <a href="CITATION.cff">CITATION.cff</a> for citation metadata
</div>

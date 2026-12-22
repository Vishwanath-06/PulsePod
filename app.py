import io
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.inference_v3 import (
    MITBIHPredictor,
    PTBXLEnsemblePredictor,
    PTBXLPredictor,
    discover_checkpoints,
)

# =============================================================================
# 1. Page Config & Clinical Light-Mode CSS
# =============================================================================
st.set_page_config(
    page_title="PulsePod v3 — Live ECG Neural Monitor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

LEADS_12_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SUPERCLASS_META = [
    {"code": "NORM", "full": "Normal ECG"},
    {"code": "MI",   "full": "Myocardial Infarction"},
    {"code": "STTC", "full": "ST/T Change"},
    {"code": "CD",   "full": "Conduction Disturbance"},
    {"code": "HYP",  "full": "Hypertrophy"},
]
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: #FFFFFF !important;
    color: #0F172A !important;
}
header[data-testid="stHeader"] {
    background-color: #FFFFFF !important;
    border-bottom: 1px solid #F1F5F9;
}
header[data-testid="stHeader"] * { color: #0F172A !important; }
[data-testid="stSidebar"] {
    background-color: #F8FAFC !important;
    border-right: 1px solid #E2E8F0 !important;
}
.block-container {
    padding-top: 3.0rem !important;
    padding-bottom: 2.0rem !important;
    max-width: 1460px !important;
}
[data-testid="stCustomComponentV1"] iframe {
    overflow: hidden !important;
    border: none !important;
}

.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
div[role="radiogroup"] label, div[role="radiogroup"] p {
    color: #0F172A !important;
}
[data-testid="stCaptionContainer"] p { color: #64748B !important; }

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] > input {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border-color: #CBD5E1 !important;
    border-radius: 10px !important;
}
div[data-baseweb="select"] span, div[data-baseweb="select"] svg {
    color: #0F172A !important; fill: #475569 !important;
}
ul[data-baseweb="menu"] { background-color: #FFFFFF !important; }
ul[data-baseweb="menu"] li { color: #0F172A !important; }

.pp-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.pp-logo {
    width: 36px; height: 36px; border-radius: 10px; background: #1A73E8;
    color: #FFFFFF !important; display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 16px; flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(26,115,232,0.28);
}
.pp-brand-name { font-weight: 700; font-size: 18px; letter-spacing: -0.02em; color: #0F172A !important; }
.pp-ver {
    font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 600;
    padding: 2px 7px; border-radius: 6px; background: #EFF6FF; color: #1A73E8 !important;
    border: 1px solid #DBEAFE; vertical-align: middle;
}
.pp-live-pill {
    display: inline-flex; align-items: center; gap: 5px; font-size: 11px; font-weight: 600;
    color: #059669 !important;
}
.pp-live-dot { width: 7px; height: 7px; border-radius: 50%; background: #059669; display: inline-block; }
.pp-disclaimer {
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px;
    border-radius: 10px; background: #FFFFFF; border: 1px solid #E2E8F0;
    font-size: 11px; color: #475569 !important; margin: 4px 0 14px 0; width: 100%;
}
.pp-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    padding: 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.03);
}
.pp-spec-row {
    display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
    padding: 6px 0; border-bottom: 1px solid #F1F5F9; font-size: 12px;
}
.pp-spec-row:last-child { border-bottom: none; }
.pp-spec-key { color: #64748B !important; }
.pp-mono { font-family: 'JetBrains Mono', monospace; font-weight: 600; color: #0F172A !important; text-align: right; }
.pp-headroom {
    margin-top: 10px; padding: 8px 10px; border-radius: 8px;
    background: #ECFDF5; border: 1px solid #A7F3D0;
    font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 600;
    color: #059669 !important; line-height: 1.4;
}
.pp-lat-bar-bg {
    width: 100%; height: 6px; border-radius: 999px; background: #E2E8F0; margin: 5px 0 8px 0; overflow: hidden;
}
.pp-lat-bar-fill { height: 100%; border-radius: 999px; background: #1A73E8; }
.pp-page-title {
    font-size: 24px; font-weight: 700; letter-spacing: -0.02em; color: #0F172A !important;
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
}
.pp-page-sub { font-size: 13px; color: #64748B !important; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
MODELS_ROOT = BASE_DIR / "models"
DEMO_DATA_ROOT = BASE_DIR / "demo_data"


@st.cache_resource(show_spinner="Scanning models/ for PulsePod checkpoints...")
def get_catalog():
    return discover_checkpoints(MODELS_ROOT)


@st.cache_resource(show_spinner="Loading MIT-BIH checkpoint...")
def load_mitbih_model(path_str: str) -> MITBIHPredictor:
    return MITBIHPredictor(path_str, device="cpu")


@st.cache_resource(show_spinner="Loading PTB-XL checkpoint...")
def load_ptbxl_model(path_str: str) -> PTBXLPredictor:
    return PTBXLPredictor(path_str, device="cpu")


def _load_manifest_thresholds(manifest_path: Path, ens_key: str) -> Optional[list]:
    if not manifest_path.exists():
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["ensembles"][ens_key]["fold10_metrics"]["thresholds"]
    except Exception:
        return None


def _gauss(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def generate_demo_mitbih_record(rec_id: str, duration_s: int = 90, fs: int = 360) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rec_path = DEMO_DATA_ROOT / "mitbih" / rec_id
    if rec_path.with_suffix(".dat").exists() and rec_path.with_suffix(".atr").exists():
        try:
            import wfdb
            rec = wfdb.rdrecord(str(rec_path), sampto=duration_s * fs)
            ann = wfdb.rdann(str(rec_path), "atr", sampto=duration_s * fs)
            mlii_idx = rec.sig_name.index("MLII")
            sig = rec.p_signal[:, mlii_idx].astype(np.float32)
            peaks, labels = [], []
            for s, sym in zip(ann.sample, ann.symbol):
                if sym in AAMI_MAP:
                    peaks.append(int(s))
                    labels.append(AAMI_MAP[sym])
            return sig, np.asarray(peaks, dtype=np.int64), np.asarray(labels)
        except Exception:
            pass

    rng = np.random.default_rng({"200": 2001, "232": 2321, "100": 1001, "213": 2131}.get(rec_id, 42))
    presets = {
        "200": (0.28, 0.03, 0.015, 0.75),
        "232": (0.01, 0.34, 0.005, 0.84),
        "100": (0.005, 0.025, 0.0, 0.80),
        "213": (0.16, 0.02, 0.09, 0.70),
    }
    p_v, p_s, p_f, base_rr = presets.get(rec_id, (0.12, 0.05, 0.01, 0.78))

    n_samples = duration_s * fs
    t_grid = np.arange(n_samples, dtype=np.float32) / fs
    sig = 0.028 * np.sin(2 * np.pi * 0.22 * t_grid) + rng.normal(0, 0.011, size=n_samples).astype(np.float32)

    peaks, labels = [], []
    t_cur, prev = 0.7, "N"
    while t_cur < duration_s - 0.8:
        u = rng.random()
        cls = "V" if u < p_v else ("S" if u < p_v + p_s else ("F" if u < p_v + p_s + p_f else "N"))
        rr = base_rr + rng.uniform(-0.03, 0.03)
        if cls == "V":
            rr = base_rr * rng.uniform(0.62, 0.72)
        elif cls == "S":
            rr = base_rr * rng.uniform(0.70, 0.80)
        elif prev == "V":
            rr = base_rr * rng.uniform(1.25, 1.38)
        t_cur += rr
        if t_cur >= duration_s - 0.6:
            break
        r_idx = int(round(t_cur * fs))
        s_idx, e_idx = max(0, r_idx - 150), min(n_samples, r_idx + 150)
        dt = (np.arange(s_idx, e_idx) - r_idx) / float(fs)
        if cls == "N":
            w = _gauss(dt, -0.16, 0.025, 0.14) + _gauss(dt, -0.032, 0.009, -0.14) + _gauss(dt, 0.0, 0.011, 1.18) + _gauss(dt, 0.032, 0.011, -0.26) + _gauss(dt, 0.21, 0.045, 0.30)
        elif cls == "S":
            w = _gauss(dt, -0.12, 0.02, -0.06) + _gauss(dt, -0.025, 0.008, -0.10) + _gauss(dt, 0.0, 0.009, 1.02) + _gauss(dt, 0.026, 0.01, -0.20) + _gauss(dt, 0.19, 0.04, 0.22)
        elif cls == "V":
            w = _gauss(dt, -0.045, 0.022, 0.36) + _gauss(dt, 0.01, 0.032, -1.22) + _gauss(dt, 0.085, 0.028, 0.18) + _gauss(dt, 0.22, 0.055, 0.48)
        else:
            w = _gauss(dt, -0.14, 0.024, 0.09) + _gauss(dt, -0.025, 0.014, -0.18) + _gauss(dt, 0.0, 0.022, 0.72) + _gauss(dt, 0.045, 0.024, -0.62) + _gauss(dt, 0.22, 0.05, 0.32)
        sig[s_idx:e_idx] += w.astype(np.float32)
        peaks.append(r_idx)
        labels.append(cls)
        prev = cls

    return sig, np.asarray(peaks, dtype=np.int64), np.asarray(labels)


def generate_demo_ptbxl_12lead(demo_key: str, duration_s: int = 10, fs: int = 100) -> np.ndarray:
    npy_path = DEMO_DATA_ROOT / "ptbxl" / f"{demo_key}.npy"
    if npy_path.exists():
        return np.load(npy_path).astype(np.float32)

    n = duration_s * fs
    t = np.arange(n, dtype=np.float32) / fs
    rr = 0.74 if demo_key == "mi" else (0.88 if demo_key == "cd" else 0.82)
    phase = np.mod(t, rr) - rr * 0.45
    out = np.zeros((12, n), dtype=np.float32)

    for idx, lead in enumerate(LEADS_12_ORDER):
        p = _gauss(phase, -0.16, 0.025, 0.09)
        q = _gauss(phase, -0.032, 0.009, -0.09)
        r = _gauss(phase, 0.0, 0.012, 0.75)
        s = _gauss(phase, 0.032, 0.012, -0.18)
        st = np.zeros_like(phase)
        tw = _gauss(phase, 0.21, 0.048, 0.22)

        if lead == "aVR":
            w = -(p + q + r + s + tw) * 0.85
        else:
            if demo_key == "mi" and lead in ("V2", "V3", "V4"):
                q = _gauss(phase, -0.035, 0.014, -0.35)
                r = _gauss(phase, 0.0, 0.012, 0.30)
                st = _gauss(phase, 0.11, 0.055, 0.42)
                tw = _gauss(phase, 0.22, 0.05, 0.28)
            elif demo_key == "hyp":
                if lead in ("V5", "V6", "I", "aVL"):
                    r = _gauss(phase, 0.0, 0.013, 1.95)
                    tw = _gauss(phase, 0.22, 0.05, -0.24)
                elif lead in ("V1", "V2"):
                    r = _gauss(phase, 0.0, 0.01, 0.20)
                    s = _gauss(phase, 0.035, 0.016, -1.75)
            elif demo_key == "cd":
                r = _gauss(phase, -0.018, 0.018, 0.70) + _gauss(phase, 0.025, 0.020, 0.65)
                s = _gauss(phase, 0.065, 0.018, -0.22)
                tw = _gauss(phase, 0.24, 0.055, -0.26)
            w = p + q + r + s + st + tw

        out[idx] = w + 0.015 * np.sin(2 * np.pi * 0.25 * t)
    return out


def parse_uploaded_ecg(uploaded_file) -> np.ndarray:
    if uploaded_file.name.endswith(".npy"):
        return np.load(io.BytesIO(uploaded_file.getvalue())).astype(np.float32)
    df = pd.read_csv(uploaded_file, header=None)
    try:
        arr = df.to_numpy(dtype=np.float32)
    except ValueError:
        uploaded_file.seek(0)
        arr = pd.read_csv(uploaded_file).to_numpy(dtype=np.float32)
    return arr


MITBIH_LIVE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    overflow: hidden;
    background: #FFFFFF; color: #0F172A;
  }
  body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
    padding: 2px 2px 12px 2px;
  }
  .mono { font-family: 'JetBrains Mono', ui-monospace, monospace; }
  .kpi-row { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }
  .kpi {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 3px solid;
    border-radius: 12px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.03);
  }
  .kpi-top { display: flex; justify-content: space-between; align-items: center; }
  .kpi-lbl { font-size: 11.5px; font-weight: 600; color: #64748B; }
  .kpi-pct { font-size: 11px; font-weight: 600; padding: 1px 6px; border-radius: 5px; }
  .kpi-val { font-size: 24px; font-weight: 700; color: #0F172A; margin-top: 6px; line-height: 1.1; }
  .kpi-bar-bg { width: 100%; height: 4px; border-radius: 999px; background: #F1F5F9; margin-top: 8px; overflow: hidden; }
  .kpi-bar-fill { height: 100%; border-radius: 999px; transition: width 0.12s linear; }
  .card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.03); overflow: hidden; margin-bottom: 14px;
  }
  .card-hdr {
    padding: 10px 14px; background: #F8FAFC; border-bottom: 1px solid #E2E8F0;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  .card-title { font-size: 12.5px; font-weight: 600; color: #0F172A; display: flex; align-items: center; gap: 8px; }
  .pill-tag {
    font-size: 10.5px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
    background: #EFF6FF; color: #1A73E8; border: 1px solid #DBEAFE;
  }
  .ctrl-group { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
  .btn-play {
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 14px;
    border-radius: 8px; border: none; background: #1A73E8; color: #FFFFFF;
    font-size: 12px; font-weight: 600; cursor: pointer; min-width: 82px; justify-content: center;
  }
  .btn-play:hover { background: #1557B0; }
  .btn-play.paused { background: #0F172A; }
  .seg { display: inline-flex; padding: 2px; border-radius: 8px; background: #E2E8F0; gap: 2px; }
  .seg button {
    border: none; background: transparent; color: #475569; font-size: 11px; font-weight: 600;
    padding: 4px 8px; border-radius: 6px; cursor: pointer;
  }
  .seg button.active { background: #FFFFFF; color: #0F172A; box-shadow: 0 1px 2px rgba(0,0,0,0.08); }
  .btn-lite {
    padding: 5px 10px; border-radius: 8px; border: 1px solid #CBD5E1; background: #FFFFFF;
    color: #334155; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }
  .btn-lite:hover { border-color: #1A73E8; color: #1A73E8; }
  .scrubber-wrap { display: inline-flex; align-items: center; gap: 8px; font-size: 11.5px; color: #64748B; }
  input[type="range"] { accent-color: #1A73E8; cursor: pointer; width: 120px; }
  .canvas-box { position: relative; width: 100%; background: #FFFFFF; padding: 6px 8px; }
  #ecgCanvas { width: 100%; height: 270px; display: block; cursor: crosshair; }
  .tooltip {
    display: none; position: absolute; z-index: 30; pointer-events: none;
    background: rgba(15, 23, 42, 0.95); color: #FFFFFF; border-radius: 8px;
    padding: 8px 11px; font-size: 11.5px; min-width: 178px;
    box-shadow: 0 8px 20px rgba(15,23,42,0.22); border: 1px solid #334155;
  }
  .tt-row { display: flex; justify-content: space-between; gap: 12px; margin-top: 3px; font-size: 11px; color: #CBD5E1; }
  .neural-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px 14px; }
  .neural-single { padding: 12px 14px; }
  .sub-panel { border: 1px solid #E2E8F0; border-radius: 10px; padding: 10px 12px; background: #FFFFFF; }
  .sub-title { font-size: 11px; font-weight: 600; color: #475569; margin-bottom: 6px; display: flex; justify-content: space-between; }
  #neuralCanvasA, #neuralCanvasB { width: 100%; height: 145px; display: block; }
  #ensembleBars { display: flex; flex-direction: column; gap: 10px; padding: 6px 2px; }
  .ens-row { display: grid; grid-template-columns: 140px 1fr 54px; align-items: center; gap: 10px; font-size: 12px; }
  .ens-track { height: 16px; border-radius: 6px; background: #F1F5F9; overflow: hidden; }
  .ens-fill { height: 100%; border-radius: 6px; transition: width 0.14s ease-out; }
  .lower-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; margin-bottom: 14px; }
  #rrCanvas { width: 100%; height: 225px; display: block; }
  .tbl-wrap { max-height: 228px; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th {
    position: sticky; top: 0; background: #F8FAFC; color: #64748B; font-size: 10.5px;
    text-transform: uppercase; letter-spacing: 0.04em; text-align: left;
    padding: 8px 10px; border-bottom: 1px solid #E2E8F0;
  }
  td { padding: 7px 10px; border-bottom: 1px solid #F1F5F9; color: #0F172A; }
  tr.click-row { cursor: pointer; }
  tr.click-row:hover { background: #F8FAFC; }
  .cls-chip {
    display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px;
    border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid;
  }
  .flt-pill {
    border: 1px solid #E2E8F0; background: #FFFFFF; color: #475569; font-size: 11px;
    font-weight: 600; padding: 3px 9px; border-radius: 999px; cursor: pointer;
  }
  .flt-pill.active { background: #0F172A; color: #FFFFFF; border-color: #0F172A; }
  .cm-tbl th, .cm-tbl td { text-align: center; padding: 9px 10px; border: 1px solid #E2E8F0; }
  .cm-tbl th:first-child, .cm-tbl td:first-child { text-align: left; background: #F8FAFC; font-weight: 700; width: 110px; }
  @media (max-width: 900px) {
    .kpi-row { grid-template-columns: repeat(2, 1fr); }
    .neural-grid, .lower-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div id="appRoot">
  <div class="kpi-row">
    <div class="kpi" style="border-top-color:#059669;">
      <div class="kpi-top"><span class="kpi-lbl">Normal (N)</span><span id="pctN" class="kpi-pct mono" style="background:#ECFDF5;color:#059669;">0.0%</span></div>
      <div id="cntN" class="kpi-val mono">0</div>
      <div class="kpi-bar-bg"><div id="barN" class="kpi-bar-fill" style="width:0%;background:#059669;"></div></div>
    </div>
    <div class="kpi" style="border-top-color:#D97706;">
      <div class="kpi-top"><span class="kpi-lbl">Supraventricular (S)</span><span id="pctS" class="kpi-pct mono" style="background:#FFFBEB;color:#D97706;">0.0%</span></div>
      <div id="cntS" class="kpi-val mono">0</div>
      <div class="kpi-bar-bg"><div id="barS" class="kpi-bar-fill" style="width:0%;background:#D97706;"></div></div>
    </div>
    <div class="kpi" style="border-top-color:#DC2626;">
      <div class="kpi-top"><span class="kpi-lbl">Ventricular (V)</span><span id="pctV" class="kpi-pct mono" style="background:#FEF2F2;color:#DC2626;">0.0%</span></div>
      <div id="cntV" class="kpi-val mono">0</div>
      <div class="kpi-bar-bg"><div id="barV" class="kpi-bar-fill" style="width:0%;background:#DC2626;"></div></div>
    </div>
    <div class="kpi" style="border-top-color:#0284C7;">
      <div class="kpi-top"><span class="kpi-lbl">Fusion (F)</span><span id="pctF" class="kpi-pct mono" style="background:#F0F9FF;color:#0284C7;">0.0%</span></div>
      <div id="cntF" class="kpi-val mono">0</div>
      <div class="kpi-bar-bg"><div id="barF" class="kpi-bar-fill" style="width:0%;background:#0284C7;"></div></div>
    </div>
    <div class="kpi" style="border-top-color:#1A73E8;">
      <div class="kpi-top"><span class="kpi-lbl">Live Heart Rate</span><span class="kpi-pct mono" style="background:#EFF6FF;color:#1A73E8;">BPM</span></div>
      <div id="liveHr" class="kpi-val mono">--</div>
      <div id="liveProcessed" style="font-size:11px;color:#64748B;margin-top:5px;" class="mono">0 / 0 beats</div>
    </div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <div class="ctrl-group">
        <button id="playBtn" class="btn-play">⏸ Pause</button>
        <div class="seg" id="speedSeg">
          <button data-spd="0.5">0.5x</button>
          <button data-spd="1" class="active">1x</button>
          <button data-spd="2">2x</button>
          <button data-spd="5">5x</button>
        </div>
        <div class="seg" id="winSeg">
          <button data-win="5">5s</button>
          <button data-win="10" class="active">10s</button>
          <button data-win="15">15s</button>
        </div>
        <button id="gridBtn" class="btn-lite">ECG Grid: ON</button>
      </div>
      <div class="ctrl-group">
        <div class="scrubber-wrap">
          <span>Time</span>
          <input id="timeSlider" type="range" min="0" max="90" step="0.1" value="3.5" />
          <span id="timeVal" class="mono" style="color:#0F172A;font-weight:600;min-width:44px;">3.5s</span>
        </div>
        <button id="jumpBtn" class="btn-lite" style="border-color:#1A73E8;color:#1A73E8;">Jump to Next Abnormal →</button>
      </div>
    </div>
    <div class="canvas-box">
      <canvas id="ecgCanvas"></canvas>
      <div id="ecgTip" class="tooltip"></div>
    </div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <div class="card-title">
        <span style="color:#1A73E8;">●</span>
        <span id="neuralHeaderTitle">Live Neural Simulation</span>
      </div>
      <span id="neuralSyncBadge" class="pill-tag mono">Synced to Inference Gate</span>
    </div>
    <div id="neuralDualWrap" class="neural-grid">
      <div class="sub-panel">
        <div class="sub-title"><span id="neuralSubA">Delta Spike Train Raster</span><span id="neuralMetaA" class="mono" style="color:#1A73E8;">16 steps</span></div>
        <canvas id="neuralCanvasA"></canvas>
      </div>
      <div class="sub-panel">
        <div class="sub-title"><span id="neuralSubB">LIF Neuron Membrane Potential V(t)</span><span id="neuralMetaB" class="mono" style="color:#DC2626;">θ = 1.0</span></div>
        <canvas id="neuralCanvasB"></canvas>
      </div>
    </div>
    <div id="neuralEnsWrap" class="neural-single" style="display:none;">
      <div class="sub-title"><span id="ensBeatTitle">2-Model Consensus Voting — Waiting for Beat</span><span class="mono" style="color:#1A73E8;">Real PyTorch Softmax</span></div>
      <div id="ensembleBars"></div>
    </div>
  </div>

  <div class="lower-grid">
    <div class="card" style="margin-bottom:0;">
      <div class="card-hdr">
        <div class="card-title">Live RR Interval Tachogram</div>
        <div class="mono" style="font-size:10.5px;display:flex;gap:8px;">
          <span style="color:#059669;">● N</span>
          <span style="color:#D97706;">● S</span>
          <span style="color:#DC2626;">● V</span>
          <span style="color:#0284C7;">● F</span>
        </div>
      </div>
      <div class="canvas-box"><canvas id="rrCanvas"></canvas></div>
    </div>

    <div class="card" style="margin-bottom:0;">
      <div class="card-hdr">
        <div class="card-title">Live Flagged Abnormal Beats <span id="flaggedCountBadge" class="pill-tag mono">0</span></div>
        <div class="ctrl-group">
          <div id="fltPills" style="display:flex;gap:4px;">
            <button class="flt-pill active" data-flt="ALL">ALL</button>
            <button class="flt-pill" data-flt="S">S</button>
            <button class="flt-pill" data-flt="V">V</button>
            <button class="flt-pill" data-flt="F">F</button>
          </div>
          <button id="csvBtn" class="btn-lite">Export CSV</button>
        </div>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>Time</th><th>Class</th><th>Conf.</th><th>RR</th></tr></thead>
          <tbody id="flaggedBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div id="cmCard" class="card" style="margin-bottom:0;">
    <div class="card-hdr">
      <div class="card-title">Live 4×4 Confusion Matrix (Actual vs. Predicted)</div>
      <span id="cmMatchBadge" class="pill-tag mono" style="background:#ECFDF5;color:#059669;border-color:#A7F3D0;">Match: --%</span>
    </div>
    <div style="padding:12px 14px;overflow-x:auto;">
      <table class="cm-tbl mono">
        <thead>
          <tr>
            <th>Actual \ Pred</th>
            <th style="color:#059669;">N</th>
            <th style="color:#D97706;">S</th>
            <th style="color:#DC2626;">V</th>
            <th style="color:#0284C7;">F</th>
          </tr>
        </thead>
        <tbody id="cmBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
(function () {
  const DATA = %%PAYLOAD_JSON%%;
  const COLORS = {
    N: { hex: '#059669', bg: '#ECFDF5', bd: '#A7F3D0', name: 'Normal' },
    S: { hex: '#D97706', bg: '#FFFBEB', bd: '#FDE68A', name: 'Supravent.' },
    V: { hex: '#DC2626', bg: '#FEF2F2', bd: '#FECACA', name: 'Ventricular' },
    F: { hex: '#0284C7', bg: '#F0F9FF', bd: '#BAE6FD', name: 'Fusion' },
  };
  const CLASSES = ['N', 'S', 'V', 'F'];

  const sig = DATA.signal;
  const fs = DATA.display_fs;
  const dur = DATA.duration_s;
  const beats = DATA.beats;
  const neuralMode = DATA.neural_mode;
  const hasTruth = DATA.has_truth;

  const state = {
    playing: true,
    speed: 1.0,
    windowSec: 10,
    showGrid: true,
    gateTime: Math.min(4.0, Math.max(1.0, dur * 0.1)),
    filter: 'ALL',
    lastCount: -1,
    lastFrameTs: performance.now(),
    renderedBeats: [],
  };

  if (neuralMode === 'snn') {
    document.getElementById('neuralHeaderTitle').textContent = 'Live Neural Simulation — ECG_SNN (Real LIF Spike Raster + Membrane Potential)';
    document.getElementById('neuralSubA').textContent = 'LIF Layer-4 Spike Train Raster (12 Neurons × 16 Steps)';
    document.getElementById('neuralSubB').textContent = 'Mean LIF Membrane Potential V(t) Across 16 Steps';
  } else if (neuralMode === 'cnnlstm') {
    document.getElementById('neuralHeaderTitle').textContent = 'Live Neural Simulation — ECG_CNNLSTM (1D-CNN Filters + 10-Beat LSTM Hidden States)';
    document.getElementById('neuralSubA').textContent = '1D-CNN Beat Morphology Filter Energies (16 Channels)';
    document.getElementById('neuralSubB').textContent = 'Causal 10-Beat LSTM Hidden State Norm ||h_t||';
    document.getElementById('neuralMetaA').textContent = 'ResNet1D Enc';
    document.getElementById('neuralMetaB').textContent = 'seq_len = 10';
  } else {
    document.getElementById('neuralHeaderTitle').textContent = 'Live Neural Simulation — Ensemble (ECG_CNNLSTM + ECG_SNN Consensus Voting)';
    document.getElementById('neuralDualWrap').style.display = 'none';
    document.getElementById('neuralEnsWrap').style.display = 'block';
  }
  if (!hasTruth) document.getElementById('cmCard').style.display = 'none';

  const slider = document.getElementById('timeSlider');
  slider.max = dur.toFixed(1);
  slider.value = state.gateTime.toFixed(1);

  function setupCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function getProcessedCount(t) {
    let lo = 0, hi = beats.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (beats[mid].t <= t) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  function updateKPIsAndTables(nProc) {
    const counts = { N: 0, S: 0, V: 0, F: 0 };
    const cm = { N: {N:0,S:0,V:0,F:0}, S: {N:0,S:0,V:0,F:0}, V: {N:0,S:0,V:0,F:0}, F: {N:0,S:0,V:0,F:0} };
    let matches = 0;
    const flagged = [];

    for (let i = 0; i < nProc; i++) {
      const b = beats[i];
      counts[b.p]++;
      if (hasTruth && b.g) {
        cm[b.g][b.p]++;
        if (b.g === b.p) matches++;
      }
      if (b.p !== 'N') flagged.push(b);
    }

    const denom = Math.max(1, nProc);
    CLASSES.forEach(c => {
      const pct = (counts[c] / denom) * 100;
      document.getElementById('cnt' + c).textContent = counts[c];
      document.getElementById('pct' + c).textContent = pct.toFixed(1) + '%';
      document.getElementById('bar' + c).style.width = pct.toFixed(1) + '%';
    });

    if (nProc > 0) {
      const startI = Math.max(0, nProc - 6);
      let rrSum = 0;
      for (let i = startI; i < nProc; i++) rrSum += beats[i].rr;
      const bpm = 60000.0 / (rrSum / (nProc - startI));
      document.getElementById('liveHr').textContent = Math.round(bpm);
    } else {
      document.getElementById('liveHr').textContent = '--';
    }
    document.getElementById('liveProcessed').textContent = `${nProc} / ${beats.length} beats`;
    document.getElementById('flaggedCountBadge').textContent = flagged.length;

    const filtered = flagged.filter(b => state.filter === 'ALL' || b.p === state.filter).reverse();
    const tbody = document.getElementById('flaggedBody');
    if (filtered.length === 0) {
      tbody.innerHTML = '<tr><td colspan="4" style="text-align:center;color:#94A3B8;padding:24px;">No abnormal beats crossed gate yet.</td></tr>';
    } else {
      tbody.innerHTML = filtered.slice(0, 60).map(b => {
        const col = COLORS[b.p];
        return `<tr class="click-row" data-t="${b.t}">
          <td class="mono" style="font-weight:600;">${b.t.toFixed(2)}s</td>
          <td><span class="cls-chip" style="background:${col.bg};color:${col.hex};border-color:${col.bd};">${b.p} · ${col.name}</span></td>
          <td class="mono">${(b.c * 100).toFixed(1)}%</td>
          <td class="mono" style="color:#64748B;">${Math.round(b.rr)} ms</td>
        </tr>`;
      }).join('');
    }

    if (hasTruth) {
      const acc = nProc > 0 ? ((matches / nProc) * 100).toFixed(1) : '--';
      document.getElementById('cmMatchBadge').textContent = `Match: ${acc}%`;
      let maxCell = 1;
      CLASSES.forEach(a => CLASSES.forEach(p => { if (cm[a][p] > maxCell) maxCell = cm[a][p]; }));
      document.getElementById('cmBody').innerHTML = CLASSES.map(act => {
        const tds = CLASSES.map(pr => {
          const v = cm[act][pr];
          const alpha = v === 0 ? 0 : 0.09 + (v / maxCell) * 0.78;
          const txt = alpha > 0.48 ? '#FFFFFF' : '#0F172A';
          return `<td style="background:rgba(26,115,232,${alpha.toFixed(2)});color:${txt};font-weight:600;">${v}</td>`;
        }).join('');
        return `<tr><td style="color:${COLORS[act].hex};">${act}</td>${tds}</tr>`;
      }).join('');
    }

    drawRRTachogram(nProc);
    drawNeuralPanel(nProc - 1);
  }

  function drawECG(nProc) {
    const canvas = document.getElementById('ecgCanvas');
    const { ctx, w, h } = setupCanvas(canvas);
    const padL = 40, padR = 12, padT = 28, padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const gateFrac = 0.78;
    const span = state.windowSec;
    const tStart = state.gateTime - gateFrac * span;
    const tEnd = tStart + span;

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    if (state.showGrid) {
      ctx.strokeStyle = '#F8E7E9';
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      const m0 = Math.ceil(tStart / 0.2) * 0.2;
      for (let s = m0; s <= tEnd; s += 0.2) {
        const x = padL + ((s - tStart) / span) * plotW;
        ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH);
      }
      for (let i = 0; i <= 12; i++) {
        const y = padT + (i / 12) * plotH;
        ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y);
      }
      ctx.stroke();

      ctx.strokeStyle = '#F1D0D5';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let s = Math.ceil(tStart); s <= tEnd; s += 1) {
        const x = padL + ((s - tStart) / span) * plotW;
        ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH);
      }
      for (let i = 0; i <= 4; i++) {
        const y = padT + (i / 4) * plotH;
        ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y);
      }
      ctx.stroke();
    }

    const gateX = padL + gateFrac * plotW;
    ctx.fillStyle = 'rgba(248, 250, 252, 0.55)';
    ctx.fillRect(gateX, padT, padL + plotW - gateX, plotH);

    const yMin = DATA.y_min, yMax = DATA.y_max;
    const toX = (t) => padL + ((t - tStart) / span) * plotW;
    const toY = (v) => padT + ((yMax - v) / (yMax - yMin)) * plotH;

    const drawSegment = (tA, tB, color, lw) => {
      const i0 = Math.max(0, Math.floor(tA * fs));
      const i1 = Math.min(sig.length - 1, Math.ceil(tB * fs));
      if (i1 <= i0) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      const step = Math.max(1, Math.floor((i1 - i0) / (plotW * 1.5)));
      let first = true;
      for (let i = i0; i <= i1; i += step) {
        const x = toX(i / fs), y = toY(sig[i]);
        if (first) { ctx.moveTo(x, y); first = false; }
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    drawSegment(tStart, state.gateTime, '#0F172A', 1.5);
    drawSegment(state.gateTime, tEnd, '#94A3B8', 1.25);

    ctx.strokeStyle = '#1A73E8';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(gateX, padT); ctx.lineTo(gateX, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#1A73E8';
    ctx.font = '700 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText('INFERENCE GATE', gateX, 12);

    state.renderedBeats = [];
    for (let i = 0; i < beats.length; i++) {
      const b = beats[i];
      if (b.t < tStart || b.t > tEnd) continue;
      if (b.t > state.gateTime) continue;

      const x = toX(b.t);
      const sIdx = Math.min(sig.length - 1, Math.max(0, Math.round(b.t * fs)));
      const y = toY(sig[sIdx]);
      const col = COLORS[b.p];

      if (b.p !== 'N') {
        ctx.strokeStyle = col.hex + '4D';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(x, padT + 18); ctx.lineTo(x, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const age = state.gateTime - b.t;
      if (age >= 0 && age < 0.65) {
        const progress = age / 0.65;
        ctx.strokeStyle = col.hex;
        ctx.globalAlpha = 1.0 - progress;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, y, 5 + progress * 16, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }

      ctx.fillStyle = col.hex;
      ctx.beginPath();
      ctx.arc(x, y, b.p === 'N' ? 2.8 : 4.0, 0, Math.PI * 2);
      ctx.fill();

      const bw = 20, bh = 15, bx = x - bw / 2, by = padT - 19;
      ctx.fillStyle = col.bg;
      ctx.strokeStyle = col.hex;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = col.hex;
      ctx.font = '700 9.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(b.p, x, by + bh / 2 + 0.5);

      state.renderedBeats.push({ x, y, beat: b, amp: sig[sIdx] });
    }

    ctx.fillStyle = '#64748B';
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xStep = span <= 5 ? 1 : span <= 10 ? 1 : 2;
    for (let s = Math.max(0, Math.ceil(tStart)); s <= tEnd; s += xStep) {
      ctx.fillText(s + 's', toX(s), padT + plotH + 6);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    [-1.0, 0.0, 1.0].forEach(mv => {
      if (mv >= yMin && mv <= yMax) ctx.fillText(mv.toFixed(1), padL - 6, toY(mv));
    });

    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);
  }

  function drawNeuralPanel(beatIdx) {
    if (beatIdx < 0 || beatIdx >= beats.length) return;
    const b = beats[beatIdx];
    const col = COLORS[b.p];
    document.getElementById('neuralSyncBadge').textContent = `Beat #${beatIdx + 1} (${b.p} · ${(b.c*100).toFixed(1)}%) @ ${b.t.toFixed(2)}s`;

    if (neuralMode === 'ensemble') {
      document.getElementById('ensBeatTitle').textContent = `2-Model Consensus Voting — Beat #${beatIdx + 1} (${b.p} · ${col.name})`;
      const pIdx = CLASSES.indexOf(b.p);
      const pLstm = b.p_lstm ? b.p_lstm[pIdx] : b.c;
      const pSnn  = b.p_snn  ? b.p_snn[pIdx]  : b.c;
      const rows = [
        { name: 'ECG_CNNLSTM', val: pLstm, c: '#1A73E8' },
        { name: 'ECG_SNN (16-step)', val: pSnn, c: '#0284C7' },
        { name: 'CONSENSUS', val: b.c, c: col.hex },
      ];
      document.getElementById('ensembleBars').innerHTML = rows.map(r => `
        <div class="ens-row">
          <span class="mono" style="font-weight:600;color:#334155;">${r.name}</span>
          <div class="ens-track"><div class="ens-fill" style="width:${(r.val*100).toFixed(1)}%;background:${r.c};"></div></div>
          <span class="mono" style="font-weight:700;color:${r.c};text-align:right;">${(r.val*100).toFixed(1)}%</span>
        </div>`).join('');
      return;
    }

    const cA = document.getElementById('neuralCanvasA');
    const cB = document.getElementById('neuralCanvasB');
    const { ctx: gA, w: wA, h: hA } = setupCanvas(cA);
    const { ctx: gB, w: wB, h: hB } = setupCanvas(cB);
    gA.fillStyle = '#FFFFFF'; gA.fillRect(0, 0, wA, hA);
    gB.fillStyle = '#FFFFFF'; gB.fillRect(0, 0, wB, hB);

    if (neuralMode === 'snn' && b.spk && b.mem) {
      const nNeu = b.spk.length, nStp = b.spk[0].length;
      const pad = 14, pw = wA - 2 * pad, ph = hA - 2 * pad;
      gA.strokeStyle = '#F1F5F9'; gA.lineWidth = 1;
      for (let r = 0; r < nNeu; r++) {
        const y = pad + ((r + 0.5) / nNeu) * ph;
        gA.beginPath(); gA.moveTo(pad, y); gA.lineTo(pad + pw, y); gA.stroke();
        for (let s = 0; s < nStp; s++) {
          if (b.spk[r][s] > 0) {
            const x = pad + ((s + 0.5) / nStp) * pw;
            gA.strokeStyle = r % 2 === 0 ? '#1A73E8' : '#0284C7';
            gA.lineWidth = 2.2;
            gA.beginPath(); gA.moveTo(x, y - 4); gA.lineTo(x, y + 4); gA.stroke();
            gA.strokeStyle = '#F1F5F9'; gA.lineWidth = 1;
          }
        }
      }
      const mem = b.mem;
      const mMin = Math.min(0, ...mem), mMax = Math.max(1.15, ...mem) + 0.1;
      const pL = 28, pR = 12, pT = 14, pB = 18;
      const mw = wB - pL - pR, mh = hB - pT - pB;
      const toY = v => pT + ((mMax - v) / (mMax - mMin)) * mh;
      const yTh = toY(1.0);
      gB.strokeStyle = '#DC2626'; gB.setLineDash([4, 3]); gB.lineWidth = 1.2;
      gB.beginPath(); gB.moveTo(pL, yTh); gB.lineTo(pL + mw, yTh); gB.stroke();
      gB.setLineDash([]);
      gB.strokeStyle = col.hex; gB.lineWidth = 2;
      gB.beginPath();
      mem.forEach((v, idx) => {
        const x = pL + (idx / Math.max(1, mem.length - 1)) * mw;
        const y = toY(v);
        if (idx === 0) gB.moveTo(x, y); else gB.lineTo(x, y);
      });
      gB.stroke();
      mem.forEach((v, idx) => {
        const x = pL + (idx / Math.max(1, mem.length - 1)) * mw;
        gB.fillStyle = col.hex;
        gB.beginPath(); gB.arc(x, toY(v), 2.5, 0, Math.PI * 2); gB.fill();
      });
    } else if (neuralMode === 'cnnlstm' && b.conv && b.lstm) {
      const vals = b.conv;
      const mx = Math.max(0.1, ...vals);
      const pad = 14, pw = wA - 2 * pad, ph = hA - 2 * pad;
      const bw = pw / vals.length - 3;
      vals.forEach((v, idx) => {
        const bh = (v / mx) * (ph - 8);
        const x = pad + idx * (bw + 3);
        gA.fillStyle = idx % 2 === 0 ? '#1A73E8' : '#38BDF8';
        gA.beginPath(); gA.roundRect(x, pad + ph - bh, bw, bh, 3); gA.fill();
      });
      const norms = b.lstm;
      const mn = Math.min(...norms) * 0.9, mx2 = Math.max(...norms) * 1.1 + 0.05;
      const pL = 24, pR = 14, pT = 16, pB = 22;
      const mw = wB - pL - pR, mh = hB - pT - pB;
      const toY = v => pT + ((mx2 - v) / (mx2 - mn)) * mh;
      gB.strokeStyle = '#1A73E8'; gB.lineWidth = 2;
      gB.beginPath();
      norms.forEach((v, idx) => {
        const x = pL + (idx / Math.max(1, norms.length - 1)) * mw;
        if (idx === 0) gB.moveTo(x, toY(v)); else gB.lineTo(x, toY(v));
      });
      gB.stroke();
      norms.forEach((v, idx) => {
        const x = pL + (idx / Math.max(1, norms.length - 1)) * mw;
        const isLast = idx === norms.length - 1;
        gB.fillStyle = isLast ? col.hex : '#1A73E8';
        gB.beginPath(); gB.arc(x, toY(v), isLast ? 4.5 : 2.8, 0, Math.PI * 2); gB.fill();
      });
      gB.fillStyle = '#64748B'; gB.font = '500 9.5px "JetBrains Mono", monospace';
      gB.fillText('t-9', pL, hB - 6);
      gB.textAlign = 'right';
      gB.fillText('current beat (t)', pL + mw, hB - 6);
    }
  }

  function drawRRTachogram(nProc) {
    const canvas = document.getElementById('rrCanvas');
    const { ctx, w, h } = setupCanvas(canvas);
    const padL = 44, padR = 14, padT = 14, padB = 24;
    const pw = w - padL - padR, ph = h - padT - padB;
    ctx.fillStyle = '#FFFFFF'; ctx.fillRect(0, 0, w, h);

    const yMin = 300, yMax = 1300;
    const toY = ms => padT + ((yMax - Math.max(yMin, Math.min(yMax, ms))) / (yMax - yMin)) * ph;

    ctx.strokeStyle = '#F1F5F9'; ctx.lineWidth = 1;
    ctx.fillStyle = '#64748B'; ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    [400, 600, 800, 1000, 1200].forEach(ms => {
      const y = toY(ms);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
      ctx.fillText(ms, padL - 6, y);
    });

    if (nProc <= 0) return;
    const startI = Math.max(0, nProc - 40);
    const slice = beats.slice(startI, nProc);
    const t0 = slice[0].t, t1 = Math.max(t0 + 5, slice[slice.length - 1].t);
    const toX = t => padL + ((t - t0) / (t1 - t0)) * pw;

    ctx.strokeStyle = '#CBD5E1'; ctx.lineWidth = 1.4;
    ctx.beginPath();
    slice.forEach((b, idx) => {
      const x = toX(b.t), y = toY(b.rr);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    slice.forEach(b => {
      ctx.fillStyle = COLORS[b.p].hex;
      ctx.beginPath();
      ctx.arc(toX(b.t), toY(b.rr), b.p === 'N' ? 3 : 4.5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function tick(now) {
    const dt = Math.min(0.1, (now - state.lastFrameTs) / 1000.0);
    state.lastFrameTs = now;

    if (state.playing) {
      state.gateTime += dt * state.speed;
      if (state.gateTime > dur) state.gateTime = 1.0;
      slider.value = state.gateTime.toFixed(1);
    }
    document.getElementById('timeVal').textContent = state.gateTime.toFixed(1) + 's';

    const nProc = getProcessedCount(state.gateTime);
    drawECG(nProc);
    if (nProc !== state.lastCount) {
      state.lastCount = nProc;
      updateKPIsAndTables(nProc);
    }
    requestAnimationFrame(tick);
  }

  const playBtn = document.getElementById('playBtn');
  playBtn.addEventListener('click', () => {
    state.playing = !state.playing;
    playBtn.textContent = state.playing ? '⏸ Pause' : '▶ Play';
    playBtn.classList.toggle('paused', !state.playing);
  });

  document.querySelectorAll('#speedSeg button').forEach(btn => {
    btn.addEventListener('click', () => {
      state.speed = parseFloat(btn.dataset.spd);
      document.querySelectorAll('#speedSeg button').forEach(b => b.classList.toggle('active', b === btn));
    });
  });

  document.querySelectorAll('#winSeg button').forEach(btn => {
    btn.addEventListener('click', () => {
      state.windowSec = parseInt(btn.dataset.win, 10);
      document.querySelectorAll('#winSeg button').forEach(b => b.classList.toggle('active', b === btn));
    });
  });

  document.getElementById('gridBtn').addEventListener('click', (e) => {
    state.showGrid = !state.showGrid;
    e.target.textContent = state.showGrid ? 'ECG Grid: ON' : 'ECG Grid: OFF';
  });

  slider.addEventListener('input', () => {
    state.gateTime = parseFloat(slider.value);
    state.lastCount = -1;
  });

  document.getElementById('jumpBtn').addEventListener('click', () => {
    let nxt = beats.find(b => b.p !== 'N' && b.t > state.gateTime + 0.15);
    if (!nxt) nxt = beats.find(b => b.p !== 'N');
    if (nxt) {
      state.gateTime = Math.min(dur, nxt.t + 0.08);
      slider.value = state.gateTime.toFixed(1);
      state.lastCount = -1;
    }
  });

  document.getElementById('flaggedBody').addEventListener('click', (e) => {
    const row = e.target.closest('tr[data-t]');
    if (!row) return;
    state.gateTime = Math.min(dur, parseFloat(row.dataset.t) + 0.08);
    slider.value = state.gateTime.toFixed(1);
    state.lastCount = -1;
  });

  document.querySelectorAll('#fltPills button').forEach(btn => {
    btn.addEventListener('click', () => {
      state.filter = btn.dataset.flt;
      document.querySelectorAll('#fltPills button').forEach(b => b.classList.toggle('active', b === btn));
      state.lastCount = -1;
    });
  });

  document.getElementById('csvBtn').addEventListener('click', () => {
    const nProc = getProcessedCount(state.gateTime);
    const lines = ['time_s,predicted_class,confidence,rr_ms,ground_truth'];
    for (let i = 0; i < nProc; i++) {
      const b = beats[i];
      if (b.p !== 'N') lines.push(`${b.t.toFixed(3)},${b.p},${b.c.toFixed(4)},${Math.round(b.rr)},${b.g || ''}`);
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'pulsepod_live_flagged_beats.csv';
    a.click();
  });

  const ecgCanvas = document.getElementById('ecgCanvas');
  const tip = document.getElementById('ecgTip');
  ecgCanvas.addEventListener('mousemove', (e) => {
    const rect = ecgCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    let best = null, bestD = 24;
    for (const item of state.renderedBeats) {
      const d = Math.abs(item.x - mx);
      if (d < bestD) { bestD = d; best = item; }
    }
    if (!best) { tip.style.display = 'none'; return; }
    const b = best.beat, col = COLORS[b.p];
    const trHtml = (hasTruth && b.g)
      ? `<div class="tt-row" style="border-top:1px solid #334155;padding-top:4px;margin-top:4px;"><span>Ground Truth</span><strong style="color:${b.g===b.p?'#34D399':'#FBBF24'};">${b.g===b.p?'Match':'Mismatch'} (${b.g})</strong></div>`
      : '';
    tip.innerHTML = `
      <div style="display:flex;justify-content:space-between;gap:12px;margin-bottom:4px;">
        <strong style="color:${col.hex==='#059669'?'#34D399':col.hex==='#D97706'?'#FBBF24':col.hex==='#DC2626'?'#F87171':'#38BDF8'};">${b.p} — ${col.name}</strong>
        <span class="mono">${b.t.toFixed(2)}s</span>
      </div>
      <div class="tt-row"><span>Amplitude</span><span class="mono">${best.amp.toFixed(2)} mV</span></div>
      <div class="tt-row"><span>Confidence</span><span class="mono">${(b.c*100).toFixed(1)}%</span></div>
      <div class="tt-row"><span>RR Interval</span><span class="mono">${Math.round(b.rr)} ms</span></div>
      ${trHtml}`;
    tip.style.left = Math.min(rect.width - 195, Math.max(8, best.x + 12)) + 'px';
    tip.style.top = '32px';
    tip.style.display = 'block';
  });
  ecgCanvas.addEventListener('mouseleave', () => { tip.style.display = 'none'; });

  updateKPIsAndTables(getProcessedCount(state.gateTime));
  requestAnimationFrame(tick);
  let _lastFrameH = 0;
  function syncFrameHeight() {
    try {
      const root = document.getElementById('appRoot');
      if (root && window.frameElement) {
        const h = Math.ceil(root.getBoundingClientRect().height) + 18;
        if (Math.abs(h - _lastFrameH) > 2) {
          _lastFrameH = h;
          window.frameElement.style.height = h + 'px';
          window.frameElement.setAttribute('height', String(h));
        }
      }
    } catch (e) {}
  }
  if (typeof ResizeObserver !== 'undefined') {
    const _ro = new ResizeObserver(syncFrameHeight);
    const _rootEl = document.getElementById('appRoot');
    if (_rootEl) _ro.observe(_rootEl);
  }
  setTimeout(syncFrameHeight, 60);
  setTimeout(syncFrameHeight, 300);

})();
</script>
</body>
</html>"""


PTBXL_LIVE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    overflow: hidden;
    background: #FFFFFF; color: #0F172A;
  }
  body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
    padding: 2px 2px 12px 2px;
  }
  .mono { font-family: 'JetBrains Mono', ui-monospace, monospace; }
  .banner {
    border-radius: 10px; padding: 11px 14px; border: 1px solid;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 14px; font-size: 12px;
  }
  .btn-scan {
    display: inline-flex; align-items: center; gap: 6px; padding: 7px 14px;
    border-radius: 8px; border: none; background: #1A73E8; color: #FFFFFF;
    font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .btn-scan:hover { background: #1557B0; }
  .btn-scan:disabled { opacity: 0.6; cursor: wait; }
  .card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.03); overflow: hidden; margin-bottom: 14px;
  }
  .card-hdr {
    padding: 10px 14px; background: #F8FAFC; border-bottom: 1px solid #E2E8F0;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  .card-title { font-size: 12.5px; font-weight: 600; color: #0F172A; display: flex; align-items: center; gap: 8px; }
  .seg { display: inline-flex; padding: 2px; border-radius: 8px; background: #E2E8F0; gap: 2px; }
  .seg button {
    border: none; background: transparent; color: #475569; font-size: 11px; font-weight: 600;
    padding: 5px 10px; border-radius: 6px; cursor: pointer;
  }
  .seg button.active { background: #FFFFFF; color: #0F172A; box-shadow: 0 1px 2px rgba(0,0,0,0.08); }
  .seg button:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn-lite {
    padding: 5px 10px; border-radius: 8px; border: 1px solid #CBD5E1; background: #FFFFFF;
    color: #334155; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }
  #ptbCanvas { width: 100%; height: 320px; display: block; }
  .lower-grid { display: grid; grid-template-columns: 1.1fr 1fr; gap: 14px; }
  .bar-item { margin-bottom: 14px; }
  .bar-top { display: flex; justify-content: space-between; align-items: center; font-size: 12px; margin-bottom: 5px; }
  .bar-track { position: relative; height: 18px; border-radius: 6px; background: #F1F5F9; border: 1px solid #E2E8F0; }
  .bar-fill { height: 100%; border-radius: 5px; transition: width 0.22s ease-out, background-color 0.2s; }
  .bar-thresh { position: absolute; top: -3px; bottom: -3px; border-left: 2px dashed #0F172A; z-index: 5; }
  .pill-above { font-size: 9.5px; font-weight: 700; padding: 1px 6px; border-radius: 4px; margin-left: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th {
    background: #F8FAFC; color: #64748B; font-size: 10.5px; text-transform: uppercase;
    letter-spacing: 0.04em; text-align: left; padding: 9px 10px; border-bottom: 1px solid #E2E8F0;
  }
  td { padding: 10px; border-bottom: 1px solid #F1F5F9; }
  .status-pill { padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid; }
  @media (max-width: 900px) { .lower-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div id="appRoot">
  <div id="ablationBanner" class="banner" style="background:#ECFDF5;border-color:#A7F3D0;">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <strong id="bannerTitle" style="color:#059669;"></strong>
      <span id="scanStatus" class="mono" style="font-size:11px;color:#475569;"></span>
    </div>
    <button id="scanBtn" class="btn-scan">⚡ Run 7-Crop TTA Scan</button>
  </div>

  <div class="card">
    <div class="card-hdr">
      <div class="card-title">
        <span style="color:#1A73E8;">●</span>
        <span>Live 10s Clinical ECG Viewer</span>
        <span id="scaleChip" class="mono" style="font-size:11px;color:#64748B;font-weight:500;"></span>
      </div>
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <button id="ptbGridBtn" class="btn-lite">ECG Grid: ON</button>
        <div class="seg">
          <button id="viewLead2Btn" class="active">Lead II Live Strip</button>
          <button id="viewGrid12Btn">12-Lead Grid (4×3)</button>
        </div>
      </div>
    </div>
    <div style="padding:8px;background:#FFFFFF;">
      <canvas id="ptbCanvas"></canvas>
    </div>
  </div>

  <div class="lower-grid">
    <div class="card" style="margin-bottom:0;">
      <div class="card-hdr">
        <div class="card-title">Multi-Label Probability vs. Threshold</div>
        <span class="mono" style="font-size:10.5px;color:#64748B;">| Fold-9 Tuned Threshold</span>
      </div>
      <div id="barsWrap" style="padding:14px 16px;"></div>
    </div>

    <div class="card" style="margin-bottom:0;">
      <div class="card-hdr">
        <div class="card-title">Diagnostic Scorecard</div>
        <span id="infLatencyChip" class="mono" style="font-size:11px;color:#059669;font-weight:600;"></span>
      </div>
      <div style="padding:4px 8px 10px 8px;">
        <table>
          <thead><tr><th>Superclass</th><th>Prob.</th><th>Thresh.</th><th>Margin</th><th style="text-align:right;">Status</th></tr></thead>
          <tbody id="scoreBody"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
(function () {
  const DATA = %%PAYLOAD_JSON%%;
  const CLASSES = DATA.classes;
  const META = DATA.meta;
  const LEADS = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6'];
  const GRID_ORDER = ['I','aVR','V1','V4','II','aVL','V2','V5','III','aVF','V3','V6'];
  const sig = DATA.signals;
  const is12 = sig.length === 12;

  const state = {
    view: is12 ? 'grid12' : 'lead2',
    showGrid: true,
    scanning: false,
    scanCropIdx: -1,
    displayProbs: CLASSES.map(c => DATA.probabilities[c]),
  };

  const bEl = document.getElementById('ablationBanner');
  const bTitle = document.getElementById('bannerTitle');
  if (DATA.norm_mode === 'global_mv') {
    bEl.style.background = '#ECFDF5'; bEl.style.borderColor = '#A7F3D0';
    bTitle.style.color = '#059669';
    bTitle.textContent = DATA.banner_note;
  } else {
    bEl.style.background = '#FFFBEB'; bEl.style.borderColor = '#FDE68A';
    bTitle.style.color = '#D97706';
    bTitle.textContent = DATA.banner_note;
  }
  document.getElementById('scaleChip').textContent = `Scale: ${DATA.norm_mode === 'global_mv' ? 'Global mV (Absolute)' : 'Per-Lead Z-Score'}`;
  document.getElementById('infLatencyChip').textContent = `${DATA.inference_ms.toFixed(1)} ms CPU`;
  document.getElementById('scanStatus').textContent = `7-Crop Aggregated · Window ${DATA.offset_s.toFixed(0)}s–${(DATA.offset_s+10).toFixed(0)}s`;

  const btnL2 = document.getElementById('viewLead2Btn');
  const btn12 = document.getElementById('viewGrid12Btn');
  if (!is12) {
    btn12.disabled = true;
    state.view = 'lead2';
  }
  function syncViewBtns() {
    btnL2.classList.toggle('active', state.view === 'lead2');
    btn12.classList.toggle('active', state.view === 'grid12');
    document.getElementById('ptbCanvas').style.height = state.view === 'grid12' ? '370px' : '270px';
    setTimeout(syncFrameHeight, 30);
  }
  syncViewBtns();

  function setupCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function renderScores() {
    const barsWrap = document.getElementById('barsWrap');
    const scoreBody = document.getElementById('scoreBody');
    barsWrap.innerHTML = CLASSES.map((code, i) => {
      const p = state.displayProbs[i];
      const th = DATA.thresholds[code];
      const above = p >= th;
      const color = above ? (code === 'NORM' ? '#059669' : '#DC2626') : '#94A3B8';
      const pill = above
        ? `<span class="pill-above" style="background:${code==='NORM'?'#ECFDF5':'#FEF2F2'};color:${color};">ABOVE THRESHOLD</span>`
        : '';
      return `<div class="bar-item">
        <div class="bar-top">
          <span><strong>${code}</strong> <span style="color:#64748B;">${META[i].full}</span>${pill}</span>
          <span class="mono" style="font-weight:700;color:${above?color:'#475569'};">${(p*100).toFixed(1)}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${(p*100).toFixed(1)}%;background:${color};"></div>
          <div class="bar-thresh" style="left:${(th*100).toFixed(1)}%;"></div>
        </div>
      </div>`;
    }).join('');

    scoreBody.innerHTML = CLASSES.map((code, i) => {
      const p = state.displayProbs[i];
      const th = DATA.thresholds[code];
      const m = p - th;
      const above = m >= 0;
      const col = code === 'NORM' ? '#059669' : '#DC2626';
      const bg  = code === 'NORM' ? '#ECFDF5' : '#FEF2F2';
      const bd  = code === 'NORM' ? '#A7F3D0' : '#FECACA';
      const statusHtml = above
        ? `<span class="status-pill" style="background:${bg};color:${col};border-color:${bd};">Detected</span>`
        : `<span class="status-pill" style="background:#F8FAFC;color:#64748B;border-color:#E2E8F0;">Below</span>`;
      return `<tr>
        <td><strong>${code}</strong></td>
        <td class="mono">${p.toFixed(3)}</td>
        <td class="mono" style="color:#64748B;">${th.toFixed(2)}</td>
        <td class="mono" style="font-weight:600;color:${above?col:'#64748B'};">${m>=0?'+':''}${m.toFixed(3)}</td>
        <td style="text-align:right;">${statusHtml}</td>
      </tr>`;
    }).join('');
  }

  function drawECG() {
    const canvas = document.getElementById('ptbCanvas');
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    if (state.view === 'lead2' || !is12) {
      const yArr = is12 ? sig[1] : sig[0];
      const padL = 40, padR = 14, padT = 26, padB = 24;
      const pw = w - padL - padR, ph = h - padT - padB;

      if (state.showGrid) {
        ctx.strokeStyle = '#F8E7E9'; ctx.lineWidth = 0.7; ctx.beginPath();
        for (let s = 0; s <= 50; s++) { const x = padL + (s/50)*pw; ctx.moveTo(x, padT); ctx.lineTo(x, padT+ph); }
        for (let r = 0; r <= 12; r++) { const y = padT + (r/12)*ph; ctx.moveTo(padL, y); ctx.lineTo(padL+pw, y); }
        ctx.stroke();
        ctx.strokeStyle = '#F1D0D5'; ctx.lineWidth = 1; ctx.beginPath();
        for (let s = 0; s <= 10; s++) { const x = padL + (s/10)*pw; ctx.moveTo(x, padT); ctx.lineTo(x, padT+ph); }
        for (let r = 0; r <= 4; r++) { const y = padT + (r/4)*ph; ctx.moveTo(padL, y); ctx.lineTo(padL+pw, y); }
        ctx.stroke();
      }

      if (state.scanCropIdx >= 0 && DATA.tta_starts) {
        const s0 = DATA.tta_starts[state.scanCropIdx];
        const x0 = padL + (s0 / yArr.length) * pw;
        const xW = (DATA.crop_len / yArr.length) * pw;
        ctx.fillStyle = 'rgba(26, 115, 232, 0.14)';
        ctx.fillRect(x0, padT, xW, ph);
        ctx.strokeStyle = '#1A73E8'; ctx.lineWidth = 1.8;
        ctx.strokeRect(x0, padT, xW, ph);
        ctx.fillStyle = '#1A73E8'; ctx.font = '700 10px "JetBrains Mono", monospace';
        ctx.fillText(`CROP ${state.scanCropIdx + 1}/7 (2.5s)`, x0 + 6, padT + 14);
      }

      const mn = Math.min(-1.0, ...yArr), mx = Math.max(1.2, ...yArr);
      const padV = (mx - mn) * 0.12;
      const toY = v => padT + ((mx + padV - v) / (mx - mn + 2 * padV)) * ph;

      ctx.strokeStyle = '#0F172A'; ctx.lineWidth = 1.45; ctx.beginPath();
      for (let i = 0; i < yArr.length; i++) {
        const x = padL + (i / (yArr.length - 1)) * pw;
        if (i === 0) ctx.moveTo(x, toY(yArr[i])); else ctx.lineTo(x, toY(yArr[i]));
      }
      ctx.stroke();

      ctx.fillStyle = '#1A73E8'; ctx.font = '700 11px "JetBrains Mono", monospace';
      ctx.fillText('Lead II — Live 10s Strip', padL + 8, 15);
      ctx.fillStyle = '#64748B'; ctx.font = '500 10px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
      for (let s = 0; s <= 10; s++) ctx.fillText(`${DATA.offset_s + s}s`, padL + (s/10)*pw, padT + ph + 14);
      ctx.strokeStyle = '#CBD5E1'; ctx.strokeRect(padL, padT, pw, ph);
    } else {
      const cols = 4, rows = 3;
      const cw = w / cols, ch = h / rows;
      const sStart = (state.scanCropIdx >= 0 && DATA.tta_starts) ? DATA.tta_starts[state.scanCropIdx] : 0;
      const segLen = Math.min(250, sig[0].length - sStart);

      let gMax = 1.2;
      for (let c = 0; c < 12; c++) {
        for (let i = sStart; i < sStart + segLen; i++) {
          const av = Math.abs(sig[c][i]);
          if (av > gMax) gMax = av;
        }
      }
      gMax = Math.min(3.5, gMax * 1.15);

      GRID_ORDER.forEach((lead, idx) => {
        const c = idx % cols, r = Math.floor(idx / cols);
        const x0 = c * cw, y0 = r * ch;
        const chIdx = LEADS.indexOf(lead);

        if (state.showGrid) {
          ctx.strokeStyle = '#F8E7E9'; ctx.lineWidth = 0.6; ctx.beginPath();
          for (let gx = x0; gx < x0 + cw; gx += 16) { ctx.moveTo(gx, y0); ctx.lineTo(gx, y0 + ch); }
          for (let gy = y0; gy < y0 + ch; gy += 16) { ctx.moveTo(x0, gy); ctx.lineTo(x0 + cw, gy); }
          ctx.stroke();
        }
        if (state.scanCropIdx >= 0) {
          ctx.fillStyle = 'rgba(26, 115, 232, 0.05)';
          ctx.fillRect(x0, y0, cw, ch);
        }

        ctx.strokeStyle = '#0F172A'; ctx.lineWidth = 1.25; ctx.beginPath();
        for (let i = 0; i < segLen; i++) {
          const px = x0 + 6 + (i / (segLen - 1)) * (cw - 12);
          const py = y0 + ch * 0.54 - (sig[chIdx][sStart + i] / gMax) * (ch * 0.42);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();

        ctx.fillStyle = '#1A73E8'; ctx.font = '700 10.5px "JetBrains Mono", monospace';
        ctx.textAlign = 'left';
        ctx.fillText(lead, x0 + 8, y0 + 15);
        ctx.strokeStyle = state.scanCropIdx >= 0 ? '#93C5FD' : '#E2E8F0';
        ctx.lineWidth = 1; ctx.strokeRect(x0, y0, cw, ch);
      });
    }
  }

  const scanBtn = document.getElementById('scanBtn');
  scanBtn.addEventListener('click', () => {
    if (state.scanning || !DATA.crop_probs) return;
    state.scanning = true;
    scanBtn.disabled = true;
    scanBtn.textContent = 'Scanning 7 Crops...';
    let step = 0;
    const total = DATA.crop_probs.length;

    function runStep() {
      if (step < total) {
        state.scanCropIdx = step;
        const running = CLASSES.map((_, ci) => {
          let s = 0;
          for (let k = 0; k <= step; k++) s += DATA.crop_probs[k][ci];
          return s / (step + 1);
        });
        state.displayProbs = running;
        const t0 = (DATA.tta_starts[step] / 100.0).toFixed(2);
        const t1 = ((DATA.tta_starts[step] + DATA.crop_len) / 100.0).toFixed(2);
        document.getElementById('scanStatus').textContent = `Scanning Crop ${step + 1}/${total} (${t0}s–${t1}s)...`;
        renderScores();
        drawECG();
        step++;
        setTimeout(runStep, 380);
      } else {
        state.scanCropIdx = -1;
        state.scanning = false;
        state.displayProbs = CLASSES.map(c => DATA.probabilities[c]);
        scanBtn.disabled = false;
        scanBtn.textContent = '⚡ Run 7-Crop TTA Scan';
        document.getElementById('scanStatus').textContent = `7-Crop TTA Complete · Window ${DATA.offset_s.toFixed(0)}s–${(DATA.offset_s+10).toFixed(0)}s`;
        renderScores();
        drawECG();
      }
    }
    runStep();
  });

  btnL2.addEventListener('click', () => { state.view = 'lead2'; syncViewBtns(); drawECG(); });
  btn12.addEventListener('click', () => { if (!btn12.disabled) { state.view = 'grid12'; syncViewBtns(); drawECG(); } });
  document.getElementById('ptbGridBtn').addEventListener('click', (e) => {
    state.showGrid = !state.showGrid;
    e.target.textContent = state.showGrid ? 'ECG Grid: ON' : 'ECG Grid: OFF';
    drawECG();
  });
  window.addEventListener('resize', drawECG);


  let _lastFrameH = 0;
  function syncFrameHeight() {
    try {
      const root = document.getElementById('appRoot');
      if (root && window.frameElement) {
        const h = Math.ceil(root.getBoundingClientRect().height) + 18;
        if (Math.abs(h - _lastFrameH) > 2) {
          _lastFrameH = h;
          window.frameElement.style.height = h + 'px';
          window.frameElement.setAttribute('height', String(h));
        }
      }
    } catch (e) {}
  }
  if (typeof ResizeObserver !== 'undefined') {
    const _ro = new ResizeObserver(syncFrameHeight);
    const _rootEl = document.getElementById('appRoot');
    if (_rootEl) _ro.observe(_rootEl);
  }
  setTimeout(syncFrameHeight, 60);
  setTimeout(syncFrameHeight, 300);

  renderScores();
  drawECG();
})();
</script>
</body>
</html>"""


def _inject_json(template: str, payload: dict) -> str:
    safe_json = json.dumps(payload).replace("</", "<\\/")
    return template.replace("%%PAYLOAD_JSON%%", safe_json)


# =============================================================================
# 5. Sidebar — Task Switcher, Model Selector & Edge Telemetry Card
# =============================================================================
catalog = get_catalog()

with st.sidebar:
    st.markdown("""
    <div class="pp-brand">
      <div class="pp-logo">⚡</div>
      <div>
        <div style="display:flex;align-items:center;gap:6px;">
          <span class="pp-brand-name">PulsePod</span>
          <span class="pp-ver">v3</span>
        </div>
        <div class="pp-live-pill"><span class="pp-live-dot"></span>Streaming Engine Active</div>
      </div>
    </div>
    <div class="pp-disclaimer">🟠 Research Prototype · Not for Clinical Diagnosis</div>
    """, unsafe_allow_html=True)

    task = st.radio(
        "Analysis Task",
        options=["Beat Arrhythmia (MIT-BIH)", "Diagnostic Screening (PTB-XL)"],
        index=0,
    )

    selected_predictor = None
    tel = {}

    if task.startswith("Beat"):
        mit_avail = catalog["mitbih"]
        choices = list(mit_avail.keys())
        if "ECG_CNNLSTM" in mit_avail and "ECG_SNN" in mit_avail:
            choices.append("Ensemble (CNN-LSTM + SNN)")

        if not choices:
            st.error("No MIT-BIH `.pt` checkpoints found under `models/`.")
            st.stop()

        chosen_mit = st.selectbox("Checkpoint / Model", choices)
        if chosen_mit.startswith("Ensemble"):
            m_lstm = load_mitbih_model(str(mit_avail["ECG_CNNLSTM"]))
            m_snn = load_mitbih_model(str(mit_avail["ECG_SNN"]))
            selected_predictor = ("ensemble", m_lstm, m_snn)
            tel = {
                "badge": "ENSEMBLE", "lat_ms": 33.2, "budget_ms": 800.0,
                "params": f"{(m_lstm.params + m_snn.params)/1e3:.1f}K",
                "size": f"{m_lstm.size_kb + m_snn.size_kb:.1f} KB",
                "bench": "DS2 Acc 95.89% · V-F1 0.935",
            }
        else:
            pred = load_mitbih_model(str(mit_avail[chosen_mit]))
            selected_predictor = ("single", pred)
            is_snn = "SNN" in chosen_mit
            nsv = pred.ds2_metrics.get("nsv_macro_f1", 0.0)
            acc = pred.ds2_metrics.get("accuracy", 0.0)
            tel = {
                "badge": "ECG_SNN" if is_snn else "CNN-LSTM",
                "lat_ms": 29.36 if is_snn else 3.80, "budget_ms": 800.0,
                "params": f"{pred.params/1e3:.1f}K", "size": f"{pred.size_kb:.1f} KB",
                "bench": f"NSV-F1 {nsv:.3f} · Acc {acc*100:.1f}%",
            }
    else:
        ptb_12 = catalog["ptbxl_12lead"]
        ptb_l2 = catalog["ptbxl_lead_ii"]
        choices = {}
        if all(k in ptb_12 for k in ("A3_Inception1D_GlobalMV_TTA", "A4_CNNLSTM_GlobalMV", "A7_MultiScaleSNN_GlobalMV")):
            choices["Ensemble v3 12-Lead (A3+A4+A7 · 0.9336)"] = ("ens_12", None)
        for tag, p in ptb_12.items():
            choices[f"[12-Lead] {tag}"] = ("single", p)
        if all(k in ptb_l2 for k in ("L1_Inception1D_LeadII_GlobalMV_TTA", "L2_CNNLSTM_LeadII_GlobalMV")):
            choices["Ensemble v3 Lead-II (L1+L2 · 0.8619)"] = ("ens_l2", None)
        for tag, p in ptb_l2.items():
            choices[f"[Lead-II] {tag}"] = ("single", p)

        if not choices:
            st.error("No PTB-XL `.pt` checkpoints found under `models/`.")
            st.stop()

        chosen_label = st.selectbox("Checkpoint / Model", list(choices.keys()))
        kind, ckpt_path = choices[chosen_label]

        if kind == "ens_12":
            m3 = load_ptbxl_model(str(ptb_12["A3_Inception1D_GlobalMV_TTA"]))
            m4 = load_ptbxl_model(str(ptb_12["A4_CNNLSTM_GlobalMV"]))
            m7 = load_ptbxl_model(str(ptb_12["A7_MultiScaleSNN_GlobalMV"]))
            t12 = _load_manifest_thresholds(MODELS_ROOT / "ptbxl_12lead_v3" / "deploy_manifest_v3.json", "A3+A4+BestSNN")
            selected_predictor = PTBXLEnsemblePredictor("Ensemble_v3_A3+A4+A7", [(m3, 0.65), (m4, 0.262), (m7, 0.088)], thresholds=t12)
            tel = {"badge": "12L-ENS", "lat_ms": 57.3, "budget_ms": 10000.0, "params": f"{selected_predictor.params/1e3:.0f}K", "size": f"{selected_predictor.size_kb/1024:.2f} MB", "bench": "AUROC 0.9336 · HYP 0.907"}
        elif kind == "ens_l2":
            m1 = load_ptbxl_model(str(ptb_l2["L1_Inception1D_LeadII_GlobalMV_TTA"]))
            m2 = load_ptbxl_model(str(ptb_l2["L2_CNNLSTM_LeadII_GlobalMV"]))
            tl2 = _load_manifest_thresholds(MODELS_ROOT / "ptbxl_lead_ii_v3" / "deploy_manifest_lead_ii_v3.json", "L1+L2+L3_All3")
            selected_predictor = PTBXLEnsemblePredictor("Ensemble_v3_L1+L2", [(m1, 0.60), (m2, 0.40)], thresholds=tl2)
            tel = {"badge": "L2-ENS", "lat_ms": 30.3, "budget_ms": 10000.0, "params": f"{selected_predictor.params/1e3:.0f}K", "size": f"{selected_predictor.size_kb/1024:.2f} MB", "bench": "AUROC 0.8619 · HYP 0.807"}
        else:
            selected_predictor = load_ptbxl_model(str(ckpt_path))
            auc = selected_predictor.test_metrics.get("macro_auroc", 0.0)
            hyp = selected_predictor.test_metrics.get("per_class", {}).get("HYP", {}).get("AUROC", 0.0)
            lat_est = 24.2 if "Inception" in selected_predictor.arch_name else (6.2 if "CNNLSTM" in selected_predictor.arch_name else 26.9)
            tel = {
                "badge": selected_predictor.arch_name.replace("PTBXL_", ""),
                "lat_ms": lat_est, "budget_ms": 10000.0,
                "params": f"{selected_predictor.params/1e3:.1f}K",
                "size": f"{selected_predictor.size_kb/1024:.2f} MB" if selected_predictor.size_kb >= 1024 else f"{selected_predictor.size_kb:.1f} KB",
                "bench": f"AUROC {auc:.4f} · HYP {hyp:.3f}",
            }

    headroom = int(round(tel["budget_ms"] / max(0.5, tel["lat_ms"])))
    lat_bar_pct = min(100, max(6, int(tel["lat_ms"] / 40.0 * 100)))
    budget_lbl = "800 ms beat budget" if tel["budget_ms"] < 2000 else "10s ECG window"

    st.markdown(f"""
    <div class="pp-card" style="margin-top:12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <span style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Edge Telemetry</span>
        <span class="pp-ver">{tel['badge']}</span>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:12px;">
        <span class="pp-spec-key">CPU Latency (p50)</span>
        <span class="pp-mono">{tel['lat_ms']:.2f} ms</span>
      </div>
      <div class="pp-lat-bar-bg"><div class="pp-lat-bar-fill" style="width:{lat_bar_pct}%;"></div></div>
      <div class="pp-spec-row"><span class="pp-spec-key">Parameters</span><span class="pp-mono">{tel['params']}</span></div>
      <div class="pp-spec-row"><span class="pp-spec-key">Footprint</span><span class="pp-mono">{tel['size']}</span></div>
      <div class="pp-spec-row"><span class="pp-spec-key">Benchmark</span><span class="pp-mono" style="color:#059669 !important;">{tel['bench']}</span></div>
      <div class="pp-headroom">{headroom:,}× Real-Time Headroom<br/>vs {budget_lbl}</div>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# 6. VIEW A — Real-Time 60 FPS Beat Arrhythmia Monitor
# =============================================================================
if task.startswith("Beat"):
    st.markdown(
        "<div class='pp-page-title'>Beat Arrhythmia Monitor <span class='pp-ver'>MIT-BIH · AAMI 4-CLASS</span></div>"
        "<div class='pp-page-sub'>Real-time 60 FPS streaming inference with synchronized PyTorch neural telemetry.</div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.2, 2.6], vertical_alignment="bottom")
    source_mode = c1.radio("Signal Source", ["MIT-BIH DS2 Record", "Upload CSV / NPY"], horizontal=True)

    truth_labels = None
    if source_mode == "MIT-BIH DS2 Record":
        rec_map = {
            "Rec 200 — High Ventricular (PVC Bigeminy)": "200",
            "Rec 232 — Supraventricular Ectopy (S-beats)": "232",
            "Rec 213 — Mixed Ventricular & Fusion (V & F)": "213",
            "Rec 100 — Normal Sinus Rhythm": "100",
        }
        rec_id = rec_map[c2.selectbox("DS2 Test Record", list(rec_map.keys()))]
        raw_sig, r_peaks, truth_labels = generate_demo_mitbih_record(rec_id, duration_s=90, fs=360)
        input_fs = 360.0
    else:
        u1, u2 = c2.columns([2.2, 1], vertical_alignment="bottom")
        up_file = u1.file_uploader("Upload single-lead ECG (.csv / .npy)", type=["csv", "npy"])
        input_fs = float(u2.number_input("Rate (Hz)", min_value=50, max_value=2000, value=360))
        if up_file is None:
            st.info("Upload a single-lead ECG `.csv` or `.npy` file, or switch to MIT-BIH DS2 Record to launch the live 60 FPS monitor.")
            st.stop()
        arr = parse_uploaded_ecg(up_file)
        raw_sig = arr[:, 0] if arr.ndim == 2 else arr
        r_peaks = None

    if selected_predictor[0] == "ensemble":
        _, m_lstm, m_snn = selected_predictor
        r_l = m_lstm.predict_recording(raw_sig, r_peaks=r_peaks, fs=input_fs, return_neural_trace=False)
        r_s = m_snn.predict_recording(raw_sig, r_peaks=r_peaks, fs=input_fs, return_neural_trace=False)
        probs = 0.5 * r_l["probs"] + 0.5 * r_s["probs"]
        pred_ids = probs.argmax(axis=1)
        res = dict(r_l)
        res["probs"] = probs
        res["labels"] = [m_lstm.classes[i] for i in pred_ids]
        res["confidences"] = probs.max(axis=1)
        neural_mode = "ensemble"
        probs_lstm, probs_snn = r_l["probs"], r_s["probs"]
        ntrace = None
    else:
        res = selected_predictor[1].predict_recording(raw_sig, r_peaks=r_peaks, fs=input_fs, return_neural_trace=True)
        ntrace = res["neural_trace"]
        neural_mode = ntrace["type"] if ntrace else "cnnlstm"
        probs_lstm = probs_snn = None

    if truth_labels is not None and r_peaks is not None and len(res["r_peaks_360hz"]) != len(truth_labels):
        peak_to_lbl = {int(p): lbl for p, lbl in zip(r_peaks, truth_labels)}
        truth_labels = np.array([peak_to_lbl.get(int(p), "N") for p in res["r_peaks_360hz"]])

    sig_disp = res["filtered_signal"][::2]
    disp_fs = res["fs"] / 2.0
    y_min = float(min(-1.4, np.percentile(sig_disp, 0.5) - 0.25))
    y_max = float(max(1.5, np.percentile(sig_disp, 99.5) + 0.35))

    beat_records = []
    for i in range(len(res["labels"])):
        item = {
            "t": round(float(res["beat_times_s"][i]), 3),
            "p": res["labels"][i],
            "c": round(float(res["confidences"][i]), 4),
            "rr": round(float(res["rr_ms"][i]), 1),
            "g": str(truth_labels[i]) if truth_labels is not None else None,
        }
        if neural_mode == "snn" and ntrace is not None:
            item["spk"] = (ntrace["spike_raster"][i] > 0.5).astype(int).tolist()
            item["mem"] = np.round(ntrace["mem_trace"][i], 3).tolist()
        elif neural_mode == "cnnlstm" and ntrace is not None:
            item["conv"] = np.round(ntrace["conv_energy"][i], 3).tolist()
            item["lstm"] = np.round(ntrace["lstm_norms"][i], 3).tolist()
        elif neural_mode == "ensemble":
            item["p_lstm"] = np.round(probs_lstm[i], 4).tolist()
            item["p_snn"] = np.round(probs_snn[i], 4).tolist()
        beat_records.append(item)

    payload = {
        "display_fs": disp_fs,
        "duration_s": round(len(sig_disp) / disp_fs, 2),
        "y_min": round(y_min, 3),
        "y_max": round(y_max, 3),
        "signal": np.round(sig_disp, 3).tolist(),
        "beats": beat_records,
        "neural_mode": neural_mode,
        "has_truth": truth_labels is not None,
    }

    iframe_h = 1380 if truth_labels is not None else 1100
    components.html(_inject_json(MITBIH_LIVE_TEMPLATE, payload), height=iframe_h, scrolling=False)


# =============================================================================
# 7. VIEW B — 10-Second Diagnostic Screening with Animated 7-Crop TTA Scan
# =============================================================================
else:
    is_lead2 = selected_predictor.lead_mode == "lead_II"
    mode_tag = "LEAD-II WEARABLE · 100 Hz" if is_lead2 else "12-LEAD CLINICAL · 100 Hz"
    st.markdown(
        f"<div class='pp-page-title'>10-Second Diagnostic Screening <span class='pp-ver'>PTB-XL · {mode_tag}</span></div>"
        "<div class='pp-page-sub'>Multi-label screening with animated 7-crop TTA scan and live Global mV vs. Per-Lead Z ablation.</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([2.0, 1.4, 1.3, 0.8], vertical_alignment="bottom")
    demo_map = {
        "LV Hypertrophy (HYP) — Tall R V5–V6, Deep S V1": "hyp",
        "Anterior MI + STTC — ST Elevation V2–V4": "mi",
        "Normal Sinus Rhythm (NORM)": "norm",
        "Conduction Disturbance (CD) — Wide QRS / LBBB": "cd",
    }
    demo_choice = c1.selectbox("Clinical Case Preset", list(demo_map.keys()))
    up_ptb = c2.file_uploader("Or Upload ECG (.csv/.npy)", type=["csv", "npy"])
    norm_choice = c3.radio("Preprocessing Pipeline", ["v3 Global mV", "v2 Per-Lead Z"], horizontal=True)
    ptb_fs = float(c4.number_input("Hz", min_value=50, max_value=2000, value=100))

    if up_ptb is not None:
        raw_ecg = parse_uploaded_ecg(up_ptb)
        if raw_ecg.ndim == 2 and raw_ecg.shape[0] > raw_ecg.shape[1] and raw_ecg.shape[1] in (1, 12):
            raw_ecg = raw_ecg.T
    else:
        raw_ecg = generate_demo_ptbxl_12lead(demo_map[demo_choice], duration_s=10, fs=int(ptb_fs))

    total_sec = raw_ecg.shape[-1] / ptb_fs
    max_offset = max(0, int(total_sec - 10))
    offset_s = float(st.slider("10s Window Offset (s)", 0, max(1, max_offset), 0)) if max_offset > 0 else 0.0

    override_norm = "global_mv" if norm_choice.startswith("v3") else "per_lead_z"
    res_active = selected_predictor.predict_ecg(raw_ecg, fs=ptb_fs, offset_sec=offset_s, return_crop_probs=True, override_norm_mode=override_norm)
    res_other  = selected_predictor.predict_ecg(raw_ecg, fs=ptb_fs, offset_sec=offset_s, return_crop_probs=False, override_norm_mode=("per_lead_z" if override_norm == "global_mv" else "global_mv"))

    hyp_delta = res_active["probabilities"]["HYP"] - res_other["probabilities"]["HYP"]
    if override_norm == "global_mv":
        banner_note = f"v3 Global mV (0.2–45 Hz) active — preserves absolute voltage criteria (live HYP Δ {hyp_delta:+.3f} vs Per-Lead Z | Benchmark: +0.0625 HYP AUROC)"
    else:
        banner_note = f"v2 Per-Lead Z-Score active — flattens inter-lead mV voltage (live HYP Δ {hyp_delta:+.3f} vs Global mV)"

    ptb_payload = {
        "classes": [m["code"] for m in SUPERCLASS_META],
        "meta": SUPERCLASS_META,
        "norm_mode": res_active["norm_mode"],
        "banner_note": banner_note,
        "offset_s": offset_s,
        "inference_ms": res_active["inference_ms"],
        "probabilities": res_active["probabilities"],
        "thresholds": res_active["thresholds"],
        "crop_probs": np.round(res_active["crop_probs"], 4).tolist() if res_active["crop_probs"] is not None else None,
        "tta_starts": res_active["tta_starts"],
        "crop_len": res_active["crop_len"],
        "signals": np.round(res_active["filtered_mv"], 3).tolist(),
    }

    ptb_h = 940 if not is_lead2 else 840
    components.html(_inject_json(PTBXL_LIVE_TEMPLATE, ptb_payload), height=ptb_h, scrolling=False)

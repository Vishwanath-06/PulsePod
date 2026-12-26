"""
PulsePod v4 — Unified Multi-Class (MIT-BIH AAMI), Multi-Label (PTB-XL v2/v3/v4),
and Real-Time Causal Streaming (UniS4D JIT) Inference Engine with Live Neural Telemetry.

Supports all exported PulsePod deployment bundles:
  - Track A (MIT-BIH v2, AAMI 4-class N/S/V/F):
      ECG_SNN, ECG_CNNLSTM (with forward_with_trace() neural telemetry)
  - Track B (PTB-XL v2/v3/v4, 5-superclass NORM/MI/STTC/CD/HYP, 12-Lead & Lead-II):
      PTBXLResNet1D, Inception1D, PTBXL_CNNLSTM, PTBXL_LeanSNN (PTBXL_SNN),
      PTBXL_MultiScaleSNN, PTBXL_S4D (BiS4D / UniS4D), PTBXL_SpikingS4D
  - Track C — Real-Time Sample-by-Sample Wearable Streaming (O(1)/sample, ~129 KB RAM):
      UniS4DStreamer (with TorchScript JIT FastStreamingStep + online causal IIR filter)
  - Calibrated Cross-Family Ensembles + Entropy-Based Cardiologist Triage:
      PTBXLCrossFamilyEnsemble (S4+A3+S3TTA on 12-Lead; L1+L2+LS3 on Lead-II)
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import butter, resample, sosfilt, sosfilt_zi, sosfiltfilt
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import snntorch as _snn_check  # noqa: F401
    SNNTORCH_AVAILABLE = True
except ImportError:
    SNNTORCH_AVAILABLE = False


# =============================================================================
# 1. Verified Default Calibration Temperatures & Ensemble Presets (Fold-9 Fitted)
# =============================================================================
PTBXL_CLASSES: List[str] = ["NORM", "MI", "STTC", "CD", "HYP"]
MITBIH_CLASSES: List[str] = ["N", "S", "V", "F"]

_DEFAULT_TTA_STARTS: List[int] = [0, 125, 250, 375, 500, 625, 750]
_DEFAULT_CROP_LEN: int = 250

# Seed-42 Fold-9 fitted per-class temperatures (08_spiking_s4d_tta_energy_calibration)
DEFAULT_FOLD9_TEMPERATURES: Dict[str, List[float]] = {
    "A3_Inception1D_GlobalMV_TTA":        [1.263, 1.454, 1.077, 1.201, 1.036],
    "A4_CNNLSTM_GlobalMV":                [1.198, 1.316, 1.338, 1.094, 0.992],
    "A6_LeanSNN_GlobalMV":                [1.284, 1.346, 1.173, 1.186, 1.181],
    "A7_MultiScaleSNN_GlobalMV":          [1.409, 1.205, 1.170, 1.085, 1.085],
    "S1_BiS4D_GlobalMV":                  [1.403, 1.400, 1.139, 1.148, 1.157],
    "S2_UniS4D_Streaming":                [1.280, 1.387, 1.084, 1.167, 1.052],
    "S3_SpikingS4D_GlobalMV":             [1.247, 1.132, 1.158, 1.057, 1.274],
    "S4_BiS4D_GlobalMV_TTA":              [1.329, 1.297, 1.154, 1.283, 1.178],
    "S3_SpikingS4D_GlobalMV_TTA":         [1.133, 1.067, 1.029, 1.020, 1.112],
    "L1_Inception1D_LeadII_GlobalMV_TTA": [1.052, 0.956, 1.017, 1.045, 1.106],
    "L2_CNNLSTM_LeadII_GlobalMV":         [1.126, 1.134, 1.125, 1.178, 1.324],
    "L3_MultiScaleSNN_LeadII_GlobalMV":   [1.249, 1.028, 1.071, 1.020, 0.939],
    "LS1_BiS4D_LeadII_GlobalMV_TTA":      [1.130, 1.051, 1.130, 1.097, 1.177],
    "LS2_UniS4D_LeadII_Streaming":        [1.254, 1.144, 1.266, 1.270, 1.242],
    "LS3_SpikingS4D_LeadII_GlobalMV":     [1.154, 1.053, 1.125, 1.021, 1.080],
    "LS3_SpikingS4D_LeadII_TTA":          [1.009, 0.934, 1.004, 0.972, 1.068],
    "Ens_12L_S4+A3+S3TTA":                [1.203, 1.202, 1.021, 1.133, 1.042],
    "Ens_L2_L1+L2+LS3":                   [1.047, 0.995, 1.039, 1.056, 1.159],
}

ENSEMBLE_PRESETS: Dict[str, Dict[str, object]] = {
    "12lead_v4_champion": {
        "name": "Ens_12L_S4+A3+S3TTA",
        "weights": [0.40, 0.51, 0.09],    # [S4_BiS4D_TTA, A3_Inception1D_TTA, S3_SpikingS4D_TTA]
        "temperatures": DEFAULT_FOLD9_TEMPERATURES["Ens_12L_S4+A3+S3TTA"],
        "entropy_referral_threshold": 0.42,
    },
    "lead_ii_v4_champion": {
        "name": "Ens_L2_L1+L2+LS3",
        "weights": [0.55, 0.405, 0.045],  # [L1_Inception1D_TTA, L2_CNNLSTM, LS3_SpikingS4D]
        "temperatures": DEFAULT_FOLD9_TEMPERATURES["Ens_L2_L1+L2+LS3"],
        "entropy_referral_threshold": 0.50,
    },
}


# =============================================================================
# 2. Shared Signal Processing & Calibration Utilities
# =============================================================================
def bandpass_filter(
    sig: np.ndarray,
    fs: float,
    low_hz: float = 0.2,
    high_hz: float = 45.0,
    order: int = 4,
    axis: int = -1,
) -> np.ndarray:
    nyq = 0.5 * fs
    high_clamped = min(high_hz, nyq * 0.98)
    sos = butter(order, [low_hz / nyq, high_clamped / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, sig.astype(np.float64), axis=axis).astype(np.float32)


def zscore_normalize(sig: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    mean = sig.mean(axis=axis, keepdims=True)
    std = sig.std(axis=axis, keepdims=True)
    return ((sig - mean) / (std + eps)).astype(np.float32)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def apply_temperature_scaling(
    probs_or_logits: np.ndarray,
    temperatures: Sequence[float],
    is_logits: bool = False,
) -> np.ndarray:
    t = np.asarray(temperatures, dtype=np.float64)
    z = (
        np.asarray(probs_or_logits, dtype=np.float64)
        if is_logits else probs_to_logits(probs_or_logits).astype(np.float64)
    )
    scaled = np.clip(z / t, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


def mean_binary_entropy(probs: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return float(np.mean(ent))


def detect_r_peaks_fallback(signal_1d: np.ndarray, fs: float) -> np.ndarray:
    """Uses NeuroKit2 if installed; falls back to SciPy energy-envelope peak detection."""
    try:
        import neurokit2 as nk
        cleaned = nk.ecg_clean(signal_1d, sampling_rate=int(round(fs)))
        _, info = nk.ecg_peaks(cleaned, sampling_rate=int(round(fs)))
        peaks = np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
        if len(peaks) >= 2:
            return peaks
    except Exception:
        pass

    from scipy.signal import find_peaks
    filt = bandpass_filter(signal_1d, fs=fs, low_hz=5.0, high_hz=20.0, order=3)
    energy = filt ** 2
    min_dist = max(1, int(0.32 * fs))
    prom = max(1e-4, float(np.percentile(energy, 90)) * 0.35)
    peaks, _ = find_peaks(energy, distance=min_dist, prominence=prom)
    return peaks.astype(np.int64)


def _import_snntorch():
    try:
        import snntorch as snn
        from snntorch import surrogate
        return snn, surrogate
    except ImportError as exc:
        raise ImportError(
            "snntorch is required to load SNN / Spiking-S4D checkpoints. "
            "Install it via `pip install snntorch`."
        ) from exc


# =============================================================================
# 3. Track A Architectures — MIT-BIH v2 (AAMI 4-Class)
# =============================================================================
class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 1, dropout: float = 0.25):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (stride != 1 or in_ch != out_ch) else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(F.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class BeatCNNEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, emb_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            ResBlock1D(16, 32, kernel_size=7, stride=2, dropout=0.25),
            ResBlock1D(32, emb_dim, kernel_size=5, stride=2, dropout=0.30),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ECG_CNNLSTM(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        rr_dim: int = 8,
        num_classes: int = 4,
        emb_dim: int = 64,
        hidden_size: int = 96,
        wave_drop_p: float = 0.0,
    ):
        super().__init__()
        self.encoder = BeatCNNEncoder(in_channels=in_channels, emb_dim=emb_dim)
        self.rr_proj = nn.Sequential(nn.Linear(rr_dim, 32), nn.ReLU())
        self.lstm = nn.LSTM(emb_dim + 32, hidden_size, num_layers=2, batch_first=True, dropout=0.35)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 48), nn.ReLU(), nn.Dropout(0.35), nn.Linear(48, num_classes)
        )

    def forward(self, x_seq: torch.Tensor, rr_seq: torch.Tensor) -> torch.Tensor:
        B, T, C, L = x_seq.shape
        beat_emb = self.encoder(x_seq.view(B * T, C, L)).view(B, T, -1)
        lstm_out, _ = self.lstm(torch.cat([beat_emb, self.rr_proj(rr_seq)], dim=-1))
        return self.head(lstm_out[:, -1, :])

    def forward_with_trace(
        self, x_seq: torch.Tensor, rr_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C, L = x_seq.shape
        beat_emb = self.encoder(x_seq.view(B * T, C, L)).view(B, T, -1)
        lstm_out, _ = self.lstm(torch.cat([beat_emb, self.rr_proj(rr_seq)], dim=-1))
        logits = self.head(lstm_out[:, -1, :])
        conv_energy = beat_emb[:, -1, :64].view(B, 16, 4).abs().mean(dim=-1)
        lstm_norms = lstm_out.norm(dim=-1)
        return logits, conv_energy, lstm_norms


class ECG_SNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        rr_dim: int = 8,
        num_classes: int = 4,
        num_steps: int = 16,
        beta: float = 0.9,
        wave_drop_p: float = 0.0,
    ):
        super().__init__()
        snn, surrogate = _import_snntorch()
        self.num_steps = num_steps
        sg = surrogate.fast_sigmoid(slope=25)

        self.conv1 = nn.Conv1d(in_channels, 16, 9, stride=2, padding=4, bias=False)
        self.bn1 = nn.BatchNorm1d(16); self.pool1 = nn.MaxPool1d(2); self.lif1 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv2 = nn.Conv1d(16, 32, 5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(32); self.pool2 = nn.MaxPool1d(2); self.lif2 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv3 = nn.Conv1d(32, 48, 3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm1d(48); self.adapool = nn.AdaptiveAvgPool1d(4); self.lif3 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.rr_fc = nn.Linear(rr_dim, 48, bias=False); self.rr_bn = nn.BatchNorm1d(48); self.rr_lif = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.drop = nn.Dropout(0.30); self.fc1 = nn.Linear(48 * 4 + 48, 96, bias=False); self.bn4 = nn.BatchNorm1d(96); self.lif4 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.fc2 = nn.Linear(96, num_classes); self.lif_out = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg, reset_mechanism="none")

    def forward(self, x: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_trace(x, rr)
        return logits

    def forward_with_trace(
        self, x: torch.Tensor, rr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cur1 = self.pool1(self.bn1(self.conv1(x)))
        rr_s = self.rr_bn(self.rr_fc(rr))
        m1, m2, m3 = self.lif1.init_leaky(), self.lif2.init_leaky(), self.lif3.init_leaky()
        mrr, m4, mo = self.rr_lif.init_leaky(), self.lif4.init_leaky(), self.lif_out.init_leaky()
        rec_out, rec_spk, rec_mem4 = [], [], []
        for _ in range(self.num_steps):
            s1, m1 = self.lif1(cur1, m1)
            s2, m2 = self.lif2(self.pool2(self.bn2(self.conv2(s1))), m2)
            s3, m3 = self.lif3(self.adapool(self.bn3(self.conv3(s2))), m3)
            srr, mrr = self.rr_lif(rr_s, mrr)
            s4, m4 = self.lif4(self.bn4(self.fc1(self.drop(torch.cat([s3.flatten(1), srr], dim=1)))), m4)
            _, mo = self.lif_out(self.fc2(s4), mo)
            rec_out.append(mo)
            rec_spk.append(s4[:, ::8][:, :12])
            rec_mem4.append(m4.mean(dim=1))
        logits = torch.stack(rec_out[self.num_steps // 2 :], dim=0).mean(dim=0)
        return logits, torch.stack(rec_spk, dim=-1), torch.stack(rec_mem4, dim=-1)


# =============================================================================
# 4. Track B Architectures — PTB-XL v2/v3 (CNN, RNN, Frame-Repeated SNN)
# =============================================================================
class SEBlock1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(ch, mid), nn.ReLU(), nn.Linear(mid, ch), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1)


class SEResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 1, dropout: float = 0.2):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False); self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False); self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch); self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (stride != 1 or in_ch != out_ch) else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(F.relu(self.bn1(self.conv1(x))))
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + self.shortcut(x))


class PTBXLResNet1D(nn.Module):
    def __init__(self, in_channels: int = 12, num_classes: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2)
        )
        self.layer1 = SEResBlock1D(32, 64, 7, stride=2, dropout=0.2)
        self.layer2 = SEResBlock1D(64, 128, 5, stride=2, dropout=0.25)
        self.layer3 = SEResBlock1D(128, 192, 5, stride=2, dropout=0.25)
        self.layer4 = SEResBlock1D(192, 256, 3, stride=2, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.35), nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(
            torch.cat([F.adaptive_avg_pool1d(h, 1).squeeze(-1), F.adaptive_max_pool1d(h, 1).squeeze(-1)], dim=1)
        )


class InceptionModule1D(nn.Module):
    def __init__(self, in_ch: int, nb_filters: int = 32, bottleneck: int = 32, kernels: Tuple[int, ...] = (9, 19, 39)):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_ch, bottleneck, kernel_size=1, bias=False) if in_ch > 1 else nn.Identity()
        b_in = bottleneck if in_ch > 1 else in_ch
        self.convs = nn.ModuleList([nn.Conv1d(b_in, nb_filters, kernel_size=k, padding=k // 2, bias=False) for k in kernels])
        self.pool_branch = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_ch, nb_filters, 1, bias=False))
        self.bn = nn.BatchNorm1d(nb_filters * (len(kernels) + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        return F.relu(self.bn(torch.cat([c(z) for c in self.convs] + [self.pool_branch(x)], dim=1)))


class Inception1D(nn.Module):
    def __init__(self, in_channels: int = 12, num_classes: int = 5, nb_filters: int = 32, depth: int = 6):
        super().__init__()
        out_ch = nb_filters * 4
        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleDict()
        cur_ch = in_channels
        for i in range(depth):
            self.blocks.append(InceptionModule1D(cur_ch, nb_filters=nb_filters, bottleneck=32, kernels=(9, 19, 39)))
            if (i + 1) % 3 == 0:
                sc_in = in_channels if i == 2 else out_ch
                self.shortcuts[str(i)] = nn.Sequential(nn.Conv1d(sc_in, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch))
            cur_ch = out_ch
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_ch * 2), nn.Dropout(0.30),
            nn.Linear(out_ch * 2, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(0.30), nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, res_input = x, x
        for i, block in enumerate(self.blocks):
            h = block(h)
            if str(i) in self.shortcuts:
                h = F.relu(h + self.shortcuts[str(i)](res_input))
                res_input = h
        return self.head(
            torch.cat([F.adaptive_avg_pool1d(h, 1).squeeze(-1), F.adaptive_max_pool1d(h, 1).squeeze(-1)], dim=1)
        )


class PTBXL_CNNLSTM(nn.Module):
    def __init__(self, in_channels: int = 12, num_classes: int = 5, hidden_size: int = 96):
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv1d(in_channels, 32, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(32), nn.ReLU(),
            SEResBlock1D(32, 64, 7, stride=2, dropout=0.2),
            SEResBlock1D(64, 128, 5, stride=2, dropout=0.25),
        )
        self.bilstm = nn.LSTM(128, hidden_size, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attn = nn.Linear(hidden_size * 2, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 4, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.35), nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_out, _ = self.bilstm(self.frontend(x).transpose(1, 2))
        w = F.softmax(self.attn(seq_out), dim=1)
        return self.head(torch.cat([(seq_out * w).sum(dim=1), seq_out.mean(dim=1)], dim=1))


class PTBXL_LeanSNN(nn.Module):
    def __init__(self, in_channels: int = 12, num_classes: int = 5, num_steps: int = 12, beta: float = 0.9):
        super().__init__()
        snn, surrogate = _import_snntorch()
        self.num_steps = num_steps
        sg = surrogate.fast_sigmoid(slope=25)
        self.conv1 = nn.Conv1d(in_channels, 32, 15, stride=2, padding=7, bias=False); self.bn1 = nn.BatchNorm1d(32); self.pool1 = nn.MaxPool1d(2); self.lif1 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv2 = nn.Conv1d(32, 64, 9, stride=2, padding=4, bias=False); self.bn2 = nn.BatchNorm1d(64); self.pool2 = nn.MaxPool1d(2); self.lif2 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv3 = nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False); self.bn3 = nn.BatchNorm1d(128); self.adapool = nn.AdaptiveAvgPool1d(4); self.lif3 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.drop = nn.Dropout(0.30); self.fc1 = nn.Linear(512, 128, bias=False); self.bn4 = nn.BatchNorm1d(128); self.lif4 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.fc2 = nn.Linear(128, num_classes); self.lif_out = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg, reset_mechanism="none")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cur1 = self.pool1(self.bn1(self.conv1(x)))
        m1, m2, m3 = self.lif1.init_leaky(), self.lif2.init_leaky(), self.lif3.init_leaky()
        m4, mo = self.lif4.init_leaky(), self.lif_out.init_leaky()
        rec = []
        for _ in range(self.num_steps):
            s1, m1 = self.lif1(cur1, m1)
            s2, m2 = self.lif2(self.pool2(self.bn2(self.conv2(s1))), m2)
            s3, m3 = self.lif3(self.adapool(self.bn3(self.conv3(s2))), m3)
            s4, m4 = self.lif4(self.bn4(self.fc1(self.drop(s3.flatten(1)))), m4)
            _, mo = self.lif_out(self.fc2(s4), mo)
            rec.append(mo)
        return torch.stack(rec[self.num_steps // 2 :], dim=0).mean(dim=0)


class PTBXL_MultiScaleSNN(nn.Module):
    def __init__(self, in_channels: int = 12, num_classes: int = 5, num_steps: int = 12, beta: float = 0.9):
        super().__init__()
        snn, surrogate = _import_snntorch()
        self.num_steps = num_steps
        sg = surrogate.fast_sigmoid(slope=25)
        self.stem_k7  = nn.Conv1d(in_channels, 16, 7,  stride=2, padding=3,  bias=False)
        self.stem_k15 = nn.Conv1d(in_channels, 16, 15, stride=2, padding=7,  bias=False)
        self.stem_k31 = nn.Conv1d(in_channels, 16, 31, stride=2, padding=15, bias=False)
        self.bn1 = nn.BatchNorm1d(48); self.pool1 = nn.MaxPool1d(2); self.lif1 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv2 = nn.Conv1d(48, 96, 9, stride=2, padding=4, bias=False); self.bn2 = nn.BatchNorm1d(96); self.pool2 = nn.MaxPool1d(2); self.lif2 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv3 = nn.Conv1d(96, 128, 5, stride=2, padding=2, bias=False); self.bn3 = nn.BatchNorm1d(128); self.lif3 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.drop = nn.Dropout(0.30); self.fc1 = nn.Linear(128 * 4, 128, bias=False); self.bn4 = nn.BatchNorm1d(128); self.lif4 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.fc2 = nn.Linear(128, num_classes); self.lif_out = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg, reset_mechanism="none")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cur1 = self.pool1(self.bn1(torch.cat([self.stem_k7(x), self.stem_k15(x), self.stem_k31(x)], dim=1)))
        m1, m2, m3 = self.lif1.init_leaky(), self.lif2.init_leaky(), self.lif3.init_leaky()
        m4, mo = self.lif4.init_leaky(), self.lif_out.init_leaky()
        rec = []
        for _ in range(self.num_steps):
            s1, m1 = self.lif1(cur1, m1)
            s2, m2 = self.lif2(self.pool2(self.bn2(self.conv2(s1))), m2)
            s3, m3 = self.lif3(self.bn3(self.conv3(s2)), m3)
            pooled = torch.cat([F.adaptive_avg_pool1d(s3, 2).flatten(1), F.adaptive_max_pool1d(s3, 2).flatten(1)], dim=1)
            s4, m4 = self.lif4(self.bn4(self.fc1(self.drop(pooled))), m4)
            _, mo = self.lif_out(self.fc2(s4), mo)
            rec.append(mo)
        return torch.stack(rec[self.num_steps // 2 :], dim=0).mean(dim=0)


# =============================================================================
# 5. Track B Architectures — PTB-XL v4 (Pure-PyTorch S4D & Native-Time Spiking-S4D)
# =============================================================================
class S4DKernel(nn.Module):
    """Pure-PyTorch Diagonal SSM kernel supporting parallel FFT and exact O(1) recurrent step()."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        use_skip: bool = True,
    ):
        super().__init__()
        assert d_state % 2 == 0, "d_state must be even."
        self.d_model = d_model
        self.d_state = d_state
        self.n_pairs = d_state // 2
        self.use_skip = use_skip

        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)
        self.log_A_real = nn.Parameter(torch.full((d_model, self.n_pairs), math.log(0.5)))
        A_imag = math.pi * torch.arange(self.n_pairs, dtype=torch.float32).unsqueeze(0).repeat(d_model, 1)
        self.A_imag = nn.Parameter(A_imag)
        self.C = nn.Parameter(torch.randn(d_model, self.n_pairs, 2) * (1.0 / math.sqrt(self.n_pairs)))
        self.D = nn.Parameter(torch.ones(d_model)) if use_skip else None

    def _discretize(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = torch.exp(self.log_dt.float().clamp(-10.0, 2.0))
        A_real = -torch.exp(self.log_A_real.float().clamp(-10.0, 5.0))
        A = torch.complex(A_real, self.A_imag.float())
        C = torch.view_as_complex(self.C.float())
        dtA = dt.unsqueeze(-1) * A
        A_bar = torch.exp(dtA)
        B_bar = (A_bar - 1.0) / A
        return dtA, A_bar, B_bar, C

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        orig_dtype = u.dtype
        _, H, L = u.shape
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            u_f32 = u.float()
            dtA, _, B_bar, C = self._discretize()
            l = torch.arange(L, device=u.device, dtype=torch.float32)
            A_bar_pows = torch.exp(dtA.unsqueeze(-1) * l)
            K = 2.0 * torch.bmm((C * B_bar).unsqueeze(1), A_bar_pows).squeeze(1).real
            fft_len = 1 << (2 * L - 1).bit_length()
            y = torch.fft.irfft(
                torch.fft.rfft(u_f32, n=fft_len) * torch.fft.rfft(K, n=fft_len).unsqueeze(0),
                n=fft_len,
            )[..., :L]
            if self.use_skip:
                y = y + u_f32 * self.D.float().view(1, H, 1)
        return y.to(orig_dtype)

    def init_state(self, batch_size: int = 1, device=None) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_model, self.n_pairs, dtype=torch.complex64, device=device)

    @torch.no_grad()
    def cache_step_params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, A_bar, B_bar, C = self._discretize()
        return A_bar, B_bar, C

    def step(
        self,
        u_t: torch.Tensor,
        state: torch.Tensor,
        cached: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = u_t.dtype
        with torch.amp.autocast(device_type=u_t.device.type, enabled=False):
            A_bar, B_bar, C = self.cache_step_params() if cached is None else cached
            u_f32 = u_t.float()
            new_state = A_bar.unsqueeze(0) * state + B_bar.unsqueeze(0) * u_f32.unsqueeze(-1)
            y_t = 2.0 * (new_state * C.unsqueeze(0)).sum(dim=-1).real
            if self.use_skip:
                y_t = y_t + u_f32 * self.D.float().unsqueeze(0)
        return y_t.to(orig_dtype), new_state


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7):
        super().__init__()
        self.in_ch = in_ch
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.kernel_size - 1, 0)))

    def init_state(self, batch_size: int = 1, device=None, dtype=torch.float32) -> torch.Tensor:
        return torch.zeros(batch_size, self.in_ch, self.kernel_size - 1, device=device, dtype=dtype)

    def step(self, x_t: torch.Tensor, buf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        window = torch.cat([buf, x_t.unsqueeze(-1)], dim=-1)
        return self.conv(window).squeeze(-1), window[:, :, 1:]


class S4DBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 64,
        bidirectional: bool = True,
        dropout: float = 0.2,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.norm = nn.LayerNorm(d_model)
        self.ssm_fwd = S4DKernel(d_model, d_state, dt_min=dt_min, dt_max=dt_max, use_skip=True)
        self.ssm_bwd = (
            S4DKernel(d_model, d_state, dt_min=dt_min, dt_max=dt_max, use_skip=False)
            if bidirectional else None
        )
        self.drop1 = nn.Dropout(dropout)
        self.glu_in = nn.Linear(d_model, d_model * 2)
        self.glu_out = nn.Linear(d_model, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        y = self.ssm_fwd(h)
        if self.bidirectional:
            y = y + self.ssm_bwd(h.flip(-1)).flip(-1)
        y = self.drop1(F.gelu(y))
        y = self.drop2(self.glu_out(F.glu(self.glu_in(y.transpose(1, 2)), dim=-1))).transpose(1, 2)
        return x + y

    def init_state(self, batch_size: int = 1, device=None) -> torch.Tensor:
        assert not self.bidirectional, "Recurrent step() is only defined for causal UniS4D."
        return self.ssm_fwd.init_state(batch_size=batch_size, device=device)

    def step(self, x_t: torch.Tensor, state: torch.Tensor, cached=None) -> Tuple[torch.Tensor, torch.Tensor]:
        h_t = self.norm(x_t)
        y_t, new_state = self.ssm_fwd.step(h_t, state, cached=cached)
        y_t = self.drop2(self.glu_out(F.glu(self.glu_in(self.drop1(F.gelu(y_t))), dim=-1)))
        return x_t + y_t, new_state


class PTBXL_S4D(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        d_model: int = 128,
        d_state: int = 64,
        n_layers: int = 4,
        bidirectional: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.bidirectional = bidirectional
        self.d_model = d_model
        self.d_state = d_state
        self.n_layers = n_layers
        self.stem = (
            nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3)
            if bidirectional else CausalConv1d(in_channels, d_model, kernel_size=7)
        )
        self.blocks = nn.ModuleList([
            S4DBlock(d_model, d_state, bidirectional=bidirectional, dropout=dropout) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30), nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h.transpose(1, 2)).transpose(1, 2)
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1))

    @torch.no_grad()
    def init_streaming_state(self, batch_size: int = 1, device=None) -> Dict[str, object]:
        assert not self.bidirectional, "Streaming requires bidirectional=False (UniS4D)."
        return {
            "stem_buf": self.stem.init_state(batch_size, device=device),
            "ssm_states": [blk.init_state(batch_size, device=device) for blk in self.blocks],
            "cached_ssm": [blk.ssm_fwd.cache_step_params() for blk in self.blocks],
            "run_sum": torch.zeros(batch_size, self.d_model, device=device),
            "run_max": torch.full((batch_size, self.d_model), -float("inf"), device=device),
            "count": 0,
        }

    def step(
        self, x_t: torch.Tensor, st: Dict[str, object], return_logits: bool = True
    ) -> Tuple[Optional[torch.Tensor], Dict[str, object]]:
        h_t, st["stem_buf"] = self.stem.step(x_t, st["stem_buf"])
        for i, blk in enumerate(self.blocks):
            h_t, st["ssm_states"][i] = blk.step(h_t, st["ssm_states"][i], cached=st["cached_ssm"][i])
        h_t = self.final_norm(h_t)
        st["run_sum"] = st["run_sum"] + h_t
        st["run_max"] = torch.maximum(st["run_max"], h_t)
        st["count"] += 1
        if not return_logits:
            return None, st
        return self.head(torch.cat([st["run_sum"] / float(st["count"]), st["run_max"]], dim=1)), st


class FastStreamingStep(nn.Module):
    """TorchScript JIT-traceable O(1) single-sample step wrapper for a trained UniS4D (~650 us/sample on 1T CPU)."""

    def __init__(self, uni_model: PTBXL_S4D):
        super().__init__()
        assert not uni_model.bidirectional, "FastStreamingStep requires a causal UniS4D model."
        uni_model.eval()
        self.register_buffer("stem_w", uni_model.stem.conv.weight.detach().clone())
        self.register_buffer("stem_b", uni_model.stem.conv.bias.detach().clone())
        norm_ws, norm_bs, Abars, Bbars, Cs, Ds, gin_ws, gin_bs, gout_ws, gout_bs = [], [], [], [], [], [], [], [], [], []
        for blk in uni_model.blocks:
            Ab, Bb, C = blk.ssm_fwd.cache_step_params()
            norm_ws.append(blk.norm.weight.detach().clone()); norm_bs.append(blk.norm.bias.detach().clone())
            Abars.append(Ab.detach().clone()); Bbars.append(Bb.detach().clone()); Cs.append(C.detach().clone())
            Ds.append(blk.ssm_fwd.D.detach().clone())
            gin_ws.append(blk.glu_in.weight.detach().clone()); gin_bs.append(blk.glu_in.bias.detach().clone())
            gout_ws.append(blk.glu_out.weight.detach().clone()); gout_bs.append(blk.glu_out.bias.detach().clone())
        self.register_buffer("norm_ws", torch.stack(norm_ws))
        self.register_buffer("norm_bs", torch.stack(norm_bs))
        self.register_buffer("Abar_r", torch.stack([a.real for a in Abars]).contiguous())
        self.register_buffer("Abar_i", torch.stack([a.imag for a in Abars]).contiguous())
        self.register_buffer("Bbar_r", torch.stack([b.real for b in Bbars]).contiguous())
        self.register_buffer("Bbar_i", torch.stack([b.imag for b in Bbars]).contiguous())
        self.register_buffer("C_r", torch.stack([c.real for c in Cs]).contiguous())
        self.register_buffer("C_i", torch.stack([c.imag for c in Cs]).contiguous())
        self.register_buffer("Ds", torch.stack(Ds))
        self.register_buffer("glu_in_ws", torch.stack(gin_ws))
        self.register_buffer("glu_in_bs", torch.stack(gin_bs))
        self.register_buffer("glu_out_ws", torch.stack(gout_ws))
        self.register_buffer("glu_out_bs", torch.stack(gout_bs))
        self.register_buffer("fnorm_w", uni_model.final_norm.weight.detach().clone())
        self.register_buffer("fnorm_b", uni_model.final_norm.bias.detach().clone())
        self.n_layers = len(uni_model.blocks)

    def forward(
        self,
        x_t: torch.Tensor,
        stem_buf: torch.Tensor,
        sr: torch.Tensor,
        si: torch.Tensor,
        run_sum: torch.Tensor,
        run_max: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        win = torch.cat([stem_buf, x_t.unsqueeze(-1)], dim=-1)
        h = F.conv1d(win, self.stem_w, self.stem_b).squeeze(-1).squeeze(0)
        new_buf = win[:, :, 1:]
        sr_out: List[torch.Tensor] = []
        si_out: List[torch.Tensor] = []
        for i in range(self.n_layers):
            hn = F.layer_norm(h, (h.shape[0],), self.norm_ws[i], self.norm_bs[i])
            hu = hn.unsqueeze(-1)
            r_p, i_p = sr[i], si[i]
            r_n = self.Abar_r[i] * r_p - self.Abar_i[i] * i_p + self.Bbar_r[i] * hu
            i_n = self.Abar_r[i] * i_p + self.Abar_i[i] * r_p + self.Bbar_i[i] * hu
            sr_out.append(r_n); si_out.append(i_n)
            y = 2.0 * (r_n * self.C_r[i] - i_n * self.C_i[i]).sum(dim=-1) + hn * self.Ds[i]
            y = F.linear(
                F.glu(F.linear(F.gelu(y), self.glu_in_ws[i], self.glu_in_bs[i]), dim=-1),
                self.glu_out_ws[i],
                self.glu_out_bs[i],
            )
            h = h + y
        h = F.layer_norm(h, (h.shape[0],), self.fnorm_w, self.fnorm_b)
        return new_buf, torch.stack(sr_out), torch.stack(si_out), run_sum + h, torch.maximum(run_max, h)


class SpikingS4DBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 32,
        beta: float = 0.85,
        dropout: float = 0.15,
        dt_min: float = 0.005,
        dt_max: float = 0.25,
    ):
        super().__init__()
        snn, surrogate = _import_snntorch()
        sg = surrogate.fast_sigmoid(slope=25)
        self.ssm_fwd = S4DKernel(d_model, d_state, dt_min=dt_min, dt_max=dt_max, use_skip=True)
        self.ssm_bwd = S4DKernel(d_model, d_state, dt_min=dt_min, dt_max=dt_max, use_skip=False)
        self.mix = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(d_model)
        self.drop = nn.Dropout(dropout)
        self.lif = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cur = self.bn(self.drop(self.mix(self.ssm_fwd(x) + self.ssm_bwd(x.flip(-1)).flip(-1))) + x)
        mem = self.lif.init_leaky()
        spk_rec, mem_rec = [], []
        for t in range(cur.shape[-1]):
            spk, mem = self.lif(cur[:, :, t], mem)
            spk_rec.append(spk); mem_rec.append(mem)
        spks = torch.stack(spk_rec, dim=-1)
        mems = torch.stack(mem_rec, dim=-1)
        return spks, mems, spks.mean()


class PTBXL_SpikingS4D(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        d_model: int = 128,
        d_state: int = 32,
        n_layers: int = 3,
        beta: float = 0.85,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.stem_k7  = nn.Conv1d(in_channels, 16, 7,  stride=2, padding=3,  bias=False)
        self.stem_k15 = nn.Conv1d(in_channels, 16, 15, stride=2, padding=7,  bias=False)
        self.stem_k31 = nn.Conv1d(in_channels, 16, 31, stride=2, padding=15, bias=False)
        self.stem_bn1 = nn.BatchNorm1d(48)
        self.stage2 = nn.Sequential(
            nn.Conv1d(48, 96, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(96), nn.ReLU(),
            nn.Conv1d(96, d_model, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(d_model), nn.ReLU(),
        )
        self.blocks = nn.ModuleList([
            SpikingS4DBlock(d_model, d_state, beta=beta, dropout=dropout) for _ in range(n_layers)
        ])
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30), nn.Linear(64, num_classes)
        )
        self.last_spike_rates: List[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.stem_bn1(torch.cat([self.stem_k7(x), self.stem_k15(x), self.stem_k31(x)], dim=1)))
        h = self.stage2(h)
        rates, mems = [], h
        for blk in self.blocks:
            h, mems, r = blk(h)
            rates.append(r)
        self.last_spike_rates = rates
        return self.head(torch.cat([mems.mean(dim=-1), mems.amax(dim=-1)], dim=1))


ARCH_REGISTRY: Dict[str, type] = {
    "ECG_CNNLSTM": ECG_CNNLSTM,
    "ECG_SNN": ECG_SNN,
    "PTBXLResNet1D": PTBXLResNet1D,
    "Inception1D": Inception1D,
    "PTBXL_CNNLSTM": PTBXL_CNNLSTM,
    "PTBXL_SNN": PTBXL_LeanSNN,          # v2 compatibility alias
    "PTBXL_LeanSNN": PTBXL_LeanSNN,
    "PTBXL_MultiScaleSNN": PTBXL_MultiScaleSNN,
    "PTBXL_S4D": PTBXL_S4D,
    "PTBXL_SpikingS4D": PTBXL_SpikingS4D,
}
_SNN_ARCHS = {"ECG_SNN", "PTBXL_LeanSNN", "PTBXL_SNN", "PTBXL_MultiScaleSNN", "PTBXL_SpikingS4D"}


# =============================================================================
# 6. Track A Predictor — MIT-BIH v2 AAMI 4-Class Beat Arrhythmia (N, S, V, F)
# =============================================================================
class MITBIHPredictor:
    """Loads pulsepod_mitbih_snn_v2.pt or pulsepod_mitbih_cnnlstm_v2.pt."""

    def __init__(self, checkpoint_path: Union[str, Path], device: str = "cpu"):
        self.path = Path(checkpoint_path)
        self.device = torch.device(device)
        bundle = torch.load(self.path, map_location="cpu", weights_only=False)
        self.model_name: str = bundle["model_name"]
        self.prep: dict = bundle["preprocessing"]
        self.classes: List[str] = self.prep.get("classes", MITBIH_CLASSES)
        self.seq_len: int = int(bundle.get("seq_len", 1))
        self.rr_mean = np.asarray(self.prep["rr_scaler"]["mean"], dtype=np.float32)
        self.rr_std = np.asarray(self.prep["rr_scaler"]["std"], dtype=np.float32)
        self.ds2_metrics: dict = bundle.get("ds2_test_metrics", {})

        model = ARCH_REGISTRY[self.model_name](**bundle["arch_kwargs"])
        model.load_state_dict(bundle["state_dict"])
        self.model = model.to(self.device).eval()
        self.params: int = int(sum(p.numel() for p in self.model.parameters()))
        self.size_kb: float = round(self.path.stat().st_size / 1024.0, 1)

    def _prepare_beats_and_rr(
        self, signal_1d: np.ndarray, r_peaks: Optional[np.ndarray], fs: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        target_fs = float(self.prep["fs"])
        sig = np.nan_to_num(np.asarray(signal_1d, dtype=np.float64).squeeze(), nan=0.0)

        if abs(fs - target_fs) > 1e-3:
            new_len = int(round(len(sig) * target_fs / fs))
            sig = resample(sig, new_len)
            if r_peaks is not None:
                r_peaks = np.round(np.asarray(r_peaks, dtype=np.float64) * (target_fs / fs)).astype(np.int64)

        low, high = self.prep["bandpass_hz"]
        sig_filt = bandpass_filter(sig, fs=target_fs, low_hz=low, high_hz=high, order=self.prep["filter_order"])

        peaks = detect_r_peaks_fallback(sig_filt, fs=target_fs) if r_peaks is None else np.asarray(r_peaks, dtype=np.int64)
        if len(peaks) < 2:
            raise ValueError("Need at least 2 R-peaks to compute RR interval features.")

        rr_diff = np.diff(peaks) / target_fs
        pre = np.clip(np.concatenate([[rr_diff[0]], rr_diff]), 0.15, 3.0).astype(np.float32)
        post = np.clip(np.concatenate([rr_diff, [rr_diff[-1]]]), 0.15, 3.0).astype(np.float32)
        loc10 = pd.Series(pre).rolling(window=10, min_periods=1).mean().to_numpy(dtype=np.float32)
        loc50 = pd.Series(pre).rolling(window=50, min_periods=1).mean().to_numpy(dtype=np.float32)

        rr_raw8 = np.stack([
            pre, post, loc10,
            np.clip(pre / (loc10 + 1e-6), 0.2, 3.0),
            np.clip(post / (loc10 + 1e-6), 0.2, 3.0),
            np.clip(pre / (post + 1e-6), 0.2, 5.0),
            np.clip((pre + post) / (2.0 * loc10 + 1e-6), 0.3, 2.0),
            np.clip(pre / (loc50 + 1e-6), 0.2, 3.0),
        ], axis=1).astype(np.float32)
        rr_scaled = ((rr_raw8 - self.rr_mean) / self.rr_std).astype(np.float32)

        pre_s = int(self.prep["pre_r_samples"])
        post_s = int(self.prep["post_r_samples"])
        beats, valid_rr, kept_peaks, kept_rr_ms = [], [], [], []
        for i, r in enumerate(peaks):
            s, e = r - pre_s, r + post_s
            if s >= 0 and e <= len(sig_filt):
                b = sig_filt[s:e]
                if b.std() >= 1e-6:
                    beats.append(zscore_normalize(b, axis=-1))
                    valid_rr.append(rr_scaled[i])
                    kept_peaks.append(int(r))
                    kept_rr_ms.append(float(pre[i] * 1000.0))

        if not beats:
            raise ValueError("No valid full beats found within recording boundaries.")
        return (
            sig_filt,
            np.asarray(beats, dtype=np.float32),
            np.asarray(valid_rr, dtype=np.float32),
            np.asarray(kept_peaks, dtype=np.int64),
            np.asarray(kept_rr_ms, dtype=np.float32),
        )

    @torch.inference_mode()
    def predict_recording(
        self,
        signal_1d: np.ndarray,
        r_peaks: Optional[np.ndarray] = None,
        fs: float = 360.0,
        batch_size: int = 256,
        return_neural_trace: bool = False,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        sig_filt, beats, rr, kept_peaks, rr_ms = self._prepare_beats_and_rr(signal_1d, r_peaks, fs)
        n = len(beats)
        probs_chunks, trace_a_chunks, trace_b_chunks = [], [], []

        if self.seq_len > 1:
            seq_idx = np.stack([np.maximum(np.arange(i - self.seq_len + 1, i + 1), 0) for i in range(n)])
            for s in range(0, n, batch_size):
                w = seq_idx[s : s + batch_size]
                xb = torch.from_numpy(beats[w]).unsqueeze(2).to(self.device)
                rb = torch.from_numpy(rr[w]).to(self.device)
                if return_neural_trace and hasattr(self.model, "forward_with_trace"):
                    logits, conv_e, lstm_n = self.model.forward_with_trace(xb, rb)
                    trace_a_chunks.append(conv_e.cpu().numpy())
                    trace_b_chunks.append(lstm_n.cpu().numpy())
                else:
                    logits = self.model(xb, rb)
                probs_chunks.append(F.softmax(logits, dim=-1).cpu().numpy())
        else:
            for s in range(0, n, batch_size):
                xb = torch.from_numpy(beats[s : s + batch_size]).unsqueeze(1).to(self.device)
                rb = torch.from_numpy(rr[s : s + batch_size]).to(self.device)
                if return_neural_trace and hasattr(self.model, "forward_with_trace"):
                    logits, spk_r, mem_t = self.model.forward_with_trace(xb, rb)
                    trace_a_chunks.append(spk_r.cpu().numpy())
                    trace_b_chunks.append(mem_t.cpu().numpy())
                else:
                    logits = self.model(xb, rb)
                probs_chunks.append(F.softmax(logits, dim=-1).cpu().numpy())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        probs = np.concatenate(probs_chunks, axis=0)
        pred_ids = probs.argmax(axis=1)
        pred_labels = [self.classes[i] for i in pred_ids]

        neural_trace = None
        if return_neural_trace and trace_a_chunks:
            if self.model_name == "ECG_SNN":
                neural_trace = {
                    "type": "snn",
                    "spike_raster": np.concatenate(trace_a_chunks, axis=0),
                    "mem_trace": np.concatenate(trace_b_chunks, axis=0),
                }
            else:
                neural_trace = {
                    "type": "cnnlstm",
                    "conv_energy": np.concatenate(trace_a_chunks, axis=0),
                    "lstm_norms": np.concatenate(trace_b_chunks, axis=0),
                }

        return {
            "model": self.model_name,
            "fs": float(self.prep["fs"]),
            "filtered_signal": sig_filt,
            "r_peaks_360hz": kept_peaks,
            "beat_times_s": kept_peaks / float(self.prep["fs"]),
            "rr_ms": rr_ms,
            "labels": pred_labels,
            "pred_ids": pred_ids,
            "probs": probs,
            "confidences": probs.max(axis=1),
            "summary_counts": {c: int((pred_ids == i).sum()) for i, c in enumerate(self.classes)},
            "inference_ms_total": round(elapsed_ms, 2),
            "inference_ms_per_beat": round(elapsed_ms / max(1, n), 3),
            "neural_trace": neural_trace,
        }


# =============================================================================
# 7. Track B Predictor — Unified PTB-XL v2/v3/v4 (GlobalMV, 7-Crop TTA, Calibration)
# =============================================================================
class PTBXLPredictor:
    """
    Loads any exported PulsePod PTB-XL checkpoint (v2, v3, or v4; 12-Lead or Lead-II).
    Automatically handles:
      - GlobalMV vs. legacy PerLeadZ normalization (with live ablation override)
      - 7-crop sliding TTA vs. full 10s inference (plus per-crop TTA trace for animation)
      - Fold-9 per-class temperature scaling + aligned calibrated thresholds
      - Empirical layer-wise spike-rate reporting for Spiking-S4D checkpoints
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str = "cpu",
        use_temperature_scaling: bool = True,
        temperatures: Optional[Sequence[float]] = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        bundle = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)

        self.run_tag: str = bundle.get("run_tag", bundle.get("tag", self.checkpoint_path.stem))
        self.arch_name: str = bundle.get("arch_name", bundle.get("arch"))
        self.arch_kwargs: dict = bundle.get("arch_kwargs", bundle.get("kwargs"))
        self.classes: List[str] = bundle.get("classes", PTBXL_CLASSES)
        self.test_metrics: dict = bundle.get("test_metrics", {})

        in_ch = int(self.arch_kwargs.get("in_channels", 12))
        self.lead_mode: str = bundle.get("lead_mode", "lead_II" if in_ch == 1 else "12lead")
        self.bidirectional: bool = bool(self.arch_kwargs.get("bidirectional", True))
        self.prep: dict = bundle.get("preprocessing", {
            "fs": 100, "seq_len": 1000, "bandpass_hz": [0.2, 45.0], "filter_order": 4, "lead_ii_index": 1
        })
        self.norm_mode: str = bundle.get("norm_mode", "global_mv" if "channel_mean" in self.prep else "per_lead_z")

        if self.norm_mode == "global_mv":
            if "channel_mean" not in self.prep or "channel_std" not in self.prep:
                raise ValueError(
                    f"Checkpoint '{self.checkpoint_path.name}' uses GlobalMV but lacks embedded "
                    "'channel_mean'/'channel_std'. Pass a *_deploy.pt export bundle."
                )
            self.ch_mean = np.asarray(self.prep["channel_mean"], dtype=np.float32).reshape(-1, 1)
            self.ch_std = np.asarray(self.prep["channel_std"], dtype=np.float32).reshape(-1, 1)
        else:
            self.ch_mean = None
            self.ch_std = None

        self.crop_len: Optional[int] = bundle.get("crop_len")
        self.tta_starts: Optional[List[int]] = bundle.get("tta_starts")
        if self.crop_len is not None and self.tta_starts is None:
            self.tta_starts = list(_DEFAULT_TTA_STARTS)

        raw_thresh = bundle.get("fold9_tuned_thresholds", bundle.get("fold9_thresholds", [0.5] * len(self.classes)))
        self.thresholds = np.asarray(raw_thresh, dtype=np.float32)

        self.use_temperature_scaling = use_temperature_scaling
        if temperatures is not None:
            self.temperatures = np.asarray(temperatures, dtype=np.float32)
        elif "fold9_temperatures" in bundle:
            self.temperatures = np.asarray(bundle["fold9_temperatures"], dtype=np.float32)
        elif self.run_tag in DEFAULT_FOLD9_TEMPERATURES:
            self.temperatures = np.asarray(DEFAULT_FOLD9_TEMPERATURES[self.run_tag], dtype=np.float32)
        else:
            self.temperatures = np.ones(len(self.classes), dtype=np.float32)

        model = ARCH_REGISTRY[self.arch_name](**self.arch_kwargs)
        model.load_state_dict(bundle["state_dict"])
        self.model = model.to(self.device).eval()
        self.params: int = int(sum(p.numel() for p in self.model.parameters()))
        self.size_kb: float = round(self.checkpoint_path.stat().st_size / 1024.0, 1)

    def _prepare_with_filtered(
        self,
        signal: np.ndarray,
        fs: float = 100.0,
        offset_sec: float = 0.0,
        already_filtered: bool = False,
        override_norm_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        sig = np.nan_to_num(np.asarray(signal, dtype=np.float64), nan=0.0)
        if sig.ndim == 1:
            sig = sig[None, :]
        elif sig.ndim == 2 and sig.shape[0] > sig.shape[1] and sig.shape[1] in (1, 12):
            sig = sig.T

        win_samples_in = int(round(10.0 * fs))
        start_in = int(round(offset_sec * fs))
        if sig.shape[1] > win_samples_in:
            start_in = min(start_in, sig.shape[1] - win_samples_in)
            sig = sig[:, start_in : start_in + win_samples_in]

        if self.lead_mode == "lead_II":
            if sig.shape[0] == 12:
                idx = int(self.prep.get("lead_ii_index", 1))
                sig = sig[idx : idx + 1, :]
            elif sig.shape[0] != 1:
                raise ValueError(f"Expected 1 or 12 leads for lead_II mode, got shape {sig.shape}")
        elif sig.shape[0] != 12:
            raise ValueError(f"Expected 12 leads for 12lead mode, got shape {sig.shape}")

        target_len = int(self.prep.get("seq_len", 1000))
        target_fs = float(self.prep.get("fs", 100.0))
        if abs(fs - target_fs) > 1e-3:
            new_len = int(round(sig.shape[1] * target_fs / fs))
            sig = resample(sig, new_len, axis=-1)
        if sig.shape[1] != target_len:
            sig = resample(sig, target_len, axis=-1)

        if not already_filtered:
            low, high = self.prep.get("bandpass_hz", [0.2, 45.0])
            order = int(self.prep.get("filter_order", 4))
            sig_filt = bandpass_filter(sig, fs=target_fs, low_hz=low, high_hz=high, order=order, axis=-1)
        else:
            sig_filt = sig.astype(np.float32)

        active_norm = override_norm_mode or self.norm_mode
        if active_norm == "global_mv" and self.ch_mean is not None:
            x_norm = np.clip((sig_filt - self.ch_mean) / self.ch_std, -20.0, 20.0).astype(np.float32)
        else:
            active_norm = "per_lead_z"
            x_norm = zscore_normalize(sig_filt, axis=-1)
        return sig_filt, x_norm, active_norm

    def prepare_signal(
        self,
        signal: np.ndarray,
        fs: float = 100.0,
        already_filtered: bool = False,
        offset_sec: float = 0.0,
        override_norm_mode: Optional[str] = None,
    ) -> np.ndarray:
        _, x_norm, _ = self._prepare_with_filtered(
            signal, fs=fs, offset_sec=offset_sec, already_filtered=already_filtered, override_norm_mode=override_norm_mode
        )
        return x_norm

    @torch.inference_mode()
    def predict_tensor(
        self,
        x_tensor: torch.Tensor,
        return_crop_probs: bool = False,
        use_temperature_scaling: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[List[float]], Optional[np.ndarray]]:
        """Forward pass on prepared (1, C, 1000) tensor -> (raw_probs, cal_probs, spike_rates, crop_probs)."""
        xt = x_tensor.to(self.device)
        do_cal = self.use_temperature_scaling if use_temperature_scaling is None else use_temperature_scaling
        crop_starts = self.tta_starts or _DEFAULT_TTA_STARTS
        crop_len = self.crop_len or _DEFAULT_CROP_LEN
        crop_probs_arr: Optional[np.ndarray] = None

        if self.crop_len is not None and self.tta_starts is not None:
            crops = torch.stack([xt[:, :, s : s + crop_len] for s in crop_starts], dim=0).squeeze(1)
            logits_all = self.model(crops).float()
            raw_crops = torch.sigmoid(logits_all).cpu().numpy().astype(np.float32)
            raw_probs = raw_crops.mean(axis=0)
            cal_probs = (
                apply_temperature_scaling(raw_probs, self.temperatures, is_logits=False)
                if do_cal else raw_probs.copy()
            )
            if return_crop_probs:
                crop_probs_arr = (
                    apply_temperature_scaling(raw_crops, self.temperatures, is_logits=False)
                    if do_cal else raw_crops
                )
        else:
            logits = self.model(xt).squeeze(0).float().cpu().numpy()
            raw_probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)
            cal_probs = (
                apply_temperature_scaling(logits, self.temperatures, is_logits=True)
                if do_cal else raw_probs.copy()
            )
            if return_crop_probs:
                try:
                    crops = torch.stack([xt[:, :, s : s + crop_len] for s in crop_starts], dim=0).squeeze(1)
                    c_logits = self.model(crops).float().cpu().numpy()
                    crop_probs_arr = (
                        apply_temperature_scaling(c_logits, self.temperatures, is_logits=True)
                        if do_cal else (1.0 / (1.0 + np.exp(-np.clip(c_logits, -30.0, 30.0)))).astype(np.float32)
                    )
                except Exception:
                    crop_probs_arr = np.tile(cal_probs[None, :], (len(crop_starts), 1))

        spike_rates = None
        if isinstance(self.model, PTBXL_SpikingS4D) and self.model.last_spike_rates:
            spike_rates = [round(float(r.item()), 4) for r in self.model.last_spike_rates]
        return raw_probs, cal_probs, spike_rates, crop_probs_arr

    def predict_ecg(
        self,
        signal: np.ndarray,
        fs: float = 100.0,
        already_filtered: bool = False,
        offset_sec: float = 0.0,
        return_crop_probs: bool = False,
        override_norm_mode: Optional[str] = None,
        use_temperature_scaling: Optional[bool] = None,
        entropy_referral_threshold: Optional[float] = None,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        do_cal = self.use_temperature_scaling if use_temperature_scaling is None else use_temperature_scaling
        sig_filt, x_norm, active_norm = self._prepare_with_filtered(
            signal, fs=fs, offset_sec=offset_sec, already_filtered=already_filtered, override_norm_mode=override_norm_mode
        )
        raw_probs, cal_probs, spike_rates, crop_probs_arr = self.predict_tensor(
            torch.from_numpy(x_norm).unsqueeze(0),
            return_crop_probs=return_crop_probs,
            use_temperature_scaling=do_cal,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Map raw thresholds into calibrated space so visual bars align 1:1 with detection decisions
        disp_thresh = (
            apply_temperature_scaling(self.thresholds, self.temperatures, is_logits=False)
            if do_cal else self.thresholds.copy()
        )
        active = [self.classes[i] for i, p in enumerate(raw_probs) if p >= self.thresholds[i]]

        ent_thr = float(
            entropy_referral_threshold
            if entropy_referral_threshold is not None
            else (0.42 if self.lead_mode == "12lead" else 0.50)
        )
        pred_entropy = mean_binary_entropy(cal_probs)
        refer = bool(pred_entropy >= ent_thr)
        tier = (
            "HIGH_UNCERTAINTY_REFER" if refer
            else ("MODERATE" if pred_entropy >= 0.7 * ent_thr else "HIGH_CONFIDENCE_AUTO")
        )

        result: Dict[str, object] = {
            "model": self.run_tag,
            "arch": self.arch_name,
            "lead_mode": self.lead_mode,
            "norm_mode": active_norm,
            "calibrated": bool(do_cal),
            "tta_crops": len(self.tta_starts) if self.tta_starts else 1,
            "filtered_mv": sig_filt,
            "detected_superclasses": active,
            "probabilities": {c: round(float(cal_probs[i]), 4) for i, c in enumerate(self.classes)},
            "raw_probabilities": {c: round(float(raw_probs[i]), 4) for i, c in enumerate(self.classes)},
            "thresholds": {c: round(float(disp_thresh[i]), 3) for i, c in enumerate(self.classes)},
            "raw_thresholds": {c: round(float(self.thresholds[i]), 3) for i, c in enumerate(self.classes)},
            "temperatures": {c: round(float(self.temperatures[i]), 3) for i, c in enumerate(self.classes)},
            "predictive_entropy": round(pred_entropy, 4),
            "triage": {
                "refer_to_cardiologist": refer,
                "confidence_tier": tier,
                "predictive_entropy": round(pred_entropy, 4),
                "entropy_threshold": ent_thr,
                "epistemic_variance": None,
            },
            "crop_probs": crop_probs_arr.tolist() if crop_probs_arr is not None else None,
            "tta_starts": self.tta_starts or _DEFAULT_TTA_STARTS,
            "crop_len": self.crop_len or _DEFAULT_CROP_LEN,
            "inference_ms": round(elapsed_ms, 2),
        }
        if spike_rates is not None:
            result["spike_rates"] = spike_rates
        return result


# =============================================================================
# 8. Real-Time Causal Streaming Engine — UniS4D (O(1)/sample, ~129 KB State)
# =============================================================================
class UniS4DStreamer:
    """
    Sample-by-sample causal streaming engine for S2_UniS4D_Streaming or LS2_UniS4D_LeadII_Streaming.
    Uses TorchScript JIT-compiled FastStreamingStep for sub-millisecond CPU latency (~129 KB live state).
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        use_jit: bool = True,
        single_thread_cpu: bool = False,
        enable_online_filter: bool = True,
        use_temperature_scaling: bool = True,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        if single_thread_cpu:
            torch.set_num_threads(1)

        bundle = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.run_tag: str = bundle.get("run_tag", self.checkpoint_path.stem)
        self.arch_kwargs: dict = bundle["arch_kwargs"]
        assert not self.arch_kwargs.get("bidirectional", True), (
            "UniS4DStreamer requires a causal (bidirectional=False) UniS4D checkpoint."
        )

        self.in_channels: int = int(self.arch_kwargs["in_channels"])
        self.lead_mode: str = "lead_II" if self.in_channels == 1 else "12lead"
        self.d_model: int = int(self.arch_kwargs["d_model"])
        self.n_pairs: int = int(self.arch_kwargs["d_state"]) // 2
        self.n_layers: int = int(self.arch_kwargs["n_layers"])
        self.classes: List[str] = bundle.get("classes", PTBXL_CLASSES)
        self.test_metrics: dict = bundle.get("test_metrics", {})
        self.prep: dict = bundle["preprocessing"]
        self.ch_mean = np.asarray(self.prep["channel_mean"], dtype=np.float32).reshape(self.in_channels)
        self.ch_std = np.asarray(self.prep["channel_std"], dtype=np.float32).reshape(self.in_channels)
        self.thresholds = np.asarray(bundle.get("fold9_tuned_thresholds", [0.5] * len(self.classes)), dtype=np.float32)

        self.use_temperature_scaling = use_temperature_scaling
        self.temperatures = np.asarray(
            bundle.get("fold9_temperatures", DEFAULT_FOLD9_TEMPERATURES.get(self.run_tag, [1.0] * len(self.classes))),
            dtype=np.float32,
        )

        self.model = PTBXL_S4D(**self.arch_kwargs).eval()
        self.model.load_state_dict(bundle["state_dict"])
        self.params: int = int(sum(p.numel() for p in self.model.parameters()))
        self.size_kb: float = round(self.checkpoint_path.stat().st_size / 1024.0, 1)

        self.enable_online_filter = enable_online_filter
        fs = float(self.prep.get("fs", 100.0))
        low, high = self.prep.get("bandpass_hz", [0.2, 45.0])
        order = int(self.prep.get("filter_order", 4))
        self._sos = butter(order, [low / (0.5 * fs), min(high, 0.49 * fs) / (0.5 * fs)], btype="bandpass", output="sos")
        self._zi_template = sosfilt_zi(self._sos)

        self._fast_mod = FastStreamingStep(self.model).eval()
        self.use_jit = use_jit
        self.reset()
        if self.use_jit:
            dummy_x = torch.zeros(1, self.in_channels, dtype=torch.float32)
            with torch.inference_mode():
                self._step_fn = torch.jit.trace(
                    self._fast_mod, (dummy_x, self._buf, self._sr, self._si, self._rsum, self._rmax)
                )
        else:
            self._step_fn = self._fast_mod

    def reset(self):
        """Reset streaming hidden states, running pooling stats, and causal IIR filter state."""
        self._buf = torch.zeros(1, self.in_channels, 6, dtype=torch.float32)
        self._sr = torch.zeros(self.n_layers, self.d_model, self.n_pairs, dtype=torch.float32)
        self._si = torch.zeros(self.n_layers, self.d_model, self.n_pairs, dtype=torch.float32)
        self._rsum = torch.zeros(self.d_model, dtype=torch.float32)
        self._rmax = torch.full((self.d_model,), -1e9, dtype=torch.float32)
        self._count = 0
        self._zi = np.zeros((self.in_channels, self._zi_template.shape[0], 2), dtype=np.float64)
        self._filter_primed = False

    @property
    def state_bytes(self) -> int:
        return int(self._buf.nbytes + self._sr.nbytes + self._si.nbytes + self._rsum.nbytes + self._rmax.nbytes)

    @torch.inference_mode()
    def step(
        self,
        sample: Union[float, np.ndarray, Sequence[float]],
        is_preprocessed: bool = False,
        return_prediction: bool = False,
    ) -> Optional[Dict[str, object]]:
        """Ingest one new 100 Hz ECG sample (scalar for Lead-II or shape (12,) for 12-Lead) in O(1) time."""
        arr = np.asarray(sample, dtype=np.float64).reshape(self.in_channels)
        if not is_preprocessed:
            if self.enable_online_filter:
                if not self._filter_primed:
                    for c in range(self.in_channels):
                        self._zi[c] = self._zi_template * arr[c]
                    self._filter_primed = True
                filt = np.empty(self.in_channels, dtype=np.float64)
                for c in range(self.in_channels):
                    y_c, self._zi[c] = sosfilt(self._sos, [arr[c]], zi=self._zi[c])
                    filt[c] = y_c[0]
                arr = filt
            arr = np.clip((arr.astype(np.float32) - self.ch_mean) / self.ch_std, -20.0, 20.0)
        else:
            arr = arr.astype(np.float32)

        x_t = torch.from_numpy(arr).unsqueeze(0)
        self._buf, self._sr, self._si, self._rsum, self._rmax = self._step_fn(
            x_t, self._buf, self._sr, self._si, self._rsum, self._rmax
        )
        self._count += 1
        if not return_prediction:
            return None
        return self.readout()

    @torch.inference_mode()
    def readout(self, use_temperature_scaling: Optional[bool] = None) -> Dict[str, object]:
        """Compute current multi-label probabilities from live streaming state without advancing time."""
        if self._count == 0:
            raise RuntimeError("No samples ingested yet; call .step() first.")
        do_cal = self.use_temperature_scaling if use_temperature_scaling is None else use_temperature_scaling
        feat = torch.cat([self._rsum / float(self._count), self._rmax], dim=0).unsqueeze(0)
        logits = self.model.head(feat).squeeze(0).numpy()
        raw_probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)
        cal_probs = (
            apply_temperature_scaling(logits, self.temperatures, is_logits=True)
            if do_cal else raw_probs.copy()
        )
        disp_thresh = (
            apply_temperature_scaling(self.thresholds, self.temperatures, is_logits=False)
            if do_cal else self.thresholds.copy()
        )
        active = [self.classes[i] for i, p in enumerate(raw_probs) if p >= self.thresholds[i]]
        return {
            "model": self.run_tag,
            "samples_processed": self._count,
            "state_kb": round(self.state_bytes / 1024.0, 2),
            "detected_superclasses": active,
            "probabilities": {c: round(float(cal_probs[i]), 4) for i, c in enumerate(self.classes)},
            "raw_probabilities": {c: round(float(raw_probs[i]), 4) for i, c in enumerate(self.classes)},
            "thresholds": {c: round(float(disp_thresh[i]), 3) for i, c in enumerate(self.classes)},
            "predictive_entropy": round(mean_binary_entropy(cal_probs), 4),
        }

    @torch.inference_mode()
    def stream_recording(
        self,
        signal: np.ndarray,
        fs: float = 100.0,
        readout_stride: int = 10,
        use_temperature_scaling: Optional[bool] = None,
    ) -> Dict[str, object]:
        """
        Streams an entire recording sample-by-sample through the JIT O(1) kernel,
        recording causal probability & entropy trajectories every `readout_stride` samples (default 100 ms).
        """
        sig = np.nan_to_num(np.asarray(signal, dtype=np.float64), nan=0.0)
        if sig.ndim == 1:
            sig = sig[None, :]
        elif sig.ndim == 2 and sig.shape[0] > sig.shape[1] and sig.shape[1] in (1, 12):
            sig = sig.T

        if self.in_channels == 1:
            if sig.shape[0] == 12:
                idx = int(self.prep.get("lead_ii_index", 1))
                sig = sig[idx : idx + 1, :]
            elif sig.shape[0] != 1:
                raise ValueError(f"Expected 1 or 12 leads for Lead-II streaming, got {sig.shape}")
        elif sig.shape[0] != 12:
            raise ValueError(f"Expected 12 leads for 12-Lead streaming, got {sig.shape}")

        target_fs = float(self.prep.get("fs", 100.0))
        if abs(fs - target_fs) > 1e-3:
            new_len = int(round(sig.shape[1] * target_fs / fs))
            sig = resample(sig, new_len, axis=-1)

        n_samples = sig.shape[1]
        self.reset()
        filtered_trace = np.zeros((self.in_channels, n_samples), dtype=np.float32)
        times_s: List[float] = []
        prob_trace: List[List[float]] = []
        entropy_trace: List[float] = []
        step_times_us: List[float] = []

        do_cal = self.use_temperature_scaling if use_temperature_scaling is None else use_temperature_scaling
        for t in range(n_samples):
            raw_sample = sig[:, t]
            # Online causal filter so display trace matches exact causal stream
            if self.enable_online_filter:
                if not self._filter_primed:
                    for c in range(self.in_channels):
                        self._zi[c] = self._zi_template * raw_sample[c]
                    self._filter_primed = True
                filt = np.empty(self.in_channels, dtype=np.float64)
                for c in range(self.in_channels):
                    y_c, self._zi[c] = sosfilt(self._sos, [raw_sample[c]], zi=self._zi[c])
                    filt[c] = y_c[0]
            else:
                filt = raw_sample
            filtered_trace[:, t] = filt.astype(np.float32)
            scaled = np.clip((filt.astype(np.float32) - self.ch_mean) / self.ch_std, -20.0, 20.0)

            t0 = time.perf_counter()
            self.step(scaled, is_preprocessed=True, return_prediction=False)
            step_times_us.append((time.perf_counter() - t0) * 1e6)

            if ((t + 1) % readout_stride == 0) or (t == n_samples - 1):
                ro = self.readout(use_temperature_scaling=do_cal)
                times_s.append(round((t + 1) / target_fs, 3))
                prob_trace.append([ro["probabilities"][c] for c in self.classes])
                entropy_trace.append(ro["predictive_entropy"])

        final_ro = self.readout(use_temperature_scaling=do_cal)
        p50_us = float(np.median(step_times_us))
        p95_us = float(np.percentile(step_times_us, 95))
        return {
            "model": self.run_tag,
            "lead_mode": self.lead_mode,
            "fs": target_fs,
            "duration_s": round(n_samples / target_fs, 2),
            "filtered_mv": filtered_trace,
            "timeline_s": times_s,
            "prob_trace": prob_trace,
            "entropy_trace": entropy_trace,
            "final_readout": final_ro,
            "step_us_p50": round(p50_us, 1),
            "step_us_p95": round(p95_us, 1),
            "state_kb": round(self.state_bytes / 1024.0, 2),
        }

    @torch.inference_mode()
    def verify_parity(self, seq_len: int = 1000) -> float:
        """Verify max_abs_err between parallel FFT forward() and sample-by-sample JIT step()."""
        self.reset()
        x = torch.randn(1, self.in_channels, seq_len)
        logits_par = self.model(x).squeeze(0)
        for t in range(seq_len):
            self.step(x[0, :, t].numpy(), is_preprocessed=True, return_prediction=False)
        feat = torch.cat([self._rsum / float(self._count), self._rmax], dim=0).unsqueeze(0)
        logits_jit = self.model.head(feat).squeeze(0)
        self.reset()
        return float((logits_par - logits_jit).abs().max().item())


# =============================================================================
# 9. Cross-Family Ensemble + Selective Cardiologist Triage (CNN + SSM + Spiking-SSM)
# =============================================================================
def _prep_compatible(m1: PTBXLPredictor, m2: PTBXLPredictor) -> bool:
    if m1.norm_mode != m2.norm_mode:
        return False
    if m1.prep.get("fs") != m2.prep.get("fs") or m1.prep.get("seq_len") != m2.prep.get("seq_len"):
        return False
    if list(m1.prep.get("bandpass_hz", [])) != list(m2.prep.get("bandpass_hz", [])):
        return False
    if m1.norm_mode == "global_mv":
        if m1.ch_mean is None or m2.ch_mean is None:
            return False
        return bool(np.allclose(m1.ch_mean, m2.ch_mean, atol=1e-5) and np.allclose(m1.ch_std, m2.ch_std, atol=1e-5))
    return True


class PTBXLCrossFamilyEnsemble:
    """
    Combines heterogeneous PulsePod models (e.g., S4_BiS4D_TTA + A3_Inception1D_TTA + S3_SpikingS4D_TTA
    for 12-Lead, or L1_Inception1D_TTA + L2_CNNLSTM + LS3_SpikingS4D for Lead-II) with:
      - Fold-9 tuned blend weights & ensemble-level temperature scaling
      - Predictive-entropy selective cardiologist referral triage
      - Cross-family epistemic variance diagnostics & per-crop TTA trace
    """

    def __init__(
        self,
        checkpoint_paths: Sequence[Union[str, Path]],
        weights: Sequence[float],
        name: str = "PulsePod_CrossFamily_v4",
        thresholds: Optional[Sequence[float]] = None,
        ensemble_temperatures: Optional[Sequence[float]] = None,
        entropy_referral_threshold: float = 0.42,
        device: str = "cpu",
        members: Optional[List[PTBXLPredictor]] = None,
    ):
        assert len(weights) >= 2
        w_arr = np.asarray(weights, dtype=np.float64)
        assert np.all(w_arr >= 0.0) and w_arr.sum() > 0.0
        self.weights = (w_arr / w_arr.sum()).astype(np.float32)

        self.name = name
        self.run_tag = name
        self.members: List[PTBXLPredictor] = (
            members if members is not None
            else [PTBXLPredictor(p, device=device, use_temperature_scaling=True) for p in checkpoint_paths]
        )
        assert len(self.members) == len(self.weights)
        modes = {m.lead_mode for m in self.members}
        assert len(modes) == 1, f"All ensemble members must share one lead_mode, got {modes}"
        self.lead_mode = next(iter(modes))
        self.norm_mode = self.members[0].norm_mode
        self.classes = self.members[0].classes
        self.crop_len = self.members[0].crop_len
        self.params: int = sum(m.params for m in self.members)
        self.size_kb: float = round(sum(m.size_kb for m in self.members), 1)

        self.thresholds = (
            np.asarray(thresholds, dtype=np.float32)
            if thresholds is not None
            else np.sum([self.weights[i] * m.thresholds for i, m in enumerate(self.members)], axis=0).astype(np.float32)
        )
        if ensemble_temperatures is not None:
            self.ensemble_temperatures = np.asarray(ensemble_temperatures, dtype=np.float32)
        elif name in DEFAULT_FOLD9_TEMPERATURES:
            self.ensemble_temperatures = np.asarray(DEFAULT_FOLD9_TEMPERATURES[name], dtype=np.float32)
        else:
            self.ensemble_temperatures = np.ones(len(self.classes), dtype=np.float32)

        self.entropy_referral_threshold = float(entropy_referral_threshold)

    @classmethod
    def from_preset(
        cls,
        preset: str,
        checkpoint_paths: Sequence[Union[str, Path]],
        device: str = "cpu",
        members: Optional[List[PTBXLPredictor]] = None,
        thresholds: Optional[Sequence[float]] = None,
    ) -> "PTBXLCrossFamilyEnsemble":
        if preset not in ENSEMBLE_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Available: {list(ENSEMBLE_PRESETS.keys())}")
        cfg = ENSEMBLE_PRESETS[preset]
        return cls(
            checkpoint_paths=checkpoint_paths,
            weights=cfg["weights"],
            name=cfg["name"],
            thresholds=thresholds,
            ensemble_temperatures=cfg["temperatures"],
            entropy_referral_threshold=cfg["entropy_referral_threshold"],
            device=device,
            members=members,
        )

    def predict_ecg(
        self,
        signal: np.ndarray,
        fs: float = 100.0,
        already_filtered: bool = False,
        offset_sec: float = 0.0,
        return_crop_probs: bool = False,
        override_norm_mode: Optional[str] = None,
        use_temperature_scaling: bool = True,
        entropy_referral_threshold: Optional[float] = None,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        sig_filt, x_shared, active_norm = self.members[0]._prepare_with_filtered(
            signal, fs=fs, offset_sec=offset_sec, already_filtered=already_filtered, override_norm_mode=override_norm_mode
        )
        xt_shared = torch.from_numpy(x_shared).unsqueeze(0)

        member_raw, member_cal, member_details = [], [], {}
        crop_blend = None
        all_spike_rates: Dict[str, List[float]] = {}

        for idx, m in enumerate(self.members):
            if _prep_compatible(m, self.members[0]):
                rp, cp, fr, cprobs = m.predict_tensor(
                    xt_shared, return_crop_probs=return_crop_probs, use_temperature_scaling=use_temperature_scaling
                )
            else:
                _, xm, _ = m._prepare_with_filtered(
                    signal, fs=fs, offset_sec=offset_sec, already_filtered=already_filtered, override_norm_mode=override_norm_mode
                )
                rp, cp, fr, cprobs = m.predict_tensor(
                    torch.from_numpy(xm).unsqueeze(0),
                    return_crop_probs=return_crop_probs,
                    use_temperature_scaling=use_temperature_scaling,
                )
            member_raw.append(rp)
            member_cal.append(cp)
            if return_crop_probs and cprobs is not None:
                crop_blend = (self.weights[idx] * cprobs) if crop_blend is None else (crop_blend + self.weights[idx] * cprobs)
            entry: Dict[str, object] = {
                "arch": m.arch_name,
                "weight": round(float(self.weights[idx]), 3),
                "calibrated_probs": {c: round(float(cp[i]), 4) for i, c in enumerate(self.classes)},
            }
            if fr is not None:
                entry["spike_rates"] = fr
                all_spike_rates[m.run_tag] = fr
            member_details[m.run_tag] = entry

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_blend = np.sum([self.weights[i] * member_raw[i] for i in range(len(self.members))], axis=0).astype(np.float32)
        cal_blend = (
            apply_temperature_scaling(raw_blend, self.ensemble_temperatures, is_logits=False)
            if use_temperature_scaling else raw_blend.copy()
        )
        disp_thresh = (
            apply_temperature_scaling(self.thresholds, self.ensemble_temperatures, is_logits=False)
            if use_temperature_scaling else self.thresholds.copy()
        )

        ent_thr = float(
            entropy_referral_threshold if entropy_referral_threshold is not None else self.entropy_referral_threshold
        )
        pred_entropy = mean_binary_entropy(cal_blend)
        epistemic_var = float(np.stack(member_cal, axis=0).var(axis=0).mean())
        refer = bool(pred_entropy >= ent_thr)
        tier = (
            "HIGH_UNCERTAINTY_REFER" if refer
            else ("MODERATE" if pred_entropy >= 0.7 * ent_thr else "HIGH_CONFIDENCE_AUTO")
        )

        active = [self.classes[i] for i, p in enumerate(raw_blend) if p >= self.thresholds[i]]
        out: Dict[str, object] = {
            "model": self.name,
            "lead_mode": self.lead_mode,
            "norm_mode": active_norm,
            "calibrated": bool(use_temperature_scaling),
            "filtered_mv": sig_filt,
            "members": [m.run_tag for m in self.members],
            "weights": [round(float(w), 4) for w in self.weights],
            "detected_superclasses": active,
            "probabilities": {c: round(float(cal_blend[i]), 4) for i, c in enumerate(self.classes)},
            "raw_probabilities": {c: round(float(raw_blend[i]), 4) for i, c in enumerate(self.classes)},
            "thresholds": {c: round(float(disp_thresh[i]), 3) for i, c in enumerate(self.classes)},
            "raw_thresholds": {c: round(float(self.thresholds[i]), 3) for i, c in enumerate(self.classes)},
            "triage": {
                "refer_to_cardiologist": refer,
                "confidence_tier": tier,
                "predictive_entropy": round(pred_entropy, 4),
                "entropy_threshold": ent_thr,
                "epistemic_variance": round(epistemic_var, 6),
            },
            "member_outputs": member_details,
            "crop_probs": crop_blend.tolist() if crop_blend is not None else None,
            "tta_starts": _DEFAULT_TTA_STARTS,
            "crop_len": _DEFAULT_CROP_LEN,
            "inference_ms": round(elapsed_ms, 2),
        }
        if all_spike_rates:
            first_key = next(iter(all_spike_rates))
            out["spike_rates"] = all_spike_rates[first_key]
        return out


# =============================================================================
# 10. Recursive Checkpoint Auto-Discovery for Dashboard (v2 + v3 + v4)
# =============================================================================
def discover_checkpoints(models_root: Union[str, Path] = "models") -> Dict[str, Dict[str, Path]]:
    """
    Scans `models_root` recursively and categorizes exported checkpoints into:
      - mitbih            : Track A MIT-BIH v2 beat models (ECG_CNNLSTM, ECG_SNN)
      - ptbxl_12lead      : Track B 12-Lead clinical models (v2/v3/v4)
      - ptbxl_lead_ii     : Track B Lead-II wearable models (v2/v3/v4)
      - streaming_12lead  : Causal UniS4D 12-Lead streaming models (bidirectional=False)
      - streaming_lead_ii : Causal UniS4D Lead-II streaming models (bidirectional=False)
    Skips any `multiseed` subfolder to avoid duplicating 3-seed training checkpoints in the UI.
    """
    root = Path(models_root)
    found: Dict[str, Dict[str, Path]] = {
        "mitbih": {},
        "ptbxl_12lead": {},
        "ptbxl_lead_ii": {},
        "streaming_12lead": {},
        "streaming_lead_ii": {},
    }
    if not root.exists():
        return found

    for pt_file in sorted(root.rglob("*.pt")):
        if any("multiseed" in part.lower() for part in pt_file.parts):
            continue
        try:
            bundle = torch.load(pt_file, map_location="cpu", weights_only=False)
            if not isinstance(bundle, dict):
                continue

            if "model_name" in bundle and bundle["model_name"] in ("ECG_SNN", "ECG_CNNLSTM"):
                mname = bundle["model_name"]
                if mname in _SNN_ARCHS and not SNNTORCH_AVAILABLE:
                    continue
                found["mitbih"][mname] = pt_file
                continue

            arch = bundle.get("arch_name", bundle.get("arch"))
            if arch in ARCH_REGISTRY:
                if arch in _SNN_ARCHS and not SNNTORCH_AVAILABLE:
                    continue
                akw = bundle.get("arch_kwargs", bundle.get("kwargs", {}))
                in_ch = int(akw.get("in_channels", 12))
                tag = bundle.get("run_tag", bundle.get("tag", pt_file.stem))
                is_12 = (in_ch == 12)
                found["ptbxl_12lead" if is_12 else "ptbxl_lead_ii"][tag] = pt_file

                if arch == "PTBXL_S4D" and not bool(akw.get("bidirectional", True)):
                    found["streaming_12lead" if is_12 else "streaming_lead_ii"][tag] = pt_file
        except Exception:
            continue

    return found

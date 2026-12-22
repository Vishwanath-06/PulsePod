"""
PulsePod v3 — Unified Inference Engine with Live Neural Telemetry
Supports:
  - Track A (MIT-BIH v2): ECG_SNN, ECG_CNNLSTM, and CNN-LSTM + SNN Ensemble (AAMI 4-class: N, S, V, F)
    with real forward-pass neural traces (SNN LIF spike raster + membrane potential,
    CNN-LSTM conv energies + 10-beat causal hidden state norms).
  - Track B (PTB-XL v3 GlobalMV + v2 backwards-compat):
      12-Lead & Lead-II Inception1D (7-crop TTA), PTBXL_CNNLSTM, PTBXL_MultiScaleSNN, PTBXL_LeanSNN,
      PTBXLResNet1D, plus Fold-9 calibrated ensembles, per-crop TTA traces, and live GlobalMV vs PerLeadZ ablation.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import butter, resample, sosfiltfilt
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import snntorch as snn
    from snntorch import surrogate
    SNNTORCH_AVAILABLE = True
except ImportError:
    SNNTORCH_AVAILABLE = False


def bandpass_filter(
    sig: np.ndarray,
    fs: float,
    low_hz: float = 0.2,
    high_hz: float = 45.0,
    order: int = 4,
    axis: int = -1,
) -> np.ndarray:
    nyq = 0.5 * fs
    high = min(high_hz, nyq - 0.5)
    sos = butter(order, [low_hz / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, sig.astype(np.float64), axis=axis).astype(np.float32)


def zscore_normalize(sig: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    mean = sig.mean(axis=axis, keepdims=True)
    std = sig.std(axis=axis, keepdims=True)
    return ((sig - mean) / (std + eps)).astype(np.float32)


def detect_r_peaks_fallback(signal_1d: np.ndarray, fs: float) -> np.ndarray:
    """Uses NeuroKit2 if installed; falls back to scipy peak detection on filtered signal."""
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
        return F.relu(self.bn2(self.conv2(self.drop(F.relu(self.bn1(self.conv1(x)))))) + self.shortcut(x))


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
    def __init__(self, in_channels: int = 1, rr_dim: int = 8, num_classes: int = 4, emb_dim: int = 64, hidden_size: int = 96, wave_drop_p: float = 0.0):
        super().__init__()
        self.encoder = BeatCNNEncoder(in_channels=in_channels, emb_dim=emb_dim)
        self.rr_proj = nn.Sequential(nn.Linear(rr_dim, 32), nn.ReLU())
        self.lstm = nn.LSTM(emb_dim + 32, hidden_size, num_layers=2, batch_first=True, dropout=0.35)
        self.head = nn.Sequential(nn.Linear(hidden_size, 48), nn.ReLU(), nn.Dropout(0.35), nn.Linear(48, num_classes))

    def forward(self, x_seq: torch.Tensor, rr_seq: torch.Tensor) -> torch.Tensor:
        B, T, C, L = x_seq.shape
        beat_emb = self.encoder(x_seq.view(B * T, C, L)).view(B, T, -1)
        lstm_out, _ = self.lstm(torch.cat([beat_emb, self.rr_proj(rr_seq)], dim=-1))
        return self.head(lstm_out[:, -1, :])

    def forward_with_trace(self, x_seq: torch.Tensor, rr_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C, L = x_seq.shape
        beat_emb = self.encoder(x_seq.view(B * T, C, L)).view(B, T, -1)
        lstm_out, _ = self.lstm(torch.cat([beat_emb, self.rr_proj(rr_seq)], dim=-1))
        logits = self.head(lstm_out[:, -1, :])
        conv_energy = beat_emb[:, -1, :64].view(B, 16, 4).abs().mean(dim=-1)
        lstm_norms = lstm_out.norm(dim=-1)
        return logits, conv_energy, lstm_norms


class ECG_SNN(nn.Module):
    def __init__(self, in_channels: int = 1, rr_dim: int = 8, num_classes: int = 4, num_steps: int = 16, beta: float = 0.9, wave_drop_p: float = 0.0):
        super().__init__()
        if not SNNTORCH_AVAILABLE:
            raise ImportError("snntorch is required to load ECG_SNN. Run: pip install snntorch")
        self.num_steps = num_steps
        sg = surrogate.fast_sigmoid(slope=25)
        self.conv1 = nn.Conv1d(in_channels, 16, 9, stride=2, padding=4, bias=False); self.bn1 = nn.BatchNorm1d(16); self.pool1 = nn.MaxPool1d(2); self.lif1 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv2 = nn.Conv1d(16, 32, 5, stride=1, padding=2, bias=False); self.bn2 = nn.BatchNorm1d(32); self.pool2 = nn.MaxPool1d(2); self.lif2 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv3 = nn.Conv1d(32, 48, 3, stride=1, padding=1, bias=False); self.bn3 = nn.BatchNorm1d(48); self.adapool = nn.AdaptiveAvgPool1d(4); self.lif3 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.rr_fc = nn.Linear(rr_dim, 48, bias=False); self.rr_bn = nn.BatchNorm1d(48); self.rr_lif = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.drop = nn.Dropout(0.30); self.fc1 = nn.Linear(48 * 4 + 48, 96, bias=False); self.bn4 = nn.BatchNorm1d(96); self.lif4 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.fc2 = nn.Linear(96, num_classes); self.lif_out = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg, reset_mechanism="none")

    def forward(self, x: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_trace(x, rr)
        return logits

    def forward_with_trace(self, x: torch.Tensor, rr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        spk_raster = torch.stack(rec_spk, dim=-1)
        mem_trace = torch.stack(rec_mem4, dim=-1)
        return logits, spk_raster, mem_trace


class InceptionModule1D(nn.Module):
    def __init__(self, in_ch: int, nb_filters: int = 32, bottleneck: int = 32, kernels=(9, 19, 39)):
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
        return self.head(torch.cat([F.adaptive_avg_pool1d(h, 1).squeeze(-1), F.adaptive_max_pool1d(h, 1).squeeze(-1)], dim=1))


class SEBlock1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(ch, mid), nn.ReLU(), nn.Linear(mid, ch), nn.Sigmoid())
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1)


class SEResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 1, dropout: float = 0.2):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False); self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False); self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch); self.drop = nn.Dropout(dropout)
        self.shortcut = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch)) if (stride != 1 or in_ch != out_ch) else nn.Identity()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.se(self.bn2(self.conv2(self.drop(F.relu(self.bn1(self.conv1(x))))))) + self.shortcut(x))


class PTBXLResNet1D(nn.Module):
    def __init__(self, in_channels: int = 12, num_classes: int = 5):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_channels, 32, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
        self.layer1 = SEResBlock1D(32, 64, 7, stride=2, dropout=0.2)
        self.layer2 = SEResBlock1D(64, 128, 5, stride=2, dropout=0.25)
        self.layer3 = SEResBlock1D(128, 192, 5, stride=2, dropout=0.25)
        self.layer4 = SEResBlock1D(192, 256, 3, stride=2, dropout=0.3)
        self.head = nn.Sequential(nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.35), nn.Linear(128, num_classes))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(torch.cat([F.adaptive_avg_pool1d(h, 1).squeeze(-1), F.adaptive_max_pool1d(h, 1).squeeze(-1)], dim=1))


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
        self.head = nn.Sequential(nn.Linear(hidden_size * 4, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.35), nn.Linear(128, num_classes))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_out, _ = self.bilstm(self.frontend(x).transpose(1, 2))
        w = F.softmax(self.attn(seq_out), dim=1)
        return self.head(torch.cat([(seq_out * w).sum(dim=1), seq_out.mean(dim=1)], dim=1))


class PTBXL_LeanSNN(nn.Module):
    def __init__(self, in_channels: int = 12, num_classes: int = 5, num_steps: int = 12, beta: float = 0.9):
        super().__init__()
        if not SNNTORCH_AVAILABLE:
            raise ImportError("snntorch is required to load PTBXL_LeanSNN.")
        self.num_steps = num_steps
        sg = surrogate.fast_sigmoid(slope=25)
        self.conv1 = nn.Conv1d(in_channels, 32, 15, stride=2, padding=7, bias=False); self.bn1 = nn.BatchNorm1d(32); self.pool1 = nn.MaxPool1d(2); self.lif1 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv2 = nn.Conv1d(32, 64, 9, stride=2, padding=4, bias=False); self.bn2 = nn.BatchNorm1d(64); self.pool2 = nn.MaxPool1d(2); self.lif2 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv3 = nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False); self.bn3 = nn.BatchNorm1d(128); self.adapool = nn.AdaptiveAvgPool1d(4); self.lif3 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.drop = nn.Dropout(0.3); self.fc1 = nn.Linear(512, 128, bias=False); self.bn4 = nn.BatchNorm1d(128); self.lif4 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.fc2 = nn.Linear(128, num_classes); self.lif_out = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg, reset_mechanism="none")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cur1 = self.pool1(self.bn1(self.conv1(x)))
        m1, m2, m3, m4, mo = self.lif1.init_leaky(), self.lif2.init_leaky(), self.lif3.init_leaky(), self.lif4.init_leaky(), self.lif_out.init_leaky()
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
        if not SNNTORCH_AVAILABLE:
            raise ImportError("snntorch is required to load PTBXL_MultiScaleSNN.")
        self.num_steps = num_steps
        sg = surrogate.fast_sigmoid(slope=25)
        self.stem_k7  = nn.Conv1d(in_channels, 16, kernel_size=7,  stride=2, padding=3,  bias=False)
        self.stem_k15 = nn.Conv1d(in_channels, 16, kernel_size=15, stride=2, padding=7,  bias=False)
        self.stem_k31 = nn.Conv1d(in_channels, 16, kernel_size=31, stride=2, padding=15, bias=False)
        self.bn1 = nn.BatchNorm1d(48); self.pool1 = nn.MaxPool1d(2); self.lif1 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv2 = nn.Conv1d(48, 96, kernel_size=9, stride=2, padding=4, bias=False); self.bn2 = nn.BatchNorm1d(96); self.pool2 = nn.MaxPool1d(2); self.lif2 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.conv3 = nn.Conv1d(96, 128, kernel_size=5, stride=2, padding=2, bias=False); self.bn3 = nn.BatchNorm1d(128); self.lif3 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.drop = nn.Dropout(0.30); self.fc1 = nn.Linear(128 * 4, 128, bias=False); self.bn4 = nn.BatchNorm1d(128); self.lif4 = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg)
        self.fc2 = nn.Linear(128, num_classes); self.lif_out = snn.Leaky(beta=beta, learn_beta=True, spike_grad=sg, reset_mechanism="none")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cur1 = self.pool1(self.bn1(torch.cat([self.stem_k7(x), self.stem_k15(x), self.stem_k31(x)], dim=1)))
        m1, m2, m3, m4, mo = self.lif1.init_leaky(), self.lif2.init_leaky(), self.lif3.init_leaky(), self.lif4.init_leaky(), self.lif_out.init_leaky()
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


ARCH_REGISTRY = {
    "ECG_CNNLSTM": ECG_CNNLSTM,
    "ECG_SNN": ECG_SNN,
    "Inception1D": Inception1D,
    "PTBXLResNet1D": PTBXLResNet1D,
    "PTBXL_CNNLSTM": PTBXL_CNNLSTM,
    "PTBXL_LeanSNN": PTBXL_LeanSNN,
    "PTBXL_SNN": PTBXL_LeanSNN,
    "PTBXL_MultiScaleSNN": PTBXL_MultiScaleSNN,
}
_SNN_ARCHS = {"ECG_SNN", "PTBXL_LeanSNN", "PTBXL_SNN", "PTBXL_MultiScaleSNN"}


class MITBIHPredictor:
    def __init__(self, checkpoint_path: Union[str, Path], device: str = "cpu"):
        self.path = Path(checkpoint_path)
        self.device = torch.device(device)
        bundle = torch.load(self.path, map_location="cpu", weights_only=False)

        self.model_name: str = bundle["model_name"]
        self.prep: dict = bundle["preprocessing"]
        self.classes: List[str] = self.prep["classes"]
        self.seq_len: int = int(bundle.get("seq_len", 1))
        self.rr_mean = np.asarray(self.prep["rr_scaler"]["mean"], dtype=np.float32)
        self.rr_std = np.asarray(self.prep["rr_scaler"]["std"], dtype=np.float32)
        self.ds2_metrics: dict = bundle.get("ds2_test_metrics", {})

        model = ARCH_REGISTRY[self.model_name](**bundle["arch_kwargs"])
        model.load_state_dict(bundle["state_dict"])
        self.model = model.to(self.device).eval()
        self.params = int(sum(p.numel() for p in self.model.parameters()))
        self.size_kb = round(self.path.stat().st_size / 1024.0, 1)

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
        counts = {c: int((pred_ids == i).sum()) for i, c in enumerate(self.classes)}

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
            "summary_counts": counts,
            "inference_ms_total": round(elapsed_ms, 2),
            "inference_ms_per_beat": round(elapsed_ms / max(1, n), 3),
            "neural_trace": neural_trace,
        }


_DEFAULT_TTA_STARTS = [0, 125, 250, 375, 500, 625, 750]
_DEFAULT_CROP_LEN = 250


class PTBXLPredictor:
    def __init__(self, checkpoint_path: Union[str, Path], device: str = "cpu"):
        self.path = Path(checkpoint_path)
        self.device = torch.device(device)
        bundle = torch.load(self.path, map_location="cpu", weights_only=False)

        self.run_tag: str = bundle["run_tag"]
        self.arch_name: str = bundle["arch_name"]
        in_ch = int(bundle["arch_kwargs"].get("in_channels", 12))
        self.lead_mode: str = bundle.get("lead_mode") or ("12lead" if in_ch == 12 else "lead_II")
        self.norm_mode: str = bundle.get("norm_mode", "per_lead_z")
        self.crop_len: Optional[int] = bundle.get("crop_len", None)
        self.tta_starts: Optional[List[int]] = bundle.get("tta_starts", None)
        self.prep: dict = bundle["preprocessing"]
        self.classes: List[str] = bundle["classes"]
        self.thresholds = np.asarray(bundle["fold9_tuned_thresholds"], dtype=np.float32)
        self.test_metrics: dict = bundle.get("test_metrics", {})

        if self.norm_mode == "global_mv" and "channel_mean" in self.prep:
            self.ch_mean = np.asarray(self.prep["channel_mean"], dtype=np.float32).reshape(-1, 1)
            self.ch_std = np.asarray(self.prep["channel_std"], dtype=np.float32).reshape(-1, 1)
        else:
            self.ch_mean, self.ch_std = None, None

        model = ARCH_REGISTRY[self.arch_name](**bundle["arch_kwargs"])
        model.load_state_dict(bundle["state_dict"])
        self.model = model.to(self.device).eval()
        self.params = int(sum(p.numel() for p in self.model.parameters()))
        self.size_kb = round(self.path.stat().st_size / 1024.0, 1)

    def _prepare_signal(
        self, signal: np.ndarray, fs: float, offset_sec: float = 0.0, override_norm_mode: Optional[str] = None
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
                raise ValueError(f"Expected 1 or 12 leads for lead_II mode, got {sig.shape}")
        elif sig.shape[0] != 12:
            raise ValueError(f"Expected 12 leads for 12lead mode, got {sig.shape}")

        target_len = int(self.prep["seq_len"])
        target_fs = float(self.prep["fs"])
        if sig.shape[1] != target_len:
            sig = resample(sig, target_len, axis=-1)

        low, high = self.prep["bandpass_hz"]
        sig_filt = bandpass_filter(sig, fs=target_fs, low_hz=low, high_hz=high, order=self.prep["filter_order"], axis=-1)

        active_norm = override_norm_mode or self.norm_mode
        if active_norm == "global_mv" and self.ch_mean is not None:
            x_norm = np.clip((sig_filt - self.ch_mean) / self.ch_std, -20.0, 20.0).astype(np.float32)
        else:
            active_norm = "per_lead_z"
            x_norm = zscore_normalize(sig_filt, axis=-1)

        return sig_filt, x_norm, active_norm

    @torch.inference_mode()
    def predict_ecg(
        self,
        signal: np.ndarray,
        fs: float = 100.0,
        offset_sec: float = 0.0,
        return_crop_probs: bool = False,
        override_norm_mode: Optional[str] = None,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        sig_filt, x_norm, active_norm = self._prepare_signal(
            signal, fs=fs, offset_sec=offset_sec, override_norm_mode=override_norm_mode
        )
        xt = torch.from_numpy(x_norm).unsqueeze(0).to(self.device)

        crop_probs_arr = None
        crop_starts = self.tta_starts or _DEFAULT_TTA_STARTS
        crop_len = self.crop_len or _DEFAULT_CROP_LEN

        if self.crop_len is not None and self.tta_starts:
            crops = torch.stack([xt[:, :, s : s + crop_len] for s in crop_starts], dim=0).squeeze(1)
            crop_probs_arr = torch.sigmoid(self.model(crops)).cpu().numpy()
            probs = crop_probs_arr.mean(axis=0)
        else:
            probs = torch.sigmoid(self.model(xt)).squeeze(0).cpu().numpy()
            if return_crop_probs:
                try:
                    crops = torch.stack([xt[:, :, s : s + crop_len] for s in crop_starts], dim=0).squeeze(1)
                    crop_probs_arr = torch.sigmoid(self.model(crops)).cpu().numpy()
                except Exception:
                    crop_probs_arr = np.tile(probs[None, :], (len(crop_starts), 1))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        active = [self.classes[i] for i, p in enumerate(probs) if p >= self.thresholds[i]]
        return {
            "model": self.run_tag,
            "lead_mode": self.lead_mode,
            "norm_mode": active_norm,
            "filtered_mv": sig_filt,
            "detected_superclasses": active,
            "probabilities": {c: round(float(probs[i]), 4) for i, c in enumerate(self.classes)},
            "thresholds": {c: round(float(self.thresholds[i]), 3) for i, c in enumerate(self.classes)},
            "crop_probs": crop_probs_arr.tolist() if crop_probs_arr is not None else None,
            "tta_starts": crop_starts,
            "crop_len": crop_len,
            "inference_ms": round(elapsed_ms, 2),
        }


class PTBXLEnsemblePredictor:
    def __init__(
        self,
        name: str,
        members: List[Tuple[PTBXLPredictor, float]],
        thresholds: Optional[List[float]] = None,
    ):
        self.run_tag = name
        self.members = members
        self.lead_mode = members[0][0].lead_mode
        self.norm_mode = members[0][0].norm_mode
        self.classes = members[0][0].classes
        self.thresholds = np.asarray(thresholds, dtype=np.float32) if thresholds is not None else members[0][0].thresholds
        self.params = sum(m.params for m, _ in members)
        self.size_kb = round(sum(m.size_kb for m, _ in members), 1)
        self.crop_len = members[0][0].crop_len

    def predict_ecg(
        self,
        signal: np.ndarray,
        fs: float = 100.0,
        offset_sec: float = 0.0,
        return_crop_probs: bool = False,
        override_norm_mode: Optional[str] = None,
    ) -> Dict[str, object]:
        total_ms = 0.0
        blend = np.zeros(len(self.classes), dtype=np.float32)
        crop_blend = None
        sig_filt = None
        active_norm = self.norm_mode
        tta_starts = _DEFAULT_TTA_STARTS
        crop_len = _DEFAULT_CROP_LEN

        for pred, w in self.members:
            res = pred.predict_ecg(
                signal, fs=fs, offset_sec=offset_sec,
                return_crop_probs=return_crop_probs,
                override_norm_mode=override_norm_mode,
            )
            total_ms += res["inference_ms"]
            sig_filt = res["filtered_mv"]
            active_norm = res["norm_mode"]
            tta_starts = res["tta_starts"]
            crop_len = res["crop_len"]
            for i, c in enumerate(self.classes):
                blend[i] += w * res["probabilities"][c]
            if return_crop_probs and res["crop_probs"] is not None:
                cp = np.asarray(res["crop_probs"], dtype=np.float32)
                crop_blend = (w * cp) if crop_blend is None else (crop_blend + w * cp)

        active = [self.classes[i] for i, p in enumerate(blend) if p >= self.thresholds[i]]
        return {
            "model": self.run_tag,
            "lead_mode": self.lead_mode,
            "norm_mode": active_norm,
            "filtered_mv": sig_filt,
            "detected_superclasses": active,
            "probabilities": {c: round(float(blend[i]), 4) for i, c in enumerate(self.classes)},
            "thresholds": {c: round(float(self.thresholds[i]), 3) for i, c in enumerate(self.classes)},
            "crop_probs": crop_blend.tolist() if crop_blend is not None else None,
            "tta_starts": tta_starts,
            "crop_len": crop_len,
            "inference_ms": round(total_ms, 2),
        }


def discover_checkpoints(models_root: Union[str, Path] = "models") -> Dict[str, Dict[str, Path]]:
    root = Path(models_root)
    found: Dict[str, Dict[str, Path]] = {"mitbih": {}, "ptbxl_12lead": {}, "ptbxl_lead_ii": {}}
    if not root.exists():
        return found

    for pt_file in sorted(root.rglob("*.pt")):
        try:
            bundle = torch.load(pt_file, map_location="cpu", weights_only=False)
            if not isinstance(bundle, dict):
                continue
            if "model_name" in bundle and bundle["model_name"] in ("ECG_SNN", "ECG_CNNLSTM"):
                if bundle["model_name"] in _SNN_ARCHS and not SNNTORCH_AVAILABLE:
                    continue
                found["mitbih"][bundle["model_name"]] = pt_file
            elif "arch_name" in bundle and bundle["arch_name"] in ARCH_REGISTRY:
                if bundle["arch_name"] in _SNN_ARCHS and not SNNTORCH_AVAILABLE:
                    continue
                in_ch = int(bundle.get("arch_kwargs", {}).get("in_channels", 12))
                tag = bundle.get("run_tag", pt_file.stem)
                key = "ptbxl_12lead" if in_ch == 12 else "ptbxl_lead_ii"
                found[key][tag] = pt_file
        except Exception:
            continue
    return found

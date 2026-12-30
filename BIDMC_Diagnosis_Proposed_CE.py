# -*- coding: utf-8 -*-
r"""BIDMC_Diagnosis_Proposed_CE: why the proposed model (Proposed_Model_fv, condition A, seed 0) is worse than the Deep
Corr-Encoder (261107_DeepCorrencoder_PaperVersion_v1) on BIDMC - a diagnosis of the stored test outputs of both models
on every BIDMC subject (the issue subject 27 left out), scored as in Comparison_fv2 / Comparison_Final. One file
(press F5 once); nothing is trained and no model is run.

Windows (as Comparison_fv2): the reference of RespDiff's evaluation (raw impedance, missing samples interpolated,
30 Hz, 1 Hz low-pass, [0, 1] per 5 s segment); every model output joined in time at 30 Hz (Proposed: its 10 s
windows at 64 Hz, polyphase to 30 Hz; Deep Corr-Encoder: its fused output of 9.6 s windows moved by 1 s); 60 s
windows moved by 20 s inside the part both models cover, the reference measurable; breathing rate = largest FFT
component x 60 (respiratory_rate of RespDiff) of the output (1 Hz low-pass) and of the reference; AE = |difference|.
Measures of every window and model
  Correct (AE <= 1 breath/min) / Wrong (AE >= 2).
  Amplitude: SD of the raw joined output in the window; Relative_Amplitude = Amplitude / median Amplitude of that
    model over every BIDMC window (1 = its usual size; the two models have different output ranges).
  Peak_Share: share of the output power between 0.05 and 1 Hz (1 Hz low-passed output) in the largest FFT bin and
    its two neighbours (how much one frequency dominates the output).
  PCC: Pearson r of the output (1 Hz low-pass) and the reference in the window (no alignment).
  PPG_Baseline_r: Pearson r of the PPG baseline (raw PPG at 30 Hz, band-pass 0.1-0.5 Hz) and the reference in the
    window: the respiratory information of the input (the same for both models).
  Proposed only - Seam_Ratio: median jump of the output at the joins of its 10 s windows (at 64 Hz) inside the 60 s
    window / median step between neighbouring samples inside its windows.
Groups: GAP_SUBJECTS (the 8 subjects with the largest MAE difference Proposed - Deep Corr-Encoder in Comparison_fv2:
  25, 21, 45, 40, 30, 53, 43, 02) and the other subjects.
Tests: per model, Relative_Amplitude of correct vs wrong windows (Mann-Whitney U, two-sided).
Outputs (OUTPUT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\BIDMC_Diagnosis_Proposed_CE)
  BIDMC_Diagnosis_Proposed_CE.xlsx and CSV\: Windows, Subjects, Groups, Amplitude_Test, Skipped, Settings
  Figures\Amplitude.png: Relative_Amplitude of correct and wrong windows, both models (box plots)
  Figures\Waveform_{subject}.png: for every gap subject, the 60 s window with the largest Proposed error: the
    reference, the Proposed output, the Deep Corr-Encoder output and the PPG baseline (each z-scored)
The data and scoring code below is copied unchanged from 261228_ICML_Comparison_v6.py (technical limits) and
261126_RespDiff_Official_AllDatasets_Epoch100.py (evaluation functions); the readers of the stored outputs are those
of Comparison_Final.
"""
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from scipy.signal import butter, filtfilt, resample, resample_poly
from scipy.stats import mannwhitneyu

# ===========================================================================
# Settings of this code
# ===========================================================================
NAME = "BIDMC_Diagnosis_Proposed_CE"
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
OUTPUT_ROOT = WORKSPACE / NAME
PROPOSED_BIDMC = WORKSPACE / "Proposed_Model_fv" / "A_as_recorded" / "seed0" / "BIDMC"
CORRENCODER_BIDMC = WORKSPACE / "261107_DeepCorrencoder_PaperVersion_v1" / "BIDMC"
BIDMC_MAT = (r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\bidmc-ppg-and-respiration-dataset-1.0.0"
             r"\bidmc-ppg-and-respiration-dataset-1.0.0\bidmc_data.mat")
ISSUE_SUBJECTS = ("27",)
GAP_SUBJECTS = ("25", "21", "45", "40", "30", "53", "43", "02")  # from Comparison_fv2 (largest Proposed - CE MAE)
BIDMC_FS = 125.0
CORRECT_AE, WRONG_AE = 1.0, 2.0  # breaths/min

# ===========================================================================
# Code copied unchanged from the two codes (see the docstring)
# ===========================================================================
# --- copied unchanged from 261228_ICML_Comparison_v6.py ---
TARGET_FS = 64  # model and analysis sampling rate (Hz)
TECHNICAL_MIN_FINITE_RATIO = 0.50
TECHNICAL_MAX_FLAT_FRACTION = 0.995
TECHNICAL_MAX_SATURATION_FRACTION = 0.80


def sanitize_signal(signal: np.ndarray) -> Tuple[np.ndarray, int]:
    arr = np.asarray(signal, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr, 0
    finite = np.isfinite(arr)
    replaced = int((~finite).sum())
    if not finite.any():
        return np.zeros_like(arr), replaced
    if replaced:
        arr = arr.copy()
        arr[~finite] = float(np.median(arr[finite]))
    return arr, replaced


def flat_fraction(signal: np.ndarray) -> float:
    arr, _ = sanitize_signal(signal)
    if len(arr) < 2:
        return 1.0
    robust_range = float(np.percentile(arr, 95) - np.percentile(arr, 5))
    tolerance = max(1e-12, robust_range * 1e-4)
    return float(np.mean(np.abs(np.diff(arr)) <= tolerance))


def saturation_fraction(signal: np.ndarray) -> float:
    arr, _ = sanitize_signal(signal)
    if len(arr) < 2:
        return 1.0
    low = float(np.min(arr))
    high = float(np.max(arr))
    span = max(1e-12, high - low)
    tolerance = span * 1e-6
    saturated = (np.abs(arr - low) <= tolerance) | (
        np.abs(arr - high) <= tolerance
    )
    return float(np.mean(saturated))


# --- copied unchanged from 261126_RespDiff_Official_AllDatasets_Epoch100.py ---
FS = 30
SEGMENT_SEC = 5
SEGMENT_LEN = FS * SEGMENT_SEC
LOWPASS_HZ = 1.0
LOWPASS_ORDER = 8
LOWPASS_B, LOWPASS_A = butter(LOWPASS_ORDER, LOWPASS_HZ / (0.5 * FS), btype="low", analog=False)
RR_WINDOW = 60 * FS
RR_HOP = 20 * FS


def fill_missing(signal: np.ndarray) -> Tuple[np.ndarray, int]:
    """Linear interpolation of missing samples (NaN); returns the count."""
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    missing = ~np.isfinite(signal)
    count = int(missing.sum())
    if count and count < signal.size:
        index = np.arange(signal.size)
        signal = signal.copy()
        signal[missing] = np.interp(index[missing], index[~missing], signal[~missing])
    return signal, count


def respiratory_rate(signal: np.ndarray, sampling_rate: float = FS) -> float:
    """Largest positive-frequency FFT component x 60 (breaths/min)."""
    magnitude = np.abs(np.fft.fft(signal))
    freq = np.fft.fftfreq(len(signal), d=1 / sampling_rate)
    positive = freq > 0
    return float(freq[positive][np.argmax(magnitude[positive])] * 60)
# ===========================================================================
# BIDMC_Diagnosis_Proposed_CE
# ===========================================================================
PROPOSED, CORRENCODER = "Proposed", "Deep Corr-Encoder"
MODELS = (PROPOSED, CORRENCODER)
COLORS = {PROPOSED: "#e45756", CORRENCODER: "#4c78a8"}
FONT = ["Arial", "DejaVu Sans"]
PROPOSED_FS, PROPOSED_WINDOW = int(TARGET_FS), int(10 * TARGET_FS)
EVAL_WINDOW, EVAL_HOP = int(RR_WINDOW), int(RR_HOP)  # 60 s and 20 s at 30 Hz (RespDiff)
BASELINE_B, BASELINE_A = butter(3, [0.1 / (0.5 * FS), 0.5 / (0.5 * FS)], btype="band")
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else HERE / f"{NAME}.py"


@dataclass
class Recording:
    index: int
    name: str
    ppg: np.ndarray
    resp: np.ndarray
    ppg_fs: float
    resp_fs: float


def read_bidmc() -> Dict[str, Recording]:
    """Every BIDMC recording (PPG and impedance), as Comparison_Final reads them."""
    mat = sio.loadmat(BIDMC_MAT)
    out = {}
    for index, record in enumerate(mat["data"][0]):
        subject = f"{index + 1:02d}"
        ppg = np.asarray(record["ppg"][0, 0]["v"]).squeeze()
        resp = np.asarray(record["ref"][0, 0]["resp_sig"][0, 0]["imp"][0, 0]["v"]).squeeze()
        out[subject] = Recording(0, subject, ppg, resp, BIDMC_FS, BIDMC_FS)
    return out


def scale_per_segment(signal: np.ndarray) -> np.ndarray:
    """RespDiff's per-segment scaling of the reference ([0, 1] per 5 s segment; whole segments only)."""
    count = len(signal) // int(SEGMENT_LEN)
    seg = np.asarray(signal[:count * int(SEGMENT_LEN)], dtype=np.float64).reshape(count, int(SEGMENT_LEN))
    low = seg.min(axis=1, keepdims=True)
    span = seg.max(axis=1, keepdims=True) - low
    return ((seg - low) / np.where(span > 0, span, 1.0)).reshape(-1)


def reference_of(rec: Recording) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The reference of RespDiff's evaluation: missing samples interpolated, 30 Hz, the common length of PPG and
    reference, 1 Hz low-pass, [0, 1] per 5 s segment. Returns it, the low-passed reference before the scaling, the
    resampled reference before the filter and whether each 30 Hz sample was present in the raw reference."""
    raw = np.asarray(rec.resp, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw)
    resp, _ = fill_missing(raw)
    ppg_len = int(np.asarray(rec.ppg).reshape(-1).shape[0] * (FS / rec.ppg_fs))
    resp = resample(resp, int(resp.shape[0] * (FS / rec.resp_fs)))
    length = min(ppg_len, len(resp))
    resp = resp[:length]
    present = finite[np.minimum((np.arange(length) * rec.resp_fs / FS).astype(int), len(finite) - 1)]
    low = filtfilt(LOWPASS_B, LOWPASS_A, resp)
    return scale_per_segment(low), low, resp, present


def to_30hz(signal: np.ndarray, fs: int) -> np.ndarray:
    divisor = math.gcd(int(FS), int(fs))
    return resample_poly(np.asarray(signal, dtype=np.float64), int(FS) // divisor, int(fs) // divisor)


def joined(windows: np.ndarray, starts: np.ndarray, width: int, what: str) -> np.ndarray:
    """Windows that follow each other from the start of the recording, joined (an error otherwise)."""
    if not np.array_equal(np.asarray(starts), np.arange(len(starts)) * width):
        raise ValueError(f"{what}: the windows do not follow each other from the start of the recording")
    return np.asarray(windows, dtype=np.float64).reshape(-1)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    if m < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def measurable(raw: np.ndarray, present: np.ndarray, start: int) -> bool:
    """The reference of the window can be measured (the technical limits of 261228_ICML_Comparison_v6)."""
    part = raw[start:start + EVAL_WINDOW]
    return bool(present[start:start + EVAL_WINDOW].mean() >= TECHNICAL_MIN_FINITE_RATIO and np.std(part) > 1e-8
                and flat_fraction(part) <= TECHNICAL_MAX_FLAT_FRACTION
                and saturation_fraction(part) <= TECHNICAL_MAX_SATURATION_FRACTION)


def proposed_windows(subject: str) -> np.ndarray:
    """The stored 10 s output windows (64 Hz) of the held-out subject, in time order (BIDMC: one recording)."""
    path = PROPOSED_BIDMC / "Predictions" / f"{subject}_test_outputs.npz"
    with np.load(path, allow_pickle=False) as d:
        predictions = np.asarray(d["predictions"], dtype=np.float64)
        starts = np.asarray(d["window_starts"])
    order = np.argsort(starts)
    joined(predictions[order], starts[order], PROPOSED_WINDOW, path.name)  # checks that they follow each other
    return predictions[order].reshape(len(order), -1)


def correncoder_output(subject: str) -> np.ndarray:
    """The stored fused 30 Hz output of the held-out subject (BIDMC: one recording)."""
    path = CORRENCODER_BIDMC / "Predictions" / f"{subject}_outputs.npz"
    with np.load(path, allow_pickle=False) as d:
        return np.asarray(d["recording0_output"], dtype=np.float64)


def ppg_baseline(rec: Recording) -> np.ndarray:
    """The PPG baseline: raw PPG, missing samples interpolated, 30 Hz (polyphase), band-pass 0.1-0.5 Hz."""
    ppg, _ = fill_missing(np.asarray(rec.ppg, dtype=np.float64).reshape(-1))
    return filtfilt(BASELINE_B, BASELINE_A, to_30hz(ppg, int(rec.ppg_fs)))


def peak_share(signal: np.ndarray) -> float:
    """Share of the power between 0.05 and 1 Hz in the largest FFT bin and its two neighbours."""
    power = np.abs(np.fft.rfft(signal - np.mean(signal))) ** 2
    freq = np.fft.rfftfreq(len(signal), d=1 / FS)
    band = np.flatnonzero((freq >= 0.05) & (freq <= 1.0))
    if not len(band) or power[band].sum() <= 0:
        return float("nan")
    top = band[np.argmax(power[band])]
    return float(power[max(top - 1, band[0]):min(top + 2, band[-1] + 1)].sum() / power[band].sum())


def seam_ratio(windows: np.ndarray, start_sec: float, end_sec: float) -> float:
    """Median jump at the joins of the Proposed 10 s windows inside [start_sec, end_sec) / median step between
    neighbouring samples inside those windows."""
    first, last = int(math.floor(start_sec / 10.0)), int(math.ceil(end_sec / 10.0))
    inside = windows[first:min(last, len(windows))]
    if len(inside) < 2:
        return float("nan")
    jumps = np.abs(inside[1:, 0] - inside[:-1, -1])
    steps = np.median(np.abs(np.diff(inside, axis=1)))
    return float(np.median(jumps) / steps) if steps > 0 else float("nan")


def analyze(subject: str, rec: Recording) -> Tuple[List[dict], dict]:
    """Every scored window of one subject for both models, and the signals for the waveform figure."""
    ref, _, raw, present = reference_of(rec)
    windows = proposed_windows(subject)
    outputs = {PROPOSED: to_30hz(windows.reshape(-1), PROPOSED_FS), CORRENCODER: correncoder_output(subject)}
    base = ppg_baseline(rec)
    length = min([len(ref), len(base)] + [len(o) for o in outputs.values()])
    filtered = {m: filtfilt(LOWPASS_B, LOWPASS_A, o)[:length] for m, o in outputs.items()}
    rows = []
    for start in range(0, length - EVAL_WINDOW + 1, EVAL_HOP):
        end = start + EVAL_WINDOW
        if not measurable(raw, present, start):
            continue
        rr_ref = respiratory_rate(ref[start:end])
        base_r = pearson(base[start:end], ref[start:end])
        for model in MODELS:
            rr = respiratory_rate(filtered[model][start:end])
            rows.append({"Subject": subject, "Group": "gap" if subject in GAP_SUBJECTS else "other", "Model": model,
                         "Start_Sec": start / FS, "RR_Reference": rr_ref, "RR_Output": rr, "AE": abs(rr - rr_ref),
                         "Amplitude": float(np.std(outputs[model][start:end])),
                         "Peak_Share": peak_share(filtered[model][start:end]),
                         "PCC": pearson(filtered[model][start:end], ref[start:end]), "PPG_Baseline_r": base_r,
                         "Seam_Ratio": seam_ratio(windows, start / FS, end / FS) if model == PROPOSED
                         else float("nan")})
    signals = {"reference": ref[:length], "baseline": base[:length], **{m: filtered[m] for m in MODELS},
               "length": length}
    return rows, signals


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def subject_table(windows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (subject, model), part in windows.groupby(["Subject", "Model"]):
        correct, wrong = part[part["AE"] <= CORRECT_AE], part[part["AE"] >= WRONG_AE]
        rows.append({"Subject": subject, "Group": part["Group"].iloc[0], "Model": model, "Windows": len(part),
                     "MAE": part["AE"].mean(), "Wrong_Windows": len(wrong),
                     "Relative_Amplitude_Median": part["Relative_Amplitude"].median(),
                     "Relative_Amplitude_Correct": correct["Relative_Amplitude"].median() if len(correct) else np.nan,
                     "Relative_Amplitude_Wrong": wrong["Relative_Amplitude"].median() if len(wrong) else np.nan,
                     "Peak_Share_Median": part["Peak_Share"].median(), "PCC_Mean": part["PCC"].mean(),
                     "PPG_Baseline_abs_r_Median": part["PPG_Baseline_r"].abs().median(),
                     "Seam_Ratio_Median": part["Seam_Ratio"].median()})
    return pd.DataFrame(rows)


def group_table(windows: pd.DataFrame, subjects: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (group, model), part in windows.groupby(["Group", "Model"]):
        sub = subjects[(subjects["Group"] == group) & (subjects["Model"] == model)]
        correct, wrong = part[part["AE"] <= CORRECT_AE], part[part["AE"] >= WRONG_AE]
        rows.append({"Group": group, "Model": model, "Subjects": len(sub), "Windows": len(part),
                     "MAE_Mean_of_Subjects": sub["MAE"].mean(), "Share_Wrong_Windows": len(wrong) / len(part),
                     "Relative_Amplitude_Correct": correct["Relative_Amplitude"].median(),
                     "Relative_Amplitude_Wrong": wrong["Relative_Amplitude"].median(),
                     "Peak_Share_Correct": correct["Peak_Share"].median(),
                     "Peak_Share_Wrong": wrong["Peak_Share"].median(),
                     "PCC_Mean": part["PCC"].mean(), "PPG_Baseline_abs_r_Median": part["PPG_Baseline_r"].abs().median(),
                     "Seam_Ratio_Median": part["Seam_Ratio"].median()})
    return pd.DataFrame(rows)


def amplitude_test(windows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        part = windows[windows["Model"] == model]
        correct = part.loc[part["AE"] <= CORRECT_AE, "Relative_Amplitude"].to_numpy()
        wrong = part.loc[part["AE"] >= WRONG_AE, "Relative_Amplitude"].to_numpy()
        p = float(mannwhitneyu(correct, wrong).pvalue) if len(correct) and len(wrong) else float("nan")
        rows.append({"Model": model, "Correct_Windows": len(correct), "Wrong_Windows": len(wrong),
                     "Median_Correct": float(np.median(correct)) if len(correct) else np.nan,
                     "Median_Wrong": float(np.median(wrong)) if len(wrong) else np.nan,
                     "Wrong_over_Correct": (float(np.median(wrong) / np.median(correct))
                                            if len(correct) and len(wrong) else np.nan),
                     "Mann_Whitney_P": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def style(ax) -> None:
    ax.grid(axis="y", color="#eeeeee", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#a0a0a0")
    ax.tick_params(labelsize=8, colors="#333333", length=2)


def amplitude_figure(windows: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(6.0, 4.0))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    data, positions, colors, labels = [], [], [], []
    for k, model in enumerate(MODELS):
        part = windows[windows["Model"] == model]
        for j, (label, mask) in enumerate((("Correct", part["AE"] <= CORRECT_AE), ("Wrong", part["AE"] >= WRONG_AE))):
            data.append(part.loc[mask, "Relative_Amplitude"].to_numpy())
            positions.append(k * 3 + j)
            colors.append(COLORS[model])
            labels.append(f"{label}\n(n = {int(mask.sum())})")
    box = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True, showfliers=True,
                     medianprops={"color": "#191919", "linewidth": 1.4},
                     flierprops={"marker": "o", "markersize": 3, "alpha": 0.6})
    for k, (patch, color) in enumerate(zip(box["boxes"], colors)):
        patch.set_facecolor(color)
        patch.set_edgecolor("#333333")
        if k % 2:
            patch.set_hatch("//")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=8, fontfamily=FONT)
    ax.set_xlabel(f"Correct: AE <= {CORRECT_AE:g}; wrong: AE >= {WRONG_AE:g} breaths/min", fontsize=8,
                  fontfamily=FONT)
    ax.axhline(1.0, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Output amplitude (relative to the model's median)", fontsize=9, fontfamily=FONT)
    ax.set_title("BIDMC: output amplitude, correct vs wrong windows", fontsize=10,
                 fontweight="bold", fontfamily=FONT, loc="left")
    style(ax)
    ax.legend(handles=[Patch(facecolor=COLORS[m], edgecolor="#333333", label=m) for m in MODELS],
              loc="upper left", frameon=False, prop={"size": 9, "family": FONT})
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.2, top=0.9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")


def waveform_figure(subject: str, windows: pd.DataFrame, signals: dict, path: Path) -> None:
    part = windows[(windows["Subject"] == subject) & (windows["Model"] == PROPOSED)]
    if part.empty:
        return
    row = part.loc[part["AE"].idxmax()]
    start = int(round(row["Start_Sec"] * FS))
    end = start + EVAL_WINDOW
    ce_row = windows[(windows["Subject"] == subject) & (windows["Model"] == CORRENCODER)
                     & (windows["Start_Sec"] == row["Start_Sec"])].iloc[0]
    t = np.arange(start, end) / FS
    panels = (("Reference (impedance)", signals["reference"], "#191919", f"{row['RR_Reference']:g} breaths/min"),
              ("PPG baseline (0.1-0.5 Hz)", signals["baseline"], "#888888", f"r with reference "
                                                                            f"{row['PPG_Baseline_r']:.2f}"),
              (CORRENCODER, signals[CORRENCODER], COLORS[CORRENCODER], f"{ce_row['RR_Output']:g} breaths/min"),
              (PROPOSED, signals[PROPOSED], COLORS[PROPOSED], f"{row['RR_Output']:g} breaths/min"))
    fig = Figure(figsize=(9.0, 6.0))
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(panels), 1, sharex=True)
    for ax, (label, signal, color, note) in zip(axes, panels):
        seg = signal[start:end]
        z = (seg - np.mean(seg)) / (np.std(seg) if np.std(seg) > 0 else 1.0)
        ax.plot(t, z, color=color, linewidth=1.0)
        ax.set_ylabel(label, fontsize=8, fontfamily=FONT, rotation=0, ha="right", va="center")
        ax.text(1.0, 1.02, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontfamily=FONT)
        ax.set_yticks([])
        style(ax)
    for edge in np.arange(math.ceil(start / FS / 10.0) * 10.0, end / FS, 10.0):  # joins of the Proposed windows
        axes[-1].axvline(edge, color="#e45756", linewidth=0.6, linestyle=":")
    axes[-1].set_xlabel("Time (s); dotted lines: joins of the Proposed 10 s windows", fontsize=8, fontfamily=FONT)
    fig.suptitle(f"BIDMC subject {subject}, {start / FS:g}-{end / FS:g} s (largest Proposed error)", fontsize=10,
                 fontweight="bold", fontfamily=FONT, x=0.01, ha="left")
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.09, top=0.9, hspace=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def main() -> None:
    out = OUTPUT_ROOT
    out.mkdir(parents=True, exist_ok=True)
    print(f"{NAME}: Proposed {PROPOSED_BIDMC}, Deep Corr-Encoder {CORRENCODER_BIDMC}; results under {out}", flush=True)
    recordings = read_bidmc()
    rows: List[dict] = []
    skipped: List[dict] = []
    signals: Dict[str, dict] = {}
    for subject in sorted(recordings):
        if subject in ISSUE_SUBJECTS:
            skipped.append({"Subject": subject, "Reason": "issue subject"})
            continue
        try:
            subject_rows, subject_signals = analyze(subject, recordings[subject])
        except Exception as exc:
            skipped.append({"Subject": subject, "Reason": f"{type(exc).__name__}: {exc}"})
            continue
        rows += subject_rows
        if subject in GAP_SUBJECTS:
            signals[subject] = subject_signals
    windows = pd.DataFrame(rows)
    if windows.empty:
        raise SystemExit("No outputs found; check PROPOSED_BIDMC, CORRENCODER_BIDMC and BIDMC_MAT.")
    windows["Relative_Amplitude"] = windows["Amplitude"] / windows.groupby("Model")["Amplitude"].transform("median")
    windows["Outcome"] = np.where(windows["AE"] <= CORRECT_AE, "correct",
                                  np.where(windows["AE"] >= WRONG_AE, "wrong", "between"))
    subjects = subject_table(windows)
    sheets = {"Windows": windows, "Subjects": subjects, "Groups": group_table(windows, subjects),
              "Amplitude_Test": amplitude_test(windows),
              "Skipped": pd.DataFrame(skipped, columns=["Subject", "Reason"]),
              "Settings": pd.DataFrame([
                  ("Code", THIS_FILE.name), ("Proposed", str(PROPOSED_BIDMC)),
                  ("Deep Corr-Encoder", str(CORRENCODER_BIDMC)),
                  ("BIDMC", BIDMC_MAT), ("Issue subjects", ", ".join(ISSUE_SUBJECTS)),
                  ("Gap subjects", ", ".join(GAP_SUBJECTS)),
                  ("Windows", "60 s moved by 20 s (Comparison_fv2), reference measurable"),
                  ("Correct / wrong", f"AE <= {CORRECT_AE:g} / AE >= {WRONG_AE:g} breaths/min"),
                  ("Finished", time.strftime("%Y-%m-%d %H:%M:%S")), ("Python", platform.python_version())],
                  columns=["Setting", "Value"])}
    csv_dir = out / "CSV"
    csv_dir.mkdir(exist_ok=True)
    for name, frame in sheets.items():
        frame.to_csv(csv_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(out / f"{NAME}.xlsx") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name[:31], index=False)
    except Exception as exc:  # the CSV files are written
        print(f"Workbook not written ({type(exc).__name__}: {exc}); see {csv_dir}", flush=True)
    amplitude_figure(windows, out / "Figures" / "Amplitude.png")
    for subject, subject_signals in signals.items():
        waveform_figure(subject, windows, subject_signals, out / "Figures" / f"Waveform_{subject}.png")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\n" + sheets["Groups"].round(3).to_string(index=False))
        print("\n" + sheets["Amplitude_Test"].round(4).to_string(index=False))
    print(f"\n{len(subjects) // len(MODELS)} subjects; skipped {len(skipped)}; results under {out}", flush=True)


if __name__ == "__main__":
    main()

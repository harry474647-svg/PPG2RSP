# -*- coding: utf-8 -*-
r"""Comparison_fv2_fv3: Comparison_fv2 and Comparison_fv3 in one run - the three models (the proposed model,
Proposed_Model_fv: condition A, seed 0; the Deep Corr-Encoder of Davies & Mandic 2023,
261107_DeepCorrencoder_PaperVersion_v1; RespDiff, 261124_RespDiff_Official_AllDatasets_v2, its 400-epoch folds,
19_KSM of STEAM2 from its rerun) read once and scored twice, every model by one reference and one procedure in each:
  fv2: the evaluation of RespDiff (as Comparison_fv2), results in <OUTPUT_ROOT>\fv2
  fv3: the evaluation of 261107 (as Comparison_fv3), results in <OUTPUT_ROOT>\fv3
and a bar graph per measure (MAE, PCC) in <OUTPUT_ROOT>\fv2\Figures and <OUTPUT_ROOT>\fv3\Figures. One file (press
F5 once); nothing is trained.

Subjects
  every subject of the three datasets except the issue subjects (ISSUE_SUBJECTS below: BIDMC 27, CapnoBase 0115,
  STEAM2 12_YJJ, 22_LMS, 26_CKK), which are left out of every result; the statistics use the subjects every compared
  model has.
Model outputs (both scorings)
  every output of the held-out subject joined in time per recording at 30 Hz (Proposed: 10 s windows at 64 Hz,
  polyphase to 30 Hz; Deep Corr-Encoder: its fused output of 9.6 s windows moved by 1 s, already at 30 Hz; RespDiff:
  its 5 s segments).
fv2 - the evaluation of RespDiff (Comparison_fv2)
  reference: the recorded respiratory signal (CapnoBase CO2, BIDMC impedance, STEAM2 belt) of every recording
  (STEAM2: piece), read from the raw files, missing samples interpolated linearly, resampled to 30 Hz, low-pass
  filtered (Butterworth order 8, 1 Hz, filtfilt) and min-max scaled to [0, 1] per 5 s segment (RespDiff's stored
  reference is checked to be the same, Data_Check); outputs low-pass filtered (1 Hz, as the reference).
  60 s windows moved by 20 s inside the part of the recording every model covers, the reference measurable (>= 50%
  of its raw samples, not flat, not saturated); breathing rate = largest positive-frequency FFT component x 60
  (respiratory_rate of RespDiff) of the output and of the reference; AE = |difference| (breaths/min); per subject
  MAE = mean AE. PCC = Pearson r of the output and the reference in each window, after one alignment per recording
  and model: the sign and the time lag (|lag| <= PCC_MAX_LAG_SEC) that give the largest |r| over the whole recording;
  per subject the mean over its windows.
fv3 - the evaluation of 261107 (Comparison_fv3; evaluate_recording of 261107, unchanged)
  reference: the recorded respiratory signal, missing samples interpolated linearly, resampled to 30 Hz (polyphase),
  cut to the common length of PPG and reference (make_recording of 261107); 9.6 s windows moved by 1 s, each min-max
  scaled to [0, 1] (scale of 261107), the windows of every evaluation window averaged (fuse of 261107). CapnoBase:
  the reference rate is the FFT rate of the CO2 reference, as for BIDMC and STEAM2 (not the manual rate of the
  dataset that 261107 uses). Outputs: no filter; cut into the same 9.6 s windows moved by 1 s and averaged again by
  evaluate_recording (the output itself; the Deep Corr-Encoder output is its fused output over the whole recording,
  261107's own scoring averaged only the windows inside each evaluation window, so its numbers there can differ
  slightly near the window edges).
  evaluation windows of 60.6 s (52 consecutive 9.6 s windows moved by 1 s), one after the other from the start of
  the recording (every 52 s), inside the part of the recording every model covers; no window left out. Breathing
  rate = frequency of the largest FFT power (mean removed, zero-padded to 16384 points) x 60 (fft_rate of 261107);
  AE = |difference|; per subject MAE = mean AE. PCC = Pearson r of the output and the reference in each window, no
  sign or lag alignment; per subject the mean over its windows.
Comparisons (each scoring)
  Proposed (A seed 0), Deep Corr-Encoder, RespDiff: Friedman test, then Wilcoxon signed-rank tests of every pair with
  Bonferroni correction (x 3), on the subjects every model has (the summary uses the same subjects); MAE, PCC,
  training time per fold, inference time per minute.
Bar graphs (each scoring: Figures\MAE.png, Figures\PCC.png)
  one panel per dataset (FIGURE_PANELS: A) In-House = STEAM2, B) BIDMC, C) CapnoBase, D) All datasets), bars Deep
  Corr-Encoder, RespDiff, Proposed with mean ± SD over the subjects of the Summary (bar, error bar and label), a
  bracket with * (p < 0.05) or ** (p < 0.01) over every pair that differs after the Bonferroni correction
  (Posthoc); legend Proposed, Deep Corr-Encoder, RespDiff.
Efficiency (both scorings, as Comparison_fv2)
  parameters; FLOPs (2 per multiply-add): forward per input window, inference per minute of PPG (Deep Corr-Encoder: 60
  windows of 9.6 s per minute, its 1 s shift; RespDiff: its PPG encoders once and its noise network 50 steps x 100
  samples per 5 s segment); training time per fold as recorded by the runs (Proposed Fold_Results; Deep Corr-Encoder
  Fold_Results summary Training_Seconds; RespDiff Fold_Results); inference time per minute of PPG (only with TIMING =
  True): Proposed and Deep Corr-Encoder timed here with the stored fold models on the subject's number of windows
  (batches 48 and 512 as their runs, outputs back to the CPU; 1 warm-up, median of 3); RespDiff: the sampling time
  its run recorded.
Checks (Data_Check)
  Proposed windows start at 0 without gaps. fv2: the stored reference of Proposed and the stored recording of Deep
  Corr-Encoder correlate with the reference at lag 0; RespDiff's stored reference equals the reference; the lag and
  sign of every model's alignment (Alignment). fv3: the stored reference of every model correlates with the 30 Hz
  reference at lag 0 (the same time axis).
Outputs (OUTPUT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\Comparison_fv2_fv3)
  fv2\Comparison_fv2.xlsx and fv2\CSV\: Summary, Friedman, Posthoc; Subjects, Windows, Alignment, Efficiency,
  Data_Check, Skipped, Settings; fv2\Figures\MAE.png, PCC.png
  fv3\Comparison_fv3.xlsx and fv3\CSV\: the same sheets without Alignment; fv3\Figures\MAE.png, PCC.png
The network, data and scoring code below is copied unchanged from 261228_ICML_Comparison_v6.py (data readers, proposed
network, FLOP counter), 261107_DeepCorrencoder_PaperVersion_v1.py (Deep Corr-Encoder network, its 30 Hz recordings,
windows and evaluation; its fill_missing, the same as RespDiff's, serves both scorings) and
261126_RespDiff_Official_AllDatasets_Epoch100.py (RespDiff network, evaluation functions).
"""
import csv
import itertools
import json
import math
import platform
import re
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from scipy.signal import butter, filtfilt, resample, resample_poly
from scipy.stats import friedmanchisquare, wilcoxon

# ===========================================================================
# Settings of this code
# ===========================================================================
NAME = "Comparison_fv2_fv3"
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
OUTPUT_ROOT = WORKSPACE / NAME
PROPOSED_ROOT = WORKSPACE / "Proposed_Model_fv"
CORRENCODER_ROOT = WORKSPACE / "261107_DeepCorrencoder_PaperVersion_v1"
CORRENCODER_EPOCHS = 80  # the paper
RESPDIFF_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2" / "respdiff_fft"
RESPDIFF_EPOCHS = 400
CAPNOBASE_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Opendata\Capnobase\data\csv"
BIDMC_MAT = (r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\bidmc-ppg-and-respiration-dataset-1.0.0"
             r"\bidmc-ppg-and-respiration-dataset-1.0.0\bidmc_data.mat")
STEAM2_PPG_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\PPG\2back_raw_v2"
STEAM2_RSP_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\RSP\2back_raw_v2"
ISSUE_SUBJECTS = {"BIDMC": ("27",), "CapnoBase": ("0115",), "STEAM2": ("12_YJJ", "22_LMS", "26_CKK")}
PCC_MAX_LAG_SEC = 3.0  # fv2: largest time lag of the PCC alignment (0: sign only)
TIMING = False  # True: inference times of Proposed and Deep Corr-Encoder timed here (GPU free of training)
TIMING_REPEATS = 3
# bar graphs: the panels (Summary group -> panel title, in this order: A), B), ...) and the measures
FIGURE_PANELS = {"STEAM2": "In-House", "BIDMC": "BIDMC", "CapnoBase": "CapnoBase", "All datasets": "All datasets"}
FIGURE_MEASURES = {"MAE": "MAE (breaths/min)", "PCC": "PCC"}  # column -> y-axis label

# ===========================================================================
# Code copied unchanged from the three codes (see the docstring)
# ===========================================================================
# --- copied unchanged from 261228_ICML_Comparison_v6.py ---
TARGET_FS = 64  # model and analysis sampling rate (Hz)
WEIGHT_DECAY_261007 = 5e-5
FIXED_WEIGHT_DECAY = WEIGHT_DECAY_261007
STEM_FUSION_MODES = ("conv1x1", "none")
TECHNICAL_MIN_FINITE_RATIO = 0.50
TECHNICAL_MAX_FLAT_FRACTION = 0.995
TECHNICAL_MAX_SATURATION_FRACTION = 0.80
MODEL_CONFIG = {
    # Stem kernels 32 / 64 / 128 samples = 0.5 / 1 / 2 s at 64 Hz, 8 filters each.
    "stem_kernel_sizes": (32, 64, 128),
    "stem_base_channels": 8,
    "hidden_channels": 24,
    "encoder_kernel_size": 15,
    # Encoder receptive field 6.58 s.
    "encoder_dilations": (1, 2, 4, 8),
    "dropout": 0.10,
    "decoder_mid_channels": (16, 8),
    "decoder_kernel_sizes": (7, 5),
    # Decoder receptive field 2.64 s.
    "decoder_dilations": (12, 24),
    "decoder_heads": ("waveform_tanh",),
}


@dataclass(frozen=True)
class ModelOptions:
    stem_fusion: str = "conv1x1"
    dropout: float = MODEL_CONFIG["dropout"]
    decoder_dilations: Tuple[int, ...] = tuple(MODEL_CONFIG["decoder_dilations"])
    # Training setting stored with the model (not part of the network).
    weight_decay: float = FIXED_WEIGHT_DECAY

    @property
    def key(self) -> str:
        return "rrwavenet_fs{}_{}_dec{}_p{:.2f}_wd{:g}_tempval".format(
            TARGET_FS,
            "stemfusion" if self.stem_fusion == "conv1x1" else "nostemfusion",
            "-".join(str(value) for value in self.decoder_dilations),
            self.dropout,
            self.weight_decay,
        )

    @property
    def label(self) -> str:
        fusion = (
            "1x1 stem fusion + GroupNorm"
            if self.stem_fusion == "conv1x1"
            else "no stem fusion (concatenated stem into the encoder)"
        )
        dilations = "/".join(str(value) for value in self.decoder_dilations)
        return (
            f"3 stem branches x 8 filters, {fusion}, residual encoder, "
            f"decoder dilations {dilations}, dropout {self.dropout:.2f}, "
            f"weight decay {self.weight_decay:g} (every parameter), temporal validation"
        )

    def build(self) -> "DeepOnlyV16Decoder":
        return DeepOnlyV16Decoder(
            stem_fusion=self.stem_fusion,
            dropout=self.dropout,
            decoder_dilations=self.decoder_dilations,
        )


def safe_tag(value: object) -> str:
    return "".join(
        char if char.isalnum() or char in "-_ ." else "_"
        for char in str(value)
    ).replace(" ", "_")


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


def _unwrap_mat(value):
    arr = np.asarray(value)
    while arr.dtype == object and arr.size == 1:
        arr = np.asarray(arr.item())
    return arr


def _first_mat_payload(mat: dict):
    keys = [key for key in mat if not key.startswith("_")]
    if not keys:
        raise KeyError("No non-private MATLAB variable found")
    payload = _unwrap_mat(mat[keys[0]])
    if payload.ndim >= 2 and payload.shape[0] == 1 and payload.shape[1] == 1:
        payload = payload[0, 0]
    return payload


def _extract_signal_and_fs(
    payload,
    default_fs: int,
) -> Tuple[np.ndarray, float]:
    signal = np.asarray(
        _unwrap_mat(payload["data"]),
        dtype=np.float64,
    ).reshape(-1)
    try:
        fs = float(np.asarray(_unwrap_mat(payload["srate"])).squeeze())
    except Exception:
        fs = float(default_fs)
    return signal.astype(np.float32), fs
CAPNOBASE_FILE_SUFFIXES = (".csv", ".tab")
_NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def capnobase_file(csv_dir: Path, case_id: str, kind: str) -> Optional[Path]:
    for suffix in CAPNOBASE_FILE_SUFFIXES:
        path = csv_dir / f"{case_id}_8min_{kind}{suffix}"
        if path.exists():
            return path
    return None


def _sniff_delimiter(path: Path) -> str:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        first = handle.readline()
    return "\t" if first.count("\t") > first.count(",") else ","


def _normalize_field_name(name: object) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")


def read_capnobase_fields(path: Path) -> Dict[str, List[str]]:
    """Fields of a CapnoBase param, meta, labels or reference file.

    Fields are read one per column (header row, then value rows) or one per
    row (name in the first cell, values after it), comma or tab separated.
    Every cell is split on whitespace, so a field whose events are stored in
    one cell (" 974 1990 ...") yields one token per event. Names are lower
    case with every non-alphanumeric run replaced by "_".
    """
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = [
            [cell.strip() for cell in row]
            for row in csv.reader(handle, delimiter=_sniff_delimiter(path))
            if any(cell.strip() for cell in row)
        ]
    fields: Dict[str, List[str]] = {}
    if not rows:
        return fields
    header = rows[0]
    column_layout = all(len(row) <= len(header) for row in rows[1:]) and not any(
        _NUMBER_PATTERN.fullmatch(cell) for cell in header if cell
    )
    if column_layout and len(header) == 2 and len(rows) > 2:
        # A two-column "name, value" table is a row layout under a header.
        names = [row[0] for row in rows[1:] if row]
        if names and not any(_NUMBER_PATTERN.fullmatch(name) for name in names if name):
            column_layout = False
            rows = rows[1:]
    if column_layout:
        for index, name in enumerate(header):
            if name:
                fields[_normalize_field_name(name)] = [
                    token
                    for row in rows[1:]
                    if index < len(row)
                    for token in row[index].split()
                ]
    else:
        for row in rows:
            if row and row[0]:
                fields[_normalize_field_name(row[0])] = [
                    token for cell in row[1:] for token in cell.split()
                ]
    return fields


def _field_numbers(tokens: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [float(match) for token in tokens for match in _NUMBER_PATTERN.findall(token)],
        dtype=np.float64,
    )


def _find_field(fields: Dict[str, List[str]], *parts: str, suffix: str = "") -> Optional[str]:
    """Shortest field name containing every part; names ending in `suffix` win."""
    names = [name for name in fields if all(part in name for part in parts)]
    if suffix:
        names = [name for name in names if name.endswith(suffix)] or names
    return min(names, key=len) if names else None


def _sampling_rate(
    fields: Dict[str, List[str]],
    signal_name: str,
    default: float,
) -> Tuple[float, str]:
    name = _find_field(fields, "samplingrate", signal_name) or _find_field(
        fields, "rate", signal_name
    )
    values = _field_numbers(fields[name]) if name else np.empty(0)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values):
        return float(values[0]), name
    return float(default), "default"


def read_capnobase_signals(path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    """PPG (pleth) and capnogram (co2) columns of a signal file."""
    frame = pd.read_csv(path, sep=_sniff_delimiter(path))
    frame.columns = [_normalize_field_name(column) for column in frame.columns]

    def column(signal_name: str) -> str:
        names = [name for name in frame.columns if signal_name in name]
        names = [name for name in names if name.endswith("_y")] or names
        if not names:
            raise KeyError(f"{path.name}: no {signal_name} column in {list(frame.columns)}")
        return min(names, key=len)

    ppg_column, co2_column = column("pleth"), column("co2")
    ppg = pd.to_numeric(frame[ppg_column], errors="coerce").to_numpy(np.float32)
    co2 = pd.to_numeric(frame[co2_column], errors="coerce").to_numpy(np.float32)
    return ppg, co2, f"{ppg_column},{co2_column}"


def capnobase_case_ids(csv_dir: Path) -> List[str]:
    return sorted(
        {
            path.name.split("_")[0]
            for suffix in CAPNOBASE_FILE_SUFFIXES
            for path in csv_dir.glob(f"*_8min_signal{suffix}")
        }
    )
STEAM2_CHANNELS = {"PPG": ("PPG", "PLETH", "BVP"), "RSP": ("RSP", "RESP", "RESPIRATION", "BELT")}
STEAM2_SESSION_PATTERN = re.compile(r"^(?P<subject>.+?)[_\- ]*session[_\- ]*(?P<session>\d+)$", re.IGNORECASE)


def steam2_session_key(stem: str) -> Tuple[str, int]:
    """(subject, session number) from a file stem such as 13_LSB_Session2."""
    match = STEAM2_SESSION_PATTERN.match(stem)
    if match is None:
        return stem, 0
    return match.group("subject"), int(match.group("session"))


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return list(value.ravel()) if value.size else []
    return [value]


def read_eeglab_channel(path: Path, kind: str, default_fs: float) -> dict:
    """One channel of an EEGLAB .mat file.

    The channel is chosen by its label (STEAM2_CHANNELS[kind]); a file with
    one channel is accepted when it has no label, and rejected when its label
    names the other signal (swapped files). EEGLAB "boundary" events inside
    the recording mark discontinuities (removed data); their positions are
    returned so that the session is split there. Files without an EEG
    structure fall back to the generic reader (data and srate fields).
    """
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    names = [key for key in mat if not key.startswith("_")]
    payload = mat["EEG"] if "EEG" in mat else (mat[names[0]] if names else None)
    if payload is None or not hasattr(payload, "data"):
        signal, fs = _extract_signal_and_fs(_first_mat_payload(sio.loadmat(path)), default_fs)
        return {"signal": signal, "fs": fs, "boundaries": [], "label": "", "channels": 1}
    data = np.asarray(payload.data, dtype=np.float64)
    data = data.reshape(1, -1) if data.ndim == 1 else data
    labels = [str(getattr(item, "labels", "")).strip() for item in _as_list(getattr(payload, "chanlocs", None))]
    wanted = {name.upper() for name in STEAM2_CHANNELS[kind]}
    other = {name.upper() for key, names in STEAM2_CHANNELS.items() if key != kind for name in names}
    index = next((i for i, label in enumerate(labels) if label.upper() in wanted), None)
    if index is None:
        if data.shape[0] != 1:
            raise RuntimeError(f"{path.name}: no {kind} channel among {labels}")
        if labels and labels[0].upper() in other:
            raise RuntimeError(f"{path.name}: channel '{labels[0]}' found where {kind} was expected")
        index = 0
    signal = data[index].astype(np.float32)
    try:
        fs = float(np.asarray(payload.srate).squeeze())
    except Exception:
        fs = float(default_fs)
    boundaries = []
    for event in _as_list(getattr(payload, "event", None)):
        if str(getattr(event, "type", "")).strip().lower() != "boundary":
            continue
        try:
            latency = float(getattr(event, "latency"))
        except (TypeError, ValueError):
            continue
        # EEGLAB latencies are 1-based and a boundary at k.5 lies between
        # samples k and k + 1: the next piece starts at 0-based index k. The
        # markers at the start (0.5, "New Segment" at 1) and at the end are
        # not discontinuities inside the data.
        position = int(np.ceil(latency - 1.0))
        if 0 < position < signal.size:
            boundaries.append(position)
    label = labels[index] if index < len(labels) else ""
    return {"signal": signal, "fs": fs, "boundaries": sorted(set(boundaries)), "label": label,
            "channels": int(data.shape[0])}


def steam2_session_files(ppg_root: Path, rsp_root: Path) -> Dict[str, List[Tuple[str, Path, Path]]]:
    """Subject -> [(session name, PPG file, RSP file)], sessions in order.

    Subject folders (PPG\\<subject>\\<session>.mat and RSP\\<subject>\\...) are
    used when present; otherwise the files of one flat folder are grouped by
    the subject part of their name (<subject>_Session<k>.mat). Every session
    of a person stays in one subject, so a person is never in the training
    and the test data of the same fold.
    """
    sessions: Dict[str, List[Tuple[str, Path, Path]]] = {}
    subject_dirs = sorted(path for path in ppg_root.iterdir() if path.is_dir())
    if subject_dirs:
        for subject_dir in subject_dirs:
            rsp_dir = rsp_root / subject_dir.name
            if not rsp_dir.is_dir():
                print(f"[STEAM2 {subject_dir.name}] no RSP folder, skipped")
                continue
            # PPG and RSP files of a session have the same name; files without
            # a partner are reported and left out (never paired by position).
            rsp_files = {path.stem: path for path in rsp_dir.glob("*.mat")}
            for ppg_path in sorted(subject_dir.glob("*.mat")):
                if ppg_path.stem not in rsp_files:
                    print(f"[STEAM2 {subject_dir.name}] {ppg_path.name}: no RSP file of the same name, left out")
                    continue
                sessions.setdefault(subject_dir.name, []).append(
                    (ppg_path.stem, ppg_path, rsp_files[ppg_path.stem])
                )
            for stem in sorted(set(rsp_files) - {path.stem for path in subject_dir.glob("*.mat")}):
                print(f"[STEAM2 {subject_dir.name}] {stem}.mat: no PPG file of the same name, left out")
    else:
        rsp_files = {path.stem: path for path in rsp_root.glob("*.mat")}
        for ppg_path in sorted(ppg_root.glob("*.mat")):
            if ppg_path.stem not in rsp_files:
                print(f"[STEAM2 {ppg_path.name}] no RSP file of the same name, skipped")
                continue
            subject, _ = steam2_session_key(ppg_path.stem)
            sessions.setdefault(subject, []).append((ppg_path.stem, ppg_path, rsp_files[ppg_path.stem]))
    for subject in sessions:
        sessions[subject].sort(key=lambda item: (steam2_session_key(item[0])[1], item[0]))
    return sessions


def steam2_session_pieces(ppg: dict, rsp: dict) -> Tuple[List[Tuple[np.ndarray, np.ndarray, float, float]], dict]:
    """The (PPG, RSP, fs, fs) pieces of one session, split at the boundary
    events of either file, and a description of the session."""
    ppg_sec = ppg["signal"].size / ppg["fs"]
    rsp_sec = rsp["signal"].size / rsp["fs"]
    cuts = sorted({b / ppg["fs"] for b in ppg["boundaries"]} | {b / rsp["fs"] for b in rsp["boundaries"]})
    edges = [0.0] + [cut for cut in cuts if 0.0 < cut < min(ppg_sec, rsp_sec)] + [min(ppg_sec, rsp_sec)]
    pieces = []
    for start, end in zip(edges[:-1], edges[1:]):
        p = ppg["signal"][int(round(start * ppg["fs"])):int(round(end * ppg["fs"]))]
        r = rsp["signal"][int(round(start * rsp["fs"])):int(round(end * rsp["fs"]))]
        if p.size and r.size:
            pieces.append((p, r, ppg["fs"], rsp["fs"]))
    info = {
        "PPG_Label": ppg["label"], "RSP_Label": rsp["label"],
        "PPG_FS": ppg["fs"], "RSP_FS": rsp["fs"],
        "PPG_Sec": ppg_sec, "RSP_Sec": rsp_sec, "Length_Difference_Sec": ppg_sec - rsp_sec,
        "Internal_Boundaries": len(edges) - 2, "Pieces": len(pieces),
        "Piece_Sec": " ".join(f"{end - start:.1f}" for start, end in zip(edges[:-1], edges[1:])),
    }
    return pieces, info


def choose_group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ResidualConvBlock(nn.Module):
    """v16 depthwise dilated encoder block: GELU(block(x) + x)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        padding = int(dilation) * (int(kernel_size) // 2)
        groups = int(channels)
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        self.norm1 = nn.GroupNorm(channels, channels)
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        self.norm2 = nn.GroupNorm(channels, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.act(self.norm1(self.conv1(x))))
        out = self.drop(self.norm2(self.conv2(out)))
        return self.act(out + x)


class Conv1dExplicitSame(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
    ):
        super().__init__()
        total_pad = int(kernel_size) - 1
        self.pad = nn.ConstantPad1d(
            (total_pad // 2, total_pad - total_pad // 2),
            0.0,
        )
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pad(x))


def make_encoder(channels: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        *[
            ResidualConvBlock(
                channels,
                MODEL_CONFIG["encoder_kernel_size"],
                dilation,
                dropout,
            )
            for dilation in MODEL_CONFIG["encoder_dilations"]
        ]
    )


class StemBranch(nn.Module):
    """v16 stem branch: explicit-same Conv1d -> GroupNorm -> GELU."""

    def __init__(self, stem_channels: int, kernel_size: int):
        super().__init__()
        self.conv = Conv1dExplicitSame(1, stem_channels, kernel_size)
        self.norm = nn.GroupNorm(
            choose_group_count(stem_channels),
            stem_channels,
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


def make_breath_decoder_trunk(
    channels: int,
    dilations: Sequence[int],
    dropout: float,
) -> nn.Sequential:
    """v16 decoder layers (24 -> 16 -> 8 channels) with dilated convolutions."""
    width = int(channels)
    mids = tuple(MODEL_CONFIG["decoder_mid_channels"])
    kernels = tuple(MODEL_CONFIG["decoder_kernel_sizes"])
    dilation_list = tuple(dilations)
    if not len(kernels) == len(dilation_list) == len(mids):
        raise ValueError("decoder channels, kernels and dilations differ in length")
    layers = []
    # Conv -> GroupNorm -> GELU -> Dropout per layer, as in the v16 decoder.
    for out_channels, kernel, dilation in zip(mids, kernels, dilation_list):
        layers += [
            nn.Conv1d(
                width,
                out_channels,
                kernel,
                padding=dilation * (kernel // 2),
                dilation=dilation,
            ),
            nn.GroupNorm(choose_group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
        width = out_channels
    return nn.Sequential(*layers)


class DeepOnlyV16Decoder(nn.Module):
    """260928 early stem fusion network with the dilated decoder.

    three stem branches -> concatenation (24 channels) -> 1x1 fusion +
    GroupNorm (no GELU) -> depthwise residual encoder -> dilated decoder
    trunk -> waveform head (tanh), the only output. With
    stem_fusion="none" (ablation) the concatenated stem channels feed the
    encoder directly.
    """

    def __init__(
        self,
        stem_fusion: str = "conv1x1",
        dropout: Optional[float] = None,
        decoder_dilations: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        if stem_fusion not in STEM_FUSION_MODES:
            raise ValueError(f"stem_fusion must be one of {STEM_FUSION_MODES}")
        self.stem_fusion = stem_fusion
        stem_channels = int(MODEL_CONFIG["stem_base_channels"])
        hidden = MODEL_CONFIG["hidden_channels"]
        kernel_sizes = tuple(MODEL_CONFIG["stem_kernel_sizes"])
        dropout = float(MODEL_CONFIG["dropout"] if dropout is None else dropout)
        dilations = tuple(
            MODEL_CONFIG["decoder_dilations"]
            if decoder_dilations is None
            else decoder_dilations
        )
        self.stem_base_channels = stem_channels
        self.branch_labels = tuple(f"k{size}" for size in kernel_sizes)
        self.stem_branches = nn.ModuleList(
            [StemBranch(stem_channels, size) for size in kernel_sizes]
        )
        stem_width = stem_channels * len(kernel_sizes)
        if stem_fusion == "conv1x1":
            self.stem_fuse = nn.Sequential(
                nn.Conv1d(stem_width, hidden, 1),
                nn.GroupNorm(choose_group_count(hidden), hidden),
            )
            width = hidden
        else:
            # Ablation: no 1x1 fusion and no GroupNorm after it. Every stem
            # branch already ends in GroupNorm + GELU, so the concatenation
            # is the encoder input.
            self.stem_fuse = nn.Identity()
            width = stem_width
        self.feature_channels = width
        self.encoder = make_encoder(width, dropout)
        self.decoder = make_breath_decoder_trunk(width, dilations, dropout)
        decoder_channels = MODEL_CONFIG["decoder_mid_channels"][-1]
        self.wave_head = nn.Conv1d(decoder_channels, 1, 1)
        # 261006_RRWaveNet_Ensemble had a 1x1 breath-event head here. Its
        # random draws (construction, Kaiming and N(0, 0.01) initialization)
        # are made and discarded so that a seed gives the same initial
        # weights, batch order and dropout as in 261006; the head itself is
        # not part of this model.
        removed_head = nn.Conv1d(decoder_channels, 1, 1)
        self._init_weights()
        nn.init.kaiming_normal_(removed_head.weight, mode="fan_out", nonlinearity="relu")
        nn.init.normal_(removed_head.weight, mean=0.0, std=0.01)
        del removed_head

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def fused_representation(self, x: torch.Tensor) -> torch.Tensor:
        stem = torch.cat([branch(x) for branch in self.stem_branches], dim=1)
        return self.stem_fuse(stem)

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (waveform, post-fusion features)."""
        fused = self.fused_representation(x)
        features = self.decoder(self.encoder(fused))
        return torch.tanh(self.wave_head(features)), fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        waveform, _ = self.forward_with_diagnostics(x)
        return waveform


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def forward_call(model: nn.Module, *inputs: torch.Tensor) -> Callable[[], object]:
    """model(*inputs) as a call of no arguments (made at module level, not as a closure in a loop)."""
    def call() -> object:
        return model(*inputs)
    return call


def count_flops(model: nn.Module, call: Callable[[], object]) -> float:
    """FLOPs of one call: 2 per multiply-add of every Conv1d / Conv2d, ConvTranspose1d, Linear and RNN / GRU / LSTM
    layer (forward hooks; PyTorch 1.10 has no FLOP counter). Normalisation and element-wise operations are not
    counted."""
    total = [0.0]

    def conv(module, _inputs, output) -> None:
        total[0] += 2.0 * output.numel() * (module.in_channels // module.groups) * int(np.prod(module.kernel_size))

    def transposed(module, inputs, _output) -> None:
        total[0] += 2.0 * inputs[0].numel() * (module.out_channels // module.groups) * int(np.prod(module.kernel_size))

    def linear(module, _inputs, output) -> None:
        total[0] += 2.0 * output.numel() * module.in_features

    def recurrent(module, inputs, _output) -> None:
        x = inputs[0]
        steps = x.shape[1] if module.batch_first else x.shape[0]
        batch = x.shape[0] if module.batch_first else (x.shape[1] if x.dim() == 3 else 1)
        directions = 2 if module.bidirectional else 1
        gates = {"LSTM": 4, "GRU": 3}.get(type(module).__name__, 1)
        hidden = module.hidden_size
        for layer in range(module.num_layers):
            size = module.input_size if layer == 0 else hidden * directions
            total[0] += 2.0 * batch * steps * directions * gates * (size * hidden + hidden * hidden)

    hooks = []
    for module in model.modules():
        if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d)):
            hooks.append(module.register_forward_hook(transposed))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            hooks.append(module.register_forward_hook(conv))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear))
        elif isinstance(module, (nn.RNN, nn.GRU, nn.LSTM)):
            hooks.append(module.register_forward_hook(recurrent))
    try:
        with torch.no_grad():
            call()
    finally:
        for hook in hooks:
            hook.remove()
    return float(total[0])


# --- copied unchanged from 261107_DeepCorrencoder_PaperVersion_v1.py ---
num_epochs = 80
n_in, n_out = 1, 8
n_out2 = 8
n_out3 = 8
kernel_size = 150
kernel_size2 = 75
kernel_size3 = 50
padding = 20
dropout_val = 0.5
padding2 = 20
padding3 = 10
OUTPUT_RELU = True


class Correncoder_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv1d(n_in, n_out, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Dropout(dropout_val)
        )
        self.layer2 = nn.Sequential(
            nn.Conv1d(n_out, n_out2, kernel_size=kernel_size2, padding=padding2),
            nn.ReLU(),
            nn.Dropout(dropout_val)
        )
        self.layer3 = nn.Sequential(
            nn.Conv1d(n_out2, n_out3, kernel_size=kernel_size3, padding=padding3),
            nn.Sigmoid(),
            nn.Dropout(dropout_val)
        )
        self.layer4 = nn.Sequential(
            nn.ConvTranspose1d(n_out3, n_out2, kernel_size=kernel_size3, padding=padding3),
            nn.Sigmoid()
        )
        self.layer5 = nn.Sequential(
            nn.ConvTranspose1d(n_out2, n_out, kernel_size=kernel_size2, padding=padding2),
            nn.ReLU()
        )
        self.layer6 = nn.Sequential(
            nn.ConvTranspose1d(n_out, n_in, kernel_size=kernel_size, padding=padding),
            *([nn.ReLU()] if OUTPUT_RELU else [])
        )

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        return out
CORR_FS = 30
SEGMENT_LEN = 288  # 9.6 s
TEST_HOP = 30  # test windows shifted by 1 s
REFERENCE_RANGE = (0.0, 1.0)  # every reference window re-scaled to between 0 and 1
EVAL_WINDOWS_SEC = (30.6, 60.6)
FFT_POINTS = 16384  # zero-padded FFT: 0.11 breaths/min per bin at 30 Hz
PREDICT_BATCH = 512


def fill_missing(signal: np.ndarray) -> Tuple[np.ndarray, int]:
    """Missing samples (NaN) interpolated linearly; returns the count."""
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    bad = ~np.isfinite(x)
    if bad.any() and not bad.all():
        index = np.arange(x.size)
        x = x.copy()
        x[bad] = np.interp(index[bad], index[~bad], x[~bad])
    return x, int(bad.sum())


def to_corr_fs(signal: np.ndarray, fs: float) -> Tuple[np.ndarray, int]:
    """Resampled to 30 Hz (polyphase with anti-aliasing, as MATLAB resample)."""
    x, missing = fill_missing(signal)
    ratio = Fraction(CORR_FS / float(fs)).limit_denominator(1000)
    if ratio != 1:
        x = resample_poly(x, ratio.numerator, ratio.denominator)
    return x, missing


def make_recording(name: str, ppg: np.ndarray, resp: np.ndarray, ppg_fs: float, resp_fs: float,
                   rr_times: Optional[np.ndarray] = None, rr_values: Optional[np.ndarray] = None) -> dict:
    ppg30, missing_ppg = to_corr_fs(ppg, ppg_fs)
    resp30, missing_resp = to_corr_fs(resp, resp_fs)
    length = min(len(ppg30), len(resp30))
    return {"name": name, "ppg": ppg30[:length], "resp": resp30[:length], "rr_times": rr_times,
            "rr_values": rr_values, "missing_ppg": missing_ppg, "missing_resp": missing_resp}


def scale(segments: np.ndarray, value_range: Tuple[float, float]) -> Tuple[np.ndarray, int]:
    """Every window re-scaled (min-max) to value_range; a constant window is
    set to the lower bound. Returns the count of constant windows."""
    if not len(segments):
        return segments, 0
    low, high = value_range
    minimum = segments.min(axis=1, keepdims=True)
    span = segments.max(axis=1, keepdims=True) - minimum
    constant = span[:, 0] <= 1e-12
    scaled = (segments - minimum) / np.where(span > 1e-12, span, 1.0)
    return low + (high - low) * scaled, int(constant.sum())


def test_starts(length: int) -> List[int]:
    """Testing: a sliding window of 9.6 s shifted 1 s each time (CapnoBase 480
    s: 471 test windows per subject)."""
    return list(range(0, length - SEGMENT_LEN + 1, TEST_HOP)) if length >= SEGMENT_LEN else []


def fuse(windows: np.ndarray, starts: Sequence[int], length: int) -> np.ndarray:
    """Overlapping windows averaged into one waveform."""
    total = np.zeros(length)
    count = np.zeros(length)
    for window, start in zip(windows, starts):
        total[start:start + SEGMENT_LEN] += window
        count[start:start + SEGMENT_LEN] += 1
    out = np.full(length, np.nan)
    out[count > 0] = total[count > 0] / count[count > 0]
    return out


def fft_rate(signal: np.ndarray) -> float:
    """Respiratory rate (breaths/min): the frequency of the maximum FFT power
    (mean removed) x 60."""
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    n = max(FFT_POINTS, x.size)
    power = np.abs(np.fft.rfft(x, n)) ** 2
    if power[1:].max() <= 0:
        return math.nan
    return float(np.fft.rfftfreq(n, 1.0 / CORR_FS)[1 + int(np.argmax(power[1:]))] * 60.0)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or a.std() <= 1e-12 or b.std() <= 1e-12:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_recording(recording: dict, starts: Sequence[int], outputs: np.ndarray, references: np.ndarray,
                       window_sec: float) -> List[dict]:
    """Every evaluation window: consecutive test windows fused (outputs and
    references averaged), the respiratory rate of both by FFT (CapnoBase: the
    manual reference rate of the dataset in that span), PCC and waveform MAE."""
    per_window = int(round(window_sec - SEGMENT_LEN / CORR_FS)) + 1
    rows = []
    for index in range(len(starts) // per_window):
        chosen = slice(index * per_window, (index + 1) * per_window)
        first = starts[chosen][0]
        local = [s - first for s in starts[chosen]]
        length = local[-1] + SEGMENT_LEN
        output = fuse(outputs[chosen], local, length)
        reference = fuse(references[chosen], local, length)
        start_sec, end_sec = first / CORR_FS, (first + length) / CORR_FS
        if recording["rr_times"] is not None:
            inside = (recording["rr_times"] >= start_sec) & (recording["rr_times"] < end_sec)
            ref_rr = float(np.mean(recording["rr_values"][inside])) if inside.any() else math.nan
            ref_source = "manual (dataset)"
        else:
            ref_rr, ref_source = fft_rate(reference), "reference waveform FFT"
        pred_rr = fft_rate(output)
        rows.append({
            "Window_Sec": window_sec, "Recording": recording["name"], "Window": index + 1,
            "Start_Sec": start_sec, "End_Sec": end_sec, "Ref_RR": ref_rr, "Ref_RR_Source": ref_source,
            "Pred_RR": pred_rr, "Error": pred_rr - ref_rr, "AE": abs(pred_rr - ref_rr),
            "PCC": pearson(output, reference), "Waveform_MAE": float(np.mean(np.abs(output - reference))),
        })
    return rows


# --- copied unchanged from 261126_RespDiff_Official_AllDatasets_Epoch100.py ---
FS = 30
SEGMENT_SEC = 5
LOWPASS_HZ = 1.0
LOWPASS_ORDER = 8
LOWPASS_B, LOWPASS_A = butter(LOWPASS_ORDER, LOWPASS_HZ / (0.5 * FS), btype="low", analog=False)
NUM_STEPS = 50
BETA_START = 1e-4
BETA_END = 0.5
RNN_INPUT_DIM = 384
RNN_HIDDEN_DIM = 1024
RNN_LAYERS = 6
RNN_OUTPUT_DIM = 128
DECODER_HIDDEN_DIM = 512
ENCODER_CHANNELS = 32
FINE_KERNELS = (1, 3, 5, 7, 9, 11)
COARSE_KERNELS = (3, 5, 7, 9, 11, 13)
EMBEDDING_DIM = 128
EMBEDDING_PROJECTION_DIM = 192
SPECTRAL_WEIGHT = 1e-2
N_SAMPLES = 100
RR_WINDOW = 60 * FS
RR_HOP = 20 * FS


@dataclass(frozen=True)
class Variant:
    """One model of the paper's experiments."""

    name: str
    label: str
    spectral_loss: bool
    # model.py (w/o spectral loss) adds the step embedding to E_fine(y_t).
    step_embedding_on_noise: bool
    fine_kernels: Tuple[int, ...]
    samplers: Tuple[str, ...]
VARIANTS = {
    # model_fft.py + breathing_bidmc_fft.py: FFT loss, step embedding on the PPG features only
    "respdiff_fft": Variant("respdiff_fft", "RespDiff (FFT loss)", True, False, FINE_KERNELS, ("ddpm50",)),
    # model.py + breathing_bidmc.py: no FFT loss, step embedding also on the noisy respiratory features
    "respdiff_nofft": Variant("respdiff_nofft", "RespDiff w/o FFT loss", False, True, FINE_KERNELS, ("ddpm50",)),
}


class FFTLoss(nn.Module):
    """Spectral loss: mean squared difference of the FFT magnitudes
    (orthonormal FFT), averaged over the frequency bins and the batch."""

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_magnitude = torch.abs(torch.fft.fft(predicted, dim=-1, norm="ortho"))
        target_magnitude = torch.abs(torch.fft.fft(target, dim=-1, norm="ortho"))
        return torch.mean((pred_magnitude - target_magnitude) ** 2, dim=-1).mean()


class ConditionalTimeGrad(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, output_dim: int):
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers, nonlinearity="tanh", batch_first=True,
                          bidirectional=True)
        self.fc1 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rnn_out, _ = self.rnn(x)
        return self.fc2(F.relu(self.fc1(rnn_out)))


class Decoder(nn.Module):
    def __init__(self, input_dimension: int, hidden_dimension: int = DECODER_HIDDEN_DIM, out_dimension: int = 1):
        super().__init__()
        self.fc1 = nn.Linear(input_dimension, hidden_dimension)
        self.fc2 = nn.Linear(hidden_dimension, out_dimension)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class SignalEncoder(nn.Module):
    """E_fine: one Conv1d(1 -> 32) per kernel size, concatenated."""

    def __init__(self, kernel_sizes: Sequence[int] = FINE_KERNELS):
        super().__init__()
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(1, ENCODER_CHANNELS, kernel_size=ks, padding=ks // 2) for ks in kernel_sizes
        ])
        for layer in self.conv_layers:
            nn.init.kaiming_normal_(layer.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([conv(x) for conv in self.conv_layers], dim=1)


def conv1d_with_init(in_channels: int, out_channels: int, kernel_size: int) -> nn.Conv1d:
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer


class DilatedConv(nn.Module):
    """One branch of E_coarse: 1x1 bottleneck, then three residual dilated
    convolutions (dilations 1, 2, 4) with ReLU and BatchNorm (batch
    statistics only, as track_running_stats=False in the official code)."""

    def __init__(self, kernel_size: int, in_channels: int = 1, out_channels: int = ENCODER_CHANNELS):
        super().__init__()
        self.layer0 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=1,
                                padding=kernel_size // 2 * 1)
        self.layer1 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=2,
                                padding=kernel_size // 2 * 2)
        self.layer2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=4,
                                padding=kernel_size // 2 * 4)
        self.bn0 = nn.BatchNorm1d(out_channels, track_running_stats=False)
        self.bn1 = nn.BatchNorm1d(out_channels, track_running_stats=False)
        self.bn2 = nn.BatchNorm1d(out_channels, track_running_stats=False)
        self.relu = nn.ReLU()
        for layer in (self.layer0, self.layer1, self.layer2):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        self.bottle = conv1d_with_init(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bottle(x)
        x = self.bn0(self.relu(self.layer0(x)) + x)
        x = self.bn1(self.relu(self.layer1(x)) + x)
        x = self.bn2(self.relu(self.layer2(x)) + x)
        return x


class SignalEncoderDil(nn.Module):
    """E_coarse: one DilatedConv branch per kernel size, concatenated."""

    def __init__(self, kernel_sizes: Sequence[int] = COARSE_KERNELS):
        super().__init__()
        self.conv_layers = nn.ModuleList([
            DilatedConv(kernel_size=ks, in_channels=1, out_channels=ENCODER_CHANNELS) for ks in kernel_sizes
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([conv(x) for conv in self.conv_layers], dim=1)


class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps: int, embedding_dim: int = EMBEDDING_DIM, projection_dim: Optional[int] = None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer("embedding", self._build_embedding(num_steps, embedding_dim / 2), persistent=False)
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step: torch.Tensor) -> torch.Tensor:
        x = self.embedding[diffusion_step]
        x = F.silu(self.projection1(x))
        return F.silu(self.projection2(x))

    @staticmethod
    def _build_embedding(num_steps: int, dim: float = 64) -> torch.Tensor:
        steps = torch.arange(num_steps).unsqueeze(1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)
        table = steps * frequencies
        return torch.cat([torch.sin(table), torch.cos(table)], dim=1)


class DiffusionBaseModel(nn.Module):
    """Noise predictor (module names as in the official code, so that its
    state dicts load)."""

    def __init__(self, variant: Variant):
        super().__init__()
        self.diff_model = ConditionalTimeGrad(RNN_INPUT_DIM, RNN_HIDDEN_DIM, RNN_LAYERS, RNN_OUTPUT_DIM)
        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=NUM_STEPS, embedding_dim=EMBEDDING_DIM, projection_dim=EMBEDDING_PROJECTION_DIM
        )
        self.ppg_encoder1 = SignalEncoderDil()
        self.ppg_encoder2 = SignalEncoder(variant.fine_kernels)
        self.noise_encoder = SignalEncoder(variant.fine_kernels)
        self.de = Decoder(input_dimension=RNN_OUTPUT_DIM)
        self.weight = nn.Parameter(torch.ones(1, EMBEDDING_PROJECTION_DIM, 1), requires_grad=True)
        self.step_embedding_on_noise = variant.step_embedding_on_noise

    def forward(self, ppg: torch.Tensor, noise: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.ppg_features(ppg), noise, step))

    # The forward pass in three parts (the same computation, in the same
    # order), so that the PPG features can be computed once per batch and the
    # RNN can run on micro-batches.
    def ppg_features(self, ppg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """E_fine(x) and lambda_ppg * E_coarse(x): they depend on the PPG only."""
        return self.ppg_encoder2(ppg), self.weight * self.ppg_encoder1(ppg)

    def features(self, ppg_parts: Tuple[torch.Tensor, torch.Tensor], noise: torch.Tensor,
                 step: torch.Tensor) -> torch.Tensor:
        fine, coarse = ppg_parts
        embedding = self.diffusion_embedding(step).unsqueeze(2)
        f1 = fine + embedding + coarse
        f2 = self.noise_encoder(noise)
        if self.step_embedding_on_noise:
            f2 = f2 + embedding
        return torch.concat([f1, f2], dim=1).permute(0, 2, 1)

    def head(self, f: torch.Tensor) -> torch.Tensor:
        return self.de(F.relu(self.diff_model(f)))

    def head_chunked(self, f: torch.Tensor, micro_batch: int) -> torch.Tensor:
        """head() over micro-batches (every sequence is processed on its own)."""
        if micro_batch <= 0 or micro_batch >= f.shape[0]:
            return self.head(f)
        return torch.cat([self.head(f[start:start + micro_batch]) for start in range(0, f.shape[0], micro_batch)],
                         dim=0)


class DiffusionPipeline(nn.Module):
    def __init__(self, variant: Variant, device: torch.device):
        super().__init__()
        self.diffusion_model = DiffusionBaseModel(variant)
        self.num_steps = NUM_STEPS
        self.beta = np.linspace(BETA_START, BETA_END, self.num_steps)
        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.register_buffer("alpha_torch", torch.tensor(self.alpha).float().unsqueeze(1).unsqueeze(1))
        self.spectral_loss = variant.spectral_loss
        self.loss_fft = FFTLoss()
        self.device = device

    def batch_loss(self, predicted: torch.Tensor, noise: torch.Tensor, noisy_resp: torch.Tensor,
                   resp: torch.Tensor, current_alpha: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Official loss of a part of the batch: summed over the parts it is
        the loss of the whole batch (the spectral loss is a batch mean, so a
        part counts with its share of the batch)."""
        L = predicted.shape[-1]
        residual = noise - predicted
        loss = (residual ** 2).sum() / L
        if self.spectral_loss:
            predicted_resp = (noisy_resp - (1.0 - current_alpha) ** 0.5 * predicted) / (current_alpha ** 0.5)
            loss = loss + self.loss_fft(predicted_resp, resp) * SPECTRAL_WEIGHT * (predicted.shape[0] / batch_size)
        return loss

    def train_process(self, ppg: torch.Tensor, resp: torch.Tensor) -> torch.Tensor:
        """Official training loss of one batch (whole batch at once)."""
        B, K, L = ppg.shape
        t = torch.randint(0, self.num_steps, [B]).to(self.device)
        current_alpha = self.alpha_torch[t]
        noise = torch.randn(B, K, L).to(self.device)
        noisy_resp = (current_alpha ** 0.5) * resp + (1.0 - current_alpha) ** 0.5 * noise
        predicted = self.diffusion_model(ppg, noisy_resp, t).permute(0, 2, 1)
        return self.batch_loss(predicted, noise, noisy_resp, resp, current_alpha, B)

    def train_step(self, ppg: torch.Tensor, resp: torch.Tensor, micro_batch: int) -> float:
        """Loss and gradients of one batch; returns the loss.

        With micro_batch, the same random steps and noise are drawn for the
        whole batch and the encoders run on the whole batch (BatchNorm
        statistics of the batch, as in the official code); only the RNN and
        the layers after it run on micro-batches, each followed by its
        backward pass, so that only one micro-batch of RNN activations is kept
        at a time. The gradients add up to those of the whole batch; the
        gradient reaching the encoders is passed back once at the end."""
        B, K, L = ppg.shape
        if micro_batch <= 0 or micro_batch >= B:
            loss = self.train_process(ppg, resp)
            loss.backward()
            return float(loss.item())
        model = self.diffusion_model
        t = torch.randint(0, self.num_steps, [B]).to(self.device)
        current_alpha = self.alpha_torch[t]
        noise = torch.randn(B, K, L).to(self.device)
        noisy_resp = (current_alpha ** 0.5) * resp + (1.0 - current_alpha) ** 0.5 * noise
        features = model.features(model.ppg_features(ppg), noisy_resp, t)
        detached = features.detach().requires_grad_(True)
        total = 0.0
        for start in range(0, B, micro_batch):
            part = slice(start, start + micro_batch)
            predicted = model.head(detached[part]).permute(0, 2, 1)
            loss = self.batch_loss(predicted, noise[part], noisy_resp[part], resp[part], current_alpha[part], B)
            loss.backward()
            total += float(loss.item())
            del predicted, loss
        features.backward(detached.grad)
        return total

    @torch.no_grad()
    def ddpm_sampling(self, ppg: torch.Tensor, n_samples: int, micro_batch: int = 0) -> torch.Tensor:
        """DDPM over all 50 steps (official imputation). The PPG features are
        computed once for the batch; the RNN runs on micro-batches."""
        B, K, L = ppg.shape
        model = self.diffusion_model
        ppg_parts = model.ppg_features(ppg)
        samples = torch.ones(B, n_samples, K, L)
        for i in range(n_samples):
            sample = torch.randn(B, K, L).to(self.device)
            for t in range(self.num_steps - 1, -1, -1):
                steps = torch.full((B,), t).to(self.device)
                noise_predicted = model.head_chunked(model.features(ppg_parts, sample, steps),
                                                     micro_batch).permute(0, 2, 1)
                coeff1 = 1 / self.alpha_hat[t] ** 0.5
                coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5
                noise = torch.randn_like(noise_predicted)
                sigma = ((1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]) ** 0.5
                sample = coeff1 * (sample - coeff2 * noise_predicted)
                if t > 0:
                    sample = sample + sigma * noise
            samples[:, i] = sample.detach().cpu()
        return samples

    def sample(self, ppg: torch.Tensor, sampling: str, n_samples: int, micro_batch: int = 0) -> torch.Tensor:
        """DDPM over the 50 steps (imputation of the code, flag = 1)."""
        return self.ddpm_sampling(ppg, n_samples, micro_batch)


def respiratory_rate(signal: np.ndarray, sampling_rate: float = FS) -> float:
    """Largest positive-frequency FFT component x 60 (breaths/min)."""
    magnitude = np.abs(np.fft.fft(signal))
    freq = np.fft.fftfreq(len(signal), d=1 / sampling_rate)
    positive = freq > 0
    return float(freq[positive][np.argmax(magnitude[positive])] * 60)


# ===========================================================================
# Comparison_fv2_fv3
# ===========================================================================
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
KEYS = {"STEAM2": "steam2", "BIDMC": "bidmc", "CapnoBase": "capnobase"}
DEFAULT_FS = {"capnobase": 300.0, "bidmc": 125.0, "steam2": 200.0}  # as the codes of the models
ALL = "All datasets"
PROPOSED, CORRENCODER, RESPDIFF = "Proposed", "Deep Corr-Encoder", "RespDiff"
# run key -> (model label, folder of Proposed_Model_fv, seed); CE and RD are read from their own runs
PROPOSED_RUNS = {"A0": (PROPOSED, "A_as_recorded", 0)}
LABELS = {**{k: v[0] for k, v in PROPOSED_RUNS.items()}, "CE": CORRENCODER, "RD": RESPDIFF}
MAIN_RUNS = ("A0", "CE", "RD")
PROPOSED_FS, PROPOSED_WINDOW = int(TARGET_FS), int(10 * TARGET_FS)
CE_WINDOW = int(SEGMENT_LEN)  # 9.6 s at 30 Hz (the paper; SEGMENT_LEN of 261107)
RD_SEGMENT_LEN = int(FS * SEGMENT_SEC)  # 5 s at 30 Hz (SEGMENT_LEN of RespDiff)
EVAL_WINDOW, EVAL_HOP = int(RR_WINDOW), int(RR_HOP)  # fv2: 60 s and 20 s at 30 Hz (RespDiff)
EVAL_WINDOW_SEC = float(EVAL_WINDOWS_SEC[-1])  # fv3: 60.6 s (261107)
MAX_LAG = int(round(PCC_MAX_LAG_SEC * FS))
TRAINING_FLOPS_FACTOR = 3.0  # forward + backward = 3 x forward
MEASURES = {"MAE": ("MAE (breaths/min)", 3), "PCC": ("PCC (sign and lag aligned per recording)", 3),
            "Training_Min_per_Fold": ("Training time (min/fold)", 2),
            "Inference_ms_per_Min": ("Inference time (ms per minute of PPG)", 3)}
PCC_LABELS = {"fv2": "PCC (sign and lag aligned per recording)", "fv3": "PCC (per window, no alignment)"}
SCORINGS = tuple(PCC_LABELS)  # results in <OUTPUT_ROOT>\fv2 and <OUTPUT_ROOT>\fv3
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else HERE / f"{NAME}.py"


@dataclass
class Recording:
    index: int  # place among the subject's recordings (the segment id of Proposed)
    name: str  # name of RespDiff and of the Deep Corr-Encoder: the subject (BIDMC, CapnoBase) or {session}_piece{k}
    ppg: np.ndarray
    resp: np.ndarray
    ppg_fs: float
    resp_fs: float


def number(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_recordings(key: str) -> Dict[str, List[Recording]]:
    """Every recording of every subject, read from the raw files as the codes of the models read them (STEAM2:
    sessions split at their boundary events, every piece a recording, in order)."""
    out: Dict[str, List[Recording]] = {}
    if key == "capnobase":
        csv_dir = Path(CAPNOBASE_DIR)
        for case_id in capnobase_case_ids(csv_dir):
            try:
                ppg, co2, _ = read_capnobase_signals(capnobase_file(csv_dir, case_id, "signal"))
                param_path = capnobase_file(csv_dir, case_id, "param")
                param = read_capnobase_fields(param_path) if param_path else {}
                ppg_fs, _ = _sampling_rate(param, "pleth", DEFAULT_FS["capnobase"])
                co2_fs, _ = _sampling_rate(param, "co2", ppg_fs)
            except Exception as exc:
                print(f"[CapnoBase {case_id}] not read: {exc}", flush=True)
                continue
            out[case_id] = [Recording(0, case_id, ppg, co2, ppg_fs, co2_fs)]
    elif key == "bidmc":
        mat = sio.loadmat(BIDMC_MAT)
        for index, record in enumerate(mat["data"][0]):
            subject = f"{index + 1:02d}"
            ppg = np.asarray(record["ppg"][0, 0]["v"]).squeeze()
            resp = np.asarray(record["ref"][0, 0]["resp_sig"][0, 0]["imp"][0, 0]["v"]).squeeze()
            out[subject] = [Recording(0, subject, ppg, resp, DEFAULT_FS["bidmc"], DEFAULT_FS["bidmc"])]
    else:
        for subject, items in steam2_session_files(Path(STEAM2_PPG_DIR), Path(STEAM2_RSP_DIR)).items():
            recordings: List[Recording] = []
            try:
                for name, ppg_path, rsp_path in items:
                    ppg = read_eeglab_channel(ppg_path, "PPG", DEFAULT_FS["steam2"])
                    rsp = read_eeglab_channel(rsp_path, "RSP", DEFAULT_FS["steam2"])
                    pieces, _ = steam2_session_pieces(ppg, rsp)
                    for k, (p, r, p_fs, r_fs) in enumerate(pieces):
                        recordings.append(Recording(len(recordings), f"{name}_piece{k + 1}", p, r, p_fs, r_fs))
            except Exception as exc:
                print(f"[STEAM2 {subject}] not read: {exc}", flush=True)
                continue
            if recordings:
                out[subject] = recordings
    return out


def scale_per_segment(signal: np.ndarray) -> np.ndarray:
    """RespDiff's per-segment scaling of the reference ([0, 1] per 5 s segment; whole segments only)."""
    count = len(signal) // RD_SEGMENT_LEN
    seg = np.asarray(signal[:count * RD_SEGMENT_LEN], dtype=np.float64).reshape(count, RD_SEGMENT_LEN)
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


def proposed_folds(folder: str, seed: int, dataset: str, skipped: List[dict], label: str) -> Dict[str, dict]:
    root = PROPOSED_ROOT / folder / f"seed{seed}" / dataset
    folds = {}
    for path in sorted((root / "Fold_Results").glob("*.json")):
        info = read_json(path)
        subject = str(info.get("Subject", path.stem))
        npz = root / "Predictions" / f"{path.stem}_test_outputs.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": label, "Subject": subject, "Reason": f"no {npz.name}"})
            continue
        this_run = number(info.get("Training_Seconds_This_Run"))
        epochs_this_run = number(info.get("Epochs_This_Run"))
        resumed = number(info.get("Resumed_From_Epoch")) > 0 and epochs_this_run > 0
        folds[subject] = {
            "npz": npz, "checkpoint": root / "Models" / f"{path.stem}_best.pth",
            "training_seconds": this_run / epochs_this_run * number(info.get("Epochs_Run")) if resumed else this_run,
            "training_estimated": bool(resumed), "train_windows": number(info.get("Train_Windows")),
            "epochs": number(info.get("Epochs_Run")), "inference_seconds": float("nan")}
    return folds


def proposed_series(npz: Path) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], int]:
    """Outputs and stored references (as recorded) at 30 Hz per recording index, and the number of windows."""
    with np.load(npz, allow_pickle=False) as d:
        predictions = np.asarray(d["predictions"])
        references = np.asarray(d["references_as_recorded"])
        starts = np.asarray(d["window_starts"])
        segments = np.asarray(d["segment_ids"])
    outputs, stored = {}, {}
    for segment in np.unique(segments).tolist():
        part = np.flatnonzero(segments == segment)
        part = part[np.argsort(starts[part])]
        outputs[segment] = to_30hz(joined(predictions[part], starts[part], PROPOSED_WINDOW, npz.name), PROPOSED_FS)
        stored[segment] = to_30hz(joined(references[part], starts[part], PROPOSED_WINDOW, npz.name), PROPOSED_FS)
    return outputs, stored, int(len(predictions))


def correncoder_folds(dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    """The folds of 261107 (Fold_Results summary, written last by the run, and its fused outputs)."""
    root = CORRENCODER_ROOT / dataset
    folds = {}
    for path in sorted((root / "Fold_Results").glob("*_summary.json")):
        info = read_json(path)
        subject = str(info.get("Subject", path.name[: -len("_summary.json")]))
        epochs = number((info.get("Settings") or {}).get("Epochs"))
        if epochs != CORRENCODER_EPOCHS:
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
                            "Reason": f"trained with {epochs} epochs, not {CORRENCODER_EPOCHS}"})
            continue
        npz = root / "Predictions" / f"{subject}_outputs.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject, "Reason": f"no {npz.name}"})
            continue
        folds[subject] = {"npz": npz, "checkpoint": root / "Models" / f"model_sub{subject}.pth",
                          "training_seconds": number(info.get("Training_Seconds")), "training_estimated": False,
                          "train_windows": number(info.get("Train_Windows")), "epochs": epochs,
                          "inference_seconds": float("nan")}
    return folds


def correncoder_series(npz: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int]:
    """Fused outputs (30 Hz) and the stored 30 Hz recordings of the reference per recording name, and the number of
    9.6 s test windows (moved by 1 s)."""
    outputs, stored, count = {}, {}, 0
    with np.load(npz, allow_pickle=False) as d:
        for k, name in enumerate(str(n) for n in np.asarray(d["recording_names"]).reshape(-1)):
            if f"recording{k}_output" not in d.files:
                continue  # a recording shorter than one window
            output = np.asarray(d[f"recording{k}_output"], dtype=np.float64)
            if not np.all(np.isfinite(output)):
                raise ValueError(f"{npz.name}: recording {name} has gaps in its fused output")
            outputs[name] = output
            stored[name] = np.asarray(d[f"recording{k}_gt"], dtype=np.float64)
            count += (len(output) - CE_WINDOW) // int(TEST_HOP) + 1
    return outputs, stored, count


def respdiff_folds(dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    root = RESPDIFF_ROOT / dataset
    folds = {}
    for path in sorted((root / "Fold_Results").glob("*_ddpm50.json")):
        info = read_json(path)
        subject = str(info.get("Subject", path.name[: -len("_ddpm50.json")]))
        key = info.get("Training_Key") or {}
        if number(key.get("Epochs")) != RESPDIFF_EPOCHS:
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"trained with {key.get('Epochs')} epochs, not {RESPDIFF_EPOCHS}"})
            continue
        npz = root / "Predictions" / f"{subject}_ddpm50.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject, "Reason": f"no {npz.name}"})
            continue
        folds[subject] = {"npz": npz, "checkpoint": None, "training_seconds": number(info.get("Training_Seconds")),
                          "training_estimated": False, "train_windows": number(key.get("Train_Segments")),
                          "epochs": number(key.get("Epochs")),
                          "inference_seconds": number(info.get("Sampling_Seconds"))}
    return folds


def respdiff_series(npz: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int]:
    """Outputs (its 5 s segments as the network gave them, joined) and stored references (scaled per segment) at
    30 Hz per recording name and the number of segments."""
    outputs, stored, offset = {}, {}, 0
    with np.load(npz, allow_pickle=False) as d:
        segments = np.asarray(d["segment_output"], dtype=np.float64).reshape(-1, RD_SEGMENT_LEN)
        for i, name in enumerate(str(n) for n in np.asarray(d["recording_names"]).reshape(-1)):
            reference = np.asarray(d[f"recording{i}_reference"], dtype=np.float64).reshape(-1)
            count = len(reference) // RD_SEGMENT_LEN
            outputs[name] = segments[offset:offset + count].reshape(-1)
            stored[name] = reference
            offset += count
    if offset != len(segments):
        raise ValueError(f"{npz.name}: {len(segments)} segments for {offset} reference segments")
    return outputs, stored, offset


def lagged(output: np.ndarray, reference: np.ndarray, lag: int, start: int, end: int
           ) -> Tuple[np.ndarray, np.ndarray]:
    """reference[t] and output[t + lag] for t in [start, end) where both exist."""
    first = max(start, -lag)
    last = min(end, len(reference), len(output) - lag)
    if last <= first:
        return np.empty(0), np.empty(0)
    return output[first + lag:last + lag], reference[first:last]


def alignment(output: np.ndarray, reference: np.ndarray) -> Tuple[float, int, float]:
    """The sign and lag (|lag| <= MAX_LAG samples) with the largest |r| of the output and the reference over the
    whole recording; returns the sign, the lag and that r."""
    best_lag, best_r = 0, float("nan")
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        r = pearson(*lagged(output, reference, lag, 0, len(reference)))
        if np.isfinite(r) and (not np.isfinite(best_r) or abs(r) > abs(best_r)):
            best_lag, best_r = lag, r
    sign = -1.0 if np.isfinite(best_r) and best_r < 0 else 1.0
    return sign, best_lag, best_r


def measurable(raw: np.ndarray, present: np.ndarray, start: int) -> bool:
    """The reference of the window can be measured (the technical limits of 261228_ICML_Comparison_v6)."""
    part = raw[start:start + EVAL_WINDOW]
    return bool(present[start:start + EVAL_WINDOW].mean() >= TECHNICAL_MIN_FINITE_RATIO and np.std(part) > 1e-8
                and flat_fraction(part) <= TECHNICAL_MAX_FLAT_FRACTION
                and saturation_fraction(part) <= TECHNICAL_MAX_SATURATION_FRACTION)


# ---------------------------------------------------------------------------
# Inference time and efficiency
# ---------------------------------------------------------------------------

def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def median_seconds(run: Callable[[], None], device: torch.device) -> float:
    run()  # warm-up
    sync(device)
    times = []
    for _ in range(max(1, int(TIMING_REPEATS))):
        sync(device)
        started = time.perf_counter()
        run()
        sync(device)
        times.append(time.perf_counter() - started)
    return float(np.median(times))


def time_model(model: nn.Module, windows: int, width: int, batch: int, device: torch.device) -> float:
    """Seconds to run the model on `windows` inputs of `width` samples (batches, outputs back to the CPU)."""
    inputs = torch.zeros(windows, 1, width)
    model = model.to(device).eval()

    def run() -> None:
        with torch.no_grad():
            for start in range(0, windows, batch):
                model(inputs[start:start + batch].to(device)).float().cpu()
    return median_seconds(run, device)


def load_weights(model: nn.Module, path: Path) -> nn.Module:
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch before 1.13
        state = torch.load(str(path), map_location="cpu")
    model.load_state_dict(state)
    return model


def efficiency() -> Dict[str, dict]:
    """Parameters and FLOPs per input window of every network (on the CPU)."""
    proposed = ModelOptions().build().eval()
    forward = count_flops(proposed, forward_call(proposed, torch.zeros(1, 1, PROPOSED_WINDOW)))
    out = {"Proposed": {"Parameters": count_parameters(proposed), "Forward": forward, "Train_Pass": forward,
                        "Inference": forward, "Windows_per_Min": 6.0, "Window": "10 s at 64 Hz (640 samples)"}}
    ce = Correncoder_model().eval()
    forward = count_flops(ce, forward_call(ce, torch.zeros(1, 1, CE_WINDOW)))
    out[CORRENCODER] = {"Parameters": count_parameters(ce), "Forward": forward, "Train_Pass": forward,
                        "Inference": forward, "Windows_per_Min": 60.0 * CORR_FS / TEST_HOP,
                        "Window": f"9.6 s at 30 Hz ({CE_WINDOW} samples), moved by 1 s"}
    pipeline = DiffusionPipeline(VARIANTS["respdiff_fft"], torch.device("cpu"))
    network = pipeline.diffusion_model.eval()
    ppg, noise, step = (torch.zeros(1, 1, RD_SEGMENT_LEN), torch.zeros(1, 1, RD_SEGMENT_LEN),
                        torch.zeros(1, dtype=torch.long))
    encoders = count_flops(network, lambda: network.ppg_features(ppg))
    with torch.no_grad():
        parts = network.ppg_features(ppg)
    head = count_flops(network, lambda: network.head(network.features(parts, noise, step)))
    out[RESPDIFF] = {"Parameters": count_parameters(pipeline), "Forward": encoders + head,
                     "Train_Pass": encoders + head,
                     "Inference": encoders + int(NUM_STEPS) * int(N_SAMPLES) * head, "Windows_per_Min": 12.0,
                     "Window": f"5 s at 30 Hz ({RD_SEGMENT_LEN} samples); {int(NUM_STEPS)} steps x "
                               f"{int(N_SAMPLES)} samples"}
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def mean_sd(values: Sequence[float], decimals: int) -> str:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return ""
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    return f"{np.mean(values):.{decimals}f} ± {sd:.{decimals}f}"


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def dataset_groups(frame: pd.DataFrame) -> List[Tuple[str, pd.DataFrame]]:
    present = [d for d in DATASETS if d in set(frame["Dataset"])]
    out = [(d, frame[frame["Dataset"] == d]) for d in present]
    if len(present) > 1:
        out.append((ALL, frame[frame["Dataset"].isin(present)]))
    return out


def blocks(frame: pd.DataFrame, column: str, order: Sequence[str]) -> pd.DataFrame:
    """Subjects x models of a measure: the models with values, the subjects every one of them has."""
    table = frame.pivot_table(index=["Dataset", "Subject"], columns="Model", values=column, aggfunc="first")
    table = table.reindex(columns=[m for m in order if m in table.columns])
    return table.dropna(axis=1, how="all").dropna()


def friedman_p(table: pd.DataFrame) -> Tuple[float, float]:
    if table.shape[1] < 3 or table.shape[0] < 2:
        return float("nan"), float("nan")
    try:
        statistic, p = friedmanchisquare(*[table[c].to_numpy() for c in table.columns])
        return float(statistic), float(p)
    except ValueError:
        return float("nan"), float("nan")


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    if len(a) < 1 or np.allclose(a, b):
        return float("nan"), float("nan")
    try:
        statistic, p = wilcoxon(a, b)
        return float(statistic), float(p)
    except ValueError:
        return float("nan"), float("nan")


def measures_of(scoring: str) -> Dict[str, Tuple[str, int]]:
    """The measures of a scoring (the label of its PCC)."""
    return {column: (PCC_LABELS[scoring], decimals) if column == "PCC" else (label, decimals)
            for column, (label, decimals) in MEASURES.items()}


def compare(subjects: pd.DataFrame, order: Sequence[str], measures: Dict[str, Tuple[str, int]]
            ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary, friedman, posthoc = [], [], []
    for group, part in dataset_groups(subjects):
        for column, (label, decimals) in measures.items():
            table = blocks(part, column, order)
            for model in table.columns:
                values = table[model].to_numpy()
                summary.append({"Group": group, "Measure": label, "Model": model, "N_Subjects": len(values),
                                "Mean": float(np.mean(values)) if len(values) else float("nan"),
                                "SD": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                                "Mean ± SD": mean_sd(values, decimals)})
            statistic, p = friedman_p(table)
            friedman.append({"Group": group, "Measure": label, "Models": " / ".join(table.columns),
                             "N_Subjects": len(table), "Chi2": statistic, "P": p, "Significance": stars(p)})
            pairs = list(itertools.combinations(table.columns, 2))
            for first, second in pairs:
                statistic, p = wilcoxon_p(table[first].to_numpy(), table[second].to_numpy())
                corrected = min(1.0, p * len(pairs)) if np.isfinite(p) else float("nan")
                posthoc.append({"Group": group, "Measure": label, "Model_A": first, "Model_B": second,
                                "N_Subjects": len(table), "Mean_A": float(table[first].mean()),
                                "Mean_B": float(table[second].mean()), "W": statistic, "P": p,
                                "P_Bonferroni": corrected, "Significance": stars(corrected)})
    return pd.DataFrame(summary), pd.DataFrame(friedman), pd.DataFrame(posthoc)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def load_runs(dataset: str, skipped: List[dict]) -> Dict[str, Dict[str, dict]]:
    runs = {}
    for run, (label, folder, seed) in PROPOSED_RUNS.items():
        runs[run] = proposed_folds(folder, seed, dataset, skipped, label)
    runs["CE"] = correncoder_folds(dataset, skipped)
    runs["RD"] = respdiff_folds(dataset, skipped)
    return runs


def series_of(run: str, fold: dict, recordings: Sequence[Recording]):
    """Outputs and stored references at 30 Hz per recording index, and the number of input windows."""
    if run in ("CE", "RD"):
        outputs, stored, count = (correncoder_series if run == "CE" else respdiff_series)(fold["npz"])
        names = {rec.index: rec.name for rec in recordings}
        found = {index: name for index, name in names.items() if name in outputs}
        unknown = sorted(set(outputs) - set(found.values()))
        if unknown:
            raise ValueError(f"recordings not found in the raw data: {unknown[:3]}")
        return ({index: outputs[name] for index, name in found.items()},
                {index: stored[name] for index, name in found.items()}, count)
    return proposed_series(fold["npz"])


def score_fv2(dataset: str, subject: str, recs: Sequence[Recording], series: dict
              ) -> Tuple[Dict[str, List[dict]], List[dict], Dict[str, dict]]:
    """fv2 (score_subject of Comparison_fv2): every window of every recording of one subject for every model; the
    alignment and the checks."""
    rows: Dict[str, List[dict]] = {run: [] for run in series}
    aligned: List[dict] = []
    check = {run: {"r": [], "lag": [], "rd": []} for run in series}
    for rec in recs:
        ref, low, raw, present = reference_of(rec)
        have = {run: s for run, s in series.items() if rec.index in s[0]}
        if not have:
            continue
        length = min([len(ref)] + [len(s[0][rec.index]) for s in have.values()])
        filtered = {run: filtfilt(LOWPASS_B, LOWPASS_A, s[0][rec.index])[:length] for run, s in have.items()}
        for run, (_, stored) in have.items():
            reference = stored[rec.index]
            if run == "RD":
                m = min(len(ref), len(reference))
                check[run]["rd"].append(float(np.max(np.abs(ref[:m] - reference[:m]))) if m else np.nan)
            else:
                m = min(len(low), len(reference))
                check[run]["r"].append(pearson(reference[:m], low[:m]))
                sign, lag, r = alignment(reference[:m], low[:m])
                check[run]["lag"].append(lag / FS)
        alignments = {}
        for run, output in filtered.items():
            sign, lag, r = alignment(output, ref[:length])
            alignments[run] = (sign, lag)
            aligned.append({"Dataset": dataset, "Subject": subject, "Model": LABELS[run], "Run": run,
                            "Recording": rec.name, "Sign": sign, "Lag_Sec": lag / FS, "Recording_r": r,
                            "Seconds": length / FS})
        for start in range(0, length - EVAL_WINDOW + 1, EVAL_HOP):
            end = start + EVAL_WINDOW
            if not measurable(raw, present, start):
                continue
            rr_ref = respiratory_rate(ref[start:end])
            for run, output in filtered.items():
                sign, lag = alignments[run]
                rr = respiratory_rate(output[start:end])
                rows[run].append({"Dataset": dataset, "Subject": subject, "Model": LABELS[run], "Run": run,
                                  "Recording": rec.name, "Start_Sec": start / FS, "RR_Reference": rr_ref,
                                  "RR_Output": rr, "AE": abs(rr - rr_ref),
                                  "PCC": sign * pearson(*lagged(output, ref, lag, start, end))})
    checks = {run: {"Stored_Reference_r_Median": float(np.nanmedian(c["r"])) if c["r"] else float("nan"),
                    "Stored_Reference_Lag_Sec_Median": float(np.nanmedian(c["lag"])) if c["lag"] else float("nan"),
                    "RespDiff_Reference_Max_Diff": float(np.nanmax(c["rd"])) if c["rd"] else float("nan")}
              for run, c in check.items()}
    return rows, aligned, checks


def score_fv3(dataset: str, subject: str, recs: Sequence[Recording], series: dict
              ) -> Tuple[Dict[str, List[dict]], Dict[str, dict]]:
    """fv3 (score_subject of Comparison_fv3): every evaluation window of every recording of one subject for every model
    (evaluate_recording of 261107 with the reference of 261107 and the output of the model) and the checks."""
    rows: Dict[str, List[dict]] = {run: [] for run in series}
    check: Dict[str, List[float]] = {run: [] for run in series}
    for rec in recs:
        have = {run: s for run, s in series.items() if rec.index in s[0]}
        if not have:
            continue
        # 261107: 30 Hz, common length of PPG and reference; no manual rate, so the reference rate is its FFT rate
        recording = make_recording(rec.name, rec.ppg, rec.resp, rec.ppg_fs, rec.resp_fs)
        for run, (_, stored) in have.items():
            m = min(len(stored[rec.index]), len(recording["resp"]))
            check[run].append(pearson(stored[rec.index][:m], recording["resp"][:m]))
        length = min([len(recording["resp"])] + [len(s[0][rec.index]) for s in have.values()])
        starts = test_starts(length)
        if not starts:
            continue
        references = scale(np.stack([recording["resp"][s:s + CE_WINDOW] for s in starts]), REFERENCE_RANGE)[0]
        for run, (outputs, _) in have.items():
            output = outputs[rec.index]
            windows = np.stack([output[s:s + CE_WINDOW] for s in starts])
            for row in evaluate_recording(recording, starts, windows, references, EVAL_WINDOW_SEC):
                rows[run].append({"Dataset": dataset, "Subject": subject, "Model": LABELS[run], "Run": run,
                                  "Recording": rec.name, "Start_Sec": row["Start_Sec"], "End_Sec": row["End_Sec"],
                                  "RR_Reference": row["Ref_RR"], "RR_Output": row["Pred_RR"], "AE": row["AE"],
                                  "PCC": row["PCC"]})
    checks = {run: {"Stored_Reference_r_Median": float(np.nanmedian(c)) if c else float("nan")}
              for run, c in check.items()}
    return rows, checks


# ---------------------------------------------------------------------------
# Bar graphs
# ---------------------------------------------------------------------------
BAR_ORDER = (CORRENCODER, RESPDIFF, PROPOSED)  # left to right
LEGEND_ORDER = (PROPOSED, CORRENCODER, RESPDIFF)
BAR_COLORS = {PROPOSED: "#e45756", CORRENCODER: "#4c78a8", RESPDIFF: "#7cb5b0"}
BAR_EDGE, ERROR_COLOR, BRACKET_COLOR, FRAME_COLOR, GRID_COLOR = "#333333", "#444444", "#555555", "#a0a0a0", "#eeeeee"
FONT = ["Arial", "DejaVu Sans"]
PANEL_WIDTH_IN = 4.2  # width of one panel (inches)


def bar_figure(summary: pd.DataFrame, posthoc: pd.DataFrame, measure: str, y_label: str, path: Path) -> bool:
    """One panel per dataset (FIGURE_PANELS): mean ± SD bars of the models and a bracket over every pair that differs
    after the Bonferroni correction."""
    groups = [g for g in FIGURE_PANELS if ((summary["Group"] == g) & (summary["Measure"] == measure)).any()]
    if not groups:
        return False
    width = PANEL_WIDTH_IN * len(groups)
    fig = Figure(figsize=(width, 4.0))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(groups), squeeze=False)[0]
    fig.subplots_adjust(left=0.75 / width, right=0.99, bottom=0.03, top=0.76, wspace=0.22)
    for k, (ax, group) in enumerate(zip(axes, groups)):
        part = summary[(summary["Group"] == group) & (summary["Measure"] == measure)].set_index("Model")
        models = [m for m in BAR_ORDER if m in part.index]
        means = np.array([part.loc[m, "Mean"] for m in models], dtype=np.float64)
        sds = np.nan_to_num(np.array([part.loc[m, "SD"] for m in models], dtype=np.float64))
        x = np.arange(len(models))
        ax.bar(x, means, width=0.6, color=[BAR_COLORS[m] for m in models], edgecolor=BAR_EDGE, linewidth=0.8,
               zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=ERROR_COLOR, elinewidth=0.9, capsize=3, capthick=0.9,
                    zorder=3)
        high = float(np.max(means + sds))
        low = 0.0 if float(np.min(means)) >= 0 else 1.1 * float(np.min(means - sds))
        span = max(high - low, 1e-6)
        for xi, mean, sd in zip(x, means, sds):
            ax.text(xi, mean + sd + 0.04 * span, f"{mean:.2f} ± {sd:.2f}", ha="center", va="bottom", fontsize=9,
                    fontweight="bold", fontfamily=FONT, color="#000000", zorder=4)
        pairs = []
        rows = posthoc[(posthoc["Group"] == group) & (posthoc["Measure"] == measure)
                       & posthoc["Significance"].isin(["*", "**"])]
        for _, row in rows.iterrows():
            if row["Model_A"] in models and row["Model_B"] in models:
                i, j = sorted((models.index(row["Model_A"]), models.index(row["Model_B"])))
                pairs.append((j - i, i, j, row["Significance"]))
        base, leg, step = high + 0.17 * span, 0.06 * span, 0.15 * span
        placed: List[Tuple[int, int, int]] = []
        for _, i, j, mark in sorted(pairs):
            level = 0
            while any(lv == level and not (j < a or i > b) for lv, a, b in placed):
                level += 1
            placed.append((level, i, j))
            y = base + leg + level * step
            ax.plot([i, i, j, j], [y - leg, y, y, y - leg], color=BRACKET_COLOR, linewidth=1.0, zorder=4)
            ax.text((i + j) / 2, y + 0.015 * span, mark, ha="center", va="bottom", fontsize=10, fontfamily=FONT,
                    color="#000000", zorder=4)
        levels = max([lv for lv, _, _ in placed], default=-1) + 1
        ax.set_ylim(low, base + (leg + levels * step + 0.05 * span if levels else 0.02 * span))
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_xticks([])
        if measure.startswith("PCC"):  # no ticks above 1 (the space above holds the brackets)
            ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= 1.0 + 1e-9])
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(FRAME_COLOR)
            spine.set_linewidth(1.0)
        ax.tick_params(axis="y", labelsize=8, colors="#333333", length=2)
        ax.set_title(f"{chr(ord('A') + k)}) {FIGURE_PANELS[group]}", loc="left", fontsize=13, fontweight="bold",
                     fontfamily=FONT, pad=6)
        if k == 0:
            ax.set_ylabel(y_label, fontsize=9, fontfamily=FONT)
    handles = [Patch(facecolor=BAR_COLORS[m], edgecolor=BAR_EDGE, label=m) for m in LEGEND_ORDER]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.995), frameon=False, handlelength=1.6,
               handleheight=1.0, labelspacing=0.25, borderaxespad=0.0,
               prop={"weight": "bold", "size": 10, "family": FONT})
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    return True


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

SETTINGS_OF = {
    "fv2": [
        ("Reference", "RespDiff's evaluation: raw respiratory signal, missing samples interpolated, 30 Hz, 1 Hz "
                      "low-pass (Butterworth 8, filtfilt), [0, 1] per 5 s segment"),
        ("Outputs", "joined per recording at 30 Hz, 1 Hz low-pass"),
        ("Windows", "60 s moved by 20 s inside the part every model covers; reference measurable (>= 50% of its raw "
                    "samples, not flat, not saturated)"),
        ("Rate", "largest positive-frequency FFT component x 60 (RespDiff); MAE = mean |difference| per subject"),
        ("PCC", f"Pearson r per window after one sign and lag (|lag| <= {PCC_MAX_LAG_SEC:g} s) alignment per "
                "recording and model (largest |r| over the recording)")],
    "fv3": [
        ("Reference", "261107's evaluation: raw respiratory signal, missing samples interpolated, polyphase to 30 Hz, "
                      "common length of PPG and reference; 9.6 s windows moved by 1 s, each scaled to [0, 1], "
                      "averaged per evaluation window; CapnoBase rate by FFT of the CO2 reference (no manual rate)"),
        ("Outputs", "joined per recording at 30 Hz, no filter"),
        ("Windows", f"{EVAL_WINDOW_SEC:g} s (52 windows of 9.6 s moved by 1 s), one after the other every 52 s from "
                    "the start of the recording, inside the part every model covers; no window left out"),
        ("Rate", "largest FFT power (mean removed, zero-padded to 16384 points) x 60 (fft_rate of 261107); "
                 "MAE = mean |difference| per subject"),
        ("PCC", "Pearson r of output and reference per window, no sign or lag alignment (261107)")]}


def write_results(scoring: str, data: dict, flops: Dict[str, dict], skipped: List[dict],
                  device: torch.device) -> None:
    """The sheets, the workbook, the CSV files and the bar graphs of one scoring in <OUTPUT_ROOT>\\<scoring>."""
    out = OUTPUT_ROOT / scoring
    out.mkdir(parents=True, exist_ok=True)
    subjects = pd.DataFrame(data["rows"])
    measures = measures_of(scoring)
    sheets: Dict[str, pd.DataFrame] = {}
    sheets["Summary"], sheets["Friedman"], sheets["Posthoc"] = compare(
        subjects[subjects["Run"].isin(MAIN_RUNS)], [LABELS[r] for r in MAIN_RUNS], measures)
    sheets["Subjects"] = subjects
    sheets["Windows"] = pd.DataFrame(data["windows"])
    if data["alignments"] is not None:
        sheets["Alignment"] = pd.DataFrame(data["alignments"])
    sheets["Efficiency"] = pd.DataFrame([{
        "Model": model, "Parameters": f["Parameters"], "Input_Window": f["Window"],
        "Forward_MFLOPs_per_Window": f["Forward"] / 1e6, "Inference_GFLOPs_per_Minute":
        f["Inference"] * f["Windows_per_Min"] / 1e9} for model, f in flops.items()])
    sheets["Data_Check"] = pd.DataFrame(data["checks"])
    sheets["Skipped"] = pd.DataFrame(skipped, columns=["Dataset", "Model", "Subject", "Reason"])
    sheets["Settings"] = pd.DataFrame([
        ("Code", THIS_FILE.name), ("Scoring", scoring),
        ("Subjects", "all but the issue subjects: " + "; ".join(f"{d} {', '.join(s)}" for d, s in
                                                               ISSUE_SUBJECTS.items())),
        *SETTINGS_OF[scoring],
        ("Proposed", f"{PROPOSED_ROOT} (condition A, seed 0)"),
        ("Deep Corr-Encoder", f"{CORRENCODER_ROOT} ({CORRENCODER_EPOCHS} epochs)"),
        ("RespDiff", f"{RESPDIFF_ROOT} ({RESPDIFF_EPOCHS} epochs)"),
        ("Statistics", "Friedman; Wilcoxon signed-rank per pair, Bonferroni x 3; subjects every model has"),
        ("Figures", "Figures\\<measure>.png: mean ± SD of the Summary per panel; brackets: Bonferroni-corrected "
                    "Wilcoxon (Posthoc), * p < 0.05, ** p < 0.01"),
        ("Device", str(device)), ("Torch", torch.__version__), ("Python", platform.python_version()),
        ("Finished", time.strftime("%Y-%m-%d %H:%M:%S"))], columns=["Setting", "Value"])
    csv_dir = out / "CSV"
    csv_dir.mkdir(exist_ok=True)
    for name, frame in sheets.items():
        frame.to_csv(csv_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(out / f"Comparison_{scoring}.xlsx") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name[:31], index=False)
    except Exception as exc:  # the CSV files are written
        print(f"Workbook not written ({type(exc).__name__}: {exc}); see {csv_dir}", flush=True)
    for column, y_label in FIGURE_MEASURES.items():
        try:
            bar_figure(sheets["Summary"], sheets["Posthoc"], measures[column][0], y_label,
                       out / "Figures" / f"{column}.png")
        except Exception as exc:
            print(f"{scoring}: bar graph of {column} not written ({type(exc).__name__}: {exc})", flush=True)
    print(f"\n===== {scoring} =====", flush=True)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 300):
        print(sheets["Summary"].pivot_table(index=["Group", "Measure"], columns="Model", values="Mean ± SD",
                                            aggfunc="first").to_string(), flush=True)
        print("\n" + sheets["Posthoc"][["Group", "Measure", "Model_A", "Model_B", "P_Bonferroni", "Significance"]]
              .to_string(index=False), flush=True)
    print(f"{scoring}: results under {out}", flush=True)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"{NAME}: Proposed {PROPOSED_ROOT}, Deep Corr-Encoder {CORRENCODER_ROOT}, RespDiff {RESPDIFF_ROOT} "
          f"({RESPDIFF_EPOCHS} epochs); issue subjects left out; scorings {', '.join(SCORINGS)}; results under "
          f"{OUTPUT_ROOT}; device {device}", flush=True)
    if device.type != "cuda" and TIMING:
        print("No GPU: the inference times of Proposed and Deep Corr-Encoder are measured on the CPU.", flush=True)
    flops = efficiency()
    skipped: List[dict] = []
    collected = {scoring: {"rows": [], "windows": [], "checks": [], "alignments": None} for scoring in SCORINGS}
    collected["fv2"]["alignments"] = []
    for dataset in DATASETS:
        key = KEYS[dataset]
        runs = load_runs(dataset, skipped)
        recordings = read_recordings(key)
        print(f"\n{dataset}: {len(recordings)} subjects read; folds "
              + ", ".join(f"{LABELS[r]} {len(f)}" for r, f in runs.items()), flush=True)
        for subject in sorted(recordings):
            if subject in ISSUE_SUBJECTS.get(dataset, ()):
                skipped.append({"Dataset": dataset, "Model": "every model", "Subject": subject,
                                "Reason": "issue subject (left out of every result)"})
                continue
            recs = recordings[subject]
            series, counts = {}, {}
            for run, folds in runs.items():
                if subject not in folds:
                    skipped.append({"Dataset": dataset, "Model": LABELS[run], "Subject": subject, "Reason": "no fold"})
                    continue
                try:
                    outputs, stored, counts[run] = series_of(run, folds[subject], recs)
                    series[run] = (outputs, stored)
                except Exception as exc:
                    skipped.append({"Dataset": dataset, "Model": LABELS[run], "Subject": subject,
                                    "Reason": f"outputs not used: {type(exc).__name__}: {exc}"})
            if not series:
                continue
            fv2_windows, aligned, fv2_checks = score_fv2(dataset, subject, recs, series)
            fv3_windows, fv3_checks = score_fv3(dataset, subject, recs, series)
            collected["fv2"]["alignments"] += aligned
            scored = {"fv2": (fv2_windows, fv2_checks), "fv3": (fv3_windows, fv3_checks)}
            for run in series:
                fold = runs[run][subject]
                minutes = sum(len(series[run][0][rec.index]) for rec in recs
                              if rec.index in series[run][0]) / FS / 60
                inference = fold["inference_seconds"]
                if TIMING and run in ("A0", "CE") and fold["checkpoint"] is not None and fold["checkpoint"].is_file():
                    try:
                        if run == "A0":
                            net = load_weights(ModelOptions().build(), fold["checkpoint"])
                            inference = time_model(net, counts[run], PROPOSED_WINDOW, 48, device)
                        else:
                            net = load_weights(Correncoder_model(), fold["checkpoint"])
                            inference = time_model(net, counts[run], CE_WINDOW, PREDICT_BATCH, device)
                        del net
                    except Exception as exc:
                        skipped.append({"Dataset": dataset, "Model": LABELS[run], "Subject": subject,
                                        "Reason": f"inference time not measured: {exc}"})
                model_flops = flops["Proposed" if run in PROPOSED_RUNS else LABELS[run]]
                for scoring, (subject_windows, subject_checks) in scored.items():
                    items = subject_windows[run]
                    collected[scoring]["windows"] += items
                    frame = pd.DataFrame(items)
                    collected[scoring]["rows"].append({
                        "Dataset": dataset, "Subject": subject, "Model": LABELS[run], "Run": run,
                        "Windows_Scored": int(len(frame)),
                        "MAE": float(frame["AE"].mean()) if len(frame) else float("nan"),
                        "PCC": float(np.nanmean(frame["PCC"])) if len(frame) and frame["PCC"].notna().any()
                        else float("nan"),
                        "Training_Min_per_Fold": fold["training_seconds"] / 60.0,
                        "Training_Time_Estimated": fold["training_estimated"], "Epochs": fold["epochs"],
                        "Train_Windows": fold["train_windows"],
                        "Training_GFLOPs_per_Epoch": TRAINING_FLOPS_FACTOR * model_flops["Train_Pass"]
                        * fold["train_windows"] / 1e9,
                        "Inference_ms_per_Min": 1000.0 * inference / minutes if minutes else float("nan"),
                        "Input_Windows": counts[run], "Minutes_of_Output": minutes})
                    collected[scoring]["checks"].append({
                        "Dataset": dataset, "Subject": subject, "Model": LABELS[run], "Run": run,
                        "Recordings_Used": len([r for r in recs if r.index in series[run][0]]),
                        "Recordings_Read": len(recs), "Input_Windows": counts[run], **subject_checks[run]})
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print(f"{dataset}: {len({r['Subject'] for r in collected['fv2']['rows'] if r['Dataset'] == dataset})} "
              "subjects scored", flush=True)

    if not collected["fv2"]["rows"]:
        raise SystemExit("No outputs found; check PROPOSED_ROOT, CORRENCODER_ROOT and RESPDIFF_ROOT.")
    for scoring in SCORINGS:
        write_results(scoring, collected[scoring], flops, skipped, device)
    print(f"\nSkipped: {len(skipped)}; results under {OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()

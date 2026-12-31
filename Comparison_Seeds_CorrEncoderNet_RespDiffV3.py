"""Comparison_Seeds_CorrEncoderNet_RespDiffV3: the proposed model (each seed on its own) against CorrEncoderNet
(261106) and RespDiff v3, with MAE, PCC, inference time and FLOPs (nothing is trained; F5 once).

Models (single models; no ensemble)
  Proposed seed 0 / 1 / 2  Proposed_Model_fv, condition A (targets as recorded), every fold model's stored test
                           outputs, each seed on its own
  CorrEncoderNet (261106)  the stored models of 261106_DeepCorrencoder_PaperStyle_All\\Deep_Correncoder; their outputs
                           on their cached windows as the 261228 comparisons made and kept them
                           (261228_ICML_Comparison_v2 or _v1\\Predictions_DeepCorrEncoder)
  RespDiff v3              the Baseline outputs of RespDiff_AllDatasets_v3 (run tag below), put back on the recording
                           time axis with the functions of 261108_Wavefom_Comparison_v6 (copied unchanged)
Windows: every model is scored on the parts of the recordings its outputs cover; the parts without an output are
left out and the rest joined before the 60 s windows are cut. CorrEncoderNet kept only the 10 s windows that passed
its quality check and RespDiff v3 only some 32 s windows; where its stored windows lie is found by matching their
stored references to the recording (|r| >= 0.98).
Scoring (the reference and rules of Comparison_fv2_fv3 / Comparison_Final, copied unchanged): RespDiff's
reference (30 Hz, 1 Hz low-pass, [0, 1] per 5 s), outputs low-passed at 1 Hz, 60 s windows every 20 s where the
reference is measurable; MAE_FFT = mean |FFT rate error|; PCC_plain = Pearson r in the window (no alignment);
PCC_fv2 = Pearson r after one sign and lag (<= 3 s) alignment per recording; subject = mean of its windows.
Efficiency (every network counted and timed here, on zero inputs; weights do not change either):
  FLOPs     2 per multiply-add of every convolution, linear and recurrent layer per input window (RespDiff v3: its
            denoiser x the run's sampling steps) x the subject's input windows
  time      TIMING = True: on the GPU (TIMING_DEVICE "auto") or the CPU ("cpu"); the subject's window count, the batch
            of each model's own code (Proposed 48; CorrEncoderNet 32 with mixed precision on the GPU; RespDiff v3 32,
            one batch per dataset timed and scaled by the subject's windows; one window on the CPU), outputs back to
            the CPU, 1 warm-up, median of 3. The GPU memory used by other programs and the other GPU processes are
            written next to every subject: run it while no training uses the GPU.
  Both per minute of the PPG the model's outputs cover.
Statistics: Friedman per dataset and Wilcoxon signed-rank per pair (Bonferroni) on the subjects every model has,
for MAE, both PCCs and the inference time (the FLOPs are fixed per model and not tested).
Issue subjects left out; subjects in the order of the final tables (CapnoBase, BIDMC, In-House as IH-<number>).

Results (OUTPUT_ROOT = D:\\PPG2RSP_RRWaveNet_Inspired\\Comparison_Seeds_CorrEncoderNet_RespDiffV3):
  CSV\\ (written first) and Comparison_Seeds_CorrEncoderNet_RespDiffV3.xlsx: Summary, Subjects, Subjects_Long,
  Friedman, Posthoc, Efficiency, Windows, Data_Check, Skipped, Settings; Figures\\MAE.png, PCC_plain.png, PCC_fv2.png
"""
import csv
import itertools
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from scipy.signal import butter, correlate, filtfilt, resample, resample_poly
from scipy.stats import friedmanchisquare, wilcoxon

# --- copied unchanged from Comparison_fv2_fv3.py ---
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
PROPOSED_ROOT = WORKSPACE / "Proposed_Model_fv"
CAPNOBASE_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Opendata\Capnobase\data\csv"
BIDMC_MAT = (r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\bidmc-ppg-and-respiration-dataset-1.0.0"
             r"\bidmc-ppg-and-respiration-dataset-1.0.0\bidmc_data.mat")
STEAM2_PPG_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\PPG\2back_raw_v2"
STEAM2_RSP_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\RSP\2back_raw_v2"
ISSUE_SUBJECTS = {"BIDMC": ("27",), "CapnoBase": ("0115",), "STEAM2": ("12_YJJ", "22_LMS", "26_CKK")}
PCC_MAX_LAG_SEC = 3.0  # fv2: largest time lag of the PCC alignment (0: sign only)
TIMING_REPEATS = 3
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
kernel_size = 150
padding = 20


def fill_missing(signal: np.ndarray) -> Tuple[np.ndarray, int]:
    """Missing samples (NaN) interpolated linearly; returns the count."""
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    bad = ~np.isfinite(x)
    if bad.any() and not bad.all():
        index = np.arange(x.size)
        x = x.copy()
        x[bad] = np.interp(index[bad], index[~bad], x[~bad])
    return x, int(bad.sum())


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or a.std() <= 1e-12 or b.std() <= 1e-12:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])
FS = 30
SEGMENT_SEC = 5
LOWPASS_HZ = 1.0
LOWPASS_ORDER = 8
LOWPASS_B, LOWPASS_A = butter(LOWPASS_ORDER, LOWPASS_HZ / (0.5 * FS), btype="low", analog=False)
RR_WINDOW = 60 * FS
RR_HOP = 20 * FS


def respiratory_rate(signal: np.ndarray, sampling_rate: float = FS) -> float:
    """Largest positive-frequency FFT component x 60 (breaths/min)."""
    magnitude = np.abs(np.fft.fft(signal))
    freq = np.fft.fftfreq(len(signal), d=1 / sampling_rate)
    positive = freq > 0
    return float(freq[positive][np.argmax(magnitude[positive])] * 60)
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
KEYS = {"STEAM2": "steam2", "BIDMC": "bidmc", "CapnoBase": "capnobase"}
DEFAULT_FS = {"capnobase": 300.0, "bidmc": 125.0, "steam2": 200.0}  # as the codes of the models
ALL = "All datasets"
PROPOSED_FS, PROPOSED_WINDOW = int(TARGET_FS), int(10 * TARGET_FS)
RD_SEGMENT_LEN = int(FS * SEGMENT_SEC)  # 5 s at 30 Hz (SEGMENT_LEN of RespDiff)
EVAL_WINDOW, EVAL_HOP = int(RR_WINDOW), int(RR_HOP)  # fv2: 60 s and 20 s at 30 Hz (RespDiff)
MAX_LAG = int(round(PCC_MAX_LAG_SEC * FS))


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
BAR_EDGE, ERROR_COLOR, BRACKET_COLOR, FRAME_COLOR, GRID_COLOR = "#333333", "#444444", "#555555", "#a0a0a0", "#eeeeee"
FONT = ["Arial", "DejaVu Sans"]


# --- V6: copied unchanged from 261108_Wavefom_Comparison_v6.py
# (executed in its own module 'v6_respdiff_v3'; RespDiff v3 windows put back on the time axis) ---
V6_SOURCE = r'''
import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, resample, resample_poly, savgol_filter, sosfiltfilt
RESPDIFF_MODE = "baseline"  # only the Baseline outputs of RespDiff v3 are used
RESPDIFF_FOLDERS = {"CapnoBase": "CapnoBase", "BIDMC": "BIDMC", "STEAM2": "STEAM"}  # v3's dataset folders
RESPDIFF_FS = {"capnobase": 125, "bidmc": 125, "steam2": 200}  # v3's target_fs
RESPDIFF_WINDOW_SEC, RESPDIFF_STRIDE_SEC = 32.0, 16.0  # v3's WINDOW_SEC / STRIDE_SEC
RESPDIFF_MATCH_MIN_R = 0.98  # a stored window is placed when its reference matches a recording window this well
DATASET_KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam2"}
DATASET_CONFIGS = {
    "capnobase": {
        "label": "CapnoBase",
        "data_path": r"D:\STEAM\Multimodal_prediction\PPG-RSP\Opendata\Capnobase\data\csv",
        "default_fs": 300,
    },
    "bidmc": {
        "label": "BIDMC",
        "data_path": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed"
            r"\bidmc-ppg-and-respiration-dataset-1.0.0"
            r"\bidmc-ppg-and-respiration-dataset-1.0.0\bidmc_data.mat"
        ),
        "default_fs": 125,
    },
    "steam2": {
        "label": "STEAM2",
        "ppg_dir": r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\PPG\2back_raw_v2",
        "rsp_dir": r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\RSP\2back_raw_v2",
        "default_fs": 200,
    },
}
STEAM2_CHANNELS = {"PPG": ("PPG", "PLETH", "BVP"), "RSP": ("RSP", "RESP", "RESPIRATION", "BELT")}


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


@dataclass
class Track:
    """A waveform on the GT time axis: sample i lies at offset_sec + i / fs
    seconds of the GT; NaN = no output."""

    values: np.ndarray
    fs: float
    offset_sec: float = 0.0

    def at(self, times: np.ndarray) -> np.ndarray:
        index = np.round((np.asarray(times) - self.offset_sec) * self.fs).astype(np.int64)
        inside = (index >= 0) & (index < len(self.values))
        out = np.full(index.shape, np.nan)
        out[inside] = self.values[index[inside]]
        return out


def v3_sanitize_signal(sig):
    sig = np.asarray(sig, dtype=np.float64).squeeze()
    if sig.ndim != 1:
        sig = sig.reshape(-1)
    if sig.size == 0:
        return sig.astype(np.float64)
    finite_mask = np.isfinite(sig)
    if not finite_mask.any():
        return np.zeros_like(sig, dtype=np.float64)
    fill_value = float(np.median(sig[finite_mask]))
    sig = sig.copy()
    sig[~finite_mask] = fill_value
    return sig.astype(np.float64)


def v3_bandpass_filter(sig, fs, low=0.1, high=0.5, order=3):
    sig = v3_sanitize_signal(sig)
    if sig.size < max(32, order * 6 + 1):
        return sig.astype(np.float32)
    nyq = 0.5 * float(fs)
    low = max(float(low), 1e-5)
    high = min(float(high), nyq * 0.99)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return sig.astype(np.float32)
    try:
        sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
        return sosfiltfilt(sos, sig).astype(np.float32)
    except Exception:
        return sig.astype(np.float32)


def v3_valid_odd_window(length, desired):
    if length < 5:
        return None
    win = int(max(5, desired))
    if win % 2 == 0:
        win += 1
    max_win = length if length % 2 == 1 else length - 1
    win = min(win, max_win)
    if win < 5:
        return None
    return win


def v3_smooth_signal(sig, fs, smooth_sec=0.20, polyorder=3):
    sig = v3_sanitize_signal(sig).astype(np.float32)
    if sig.size < 5:
        return sig
    desired = int(round(float(smooth_sec) * float(fs)))
    win = v3_valid_odd_window(sig.size, desired)
    if win is None:
        return sig
    use_poly = min(int(polyorder), win - 1)
    if use_poly < 1:
        return sig
    try:
        return savgol_filter(sig, window_length=win, polyorder=use_poly, mode="interp").astype(np.float32)
    except Exception:
        return sig


def v3_maybe_resample(sig, orig_fs, target_fs):
    sig = v3_sanitize_signal(sig).astype(np.float32)
    if int(round(orig_fs)) == int(round(target_fs)):
        return sig
    target_len = int(round(len(sig) * float(target_fs) / float(orig_fs)))
    target_len = max(target_len, 1)
    return resample(sig, target_len).astype(np.float32)


def v3_resample_signal_poly(sig, src_fs, dst_fs):
    sig = v3_sanitize_signal(sig)
    src_fs = int(round(float(src_fs)))
    dst_fs = int(round(float(dst_fs)))
    if src_fs <= 0 or dst_fs <= 0:
        raise ValueError(f"Invalid sampling rate: src={src_fs}, dst={dst_fs}")
    if sig.size == 0 or src_fs == dst_fs:
        return sig.astype(np.float32)
    factor = math.gcd(src_fs, dst_fs)
    return resample_poly(sig, dst_fs // factor, src_fs // factor).astype(np.float32)


def v3_instance_normalize(x):
    x = np.asarray(x, dtype=np.float32)
    std = float(np.std(x))
    return ((x - np.mean(x)) / (std if std >= 1e-6 else 1.0)).astype(np.float32)


def v3_postprocess_true_window(sig, fs):
    sig = v3_bandpass_filter(sig, fs, 0.10, 0.50)
    sig = v3_smooth_signal(sig, fs, smooth_sec=0.10, polyorder=3)
    return sig.astype(np.float32)


def v3_signal_and_fs(path: Path) -> Tuple[np.ndarray, float]:
    """v3's STEAM reader: the first variable of the MAT file, its data and srate."""
    payload = _first_mat_payload(sio.loadmat(path))
    signal = v3_sanitize_signal(_unwrap_mat(payload["data"]))
    srate = float(np.asarray(_unwrap_mat(payload["srate"])).squeeze())
    if not np.isfinite(srate) or srate <= 0:
        raise ValueError(f"Invalid srate: {srate}")
    return signal, srate
_BIDMC_MAT: Dict[str, dict] = {}
RESPDIFF_PLACEMENT: List[dict] = []  # per subject: how its stored windows were placed (sheet RespDiff_Placement)


def v3_sources(dataset_key: str, subject: str) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """v3's (source name, PPG, target) of a subject at v3's rate, in v3's order: CapnoBase CSV (resampled to
    125 Hz), BIDMC (125 Hz), STEAM: every PPG / RSP file pair of the subject folder (common stems, sorted;
    resampled to 200 Hz)."""
    cfg = DATASET_CONFIGS[dataset_key]
    fs = RESPDIFF_FS[dataset_key]
    if dataset_key == "capnobase":
        csv_dir = Path(cfg["data_path"])
        signal = pd.read_csv(csv_dir / f"{subject}_8min_signal.csv")
        param = pd.read_csv(csv_dir / f"{subject}_8min_param.csv")
        orig_fs = int(param["samplingrate_pleth"].values[0])
        return [(subject, v3_maybe_resample(signal["pleth_y"].values.astype(np.float32), orig_fs, fs),
                 v3_maybe_resample(signal["co2_y"].values.astype(np.float32), orig_fs, fs))]
    if dataset_key == "bidmc":
        path = str(cfg["data_path"])
        if path not in _BIDMC_MAT:
            _BIDMC_MAT[path] = sio.loadmat(path)
        record = _BIDMC_MAT[path]["data"][0][int(subject) - 1]
        ppg = np.array(record["ppg"][0, 0]["v"]).squeeze()
        imp = np.array(record["ref"][0, 0]["resp_sig"][0, 0]["imp"][0, 0]["v"]).squeeze()
        return [(subject, ppg, imp)]
    ppg_dir, rsp_dir = Path(cfg["ppg_dir"]) / subject, Path(cfg["rsp_dir"]) / subject
    common = sorted({p.stem for p in ppg_dir.glob("*.mat")} & {p.stem for p in rsp_dir.glob("*.mat")})
    out = []
    for stem in common:
        ppg, ppg_fs = v3_signal_and_fs(ppg_dir / f"{stem}.mat")
        rsp, rsp_fs = v3_signal_and_fs(rsp_dir / f"{stem}.mat")
        out.append((stem, v3_resample_signal_poly(ppg, ppg_fs, fs), v3_resample_signal_poly(rsp, rsp_fs, fs)))
    return out


def v3_candidate_windows(dataset_key: str, subject: str, fs: int) -> Tuple[List[dict], Dict[str, int]]:
    """Every 32 s window (16 s apart) of v3's target of the subject, before v3's quality check: source,
    start (s) and the reference as v3 stored it for a test window (instance-normalized, post-processed)."""
    candidates, lengths = [], {}
    win, stride = int(round(RESPDIFF_WINDOW_SEC * fs)), int(round(RESPDIFF_STRIDE_SEC * fs))
    for name, ppg, target in v3_sources(dataset_key, subject):
        ppg = v3_sanitize_signal(ppg).astype(np.float32)
        target = v3_sanitize_signal(target).astype(np.float32)
        m = min(len(ppg), len(target))
        if m < win:
            continue
        target_f = v3_bandpass_filter(target[:m], fs, 0.1, 0.5)
        lengths[name] = m
        for start in range(0, m - win + 1, stride):
            reference = v3_postprocess_true_window(v3_instance_normalize(target_f[start:start + win]), fs)
            candidates.append({"source": name, "start": start, "reference": reference})
    return candidates, lengths


def place_windows(stored_references: np.ndarray, candidates: List[dict]) -> List[Tuple[Optional[int], float]]:
    """Every stored window: the recording window whose reference it is (|r| >= RESPDIFF_MATCH_MIN_R, in
    order; None when none matches)."""
    placed, first = [], 0
    for reference in stored_references:
        best_k, best_r = None, 0.0
        for k in range(first, len(candidates)):
            if len(candidates[k]["reference"]) != len(reference):
                continue
            r = abs(pearson(reference, candidates[k]["reference"]))
            if np.isfinite(r) and r > best_r:
                best_k, best_r = k, r
                if r > 0.9999:
                    break
        if best_k is not None and best_r >= RESPDIFF_MATCH_MIN_R:
            placed.append((best_k, best_r))
            first = best_k + 1
        else:
            placed.append((None, best_r))
    return placed


def respdiff_run_dir(base: Path, run_tag: str) -> Optional[Path]:
    """{base}\\{run tag} when it has Predictions, else the run folder with the most prediction files."""
    if (base / run_tag / "Predictions").is_dir():
        return base / run_tag
    runs = sorted(p for p in base.glob("*") if (p / "Predictions").is_dir()) if base.is_dir() else []
    if not runs:
        return None
    best = max(runs, key=lambda p: len(list((p / "Predictions").glob("*_predictions.npz"))))
    print(f"  RespDiff: {base / run_tag} not found; using {best}")
    return best


def respdiff_files(args: argparse.Namespace, dataset: str) -> Dict[str, Path]:
    """Subject -> RespDiff v3 prediction file with Baseline outputs: RespDiff_AllDatasets_v3, then (CapnoBase)
    the 261108 run, which wins for a subject in both."""
    roots = [Path(args.respdiff_root)]
    if dataset == "CapnoBase":
        roots.append(Path(args.respdiff_capnobase_root))
    files = {}
    for root in roots:
        run_dir = respdiff_run_dir(root / RESPDIFF_FOLDERS[dataset], args.respdiff_run_tag)
        if run_dir is None:
            continue
        for path in sorted((run_dir / "Predictions").glob("*_predictions.npz")):
            files[path.name[: -len("_predictions.npz")]] = path
    return files


def respdiff_tracks(dataset: str, subject: str, path: Path) -> Dict[str, Track]:
    """Recording name (as read_recordings names it) -> RespDiff v3 Baseline track on its time axis."""
    key = DATASET_KEYS[dataset]
    info = {"Dataset": dataset, "Subject": subject, "File": str(path)}
    try:
        with np.load(path, allow_pickle=False) as data:
            if f"{RESPDIFF_MODE}_processed" not in data.files or "true" not in data.files:
                raise KeyError(f"{RESPDIFF_MODE}_processed / true not in the file")
            fs = int(data["fs"]) if "fs" in data.files else RESPDIFF_FS[key]
            outputs = data[f"{RESPDIFF_MODE}_processed"].astype(np.float64)
            stored = data["true"].astype(np.float64)
        candidates, lengths = v3_candidate_windows(key, subject, fs)
    except Exception as exc:
        RESPDIFF_PLACEMENT.append({**info, "Note": f"not used: {type(exc).__name__}: {exc}"})
        print(f"  RespDiff {dataset} {subject}: not used ({exc})")
        return {}
    placed = place_windows(stored, candidates)
    rs = np.array([r for k, r in placed if k is not None])
    n_win = outputs.shape[1] if outputs.ndim == 2 else 0
    weight = 0.05 + 0.95 * (1.0 - np.abs(np.linspace(-1.0, 1.0, n_win)))
    sums = {name: np.zeros(n) for name, n in lengths.items()}
    weights = {name: np.zeros(n) for name, n in lengths.items()}
    for (k, _), output in zip(placed, outputs):
        if k is None:
            continue
        c = candidates[k]
        z = (output - np.mean(output)) / (np.std(output) + 1e-8)
        end = min(c["start"] + len(z), lengths[c["source"]])
        sums[c["source"]][c["start"]:end] += (weight * z)[: end - c["start"]]
        weights[c["source"]][c["start"]:end] += weight[: end - c["start"]]
    sessions = {}
    for name in lengths:
        if weights[name].any():
            with np.errstate(invalid="ignore", divide="ignore"):
                sessions[name] = np.where(weights[name] > 0, sums[name] / weights[name], np.nan)
    tracks = {}
    if key == "steam2":
        # read_recordings cuts every STEAM2 session at its EEGLAB boundary events: {session}_piece{k}
        cfg = DATASET_CONFIGS[key]
        for name, values in sessions.items():
            try:
                ppg = read_eeglab_channel(Path(cfg["ppg_dir"]) / subject / f"{name}.mat", "PPG", cfg["default_fs"])
                rsp = read_eeglab_channel(Path(cfg["rsp_dir"]) / subject / f"{name}.mat", "RSP", cfg["default_fs"])
            except Exception as exc:
                print(f"  RespDiff {dataset} {subject} {name}: pieces not read ({exc})")
                continue
            ppg_sec, rsp_sec = ppg["signal"].size / ppg["fs"], rsp["signal"].size / rsp["fs"]
            cuts = sorted({b / ppg["fs"] for b in ppg["boundaries"]} | {b / rsp["fs"] for b in rsp["boundaries"]})
            edges = [0.0] + [c for c in cuts if 0.0 < c < min(ppg_sec, rsp_sec)] + [min(ppg_sec, rsp_sec)]
            piece = 0
            for start, end in zip(edges[:-1], edges[1:]):
                n_ppg = int(round(end * ppg["fs"])) - int(round(start * ppg["fs"]))
                n_rsp = int(round(end * rsp["fs"])) - int(round(start * rsp["fs"]))
                if n_ppg > 0 and n_rsp > 0:
                    piece += 1
                    tracks[f"{name}_piece{piece}"] = Track(values, fs, -start)
    else:
        tracks = {name: Track(values, fs) for name, values in sessions.items()}
    RESPDIFF_PLACEMENT.append({
        **info, "FS": fs, "Stored_Windows": len(placed), "Placed_Windows": int(len(rs)),
        "Recording_Windows": len(candidates), "Min_Match_r": float(rs.min()) if rs.size else math.nan,
        "Median_Match_r": float(np.median(rs)) if rs.size else math.nan,
        "Sources": ", ".join(sessions), "Recordings": ", ".join(tracks),
        "Note": "" if len(rs) == len(placed) else f"{len(placed) - len(rs)} stored windows not placed (left out)"})
    if len(rs) < len(placed):
        print(f"  RespDiff {dataset} {subject}: {len(placed) - len(rs)} of {len(placed)} windows not placed")
    return tracks


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 3 or a.std() <= 1e-12 or b.std() <= 1e-12:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def inside(cycles: List[dict], t0: float, t1: float) -> List[dict]:
    return [c for c in cycles if c["start"] >= t0 and c["end"] <= t1]
'''


# --- V3NET: copied unchanged from 261108_RespDiff_CapnoBase_Baseline_v3.py
# (executed in its own module 'v3_respdiff_net'; the RespDiff v3 network, for its FLOPs and timing) ---
V3NET_SOURCE = r'''
import torch
import torch.nn as nn
import torch.nn.functional as F
DIFF_TIMESTEPS = 1000
SAMPLE_STEPS = 200
EPOCHS = 150
BATCH_SIZE = 32
MIN_EPOCHS = 25
PATIENCE = 25
MODE_CONFIGS = {
    "baseline": {
        "label": "Baseline",
        "input_features": ["low"],
        "base_dim": 32,
        "rnn_hidden": 128,
        "dropout": 0.05,
        "feature_dropout": 0.0,
        "lr": 2e-4,
        "weight_decay": 1e-3,
        "lambda_spec": 0.05,
        "lambda_wave": 0.10,
        "lambda_corr": 0.05,
        "lambda_grad": 0.04,
        "lambda_smooth": 0.02,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "min_epochs": MIN_EPOCHS,
        "patience": PATIENCE,
        "sample_steps": SAMPLE_STEPS,
        "color": "tab:blue",
    },
    "proposed": {
        "label": "Proposed",
        "input_features": ["low", "high", "env", "freq"],
        "base_dim": 24,
        "rnn_hidden": 96,
        "dropout": 0.20,
        "feature_dropout": 0.25,
        "lr": 1e-4,
        "weight_decay": 2e-3,
        "lambda_spec": 0.05,
        "lambda_wave": 0.15,
        "lambda_corr": 0.08,
        "lambda_grad": 0.06,
        "lambda_smooth": 0.03,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "min_epochs": 30,
        "patience": 20,
        "sample_steps": SAMPLE_STEPS,
        "color": "tab:red",
    },
}


class CNNEncoder(nn.Module):
    def __init__(self, in_channels, base_dim=32, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, base_dim, kernel_size=15, padding=7),
            nn.GroupNorm(1, base_dim),
            nn.Mish(),
            nn.Dropout(dropout),
            nn.Conv1d(base_dim, base_dim, kernel_size=15, padding=7),
            nn.GroupNorm(1, base_dim),
            nn.Mish(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DenoiserV6(nn.Module):
    def __init__(self, ppg_channels=1, base_dim=32, rnn_hidden=128, dropout=0.0, feature_dropout=0.0):
        super().__init__()
        self.feature_dropout = feature_dropout
        self.ppg_enc = CNNEncoder(ppg_channels, base_dim, dropout=dropout)
        self.rsp_enc = CNNEncoder(1, base_dim, dropout=dropout)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.Mish(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
        )
        self.lstm = nn.LSTM(
            base_dim * 2 + 64,
            rnn_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.out_head = nn.Sequential(
            nn.Linear(rnn_hidden * 2, rnn_hidden),
            nn.Mish(),
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden, 1),
        )

    def _drop_aux_features(self, x):
        if not self.training or self.feature_dropout <= 0.0 or x.shape[1] <= 1:
            return x
        keep_mask = (
            torch.rand((x.shape[0], x.shape[1] - 1, 1), device=x.device)
            > self.feature_dropout
        ).float()
        x = x.clone()
        x[:, 1:, :] = x[:, 1:, :] * keep_mask
        return x

    def forward(self, y_t, t, x_ppg):
        x_ppg = self._drop_aux_features(x_ppg)
        f_ppg = self.ppg_enc(x_ppg)
        f_rsp = self.rsp_enc(y_t)
        t_emb = self.time_mlp(t.float().view(-1, 1) / 1000.0)
        t_emb = t_emb.unsqueeze(-1).repeat(1, 1, y_t.shape[2])
        feat = torch.cat([f_ppg, f_rsp, t_emb], dim=1).permute(0, 2, 1)
        rnn_out, _ = self.lstm(feat)
        return self.out_head(rnn_out).permute(0, 2, 1)


class RespDiffHilbert(nn.Module):
    def __init__(self, denoiser, timesteps=1000):
        super().__init__()
        self.denoiser = denoiser
        self.timesteps = timesteps

        beta = torch.linspace(1e-4, 0.02, timesteps)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)

        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))

    @staticmethod
    def _first_diff(x):
        return x[:, :, 1:] - x[:, :, :-1]

    @staticmethod
    def _second_diff(x):
        return x[:, :, 2:] - 2.0 * x[:, :, 1:-1] + x[:, :, :-2]

    def _pearson_loss(self, pred, target):
        pred = pred.squeeze(1)
        target = target.squeeze(1)
        pred_c = pred - pred.mean(dim=1, keepdim=True)
        target_c = target - target.mean(dim=1, keepdim=True)
        cov = torch.sum(pred_c * target_c, dim=1)
        pred_pow = torch.sum(pred_c ** 2, dim=1)
        target_pow = torch.sum(target_c ** 2, dim=1)
        corr = cov / (torch.sqrt(pred_pow * target_pow) + 1e-6)
        return 1.0 - torch.mean(corr)

    def loss_components(
        self,
        y_0,
        x_ppg,
        lambda_spec=0.05,
        lambda_wave=0.10,
        lambda_corr=0.05,
        lambda_grad=0.04,
        lambda_smooth=0.02,
    ):
        t = torch.randint(0, self.timesteps, (y_0.shape[0],), device=y_0.device).long()
        noise = torch.randn_like(y_0)

        sqrt_ab_t = self.sqrt_alpha_bar[t].view(-1, 1, 1)
        sqrt_1m_ab_t = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1)
        y_t = sqrt_ab_t * y_0 + sqrt_1m_ab_t * noise

        pred_noise = self.denoiser(y_t, t, x_ppg)
        l_diff = F.mse_loss(pred_noise, noise)

        y0_recon = (y_t - sqrt_1m_ab_t * pred_noise) / (sqrt_ab_t + 1e-6)
        y0_recon = torch.clamp(y0_recon, -5.0, 5.0)

        y0_fft = torch.fft.rfft(y_0, dim=-1).abs()
        y0_recon_fft = torch.fft.rfft(y0_recon, dim=-1).abs()
        l_spec = F.mse_loss(torch.log1p(y0_recon_fft), torch.log1p(y0_fft))

        l_wave = F.smooth_l1_loss(y0_recon, y_0)
        l_corr = self._pearson_loss(y0_recon, y_0)
        l_grad = F.smooth_l1_loss(self._first_diff(y0_recon), self._first_diff(y_0))
        l_smooth = F.smooth_l1_loss(self._second_diff(y0_recon), self._second_diff(y_0))

        total = (
            l_diff
            + lambda_spec * l_spec
            + lambda_wave * l_wave
            + lambda_corr * l_corr
            + lambda_grad * l_grad
            + lambda_smooth * l_smooth
        )
        return total, {
            "total": float(total.detach().item()),
            "diff": float(l_diff.detach().item()),
            "spec": float(l_spec.detach().item()),
            "wave": float(l_wave.detach().item()),
            "corr": float(l_corr.detach().item()),
            "grad": float(l_grad.detach().item()),
            "smooth": float(l_smooth.detach().item()),
        }

    @torch.no_grad()
    def sample(self, x_ppg, sample_steps=200):
        y = torch.randn((x_ppg.shape[0], 1, x_ppg.shape[2]), device=x_ppg.device)
        step_ids = torch.linspace(
            self.timesteps - 1,
            0,
            steps=min(sample_steps, self.timesteps),
            device=x_ppg.device,
        ).long()
        step_ids = torch.unique_consecutive(step_ids)

        for idx, step in enumerate(step_ids):
            i = int(step.item())
            t = torch.full((x_ppg.shape[0],), i, device=x_ppg.device, dtype=torch.long)
            pred_noise = self.denoiser(y, t, x_ppg)

            ab_t = self.alpha_bar[i].view(1, 1, 1)
            x0_pred = (y - torch.sqrt(1.0 - ab_t) * pred_noise) / (torch.sqrt(ab_t) + 1e-8)
            x0_pred = torch.clamp(x0_pred, -5.0, 5.0)

            if idx == len(step_ids) - 1:
                y = x0_pred
            else:
                prev_i = int(step_ids[idx + 1].item())
                ab_prev = self.alpha_bar[prev_i].view(1, 1, 1)
                y = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1.0 - ab_prev) * pred_noise

        return y
'''


# --- CE106: copied unchanged from 261106_DeepCorrencoder_PaperStyle_Final.py
# (executed in its own module 'ce106_filters'; the 261106 network and target filter) ---
CE106_SOURCE = r'''
from math import gcd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfiltfilt
FS_METRIC = 125
WIN_SEC = 10.0
STRIDE_SEC = 10.0
BATCH_SIZE = 32
FILTERS = [16, 32, 64]
K_SIZES = [31, 15, 7]
STEM_DROPOUT = 0.10
BLOCK_DROPOUT = 0.25
FUSION_DROPOUT = 0.20
USE_AMP = True


def sanitize_signal(sig):
    sig = np.asarray(sig, dtype=np.float64).squeeze()
    if sig.ndim != 1:
        sig = sig.reshape(-1)
    if sig.size == 0:
        return sig.astype(np.float64)

    finite_mask = np.isfinite(sig)
    if not finite_mask.any():
        return np.zeros_like(sig, dtype=np.float64)

    fill_value = float(np.median(sig[finite_mask]))
    sig = sig.copy()
    sig[~finite_mask] = fill_value
    return sig.astype(np.float64)


def bandpass(sig, fs, low, high, order=3):
    sig = sanitize_signal(sig)
    if sig.size < max(32, order * 12):
        return sig.copy()

    nyq = 0.5 * float(fs)
    low = max(float(low), 1e-5)
    high = min(float(high), nyq * 0.99)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return sig.copy()

    try:
        sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
        return sosfiltfilt(sos, sig).astype(np.float64)
    except ValueError:
        return sig.copy()


def maybe_resample(sig, src_fs, dst_fs):
    sig = sanitize_signal(sig)
    src_fs = int(round(float(src_fs)))
    dst_fs = int(round(float(dst_fs)))
    if src_fs <= 0 or dst_fs <= 0:
        raise ValueError(f"Invalid sampling rate: src={src_fs}, dst={dst_fs}")
    if sig.size == 0 or src_fs == dst_fs:
        return sig.astype(np.float64)

    factor = gcd(src_fs, dst_fs)
    up = dst_fs // factor
    down = src_fs // factor
    return resample_poly(sig, up, down).astype(np.float64)


def init_weights(module):
    if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel, dropout=0.2):
        super().__init__()
        padding = kernel // 2
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size=kernel, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size=kernel, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.shortcut = nn.Conv1d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity()
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class SingleEncoder(nn.Module):
    def __init__(self, n_in, filters, k_sizes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_in, filters[0], kernel_size=15, stride=4, padding=5),
            nn.BatchNorm1d(filters[0]),
            nn.GELU(),
            nn.Dropout(STEM_DROPOUT),
        )
        self.enc1 = ConvBlock(filters[0], filters[0], k_sizes[0], BLOCK_DROPOUT)
        self.enc2 = ConvBlock(filters[0], filters[1], k_sizes[1], BLOCK_DROPOUT)
        self.enc3 = ConvBlock(filters[1], filters[2], k_sizes[2], BLOCK_DROPOUT)

    def forward(self, x):
        stem = self.stem(x)
        e1 = self.enc1(stem)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        return stem, e3


class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel, dropout=0.2):
        super().__init__()
        padding = kernel // 2
        self.conv = nn.Conv1d(in_c, out_c, kernel_size=kernel, padding=padding)
        self.bn = nn.BatchNorm1d(out_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.act(self.bn(self.conv(x))))


class CorrEncoderNet(nn.Module):
    def __init__(self, n_primary_channels=1, n_aux_channels=0):
        super().__init__()
        filters = FILTERS
        k_sizes = K_SIZES
        self.n_primary_channels = n_primary_channels
        self.n_aux_channels = n_aux_channels

        self.encoder_primary = SingleEncoder(n_primary_channels, filters, k_sizes)
        if n_aux_channels > 0:
            self.encoder_aux = SingleEncoder(n_aux_channels, filters, k_sizes)
            fusion_in = filters[2] * 2
        else:
            self.encoder_aux = None
            fusion_in = filters[2]

        self.fusion = nn.Sequential(
            nn.Conv1d(fusion_in, filters[2], kernel_size=1),
            nn.BatchNorm1d(filters[2]),
            nn.GELU(),
            nn.Dropout(FUSION_DROPOUT),
        )
        self.dec1 = DecoderBlock(filters[2], filters[1], k_sizes[2], BLOCK_DROPOUT)
        self.dec2 = DecoderBlock(filters[1], filters[0], k_sizes[1], BLOCK_DROPOUT)
        self.dec3 = DecoderBlock(filters[0], filters[0], k_sizes[0], BLOCK_DROPOUT)
        self.head = nn.ConvTranspose1d(filters[0], 1, kernel_size=15, stride=4, padding=5)
        self.apply(init_weights)

    def forward(self, x_primary, x_aux=None):
        stem_primary, feat_primary = self.encoder_primary(x_primary)
        if self.encoder_aux is not None:
            if x_aux is None:
                raise ValueError("x_aux is required when n_aux_channels > 0.")
            _, feat_aux = self.encoder_aux(x_aux)
            fused_input = torch.cat([feat_primary, feat_aux], dim=1)
        else:
            fused_input = feat_primary

        fused = self.fusion(fused_input)
        dec = self.dec3(self.dec2(self.dec1(fused)))
        out = self.head(dec + stem_primary)
        if out.shape[-1] != x_primary.shape[-1]:
            out = F.interpolate(out, size=x_primary.shape[-1], mode="linear", align_corners=False)
        return out
'''


# ===========================================================================
# Comparison_Proposed5_AltBaselines
# ===========================================================================
NAME = "Comparison_Seeds_CorrEncoderNet_RespDiffV3"
OUTPUT_ROOT = WORKSPACE / NAME
PROPOSED_SEEDS = (0, 1, 2)  # Proposed_Model_fv, condition A
# CorrEncoderNet (261106): the outputs of its stored models kept by the 261228 comparisons (first found is used)
CORRENCODERNET_MODELS = WORKSPACE / "261106_DeepCorrencoder_PaperStyle_All" / "Deep_Correncoder"
CORRENCODERNET_RUNS = (WORKSPACE / "261228_ICML_Comparison_v2", WORKSPACE / "261228_ICML_Comparison_v1")
MATCH_MIN_R = 0.98  # a stored CorrEncoderNet window is placed where its stored reference matches this well
RESPDIFF_V3_ROOT = WORKSPACE / "RespDiff_AllDatasets_v3"
RESPDIFF_V3_RUN_TAG = "preset_balanced_e90_ss80_ve2_tr2_va2_te1_mtr240_mva160"
RESPDIFF_V3_SAMPLE_STEPS = 80  # ss80 of the run tag
TIMING = True  # True: inference times measured here (run while no training uses the GPU); False: not measured
TIMING_DEVICE = "auto"  # "auto": the GPU when PyTorch finds one, else the CPU; "cpu": the CPU only
PROPOSED_BATCH = 48  # as Comparison_Final; CorrEncoderNet and RespDiff v3: the batch of their own code (32)
OTHER_GPU_WARNING_GB = 0.3  # GPU memory used by other programs above which a warning is printed
DATASET_ORDER = ("CapnoBase", "BIDMC", "STEAM2")  # the order of the final tables
DATASET_LABEL = {"CapnoBase": "CapnoBase", "BIDMC": "BIDMC", "STEAM2": "In-House"}
SUBJECT_ORDER = {
    "CapnoBase": (9, 15, 16, 18, 23, 28, 29, 30, 31, 32, 35, 38, 103, 104, 105, 121, 122, 123, 125, 127, 128, 133,
                  134, 142, 147, 148, 149, 150, 309, 311, 312, 313, 322, 325, 328, 329, 330, 331, 332, 333, 370),
    "BIDMC": tuple(n for n in range(1, 54) if n != 27),
    "STEAM2": (10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 27, 28, 29, 2, 31, 32, 33, 34, 35, 36, 37, 39,
               3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 4, 50, 5, 9),
}
PA0, PA1, PA2 = "Proposed seed 0", "Proposed seed 1", "Proposed seed 2"
CEN, RDV3 = "CorrEncoderNet (261106)", "RespDiff v3"
MODELS = (PA0, PA1, PA2, CEN, RDV3)
SEED_OF = {PA0: 0, PA1: 1, PA2: 2}
MODEL_COLORS = {PA0: "#e45756", PA1: "#f08a73", PA2: "#f6b8a6", CEN: "#4c78a8", RDV3: "#7cb5b0"}
FIGURE_GROUPS = {"STEAM2": "In-House", "BIDMC": "BIDMC", "CapnoBase": "CapnoBase", "All datasets": "All datasets"}
MEASURE_COLUMNS = {"MAE_FFT": "MAE (breaths/min)", "PCC_plain": "PCC (no alignment)",
                   "PCC_fv2": "PCC (sign and lag aligned per recording)"}
ALL_GROUP = "All datasets"


def embedded(name: str, source: str) -> types.ModuleType:
    """A module made from source copied into this file (its own namespace, so its names stay apart)."""
    module = types.ModuleType(name)
    sys.modules[name] = module  # dataclasses look their module up
    exec(compile(source, f"<{name}>", "exec"), module.__dict__)  # pylint: disable=exec-used
    return module


# the names of the three modules are made at run time (pylint cannot see them)
# pylint: disable=no-member
V6 = embedded("v6_respdiff_v3", V6_SOURCE)
V3NET = embedded("v3_respdiff_net", V3NET_SOURCE)
CE106 = embedded("ce106_filters", CE106_SOURCE)


def sync_paths() -> None:
    """The data paths of this file for the RespDiff v3 placement too."""
    V6.DATASET_CONFIGS["capnobase"]["data_path"] = CAPNOBASE_DIR
    V6.DATASET_CONFIGS["bidmc"]["data_path"] = BIDMC_MAT
    V6.DATASET_CONFIGS["steam2"]["ppg_dir"] = STEAM2_PPG_DIR
    V6.DATASET_CONFIGS["steam2"]["rsp_dir"] = STEAM2_RSP_DIR


def subject_id(dataset: str, position: int, available: Sequence[str]) -> Optional[str]:
    if dataset == "CapnoBase":
        name = f"{position:04d}"
    elif dataset == "BIDMC":
        name = f"{position:02d}"
    else:
        found = [s for s in available if s.split("_")[0] == str(position)]
        name = found[0] if len(found) == 1 else None
    return name if name in available else None


def shown(dataset: str, subject: str) -> str:
    return f"IH-{subject.split('_')[0]}" if dataset == "STEAM2" else str(int(subject))


def pseudonymized(frame: pd.DataFrame, aliases: Dict[str, str]) -> pd.DataFrame:
    """Every In-House subject id (with initials) in the text of a table, file paths included, as IH-<number>."""
    if not aliases or not len(frame):
        return frame
    pattern = re.compile(r"(?<![0-9A-Za-z])(" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
                         + r")(?![0-9A-Za-z])")
    frame = frame.copy()
    for column in frame.columns:
        if frame[column].dtype == object or pd.api.types.is_string_dtype(frame[column]):
            frame[column] = [pattern.sub(lambda m: aliases[m.group(1)], v) if isinstance(v, str) else v
                             for v in frame[column]]
    return frame


def runs_of(mask: np.ndarray) -> List[Tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def to_30hz_gaps(values: np.ndarray, fs: float) -> np.ndarray:
    """A series with NaN gaps at fs to 30 Hz: every covered stretch resampled on its own (polyphase), gaps stay NaN."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(int(round(len(values) * FS / fs)), np.nan)
    for a, b in runs_of(np.isfinite(values)):
        part = to_30hz(values[a:b], int(round(fs)))
        start = int(round(a * FS / fs))
        part = part[:max(0, len(out) - start)]
        out[start:start + len(part)] = part
    return out


# --- the outputs of every model per recording (30 Hz, NaN where it has none) ---------------------------------

def proposed_a(seed: int, dataset: str, subject: str, cache: dict, skipped: List[dict]) -> Tuple[dict, int, str]:
    key = (seed, dataset)
    if key not in cache:
        cache[key] = proposed_folds("A_as_recorded", seed, dataset, skipped, f"Proposed A seed {seed}")
    fold = cache[key].get(subject)
    if fold is None:
        return {}, 0, ""
    outputs, _, count = proposed_series(fold["npz"])
    return outputs, count, str(fold["npz"])


def best_offsets(signal: np.ndarray, windows: np.ndarray, min_r: float) -> List[Tuple[Optional[int], float]]:
    """Every stored window: the start in the signal where it matches best (normalized cross-correlation, |r|) and
    that |r| (start None below min_r)."""
    s = np.asarray(signal, dtype=np.float64)
    csum, csq = np.concatenate([[0.0], np.cumsum(s)]), np.concatenate([[0.0], np.cumsum(s * s)])
    out = []
    for window in np.asarray(windows, dtype=np.float64):
        length = len(window)
        centered = window - window.mean()
        norm = float(np.linalg.norm(centered))
        if length > len(s) or norm < 1e-12:
            out.append((None, float("nan")))
            continue
        numerator = correlate(s, centered, mode="valid", method="fft")
        sums, squares = csum[length:] - csum[:-length], csq[length:] - csq[:-length]
        spread = np.sqrt(np.maximum(squares - sums ** 2 / length, 0.0)) * norm
        r = np.where(spread > 1e-12, numerator / np.where(spread > 1e-12, spread, 1.0), 0.0)
        k = int(np.argmax(np.abs(r)))
        best = float(abs(r[k]))
        out.append((k, best) if best >= min_r else (None, best))
    return out


def cache_recording_name(file_name: str) -> str:
    """The recording of a 261106 cache file: steam2_{subject}__{recording}_processed.npz, bidmc_{subject}_processed.npz,
    capnobase_{subject}_processed.npz."""
    stem = re.sub(r"_processed(\.npz)?$", "", str(file_name))
    return stem.split("__", 1)[1] if "__" in stem else stem.split("_", 1)[1]


def correncodernet_files(dataset: str, subject: str) -> Tuple[Optional[Path], Optional[Path]]:
    for run in CORRENCODERNET_RUNS:
        npz = run / "Predictions_DeepCorrEncoder" / dataset / f"{safe_tag(subject)}.npz"
        if npz.is_file():
            timing = run / "Inference_Times" / "correncoder_261106_final" / dataset / f"{safe_tag(subject)}.json"
            return npz, timing if timing.is_file() else None
    return None, None


def correncodernet(dataset: str, subject: str, recs, checks: List[dict]) -> Tuple[dict, int, str]:
    npz, _ = correncodernet_files(dataset, subject)
    if npz is None:
        return {}, 0, ""
    with np.load(npz, allow_pickle=False) as d:
        fs = float(d["fs"])
        files = [str(f) for f in np.asarray(d["files"]).reshape(-1)]
        parts = [(np.asarray(d[f"part{k}_prediction"], dtype=np.float64),
                  np.asarray(d[f"part{k}_reference"], dtype=np.float64)) for k in range(len(files))]
    by_name = {rec.name: rec for rec in recs}
    out, count = {}, 0
    for name, (prediction, reference) in zip(files, parts):
        count += len(prediction)
        rec = by_name.get(cache_recording_name(name))
        row = {"Dataset": dataset, "Subject": subject, "Model": CEN, "Recording_Index": None, "File": name,
               "Stored_Windows": int(len(prediction)), "Source": str(npz)}
        if rec is None:
            checks.append({**row, "Check": "recording not found", "Value": float("nan")})
            continue
        target = CE106.bandpass(CE106.maybe_resample(np.asarray(rec.resp, dtype=np.float64), rec.resp_fs, fs), fs,
                                0.1, 0.5)
        placed = best_offsets(target, reference, MATCH_MIN_R)
        values = np.full(len(target), np.nan)
        for (k, _), window in zip(placed, prediction):
            if k is not None:
                values[k:k + len(window)] = window
        out[rec.index] = to_30hz_gaps(values, fs)
        rs = [r for k, r in placed if k is not None]
        checks.append({**row, "Recording_Index": rec.index, "Placed_Windows": len(rs),
                       "Check": "min |r| of the placed windows' stored references with the recording",
                       "Value": float(min(rs)) if rs else float("nan")})
    return out, count, str(npz)


def respdiff_v3(dataset: str, subject: str, recs, files: Dict[str, Path], checks: List[dict]) -> Tuple[dict, int, str]:
    key = subject if subject in files else next(
        (k for k in files if k.isdigit() and subject.isdigit() and int(k) == int(subject)), None)
    if key is None:
        return {}, 0, ""
    path = files[key]
    with np.load(path, allow_pickle=False) as d:
        count = int(np.asarray(d[f"{V6.RESPDIFF_MODE}_processed"]).shape[0])
    before = len(V6.RESPDIFF_PLACEMENT)
    tracks = V6.respdiff_tracks(dataset, key, path)
    for row in V6.RESPDIFF_PLACEMENT[before:]:
        checks.append({"Dataset": dataset, "Subject": subject, "Model": RDV3,
                       "Stored_Windows": row.get("Stored_Windows"), "Placed_Windows": row.get("Placed_Windows"),
                       "Check": "min |r| of the placed windows' stored references with the recording",
                       "Value": row.get("Min_Match_r"), "File": row.get("File"), "Note": row.get("Note")})
    out = {}
    for rec in recs:
        track = tracks.get(rec.name)
        if track is None and len(recs) == 1 and len(tracks) == 1:
            track = next(iter(tracks.values()))
        if track is not None:
            out[rec.index] = track.at(np.arange(int(len(rec.resp) * FS / rec.resp_fs)) / FS)
    return out, count, str(path)


# --- scoring: the windows of every model on its own covered parts -------------------------------------------

def score_model(dataset: str, subject: str, model: str, recs, series: dict) -> Tuple[List[dict], float]:
    """Every 60 s window (every 20 s) of the covered parts of the recordings, joined; MAE and both PCCs."""
    rows, covered = [], 0.0
    padlen = 3 * max(len(LOWPASS_A), len(LOWPASS_B))
    for rec in recs:
        output = series.get(rec.index)
        if output is None:
            continue
        ref, _, raw, present = reference_of(rec)
        n = min(len(ref), len(output))
        values, filtered = np.asarray(output[:n], dtype=np.float64), np.full(n, np.nan)
        for a, b in runs_of(np.isfinite(values)):
            if b - a > padlen:
                filtered[a:b] = filtfilt(LOWPASS_B, LOWPASS_A, values[a:b])
        index = np.flatnonzero(np.isfinite(filtered))
        covered += len(index) / FS
        if len(index) < EVAL_WINDOW:
            continue
        out, reference, raw_c, present_c = filtered[index], ref[index], raw[index], present[index]
        sign, lag, _ = alignment(out, reference)
        for start in range(0, len(index) - EVAL_WINDOW + 1, EVAL_HOP):
            end = start + EVAL_WINDOW
            if not measurable(raw_c, present_c, start):
                continue
            rr_ref, rr = respiratory_rate(reference[start:end]), respiratory_rate(out[start:end])
            rows.append({"Dataset": DATASET_LABEL[dataset], "Subject": shown(dataset, subject), "Model": model,
                         "Recording": rec.name if dataset != "STEAM2" else rec.name[len(subject) + 1:],
                         "Start_Sec": start / FS, "Time_Sec": index[start] / FS,
                         "Joined_Over_Gap": bool(index[end - 1] - index[start] != end - 1 - start),
                         "RR_Reference": rr_ref, "RR_Output": rr, "AE": abs(rr - rr_ref),
                         "PCC_plain": pearson(out[start:end], reference[start:end]),
                         "PCC_fv2": sign * pearson(*lagged(out, reference, lag, start, end))})
    return rows, covered


# --- efficiency: FLOPs counted and inference times measured here ---------------------------------------

def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"{device} {torch.cuda.get_device_name(device)}"
    return f"cpu ({platform.processor() or platform.machine()})"


def gpu_status(device: torch.device) -> dict:
    """GPU memory used by other programs (GB) and the compute processes nvidia-smi lists (not this one)."""
    if device.type != "cuda":
        return {"GPU_Memory_Other_Programs_GB": float("nan"), "Other_GPU_Processes": "no GPU used"}
    free, total = torch.cuda.mem_get_info(device)
    other = max(0.0, (total - free - torch.cuda.memory_reserved(device)) / 1024 ** 3)
    processes = "nvidia-smi not found"
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
                             check=False).stdout
        rows = [r.strip() for r in out.splitlines() if r.strip() and not r.strip().startswith(f"{os.getpid()},")]
        processes = "; ".join(rows) if rows else "none"
    except (OSError, subprocess.SubprocessError):
        pass
    return {"GPU_Memory_Other_Programs_GB": round(other, 3), "Other_GPU_Processes": processes}


def correncodernet_net() -> nn.Module:
    return CE106.CorrEncoderNet(n_primary_channels=1, n_aux_channels=0).eval()  # model 01_low: 0.1-0.5 Hz PPG only


def respdiff_v3_net() -> nn.Module:
    cfg = V3NET.MODE_CONFIGS["baseline"]
    denoiser = V3NET.DenoiserV6(ppg_channels=len(cfg["input_features"]), base_dim=cfg["base_dim"],
                                rnn_hidden=cfg["rnn_hidden"], dropout=cfg["dropout"],
                                feature_dropout=cfg["feature_dropout"])
    return V3NET.RespDiffHilbert(denoiser, timesteps=V3NET.DIFF_TIMESTEPS).eval()


def respdiff_v3_length(dataset: str) -> int:
    return int(round(V6.RESPDIFF_WINDOW_SEC * V6.RESPDIFF_FS[KEYS[dataset]]))


def model_specs() -> Dict[str, dict]:
    """Parameters and inference MFLOPs per input window of every network (counted here, on the CPU)."""
    proposed = ModelOptions().build().eval()
    per_window = count_flops(proposed, forward_call(proposed, torch.zeros(1, 1, PROPOSED_WINDOW))) / 1e6
    specs = {"Proposed": {"Parameters": count_parameters(proposed), "MFLOPs": {d: per_window for d in DATASET_ORDER},
                          "Window": "10 s at 64 Hz, no overlap; batches of 48"}}
    net = correncodernet_net()
    width = int(round(CE106.WIN_SEC * CE106.FS_METRIC))
    per_window = count_flops(net, forward_call(net, torch.zeros(1, 1, width))) / 1e6
    specs[CEN] = {"Parameters": count_parameters(net), "MFLOPs": {d: per_window for d in DATASET_ORDER},
                  "Window": f"10 s at {CE106.FS_METRIC} Hz (its quality-checked windows); batches of "
                            f"{CE106.BATCH_SIZE}, mixed precision on the GPU"}
    model = respdiff_v3_net()
    mflops = {}
    for dataset in DATASET_ORDER:
        length = respdiff_v3_length(dataset)
        call = forward_call(model.denoiser, torch.zeros(1, 1, length), torch.zeros(1), torch.zeros(1, 1, length))
        mflops[dataset] = RESPDIFF_V3_SAMPLE_STEPS * count_flops(model.denoiser, call) / 1e6
    specs[RDV3] = {"Parameters": count_parameters(model), "MFLOPs": mflops,
                   "Window": f"32 s every 16 s at the v3 rate; {RESPDIFF_V3_SAMPLE_STEPS} sampling steps; batches of "
                             f"{V3NET.BATCH_SIZE}"}
    return specs


def time_proposed(windows: int, device: torch.device) -> float:
    return time_model(ModelOptions().build(), windows, PROPOSED_WINDOW, PROPOSED_BATCH, device)


def time_correncodernet(windows: int, device: torch.device) -> float:
    """The test prediction of 261106 (batches of 32, mixed precision on the GPU) on zero inputs."""
    net = correncodernet_net().to(device)
    inputs = torch.zeros(windows, 1, int(round(CE106.WIN_SEC * CE106.FS_METRIC)))
    batch, amp = int(CE106.BATCH_SIZE), bool(CE106.USE_AMP) and device.type == "cuda"

    def run() -> None:
        with torch.no_grad():
            for start in range(0, windows, batch):
                with torch.cuda.amp.autocast(enabled=amp):
                    net(inputs[start:start + batch].to(device)).float().cpu()
    return median_seconds(run, device)


def respdiff_v3_seconds_per_window(dataset: str, device: torch.device, cache: dict) -> float:
    """Sampling of RespDiff v3 (its sample(), the run's sampling steps) on one batch of zero inputs, per window
    (a whole batch of its own code on the GPU; one window on the CPU, where a batch would take minutes)."""
    if dataset not in cache:
        model = respdiff_v3_net().to(device)
        batch = int(V3NET.BATCH_SIZE) if device.type == "cuda" else 1
        x = torch.zeros(batch, 1, respdiff_v3_length(dataset))

        def run() -> None:
            with torch.no_grad():
                model.sample(x.to(device), sample_steps=RESPDIFF_V3_SAMPLE_STEPS).float().cpu()
        cache[dataset] = median_seconds(run, device) / batch
        del model
    return cache[dataset]


# --- tables and figures ----------------------------------------------------------------------------------

def summary_of(subjects: pd.DataFrame) -> pd.DataFrame:
    out = []
    groups = [(DATASET_LABEL[d], subjects[subjects["Dataset"] == DATASET_LABEL[d]]) for d in DATASET_ORDER]
    for group, part in groups + [(ALL_GROUP, subjects)]:
        for model in MODELS:
            rows = part[part["Model"] == model]
            item = {"Group": group, "Model": model, "N_Subjects": int(rows["MAE_FFT"].notna().sum())}
            for column in ("MAE_FFT", "PCC_plain", "PCC_fv2", "Inference_ms_per_Min", "Inference_GFLOPs_per_Min"):
                values = pd.to_numeric(rows[column], errors="coerce").dropna().to_numpy()
                item[f"{column} Mean"] = float(np.mean(values)) if len(values) else float("nan")
                item[f"{column} SD"] = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
                item[f"{column} Mean ± SD"] = mean_sd(values, 3) if len(values) else ""
            out.append(item)
    return pd.DataFrame(out)


def bar_figure(summary: pd.DataFrame, column: str, y_label: str, path: Path) -> None:
    """One panel per group: mean ± SD bars of every model (subjects it has)."""
    means_of = {g: pd.to_numeric(summary.loc[summary["Group"] == g, f"{column} Mean"], errors="coerce")
                for g in FIGURE_GROUPS.values()}
    groups = [g for g, values in means_of.items() if np.isfinite(values).any()]
    if not groups:
        return
    width = 4.6 * len(groups)
    fig = Figure(figsize=(width, 4.2))
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.7 / width, right=0.99, bottom=0.04, top=0.74, wspace=0.22)
    for k, group in enumerate(groups):
        ax = fig.add_subplot(1, len(groups), k + 1)
        part = summary[summary["Group"] == group].set_index("Model")
        models = [m for m in MODELS if m in part.index and np.isfinite(part.loc[m, f"{column} Mean"])]
        means = np.array([part.loc[m, f"{column} Mean"] for m in models], dtype=np.float64)
        sds = np.nan_to_num(np.array([part.loc[m, f"{column} SD"] for m in models], dtype=np.float64))
        x = np.arange(len(models))
        ax.bar(x, means, width=0.7, color=[MODEL_COLORS[m] for m in models], edgecolor=BAR_EDGE, linewidth=0.8,
               zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=ERROR_COLOR, elinewidth=0.9, capsize=2.5, zorder=3)
        high = float(np.max(means + sds)) if len(models) else 1.0
        low = 0.0 if not len(models) or float(np.min(means)) >= 0 else 1.1 * float(np.min(means - sds))
        span = max(high - low, 1e-6)
        for xi, mean, sd in zip(x, means, sds):
            ax.text(xi, max(mean + sd, 0.0) + 0.03 * span, f"{mean:.2f} ± {sd:.2f}", ha="center", va="bottom",
                    rotation=90, fontsize=7, fontweight="bold", fontfamily=FONT, color="#000000", zorder=4)
        ax.set_ylim(low, high + 0.45 * span)
        ax.set_xlim(-0.6, max(len(models), 1) - 0.4)
        ax.set_xticks([])
        if column.startswith("PCC"):  # no ticks above 1 (the space above holds the labels)
            ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= 1.0 + 1e-9])
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(FRAME_COLOR)
        ax.tick_params(axis="y", labelsize=8, colors="#333333", length=2)
        ax.set_title(f"{chr(ord('A') + k)}) {group}", loc="left", fontsize=13, fontweight="bold", fontfamily=FONT,
                     pad=6)
        if k == 0:
            ax.set_ylabel(y_label, fontsize=9, fontfamily=FONT)
    handles = [Patch(facecolor=MODEL_COLORS[m], edgecolor=BAR_EDGE, label=m) for m in MODELS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.995), ncol=len(handles), frameon=False,
               prop={"weight": "bold", "size": 9, "family": FONT})
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")


def wide_subjects(subjects: pd.DataFrame) -> pd.DataFrame:
    """One row per subject (the order of the final tables), the columns of every model side by side."""
    columns = ["Windows_Scored", "MAE_FFT", "PCC_plain", "PCC_fv2", "Coverage_Min", "Input_Windows",
               "Inference_GFLOPs", "Inference_GFLOPs_per_Min", "Inference_Seconds", "Inference_ms_per_Min"]
    keys = subjects[["Dataset", "Subject", "Order"]].drop_duplicates().sort_values("Order")
    out = keys[["Dataset", "Subject"]].reset_index(drop=True)
    for model in MODELS:
        part = subjects[subjects["Model"] == model].set_index(["Dataset", "Subject"])
        for column in columns:
            out[f"{model} {column}"] = [part[column].get((d, s), np.nan) if column in part else np.nan
                                        for d, s in zip(out["Dataset"], out["Subject"])]
    return out


def main() -> None:
    sync_paths()
    use_gpu = TIMING_DEVICE != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda:0" if use_gpu else "cpu")
    print(f"{NAME}: results under {OUTPUT_ROOT}; inference timing "
          f"{'on ' + device_name(device) if TIMING else 'off (TIMING = False)'}", flush=True)
    start_status = gpu_status(device)
    if TIMING:
        print(f"GPU memory used by other programs: {start_status['GPU_Memory_Other_Programs_GB']} GB; other GPU "
              f"processes: {start_status['Other_GPU_Processes']}", flush=True)
        if start_status["GPU_Memory_Other_Programs_GB"] > OTHER_GPU_WARNING_GB:
            print("  warning: another program uses the GPU (training?); the inference times can be longer",
                  flush=True)
    specs = model_specs()
    v6_args = types.SimpleNamespace(respdiff_root=str(RESPDIFF_V3_ROOT), respdiff_capnobase_root=str(RESPDIFF_V3_ROOT),
                                    respdiff_run_tag=RESPDIFF_V3_RUN_TAG)
    skipped, checks, windows, subject_rows, cache, rd_time, order = [], [], [], [], {}, {}, 0
    aliases: Dict[str, str] = {}  # In-House subject id -> IH-<number> (every output table)
    for dataset in DATASET_ORDER:
        try:
            recordings = read_recordings(KEYS[dataset])
        except Exception as exc:  # the next dataset is scored
            skipped.append({"Dataset": dataset, "Model": "every model", "Subject": "",
                            "Reason": f"data not read: {type(exc).__name__}: {exc}"})
            print(f"{dataset}: data not read ({exc})", flush=True)
            continue
        if dataset == "STEAM2":
            aliases.update({s: shown(dataset, s) for s in recordings})
        try:
            rd_files = V6.respdiff_files(v6_args, dataset)
        except Exception as exc:
            rd_files = {}
            skipped.append({"Dataset": dataset, "Model": RDV3, "Subject": "", "Reason": f"files not read: {exc}"})
        print(f"\n{dataset}: {len(recordings)} subjects; RespDiff v3 files {len(rd_files)}", flush=True)
        for position in SUBJECT_ORDER[dataset]:
            subject = subject_id(dataset, position, sorted(recordings))
            if subject is None or subject in ISSUE_SUBJECTS.get(dataset, ()):
                skipped.append({"Dataset": dataset, "Model": "every model", "Subject": str(position),
                                "Reason": "issue subject" if subject else "not in the data"})
                continue
            recs, order = recordings[subject], order + 1
            status = gpu_status(device) if TIMING else {}
            if TIMING and status.get("GPU_Memory_Other_Programs_GB", 0.0) > OTHER_GPU_WARNING_GB:
                print(f"  warning: other programs use {status['GPU_Memory_Other_Programs_GB']} GB of the GPU",
                      flush=True)
            line = []
            for model in MODELS:
                try:
                    if model in SEED_OF:
                        series, count, source = proposed_a(SEED_OF[model], dataset, subject, cache, skipped)
                    elif model == CEN:
                        series, count, source = correncodernet(dataset, subject, recs, checks)
                    else:
                        series, count, source = respdiff_v3(dataset, subject, recs, rd_files, checks)
                    if not series:
                        skipped.append({"Dataset": dataset, "Model": model, "Subject": subject, "Reason": "no outputs"})
                        continue
                    rows, covered = score_model(dataset, subject, model, recs, series)
                    seconds = float("nan")
                    if TIMING and count:
                        if model in SEED_OF:
                            seconds = time_proposed(count, device)
                        elif model == CEN:
                            seconds = time_correncodernet(count, device)
                        else:
                            seconds = respdiff_v3_seconds_per_window(dataset, device, rd_time) * count
                except Exception as exc:  # the next model is scored
                    skipped.append({"Dataset": dataset, "Model": model, "Subject": subject,
                                    "Reason": f"not scored: {type(exc).__name__}: {exc}"})
                    continue
                windows += rows
                frame = pd.DataFrame(rows)
                spec = specs["Proposed"] if model in SEED_OF else specs[model]
                gflops, minutes = spec["MFLOPs"][dataset] * count / 1000.0, covered / 60.0
                subject_rows.append({
                    "Dataset": DATASET_LABEL[dataset], "Dataset_Key": dataset, "Subject": shown(dataset, subject),
                    "Order": order, "Model": model, "Windows_Scored": int(len(frame)),
                    "MAE_FFT": float(frame["AE"].mean()) if len(frame) else float("nan"),
                    "PCC_plain": float(np.nanmean(frame["PCC_plain"])) if len(frame) else float("nan"),
                    "PCC_fv2": float(np.nanmean(frame["PCC_fv2"])) if len(frame) else float("nan"),
                    "Coverage_Min": minutes, "Input_Windows": int(count), "Inference_GFLOPs": gflops,
                    "Inference_GFLOPs_per_Min": gflops / minutes if minutes else float("nan"),
                    "Inference_Seconds": seconds,
                    "Inference_ms_per_Min": 1000.0 * seconds / minutes if minutes else float("nan"),
                    "Measured_On": device_name(device) if TIMING else "", **status, "Source": source})
                line.append(f"{model} {subject_rows[-1]['MAE_FFT']:.2f}")
            print(f"  {DATASET_LABEL[dataset]} {shown(dataset, subject)}: " + ", ".join(line), flush=True)
    if not subject_rows:
        raise SystemExit("Nothing scored; check the result folders in the settings.")
    subjects = pd.DataFrame(subject_rows)
    summary = summary_of(subjects)
    measures = {column: (label, 3) for column, label in MEASURE_COLUMNS.items()}
    measures["Inference_ms_per_Min"] = ("Inference time (ms per minute of PPG)", 3)  # GFLOPs: fixed per model
    stats = subjects.drop(columns=["Dataset"]).rename(columns={"Dataset_Key": "Dataset"})
    _, friedman, posthoc = compare(stats, list(MODELS), measures)
    for frame in (friedman, posthoc):
        if len(frame):
            frame["Group"] = frame["Group"].map(lambda g: DATASET_LABEL.get(g, g))
    efficiency = []
    for model in MODELS:
        spec = specs["Proposed"] if model in SEED_OF else specs[model]
        rows = subjects[subjects["Model"] == model]
        efficiency.append({"Model": model, "Parameters": spec["Parameters"], "Input_Window": spec["Window"],
                           **{f"Inference_MFLOPs_per_Window {DATASET_LABEL[d]}": spec["MFLOPs"][d]
                              for d in DATASET_ORDER},
                           "Inference_GFLOPs_per_Min (all)": mean_sd(rows["Inference_GFLOPs_per_Min"].dropna(), 3),
                           "Inference_ms_per_Min (all)": mean_sd(rows["Inference_ms_per_Min"].dropna(), 3)})
    settings = pd.DataFrame([
        ("Proposed", f"{PROPOSED_ROOT}\\A_as_recorded\\seed{{0,1,2}} (Proposed_Model_fv, condition A), each seed on "
                     "its own"),
        ("CorrEncoderNet (261106)", f"models {CORRENCODERNET_MODELS}; their outputs kept by the 261228 comparisons "
                                    f"({', '.join(str(r) for r in CORRENCODERNET_RUNS)}); windows placed by their "
                                    f"stored references (|r| >= {MATCH_MIN_R})"),
        ("RespDiff v3", f"{RESPDIFF_V3_ROOT}, run {RESPDIFF_V3_RUN_TAG}, Baseline outputs placed by "
                        "261108_Wavefom_Comparison_v6 (|r| >= 0.98)"),
        ("Windows", "60 s every 20 s on each model's covered parts, joined over its gaps (Joined_Over_Gap); the "
                    "reference measurable"),
        ("MAE_FFT / PCC", "RespDiff's reference and FFT rate; PCC_plain without alignment; PCC_fv2 after one sign and "
                          "lag (<= 3 s) alignment per recording"),
        ("GFLOPs", "inference FLOPs per input window counted here (2 per multiply-add of every convolution, linear and "
                   "recurrent layer; RespDiff v3: its denoiser x sampling steps) x the subject's input windows; per "
                   "minute of the PPG its outputs cover (Coverage_Min)"),
        ("Inference time", ("measured here on " + device_name(device) + "; zero inputs of the subject's window count; "
                            "1 warm-up, median of " + str(TIMING_REPEATS) + " runs; Proposed batches of "
                            f"{PROPOSED_BATCH}, CorrEncoderNet batches of {CE106.BATCH_SIZE} with mixed precision on "
                            "the GPU (its code), RespDiff v3 one batch per dataset timed and scaled by its windows; "
                            "per minute of the PPG its outputs cover") if TIMING else "not measured (TIMING = False)"),
        ("GPU at the start", f"memory used by other programs {start_status['GPU_Memory_Other_Programs_GB']} GB; "
                             f"other GPU processes: {start_status['Other_GPU_Processes']}"),
        ("Statistics", "Friedman per group and Wilcoxon signed-rank per pair (Bonferroni over the pairs) on the "
                       "subjects every model has: MAE, both PCCs and the inference time (GFLOPs are fixed per model)"),
        ("Issue subjects", "left out: " + "; ".join(f"{d} {', '.join(s)}" for d, s in ISSUE_SUBJECTS.items())),
        ("Made", time.strftime("%Y-%m-%d %H:%M:%S"))], columns=["Item", "Value"])
    sheets = {"Summary": summary, "Subjects": wide_subjects(subjects),
              "Subjects_Long": subjects.drop(columns=["Order", "Dataset_Key"]), "Friedman": friedman,
              "Posthoc": posthoc, "Efficiency": pd.DataFrame(efficiency), "Windows": pd.DataFrame(windows),
              "Data_Check": pd.DataFrame(checks),
              "Skipped": pd.DataFrame(skipped, columns=["Dataset", "Model", "Subject", "Reason"]), "Settings": settings}
    sheets = {name: pseudonymized(frame, aliases) for name, frame in sheets.items()}
    csv_dir = OUTPUT_ROOT / "CSV"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in sheets.items():
        frame.to_csv(csv_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(OUTPUT_ROOT / f"{NAME}.xlsx", engine="openpyxl") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name, index=False)
    except Exception as exc:  # the CSV files hold every result
        print(f"{NAME}.xlsx not written ({type(exc).__name__}: {exc}); every result is in {csv_dir}", flush=True)
    for column, label in MEASURE_COLUMNS.items():
        try:
            bar_figure(summary, column, label, OUTPUT_ROOT / "Figures" / f"{column.replace('_FFT', '')}.png")
        except Exception as exc:
            print(f"bar graph of {column} not written ({type(exc).__name__}: {exc})", flush=True)
    for column in ("MAE_FFT", "PCC_plain", "PCC_fv2", "Inference_ms_per_Min", "Inference_GFLOPs_per_Min"):
        table = summary.pivot_table(index="Model", columns="Group", values=f"{column} Mean ± SD", aggfunc="first")
        print(f"\n{column} (mean ± SD):\n" + table.reindex(list(MODELS)).to_string(),
              flush=True)
    print(f"\n{NAME}: {subjects['Subject'].nunique()} subjects; results under {OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()

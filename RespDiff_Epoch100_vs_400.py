# -*- coding: utf-8 -*-
r"""RespDiff_Epoch100_vs_400: the official RespDiff (261124 / 261126 code, model respdiff_fft) trained with 100 epochs
against the same code trained with 400 epochs, per subject: MAE, PCC, inference time, FLOPs and the training time
(nothing is trained or run again; F5 once).

Runs (RUNS below; the same code, seeds and data, only the epochs and the results folder differ)
  RespDiff 100 epochs  D:\PPG2RSP_RRWaveNet_Inspired\261124_RespDiff_Official_AllDatasets\respdiff_fft: the folds of
                       261126_RespDiff_Official_AllDatasets_Epoch100 (100 epochs). That folder can also hold folds the
                       first 261124 run trained with 400 epochs: only the folds whose Training_Key says 100 epochs
                       are used, the others are listed in Skipped.
  RespDiff 400 epochs  D:\PPG2RSP_RRWaveNet_Inspired\261124_RespDiff_Official_AllDatasets_v2\respdiff_fft: the run of
                       the final comparison (400 epochs; STEAM2 19_KSM from its rerun in the same folder).
  Per fold: Fold_Results\{subject}_ddpm50.json (Training_Key with the epochs, training and sampling time) and
  Predictions\{subject}_ddpm50.npz (the 5 s outputs of every recording, 30 Hz).
Scoring (the reference and rules of Comparison_fv2_fv3 / Comparison_Final / Comparison_Seeds_CorrEncoderNet_
RespDiffV3, copied unchanged): RespDiff's reference (raw respiratory signal, 30 Hz, 1 Hz low-pass, [0, 1] per 5 s;
checked against the reference each run stored, Data_Check), outputs low-passed at 1 Hz, 60 s windows every 20 s
where the reference is measurable; MAE_FFT = mean |FFT rate error| (breaths/min); PCC_plain = Pearson r in the window
(no alignment); PCC_fv2 = Pearson r after one sign and lag (<= 3 s) alignment per recording; subject = mean of its
windows.
Efficiency
  inference time  the sampling time each run recorded for the fold (Sampling_Seconds: DDPM 50 steps x 100 samples
                  per 5 s segment), per minute of the PPG of the subject
  FLOPs           counted here (2 per multiply-add of every convolution, linear and recurrent layer): the PPG
                  encoders once and the noise network 50 steps x the fold's samples per 5 s segment, x the
                  subject's segments; training: 3 x one forward pass per training segment per epoch, x the epochs
  training        the training time each run recorded for the fold (Training_Seconds), per fold and per epoch, and
                  its peak GPU memory (not recorded for a reused trained model)
Statistics: Wilcoxon signed-rank test 100 vs 400 epochs per dataset and over all datasets, on the subjects both runs
have (the Summary uses the same subjects): MAE, both PCCs, inference time, training time (the FLOPs are fixed by the
network and the epochs and not tested).
Issue subjects left out; subjects in the order of the final tables (CapnoBase, BIDMC, In-House as IH-<number>).

Results (OUTPUT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\RespDiff_Epoch100_vs_400):
  CSV\ (written first) and RespDiff_Epoch100_vs_400.xlsx: Summary, Subjects, Subjects_Long, Wilcoxon, Efficiency,
  Windows, Data_Check, Skipped, Settings
"""
import csv
import itertools
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, resample
from scipy.stats import friedmanchisquare, wilcoxon

# --- copied unchanged from Comparison_fv2_fv3.py ---
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
CAPNOBASE_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Opendata\Capnobase\data\csv"
BIDMC_MAT = (r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\bidmc-ppg-and-respiration-dataset-1.0.0"
             r"\bidmc-ppg-and-respiration-dataset-1.0.0\bidmc_data.mat")
STEAM2_PPG_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\PPG\2back_raw_v2"
STEAM2_RSP_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\RSP\2back_raw_v2"
ISSUE_SUBJECTS = {"BIDMC": ("27",), "CapnoBase": ("0115",), "STEAM2": ("12_YJJ", "22_LMS", "26_CKK")}
PCC_MAX_LAG_SEC = 3.0  # fv2: largest time lag of the PCC alignment (0: sign only)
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


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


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
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
KEYS = {"STEAM2": "steam2", "BIDMC": "bidmc", "CapnoBase": "capnobase"}
DEFAULT_FS = {"capnobase": 300.0, "bidmc": 125.0, "steam2": 200.0}  # as the codes of the models
ALL = "All datasets"
RD_SEGMENT_LEN = int(FS * SEGMENT_SEC)  # 5 s at 30 Hz (SEGMENT_LEN of RespDiff)
EVAL_WINDOW, EVAL_HOP = int(RR_WINDOW), int(RR_HOP)  # fv2: 60 s and 20 s at 30 Hz (RespDiff)
MAX_LAG = int(round(PCC_MAX_LAG_SEC * FS))
TRAINING_FLOPS_FACTOR = 3.0  # forward + backward = 3 x forward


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


# ===========================================================================
# RespDiff_Epoch100_vs_400
# ===========================================================================
NAME = "RespDiff_Epoch100_vs_400"
OUTPUT_ROOT = WORKSPACE / NAME
VARIANT = "respdiff_fft"  # the model folder of the runs (respdiff_fft: the default of the RespDiff code)
SAMPLING = "ddpm50"  # the sampling of the runs (file names {subject}_ddpm50)
EPOCH100, EPOCH400 = "RespDiff 100 epochs", "RespDiff 400 epochs"
RUNS = {  # label -> (results folder of the run, epochs of the folds used)
    EPOCH100: (WORKSPACE / "261124_RespDiff_Official_AllDatasets", 100),
    EPOCH400: (WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2", 400),
}
MODELS = tuple(RUNS)
DATASET_ORDER = ("CapnoBase", "BIDMC", "STEAM2")  # the order of the final tables
DATASET_LABEL = {"CapnoBase": "CapnoBase", "BIDMC": "BIDMC", "STEAM2": "In-House"}
SUBJECT_ORDER = {
    "CapnoBase": (9, 15, 16, 18, 23, 28, 29, 30, 31, 32, 35, 38, 103, 104, 105, 121, 122, 123, 125, 127, 128, 133,
                  134, 142, 147, 148, 149, 150, 309, 311, 312, 313, 322, 325, 328, 329, 330, 331, 332, 333, 370),
    "BIDMC": tuple(n for n in range(1, 54) if n != 27),
    "STEAM2": (10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 27, 28, 29, 2, 31, 32, 33, 34, 35, 36, 37, 39,
               3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 4, 50, 5, 9),
}
SEGMENTS_PER_MIN = 60.0 / (RD_SEGMENT_LEN / FS)  # 5 s segments
# measure -> (label, decimals); TESTED: the measures of the Wilcoxon tests
MEASURES = {"MAE_FFT": ("MAE (breaths/min)", 3), "PCC_plain": ("PCC (no alignment)", 3),
            "PCC_fv2": ("PCC (sign and lag aligned per recording)", 3),
            "Inference_ms_per_Min": ("Inference time (ms per minute of PPG)", 1),
            "Inference_GFLOPs_per_Min": ("Inference GFLOPs per minute of PPG", 1),
            "Training_Min_per_Fold": ("Training time (min per fold)", 1),
            "Training_Sec_per_Epoch": ("Training time (s per epoch)", 2),
            "Training_TFLOPs_per_Fold": ("Training TFLOPs per fold", 1)}
TESTED = ("MAE_FFT", "PCC_plain", "PCC_fv2", "Inference_ms_per_Min", "Training_Min_per_Fold", "Training_Sec_per_Epoch")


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


def public(dataset: str, subject: str) -> str:
    """The subject as the outputs show it (In-House: IH-<number>, no initials)."""
    try:
        return shown(dataset, str(subject))
    except ValueError:
        return "IH-?" if dataset == "STEAM2" else str(subject)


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


def run_folds(label: str, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    """The folds of a run trained with its epochs: outputs and the training and sampling the run recorded."""
    folder, epochs = RUNS[label]
    root = folder / VARIANT / dataset
    folds = {}
    for path in sorted((root / "Fold_Results").glob(f"*_{SAMPLING}.json")):
        info = read_json(path)
        subject = str(info.get("Subject", path.name[: -len(f"_{SAMPLING}.json")]))
        key = info.get("Training_Key") or {}
        if number(key.get("Epochs")) != epochs:
            skipped.append({"Dataset": dataset, "Model": label, "Subject": public(dataset, subject),
                            "Reason": f"trained with {key.get('Epochs')} epochs ({key.get('Code')}), not {epochs}"})
            continue
        npz = root / "Predictions" / f"{subject}_{SAMPLING}.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": label, "Subject": public(dataset, subject),
                            "Reason": f"no prediction file ({SAMPLING}.npz)"})
            continue
        logged = float("nan")
        try:
            logged = float(len(pd.read_csv(root / "Training_Logs" / f"{subject}_loss.csv", encoding="utf-8-sig")))
        except (OSError, ValueError):
            pass
        folds[subject] = {"npz": npz, "epochs": number(key.get("Epochs")), "code": key.get("Code"),
                          "train_segments": number(key.get("Train_Segments")),
                          "training_seconds": number(info.get("Training_Seconds")),
                          "training_peak_gb": number(info.get("Training_Peak_GPU_GB")),
                          "sampling_seconds": number(info.get("Sampling_Seconds")),
                          "n_samples": number(info.get("N_Samples")), "logged_epochs": logged}
    return folds


def respdiff_flops() -> dict:
    """Parameters and FLOPs of the RespDiff network (VARIANT) per 5 s segment: the PPG encoders and one pass of the
    noise network (counted on the CPU, as the efficiency of Comparison_fv2_fv3)."""
    pipeline = DiffusionPipeline(VARIANTS[VARIANT], torch.device("cpu"))
    network = pipeline.diffusion_model.eval()
    ppg, noise, step = (torch.zeros(1, 1, RD_SEGMENT_LEN), torch.zeros(1, 1, RD_SEGMENT_LEN),
                        torch.zeros(1, dtype=torch.long))
    encoders = count_flops(network, lambda: network.ppg_features(ppg))
    with torch.no_grad():
        parts = network.ppg_features(ppg)
    head = count_flops(network, lambda: network.head(network.features(parts, noise, step)))
    return {"Parameters": count_parameters(pipeline), "Encoders": float(encoders), "Head": float(head)}


def score_model(dataset: str, subject: str, model: str, recs, series: dict) -> List[dict]:
    """Every 60 s window (every 20 s) of the recordings the model has an output for; MAE and both PCCs (the scoring
    of Comparison_Seeds_CorrEncoderNet_RespDiffV3; RespDiff covers every recording from its start)."""
    rows = []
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
                         "Start_Sec": index[start] / FS, "RR_Reference": rr_ref, "RR_Output": rr,
                         "AE": abs(rr - rr_ref), "PCC_plain": pearson(out[start:end], reference[start:end]),
                         "PCC_fv2": sign * pearson(*lagged(out, reference, lag, start, end))})
    return rows


def subject_row(dataset: str, subject: str, label: str, fold: dict, rows: List[dict], segments: int,
                flops: dict) -> dict:
    frame = pd.DataFrame(rows)
    minutes = segments * RD_SEGMENT_LEN / FS / 60.0
    samples = fold["n_samples"] if np.isfinite(fold["n_samples"]) else float(N_SAMPLES)
    per_segment = flops["Encoders"] + int(NUM_STEPS) * samples * flops["Head"]
    train_pass = TRAINING_FLOPS_FACTOR * (flops["Encoders"] + flops["Head"])

    def mean_of(column: str) -> float:
        return float(np.nanmean(frame[column])) if len(frame) and frame[column].notna().any() else float("nan")
    return {"Dataset": DATASET_LABEL[dataset], "Dataset_Key": dataset, "Subject": shown(dataset, subject),
            "Model": label, "Epochs": fold["epochs"], "Samples_per_Segment": samples,
            "Windows_Scored": int(len(frame)),
            "MAE_FFT": float(frame["AE"].mean()) if len(frame) else float("nan"),
            "PCC_plain": mean_of("PCC_plain"), "PCC_fv2": mean_of("PCC_fv2"),
            "Segments": int(segments), "Minutes_of_PPG": minutes,
            "Inference_Seconds": fold["sampling_seconds"],
            "Inference_ms_per_Min": 1000.0 * fold["sampling_seconds"] / minutes if minutes else float("nan"),
            "Inference_GFLOPs": segments * per_segment / 1e9,
            "Inference_GFLOPs_per_Min": SEGMENTS_PER_MIN * per_segment / 1e9,
            "Training_Min_per_Fold": fold["training_seconds"] / 60.0,
            "Training_Sec_per_Epoch": fold["training_seconds"] / fold["epochs"],
            "Training_Peak_GPU_GB": fold["training_peak_gb"], "Train_Segments": fold["train_segments"],
            "Training_TFLOPs_per_Epoch": train_pass * fold["train_segments"] / 1e12,
            "Training_TFLOPs_per_Fold": train_pass * fold["train_segments"] * fold["epochs"] / 1e12,
            "Trained_By": fold["code"]}


def wide_subjects(subjects: pd.DataFrame) -> pd.DataFrame:
    """One row per subject (the order of the final tables): every measure of both runs side by side and the
    difference 100 - 400 epochs of MAE and PCC."""
    columns = ["Epochs", "Windows_Scored", "MAE_FFT", "PCC_plain", "PCC_fv2", "Inference_ms_per_Min",
               "Inference_GFLOPs", "Training_Min_per_Fold", "Training_Sec_per_Epoch", "Training_TFLOPs_per_Fold"]
    keys = subjects[["Dataset", "Subject", "Order"]].drop_duplicates().sort_values("Order")
    out = keys[["Dataset", "Subject"]].reset_index(drop=True)
    parts = {model: subjects[subjects["Model"] == model].set_index(["Dataset", "Subject"]) for model in MODELS}
    for column in columns:
        for model in MODELS:
            out[f"{column} {model}"] = [parts[model][column].get((d, s), np.nan)
                                        for d, s in zip(out["Dataset"], out["Subject"])]
        if column in ("MAE_FFT", "PCC_plain", "PCC_fv2"):
            out[f"{column} difference (100 - 400)"] = out[f"{column} {EPOCH100}"] - out[f"{column} {EPOCH400}"]
    return out


def main() -> None:
    flops = respdiff_flops()
    print(f"{NAME}: {', '.join(f'{m} {RUNS[m][0]}' for m in MODELS)} ({VARIANT}); issue subjects left out; "
          f"results under {OUTPUT_ROOT}", flush=True)
    subject_rows, windows, checks, skipped = [], [], [], []
    aliases: Dict[str, str] = {}  # In-House subject id -> IH-<number> (every output table)
    for d_index, dataset in enumerate(DATASET_ORDER):
        folds = {label: run_folds(label, dataset, skipped) for label in MODELS}
        if dataset == "STEAM2":
            aliases.update({s: public(dataset, s) for f in folds.values() for s in f})
        if not any(folds.values()):
            skipped.append({"Dataset": dataset, "Model": "both", "Subject": "", "Reason": "no fold results"})
            continue
        try:
            recordings = read_recordings(KEYS[dataset])
        except Exception as exc:
            skipped.append({"Dataset": dataset, "Model": "both", "Subject": "",
                            "Reason": f"data not read: {type(exc).__name__}: {exc}"})
            continue
        if dataset == "STEAM2":
            aliases.update({s: public(dataset, s) for s in recordings})
        for position, number_in_order in enumerate(SUBJECT_ORDER[dataset]):
            subject = subject_id(dataset, number_in_order, list(recordings))
            if subject is None:
                skipped.append({"Dataset": dataset, "Model": "both", "Subject": number_in_order,
                                "Reason": "not in the data"})
                continue
            if subject in ISSUE_SUBJECTS.get(dataset, ()):
                continue
            recs = recordings[subject]
            names = {rec.name: rec for rec in recs}
            line = []
            for label in MODELS:
                fold = folds[label].get(subject)
                if fold is None:
                    if not any(s["Model"] == label and s["Subject"] == shown(dataset, subject)
                               and s["Dataset"] == dataset for s in skipped):
                        skipped.append({"Dataset": dataset, "Model": label, "Subject": shown(dataset, subject),
                                        "Reason": "no fold result"})
                    continue
                try:
                    outputs, stored, segments = respdiff_series(fold["npz"])
                    unknown = sorted(set(outputs) - set(names))
                    if unknown:
                        raise ValueError(f"recordings not in the raw data: {unknown[:3]}")
                    rows = score_model(dataset, subject, label, recs, {names[n].index: o for n, o in outputs.items()})
                    diffs = []
                    for name, reference in stored.items():
                        ref = reference_of(names[name])[0]
                        m = min(len(ref), len(reference))
                        diffs.append(float(np.max(np.abs(ref[:m] - reference[:m]))) if m else float("nan"))
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}".replace(subject, shown(dataset, subject))
                    skipped.append({"Dataset": dataset, "Model": label, "Subject": shown(dataset, subject),
                                    "Reason": f"outputs not used: {reason}"})
                    continue
                windows += rows
                row = subject_row(dataset, subject, label, fold, rows, segments, flops)
                row["Order"] = d_index * 1000 + position
                subject_rows.append(row)
                checks.append({"Dataset": dataset, "Subject": shown(dataset, subject), "Model": label,
                               "Recordings_Used": len(outputs), "Recordings_Read": len(recs), "Segments": segments,
                               "Stored_Reference_Max_Abs_Diff": max(diffs) if diffs else float("nan"),
                               "Epochs_in_Training_Log": fold["logged_epochs"], "Epochs": fold["epochs"],
                               "Samples_per_Segment": fold["n_samples"]})
                line.append(f"{label} {row['MAE_FFT']:.2f}")
            if line:
                print(f"  {DATASET_LABEL[dataset]} {shown(dataset, subject)}: MAE " + ", ".join(line), flush=True)
    if not subject_rows:
        raise SystemExit("Nothing scored; check RUNS and the data paths in the settings.")
    subjects = pd.DataFrame(subject_rows)
    stats = subjects.drop(columns=["Dataset"]).rename(columns={"Dataset_Key": "Dataset"})
    summary, _, wilcoxon_table = compare(stats, list(MODELS), MEASURES)
    tested = [MEASURES[c][0] for c in TESTED]
    wilcoxon_table = wilcoxon_table[wilcoxon_table["Measure"].isin(tested)].drop(
        columns=["P_Bonferroni"]).reset_index(drop=True)  # one pair: no correction
    if len(wilcoxon_table):
        wilcoxon_table["Significance"] = [("**" if p < 0.01 else "*" if p < 0.05 else "ns") if np.isfinite(p) else ""
                                          for p in wilcoxon_table["P"]]
    group_order = {g: k for k, g in enumerate([DATASET_LABEL[d] for d in DATASET_ORDER] + [ALL])}
    for k, frame in enumerate((summary, wilcoxon_table)):
        if len(frame):
            frame["Group"] = frame["Group"].map(lambda g: DATASET_LABEL.get(g, g))
            frame = frame.sort_values("Group", key=lambda g: g.map(group_order), kind="stable").reset_index(drop=True)
            if k == 0:
                summary = frame
            else:
                wilcoxon_table = frame
    efficiency = []
    for model in MODELS:
        rows = subjects[subjects["Model"] == model]
        efficiency.append({
            "Model": model, "Epochs": RUNS[model][1], "Parameters": flops["Parameters"],
            "Encoders_MFLOPs_per_Segment": flops["Encoders"] / 1e6,
            "Noise_Network_MFLOPs_per_Step": flops["Head"] / 1e6,
            "Steps_x_Samples": " / ".join(f"{int(NUM_STEPS)} x {s:g}"
                                          for s in sorted(rows["Samples_per_Segment"].unique())),
            "Inference_GFLOPs_per_Min": mean_sd(rows["Inference_GFLOPs_per_Min"], 1),
            "Inference_ms_per_Min (all folds)": mean_sd(rows["Inference_ms_per_Min"], 1),
            "Training_Min_per_Fold (all folds)": mean_sd(rows["Training_Min_per_Fold"], 1),
            "Training_Sec_per_Epoch (all folds)": mean_sd(rows["Training_Sec_per_Epoch"], 2),
            "Training_TFLOPs_per_Fold (all folds)": mean_sd(rows["Training_TFLOPs_per_Fold"], 1),
            "Training_Peak_GPU_GB (all folds)": mean_sd(rows["Training_Peak_GPU_GB"], 2),
            "Folds": int(len(rows)), "Segments": int(rows["Segments"].sum())})
    settings = pd.DataFrame([
        *[(model, f"{RUNS[model][0]}\\{VARIANT} (folds trained with {RUNS[model][1]} epochs)") for model in MODELS],
        ("Windows", "60 s every 20 s at 30 Hz from the start of every recording, the reference measurable"),
        ("MAE_FFT / PCC", "RespDiff's reference and FFT rate; PCC_plain without alignment; PCC_fv2 after one sign "
                          f"and lag (<= {PCC_MAX_LAG_SEC:g} s) alignment per recording; subject = mean of windows"),
        ("Inference time", "Sampling_Seconds recorded by each run for the fold (DDPM 50 steps x its samples per 5 s "
                           "segment), per minute of the subject's PPG"),
        ("FLOPs", "counted here, 2 per multiply-add of every convolution, linear and recurrent layer: PPG encoders "
                  "once + noise network steps x samples per 5 s segment; training: 3 x one forward pass per "
                  "training segment per epoch x epochs"),
        ("Training time", "Training_Seconds recorded by each run for the fold (a reused trained model: the seconds "
                          "of its training log); per epoch = per fold / epochs"),
        ("Statistics", "Wilcoxon signed-rank 100 vs 400 epochs per dataset and over all datasets on the subjects "
                       "both runs have (the Summary uses the same subjects); FLOPs not tested"),
        ("Issue subjects", "left out: " + "; ".join(f"{d} {', '.join(s)}" for d, s in ISSUE_SUBJECTS.items())),
        ("Made", time.strftime("%Y-%m-%d %H:%M:%S"))], columns=["Item", "Value"])
    sheets = {"Summary": summary, "Subjects": wide_subjects(subjects),
              "Subjects_Long": subjects.sort_values(["Order", "Model"]).drop(columns=["Order", "Dataset_Key"]),
              "Wilcoxon": wilcoxon_table, "Efficiency": pd.DataFrame(efficiency), "Windows": pd.DataFrame(windows),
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
    if len(summary):
        table = summary.pivot_table(index=["Group", "Model"], columns="Measure", values="Mean ± SD", aggfunc="first")
        shown_columns = [MEASURES[c][0] for c in MEASURES if MEASURES[c][0] in table.columns]
        print("\nSummary (mean ± SD, subjects both runs have):\n" + table[shown_columns].to_string(), flush=True)
    if len(wilcoxon_table):
        print("\nWilcoxon 100 vs 400 epochs:\n"
              + wilcoxon_table[["Group", "Measure", "N_Subjects", "Mean_A", "Mean_B", "P", "Significance"]]
              .to_string(index=False), flush=True)
    print(f"\n{NAME}: {subjects['Subject'].nunique()} subjects; results under {OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()

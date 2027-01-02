# -*- coding: utf-8 -*-
r"""270102_Proposed_RF_ICML_v3: the receptive-field (RF) experiment of the proposed model in one code - the dilated
conditions of 270102_Proposed_RF_ICML_v1 and the same RFs without dilation - LOSOCV on every subject of CapnoBase,
BIDMC and STEAM2, in the results folder of v1 (folds v1 has finished are skipped). One file (press F5 once).

Everything is the code of Proposed_Model_fv.py, condition A (BIDMC and STEAM2 target polarity as recorded; the
main condition of the comparison), copied unchanged, except the kernel sizes and dilations of the temporal pattern
extractor (TPE) - the depthwise residual encoder (4 blocks of 2 convolutions, 24 channels):

  condition            kernel per block  dilations   TPE RF (64 Hz)        of the 10 s input  network RF  params
  v1, dilated (OUTPUT_ROOT\<condition folder>)
  RF1_much_smaller     3                 1-1-1-1       17 samples =  0.27 s       2.7%          4.88 s      7,073
  RF2_smaller          15                1-1-1-1      113 samples =  1.77 s      17.7%          6.38 s      9,377
  RF3_current          15                1-2-4-8      421 samples =  6.58 s      65.8%         11.19 s      9,377
  RF4_slightly_larger  15                1-3-6-12     617 samples =  9.64 s      96.4%         14.25 s      9,377
  RF5_much_larger      15                1-4-16-32   1485 samples = 23.20 s     232.0%         27.81 s      9,377
  without dilation (OUTPUT_ROOT\No_Dilation\<condition folder>)
  RF3_no_dilation      15, 29, 57, 113   1-1-1-1      421 samples =  6.58 s      65.8%         11.19 s     16,769
  RF4_no_dilation      15, 43, 85, 169   1-1-1-1      617 samples =  9.64 s      96.4%         14.25 s     21,473
  RF5_no_dilation      15, 57, 225, 449  1-1-1-1     1485 samples = 23.20 s     232.0%         27.81 s     42,305

  TPE RF = 1 + 2 sum over blocks of (kernel - 1) dilation; network RF adds the longest stem kernel (128 samples) and
  the dilated decoder (kernels 7, 5; dilations 12, 24). Without dilation every layer keeps the receptive field of its
  dilated layer: kernel 15 with dilation d spans (15 - 1) d + 1 samples, so the kernel of the block is that span with
  dilation 1 (both convolutions of a block alike; every sample of the span instead of every d-th). The kernels are
  odd (the output keeps the 640 samples of the input); the larger kernels give more parameters (depthwise: 24
  weights per kernel element). RF1 and RF2 have no dilation already. The first dilation is 1 in every dilated
  condition (no gridding).
Trained here: RF1, RF2, RF4, RF5 (dilated) and RF3, RF4, RF5 without dilation. RF3_current (the proposed model,
  kernel 15, dilations 1-2-4-8) is not trained: Proposed_Model_fv A seed 0 has it (same code and seed; on fixtures
  v1 gave its test outputs bit for bit). Folds of v1 are recognized by their fold key (code name of v1 in it,
  FOLD_KEY_CODE), so whatever v1 has finished is skipped and an interrupted fold continues from its last epoch.
Kept (Proposed_Model_fv): network otherwise unchanged (stems 32/64/128, 1x1 fusion, decoder, tanh head), raw PPG at
  64 Hz in 10 s non-overlapping windows, every window used (no selection), waveform loss, AdamW (2e-4, weight decay
  5e-5), up to 240 epochs with early stopping (at least 20, patience 25), batch 48, jitter, temporal validation (last
  20% of every training subject's windows), the seeds (seed 0: the seed of Proposed_Model_fv A seed 0 and of v1), one
  model per fold, no ensemble, the data readers, resampling and the CapnoBase processing.
Changed: make_encoder, DeepOnlyV16Decoder and ModelOptions take the encoder kernel size (one for every block or one
  per block) and dilations (defaults: the proposed model); the fold key, fold summary and outputs record the RF
  condition; the runs are the RF conditions.

Outputs (OUTPUT_ROOT = D:\PPG2RSP_Modeling_fv\270102_Proposed_RF_ICML_v1, the folder of v1)
  RF1_much_smaller_k3_d1-1-1-1\, RF2_smaller_k15_d1-1-1-1\, RF4_slightly_larger_k15_d1-3-6-12\,
  RF5_much_larger_k15_d1-4-16-32\                                             (v1's folders, continued)
  No_Dilation\RF3_no_dilation_k15-29-57-113_d1-1-1-1\, No_Dilation\RF4_no_dilation_k15-43-85-169_d1-1-1-1\,
  No_Dilation\RF5_no_dilation_k15-57-225-449_d1-1-1-1\                         (new)
  each <condition folder>\seed{k}\{CapnoBase | BIDMC | STEAM2}\ with Models\{subject}_best.pth,
    Predictions\{subject}_test_outputs.npz (predictions and targets of every 10 s window of the held-out subject),
    Learning_Curves\{subject}.csv and Fold_Results\{subject}.json (epochs, best epoch, training time, windows,
    parameters, seed, RF condition) - the files of Proposed_Model_fv
  Summary\RF_Conditions.csv (every condition: kernels, dilations, RF in samples, seconds and % of the input,
  parameters), Folds_<condition>_seed{k}.csv, Recordings_<dataset>.csv, Failed_Folds.csv,
  270102_Proposed_RF_ICML_v3_provenance.json
Runs (RUNS below): RF1, RF2, RF4, RF5, then RF3, RF4 and RF5 without dilation (seed 0 each). Resume: run again (F5).
Run on the GPU (Proposed_Model_fv: about 8 h per condition for the three datasets; the larger kernels take longer).
Data paths: the settings below.
"""
import csv
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
from scipy import stats
from scipy.signal import butter, correlate, filtfilt, resample, resample_poly, sosfiltfilt, welch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

# ===========================================================================
# Settings of this code (data paths: those of 261228_ICML_Comparison_v6)
# ===========================================================================
NAME = "270102_Proposed_RF_ICML_v3"
# v3 continues 270102_Proposed_RF_ICML_v1 in its results folder: folds it has finished are skipped (same fold key)
V1_NAME = "270102_Proposed_RF_ICML_v1"
OUTPUT_ROOT = Path(r"D:\PPG2RSP_Modeling_fv") / V1_NAME
FOLD_KEY_CODE = V1_NAME  # the code name in the fold key: the one of v1, so its finished folds count as done
NO_DILATION_DIR = "No_Dilation"  # subfolder of OUTPUT_ROOT with the conditions without dilation
CAPNOBASE_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Opendata\Capnobase\data\csv"
BIDMC_MAT = (r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\bidmc-ppg-and-respiration-dataset-1.0.0"
             r"\bidmc-ppg-and-respiration-dataset-1.0.0\bidmc_data.mat")
STEAM2_PPG_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\PPG\2back_raw_v2"
STEAM2_RSP_DIR = r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed\RSP\2back_raw_v2"
CONDITIONS = {
    "A": {"folder": "A_as_recorded", "label": "BIDMC and STEAM2 target polarity as recorded (main)",
          "profiles": {"capnobase": "capnography_wide_rr", "bidmc": "adult_belt_as_recorded",
                       "steam2": "adult_belt_as_recorded"},
          "datasets": ("capnobase", "bidmc", "steam2")},
}
CONDITION = "A"  # every receptive-field condition is trained under condition A of Proposed_Model_fv (main)
# Receptive-field conditions of the temporal pattern extractor (the depthwise dilated residual encoder: 4 blocks of
# 2 convolutions, 24 channels). Only its kernel size (one for every block, or one per block) and dilations change;
# TPE RF = 1 + 2 sum over blocks of (kernel - 1) dilation, in samples at 64 Hz; the input window is 640 samples
# (10 s). Each condition has its own results folder.
RF_CONDITIONS = {
    # 270102_Proposed_RF_ICML_v1 (kernel 15, dilated; folders of v1)
    "RF1_much_smaller": {"folder": "RF1_much_smaller_k3_d1-1-1-1", "kernel": 3, "dilations": (1, 1, 1, 1)},
    "RF2_smaller": {"folder": "RF2_smaller_k15_d1-1-1-1", "kernel": 15, "dilations": (1, 1, 1, 1)},
    "RF3_current": {"folder": "RF3_current_k15_d1-2-4-8", "kernel": 15, "dilations": (1, 2, 4, 8)},
    "RF4_slightly_larger": {"folder": "RF4_slightly_larger_k15_d1-3-6-12", "kernel": 15, "dilations": (1, 3, 6, 12)},
    "RF5_much_larger": {"folder": "RF5_much_larger_k15_d1-4-16-32", "kernel": 15, "dilations": (1, 4, 16, 32)},
}
# RF3, RF4 and RF5 without dilation: every layer keeps the receptive field of its layer above - kernel 15 with
# dilation d spans (15 - 1) d + 1 samples, so the kernel of the block is that span with dilation 1 (both convolutions
# of a block alike); the TPE RF is the same. RF1 and RF2 have no dilation already.
for _name in ("RF3_current", "RF4_slightly_larger", "RF5_much_larger"):
    _kernels = tuple((RF_CONDITIONS[_name]["kernel"] - 1) * d + 1 for d in RF_CONDITIONS[_name]["dilations"])
    _short = _name.split("_")[0]
    RF_CONDITIONS[f"{_short}_no_dilation"] = {
        "folder": f"{NO_DILATION_DIR}/{_short}_no_dilation_k{'-'.join(map(str, _kernels))}_d1-1-1-1",
        "kernel": _kernels, "dilations": (1, 1, 1, 1), "same_layer_spans_as": _name}
del _name, _kernels, _short  # RF3: 15-29-57-113; RF4: 15-43-85-169; RF5: 15-57-225-449
# RF condition and seed, in this order. RF3_current (kernel 15, dilations 1-2-4-8) is the proposed model: not trained
# here (Proposed_Model_fv A seed 0 has it: same code and seed); the folds v1 has finished are skipped.
RUNS = (("RF1_much_smaller", 0), ("RF2_smaller", 0), ("RF4_slightly_larger", 0), ("RF5_much_larger", 0),
        ("RF3_no_dilation", 0), ("RF4_no_dilation", 0), ("RF5_no_dilation", 0))

# ===========================================================================
# Code of 261228_ICML_Comparison_v6.py, copied unchanged (constants, data readers, filters, model, loss, training)
# ===========================================================================
DATASET_CONFIGS = {
    "bidmc": {
        "label": "BIDMC",
        "data_path": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed"
            r"\bidmc-ppg-and-respiration-dataset-1.0.0"
            r"\bidmc-ppg-and-respiration-dataset-1.0.0\bidmc_data.mat"
        ),
        "target_fs": 128,
        "default_fs": 125,
        # v2: the impedance with the polarity it was recorded with (v1: adult_fixed_band, the sign chosen per
        # segment from the zero-lag correlation with the PPG); band, rate range and scoring unchanged.
        "profile": "adult_belt_as_recorded",
    },
    "capnobase": {
        "label": "CapnoBase",
        "data_path": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Opendata"
            r"\Capnobase\data\csv"
        ),
        "target_fs": 128,
        "default_fs": 300,
        "profile": "capnography_wide_rr",
        # Expert CO2 breath annotations ({case}_8min_labels.csv) are the
        # ground truth when present; detection is the fallback.
        # v2: not used (v1: the training target - label-phase waveform - and the quality of the training
        # windows); the training target is the capnogram (capnography_target "co2"), the training windows are
        # checked on it as for BIDMC and STEAM2. The labels file is still read for the artifact spans.
        "expert_breath_labels": False,
        # Expert artifact spans: PPG artifacts are unusable input samples,
        # CO2 artifacts invalidate the reference (training windows and
        # scored minutes that overlap them are excluded).
        "use_artifact_labels": True,
    },
    "steam2": {
        "label": "STEAM2",
        "ppg_dir": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed"
            r"\PPG\2back_raw_v2"
        ),
        "rsp_dir": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed"
            r"\RSP\2back_raw_v2"
        ),
        "target_fs": 128,
        # EEGLAB sessions (EEG.data, EEG.srate = 200 Hz, one channel labelled
        # PPG or RSP); default_fs is used only when a file has no srate.
        "default_fs": 200,
        # v2: the belt with the polarity it was recorded with (v1: adult_fixed_band, the sign chosen per
        # segment from the zero-lag correlation with the PPG); band, rate range and scoring unchanged.
        "profile": "adult_belt_as_recorded",
    },
}
DATASET_ORDER = ("capnobase", "bidmc", "steam2")
EXCLUDED_SUBJECTS = {"capnobase": (), "bidmc": (), "steam2": ()}


@dataclass(frozen=True)
class WindowSpec:
    order: int
    window_sec: float
    stride_sec: float
    name: str
    label: str
WINDOW_SPECS = (
    WindowSpec(1, 10.0, 10.0, "w10s_nonoverlap", "10 s / 0% overlap"),
)
PPG_INPUT = "raw"
TARGET_FS = 64  # model and analysis sampling rate (Hz)
BATCH_SIZE = 48
DEFAULT_EPOCHS = 240
MIN_EPOCHS = 20
PATIENCE = 25
LEARNING_RATE = 2e-4
WEIGHT_DECAY_261007 = 5e-5
FIXED_WEIGHT_DECAY = WEIGHT_DECAY_261007
LOSS_WEIGHTS = (0.45, 0.45, 0.10)
VAL_WINDOW_RATIO = 0.20
RESP_BAND_HZ = (0.1, 0.5)
RR_BAND_BPM = (6.0, 30.0)  # RR representable in the 0.1-0.5 Hz analysis band
CTO_PEAK_FRACTION = 0.2  # count-orig: peaks above 0.2 x Q3 of all peak values
CTO_PEAK_QUANTILE = 0.75
BREATH_BLOCK_SEC = 60.0  # continuous breath detection in blocks with margins
BREATH_BLOCK_MARGIN_SEC = 10.0
SHIFT_AUG_SEC = 0.094
STEM_FUSION_MODES = ("conv1x1", "none")
PPG_HR_MIN_BPM = 40.0
PPG_HR_MAX_BPM = 180.0
PPG_PULSE_BAND = (0.5, 5.0)
ANALYSIS_PROFILES = {
    "adult_fixed_band": {
        "description": "v16 processing: fixed 0.1-0.5 Hz, sign alignment",
        "band_hz": RESP_BAND_HZ,
        "adaptive_upper": False,
        "rr_band_bpm": RR_BAND_BPM,
        "min_breath_interval_sec": 1.5,
        "ppg_hr_range_bpm": (PPG_HR_MIN_BPM, PPG_HR_MAX_BPM),
        "ppg_spectral_beat_distance": False,
        "max_target_lag_sec": 0.0,  # no lag search: v16 zero-lag sign alignment
        "fixed_target_polarity": False,
        "target_polarity": "zero_lag_sign",
        "fft_subharmonic_check": False,
        "resampler": "fft",
    },
    # STEAM2 belt: as adult_fixed_band, but the reference keeps the polarity it
    # was recorded with (one belt type for every subject). The v16 zero-lag
    # sign rule picks the sign from the correlation of the PPG and the belt in
    # the respiratory band at zero lag, which is near zero for the belt (the
    # PPG respiratory modulation is a variable fraction of a cycle off the
    # chest movement), so it flips the target at random between sessions.
    "adult_belt_as_recorded": {
        "description": "v16 processing: fixed 0.1-0.5 Hz, reference polarity as recorded",
        "band_hz": RESP_BAND_HZ,
        "adaptive_upper": False,
        "rr_band_bpm": RR_BAND_BPM,
        "min_breath_interval_sec": 1.5,
        "ppg_hr_range_bpm": (PPG_HR_MIN_BPM, PPG_HR_MAX_BPM),
        "ppg_spectral_beat_distance": False,
        "max_target_lag_sec": 0.0,  # no lag search
        "fixed_target_polarity": True,
        "target_polarity": "as_recorded",
        "fft_subharmonic_check": False,
        "resampler": "fft",
    },
    # Revised version: capnography_wide_rr (below) is the processing of every dataset (CapnoBase, BIDMC, STEAM2).
    "capnography_wide_rr": {
        "description": (
            "0.05 Hz to clip(0.5 x PPG heart rate, 0.5, 1.0) Hz, capnogram "
            "delay alignment with fixed polarity, 40-220 bpm PPG beats"
        ),
        # Lower edge 0.05 Hz keeps 5 bpm breathing; the upper edge follows
        # the PPG heart rate (an octave below it, so the cardiac component
        # stays strongly attenuated) up to 1.0 Hz = 60 bpm.
        "band_hz": (0.05, 1.0),
        "adaptive_upper": True,
        "rr_band_bpm": (3.0, 60.0),
        "min_breath_interval_sec": 0.8,  # up to 75 bpm
        "ppg_hr_range_bpm": (40.0, 220.0),
        "ppg_spectral_beat_distance": True,
        # Lag search window: at least 3 s (sidestream transport delay) and at
        # least half a breath period, because the PPG follows breathing
        # mechanics while CO2 follows gas exchange (about a quarter cycle
        # later), and positive-pressure ventilation inverts the PPG
        # modulation. Polarity is fixed: high CO2 is expiration.
        "max_target_lag_sec": 3.0,
        "fixed_target_polarity": True,
        # Waveform target when expert breath labels exist: "phase" is a
        # respiratory-phase waveform built from the labels (see
        # label_phase_waveform); "co2" is the band-passed capnogram.
        # v2: "co2", the signal the model is scored against (v1: "phase")
        "capnography_target": "co2",
        "fft_subharmonic_check": True,  # trapezoid capnogram harmonics
        "resampler": "poly",
    },
}
MAX_TARGET_LAG_SEC = 15.0  # upper bound of the lag window (half of 4 bpm)
ADAPTIVE_UPPER_HR_FRACTION = 0.5
ADAPTIVE_UPPER_LIMITS_HZ = (0.5, 1.0)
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


def block_kernels(kernel: Union[int, Sequence[int]], blocks: int) -> Tuple[int, ...]:
    """270102: the kernel size of every encoder block (one size for every block, or one per block)."""
    kernels = tuple(int(k) for k in kernel) if isinstance(kernel, (tuple, list)) else (int(kernel),) * int(blocks)
    if len(kernels) != int(blocks) or any(k % 2 == 0 for k in kernels):
        raise ValueError(f"encoder kernels {kernels}: one odd size per block ({blocks} blocks)")
    return kernels


def kernel_text(kernel: Union[int, Sequence[int]]) -> str:
    return "-".join(str(int(k)) for k in kernel) if isinstance(kernel, (tuple, list)) else str(int(kernel))


def kernel_value(kernel: Union[int, Sequence[int]]):
    """The kernel as stored in the fold key and summary: an int for one size, else a list / text per block."""
    return [int(k) for k in kernel] if isinstance(kernel, (tuple, list)) else int(kernel)


@dataclass(frozen=True)
class ModelOptions:
    stem_fusion: str = "conv1x1"
    dropout: float = MODEL_CONFIG["dropout"]
    decoder_dilations: Tuple[int, ...] = tuple(MODEL_CONFIG["decoder_dilations"])
    # 270102: receptive-field conditions (kernel: one for every block, or a tuple with one per block)
    encoder_kernel_size: Union[int, Tuple[int, ...]] = int(MODEL_CONFIG["encoder_kernel_size"])
    encoder_dilations: Tuple[int, ...] = tuple(MODEL_CONFIG["encoder_dilations"])
    # Training setting stored with the model (not part of the network).
    weight_decay: float = FIXED_WEIGHT_DECAY

    @property
    def key(self) -> str:
        return "rrwavenet_fs{}_{}_enck{}d{}_dec{}_p{:.2f}_wd{:g}_tempval".format(
            TARGET_FS,
            "stemfusion" if self.stem_fusion == "conv1x1" else "nostemfusion",
            kernel_text(self.encoder_kernel_size),
            "-".join(str(value) for value in self.encoder_dilations),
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
            f"3 stem branches x 8 filters, {fusion}, residual encoder (kernel {kernel_text(self.encoder_kernel_size)}, "
            f"dilations {'/'.join(str(value) for value in self.encoder_dilations)}), "
            f"decoder dilations {dilations}, dropout {self.dropout:.2f}, "
            f"weight decay {self.weight_decay:g} (every parameter), temporal validation"
        )

    def build(self) -> "DeepOnlyV16Decoder":
        return DeepOnlyV16Decoder(
            stem_fusion=self.stem_fusion,
            dropout=self.dropout,
            decoder_dilations=self.decoder_dilations,
            encoder_kernel_size=self.encoder_kernel_size,
            encoder_dilations=self.encoder_dilations,
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def stable_seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def is_excluded(dataset_key: str, subject: object) -> bool:
    """Revised version: whether the subject is one of the removed subjects of the dataset."""
    name = str(subject).strip().lower()
    return any(name == str(item).strip().lower() for item in EXCLUDED_SUBJECTS.get(dataset_key, ()))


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


def bandpass_filter(
    signal: np.ndarray,
    fs: int,
    low: float,
    high: float,
    order: int = 3,
) -> Tuple[np.ndarray, int]:
    arr, replaced = sanitize_signal(signal)
    nyquist = 0.5 * float(fs)
    low = max(float(low), 1e-5)
    high = min(float(high), nyquist * 0.99)
    if arr.size < max(32, order * 6 + 1) or high <= low:
        return arr.astype(np.float64), replaced
    b, a = butter(order, [low / nyquist, high / nyquist], btype="band")
    try:
        filtered = filtfilt(b, a, arr)
    except ValueError:
        filtered = arr
    return np.asarray(filtered, dtype=np.float64), replaced


def maybe_resample_with_mask(
    signal: np.ndarray,
    source_fs: float,
    target_fs: float,
    method: str = "fft",
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a signal and retain a finite-sample validity mask.

    "fft" is the v16 resampler. "poly" (anti-aliased polyphase) is used for
    CapnoBase: FFT resampling treats the 8 min record as periodic and rings
    at the sharp edges of the capnogram.
    """
    raw = np.asarray(signal, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw).astype(np.float64)
    clean, _ = sanitize_signal(raw)
    if int(round(source_fs)) == int(round(target_fs)):
        return clean.astype(np.float32), finite >= 0.5
    if method == "poly":
        source, target = int(round(source_fs)), int(round(target_fs))
        divisor = math.gcd(source, target)
        up, down = target // divisor, source // divisor
        signal_out = resample_poly(clean, up, down).astype(np.float32)
        mask_out = resample_poly(finite, up, down) >= 0.5
        return signal_out, mask_out
    target_len = max(1, int(round(len(clean) * target_fs / float(source_fs))))
    signal_out = resample(clean, target_len).astype(np.float32)
    mask_out = resample(finite, target_len) >= 0.5
    return signal_out, mask_out


def resample_signal_poly(
    signal: np.ndarray,
    source_fs: float,
    target_fs: float,
) -> np.ndarray:
    arr, _ = sanitize_signal(signal)
    source_fs = int(round(float(source_fs)))
    target_fs = int(round(float(target_fs)))
    if source_fs == target_fs:
        return arr.astype(np.float32)
    divisor = math.gcd(source_fs, target_fs)
    return resample_poly(
        arr,
        target_fs // divisor,
        source_fs // divisor,
    ).astype(np.float32)


def align_target_orientation(
    ppg_low: np.ndarray,
    rsp_low: np.ndarray,
) -> np.ndarray:
    """Preserve v16 target orientation without using it for quality selection."""
    x, _ = sanitize_signal(ppg_low)
    y, _ = sanitize_signal(rsp_low)
    length = min(len(x), len(y))
    x = x[:length]
    y = y[:length]
    if length >= 2:
        x_centered = x - float(np.mean(x))
        y_centered = y - float(np.mean(y))
        if float(np.mean(x_centered * y_centered)) < 0.0:
            y = -y
    return y.astype(np.float32)


def sos_bandpass(
    signal: np.ndarray,
    fs: int,
    low: float,
    high: float,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass in second-order sections.

    Used for the wide capnography band: at 0.05 Hz and 128 Hz the transfer
    function form of the v16 filter is numerically fragile.
    """
    arr, _ = sanitize_signal(signal)
    nyquist = 0.5 * float(fs)
    high = min(float(high), nyquist * 0.99)
    if arr.size < max(32, order * 6 + 1) or high <= low:
        return arr.astype(np.float64)
    sos = butter(order, [low / nyquist, high / nyquist], btype="band", output="sos")
    try:
        return np.asarray(sosfiltfilt(sos, arr), dtype=np.float64)
    except ValueError:
        return arr.astype(np.float64)


def estimate_ppg_heart_rate_hz(
    ppg_signal: np.ndarray,
    fs: int,
    hr_range_bpm: Tuple[float, float],
) -> float:
    """Spectral heart rate of the PPG pulse band (Welch, 16 s segments)."""
    pulse, _ = bandpass_filter(ppg_signal, fs, PPG_PULSE_BAND[0], PPG_PULSE_BAND[1])
    if len(pulse) < 4 * fs or float(np.std(pulse)) < 1e-8:
        return np.nan
    freqs, power = welch(pulse, fs=fs, nperseg=min(len(pulse), int(16 * fs)))
    band = (freqs >= hr_range_bpm[0] / 60.0) & (freqs <= hr_range_bpm[1] / 60.0)
    if not band.any():
        return np.nan
    return float(freqs[band][np.argmax(power[band])])


def resolve_respiratory_band(profile: dict, hr_hz: float) -> Tuple[float, float]:
    """Analysis band of one segment, from the profile and the PPG heart rate."""
    low, high = profile["band_hz"]
    if profile["adaptive_upper"]:
        if np.isfinite(hr_hz):
            high = float(
                np.clip(ADAPTIVE_UPPER_HR_FRACTION * hr_hz, *ADAPTIVE_UPPER_LIMITS_HZ)
            )
        else:
            high = ADAPTIVE_UPPER_LIMITS_HZ[0]
    return float(low), float(high)


def respiratory_filter(
    signal: np.ndarray,
    fs: int,
    band: Tuple[float, float],
    profile: dict,
) -> np.ndarray:
    """Respiratory band-pass: the v16 filter for the adult profile, SOS otherwise."""
    if not profile["adaptive_upper"] and tuple(band) == tuple(RESP_BAND_HZ):
        return bandpass_filter(signal, fs, band[0], band[1])[0]
    return sos_bandpass(signal, fs, band[0], band[1])


def shift_signal(signal: np.ndarray, lag: int, fill=None) -> np.ndarray:
    """Return z with z[t] = signal[t + lag]; edges padded with `fill` or edge values."""
    arr = np.asarray(signal)
    if lag == 0 or len(arr) == 0:
        return arr.copy()
    if lag > 0:
        pad = np.full(lag, arr[-1] if fill is None else fill, dtype=arr.dtype)
        return np.concatenate([arr[lag:], pad])
    pad = np.full(-lag, arr[0] if fill is None else fill, dtype=arr.dtype)
    return np.concatenate([pad, arr[:lag]])


def align_target_lag_and_sign(
    ppg_low: np.ndarray,
    rsp_low: np.ndarray,
    fs: int,
    max_lag_sec: float,
    allow_sign_flip: bool = True,
) -> Tuple[np.ndarray, int, float, float]:
    """Delay-align the reference to the PPG respiratory component.

    The PPG modulation follows breathing mechanics; a capnogram follows gas
    exchange, about a quarter cycle later, plus the sidestream transport
    delay (1-3 s), and positive-pressure ventilation inverts the PPG
    modulation. The zero-lag correlation that v16 used to pick the sign
    therefore changes sign with each subject's RR, delay and ventilation
    mode. The lag within +-max_lag_sec with the best correlation is removed.

    With allow_sign_flip=False (capnography) only positive correlation is
    accepted: a capnogram has a physical polarity (high CO2 = expiration),
    and flipping it would also move the breath-onset targets by about half
    a cycle relative to the PPG for some subjects but not others. A window
    of at least half a breath period lets the lag alone reach every phase.
    Breath counts do not depend on this shift.

    Returns (aligned reference, lag in samples, sign, correlation); a positive
    lag means the reference lagged the PPG.
    """
    x, _ = sanitize_signal(ppg_low)
    y, _ = sanitize_signal(rsp_low)
    length = min(len(x), len(y))
    x = x[:length] - float(np.mean(x[:length]))
    y = y[:length] - float(np.mean(y[:length]))
    scale = float(np.std(x) * np.std(y))
    if length < 2 or scale < 1e-12:
        return y.astype(np.float32), 0, 1.0, np.nan
    full = correlate(y, x, mode="full", method="fft")
    lags = np.arange(-(length - 1), length)
    window = np.abs(lags) <= int(round(max_lag_sec * fs))
    values = full[window] / ((length - np.abs(lags[window])) * scale)
    best = int(np.argmax(np.abs(values) if allow_sign_flip else values))
    lag = int(lags[window][best])
    corr = float(values[best])
    sign = 1.0 if corr >= 0 or not allow_sign_flip else -1.0
    return (sign * shift_signal(y, lag)).astype(np.float32), lag, sign, corr


def instance_minmax_normalize(
    data: np.ndarray,
    feature_range: Tuple[float, float],
) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    min_value = np.min(arr, axis=-1, keepdims=True)
    max_value = np.max(arr, axis=-1, keepdims=True)
    denominator = max_value - min_value
    denominator[denominator < 1e-8] = 1.0
    scaled = (arr - min_value) / denominator
    lower, upper = feature_range
    return (scaled * (upper - lower) + lower).astype(np.float32)


def extract_window_starts(
    signal_length: int,
    fs: int,
    window_sec: float,
    stride_sec: float,
) -> np.ndarray:
    window_len = int(round(window_sec * fs))
    stride_len = int(round(stride_sec * fs))
    if signal_length < window_len:
        return np.empty(0, dtype=np.int64)
    return np.arange(
        0,
        signal_length - window_len + 1,
        stride_len,
        dtype=np.int64,
    )


def _local_extrema(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Strict local maxima and minima, as in RRest ref_cto."""
    slope = np.diff(x)
    peaks = np.flatnonzero((slope[:-1] > 0) & (slope[1:] < 0)) + 1
    troughs = np.flatnonzero((slope[:-1] < 0) & (slope[1:] > 0)) + 1
    return peaks, troughs


def _count_between(events: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """Number of events strictly between consecutive marks."""
    return np.searchsorted(events, marks[1:]) - np.searchsorted(
        events, marks[:-1], side="right"
    )


def count_orig_breaths(
    signal: np.ndarray,
    fs: int,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Count-orig breath detection on one analysis window.

    Follows RRest ref_cto (Schaefer and Kratky 2008): after z-scoring, peaks
    above 0.2 x the 75th percentile of all peak values are candidate breath
    apexes, and consecutive apexes without a dip below zero between them are
    one breath (the higher apex is kept), so a hump is never a breath.

    Two changes make it valid for capnograms as well as impedance signals:
    * a cycle is clean when the signal crosses zero upwards exactly once
      between consecutive apexes (RRest asks for exactly one sub-zero
      trough, which rejects every cycle of a flat-bottomed capnogram whose
      band-passed trough is W-shaped);
    * each breath is timed at its upward zero crossing (onset) rather than
      its apex. On long capnogram plateaus the band-passed apex jumps between
      the start and the end of the plateau, which moves breaths across minute
      edges; the onset is the point RRest uses for CapnoBase (co2_zex) and
      corresponds to the expert "start of expiration" labels.

    Returns (apex indices, onset indices with -1 where the onset lies before
    the window, cycle-based RR from clean cycles, share of the breathing time
    in clean cycles).
    """
    x, _ = sanitize_signal(signal)
    empty = np.empty(0, dtype=np.int64)
    spread = float(np.std(x)) if len(x) else 0.0
    if len(x) < 3 or spread < 1e-8:
        return empty, empty, np.nan, np.nan
    z = (x - float(np.mean(x))) / spread
    peaks, troughs = _local_extrema(z)
    if len(peaks) == 0:
        return empty, empty, np.nan, np.nan
    threshold = CTO_PEAK_FRACTION * float(np.quantile(z[peaks], CTO_PEAK_QUANTILE))
    rel_peaks = peaks[z[peaks] > threshold]
    rel_troughs = troughs[z[troughs] < 0.0]
    if len(rel_peaks) == 0:
        return empty, empty, np.nan, np.nan
    apexes = [int(rel_peaks[0])]
    for peak, n_troughs in zip(rel_peaks[1:], _count_between(rel_troughs, rel_peaks)):
        if n_troughs >= 1:
            apexes.append(int(peak))
        elif z[peak] > z[apexes[-1]]:
            apexes[-1] = int(peak)
    apexes = np.asarray(apexes, dtype=np.int64)
    upward = np.flatnonzero((z[:-1] < 0.0) & (z[1:] >= 0.0)) + 1
    previous = np.concatenate([[-1], apexes[:-1]])
    onsets = np.full(len(apexes), -1, dtype=np.int64)
    for index, (apex, before) in enumerate(zip(apexes, previous)):
        candidates = upward[(upward > before) & (upward <= apex)]
        if len(candidates):
            onsets[index] = int(candidates[-1])
    if len(apexes) < 2:
        return apexes, onsets, np.nan, np.nan
    clean = _count_between(upward, apexes) == 1
    cycles = np.diff(apexes) / float(fs)
    rr = float(60.0 / np.mean(cycles[clean])) if clean.any() else np.nan
    return apexes, onsets, rr, float(cycles[clean].sum() / cycles.sum())


def detect_breaths_continuous(filtered: np.ndarray, fs: int) -> np.ndarray:
    """Breath onsets of a continuous filtered signal.

    Count-orig runs on 60 s blocks with 10 s of context on each side, so the
    thresholds stay local when breathing depth drifts; a breath belongs to
    the block that contains its onset (upward zero crossing). Detections
    closer than 0.5 s are merged as block-edge duplicates.
    """
    length = len(filtered)
    block = int(round(BREATH_BLOCK_SEC * fs))
    margin = int(round(BREATH_BLOCK_MARGIN_SEC * fs))
    found = []
    for block_start in range(0, length, block):
        block_end = min(length, block_start + block)
        low = max(0, block_start - margin)
        high = min(length, block_end + margin)
        _, onsets, _, _ = count_orig_breaths(filtered[low:high], fs)
        onsets = onsets[onsets >= 0] + low
        found.append(onsets[(onsets >= block_start) & (onsets < block_end)])
    if not found:
        return np.empty(0, dtype=np.int64)
    breaths = np.unique(np.concatenate(found)).astype(np.int64)
    if len(breaths) > 1:
        keep = np.concatenate([[True], np.diff(breaths) >= int(round(0.5 * fs))])
        breaths = breaths[keep]
    return breaths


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


def load_bidmc_subjects(spec: WindowSpec) -> Dict[str, dict]:
    cfg = DATASET_CONFIGS["bidmc"]
    data = {}
    mat = sio.loadmat(cfg["data_path"])
    all_data = mat["data"][0]
    for index, subject_record in enumerate(all_data):
        subject = f"{index + 1:02d}"
        if is_excluded("bidmc", subject):
            print(f"[BIDMC {subject}] removed subject, left out")
            continue
        try:
            ppg = np.asarray(subject_record["ppg"][0, 0]["v"]).squeeze()
            rsp = np.asarray(
                subject_record["ref"][0, 0]["resp_sig"][0, 0]
                ["imp"][0, 0]["v"]
            ).squeeze()
            result = preprocess_subject_from_pairs(
                [(ppg, rsp, cfg["default_fs"], cfg["default_fs"])],
                spec,
                ANALYSIS_PROFILES[cfg["profile"]],
            )
            if result is not None:
                data[subject] = result
        except Exception as exc:
            print(f"[BIDMC {subject}] skipped: {exc}")
    return data
CAPNOBASE_LABEL_INDEX_BASE = 1
CAPNOBASE_RECORD_SEC = 480.0
CAPNOBASE_FILE_SUFFIXES = (".csv", ".tab")
CAPNOBASE_RR_CHECK_BPM = 2.0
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


def _artifact_spans(values: np.ndarray) -> Tuple[np.ndarray, str]:
    """(start, end) rows of an artifact field.

    The bounds are stored either interleaved (start1 end1 start2 end2 ...)
    or as all starts followed by all ends (a column-major N x 2 matrix); the
    interleaved order is the one whose values never decrease.
    """
    values = values[np.isfinite(values)]
    note = ""
    if len(values) % 2:
        values = values[:-1]
        note = "odd number of artifact bounds, last ignored"
    if len(values) < 2:
        return np.empty((0, 2)), note
    half = len(values) // 2
    if np.all(np.diff(values) >= 0):
        return values.reshape(-1, 2), note
    starts, ends = values[:half], values[half:]
    if np.all(ends >= starts) and np.all(np.diff(starts) >= 0):
        return np.column_stack([starts, ends]), note
    note = "; ".join(filter(None, [note, "artifact bounds out of order"]))
    return np.sort(values.reshape(-1, 2), axis=1), note


def read_capnobase_annotations(
    path: Path,
    ppg_fs: float,
    co2_fs: float,
    ppg_length: int,
    co2_length: int,
) -> dict:
    """Expert breaths, pulse peaks and artifact spans of one labels file.

    Event positions become zero-based sample indices of their own signal.
    The unit comes from units_x ("samples" in CapnoBase); without it, a
    breath field ending within the record duration is read as seconds. The
    one-based MATLAB index is removed unless a zero position shows that the
    file is zero-based. Breaths are the starts of expiration (the CO2
    upstroke, where the capnogram crosses zero upward after band-pass
    filtering); starts of inspiration are the fallback.
    """
    fields = read_capnobase_fields(path)
    units_name = _find_field(fields, "unit", suffix="_x")
    units_text = " ".join(fields[units_name]).lower() if units_name else ""
    events = {
        name: _field_numbers(tokens)
        for name, tokens in fields.items()
        if name.endswith("_x") and "unit" not in name
    }
    event_fields = {name: fields[name] for name in events}
    breath_name = None
    for key in ("startexp", "startinsp"):
        name = _find_field(event_fields, "co2", key)
        if name is not None and len(events[name]) >= 2:
            breath_name = name
            break
    if "sample" in units_text:
        units = "samples"
    elif "sec" in units_text or units_text.strip() == "s":
        units = "seconds"
    elif breath_name is not None and events[breath_name].max() <= CAPNOBASE_RECORD_SEC + 1.0:
        units = "seconds (inferred)"
    else:
        units = "samples (inferred)"
    zero_based = any(np.any(values == 0) for values in events.values() if len(values))
    index_base = 0 if (zero_based or units.startswith("seconds")) else CAPNOBASE_LABEL_INDEX_BASE

    warnings_list = []

    def to_samples(values: np.ndarray, fs: float) -> np.ndarray:
        values = values[np.isfinite(values)]
        return values * fs if units.startswith("seconds") else values - index_base

    def events_of(name: Optional[str], fs: float, length: int) -> np.ndarray:
        if name is None:
            return np.empty(0, dtype=np.int64)
        samples = np.round(to_samples(events[name], fs)).astype(np.int64)
        inside = (samples >= 0) & (samples < length)
        if not np.all(inside):
            warnings_list.append(
                f"{name}: {int((~inside).sum())} of {len(samples)} positions outside the record"
            )
        return np.unique(samples[inside])

    breaths = events_of(breath_name, co2_fs, co2_length)
    startinsp_name = _find_field(event_fields, "co2", "startinsp")
    pleth_peak_name = _find_field(event_fields, "pleth", "peak")
    artifacts = {"pleth": [], "co2": []}
    for name, values in events.items():
        if "artif" not in name:
            continue
        signal_name = "pleth" if "pleth" in name else "co2" if "co2" in name else None
        if signal_name is None:
            continue
        fs = ppg_fs if signal_name == "pleth" else co2_fs
        spans, note = _artifact_spans(to_samples(values, fs))
        if note:
            warnings_list.append(f"{name}: {note}")
        if len(spans):
            artifacts[signal_name].append(spans / fs)
    artifacts = {
        key: np.concatenate(spans, axis=0) if spans else np.empty((0, 2))
        for key, spans in artifacts.items()
    }
    if breath_name is None:
        warnings_list.append(f"no co2 startexp/startinsp field (fields: {list(events)[:12]})")
    elif len(breaths) < 2:
        warnings_list.append(f"{breath_name}: fewer than two breaths inside the record")
    return {
        "breaths": breaths if len(breaths) >= 2 else None,
        "breath_field": breath_name or "",
        "startinsp": events_of(startinsp_name, co2_fs, co2_length)
        if startinsp_name != breath_name
        else np.empty(0, dtype=np.int64),
        "pleth_peaks": events_of(pleth_peak_name, ppg_fs, ppg_length),
        "ppg_artifacts_sec": artifacts["pleth"],
        "co2_artifacts_sec": artifacts["co2"],
        "units": units,
        "index_base": index_base,
        "fields": sorted(events),
        "warnings": warnings_list,
    }


def read_capnobase_reference_rr(path: Path) -> Tuple[float, str]:
    """Median of the label-derived CO2 respiratory-rate trend (reference file)."""
    fields = read_capnobase_fields(path)
    name = _find_field(fields, "rr", "co2", suffix="_y")
    values = _field_numbers(fields[name]) if name else np.empty(0)
    values = values[np.isfinite(values) & (values > 0) & (values < 150)]
    return (float(np.median(values)) if len(values) else np.nan), name or ""


def _text_field(fields: Dict[str, List[str]], *parts: str) -> str:
    name = _find_field(fields, *parts)
    return " ".join(fields[name]) if name else ""


def read_capnobase_case(
    csv_dir: Path,
    case_id: str,
    default_fs: float,
    read_labels: bool = True,
) -> dict:
    """Signals, sampling rates, expert annotations and metadata of one case.

    Breath labels are zero-based sample indices at the CO2 rate, artifact
    spans are (start, end) seconds. Every assumption of the conversion
    (field names, units, index base, sampling rate source) is recorded in
    `diagnostics`, inconsistencies in `warnings`.
    """
    signal_path = capnobase_file(csv_dir, case_id, "signal")
    if signal_path is None:
        raise FileNotFoundError(f"{case_id}_8min_signal.csv not found in {csv_dir}")
    ppg, co2, signal_columns = read_capnobase_signals(signal_path)
    warnings_list = []
    param_path = capnobase_file(csv_dir, case_id, "param")
    param = read_capnobase_fields(param_path) if param_path else {}
    if param_path is None:
        warnings_list.append(f"param file missing, {default_fs:g} Hz assumed")
    ppg_fs, ppg_fs_source = _sampling_rate(param, "pleth", default_fs)
    co2_fs, co2_fs_source = _sampling_rate(param, "co2", ppg_fs)
    record_sec = len(ppg) / ppg_fs
    if abs(record_sec - CAPNOBASE_RECORD_SEC) > 2.0:
        warnings_list.append(
            f"record is {record_sec:.1f} s at {ppg_fs:g} Hz "
            f"(CapnoBase cases are {CAPNOBASE_RECORD_SEC:.0f} s): check the sampling rate"
        )
    if int(round(ppg_fs)) != int(round(co2_fs)):
        warnings_list.append(
            f"pleth {ppg_fs:g} Hz and co2 {co2_fs:g} Hz share one table of {len(ppg)} rows"
        )
    meta_path = capnobase_file(csv_dir, case_id, "meta")
    meta = read_capnobase_fields(meta_path) if meta_path else {}

    annotations = None
    labels_path = capnobase_file(csv_dir, case_id, "labels") if read_labels else None
    if read_labels and labels_path is None:
        warnings_list.append("labels file missing, breaths are detected instead")
    if labels_path is not None:
        annotations = read_capnobase_annotations(
            labels_path, ppg_fs, co2_fs, len(ppg), len(co2)
        )
        warnings_list.extend(annotations["warnings"])
    breaths = annotations["breaths"] if annotations else None
    label_rr = (
        float(60.0 * co2_fs / np.median(np.diff(breaths)))
        if breaths is not None
        else np.nan
    )
    reference_path = capnobase_file(csv_dir, case_id, "reference")
    reference_rr, reference_field = (
        read_capnobase_reference_rr(reference_path) if reference_path else (np.nan, "")
    )
    if np.isfinite(label_rr) and np.isfinite(reference_rr):
        if abs(label_rr - reference_rr) > CAPNOBASE_RR_CHECK_BPM:
            warnings_list.append(
                f"label RR {label_rr:.1f} vs reference-file RR {reference_rr:.1f} bpm: "
                "check label units and sampling rate"
            )
    empty_spans = np.empty((0, 2))
    ppg_artifacts = annotations["ppg_artifacts_sec"] if annotations else empty_spans
    co2_artifacts = annotations["co2_artifacts_sec"] if annotations else empty_spans
    age_values = [
        _field_numbers(tokens)
        for name, tokens in meta.items()
        if "age" in name.split("_")
    ]
    age_values = [values[0] for values in age_values if len(values)]
    diagnostics = {
        "CapnoBase_Signal_Columns": signal_columns,
        "CapnoBase_FS_Pleth": ppg_fs,
        "CapnoBase_FS_CO2": co2_fs,
        "CapnoBase_FS_Source": f"{ppg_fs_source},{co2_fs_source}",
        "CapnoBase_Record_Sec": float(record_sec),
        "CapnoBase_Label_Field": annotations["breath_field"] if annotations else "",
        "CapnoBase_Label_Units": annotations["units"] if annotations else "",
        "CapnoBase_Label_Index_Base": annotations["index_base"] if annotations else np.nan,
        "CapnoBase_Breath_Labels": int(len(breaths)) if breaths is not None else 0,
        "CapnoBase_Label_RR_Median_BPM": label_rr,
        "CapnoBase_Reference_RR_Median_BPM": reference_rr,
        "CapnoBase_Reference_RR_Field": reference_field,
        "CapnoBase_PPG_Artifacts": int(len(ppg_artifacts)),
        "CapnoBase_PPG_Artifact_Sec": float(np.sum(ppg_artifacts[:, 1] - ppg_artifacts[:, 0])),
        "CapnoBase_CO2_Artifacts": int(len(co2_artifacts)),
        "CapnoBase_CO2_Artifact_Sec": float(np.sum(co2_artifacts[:, 1] - co2_artifacts[:, 0])),
        "CapnoBase_Ventilation": _text_field(param, "vent") or _text_field(meta, "vent"),
        "CapnoBase_Age": float(age_values[0]) if age_values else np.nan,
        "CapnoBase_Loading_Warnings": " | ".join(warnings_list),
    }
    return {
        "ppg": ppg,
        "co2": co2,
        "ppg_fs": ppg_fs,
        "co2_fs": co2_fs,
        "breaths": breaths,
        "startinsp": annotations["startinsp"] if annotations else np.empty(0, dtype=np.int64),
        "pleth_peaks": annotations["pleth_peaks"] if annotations else np.empty(0, dtype=np.int64),
        "ppg_artifacts_sec": ppg_artifacts,
        "co2_artifacts_sec": co2_artifacts,
        "label_fields": annotations["fields"] if annotations else [],
        "diagnostics": diagnostics,
        "warnings": warnings_list,
    }


def capnobase_case_ids(csv_dir: Path) -> List[str]:
    return sorted(
        {
            path.name.split("_")[0]
            for suffix in CAPNOBASE_FILE_SUFFIXES
            for path in csv_dir.glob(f"*_8min_signal{suffix}")
        }
    )


def load_capnobase_subjects(spec: WindowSpec) -> Dict[str, dict]:
    cfg = DATASET_CONFIGS["capnobase"]
    data = {}
    csv_dir = Path(cfg["data_path"])
    for case_id in capnobase_case_ids(csv_dir):
        if is_excluded("capnobase", case_id):
            print(f"[CapnoBase {case_id}] removed subject, left out")
            continue
        try:
            # v2: the labels file is read for its artifact spans; its breath labels are dropped when
            # expert_breath_labels is off (the artifact spans and the breaths share one file).
            case = read_capnobase_case(
                csv_dir,
                case_id,
                cfg["default_fs"],
                read_labels=bool(cfg.get("expert_breath_labels") or cfg.get("use_artifact_labels")),
            )
            if not cfg.get("expert_breath_labels"):
                case["breaths"] = None
            for message in case["warnings"]:
                print(f"[CapnoBase {case_id}] {message}")
            artifacts = (
                [(case["ppg_artifacts_sec"], case["co2_artifacts_sec"])]
                if cfg.get("use_artifact_labels")
                else None
            )
            result = preprocess_subject_from_pairs(
                [(case["ppg"], case["co2"], case["ppg_fs"], case["co2_fs"])],
                spec,
                ANALYSIS_PROFILES[cfg["profile"]],
                [case["breaths"]],
                artifacts,
            )
            if result is not None:
                result["reference_diagnostics"].update(case["diagnostics"])
                data[case_id] = result
        except Exception as exc:
            print(f"[CapnoBase {case_id}] skipped: {exc}")
    return data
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


def load_steam2_subjects(spec: WindowSpec) -> Dict[str, dict]:
    cfg = DATASET_CONFIGS["steam2"]
    profile = ANALYSIS_PROFILES[cfg["profile"]]
    data = {}
    sessions = steam2_session_files(Path(cfg["ppg_dir"]), Path(cfg["rsp_dir"]))
    for subject, items in sessions.items():
        if is_excluded("steam2", subject):
            print(f"[STEAM2 {subject}] removed subject, left out")
            continue
        try:
            pairs = []
            for name, ppg_path, rsp_path in items:
                ppg = read_eeglab_channel(ppg_path, "PPG", cfg["default_fs"])
                rsp = read_eeglab_channel(rsp_path, "RSP", cfg["default_fs"])
                pieces, info = steam2_session_pieces(ppg, rsp)
                if abs(info["Length_Difference_Sec"]) > 1.0:
                    print(f"[STEAM2 {subject} {name}] PPG {info['PPG_Sec']:.1f} s vs RSP "
                          f"{info['RSP_Sec']:.1f} s; the common part is used")
                pairs += pieces
            result = preprocess_subject_from_pairs(pairs, spec, profile)
            if result is not None:
                data[subject] = result
        except Exception as exc:
            print(f"[STEAM2 {subject}] skipped: {exc}")
    return data


def load_dataset(dataset_key: str, spec: WindowSpec) -> Dict[str, dict]:
    if dataset_key == "bidmc":
        return load_bidmc_subjects(spec)
    if dataset_key == "capnobase":
        return load_capnobase_subjects(spec)
    if dataset_key == "steam2":
        return load_steam2_subjects(spec)
    raise KeyError(dataset_key)


def select_subject_indices(
    n_windows: int,
    split: str,
) -> np.ndarray:
    """v4 (261007): the temporal split of one subject's kept windows - the last
    VAL_WINDOW_RATIO for validation, the rest for training; "test" is every window."""
    if split == "test":
        return np.arange(n_windows, dtype=int)
    val_count = (
        max(1, int(round(n_windows * VAL_WINDOW_RATIO)))
        if n_windows > 1
        else 0
    )
    val_count = min(val_count, max(0, n_windows - 1))
    if split == "train":
        return np.arange(0, n_windows - val_count, dtype=int)
    if split == "val":
        return (
            np.arange(n_windows - val_count, n_windows, dtype=int)
            if val_count
            else np.empty(0, dtype=int)
        )
    raise ValueError(split)


def release_memory(device: Optional[torch.device] = None) -> None:
    """Release objects from completed folds before the next LOSOCV fold."""
    gc.collect()
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()


class SubjectWindowDataset(Dataset):
    """Lazy window view that avoids train/validation/test array duplication.

    Splits (v4, as 261007): "train"/"val" are the temporal split of every
    subject (last 20% of its kept windows for validation, Train_OK only);
    "test" is every kept window (inference never depends on the reference).
    Training windows get the v16 jitter (random shift up to SHIFT_AUG_SEC,
    gain 0.95-1.05, small noise).
    """

    def __init__(
        self,
        subject_data: Dict[str, dict],
        subjects: Sequence[str],
        split: str,
        augment: bool,
    ):
        self.subject_data = subject_data
        self.samples = []
        for subject in subjects:
            record = subject_data[subject]
            indices = select_subject_indices(len(record["low"]), split)
            if split in ("train", "val"):
                indices = indices[record["train_ok"][indices]]
            self.samples.extend((subject, int(index)) for index in indices)
        if not self.samples:
            raise RuntimeError(f"No windows available for split={split}")
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        subject, window_index = self.samples[index]
        record = self.subject_data[subject]
        x = record["low"][window_index]
        y = record["rsp"][window_index]
        e = record["event"][window_index]
        norm = float(record["event_norm"][window_index])
        x = instance_minmax_normalize(np.asarray(x, dtype=np.float32)[None, :], (0.0, 1.0))
        y = instance_minmax_normalize(np.asarray(y, dtype=np.float32)[None, :], (-1.0, 1.0))[0]
        x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32).copy())
        y_tensor = torch.from_numpy(np.asarray(y, dtype=np.float32).copy())
        e_tensor = torch.from_numpy(np.asarray(e, dtype=np.float32).copy())
        if self.augment:
            reach = int(round(SHIFT_AUG_SEC * float(record["fs"])))
            shift = random.randint(-reach, reach)
            scale = random.uniform(0.95, 1.05)
            noise_std = random.uniform(0.002, 0.01)
            if shift:
                x_tensor = torch.roll(x_tensor, shifts=shift, dims=-1)
                y_tensor = torch.roll(y_tensor, shifts=shift, dims=-1)
                e_tensor = torch.roll(e_tensor, shifts=shift, dims=-1)
            x_tensor = x_tensor * scale + torch.randn_like(x_tensor) * noise_std
        return (
            x_tensor,
            y_tensor.unsqueeze(0),
            e_tensor.unsqueeze(0),
            torch.tensor(norm, dtype=torch.float32),
        )


def make_train_loader(
    dataset: SubjectWindowDataset,
    batch_size: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def make_eval_loader(dataset: SubjectWindowDataset, batch_size: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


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


def make_encoder(
    channels: int,
    dropout: float,
    kernel_size: Optional[Union[int, Sequence[int]]] = None,
    dilations: Optional[Sequence[int]] = None,
) -> nn.Sequential:
    """270102: kernel size (one for every block or one per block) and dilations as arguments (None: MODEL_CONFIG,
    the proposed model)."""
    dilations = tuple(MODEL_CONFIG["encoder_dilations"] if dilations is None else dilations)
    kernels = block_kernels(MODEL_CONFIG["encoder_kernel_size"] if kernel_size is None else kernel_size,
                            len(dilations))
    return nn.Sequential(
        *[
            ResidualConvBlock(
                channels,
                kernel,
                dilation,
                dropout,
            )
            for kernel, dilation in zip(kernels, dilations)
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
        encoder_kernel_size: Optional[Union[int, Sequence[int]]] = None,
        encoder_dilations: Optional[Sequence[int]] = None,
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
        self.encoder = make_encoder(width, dropout, encoder_kernel_size, encoder_dilations)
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


class PearsonLoss(nn.Module):
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        pred = pred.squeeze(1)
        target = target.squeeze(1)
        pred_centered = pred - pred.mean(dim=1, keepdim=True)
        target_centered = target - target.mean(dim=1, keepdim=True)
        covariance = (pred_centered * target_centered).sum(dim=1)
        denominator = torch.sqrt(
            (pred_centered**2).sum(dim=1)
            * (target_centered**2).sum(dim=1)
        ) + 1e-6
        return 1.0 - (covariance / denominator).mean()


class DerivativeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.SmoothL1Loss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        return self.base(
            pred[:, :, 1:] - pred[:, :, :-1],
            target[:, :, 1:] - target[:, :, :-1],
        )


class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_loss = nn.SmoothL1Loss()
        self.corr_loss = PearsonLoss()
        self.shape_loss = DerivativeLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        w_time, w_corr, w_shape = LOSS_WEIGHTS
        return (
            w_time * self.time_loss(pred, target)
            + w_corr * self.corr_loss(pred, target)
            + w_shape * self.shape_loss(pred, target)
        )


class WaveformLoss(nn.Module):
    """The v16 hybrid waveform loss (the 260928 loss), with its parts."""

    def __init__(self):
        super().__init__()
        self.wave_loss = HybridLoss()

    def forward(
        self,
        wave_pred: torch.Tensor,
        wave_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        wave = self.wave_loss(wave_pred, wave_target)
        return wave, {"wave": wave.detach()}


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: WaveformLoss,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """Mean validation loss over the loader."""
    model.eval()
    sums = {"total": 0.0, "wave": 0.0}
    batches = 0
    with torch.no_grad():
        for x, y, _, _ in loader:
            wave = model(x.to(device))
            loss, parts = criterion(wave, y.to(device))
            sums["total"] += float(loss.item())
            for key, value in parts.items():
                sums[key] += float(value.item())
            batches += 1
    if batches == 0:
        return np.nan, {key: np.nan for key in sums}
    means = {key: value / batches for key, value in sums.items()}
    return means["total"], means


def atomic_torch_save(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    if path.exists():
        path.unlink()
    os.replace(temporary, path)


def predict_with_diagnostics(
    model: DeepOnlyV16Decoder,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Predicted waveforms, targets and post-fusion features."""
    model.eval()
    chunks = {
        "predictions": [],
        "targets": [],
        "features": [],
    }
    with torch.no_grad():
        for x, y, _, _ in loader:
            wave, fused = model.forward_with_diagnostics(x.to(device))
            chunks["predictions"].append(wave.squeeze(1).cpu().numpy())
            chunks["targets"].append(y.squeeze(1).numpy())
            chunks["features"].append(fused.cpu().numpy().astype(np.float32))
    if not chunks["predictions"]:
        empty = np.empty((0, 0), dtype=np.float32)
        outputs = {key: empty for key in chunks}
        outputs["features"] = np.empty((0, 0, 0), dtype=np.float32)
        return outputs
    return {
        key: np.concatenate(values).astype(np.float32)
        for key, values in chunks.items()
    }


def make_optimizer(model: DeepOnlyV16Decoder, epochs: int, weight_decay: float):
    """v4: AdamW (decoupled weight decay) on every parameter, as 261007."""
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters())}],
        lr=LEARNING_RATE,
        weight_decay=float(weight_decay),
    )
    return optimizer, CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)


def fit_model(
    model: DeepOnlyV16Decoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    min_epochs: int,
    patience: int,
    checkpoint: Path,
    state_path: Optional[Path] = None,
    weight_decay: float = FIXED_WEIGHT_DECAY,
) -> List[dict]:
    """Train with early stopping on the validation loss.

    The best validation state is saved to `checkpoint`. The cosine schedule
    spans `epochs`. With `state_path`, the full training state (weights,
    optimizer, schedule, early-stopping counters, history and the random
    number generators) is saved after every epoch, and an existing state is
    continued from, so an interrupted run resumes exactly where it stopped.
    """
    criterion = WaveformLoss()
    optimizer, scheduler = make_optimizer(model, epochs, weight_decay)
    best_val = np.inf
    patience_counter = 0
    history = []
    start_epoch = 0
    if state_path is not None and state_path.exists():
        try:
            state = torch.load(state_path, map_location=device, weights_only=False)
        except TypeError:  # v3: PyTorch before 1.13 (e.g. 1.10) has no weights_only; the state is this code's file
            state = torch.load(state_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_val = float(state["best_val"])
        patience_counter = int(state["patience_counter"])
        history = list(state["history"])
        start_epoch = int(state["epoch"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if state.get("stopped", False):
            return history
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0.0
        for x, y, _, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            wave = model(x.to(device))
            loss, _ = criterion(wave, y.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.item())
        train_loss /= max(1, len(train_loader))
        val_loss, val_parts = evaluate_loader(model, val_loader, criterion, device)
        if not np.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch + 1}")
        row = {
            "Epoch": epoch + 1,
            "Train_Loss": train_loss,
            "Val_Loss": val_loss,
            "Val_Wave_Loss": val_parts["wave"],
        }
        scheduler.step()
        history.append(row)
        if row["Val_Loss"] < best_val - 1e-4:
            best_val = row["Val_Loss"]
            atomic_torch_save(model.state_dict(), checkpoint)
            patience_counter = 0
        elif epoch + 1 >= min_epochs:
            patience_counter += 1
        stop = epoch + 1 >= min_epochs and patience_counter >= patience
        if state_path is not None:
            atomic_torch_save(
                {
                    "epoch": epoch + 1,
                    "stopped": bool(stop),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_val": best_val,
                    "patience_counter": patience_counter,
                    "history": history,
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None,
                },
                state_path,
            )
        if stop:
            break
    return history


def safe_pcc(x: np.ndarray, y: np.ndarray) -> float:
    x_arr, _ = sanitize_signal(x)
    y_arr, _ = sanitize_signal(y)
    length = min(len(x_arr), len(y_arr))
    x_arr = x_arr[:length]
    y_arr = y_arr[:length]
    if length < 2:
        return np.nan
    if np.std(x_arr) < 1e-8 or np.std(y_arr) < 1e-8:
        return np.nan
    return float(stats.pearsonr(x_arr, y_arr)[0])


def member_seed(spec: WindowSpec, dataset_key: str, subject: str, member: int) -> int:
    # Final version: unchanged, so m0 is the same model as in 261013 (the name is that of 261006).
    return stable_seed("261006-ensemble-member", spec.name, dataset_key, subject, member)


# ===========================================================================
# Proposed_Model_fv: the conditions of the comparison, the windows and the runs
# ===========================================================================
DATASET_CONFIGS["capnobase"]["data_path"] = CAPNOBASE_DIR
DATASET_CONFIGS["bidmc"]["data_path"] = BIDMC_MAT
DATASET_CONFIGS["steam2"]["ppg_dir"] = STEAM2_PPG_DIR
DATASET_CONFIGS["steam2"]["rsp_dir"] = STEAM2_RSP_DIR
DATASET_CONFIGS["capnobase"]["use_artifact_labels"] = False  # removed: expert artifact spans are not read
DATASET_CONFIGS["capnobase"]["expert_breath_labels"] = False  # removed: expert breath labels (as v2)
EXCLUDED_SUBJECTS = {key: () for key in DATASET_ORDER}  # every subject
SPEC = WINDOW_SPECS[0]  # 10 s windows, stride 10 s
EPOCHS = DEFAULT_EPOCHS
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else HERE / f"{NAME}.py"


def prepare_segment(ppg_raw: np.ndarray, rsp_raw: np.ndarray, fs: int, spec: WindowSpec, segment_id: int,
                    profile: dict) -> Optional[dict]:
    """Every window of one recording (STEAM2: one piece): the lines of preprocess_segment of v6 that make the model
    input and the target, without its quality maps and window selection and without expert labels or artifacts."""
    ppg_source = np.asarray(ppg_raw, dtype=np.float64).reshape(-1)
    ppg_raw, _ = sanitize_signal(ppg_source)
    rsp_raw_arr = np.asarray(rsp_raw, dtype=np.float64).reshape(-1)
    length = min(len(ppg_raw), len(rsp_raw_arr))
    ppg_raw = ppg_raw[:length]
    rsp_raw_arr = rsp_raw_arr[:length]
    window_len = int(round(spec.window_sec * fs))
    if length < window_len:
        return None
    ppg_hr_hz = estimate_ppg_heart_rate_hz(ppg_raw, fs, profile["ppg_hr_range_bpm"])
    band = resolve_respiratory_band(profile, ppg_hr_hz)
    ppg_low = respiratory_filter(ppg_raw, fs, band, profile)
    rsp_low = respiratory_filter(rsp_raw_arr, fs, band, profile)
    rsp_as_recorded = rsp_low
    if profile["max_target_lag_sec"] > 0:
        # capnography: half a breath period from the breaths detected on the reference, never below the profile
        # minimum; the capnogram is moved to the PPG with its polarity fixed
        onsets = detect_breaths_continuous(rsp_low, fs)
        period_sec = float(np.median(np.diff(onsets))) / fs if len(onsets) >= 3 else 0.0
        max_lag_sec = float(np.clip(0.5 * period_sec, profile["max_target_lag_sec"], MAX_TARGET_LAG_SEC))
        target_signal, lag, sign, alignment_corr = align_target_lag_and_sign(
            ppg_low, rsp_low, fs, max_lag_sec, allow_sign_flip=not profile["fixed_target_polarity"])
    elif profile.get("target_polarity") == "as_recorded":
        sign = 1.0
        target_signal = rsp_low
        lag = 0
        alignment_corr = safe_pcc(ppg_low, rsp_low)
    else:
        centered = (ppg_low - np.mean(ppg_low)) * (rsp_low - np.mean(rsp_low))
        sign = -1.0 if float(np.mean(centered)) < 0.0 else 1.0
        rsp_low = align_target_orientation(ppg_low, rsp_low)
        target_signal = rsp_low
        lag = 0
        alignment_corr = safe_pcc(ppg_low, rsp_low)
    starts = extract_window_starts(length, fs, spec.window_sec, spec.stride_sec)
    model_input = (ppg_raw if PPG_INPUT == "raw" else ppg_low).astype(np.float32)
    if not len(starts):
        return None
    return {
        "low": np.stack([model_input[s:s + window_len] for s in starts]).astype(np.float32),
        "rsp": np.stack([target_signal[s:s + window_len] for s in starts]).astype(np.float32),
        "as_recorded": np.stack([rsp_as_recorded[s:s + window_len] for s in starts]).astype(np.float32),
        "starts": np.asarray(starts, dtype=np.int64),
        "segment_ids": np.full(len(starts), segment_id, dtype=np.int64),
        "diagnostics": {"Segment_ID": int(segment_id), "Seconds": length / float(fs), "Windows": int(len(starts)),
                        "Band_Low_Hz": band[0], "Band_High_Hz": band[1],
                        "PPG_HR_BPM": 60.0 * ppg_hr_hz if np.isfinite(ppg_hr_hz) else np.nan,
                        "Target_Lag_Sec": lag / float(fs), "Target_Sign": float(sign),
                        "Target_PPG_Corr": float(alignment_corr)},
    }


def preprocess_subject_from_pairs(pairs, spec, profile=None, pair_labels=None, pair_artifacts=None):
    """The (PPG, reference, PPG fs, reference fs) recordings of one subject (the signature and resampling of v6,
    which its loaders call): every window of every recording, in order. Labels and artifacts are not used."""
    used = [item for item in list(pair_labels or []) + list(pair_artifacts or []) if item is not None]
    if used:
        raise ValueError("expert labels and artifact spans are not used in this code")
    profile = ANALYSIS_PROFILES["adult_fixed_band"] if profile is None else profile
    segments = []
    for segment_id, (ppg, rsp, ppg_fs, rsp_fs) in enumerate(pairs):
        if int(round(ppg_fs)) != int(round(rsp_fs)):
            rsp = resample_signal_poly(rsp, rsp_fs, ppg_fs)
        ppg_target, _ = maybe_resample_with_mask(ppg, ppg_fs, TARGET_FS, profile["resampler"])
        rsp_target, _ = maybe_resample_with_mask(rsp, ppg_fs, TARGET_FS, profile["resampler"])
        segment = prepare_segment(ppg_target, rsp_target, TARGET_FS, spec, segment_id, profile)
        if segment is not None:
            segments.append(segment)
    if not segments:
        return None
    low = np.concatenate([s["low"] for s in segments], axis=0)
    return {
        "low": low,
        "rsp": np.concatenate([s["rsp"] for s in segments], axis=0),
        "as_recorded": np.concatenate([s["as_recorded"] for s in segments], axis=0),
        "event": np.zeros_like(low),  # SubjectWindowDataset of v6 reads them; not used by the training
        "event_norm": np.ones(len(low), dtype=np.float32),
        "train_ok": np.ones(len(low), dtype=bool),  # every window
        "starts": np.concatenate([s["starts"] for s in segments]),
        "segment_ids": np.concatenate([s["segment_ids"] for s in segments]),
        "segments": [s["diagnostics"] for s in segments],
        "reference_diagnostics": {},
        "fs": int(TARGET_FS),
    }


def tpe_receptive_field(kernel: Union[int, Sequence[int]], dilations: Sequence[int]) -> int:
    """Receptive field (samples) of the temporal pattern extractor: 4 residual blocks of 2 dilated convolutions."""
    kernels = block_kernels(kernel, len(dilations))
    return 1 + 2 * int(sum((k - 1) * int(d) for k, d in zip(kernels, dilations)))


def network_receptive_field(kernel: Union[int, Sequence[int]], dilations: Sequence[int]) -> int:
    """Receptive field (samples) of the convolutions of the whole network: the longest stem kernel, the temporal
    pattern extractor and the dilated decoder."""
    decoder = sum((int(k) - 1) * int(d) for k, d in zip(MODEL_CONFIG["decoder_kernel_sizes"],
                                                         MODEL_CONFIG["decoder_dilations"]))
    return tpe_receptive_field(kernel, dilations) + max(MODEL_CONFIG["stem_kernel_sizes"]) - 1 + decoder


def rf_table() -> pd.DataFrame:
    """Every receptive-field condition: kernel, dilations, receptive fields and parameters of its network."""
    rows, window = [], int(round(SPEC.window_sec * TARGET_FS))
    for name, rf in RF_CONDITIONS.items():
        tpe = tpe_receptive_field(rf["kernel"], rf["dilations"])
        net = network_receptive_field(rf["kernel"], rf["dilations"])
        model = ModelOptions(encoder_kernel_size=rf["kernel"], encoder_dilations=tuple(rf["dilations"])).build()
        rows.append({"RF_Condition": name, "Folder": rf["folder"], "Encoder_Kernel_Size": kernel_text(rf["kernel"]),
                     "Encoder_Dilations": "-".join(map(str, rf["dilations"])), "TPE_RF_Samples": tpe,
                     "TPE_RF_Sec": tpe / TARGET_FS, "TPE_RF_Percent_of_Input": 100.0 * tpe / window,
                     "Network_RF_Samples": net, "Network_RF_Sec": net / TARGET_FS,
                     "Network_RF_Percent_of_Input": 100.0 * net / window, "N_Params": count_parameters(model)})
    return pd.DataFrame(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stored_epoch(state_path: Path) -> int:
    """The last epoch of an interrupted fold (its training state), 0 when there is none."""
    if not state_path.exists():
        return 0
    try:
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch before 1.13 has no weights_only
            state = torch.load(state_path, map_location="cpu")
        return int(state.get("epoch", 0))
    except Exception:  # an unreadable state: fit_model reads it again and reports it
        return 0


def train_fold(key: str, subject: str, data: Dict[str, dict], condition: str, member: int, root: Path,
               device: torch.device, rf_name: str = "RF3_current") -> Optional[dict]:
    """One LOSOCV fold (the train_one of v6): training, the best validation model on every window of the held-out
    subject, its outputs and summary. None when the fold is already done."""
    label = DATASET_CONFIGS[key]["label"]
    tag = safe_tag(subject)
    dirs = {name: root / name for name in ("Models", "Predictions", "Learning_Curves", "Fold_Results")}
    summary_path = dirs["Fold_Results"] / f"{tag}.json"
    prediction_path = dirs["Predictions"] / f"{tag}_test_outputs.npz"
    subjects = sorted(data)
    train_subjects = [s for s in subjects if s != subject]
    rf = RF_CONDITIONS[rf_name]
    fold_key = {"Code": FOLD_KEY_CODE, "Condition": condition, "RF_Condition": rf_name,
                "Encoder_Kernel_Size": kernel_value(rf["kernel"]),
                "Encoder_Dilations": [int(d) for d in rf["dilations"]],
                "Profile": DATASET_CONFIGS[key]["profile"], "Member": int(member), "Epochs": int(EPOCHS),
                "Windows": {s: int(len(data[s]["low"])) for s in subjects}}
    try:
        stored = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    if stored.get("Fold_Key") == fold_key and prediction_path.is_file():
        return None
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    checkpoint = dirs["Models"] / f"{tag}_best.pth"
    state_path = dirs["Models"] / f"{tag}_training_state.pt"
    resumed_from = stored_epoch(state_path)
    seed = member_seed(SPEC, key, subject, member)
    set_seed(seed)
    train_dataset = SubjectWindowDataset(data, train_subjects, "train", True)
    val_dataset = SubjectWindowDataset(data, train_subjects, "val", False)
    test_dataset = SubjectWindowDataset(data, [subject], "test", False)
    train_loader = make_train_loader(train_dataset, BATCH_SIZE, device)
    val_loader = make_eval_loader(val_dataset, BATCH_SIZE, device)
    test_loader = make_eval_loader(test_dataset, BATCH_SIZE, device)
    options = ModelOptions(encoder_kernel_size=rf["kernel"], encoder_dilations=tuple(rf["dilations"]))
    model = options.build().to(device)
    started = time.time()
    history = fit_model(model, train_loader, val_loader, device, EPOCHS, MIN_EPOCHS, PATIENCE, checkpoint,
                        state_path, options.weight_decay)
    seconds = time.time() - started
    frame = pd.DataFrame(history)
    frame.to_csv(dirs["Learning_Curves"] / f"{tag}.csv", index=False, encoding="utf-8-sig")
    best_val, best_epoch = np.inf, 0
    for row in history:  # the epoch of the stored checkpoint (fit_model: lower by more than 1e-4)
        if row["Val_Loss"] < best_val - 1e-4:
            best_val, best_epoch = row["Val_Loss"], int(row["Epoch"])
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    outputs = predict_with_diagnostics(model, test_loader, device)
    record = data[subject]
    np.savez_compressed(
        prediction_path, predictions=outputs["predictions"], targets=outputs["targets"],
        references=record["rsp"], references_as_recorded=record["as_recorded"], window_starts=record["starts"],
        segment_ids=record["segment_ids"], fs=np.asarray(TARGET_FS), window_sec=np.asarray(SPEC.window_sec),
        seed=np.asarray(seed), member=np.asarray(member), condition=np.asarray(condition),
        rf_condition=np.asarray(rf_name), encoder_kernel_size=np.asarray(rf["kernel"]),
        encoder_dilations=np.asarray(rf["dilations"]),
        profile=np.asarray(DATASET_CONFIGS[key]["profile"]))
    summary = {
        "Dataset": label, "Subject": subject, "Condition": condition, "RF_Condition": rf_name,
        "Encoder_Kernel_Size": kernel_text(rf["kernel"]) if isinstance(rf["kernel"], (tuple, list))
        else int(rf["kernel"]), "Encoder_Dilations": "-".join(map(str, rf["dilations"])),
        "TPE_RF_Sec": tpe_receptive_field(rf["kernel"], rf["dilations"]) / TARGET_FS,
        "Network_RF_Sec": network_receptive_field(rf["kernel"], rf["dilations"]) / TARGET_FS,
        "Member": int(member), "Seed": int(seed),
        "Profile": DATASET_CONFIGS[key]["profile"], "N_Params": count_parameters(model),
        "Weight_Decay": options.weight_decay, "Epochs_Run": int(len(frame)), "Best_Epoch": best_epoch,
        "Best_Val_Loss": float(best_val), "Training_Seconds_This_Run": seconds,
        "Epochs_This_Run": int(len(frame) - resumed_from), "Resumed_From_Epoch": int(resumed_from),
        "Train_Windows": len(train_dataset), "Val_Windows": len(val_dataset), "Test_Windows": len(test_dataset),
        "Device": str(device), "Fold_Key": fold_key,
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")  # last: the fold is done
    if state_path.exists():
        state_path.unlink()
    print(f"  [{time.strftime('%H:%M:%S')}] {label} {subject} {rf_name} m{member}: {len(frame)} epochs (best "
          f"{best_epoch}), val loss {best_val:.4f}, {seconds / 60.0:.1f} min", flush=True)
    del model, train_loader, val_loader, test_loader
    return summary


def write_provenance(record: dict) -> None:
    path = OUTPUT_ROOT / "Summary" / f"{NAME}_provenance.json"
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    stored.update({
        "code": THIS_FILE.name, "code_sha256": sha256(THIS_FILE) if THIS_FILE.is_file() else "",
        "copied_from": "Proposed_Model_fv.py (condition A; data readers, filters, model, loss and training of "
                       "261228_ICML_Comparison_v6.py); changed: the encoder kernel size (one or one per block) and "
                       "dilations per condition; continues 270102_Proposed_RF_ICML_v1 in its results folder and "
                       "adds RF3, RF4 and RF5 without dilation (subfolder " + NO_DILATION_DIR + ")",
        "fold_key_code": FOLD_KEY_CODE,
        "condition": CONDITION, "target": CONDITIONS[CONDITION], "rf_conditions": RF_CONDITIONS,
        "runs": [list(item) for item in RUNS],
        "removed": ["window selection (every window tested and trained)", "CapnoBase expert artifact labels",
                    "expert breath labels", "ensemble"],
        "kept": {"epochs": EPOCHS, "min_epochs": MIN_EPOCHS, "patience": PATIENCE, "batch": BATCH_SIZE,
                 "learning_rate": LEARNING_RATE, "weight_decay": FIXED_WEIGHT_DECAY,
                 "validation": f"last {VAL_WINDOW_RATIO:.0%} of every training subject's windows", "fs": TARGET_FS,
                 "window_sec": SPEC.window_sec, "stride_sec": SPEC.stride_sec},
        "torch": torch.__version__, "python": platform.python_version(),
    })
    stored.setdefault("run_log", []).append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stored, indent=2, default=str), encoding="utf-8")


def main(runs: Sequence[Tuple[str, int]] = RUNS, subjects: Optional[Sequence[str]] = None) -> None:
    """Every run of RUNS (RF condition and seed), every fold of the three datasets (subjects: only these held-out
    subjects), condition A of Proposed_Model_fv."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("No GPU found: training on the CPU (very slow).", flush=True)
    print(f"{NAME}: runs {', '.join(f'{r} seed {m}' for r, m in runs)}; results under {OUTPUT_ROOT}; device "
          f"{device}", flush=True)
    summary_dir = OUTPUT_ROOT / "Summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    table = rf_table()
    table.to_csv(summary_dir / "RF_Conditions.csv", index=False, encoding="utf-8-sig")
    print(table[["RF_Condition", "Encoder_Kernel_Size", "Encoder_Dilations", "TPE_RF_Sec", "Network_RF_Sec",
                 "N_Params"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"), flush=True)
    settings = CONDITIONS[CONDITION]
    for key, profile in settings["profiles"].items():
        DATASET_CONFIGS[key]["profile"] = profile
    cache: Dict[str, Dict[str, dict]] = {}
    failed: List[dict] = []
    for rf_name, member in runs:
        rf = RF_CONDITIONS[rf_name]
        print(f"\n{'=' * 24} {rf_name}: encoder kernel {kernel_text(rf['kernel'])}, dilations "
              f"{'/'.join(map(str, rf['dilations']))}, seed m{member} {'=' * 24}", flush=True)
        started = time.time()
        rows = []
        for key in [k for k in DATASET_ORDER if k in settings["datasets"]]:
            label = DATASET_CONFIGS[key]["label"]
            if key not in cache:  # the windows do not depend on the RF condition: read once
                cache[key] = load_dataset(key, SPEC)
                recordings = [{"Dataset": label, "Subject": s, **d} for s, v in cache[key].items()
                              for d in v["segments"]]
                pd.DataFrame(recordings).to_csv(summary_dir / f"Recordings_{label}.csv", index=False,
                                                encoding="utf-8-sig")
            data = cache[key]
            root = OUTPUT_ROOT / rf["folder"] / f"seed{member}" / label
            todo = [s for s in sorted(data) if subjects is None or s in set(map(str, subjects))]
            print(f"\n{label}: {len(data)} subjects, {sum(len(v['low']) for v in data.values())} windows; "
                  f"{len(todo)} folds", flush=True)
            for subject in todo:
                try:
                    train_fold(key, subject, data, CONDITION, member, root, device, rf_name)
                except Exception as exc:  # the next fold is trained; Ctrl+C stops the run
                    traceback.print_exc()
                    failed.append({"RF_Condition": rf_name, "Seed": member, "Dataset": label, "Subject": subject,
                                   "Error": repr(exc)})
                    print(f"  {label} {subject} {rf_name} m{member}: FAILED {exc}", flush=True)
                finally:
                    release_memory(device)
            for path in sorted((root / "Fold_Results").glob("*.json")):
                row = json.loads(path.read_text(encoding="utf-8"))
                row.pop("Fold_Key", None)
                rows.append(row)
        pd.DataFrame(rows).to_csv(summary_dir / f"Folds_{rf_name}_seed{member}.csv", index=False,
                                  encoding="utf-8-sig")
        write_provenance({"rf_condition": rf_name, "seed": int(member), "hours": (time.time() - started) / 3600.0,
                          "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "folds_done": len(rows),
                          "failed": [f for f in failed if f["RF_Condition"] == rf_name and f["Seed"] == member]})
    pd.DataFrame(failed, columns=["RF_Condition", "Seed", "Dataset", "Subject", "Error"]).to_csv(
        summary_dir / "Failed_Folds.csv", index=False, encoding="utf-8-sig")
    print(f"\n{NAME}: done; " + (f"{len(failed)} folds failed (Summary\\Failed_Folds.csv)" if failed else "no errors"),
          flush=True)

if __name__ == "__main__":
    main()

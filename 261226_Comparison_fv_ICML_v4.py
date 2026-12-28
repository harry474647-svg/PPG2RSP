# -*- coding: utf-8 -*-
r"""261226_Comparison_fv_ICML_v4: the comparison of 261226_Comparison_fv_ICML_v3 with the proposed model of
261226_RRWaveNet_revised_ICML_fv_v4 for every dataset and one rate estimator and one minute selection for the
three models (RRWaveNet, Deep Corr-Encoder, RespDiff). Nothing is trained.

v4 (differences from 261226_Comparison_fv_ICML_v3, nothing else changes)
-----------------------------------------------------------------------
* proposed model: 261226_RRWaveNet_revised_ICML_fv_v4 for CapnoBase, BIDMC and STEAM2 (the model m0 of 261007, no
  ensemble: every subject trained, CapnoBase expert breath labels for its training target only; by default its
  stored 261007 models, scored; folder
  D:\PPG2RSP_RRWaveNet_Inspired\261226_RRWaveNet_revised_ICML_fv\261226_RRWaveNet_revised_ICML_fv_v4,
  full_wd5e-05, m0 of every fold). Its reference here is the one its code scores against, stored in its test
  outputs ("references": CO2, impedance or belt after the filter of its profile - for CapnoBase not the
  label-phase target it was trained on); outputs without it fall back to the training target;
* one rate estimator and one minute selection for every model, taken from that code (its functions, so the
  three models are scored exactly as the proposed code scores its own minutes):
  - every model's output and its own reference, per continuous part, are band-passed with the respiratory
    filter of the dataset's profile in the proposed code (BIDMC, STEAM2 adult_fixed_band: 0.1-0.5 Hz;
    CapnoBase capnography_wide_rr: 0.05-1.0 Hz, the fixed upper edge as no model but the proposed one has its
    heart rate) and cut into non-overlapping 60 s windows from the start of the part;
  - minute selection (reference only, never the output): the RRest rule of the proposed code
    (reference_agreement): count-orig rate and FFT rate of the reference within 2 breaths/min, at least 75% of
    the breathing time in clean cycles, rate within the band (STEAM2, BIDMC 6-30, CapnoBase 3-60 breaths/min;
    CapnoBase FFT with the f/2, f/3 check). No expert labels (breaths or artifacts) are used for any model;
  - rate: the largest FFT peak within the band (fft_rr_bpm of the proposed code: detrend, Hamming, zero-padded
    FFT of at least 16,384 points), output without and reference with the f/2, f/3 check for CapnoBase;
    AE = |output rate - reference rate|;
  - MAE, PCC and lag-aligned PCC of a subject: means over its selected minutes only (PCC on the waveforms as
    in v3); a subject without a selected minute has no MAE / PCC for that model;
* the minutes differ between the models where their references differ (each model's own reference: its
  sampling rate, filtering and per-window or per-segment scaling; the Deep Corr-Encoder keeps only the windows
  its quality check passed and its cache has no times, so the minutes of the three models cannot be matched in
  time): the rule is the same, the counts per model are in the sheet Minutes;
* outputs: D:\PPG2RSP_RRWaveNet_Inspired\261226_Comparison_ICML_v1\261226_Comparison_fv_ICML_v4; the Windows
  sheet has Ref_Valid, Ref_Exclusion_Reason and Ref_RR_CtO per minute; the sheet Minutes has the minutes and
  selected minutes per dataset and model; kept Deep Corr-Encoder outputs and inference times of v1-v3 reused.
The text below is that of v3 (where it speaks of the proposed runs of 261226_RRWaveNet_revised_ICML_fv / _v3 or of
scoring every 60 s window: not in this version).

261226_Comparison_fv_ICML_v3: the comparison of 261226_Comparison_fv_ICML_v2 with the proposed model's STEAM2
results of 261226_RRWaveNet_revised_ICML_fv_v3 (all 44 STEAM2 subjects trained, the STEAM2 processing of 261013) and
its CapnoBase and BIDMC results of 261226_RRWaveNet_revised_ICML_fv - the proposed model (RRWaveNet), the Deep
Corr-Encoder and RespDiff compared
on STEAM2 (In-House), BIDMC and CapnoBase - respiratory rate error (MAE), waveform agreement (PCC), training time,
inference time, FLOPs and parameters - with bar graphs in the style of the results slide. Nothing is trained.

Models and what is read (D:\PPG2RSP_RRWaveNet_Inspired)
  Proposed            RRWaveNet, the one model (m0) of every LOSOCV fold, trained once with the fixed weight decay
                      (the full_wd{wd} folder of the value in the run's run_manifest.json / FIXED_WEIGHT_DECAY, or the
                      only such folder with results); no ensemble, no weight decay selection (PROPOSED_SOURCES):
                        STEAM2         261226_RRWaveNet_revised_ICML_fv\261226_RRWaveNet_revised_ICML_fv_v3
                                       (261226_RRWaveNet_revised_ICML_fv_v3.py: all 44 subjects trained, the
                                       STEAM2 processing of 261013 - belt as recorded, 0.1-0.5 Hz)
                        CapnoBase, BIDMC  261226_RRWaveNet_revised_ICML_fv (261226_RRWaveNet_revised_ICML_fv.py:
                                       the processing of the earlier CapnoBase results; CapnoBase 0115 and BIDMC 27
                                       not trained)
                      Members\m0\Predictions\{subject}_test_outputs.npz (its 10 s test windows at 64 Hz: output and the
                      target of the run), the member summary (Elapsed_Sec) and the stored model (Members\m0\Models\
                      {subject}_best.pth)
  Deep Corr-Encoder   261106_DeepCorrencoder_PaperStyle_Final.py (CorrEncoderNet 01_low, 0.1-0.5 Hz PPG input):
                      261106_DeepCorrencoder_PaperStyle_All\Deep_Correncoder\{Dataset}: Metrics\
                      LOSO_CorrEncoder_Ablation_PerSubject.csv (a dataset not finished: its running table) -
                      Elapsed_Sec_From_Subject_Start; the stored model Models\{subject}_01_low_best.pth, run here on the
                      subject's 10 s windows of its preprocessing cache (Processed_Subject_Cache: the 0.1-0.5 Hz PPG
                      input and the target y at 125 Hz) as its test does (input z-scored per window, clipped at +-5,
                      batch 32, mixed precision on the GPU); its outputs are kept (Predictions_DeepCorrEncoder)
  RespDiff            261126_RespDiff_Official_AllDatasets_Epoch100.py (official code, EPOCHS = 400):
                      261124_RespDiff_Official_AllDatasets_v2\respdiff_fft\{Dataset}: the folds finished with 400 epochs,
                      Fold_Results\{subject}_ddpm50.json (Training_Seconds, Sampling_Seconds, Segments) and their test
                      waveforms Predictions\{subject}_ddpm50.npz (the joined, 1 Hz low-passed output and reference of
                      every recording at 30 Hz). Run again later to take in the folds it finishes meanwhile.

1-2. MAE and PCC: one evaluation for the three models (FFT based)
  Every model's test output and the reference waveform it was trained to reproduce (RRWaveNet: the target of its run;
  Deep Corr-Encoder: y of its cache; RespDiff: its low-passed reference) are cut into non-overlapping 60 s windows from
  the start of every continuous part (RRWaveNet: every contiguous run of its windows; RespDiff: every recording; Deep
  Corr-Encoder: 6 consecutive 10 s windows of every cache file - the windows its quality check removed are not known,
  so such a window can bridge a removed one). In every 60 s window:
    respiratory rate = 60 x frequency of the largest FFT peak within the dataset's band (STEAM2 and BIDMC 6-30
      breaths/min, CapnoBase 3-60): detrend, Hamming window, zero-padded FFT of at least 16,384 points (ref_fft of
      RRest, as in the proposed code); the same for the output and for the reference (CapnoBase reference: with the f/2,
      f/3 check of the proposed code for the harmonics of a capnogram);
    AE = |rate of the output - rate of the reference| (breaths/min); PCC = Pearson r of output and reference.
  Lag-aligned PCC (v2; the same rule for every model): the proposed code delay-aligns its reference to the PPG,
    the other two models are scored against their references as recorded; so in every continuous part the output
    of every model is shifted by the one lag that gives the highest Pearson r with the reference over the whole
    part (within +-max(3 s, half a breath period of the reference), at most 15 s; polarity never flipped - half a
    breath period reaches every phase, as in the proposed code), then PCC is taken in the same 60 s windows (the
    samples shifted out of the part are left out). Rates and AE do not change.
  Subject MAE / PCC / lag-aligned PCC = mean over the subject's windows; dataset: mean +- SD over its subjects; grand average: the
  subjects of every dataset pooled.
3-4. Training time per fold (min) and inference time per minute of PPG (ms)
  Training: the time every run recorded for one LOSOCV fold - Proposed: Elapsed_Sec of m0, the one model of the fold
  (its training loop and its test prediction and scoring); Deep Corr-Encoder: Elapsed_Sec_From_Subject_Start
  (validation split, training up to 200 epochs with early stopping, learning curve, test prediction and scoring); RespDiff: Training_Seconds (the sum
  of its 400 epoch times).
  Inference: the model on every test window of the held-out subject; per minute of PPG = time per window x windows per
  minute (Proposed and Deep Corr-Encoder: 6 windows of 10 s; RespDiff: 12 segments of 5 s). Proposed and Deep
  Corr-Encoder measured here with their stored models (device synchronised, an untimed warm-up, median of --repeats
  runs; the computation of the proposed model does not depend on the input values, so its stored test windows are
  run as random inputs of their number and shape); RespDiff: the sampling time its run recorded (DDPM 50 steps x 100
  samples per segment, batch 64). Kept and reused (measured again when the stored model changes or --remeasure).
5. Parameters (trainable), counted from the models.
6. FLOPs (2 FLOPs per multiply-add of the convolution, transposed convolution, linear and RNN layers; normalisation and
  element-wise operations are not counted, as usual), counted here from the models with forward hooks (PyTorch 1.10
  has no FLOP counter):
    inference per minute of PPG = forward FLOPs per window x windows per minute (6, 6, 12); RespDiff per 5 s segment:
      its PPG encoders once and the noise network 50 steps x 100 samples (as its sampling does);
    training per window = 3 x forward (forward + backward, the usual estimate); RespDiff: one noise network pass per
      training segment (one random step);
    training per epoch (TFLOPs) = training windows of the fold x training per window + validation windows x forward
      (Proposed: Train_Windows, Val_Windows of the m0 summary; Deep Corr-Encoder: its cache and its validation subjects;
      RespDiff: Train_Segments, no validation);
    training per fold (TFLOPs) = per epoch x epochs trained (Proposed: History_Epochs of m0; RespDiff: 400); the Deep
      Corr-Encoder does not record the epochs it trained (early stopping), so it has no value per fold (that graph and
      its tests have Proposed and RespDiff only).
Statistics, per dataset and over all datasets: Friedman test (subjects as blocks); post-hoc two-sided Wilcoxon
signed-rank tests between every two models with Bonferroni correction (p x 3); only significant pairs are marked on
the graphs (* p < 0.05, ** p < 0.01). Every measure on the subjects all three models have for it.
Subjects: the MAE issue subjects are left out (STEAM2 12_YJJ, 22_LMS, 26_CKK; BIDMC 27; CapnoBase 0115;
--all-subjects keeps them). v3: in STEAM2 only these three are left out (every other STEAM2 subject is compared);
BIDMC 27 and CapnoBase 0115 have no proposed result (not trained), so they are not compared in any case.
PCC is reported as is and lag-aligned (see above); the lag-aligned PCC is the one corrected for the delay or the
reversed polarity of a reference (e.g. a belt recorded upside down), with the same rule for every model.

Graphs (as the results slide): panels In-House (STEAM2), BIDMC, CapnoBase; bars Deep Corr-Encoder, RespDiff, Proposed
(blue, teal, red) = mean, error bar = SD, "mean +- SD" above; legend at the top left; times and parameters on a log
axis.

Outputs (v4: OUTPUT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\261226_Comparison_ICML_v1\261226_Comparison_fv_ICML_v4,
inside the results of 261226_Comparison_ICML_v1; the kept Deep Corr-Encoder outputs and inference times of v1, v2
and v3 are reused)
  Figures\Fig1_MAE_per_dataset.png, Fig1_PCC_per_dataset.png, Fig1_PCC_aligned_per_dataset.png,
          Fig2_MAE_grand_average.png, Fig2_PCC_grand_average.png, Fig2_PCC_aligned_grand_average.png,
          Fig3_Training_time_per_dataset.png, Fig3_Inference_time_per_dataset.png, Fig4_Training_time_grand_average.png,
          Fig4_Inference_time_grand_average.png, Fig5_Parameters.png,
          Fig6_Training_FLOPs_per_epoch_per_dataset.png, Fig6_Training_FLOPs_per_fold_per_dataset.png,
          Fig7_Training_FLOPs_per_epoch_grand_average.png, Fig7_Training_FLOPs_per_fold_grand_average.png,
          Fig8_Inference_FLOPs_per_minute.png
  261226_Comparison_fv_ICML_v4.xlsx (and CSV): Summary, Friedman, Posthoc, Subjects, Windows, Minutes, Parameters,
          FLOPs, Coverage, Skipped, Settings
  Predictions_DeepCorrEncoder\{Dataset}\{subject}.npz and Inference_Times\{model}\{Dataset}\{subject}.json (kept)

Run (GPU for the inference times): python 261226_Comparison_fv_ICML_v4.py   (Spyder: runfile, no options needed)
Options: --datasets, --subjects Dataset:Subject ..., --all-subjects, --repeats, --warmup, --remeasure, --no-inference
  (only kept inference times; the Deep Corr-Encoder outputs are made on the CPU when missing), --cpu, --gpu,
  --correncoder-root, --respdiff-run-root, --respdiff-epochs, --respdiff-variant, --root-<run>, --script-<run>,
  --correncoder-script, --respdiff-script, --scripts-dir, --output-root, --reuse-root
"""

import argparse
import gc
import importlib.util
import itertools
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy.signal import correlate, detrend
from scipy.stats import friedmanchisquare, wilcoxon

# ===========================================================================
# Version settings (v4: here, in the scoring and in the description)
# ===========================================================================

NAME = "261226_Comparison_fv_ICML_v4"
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
V1_ROOT = WORKSPACE / "261226_Comparison_ICML_v1"  # the results of 261226_Comparison_ICML_v1
OUTPUT_ROOT = V1_ROOT / NAME  # inside them
# Proposed (RRWaveNet): per dataset the run, its results folder and its code. "fixed": the one model (m0) of every
# fold with the fixed weight decay of the run (its full_wd{wd} folder).
REVISED_ROOT = WORKSPACE / "261226_RRWaveNet_revised_ICML_fv"
# v4: every dataset from the v4 run (a subfolder of the revised results)
V4_RUN = {"run": "261226v4", "root": REVISED_ROOT / "261226_RRWaveNet_revised_ICML_fv_v4",
          "script": "261226_RRWaveNet_revised_ICML_fv_v4.py", "selected": False, "fixed": True, "variant": ""}
PROPOSED_SOURCES = {"CapnoBase": dict(V4_RUN), "BIDMC": dict(V4_RUN), "STEAM2": dict(V4_RUN)}
PROPOSED_NOTE = ("RRWaveNet from 261226_RRWaveNet_revised_ICML_fv_v4: model m0 of 261007 (temporal validation, "
                 "weight decay 5e-5, processing of 261007, every subject trained), no ensemble; scored against "
                 "the reference signal stored in its test outputs")
# Further folders whose kept Deep Corr-Encoder outputs and inference times are reused: the v1, v2 and v3 results
REUSE_ROOTS: Tuple[Path, ...] = (V1_ROOT, V1_ROOT / "261226_Comparison_fv_ICML_v2",
                                 V1_ROOT / "261226_Comparison_fv_ICML_v3")
# v4: the proposed code whose rate estimator and minute selection score every model (set per dataset)
_RULE: Dict[str, object] = {}

# ===========================================================================
# Settings
# ===========================================================================

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
DATASET_TITLES = {"STEAM2": "In-House", "BIDMC": "BIDMC", "CapnoBase": "CapnoBase"}
ALL = "All datasets"
KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam2"}
ISSUE_SUBJECTS = {"STEAM2": ("22_LMS", "26_CKK", "12_YJJ"), "BIDMC": ("27",), "CapnoBase": ("0115",)}

PROPOSED, CORRENCODER, RESPDIFF = "Proposed", "Deep Corr-Encoder", "RespDiff"
MODELS = (CORRENCODER, RESPDIFF, PROPOSED)  # bar order of the slide
LEGEND_ORDER = (PROPOSED, CORRENCODER, RESPDIFF)  # legend order of the slide
COLORS = {CORRENCODER: "#4C79A9", RESPDIFF: "#7BB5AF", PROPOSED: "#E45757"}  # the slide's bar colours

# Common evaluation (FFT based)
EVAL_SEC = 60.0
RR_BANDS = {"STEAM2": (6.0, 30.0), "BIDMC": (6.0, 30.0), "CapnoBase": (3.0, 60.0)}  # breaths/min (proposed code)
REFERENCE_SUBHARMONIC = {"STEAM2": False, "BIDMC": False, "CapnoBase": True}  # f/2, f/3 check: capnogram reference
FFT_MIN_POINTS = 16384
FFT_SUBHARMONIC_POWER_RATIO = 0.3

# Proposed
WINDOW = "w10s_nonoverlap"
PROPOSED_BATCH = 48  # BATCH_SIZE of 261007 / 261013
PROPOSED_WINDOWS_PER_MIN = 6.0  # 10 s windows without overlap

# Deep Corr-Encoder (261106 Final): {root}\Deep_Correncoder\{Dataset}
CORRENCODER_ROOT = WORKSPACE / "261106_DeepCorrencoder_PaperStyle_All"
CORRENCODER_SCRIPT = "261106_DeepCorrencoder_PaperStyle_Final.py"
CORRENCODER_FOLDER = "Deep_Correncoder"
CORRENCODER_FEATURES = ("low",)  # model 01_low
CORRENCODER_TABLES = ("LOSO_CorrEncoder_Ablation_PerSubject.csv", "LOSO_CorrEncoder_Ablation_Running.csv")
CORRENCODER_WINDOWS_PER_MIN = 6.0  # 10 s windows, stride 10 s
CORRENCODER_STORE = "Predictions_DeepCorrEncoder"

# RespDiff (official code, 400 epochs)
RESPDIFF_RUN_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2"
RESPDIFF_SCRIPTS = ("261126_RespDiff_Official_AllDatasets_Epoch100.py", "261124_RespDiff_Official_AllDatasets.py")
RESPDIFF_VARIANT = "respdiff_fft"
RESPDIFF_EPOCHS = 400
RESPDIFF_SAMPLING = "ddpm50"
RESPDIFF_FS = 30
RESPDIFF_WINDOWS_PER_MIN = 12.0  # 5 s segments without overlap

# Measures: label on the graphs, unit, log axis, decimals of the labels
MEASURES = {
    "MAE": {"label": "MAE", "unit": "breaths/min", "log": False, "file": "MAE"},
    "PCC": {"label": "PCC", "unit": "Pearson r", "log": False, "file": "PCC"},
    "PCC_Aligned": {"label": "PCC (lag-aligned)", "unit": "Pearson r", "log": False, "file": "PCC_aligned"},
    "Training_Time_min": {"label": "Training time (min / fold)", "unit": "min per fold", "log": True,
                          "file": "Training_time"},
    "Inference_ms_per_min": {"label": "Inference time (ms / min of PPG)", "unit": "ms per minute of PPG",
                             "log": True, "file": "Inference_time"},
    "Training_TFLOPs_per_epoch": {"label": "Training FLOPs (TFLOPs / epoch)", "unit": "TFLOPs per epoch", "log": True,
                                  "file": "Training_FLOPs_per_epoch"},
    "Training_TFLOPs_per_fold": {"label": "Training FLOPs (TFLOPs / fold)", "unit": "TFLOPs per fold", "log": True,
                                 "file": "Training_FLOPs_per_fold"},
}
# figure numbers: measure -> (per dataset, grand average)
FIGURE_NUMBERS = {"MAE": ("1", "2"), "PCC": ("1", "2"), "PCC_Aligned": ("1", "2"), "Training_Time_min": ("3", "4"),
                  "Inference_ms_per_min": ("3", "4"), "Training_TFLOPs_per_epoch": ("6", "7"),
                  "Training_TFLOPs_per_fold": ("6", "7")}
TRAINING_FLOPS_FACTOR = 3.0  # forward + backward = 3 x forward (the usual estimate)
# Lag-aligned PCC (v2): one lag of the output per continuous part, within +-max(ALIGN_MIN_LAG_SEC, half a breath
# period of the reference), at most ALIGN_MAX_LAG_SEC (the lag search of the proposed code); polarity never flipped
ALIGN_MIN_LAG_SEC = 3.0
ALIGN_MAX_LAG_SEC = 15.0

# PyTorch's defaults: TF32 matrix products on up to PyTorch 1.11 (the runs: 1.10.2), off from 1.12
MATMUL_TF32_DEFAULT = tuple(int(x) for x in re.findall(r"\d+", torch.__version__)[:2]) < (1, 12)
BACKENDS = {  # global GPU settings of each model's own run (set before it is timed)
    "proposed": {"benchmark": True, "matmul_tf32": MATMUL_TF32_DEFAULT, "precision": "highest"},
    "correncoder": {"benchmark": True, "matmul_tf32": True, "precision": "high"},
}

_MODULES: Dict[str, object] = {}
_REUSE: List[Path] = []  # the reuse folders of this run (--reuse-root)


# ===========================================================================
# Helpers
# ===========================================================================

def same_subject(a: object, b: object) -> bool:
    a, b = str(a).strip(), str(b).strip()
    return a == b or (a.isdigit() and b.isdigit() and int(a) == int(b))


def is_issue(dataset: str, subject: object) -> bool:
    return any(same_subject(subject, s) for s in ISSUE_SUBJECTS[dataset])


def subject_key(subject: object) -> str:
    """A key that matches subject names across the models (0009 = 9, 01 = 1)."""
    text = str(subject).strip()
    return str(int(text)) if text.isdigit() else text


def safe_name(text: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))


def parse_subjects(items: Optional[Sequence[str]]) -> Dict[str, List[str]]:
    chosen: Dict[str, List[str]] = {}
    for item in items or []:
        dataset, _, subject = str(item).partition(":")
        if dataset not in DATASETS or not subject:
            raise SystemExit(f"--subjects {item}: write Dataset:Subject with Dataset in {', '.join(DATASETS)}")
        chosen.setdefault(dataset, []).append(subject)
    return chosen


def wanted(chosen: Dict[str, List[str]], dataset: str, subject: str) -> bool:
    return dataset not in chosen or any(same_subject(subject, s) for s in chosen[dataset])


def read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def finite(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def file_signature(path: Path) -> str:
    """Size and modification time of a file (a kept result is made again when its stored model changes)."""
    try:
        stat = Path(path).stat()
        return f"{stat.st_size}:{int(stat.st_mtime)}"
    except OSError:
        return ""


def load_script(path: Path):
    key = str(path)
    if key not in _MODULES:
        name = "icml_comparison_src_" + re.sub(r"\W", "_", path.stem)
        spec = importlib.util.spec_from_file_location(name, key)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[key] = module
    return _MODULES[key]


def find_script(names: Sequence[str], given: Optional[Path], extra: Sequence[Optional[Path]] = ()) -> Path:
    """The script: the given path, else the folders given (results folders first), this file's folder, the current
    folder, the workspace and its folders."""
    candidates: List[Path] = [Path(given)] if given else []
    folders = [Path(p) for p in extra if p] + [HERE, HERE.parent, Path.cwd(), WORKSPACE]
    if WORKSPACE.is_dir():
        folders += sorted(p for p in WORKSPACE.iterdir() if p.is_dir())
    candidates += [f / name for name in names for f in folders]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"{' / '.join(names)} not found ({HERE}, {Path.cwd()}, {WORKSPACE} and its folders); give "
                            "it with the --script / --scripts-dir options")


def kept_path(out_root: Path, *parts: str) -> Optional[Path]:
    """A kept result in the output folder, else in REUSE_ROOTS."""
    for root in [out_root] + list(_REUSE):
        path = Path(root).joinpath(*parts)
        if path.is_file():
            return path
    return None


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def state_parameters(path: Path, buffers: Sequence[str] = ()) -> float:
    """Number of values of a stored model (state dict), without the named buffers."""
    try:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # PyTorch without weights_only
            state = torch.load(path, map_location="cpu")
        return float(sum(v.numel() for k, v in state.items()
                         if torch.is_tensor(v) and not any(k.endswith(b) for b in buffers)))
    except Exception:
        return float("nan")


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


# ===========================================================================
# GPU timing
# ===========================================================================

def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def set_backend(model_id: str) -> None:
    settings = BACKENDS[model_id]
    torch.backends.cudnn.benchmark = settings["benchmark"]
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = settings["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision(settings["precision"])
    except Exception:
        pass


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda:{device.index if device.index is not None else 0} {torch.cuda.get_device_name(device)}"
    return f"cpu ({platform.processor() or platform.machine()}, {torch.get_num_threads()} threads)"


def batched(inputs: torch.Tensor, batch: int):
    for start in range(0, len(inputs), int(batch)):
        yield inputs[start:start + int(batch)]


def proposed_runner(model: nn.Module, inputs: torch.Tensor, batch: int, device: torch.device) -> Callable[[], None]:
    """Proposed (single model): every test window in batches of its run, the outputs back to the CPU."""
    def run() -> None:
        with torch.no_grad():
            for x in batched(inputs, batch):
                model(x.to(device)).cpu()
    return run


def correncoder_predict(ce, model: nn.Module, inputs: torch.Tensor, batch: int, device: torch.device) -> np.ndarray:
    """Deep Corr-Encoder: the test prediction of train_one_model of 261106 (batches of 32, AMP on the GPU)."""
    outputs = []
    with torch.no_grad():
        for x in batched(inputs, batch):
            with ce.autocast_context():
                pred = model(x.to(device))
            outputs.append(pred.squeeze(1).float().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), np.float32)


def correncoder_runner(ce, model: nn.Module, inputs: torch.Tensor, batch: int,
                       device: torch.device) -> Callable[[], None]:
    def run() -> None:
        correncoder_predict(ce, model, inputs, batch, device)
    return run


class Timer:
    """An untimed warm-up before the first fold of every model and dataset, then --repeats timed runs (median)."""

    def __init__(self, device: torch.device, repeats: int, warmup: int):
        self.device, self.repeats, self.warmup = device, repeats, warmup
        self.warmed: set = set()

    def __call__(self, key: Tuple[str, str], run: Callable[[], None]) -> Tuple[float, List[float]]:
        if key not in self.warmed:
            for _ in range(max(0, int(self.warmup))):
                run()
            sync(self.device)
            self.warmed.add(key)
        seconds = []
        for _ in range(max(1, int(self.repeats))):
            sync(self.device)
            started = time.perf_counter()
            run()
            sync(self.device)
            seconds.append(time.perf_counter() - started)
        return float(np.median(seconds)), seconds


# ===========================================================================
# Common evaluation: 60 s windows, FFT respiratory rate, PCC
# ===========================================================================

def fft_rate(signal: np.ndarray, fs: float, band: Tuple[float, float], subharmonic: bool = False) -> float:
    """Spectral-peak respiratory rate (ref_fft of RRest: detrend + Hamming, zero-padded FFT) within the band
    (breaths/min); with subharmonic, a peak at f/2 or f/3 with at least 30% of the main peak's power is the
    fundamental (the proposed code's check for a capnogram)."""
    x = np.asarray(signal, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 8 or float(np.std(x)) < 1e-8:
        return float("nan")
    windowed = detrend(x) * np.hamming(len(x))
    n_fft = max(FFT_MIN_POINTS, 1 << int(math.ceil(math.log2(len(x)))))
    power = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fs)) * 60.0
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    if not in_band.any():
        return float("nan")
    best = int(np.flatnonzero(in_band)[np.argmax(power[in_band])])
    rate = float(freqs[best])
    if subharmonic:
        resolution = float(freqs[1] - freqs[0])
        for divisor in (3, 2):
            target = rate / divisor
            near = in_band & (np.abs(freqs - target) <= max(2 * resolution, 0.05 * target))
            if near.any() and power[near].max() >= FFT_SUBHARMONIC_POWER_RATIO * power[best]:
                return float(freqs[near][np.argmax(power[near])])
    return rate


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def part_lag(pred: np.ndarray, ref: np.ndarray, fs: float, dataset: str) -> Tuple[int, float]:
    """Lag-aligned PCC (v2): the lag (samples) by which the output is shifted to match the reference best over one
    continuous part - the highest Pearson r within +-max(3 s, half a breath period of the reference), at most 15 s,
    without flipping the polarity (the lag search of the proposed code). Returns (lag, r at that lag)."""
    n = min(len(pred), len(ref))
    x = np.nan_to_num(np.asarray(pred[:n], dtype=np.float64))
    y = np.nan_to_num(np.asarray(ref[:n], dtype=np.float64))
    x, y = x - x.mean(), y - y.mean()
    scale = float(np.std(x) * np.std(y))
    if n < 3 or scale < 1e-12:
        return 0, float("nan")
    rate = fft_rate(y, fs, RR_BANDS[dataset], REFERENCE_SUBHARMONIC[dataset])
    half_period = 30.0 / rate if finite(rate) and rate > 0 else 0.0
    max_lag = min(int(round(min(max(ALIGN_MIN_LAG_SEC, half_period), ALIGN_MAX_LAG_SEC) * fs)), n - 3)
    full = correlate(y, x, mode="full", method="fft")
    lags = np.arange(-(n - 1), n)
    window = np.abs(lags) <= max_lag
    values = full[window] / ((n - np.abs(lags[window])) * scale)
    best = int(np.argmax(values))
    return int(lags[window][best]), float(values[best])


def shifted_output(pred: np.ndarray, lag: int) -> np.ndarray:
    """The output moved later by lag samples (earlier when negative); samples moved out of the part are NaN."""
    pred = np.asarray(pred, dtype=np.float64)
    out = np.full(len(pred), np.nan)
    if lag >= 0:
        out[lag:] = pred[:len(pred) - lag]
    else:
        out[:lag] = pred[-lag:]
    return out


def evaluation_profile(dataset: str) -> Tuple[object, dict, Tuple[float, float], Tuple[float, float], bool]:
    """v4: the proposed code of the dataset and its evaluation settings: the respiratory filter of the dataset's
    profile with a fixed band (capnography_wide_rr: its 0.05-1.0 Hz without the heart-rate upper edge), the rate
    band (breaths/min) and the f/2, f/3 check of the reference."""
    mod = _RULE[dataset]
    profile = dict(mod.ANALYSIS_PROFILES[mod.DATASET_CONFIGS[KEYS[dataset]]["profile"]])
    return (mod, profile, tuple(profile["band_hz"]), tuple(profile["rr_band_bpm"]),
            bool(profile["fft_subharmonic_check"]))


def score_windows(series: Sequence[Tuple[np.ndarray, np.ndarray]], fs: float, dataset: str) -> List[dict]:
    """v4: every non-overlapping 60 s window of every continuous part (output, reference), scored as the proposed
    code scores its minutes: both band-passed by the dataset's respiratory filter, the RRest rule on the reference
    selects the window, rates = largest FFT peak in the band (reference with the f/2, f/3 check for CapnoBase);
    AE, PCC and the lag-aligned PCC only for selected windows (NaN otherwise)."""
    mod, profile, band_hz, rr_band, check = evaluation_profile(dataset)
    rate_fs = int(round(float(fs)))
    length = int(round(EVAL_SEC * fs))
    rows = []
    for part, (pred, ref) in enumerate(series, start=1):
        count = min(len(pred), len(ref)) // length
        if count == 0:
            continue
        n = min(len(pred), len(ref))
        pred_band = mod.respiratory_filter(np.nan_to_num(np.asarray(pred[:n], dtype=np.float64)), rate_fs, band_hz,
                                           profile)
        ref_band = mod.respiratory_filter(np.nan_to_num(np.asarray(ref[:n], dtype=np.float64)), rate_fs, band_hz,
                                          profile)
        lag, lag_r = part_lag(pred, ref, fs, dataset)
        aligned = shifted_output(pred[:n], lag)
        for window in range(count):
            span = slice(window * length, (window + 1) * length)
            p = np.asarray(pred[span], dtype=np.float64)
            r = np.asarray(ref[span], dtype=np.float64)
            valid, reason, ref_cto, _ = mod.reference_agreement(ref_band[span], rate_fs, rr_band, check)
            ref_rate = mod.fft_rr_bpm(ref_band[span], rate_fs, rr_band, check)
            pred_rate = mod.fft_rr_bpm(pred_band[span], rate_fs, rr_band, False)
            scored = bool(valid) and finite(ref_rate) and finite(pred_rate)
            rows.append({"Part": part, "Window": window + 1, "Start_Sec": window * EVAL_SEC,
                         "Ref_Valid": bool(valid), "Ref_Exclusion_Reason": reason, "Ref_RR_CtO": ref_cto,
                         "Ref_RR": ref_rate, "Pred_RR": pred_rate,
                         "AE": abs(pred_rate - ref_rate) if scored else float("nan"),
                         "PCC": pearson(p, r) if scored else float("nan"),
                         "PCC_Aligned": pearson(aligned[span], r) if scored else float("nan"),
                         "Part_Lag_Sec": lag / float(fs), "Part_Lag_R": lag_r})
    return rows


def subject_scores(rows: Sequence[dict]) -> dict:
    ae = np.array([r["AE"] for r in rows], dtype=float)
    pcc = np.array([r["PCC"] for r in rows], dtype=float)
    aligned = np.array([r["PCC_Aligned"] for r in rows], dtype=float)
    return {"MAE": float(np.nanmean(ae)) if np.isfinite(ae).any() else float("nan"),
            "PCC": float(np.nanmean(pcc)) if np.isfinite(pcc).any() else float("nan"),
            "PCC_Aligned": float(np.nanmean(aligned)) if np.isfinite(aligned).any() else float("nan"),
            "Windows": int(len(rows)), "Windows_With_AE": int(np.isfinite(ae).sum()),
            "Windows_Selected": int(sum(bool(r.get("Ref_Valid")) for r in rows))}


# ===========================================================================
# Proposed (RRWaveNet, single model m0)
# ===========================================================================

def proposed_root(args, dataset: str) -> Path:
    return Path(getattr(args, f"root_{PROPOSED_SOURCES[dataset]['run']}"))


def proposed_module(args, dataset: str):
    source = PROPOSED_SOURCES[dataset]
    script = find_script([source["script"]], getattr(args, f"script_{source['run']}"),
                         [proposed_root(args, dataset), args.scripts_dir])
    mod = load_script(script)
    spec = next(s for s in mod.WINDOW_SPECS if s.name == WINDOW)
    return mod, spec, script


def proposed_fixed_variant(root: Path, mod, spec, key: str) -> Tuple[str, str]:
    """The folder (full_wd{wd}) of the fixed weight decay of a 261226_RRWaveNet_revised_ICML_fv run: the value in its
    run_manifest.json, else its FIXED_WEIGHT_DECAY, when that folder has fold results; else the only full_wd*
    folder with fold results. Returns (variant, "") or ("", the reason)."""
    found = sorted(p.name for p in root.glob("full_wd*")
                   if (mod.condition_root(root, p.name, spec, key) / "Fold_Summaries").is_dir())
    manifest = read_json(root / "run_manifest.json") or {}
    for value in ((manifest.get("weight_decay") or {}).get("value"), getattr(mod, "FIXED_WEIGHT_DECAY", None)):
        if finite(value) and mod.variant_name(float(value)) in found:
            return mod.variant_name(float(value)), ""
    if len(found) == 1:
        return found[0], ""
    return "", (f"no fold results of the fixed weight decay in {root}" if not found
                else f"several weight decay folders with results ({', '.join(found)}) and no recorded value")


def proposed_folds(args, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    """Every fold: m0 (the one model of the fold with "fixed"; of the chosen weight decay with "selected"): its
    recorded time, test outputs and model."""
    source = PROPOSED_SOURCES[dataset]
    root = proposed_root(args, dataset)
    mod, spec, script = proposed_module(args, dataset)
    key = KEYS[dataset]
    fixed_variant = ""
    if source.get("fixed"):
        fixed_variant, reason = proposed_fixed_variant(root, mod, spec, key)
        if not fixed_variant:
            skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": "", "Reason": reason})
            print(f"Proposed {dataset}: 0 folds ({reason})", flush=True)
            return {}
        summaries = mod.condition_root(root, fixed_variant, spec, key) / "Fold_Summaries"
        tags = sorted(p.name[: -len("_m0_summary.json")] for p in summaries.glob("*_m0_summary.json"))
    elif source["selected"]:
        selections = mod.selection_path(root, spec, key, "x").parent
        tags = sorted(p.name[: -len("_selection.json")] for p in selections.glob("*_selection.json"))
    else:
        summaries = mod.condition_root(root, source["variant"], spec, key) / "Fold_Summaries"
        tags = sorted(p.name[: -len("_m0_summary.json")] for p in summaries.glob("*_m0_summary.json"))
    folds = {}
    for tag in tags:
        variant = fixed_variant or source["variant"]
        if source["selected"]:
            variant = (read_json(mod.selection_path(root, spec, key, tag)) or {}).get("Selected_Variant")
            if not variant:
                skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": tag,
                                "Reason": "no weight decay selection"})
                continue
        condition = mod.condition_root(root, variant, spec, key)
        summary_path, _, prediction_path = mod.member_paths(condition, tag, 0)
        summary = read_json(summary_path) or {}
        if not prediction_path.is_file():
            skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": tag,
                            "Reason": f"no test outputs ({prediction_path.name})"})
            continue
        folds[subject_key(tag)] = {
            "Subject": tag, "Variant": variant, "Predictions": prediction_path,
            "Checkpoint": condition / "Members" / "m0" / "Models" / f"{mod.safe_tag(tag)}_best.pth",
            "Training_Seconds": float(summary["Elapsed_Sec"]) if finite(summary.get("Elapsed_Sec")) else float("nan"),
            "Epochs": float(summary["History_Epochs"]) if finite(summary.get("History_Epochs")) else float("nan"),
            "Train_Windows": float(summary["Train_Windows"]) if finite(summary.get("Train_Windows")) else float("nan"),
            "Val_Windows": float(summary["Val_Windows"]) if finite(summary.get("Val_Windows")) else 0.0,
            "Source": f"{root} ({script.name}, {variant} m0)"}
    print(f"Proposed {dataset}: {len(folds)} folds (m0{', ' + fixed_variant if fixed_variant else ''}; {root})",
          flush=True)
    return folds


def proposed_series(path: Path) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float, int]:
    """The continuous parts of the test output and target (windows placed at their starts, overlaps averaged, as
    reconstruct_segment of the proposed code); also fs and the number of windows."""
    with np.load(path, allow_pickle=False) as data:
        predictions = np.asarray(data["predictions"], dtype=np.float64)
        # v4: the scored reference (CO2, impedance or belt after the profile's filter) when the run stored it
        # ("references"; for CapnoBase not the label-phase target), else the training target
        targets = np.asarray(data["references"] if "references" in data.files else data["targets"],
                             dtype=np.float64)
        segments = np.asarray(data["segment_ids"]).astype(int)
        starts = np.asarray(data["window_starts"]).astype(int)
        fs = float(data["fs"])
    predictions = predictions.reshape(len(predictions), -1)
    targets = targets.reshape(len(targets), -1)
    width = predictions.shape[1]
    series = []
    for segment in sorted(set(segments.tolist())):
        index = np.flatnonzero(segments == segment)
        end = int(starts[index].max()) + width
        pred_sum, true_sum, cover = np.zeros(end), np.zeros(end), np.zeros(end, dtype=int)
        for i in index:
            pred_sum[starts[i]:starts[i] + width] += np.nan_to_num(predictions[i])
            true_sum[starts[i]:starts[i] + width] += np.nan_to_num(targets[i])
            cover[starts[i]:starts[i] + width] += 1
        valid = cover > 0
        padded = np.concatenate([[False], valid, [False]])
        changes = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
        for left, right in changes:
            series.append((pred_sum[left:right] / cover[left:right], true_sum[left:right] / cover[left:right]))
    return series, fs, int(len(predictions))


def proposed_inference(args, dataset: str, folds: Dict[str, dict], timer: Timer, device: torch.device,
                       out_root: Path, skipped: List[dict]) -> None:
    """Inference per window of the stored m0 (measured here; kept and reused)."""
    run = PROPOSED_SOURCES[dataset]["run"]
    todo = {}
    for key, fold in folds.items():
        parts = ("Inference_Times", f"proposed_{run}", dataset, f"{safe_name(fold['Subject'])}.json")
        found = None if args.remeasure else kept_path(out_root, *parts)
        stored = read_json(found) if found else None
        if stored and stored.get("Checkpoint_Signature") == file_signature(fold["Checkpoint"]):
            fold.update(stored)
        elif not args.no_inference:
            todo[key] = out_root.joinpath(*parts)
    if not todo:
        return
    mod, _, _ = proposed_module(args, dataset)
    source = PROPOSED_SOURCES[dataset]
    variants = mod.VARIANTS
    model = (variants[source["variant"]] if source["variant"] in variants else next(iter(variants.values()))) \
        .options.build().to(device).eval()
    generator = torch.Generator().manual_seed(0)
    for key, path in todo.items():
        fold = folds[key]
        if not Path(fold["Checkpoint"]).is_file():
            skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": fold["Subject"],
                            "Reason": f"no stored model ({Path(fold['Checkpoint']).name}): no inference time"})
            continue
        model.load_state_dict(torch.load(fold["Checkpoint"], map_location=device))
        model.eval()
        _, fs, count = proposed_series(fold["Predictions"])
        width = int(round(10.0 * fs))
        inputs = torch.rand((count, 1, width), generator=generator)
        set_backend("proposed")
        seconds, runs = timer((PROPOSED, dataset), proposed_runner(model, inputs, args.proposed_batch, device))
        record = {"Test_Windows": count, "Inference_Seconds": seconds, "Inference_Runs": runs,
                  "Inference_Batch": int(args.proposed_batch), "Inference_Device": device_name(device),
                  "Checkpoint_Signature": file_signature(fold["Checkpoint"]),
                  "Measured": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_json(path, record)
        fold.update(record)
        print(f"  Proposed {dataset} {fold['Subject']}: {count} windows, {seconds / max(count, 1) * 1000:.3f} ms per "
              "window", flush=True)
    del model
    release(device)


# ===========================================================================
# Deep Corr-Encoder (261106 Final, CorrEncoderNet 01_low)
# ===========================================================================

def correncoder_module(args, device: torch.device):
    """The 261106 Final script (model, cache names, normalisation), the copy in its results folder first, set to the
    device used here."""
    in_run = Path(args.correncoder_root) / CORRENCODER_SCRIPT
    script = find_script([CORRENCODER_SCRIPT], args.correncoder_script or (in_run if in_run.is_file() else None),
                         [args.correncoder_root, args.scripts_dir])
    ce = load_script(script)
    ce.device = device
    ce.AMP_ENABLED = bool(ce.USE_AMP) and device.type == "cuda"
    ce.PIN_MEMORY = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return ce, script


def correncoder_config(ce) -> dict:
    return next(c for c in ce.MODEL_CONFIGS if tuple(c["feature_keys"]) == CORRENCODER_FEATURES)


def correncoder_root(args, dataset: str) -> Path:
    return Path(args.correncoder_root) / CORRENCODER_FOLDER / dataset


def correncoder_cache_files(ce, root: Path, dataset: str, subject: str) -> List[Path]:
    """The run's preprocessing cache of a subject (STEAM2: one file per session piece)."""
    cache, key = root / "Processed_Subject_Cache", KEYS[dataset]
    if dataset == "STEAM2":
        return sorted(cache.glob(f"{ce.safe_tag(key)}_{ce.safe_tag(subject)}__*_processed.npz"))
    single = Path(ce.get_cache_path(str(cache), key, subject))
    return [single] if single.is_file() else []


def correncoder_window_counts(ce, root: Path, dataset: str) -> Dict[str, int]:
    """Windows of every subject in the run's preprocessing cache (all its sessions)."""
    counts: Dict[str, int] = {}
    pattern = re.compile(rf"^{re.escape(ce.safe_tag(KEYS[dataset]))}_(.+?)(?:__.+)?_processed\.npz$")
    for path in sorted((root / "Processed_Subject_Cache").glob("*_processed.npz")):
        match = pattern.match(path.name)
        if match:
            with np.load(path, allow_pickle=False) as cached:
                counts[match.group(1)] = counts.get(match.group(1), 0) + int(len(cached["low"]))
    return counts


def correncoder_folds(args, dataset: str, skipped: List[dict], ce) -> Tuple[Dict[str, dict], str]:
    """Every fold of the per-subject table (a dataset not finished: its running table)."""
    root = correncoder_root(args, dataset)
    table = next((root / "Metrics" / name for name in CORRENCODER_TABLES if (root / "Metrics" / name).is_file()), None)
    if table is None:
        print(f"Deep Corr-Encoder {dataset}: no per-subject table in {root / 'Metrics'}", flush=True)
        return {}, "no table"
    frame = pd.read_csv(table, dtype={"Subject": str})
    if "Features" in frame.columns:
        frame = frame[frame["Features"].astype(str) == "+".join(CORRENCODER_FEATURES)]
    frame = frame.drop_duplicates("Subject", keep="last")
    name = correncoder_config(ce)["name"] if ce is not None else "01_low"
    counts = correncoder_window_counts(ce, root, dataset) if ce is not None else {}
    everyone = sorted(counts)
    folds = {}
    for row in frame.itertuples(index=False):
        subject = str(row.Subject)
        seconds = getattr(row, "Elapsed_Sec_From_Subject_Start", float("nan"))
        if not finite(seconds):
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
                            "Reason": f"no Elapsed_Sec_From_Subject_Start in {table.name}: no training time"})
        safe = ce.safe_tag(subject) if ce is not None else safe_name(subject)
        train_windows = val_windows = float("nan")
        if safe in counts:  # the run's split: its validation subjects (select_validation_subjects)
            train, val = ce.select_validation_subjects(everyone, safe)
            train_windows = float(sum(counts[s] for s in train))
            val_windows = float(sum(counts[s] for s in val))
        folds[subject_key(subject)] = {
            "Subject": subject, "Training_Seconds": float(seconds) if finite(seconds) else float("nan"),
            "Checkpoint": root / "Models" / f"{safe}_{name}_best.pth", "Epochs": float("nan"),
            "Train_Windows": train_windows, "Val_Windows": val_windows, "Source": str(root)}
    final = table.name == CORRENCODER_TABLES[0]
    note = f"{table.name} (final)" if final else f"{table.name} (the dataset has not finished: the folds done so far)"
    print(f"Deep Corr-Encoder {dataset}: {len(folds)} folds ({table.name}" + (")" if final else ", not finished)"),
          flush=True)
    return folds, note


def correncoder_outputs(args, dataset: str, folds: Dict[str, dict], ce, timer: Timer, device: torch.device,
                        out_root: Path, skipped: List[dict]) -> None:
    """The stored model of every fold on the subject's cached windows: its outputs (kept) and its inference time
    (measured here, kept). Both are made again when the stored model changes."""
    root = correncoder_root(args, dataset)
    model = None
    for fold in folds.values():
        subject = fold["Subject"]
        signature = file_signature(fold["Checkpoint"])
        parts = (CORRENCODER_STORE, dataset, f"{safe_name(subject)}.npz")
        timing_parts = ("Inference_Times", "correncoder_261106_final", dataset, f"{safe_name(subject)}.json")
        found = kept_path(out_root, *parts)
        record = read_json(found.with_suffix(".json")) if found else None
        if found and record and record.get("Checkpoint_Signature") == signature:
            fold["Outputs"] = found
        if not args.remeasure:
            timing_found = kept_path(out_root, *timing_parts)
            timing = read_json(timing_found) if timing_found else None
            if timing and timing.get("Checkpoint_Signature") == signature:
                fold.update(timing)
        need_outputs = "Outputs" not in fold
        need_timing = "Inference_Seconds" not in fold and not args.no_inference
        if not need_outputs and not need_timing:
            continue
        files = correncoder_cache_files(ce, root, dataset, subject) if ce is not None else []
        if ce is None or not Path(fold["Checkpoint"]).is_file() or not files:
            reason = (f"{CORRENCODER_SCRIPT} not loaded" if ce is None else
                      f"no stored model ({Path(fold['Checkpoint']).name})" if not Path(fold["Checkpoint"]).is_file()
                      else "no preprocessing cache (Processed_Subject_Cache)")
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
                            "Reason": f"{reason}: no outputs / inference time"})
            continue
        if model is None:
            model = ce.build_model_from_config(correncoder_config(ce))[0].to(device).eval()
        model.load_state_dict(torch.load(fold["Checkpoint"], map_location=device))
        model.eval()
        lows, ys = [], []
        for path in files:
            with np.load(path, allow_pickle=False) as cached:
                lows.append(np.asarray(cached["low"], dtype=np.float32))
                ys.append(np.asarray(cached["y"], dtype=np.float32))
        sizes = [len(x) for x in lows]
        # build_split_arrays of the run: every window z-scored, clipped at +-INPUT_CLIP_VALUE
        inputs = ce.to_channel_tensor(ce.instance_zscore_normalize(np.concatenate(lows, axis=0),
                                                                   clip_value=ce.INPUT_CLIP_VALUE))
        batch = int(ce.BATCH_SIZE)
        set_backend("correncoder")
        if need_outputs:
            predictions = correncoder_predict(ce, model, inputs, batch, device)
            arrays, offset = {}, 0
            for index, (size, y) in enumerate(zip(sizes, ys)):
                arrays[f"part{index}_prediction"] = predictions[offset:offset + size].astype(np.float32)
                arrays[f"part{index}_reference"] = y
                offset += size
            path = out_root.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, fs=np.asarray(float(getattr(ce, "FS_METRIC", 125))),
                                files=np.asarray([p.name for p in files]), **arrays)
            write_json(path.with_suffix(".json"), {"Checkpoint_Signature": signature, "Device": device_name(device),
                                                   "Windows": int(sum(sizes)), "Made": time.strftime("%Y-%m-%d %H:%M:%S")})
            fold["Outputs"] = path
        if need_timing:
            seconds, runs = timer((CORRENCODER, dataset), correncoder_runner(ce, model, inputs, batch, device))
            record = {"Test_Windows": int(len(inputs)), "Inference_Seconds": seconds, "Inference_Runs": runs,
                      "Inference_Batch": batch, "Mixed_Precision": bool(ce.AMP_ENABLED),
                      "Inference_Device": device_name(device), "Checkpoint_Signature": signature,
                      "Measured": time.strftime("%Y-%m-%d %H:%M:%S")}
            write_json(out_root.joinpath(*timing_parts), record)
            fold.update(record)
            print(f"  Deep Corr-Encoder {dataset} {subject}: {len(inputs)} windows, "
                  f"{seconds / max(len(inputs), 1) * 1000:.3f} ms per window", flush=True)
    del model
    release(device)


def correncoder_series(path: Path) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float]:
    """Every cache file's 10 s windows joined in order (output, reference y)."""
    with np.load(path, allow_pickle=False) as data:
        fs = float(data["fs"])
        names = sorted((k for k in data.files if re.fullmatch(r"part\d+_prediction", k)),
                       key=lambda k: int(re.findall(r"\d+", k)[0]))
        series = [(np.asarray(data[k], dtype=np.float64).reshape(-1),
                   np.asarray(data[k.replace("_prediction", "_reference")], dtype=np.float64).reshape(-1))
                  for k in names]
    return series, fs


# ===========================================================================
# RespDiff (official code, the 400-epoch run): finished folds only
# ===========================================================================

def respdiff_folds(args, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    root = Path(args.respdiff_run_root) / args.respdiff_variant / dataset
    folds, other_epochs = {}, 0
    for path in sorted((root / "Fold_Results").glob(f"*_{RESPDIFF_SAMPLING}.json")):
        summary = read_json(path) or {}
        subject = str(summary.get("Subject", path.name[: -len(f"_{RESPDIFF_SAMPLING}.json")]))
        key = summary.get("Training_Key") or {}
        if int(key.get("Epochs", -1)) != int(args.respdiff_epochs):
            other_epochs += 1
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"trained with {key.get('Epochs')} epochs, not {args.respdiff_epochs}"})
            continue
        prediction = root / "Predictions" / f"{subject}_{RESPDIFF_SAMPLING}.npz"
        if not prediction.is_file():
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"no test waveforms ({prediction.name})"})
            continue
        segments = summary.get("Segments")
        sampling = summary.get("Sampling_Seconds")
        folds[subject_key(subject)] = {
            "Subject": subject, "Predictions": prediction,
            "Training_Seconds": float(summary["Training_Seconds"]) if finite(summary.get("Training_Seconds"))
            else float("nan"),
            "Test_Windows": int(segments) if finite(segments) else float("nan"),
            "Inference_Seconds": float(sampling) if finite(sampling) else float("nan"),
            "Inference_Device": "recorded by the run", "Epochs": float(key["Epochs"]),
            "Train_Windows": float(key["Train_Segments"]) if finite(key.get("Train_Segments")) else float("nan"),
            "Val_Windows": 0.0, "Source": str(root)}
    print(f"RespDiff {dataset}: {len(folds)} finished {args.respdiff_epochs}-epoch folds ({root})"
          + (f"; {other_epochs} of other epochs left out" if other_epochs else ""), flush=True)
    return folds


def respdiff_series(path: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    with np.load(path, allow_pickle=False) as data:
        names = sorted((k for k in data.files if re.fullmatch(r"recording\d+_prediction", k)),
                       key=lambda k: int(re.findall(r"\d+", k)[0]))
        return [(np.asarray(data[k], dtype=np.float64).reshape(-1),
                 np.asarray(data[k.replace("_prediction", "_reference")], dtype=np.float64).reshape(-1))
                for k in names]


# ===========================================================================
# Parameters
# ===========================================================================

def parameters(args, datasets: Sequence[str], ce) -> pd.DataFrame:
    rows = []
    counts = {}
    for dataset in datasets:
        try:
            mod, _, script = proposed_module(args, dataset)
            source = PROPOSED_SOURCES[dataset]
            variants = mod.VARIANTS
            build = (variants[source["variant"]] if source["variant"] in variants else next(iter(variants.values())))
            counts[f"{dataset} ({script.name})"] = count_parameters(build.options.build())
        except Exception as exc:
            print(f"Proposed parameters ({dataset}) not counted: {exc}", flush=True)
    if counts:
        values = sorted(set(counts.values()))
        rows.append({"Model": PROPOSED, "Parameters": values[0] if len(values) == 1 else float("nan"),
                     "Counted_From": "; ".join(f"{k}: {v:,}" for k, v in counts.items())})
    if ce is not None:
        rows.append({"Model": CORRENCODER, "Parameters": count_parameters(
            ce.build_model_from_config(correncoder_config(ce))[0]), "Counted_From": CORRENCODER_SCRIPT})
    try:
        script = find_script(RESPDIFF_SCRIPTS, args.respdiff_script, [args.respdiff_run_root, args.scripts_dir])
        rd = load_script(script)
        rows.append({"Model": RESPDIFF, "Parameters": count_parameters(
            rd.DiffusionPipeline(rd.VARIANTS[args.respdiff_variant], torch.device("cpu"))), "Counted_From": script.name})
    except Exception as exc:
        found = sorted((Path(args.respdiff_run_root) / args.respdiff_variant).glob("*/Models/*_final.pth"))
        count = state_parameters(found[0], buffers=("alpha_torch",)) if found else float("nan")
        rows.append({"Model": RESPDIFF, "Parameters": count,
                     "Counted_From": (f"the stored model {found[0].name}" if found else "not counted")
                     + f" (script not loaded: {type(exc).__name__}: {exc})"})
    frame = pd.DataFrame(rows)
    frame["Parameters_M"] = pd.to_numeric(frame["Parameters"], errors="coerce") / 1e6
    return frame


def model_flops(args, datasets: Sequence[str], ce) -> Dict[str, dict]:
    """FLOPs of every model (count_flops on the CPU): forward per window, training per window (3 x forward; RespDiff:
    one noise network pass per segment), inference per window (RespDiff: the PPG encoders once and the noise network
    NUM_STEPS x N_SAMPLES times per segment) and per minute of PPG."""
    flops: Dict[str, dict] = {}
    for dataset in datasets:
        try:
            mod, _, script = proposed_module(args, dataset)
            source = PROPOSED_SOURCES[dataset]
            variants = mod.VARIANTS
            model = (variants[source["variant"]] if source["variant"] in variants else next(iter(variants.values()))) \
                .options.build().eval()
            width = int(round(10.0 * float(mod.TARGET_FS)))
            forward = count_flops(model, forward_call(model, torch.zeros(1, 1, width)))
            flops[PROPOSED] = {"Forward": forward, "Training": TRAINING_FLOPS_FACTOR * forward, "Inference": forward,
                               "Windows_per_min": PROPOSED_WINDOWS_PER_MIN,
                               "Window": f"10 s at {mod.TARGET_FS} Hz ({width} samples)", "Counted_From": script.name}
            break
        except Exception as exc:
            print(f"Proposed FLOPs ({dataset}) not counted: {exc}", flush=True)
    if ce is not None:
        model = ce.build_model_from_config(correncoder_config(ce))[0].cpu().eval()
        width = int(round(float(ce.WIN_SEC) * float(getattr(ce, "FS_METRIC", 125))))
        forward = count_flops(model, forward_call(model, torch.zeros(1, 1, width)))
        flops[CORRENCODER] = {"Forward": forward, "Training": TRAINING_FLOPS_FACTOR * forward, "Inference": forward,
                              "Windows_per_min": CORRENCODER_WINDOWS_PER_MIN,
                              "Window": f"{ce.WIN_SEC:g} s at {getattr(ce, 'FS_METRIC', 125)} Hz ({width} samples)",
                              "Counted_From": CORRENCODER_SCRIPT}
    try:
        script = find_script(RESPDIFF_SCRIPTS, args.respdiff_script, [args.respdiff_run_root, args.scripts_dir])
        rd = load_script(script)
        network = rd.DiffusionPipeline(rd.VARIANTS[args.respdiff_variant], torch.device("cpu")).diffusion_model.eval()
        ppg, noise = torch.zeros(1, 1, int(rd.SEGMENT_LEN)), torch.zeros(1, 1, int(rd.SEGMENT_LEN))
        step = torch.zeros(1, dtype=torch.long)
        encoders = count_flops(network, lambda: network.ppg_features(ppg))
        with torch.no_grad():
            parts = network.ppg_features(ppg)
        head = count_flops(network, lambda: network.head(network.features(parts, noise, step)))
        evaluations = int(rd.NUM_STEPS) * int(rd.N_SAMPLES)
        flops[RESPDIFF] = {"Forward": encoders + head, "Training": TRAINING_FLOPS_FACTOR * (encoders + head),
                           "Inference": encoders + evaluations * head, "Windows_per_min": RESPDIFF_WINDOWS_PER_MIN,
                           "Window": f"{rd.SEGMENT_SEC} s at {rd.FS} Hz ({rd.SEGMENT_LEN} samples); sampling: "
                                     f"{rd.NUM_STEPS} steps x {rd.N_SAMPLES} samples",
                           "Counted_From": script.name}
    except Exception as exc:
        print(f"RespDiff FLOPs not counted: {type(exc).__name__}: {exc}", flush=True)
    return flops


def flops_table(flops: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        if model not in flops:
            continue
        f = flops[model]
        rows.append({"Model": model, "Window": f["Window"], "Forward_MFLOPs_per_Window": f["Forward"] / 1e6,
                     "Training_MFLOPs_per_Window": f["Training"] / 1e6,
                     "Inference_MFLOPs_per_Window": f["Inference"] / 1e6, "Windows_per_Minute": f["Windows_per_min"],
                     "Inference_GFLOPs_per_Minute": f["Inference"] * f["Windows_per_min"] / 1e9,
                     "Counted_From": f["Counted_From"]})
    return pd.DataFrame(rows)


# ===========================================================================
# Statistics and tables
# ===========================================================================

def significance(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def blocks(frame: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Subjects x models of a measure: the models with values (the Deep Corr-Encoder has no training FLOPs per fold),
    the subjects every one of them has."""
    part = frame.assign(Block=frame["Dataset"] + ":" + frame["Key"])
    table = part.pivot_table(index="Block", columns="Model", values=measure, aggfunc="first", dropna=False)
    table = table.reindex(columns=list(MODELS))
    return table.dropna(axis=1, how="all").dropna()


def group_frames(subjects: pd.DataFrame) -> List[Tuple[str, pd.DataFrame]]:
    present = [d for d in DATASETS if d in set(subjects["Dataset"])]
    out = [(d, subjects[subjects["Dataset"] == d]) for d in present]
    if present:
        out.append((ALL, subjects[subjects["Dataset"].isin(present)]))
    return out


def statistics(subjects: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows, friedman_rows, posthoc_rows = [], [], []
    for group, frame in group_frames(subjects):
        for measure in MEASURES:
            table = blocks(frame, measure)
            n = int(len(table))
            if n == 0:
                continue
            models = list(table.columns)
            for model in models:
                v = table[model].to_numpy(float)
                q1, median, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
                sd = float(np.std(v, ddof=1)) if n > 1 else float("nan")
                summary_rows.append({"Dataset": group, "Measure": measure, "Unit": MEASURES[measure]["unit"],
                                     "Model": model, "Subjects": n, "Mean": float(np.mean(v)), "SD": sd,
                                     "Median": median, "Q1": q1, "Q3": q3,
                                     "Mean_SD": label_text(float(np.mean(v)), sd, measure)})
            chi2 = p = float("nan")
            if n >= 2 and len(models) >= 3:
                try:
                    chi2, p = (float(x) for x in friedmanchisquare(*[table[m].to_numpy(float) for m in models]))
                except ValueError:
                    pass
            friedman_rows.append({"Dataset": group, "Measure": measure, "Models": " vs ".join(models), "Subjects": n,
                                  "Chi_Square": chi2, "P": p, "Significance": significance(p),
                                  "Note": "" if len(models) >= 3 else "two models: Wilcoxon test only"})
            pairs = list(itertools.combinations(models, 2))
            for a, b in pairs:
                x, y = table[a].to_numpy(float), table[b].to_numpy(float)
                w = pw = float("nan")
                if n >= 2 and np.any(x != y):
                    try:
                        w, pw = (float(v) for v in wilcoxon(x, y, alternative="two-sided"))
                    except ValueError:
                        pass
                adjusted = min(1.0, pw * len(pairs)) if np.isfinite(pw) else float("nan")
                posthoc_rows.append({"Dataset": group, "Measure": measure, "Model_A": a, "Model_B": b,
                                     "Subjects": n, "Wilcoxon_W": w, "P": pw, "P_Bonferroni": adjusted,
                                     "Significance": significance(adjusted),
                                     "Median_A": float(np.median(x)), "Median_B": float(np.median(y)),
                                     "Subjects_A_Lower": int(np.sum(x < y)), "Subjects_B_Lower": int(np.sum(y < x))})
    return pd.DataFrame(summary_rows), pd.DataFrame(friedman_rows), pd.DataFrame(posthoc_rows)


# ===========================================================================
# Graphs (the style of the results slide)
# ===========================================================================

def number_text(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    size = abs(value)
    if size >= 1000:
        return f"{value:,.0f}"
    if size >= 100:
        return f"{value:.0f}"
    if size >= 10:
        return f"{value:.1f}"
    if size >= 0.1 or size == 0:
        return f"{value:.2f}"
    return f"{value:.3g}"


def label_text(mean: float, sd: float, measure: str) -> str:
    if np.isfinite(sd) and abs(sd) <= 1e-9 * max(abs(mean), 1e-300):
        sd = 0.0  # equal values (rounding noise)
    if measure in ("MAE", "PCC", "PCC_Aligned"):
        return f"{mean:.2f} ± {sd:.2f}" if np.isfinite(sd) else f"{mean:.2f}"
    size = abs(mean)
    # the mean with 3 significant digits (at least 0 decimals), the SD with the same decimals
    decimals = 0 if size >= 100 else 1 if size >= 10 else 2 if size >= 1 or size == 0 else \
        int(math.ceil(-math.log10(size))) + 2
    if not np.isfinite(sd):
        return f"{mean:,.{decimals}f}"
    return f"{mean:,.{decimals}f} ± {sd:,.{decimals}f}"


def style_axes(ax, log: bool) -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#333333")
        ax.spines[side].set_linewidth(0.8)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8, length=2, color="#333333")
    ax.tick_params(axis="x", length=0, labelbottom=False)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number_text(value)))
        ax.yaxis.set_minor_formatter(NullFormatter())


def shifted(y: float, k: float, span: float, log: bool) -> float:
    """y moved up by k x the axis span (log axis: in decades)."""
    return float(y * 10 ** (k * span)) if log else float(y + k * span)


def draw_panel(ax, table: pd.DataFrame, pairs: pd.DataFrame, measure: str, title: str) -> None:
    """Bars (mean, SD error bar, "mean +- SD" above), brackets of the significant pairs."""
    log = MEASURES[measure]["log"]
    style_axes(ax, log)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=22)
    if table.empty:
        ax.text(0.5, 0.5, "no subjects", transform=ax.transAxes, ha="center", va="center", fontsize=11)
        return
    models = list(table.columns)
    x = np.arange(len(models), dtype=float)
    means = np.array([table[m].mean() for m in models])
    sds = np.array([table[m].std(ddof=1) if len(table) > 1 else 0.0 for m in models])
    sds = np.nan_to_num(sds)
    tops = means + sds
    if log:
        positive = np.concatenate([table[m].to_numpy(float) for m in models])
        positive = positive[positive > 0]
        low = 10 ** math.floor(math.log10(max(positive.min() if len(positive) else 1e-3, 1e-12) / 2))
        lower = np.minimum(sds, means - low * 1.01)
        ax.bar(x, means - low, width=0.62, bottom=low, color=[COLORS[m] for m in models], zorder=2)
        ax.errorbar(x, means, yerr=[np.maximum(lower, 0), sds], fmt="none", ecolor="#1A1A1A", elinewidth=0.9,
                    capsize=3, capthick=0.9, zorder=3)
        span = math.log10(max(tops.max(), low * 10)) - math.log10(low)
    else:
        ax.bar(x, means, width=0.62, color=[COLORS[m] for m in models], zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt="none", ecolor="#1A1A1A", elinewidth=0.9, capsize=3, capthick=0.9,
                    zorder=3)
        low = min(0.0, float(np.min(means)) * 1.15)  # from 0 as the slide (PCC: below 0 when a mean is)
        span = float(max(tops.max(), 1e-9) - low)
    for xi, mean, sd, top in zip(x, means, sds, tops):
        text = label_text(mean, sd if len(table) > 1 else float("nan"), measure)
        ax.text(xi, shifted(top, 0.03, span, log), text, ha="center", va="bottom",
                fontsize=12 if len(text) <= 14 else 10, fontweight="bold", zorder=4)
    level = shifted(tops.max(), 0.16, span, log)
    significant = pairs[pairs["Significance"].isin(["*", "**"])] if not pairs.empty else pairs
    order = sorted(significant.itertuples(index=False),
                   key=lambda r: abs(models.index(r.Model_A) - models.index(r.Model_B)))
    for row in order:
        i, j = sorted((models.index(row.Model_A), models.index(row.Model_B)))
        leg = shifted(level, -0.05, span, log)
        ax.plot([x[i], x[i], x[j], x[j]], [leg, level, level, leg], color="#1A1A1A", linewidth=1.0, zorder=4)
        ax.text((x[i] + x[j]) / 2, shifted(level, 0.015, span, log), row.Significance, ha="center", va="bottom", fontsize=12,
                zorder=4)
        level = shifted(level, 0.13, span, log)
    if log:  # whole decades, so that the axis has at least two labelled ticks
        ax.set_ylim(low, 10 ** math.ceil(math.log10(shifted(level, 0.05, span, log))))
    else:
        ax.set_ylim(low, shifted(level, 0.02, span, log))
    ax.set_xlim(-0.6, len(models) - 0.4)
    missing = [m for m in MODELS if m not in models]
    if missing:
        why = "epochs trained not recorded" if measure == "Training_TFLOPs_per_fold" else "no value"
        ax.text(0.02, 0.97, f"{', '.join(missing)}: {why}", transform=ax.transAxes, ha="left", va="top",
                fontsize=9, color="#555555")


def legend(fig, anchor: Tuple[float, float]) -> None:
    handles = [Rectangle((0, 0), 1, 1, facecolor=COLORS[m], edgecolor="#333333", linewidth=1.2) for m in LEGEND_ORDER]
    leg = fig.legend(handles, list(LEGEND_ORDER), loc="upper left", bbox_to_anchor=anchor, frameon=False,
                     handlelength=2.2, handleheight=0.7, fontsize=13, labelspacing=0.3)
    for text in leg.get_texts():
        text.set_fontweight("bold")


def figure_per_dataset(subjects: pd.DataFrame, posthoc: pd.DataFrame, measure: str, path: Path) -> Optional[Path]:
    datasets = [d for d in DATASETS if d in set(subjects["Dataset"])]
    if not datasets:
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 5.4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        table = blocks(subjects[subjects["Dataset"] == dataset], measure)
        pairs = posthoc[(posthoc["Dataset"] == dataset) & (posthoc["Measure"] == measure)] if not posthoc.empty \
            else posthoc
        draw_panel(ax, table, pairs, measure, DATASET_TITLES[dataset])
    axes[0][0].set_ylabel(MEASURES[measure]["label"], fontsize=16, fontweight="bold")
    legend(fig, (0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def figure_grand(subjects: pd.DataFrame, posthoc: pd.DataFrame, measure: str, path: Path) -> Optional[Path]:
    if subjects.empty:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    table = blocks(subjects, measure)
    pairs = posthoc[(posthoc["Dataset"] == ALL) & (posthoc["Measure"] == measure)] if not posthoc.empty else posthoc
    present = [DATASET_TITLES[d] for d in DATASETS if d in set(subjects["Dataset"])]
    draw_panel(ax, table, pairs, measure, f"Grand average ({', '.join(present)})")
    ax.title.set_fontsize(12)
    ax.set_ylabel(MEASURES[measure]["label"], fontsize=16, fontweight="bold")
    legend(fig, (0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.76))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def figure_constant(values: Dict[str, float], title: str, ylabel: str, path: Path) -> Optional[Path]:
    """One value per model (parameters, inference FLOPs per minute): bars on a log axis with their values."""
    values = {m: float(v) for m, v in values.items() if finite(v) and float(v) > 0}
    if not values:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    style_axes(ax, True)
    models = [m for m in MODELS if m in values]
    x = np.arange(len(models), dtype=float)
    heights = np.array([values[m] for m in models])
    low = 10 ** math.floor(math.log10(heights.min() / 3))
    ax.bar(x, heights - low, bottom=low, width=0.62, color=[COLORS[m] for m in models], zorder=2)
    for xi, value in zip(x, heights):
        ax.text(xi, value * 1.25, f"{value:,.0f}" if value >= 100 else number_text(value), ha="center",
                va="bottom", fontsize=12, fontweight="bold", zorder=4)
    ax.set_ylim(low, heights.max() * 12)
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=22)
    ax.set_ylabel(ylabel, fontsize=16, fontweight="bold")
    legend(fig, (0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.76))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


# ===========================================================================
# Main
# ===========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"{NAME}: MAE, PCC, training and inference time and parameters of the "
                                            "proposed model, the Deep Corr-Encoder and RespDiff (nothing is trained)")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--subjects", nargs="+", default=None, help="Dataset:Subject (default: every fold)")
    p.add_argument("--all-subjects", action="store_true", help="keep the MAE issue subjects")
    p.add_argument("--repeats", type=int, default=3, help="timed runs per fold (median)")
    p.add_argument("--warmup", type=int, default=1, help="untimed runs before the first fold of a model and dataset")
    p.add_argument("--remeasure", action="store_true", help="measure the inference times again")
    p.add_argument("--no-inference", action="store_true", help="only the kept inference times")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--proposed-batch", type=int, default=PROPOSED_BATCH)
    for run, root, script in sorted({(s["run"], str(s["root"]), s["script"]) for s in PROPOSED_SOURCES.values()}):
        p.add_argument(f"--root-{run}", type=Path, default=Path(root), help=f"results of {script}")
        p.add_argument(f"--script-{run}", type=Path, default=None, help=f"default: {script}")
    p.add_argument("--correncoder-root", type=Path, default=CORRENCODER_ROOT)
    p.add_argument("--correncoder-script", type=Path, default=None, help=f"default: {CORRENCODER_SCRIPT}")
    p.add_argument("--respdiff-run-root", type=Path, default=RESPDIFF_RUN_ROOT)
    p.add_argument("--respdiff-epochs", type=int, default=RESPDIFF_EPOCHS)
    p.add_argument("--respdiff-variant", choices=("respdiff_fft", "respdiff_nofft"), default=RESPDIFF_VARIANT)
    p.add_argument("--respdiff-script", type=Path, default=None, help="for the parameter count")
    p.add_argument("--scripts-dir", type=Path, default=None, help="a further folder to search the scripts in")
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--reuse-root", nargs="*", type=Path, default=list(REUSE_ROOTS),
                   help="further results folders whose kept Deep Corr-Encoder outputs and inference times are reused")
    return p.parse_args(list(sys.argv[1:] if argv is None else argv))


def write_excel(path: Path, sheets: Dict[str, pd.DataFrame]) -> Optional[Path]:
    """The workbook, built in memory: openpyxl (or xlsxwriter in memory); a workbook open in Excel: written next to it
    with the time in its name. The CSV files (written first) hold the same tables."""
    targets = [path, path.with_name(f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")]
    engines = (("openpyxl", {}), ("xlsxwriter", {"engine_kwargs": {"options": {"in_memory": True}}}))
    errors = []
    for target in targets:
        for engine, options in engines:
            try:
                with pd.ExcelWriter(target, engine=engine, **options) as writer:
                    for name, frame in sheets.items():
                        frame.to_excel(writer, sheet_name=name, index=False)
                return target
            except PermissionError as exc:
                errors.append(f"{target.name}: {exc}")
                break
            except Exception as exc:
                errors.append(f"{engine}: {type(exc).__name__}: {exc}")
    print("Excel file not written (" + "; ".join(errors) + "); the CSV files have the same tables", flush=True)
    return None


def model_rows(dataset: str, key: str, model: str, fold: dict, series, fs: float, windows_per_min: float,
               window_rows: List[dict], flops: Optional[dict]) -> dict:
    """One subject of one model: its scores, training time, inference time per minute of PPG and training FLOPs."""
    rows = score_windows(series, fs, dataset)
    for row in rows:
        window_rows.append({"Dataset": dataset, "Subject": fold["Subject"], "Model": model, **row})
    scores = subject_scores(rows)
    count, seconds = fold.get("Test_Windows"), fold.get("Inference_Seconds")
    per_min = (float(seconds) / float(count) * windows_per_min * 1000.0
               if finite(seconds) and finite(count) and float(count) > 0 else float("nan"))
    training = fold.get("Training_Seconds", float("nan"))
    per_epoch = per_fold = float("nan")
    if flops and finite(fold.get("Train_Windows")):
        per_epoch = (float(fold["Train_Windows"]) * flops["Training"]
                     + float(fold.get("Val_Windows") or 0.0) * flops["Forward"]) / 1e12
        if finite(fold.get("Epochs")):
            per_fold = per_epoch * float(fold["Epochs"])
    return {"Dataset": dataset, "Key": key, "Subject": fold["Subject"], "Model": model,
            "MAE": scores["MAE"], "PCC": scores["PCC"], "PCC_Aligned": scores["PCC_Aligned"],
            "Windows_60s": scores["Windows"],
            "Windows_Selected": scores["Windows_Selected"],
            "Windows_With_AE": scores["Windows_With_AE"],
            "Training_Time_min": float(training) / 60.0 if finite(training) else float("nan"),
            "Inference_ms_per_min": per_min, "Training_TFLOPs_per_epoch": per_epoch,
            "Training_TFLOPs_per_fold": per_fold, "Epochs_Trained": fold.get("Epochs", float("nan")),
            "Train_Windows": fold.get("Train_Windows", float("nan")),
            "Val_Windows": fold.get("Val_Windows", float("nan")), "Test_Windows": count,
            "Inference_Device": fold.get("Inference_Device", ""), "Issue_Subject": is_issue(dataset, fold["Subject"]),
            "Source": fold.get("Source", "")}


def minutes_table(windows: pd.DataFrame) -> pd.DataFrame:
    """v4: per dataset and model the 60 s windows, the selected ones and the reasons of the others."""
    if windows.empty or "Ref_Valid" not in windows:
        return pd.DataFrame()
    rows = []
    for (dataset, model), part in windows.groupby(["Dataset", "Model"], sort=False):
        valid = part["Ref_Valid"].astype(bool)
        by_subject = valid.groupby(part["Subject"]).any()
        reasons = part.loc[~valid, "Ref_Exclusion_Reason"].fillna("").astype(str).value_counts()
        rows.append({"Dataset": dataset, "Model": model, "Minutes": int(len(part)),
                     "Selected_Minutes": int(valid.sum()),
                     "Selected_Pct": float(100.0 * valid.mean()) if len(part) else float("nan"),
                     "Subjects": int(by_subject.size), "Subjects_With_Selected": int(by_subject.sum()),
                     **{f"Excluded_{k}": int(v) for k, v in reasons.items() if k}})
    return pd.DataFrame(rows).fillna(0)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    _REUSE[:] = [Path(p) for p in args.reuse_root or ()]
    chosen = parse_subjects(args.subjects)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"{NAME}: results under {out_root}; device {device_name(device)}", flush=True)
    if device.type != "cuda" and not args.no_inference:
        print("No GPU: the inference times are measured on the CPU (the stored RespDiff times are of its GPU run).",
              flush=True)
    timer = Timer(device, args.repeats, args.warmup)
    skipped: List[dict] = []
    try:
        ce, ce_script = correncoder_module(args, device)
    except Exception as exc:
        ce, ce_script = None, f"not loaded ({type(exc).__name__}: {exc})"
        print(f"Deep Corr-Encoder: {CORRENCODER_SCRIPT} {ce_script}", flush=True)
    datasets = [d for d in DATASETS if d in args.datasets and (not chosen or d in chosen)]
    params = parameters(args, datasets, ce)
    flops = model_flops(args, datasets, ce)
    subject_rows, window_rows, coverage = [], [], []
    for dataset in datasets:
        print(f"\n{dataset}", flush=True)
        try:
            _RULE[dataset] = proposed_module(args, dataset)[0]
        except FileNotFoundError as exc:
            print(f"{dataset}: the proposed code (rate estimator and minute selection) not found ({exc}); "
                  "skipped", flush=True)
            continue
        try:
            proposed = proposed_folds(args, dataset, skipped)
        except FileNotFoundError as exc:
            print(f"Proposed {dataset}: {exc}", flush=True)
            proposed = {}
        correncoder, table_note = correncoder_folds(args, dataset, skipped, ce) if ce is not None else ({}, "")
        respdiff = respdiff_folds(args, dataset, skipped)
        keys = [k for k in sorted(set(proposed) & set(correncoder) & set(respdiff),
                                  key=lambda k: (0, int(k), "") if k.isdigit() else (1, 0, k))
                if wanted(chosen, dataset, proposed[k]["Subject"])
                and (args.all_subjects or not is_issue(dataset, proposed[k]["Subject"]))]
        coverage.append({"Dataset": dataset, "Proposed_Folds": len(proposed), "Deep_CorrEncoder_Folds": len(correncoder),
                         "Deep_CorrEncoder_Table": table_note, "RespDiff_Finished_Folds": len(respdiff),
                         "Compared_Subjects": len(keys),
                         "Subjects": " ".join(proposed[k]["Subject"] for k in keys)})
        print(f"{dataset}: {len(keys)} subjects every model has", flush=True)
        if not keys:
            continue
        correncoder_outputs(args, dataset, {k: correncoder[k] for k in keys}, ce, timer, device, out_root, skipped)
        proposed_inference(args, dataset, {k: proposed[k] for k in keys}, timer, device, out_root, skipped)
        for key in keys:
            series, fs, count = proposed_series(proposed[key]["Predictions"])
            proposed[key].setdefault("Test_Windows", count)
            subject_rows.append(model_rows(dataset, key, PROPOSED, proposed[key], series, fs,
                                           PROPOSED_WINDOWS_PER_MIN, window_rows, flops.get(PROPOSED)))
            # without its outputs (no stored model or cache) the Deep Corr-Encoder keeps its times, no MAE / PCC
            series, fs = (correncoder_series(correncoder[key]["Outputs"]) if "Outputs" in correncoder[key]
                          else ([], 125.0))
            subject_rows.append(model_rows(dataset, key, CORRENCODER, correncoder[key], series, fs,
                                           CORRENCODER_WINDOWS_PER_MIN, window_rows, flops.get(CORRENCODER)))
            subject_rows.append(model_rows(dataset, key, RESPDIFF, respdiff[key],
                                           respdiff_series(respdiff[key]["Predictions"]), RESPDIFF_FS,
                                           RESPDIFF_WINDOWS_PER_MIN, window_rows, flops.get(RESPDIFF)))
    coverage_frame = pd.DataFrame(coverage)
    skipped_frame = pd.DataFrame(skipped, columns=["Dataset", "Model", "Subject", "Reason"])
    subjects = pd.DataFrame(subject_rows)
    if subjects.empty:
        coverage_frame.to_csv(out_root / "Coverage.csv", index=False, encoding="utf-8-sig")
        skipped_frame.to_csv(out_root / "Skipped.csv", index=False, encoding="utf-8-sig")
        raise SystemExit("No subject every model has (see Coverage.csv and Skipped.csv).")
    summary, friedman, posthoc = statistics(subjects)

    figures_dir = out_root / "Figures"
    figures = []
    for measure, (number_per, number_grand) in FIGURE_NUMBERS.items():
        name = MEASURES[measure]["file"]
        figures.append(figure_per_dataset(subjects, posthoc, measure,
                                          figures_dir / f"Fig{number_per}_{name}_per_dataset.png"))
        figures.append(figure_grand(subjects, posthoc, measure,
                                    figures_dir / f"Fig{number_grand}_{name}_grand_average.png"))
    figures.append(figure_constant({r.Model: r.Parameters for r in params.itertuples(index=False)}, "Parameters",
                                   "Number of parameters", figures_dir / "Fig5_Parameters.png"))
    flops_frame = flops_table(flops)
    figures.append(figure_constant({m: f["Inference"] * f["Windows_per_min"] / 1e9 for m, f in flops.items()},
                                   "Inference FLOPs per minute of PPG", "GFLOPs / min",
                                   figures_dir / "Fig8_Inference_FLOPs_per_minute.png"))

    subset = "MAE issue subjects left out" if not args.all_subjects else "every subject"
    settings = pd.DataFrame([
        ("Nothing trained", "stored outputs, recorded times and stored models"),
        ("Proposed", PROPOSED_NOTE + "; " + "; ".join(f"{d}: {s['root']} ({s['script']})"
                                                         for d, s in PROPOSED_SOURCES.items())),
        ("Deep Corr-Encoder", f"{CORRENCODER_SCRIPT} ({ce_script}); results {Path(args.correncoder_root)}"),
        ("RespDiff", f"official code, {args.respdiff_epochs}-epoch folds of {Path(args.respdiff_run_root)} "
                     f"({args.respdiff_variant}, {RESPDIFF_SAMPLING})"),
        ("MAE / PCC", "every model's output and its own reference, band-passed with the respiratory filter of the "
                      "proposed code (BIDMC, STEAM2 0.1-0.5 Hz; CapnoBase 0.05-1.0 Hz), in non-overlapping 60 s "
                      "windows; selected minutes: RRest rule of the proposed code on the reference (count-orig and "
                      "FFT rate within 2 breaths/min, >= 75% clean cycles, rate in band); rate = largest FFT peak "
                      "(fft_rr_bpm of the proposed code) within STEAM2 / BIDMC 6-30, CapnoBase 3-60 breaths/min "
                      "(CapnoBase reference with the f/2, f/3 check); AE = |output rate - reference rate|; PCC = "
                      "Pearson r; subject = mean over its selected minutes; no expert labels"),
        ("Training time", "per fold as recorded: Proposed Elapsed_Sec of m0, Deep Corr-Encoder "
                          "Elapsed_Sec_From_Subject_Start, RespDiff Training_Seconds; minutes"),
        ("Inference time", "per minute of PPG = s per window x windows per minute (6, 6, 12) x 1000; Proposed and Deep "
                           f"Corr-Encoder measured on {device_name(device)} (median of {args.repeats}), RespDiff as "
                           "recorded by its run"),
        ("FLOPs", "2 per multiply-add of the convolution, transposed convolution, linear and RNN layers (forward "
                  "hooks); training = 3 x forward per window; per epoch = training windows x training + validation "
                  "windows x forward; per fold = per epoch x epochs (Deep Corr-Encoder: epochs not recorded); "
                  "inference per minute = per window x windows per minute (RespDiff: encoders + 50 x 100 noise "
                  "network passes per segment)"),
        ("Statistics", "Friedman (subjects as blocks), two-sided Wilcoxon signed-rank, Bonferroni x 3; * p < 0.05, "
                       "** p < 0.01 (only significant pairs drawn)"),
        ("Subjects", f"per dataset the subjects every model has; {subset}; grand average: all of them pooled"),
        ("PyTorch / Python", f"{torch.__version__} / {platform.python_version()}"),
    ], columns=["Item", "Value"])
    windows = pd.DataFrame(window_rows)
    minutes = minutes_table(windows)
    subjects_out = subjects.sort_values(["Dataset", "Key", "Model"]).drop(columns=["Key"]).reset_index(drop=True)
    sheets = {"Summary": summary, "Friedman": friedman, "Posthoc": posthoc, "Subjects": subjects_out,
              "Windows": windows, "Minutes": minutes, "Parameters": params, "FLOPs": flops_frame,
              "Coverage": coverage_frame,
              "Skipped": skipped_frame}
    for name, frame in sheets.items():
        frame.to_csv(out_root / f"{name}.csv", index=False, encoding="utf-8-sig")
    path = write_excel(out_root / f"{NAME}.xlsx", {**sheets, "Settings": settings})

    print("\nCoverage:")
    for r in coverage_frame.itertuples(index=False):
        print(f"  {r.Dataset:<10} {r.Compared_Subjects:3d} subjects (Proposed {r.Proposed_Folds}, Deep Corr-Encoder "
              f"{r.Deep_CorrEncoder_Folds}, RespDiff {r.RespDiff_Finished_Folds})")
    if not minutes.empty:
        print("\nSelected minutes (RRest rule on each model's reference):")
        for r in minutes.itertuples(index=False):
            print(f"  {r.Dataset:<10} {r.Model:<18} {r.Selected_Minutes:5d} of {r.Minutes:5d} "
                  f"({r.Selected_Pct:.1f}%), {r.Subjects_With_Selected} of {r.Subjects} subjects")
    print(f"\nMean ± SD over subjects ({subset}):")
    for measure in MEASURES:
        part = summary[summary["Measure"] == measure]
        for group in [d for d in DATASETS if d in set(part["Dataset"])] + [ALL]:
            rows = part[part["Dataset"] == group]
            if rows.empty:
                continue
            texts = ", ".join(f"{r.Model} {r.Mean_SD}" for r in rows.itertuples(index=False))
            test = friedman[(friedman["Dataset"] == group) & (friedman["Measure"] == measure)]
            sig = posthoc[(posthoc["Dataset"] == group) & (posthoc["Measure"] == measure)
                          & posthoc["Significance"].isin(["*", "**"])]
            marks = "; ".join(f"{r.Model_A} vs {r.Model_B} {r.Significance}" for r in sig.itertuples(index=False))
            print(f"  {measure:<21} {group:<12} n {int(rows['Subjects'].iloc[0]):3d}: {texts}"
                  + (f" | Friedman p {test['P'].iloc[0]:.3g}" if len(test) and finite(test['P'].iloc[0]) else "")
                  + (f" | {marks}" if marks else ""))
    print("\nParameters: " + ", ".join(f"{r.Model} {r.Parameters:,.0f}" for r in params.itertuples(index=False)
                                       if finite(r.Parameters)))
    print("FLOPs (forward per window / inference per minute of PPG): " + ", ".join(
        f"{r.Model} {r.Forward_MFLOPs_per_Window:,.2f} M / {r.Inference_GFLOPs_per_Minute:,.3g} G"
        for r in flops_frame.itertuples(index=False)))
    print(f"\nFigures: {figures_dir}; tables: {path or 'the CSV files'}; {len(skipped_frame)} skipped (Skipped)",
          flush=True)


if __name__ == "__main__":
    main()

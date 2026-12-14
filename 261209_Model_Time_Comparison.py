# -*- coding: utf-8 -*-
r"""261209_Model_Time_Comparison: training time and inference (test) time of the proposed model (RRWaveNet), the Deep
Corr-Encoder and RespDiff, from the runs and stored models of the folders below - nothing is trained - compared
statistically.

  1. Training time per fold (s), as every run recorded it; training time per epoch (s); and a summary of the training
     time (Training_Time sheet): per fold, per model trained, the whole LOSOCV (sum over the folds), per epoch, epochs
     and what every recorded time covers.
  2. Inference time per window (ms) and per recording minute (s).
  3. Parameters of every model (Models sheet).
  Statistics (per dataset and over all datasets): Friedman test for model comparisons (folds as blocks); post-hoc
  Wilcoxon signed-rank tests (two-sided) between every two models with Bonferroni correction (p x number of pairs);
  significance p < 0.05 (*) and p < 0.01 (**).

Models and what is read (D:\PPG2RSP_RRWaveNet_Inspired)
  Proposed (RRWaveNet)  the final results: CapnoBase 261007_RRWaveNet_NoEvent_v1 (261007_RRWaveNet_Ensemble_NoEvent,
                        full, members m0-m2); BIDMC and STEAM2 261013_RRWavNet_STEAM_BIDMC_v1
                        (261013_RRWaveNet_Adult_SubjectVal_WD: m0 with every weight decay candidate 0.01 / 0.1 / 1, the
                        one chosen in WD_Selection, m1 and m2 with it). Every member's {Dataset}\Fold_Summaries\
                        {subject}_m{k}_summary.json: Elapsed_Sec (the member's training and its test prediction and
                        scoring, as run_member records it) and History_Epochs.
                          Proposed (ensemble)      every model the fold trained (261007: 3, 261013: 5), summed;
                                                   inference = the 3 members of the chosen weight decay, averaged
                          Proposed (single model)  m0 (261013: of the chosen weight decay); inference = m0 alone
  Deep Corr-Encoder     261106_DeepCorrencoder_PaperStyle_All (BIDMC and CapnoBase by 261106_DeepCorrencoder_PaperStyle_
                        All_v2.py, STEAM2 by the first run): Deep_Correncoder\{Dataset}. CorrEncoderNet with the 0.1-0.5
                        Hz PPG input (model 01_low; 120,209 parameters = 0.1202 M), one model per fold.
                        Metrics\LOSO_CorrEncoder_Ablation_PerSubject.csv (a dataset not finished yet: its
                        LOSO_CorrEncoder_Ablation_Running.csv, the folds finished so far; Coverage sheet):
                        Elapsed_Sec_From_Subject_Start (from the start of the fold: the validation split, the window
                        arrays, the training loop - up to 200 epochs with early stopping, at least 40 - the learning
                        curve, the test prediction and the 30 s scoring, as the run records it) and Trainable_Params.
                        The run does not record the epochs it trained: no training time per epoch for it (left out of
                        that test). Train windows: from its preprocessing cache and its validation subjects
                        (select_validation_subjects of the run).
  RespDiff              the official RespDiff code trained with 400 epochs: 261126_RespDiff_Official_AllDatasets_Epoch100
                        with EPOCHS = 400, results in 261124_RespDiff_Official_AllDatasets_v2\respdiff_fft\{Dataset}
                        (still training). Only the finished folds trained with 400 epochs: Fold_Results\
                        {subject}_ddpm50.json with Training_Key Epochs = 400 - a fold still training (or sampling) has
                        no such file yet; a fold of other epochs is left out (Skipped sheet). From it: Training_Seconds
                        (the sum of its epoch times, the whole 400 epochs also when the training was resumed),
                        Sampling_Seconds and Segments (its test: DDPM 50 steps x 100 samples per 5 s segment, batch 64).
                        Run this script again later to take in the folds RespDiff finishes meanwhile.

Inference time per window (ms): the model on every test window of the held-out subject, in the batches of its run -
the inputs moved to the device, the forward pass (RespDiff: the whole sampling loop), the outputs back to the CPU.
  Proposed           10 s windows without overlap (640 samples, 64 Hz) read by the version's own script; batch 48;
                     single model and ensemble of 3 (outputs averaged); stored models Members\m{k}\Models\
                     {subject}_best.pth
  Deep Corr-Encoder  10 s windows without overlap (1250 samples, 125 Hz; the windows that passed the run's quality
                     check) from the run's preprocessing cache (Processed_Subject_Cache), z-scored per window and
                     clipped at +-5 as in the run; the stored model Models\{subject}_01_low_best.pth; batch 32, mixed
                     precision (AMP) on the GPU, as the run tests
    Proposed and Deep Corr-Encoder are measured here: the device synchronised before and after, median of --repeats
    runs (default 3) after an untimed warm-up before the first fold of every model and dataset, each model with the
    global GPU settings of its own run (RRWaveNet: cuDNN benchmark on; 261106: cuDNN benchmark on, float32 matmul
    precision "high"; RespDiff: PyTorch's defaults of the installed version, as its code sets none).
  RespDiff           5 s segments without overlap (150 samples, 30 Hz), min-max scaled; DDPM 50 steps x 100 samples
                     averaged, batch 64. Default: the sampling time its run recorded (Sampling_Seconds / Segments; one
                     run of its test on the GPU of the run). --measure-respdiff: measured here like the others, with
                     its stored model (Models\{subject}_final.pth) on the test segments it sampled (stored with its
                     predictions, Predictions\{subject}_ddpm50.npz), --respdiff-repeats runs (default 1: a fold takes
                     many minutes), warm-up one batch; the recorded time stays next to it
                     (Recorded_Inference_Ms_per_Window). A fold measured so once is kept and used from then on.
  The measurements are kept (Inference_Times\{proposed|correncoder_261106|respdiff_official}\{Dataset}\{subject}.json)
  and reused when the script runs again (--remeasure measures again). The GPU memory other programs hold at each
  measurement is written down (GPU_Used_By_Others_GB): while RespDiff trains on the same GPU the measured times are
  slower - measure when the GPU is free, or --remeasure later.
Inference time per recording minute (s) = ms per window / 1000 x 60 / window shift (windows per minute: Proposed 6,
  Deep Corr-Encoder 6, RespDiff 12): the time to cover one minute of a recording, comparable across window lengths
  and shifts.
Training time per epoch (s) = training time of the fold / epochs trained (Proposed (ensemble): over all its models);
  not for the Deep Corr-Encoder (its run does not record the epochs it trained).
Training time summary (Training_Time sheet), per dataset and over all datasets, every model: folds; training time per
  fold (mean +- SD, median [Q1, Q3], in s and min); per model trained (the fold's time / the models it trained:
  Proposed (ensemble) 3 or 5); the whole LOSOCV of the compared folds (sum, h); per epoch; epochs trained per fold;
  training windows per fold; the ratio of the mean to that of Proposed (single model); and what the recorded time
  covers (Recorded_Time_Covers).

Folds: the subjects every model has (RespDiff: its finished 400-epoch folds), without the MAE issue subjects of the
final results (CapnoBase 0115, BIDMC 27, STEAM2 12_YJJ, 22_LMS, 26_CKK; --all-subjects keeps them).
Comparison sets: "Proposed = ensemble" (Proposed (ensemble), Deep Corr-Encoder, RespDiff) and "Proposed = single
model" (Proposed (single model), Deep Corr-Encoder, RespDiff), each with its own Friedman test and post-hoc tests.
A model without a value of a measure (e.g. no epochs recorded) is left out of that measure's tests
(Models_Left_Out); with two models left there is no Friedman test, only the Wilcoxon test of the two.
The recorded training times come from the runs made on the machine of the runs; they are compared as recorded.

Outputs (D:\PPG2RSP_RRWaveNet_Inspired\261209_Model_Time_Comparison)
  261209_Model_Time_Comparison.xlsx
    Models       every model: parameters, models per fold, epochs (configured, trained), windows, batches, sources
    Coverage     per dataset: folds of every model, folds compared
    Descriptive  per dataset (and all datasets), model and measure: folds, mean +- SD, median [Q1, Q3]
    Friedman     per comparison set, dataset and measure: models, folds, chi-square, p, significance
    Posthoc      every two models: Wilcoxon W, p, Bonferroni-corrected p, significance, medians, folds where each is
                 lower
    Training_Time  the training time summary (above)
    Folds        every compared fold and model: training time, per epoch, epochs, models, inference, windows, source
    Skipped      folds or models left out and why
    Settings
  Models.csv, Coverage.csv, Training_Time.csv, Folds.csv, Descriptive.csv, Friedman.csv, Posthoc.csv, Skipped.csv
  Inference_Times\{proposed|correncoder_261106|respdiff_official}\{Dataset}\{subject}.json   (reused)

Run: python 261209_Model_Time_Comparison.py     (Spyder: runfile(...), no options needed)
Options: --datasets, --subjects Dataset:Subject ..., --all-subjects, --repeats, --warmup, --remeasure, --no-inference
  (the kept measurements only), --measure-respdiff, --respdiff-repeats, --cpu, --gpu, --root-261007, --root-261013,
  --correncoder-root, --respdiff-run-root, --respdiff-epochs, --respdiff-variant, --script-261007, --script-261013,
  --correncoder-script, --respdiff-script, --capnobase-path, --bidmc-path, --steam2-ppg-dir, --steam2-rsp-dir,
  --output-root
"""

import argparse
import gc
import importlib.util
import itertools
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import friedmanchisquare, wilcoxon

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

NAME = "261209_Model_Time_Comparison"
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
OUTPUT_ROOT = WORKSPACE / NAME
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
ALL = "All datasets"
ISSUE_SUBJECTS = {"STEAM2": ("22_LMS", "26_CKK", "12_YJJ"), "BIDMC": ("27",), "CapnoBase": ("0115",)}
KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam2"}

ENSEMBLE, SINGLE = "Proposed (ensemble)", "Proposed (single model)"
CORRENCODER, RESPDIFF = "Deep Corr-Encoder", "RespDiff"
LABEL_ORDER = (ENSEMBLE, SINGLE, CORRENCODER, RESPDIFF)
COMPARISON_SETS = {"Proposed = ensemble": (ENSEMBLE, CORRENCODER, RESPDIFF),
                   "Proposed = single model": (SINGLE, CORRENCODER, RESPDIFF)}
MEASURES = {"Training_Seconds_per_Fold": ("Training time per fold (s)", 1),
            "Training_Seconds_per_Epoch": ("Training time per epoch (s)", 3),
            "Inference_Ms_per_Window": ("Inference time per window (ms)", 3),
            "Inference_Seconds_per_Recording_Minute": ("Inference time per recording minute (s)", 4)}
PROTOCOL = {
    ENSEMBLE: "CapnoBase 261007: m0-m2 (3 models); BIDMC / STEAM2 261013: m0 with weight decay 0.01 / 0.1 / 1, the "
              "best by validation loss, then m1, m2 (5 models); up to 240 epochs, early stopping; inference: the 3 "
              "members averaged",
    SINGLE: "m0 (261013: of the chosen weight decay); up to 240 epochs, early stopping",
    CORRENCODER: "261106_DeepCorrencoder_PaperStyle_All: CorrEncoderNet (0.1202 M), 0.1-0.5 Hz PPG input (01_low), "
                 "125 Hz, 10 s windows without overlap; up to 200 epochs, early stopping (at least 40 epochs), batch 32, "
                 "AdamW 2e-4, validation subjects, mixed precision (AMP)",
    RESPDIFF: "official RespDiff (respdiff_fft): 400 epochs, batch 128, Adam 1e-4, x0.1 at epochs 280 and 396, no "
              "validation; test: DDPM 50 steps x 100 samples per 5 s segment, batch 64",
}

# Proposed (RRWaveNet): the final results
ROOT_261007 = WORKSPACE / "261007_RRWaveNet_NoEvent_v1"
ROOT_261013 = WORKSPACE / "261013_RRWavNet_STEAM_BIDMC_v1"
SCRIPTS = {"261007": "261007_RRWaveNet_Ensemble_NoEvent.py", "261013": "261013_RRWaveNet_Adult_SubjectVal_WD.py"}
SOURCE = {"CapnoBase": "261007", "BIDMC": "261013", "STEAM2": "261013"}
VARIANT_261007 = "full"
WINDOW = "w10s_nonoverlap"
MEMBERS = (0, 1, 2)
PROPOSED_BATCH = 48  # BATCH_SIZE of 261007 / 261013
PROPOSED_WINDOW_SEC, PROPOSED_SHIFT_SEC = 10.0, 10.0

# Deep Corr-Encoder (261106_DeepCorrencoder_PaperStyle_All): {root}\Deep_Correncoder\{Dataset}
CORRENCODER_ROOT = WORKSPACE / "261106_DeepCorrencoder_PaperStyle_All"
CORRENCODER_SCRIPT = "261106_DeepCorrencoder_PaperStyle_All_v2.py"
CORRENCODER_FOLDER = "Deep_Correncoder"
CORRENCODER_FEATURES = ("low",)  # model 01_low: the 0.1-0.5 Hz PPG input
CORRENCODER_TABLES = ("LOSO_CorrEncoder_Ablation_PerSubject.csv", "LOSO_CorrEncoder_Ablation_Running.csv")
CORRENCODER_EPOCHS = 200  # EPOCHS of 261106 (when its script is not loaded)
CORRENCODER_BATCH = 32  # BATCH_SIZE of 261106 (test loader)
CORRENCODER_WINDOW_SEC, CORRENCODER_SHIFT_SEC = 10.0, 10.0  # 1250 samples at 125 Hz, without overlap
CORRENCODER_STORE = "correncoder_261106"  # Inference_Times\{CORRENCODER_STORE}

# What the recorded training time of every model covers (Training_Time sheet)
TRAINING_COVERS = {
    ENSEMBLE: "Elapsed_Sec of every model the fold trained (its training loop: epochs with validation and checkpoints; "
              "and its test prediction and scoring), summed: 261007 3 models, 261013 5 (the weight decay candidates "
              "of m0, then m1 and m2)",
    SINGLE: "Elapsed_Sec of m0 (of the chosen weight decay): its training loop and its test prediction and scoring",
    CORRENCODER: "Elapsed_Sec_From_Subject_Start: the validation split, the window arrays, the training loop (up to 200 "
                 "epochs, early stopping), the learning curve, the test prediction and the 30 s scoring",
    RESPDIFF: "Training_Seconds: the sum of its 400 epoch times (not the checkpoint saving every 25 epochs, not the "
              "test sampling)",
}

# RespDiff (official code, the run with 400 epochs)
RESPDIFF_RUN_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2"
RESPDIFF_SCRIPTS = ("261126_RespDiff_Official_AllDatasets_Epoch100.py", "261124_RespDiff_Official_AllDatasets.py")
RESPDIFF_VARIANT = "respdiff_fft"
RESPDIFF_EPOCHS = 400
RESPDIFF_SAMPLING = "ddpm50"
RESPDIFF_WINDOW_SEC = 5.0  # 5 s segments without overlap
RESPDIFF_BATCH = 64
RESPDIFF_STORE = "respdiff_official"  # Inference_Times\respdiff_official (--measure-respdiff)

# PyTorch's defaults: TF32 matrix products on up to PyTorch 1.11 (the runs: 1.10.2), off from 1.12
MATMUL_TF32_DEFAULT = tuple(int(x) for x in re.findall(r"\d+", torch.__version__)[:2]) < (1, 12)
# Global GPU settings of each model's own run (set before it is timed)
BACKENDS = {
    "proposed": {"benchmark": True, "matmul_tf32": MATMUL_TF32_DEFAULT, "cudnn_tf32": True, "precision": "highest"},
    "correncoder": {"benchmark": True, "matmul_tf32": True, "cudnn_tf32": True,
                    "precision": "high"},  # 261106: cuDNN benchmark, float32 matmul precision "high"
    "respdiff": {"benchmark": False, "matmul_tf32": MATMUL_TF32_DEFAULT, "cudnn_tf32": True,
                 "precision": "highest"},  # official code: PyTorch's defaults
}

_MODULES: Dict[str, object] = {}


# ===========================================================================
# Helpers
# ===========================================================================

def same_subject(a: object, b: object) -> bool:
    a, b = str(a).strip(), str(b).strip()
    return a == b or (a.isdigit() and b.isdigit() and int(a) == int(b))


def is_issue(dataset: str, subject: object) -> bool:
    return any(same_subject(subject, s) for s in ISSUE_SUBJECTS[dataset])


def subject_key(subject: object) -> str:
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


def load_script(path: Path):
    key = str(path)
    if key not in _MODULES:
        name = "time_comparison_src_" + re.sub(r"\W", "_", path.stem)
        spec = importlib.util.spec_from_file_location(name, key)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[key] = module
    return _MODULES[key]


def find_script(names: Sequence[str], given: Optional[Path], extra: Sequence[Path] = ()) -> Path:
    candidates: List[Path] = [Path(given)] if given else []
    folders = [HERE, HERE.parent, Path.cwd(), WORKSPACE] + [Path(p) for p in extra]
    if WORKSPACE.is_dir():
        folders += sorted(p for p in WORKSPACE.iterdir() if p.is_dir())
    candidates += [f / name for name in names for f in folders]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"{' / '.join(names)} not found ({HERE}, {Path.cwd()}, {WORKSPACE} and its folders); give "
                            "it with the --script option")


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
    torch.backends.cudnn.allow_tf32 = settings["cudnn_tf32"]
    try:
        torch.set_float32_matmul_precision(settings["precision"])
    except Exception:
        pass


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda:{device.index if device.index is not None else 0} {torch.cuda.get_device_name(device)}"
    return f"cpu ({platform.processor() or platform.machine()}, {torch.get_num_threads()} threads)"


def gpu_used_by_others(device: torch.device) -> float:
    """GPU memory (GB) held by other programs (e.g. a training on the same GPU)."""
    if device.type != "cuda":
        return float("nan")
    try:
        free, total = torch.cuda.mem_get_info(device)
        return float(max(0.0, (total - free) - torch.cuda.memory_reserved(device)) / 1024 ** 3)
    except Exception:
        return float("nan")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def batched(inputs: torch.Tensor, batch: int):
    for start in range(0, len(inputs), int(batch)):
        yield inputs[start:start + int(batch)]


# The timed inference of every model: a function of no arguments (timed by Timer) made from the values it uses.

def proposed_runner(members: Sequence[nn.Module], inputs: torch.Tensor, batch: int,
                    device: torch.device) -> Callable[[], None]:
    """Proposed: the members on every test window in batches, their outputs averaged (one member = single model)."""
    def run() -> None:
        with torch.no_grad():
            for x in batched(inputs, batch):
                x = x.to(device)
                torch.stack([m(x) for m in members]).mean(dim=0).cpu()
    return run


def correncoder_runner(ce, model: nn.Module, inputs: torch.Tensor, batch: int,
                       device: torch.device) -> Callable[[], None]:
    """Deep Corr-Encoder: the test prediction of train_one_model of 261106 - batches of 32, AMP on the GPU."""
    def run() -> None:
        with torch.no_grad():
            for x in batched(inputs, batch):
                with ce.autocast_context():
                    pred = model(x.to(device))
                pred.squeeze(1).float().cpu()
    return run


def respdiff_runner(rd, model: nn.Module, inputs: torch.Tensor, batch: int, n_samples: int, micro: int, seed: int,
                    device: torch.device) -> Callable[[], None]:
    """RespDiff: test_fold of the official code - batches of 64 in order, DDPM sampling, the samples averaged."""
    def run() -> None:
        rd.set_seed(seed)
        with torch.no_grad():
            for x in batched(inputs, batch):
                model.sample(x.to(device), RESPDIFF_SAMPLING, n_samples, micro)[:, :, 0, :].mean(dim=1).numpy()
    return run


def respdiff_warm(model: nn.Module, inputs: torch.Tensor, batch: int, n_samples: int, micro: int,
                  device: torch.device) -> Callable[[], None]:
    """RespDiff warm-up: one batch."""
    def warm() -> None:
        with torch.no_grad():
            model.sample(inputs[:batch].to(device), RESPDIFF_SAMPLING, n_samples, micro)
    return warm


class Timer:
    """An untimed warm-up before the first fold of every model and dataset, then --repeats timed runs (median)."""

    def __init__(self, device: torch.device, repeats: int, warmup: int):
        self.device, self.repeats, self.warmup = device, repeats, warmup
        self.warmed: set = set()

    def __call__(self, key: Tuple[str, str], run: Callable[[], None], warm: Optional[Callable[[], None]] = None,
                 repeats: Optional[int] = None) -> Tuple[float, List[float]]:
        if key not in self.warmed:
            for _ in range(max(0, int(self.warmup))):
                (warm or run)()
            sync(self.device)
            self.warmed.add(key)
        seconds = []
        for _ in range(max(1, int(self.repeats if repeats is None else repeats))):
            sync(self.device)
            started = time.perf_counter()
            run()
            sync(self.device)
            seconds.append(time.perf_counter() - started)
        return float(np.median(seconds)), seconds


# ===========================================================================
# Proposed (RRWaveNet)
# ===========================================================================

def proposed_module(args, dataset: str):
    source = SOURCE[dataset]
    script = find_script([SCRIPTS[source]], args.script_261007 if source == "261007" else args.script_261013,
                         [args.root_261007 if source == "261007" else args.root_261013])
    mod = load_script(script)
    for key, field, value in (("capnobase", "data_path", args.capnobase_path), ("bidmc", "data_path", args.bidmc_path),
                              ("steam2", "ppg_dir", args.steam2_ppg_dir), ("steam2", "rsp_dir", args.steam2_rsp_dir)):
        if value:
            mod.DATASET_CONFIGS[key][field] = str(value)
    spec = next(s for s in mod.WINDOW_SPECS if s.name == WINDOW)
    return mod, spec, script


def proposed_training(args, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    """Every fold of the final results with all its members: the members' recorded times and epochs."""
    source = SOURCE[dataset]
    root = Path(args.root_261007 if source == "261007" else args.root_261013)
    mod, spec, script = proposed_module(args, dataset)
    key = KEYS[dataset]
    if source == "261007":
        summaries = mod.condition_root(root, VARIANT_261007, spec, key) / "Fold_Summaries"
        subjects = sorted(p.name[: -len("_m0_summary.json")] for p in summaries.glob("*_m0_summary.json"))
    else:
        selections = mod.selection_path(root, spec, key, "x").parent
        subjects = sorted(p.name[: -len("_selection.json")] for p in selections.glob("*_selection.json"))
    folds = {}
    for tag in subjects:
        if source == "261007":
            chosen, candidates = VARIANT_261007, [VARIANT_261007]
        else:
            selection = read_json(mod.selection_path(root, spec, key, tag)) or {}
            chosen = selection.get("Selected_Variant")
            candidates = [row.get("Variant") for row in selection.get("Candidates", [])]
            if not chosen or not candidates:
                skipped.append({"Dataset": dataset, "Model": "Proposed", "Subject": tag,
                                "Reason": "no weight decay selection"})
                continue
        members = [(variant, 0) for variant in candidates if variant != chosen] + [(chosen, m) for m in MEMBERS]
        rows, missing = [], []
        for variant, member in members:
            path = mod.member_paths(mod.condition_root(root, variant, spec, key), tag, member)[0]
            summary = read_json(path)
            if not summary or not finite(summary.get("Elapsed_Sec")):
                missing.append(f"{variant} m{member}")
                continue
            rows.append({"Variant": variant, "Member": member, "Seconds": float(summary["Elapsed_Sec"]),
                         "Epochs": int(summary.get("History_Epochs", 0)), "Max_Epochs": summary.get("Max_Epochs"),
                         "Train_Windows": summary.get("Train_Windows"), "Parameters": summary.get("N_Params")})
        if missing:
            skipped.append({"Dataset": dataset, "Model": "Proposed", "Subject": tag,
                            "Reason": f"member summary without Elapsed_Sec: {', '.join(missing)}"})
            continue
        single = next(r for r in rows if r["Variant"] == chosen and r["Member"] == 0)
        folds[subject_key(tag)] = {
            "Subject": tag, "Chosen_Variant": chosen, "Members": rows,
            "Training_Seconds_Ensemble": float(sum(r["Seconds"] for r in rows)),
            "Training_Seconds_Single": float(single["Seconds"]),
            "Epochs_Ensemble": int(sum(r["Epochs"] for r in rows)), "Epochs_Single": int(single["Epochs"]),
            "Models_Trained_Ensemble": len(rows), "Epochs_Configured": single["Max_Epochs"],
            "Train_Windows": single["Train_Windows"], "Code": f"{script.name} ({source})",
            "Source": str(root)}
    print(f"Proposed {dataset}: {len(folds)} folds with every member's recorded time ({root})", flush=True)
    return folds


def proposed_inference(args, dataset: str, folds: Dict[str, dict], timer: Timer, device: torch.device,
                       out_root: Path, skipped: List[dict]) -> None:
    """Inference per window with the stored members (measured here; kept and reused)."""
    todo = {}
    for key, fold in folds.items():
        path = out_root / "Inference_Times" / "proposed" / dataset / f"{safe_name(fold['Subject'])}.json"
        stored = None if args.remeasure else read_json(path)
        if stored:
            fold.update(stored)
        elif not args.no_inference:
            todo[key] = path
    if not todo:
        return
    source = SOURCE[dataset]
    root = Path(args.root_261007 if source == "261007" else args.root_261013)
    mod, spec, _ = proposed_module(args, dataset)
    build = (mod.VARIANTS[VARIANT_261007] if source == "261007" else next(iter(mod.VARIANTS.values()))).options.build
    print(f"Proposed {dataset}: reading the test windows to time {len(todo)} folds", flush=True)
    data = mod.load_dataset(KEYS[dataset], spec)
    models = [build().to(device).eval() for _ in MEMBERS]
    parameters = count_parameters(models[0])
    for key, path in todo.items():
        fold = folds[key]
        subject = next((s for s in data if subject_key(s) == key), None)
        if subject is None:
            skipped.append({"Dataset": dataset, "Model": "Proposed", "Subject": fold["Subject"],
                            "Reason": "no test windows read"})
            continue
        condition = mod.condition_root(root, fold["Chosen_Variant"], spec, KEYS[dataset])
        try:
            for model, member in zip(models, MEMBERS):
                checkpoint = condition / "Members" / f"m{member}" / "Models" / f"{mod.safe_tag(subject)}_best.pth"
                model.load_state_dict(torch.load(checkpoint, map_location=device))
                model.eval()
        except (OSError, RuntimeError) as exc:
            skipped.append({"Dataset": dataset, "Model": "Proposed", "Subject": fold["Subject"],
                            "Reason": f"stored model not loaded ({exc})"})
            continue
        test = mod.SubjectWindowDataset(data, [subject], "test", False)
        inputs = torch.stack([test[i][0] for i in range(len(test))]).float()
        set_backend("proposed")
        others = gpu_used_by_others(device)
        single, single_runs = timer((SINGLE, dataset),
                                    proposed_runner(models[:1], inputs, args.proposed_batch, device))
        ensemble, ensemble_runs = timer((ENSEMBLE, dataset),
                                        proposed_runner(models, inputs, args.proposed_batch, device))
        record = {"Test_Windows": int(len(inputs)), "Inference_Seconds_Single": single,
                  "Inference_Seconds_Ensemble": ensemble, "Inference_Runs_Single": single_runs,
                  "Inference_Runs_Ensemble": ensemble_runs, "Parameters_Single": parameters,
                  "Parameters_Ensemble": parameters * len(models), "Inference_Batch": int(args.proposed_batch),
                  "Inference_Device": device_name(device), "GPU_Used_By_Others_GB": others,
                  "Measured": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_json(path, record)
        fold.update(record)
        print(f"  Proposed {dataset} {subject}: {len(inputs)} windows, single {single / len(inputs) * 1000:.3f} ms, "
              f"ensemble {ensemble / len(inputs) * 1000:.3f} ms per window"
              + (f" (GPU memory of other programs {others:.1f} GB)" if finite(others) and others > 0.5 else ""),
              flush=True)
        del inputs, test
    del data, models
    release(device)


# ===========================================================================
# Deep Corr-Encoder (261106_DeepCorrencoder_PaperStyle_All, CorrEncoderNet 01_low)
# ===========================================================================

def correncoder_module(args, device: torch.device):
    """The 261106 v2 script (its model, preprocessing cache names, normalisation and validation subjects), the copy in
    its results folder first, set to the device used here (its module-level device is cuda:0 when there is a GPU)."""
    in_run = Path(args.correncoder_root) / CORRENCODER_SCRIPT
    script = find_script([CORRENCODER_SCRIPT], args.correncoder_script or (in_run if in_run.is_file() else None),
                         [args.correncoder_root])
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


def correncoder_cache_files(ce, root: Path, dataset: str, subject: str) -> List[Path]:
    """The run's preprocessing cache of a subject (STEAM2: one file per session piece, stacked by the run)."""
    cache, key = root / "Processed_Subject_Cache", KEYS[dataset]
    if dataset == "STEAM2":
        return sorted(cache.glob(f"{ce.safe_tag(key)}_{ce.safe_tag(subject)}__*_processed.npz"))
    single = Path(ce.get_cache_path(str(cache), key, subject))
    return [single] if single.is_file() else []


def correncoder_windows(files: Sequence[Path]) -> np.ndarray:
    """The 0.1-0.5 Hz PPG windows of the cache files (as the run reads them)."""
    parts = []
    for path in files:
        with np.load(path, allow_pickle=False) as cached:
            parts.append(np.asarray(cached["low"], dtype=np.float32))
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 0), np.float32)


def correncoder_training(args, dataset: str, skipped: List[dict], ce) -> Tuple[Dict[str, dict], str]:
    """Every fold of the run's per-subject table (a dataset not finished: its running table): its recorded time from
    the start of the fold. Also which table was read."""
    root = correncoder_root(args, dataset)
    table = next((root / "Metrics" / name for name in CORRENCODER_TABLES if (root / "Metrics" / name).is_file()), None)
    if table is None:
        print(f"Deep Corr-Encoder {dataset}: no per-subject table in {root / 'Metrics'}", flush=True)
        return {}, "no table"
    frame = pd.read_csv(table, dtype={"Subject": str})
    if "Features" in frame.columns:
        frame = frame[frame["Features"].astype(str) == "+".join(CORRENCODER_FEATURES)]
    frame = frame.drop_duplicates("Subject", keep="last")
    final = table.name == CORRENCODER_TABLES[0]
    subjects = sorted(frame["Subject"].astype(str))
    # training windows of every fold: the cache of every subject and the run's validation subjects (final table only:
    # every subject of the dataset is in it)
    counts: Dict[str, int] = {}
    if ce is not None and final:
        for subject in subjects:
            files = correncoder_cache_files(ce, root, dataset, subject)
            if files:
                counts[subject] = int(len(correncoder_windows(files)))
    epochs_configured = int(getattr(ce, "EPOCHS", CORRENCODER_EPOCHS)) if ce is not None else CORRENCODER_EPOCHS
    parameters = float(count_parameters(ce.build_model_from_config(correncoder_config(ce))[0])) if ce is not None \
        else float("nan")
    folds = {}
    for row in frame.itertuples(index=False):
        subject = str(row.Subject)
        seconds = getattr(row, "Elapsed_Sec_From_Subject_Start", float("nan"))
        if not finite(seconds):
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
                            "Reason": f"no Elapsed_Sec_From_Subject_Start in {table.name}"})
            continue
        train_windows = float("nan")
        if subjects and len(counts) == len(subjects):
            train, _ = ce.select_validation_subjects(subjects, subject)
            train_windows = int(sum(counts[s] for s in train))
        recorded = float(getattr(row, "Trainable_Params", float("nan")))
        folds[subject_key(subject)] = {"Subject": subject, "Training_Seconds": float(seconds),
                                       "Epochs": float("nan"), "Epochs_Configured": epochs_configured,
                                       "Train_Windows": train_windows,
                                       "Parameters": recorded if finite(recorded) else parameters,
                                       "Source": str(root)}
    note = (f"{table.name} (final)" if final else f"{table.name} (the dataset has not finished: the folds done so far)")
    print(f"Deep Corr-Encoder {dataset}: {len(folds)} folds with a recorded time ({table})"
          + ("" if final else " - the dataset has not finished (running table)"), flush=True)
    return folds, note


def correncoder_inference(args, dataset: str, folds: Dict[str, dict], timer: Timer, device: torch.device,
                          out_root: Path, skipped: List[dict], ce) -> None:
    """Inference per window with the stored models (measured here; kept and reused): every 10 s test window of the
    held-out subject from the run's preprocessing cache, z-scored (clipped at +-5), in batches of 32 with AMP on the
    GPU (the test prediction of train_one_model)."""
    todo = {}
    for key, fold in folds.items():
        path = out_root / "Inference_Times" / CORRENCODER_STORE / dataset / f"{safe_name(fold['Subject'])}.json"
        stored = None if args.remeasure else read_json(path)
        if stored:
            fold.update(stored)
        elif not args.no_inference:
            todo[key] = path
    if not todo:
        return
    if ce is None:
        for key in todo:
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": folds[key]["Subject"],
                            "Reason": f"{CORRENCODER_SCRIPT} not loaded: no inference measured"})
        return
    config = correncoder_config(ce)
    model = ce.build_model_from_config(config)[0].to(device).eval()
    parameters = count_parameters(model)
    root = correncoder_root(args, dataset)
    batch = int(ce.BATCH_SIZE)
    for key, path in todo.items():
        fold = folds[key]
        subject = fold["Subject"]
        checkpoint = root / "Models" / f"{ce.safe_tag(subject)}_{config['name']}_best.pth"
        files = correncoder_cache_files(ce, root, dataset, subject)
        if not checkpoint.is_file() or not files:
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
                            "Reason": f"no stored model ({checkpoint.name})" if not checkpoint.is_file() else
                            "no preprocessing cache (Processed_Subject_Cache) for the test windows"})
            continue
        # build_split_arrays of the run: the windows z-scored one by one, clipped at +-INPUT_CLIP_VALUE
        inputs = ce.to_channel_tensor(ce.instance_zscore_normalize(correncoder_windows(files),
                                                                   clip_value=ce.INPUT_CLIP_VALUE))
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        set_backend("correncoder")
        others = gpu_used_by_others(device)
        seconds, runs = timer((CORRENCODER, dataset), correncoder_runner(ce, model, inputs, batch, device))
        count = int(len(inputs))
        record = {"Test_Windows": count, "Inference_Seconds": seconds, "Inference_Runs": runs,
                  "Parameters": parameters, "Inference_Batch": batch, "Window_Sec": float(ce.WIN_SEC),
                  "Window_Shift_Sec": float(ce.STRIDE_SEC), "Mixed_Precision": bool(ce.AMP_ENABLED),
                  "Inference_Device": device_name(device), "GPU_Used_By_Others_GB": others,
                  "Measured": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_json(path, record)
        fold.update(record)
        print(f"  Deep Corr-Encoder {dataset} {subject}: {count} windows, {seconds / count * 1000:.3f} ms per window"
              + (f" (GPU memory of other programs {others:.1f} GB)" if finite(others) and others > 0.5 else ""),
              flush=True)
    del model
    release(device)


# ===========================================================================
# RespDiff (official code, the 400-epoch run): finished folds only
# ===========================================================================

def respdiff_folds(args, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    root = Path(args.respdiff_run_root) / args.respdiff_variant / dataset / "Fold_Results"
    folds, other_epochs = {}, 0
    for path in sorted(root.glob(f"*_{RESPDIFF_SAMPLING}.json")):
        summary = read_json(path) or {}
        subject = str(summary.get("Subject", path.name[: -len(f"_{RESPDIFF_SAMPLING}.json")]))
        key = summary.get("Training_Key") or {}
        if int(key.get("Epochs", -1)) != int(args.respdiff_epochs):
            other_epochs += 1
            skipped.append({"Dataset": dataset, "Model": "RespDiff", "Subject": subject,
                            "Reason": f"trained with {key.get('Epochs')} epochs, not {args.respdiff_epochs}"})
            continue
        if not all(finite(summary.get(k)) for k in ("Training_Seconds", "Sampling_Seconds", "Segments")):
            skipped.append({"Dataset": dataset, "Model": "RespDiff", "Subject": subject,
                            "Reason": "no Training_Seconds / Sampling_Seconds / Segments"})
            continue
        folds[subject_key(subject)] = {
            "Subject": subject, "Training_Seconds": float(summary["Training_Seconds"]),
            "Epochs": int(key["Epochs"]), "Epochs_Configured": int(key["Epochs"]),
            "Train_Windows": key.get("Train_Segments"), "Test_Windows": int(summary["Segments"]),
            "Recorded_Sampling_Seconds": float(summary["Sampling_Seconds"]), "N_Samples": summary.get("N_Samples"),
            "Sample_Micro_Batch": summary.get("Sample_Micro_Batch"),
            "Window_Sec": RESPDIFF_WINDOW_SEC, "Window_Shift_Sec": RESPDIFF_WINDOW_SEC,
            "Inference_Batch": RESPDIFF_BATCH, "Source": str(root.parent)}
    print(f"RespDiff {dataset}: {len(folds)} finished {args.respdiff_epochs}-epoch folds ({root})"
          + (f"; {other_epochs} of other epochs left out" if other_epochs else ""), flush=True)
    return folds


def respdiff_parameters(args) -> Tuple[float, str]:
    """Parameters of RespDiff: the model of the official script; when the script is not found or not loaded, the
    values of a stored final model without its one buffer (alpha_torch, 50 values)."""
    try:
        script = find_script(RESPDIFF_SCRIPTS, args.respdiff_script, [args.respdiff_run_root])
        rd = load_script(script)
        return float(count_parameters(rd.DiffusionPipeline(rd.VARIANTS[args.respdiff_variant],
                                                           torch.device("cpu")))), f"counted from {script.name}"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    root = Path(args.respdiff_run_root) / args.respdiff_variant
    for path in sorted(root.glob("*/Models/*_final.pth")):
        count = state_parameters(path, buffers=("alpha_torch",))
        if finite(count):
            print(f"RespDiff parameters: the official script was not loaded ({reason}); counted from the stored model "
                  f"{path}", flush=True)
            return count, f"counted from the stored model {path.name} (script not loaded: {reason})"
    print(f"RespDiff parameters not counted: the official script was not loaded ({reason}) and no stored model was "
          f"read under {root}", flush=True)
    return float("nan"), f"not counted ({reason})"


def respdiff_inference(args, dataset: str, folds: Dict[str, dict], timer: Timer, device: torch.device,
                       out_root: Path, skipped: List[dict]) -> None:
    """--measure-respdiff: the stored final model of every fold on the test segments its run sampled, timed here
    (kept and reused). Without it the sampling time its run recorded is used."""
    todo = {}
    for key, fold in folds.items():
        path = out_root / "Inference_Times" / RESPDIFF_STORE / dataset / f"{safe_name(fold['Subject'])}.json"
        stored = None if args.remeasure else read_json(path)
        if stored:
            fold.update(stored)
        elif args.measure_respdiff and not args.no_inference:
            todo[key] = path
    if not todo:
        return
    try:
        script = find_script(RESPDIFF_SCRIPTS, args.respdiff_script, [args.respdiff_run_root])
    except FileNotFoundError as exc:
        for key in todo:
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": folds[key]["Subject"],
                            "Reason": f"not measured ({exc}); the recorded sampling time is used"})
        return
    rd = load_script(script)
    variant = rd.VARIANTS[args.respdiff_variant]
    model = rd.DiffusionPipeline(variant, device).to(device)
    root = Path(args.respdiff_run_root) / args.respdiff_variant / dataset
    for key, path in todo.items():
        fold = folds[key]
        subject = fold["Subject"]
        checkpoint = root / "Models" / f"{subject}_final.pth"
        stored = root / "Predictions" / f"{subject}_{RESPDIFF_SAMPLING}.npz"
        if not checkpoint.is_file() or not stored.is_file():
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": (f"no stored model ({checkpoint.name})" if not checkpoint.is_file() else
                                       f"no stored test segments ({stored.name})")
                            + "; the recorded sampling time is used"})
            continue
        with np.load(stored, allow_pickle=False) as data:  # recording{k}_ppg: the scaled PPG segments, joined
            names = sorted((k for k in data.files if re.fullmatch(r"recording\d+_ppg", k)),
                           key=lambda k: int(re.findall(r"\d+", k)[0]))
            segments = [data[k].astype(np.float32).reshape(-1, int(rd.SEGMENT_LEN)) for k in names]
        inputs = torch.from_numpy(np.concatenate(segments, axis=0))[:, None, :]  # SegmentDataset items: (1, 150)
        if len(inputs) != int(fold["Test_Windows"]):
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"{len(inputs)} stored segments, not the {fold['Test_Windows']} of its run; the "
                                      "recorded sampling time is used"})
            continue
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        n_samples = int(fold.get("N_Samples") or rd.N_SAMPLES)
        micro = int(fold.get("Sample_Micro_Batch") or rd.SAMPLE_MICRO_BATCH)
        batch = int(rd.TEST_BATCH)
        seed = rd.stable_seed("261124-respdiff-sample", variant.name, KEYS[dataset], subject, RESPDIFF_SAMPLING)
        set_backend("respdiff")
        others = gpu_used_by_others(device)
        seconds, runs = timer((RESPDIFF, dataset),
                              respdiff_runner(rd, model, inputs, batch, n_samples, micro, seed, device),
                              warm=respdiff_warm(model, inputs, batch, n_samples, micro, device),
                              repeats=args.respdiff_repeats)
        record = {"Inference_Seconds": seconds, "Inference_Runs": runs, "Measured_Windows": int(len(inputs)),
                  "Inference_Device": device_name(device), "GPU_Used_By_Others_GB": others,
                  "Measured": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_json(path, record)
        fold.update(record)
        print(f"  RespDiff {dataset} {subject}: {len(inputs)} segments, {seconds / len(inputs) * 1000:.1f} ms per "
              f"window (its run: {fold['Recorded_Sampling_Seconds'] / len(inputs) * 1000:.1f} ms)"
              + (f" (GPU memory of other programs {others:.1f} GB)" if finite(others) and others > 0.5 else ""),
              flush=True)
        del inputs, segments
    del model
    release(device)


# ===========================================================================
# Tables and statistics
# ===========================================================================

def fold_rows(dataset: str, key: str, proposed: dict, correncoder: dict, respdiff: dict,
              respdiff_parameters_count: float) -> List[dict]:
    rows = []
    for label, suffix in ((ENSEMBLE, "Ensemble"), (SINGLE, "Single")):
        rows.append({"Model": label, "Subject": proposed["Subject"],
                     "Training_Seconds_per_Fold": proposed[f"Training_Seconds_{suffix}"],
                     "Epochs_Trained": proposed[f"Epochs_{suffix}"],
                     "Models_Trained": proposed["Models_Trained_Ensemble"] if suffix == "Ensemble" else 1,
                     "Epochs_Configured": proposed["Epochs_Configured"], "Train_Windows": proposed["Train_Windows"],
                     "Test_Windows": proposed.get("Test_Windows"),
                     "Inference_Seconds_Fold": proposed.get(f"Inference_Seconds_{suffix}", float("nan")),
                     "Parameters": proposed.get(f"Parameters_{suffix}", float("nan")),
                     "Window_Sec": PROPOSED_WINDOW_SEC, "Window_Shift_Sec": PROPOSED_SHIFT_SEC,
                     "Inference_Batch": proposed.get("Inference_Batch", PROPOSED_BATCH),
                     "Inference_Source": "measured here" if "Test_Windows" in proposed else "",
                     "GPU_Used_By_Others_GB": proposed.get("GPU_Used_By_Others_GB", float("nan")),
                     "Source": proposed["Source"]})
    rows.append({"Model": CORRENCODER, "Subject": correncoder["Subject"],
                 "Training_Seconds_per_Fold": correncoder["Training_Seconds"], "Epochs_Trained": correncoder["Epochs"],
                 "Models_Trained": 1, "Epochs_Configured": correncoder["Epochs_Configured"],
                 "Train_Windows": correncoder["Train_Windows"], "Test_Windows": correncoder.get("Test_Windows"),
                 "Inference_Seconds_Fold": correncoder.get("Inference_Seconds", float("nan")),
                 "Parameters": correncoder.get("Parameters", float("nan")),
                 "Window_Sec": correncoder.get("Window_Sec", CORRENCODER_WINDOW_SEC),
                 "Window_Shift_Sec": correncoder.get("Window_Shift_Sec", CORRENCODER_SHIFT_SEC),
                 "Inference_Batch": correncoder.get("Inference_Batch", CORRENCODER_BATCH),
                 "Inference_Source": "measured here" if "Test_Windows" in correncoder else "",
                 "GPU_Used_By_Others_GB": correncoder.get("GPU_Used_By_Others_GB", float("nan")),
                 "Source": correncoder["Source"]})
    rows.append({"Model": RESPDIFF, "Subject": respdiff["Subject"],
                 "Training_Seconds_per_Fold": respdiff["Training_Seconds"], "Epochs_Trained": respdiff["Epochs"],
                 "Models_Trained": 1, "Epochs_Configured": respdiff["Epochs_Configured"],
                 "Train_Windows": respdiff["Train_Windows"], "Test_Windows": respdiff["Test_Windows"],
                 "Inference_Seconds_Fold": respdiff.get("Inference_Seconds", respdiff["Recorded_Sampling_Seconds"]),
                 "Parameters": respdiff_parameters_count,
                 "Window_Sec": respdiff["Window_Sec"], "Window_Shift_Sec": respdiff["Window_Shift_Sec"],
                 "Inference_Batch": respdiff["Inference_Batch"],
                 "Inference_Source": ("measured here" if "Inference_Seconds" in respdiff else
                                      "recorded by its run (Sampling_Seconds)"),
                 "Recorded_Inference_Ms_per_Window": (respdiff["Recorded_Sampling_Seconds"]
                                                      / int(respdiff["Test_Windows"]) * 1000.0),
                 "GPU_Used_By_Others_GB": respdiff.get("GPU_Used_By_Others_GB", float("nan")),
                 "Source": respdiff["Source"]})
    for row in rows:
        row.setdefault("Recorded_Inference_Ms_per_Window", float("nan"))
        row.update({"Dataset": dataset, "Fold": key, "Issue_Subject": is_issue(dataset, row["Subject"])})
        epochs = row["Epochs_Trained"]
        row["Training_Seconds_per_Epoch"] = (row["Training_Seconds_per_Fold"] / int(epochs)
                                             if finite(epochs) and int(epochs) > 0 else float("nan"))
        windows = row["Test_Windows"]
        if finite(windows) and int(windows) > 0 and finite(row["Inference_Seconds_Fold"]):
            row["Inference_Ms_per_Window"] = row["Inference_Seconds_Fold"] / int(windows) * 1000.0
        else:
            row["Inference_Ms_per_Window"] = float("nan")
        row["Inference_Seconds_per_Recording_Minute"] = (row["Inference_Ms_per_Window"] / 1000.0 * 60.0
                                                         / float(row["Window_Shift_Sec"]))
    return rows


def significance(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def describe(values: pd.Series, digits: int) -> dict:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return {}
    sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
    q1, median, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
    text = f"{v.mean():.{digits}f} ± {sd:.{digits}f}" if len(v) > 1 else f"{v.mean():.{digits}f}"
    return {"N_Folds": int(len(v)), "Mean": float(v.mean()), "SD": sd, "Median": median, "Q1": q1, "Q3": q3,
            "Mean_SD": text, "Median_IQR": f"{median:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"}


def groups(folds: pd.DataFrame) -> List[Tuple[str, pd.DataFrame]]:
    present = [d for d in DATASETS if d in set(folds["Dataset"])]
    out = [(d, folds[folds["Dataset"] == d]) for d in present]
    if len(present) > 1:
        out.append((ALL, folds))
    return out


def models_table(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in LABEL_ORDER:
        part = folds[folds["Model"] == label]
        if part.empty:
            continue
        parameters = pd.to_numeric(part["Parameters"], errors="coerce").dropna()
        rows.append({"Model": label, "Parameters": int(parameters.iloc[0]) if len(parameters) else "",
                     "Models_Trained_per_Fold": " / ".join(str(int(v)) for v in sorted(part["Models_Trained"].unique())),
                     "Epochs_Configured_per_Model": " / ".join(
                         str(int(v)) for v in sorted(pd.to_numeric(part["Epochs_Configured"], errors="coerce")
                                                     .dropna().unique())),
                     "Epochs_Trained_per_Fold": describe(part["Epochs_Trained"], 1).get("Mean_SD", "not recorded"),
                     "Train_Windows_per_Fold": describe(part["Train_Windows"], 0).get("Mean_SD", ""),
                     "Test_Windows_per_Fold": describe(part["Test_Windows"], 0).get("Mean_SD", ""),
                     "Window_Sec": float(part["Window_Sec"].iloc[0]),
                     "Window_Shift_Sec": float(part["Window_Shift_Sec"].iloc[0]),
                     "Inference_Batch": int(part["Inference_Batch"].iloc[0]), "Folds": int(len(part)),
                     "Training_Time_Source": " / ".join(sorted(part["Source"].astype(str).unique())),
                     "Inference_Source": " / ".join(sorted(part["Inference_Source"].astype(str).unique())),
                     "Protocol": PROTOCOL[label]})
    return pd.DataFrame(rows)


def descriptive_table(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, frame in groups(folds):
        for measure, (title, digits) in MEASURES.items():
            for label in LABEL_ORDER:
                part = frame[frame["Model"] == label]
                stats = describe(part[measure], digits) if not part.empty else {}
                if stats:
                    rows.append({"Dataset": group, "Measure": title, "Model": label, **stats})
    return pd.DataFrame(rows)


def training_table(folds: pd.DataFrame) -> pd.DataFrame:
    """The training time summary, per dataset (and all datasets) and model: per fold, per model trained, the whole
    LOSOCV of the compared folds, per epoch, epochs, training windows, the ratio to Proposed (single model) and what
    the recorded time covers."""
    rows = []
    for group, frame in groups(folds):
        single = pd.to_numeric(frame.loc[frame["Model"] == SINGLE, "Training_Seconds_per_Fold"], errors="coerce")
        reference = float(single.mean()) if len(single.dropna()) else float("nan")
        for label in LABEL_ORDER:
            part = frame[frame["Model"] == label]
            if part.empty:
                continue
            seconds = pd.to_numeric(part["Training_Seconds_per_Fold"], errors="coerce")
            models = pd.to_numeric(part["Models_Trained"], errors="coerce")
            epochs = pd.to_numeric(part["Epochs_Trained"], errors="coerce")
            fold = describe(seconds, 1)
            rows.append({
                "Dataset": group, "Model": label, "Folds": int(len(part)),
                "Models_Trained_per_Fold": " / ".join(str(int(v)) for v in sorted(models.dropna().unique())),
                "Training_s_per_Fold_Mean_SD": fold.get("Mean_SD", ""),
                "Training_s_per_Fold_Median_IQR": fold.get("Median_IQR", ""),
                "Training_min_per_Fold_Mean_SD": describe(seconds / 60.0, 2).get("Mean_SD", ""),
                "Training_s_per_Model_Mean_SD": describe(seconds / models, 1).get("Mean_SD", ""),
                "Training_h_All_Folds": float(seconds.sum() / 3600.0),
                "Training_s_per_Epoch_Mean_SD": describe(part["Training_Seconds_per_Epoch"], 3).get("Mean_SD",
                                                                                                  "not recorded"),
                "Epochs_Trained_per_Fold_Mean_SD": describe(epochs, 1).get("Mean_SD", "not recorded"),
                "Epochs_per_Model_Mean_SD": describe(epochs / models, 1).get("Mean_SD", "not recorded"),
                "Train_Windows_per_Fold_Mean_SD": describe(part["Train_Windows"], 0).get("Mean_SD", ""),
                "Ratio_to_Proposed_Single": (float(seconds.mean()) / reference
                                             if finite(reference) and reference > 0 else float("nan")),
                "Mean_s": fold.get("Mean", float("nan")), "SD_s": fold.get("SD", float("nan")),
                "Median_s": fold.get("Median", float("nan")),
                "Recorded_Time_Covers": TRAINING_COVERS[label]})
    return pd.DataFrame(rows)


def statistics(folds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Friedman test (folds as blocks) and post-hoc Wilcoxon signed-rank tests with Bonferroni correction."""
    friedman_rows, posthoc_rows = [], []
    for set_name, models in COMPARISON_SETS.items():
        for group, frame in groups(folds):
            part = frame[frame["Model"].isin(models)].copy()
            if part.empty:
                continue
            part["Block"] = part["Dataset"] + ":" + part["Fold"]
            for measure, (title, _) in MEASURES.items():
                table = part.pivot_table(index="Block", columns="Model", values=measure, aggfunc="first")
                # a model without any value of the measure (Deep Corr-Encoder: per epoch) is left out of its tests
                present = [m for m in models if m in table.columns and table[m].notna().any()]
                left_out = ", ".join(m for m in models if m not in present)
                if len(present) < 2:
                    continue
                table = table[present].dropna()
                n = int(len(table))
                if n == 0:
                    continue
                chi2 = p = float("nan")
                if len(present) >= 3 and n >= 2:
                    try:
                        chi2, p = (float(x) for x in friedmanchisquare(*[table[m].to_numpy(float) for m in present]))
                    except ValueError:
                        pass
                friedman_rows.append({"Comparison_Set": set_name, "Dataset": group, "Measure": title,
                                      "Models": " vs ".join(present), "N_Folds": n, "Chi_Square": chi2, "P": p,
                                      "Significance": significance(p), "Models_Left_Out": left_out,
                                      "Note": "" if len(present) >= 3 else "two models: no Friedman test, the Wilcoxon "
                                                                           "test only",
                                      **{f"Median {m}": float(table[m].median()) for m in present}})
                pairs = list(itertools.combinations(present, 2))
                for a, b in pairs:
                    x, y = table[a].to_numpy(float), table[b].to_numpy(float)
                    w = pw = float("nan")
                    if n >= 2 and np.any(x != y):
                        try:
                            w, pw = (float(v) for v in wilcoxon(x, y, alternative="two-sided"))
                        except ValueError:
                            pass
                    adjusted = min(1.0, pw * len(pairs)) if np.isfinite(pw) else float("nan")
                    posthoc_rows.append({"Comparison_Set": set_name, "Dataset": group, "Measure": title,
                                         "Model_A": a, "Model_B": b, "N_Folds": n, "Wilcoxon_W": w, "P": pw,
                                         "Pairs": len(pairs), "P_Bonferroni": adjusted, "Models_Left_Out": left_out,
                                         "Significance": significance(adjusted),
                                         "Median_A": float(np.median(x)), "Median_B": float(np.median(y)),
                                         "Median_Difference_A_minus_B": float(np.median(x - y)),
                                         "Folds_A_Lower": int(np.sum(x < y)), "Folds_B_Lower": int(np.sum(y < x))})
    return pd.DataFrame(friedman_rows), pd.DataFrame(posthoc_rows)


# ===========================================================================
# Main
# ===========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Training time and inference time of the proposed model (261007 / "
                                            "261013), the Deep Corr-Encoder (261106) and RespDiff (official code, the "
                                            "finished 400-epoch folds), with Friedman and Bonferroni-corrected "
                                            "Wilcoxon tests; nothing is trained")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--subjects", nargs="+", default=None, help="Dataset:Subject (default: every fold)")
    p.add_argument("--all-subjects", action="store_true", help="keep the MAE issue subjects")
    p.add_argument("--repeats", type=int, default=3, help="timed inference runs per fold (median; default 3)")
    p.add_argument("--warmup", type=int, default=1, help="untimed inference runs before the first fold of every "
                                                         "model and dataset (default 1)")
    p.add_argument("--remeasure", action="store_true", help="measure the inference again (not the kept times)")
    p.add_argument("--no-inference", action="store_true", help="no inference measurement (the kept ones only)")
    p.add_argument("--measure-respdiff", action="store_true",
                   help="measure RespDiff's inference here with its stored models (default: the time its run recorded)")
    p.add_argument("--respdiff-repeats", type=int, default=1, help="timed RespDiff runs per fold (default 1)")
    p.add_argument("--cpu", action="store_true", help="measure the inference on the CPU")
    p.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    p.add_argument("--proposed-batch", type=int, default=PROPOSED_BATCH, help=argparse.SUPPRESS)
    p.add_argument("--root-261007", type=Path, default=ROOT_261007)
    p.add_argument("--root-261013", type=Path, default=ROOT_261013)
    p.add_argument("--correncoder-root", type=Path, default=CORRENCODER_ROOT)
    p.add_argument("--respdiff-run-root", type=Path, default=RESPDIFF_RUN_ROOT)
    p.add_argument("--respdiff-epochs", type=int, default=RESPDIFF_EPOCHS)
    p.add_argument("--respdiff-variant", choices=("respdiff_fft", "respdiff_nofft"), default=RESPDIFF_VARIANT)
    p.add_argument("--script-261007", type=Path, default=None)
    p.add_argument("--script-261013", type=Path, default=None)
    p.add_argument("--correncoder-script", type=Path, default=None)
    p.add_argument("--respdiff-script", type=Path, default=None,
                   help="the official script (parameter count, --measure-respdiff)")
    p.add_argument("--capnobase-path", type=Path, default=None)
    p.add_argument("--bidmc-path", type=Path, default=None)
    p.add_argument("--steam2-ppg-dir", type=Path, default=None)
    p.add_argument("--steam2-rsp-dir", type=Path, default=None)
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return p.parse_args(list(sys.argv[1:] if argv is None else argv))


def write_excel(path: Path, sheets: Dict[str, pd.DataFrame]) -> Optional[Path]:
    """The workbook, built in memory: openpyxl (or xlsxwriter in memory). pandas' default engine xlsxwriter writes
    temporary files to the Windows Temp folder and fails when it cannot delete them (WinError 5 / FileCreateError,
    e.g. a virus scanner holding the file). A workbook open in Excel: written next to it with the time in its name.
    When no workbook can be written, a message: the CSV files (written first) hold the same tables."""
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
            except PermissionError as exc:  # open in Excel: the next name
                errors.append(f"{target.name}: {exc}")
                break
            except Exception as exc:  # engine missing or failing: the next engine
                errors.append(f"{engine}: {type(exc).__name__}: {exc}")
    print("Excel file not written (" + "; ".join(errors) + "); the CSV files have the same tables", flush=True)
    return None


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    chosen = parse_subjects(args.subjects)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    others = gpu_used_by_others(device)
    print(f"{NAME}: nothing is trained; inference measured on {device_name(device)}; results under {out_root}",
          flush=True)
    if finite(others) and others > 0.5:
        print(f"NOTE: other programs hold {others:.1f} GB of this GPU (e.g. the RespDiff training): inference times "
              "measured now are slower than on a free GPU (kept with GPU_Used_By_Others_GB; --remeasure later)",
              flush=True)
    respdiff_count, respdiff_script = respdiff_parameters(args)
    try:
        ce, ce_script = correncoder_module(args, device)
        ce_text = str(ce_script)
    except Exception as exc:  # the recorded times are still read; no inference or train windows
        ce, ce_text = None, f"not loaded ({type(exc).__name__}: {exc})"
        print(f"Deep Corr-Encoder: {CORRENCODER_SCRIPT} {ce_text}", flush=True)
    timer = Timer(device, args.repeats, args.warmup)
    rows, skipped, coverage = [], [], []
    for dataset in [d for d in DATASETS if d in args.datasets and (not chosen or d in chosen)]:
        print(f"\n{dataset}", flush=True)
        respdiff = respdiff_folds(args, dataset, skipped)
        correncoder, correncoder_table = correncoder_training(args, dataset, skipped, ce)
        try:
            proposed = proposed_training(args, dataset, skipped)
        except FileNotFoundError as exc:
            print(f"Proposed {dataset}: {exc}", flush=True)
            proposed = {}
        common = sorted((k for k in set(proposed) & set(correncoder) & set(respdiff)
                         if wanted(chosen, dataset, proposed[k]["Subject"])
                         and (args.all_subjects or not is_issue(dataset, proposed[k]["Subject"]))),
                        key=lambda k: (0, int(k), "") if k.isdigit() else (1, 0, k))
        coverage.append({"Dataset": dataset, "Proposed_Folds": len(proposed), "Deep_CorrEncoder_Folds": len(correncoder),
                         "Deep_CorrEncoder_Table": correncoder_table,
                         "RespDiff_Finished_Folds": len(respdiff), "Compared_Folds": len(common),
                         "Compared_Subjects": " ".join(proposed[k]["Subject"] for k in common)})
        print(f"{dataset}: {len(common)} folds every model has (RespDiff finished {len(respdiff)})", flush=True)
        if not common:
            continue
        # the inference of the compared folds (measured once, kept)
        proposed_inference(args, dataset, {k: proposed[k] for k in common}, timer, device, out_root, skipped)
        correncoder_inference(args, dataset, {k: correncoder[k] for k in common}, timer, device, out_root, skipped,
                              ce)
        respdiff_inference(args, dataset, {k: respdiff[k] for k in common}, timer, device, out_root, skipped)
        for key in common:
            rows += fold_rows(dataset, key, proposed[key], correncoder[key], respdiff[key], respdiff_count)
    coverage_frame = pd.DataFrame(coverage)
    skipped_frame = pd.DataFrame(skipped, columns=["Dataset", "Model", "Subject", "Reason"])
    folds = pd.DataFrame(rows)
    if folds.empty:
        coverage_frame.to_csv(out_root / "Coverage.csv", index=False, encoding="utf-8-sig")
        skipped_frame.to_csv(out_root / "Skipped.csv", index=False, encoding="utf-8-sig")
        write_excel(out_root / f"{NAME}.xlsx", {"Coverage": coverage_frame, "Skipped": skipped_frame})
        raise SystemExit("No fold that every model has yet (see Coverage).")
    folds["Subject"] = folds["Subject"].astype(str)
    models = models_table(folds)
    descriptive = descriptive_table(folds)
    training = training_table(folds)
    friedman, posthoc = statistics(folds)
    subject_set = "every fold" if args.all_subjects else "MAE issue subjects left out"
    settings = pd.DataFrame([
        ("Nothing trained", "the recorded training times of the stored runs; RespDiff: its finished folds only"),
        ("Folds", f"the subjects every model has (RespDiff finished, {args.respdiff_epochs} epochs), {subject_set}"),
        ("Training time per fold", "Proposed: Elapsed_Sec of every member summary (its training and its test "
                                   "prediction and scoring), summed over the fold's members (ensemble) or m0 (single); "
                                   "Deep Corr-Encoder (261106, 0.1202 M): Elapsed_Sec_From_Subject_Start of its "
                                   "per-subject table (the fold's training loop - up to 200 epochs, early stopping - "
                                   "with its validation split, window arrays, test prediction and scoring); RespDiff: "
                                   "Training_Seconds (sum of its epoch times); see Training_Time"),
        ("Training time per epoch", "training time of the fold / epochs trained (ensemble: all its members' epochs); "
                                    "Deep Corr-Encoder: none (its run does not record the epochs trained), left out of "
                                    "the tests of this measure"),
        ("Inference time per window", f"Proposed and Deep Corr-Encoder measured on {device_name(device)} with the "
                                      f"stored models: median of {args.repeats} runs after {args.warmup} warm-up "
                                      "run(s) per model and dataset, kept in Inference_Times (reused); Proposed 10 s "
                                      "windows, batch 48; Deep Corr-Encoder 10 s windows (125 Hz) from its "
                                      "preprocessing cache, batch 32, mixed precision (AMP) on the GPU as its run; "
                                      + ("RespDiff measured here with its stored final models on its stored test "
                                         f"segments ({args.respdiff_repeats} run(s), warm-up one batch), the recorded "
                                         "time next to it" if args.measure_respdiff else
                                         "RespDiff: Sampling_Seconds / Segments of its run")
                                      + " (DDPM 50 x 100 samples, batch 64, 5 s segments)"),
        ("Inference time per recording minute", "ms per window / 1000 x 60 / window shift (windows per minute: "
                                                "Proposed 6, Deep Corr-Encoder 6, RespDiff 12)"),
        ("GPU settings per model", "; ".join(f"{k}: {v}" for k, v in BACKENDS.items())),
        ("GPU memory of other programs at the start", f"{others:.2f} GB" if finite(others) else "n/a"),
        ("Statistics", "Friedman test for model comparisons (folds as blocks); post-hoc two-sided Wilcoxon signed-rank "
                       "tests between every two models, Bonferroni correction (p x number of pairs, at most 1); "
                       "p < 0.05 (*), p < 0.01 (**), ns otherwise"),
        ("Comparison sets", "; ".join(f"{k}: {', '.join(v)}" for k, v in COMPARISON_SETS.items())),
        ("Sources", f"Proposed {args.root_261007} (CapnoBase), {args.root_261013} (BIDMC, STEAM2); Deep Corr-Encoder "
                    f"{Path(args.correncoder_root) / CORRENCODER_FOLDER} (model 01_low; script {ce_text}); RespDiff "
                    f"{args.respdiff_run_root} ({args.respdiff_variant})"),
        ("Deep Corr-Encoder tables", "; ".join(f"{r['Dataset']}: {r['Deep_CorrEncoder_Table']}" for r in coverage)),
        ("RespDiff parameters", respdiff_script),
        ("PyTorch / Python", f"{torch.__version__} / {platform.python_version()}"),
        ("MAE issue subjects", "; ".join(f"{d} {', '.join(ISSUE_SUBJECTS[d])}" for d in DATASETS)),
    ], columns=["Item", "Value"])
    order = ["Dataset", "Subject", "Fold", "Model", "Training_Seconds_per_Fold", "Training_Seconds_per_Epoch",
             "Epochs_Trained", "Models_Trained", "Inference_Ms_per_Window", "Inference_Seconds_Fold", "Test_Windows",
             "Inference_Seconds_per_Recording_Minute", "Parameters", "Window_Sec", "Window_Shift_Sec",
             "Inference_Batch", "Train_Windows", "Epochs_Configured", "Issue_Subject", "Inference_Source",
             "Recorded_Inference_Ms_per_Window", "GPU_Used_By_Others_GB", "Source"]
    folds_out = folds[order].sort_values(["Dataset", "Fold", "Model"]).reset_index(drop=True)
    for name, frame in (("Models", models), ("Coverage", coverage_frame), ("Training_Time", training),
                        ("Folds", folds_out), ("Descriptive", descriptive), ("Friedman", friedman),
                        ("Posthoc", posthoc), ("Skipped", skipped_frame)):
        frame.to_csv(out_root / f"{name}.csv", index=False, encoding="utf-8-sig")  # first: kept if Excel fails
    path = write_excel(out_root / f"{NAME}.xlsx", {"Models": models, "Coverage": coverage_frame,
                                                   "Training_Time": training,
                                                   "Descriptive": descriptive, "Friedman": friedman,
                                                   "Posthoc": posthoc, "Folds": folds_out, "Skipped": skipped_frame,
                                                   "Settings": settings})

    print("\nModels:")
    for row in models.itertuples(index=False):
        count = f"{int(row.Parameters):,}" if finite(row.Parameters) else "not counted"
        print(f"  {row.Model:<24} {count:>12} parameters, {row.Models_Trained_per_Fold} model(s) per fold, "
              f"epochs {row.Epochs_Configured_per_Model} (trained {row.Epochs_Trained_per_Fold})")
    print("\nFolds compared: " + "; ".join(f"{r.Dataset} {r.Compared_Folds} (RespDiff finished "
                                           f"{r.RespDiff_Finished_Folds}, Deep Corr-Encoder {r.Deep_CorrEncoder_Folds})"
                                           for r in coverage_frame.itertuples()))
    print(f"\nTraining time ({subject_set}; per fold mean ± SD; whole LOSOCV of the compared folds):")
    for row in training.itertuples(index=False):
        print(f"  {row.Dataset:<13} {row.Model:<24} n {row.Folds:3d}: {row.Training_s_per_Fold_Mean_SD} s per fold "
              f"({row.Training_min_per_Fold_Mean_SD} min), {row.Training_h_All_Folds:.2f} h in all, per epoch "
              + (f"{row.Training_s_per_Epoch_Mean_SD} s" if row.Training_s_per_Epoch_Mean_SD != "not recorded" else
                 "not recorded")
              + f", x{row.Ratio_to_Proposed_Single:.1f} of Proposed (single model)")
    print(f"\nResults ({subject_set}):")
    for row in descriptive.itertuples(index=False):
        print(f"  {row.Dataset:<13} {row.Measure:<40} {row.Model:<24} n {row.N_Folds:3d}: {row.Mean_SD} "
              f"(median {row.Median_IQR})")
    print("\nFriedman / post-hoc Wilcoxon (Bonferroni):")
    for row in friedman.itertuples(index=False):
        test = (f"chi2 {row.Chi_Square:.2f}, p {row.P:.3g} {row.Significance}" if finite(row.Chi_Square) else
                row.Note or "no Friedman test")
        print(f"  [{row.Comparison_Set}] {row.Dataset:<13} {row.Measure:<40} n {row.N_Folds:3d}: {test}"
              + (f" ({row.Models_Left_Out} left out)" if row.Models_Left_Out else ""))
        part = posthoc[(posthoc.Comparison_Set == row.Comparison_Set) & (posthoc.Dataset == row.Dataset)
                       & (posthoc.Measure == row.Measure)]
        for r in part.itertuples(index=False):
            print(f"      {r.Model_A} vs {r.Model_B}: p {r.P:.3g}, Bonferroni {r.P_Bonferroni:.3g} {r.Significance}")
    print(f"\n{len(skipped_frame)} skipped (see Skipped); tables: {path or 'the CSV files'} (CSV files in {out_root})")


if __name__ == "__main__":
    main()

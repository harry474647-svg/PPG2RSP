# -*- coding: utf-8 -*-
r"""261209_Model_Efficiency: training and inference efficiency of the proposed model (RRWaveNet), the Deep
Corr-Encoder (261106_DeepCorrencoder_PaperStyle_All) and RespDiff (official code, 400 epochs), measured anew on one
device, fold by fold, with each model's own LOSOCV code and settings, and compared statistically.

  1. Training time per fold: every model is trained on every LOSOCV fold (the held-out subject = the fold) with its
     own training protocol, and the training is timed; also the training time per epoch and the peak GPU memory of
     the training.
  2. Inference time per window: the model just trained is run on the held-out subject's test windows (its own test
     windows) and the time per window is measured.
  3. Parameters of every model (Models sheet).
  Statistics (every measure, per dataset and over all datasets): Friedman test for model comparisons (folds as
  blocks); post-hoc Wilcoxon signed-rank tests (two-sided) between every two models with Bonferroni correction;
  significance p < 0.05 (*) and p < 0.01 (**).

Models and their training protocol (the code of each run, imported; nothing in it is changed)
  Proposed (RRWaveNet)  the final results' code: CapnoBase 261007_RRWaveNet_Ensemble_NoEvent (full, temporal
                        validation, members m0-m2); BIDMC and STEAM2 261013_RRWaveNet_Adult_SubjectVal_WD (subject-wise
                        validation, m0 with every weight decay candidate 0.01 / 0.1 / 1, the one with the lowest
                        validation loss chosen, then m1 and m2 with it); up to 240 epochs, early stopping.
                        Two entries:
                          Proposed (ensemble)      the fold as in the final results: every model the protocol trains
                                                   (261007: 3, 261013: 5); inference = the 3 members, outputs averaged
                          Proposed (single model)  one model: m0 (261013: m0 of the chosen weight decay); inference =
                                                   that model alone
  Deep Corr-Encoder     261106_DeepCorrencoder_PaperStyle_All_v2 (the code of D:\PPG2RSP_RRWaveNet_Inspired\
                        261106_DeepCorrencoder_PaperStyle_All): train_one_model of its LOSO fold, CorrEncoderNet with the
                        0.1-0.5 Hz PPG input (model 01_low), 125 Hz, 10 s windows without overlap; validation subjects
                        of the run (select_validation_subjects); up to 200 epochs, early stopping (at least 40 epochs),
                        batch 32, AdamW 2e-4, mixed precision (AMP) on the GPU. Its data, cache, models and curves are
                        written under Runs\DeepCorrencoder_261106 (the results folder of 261106 is not touched).
  RespDiff              the official code (RespDiff-main, Miao et al. 2024) as 261124_RespDiff_Official_AllDatasets /
                        261126_RespDiff_Official_AllDatasets_Epoch100.py: respdiff_fft (model_fft.py +
                        breathing_bidmc_fft.py), 400 epochs (the official number; --respdiff-epochs), Adam 1e-4, batch
                        128, learning rate x 0.1 after epochs 280 and 396, no validation, the model after the last
                        epoch; 5 s segments at 30 Hz; test: DDPM over the 50 steps, 100 samples per segment averaged,
                        batch 64. The script's own EPOCHS is not used: the epochs are given here (400).
  Every model gets the global GPU settings of its own run before it is trained and timed (RRWaveNet and Deep
  Corr-Encoder: cuDNN benchmark on; RespDiff: PyTorch defaults).

What is timed
  Training time of a fold (s), the device synchronised before and after
    Proposed           the training loop (fit_model of the version: epochs with their validation and checkpoints) of
                       every model of the fold, summed; (single model) that of m0 alone. Not timed: reading the data,
                       building the window datasets, testing and scoring after training.
    Deep Corr-Encoder  the training loop of train_one_model of 261106 (its epochs with validation and checkpoints:
                       from the GradScaler set up right before the first epoch to the learning-curve figure right after
                       the last). Not timed: reading the data, building the window arrays, the test prediction.
    RespDiff           train_fold of the official code (400 epochs, its periodic training-state saving included).
  Training time per epoch (s) = training time of the fold / epochs trained (Proposed (ensemble): over the epochs of
    all its models).
  Peak GPU memory in training (GB): the largest GPU memory held by tensors while the fold's models were trained.
  Inference time per window (ms): the trained model on every test window of the held-out subject, in the batches of
    its run - inputs to the device, forward pass (RespDiff: the DDPM sampling, 50 steps x 100 samples), outputs back
    to the CPU; median of --repeats runs (default 3; RespDiff --respdiff-repeats, default 1, as one run of its sampling
    takes minutes) after an untimed warm-up before the first fold of every model and dataset (RespDiff: one batch).
      Proposed           10 s windows without overlap (640 samples, 64 Hz), batch 48
      Deep Corr-Encoder  10 s windows without overlap (1250 samples, 125 Hz; the windows of its quality check), batch
                         32, mixed precision (AMP) on the GPU, as its test prediction
      RespDiff           5 s segments without overlap (150 samples, 30 Hz), batch 64, 100 samples x 50 steps
    Inference_Seconds_per_Recording_Minute (tables only) = ms per window / 1000 x 60 / window shift.
  --respdiff-from-run: RespDiff's training time (the official code's Training_Seconds: the sum of its epoch times) and
    sampling time (Sampling_Seconds / segments) are taken from the stored fold results of an official 400-epoch run
    (default D:\PPG2RSP_RRWaveNet_Inspired\261124_RespDiff_Official_AllDatasets_v2, Fold_Results\{subject}_ddpm50.json)
    instead of training here; a fold without such a result is trained here. Column Source of the Folds sheet.

Folds: the subjects every model has, without the MAE issue subjects of the final results (CapnoBase 0115, BIDMC 27,
STEAM2 12_YJJ, 22_LMS, 26_CKK; --all-subjects trains and compares them too). Every model still trains on all the
other subjects of the dataset, as in its run. The order is fold by fold (Proposed, Deep Corr-Encoder, RespDiff on the
same fold one after the other), STEAM2, BIDMC, CapnoBase.
Resume: every finished fold and model is saved at once (Fold_Times\); a run started again skips them and goes on
(--rerun trains them again). A fold stopped in the middle is trained again from its start.

Outputs (D:\PPG2RSP_RRWaveNet_Inspired\261209_Model_Efficiency)
  261209_Model_Efficiency.xlsx
    Models        every model: parameters, models per fold, epochs (configured, trained), windows, batches, protocol
    Descriptive   per dataset (and all datasets), model and measure: folds, mean +- SD, median [Q1, Q3]
    Friedman      per comparison set, dataset and measure: models, folds, chi-square, p, significance
    Posthoc       every two models: Wilcoxon W, p, Bonferroni-corrected p (x number of pairs), significance, median
                  difference, folds where each is lower
    Folds         every fold and model: training time, per epoch, peak GPU memory, models and epochs trained,
                  inference ms per window, windows, source
    Failed        folds and models that failed (with the error)
    Settings      device, PyTorch, scripts, protocols
  Models.csv, Folds.csv, Descriptive.csv, Friedman.csv, Posthoc.csv
  Fold_Times\{proposed|correncoder_261106|respdiff_official}\{Dataset}\{subject}.json   one per finished fold and
                                                 model
  Runs\                                          the runs of the training (models, logs), kept apart from the earlier
                                                 results
Comparison sets: "Proposed = ensemble" (Proposed (ensemble), Deep Corr-Encoder, RespDiff) and "Proposed = single
model" (Proposed (single model), Deep Corr-Encoder, RespDiff), each with its own Friedman test and post-hoc tests.

Run: python 261209_Model_Efficiency.py     (Spyder: runfile(...), no options needed; on the GPU of the runs)
     The full run trains every fold of the three models (as their LOSOCV runs did; RespDiff 400 epochs) and takes
     long; it can be stopped and started again.
Options: --datasets, --models proposed correncoder respdiff, --subjects Dataset:Subject ..., --all-subjects, --rerun,
  --stats-only (statistics of the stored fold times only), --repeats, --respdiff-repeats, --warmup, --cpu, --gpu,
  --respdiff-epochs, --respdiff-variant, --respdiff-from-run, --respdiff-run-root, --script-261007, --script-261013,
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

NAME = "261209_Model_Efficiency"
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
OUTPUT_ROOT = WORKSPACE / NAME
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
ALL = "All datasets"
ISSUE_SUBJECTS = {"STEAM2": ("22_LMS", "26_CKK", "12_YJJ"), "BIDMC": ("27",), "CapnoBase": ("0115",)}
MODEL_IDS = ("proposed", "correncoder", "respdiff")
# folder of the stored fold records of every model (RespDiff: the official code)
STORE = {"proposed": "proposed", "correncoder": "correncoder_261106", "respdiff": "respdiff_official"}
KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam2"}

# Labels of the compared entries and the comparison sets
ENSEMBLE, SINGLE = "Proposed (ensemble)", "Proposed (single model)"
CORRENCODER, RESPDIFF = "Deep Corr-Encoder", "RespDiff"
LABEL_ORDER = (ENSEMBLE, SINGLE, CORRENCODER, RESPDIFF)
COMPARISON_SETS = {"Proposed = ensemble": (ENSEMBLE, CORRENCODER, RESPDIFF),
                   "Proposed = single model": (SINGLE, CORRENCODER, RESPDIFF)}
MEASURES = {"Training_Seconds_per_Fold": ("Training time per fold (s)", 1),
            "Training_Seconds_per_Epoch": ("Training time per epoch (s)", 3),
            "Inference_Ms_per_Window": ("Inference time per window (ms)", 3),
            "Training_Peak_GPU_GB": ("Peak GPU memory in training (GB)", 3)}
PROTOCOL = {
    ENSEMBLE: "CapnoBase 261007: m0-m2 (3 models); BIDMC / STEAM2 261013: m0 with weight decay 0.01 / 0.1 / 1, the "
              "best by validation loss, then m1, m2 (5 models); up to 240 epochs, early stopping; AdamW 2e-4; "
              "inference: the 3 members averaged",
    SINGLE: "m0 (261013: of the chosen weight decay); up to 240 epochs, early stopping; AdamW 2e-4",
    CORRENCODER: "261106_DeepCorrencoder_PaperStyle_All (v2): CorrEncoderNet, 0.1-0.5 Hz PPG input (01_low), 125 Hz, "
                 "10 s windows without overlap; up to 200 epochs, early stopping (at least 40 epochs), batch 32, "
                 "AdamW 2e-4, validation subjects, mixed precision (AMP)",
    RESPDIFF: "official RespDiff (respdiff_fft): 400 epochs, batch 128, Adam 1e-4, x0.1 at epochs 280 and 396, no "
              "validation; DDPM 50 steps x 100 samples per 5 s segment",
}

# Proposed (RRWaveNet): the code of the final results
SCRIPTS = {"261007": "261007_RRWaveNet_Ensemble_NoEvent.py", "261013": "261013_RRWaveNet_Adult_SubjectVal_WD.py"}
SOURCE = {"CapnoBase": "261007", "BIDMC": "261013", "STEAM2": "261013"}
VARIANT_261007 = "full"
WINDOW = "w10s_nonoverlap"
PROPOSED_WINDOW_SEC, PROPOSED_SHIFT_SEC = 10.0, 10.0

# Deep Corr-Encoder (261106_DeepCorrencoder_PaperStyle_All, v2)
CORRENCODER_SCRIPT = "261106_DeepCorrencoder_PaperStyle_All_v2.py"
CORRENCODER_ROOT = WORKSPACE / "261106_DeepCorrencoder_PaperStyle_All"
CORRENCODER_FEATURES = ("low",)  # model 01_low: the 0.1-0.5 Hz PPG input

# RespDiff: the official code (261124 / 261126 script)
RESPDIFF_SCRIPT = "261126_RespDiff_Official_AllDatasets_Epoch100.py"
RESPDIFF_EPOCHS = 400  # the official code
RESPDIFF_VARIANT = "respdiff_fft"
RESPDIFF_SAMPLING = "ddpm50"
RESPDIFF_RUN_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2"  # --respdiff-from-run

# PyTorch's defaults: TF32 matrix products on up to PyTorch 1.11 (the runs: 1.10.2), off from 1.12
MATMUL_TF32_DEFAULT = tuple(int(x) for x in re.findall(r"\d+", torch.__version__)[:2]) < (1, 12)
# Global GPU settings of each model's own run (set before it is trained and timed)
BACKENDS = {
    "proposed": {"benchmark": True, "deterministic": False, "matmul_tf32": MATMUL_TF32_DEFAULT, "cudnn_tf32": True,
                 "precision": "highest"},  # set_seed of 261007 / 261013 (cuDNN benchmark), PyTorch defaults otherwise
    "correncoder": {"benchmark": True, "deterministic": False, "matmul_tf32": True, "cudnn_tf32": True,
                    "precision": "high"},  # 261106: cuDNN benchmark, float32 matmul precision "high"
    "respdiff": {"benchmark": False, "deterministic": False, "matmul_tf32": MATMUL_TF32_DEFAULT, "cudnn_tf32": True,
                 "precision": "highest"},  # official code: PyTorch defaults (its set_seed only seeds)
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


def load_script(path: Path):
    key = str(path)
    if key not in _MODULES:
        name = "efficiency_src_" + re.sub(r"\W", "_", path.stem)
        spec = importlib.util.spec_from_file_location(name, key)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[key] = module
    return _MODULES[key]


def find_script(name: str, given: Optional[Path], extra: Sequence[Path] = ()) -> Path:
    candidates: List[Path] = [Path(given)] if given else []
    folders = [HERE, HERE.parent, Path.cwd(), WORKSPACE] + [Path(p) for p in extra]
    if WORKSPACE.is_dir():
        folders += sorted(p for p in WORKSPACE.iterdir() if p.is_dir())
    candidates += [f / name for f in folders]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"{name} not found ({HERE}, {Path.cwd()}, {WORKSPACE} and its folders); give it with "
                            "the --script option")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_gb(device: torch.device) -> float:
    return float(torch.cuda.max_memory_allocated(device) / 1024 ** 3) if device.type == "cuda" else float("nan")


def release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def set_backend(model_id: str) -> None:
    settings = BACKENDS[model_id]
    torch.backends.cudnn.benchmark = settings["benchmark"]
    torch.backends.cudnn.deterministic = settings["deterministic"]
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


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def timed_runs(run: Callable[[], None], device: torch.device, repeats: int) -> List[float]:
    seconds = []
    for _ in range(max(1, int(repeats))):
        sync(device)
        started = time.perf_counter()
        run()
        sync(device)
        seconds.append(time.perf_counter() - started)
    return seconds


def batched(inputs: torch.Tensor, batch: int):
    for start in range(0, len(inputs), int(batch)):
        yield inputs[start:start + int(batch)]


class Timer:
    """Inference timing: an untimed warm-up before the first fold of every model and dataset, then timed runs
    (median)."""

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
        seconds = timed_runs(run, self.device, self.repeats if repeats is None else repeats)
        return float(np.median(seconds)), seconds


def data_paths(module, keys: Dict[str, str], args) -> None:
    """The data folders given on the command line, in a model's DATASET_CONFIGS."""
    for key, field, value in ((keys["capnobase"], "data_path", args.capnobase_path),
                              (keys["bidmc"], "data_path", args.bidmc_path),
                              (keys["steam2"], "ppg_dir", args.steam2_ppg_dir),
                              (keys["steam2"], "rsp_dir", args.steam2_rsp_dir)):
        if value:
            module.DATASET_CONFIGS[key][field] = str(value)


# ===========================================================================
# Proposed (RRWaveNet): 261007 / 261013
# ===========================================================================

class ProposedRunner:
    """The fold protocol of the final results' code, with its training loop (fit_model) timed."""

    def __init__(self, args, dataset: str, device: torch.device, out_root: Path):
        self.dataset, self.device = dataset, device
        self.source = SOURCE[dataset]
        self.key = KEYS[dataset]
        self.script = find_script(SCRIPTS[self.source], args.script_261007 if self.source == "261007" else
                                  args.script_261013)
        mod = self.mod = load_script(self.script)
        data_paths(mod, KEYS_BY_KEY, args)
        root = out_root / "Runs" / f"Proposed_{self.source}"
        argv = ["--results-root", str(root), "--datasets", self.key, "--windows", WINDOW]
        argv += (["--no-require-cuda", "--force-cpu"] if device.type == "cpu" else
                 ["--gpu", str(device.index if device.index is not None else 0)])
        if self.source == "261007":
            argv += ["--variants", VARIANT_261007]
        if args.test_epochs:
            argv += ["--epoch-cap", str(args.test_epochs), "--min-epochs", "1", "--patience", "1"]
        self.margs = mod.parse_args(argv)
        self.margs.resume = False  # a fold is always trained from its start (clean timing)
        # as run_experiment of the version does before its folds
        mod.DATASET_CONFIGS["capnobase"]["use_artifact_labels"] = self.margs.capnobase_artifacts
        if self.source == "261013":
            mod.VARIANTS = mod.build_variants(self.margs.weight_decays)
            mod.VAL_SUBJECT_RATIO = float(self.margs.val_subject_ratio)
            self.variants = list(mod.VARIANTS.values())
        else:
            self.variants = [mod.VARIANTS[name] for name in mod.VARIANTS if name in self.margs.variants]
        self.results_root = Path(self.margs.results_root).resolve()
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.spec = next(s for s in mod.WINDOW_SPECS if s.name == WINDOW)
        if not hasattr(mod, "_efficiency_fit_model"):
            mod._efficiency_fit_model = mod.fit_model
            mod._efficiency_calls = []

            def timed_fit_model(*a, **k):
                original = mod._efficiency_fit_model
                checkpoint = Path(k["checkpoint"] if "checkpoint" in k else a[7])
                loader = k["train_loader"] if "train_loader" in k else a[1]
                fit_device = k["device"] if "device" in k else a[3]
                sync(fit_device)
                reset_peak(fit_device)
                started = time.perf_counter()
                history = original(*a, **k)
                sync(fit_device)
                mod._efficiency_calls.append({"Checkpoint": str(checkpoint),
                                              "Seconds": time.perf_counter() - started,
                                              "Peak_GPU_GB": peak_gb(fit_device),
                                              "Epochs": int(len(history)), "Train_Windows": int(len(loader.dataset))})
                return history

            mod.fit_model = timed_fit_model
        print(f"\nProposed {dataset}: reading the data with {self.script.name} ({self.source})", flush=True)
        self.data = mod.load_dataset(self.key, self.spec)
        self.subjects = sorted(self.data)

    def model_entry(self, call: dict) -> Tuple[str, str]:
        """(variant, member) of a timed training from its checkpoint path."""
        path = Path(call["Checkpoint"]).resolve()
        member = path.parent.parent.name  # ...\{variant}\{window}\{Dataset}\Members\m{k}\Models\{subject}_best.pth
        try:
            variant = path.relative_to(self.results_root).parts[0]
        except ValueError:
            variant = ""
        return variant, member

    def run_fold(self, subject: str, timer: Timer, args) -> dict:
        mod, device = self.mod, self.device
        set_backend("proposed")
        mod._efficiency_calls.clear()
        if self.source == "261013":
            mod.run_fold(self.margs, self.results_root, self.variants, self.spec, self.key, self.data, self.subjects,
                         subject, device)
            found = mod.stored_selection(self.results_root, self.variants, self.spec, self.key, subject)
            if found is None:
                raise RuntimeError("no weight decay selection stored after the fold")
            chosen = found[1]
        else:
            chosen = self.variants[0]
            for member in range(self.margs.members):
                mod.run_member(self.margs, self.results_root, chosen, self.spec, self.key, self.data, self.subjects,
                               subject, member, device)
            mod.evaluate_ensemble(self.margs, self.results_root, chosen, self.spec, self.key, self.data, subject)
        calls = list(mod._efficiency_calls)
        if not calls:
            raise RuntimeError("no training was timed")
        trained = [dict(call, Variant=self.model_entry(call)[0], Member=self.model_entry(call)[1]) for call in calls]
        single = [c for c in trained if c["Variant"] == chosen.name and c["Member"] == "m0"]
        if not single:
            raise RuntimeError(f"m0 of {chosen.name} was not timed")
        # inference: the trained members of the chosen variant
        root = mod.condition_root(self.results_root, chosen.name, self.spec, self.key)
        members = []
        for member in range(self.margs.members):
            checkpoint = root / "Members" / f"m{member}" / "Models" / f"{mod.safe_tag(subject)}_best.pth"
            model = chosen.options.build().to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            members.append(model.eval())
        test = mod.SubjectWindowDataset(self.data, [subject], "test", False)
        inputs = torch.stack([test[i][0] for i in range(len(test))]).float()
        batch = int(self.margs.batch_size)

        def run_members(models: Sequence[nn.Module]) -> Callable[[], None]:
            def run() -> None:
                with torch.no_grad():
                    for x in batched(inputs, batch):
                        x = x.to(device)
                        torch.stack([m(x) for m in models]).mean(dim=0).cpu()
            return run

        single_seconds, single_runs = timer((SINGLE, self.dataset), run_members(members[:1]))
        ensemble_seconds, ensemble_runs = timer((ENSEMBLE, self.dataset), run_members(members))
        parameters = count_parameters(members[0])
        peaks = [c["Peak_GPU_GB"] for c in trained if np.isfinite(c["Peak_GPU_GB"])]
        record = {
            "Model_ID": "proposed", "Code": f"{self.script.name} ({self.source})", "Source": "trained here",
            "Chosen_Variant": chosen.name, "Trainings": trained,
            "Training_Seconds_Ensemble": float(sum(c["Seconds"] for c in trained)),
            "Training_Seconds_Single": float(single[0]["Seconds"]),
            "Training_Peak_GPU_GB_Ensemble": float(max(peaks)) if peaks else float("nan"),
            "Training_Peak_GPU_GB_Single": float(single[0]["Peak_GPU_GB"]),
            "Models_Trained_Ensemble": len(trained), "Epochs_Single": int(single[0]["Epochs"]),
            "Epochs_Ensemble": int(sum(c["Epochs"] for c in trained)),
            "Epochs_Configured": int(mod.epoch_limit(self.margs, chosen)) if hasattr(mod, "epoch_limit") else
            int(chosen.epochs),
            "Train_Windows": int(single[0]["Train_Windows"]), "Test_Windows": int(len(inputs)),
            "Window_Sec": PROPOSED_WINDOW_SEC, "Window_Shift_Sec": PROPOSED_SHIFT_SEC, "Inference_Batch": batch,
            "Inference_Seconds_Single": single_seconds, "Inference_Runs_Single": single_runs,
            "Inference_Seconds_Ensemble": ensemble_seconds, "Inference_Runs_Ensemble": ensemble_runs,
            "Parameters_Single": parameters, "Parameters_Ensemble": parameters * len(members),
        }
        del members, inputs, test
        release(device)
        return record


# ===========================================================================
# Deep Corr-Encoder (261106_DeepCorrencoder_PaperStyle_All, v2)
# ===========================================================================

class CorrEncoderRunner:
    """The LOSO fold of 261106 v2 (train_one_model, model 01_low) with its training loop timed."""

    def __init__(self, args, dataset: str, device: torch.device, out_root: Path):
        self.dataset, self.device = dataset, device
        self.key = KEYS[dataset]
        in_run = CORRENCODER_ROOT / CORRENCODER_SCRIPT  # the copy the 261106 run was made with, first
        self.script = find_script(CORRENCODER_SCRIPT, args.correncoder_script or (in_run if in_run.is_file() else None),
                                  [CORRENCODER_ROOT])
        ce = self.ce = load_script(self.script)
        data_paths(ce, KEYS_BY_KEY, args)
        # its module-level device (cuda:0 when there is a GPU): the device used here
        ce.device = device
        ce.AMP_ENABLED = bool(ce.USE_AMP) and device.type == "cuda"
        ce.PIN_MEMORY = device.type == "cuda"
        if device.type == "cuda":
            torch.cuda.set_device(device)
        ce.SAVE_ROOT = str(out_root / "Runs" / "DeepCorrencoder_261106")  # not the results folder of 261106
        if args.test_epochs:
            ce.EPOCHS, ce.MIN_EPOCHS = int(args.test_epochs), min(int(ce.MIN_EPOCHS), int(args.test_epochs))
        self.config = next(c for c in ce.MODEL_CONFIGS if tuple(c["feature_keys"]) == CORRENCODER_FEATURES)
        if not hasattr(ce, "_efficiency_marks"):
            # the training loop of train_one_model: from build_grad_scaler() (right before the first epoch) to
            # save_learning_curve() (right after the last); the module's own functions are called unchanged
            ce._efficiency_marks = {}
            build_grad_scaler, save_learning_curve = ce.build_grad_scaler, ce.save_learning_curve

            def timed_build_grad_scaler():
                scaler = build_grad_scaler()
                sync(ce.device)
                reset_peak(ce.device)
                ce._efficiency_marks.clear()
                ce._efficiency_marks["Start"] = time.perf_counter()
                return scaler

            def timed_save_learning_curve(train_losses, *a, **k):
                sync(ce.device)
                ce._efficiency_marks.update(End=time.perf_counter(), Epochs=int(len(train_losses)),
                                            Peak_GPU_GB=peak_gb(ce.device))
                return save_learning_curve(train_losses, *a, **k)

            ce.build_grad_scaler = timed_build_grad_scaler
            ce.save_learning_curve = timed_save_learning_curve
        self.dirs = ce.prepare_output_dirs(self.key)
        print(f"\nDeep Corr-Encoder {dataset}: reading the data with {self.script.name}", flush=True)
        ce.set_seed()  # seed 42 at the start of every dataset, as the run
        self.data = ce.load_dataset(self.key, self.dirs)
        self.subjects = sorted(self.data)

    def run_fold(self, subject: str, timer: Timer, args) -> dict:
        ce, device = self.ce, self.device
        set_backend("correncoder")
        train_subjects, val_subjects = ce.select_validation_subjects(self.subjects, subject)
        ce._efficiency_marks.clear()
        ce.train_one_model(self.config, self.key, subject, train_subjects, val_subjects, self.data, self.dirs)
        marks = dict(ce._efficiency_marks)
        if "Start" not in marks or "End" not in marks:
            raise RuntimeError("the training loop was not timed")
        # inference: the stored best model on the test windows of the held-out subject
        checkpoint = Path(self.dirs["models"]) / f"{ce.safe_tag(subject)}_{self.config['name']}_best.pth"
        model = ce.build_model_from_config(self.config)[0].to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        primary, _, _, _ = ce.build_split_arrays(self.data, [subject], self.config["feature_keys"])
        inputs = ce.to_channel_tensor(primary)  # (windows, 1, 1250)
        batch = int(ce.BATCH_SIZE)

        def run() -> None:
            with torch.no_grad():  # the test prediction of train_one_model: batches of 32, AMP on the GPU
                for x in batched(inputs, batch):
                    with ce.autocast_context():
                        pred = model(x.to(device))
                    pred.squeeze(1).float().cpu()

        seconds, runs = timer((CORRENCODER, self.dataset), run)
        record = {
            "Model_ID": "correncoder", "Code": self.script.name, "Source": "trained here",
            "Training_Seconds": float(marks["End"] - marks["Start"]), "Training_Peak_GPU_GB": marks["Peak_GPU_GB"],
            "Epochs": int(marks["Epochs"]), "Epochs_Configured": int(ce.EPOCHS),
            "Train_Windows": int(sum(len(self.data[s]["y"]) for s in train_subjects)),
            "Validation_Subjects": [str(s) for s in val_subjects], "Test_Windows": int(len(inputs)),
            "Window_Sec": float(ce.WIN_SEC), "Window_Shift_Sec": float(ce.STRIDE_SEC), "Inference_Batch": batch,
            "Mixed_Precision": bool(ce.AMP_ENABLED), "Inference_Seconds": seconds, "Inference_Runs": runs,
            "Parameters": count_parameters(model),
        }
        del model, inputs
        release(device)
        return record


# ===========================================================================
# RespDiff: the official code (400 epochs)
# ===========================================================================

class RespDiffRunner:
    def __init__(self, args, dataset: str, device: torch.device, out_root: Path):
        self.dataset, self.device = dataset, device
        self.key = KEYS[dataset]
        self.script = find_script(RESPDIFF_SCRIPT, args.respdiff_script)
        rd = self.rd = load_script(self.script)
        self.epochs = int(args.test_epochs or args.respdiff_epochs)
        argv = ["--results-root", str(out_root / "Runs" / "RespDiff_Official"), "--datasets", self.key,
                "--variants", args.respdiff_variant, "--epochs", str(self.epochs), "--no-resume"]
        if args.test_samples:
            argv += ["--n-samples", str(args.test_samples)]
        for option, value in (("--capnobase-path", args.capnobase_path), ("--bidmc-path", args.bidmc_path),
                              ("--steam2-ppg-dir", args.steam2_ppg_dir), ("--steam2-rsp-dir", args.steam2_rsp_dir)):
            if value:
                argv += [option, str(value)]
        self.rargs = rd.parse_args(argv)
        rd.apply_paths(self.rargs)
        self.variant = rd.VARIANTS[args.respdiff_variant]
        self.root = rd.fold_root(Path(self.rargs.results_root), self.variant, self.key)
        self.run_root = rd.fold_root(Path(args.respdiff_run_root), self.variant, self.key)
        self.from_run = bool(args.respdiff_from_run)
        print(f"\nRespDiff {dataset}: reading the data with {self.script.name} (official code, {self.variant.label}, "
              f"{self.epochs} epochs)", flush=True)
        self.data = rd.load_dataset(self.key)
        self.subjects = sorted(self.data)
        self.parameters = count_parameters(rd.DiffusionPipeline(self.variant, torch.device("cpu")))

    def stored_run(self, subject: str) -> Optional[dict]:
        """The fold result of an official run with these epochs and its training / sampling times."""
        summary = read_json(self.run_root / "Fold_Results" / f"{subject}_{RESPDIFF_SAMPLING}.json")
        key = (summary or {}).get("Training_Key") or {}
        if not summary or int(key.get("Epochs", -1)) != self.epochs:
            return None
        if not all(np.isfinite(float(summary.get(k, float("nan")))) for k in ("Training_Seconds", "Sampling_Seconds")):
            return None
        return summary

    def run_fold(self, subject: str, timer: Timer, args) -> dict:
        rd, device = self.rd, self.device
        base = {"Model_ID": "respdiff", "Code": f"{self.script.name} (official, {self.variant.name})",
                "Epochs": self.epochs, "Epochs_Configured": self.epochs, "Window_Sec": float(rd.SEGMENT_SEC),
                "Window_Shift_Sec": float(rd.SEGMENT_SEC), "Inference_Batch": int(rd.TEST_BATCH),
                "Sampling": f"DDPM {rd.NUM_STEPS} steps x {self.rargs.n_samples} samples",
                "Parameters": self.parameters}
        train_subjects = [s for s in self.subjects if s != subject]
        if self.from_run:
            stored = self.stored_run(subject)
            if stored is not None:
                print(f"  RespDiff {self.dataset} {subject}: times of the stored official run "
                      f"({self.run_root / 'Fold_Results'})", flush=True)
                return {**base, "Source": f"official run ({self.run_root})",
                        "Training_Seconds": float(stored["Training_Seconds"]),
                        "Training_Peak_GPU_GB": float(stored.get("Training_Peak_GPU_GB", float("nan"))),
                        "Train_Windows": int((stored.get("Training_Key") or {}).get("Train_Segments", 0)),
                        "Test_Windows": int(stored["Segments"]), "Inference_Seconds": float(stored["Sampling_Seconds"]),
                        "Inference_Runs": [float(stored["Sampling_Seconds"])]}
        set_backend("respdiff")
        train_ppg, train_resp, _ = rd.stack_scaled([r for s in train_subjects for r in self.data[s]])
        key = rd.training_key(self.rargs, self.variant, self.key, train_subjects, len(train_ppg))
        sync(device)
        reset_peak(device)
        started = time.perf_counter()
        model, code_seconds, _, _ = rd.train_fold(self.rargs, self.variant, self.key, subject, train_ppg, train_resp,
                                                  key, self.root, device)
        sync(device)
        training_seconds = time.perf_counter() - started
        peak = peak_gb(device)
        train_windows = int(len(train_ppg))
        del train_ppg, train_resp
        test_ppg, _, _ = rd.stack_scaled(self.data[subject])
        inputs = torch.tensor(test_ppg, dtype=torch.float32)[:, None, :]  # SegmentDataset items: (1, 150)
        model.eval()
        batch, n_samples, micro = int(rd.TEST_BATCH), int(self.rargs.n_samples), int(self.rargs.sample_micro_batch)

        def run() -> None:  # the sampling loop of test_fold
            with torch.no_grad():
                for x in batched(inputs, batch):
                    model.sample(x.to(device), RESPDIFF_SAMPLING, n_samples, micro)[:, :, 0, :].mean(dim=1)

        def warm() -> None:  # one batch
            with torch.no_grad():
                model.sample(inputs[:batch].to(device), RESPDIFF_SAMPLING, n_samples, micro)

        seconds, runs = timer((RESPDIFF, self.dataset), run, warm=warm, repeats=args.respdiff_repeats)
        record = {**base, "Source": "trained here", "Training_Seconds": float(training_seconds),
                  "Training_Seconds_Code": float(code_seconds), "Training_Peak_GPU_GB": peak,
                  "Train_Windows": train_windows, "Test_Windows": int(len(inputs)), "Inference_Seconds": seconds,
                  "Inference_Runs": runs}
        del model, inputs
        release(device)
        return record


KEYS_BY_KEY = {"capnobase": "capnobase", "bidmc": "bidmc", "steam2": "steam2"}


# ===========================================================================
# Fold records -> tables
# ===========================================================================

def fold_path(out_root: Path, model_id: str, dataset: str, subject: str) -> Path:
    return out_root / "Fold_Times" / STORE[model_id] / dataset / f"{safe_name(subject)}.json"


def entries(record: dict) -> List[dict]:
    """The compared entries of one stored fold record (Proposed: ensemble and single model)."""
    base = {"Dataset": record["Dataset"], "Subject": record["Subject"], "Issue_Subject": record["Issue_Subject"],
            "Source": record.get("Source", ""), "Device": record.get("Device", ""),
            "Window_Sec": record["Window_Sec"], "Window_Shift_Sec": record["Window_Shift_Sec"],
            "Test_Windows": record["Test_Windows"], "Train_Windows": record.get("Train_Windows"),
            "Inference_Batch": record.get("Inference_Batch"), "Epochs_Configured": record.get("Epochs_Configured")}
    out = []
    if record["Model_ID"] == "proposed":
        for label, suffix, models in ((ENSEMBLE, "Ensemble", record["Models_Trained_Ensemble"]), (SINGLE, "Single", 1)):
            out.append({**base, "Model": label, "Training_Seconds_per_Fold": record[f"Training_Seconds_{suffix}"],
                        "Models_Trained": models, "Epochs_Trained": record[f"Epochs_{suffix}"],
                        "Training_Peak_GPU_GB": record.get(f"Training_Peak_GPU_GB_{suffix}", float("nan")),
                        "Inference_Seconds_Fold": record[f"Inference_Seconds_{suffix}"],
                        "Parameters": record[f"Parameters_{suffix}"]})
    else:
        label = CORRENCODER if record["Model_ID"] == "correncoder" else RESPDIFF
        out.append({**base, "Model": label, "Training_Seconds_per_Fold": record["Training_Seconds"],
                    "Models_Trained": 1, "Epochs_Trained": record["Epochs"],
                    "Training_Peak_GPU_GB": record.get("Training_Peak_GPU_GB", float("nan")),
                    "Inference_Seconds_Fold": record["Inference_Seconds"], "Parameters": record["Parameters"]})
    for row in out:
        row["Training_Seconds_per_Epoch"] = row["Training_Seconds_per_Fold"] / max(1, int(row["Epochs_Trained"]))
        windows = max(1, int(row["Test_Windows"]))
        row["Inference_Ms_per_Window"] = row["Inference_Seconds_Fold"] / windows * 1000.0
        row["Inference_Seconds_per_Recording_Minute"] = (row["Inference_Ms_per_Window"] / 1000.0 * 60.0
                                                         / float(row["Window_Shift_Sec"]))
        if row["Training_Peak_GPU_GB"] is None:
            row["Training_Peak_GPU_GB"] = float("nan")
    return out


def stored_folds(out_root: Path) -> pd.DataFrame:
    rows = []
    for folder in STORE.values():
        for path in sorted((out_root / "Fold_Times" / folder).glob("*/*.json")):
            record = read_json(path)
            if record:
                rows += entries(record)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["Subject"] = frame["Subject"].astype(str)
    return frame


def significance(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def describe(values: pd.Series, digits: int) -> dict:
    v = values.astype(float).dropna()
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
        epochs = describe(part["Epochs_Trained"], 1)
        rows.append({"Model": label, "Parameters": int(part["Parameters"].iloc[0]),
                     "Models_Trained_per_Fold": " / ".join(str(int(v)) for v in sorted(part["Models_Trained"].unique())),
                     "Epochs_Configured_per_Model": " / ".join(str(int(v)) for v in
                                                               sorted(part["Epochs_Configured"].dropna().unique())),
                     "Epochs_Trained_per_Fold": epochs.get("Mean_SD", ""),
                     "Train_Windows_per_Fold": describe(part["Train_Windows"], 0).get("Mean_SD", ""),
                     "Test_Windows_per_Fold": describe(part["Test_Windows"], 0).get("Mean_SD", ""),
                     "Window_Sec": float(part["Window_Sec"].iloc[0]),
                     "Window_Shift_Sec": float(part["Window_Shift_Sec"].iloc[0]),
                     "Inference_Batch": int(part["Inference_Batch"].iloc[0]),
                     "Folds": int(len(part)), "Source": " / ".join(sorted(part["Source"].astype(str).unique())),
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
        for label in LABEL_ORDER:  # per recording minute (tables only, no test)
            part = frame[frame["Model"] == label]
            if not part.empty:
                rows.append({"Dataset": group, "Measure": "Inference time per recording minute (s), no test",
                             "Model": label, **describe(part["Inference_Seconds_per_Recording_Minute"], 4)})
    return pd.DataFrame(rows)


def statistics(folds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Friedman test (folds as blocks) and post-hoc Wilcoxon signed-rank tests with Bonferroni correction, per
    comparison set, dataset and measure; only folds every model of the set has."""
    friedman_rows, posthoc_rows = [], []
    for set_name, models in COMPARISON_SETS.items():
        for group, frame in groups(folds):
            part = frame[frame["Model"].isin(models)].copy()
            if part.empty:
                continue
            part["Block"] = part["Dataset"] + ":" + part["Subject"].map(subject_key)
            for measure, (title, _) in MEASURES.items():
                table = part.pivot_table(index="Block", columns="Model", values=measure, aggfunc="first")
                present = [m for m in models if m in table.columns]
                table = table[present].dropna()
                n = int(len(table))
                if n == 0:
                    continue  # e.g. no GPU memory on the CPU
                chi2 = p = float("nan")
                if len(present) >= 3 and n >= 2:
                    try:
                        chi2, p = (float(x) for x in friedmanchisquare(*[table[m].to_numpy(float) for m in present]))
                    except ValueError:
                        pass
                friedman_rows.append({"Comparison_Set": set_name, "Dataset": group, "Measure": title,
                                      "Models": " vs ".join(present), "N_Folds": n, "Chi_Square": chi2, "P": p,
                                      "Significance": significance(p),
                                      **{f"Median {m}": float(table[m].median()) for m in present}})
                pairs = list(itertools.combinations(present, 2))
                for a, b in pairs:
                    x, y = table[a].to_numpy(float), table[b].to_numpy(float)
                    w = pw = float("nan")
                    if np.any(x != y):
                        try:
                            w, pw = (float(v) for v in wilcoxon(x, y, alternative="two-sided"))
                        except ValueError:
                            pass
                    adjusted = min(1.0, pw * len(pairs)) if np.isfinite(pw) else float("nan")
                    posthoc_rows.append({"Comparison_Set": set_name, "Dataset": group, "Measure": title,
                                         "Model_A": a, "Model_B": b, "N_Folds": n, "Wilcoxon_W": w, "P": pw,
                                         "Pairs": len(pairs), "P_Bonferroni": adjusted,
                                         "Significance": significance(adjusted),
                                         "Median_A": float(np.median(x)), "Median_B": float(np.median(y)),
                                         "Median_Difference_A_minus_B": float(np.median(x - y)),
                                         "Folds_A_Lower": int(np.sum(x < y)), "Folds_B_Lower": int(np.sum(y < x))})
    return pd.DataFrame(friedman_rows), pd.DataFrame(posthoc_rows)


# ===========================================================================
# Main
# ===========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Training time per fold and inference time per window (and parameters, "
                                            "time per epoch, peak GPU memory) of the proposed model, the Deep "
                                            "Corr-Encoder and RespDiff (official, 400 epochs), with Friedman and "
                                            "Bonferroni-corrected Wilcoxon tests")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--models", nargs="+", choices=list(MODEL_IDS), default=list(MODEL_IDS))
    p.add_argument("--subjects", nargs="+", default=None, help="Dataset:Subject (default: every fold)")
    p.add_argument("--all-subjects", action="store_true", help="the MAE issue subjects' folds too")
    p.add_argument("--rerun", action="store_true", help="train folds again that are stored")
    p.add_argument("--stats-only", action="store_true", help="statistics of the stored fold times only")
    p.add_argument("--repeats", type=int, default=3, help="timed inference runs per fold (median; default 3)")
    p.add_argument("--respdiff-repeats", type=int, default=1, help="timed RespDiff sampling runs per fold (default 1)")
    p.add_argument("--warmup", type=int, default=1, help="untimed inference runs before the first fold of every "
                                                         "model and dataset (default 1; RespDiff: one batch)")
    p.add_argument("--cpu", action="store_true", help="train and time on the CPU")
    p.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    p.add_argument("--respdiff-epochs", type=int, default=RESPDIFF_EPOCHS, help="default 400 (official code)")
    p.add_argument("--respdiff-variant", choices=("respdiff_fft", "respdiff_nofft"), default=RESPDIFF_VARIANT)
    p.add_argument("--respdiff-from-run", action="store_true",
                   help="RespDiff times from the stored fold results of an official run with these epochs")
    p.add_argument("--respdiff-run-root", type=Path, default=RESPDIFF_RUN_ROOT)
    p.add_argument("--script-261007", type=Path, default=None)
    p.add_argument("--script-261013", type=Path, default=None)
    p.add_argument("--correncoder-script", type=Path, default=None)
    p.add_argument("--respdiff-script", type=Path, default=None, help=f"default: {RESPDIFF_SCRIPT}")
    p.add_argument("--capnobase-path", type=Path, default=None)
    p.add_argument("--bidmc-path", type=Path, default=None)
    p.add_argument("--steam2-ppg-dir", type=Path, default=None)
    p.add_argument("--steam2-rsp-dir", type=Path, default=None)
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--test-epochs", type=int, default=None, help=argparse.SUPPRESS)  # code test only
    p.add_argument("--test-samples", type=int, default=None, help=argparse.SUPPRESS)  # code test only
    return p.parse_args(list(sys.argv[1:] if argv is None else argv))


def wanted(chosen: Dict[str, List[str]], dataset: str, subject: str) -> bool:
    return dataset not in chosen or any(same_subject(subject, s) for s in chosen[dataset])


def train_and_time(args, out_root: Path, device: torch.device, failed: List[dict]) -> None:
    chosen = parse_subjects(args.subjects)
    timer = Timer(device, args.repeats, args.warmup)
    for dataset in [d for d in DATASETS if d in args.datasets and (not chosen or d in chosen)]:
        runners = {}
        for model_id, build in (("proposed", lambda: ProposedRunner(args, dataset, device, out_root)),
                                ("correncoder", lambda: CorrEncoderRunner(args, dataset, device, out_root)),
                                ("respdiff", lambda: RespDiffRunner(args, dataset, device, out_root))):
            if model_id not in args.models:
                continue
            try:
                runners[model_id] = build()
            except Exception as exc:
                failed.append({"Dataset": dataset, "Model": model_id, "Subject": "-", "Error": repr(exc)})
                print(f"{model_id} {dataset}: could not be prepared ({exc})", flush=True)
        if not runners:
            continue
        # the folds: subjects every model has (pairs for the tests), without the MAE issue subjects
        keys = None
        names: Dict[str, str] = {}
        for runner in runners.values():
            subject_keys = {subject_key(s) for s in runner.subjects}
            names.update({subject_key(s): str(s) for s in runner.subjects})
            keys = subject_keys if keys is None else keys & subject_keys
        folds = sorted(k for k in keys if wanted(chosen, dataset, names[k])
                       and (args.all_subjects or not is_issue(dataset, names[k])))
        print(f"\n{dataset}: {len(folds)} folds ({', '.join(runners)}); device {device_name(device)}", flush=True)
        for index, key in enumerate(folds, start=1):
            for model_id, runner in runners.items():
                subject = next(s for s in runner.subjects if subject_key(s) == key)
                path = fold_path(out_root, model_id, dataset, subject)
                if path.exists() and not args.rerun:
                    continue
                print(f"\n[{time.strftime('%H:%M:%S')}] {dataset} fold {index}/{len(folds)} ({subject}): {model_id}",
                      flush=True)
                try:
                    record = runner.run_fold(subject, timer, args)
                except Exception as exc:
                    failed.append({"Dataset": dataset, "Model": model_id, "Subject": subject, "Error": repr(exc)})
                    print(f"  {model_id} {dataset} {subject}: FAILED ({exc})", flush=True)
                    release(device)
                    continue
                record.update({"Dataset": dataset, "Subject": str(subject), "Issue_Subject": is_issue(dataset, subject),
                               "Device": device_name(device), "PyTorch": torch.__version__,
                               "Finished": time.strftime("%Y-%m-%d %H:%M:%S")})
                write_json(path, record)
                for row in entries(record):
                    print(f"  {row['Model']:<24} training {row['Training_Seconds_per_Fold'] / 60.0:8.2f} min "
                          f"({row['Models_Trained']} model(s), {row['Epochs_Trained']} epochs, "
                          f"{row['Training_Seconds_per_Epoch']:.2f} s per epoch); inference "
                          f"{row['Inference_Ms_per_Window']:.3f} ms per window ({row['Test_Windows']} windows)",
                          flush=True)
        del runners
        release(device)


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
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    print(f"{NAME}: device {device_name(device)}; RespDiff official code, {args.respdiff_epochs} epochs"
          + (" (times of the stored run where there are)" if args.respdiff_from_run else "")
          + f"; results under {out_root}", flush=True)
    failed: List[dict] = []
    if not args.stats_only:
        train_and_time(args, out_root, device, failed)

    folds = stored_folds(out_root)
    if folds.empty:
        write_excel(out_root / f"{NAME}.xlsx", {"Failed": pd.DataFrame(failed)})
        raise SystemExit("No fold time stored yet.")
    folds = folds[folds["Dataset"].isin(args.datasets)]
    if not args.all_subjects:
        folds = folds[~folds["Issue_Subject"].astype(bool)]
    models = models_table(folds)
    descriptive = descriptive_table(folds)
    friedman, posthoc = statistics(folds)
    subject_set = "every fold" if args.all_subjects else "MAE issue subjects left out"
    settings = pd.DataFrame([
        ("Device", device_name(device)), ("PyTorch", torch.__version__), ("Python", platform.python_version()),
        ("Folds", f"{subject_set}; the statistics use the folds every model of a comparison set has (blocks)"),
        ("Training time per fold", "Proposed: the timed training loops (fit_model) of every model of the fold "
                                   "(ensemble: 261007 3 models, 261013 5 models with the weight decay candidates) or "
                                   "of m0 alone (single model); Deep Corr-Encoder: the training loop of "
                                   "train_one_model of 261106 (up to 200 epochs, early stopping); "
                                   f"RespDiff: train_fold of the official code ({args.respdiff_epochs} epochs)"
                                   + ("; RespDiff from the stored official run where it has the fold "
                                      f"({args.respdiff_run_root})" if args.respdiff_from_run else "")),
        ("Training time per epoch", "training time of the fold / epochs trained (ensemble: all its models' epochs)"),
        ("Peak GPU memory", "largest GPU memory held by tensors while the fold's models were trained (ensemble: the "
                            "largest of its models)"),
        ("Inference time per window", f"every test window of the held-out subject in the batches of each run; median "
                                      f"of {args.repeats} runs (RespDiff {args.respdiff_repeats}) after {args.warmup} "
                                      "warm-up run(s) per model and dataset (RespDiff: one batch); Proposed 10 s "
                                      "windows (batch 48, ensemble = 3 members averaged), Deep Corr-Encoder 10 s "
                                      "windows (125 Hz, batch 32, AMP on the GPU), RespDiff 5 s segments (batch 64, "
                                      "DDPM 50 steps x 100 samples)"),
        ("Statistics", "Friedman test for model comparisons (folds as blocks); post-hoc two-sided Wilcoxon signed-rank "
                       "tests between every two models, Bonferroni correction (p x number of pairs, at most 1); "
                       "p < 0.05 (*), p < 0.01 (**), ns otherwise"),
        ("Comparison sets", "; ".join(f"{k}: {', '.join(v)}" for k, v in COMPARISON_SETS.items())),
        ("GPU settings per model", "; ".join(f"{k}: {v}" for k, v in BACKENDS.items())),
        ("Scripts", f"{SCRIPTS['261007']}, {SCRIPTS['261013']}, {CORRENCODER_SCRIPT}, {RESPDIFF_SCRIPT} "
                    f"(official RespDiff, {args.respdiff_variant}, {args.respdiff_epochs} epochs)"),
        ("MAE issue subjects", "; ".join(f"{d} {', '.join(ISSUE_SUBJECTS[d])}" for d in DATASETS)),
    ], columns=["Item", "Value"])
    folds_out = folds.sort_values(["Dataset", "Subject", "Model"]).reset_index(drop=True)
    for name, frame in (("Models", models), ("Folds", folds_out), ("Descriptive", descriptive),
                        ("Friedman", friedman), ("Posthoc", posthoc)):
        frame.to_csv(out_root / f"{name}.csv", index=False, encoding="utf-8-sig")  # first: kept if Excel fails
    path = write_excel(out_root / f"{NAME}.xlsx", {"Models": models, "Descriptive": descriptive,
                                                   "Friedman": friedman, "Posthoc": posthoc, "Folds": folds_out,
                                                   "Failed": pd.DataFrame(failed, columns=["Dataset", "Model",
                                                                                           "Subject", "Error"]),
                                                   "Settings": settings})

    print(f"\nModels:")
    for row in models.itertuples(index=False):
        print(f"  {row.Model:<24} {row.Parameters:>12,} parameters, {row.Models_Trained_per_Fold} model(s) per fold, "
              f"epochs {row.Epochs_Configured_per_Model} (trained {row.Epochs_Trained_per_Fold})")
    print(f"\nResults ({subject_set}):")
    for row in descriptive.itertuples(index=False):
        if "no test" not in row.Measure:
            print(f"  {row.Dataset:<13} {row.Measure:<34} {row.Model:<24} n {row.N_Folds:3d}: {row.Mean_SD} "
                  f"(median {row.Median_IQR})")
    print("\nFriedman / post-hoc Wilcoxon (Bonferroni):")
    for row in friedman.itertuples(index=False):
        print(f"  [{row.Comparison_Set}] {row.Dataset:<13} {row.Measure:<34} n {row.N_Folds:3d}: chi2 "
              f"{row.Chi_Square:.2f}, p {row.P:.3g} {row.Significance}")
        part = posthoc[(posthoc.Comparison_Set == row.Comparison_Set) & (posthoc.Dataset == row.Dataset)
                       & (posthoc.Measure == row.Measure)]
        for r in part.itertuples(index=False):
            print(f"      {r.Model_A} vs {r.Model_B}: p {r.P:.3g}, Bonferroni {r.P_Bonferroni:.3g} {r.Significance}")
    print(f"\n{len(failed)} failed; tables: {path or 'the CSV files'} (CSV files in {out_root})")


if __name__ == "__main__":
    main()

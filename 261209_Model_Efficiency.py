# -*- coding: utf-8 -*-
r"""261209_Model_Efficiency: training and inference efficiency of the proposed model (RRWaveNet), the Deep
Corr-Encoder (paper version) and RespDiff, measured anew on one device, fold by fold, with each model's own LOSOCV
code and settings, and compared statistically.

  1. Training time per fold: every model is trained on every LOSOCV fold (the held-out subject = the fold) with its
     own training protocol, and the training is timed.
  2. Inference time per window: the model just trained is run on the held-out subject's test windows (its own test
     windows) and the time per window is measured.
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
  Deep Corr-Encoder     261107_DeepCorrencoder_PaperVersion_v1 (Davies & Mandic): the authors' loop, 80 epochs, batch
                        30, Adam 1e-3, no validation.
  RespDiff              260519_RespDiff_AllDatasets_v3, Baseline (low-band PPG), speed preset balanced (as the
                        comparison: preset_balanced_e90_ss80_ve2_tr2_va2_te1_mtr240_mva160), through
                        261108_RespDiff_CapnoBase_Baseline_v3.py (v3's model, preprocessing, losses, training and
                        sampling unchanged; it reads every dataset): AdamW, up to 90 epochs, validation every 2 epochs,
                        early stopping, AMP on the GPU, 80 DDPM sampling steps.
  Every model also gets the global GPU settings of its own run before it is trained and timed (RRWaveNet: cuDNN
  benchmark on; Deep Corr-Encoder: PyTorch defaults; RespDiff: cuDNN benchmark and TF32 on, as v3's set_seed).

What is timed
  Training time of a fold (s), the device synchronised before and after
    Proposed           the training loop (fit_model of the version: epochs with their validation and checkpoints) of
                       every model of the fold, summed; (single model) that of m0 alone. Not timed: reading the data,
                       building the window datasets, testing and scoring after training.
    Deep Corr-Encoder  train_fold of 261107 (the authors' loop with its per-epoch test-loss log).
    RespDiff           train_one_mode of v3 (window arrays, training with validation and early stopping, best
                       checkpoint reloaded) with its test sampling taken out (timed apart as the inference).
  Inference time per window (ms): the trained model on every test window of the held-out subject, in the batches of
    its run - inputs to the device, forward pass (RespDiff: the 80-step sampling), outputs back to the CPU; median of
    --repeats runs (default 3) after an untimed warm-up before the first fold of every model and dataset.
      Proposed           10 s windows without overlap (640 samples, 64 Hz), batch 48
      Deep Corr-Encoder  9.6 s windows shifted by 1 s (288 samples, 30 Hz), batch 512
      RespDiff           32 s windows shifted by 16 s (125 / 200 Hz), batch 32
    Inference_Seconds_per_Recording_Minute (tables only) = ms per window / 1000 x 60 / window shift.

Folds: the subjects every model has, without the MAE issue subjects of the final results (CapnoBase 0115, BIDMC 27,
STEAM2 12_YJJ, 22_LMS, 26_CKK; --all-subjects trains and compares them too). Every model still trains on all the
other subjects of the dataset, as in its run. The order is fold by fold (Proposed, Deep Corr-Encoder, RespDiff on the
same fold one after the other), STEAM2, BIDMC, CapnoBase.
Resume: every finished fold and model is saved at once (Fold_Times\); a run started again skips them and goes on
(--rerun trains them again). A fold stopped in the middle is trained again from its start.

Outputs (D:\PPG2RSP_RRWaveNet_Inspired\261209_Model_Efficiency)
  261209_Model_Efficiency.xlsx
    Descriptive   per dataset (and all datasets), model and measure: folds, mean +- SD, median [Q1, Q3]
    Friedman      per comparison set, dataset and measure: models, folds, chi-square, p, significance
    Posthoc       every two models: Wilcoxon W, p, Bonferroni-corrected p (x number of pairs), significance, median
                  difference, folds where each is lower
    Folds         every fold and model: training time, models and epochs trained, inference ms per window, windows
    Failed        folds and models that failed (with the error)
    Settings      device, PyTorch, scripts, protocols
  Folds.csv, Descriptive.csv, Friedman.csv, Posthoc.csv
  Fold_Times\{model}\{Dataset}\{subject}.json   one per finished fold and model (resume)
  Runs\                                          the runs of the training (models, logs), kept apart from the earlier
                                                 results
Comparison sets: "Proposed = ensemble" (Proposed (ensemble), Deep Corr-Encoder, RespDiff) and "Proposed = single
model" (Proposed (single model), Deep Corr-Encoder, RespDiff), each with its own Friedman test and post-hoc tests.

Run: python 261209_Model_Efficiency.py     (Spyder: runfile(...), no options needed; on the GPU of the runs)
     The full run trains every fold of the three models (as their LOSOCV runs did) and takes long; it can be stopped
     and started again.
Options: --datasets, --models proposed correncoder respdiff, --subjects Dataset:Subject ..., --all-subjects, --rerun,
  --stats-only (statistics of the stored fold times only), --repeats, --warmup, --cpu, --gpu, --script-261007,
  --script-261013, --correncoder-script, --respdiff-script, --respdiff-cache-root, --capnobase-path, --bidmc-path,
  --steam2-ppg-dir, --steam2-rsp-dir, --output-root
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

# Labels of the compared entries and the comparison sets
ENSEMBLE, SINGLE = "Proposed (ensemble)", "Proposed (single model)"
CORRENCODER, RESPDIFF = "Deep Corr-Encoder", "RespDiff"
LABEL_ORDER = (ENSEMBLE, SINGLE, CORRENCODER, RESPDIFF)
COMPARISON_SETS = {"Proposed = ensemble": (ENSEMBLE, CORRENCODER, RESPDIFF),
                   "Proposed = single model": (SINGLE, CORRENCODER, RESPDIFF)}
MEASURES = {"Training_Seconds_per_Fold": "Training time per fold (s)",
            "Inference_Ms_per_Window": "Inference time per window (ms)"}

# Proposed (RRWaveNet): the code of the final results
SCRIPTS = {"261007": "261007_RRWaveNet_Ensemble_NoEvent.py", "261013": "261013_RRWaveNet_Adult_SubjectVal_WD.py"}
SOURCE = {"CapnoBase": "261007", "BIDMC": "261013", "STEAM2": "261013"}
RR_KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam2"}
VARIANT_261007 = "full"
WINDOW = "w10s_nonoverlap"
PROPOSED_WINDOW_SEC, PROPOSED_SHIFT_SEC = 10.0, 10.0

# Deep Corr-Encoder (261107 paper version)
CORRENCODER_SCRIPT = "261107_DeepCorrencoder_PaperVersion_v1.py"
CORRENCODER_ROOT = WORKSPACE / "261107_DeepCorrencoder_PaperVersion_v1"

# RespDiff v3 (Baseline) through the 261108 script (v3's code; reads every dataset)
RESPDIFF_SCRIPT = "261108_RespDiff_CapnoBase_Baseline_v3.py"
RESPDIFF_V3_ROOT = Path(r"D:\STEAM\Multimodal_prediction\PPG-RSP\Results\Waveform\Hilbert_OpenDataset"
                        r"\RespDiff_AllDatasets_v3")  # its preprocessing cache is read (never written)
RD_KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam"}
RESPDIFF_MODE = "baseline"
RESPDIFF_SPEED_PRESET = "balanced"

# Global GPU settings of each model's own run (set before it is trained and timed)
BACKENDS = {
    "proposed": {"benchmark": True, "deterministic": False, "matmul_tf32": False, "cudnn_tf32": True,
                 "precision": "highest"},  # set_seed of 261007 / 261013 (cuDNN benchmark), PyTorch defaults otherwise
    "correncoder": {"benchmark": False, "deterministic": False, "matmul_tf32": False, "cudnn_tf32": True,
                    "precision": "highest"},  # 261107: PyTorch defaults
    "respdiff": {"benchmark": True, "deterministic": False, "matmul_tf32": True, "cudnn_tf32": True,
                 "precision": "high"},  # set_seed of v3 (deterministic=False)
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
    """Inference timing: an untimed warm-up before the first fold of every model and dataset, then --repeats timed
    runs (median)."""

    def __init__(self, device: torch.device, repeats: int, warmup: int):
        self.device, self.repeats, self.warmup = device, repeats, warmup
        self.warmed: set = set()

    def __call__(self, key: Tuple[str, str], run: Callable[[], None]) -> Tuple[float, List[float]]:
        if key not in self.warmed:
            for _ in range(max(0, int(self.warmup))):
                run()
            sync(self.device)
            self.warmed.add(key)
        seconds = timed_runs(run, self.device, self.repeats)
        return float(np.median(seconds)), seconds


# ===========================================================================
# Proposed (RRWaveNet): 261007 / 261013
# ===========================================================================

class ProposedRunner:
    """The fold protocol of the final results' code, with its training loop (fit_model) timed."""

    def __init__(self, args, dataset: str, device: torch.device, out_root: Path):
        self.dataset, self.device = dataset, device
        self.source = SOURCE[dataset]
        self.key = RR_KEYS[dataset]
        script = find_script(SCRIPTS[self.source], args.script_261007 if self.source == "261007" else
                             args.script_261013)
        self.script = script
        mod = self.mod = load_script(script)
        for key, field, value in (("capnobase", "data_path", args.capnobase_path),
                                  ("bidmc", "data_path", args.bidmc_path),
                                  ("steam2", "ppg_dir", args.steam2_ppg_dir), ("steam2", "rsp_dir", args.steam2_rsp_dir)):
            if value:
                mod.DATASET_CONFIGS[key][field] = str(value)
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
                started = time.perf_counter()
                history = original(*a, **k)
                sync(fit_device)
                mod._efficiency_calls.append({"Checkpoint": str(checkpoint),
                                              "Seconds": time.perf_counter() - started,
                                              "Epochs": int(len(history)), "Train_Windows": int(len(loader.dataset))})
                return history

            mod.fit_model = timed_fit_model
        print(f"\nProposed {dataset}: reading the data with {script.name} ({self.source})", flush=True)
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

    def run_fold(self, subject: str, timer: Timer) -> dict:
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
        windows = int(len(inputs))
        parameters = int(sum(p.numel() for p in members[0].parameters()))
        record = {
            "Model_ID": "proposed", "Code": f"{self.script.name} ({self.source})",
            "Chosen_Variant": chosen.name, "Trainings": trained,
            "Training_Seconds_Ensemble": float(sum(c["Seconds"] for c in trained)),
            "Training_Seconds_Single": float(single[0]["Seconds"]),
            "Models_Trained_Ensemble": len(trained), "Epochs_Single": int(single[0]["Epochs"]),
            "Epochs_Ensemble": int(sum(c["Epochs"] for c in trained)),
            "Train_Windows": int(single[0]["Train_Windows"]), "Test_Windows": windows,
            "Window_Sec": PROPOSED_WINDOW_SEC, "Window_Shift_Sec": PROPOSED_SHIFT_SEC, "Inference_Batch": batch,
            "Inference_Seconds_Single": single_seconds, "Inference_Runs_Single": single_runs,
            "Inference_Seconds_Ensemble": ensemble_seconds, "Inference_Runs_Ensemble": ensemble_runs,
            "Parameters_Single": parameters, "Parameters_Ensemble": parameters * len(members),
        }
        del members, inputs, test
        release(device)
        return record


# ===========================================================================
# Deep Corr-Encoder (261107 paper version)
# ===========================================================================

class CorrEncoderRunner:
    def __init__(self, args, dataset: str, device: torch.device):
        self.dataset, self.device = dataset, device
        self.script = find_script(CORRENCODER_SCRIPT, args.correncoder_script, [CORRENCODER_ROOT])
        ce = self.ce = load_script(self.script)
        for key, field, value in (("capnobase", "data_path", args.capnobase_path),
                                  ("bidmc", "data_path", args.bidmc_path),
                                  ("steam2", "ppg_dir", args.steam2_ppg_dir), ("steam2", "rsp_dir", args.steam2_rsp_dir)):
            if value:
                ce.DATASET_CONFIGS[key][field] = str(value)
        self.epochs = int(args.test_epochs or ce.num_epochs)
        print(f"\nDeep Corr-Encoder {dataset}: reading the data with {self.script.name}", flush=True)
        self.data, _ = ce.load_dataset(RR_KEYS[dataset])
        self.subjects = sorted(self.data)
        self.segments = {}
        for subject in self.subjects:
            x, y = ce.training_segments(self.data[subject])
            self.segments[subject] = (ce.scale(x, ce.PPG_RANGE)[0], ce.scale(y, ce.REFERENCE_RANGE)[0])

    def run_fold(self, subject: str, timer: Timer) -> dict:
        ce, device = self.ce, self.device
        set_backend("correncoder")
        train_subjects = [s for s in self.subjects if s != subject]
        trainX = np.concatenate([self.segments[s][0] for s in train_subjects])
        trainy = np.concatenate([self.segments[s][1] for s in train_subjects])
        testX, testy = self.segments[subject]
        sync(device)
        started = time.perf_counter()
        model, _ = ce.train_fold(trainX, trainy, testX, testy, self.epochs, device)
        sync(device)
        training_seconds = time.perf_counter() - started
        windows = []
        for recording in self.data[subject]:
            starts = ce.test_starts(len(recording["ppg"]))
            if starts:
                stack = np.stack([recording["ppg"][s:s + ce.SEGMENT_LEN] for s in starts])
                windows.append(torch.from_numpy(ce.scale(stack, ce.PPG_RANGE)[0][:, None, :].astype("float32")))
        if not windows:
            raise RuntimeError("no test window")
        model.eval()
        batch = int(ce.PREDICT_BATCH)

        def run() -> None:
            with torch.no_grad():  # predict() of 261107, recording by recording
                for recording_windows in windows:
                    for x in batched(recording_windows, batch):
                        model(x.to(device))[:, 0, :].cpu()

        seconds, runs = timer((CORRENCODER, self.dataset), run)
        record = {
            "Model_ID": "correncoder", "Code": self.script.name, "Training_Seconds": float(training_seconds),
            "Epochs": self.epochs, "Train_Windows": int(len(trainX)), "Test_Windows": int(sum(len(w) for w in windows)),
            "Window_Sec": ce.SEGMENT_LEN / float(ce.CORR_FS), "Window_Shift_Sec": ce.TEST_HOP / float(ce.CORR_FS),
            "Inference_Batch": batch, "Inference_Seconds": seconds, "Inference_Runs": runs,
            "Parameters": int(sum(p.numel() for p in model.parameters())),
        }
        del model, windows
        release(device)
        return record


# ===========================================================================
# RespDiff v3 (Baseline)
# ===========================================================================

class RespDiffRunner:
    def __init__(self, args, dataset: str, device: torch.device, out_root: Path):
        self.dataset, self.device = dataset, device
        self.key = RD_KEYS[dataset]
        self.script = find_script(RESPDIFF_SCRIPT, args.respdiff_script)
        rd = self.rd = load_script(self.script)
        # the device of this run (v3 picks cuda:0 at import)
        rd.device = device
        rd.AMP_ENABLED = bool(rd.USE_AMP and device.type == "cuda")
        rd.PIN_MEMORY = device.type == "cuda"
        for key, field, value in (("capnobase", "data_path", args.capnobase_path),
                                  ("bidmc", "data_path", args.bidmc_path),
                                  ("steam", "ppg_dir", args.steam2_ppg_dir), ("steam", "rsp_dir", args.steam2_rsp_dir)):
            if value:
                rd.DATASET_CONFIGS[key][field] = str(value)
        saved_argv = sys.argv
        try:
            sys.argv = [str(self.script), "--speed-preset", RESPDIFF_SPEED_PRESET]
            rargs = rd.parse_args()
        finally:
            sys.argv = saved_argv
        rargs = rd.apply_speed_preset(rargs)
        if args.test_epochs:
            rargs.epochs = int(args.test_epochs)
        if args.test_sample_steps:
            rargs.sample_steps = int(args.test_sample_steps)
        self.rargs = rargs
        self.cfg = rd.get_mode_config(RESPDIFF_MODE, rargs)
        cache = os.path.join(str(args.respdiff_cache_root), rd.DATASET_CONFIGS[self.key]["save_name"],
                             "Processed_Subject_Cache")
        if cache not in rd.CACHE_READ_DIRS:
            rd.CACHE_READ_DIRS.append(cache)  # v3's preprocessing cache, read only (the same windows, faster)
        self.dirs = rd.prepare_output_dirs(str(out_root / "Runs" / "RespDiff_v3"), self.key, rargs)
        print(f"\nRespDiff {dataset}: reading the data with {self.script.name} (v3 cache read from {cache})",
              flush=True)
        self.data = rd.load_dataset(self.key, self.dirs)
        self.subjects = sorted(self.data)

    def run_fold(self, subject: str, timer: Timer) -> dict:
        rd, device, cfg = self.rd, self.device, self.cfg
        set_backend("respdiff")
        train_subjects, val_subjects = rd.split_train_val_subjects(self.subjects, subject, val_ratio=rd.VAL_RATIO,
                                                                   min_val_subjects=rd.MIN_VAL_SUBJECTS)
        original = rd.sample_loader
        rd.sample_loader = lambda model, loader, sample_steps: (np.empty(0, np.float32), np.empty(0, np.float32))
        try:
            sync(device)
            started = time.perf_counter()
            output = rd.train_one_mode(self.key, subject, self.data, train_subjects, val_subjects, RESPDIFF_MODE,
                                       self.dirs, self.rargs)
            sync(device)
            training_seconds = time.perf_counter() - started
        finally:
            rd.sample_loader = original
        model = rd.build_model(RESPDIFF_MODE, self.rargs)
        model.load_state_dict(rd.load_state_dict_compat(output["model_path"]))
        model.eval()
        x_test, _ = rd.build_xy(self.data, [subject], RESPDIFF_MODE, window_step=cfg["test_window_step"],
                                max_windows_per_subject=cfg["max_test_windows_per_subject"])
        inputs = torch.from_numpy(x_test)
        batch, steps = int(cfg["batch_size"]), int(cfg["sample_steps"])

        def run() -> None:
            with torch.no_grad():  # sample_loader of v3
                for x in batched(inputs, batch):
                    model.sample(x.to(device), sample_steps=steps).squeeze(1).float().cpu()

        seconds, runs = timer((RESPDIFF, self.dataset), run)
        train_windows = int(sum(len(rd.build_window_indices(len(self.data[s]["label"]), step=cfg["train_window_step"],
                                                             max_windows=cfg["max_train_windows_per_subject"]))
                                for s in train_subjects))
        fs = int(self.data[subject]["fs"])
        record = {
            "Model_ID": "respdiff", "Code": f"{self.script.name} (v3 Baseline, preset {RESPDIFF_SPEED_PRESET})",
            "Training_Seconds": float(training_seconds), "Epochs": int(len(output["history"]["train_total"])),
            "Best_Epoch": int(output["best_epoch"]), "Train_Windows": train_windows,
            "Test_Windows": int(len(inputs)), "Window_Sec": float(rd.WINDOW_SEC), "Window_Shift_Sec": float(rd.STRIDE_SEC),
            "Sampling_Steps": steps, "Fs_Hz": fs, "Inference_Batch": batch, "Inference_Seconds": seconds,
            "Inference_Runs": runs, "Parameters": int(output["trainable_params"]),
        }
        del model, inputs, x_test
        release(device)
        return record


# ===========================================================================
# Fold records -> tables
# ===========================================================================

def fold_path(out_root: Path, model_id: str, dataset: str, subject: str) -> Path:
    return out_root / "Fold_Times" / model_id / dataset / f"{safe_name(subject)}.json"


def entries(record: dict) -> List[dict]:
    """The compared entries of one stored fold record (Proposed: ensemble and single model)."""
    base = {"Dataset": record["Dataset"], "Subject": record["Subject"], "Issue_Subject": record["Issue_Subject"],
            "Device": record.get("Device", ""), "Window_Sec": record["Window_Sec"],
            "Window_Shift_Sec": record["Window_Shift_Sec"], "Test_Windows": record["Test_Windows"],
            "Train_Windows": record.get("Train_Windows")}
    out = []
    if record["Model_ID"] == "proposed":
        for label, suffix, models in ((ENSEMBLE, "Ensemble", record["Models_Trained_Ensemble"]), (SINGLE, "Single", 1)):
            out.append({**base, "Model": label, "Training_Seconds_per_Fold": record[f"Training_Seconds_{suffix}"],
                        "Models_Trained": models, "Epochs_Trained": record[f"Epochs_{suffix}"],
                        "Inference_Seconds_Fold": record[f"Inference_Seconds_{suffix}"],
                        "Parameters": record[f"Parameters_{suffix}"]})
    else:
        label = CORRENCODER if record["Model_ID"] == "correncoder" else RESPDIFF
        out.append({**base, "Model": label, "Training_Seconds_per_Fold": record["Training_Seconds"],
                    "Models_Trained": 1, "Epochs_Trained": record["Epochs"],
                    "Inference_Seconds_Fold": record["Inference_Seconds"], "Parameters": record["Parameters"]})
    for row in out:
        windows = max(1, int(row["Test_Windows"]))
        row["Inference_Ms_per_Window"] = row["Inference_Seconds_Fold"] / windows * 1000.0
        row["Inference_Seconds_per_Recording_Minute"] = (row["Inference_Ms_per_Window"] / 1000.0 * 60.0
                                                         / float(row["Window_Shift_Sec"]))
    return out


def stored_folds(out_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((out_root / "Fold_Times").glob("*/*/*.json")):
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


def descriptive_table(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, frame in groups(folds):
        for measure, title in MEASURES.items():
            for label in LABEL_ORDER:
                part = frame[frame["Model"] == label]
                if part.empty:
                    continue
                rows.append({"Dataset": group, "Measure": title, "Model": label,
                             **describe(part[measure], 2 if measure.startswith("Inference") else 1)})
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
            for measure, title in MEASURES.items():
                table = part.pivot_table(index="Block", columns="Model", values=measure, aggfunc="first")
                present = [m for m in models if m in table.columns]
                table = table[present].dropna()
                n = int(len(table))
                chi2 = p = float("nan")
                if len(present) >= 3 and n >= 2:
                    try:
                        chi2, p = (float(x) for x in friedmanchisquare(*[table[m].to_numpy(float) for m in present]))
                    except ValueError:
                        pass
                friedman_rows.append({"Comparison_Set": set_name, "Dataset": group, "Measure": title,
                                      "Models": " vs ".join(present), "N_Folds": n, "Chi_Square": chi2, "P": p,
                                      "Significance": significance(p),
                                      **{f"Median {m}": float(table[m].median()) if n else float("nan")
                                         for m in present}})
                pairs = list(itertools.combinations(present, 2))
                for a, b in pairs:
                    x, y = table[a].to_numpy(float), table[b].to_numpy(float)
                    w = pw = float("nan")
                    if n >= 1 and np.any(x != y):
                        try:
                            w, pw = (float(v) for v in wilcoxon(x, y, alternative="two-sided"))
                        except ValueError:
                            pass
                    adjusted = min(1.0, pw * len(pairs)) if np.isfinite(pw) else float("nan")
                    posthoc_rows.append({"Comparison_Set": set_name, "Dataset": group, "Measure": title,
                                         "Model_A": a, "Model_B": b, "N_Folds": n, "Wilcoxon_W": w, "P": pw,
                                         "Pairs": len(pairs), "P_Bonferroni": adjusted,
                                         "Significance": significance(adjusted),
                                         "Median_A": float(np.median(x)) if n else float("nan"),
                                         "Median_B": float(np.median(y)) if n else float("nan"),
                                         "Median_Difference_A_minus_B": float(np.median(x - y)) if n else float("nan"),
                                         "Folds_A_Lower": int(np.sum(x < y)), "Folds_B_Lower": int(np.sum(y < x))})
    return pd.DataFrame(friedman_rows), pd.DataFrame(posthoc_rows)


# ===========================================================================
# Main
# ===========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Training time per fold and inference time per window of the proposed "
                                            "model, the Deep Corr-Encoder and RespDiff, with Friedman and Bonferroni-"
                                            "corrected Wilcoxon tests")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--models", nargs="+", choices=list(MODEL_IDS), default=list(MODEL_IDS))
    p.add_argument("--subjects", nargs="+", default=None, help="Dataset:Subject (default: every fold)")
    p.add_argument("--all-subjects", action="store_true", help="the MAE issue subjects' folds too")
    p.add_argument("--rerun", action="store_true", help="train folds again that are stored")
    p.add_argument("--stats-only", action="store_true", help="statistics of the stored fold times only")
    p.add_argument("--repeats", type=int, default=3, help="timed inference runs per fold (median; default 3)")
    p.add_argument("--warmup", type=int, default=1, help="untimed inference runs before the first fold of every "
                                                         "model and dataset (default 1)")
    p.add_argument("--cpu", action="store_true", help="train and time on the CPU")
    p.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    p.add_argument("--script-261007", type=Path, default=None)
    p.add_argument("--script-261013", type=Path, default=None)
    p.add_argument("--correncoder-script", type=Path, default=None)
    p.add_argument("--respdiff-script", type=Path, default=None, help=f"default: {RESPDIFF_SCRIPT}")
    p.add_argument("--respdiff-cache-root", type=Path, default=RESPDIFF_V3_ROOT,
                   help="results folder of RespDiff v3 whose preprocessing cache is read")
    p.add_argument("--capnobase-path", type=Path, default=None)
    p.add_argument("--bidmc-path", type=Path, default=None)
    p.add_argument("--steam2-ppg-dir", type=Path, default=None)
    p.add_argument("--steam2-rsp-dir", type=Path, default=None)
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--test-epochs", type=int, default=None, help=argparse.SUPPRESS)  # code test only
    p.add_argument("--test-sample-steps", type=int, default=None, help=argparse.SUPPRESS)  # code test only
    return p.parse_args(list(sys.argv[1:] if argv is None else argv))


def wanted(chosen: Dict[str, List[str]], dataset: str, subject: str) -> bool:
    return dataset not in chosen or any(same_subject(subject, s) for s in chosen[dataset])


def train_and_time(args, out_root: Path, device: torch.device, failed: List[dict]) -> None:
    chosen = parse_subjects(args.subjects)
    timer = Timer(device, args.repeats, args.warmup)
    for dataset in [d for d in DATASETS if d in args.datasets and (not chosen or d in chosen)]:
        runners = {}
        for model_id, build in (("proposed", lambda: ProposedRunner(args, dataset, device, out_root)),
                                ("correncoder", lambda: CorrEncoderRunner(args, dataset, device)),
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
                    record = runner.run_fold(subject, timer)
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
                    print(f"  {row['Model']:<24} training {row['Training_Seconds_per_Fold'] / 60.0:7.2f} min "
                          f"({row['Models_Trained']} model(s), {row['Epochs_Trained']} epochs); inference "
                          f"{row['Inference_Ms_per_Window']:.3f} ms per window ({row['Test_Windows']} windows)",
                          flush=True)
        del runners
        release(device)


def write_excel(path: Path, sheets: Dict[str, pd.DataFrame]) -> Path:
    try:
        with pd.ExcelWriter(path) as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name, index=False)
        return path
    except PermissionError:  # open in Excel: written next to it
        return write_excel(path.with_name(f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}"), sheets)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    print(f"{NAME}: device {device_name(device)}; results under {out_root}", flush=True)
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
    descriptive = descriptive_table(folds)
    friedman, posthoc = statistics(folds)
    subject_set = "every fold" if args.all_subjects else "MAE issue subjects left out"
    settings = pd.DataFrame([
        ("Device", device_name(device)), ("PyTorch", torch.__version__), ("Python", platform.python_version()),
        ("Folds", f"{subject_set}; the statistics use the folds every model of a comparison set has (blocks)"),
        ("Training time per fold", "Proposed: the timed training loops (fit_model) of every model of the fold "
                                   "(ensemble: 261007 3 models, 261013 5 models with the weight decay candidates) or "
                                   "of m0 alone (single model); Deep Corr-Encoder: train_fold of 261107 (80 epochs); "
                                   "RespDiff: train_one_mode of v3 without its test sampling"),
        ("Inference time per window", f"every test window of the held-out subject in the batches of each run; median "
                                      f"of {args.repeats} runs after {args.warmup} warm-up run(s) per model and "
                                      "dataset; Proposed 10 s windows (batch 48, ensemble = 3 members averaged), Deep "
                                      "Corr-Encoder 9.6 s windows every 1 s (batch 512), RespDiff 32 s windows every "
                                      "16 s (batch 32, 80 sampling steps)"),
        ("Statistics", "Friedman test for model comparisons (folds as blocks); post-hoc two-sided Wilcoxon signed-rank "
                       "tests between every two models, Bonferroni correction (p x number of pairs, at most 1); "
                       "p < 0.05 (*), p < 0.01 (**), ns otherwise"),
        ("Comparison sets", "; ".join(f"{k}: {', '.join(v)}" for k, v in COMPARISON_SETS.items())),
        ("GPU settings per model", "; ".join(f"{k}: {v}" for k, v in BACKENDS.items())),
        ("Scripts", f"{SCRIPTS['261007']}, {SCRIPTS['261013']}, {CORRENCODER_SCRIPT}, {RESPDIFF_SCRIPT} "
                    f"(v3 Baseline, preset {RESPDIFF_SPEED_PRESET})"),
        ("MAE issue subjects", "; ".join(f"{d} {', '.join(ISSUE_SUBJECTS[d])}" for d in DATASETS)),
    ], columns=["Item", "Value"])
    folds_out = folds.sort_values(["Dataset", "Subject", "Model"]).reset_index(drop=True)
    path = write_excel(out_root / f"{NAME}.xlsx", {"Descriptive": descriptive, "Friedman": friedman,
                                                   "Posthoc": posthoc, "Folds": folds_out,
                                                   "Failed": pd.DataFrame(failed, columns=["Dataset", "Model",
                                                                                           "Subject", "Error"]),
                                                   "Settings": settings})
    for name, frame in (("Folds", folds_out), ("Descriptive", descriptive), ("Friedman", friedman),
                        ("Posthoc", posthoc)):
        frame.to_csv(out_root / f"{name}.csv", index=False, encoding="utf-8-sig")

    print(f"\nResults ({subject_set}):")
    for row in descriptive.itertuples(index=False):
        if "no test" not in row.Measure:
            print(f"  {row.Dataset:<13} {row.Measure:<32} {row.Model:<24} n {row.N_Folds:3d}: {row.Mean_SD} "
                  f"(median {row.Median_IQR})")
    print("\nFriedman / post-hoc Wilcoxon (Bonferroni):")
    for row in friedman.itertuples(index=False):
        print(f"  [{row.Comparison_Set}] {row.Dataset:<13} {row.Measure:<32} n {row.N_Folds:3d}: chi2 "
              f"{row.Chi_Square:.2f}, p {row.P:.3g} {row.Significance}")
        part = posthoc[(posthoc.Comparison_Set == row.Comparison_Set) & (posthoc.Dataset == row.Dataset)
                       & (posthoc.Measure == row.Measure)]
        for r in part.itertuples(index=False):
            print(f"      {r.Model_A} vs {r.Model_B}: p {r.P:.3g}, Bonferroni {r.P_Bonferroni:.3g} {r.Significance}")
    print(f"\n{len(failed)} failed; table: {path}")


if __name__ == "__main__":
    main()

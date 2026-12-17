# -*- coding: utf-8 -*-
r"""261215_Training_Time_Comparison: training time of the proposed model (RRWaveNet, single model), the Deep
Corr-Encoder and RespDiff, from the runs as they recorded it - nothing is trained or run - compared per dataset, every
model as one model trained per fold (single-model basis). The Deep Corr-Encoder in two versions, each compared on its
own (one run gives both):
  261106 v1   261106_DeepCorrencoder_PaperStyle_All (CorrEncoderNet 01_low, 0.1202 M), trained on STEAM2 only
  261107 v1   261107_DeepCorrencoder_PaperVersion_v1 (the model of Davies & Mandic, 18,441 parameters), all datasets

Why a script of its own: the Deep Corr-Encoder of 261106 v1 was trained on STEAM2 only, and RespDiff has no finished
STEAM2 fold yet. A comparison on the folds all three models have (261209_Model_Time_Comparison) therefore has no 261106
v1 fold at all. Here every dataset is compared on the folds the models that have it share:
  with 261106 v1
    STEAM2      Proposed (single model) vs Deep Corr-Encoder (261106 v1)           (RespDiff: none yet)
    BIDMC       Proposed (single model) vs RespDiff                                (no 261106 v1 Deep Corr-Encoder)
    CapnoBase   Proposed (single model) vs RespDiff                                (no 261106 v1 Deep Corr-Encoder)
  with 261107 v1
    STEAM2      Proposed (single model) vs Deep Corr-Encoder (261107 v1)           (RespDiff: none yet)
    BIDMC       Proposed (single model) vs Deep Corr-Encoder (261107 v1) vs RespDiff
    CapnoBase   Proposed (single model) vs Deep Corr-Encoder (261107 v1) vs RespDiff
and RespDiff joins STEAM2 by itself once it has finished STEAM2 folds (run this again).

Measures
  Training time per fold (s)   the training of one LOSOCV fold as the run recorded it (below)
  Training time per epoch (s)  training time of the fold / epochs trained; not for the Deep Corr-Encoder of 261106 v1:
                               it does not record the epochs it trained (261107 v1: always 80 epochs)
  Statistics, per dataset: Friedman test for model comparisons (folds as blocks) when three models have the dataset;
  post-hoc (or, with two models, the only) Wilcoxon signed-rank tests (two-sided) between every two models with
  Bonferroni correction (p x number of pairs); significance p < 0.05 (*) and p < 0.01 (**). Models: Proposed (single
  model), the Deep Corr-Encoder of the version, RespDiff - those the dataset has.

Models and what is read (D:\PPG2RSP_RRWaveNet_Inspired)
  Proposed (RRWaveNet)  the final results: CapnoBase 261007_RRWaveNet_NoEvent_v1 (261007_RRWaveNet_Ensemble_NoEvent,
                        full, members m0-m2); BIDMC and STEAM2 261013_RRWavNet_STEAM_BIDMC_v1
                        (261013_RRWaveNet_Adult_SubjectVal_WD: m0 with every weight decay candidate 0.01 / 0.1 / 1, the
                        one chosen in WD_Selection, m1 and m2 with it). Single model: m0 of the fold (261013: m0 of the
                        chosen weight decay), its {Dataset}\Fold_Summaries\{subject}_m0_summary.json: Elapsed_Sec,
                        History_Epochs, Train_Windows and N_Params. The ensemble (the other models of the fold) is not
                        used.
  Deep Corr-Encoder     261106 v1 (261106_DeepCorrencoder_PaperStyle_All.py, part A): CorrEncoderNet with the 0.1-0.5
  (261106 v1)           Hz PPG input (model 01_low, 120,209 parameters = 0.1202 M), up to 200 epochs with early stopping
                        (patience 40 after at least 40 epochs). Its results: 261106_DeepCorrencoder_PaperStyle_All\
                        Deep_Correncoder\STEAM2\Metrics\LOSO_CorrEncoder_Ablation_PerSubject.csv (the final table of
                        v1): Elapsed_Sec_From_Subject_Start and Trainable_Params of every fold. Only the datasets v1
                        trained (--correncoder-datasets, default STEAM2) and only a final table are used: the BIDMC
                        results of the later v2 file in the same folder (another patience, not finished) are not.
                        Train windows: from its preprocessing cache and its validation subjects
                        (select_validation_subjects of v1).
  Deep Corr-Encoder     261107 v1 (261107_DeepCorrencoder_PaperVersion_v1.py): the model of Davies & Mandic (18,441
  (261107 v1)           parameters), 80 epochs, batch 30, Adam 1e-3, no validation. Its results: 261107_DeepCorrencoder_
                        PaperVersion_v1\{Dataset}\Fold_Results\{subject}_summary.json of every finished fold (written
                        last): Training_Seconds, Settings (Epochs), Train_Windows, Train_Subjects; the parameters counted
                        from the stored model {Dataset}\Models\model_sub{subject}.pth. STEAM2, BIDMC and CapnoBase.
  RespDiff              the official RespDiff code with 400 epochs (261126_RespDiff_Official_AllDatasets_Epoch100 with
                        EPOCHS = 400), 261124_RespDiff_Official_AllDatasets_v2\respdiff_fft\{Dataset}\Fold_Results\
                        {subject}_ddpm50.json of every finished fold trained with 400 epochs: Training_Seconds and
                        Training_Key (Epochs, Train_Segments). A fold still training has no such file yet.

What every recorded training time covers (Training_Time sheet, Recorded_Time_Covers)
  Proposed            Elapsed_Sec of m0: its training loop (epochs with validation and checkpoints) and its test
                      prediction and scoring
  Deep Corr-Encoder   261106 v1 Elapsed_Sec_From_Subject_Start: the validation split, the window arrays, the training
                      loop, the learning curve, the test prediction and the 30 s scoring
                      261107 v1 Training_Seconds: train_fold, the authors' loop of 80 epochs with the test loss of the
                      held-out subject after every epoch (logged only); not the test prediction and scoring
  RespDiff            Training_Seconds: the sum of its 400 epoch times (not the checkpoint saving, not the test sampling)

Folds: per dataset, the subjects every model with results on it has, without the MAE issue subjects of the final
results (CapnoBase 0115, BIDMC 27, STEAM2 12_YJJ, 22_LMS, 26_CKK; --all-subjects keeps them).

Outputs (D:\PPG2RSP_RRWaveNet_Inspired\261215_Training_Time_Comparison)
  CE_261106_v1\ and CE_261107_v1\   the comparison with that Deep Corr-Encoder:
    261215_Training_Time_Comparison_CE_{version}.xlsx
      Training_Time  per dataset (and every model over its datasets) and model: folds, training time per fold (mean +-
                     SD, median [Q1, Q3], s and min), the whole LOSOCV (h), per epoch, epochs, train windows, the ratio
                     to Proposed (single model) on the same folds, what the time covers
      Coverage       per dataset: folds of every model, models compared, folds compared
      Descriptive    per dataset, model and measure: folds, mean, SD, median, Q1, Q3
      Friedman       per dataset and measure (three models): chi-square, p, significance
      Posthoc        every two models: Wilcoxon W, p, Bonferroni-corrected p, significance, medians, folds where each
                     is lower
      Folds          every compared fold and model
      Models         parameters, epochs (configured, trained), protocol
      Skipped, Settings
    Training_Time.csv, Coverage.csv, Descriptive.csv, Friedman.csv, Posthoc.csv, Folds.csv, Models.csv, Skipped.csv
  261215_Training_Time_Comparison_Both.xlsx (and Both_*.csv)   both versions in one table each (Training_Time,
    Coverage, Descriptive, Friedman, Posthoc, Models), with the column Deep_CorrEncoder_Version; when both are run

Run: python 261215_Training_Time_Comparison.py     (Spyder: runfile(...), no options needed; no GPU needed)
Options: --datasets, --subjects Dataset:Subject ..., --all-subjects, --correncoder-versions 261106_v1 261107_v1
  (default both), --correncoder-datasets (261106 v1), --root-261007, --root-261013, --correncoder-root (261106 v1),
  --correncoder-261107-root, --respdiff-run-root, --respdiff-epochs, --respdiff-variant, --script-261007,
  --script-261013, --correncoder-script (261106 v1), --respdiff-script, --output-root
"""

import argparse
import importlib.util
import itertools
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import friedmanchisquare, wilcoxon

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

NAME = "261215_Training_Time_Comparison"
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
OUTPUT_ROOT = WORKSPACE / NAME
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
ALL = "All datasets"
ISSUE_SUBJECTS = {"STEAM2": ("22_LMS", "26_CKK", "12_YJJ"), "BIDMC": ("27",), "CapnoBase": ("0115",)}
KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam2"}

SINGLE = "Proposed (single model)"
RESPDIFF = "RespDiff"
# the two Deep Corr-Encoder versions, each compared on its own
CE_106, CE_107 = "261106_v1", "261107_v1"
CORRENCODER_VERSIONS = (CE_106, CE_107)
CORRENCODER_LABELS = {CE_106: "Deep Corr-Encoder (261106 v1)", CE_107: "Deep Corr-Encoder (261107 v1)"}
MEASURES = {"Training_Seconds_per_Fold": ("Training time per fold (s)", 1),
            "Training_Seconds_per_Epoch": ("Training time per epoch (s)", 3)}
PROTOCOL = {
    SINGLE: "m0 of the fold (261013: of the chosen weight decay); up to 240 epochs, early stopping",
    CORRENCODER_LABELS[CE_106]: "261106 v1: CorrEncoderNet (0.1202 M), 0.1-0.5 Hz PPG input (01_low), 125 Hz, 10 s "
                                "windows without overlap; up to 200 epochs, early stopping (patience 40 after at least "
                                "40 epochs), batch 32, AdamW 2e-4, validation subjects, mixed precision (AMP)",
    CORRENCODER_LABELS[CE_107]: "261107 v1: the model of Davies & Mandic (18,441 parameters), 30 Hz, 9.6 s windows "
                                "without overlap; 80 epochs (no early stopping), batch 30, Adam 1e-3, MSE, no "
                                "validation",
    RESPDIFF: "official RespDiff (respdiff_fft): 400 epochs, batch 128, Adam 1e-4, x0.1 at epochs 280 and 396, no "
              "validation",
}
TRAINING_COVERS = {
    SINGLE: "Elapsed_Sec of m0 (261013: of the chosen weight decay): its training loop (epochs with validation and "
            "checkpoints) and its test prediction and scoring",
    CORRENCODER_LABELS[CE_106]: "Elapsed_Sec_From_Subject_Start: the validation split, the window arrays, the training "
                                "loop (up to 200 epochs, early stopping), the learning curve, the test prediction and "
                                "the 30 s scoring",
    CORRENCODER_LABELS[CE_107]: "Training_Seconds: train_fold, the authors' loop of 80 epochs with the test loss of the "
                                "held-out subject after every epoch (logged only); not the test prediction and scoring",
    RESPDIFF: "Training_Seconds: the sum of its 400 epoch times (not the checkpoint saving every 25 epochs, not the "
              "test sampling)",
}

# Proposed (RRWaveNet): the final results
ROOT_261007 = WORKSPACE / "261007_RRWaveNet_NoEvent_v1"
ROOT_261013 = WORKSPACE / "261013_RRWavNet_STEAM_BIDMC_v1"
SCRIPTS = {"261007": "261007_RRWaveNet_Ensemble_NoEvent.py", "261013": "261013_RRWaveNet_Adult_SubjectVal_WD.py"}
SOURCE = {"CapnoBase": "261007", "BIDMC": "261013", "STEAM2": "261013"}
VARIANT_261007 = "full"
WINDOW = "w10s_nonoverlap"

# Deep Corr-Encoder: 261106 v1 (261106_DeepCorrencoder_PaperStyle_All, part A)
CORRENCODER_ROOT = WORKSPACE / "261106_DeepCorrencoder_PaperStyle_All"
CORRENCODER_FOLDER = "Deep_Correncoder"  # {root}\Deep_Correncoder\{Dataset}
CORRENCODER_SCRIPT = "261106_DeepCorrencoder_PaperStyle_All.py"  # v1
CORRENCODER_DATASETS = ("STEAM2",)  # the datasets v1 trained
CORRENCODER_TABLE = "LOSO_CorrEncoder_Ablation_PerSubject.csv"  # the final table (every subject done)
CORRENCODER_RUNNING = "LOSO_CorrEncoder_Ablation_Running.csv"
CORRENCODER_FEATURES = ("low",)  # model 01_low: the 0.1-0.5 Hz PPG input
CORRENCODER_EPOCHS = 200  # EPOCHS of v1

# Deep Corr-Encoder: 261107 v1 (261107_DeepCorrencoder_PaperVersion_v1)
CORRENCODER_107_ROOT = WORKSPACE / "261107_DeepCorrencoder_PaperVersion_v1"  # {root}\{Dataset}\Fold_Results
CORRENCODER_107_EPOCHS = 80  # the paper's 80 epochs (Settings.Epochs of every fold summary)

# RespDiff (official code, the run with 400 epochs)
RESPDIFF_RUN_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2"
RESPDIFF_SCRIPTS = ("261126_RespDiff_Official_AllDatasets_Epoch100.py", "261124_RespDiff_Official_AllDatasets.py")
RESPDIFF_VARIANT = "respdiff_fft"
RESPDIFF_EPOCHS = 400
RESPDIFF_SAMPLING = "ddpm50"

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


def finite(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def load_script(path: Path):
    key = str(path)
    if key not in _MODULES:
        name = "training_time_src_" + re.sub(r"\W", "_", path.stem)
        spec = importlib.util.spec_from_file_location(name, key)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[key] = module
    return _MODULES[key]


def find_script(names: Sequence[str], given: Optional[Path], extra: Sequence[Path] = ()) -> Path:
    candidates: List[Path] = [Path(given)] if given else []
    folders = [Path(p) for p in extra] + [HERE, HERE.parent, Path.cwd(), WORKSPACE]
    if WORKSPACE.is_dir():
        folders += sorted(p for p in WORKSPACE.iterdir() if p.is_dir())
    candidates += [f / name for name in names for f in folders]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"{' / '.join(names)} not found ({HERE}, {Path.cwd()}, {WORKSPACE} and its folders); give "
                            "it with the --script option")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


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


# ===========================================================================
# Proposed (RRWaveNet)
# ===========================================================================

def proposed_module(args, dataset: str):
    source = SOURCE[dataset]
    script = find_script([SCRIPTS[source]], args.script_261007 if source == "261007" else args.script_261013,
                         [args.root_261007 if source == "261007" else args.root_261013])
    mod = load_script(script)
    spec = next(s for s in mod.WINDOW_SPECS if s.name == WINDOW)
    return mod, spec, script


def proposed_training(args, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    """Every fold of the final results: m0 of the fold (261013: m0 of the chosen weight decay), its recorded time and
    epochs."""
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
        chosen = VARIANT_261007 if source == "261007" else \
            (read_json(mod.selection_path(root, spec, key, tag)) or {}).get("Selected_Variant")
        if not chosen:
            skipped.append({"Dataset": dataset, "Model": SINGLE, "Subject": tag, "Reason": "no weight decay selection"})
            continue
        path = mod.member_paths(mod.condition_root(root, chosen, spec, key), tag, 0)[0]
        summary = read_json(path)
        if not summary or not finite(summary.get("Elapsed_Sec")):
            skipped.append({"Dataset": dataset, "Model": SINGLE, "Subject": tag,
                            "Reason": f"no Elapsed_Sec in the m0 summary ({path.name})"})
            continue
        folds[subject_key(tag)] = {
            "Subject": tag, "Chosen_Variant": chosen, "Training_Seconds": float(summary["Elapsed_Sec"]),
            "Epochs": int(summary.get("History_Epochs", 0)), "Epochs_Configured": summary.get("Max_Epochs"),
            "Train_Windows": summary.get("Train_Windows"), "Parameters": summary.get("N_Params"),
            "Source": f"{root} ({script.name})"}
    print(f"Proposed {dataset}: {len(folds)} folds with the recorded time of m0 ({root})", flush=True)
    return folds


# ===========================================================================
# Deep Corr-Encoder: 261106 v1 and 261107 v1
# ===========================================================================

def correncoder_module(args):
    """The v1 script (its preprocessing cache names and validation subjects, for the train windows); the copy in its
    results folder first. None when it is not found or not loaded (the recorded times are still read)."""
    try:
        in_run = Path(args.correncoder_root) / CORRENCODER_SCRIPT
        script = find_script([CORRENCODER_SCRIPT], args.correncoder_script or (in_run if in_run.is_file() else None),
                             [args.correncoder_root])
        return load_script(script), str(script)
    except Exception as exc:
        text = f"not loaded ({type(exc).__name__}: {exc}); the train windows are not counted"
        print(f"Deep Corr-Encoder: {CORRENCODER_SCRIPT} {text}", flush=True)
        return None, text


def correncoder_cache_files(ce, root: Path, dataset: str, subject: str) -> List[Path]:
    """The run's preprocessing cache of a subject (STEAM2: one file per session piece, stacked by the run)."""
    cache, key = root / "Processed_Subject_Cache", KEYS[dataset]
    if dataset == "STEAM2":
        return sorted(cache.glob(f"{ce.safe_tag(key)}_{ce.safe_tag(subject)}__*_processed.npz"))
    single = Path(ce.get_cache_path(str(cache), key, subject))
    return [single] if single.is_file() else []


def cache_windows(files: Sequence[Path]) -> int:
    count = 0
    for path in files:
        with np.load(path, allow_pickle=False) as cached:
            count += int(np.asarray(cached["low"]).shape[0])
    return count


def correncoder_106_training(args, dataset: str, skipped: List[dict], ce) -> Tuple[Dict[str, dict], str]:
    """261106 v1: every fold of v1's final per-subject table of the dataset, its recorded time from the start of the
    fold. Also what was read."""
    label = CORRENCODER_LABELS[CE_106]
    if dataset not in args.correncoder_datasets:
        return {}, "not a dataset of 261106 v1"
    root = Path(args.correncoder_root) / CORRENCODER_FOLDER / dataset
    table = root / "Metrics" / CORRENCODER_TABLE
    if not table.is_file():
        note = ("only a running table (not finished): not used" if (root / "Metrics" / CORRENCODER_RUNNING).is_file()
                else "no final table")
        print(f"{label} {dataset}: {note} ({root / 'Metrics'})", flush=True)
        return {}, note
    frame = pd.read_csv(table, dtype={"Subject": str})
    if "Features" in frame.columns:
        frame = frame[frame["Features"].astype(str) == "+".join(CORRENCODER_FEATURES)]
    frame = frame.drop_duplicates("Subject", keep="last")
    subjects = sorted(frame["Subject"].astype(str))
    # training windows of every fold: every subject's cache and v1's validation subjects
    counts: Dict[str, int] = {}
    if ce is not None:
        for subject in subjects:
            files = correncoder_cache_files(ce, root, dataset, subject)
            if files:
                counts[subject] = cache_windows(files)
    epochs_configured = int(getattr(ce, "EPOCHS", CORRENCODER_EPOCHS)) if ce is not None else CORRENCODER_EPOCHS
    folds = {}
    for row in frame.itertuples(index=False):
        subject = str(row.Subject)
        seconds = getattr(row, "Elapsed_Sec_From_Subject_Start", float("nan"))
        if not finite(seconds):
            skipped.append({"Dataset": dataset, "Model": label, "Subject": subject,
                            "Reason": f"no Elapsed_Sec_From_Subject_Start in {table.name}"})
            continue
        train_windows = float("nan")
        if subjects and len(counts) == len(subjects):
            train, _ = ce.select_validation_subjects(subjects, subject)
            train_windows = int(sum(counts[s] for s in train))
        folds[subject_key(subject)] = {"Subject": subject, "Training_Seconds": float(seconds),
                                       "Epochs": float(getattr(row, "Epochs_Trained", float("nan"))),
                                       "Epochs_Configured": epochs_configured, "Train_Windows": train_windows,
                                       "Parameters": float(getattr(row, "Trainable_Params", float("nan"))),
                                       "Source": str(root)}
    print(f"{label} {dataset}: {len(folds)} folds ({table})", flush=True)
    return folds, f"{table.name} (final)"


def correncoder_107_training(args, dataset: str, skipped: List[dict]) -> Tuple[Dict[str, dict], str]:
    """261107 v1: every finished fold of the dataset (its summary is written last): Training_Seconds, the epochs of its
    settings, its train windows and the parameters of its stored model. Also what was read."""
    label = CORRENCODER_LABELS[CE_107]
    root = Path(args.correncoder_261107_root) / dataset
    results = root / "Fold_Results"
    paths = sorted(results.glob("*_summary.json"))
    if not paths:
        print(f"{label} {dataset}: no fold summary ({results})", flush=True)
        return {}, "no fold summary"
    folds = {}
    for path in paths:
        summary = read_json(path) or {}
        subject = str(summary.get("Subject", path.name[: -len("_summary.json")]))
        if not finite(summary.get("Training_Seconds")):
            skipped.append({"Dataset": dataset, "Model": label, "Subject": subject,
                            "Reason": f"no Training_Seconds in {path.name}"})
            continue
        epochs = (summary.get("Settings") or {}).get("Epochs", CORRENCODER_107_EPOCHS)
        folds[subject_key(subject)] = {
            "Subject": subject, "Training_Seconds": float(summary["Training_Seconds"]),
            "Epochs": int(epochs), "Epochs_Configured": int(epochs),
            "Train_Windows": summary.get("Train_Windows", float("nan")),
            "Parameters": state_parameters(root / "Models" / f"model_sub{subject}.pth"), "Source": str(root)}
    print(f"{label} {dataset}: {len(folds)} finished folds ({results})", flush=True)
    return folds, f"{len(paths)} fold summaries"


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
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"trained with {key.get('Epochs')} epochs, not {args.respdiff_epochs}"})
            continue
        if not finite(summary.get("Training_Seconds")):
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": "no Training_Seconds"})
            continue
        folds[subject_key(subject)] = {
            "Subject": subject, "Training_Seconds": float(summary["Training_Seconds"]),
            "Epochs": int(key["Epochs"]), "Epochs_Configured": int(key["Epochs"]),
            "Train_Windows": key.get("Train_Segments"), "Source": str(root.parent)}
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
            return count, f"counted from the stored model {path.name} (script not loaded: {reason})"
    return float("nan"), f"not counted ({reason})"


# ===========================================================================
# Tables and statistics
# ===========================================================================

def fold_rows(dataset: str, key: str, models: Dict[str, dict], labels: Sequence[str]) -> List[dict]:
    """One row per model of the fold (every model: one model trained per fold)."""
    rows = []
    for label in labels:
        fold = models.get(label)
        if fold is None:
            continue
        epochs = fold["Epochs"]
        rows.append({"Dataset": dataset, "Fold": key, "Subject": fold["Subject"], "Model": label,
                     "Issue_Subject": is_issue(dataset, fold["Subject"]),
                     "Training_Seconds_per_Fold": fold["Training_Seconds"],
                     "Training_Seconds_per_Epoch": (fold["Training_Seconds"] / int(epochs)
                                                    if finite(epochs) and int(epochs) > 0 else float("nan")),
                     "Epochs_Trained": epochs, "Epochs_Configured": fold["Epochs_Configured"],
                     "Train_Windows": fold["Train_Windows"], "Parameters": fold.get("Parameters", float("nan")),
                     "Source": fold["Source"]})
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


def groups(folds: pd.DataFrame, pooled: bool) -> List[Tuple[str, pd.DataFrame]]:
    present = [d for d in DATASETS if d in set(folds["Dataset"])]
    out = [(d, folds[folds["Dataset"] == d]) for d in present]
    if pooled and len(present) > 1:
        out.append((ALL, folds))
    return out


def blocks(frame: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Folds x models table of a measure (folds as blocks)."""
    part = frame.copy()
    part["Block"] = part["Dataset"] + ":" + part["Fold"]
    return part.pivot_table(index="Block", columns="Model", values=measure, aggfunc="first")


def training_table(folds: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    """The training time summary, per dataset (and every model over its datasets) and model."""
    rows = []
    for group, frame in groups(folds, pooled=True):
        seconds_table = blocks(frame, "Training_Seconds_per_Fold")
        for label in labels:
            part = frame[frame["Model"] == label]
            if part.empty:
                continue
            seconds = pd.to_numeric(part["Training_Seconds_per_Fold"], errors="coerce")
            epochs = pd.to_numeric(part["Epochs_Trained"], errors="coerce")
            ratio = 1.0 if label == SINGLE else float("nan")
            if label != SINGLE and SINGLE in seconds_table.columns and label in seconds_table.columns:
                both = seconds_table[[label, SINGLE]].dropna()  # the folds both have
                if len(both) and float(both[SINGLE].mean()) > 0:
                    ratio = float(both[label].mean() / both[SINGLE].mean())
            fold = describe(seconds, 1)
            rows.append({
                "Dataset": group, "Model": label, "Folds": int(len(part)),
                "Datasets": " / ".join(d for d in DATASETS if d in set(part["Dataset"])),
                "Training_s_per_Fold_Mean_SD": fold.get("Mean_SD", ""),
                "Training_s_per_Fold_Median_IQR": fold.get("Median_IQR", ""),
                "Training_min_per_Fold_Mean_SD": describe(seconds / 60.0, 2).get("Mean_SD", ""),
                "Training_h_All_Folds": float(seconds.sum() / 3600.0),
                "Training_s_per_Epoch_Mean_SD": describe(part["Training_Seconds_per_Epoch"], 3).get("Mean_SD",
                                                                                                  "not recorded"),
                "Epochs_Trained_per_Fold_Mean_SD": describe(epochs, 1).get("Mean_SD", "not recorded"),
                "Train_Windows_per_Fold_Mean_SD": describe(part["Train_Windows"], 0).get("Mean_SD", ""),
                "Ratio_to_Proposed_Single": ratio,
                "Mean_s": fold.get("Mean", float("nan")), "SD_s": fold.get("SD", float("nan")),
                "Median_s": fold.get("Median", float("nan")),
                "Recorded_Time_Covers": TRAINING_COVERS[label]})
    return pd.DataFrame(rows)


def descriptive_table(folds: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    rows = []
    for group, frame in groups(folds, pooled=True):
        for measure, (title, digits) in MEASURES.items():
            for label in labels:
                part = frame[frame["Model"] == label]
                stats = describe(part[measure], digits) if not part.empty else {}
                if stats:
                    rows.append({"Dataset": group, "Measure": title, "Model": label,
                                 "Datasets": " / ".join(d for d in DATASETS if d in set(part["Dataset"])), **stats})
    return pd.DataFrame(rows)


def models_table(folds: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    rows = []
    for label in labels:
        part = folds[folds["Model"] == label]
        if part.empty:
            continue
        parameters = pd.to_numeric(part["Parameters"], errors="coerce").dropna()
        rows.append({"Model": label, "Parameters": int(parameters.iloc[0]) if len(parameters) else "",
                     "Epochs_Configured": " / ".join(
                         str(int(v)) for v in sorted(pd.to_numeric(part["Epochs_Configured"], errors="coerce")
                                                     .dropna().unique())),
                     "Epochs_Trained_per_Fold": describe(part["Epochs_Trained"], 1).get("Mean_SD", "not recorded"),
                     "Train_Windows_per_Fold": describe(part["Train_Windows"], 0).get("Mean_SD", ""),
                     "Datasets": " / ".join(d for d in DATASETS if d in set(part["Dataset"])),
                     "Folds": int(len(part)), "Source": " / ".join(sorted(part["Source"].astype(str).unique())),
                     "Protocol": PROTOCOL[label]})
    return pd.DataFrame(rows)


def statistics(folds: pd.DataFrame, labels: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per dataset: Friedman test (folds as blocks) with three models, and Wilcoxon signed-rank tests between every
    two models with Bonferroni correction; only the models the dataset has, on the folds they share."""
    friedman_rows, posthoc_rows = [], []
    for group, frame in groups(folds, pooled=False):
        part = frame[frame["Model"].isin(labels)]
        if part.empty:
            continue
        for measure, (title, _) in MEASURES.items():
            table = blocks(part, measure)
            present = [m for m in labels if m in table.columns and table[m].notna().any()]
            left_out = ", ".join(m for m in labels if m not in present)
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
            friedman_rows.append({"Dataset": group, "Measure": title,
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
                posthoc_rows.append({"Dataset": group, "Measure": title,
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
    p = argparse.ArgumentParser(description="Training time of the proposed model (261007 / 261013, single model), the "
                                            "Deep Corr-Encoder (261106 v1 and 261107 v1, each compared on its own) and "
                                            "RespDiff (official code, 400-epoch folds), compared per dataset with "
                                            "Friedman and Bonferroni-corrected Wilcoxon tests; nothing is trained")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--subjects", nargs="+", default=None, help="Dataset:Subject (default: every fold)")
    p.add_argument("--all-subjects", action="store_true", help="keep the MAE issue subjects")
    p.add_argument("--correncoder-versions", nargs="+", choices=list(CORRENCODER_VERSIONS),
                   default=list(CORRENCODER_VERSIONS),
                   help="Deep Corr-Encoder versions, each compared on its own (default both)")
    p.add_argument("--correncoder-datasets", nargs="+", choices=list(DATASETS), default=list(CORRENCODER_DATASETS),
                   help="datasets of 261106 v1 (default STEAM2)")
    p.add_argument("--root-261007", type=Path, default=ROOT_261007)
    p.add_argument("--root-261013", type=Path, default=ROOT_261013)
    p.add_argument("--correncoder-root", type=Path, default=CORRENCODER_ROOT, help="results of 261106 v1")
    p.add_argument("--correncoder-261107-root", type=Path, default=CORRENCODER_107_ROOT, help="results of 261107 v1")
    p.add_argument("--respdiff-run-root", type=Path, default=RESPDIFF_RUN_ROOT)
    p.add_argument("--respdiff-epochs", type=int, default=RESPDIFF_EPOCHS)
    p.add_argument("--respdiff-variant", choices=("respdiff_fft", "respdiff_nofft"), default=RESPDIFF_VARIANT)
    p.add_argument("--script-261007", type=Path, default=None)
    p.add_argument("--script-261013", type=Path, default=None)
    p.add_argument("--correncoder-script", type=Path, default=None, help=f"261106 v1 (default: {CORRENCODER_SCRIPT})")
    p.add_argument("--respdiff-script", type=Path, default=None, help="for the parameter count")
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = p.parse_args(list(sys.argv[1:] if argv is None else argv))
    args.correncoder_versions = [v for v in CORRENCODER_VERSIONS if v in args.correncoder_versions]
    return args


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


def read_runs(args, chosen: Dict[str, List[str]]) -> dict:
    """Proposed, RespDiff and the Deep Corr-Encoder of every version, read once per dataset."""
    versions = args.correncoder_versions
    ce, ce_text = (correncoder_module(args) if CE_106 in versions and set(args.correncoder_datasets) & set(args.datasets)
                   else (None, ""))
    runs = {"datasets": [d for d in DATASETS if d in args.datasets and (not chosen or d in chosen)],
            "proposed": {}, "respdiff": {}, "correncoder": {v: {} for v in versions}, "skipped": [],
            "correncoder_skipped": {v: [] for v in versions}, "correncoder_106_script": ce_text}
    for dataset in runs["datasets"]:
        print(f"\n{dataset}", flush=True)
        try:
            runs["proposed"][dataset] = proposed_training(args, dataset, runs["skipped"])
        except FileNotFoundError as exc:
            print(f"Proposed {dataset}: {exc}", flush=True)
            runs["proposed"][dataset] = {}
        if CE_106 in versions:
            runs["correncoder"][CE_106][dataset] = correncoder_106_training(
                args, dataset, runs["correncoder_skipped"][CE_106], ce)
        if CE_107 in versions:
            runs["correncoder"][CE_107][dataset] = correncoder_107_training(
                args, dataset, runs["correncoder_skipped"][CE_107])
        runs["respdiff"][dataset] = respdiff_folds(args, dataset, runs["skipped"])
    return runs


def version_text(args, version: str, runs: dict) -> Tuple[str, str]:
    """What the Deep Corr-Encoder of the version is (Settings) and its training time per epoch."""
    if version == CE_106:
        return (f"261106 v1 (CorrEncoderNet 01_low, 0.1202 M), final per-subject tables of "
                f"{', '.join(args.correncoder_datasets)} in {Path(args.correncoder_root) / CORRENCODER_FOLDER}; script "
                f"{runs['correncoder_106_script'] or 'not needed'}",
                "Deep Corr-Encoder (261106 v1): none (v1 does not record the epochs trained), left out of the tests of "
                "this measure")
    return (f"261107 v1 (PaperVersion_v1, the model of Davies & Mandic, 18,441 parameters), the fold summaries "
            f"{Path(args.correncoder_261107_root)}\\{{Dataset}}\\Fold_Results\\{{subject}}_summary.json; parameters "
            f"counted from the stored models {{Dataset}}\\Models\\model_sub{{subject}}.pth",
            "Deep Corr-Encoder (261107 v1): Training_Seconds / the epochs of its settings (80; with its per-epoch test "
            "loss)")


def compare(args, version: str, runs: dict, chosen: Dict[str, List[str]],
            respdiff_read: Tuple[float, str]) -> Dict[str, pd.DataFrame]:
    """The comparison with the Deep Corr-Encoder of one version: its tables, written to CE_{version}."""
    label = CORRENCODER_LABELS[version]
    labels = (SINGLE, label, RESPDIFF)
    respdiff_count, respdiff_script = respdiff_read
    out = Path(args.output_root) / f"CE_{version}"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{NAME}_CE_{version}"
    print(f"\n{'=' * 100}\nWith {label}\n{'=' * 100}", flush=True)
    rows, coverage = [], []
    for dataset in runs["datasets"]:
        proposed, respdiff = runs["proposed"][dataset], runs["respdiff"][dataset]
        correncoder, correncoder_note = runs["correncoder"][version][dataset]
        others = {lab: folds for lab, folds in ((label, correncoder), (RESPDIFF, respdiff)) if folds}
        keys = set(proposed)
        for folds in others.values():
            keys &= set(folds)
        common = sorted((k for k in keys if wanted(chosen, dataset, proposed[k]["Subject"])
                         and (args.all_subjects or not is_issue(dataset, proposed[k]["Subject"]))),
                        key=lambda k: (0, int(k), "") if k.isdigit() else (1, 0, k)) if proposed and others else []
        compared = [SINGLE] + list(others) if common else []
        coverage.append({"Dataset": dataset, "Proposed_Folds": len(proposed),
                         "Deep_CorrEncoder_Folds": len(correncoder), "Deep_CorrEncoder_Read": correncoder_note,
                         "RespDiff_Finished_Folds": len(respdiff), "Models_Compared": ", ".join(compared),
                         "Compared_Folds": len(common),
                         "Compared_Subjects": " ".join(proposed[k]["Subject"] for k in common)})
        print(f"{dataset}: {len(common)} folds compared ({', '.join(compared) or 'no model besides Proposed'})",
              flush=True)
        for key in common:
            models = {SINGLE: proposed[key], **{lab: folds[key] for lab, folds in others.items()}}
            if RESPDIFF in models:
                models[RESPDIFF] = {**models[RESPDIFF], "Parameters": respdiff_count}
            rows += fold_rows(dataset, key, models, labels)
    coverage_frame = pd.DataFrame(coverage)
    skipped_frame = pd.DataFrame(runs["skipped"] + runs["correncoder_skipped"][version],
                                 columns=["Dataset", "Model", "Subject", "Reason"])
    folds = pd.DataFrame(rows)
    if folds.empty:
        coverage_frame.to_csv(out / "Coverage.csv", index=False, encoding="utf-8-sig")
        skipped_frame.to_csv(out / "Skipped.csv", index=False, encoding="utf-8-sig")
        write_excel(out / f"{name}.xlsx", {"Coverage": coverage_frame, "Skipped": skipped_frame})
        print(f"{label}: no fold to compare (see Coverage in {out})", flush=True)
        return {"Coverage": coverage_frame}
    folds["Subject"] = folds["Subject"].astype(str)
    training = training_table(folds, labels)
    descriptive = descriptive_table(folds, labels)
    models = models_table(folds, labels)
    friedman, posthoc = statistics(folds, labels)
    subject_set = "every fold" if args.all_subjects else "MAE issue subjects left out"
    about, per_epoch = version_text(args, version, runs)
    settings = pd.DataFrame([
        ("Nothing trained or run", "the training times the runs recorded"),
        ("Folds", f"per dataset, the subjects every model with results on it has; {subject_set}; RespDiff: its "
                  f"finished {args.respdiff_epochs}-epoch folds"),
        ("Deep Corr-Encoder", about),
        ("Training time per fold", "; ".join(f"{k}: {TRAINING_COVERS[k]}" for k in labels)),
        ("Basis", "single model: one model trained per fold for every model (Proposed: m0 of the fold; the ensemble "
                  "is not used)"),
        ("Training time per epoch", f"training time of the fold / epochs trained; {per_epoch}"),
        ("Statistics", "per dataset: Friedman test for model comparisons (folds as blocks) with three models; "
                       "two-sided Wilcoxon signed-rank tests between every two models, Bonferroni correction (p x "
                       "number of pairs, at most 1); p < 0.05 (*), p < 0.01 (**), ns otherwise"),
        ("Models compared", f"{', '.join(labels)} - those the dataset has"),
        ("Sources", f"Proposed {args.root_261007} (CapnoBase), {args.root_261013} (BIDMC, STEAM2); RespDiff "
                    f"{args.respdiff_run_root} ({args.respdiff_variant})"),
        ("RespDiff parameters", respdiff_script),
        ("PyTorch / Python", f"{torch.__version__} / {platform.python_version()}"),
        ("MAE issue subjects", "; ".join(f"{d} {', '.join(ISSUE_SUBJECTS[d])}" for d in DATASETS)),
    ], columns=["Item", "Value"])
    order = ["Dataset", "Subject", "Fold", "Model", "Training_Seconds_per_Fold", "Training_Seconds_per_Epoch",
             "Epochs_Trained", "Epochs_Configured", "Train_Windows", "Parameters", "Issue_Subject", "Source"]
    folds_out = folds[order].sort_values(["Dataset", "Fold", "Model"]).reset_index(drop=True)
    sheets = {"Training_Time": training, "Coverage": coverage_frame, "Descriptive": descriptive,
              "Friedman": friedman, "Posthoc": posthoc, "Folds": folds_out, "Models": models,
              "Skipped": skipped_frame}
    for sheet, frame in sheets.items():
        frame.to_csv(out / f"{sheet}.csv", index=False, encoding="utf-8-sig")  # first: kept if Excel fails
    path = write_excel(out / f"{name}.xlsx", {**sheets, "Settings": settings})

    print("\nCoverage:")
    for r in coverage_frame.itertuples(index=False):
        print(f"  {r.Dataset:<10} compared {r.Compared_Folds:3d} folds: {r.Models_Compared or '-'} "
              f"({label}: {r.Deep_CorrEncoder_Folds} folds, {r.Deep_CorrEncoder_Read}; RespDiff finished: "
              f"{r.RespDiff_Finished_Folds})")
    print(f"\nTraining time ({subject_set}; per fold mean ± SD; the whole LOSOCV of the compared folds):")
    for row in training.itertuples(index=False):
        epoch = (f"{row.Training_s_per_Epoch_Mean_SD} s" if row.Training_s_per_Epoch_Mean_SD != "not recorded"
                 else "not recorded")
        ratio = f", x{row.Ratio_to_Proposed_Single:.1f} of Proposed (single model)" \
            if finite(row.Ratio_to_Proposed_Single) else ""
        print(f"  {row.Dataset:<13} {row.Model:<29} n {row.Folds:3d}: {row.Training_s_per_Fold_Mean_SD} s per fold "
              f"({row.Training_min_per_Fold_Mean_SD} min), {row.Training_h_All_Folds:.2f} h in all, per epoch "
              f"{epoch}{ratio}")
    print("\nFriedman / Wilcoxon (Bonferroni), per dataset:")
    for row in friedman.itertuples(index=False):
        test = (f"chi2 {row.Chi_Square:.2f}, p {row.P:.3g} {row.Significance}" if finite(row.Chi_Square) else
                row.Note or "no Friedman test")
        print(f"  {row.Dataset:<10} {row.Measure:<28} n {row.N_Folds:3d}: {test}"
              + (f" ({row.Models_Left_Out} left out)" if row.Models_Left_Out else ""))
        part = posthoc[(posthoc.Dataset == row.Dataset) & (posthoc.Measure == row.Measure)]
        for r in part.itertuples(index=False):
            print(f"      {r.Model_A} vs {r.Model_B}: p {r.P:.3g}, Bonferroni {r.P_Bonferroni:.3g} {r.Significance}")
    print(f"\n{len(skipped_frame)} skipped (see Skipped); tables: {path or 'the CSV files'} (CSV files in {out})",
          flush=True)
    return {**sheets, "Settings": settings}


def write_both(out_root: Path, results: Dict[str, Dict[str, pd.DataFrame]]) -> Optional[Path]:
    """Both versions in one table each, with the column Deep_CorrEncoder_Version."""
    sheets = {}
    for sheet in ("Training_Time", "Coverage", "Descriptive", "Friedman", "Posthoc", "Models"):
        frames = []
        for version, tables in results.items():
            frame = tables.get(sheet)
            if frame is not None and not frame.empty:
                frames.append(frame.assign(Deep_CorrEncoder_Version=version)[
                    ["Deep_CorrEncoder_Version"] + list(frame.columns)])
        if frames:
            sheets[sheet] = pd.concat(frames, ignore_index=True, sort=False)
    sheets["Settings"] = pd.DataFrame(
        [(version, CORRENCODER_LABELS[version], str(out_root / f"CE_{version}" / f"{NAME}_CE_{version}.xlsx"))
         for version in results], columns=["Deep_CorrEncoder_Version", "Model", "Workbook_of_the_Version"])
    for sheet, frame in sheets.items():
        frame.to_csv(out_root / f"Both_{sheet}.csv", index=False, encoding="utf-8-sig")
    return write_excel(out_root / f"{NAME}_Both.xlsx", sheets)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    chosen = parse_subjects(args.subjects)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"{NAME}: the recorded training times (nothing is trained); Deep Corr-Encoder "
          f"{' and '.join(args.correncoder_versions)}, each compared on its own; results under {out_root}", flush=True)
    respdiff_read = respdiff_parameters(args)
    runs = read_runs(args, chosen)
    results = {version: compare(args, version, runs, chosen, respdiff_read) for version in args.correncoder_versions}
    if not any("Folds" in tables for tables in results.values()):
        raise SystemExit("No fold to compare (see Coverage).")
    if len(results) > 1:
        path = write_both(out_root, results)
        print(f"\nBoth versions: {path or 'the CSV files'} (Both_*.csv in {out_root})", flush=True)


if __name__ == "__main__":
    main()

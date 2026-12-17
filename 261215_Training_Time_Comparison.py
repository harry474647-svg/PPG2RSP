# -*- coding: utf-8 -*-
r"""261215_Training_Time_Comparison: training time of the proposed model (RRWaveNet, single model), the Deep
Corr-Encoder of 261106 v1 and RespDiff, from the runs as they recorded it - nothing is trained or run - compared per
dataset, every model as one model trained per fold (single-model basis).

Why a script of its own: the Deep Corr-Encoder of v1 (261106_DeepCorrencoder_PaperStyle_All, the 0.1202 M
CorrEncoderNet) was trained on STEAM2 only, and RespDiff has no finished STEAM2 fold yet. A comparison on the folds all
three models have (261209_Model_Time_Comparison) therefore has no v1 fold at all. Here every dataset is compared on
the folds the models that have it share:
  STEAM2      Proposed (single model) vs Deep Corr-Encoder (v1)           (RespDiff: none yet)
  BIDMC       Proposed (single model) vs RespDiff                         (no v1 Deep Corr-Encoder)
  CapnoBase   Proposed (single model) vs RespDiff                         (no v1 Deep Corr-Encoder)
and RespDiff joins STEAM2 by itself once it has finished STEAM2 folds (run this again).

Measures
  Training time per fold (s)   the training of one LOSOCV fold as the run recorded it (below)
  Training time per epoch (s)  training time of the fold / epochs trained; not for the Deep Corr-Encoder: v1 does not
                               record the epochs it trained
  Statistics, per dataset: Friedman test for model comparisons (folds as blocks) when three models have the dataset;
  post-hoc (or, with two models, the only) Wilcoxon signed-rank tests (two-sided) between every two models with
  Bonferroni correction (p x number of pairs); significance p < 0.05 (*) and p < 0.01 (**). Models: Proposed (single
  model), Deep Corr-Encoder (v1), RespDiff - those the dataset has.

Models and what is read (D:\PPG2RSP_RRWaveNet_Inspired)
  Proposed (RRWaveNet)  the final results: CapnoBase 261007_RRWaveNet_NoEvent_v1 (261007_RRWaveNet_Ensemble_NoEvent,
                        full, members m0-m2); BIDMC and STEAM2 261013_RRWavNet_STEAM_BIDMC_v1
                        (261013_RRWaveNet_Adult_SubjectVal_WD: m0 with every weight decay candidate 0.01 / 0.1 / 1, the
                        one chosen in WD_Selection, m1 and m2 with it). Single model: m0 of the fold (261013: m0 of the
                        chosen weight decay), its {Dataset}\Fold_Summaries\{subject}_m0_summary.json: Elapsed_Sec,
                        History_Epochs, Train_Windows and N_Params. The ensemble (the other models of the fold) is not
                        used.
  Deep Corr-Encoder     261106 v1 (261106_DeepCorrencoder_PaperStyle_All.py, part A): CorrEncoderNet with the 0.1-0.5
                        Hz PPG input (model 01_low, 120,209 parameters = 0.1202 M), up to 200 epochs with early stopping
                        (patience 40 after at least 40 epochs). Its results: 261106_DeepCorrencoder_PaperStyle_All\
                        Deep_Correncoder\STEAM2\Metrics\LOSO_CorrEncoder_Ablation_PerSubject.csv (the final table of
                        v1): Elapsed_Sec_From_Subject_Start and Trainable_Params of every fold. Only the datasets v1
                        trained (--correncoder-datasets, default STEAM2) and only a final table are used: the BIDMC
                        results of the later v2 file in the same folder (another patience, not finished) are not.
                        Train windows: from its preprocessing cache and its validation subjects
                        (select_validation_subjects of v1).
  RespDiff              the official RespDiff code with 400 epochs (261126_RespDiff_Official_AllDatasets_Epoch100 with
                        EPOCHS = 400), 261124_RespDiff_Official_AllDatasets_v2\respdiff_fft\{Dataset}\Fold_Results\
                        {subject}_ddpm50.json of every finished fold trained with 400 epochs: Training_Seconds and
                        Training_Key (Epochs, Train_Segments). A fold still training has no such file yet.

What every recorded training time covers (Training_Time sheet, Recorded_Time_Covers)
  Proposed            Elapsed_Sec of m0: its training loop (epochs with validation and checkpoints) and its test
                      prediction and scoring
  Deep Corr-Encoder   Elapsed_Sec_From_Subject_Start: the validation split, the window arrays, the training loop, the
                      learning curve, the test prediction and the 30 s scoring
  RespDiff            Training_Seconds: the sum of its 400 epoch times (not the checkpoint saving, not the test sampling)

Folds: per dataset, the subjects every model with results on it has, without the MAE issue subjects of the final
results (CapnoBase 0115, BIDMC 27, STEAM2 12_YJJ, 22_LMS, 26_CKK; --all-subjects keeps them).

Outputs (D:\PPG2RSP_RRWaveNet_Inspired\261215_Training_Time_Comparison)
  261215_Training_Time_Comparison.xlsx
    Training_Time  per dataset (and every model over its datasets) and model: folds, training time per fold (mean +-
                   SD, median [Q1, Q3], s and min), the whole LOSOCV (h), per epoch, epochs, train windows, the ratio
                   to Proposed (single model) on the same folds, what the time covers
    Coverage       per dataset: folds of every model, models compared, folds compared
    Descriptive    per dataset, model and measure: folds, mean, SD, median, Q1, Q3
    Friedman       per dataset and measure (three models): chi-square, p, significance
    Posthoc        every two models: Wilcoxon W, p, Bonferroni-corrected p, significance, medians, folds where each is
                   lower
    Folds          every compared fold and model
    Models         parameters, epochs (configured, trained), protocol
    Skipped, Settings
  Training_Time.csv, Coverage.csv, Descriptive.csv, Friedman.csv, Posthoc.csv, Folds.csv, Models.csv, Skipped.csv

Run: python 261215_Training_Time_Comparison.py     (Spyder: runfile(...), no options needed; no GPU needed)
Options: --datasets, --subjects Dataset:Subject ..., --all-subjects, --correncoder-datasets, --root-261007,
  --root-261013, --correncoder-root, --respdiff-run-root, --respdiff-epochs, --respdiff-variant, --script-261007,
  --script-261013, --correncoder-script, --respdiff-script, --output-root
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
CORRENCODER, RESPDIFF = "Deep Corr-Encoder", "RespDiff"
LABEL_ORDER = (SINGLE, CORRENCODER, RESPDIFF)  # one model trained per fold each
MEASURES = {"Training_Seconds_per_Fold": ("Training time per fold (s)", 1),
            "Training_Seconds_per_Epoch": ("Training time per epoch (s)", 3)}
PROTOCOL = {
    SINGLE: "m0 of the fold (261013: of the chosen weight decay); up to 240 epochs, early stopping",
    CORRENCODER: "261106 v1: CorrEncoderNet (0.1202 M), 0.1-0.5 Hz PPG input (01_low), 125 Hz, 10 s windows without "
                 "overlap; up to 200 epochs, early stopping (patience 40 after at least 40 epochs), batch 32, AdamW "
                 "2e-4, validation subjects, mixed precision (AMP)",
    RESPDIFF: "official RespDiff (respdiff_fft): 400 epochs, batch 128, Adam 1e-4, x0.1 at epochs 280 and 396, no "
              "validation",
}
TRAINING_COVERS = {
    SINGLE: "Elapsed_Sec of m0 (261013: of the chosen weight decay): its training loop (epochs with validation and "
            "checkpoints) and its test prediction and scoring",
    CORRENCODER: "Elapsed_Sec_From_Subject_Start: the validation split, the window arrays, the training loop (up to 200 "
                 "epochs, early stopping), the learning curve, the test prediction and the 30 s scoring",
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
# Deep Corr-Encoder: 261106 v1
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


def correncoder_training(args, dataset: str, skipped: List[dict], ce) -> Tuple[Dict[str, dict], str]:
    """Every fold of v1's final per-subject table of the dataset: its recorded time from the start of the fold.
    Also what was read."""
    if dataset not in args.correncoder_datasets:
        return {}, "not a dataset of v1"
    root = Path(args.correncoder_root) / CORRENCODER_FOLDER / dataset
    table = root / "Metrics" / CORRENCODER_TABLE
    if not table.is_file():
        note = ("only a running table (not finished): not used" if (root / "Metrics" / CORRENCODER_RUNNING).is_file()
                else "no final table")
        print(f"Deep Corr-Encoder {dataset}: {note} ({root / 'Metrics'})", flush=True)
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
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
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
    print(f"Deep Corr-Encoder {dataset}: {len(folds)} folds of v1 ({table})", flush=True)
    return folds, f"{table.name} (final)"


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

def fold_rows(dataset: str, key: str, models: Dict[str, dict]) -> List[dict]:
    """One row per model of the fold (every model: one model trained per fold)."""
    rows = []
    for label in LABEL_ORDER:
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


def training_table(folds: pd.DataFrame) -> pd.DataFrame:
    """The training time summary, per dataset (and every model over its datasets) and model."""
    rows = []
    for group, frame in groups(folds, pooled=True):
        seconds_table = blocks(frame, "Training_Seconds_per_Fold")
        for label in LABEL_ORDER:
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


def descriptive_table(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, frame in groups(folds, pooled=True):
        for measure, (title, digits) in MEASURES.items():
            for label in LABEL_ORDER:
                part = frame[frame["Model"] == label]
                stats = describe(part[measure], digits) if not part.empty else {}
                if stats:
                    rows.append({"Dataset": group, "Measure": title, "Model": label,
                                 "Datasets": " / ".join(d for d in DATASETS if d in set(part["Dataset"])), **stats})
    return pd.DataFrame(rows)


def models_table(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in LABEL_ORDER:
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


def statistics(folds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per dataset: Friedman test (folds as blocks) with three models, and Wilcoxon signed-rank tests between every
    two models with Bonferroni correction; only the models the dataset has, on the folds they share."""
    friedman_rows, posthoc_rows = [], []
    for models in (LABEL_ORDER,):
        for group, frame in groups(folds, pooled=False):
            part = frame[frame["Model"].isin(models)]
            if part.empty:
                continue
            for measure, (title, _) in MEASURES.items():
                table = blocks(part, measure)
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
    p = argparse.ArgumentParser(description="Training time of the proposed model (261007 / 261013), the Deep "
                                            "Corr-Encoder of 261106 v1 and RespDiff (official code, 400-epoch folds), "
                                            "compared per dataset with Friedman and Bonferroni-corrected Wilcoxon "
                                            "tests; nothing is trained")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--subjects", nargs="+", default=None, help="Dataset:Subject (default: every fold)")
    p.add_argument("--all-subjects", action="store_true", help="keep the MAE issue subjects")
    p.add_argument("--correncoder-datasets", nargs="+", choices=list(DATASETS), default=list(CORRENCODER_DATASETS),
                   help="datasets of v1 (default STEAM2)")
    p.add_argument("--root-261007", type=Path, default=ROOT_261007)
    p.add_argument("--root-261013", type=Path, default=ROOT_261013)
    p.add_argument("--correncoder-root", type=Path, default=CORRENCODER_ROOT)
    p.add_argument("--respdiff-run-root", type=Path, default=RESPDIFF_RUN_ROOT)
    p.add_argument("--respdiff-epochs", type=int, default=RESPDIFF_EPOCHS)
    p.add_argument("--respdiff-variant", choices=("respdiff_fft", "respdiff_nofft"), default=RESPDIFF_VARIANT)
    p.add_argument("--script-261007", type=Path, default=None)
    p.add_argument("--script-261013", type=Path, default=None)
    p.add_argument("--correncoder-script", type=Path, default=None, help=f"default: {CORRENCODER_SCRIPT}")
    p.add_argument("--respdiff-script", type=Path, default=None, help="for the parameter count")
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
    print(f"{NAME}: the recorded training times (nothing is trained); results under {out_root}", flush=True)
    respdiff_count, respdiff_script = respdiff_parameters(args)
    ce, ce_text = correncoder_module(args) if set(args.correncoder_datasets) & set(args.datasets) else (None, "")
    rows, skipped, coverage = [], [], []
    for dataset in [d for d in DATASETS if d in args.datasets and (not chosen or d in chosen)]:
        print(f"\n{dataset}", flush=True)
        try:
            proposed = proposed_training(args, dataset, skipped)
        except FileNotFoundError as exc:
            print(f"Proposed {dataset}: {exc}", flush=True)
            proposed = {}
        correncoder, correncoder_note = correncoder_training(args, dataset, skipped, ce)
        respdiff = respdiff_folds(args, dataset, skipped)
        others = {label: folds for label, folds in ((CORRENCODER, correncoder), (RESPDIFF, respdiff)) if folds}
        keys = set(proposed)
        for folds in others.values():
            keys &= set(folds)
        common = sorted((k for k in keys if wanted(chosen, dataset, proposed[k]["Subject"])
                         and (args.all_subjects or not is_issue(dataset, proposed[k]["Subject"]))),
                        key=lambda k: (0, int(k), "") if k.isdigit() else (1, 0, k)) if proposed and others else []
        compared = [SINGLE] + list(others) if common else []
        coverage.append({"Dataset": dataset, "Proposed_Folds": len(proposed),
                         "Deep_CorrEncoder_v1_Folds": len(correncoder), "Deep_CorrEncoder_v1_Table": correncoder_note,
                         "RespDiff_Finished_Folds": len(respdiff), "Models_Compared": ", ".join(compared),
                         "Compared_Folds": len(common),
                         "Compared_Subjects": " ".join(proposed[k]["Subject"] for k in common)})
        print(f"{dataset}: {len(common)} folds compared ({', '.join(compared) or 'no model besides Proposed'})",
              flush=True)
        for key in common:
            models = {SINGLE: proposed[key], **{label: folds[key] for label, folds in others.items()}}
            if RESPDIFF in models:
                models[RESPDIFF] = {**models[RESPDIFF], "Parameters": respdiff_count}
            rows += fold_rows(dataset, key, models)
    coverage_frame = pd.DataFrame(coverage)
    skipped_frame = pd.DataFrame(skipped, columns=["Dataset", "Model", "Subject", "Reason"])
    folds = pd.DataFrame(rows)
    if folds.empty:
        coverage_frame.to_csv(out_root / "Coverage.csv", index=False, encoding="utf-8-sig")
        skipped_frame.to_csv(out_root / "Skipped.csv", index=False, encoding="utf-8-sig")
        write_excel(out_root / f"{NAME}.xlsx", {"Coverage": coverage_frame, "Skipped": skipped_frame})
        raise SystemExit("No fold to compare (see Coverage).")
    folds["Subject"] = folds["Subject"].astype(str)
    training = training_table(folds)
    descriptive = descriptive_table(folds)
    models = models_table(folds)
    friedman, posthoc = statistics(folds)
    subject_set = "every fold" if args.all_subjects else "MAE issue subjects left out"
    settings = pd.DataFrame([
        ("Nothing trained or run", "the training times the runs recorded"),
        ("Folds", f"per dataset, the subjects every model with results on it has; {subject_set}; RespDiff: its "
                  f"finished {args.respdiff_epochs}-epoch folds"),
        ("Deep Corr-Encoder", f"261106 v1 (CorrEncoderNet 01_low, 0.1202 M), final per-subject tables of "
                              f"{', '.join(args.correncoder_datasets)} in {Path(args.correncoder_root) / CORRENCODER_FOLDER}"
                              f"; script {ce_text or 'not needed'}"),
        ("Training time per fold", "; ".join(f"{k}: {v}" for k, v in TRAINING_COVERS.items())),
        ("Basis", "single model: one model trained per fold for every model (Proposed: m0 of the fold; the ensemble "
                  "is not used)"),
        ("Training time per epoch", "training time of the fold / epochs trained; Deep Corr-Encoder: none (v1 does not "
                                    "record the epochs trained), left out of the tests of this measure"),
        ("Statistics", "per dataset: Friedman test for model comparisons (folds as blocks) with three models; "
                       "two-sided Wilcoxon signed-rank tests between every two models, Bonferroni correction (p x "
                       "number of pairs, at most 1); p < 0.05 (*), p < 0.01 (**), ns otherwise"),
        ("Models compared", f"{', '.join(LABEL_ORDER)} - those the dataset has"),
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
    for name, frame in sheets.items():
        frame.to_csv(out_root / f"{name}.csv", index=False, encoding="utf-8-sig")  # first: kept if Excel fails
    path = write_excel(out_root / f"{NAME}.xlsx", {**sheets, "Settings": settings})

    print("\nCoverage:")
    for r in coverage_frame.itertuples(index=False):
        print(f"  {r.Dataset:<10} compared {r.Compared_Folds:3d} folds: {r.Models_Compared or '-'} "
              f"(Deep Corr-Encoder v1: {r.Deep_CorrEncoder_v1_Folds} folds, {r.Deep_CorrEncoder_v1_Table}; RespDiff "
              f"finished: {r.RespDiff_Finished_Folds})")
    print(f"\nTraining time ({subject_set}; per fold mean ± SD; the whole LOSOCV of the compared folds):")
    for row in training.itertuples(index=False):
        epoch = (f"{row.Training_s_per_Epoch_Mean_SD} s" if row.Training_s_per_Epoch_Mean_SD != "not recorded"
                 else "not recorded")
        ratio = f", x{row.Ratio_to_Proposed_Single:.1f} of Proposed (single model)" \
            if finite(row.Ratio_to_Proposed_Single) else ""
        print(f"  {row.Dataset:<13} {row.Model:<24} n {row.Folds:3d}: {row.Training_s_per_Fold_Mean_SD} s per fold "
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
    print(f"\n{len(skipped_frame)} skipped (see Skipped); tables: {path or 'the CSV files'} (CSV files in {out_root})")


if __name__ == "__main__":
    main()

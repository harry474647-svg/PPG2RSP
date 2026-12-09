# -*- coding: utf-8 -*-
r"""261127_Model_TestTime: the test (inference) time of the three models of the comparison, measured on one device
with the stored models of every LOSOCV fold - nothing is trained.

Models (stored)
  RRWaveNet          CapnoBase 261007 full (D:\PPG2RSP_RRWaveNet_Inspired\261007_RRWaveNet_NoEvent_v1), BIDMC and STEAM2
                     261013 with the weight decay selected in the fold (261013_RRWavNet_STEAM_BIDMC_v1);
                     Members\m{k}\Models\{subject}_best.pth; timed as one model (m0) and as the ensemble of 3 (m0-m2,
                     outputs averaged), as the final results
  Deep Corr-Encoder  261106_DeepCorrencoder_PaperStyle_All (D:\PPG2RSP_RRWaveNet_Inspired\261106_DeepCorrencoder_
                     PaperStyle_All, BIDMC and CapnoBase by its v2 script, STEAM2 by the first run):
                     Deep_Correncoder\{Dataset}\Models\{subject}_01_low_best.pth (CorrEncoderNet, 0.1-0.5 Hz PPG input)
  RespDiff           the official RespDiff code with 400 epochs: 261126_RespDiff_Official_AllDatasets_Epoch100 with
                     EPOCHS = 400, results in D:\PPG2RSP_RRWaveNet_Inspired\261124_RespDiff_Official_AllDatasets_v2,
                     respdiff_fft (FFT loss): {Dataset}\Models\{subject}_final.pth (the model after epoch 400) of every
                     finished fold, i.e. with Fold_Results\{subject}_ddpm50.json trained with 400 epochs (its
                     Training_Key). A fold still training has no such file and is not timed; a fold trained with other
                     epochs is skipped (Skipped sheet). The model and its sampler are those of the official script
                     (imported, unchanged).

Test windows of the held-out subject, as each model is tested in its own run
  RRWaveNet          10 s windows without overlap (640 samples, 64 Hz), read by the version's own script (its
                     preprocessing; SubjectWindowDataset "test": every kept window, min-max normalized); batch 48
  Deep Corr-Encoder  10 s windows without overlap (1250 samples, 125 Hz) that passed the run's quality check, from its
                     preprocessing cache (Deep_Correncoder\{Dataset}\Processed_Subject_Cache), z-scored per window and
                     clipped at +-5 as in the run; batch 32 (its BATCH_SIZE), mixed precision (AMP) on the GPU as its
                     test prediction
  RespDiff           5 s segments without overlap (150 samples, 30 Hz), each min-max scaled to [-1, 1]: the scaled PPG
                     segments the run sampled, stored with its predictions (Predictions\{subject}_ddpm50.npz,
                     recording{k}_ppg), in recording order; the count is checked against the run's Segments
                     (Windows_Match_Stored). DDPM over the 50 steps with 100 samples per segment averaged (N_Samples of
                     the fold), test batch 64, the RNN in micro-batches of the run (Sample_Micro_Batch of the fold) -
                     the sampling of test_fold of the official script

What is timed (Test_Seconds of a fold): the model's inference over every test window of the held-out subject - the
inputs moved to the device, the forward pass (RespDiff: the whole sampling loop), the outputs moved back to the CPU -
in the batches of the model's run. Not timed: reading and preprocessing the data, loading the model, scoring.
  The device is synchronised before and after; every fold is run --repeats times (default 3; RespDiff
  --respdiff-repeats, default 1, as one run of its sampling takes many minutes per fold) and the median is used; before
  the first fold of every model and dataset one untimed warm-up run (--warmup; RespDiff: one batch of 64 segments).
  Every model is timed with the global GPU settings of its own run: RRWaveNet cuDNN benchmark on; Deep Corr-Encoder
  cuDNN benchmark on and float32 matmul precision "high" (261106); RespDiff PyTorch's defaults (the official code sets
  none; TF32 matrix products on up to PyTorch 1.11, as the runs with 1.10.2).
  RespDiff: every timed fold is kept (Test_Times\respdiff_official\{Dataset}\{subject}.json) and used again when the
  script runs again (--remeasure times it again); the sampling time its run recorded is given next to it
  (Recorded_Sampling_Seconds, Recorded_Ms_per_Window). While RespDiff still trains on the same GPU, the times measured
  are slower than on a free GPU.
  Ms_per_Window = Test_Seconds / windows x 1000; Seconds_per_Recording_Minute = the time to cover one minute of a
  recording with the model's test windows = Ms_per_Window / 1000 x 60 / window shift (RRWaveNet 6 windows per minute,
  Deep Corr-Encoder 6, RespDiff 12).

Subjects: every fold with a stored model (RespDiff: its finished 400-epoch folds); the summary leaves out the MAE issue
subjects of the final results (CapnoBase 0115, BIDMC 27, STEAM2 12_YJJ, 22_LMS, 26_CKK; --all-subjects keeps them).

Outputs (D:\PPG2RSP_RRWaveNet_Inspired\261127_Model_TestTime)
  261127_Model_TestTime.xlsx
    Summary   per dataset (and all datasets) and model: folds, test time per fold, per window and per recording minute
              (mean +- SD, median), parameters, device
    Folds     every fold and model: windows, repeats, test time (median, mean, min of the repeats), per window, per
              recording minute (RespDiff: also the sampling time its run recorded)
    Skipped   folds without a stored model, test windows or cache; RespDiff folds of other epochs
    Settings  device, PyTorch, repeats, batches, folders
  Folds.csv, Summary.csv
  Test_Times\respdiff_official\{Dataset}\{subject}.json   RespDiff folds timed (reused)

Run: python 261127_Model_TestTime.py     (Spyder: runfile(...), no options needed; on the GPU of the runs)
Options: --datasets, --models rrwavenet correncoder respdiff, --subjects Dataset:Subject ..., --repeats,
  --respdiff-repeats, --warmup, --remeasure, --all-subjects, --cpu, --gpu, --root-261007, --root-261013,
  --script-261007, --script-261013, --correncoder-root, --correncoder-script, --respdiff-run-root, --respdiff-variant,
  --respdiff-epochs, --respdiff-script, --rrwavenet-batch, --correncoder-batch, --capnobase-path, --bidmc-path,
  --steam2-ppg-dir, --steam2-rsp-dir, --output-root
"""

import argparse
import importlib.util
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

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

NAME = "261127_Model_TestTime"
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
OUTPUT_ROOT = WORKSPACE / NAME
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
ALL = "All datasets"
KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam2"}
ISSUE_SUBJECTS = {"STEAM2": ("22_LMS", "26_CKK", "12_YJJ"), "BIDMC": ("27",), "CapnoBase": ("0115",)}
MODELS = ("rrwavenet", "correncoder", "respdiff")
LABELS = {"rrwavenet_single": "RRWaveNet (single model, m0)", "rrwavenet_ensemble": "RRWaveNet (ensemble of 3)",
          "correncoder": "Deep Corr-Encoder", "respdiff": "RespDiff"}
LABEL_ORDER = tuple(LABELS.values())

# RRWaveNet (final results)
ROOT_261007 = WORKSPACE / "261007_RRWaveNet_NoEvent_v1"
ROOT_261013 = WORKSPACE / "261013_RRWavNet_STEAM_BIDMC_v1"
SCRIPTS = {"261007": "261007_RRWaveNet_Ensemble_NoEvent.py", "261013": "261013_RRWaveNet_Adult_SubjectVal_WD.py"}
SOURCE = {"CapnoBase": "261007", "BIDMC": "261013", "STEAM2": "261013"}
VARIANT_261007 = "full"
WINDOW = "w10s_nonoverlap"
MEMBERS = (0, 1, 2)
RRWAVENET_BATCH = 48  # BATCH_SIZE of 261007 / 261013
RRWAVENET_WINDOW_SEC, RRWAVENET_SHIFT_SEC = 10.0, 10.0

# Deep Corr-Encoder (261106_DeepCorrencoder_PaperStyle_All, v2)
CORRENCODER_ROOT = WORKSPACE / "261106_DeepCorrencoder_PaperStyle_All"
CORRENCODER_SCRIPT = "261106_DeepCorrencoder_PaperStyle_All_v2.py"
CORRENCODER_FOLDER = "Deep_Correncoder"  # {root}\Deep_Correncoder\{Dataset}
CORRENCODER_FEATURES = ("low",)  # model 01_low: the 0.1-0.5 Hz PPG input

# RespDiff: the official code, the run with 400 epochs (261126_RespDiff_Official_AllDatasets_Epoch100, EPOCHS = 400)
RESPDIFF_RUN_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2"
RESPDIFF_SCRIPTS = ("261126_RespDiff_Official_AllDatasets_Epoch100.py", "261124_RespDiff_Official_AllDatasets.py")
RESPDIFF_VARIANT = "respdiff_fft"
RESPDIFF_EPOCHS = 400
RESPDIFF_SAMPLING = "ddpm50"
RESPDIFF_STORE = "respdiff_official"  # Test_Times\respdiff_official\{Dataset}\{subject}.json

# Global GPU settings of each model's own run (set before it is timed). PyTorch's defaults: cuDNN benchmark off, TF32
# in cuDNN on, TF32 matrix products on up to PyTorch 1.11 (the runs: 1.10.2) and off from 1.12.
MATMUL_TF32_DEFAULT = tuple(int(x) for x in re.findall(r"\d+", torch.__version__)[:2]) < (1, 12)
BACKENDS = {
    "rrwavenet": {"benchmark": True, "matmul_tf32": MATMUL_TF32_DEFAULT, "precision": "highest"},  # 261007 / 261013
    "correncoder": {"benchmark": True, "matmul_tf32": True, "precision": "high"},  # 261106
    "respdiff": {"benchmark": False, "matmul_tf32": MATMUL_TF32_DEFAULT, "precision": "highest"},  # official: defaults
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
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def set_backend(model_id: str) -> None:
    """The global GPU settings of a model's own run (BACKENDS)."""
    settings = BACKENDS[model_id]
    torch.backends.cudnn.benchmark = settings["benchmark"]
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = settings["matmul_tf32"]
    if hasattr(torch, "set_float32_matmul_precision"):  # PyTorch 1.12 and later
        torch.set_float32_matmul_precision(settings["precision"])


def load_script(path: Path):
    key = str(path)
    if key not in _MODULES:
        name = "testtime_src_" + re.sub(r"\W", "_", path.stem)
        spec = importlib.util.spec_from_file_location(name, key)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[key] = module
    return _MODULES[key]


def find_script(name: str, given: Optional[Path], roots: Sequence[Path]) -> Path:
    """The script of a run: given, written in a run manifest, or found nearby."""
    candidates: List[Path] = [Path(given)] if given else []
    for root in roots:
        for manifest in sorted(Path(root).glob("run_manifest*.json")):
            script = (read_json(manifest) or {}).get("script") if manifest.is_file() else None
            if script and Path(script).name == name:
                candidates.append(Path(script))
    folders = [HERE, HERE.parent, Path.cwd(), WORKSPACE] + [Path(r) for r in roots]
    if WORKSPACE.is_dir():
        folders += sorted(p for p in WORKSPACE.iterdir() if p.is_dir())
    candidates += [f / name for f in folders]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"{name} not found (run manifests of {', '.join(map(str, roots))}, {HERE}, "
                            f"{WORKSPACE}); give it with the --script option")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(run: Callable[[], None], device: torch.device, repeats: int) -> List[float]:
    """Seconds of every repeat of run(), the device synchronised before and after."""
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


class Recorder:
    """Folds and skipped folds; the warm-up done once per model and dataset."""

    def __init__(self, args, device: torch.device):
        self.args, self.device = args, device
        self.folds: List[dict] = []
        self.skipped: List[dict] = []
        self.warmed: set = set()

    def skip(self, dataset: str, model: str, subject: str, reason: str) -> None:
        self.skipped.append({"Dataset": dataset, "Model": model, "Subject": subject, "Reason": reason})
        print(f"  {model} {dataset} {subject}: skipped ({reason})", flush=True)

    def measure(self, dataset: str, label: str, subject: str, run: Callable[[], None], windows: int, window_sec: float,
                shift_sec: float, parameters: int, detail: str, extra: Optional[dict] = None, backend: str = "",
                warm: Optional[Callable[[], None]] = None, repeats: Optional[int] = None) -> dict:
        if backend:
            set_backend(backend)
        if (label, dataset) not in self.warmed:
            for _ in range(max(0, int(self.args.warmup))):
                (warm or run)()
            sync(self.device)
            self.warmed.add((label, dataset))
        seconds = timed(run, self.device, self.args.repeats if repeats is None else repeats)
        median = float(np.median(seconds))
        per_window = median / windows * 1000.0 if windows else float("nan")
        row = {"Dataset": dataset, "Subject": subject, "Issue_Subject": is_issue(dataset, subject), "Model": label,
               "Model_Detail": detail, "Parameters": parameters, "Windows": int(windows), "Window_Sec": window_sec,
               "Window_Shift_Sec": shift_sec, "Input_Minutes": windows * window_sec / 60.0,
               "Repeats": len(seconds), "Test_Seconds": median, "Test_Seconds_Mean": float(np.mean(seconds)),
               "Test_Seconds_Min": float(np.min(seconds)), "Ms_per_Window": per_window,
               "Seconds_per_Recording_Minute": per_window / 1000.0 * 60.0 / shift_sec,
               "Device": device_name(self.device), **(extra or {})}
        self.folds.append(row)
        print(f"  {label:<30} {dataset} {subject}: {windows} windows, {median:.3f} s "
              f"({per_window:.2f} ms per window, {row['Seconds_per_Recording_Minute']:.3f} s per recording minute)",
              flush=True)
        return row


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda:{device.index if device.index is not None else 0} {torch.cuda.get_device_name(device)}"
    return f"cpu ({platform.processor() or platform.machine()}, {torch.get_num_threads()} threads)"


# ===========================================================================
# RRWaveNet
# ===========================================================================

def rrwavenet_root(args, mod, spec, dataset: str, subject: str) -> Tuple[Optional[Path], str, str]:
    """Results folder of the final model of the subject's fold, its variant, and why it is missing."""
    key = KEYS[dataset]
    if SOURCE[dataset] == "261007":
        root, variant = Path(args.root_261007), VARIANT_261007
    else:
        root = Path(args.root_261013)
        found = mod.stored_selection(root, list(mod.VARIANTS.values()), spec, key, subject)
        if found is not None:
            variant = found[1].name
        else:
            variant = (read_json(mod.selection_path(root, spec, key, subject)) or {}).get("Selected_Variant")
        if not variant:
            return None, "", f"no weight decay selection ({mod.selection_path(root, spec, key, subject)})"
    return mod.condition_root(root, variant, spec, key), variant, ""


def time_rrwavenet(args, dataset: str, chosen: Dict[str, List[str]], rec: Recorder) -> None:
    source = SOURCE[dataset]
    roots = [args.root_261007] if source == "261007" else [args.root_261013]
    try:
        script = find_script(SCRIPTS[source], args.script_261007 if source == "261007" else args.script_261013, roots)
    except FileNotFoundError as exc:
        rec.skip(dataset, "RRWaveNet", "-", str(exc))
        return
    mod = load_script(script)
    for key, field, value in (("capnobase", "data_path", args.capnobase_path), ("bidmc", "data_path", args.bidmc_path),
                              ("steam2", "ppg_dir", args.steam2_ppg_dir), ("steam2", "rsp_dir", args.steam2_rsp_dir)):
        if value:
            mod.DATASET_CONFIGS[key][field] = str(value)
    spec = next(s for s in mod.WINDOW_SPECS if s.name == WINDOW)
    print(f"\nRRWaveNet {dataset}: test windows and models of {script.name} ({source})", flush=True)
    data = mod.load_dataset(KEYS[dataset], spec)
    build = (mod.VARIANTS[VARIANT_261007] if source == "261007" else next(iter(mod.VARIANTS.values()))).options.build
    device = rec.device
    models = [build().to(device).eval() for _ in args.members]
    parameters = count_parameters(models[0])
    for subject in sorted(data):
        if not wanted(chosen, dataset, subject):
            continue
        root, variant, reason = rrwavenet_root(args, mod, spec, dataset, subject)
        if root is None:
            rec.skip(dataset, "RRWaveNet", subject, reason)
            continue
        checkpoints = [root / "Members" / f"m{m}" / "Models" / f"{mod.safe_tag(subject)}_best.pth" for m in args.members]
        missing = [str(p) for p in checkpoints if not p.exists()]
        if missing:
            rec.skip(dataset, "RRWaveNet", subject, f"no stored model ({'; '.join(missing)})")
            continue
        for model, checkpoint in zip(models, checkpoints):
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            model.eval()
        dataset_test = mod.SubjectWindowDataset(data, [subject], "test", False)
        inputs = torch.stack([dataset_test[i][0] for i in range(len(dataset_test))]).float()  # (windows, 1, 640)

        def run_members(members: Sequence[nn.Module]) -> Callable[[], None]:
            def run() -> None:
                with torch.no_grad():
                    for x in batched(inputs, args.rrwavenet_batch):
                        x = x.to(device)
                        out = torch.stack([m(x) for m in members]).mean(dim=0)
                        out.cpu()
            return run

        detail = f"{source} {variant}"
        rec.measure(dataset, LABELS["rrwavenet_single"], subject, run_members(models[:1]), len(inputs),
                    RRWAVENET_WINDOW_SEC, RRWAVENET_SHIFT_SEC, parameters, f"{detail}, m{args.members[0]}",
                    backend="rrwavenet")
        rec.measure(dataset, LABELS["rrwavenet_ensemble"], subject, run_members(models), len(inputs),
                    RRWAVENET_WINDOW_SEC, RRWAVENET_SHIFT_SEC, parameters * len(models),
                    f"{detail}, {' '.join(f'm{m}' for m in args.members)} (outputs averaged)", backend="rrwavenet")
        del inputs, dataset_test
    del data, models
    mod.release_memory(device)


# ===========================================================================
# Deep Corr-Encoder (261106_DeepCorrencoder_PaperStyle_All, v2)
# ===========================================================================

def correncoder_cache_files(ce, root: Path, dataset: str, subject: str) -> List[Path]:
    """The run's preprocessing cache of a subject (STEAM2: one file per session piece, stacked by the run)."""
    cache, key = root / "Processed_Subject_Cache", KEYS[dataset]
    if dataset == "STEAM2":
        return sorted(cache.glob(f"{ce.safe_tag(key)}_{ce.safe_tag(subject)}__*_processed.npz"))
    single = Path(ce.get_cache_path(str(cache), key, subject))
    return [single] if single.is_file() else []


def time_correncoder(args, dataset: str, chosen: Dict[str, List[str]], rec: Recorder) -> None:
    root = Path(args.correncoder_root) / CORRENCODER_FOLDER / dataset
    try:
        in_run = Path(args.correncoder_root) / CORRENCODER_SCRIPT  # the copy the run was made with, first
        script = find_script(CORRENCODER_SCRIPT, args.correncoder_script or (in_run if in_run.is_file() else None),
                             [Path(args.correncoder_root)])
    except FileNotFoundError as exc:
        rec.skip(dataset, "Deep Corr-Encoder", "-", str(exc))
        return
    device = rec.device
    ce = load_script(script)
    # its module-level device (cuda:0 when there is a GPU): the device used here
    ce.device = device
    ce.AMP_ENABLED = bool(ce.USE_AMP) and device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.set_device(device)
    config = next(c for c in ce.MODEL_CONFIGS if tuple(c["feature_keys"]) == CORRENCODER_FEATURES)
    suffix = f"_{config['name']}_best.pth"
    checkpoints = sorted((root / "Models").glob(f"*{suffix}"))
    print(f"\nDeep Corr-Encoder {dataset}: {len(checkpoints)} stored folds under {root} ({script.name})", flush=True)
    if not checkpoints:
        rec.skip(dataset, "Deep Corr-Encoder", "-", f"no stored model in {root / 'Models'}")
        return
    model = ce.build_model_from_config(config)[0].to(device).eval()
    parameters = count_parameters(model)
    batch = int(args.correncoder_batch or ce.BATCH_SIZE)
    for checkpoint in checkpoints:
        subject = checkpoint.name[: -len(suffix)]
        if not wanted(chosen, dataset, subject):
            continue
        files = correncoder_cache_files(ce, root, dataset, subject)
        if not files:
            rec.skip(dataset, "Deep Corr-Encoder", subject, "no preprocessing cache (Processed_Subject_Cache)")
            continue
        parts = []
        for path in files:
            with np.load(path, allow_pickle=False) as cached:
                parts.append(cached["low"].astype(np.float32))
        # build_split_arrays of the run: every window z-scored, clipped at +-INPUT_CLIP_VALUE; (windows, 1, 1250)
        inputs = ce.to_channel_tensor(ce.instance_zscore_normalize(np.concatenate(parts, axis=0),
                                                                   clip_value=ce.INPUT_CLIP_VALUE))
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()

        def run() -> None:
            with torch.no_grad():  # the test prediction of train_one_model: batches of 32, AMP on the GPU
                for x in batched(inputs, batch):
                    with ce.autocast_context():
                        pred = model(x.to(device))
                    pred.squeeze(1).float().cpu()

        rec.measure(dataset, LABELS["correncoder"], subject, run, len(inputs), float(ce.WIN_SEC), float(ce.STRIDE_SEC),
                    parameters, f"261106 v2 CorrEncoderNet {config['name']}"
                                f"{', mixed precision' if ce.AMP_ENABLED else ''} ({len(files)} cache file(s))",
                    backend="correncoder")
        del inputs, parts
    del model
    release(device)


# ===========================================================================
# RespDiff (official code, 400 epochs): finished folds
# ===========================================================================

def respdiff_script(args) -> Path:
    """The official script of the run (261126 or 261124: the same model and sampler)."""
    errors = []
    for name in RESPDIFF_SCRIPTS:
        try:
            return find_script(name, args.respdiff_script, [Path(args.respdiff_run_root)])
        except FileNotFoundError as exc:
            errors.append(str(exc))
    raise FileNotFoundError("; ".join(errors))


def time_respdiff(args, dataset: str, chosen: Dict[str, List[str]], rec: Recorder) -> None:
    root = Path(args.respdiff_run_root) / args.respdiff_variant / dataset
    results = sorted((root / "Fold_Results").glob(f"*_{RESPDIFF_SAMPLING}.json"))
    print(f"\nRespDiff {dataset}: {len(results)} fold results under {root} (official code, {args.respdiff_variant}, "
          f"{args.respdiff_epochs} epochs)", flush=True)
    if not results:
        rec.skip(dataset, "RespDiff", "-", f"no fold result in {root / 'Fold_Results'}")
        return
    folds = []
    for path in results:
        summary = read_json(path) or {}
        subject = str(summary.get("Subject", path.name[: -len(f"_{RESPDIFF_SAMPLING}.json")]))
        if not wanted(chosen, dataset, subject):
            continue
        epochs = (summary.get("Training_Key") or {}).get("Epochs")
        if epochs is None or int(epochs) != int(args.respdiff_epochs):
            rec.skip(dataset, "RespDiff", subject, f"trained with {epochs} epochs, not {args.respdiff_epochs}")
            continue
        folds.append((subject, summary))
    device = rec.device
    rd = model = variant = None
    parameters = 0
    for subject, summary in folds:
        kept = Path(args.output_root) / "Test_Times" / RESPDIFF_STORE / dataset / f"{subject}.json"
        row = None if args.remeasure else read_json(kept)
        if row:
            rec.folds.append(row)
            print(f"  {row['Model']:<30} {dataset} {subject}: {row['Ms_per_Window']:.2f} ms per window (kept, {kept})",
                  flush=True)
            continue
        checkpoint = root / "Models" / f"{subject}_final.pth"
        stored = root / "Predictions" / f"{subject}_{RESPDIFF_SAMPLING}.npz"
        if not checkpoint.is_file() or not stored.is_file():
            rec.skip(dataset, "RespDiff", subject, f"no stored model ({checkpoint.name})" if not checkpoint.is_file()
                     else f"no stored predictions with the test segments ({stored.name})")
            continue
        if model is None:  # the official model (36.9 M parameters), built once
            try:
                script = respdiff_script(args)
            except FileNotFoundError as exc:
                rec.skip(dataset, "RespDiff", "-", str(exc))
                return
            rd = load_script(script)
            variant = rd.VARIANTS[args.respdiff_variant]
            model = rd.DiffusionPipeline(variant, device).to(device)
            parameters = count_parameters(model)
            print(f"  RespDiff model of {script.name}: {parameters:,} parameters", flush=True)
        with np.load(stored, allow_pickle=False) as p:  # recording{k}_ppg: the scaled PPG segments, joined
            names = sorted((k for k in p.files if re.fullmatch(r"recording\d+_ppg", k)),
                           key=lambda k: int(re.findall(r"\d+", k)[0]))
            segments = [p[k].astype(np.float32).reshape(-1, int(rd.SEGMENT_LEN)) for k in names]
        if not segments:
            rec.skip(dataset, "RespDiff", subject, f"no test segment in {stored.name}")
            continue
        inputs = torch.from_numpy(np.concatenate(segments, axis=0))[:, None, :]  # SegmentDataset items: (1, 150)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        n_samples = int(summary.get("N_Samples") or rd.N_SAMPLES)
        micro = int(summary.get("Sample_Micro_Batch", rd.SAMPLE_MICRO_BATCH))
        batch = int(rd.TEST_BATCH)
        seed = rd.stable_seed("261124-respdiff-sample", variant.name, KEYS[dataset], subject, RESPDIFF_SAMPLING)

        def run() -> None:  # test_fold of the official script: batches of 64 in order, 100 samples averaged
            rd.set_seed(seed)
            with torch.no_grad():
                for x in batched(inputs, batch):
                    model.sample(x.to(device), RESPDIFF_SAMPLING, n_samples, micro)[:, :, 0, :].mean(dim=1).numpy()

        def warm() -> None:  # one batch
            with torch.no_grad():
                model.sample(inputs[:batch].to(device), RESPDIFF_SAMPLING, n_samples, micro)

        stored_segments = summary.get("Segments")
        recorded = summary.get("Sampling_Seconds")
        recorded_ms = (float(recorded) / int(stored_segments) * 1000.0
                       if recorded is not None and stored_segments else float("nan"))
        row = rec.measure(dataset, LABELS["respdiff"], subject, run, len(inputs), float(rd.SEGMENT_SEC),
                          float(rd.SEGMENT_SEC), parameters,
                          f"official RespDiff ({variant.name}), {args.respdiff_epochs} epochs, DDPM {rd.NUM_STEPS} "
                          f"steps x {n_samples} samples, batch {batch}, micro-batch {micro}",
                          {"Windows_Stored": "" if stored_segments is None else int(stored_segments),
                           "Windows_Match_Stored": ("no Segments in the fold result" if stored_segments is None else
                                                    "yes" if int(stored_segments) == len(inputs) else "no"),
                           "Recorded_Sampling_Seconds": float("nan") if recorded is None else float(recorded),
                           "Recorded_Ms_per_Window": recorded_ms},
                          backend="respdiff", warm=warm, repeats=args.respdiff_repeats)
        write_json(kept, row)
        del inputs, segments
    del model
    release(device)



def release(device: torch.device) -> None:
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ===========================================================================
# Summary
# ===========================================================================

def mean_sd(values: pd.Series, digits: int) -> str:
    values = values.astype(float).dropna()
    if values.empty:
        return ""
    if len(values) == 1:
        return f"{values.iloc[0]:.{digits}f}"
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f} ({values.median():.{digits}f})"


def summary_table(folds: pd.DataFrame, datasets: Sequence[str]) -> pd.DataFrame:
    rows = []
    groups = [(d, folds[folds.Dataset == d]) for d in datasets] + [(ALL, folds)]
    for group, frame in groups:
        for label in LABEL_ORDER:
            part = frame[frame.Model == label]
            if part.empty:
                continue
            rows.append({
                "Dataset": group, "Model": label, "Folds": int(len(part)), "Windows": int(part.Windows.sum()),
                "Parameters": int(part.Parameters.iloc[0]),
                "Test_Seconds_per_Fold_Mean": float(part.Test_Seconds.mean()),
                "Test_Seconds_per_Fold_SD": float(part.Test_Seconds.std(ddof=1)) if len(part) > 1 else float("nan"),
                "Test_Seconds_per_Fold_Median": float(part.Test_Seconds.median()),
                "Test_Seconds_Total": float(part.Test_Seconds.sum()),
                "Ms_per_Window_Mean": float(part.Ms_per_Window.mean()),
                "Ms_per_Window_SD": float(part.Ms_per_Window.std(ddof=1)) if len(part) > 1 else float("nan"),
                "Seconds_per_Recording_Minute_Mean": float(part.Seconds_per_Recording_Minute.mean()),
                "Seconds_per_Recording_Minute_SD": (float(part.Seconds_per_Recording_Minute.std(ddof=1))
                                                    if len(part) > 1 else float("nan")),
                "Test_Seconds_per_Fold": mean_sd(part.Test_Seconds, 3),
                "Ms_per_Window": mean_sd(part.Ms_per_Window, 2),
                "Seconds_per_Recording_Minute": mean_sd(part.Seconds_per_Recording_Minute, 4),
                "Window_Sec": float(part.Window_Sec.iloc[0]), "Window_Shift_Sec": float(part.Window_Shift_Sec.iloc[0]),
                "Device": str(part.Device.iloc[0]),
            })
    return pd.DataFrame(rows)


# ===========================================================================
# Main
# ===========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test (inference) time of RRWaveNet, the Deep Corr-Encoder (261106) "
                                            "and RespDiff (official code, 400 epochs) with the stored models of every "
                                            "LOSOCV fold")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--subjects", nargs="+", default=None, help="Dataset:Subject (default: every fold)")
    p.add_argument("--repeats", type=int, default=3, help="timed runs of every fold; the median is used (default 3)")
    p.add_argument("--warmup", type=int, default=1, help="untimed runs before the first fold of every model and "
                                                         "dataset (default 1)")
    p.add_argument("--all-subjects", action="store_true", help="keep the MAE issue subjects in the summary")
    p.add_argument("--cpu", action="store_true", help="time on the CPU")
    p.add_argument("--gpu", type=int, default=0, help="GPU index (default 0, as the runs)")
    p.add_argument("--members", nargs="+", type=int, default=list(MEMBERS), help="RRWaveNet members (default 0 1 2)")
    p.add_argument("--root-261007", type=Path, default=ROOT_261007)
    p.add_argument("--root-261013", type=Path, default=ROOT_261013)
    p.add_argument("--script-261007", type=Path, default=None)
    p.add_argument("--script-261013", type=Path, default=None)
    p.add_argument("--correncoder-root", type=Path, default=CORRENCODER_ROOT)
    p.add_argument("--correncoder-script", type=Path, default=None)
    p.add_argument("--respdiff-run-root", type=Path, default=RESPDIFF_RUN_ROOT,
                   help="results folder of the official 400-epoch run")
    p.add_argument("--respdiff-variant", choices=("respdiff_fft", "respdiff_nofft"), default=RESPDIFF_VARIANT)
    p.add_argument("--respdiff-epochs", type=int, default=RESPDIFF_EPOCHS, help="the folds trained with these epochs")
    p.add_argument("--respdiff-script", type=Path, default=None, help=f"default: {RESPDIFF_SCRIPTS[0]}")
    p.add_argument("--respdiff-repeats", type=int, default=1, help="timed RespDiff runs per fold (default 1)")
    p.add_argument("--remeasure", action="store_true", help="time the kept RespDiff folds again")
    p.add_argument("--rrwavenet-batch", type=int, default=RRWAVENET_BATCH)
    p.add_argument("--correncoder-batch", type=int, default=None, help="default: BATCH_SIZE of 261106 (32)")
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
    datasets = [d for d in DATASETS if d in args.datasets and (not chosen or d in chosen)]
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    print(f"{NAME}: device {device_name(device)}, {args.repeats} timed runs per fold (median), warm-up "
          f"{args.warmup}; results under {out_root}")
    rec = Recorder(args, device)
    steps = {"rrwavenet": time_rrwavenet, "correncoder": time_correncoder, "respdiff": time_respdiff}
    for dataset in datasets:
        for model in MODELS:
            if model in args.models:
                steps[model](args, dataset, chosen, rec)
    folds = pd.DataFrame(rec.folds)
    skipped = pd.DataFrame(rec.skipped, columns=["Dataset", "Model", "Subject", "Reason"])
    if folds.empty:
        write_excel(out_root / f"{NAME}.xlsx", {"Skipped": skipped})
        raise SystemExit("No fold was timed (see Skipped).")
    used = folds if args.all_subjects else folds[~folds.Issue_Subject.astype(bool)]
    summary = summary_table(used, [d for d in datasets if d in set(used.Dataset)])
    subject_set = "all subjects" if args.all_subjects else "MAE issue subjects left out"
    settings = pd.DataFrame([
        ("Device", device_name(device)), ("PyTorch", torch.__version__), ("Python", platform.python_version()),
        ("Timed runs per fold", f"{args.repeats} (median used); RespDiff {args.respdiff_repeats}"),
        ("Warm-up", f"{args.warmup} untimed run(s) before the first fold of every model and dataset (RespDiff: one "
                    "batch)"),
        ("GPU settings per model", "; ".join(f"{k}: {v}" for k, v in BACKENDS.items())),
        ("Summary subjects", subject_set),
        ("What is timed", "inference over every test window of the held-out subject: inputs to the device, forward "
                          "pass (RespDiff: the whole sampling loop), outputs to the CPU; not reading / preprocessing / "
                          "model loading / scoring"),
        ("RRWaveNet", f"CapnoBase 261007 {VARIANT_261007} ({args.root_261007}), BIDMC / STEAM2 261013 with the weight "
                      f"decay selected in the fold ({args.root_261013}); 10 s windows without overlap; batch "
                      f"{args.rrwavenet_batch}; single model m{args.members[0]} and ensemble of "
                      f"{' '.join(f'm{m}' for m in args.members)} (outputs averaged)"),
        ("Deep Corr-Encoder", f"261106_DeepCorrencoder_PaperStyle_All ({Path(args.correncoder_root) / CORRENCODER_FOLDER}"
                              "), model 01_low; 10 s windows without overlap (125 Hz) from its preprocessing cache, "
                              f"z-scored; batch {args.correncoder_batch or 32}; mixed precision (AMP) on the GPU"),
        ("RespDiff", f"official RespDiff code ({args.respdiff_variant}), {args.respdiff_epochs}-epoch folds of "
                     f"{args.respdiff_run_root} (Models\\{{subject}}_final.pth); 5 s segments (30 Hz) of the stored "
                     "predictions, min-max scaled; DDPM 50 steps x 100 samples (N_Samples of the fold), batch 64, "
                     "micro-batch of the fold; timed folds kept in Test_Times\\respdiff_official (reused; --remeasure)"),
        ("Per recording minute", "Ms_per_Window / 1000 x 60 / window shift: RRWaveNet 6, Deep Corr-Encoder 6, "
                                 "RespDiff 12 windows per minute of recording"),
        ("MAE issue subjects", "; ".join(f"{d} {', '.join(ISSUE_SUBJECTS[d])}" for d in DATASETS)),
    ], columns=["Item", "Value"])
    summary.to_csv(out_root / "Summary.csv", index=False, encoding="utf-8-sig")  # first: kept if Excel fails
    folds.to_csv(out_root / "Folds.csv", index=False, encoding="utf-8-sig")
    path = write_excel(out_root / f"{NAME}.xlsx", {"Summary": summary, "Folds": folds, "Skipped": skipped,
                                                   "Settings": settings})
    print(f"\nTest time ({subject_set}; mean ± SD (median)):")
    for row in summary.itertuples(index=False):
        print(f"  {row.Dataset:<13} {row.Model:<30} {row.Folds:3d} folds: {row.Test_Seconds_per_Fold} s per fold, "
              f"{row.Ms_per_Window} ms per window, {row.Seconds_per_Recording_Minute} s per recording minute")
    print(f"\n{len(folds)} timed folds, {len(skipped)} skipped; tables: {path or 'the CSV files'} (CSV files in "
          f"{out_root})")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
r"""261229_DeepCorrEncoder_fv: the Deep Corr-Encoder of 261106_DeepCorrencoder_PaperStyle_Final trained again (LOSOCV,
every subject) on the data as RespDiff prepares them (261126_RespDiff_Official_AllDatasets_Epoch100), so that every
model uses one preprocessing and one data selection; test outputs saved for the common evaluation.

The data (RespDiff, its own functions load_dataset and stack_scaled are called; nothing of it is changed)
----------------------------------------------------------------------------------------------------------
* recordings: CapnoBase PPG and CO2 capnogram, BIDMC PPG and impedance, STEAM2 PPG and belt (sessions split at their
  boundary events, every piece a recording); no labels, no artifact spans, no quality check: every recording and every
  segment is used; a missing sample (NaN) interpolated linearly;
* PPG and respiratory signal resampled to 30 Hz (scipy.signal.resample); the respiratory signal low-pass filtered
  (Butterworth order 8, 1 Hz, filtfilt), polarity and timing as recorded; the PPG not filtered;
* non-overlapping 5 s segments (150 samples); per segment min-max: PPG to [-1, 1], respiratory signal to [0, 1] (a
  constant segment to the lower bound).

What changes from 261106 (the data only)
----------------------------------------
  261106: 125 Hz, 10 s windows; PPG flipped by its skewness, band-passed 0.1-0.5 Hz (the model input "low"), z-scored
          per window (clipped at +-5); target band-passed 0.1-0.5 Hz, flipped per recording to correlate positively
          with the PPG, z-scored per window; a window kept only when its target is periodic and correlates with the
          PPG input (r >= 0.03); a missing sample set to the median
  here:   the RespDiff data above, every segment, as they are (no z-scoring, no flip, no band-pass, no check)
  The 261106 code is loaded and run as it is; this file only gives it these data (its load_dataset and
  build_split_arrays replaced) and sets its window globals (5 s, 30 Hz; its own 30 s segment metrics: 6 segments).
Not changed: the model (CorrEncoderNet 01_low, 120,209 parameters, its layers and kernel sizes in samples: at 30 Hz
they span about 4 times the time they span at 125 Hz), the loss, AdamW (learning rate 2e-4, weight decay 5e-4),
ReduceLROnPlateau, up to 200 epochs with early stopping (patience 40), batch 32 with subject-balanced sampling, input
noise, AMP, the validation subjects (12%, at least 3), seed 42, its own metrics and figures, its resume.

Outputs (OUTPUT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\261106_DeepCorrencoder_PaperStyle_All\261229_DeepCorrEncoder_fv)
  {Dataset}\Models, Learning_Curves, Waveform_Comparison_30sec, Metrics            (the 261106 code)
  Combined_Metrics\LOSO_CorrEncoder_Ablation_AllDatasets_*.csv                       (the 261106 code)
  {Dataset}\Predictions\{subject}_test_outputs.npz    held-out subject, 30 Hz: segment_output (segments x 150, the
      model output), per recording i recording{i}_output (its segments joined, not filtered), recording{i}_reference
      and recording{i}_ppg (as RespDiff stores them: scaled segments joined), recording_names, segment_counts,
      checkpoint_signature (the same layout as 261229_RRWaveNet_fv)
  {Dataset}\Fold_Results\{subject}.json               epochs, training time, segments, parameters
  Combined_Metrics\Folds_AllDatasets.csv, 261229_DeepCorrEncoder_fv_provenance.json

Resume: run again; the folds done are kept (the resume of 261106 with its settings record; results made with other
settings are moved to Replaced_<time> by it); --rerun trains every fold again.
Run (GPU; Spyder: runfile, no options needed):
  python 261229_DeepCorrEncoder_fv.py [--output-root ...] [--datasets steam2 bidmc capnobase] [--rerun]
261106_DeepCorrencoder_PaperStyle_Final.py and 261126_RespDiff_Official_AllDatasets_Epoch100.py must be in the same
folder; the data paths of the RespDiff code are used.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

NAME = "261229_DeepCorrEncoder_fv"
CE_SCRIPT = "261106_DeepCorrencoder_PaperStyle_Final.py"
RD_SCRIPT = "261126_RespDiff_Official_AllDatasets_Epoch100.py"
OUTPUT_ROOT = Path(r"D:\PPG2RSP_RRWaveNet_Inspired\261106_DeepCorrencoder_PaperStyle_All") / NAME
FEATURES = ("low",)  # the model of 261106: 01_low (its single input channel; here the RespDiff PPG segment)
DATASETS = ("steam2", "bidmc", "capnobase")  # the order of 261106
METRIC_SEGMENT_SEC = 30.0  # the segments of the 261106 metrics (30 s)
PREPROCESSING = ("261126_RespDiff_Official_AllDatasets_Epoch100 load_dataset + stack_scaled: 30 Hz, 5 s segments, "
                 "respiratory 1 Hz low-pass, PPG [-1, 1], respiratory [0, 1] per segment, every segment")
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else HERE / f"{NAME}.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_signature(path: Path) -> str:
    stat = Path(path).stat()
    return f"{stat.st_size}:{int(stat.st_mtime)}"


def load_module(name: str, filename: str):
    path = HERE / filename
    if not path.is_file():
        raise FileNotFoundError(f"{filename} not found next to {THIS_FILE.name}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_modules():
    """(the 261106 code, the RespDiff code), unchanged."""
    return load_module("ce_261106_fv", CE_SCRIPT), load_module("rd_261126_fv", RD_SCRIPT)


def respdiff_data(rd, key: str) -> Dict[str, dict]:
    """{subject: names and segment counts of its recordings, PPG and respiratory segments}: the 5 s segments of the
    RespDiff code (load_dataset) scaled as it scales them (stack_scaled), recordings in its order."""
    data = {}
    for subject, recordings in rd.load_dataset(key).items():
        ppg, resp, constant = rd.stack_scaled(recordings)
        data[str(subject)] = {"names": [str(r["name"]) for r in recordings],
                              "counts": [int(len(r["ppg"])) for r in recordings],
                              "ppg": np.asarray(ppg, dtype=np.float32), "resp": np.asarray(resp, dtype=np.float32),
                              "constant": int(constant)}
    return data


def save_test_outputs(path: Path, item: dict, prediction: np.ndarray, fs: int, segment_sec: float, **extra) -> None:
    """The outputs of a held-out subject (the same file layout for every model of the common evaluation)."""
    arrays, offset = {}, 0
    for i, count in enumerate(item["counts"]):
        part = slice(offset, offset + count)
        arrays[f"recording{i}_output"] = np.asarray(prediction[part], dtype=np.float32).reshape(-1)
        arrays[f"recording{i}_reference"] = item["resp"][part].reshape(-1)
        arrays[f"recording{i}_ppg"] = item["ppg"][part].reshape(-1)
        offset += count
    if offset != len(prediction):
        raise RuntimeError(f"{path.name}: {len(prediction)} outputs for {offset} segments")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, recording_names=np.asarray(item["names"]), segment_counts=np.asarray(item["counts"]),
                        segment_output=np.asarray(prediction, dtype=np.float32), fs=np.asarray(fs),
                        segment_sec=np.asarray(segment_sec), **{k: np.asarray(v) for k, v in extra.items()}, **arrays)


def configure(ce, rd) -> Dict[str, Dict[str, dict]]:
    """The 261106 code given the RespDiff data: its load_dataset, build_split_arrays, metric functions (fs), settings
    record and train_one_model (outputs saved) replaced or wrapped; its window globals set. Returns the data read."""
    fs, segment_sec = int(rd.FS), float(rd.SEGMENT_SEC)
    data: Dict[str, Dict[str, dict]] = {}

    def load_dataset(dataset_key, dirs):
        del dirs  # no cache: the RespDiff data are read once per run
        print(f"\nLoading dataset: {ce.DATASET_CONFIGS[dataset_key]['label']} (RespDiff preprocessing)", flush=True)
        if dataset_key not in data:
            data[dataset_key] = respdiff_data(rd, dataset_key)
        return {subject: {"low": item["ppg"], "y": item["resp"], "fs": fs}
                for subject, item in data[dataset_key].items()}

    def build_split_arrays(subject_data, subjects, feature_keys, return_subject_ids=False):
        """The arrays of 261106 (primary input, no auxiliary input, target, subject ids) without its z-scoring: the
        segments as RespDiff scales them."""
        if tuple(feature_keys) != FEATURES:
            raise ValueError(f"{NAME} trains the model {FEATURES} only, not {feature_keys}")
        used = [subject for subject in subjects if len(subject_data[subject]["y"])]
        if not used:
            raise RuntimeError(f"No samples found for subjects: {subjects}")
        primary = np.concatenate([subject_data[s]["low"] for s in used], axis=0).astype(np.float32)
        y = np.concatenate([subject_data[s]["y"] for s in used], axis=0).astype(np.float32)
        ids = np.repeat(np.asarray(used), [len(subject_data[s]["y"]) for s in used]) if return_subject_ids else None
        return primary, None, y, ids

    evaluate_segments, evaluate_overall = ce.evaluate_30sec_segments, ce.evaluate_overall

    def evaluate_30sec_segments(pred_windows, true_windows, fs_metric=fs):
        return evaluate_segments(pred_windows, true_windows, fs=fs_metric)

    def evaluate_overall_fs(pred_windows, true_windows, fs_metric=fs):
        return evaluate_overall(pred_windows, true_windows, fs=fs_metric)

    settings_record = ce.run_settings_record

    def run_settings_record(dataset_key):
        record = settings_record(dataset_key)
        record["Preprocessing"] = PREPROCESSING
        return record

    train_one_model = ce.train_one_model

    def train_and_save(config, dataset_key, test_subj, train_subjs, val_subjs, subject_data, dirs):
        started = time.time()
        output = train_one_model(config, dataset_key, test_subj, train_subjs, val_subjs, subject_data, dirs)
        seconds = time.time() - started
        item = data[dataset_key][test_subj]
        if not np.array_equal(np.asarray(output["true"], dtype=np.float32), item["resp"]):
            raise RuntimeError(f"{test_subj}: the test targets are not the RespDiff segments")
        label = ce.DATASET_CONFIGS[dataset_key]["save_name"]
        tag = ce.safe_tag(test_subj)
        checkpoint = Path(dirs["models"]) / f"{tag}_{config['name']}_best.pth"
        root = Path(dirs["root"])
        save_test_outputs(root / "Predictions" / f"{tag}_test_outputs.npz", item, np.asarray(output["pred"]), fs,
                          segment_sec, checkpoint=str(checkpoint), checkpoint_signature=file_signature(checkpoint))
        summary = {
            "Dataset": label, "Subject": test_subj, "Model": config["name"], "Seed": 42,
            "N_Params": int(output["trainable_params"]), "Epochs_Run": len(output["train_losses"]),
            "Best_Val_Loss": float(output["best_val_loss"]), "Training_Seconds": seconds,
            "Train_Subjects": len(train_subjs), "Val_Subjects": " ".join(val_subjs),
            "Train_Segments": int(sum(len(subject_data[s]["y"]) for s in train_subjs)),
            "Val_Segments": int(sum(len(subject_data[s]["y"]) for s in val_subjs)),
            "Test_Segments": int(len(item["resp"])), "Test_Recordings": len(item["names"]),
            "Test_Constant_Segments": item["constant"], "Device": str(ce.device), "Checkpoint": str(checkpoint),
            "Preprocessing": PREPROCESSING,
        }
        (root / "Fold_Results").mkdir(parents=True, exist_ok=True)
        (root / "Fold_Results" / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return output

    ce.load_dataset = load_dataset
    ce.build_split_arrays = build_split_arrays
    ce.evaluate_30sec_segments = evaluate_30sec_segments
    ce.evaluate_overall = evaluate_overall_fs
    ce.run_settings_record = run_settings_record
    ce.train_one_model = train_and_save
    ce.WIN_SEC = ce.STRIDE_SEC = segment_sec
    ce.FS_METRIC = fs
    ce.SEGMENT_WINDOWS = int(round(METRIC_SEGMENT_SEC / segment_sec))
    ce.SEGMENT_SEC = ce.WIN_SEC * ce.SEGMENT_WINDOWS
    ce.QUALITY_MIN_CORR = "not applied (every RespDiff segment)"
    for cfg in ce.DATASET_CONFIGS.values():
        cfg["target_fs"] = fs
    return data


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--rerun", action="store_true", help="train every fold again (the 261106 --rerun)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    ce, rd = load_modules()
    configure(ce, rd)
    ce.SAVE_ROOT = str(root)
    ce.ACTIVE_DATASETS = [k for k in DATASETS if k in args.datasets]
    ce.RESUME = not args.rerun
    print(f"{NAME}: the model of {CE_SCRIPT} on the RespDiff data ({rd.FS} Hz, {rd.SEGMENT_SEC} s segments); results "
          f"under {root}; device {ce.device}", flush=True)
    started = time.time()
    ce.set_seed()
    ce.ce_main()  # the LOSOCV training, metrics and figures of 261106
    rows: List[dict] = []
    for key in ce.ACTIVE_DATASETS:
        for path in sorted((root / ce.DATASET_CONFIGS[key]["save_name"] / "Fold_Results").glob("*.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    combined = root / "Combined_Metrics"
    combined.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(combined / "Folds_AllDatasets.csv", index=False, encoding="utf-8-sig")
    provenance = {
        "code": THIS_FILE.name, "code_sha256": sha256(THIS_FILE) if THIS_FILE.is_file() else "",
        "ce_code": CE_SCRIPT, "ce_code_sha256": sha256(HERE / CE_SCRIPT),
        "respdiff_code": RD_SCRIPT, "respdiff_code_sha256": sha256(HERE / RD_SCRIPT), "preprocessing": PREPROCESSING,
        "settings": {key: ce.run_settings_record(key) for key in ce.ACTIVE_DATASETS},
        "device": str(ce.device), "torch": torch.__version__, "python": platform.python_version(),
        "hours_this_run": (time.time() - started) / 3600.0, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (root / f"{NAME}_provenance.json").write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
    print(f"\nDone in {(time.time() - started) / 3600.0:.2f} h; results under {root}", flush=True)


if __name__ == "__main__":
    main()

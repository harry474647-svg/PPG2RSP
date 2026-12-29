# -*- coding: utf-8 -*-
r"""261229_RRWaveNet_fv: the proposed RRWaveNet (model and training of 261228_ICML_Comparison_v6, seeds 0, 1, 2)
trained again (LOSOCV, every subject) on the data as RespDiff prepares them (261126_RespDiff_Official_AllDatasets_
Epoch100), so that every model uses one preprocessing and one data selection; test outputs saved for the common
evaluation.

The data (RespDiff, its own functions load_dataset and stack_scaled are called; nothing of it is changed)
----------------------------------------------------------------------------------------------------------
* recordings: CapnoBase PPG and CO2 capnogram, BIDMC PPG and impedance, STEAM2 PPG and belt (sessions split at their
  boundary events, every piece a recording); no labels, no artifact spans, no quality check: every recording and every
  segment is used; a missing sample (NaN) interpolated linearly;
* PPG and respiratory signal resampled to 30 Hz (scipy.signal.resample); the respiratory signal low-pass filtered
  (Butterworth order 8, 1 Hz, filtfilt), polarity and timing as recorded; the PPG not filtered;
* non-overlapping 5 s segments (150 samples); per segment min-max: PPG to [-1, 1], respiratory signal to [0, 1] (a
  constant segment to the lower bound).

What changes from 261228_ICML_Comparison_v6 (the data only)
-----------------------------------------------------------
  v6: 64 Hz, 10 s windows; PPG not filtered, min-max [0, 1] per window; target band-passed (BIDMC, STEAM2 0.1-0.5 Hz;
      CapnoBase 0.05 Hz to 0.5 x heart rate, 0.5-1.0 Hz, and moved to the PPG by up to 15 s), min-max [-1, 1] per
      window; windows kept when PPG and respiratory signal are usable on >= 50% of the window, training and validation
      windows also only with >= 50% reference quality and no CapnoBase artifact label
  here: the RespDiff data above, every segment, as they are (no further scaling)
Not changed: the network (DeepOnlyV16Decoder, 9,377 parameters, its layers and kernel sizes in samples: at 30 Hz the
stem kernels 32 / 64 / 128 samples span 1.1 / 2.1 / 4.3 s instead of 0.5 / 1 / 2 s), the loss, AdamW (learning rate
2e-4, weight decay 5e-5 on every parameter, cosine schedule), up to 240 epochs with early stopping (patience 25, at
least 20), batch 48, gradient clipping, the training augmentation (shift up to 0.094 s, gain 0.95-1.05, noise), the
validation (the last 20% of every training subject's segments, in time order), the best validation model tested; the
functions of v6 (fit_model, the network) are called as they are.

Outputs (OUTPUT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\261229_RRWaveNet_fv)
  Seed{k}\{Dataset}\Models\{subject}_best.pth                 best validation model of the fold
  Seed{k}\{Dataset}\Learning_Curves\{subject}.csv             training and validation loss per epoch
  Seed{k}\{Dataset}\Predictions\{subject}_test_outputs.npz    held-out subject, 30 Hz: segment_output (segments x 150,
      the network output), per recording i recording{i}_output (its segments joined, not filtered),
      recording{i}_reference and recording{i}_ppg (as RespDiff stores them: scaled segments joined), recording_names,
      segment_counts, checkpoint_signature
  Seed{k}\{Dataset}\Fold_Results\{subject}.json               epochs, best epoch, training time, segments, parameters
  Summary\Folds_Seed{k}.csv, 261229_RRWaveNet_fv_provenance.json
(RespDiff stores recording{i}_prediction after its 1 Hz low-pass, a step of its evaluation; the common evaluation
applies its steps to every model's output.)

Resume: run again; finished folds are skipped, an interrupted fold continues from its last epoch (fit_model of v6).
Run (GPU; Spyder: runfile, no options needed): python 261229_RRWaveNet_fv.py [--seeds 0 1 2] [--datasets ...]
  [--output-root ...] [--rerun]
261228_ICML_Comparison_v6.py and 261126_RespDiff_Official_AllDatasets_Epoch100.py must be in the same folder; the
data paths of the RespDiff code are used.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

NAME = "261229_RRWaveNet_fv"
RR_SCRIPT = "261228_ICML_Comparison_v6.py"
RD_SCRIPT = "261126_RespDiff_Official_AllDatasets_Epoch100.py"
OUTPUT_ROOT = Path(r"D:\PPG2RSP_RRWaveNet_Inspired") / NAME
SEEDS = (0, 1, 2)
DATASETS = ("capnobase", "bidmc", "steam2")  # the order of v6 and RespDiff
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
    """(the RRWaveNet code of v6, the RespDiff code), unchanged."""
    return load_module("rr_v6_fv", RR_SCRIPT), load_module("rd_261126_fv", RD_SCRIPT)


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


class SegmentWindows(Dataset):
    """SubjectWindowDataset of v6 on the RespDiff segments: the same temporal split (select_subject_indices of v6)
    and the same training augmentation (same draws in the same order); the segments as RespDiff scales them."""

    def __init__(self, rr, data: Dict[str, dict], subjects: Sequence[str], split: str, augment: bool, fs: int):
        self.data, self.augment = data, augment
        self.reach = int(round(rr.SHIFT_AUG_SEC * float(fs)))
        self.samples = []
        for subject in subjects:
            indices = rr.select_subject_indices(len(data[subject]["ppg"]), split)
            self.samples.extend((subject, int(index)) for index in indices)
        if not self.samples:
            raise RuntimeError(f"No segments available for split={split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        subject, i = self.samples[index]
        x = torch.from_numpy(self.data[subject]["ppg"][i][None, :].copy())
        y = torch.from_numpy(self.data[subject]["resp"][i].copy())
        if self.augment:
            shift = random.randint(-self.reach, self.reach)
            scale = random.uniform(0.95, 1.05)
            noise_std = random.uniform(0.002, 0.01)
            if shift:
                x = torch.roll(x, shifts=shift, dims=-1)
                y = torch.roll(y, shifts=shift, dims=-1)
            x = x * scale + torch.randn_like(x) * noise_std
        # fit_model of v6 reads (input, target, event target, event norm); the last two are not used
        return x, y.unsqueeze(0), torch.zeros(1), torch.tensor(0.0)


def predict(model: torch.nn.Module, ppg: np.ndarray, device: torch.device, batch: int) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ppg), batch):
            x = torch.from_numpy(np.ascontiguousarray(ppg[start:start + batch][:, None, :])).to(device)
            outputs.append(model(x).squeeze(1).float().cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def model_key(rr, fs: int, segment_sec: float) -> str:
    return f"rrwavenet_respdiffdata_fs{fs}_seg{segment_sec:g}s_wd{rr.FIXED_WEIGHT_DECAY:g}_tempval"


def run_fold(rr, rd, key: str, subject: str, data: Dict[str, dict], seed_index: int, root: Path,
             device: torch.device, resume: bool) -> Optional[dict]:
    """Train one LOSOCV fold (seed_index) and save its test outputs; None when it is already done."""
    label = rd.DATASET_CONFIGS[key]["label"]
    fs, segment_sec = int(rd.FS), float(rd.SEGMENT_SEC)
    tag = rr.safe_tag(subject)
    paths = {name: root / name for name in ("Models", "Learning_Curves", "Predictions", "Fold_Results")}
    fold_json = paths["Fold_Results"] / f"{tag}.json"
    train_subjects = [s for s in sorted(data) if s != subject]
    fold_key = {"Code": NAME, "Model": model_key(rr, fs, segment_sec), "Dataset": label, "Subject": subject,
                "Seed_Index": int(seed_index), "Max_Epochs": int(rr.DEFAULT_EPOCHS),
                "Train_Subjects": train_subjects, "Segments": {s: len(data[s]["ppg"]) for s in sorted(data)}}
    if resume and fold_json.is_file():
        try:
            stored = json.loads(fold_json.read_text(encoding="utf-8"))
        except ValueError:
            stored = {}
        if stored.get("Fold_Key") == fold_key and (paths["Predictions"] / f"{tag}_test_outputs.npz").is_file():
            return None
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    checkpoint = paths["Models"] / f"{tag}_best.pth"
    state_path = paths["Models"] / f"{tag}_training_state.pt"
    if not resume and state_path.exists():
        state_path.unlink()
    resumed_epoch = 0
    if state_path.exists():
        try:
            try:
                state = torch.load(state_path, map_location="cpu", weights_only=False)
            except TypeError:  # PyTorch before 1.13 has no weights_only
                state = torch.load(state_path, map_location="cpu")
            resumed_epoch = int(state.get("epoch", 0))
            del state
        except Exception:  # an unreadable state: fit_model reads it again and reports it
            resumed_epoch = 0
    seed = rr.stable_seed(NAME, key, subject, seed_index)
    rr.set_seed(seed)
    train_set = SegmentWindows(rr, data, train_subjects, "train", True, fs)
    val_set = SegmentWindows(rr, data, train_subjects, "val", False, fs)
    train_loader = rr.make_train_loader(train_set, rr.BATCH_SIZE, device)
    val_loader = rr.make_eval_loader(val_set, rr.BATCH_SIZE, device)
    options = rr.ModelOptions()
    model = options.build().to(device)
    started = time.time()
    history = rr.fit_model(model, train_loader, val_loader, device, rr.DEFAULT_EPOCHS, rr.MIN_EPOCHS, rr.PATIENCE,
                           checkpoint, state_path, options.weight_decay)
    seconds = time.time() - started
    frame = pd.DataFrame(history)
    frame.to_csv(paths["Learning_Curves"] / f"{tag}.csv", index=False, encoding="utf-8-sig")
    best = frame.loc[frame["Val_Loss"].idxmin()]
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    item = data[subject]
    test_started = time.time()
    prediction = predict(model, item["ppg"], device, rr.BATCH_SIZE)
    test_seconds = time.time() - test_started
    save_test_outputs(paths["Predictions"] / f"{tag}_test_outputs.npz", item, prediction, fs, segment_sec,
                      checkpoint=str(checkpoint), checkpoint_signature=file_signature(checkpoint),
                      seed_index=int(seed_index), seed=int(seed))
    summary = {
        "Dataset": label, "Subject": subject, "Seed_Index": int(seed_index), "Seed": int(seed),
        "Model": fold_key["Model"], "N_Params": rr.count_parameters(model), "Weight_Decay": options.weight_decay,
        "Epochs_Run": int(len(frame)), "Best_Epoch": int(best["Epoch"]), "Best_Val_Loss": float(best["Val_Loss"]),
        "Training_Seconds_This_Run": seconds, "Epochs_This_Run": int(len(frame) - resumed_epoch),
        "Resumed_From_Epoch": int(resumed_epoch), "Test_Seconds": test_seconds,
        "Train_Segments": len(train_set), "Val_Segments": len(val_set), "Test_Segments": int(len(prediction)),
        "Test_Recordings": len(item["names"]), "Test_Constant_Segments": item["constant"],
        "Device": str(device), "Checkpoint": str(checkpoint), "Fold_Key": fold_key,
    }
    fold_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")  # last: marks the fold done
    if state_path.exists():
        state_path.unlink()
    del model, train_loader, val_loader
    rr.release_memory(device)
    print(f"  {label} {subject} seed {seed_index}: {len(frame)} epochs (best {int(best['Epoch'])}), "
          f"{seconds / 60.0:.1f} min, {len(prediction)} test segments", flush=True)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--rerun", action="store_true", help="train every fold again")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rr, rd = load_modules()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    keys = [k for k in DATASETS if k in args.datasets]
    print(f"{NAME}: RRWaveNet of {RR_SCRIPT} on the RespDiff data ({rd.FS} Hz, {rd.SEGMENT_SEC} s segments); "
          f"seeds {args.seeds}; results under {root}; device {device}", flush=True)
    data = {}
    for key in keys:
        print(f"\nReading {rd.DATASET_CONFIGS[key]['label']} (RespDiff preprocessing)", flush=True)
        data[key] = respdiff_data(rd, key)
        print(f"  {len(data[key])} subjects, {sum(len(v['ppg']) for v in data[key].values())} segments", flush=True)
    started = time.time()
    failed = []
    for seed_index in args.seeds:
        for key in keys:
            label = rd.DATASET_CONFIGS[key]["label"]
            print(f"\n===== seed {seed_index}: {label}, {len(data[key])} folds =====", flush=True)
            for subject in sorted(data[key]):
                try:
                    run_fold(rr, rd, key, subject, data[key], seed_index, root / f"Seed{seed_index}" / label,
                             device, not args.rerun)
                except Exception as exc:  # the other folds are still trained; listed at the end
                    traceback.print_exc()
                    failed.append(f"seed {seed_index} {label} {subject}: {type(exc).__name__}: {exc}")
        rows = []
        for key in keys:
            folder = root / f"Seed{seed_index}" / rd.DATASET_CONFIGS[key]["label"] / "Fold_Results"
            for path in sorted(folder.glob("*.json")):
                row = json.loads(path.read_text(encoding="utf-8"))
                row.pop("Fold_Key", None)
                rows.append(row)
        (root / "Summary").mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(root / "Summary" / f"Folds_Seed{seed_index}.csv", index=False, encoding="utf-8-sig")
    provenance = {
        "code": THIS_FILE.name, "code_sha256": sha256(THIS_FILE) if THIS_FILE.is_file() else "",
        "rrwavenet_code": RR_SCRIPT, "rrwavenet_code_sha256": sha256(HERE / RR_SCRIPT),
        "respdiff_code": RD_SCRIPT, "respdiff_code_sha256": sha256(HERE / RD_SCRIPT),
        "data": {"fs": rd.FS, "segment_sec": rd.SEGMENT_SEC, "lowpass_hz": rd.LOWPASS_HZ,
                 "lowpass_order": rd.LOWPASS_ORDER, "ppg_range": rd.PPG_RANGE, "resp_range": rd.RESP_RANGE},
        "training": {"epochs": rr.DEFAULT_EPOCHS, "min_epochs": rr.MIN_EPOCHS, "patience": rr.PATIENCE,
                     "batch": rr.BATCH_SIZE, "learning_rate": rr.LEARNING_RATE, "weight_decay": rr.FIXED_WEIGHT_DECAY,
                     "validation": f"last {rr.VAL_WINDOW_RATIO:.0%} of each training subject"},
        "seeds": list(args.seeds), "datasets": keys, "device": str(device), "torch": torch.__version__,
        "python": platform.python_version(), "hours_this_run": (time.time() - started) / 3600.0,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "failed_folds": failed,
    }
    (root / f"{NAME}_provenance.json").write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
    print(f"\nDone in {(time.time() - started) / 3600.0:.2f} h; results under {root}", flush=True)
    for line in failed:
        print(f"FAILED {line}", flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
r"""261229_DeepCorrEncoder_AllWindows: the stored Deep Corr-Encoder models of 261106_DeepCorrencoder_PaperStyle_Final
applied to every 10 s window of every test subject, not only to the windows its quality check kept. Nothing is trained.

Why
---
261106 keeps a 10 s window (training and test alike) only when its quality check passes (check_quality_real_world),
which asks a correlation of at least QUALITY_MIN_CORR (0.03) between the 0.1-0.5 Hz PPG - the model input - and the
polarity-aligned target. Its test windows are thereby chosen with the reference, where the input already follows it;
the other models are scored on all their test windows. Here every test window of a subject is predicted by the model
of its fold, so that the Deep Corr-Encoder can be scored on the whole recording as the other models.

What it does (per dataset, per subject with a stored model)
-----------------------------------------------------------
1. The recordings are read and preprocessed by the 261106 code itself (its loaders and preprocess_subject_windows, in an
   empty cache folder; the data paths of the 261106 code unless given), its quality check run and recorded but not
   applied: every 10 s window (stride 10 s) is kept, QC_Kept says which ones 261106 kept. The sign its align_phase_only
   gave the target (polarity aligned to the PPG) is recorded.
2. Check: the windows its quality check keeps equal the stored preprocessing cache of the run (Processed_Subject_Cache),
   i.e. the data and preprocessing of the trained models; a recording that differs leaves its subject out.
3. The stored model of the fold ({subject}_01_low_best.pth) predicts every window as train_one_model of 261106 does
   (input z-scored per window and clipped at INPUT_CLIP_VALUE, batches of BATCH_SIZE, AMP on the GPU).
4. Saved, next to the results of the run:
     <ce-root>\Deep_Correncoder\{Dataset}\All_Windows\{subject}_all_windows.npz
       per recording i (STEAM2: session piece, in the order 261106 stacks them): part{i}_prediction (windows x 1250),
       part{i}_reference (the target as recorded: the polarity flip of align_phase_only undone), part{i}_reference_ce
       (the target of 261106), part{i}_qc_kept, part{i}_start (first sample of each window in the recording's valid
       samples at 125 Hz); recordings, signs, fs, checkpoint, checkpoint_signature
     <ce-root>\Deep_Correncoder\{Dataset}\All_Windows\All_Windows_Summary.csv and
     <ce-root>\Deep_Correncoder\Combined_Metrics\All_Windows_Summary_AllDatasets.csv: per subject the windows (all,
       kept), recordings flipped, and the metrics of the 261106 code (evaluate_30sec_segments, evaluate_overall:
       BPM_MAE, Waveform_MAE_30sec_Mean, Waveform_Corr_30sec_Mean, Waveform_Corr_Overall, Waveform_MAE_Overall) for
       Kept_Own (the kept windows against its own target: its run, a check - compared with its per-subject table),
       All_Own (every window against its own target) and All_Recorded (every window against the target as recorded)
     <ce-root>\Deep_Correncoder\All_Windows_provenance.json
   The comparison (261228_ICML_Comparison_v8) scores the Deep Corr-Encoder from these files.

Run (GPU or CPU, minutes; Spyder: runfile, no options needed): python 261229_DeepCorrEncoder_AllWindows.py
Options: --ce-root, --ce-script, --datasets steam2 bidmc capnobase, --subjects, --gpu, --force-cpu, data paths
(--capnobase-path, --bidmc-path, --steam2-ppg-dir, --steam2-rsp-dir).
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

NAME = "261229_DeepCorrEncoder_AllWindows"
CE_SCRIPT = "261106_DeepCorrencoder_PaperStyle_Final.py"
CE_ROOT = Path(r"D:\PPG2RSP_RRWaveNet_Inspired\261106_DeepCorrencoder_PaperStyle_All")
CE_FOLDER = "Deep_Correncoder"
OUT_FOLDER = "All_Windows"
FEATURES = ("low",)  # the model of the run: 01_low (0.1-0.5 Hz PPG input)
DATASETS = ("steam2", "bidmc", "capnobase")
PER_SUBJECT_TABLES = ("LOSO_CorrEncoder_Ablation_PerSubject.csv", "LOSO_CorrEncoder_Ablation_Running.csv")
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else HERE / f"{NAME}.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_signature(path: Path) -> str:
    """Size and modification time (as 261228_ICML_Comparison)."""
    stat = Path(path).stat()
    return f"{stat.st_size}:{int(stat.st_mtime)}"


def load_ce(script: Path, device: torch.device):
    """The 261106 code as a module, set to the device used here."""
    spec = importlib.util.spec_from_file_location("ce_261106_all_windows", str(script))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.device = device
    module.AMP_ENABLED = bool(module.USE_AMP) and device.type == "cuda"
    module.PIN_MEMORY = device.type == "cuda"
    return module


def find_ce_script(args: argparse.Namespace) -> Path:
    for path in (args.ce_script, Path(args.ce_root) / CE_SCRIPT, HERE / CE_SCRIPT):
        if path and Path(path).is_file():
            return Path(path)
    raise FileNotFoundError(f"{CE_SCRIPT} not found (--ce-script)")


def recompute(ce, key: str) -> Dict[str, dict]:
    """Every recording of a dataset preprocessed by 261106 with its quality check recorded, not applied:
    {cache file name: {"piece", "low", "y", "qc", "sign", "fs"}} in the order its loader reads them."""
    prepare, align, check = ce.preprocess_subject_windows, ce.align_phase_only, ce.check_quality_real_world
    state: Dict[str, object] = {"sign": 1.0, "qc": [], "cache": ""}
    found: Dict[str, dict] = {}

    def check_recorded(x_low, y_true, fs):
        state["qc"].append(bool(check(x_low, y_true, fs)))
        return True  # every window kept

    def align_recorded(ppg_ref, target_sig):
        out = align(ppg_ref, target_sig)
        base = np.asarray(ce.sanitize_signal(target_sig))[: len(out)]
        state["sign"] = -1.0 if np.any(base) and np.array_equal(out, -base) else 1.0
        return out

    def prepare_all(dataset_key, subject, ppg_raw, target_raw, fs, cache_dir):
        del cache_dir  # an empty folder instead: the run's cache holds the kept windows only
        state["sign"], state["qc"] = 1.0, []
        data = prepare(dataset_key, subject, ppg_raw, target_raw, fs, state["cache"])
        if data is not None:
            qc = np.asarray(state["qc"], dtype=bool)
            if len(qc) != len(data["low"]):
                raise RuntimeError(f"{subject}: {len(qc)} quality checks for {len(data['low'])} windows")
            found[Path(ce.get_cache_path(str(state["cache"]), dataset_key, subject)).name] = {
                "piece": str(subject), "low": np.asarray(data["low"], np.float32),
                "y": np.asarray(data["y"], np.float32), "qc": qc, "sign": float(state["sign"]), "fs": int(data["fs"])}
        return None  # nothing kept by the loader

    with tempfile.TemporaryDirectory() as scratch:
        state["cache"] = scratch
        ce.preprocess_subject_windows, ce.align_phase_only, ce.check_quality_real_world = (
            prepare_all, align_recorded, check_recorded)
        try:
            ce.load_dataset(key, {"cache": scratch})
        finally:
            ce.preprocess_subject_windows, ce.align_phase_only, ce.check_quality_real_world = prepare, align, check
    return found


def subject_of(key: str, piece: str) -> str:
    """STEAM2 pieces are named {subject}__{session}_piece{k}."""
    return piece.split("__")[0] if key == "steam2" else piece


def predict(ce, model: torch.nn.Module, low: np.ndarray, device: torch.device) -> np.ndarray:
    """train_one_model of 261106: per-window z-score clipped at INPUT_CLIP_VALUE, batches of BATCH_SIZE, AMP."""
    inputs = ce.to_channel_tensor(ce.instance_zscore_normalize(low, clip_value=ce.INPUT_CLIP_VALUE))
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(inputs), int(ce.BATCH_SIZE)):
            x = inputs[start:start + int(ce.BATCH_SIZE)].to(device)
            with ce.autocast_context():
                pred = model(x, None)
            outputs.append(pred.squeeze(1).float().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, low.shape[1]), np.float32)


def ce_metrics(ce, pred: np.ndarray, true: np.ndarray, prefix: str) -> dict:
    """The per-subject metrics of 261106 (run_dataset_ablation): its target z-scored per window."""
    true = ce.instance_zscore_normalize(true, clip_value=None)
    segments = ce.evaluate_30sec_segments(pred, true)
    corr = [s["corr"] for s in segments if np.isfinite(s["corr"])]
    mae = [s["mae"] for s in segments if np.isfinite(s["mae"])]
    bpm = [s["bpm_err"] for s in segments if np.isfinite(s["bpm_err"])]
    overall = ce.evaluate_overall(pred, true) if len(pred) else {"corr": np.nan, "mae": np.nan}
    return {f"{prefix}_BPM_MAE": float(np.mean(bpm)) if bpm else np.nan,
            f"{prefix}_Waveform_MAE_30sec_Mean": float(np.mean(mae)) if mae else np.nan,
            f"{prefix}_Waveform_Corr_30sec_Mean": float(np.mean(corr)) if corr else np.nan,
            f"{prefix}_Waveform_Corr_Overall": float(overall["corr"]),
            f"{prefix}_Waveform_MAE_Overall": float(overall["mae"]),
            f"{prefix}_Segments_30s": int(len(segments))}


def run_table(root: Path) -> Optional[pd.DataFrame]:
    for name in PER_SUBJECT_TABLES:
        path = root / "Metrics" / name
        if path.is_file():
            frame = pd.read_csv(path, dtype={"Subject": str})
            if "Features" in frame.columns:
                frame = frame[frame["Features"].astype(str) == "+".join(FEATURES)]
            return frame.drop_duplicates("Subject", keep="last").set_index("Subject")
    return None


def run_dataset(ce, args: argparse.Namespace, key: str, device: torch.device) -> List[dict]:
    label = ce.DATASET_CONFIGS[key]["save_name"]
    root = Path(args.ce_root) / CE_FOLDER / label
    out = root / OUT_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    config = next(c for c in ce.MODEL_CONFIGS if tuple(c["feature_keys"]) == FEATURES)
    print(f"\n{label}: recordings preprocessed again by the 261106 code (quality check recorded, not applied)",
          flush=True)
    found = recompute(ce, key)
    table = run_table(root)
    subjects: Dict[str, List[str]] = {}
    for name, item in found.items():
        subjects.setdefault(subject_of(key, item["piece"]), []).append(name)
    wanted = {str(s) for s in args.subjects} if args.subjects else None
    rows = []
    model = None
    for subject, names in subjects.items():
        if wanted is not None and subject not in wanted:
            continue
        safe = ce.safe_tag(subject)
        checkpoint = root / "Models" / f"{safe}_{config['name']}_best.pth"
        row = {"Dataset": label, "Subject": subject, "Recordings": len(names), "Checkpoint": str(checkpoint)}
        if not checkpoint.is_file():
            rows.append({**row, "Status": "no stored model of this fold"})
            continue
        bad = []
        for name in names:  # the kept windows equal the run's cache: same data and preprocessing
            cache = root / "Processed_Subject_Cache" / name
            if not cache.is_file():
                bad.append(f"{name}: not in the run's cache")
                continue
            with np.load(cache, allow_pickle=False) as stored:
                y = np.asarray(stored["y"], np.float32)
            kept = found[name]["y"][found[name]["qc"]]
            if y.shape != kept.shape or not np.allclose(y, kept, rtol=1e-4, atol=1e-5):
                bad.append(f"{name}: its kept windows differ from the run's cache")
        if bad:
            rows.append({**row, "Status": "left out: " + "; ".join(bad)})
            print(f"  {label} {subject}: left out ({'; '.join(bad)})", flush=True)
            continue
        if model is None:
            model = ce.build_model_from_config(config)[0].to(device)
        model.load_state_dict(torch.load(str(checkpoint), map_location=device))
        low = np.concatenate([found[n]["low"] for n in names], axis=0)
        pred = predict(ce, model, low, device)
        arrays, offset = {}, 0
        for i, name in enumerate(names):
            item = found[name]
            count = len(item["low"])
            width = item["low"].shape[1]
            arrays[f"part{i}_prediction"] = pred[offset:offset + count].astype(np.float32)
            arrays[f"part{i}_reference"] = (item["y"] * item["sign"]).astype(np.float32)
            arrays[f"part{i}_reference_ce"] = item["y"]
            arrays[f"part{i}_qc_kept"] = item["qc"]
            arrays[f"part{i}_start"] = (np.arange(count) * int(round(ce.STRIDE_SEC * item["fs"]))).astype(np.int64)
            arrays[f"part{i}_window_samples"] = np.asarray(width)
            offset += count
        np.savez_compressed(out / f"{safe}_all_windows.npz", fs=np.asarray(float(found[names[0]]["fs"])),
                            recordings=np.asarray(names), signs=np.asarray([found[n]["sign"] for n in names]),
                            checkpoint=np.asarray(str(checkpoint)),
                            checkpoint_signature=np.asarray(file_signature(checkpoint)), **arrays)
        qc = np.concatenate([found[n]["qc"] for n in names])
        y_own = np.concatenate([found[n]["y"] for n in names], axis=0)
        y_rec = np.concatenate([found[n]["y"] * found[n]["sign"] for n in names], axis=0)
        row.update({"Status": "done", "Windows_All": int(len(qc)), "Windows_Kept": int(qc.sum()),
                    "Kept_Pct": float(100.0 * qc.mean()) if len(qc) else np.nan,
                    "Recordings_Flipped_By_261106": int(sum(found[n]["sign"] < 0 for n in names))})
        row.update(ce_metrics(ce, pred[qc], y_own[qc], "Kept_Own"))
        row.update(ce_metrics(ce, pred, y_own, "All_Own"))
        row.update(ce_metrics(ce, pred, y_rec, "All_Recorded"))
        if table is not None and subject in table.index:
            for column in ("BPM_MAE", "Waveform_Corr_30sec_Mean"):
                row[f"Run_{column}"] = float(table.loc[subject, column])
                row[f"Kept_Own_minus_Run_{column}"] = row[f"Kept_Own_{column}"] - float(table.loc[subject, column])
        rows.append(row)
        print(f"  {label} {subject}: {row['Windows_All']} windows ({row['Windows_Kept']} kept by 261106), "
              f"flipped {row['Recordings_Flipped_By_261106']}/{len(names)}; 261106 metrics: BPM MAE kept "
              f"{row['Kept_Own_BPM_MAE']:.2f} -> all {row['All_Own_BPM_MAE']:.2f}; corr kept "
              f"{row['Kept_Own_Waveform_Corr_30sec_Mean']:.2f} -> all (as recorded) "
              f"{row['All_Recorded_Waveform_Corr_30sec_Mean']:.2f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "All_Windows_Summary.csv", index=False, encoding="utf-8-sig")
    del found
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ce-root", type=Path, default=CE_ROOT, help="results of 261106 (its Deep_Correncoder folder)")
    parser.add_argument("--ce-script", type=Path, default=None, help=f"default: {CE_SCRIPT} in --ce-root or here")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--capnobase-path", type=Path, default=None)
    parser.add_argument("--bidmc-path", type=Path, default=None)
    parser.add_argument("--steam2-ppg-dir", type=Path, default=None)
    parser.add_argument("--steam2-rsp-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    script = find_ce_script(args)
    ce = load_ce(script, device)
    for key, field, value in (("capnobase", "data_path", args.capnobase_path), ("bidmc", "data_path", args.bidmc_path),
                              ("steam2", "ppg_dir", args.steam2_ppg_dir), ("steam2", "rsp_dir", args.steam2_rsp_dir)):
        if value:
            ce.DATASET_CONFIGS[key][field] = str(value)
    print(f"{NAME}: 261106 models of {Path(args.ce_root) / CE_FOLDER} on every 10 s window ({script.name}, {device})",
          flush=True)
    started = time.time()
    rows: List[dict] = []
    for key in [k for k in DATASETS if k in args.datasets]:
        try:
            rows += run_dataset(ce, args, key, device)
        except Exception as exc:  # the next dataset is still done
            print(f"{key}: not done ({type(exc).__name__}: {exc})", flush=True)
            rows.append({"Dataset": ce.DATASET_CONFIGS[key]["save_name"], "Subject": "", "Status": f"failed: {exc!r}"})
    combined = Path(args.ce_root) / CE_FOLDER / "Combined_Metrics"
    combined.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(combined / "All_Windows_Summary_AllDatasets.csv", index=False, encoding="utf-8-sig")
    provenance = {"code": THIS_FILE.name, "code_sha256": sha256(THIS_FILE) if THIS_FILE.is_file() else "",
                  "ce_code": str(script), "ce_code_sha256": sha256(script), "device": str(device),
                  "torch": torch.__version__, "python": platform.python_version(),
                  "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": (time.time() - started) / 60.0,
                  "datasets": list(args.datasets), "subjects": args.subjects or "all"}
    (Path(args.ce_root) / CE_FOLDER / "All_Windows_provenance.json").write_text(json.dumps(provenance, indent=2),
                                                                                encoding="utf-8")
    done = frame[frame["Status"] == "done"] if "Status" in frame.columns else frame.iloc[0:0]
    print(f"\nDone: {len(done)} subjects, {(time.time() - started) / 60.0:.1f} min; summary "
          f"{combined / 'All_Windows_Summary_AllDatasets.csv'}", flush=True)
    if len(done):
        for label, part in done.groupby("Dataset"):
            print(f"  {label:<10} windows kept by 261106 {int(part.Windows_Kept.sum())} of "
                  f"{int(part.Windows_All.sum())};"
                  f" 261106 BPM MAE kept {part.Kept_Own_BPM_MAE.mean():.2f} -> all {part.All_Own_BPM_MAE.mean():.2f};"
                  f" corr (30 s) kept {part.Kept_Own_Waveform_Corr_30sec_Mean.mean():.2f} -> all, own target "
                  f"{part.All_Own_Waveform_Corr_30sec_Mean.mean():.2f}, as recorded "
                  f"{part.All_Recorded_Waveform_Corr_30sec_Mean.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()

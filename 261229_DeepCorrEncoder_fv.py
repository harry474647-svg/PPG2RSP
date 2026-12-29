# -*- coding: utf-8 -*-
r"""261229_DeepCorrEncoder_fv: the Deep Corr-Encoder of 261106_DeepCorrencoder_PaperStyle_Final trained again (LOSOCV,
every subject) without its window quality check, so that it is trained, validated and tested on every 10 s window of
the recordings as the other models; its test outputs are saved for the common evaluation of the models.

What changes (nothing else)
---------------------------
* 261106 keeps a 10 s window (training, validation and test) only when check_quality_real_world passes: the target is
  periodic (autocorrelation peak >= 0.2 at 1.5-10 s) and the 0.1-0.5 Hz PPG - the model input - and the
  polarity-aligned target correlate with r >= QUALITY_MIN_CORR (0.03). That chooses windows with the reference, where
  the input already follows it. Here the check is not applied: every window (10 s, stride 10 s) is kept
  (Run_Settings.json: Quality_Min_Corr "not applied");
* everything else is the 261106 code, unchanged and run as it is (this file only sets its globals): the data loaders,
  the preprocessing (PPG polarity by skewness, 0.1-0.5 Hz band, the target polarity aligned to the PPG per recording by
  align_phase_only), the model (01_low: 0.1-0.5 Hz PPG input), the validation subjects, the training (seed 42, epochs,
  early stopping, loss, AMP), its own metrics and figures;
* results in their own folder (default D:\PPG2RSP_RRWaveNet_Inspired\261106_DeepCorrencoder_PaperStyle_All\
  261229_DeepCorrEncoder_fv), never mixed with the run of 261106 in ...\Deep_Correncoder (models trained on the checked
  windows).

Outputs (under --output-root)
-----------------------------
  {Dataset}\Models, Learning_Curves, Waveform_Comparison_30sec, Metrics, Processed_Subject_Cache   (the 261106 code)
  Combined_Metrics\LOSO_CorrEncoder_Ablation_AllDatasets_*.csv                                        (the 261106 code)
  {Dataset}\Test_Outputs\{subject}_test_outputs.npz: the stored model of the fold on every 10 s window of the held-out
      subject (its test prediction of 261106); per recording i (STEAM2: session piece, in the order 261106 stacks them)
      part{i}_prediction, part{i}_reference (the 0.1-0.5 Hz target with its polarity as recorded: the alignment of
      261106 undone), part{i}_reference_ce (the target of 261106, polarity aligned to the PPG), part{i}_qc_261106
      (whether the check of 261106 would have kept the window; not used here), part{i}_start (first sample of the
      window in the recording at 125 Hz); recordings, signs, fs, checkpoint, checkpoint_signature
  {Dataset}\Test_Outputs\Test_Outputs_Summary.csv, Combined_Metrics\Test_Outputs_Summary_AllDatasets.csv
  261229_DeepCorrEncoder_fv_provenance.json: the codes (SHA-256), settings, device, versions, time

Resume: a stopped run is continued by running it again (the folds done are kept: the resume of 261106 with its
settings record); --rerun trains every fold again.

Run (GPU; about as long as the 261106 run, a few hours; Spyder: runfile, no options needed):
  python 261229_DeepCorrEncoder_fv.py [--output-root ...] [--datasets steam2 bidmc capnobase] [--rerun]
The 261106 code (261106_DeepCorrencoder_PaperStyle_Final.py) must be in the same folder; its data paths are used.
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

NAME = "261229_DeepCorrEncoder_fv"
CE_SCRIPT = "261106_DeepCorrencoder_PaperStyle_Final.py"
OUTPUT_ROOT = Path(r"D:\PPG2RSP_RRWaveNet_Inspired\261106_DeepCorrencoder_PaperStyle_All") / NAME
FEATURES = ("low",)  # the model of 261106: 01_low (0.1-0.5 Hz PPG input)
DATASETS = ("steam2", "bidmc", "capnobase")
OUTPUT_FOLDER = "Test_Outputs"
NOT_APPLIED = "not applied (261229_DeepCorrEncoder_fv: every window kept)"
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else HERE / f"{NAME}.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_signature(path: Path) -> str:
    """Size and modification time of a file (the common evaluation can check the outputs against the stored model)."""
    stat = Path(path).stat()
    return f"{stat.st_size}:{int(stat.st_mtime)}"


def load_ce():
    """The 261106 code as a module; its quality check replaced by one that keeps every window."""
    script = HERE / CE_SCRIPT
    if not script.is_file():
        raise FileNotFoundError(f"{CE_SCRIPT} not found next to {THIS_FILE.name}")
    spec = importlib.util.spec_from_file_location("ce_261106_fv", str(script))
    ce = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ce
    spec.loader.exec_module(ce)
    ce.original_check_quality_real_world = ce.check_quality_real_world
    ce.original_quality_min_corr = ce.QUALITY_MIN_CORR

    def keep_every_window(x_low, y_true, fs):
        del x_low, y_true, fs
        return True

    ce.check_quality_real_world = keep_every_window
    ce.QUALITY_MIN_CORR = NOT_APPLIED  # recorded in Run_Settings.json; the check is not called
    return ce, script


def recompute(ce, key: str) -> Dict[str, dict]:
    """Every recording of a dataset preprocessed again by the 261106 code (every window kept), with the verdict its
    quality check would have given each window and the sign its align_phase_only gave the target:
    {cache file name: {"piece", "low", "y", "qc", "sign", "fs"}} in the order its loader reads them."""
    prepare, align, keep = ce.preprocess_subject_windows, ce.align_phase_only, ce.check_quality_real_world
    check = ce.original_check_quality_real_world
    state: Dict[str, object] = {"sign": 1.0, "qc": [], "cache": ""}
    found: Dict[str, dict] = {}

    def check_recorded(x_low, y_true, fs):
        ce.QUALITY_MIN_CORR = ce.original_quality_min_corr
        try:
            state["qc"].append(bool(check(x_low, y_true, fs)))
        finally:
            ce.QUALITY_MIN_CORR = NOT_APPLIED
        return True

    def align_recorded(ppg_ref, target_sig):
        out = align(ppg_ref, target_sig)
        base = np.asarray(ce.sanitize_signal(target_sig))[: len(out)]
        state["sign"] = -1.0 if np.any(base) and np.array_equal(out, -base) else 1.0
        return out

    def prepare_all(dataset_key, subject, ppg_raw, target_raw, fs, cache_dir):
        del cache_dir  # an empty folder: every recording is preprocessed again
        state["sign"], state["qc"] = 1.0, []
        data = prepare(dataset_key, subject, ppg_raw, target_raw, fs, state["cache"])
        if data is not None:
            found[Path(ce.get_cache_path(str(state["cache"]), dataset_key, subject)).name] = {
                "piece": str(subject), "low": np.asarray(data["low"], np.float32),
                "y": np.asarray(data["y"], np.float32), "qc": np.asarray(state["qc"], dtype=bool),
                "sign": float(state["sign"]), "fs": int(data["fs"])}
        return None

    with tempfile.TemporaryDirectory() as scratch:
        state["cache"] = scratch
        ce.preprocess_subject_windows, ce.align_phase_only, ce.check_quality_real_world = (
            prepare_all, align_recorded, check_recorded)
        try:
            ce.load_dataset(key, {"cache": scratch})
        finally:
            ce.preprocess_subject_windows, ce.align_phase_only, ce.check_quality_real_world = prepare, align, keep
    return found


def predict(ce, model: torch.nn.Module, low: np.ndarray) -> np.ndarray:
    """The test prediction of train_one_model of 261106: input z-scored per window and clipped at INPUT_CLIP_VALUE,
    batches of BATCH_SIZE, AMP on the GPU."""
    inputs = ce.to_channel_tensor(ce.instance_zscore_normalize(low, clip_value=ce.INPUT_CLIP_VALUE))
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(inputs), int(ce.BATCH_SIZE)):
            with ce.autocast_context():
                pred = model(inputs[start:start + int(ce.BATCH_SIZE)].to(ce.device), None)
            outputs.append(pred.squeeze(1).float().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, low.shape[1]), np.float32)


def write_test_outputs(ce, key: str, root: Path) -> List[dict]:
    """The stored model of every fold on every window of its held-out subject (Test_Outputs)."""
    label = ce.DATASET_CONFIGS[key]["save_name"]
    folder = root / label
    out = folder / OUTPUT_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    config = next(c for c in ce.MODEL_CONFIGS if tuple(c["feature_keys"]) == FEATURES)
    print(f"\n{label}: test outputs of the stored models on every window", flush=True)
    found = recompute(ce, key)
    subjects: Dict[str, List[str]] = {}
    for name, item in found.items():
        subject = item["piece"].split("__")[0] if key == "steam2" else item["piece"]
        subjects.setdefault(subject, []).append(name)
    rows, model = [], None
    for subject, names in subjects.items():
        safe = ce.safe_tag(subject)
        checkpoint = folder / "Models" / f"{safe}_{config['name']}_best.pth"
        row = {"Dataset": label, "Subject": subject, "Recordings": len(names), "Checkpoint": str(checkpoint)}
        if not checkpoint.is_file():
            rows.append({**row, "Status": "no stored model of this fold"})
            continue
        bad = []
        for name in names:  # the windows equal the training cache of this run (same data and preprocessing)
            cache = folder / "Processed_Subject_Cache" / name
            if not cache.is_file():
                bad.append(f"{name}: not in the training cache")
                continue
            with np.load(cache, allow_pickle=False) as stored:
                same = all(np.asarray(stored[k]).shape == found[name][k].shape
                           and np.allclose(stored[k], found[name][k], rtol=1e-4, atol=1e-5) for k in ("low", "y"))
            if not same:
                bad.append(f"{name}: its windows differ from the training cache")
        if bad:
            rows.append({**row, "Status": "left out: " + "; ".join(bad)})
            print(f"  {label} {subject}: left out ({'; '.join(bad)})", flush=True)
            continue
        if model is None:
            model = ce.build_model_from_config(config)[0].to(ce.device)
        model.load_state_dict(torch.load(str(checkpoint), map_location=ce.device))
        pred = predict(ce, model, np.concatenate([found[n]["low"] for n in names], axis=0))
        arrays, offset = {}, 0
        for i, name in enumerate(names):
            item = found[name]
            count = len(item["low"])
            arrays[f"part{i}_prediction"] = pred[offset:offset + count].astype(np.float32)
            arrays[f"part{i}_reference"] = (item["y"] * item["sign"]).astype(np.float32)
            arrays[f"part{i}_reference_ce"] = item["y"]
            arrays[f"part{i}_qc_261106"] = item["qc"]
            arrays[f"part{i}_start"] = (np.arange(count) * int(round(ce.STRIDE_SEC * item["fs"]))).astype(np.int64)
            offset += count
        np.savez_compressed(out / f"{safe}_test_outputs.npz", fs=np.asarray(float(found[names[0]]["fs"])),
                            recordings=np.asarray([found[n]["piece"] for n in names]),
                            signs=np.asarray([found[n]["sign"] for n in names]),
                            checkpoint=np.asarray(str(checkpoint)),
                            checkpoint_signature=np.asarray(file_signature(checkpoint)), **arrays)
        qc = np.concatenate([found[n]["qc"] for n in names])
        rows.append({**row, "Status": "done", "Windows": int(len(qc)),
                     "Windows_The_261106_Check_Would_Drop": int((~qc).sum()),
                     "Recordings_Target_Flipped_By_261106": int(sum(found[n]["sign"] < 0 for n in names))})
    pd.DataFrame(rows).to_csv(out / "Test_Outputs_Summary.csv", index=False, encoding="utf-8-sig")
    done = [r for r in rows if r.get("Status") == "done"]
    print(f"  {label}: {len(done)} of {len(rows)} subjects; {sum(r['Windows'] for r in done)} windows "
          f"({sum(r['Windows_The_261106_Check_Would_Drop'] for r in done)} of them dropped by the check of 261106)",
          flush=True)
    return rows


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
    ce, script = load_ce()
    ce.SAVE_ROOT = str(root)
    ce.ACTIVE_DATASETS = [k for k in DATASETS if k in args.datasets]
    ce.RESUME = not args.rerun
    print(f"{NAME}: {script.name} without its window quality check (every 10 s window); results under {root}; "
          f"device {ce.device}", flush=True)
    started = time.time()
    ce.set_seed()
    ce.ce_main()  # the training and metrics of 261106, every window kept
    trained = time.time()
    rows: List[dict] = []
    for key in ce.ACTIVE_DATASETS:
        try:
            rows += write_test_outputs(ce, key, root)
        except Exception as exc:  # the other datasets are still written
            print(f"{key}: test outputs not written ({type(exc).__name__}: {exc})", flush=True)
            rows.append({"Dataset": ce.DATASET_CONFIGS[key]["save_name"], "Subject": "", "Status": f"failed: {exc!r}"})
    combined = root / "Combined_Metrics"
    combined.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(combined / "Test_Outputs_Summary_AllDatasets.csv", index=False, encoding="utf-8-sig")
    provenance = {
        "code": THIS_FILE.name, "code_sha256": sha256(THIS_FILE) if THIS_FILE.is_file() else "",
        "ce_code": str(script), "ce_code_sha256": sha256(script), "change": "window quality check not applied",
        "settings": {key: ce.run_settings_record(key) for key in ce.ACTIVE_DATASETS},
        "device": str(ce.device), "torch": torch.__version__, "python": platform.python_version(),
        "hours_training_this_run": (trained - started) / 3600.0, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (root / f"{NAME}_provenance.json").write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
    print(f"\nDone in {(time.time() - started) / 3600.0:.2f} h; results under {root}", flush=True)


if __name__ == "__main__":
    main()

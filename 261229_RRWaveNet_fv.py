# -*- coding: utf-8 -*-
r"""261229_RRWaveNet_fv: the proposed RRWaveNet trained again (LOSOCV, every subject) under the conditions of the
comparison - no data selection: every 10 s window of every recording for training, validation and test, as the Deep
Corr-Encoder of 261229_DeepCorrEncoder_fv and RespDiff - with everything else of its training kept. Two conditions of
the BIDMC and STEAM2 training target, each in its own folder: A (main) polarity as recorded, B polarity aligned to the
PPG per recording. Runs, one after the other: A seed 0, B seed 0, A seed 1, A seed 2. One model per fold, no ensemble.

Removed (the conditions of the comparison)
------------------------------------------
* test window selection: a window was tested only when its PPG and respiratory signal were usable on >= 50% of it
  (MIN_USABLE_PROPORTION 0.5): now every window (MIN_USABLE_PROPORTION 0);
* training / validation window selection: also >= 50% reference quality (RRest rule) and no labelled reference
  artifact (Train_OK): now every window (the same setting; no artifact label is read);
* CapnoBase expert artifact labels (use_artifact_labels): not read; expert breath labels: not used (as v2);
* ensemble: none (as v2-v6: one model per fold, seeds are separate runs, nothing averaged over seeds or models).
Kept (the code of 261228_ICML_Comparison_v6, called as it is; this file only sets the settings above)
-------------------------------------------------------------------------------------------------------
the network (DeepOnlyV16Decoder, 9,377 parameters), raw PPG input at 64 Hz in 10 s non-overlapping windows (min-max
[0, 1] per window), the target min-max [-1, 1] per window, the waveform loss, AdamW (2e-4, weight decay 5e-5 on every
parameter, cosine schedule), up to 240 epochs with early stopping (at least 20, patience 25), batch 48, the training
jitter, temporal validation (the last 20% of every training subject's windows), no event head, the seeds of v2-v6
(member k: stable_seed('261006-ensemble-member', window, dataset, subject, k)), CapnoBase processing
capnography_wide_rr (0.05 Hz to clip(0.5 x PPG heart rate, 0.5, 1.0) Hz, the capnogram moved to the PPG by up to
max(3 s, half a breath period) <= 15 s, fixed polarity) in A and B, and the test outputs and summaries of v6.
A / B (BIDMC and STEAM2 only; CapnoBase is the same in both)
---------------------------------------------------------
  A  adult_belt_as_recorded: 0.1-0.5 Hz, target polarity as recorded (v2-v6)                      seeds 0, 1, 2
  B  adult_fixed_band: 0.1-0.5 Hz, target sign per recording from its zero-lag correlation with the
     PPG (the v16 rule of 261013 for BIDMC; the Deep Corr-Encoder aligns its target the same way)    seed 0
  B is trained on BIDMC and STEAM2 only (B_DATASETS): its CapnoBase would be the run of A seed 0 again (same
  processing, same seed); the comparison takes CapnoBase of B from A seed 0.
Outputs (OUTPUT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\261229_RRWaveNet_fv), the layout of v6 in each folder:
  A_as_recorded\       full_wd5e-05\01_w10s_nonoverlap\{Dataset}\Members\m{k}\ (Models, Predictions,
                       Learning_Curves, Training_Audits), Fold_Summaries\{subject}_m{k}_*; Data_Quality\ (every
                       window Kept / Train_OK = 1), Summary\, Summary_m1\, Summary_m2\, run_manifest[_mk].json,
                       failed_members[_mk].csv, code_version.json
  B_polarity_aligned\  the same for seed 0 (BIDMC, STEAM2)
  {folder}\261229_RRWaveNet_fv_provenance.json   settings, changes, codes (SHA-256), every run with its times
Resume: run again; finished folds are kept and an interrupted fold continues from its last epoch (v6). A run that
fails is printed and the next run is started; the failed runs are listed at the end.
Run (GPU; about 8 h per run of every dataset; Spyder: runfile, no options needed):
  python 261229_RRWaveNet_fv.py                     A0, B0, A1, A2
  python 261229_RRWaveNet_fv.py --runs A0 B0        some runs only
Other options are passed to the RRWaveNet part of v6 (e.g. --capnobase-path, --gpu). 261228_ICML_Comparison_v6.py
must be in the same folder; its data paths are used.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import List, Optional, Sequence

import torch

NAME = "261229_RRWaveNet_fv"
RR_SCRIPT = "261228_ICML_Comparison_v6.py"
OUTPUT_ROOT = Path(r"D:\PPG2RSP_RRWaveNet_Inspired") / NAME
CAPNOBASE_PROFILE = "capnography_wide_rr"
CONDITIONS = {
    "A": {"folder": "A_as_recorded", "label": "BIDMC and STEAM2 target polarity as recorded (main)",
          "profiles": {"capnobase": CAPNOBASE_PROFILE, "bidmc": "adult_belt_as_recorded",
                       "steam2": "adult_belt_as_recorded"},
          "datasets": ("capnobase", "bidmc", "steam2")},
    "B": {"folder": "B_polarity_aligned", "label": "BIDMC and STEAM2 target sign aligned to the PPG per recording",
          "profiles": {"capnobase": CAPNOBASE_PROFILE, "bidmc": "adult_fixed_band", "steam2": "adult_fixed_band"},
          "datasets": ("bidmc", "steam2")},  # B_DATASETS: CapnoBase of B = A seed 0
}
RUNS = ("A0", "B0", "A1", "A2")  # condition and seed, in this order
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else HERE / f"{NAME}.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rr(condition: str):
    """A fresh copy of the v6 code with the settings of the condition (a new module per run: no setting is carried
    from one run to the next)."""
    path = HERE / RR_SCRIPT
    if not path.is_file():
        raise FileNotFoundError(f"{RR_SCRIPT} not found next to {THIS_FILE.name}")
    spec = importlib.util.spec_from_file_location(f"rr_v6_fv_{condition}", str(path))
    rr = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rr
    spec.loader.exec_module(rr)
    settings = CONDITIONS[condition]
    rr.MIN_USABLE_PROPORTION = 0.0  # every window kept and Train_OK (no labelled artifact is read)
    rr.DATASET_CONFIGS["capnobase"]["use_artifact_labels"] = False
    rr.DATASET_CONFIGS["capnobase"]["expert_breath_labels"] = False
    rr.EXCLUDED_SUBJECTS = {key: () for key in rr.EXCLUDED_SUBJECTS}
    for key, profile in settings["profiles"].items():
        if profile not in rr.ANALYSIS_PROFILES:
            raise KeyError(f"{RR_SCRIPT} has no analysis profile {profile}")
        rr.DATASET_CONFIGS[key]["profile"] = profile
    rr.CODE_VERSION = (f"{NAME} condition {condition}: {settings['label']}; every window (MIN_USABLE_PROPORTION 0), "
                       "no artifact or breath labels, no ensemble; training of 261228_ICML_Comparison_v6 (2026-12-29)")
    return rr


def provenance(root: Path, condition: str, rr, record: dict) -> None:
    """The provenance file of a condition folder, with every run made in it."""
    path = root / f"{NAME}_provenance.json"
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    stored.update({
        "code": THIS_FILE.name, "code_sha256": sha256(THIS_FILE) if THIS_FILE.is_file() else "",
        "rrwavenet_code": RR_SCRIPT, "rrwavenet_code_sha256": sha256(HERE / RR_SCRIPT),
        "condition": condition, "condition_label": CONDITIONS[condition]["label"], "code_version": rr.CODE_VERSION,
        "profiles": CONDITIONS[condition]["profiles"], "datasets": list(CONDITIONS[condition]["datasets"]),
        "changes": ["MIN_USABLE_PROPORTION 0 (every window tested and trained)", "no CapnoBase artifact labels",
                    "no expert breath labels", "no ensemble (one model per fold)"],
        "kept": {"weight_decay": rr.FIXED_WEIGHT_DECAY, "epochs": rr.DEFAULT_EPOCHS, "min_epochs": rr.MIN_EPOCHS,
                 "patience": rr.PATIENCE, "batch": rr.BATCH_SIZE, "learning_rate": rr.LEARNING_RATE,
                 "validation": f"last {rr.VAL_WINDOW_RATIO:.0%} of every training subject's windows",
                 "fs": rr.TARGET_FS, "window_sec": rr.WINDOW_SPECS[0].window_sec},
        "torch": torch.__version__, "python": platform.python_version(),
    })
    stored.setdefault("runs", []).append(record)
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stored, indent=2, default=str), encoding="utf-8")


def run(condition: str, seed: int, out: Path, extra: Sequence[str]) -> None:
    """One run: every fold of the condition's datasets with one seed, then the v6 summary of that seed."""
    rr = load_rr(condition)
    root = out / CONDITIONS[condition]["folder"]
    argv = ["--stage", "rrwavenet", "--results-root", str(root), "--seed", str(seed),
            "--datasets", *CONDITIONS[condition]["datasets"], *extra]
    args = rr.parse_args(argv)
    args = argparse.Namespace(**{**vars(args), "seed": int(seed)})
    print(f"\n{'=' * 30} {NAME}: condition {condition} ({CONDITIONS[condition]['label']}), seed m{seed} "
          f"{'=' * 30}\nresults under {root}", flush=True)
    started = time.time()
    record = {"seed": int(seed), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": argv}
    try:
        rr.run_seed(args)
        record["status"] = "finished"
    except BaseException as exc:
        record["status"] = f"stopped: {type(exc).__name__}: {exc}"
        raise
    finally:
        record["hours"] = (time.time() - started) / 3600.0
        record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        provenance(root, condition, rr, record)


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS),
                        help="condition and seed of every run, in this order (default %(default)s)")
    return parser.parse_known_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args, extra = parse_args(argv)
    out = Path(args.output_root).resolve()
    failed: List[str] = []
    for item in args.runs:
        condition, seed = item[0], int(item[1:])
        try:
            run(condition, seed, out, extra)
        except Exception as exc:  # the next run is started; Ctrl+C stops everything
            traceback.print_exc()
            failed.append(f"{item}: {type(exc).__name__}: {exc}")
            print(f"\nRun {item} stopped by an error; the next run is started.", flush=True)
    print(f"\n{NAME}: runs {', '.join(args.runs)} under {out}"
          + (f"; with an error: {'; '.join(failed)}" if failed else "; no errors"), flush=True)


if __name__ == "__main__":
    main()

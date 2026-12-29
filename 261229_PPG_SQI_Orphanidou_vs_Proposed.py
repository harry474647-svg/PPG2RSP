# -*- coding: utf-8 -*-
r"""261229_PPG_SQI_Orphanidou_vs_Proposed: which PPG window check is stricter - the SQI of Orphanidou et al. (IEEE JBHI
19(3), 2015; template threshold 0.86) or the PPG check of the proposed pipeline (261228_ICML_Comparison_v6, = 261007)?
Nothing is trained; every 10 s window of the proposed pipeline is judged by both.

Same input for both (only the decision rule differs)
---------------------------------------------------
The recordings are read and preprocessed by the proposed code itself (its loaders and preprocess_segment, 64 Hz, 10 s
non-overlapping windows); its PPG pulse peaks (0.5-5 Hz band, find_peaks with its spacing and prominence, detected
on the whole recording) are used by both rules, as the paper leaves its peak detector open ("three-point peak detector
with empirically determined thresholds").

Proposed (as it is): a beat (peak to peak) is usable when its instantaneous HR is within the profile range (40-180
  bpm; CapnoBase 40-220), it is <= 3 s, its ratio to the median interval is <= 2.2 both ways and its correlation with
  the pulse template of the whole recording is >= 0.50 (>= 0.86: "high"); a window passes the PPG check when >= 50%
  of its samples are usable (and the structural checks pass). Proposed_Kept adds its respiratory-signal check.
Orphanidou_0.86 (paper, per 10 s window): rule 1 HR from the window (peaks x 60 / 10 s) within 40-180 bpm; rule 2
  every gap between successive peaks <= 3 s; rule 3 max / min beat interval < 2.2; then template matching: pulses of
  the median-interval width centred on every peak (inside the window), template = their mean, mean Pearson r of the
  pulses with the template >= 0.86 -> "good", otherwise "bad". Template on the 0.5-5 Hz pulse signal (the signal of
  the peak detector); Orphanidou_0.86_raw: the same on the unfiltered PPG.

Outputs (--output-root, default D:\PPG2RSP_RRWaveNet_Inspired\261229_PPG_SQI_Orphanidou_vs_Proposed)
  Windows.csv   every window: both decisions, the Orphanidou rule that failed, the proposed proportions
  Summary.csv   per dataset: pass rates, windows passing one rule only, both, neither; reasons of Orphanidou
Run: python 261229_PPG_SQI_Orphanidou_vs_Proposed.py [--datasets capnobase bidmc steam2]
(261228_ICML_Comparison_v6.py in the same folder; its data paths are used.)
"""
import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

NAME = "261229_PPG_SQI_Orphanidou_vs_Proposed"
RR_SCRIPT = "261228_ICML_Comparison_v6.py"
OUTPUT_ROOT = Path(r"D:\PPG2RSP_RRWaveNet_Inspired") / NAME
DATASETS = ("capnobase", "bidmc", "steam2")
ORPHANIDOU = {"hr_bpm": (40.0, 180.0), "max_gap_sec": 3.0, "max_ratio": 2.2, "template_r": 0.86}
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


def load_rr():
    path = HERE / RR_SCRIPT
    spec = importlib.util.spec_from_file_location("rr_v6_sqi", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pulse_peaks(rr, ppg: np.ndarray, fs: int, min_peak_distance_sec: float):
    """The pulse signal and peaks of pulse_template_diagnostics of the proposed code (same filter and settings)."""
    clean, _ = rr.sanitize_signal(ppg)
    band, _ = rr.bandpass_filter(clean, fs, rr.PPG_PULSE_BAND[0], rr.PPG_PULSE_BAND[1])
    spread = float(np.std(band))
    if spread < 1e-8:
        return clean, band, np.empty(0, dtype=int)
    distance = max(1, int(round(min_peak_distance_sec * fs)))
    peaks, _ = find_peaks(band, distance=distance, prominence=max(1e-8, 0.10 * spread))
    return clean, band, np.asarray(peaks, dtype=int)


def orphanidou(signal: np.ndarray, peaks: np.ndarray, fs: int, window_sec: float) -> Dict[str, object]:
    """The PPG SQI of Orphanidou et al. 2015 on one window (peaks as indices into `signal`, the window)."""
    out = {"Peaks": int(len(peaks)), "HR_BPM": 60.0 * len(peaks) / window_sec, "Max_Gap_Sec": np.nan,
           "Interval_Ratio": np.nan, "Template_R": np.nan, "Good": False, "Failed": ""}
    low, high = ORPHANIDOU["hr_bpm"]
    if not low <= out["HR_BPM"] <= high:
        out["Failed"] = "rule 1 (HR 40-180)"
        return out
    intervals = np.diff(peaks).astype(float)
    if len(intervals) < 1:
        out["Failed"] = "rule 1 (HR 40-180)"
        return out
    out["Max_Gap_Sec"] = float(intervals.max() / fs)
    out["Interval_Ratio"] = float(intervals.max() / max(intervals.min(), 1e-8))
    if out["Max_Gap_Sec"] > ORPHANIDOU["max_gap_sec"]:
        out["Failed"] = "rule 2 (gap > 3 s)"
        return out
    if not out["Interval_Ratio"] < ORPHANIDOU["max_ratio"]:
        out["Failed"] = "rule 3 (max/min >= 2.2)"
        return out
    width = int(round(np.median(intervals)))
    half = width // 2
    pulses = [signal[p - half:p - half + width] for p in peaks if p - half >= 0 and p - half + width <= len(signal)]
    pulses = [p for p in pulses if np.std(p) > 1e-12]
    if len(pulses) < 2:
        out["Failed"] = "template (< 2 complete pulses)"
        return out
    matrix = np.stack(pulses)
    template = matrix.mean(axis=0)
    rs = [float(np.corrcoef(p, template)[0, 1]) for p in matrix] if np.std(template) > 1e-12 else []
    out["Template_R"] = float(np.mean(rs)) if rs else np.nan
    out["Good"] = bool(np.isfinite(out["Template_R"]) and out["Template_R"] >= ORPHANIDOU["template_r"])
    if not out["Good"]:
        out["Failed"] = "template (mean r < 0.86)"
    return out


def judge_dataset(rr, key: str) -> List[dict]:
    """Every 10 s window of the proposed pipeline of a dataset with both decisions."""
    spec = rr.WINDOW_SPECS[0]
    stash: Dict[str, object] = {}
    rows: List[dict] = []
    original_diagnostics, original_segment = rr.pulse_template_diagnostics, rr.preprocess_segment

    def diagnostics(ppg_signal, structural_mask, fs, hr_range_bpm=(rr.PPG_HR_MIN_BPM, rr.PPG_HR_MAX_BPM),
                    min_peak_distance_sec=rr.PPG_MIN_PEAK_DISTANCE_SEC):
        stash["args"] = (np.asarray(ppg_signal), int(fs), float(min_peak_distance_sec))
        return original_diagnostics(ppg_signal, structural_mask, fs, hr_range_bpm, min_peak_distance_sec)

    def segment(*args, **kwargs):
        stash.pop("args", None)
        result = original_segment(*args, **kwargs)
        if result is None or "args" not in stash:
            return result
        ppg, fs, distance = stash["args"]
        clean, band, peaks = pulse_peaks(rr, ppg, fs, distance)
        width = int(round(spec.window_sec * fs))
        recording = int(stash.get("recording", 0))
        for quality in result["quality"]:
            start = int(round(float(quality["Window_Start_Sec"]) * fs))
            inside = peaks[(peaks >= start) & (peaks < start + width)] - start
            o_band = orphanidou(band[start:start + width], inside, fs, spec.window_sec)
            o_raw = orphanidou(clean[start:start + width], inside, fs, spec.window_sec)
            rows.append({
                "Dataset": rr.DATASET_CONFIGS[key]["label"], "Recording": recording,
                "Segment_ID": int(quality["Segment_ID"]), "Window_Start_Sec": float(quality["Window_Start_Sec"]),
                "Proposed_PPG_Usable_Proportion": float(quality["PPG_Usable_Proportion"]),
                "Proposed_PPG_High_Proportion": float(quality["PPG_High_Quality_Proportion"]),
                "Proposed_PPG_Pass": bool(float(quality["PPG_Usable_Proportion"]) >= rr.MIN_USABLE_PROPORTION),
                "Proposed_Kept": bool(quality["Kept"]), "Proposed_Train_OK": bool(quality["Train_OK"]),
                "Orphanidou_0.86": o_band["Good"], "Orphanidou_Failed": o_band["Failed"],
                "Orphanidou_HR_BPM": o_band["HR_BPM"], "Orphanidou_Max_Gap_Sec": o_band["Max_Gap_Sec"],
                "Orphanidou_Interval_Ratio": o_band["Interval_Ratio"], "Orphanidou_Template_R": o_band["Template_R"],
                "Orphanidou_0.86_raw": o_raw["Good"], "Orphanidou_raw_Template_R": o_raw["Template_R"],
            })
        return result

    def pairs(*args, **kwargs):
        stash["recording"] = int(stash.get("recording", -1)) + 1
        return original_pairs(*args, **kwargs)

    original_pairs = rr.preprocess_subject_from_pairs
    rr.pulse_template_diagnostics, rr.preprocess_segment = diagnostics, segment
    rr.preprocess_subject_from_pairs = pairs
    try:
        rr.load_dataset(key, spec)
    finally:
        rr.pulse_template_diagnostics, rr.preprocess_segment = original_diagnostics, original_segment
        rr.preprocess_subject_from_pairs = original_pairs
    return rows


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    out = []
    for dataset, part in list(frame.groupby("Dataset", sort=False)) + [("All", frame)]:
        p, o, raw = part["Proposed_PPG_Pass"], part["Orphanidou_0.86"], part["Orphanidou_0.86_raw"]
        n = len(part)
        recordings = part[["Dataset", "Recording"]].drop_duplicates().shape[0]
        row = {"Dataset": dataset, "Windows": n, "Recordings": recordings,
               "Proposed_PPG_Pass_%": 100 * p.mean(), "Proposed_Kept_%": 100 * part["Proposed_Kept"].mean(),
               "Orphanidou_0.86_Good_%": 100 * o.mean(), "Orphanidou_0.86_raw_Good_%": 100 * raw.mean(),
               "Both_Pass_%": 100 * (p & o).mean(), "Only_Proposed_Pass_%": 100 * (p & ~o).mean(),
               "Only_Orphanidou_Pass_%": 100 * (~p & o).mean(), "Neither_%": 100 * (~p & ~o).mean(),
               "Orphanidou_Good_among_Proposed_Pass_%": 100 * o[p].mean() if p.any() else np.nan,
               "Proposed_Pass_among_Orphanidou_Good_%": 100 * p[o].mean() if o.any() else np.nan,
               "Median_Template_R": float(part["Orphanidou_Template_R"].median())}
        for reason, count in part.loc[~o, "Orphanidou_Failed"].value_counts().items():
            row[f"Orphanidou_Bad_{reason}_%"] = 100 * count / n
        out.append(row)
    return pd.DataFrame(out)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, rr=None) -> pd.DataFrame:
    args = parse_args(argv)
    rr = load_rr() if rr is None else rr
    rows: List[dict] = []
    for key in [k for k in DATASETS if k in args.datasets]:
        rows += judge_dataset(rr, key)
    frame = pd.DataFrame(rows)
    table = summary(frame)
    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "Windows.csv", index=False, encoding="utf-8-sig")
    table.to_csv(out / "Summary.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(table.T.to_string(header=False), flush=True)
    return table


if __name__ == "__main__":
    main()

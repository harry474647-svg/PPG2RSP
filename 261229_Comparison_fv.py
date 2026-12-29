# -*- coding: utf-8 -*-
r"""261229_Comparison_fv: one comparison of the three models trained on the same RespDiff data - the proposed
RRWaveNet (261229_RRWaveNet_fv, seeds 0, 1, 2), the Deep Corr-Encoder (261229_DeepCorrEncoder_fv) and RespDiff
(261124_RespDiff_Official_AllDatasets_v2, its 400-epoch folds) - every model's outputs scored by the evaluation of the
RespDiff code (score_recording and respiratory_rate of 261126_RespDiff_Official_AllDatasets_Epoch100, called as they
are). Nothing is trained.

Evaluation (the same for every model)
-------------------------------------
* per held-out subject and recording: the 5 s outputs of the model (segment_output, as the network gave them) joined
  and low-pass filtered (Butterworth order 8, 1 Hz, filtfilt); the reference: the joined scaled segments of RespDiff;
  60 s windows moved by 20 s; breathing rate = the largest positive-frequency FFT component x 60 of the output and of
  the reference; AE = |difference| (breaths/min);
* PCC: Pearson r of the filtered output and the reference in the same 60 s windows;
* per subject: MAE = mean AE over its windows (all its recordings), PCC = mean r over its windows; per dataset and over
  all datasets: mean +- SD over the subjects; every subject and every window is scored (nothing selected);
* checks: the references of all models are the same values (a model's subject whose reference differs is left out
  and listed in Skipped); this evaluation of the stored RespDiff outputs reproduces the filtered outputs and the RR
  error its run stored (Data_Check).
Statistics: per dataset and over all datasets, on the subjects every model has (the Summary uses the same subjects):
Friedman test, then the Wilcoxon signed-rank test of every pair with Bonferroni correction (x 3); MAE, PCC, training
time per fold, inference time per minute. Proposed in the comparison: seed 0 (MAIN_SEED); seeds 0, 1, 2 in the sheets
Seeds (mean +- SD per seed, mean +- SD of the seed means) and Seed_Friedman (Friedman test over the seeds).
Efficiency
* parameters (trainable; the networks built by their codes);
* FLOPs (2 per multiply-add of convolutions, linear and recurrent layers; count_flops of 261228_ICML_Comparison_v6):
  forward per 5 s segment; inference per minute (12 segments; RespDiff: its PPG encoders once and its noise network
  50 steps x 100 samples per segment); training per fold = 3 x forward x training segments x epochs run (RespDiff: one
  noise network pass per segment and epoch; validation passes not counted);
* training time per fold: recorded by the runs (Proposed: a fold continued after an interruption is extrapolated from
  the epochs of its last run, flagged in Subjects);
* inference time per minute of PPG: Proposed and Deep Corr-Encoder measured here with the stored fold models on every
  test segment of the subject (batches of their runs, 48 and 32 with AMP on the GPU, outputs back to the CPU; 1 warm-up,
  median of 3); RespDiff: the sampling time recorded by its run (100 samples x 50 steps; measuring it again would take
  hours).
Outputs (D:\PPG2RSP_RRWaveNet_Inspired\261229_Comparison_fv)
  261229_Comparison_fv.xlsx and CSV: Summary, Friedman, Posthoc, Subjects, Windows, Seeds, Seed_Friedman, Efficiency,
  Data_Check, Skipped, Settings
Run (GPU for the inference times; Spyder: runfile, no options needed): python 261229_Comparison_fv.py
Options: --proposed-root, --correncoder-root, --respdiff-root, --respdiff-epochs, --output-root, --repeats, --no-timing
261228_ICML_Comparison_v6.py, 261106_DeepCorrencoder_PaperStyle_Final.py and 261126_RespDiff_Official_AllDatasets_
Epoch100.py must be in the same folder (the networks and the evaluation are taken from them).
"""
import argparse
import importlib.util
import itertools
import json
import platform
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import friedmanchisquare, wilcoxon

NAME = "261229_Comparison_fv"
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
PROPOSED_ROOT = WORKSPACE / "261229_RRWaveNet_fv"
CORRENCODER_ROOT = WORKSPACE / "261106_DeepCorrencoder_PaperStyle_All" / "261229_DeepCorrEncoder_fv"
RESPDIFF_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2"
RESPDIFF_VARIANT = "respdiff_fft"
RESPDIFF_SAMPLING = "ddpm50"
RESPDIFF_EPOCHS = 400
OUTPUT_ROOT = WORKSPACE / NAME
RR_SCRIPT = "261228_ICML_Comparison_v6.py"
CE_SCRIPT = "261106_DeepCorrencoder_PaperStyle_Final.py"
RD_SCRIPT = "261126_RespDiff_Official_AllDatasets_Epoch100.py"
CE_FEATURES = ("low",)  # the model 01_low of 261106
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
ALL = "All datasets"
PROPOSED, CORRENCODER, RESPDIFF = "Proposed", "Deep Corr-Encoder", "RespDiff"
MODELS = (PROPOSED, CORRENCODER, RESPDIFF)
SEEDS = (0, 1, 2)
MAIN_SEED = 0
TRAINING_FLOPS_FACTOR = 3.0  # forward + backward = 3 x forward (the usual estimate; as 261228_ICML_Comparison_v6)
PROPOSED_BATCH, CORRENCODER_BATCH = 48, 32  # the test batches of their runs
REFERENCE_TOLERANCE = 1e-6
MEASURES = {  # column: (label, decimals)
    "MAE": ("MAE (breaths/min)", 3),
    "PCC": ("PCC", 3),
    "Training_Min_per_Fold": ("Training time (min/fold)", 2),
    "Inference_ms_per_Min": ("Inference time (ms per minute of PPG)", 3),
}
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else HERE / f"{NAME}.py"


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------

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
    """(the RRWaveNet code of v6, the 261106 code, the RespDiff code), unchanged."""
    return (load_module("rr_v6_cmp", RR_SCRIPT), load_module("ce_261106_cmp", CE_SCRIPT),
            load_module("rd_261126_cmp", RD_SCRIPT))


def read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def number(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


# ---------------------------------------------------------------------------
# Folds and outputs
# ---------------------------------------------------------------------------

def own_folds(folder: Path, model: str, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    """The folds of 261229_RRWaveNet_fv (folder Seed{k}\\{dataset}) or 261229_DeepCorrEncoder_fv ({dataset})."""
    folds = {}
    for path in sorted((folder / "Fold_Results").glob("*.json")):
        info = read_json(path) or {}
        subject = str(info.get("Subject", path.stem))
        npz = folder / "Predictions" / f"{path.stem}_test_outputs.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": model, "Subject": subject, "Reason": f"no {npz.name}"})
            continue
        if model == PROPOSED:
            this_run = number(info.get("Training_Seconds_This_Run"))
            epochs_this_run = number(info.get("Epochs_This_Run"))
            resumed = int(number(info.get("Resumed_From_Epoch")) or 0)
            estimated = resumed > 0 and epochs_this_run > 0
            seconds = this_run / epochs_this_run * number(info.get("Epochs_Run")) if estimated else this_run
            checkpoint = folder / "Models" / f"{path.stem}_best.pth"
        else:
            seconds, estimated = number(info.get("Training_Seconds")), False
            checkpoint = folder / "Models" / f"{path.stem}_{info.get('Model', '01_low')}_best.pth"
        folds[subject] = {"Predictions": npz, "Checkpoint": checkpoint, "Training_Seconds": seconds,
                          "Training_Estimated": estimated, "Epochs": number(info.get("Epochs_Run")),
                          "Train_Segments": number(info.get("Train_Segments")), "Inference_Seconds": float("nan")}
    return folds


def respdiff_folds(root: Path, dataset: str, epochs: int, skipped: List[dict]) -> Dict[str, dict]:
    """The finished folds of the RespDiff run trained with `epochs` epochs."""
    folder = root / RESPDIFF_VARIANT / dataset
    folds = {}
    for path in sorted((folder / "Fold_Results").glob(f"*_{RESPDIFF_SAMPLING}.json")):
        info = read_json(path) or {}
        subject = str(info.get("Subject", path.name[: -len(f"_{RESPDIFF_SAMPLING}.json")]))
        key = info.get("Training_Key") or {}
        trained = number(key.get("Epochs"))
        if not (np.isfinite(trained) and int(trained) == int(epochs)):
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"trained with {key.get('Epochs')} epochs, not {epochs}"})
            continue
        npz = folder / "Predictions" / f"{subject}_{RESPDIFF_SAMPLING}.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject, "Reason": f"no {npz.name}"})
            continue
        folds[subject] = {"Predictions": npz, "Checkpoint": None,
                          "Training_Seconds": number(info.get("Training_Seconds")),
                          "Training_Estimated": False, "Epochs": number(key.get("Epochs")),
                          "Train_Segments": number(key.get("Train_Segments")),
                          "Inference_Seconds": number(info.get("Sampling_Seconds")),
                          "RR_MAE_Run": number(info.get("RR_MAE"))}
    return folds


def read_series(npz: Path, width: int) -> Tuple[List[str], List[np.ndarray], List[np.ndarray], List[np.ndarray],
                                                  List[Optional[np.ndarray]]]:
    """Names, output segments, reference segments, PPG segments (or None) and stored filtered outputs (RespDiff only)
    of every recording of a held-out subject."""
    with np.load(npz, allow_pickle=False) as data:
        names = [str(name) for name in np.asarray(data["recording_names"]).reshape(-1)]
        segments = np.asarray(data["segment_output"], dtype=np.float64).reshape(-1, width)
        outputs, references, ppgs, stored = [], [], [], []
        offset = 0
        for i in range(len(names)):
            reference = np.asarray(data[f"recording{i}_reference"], dtype=np.float64).reshape(-1, width)
            count = len(reference)
            outputs.append(segments[offset:offset + count])
            references.append(reference)
            ppg_key = f"recording{i}_ppg"
            ppgs.append(np.asarray(data[ppg_key], dtype=np.float32).reshape(-1, width)
                        if ppg_key in data.files else None)
            key = f"recording{i}_prediction"
            stored.append(np.asarray(data[key], dtype=np.float64).reshape(-1) if key in data.files else None)
            offset += count
        if offset != len(segments):
            raise RuntimeError(f"{npz.name}: {len(segments)} output segments for {offset} reference segments")
    return names, outputs, references, ppgs, stored


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def score_subject(rd, names: Sequence[str], outputs: Sequence[np.ndarray], references: Sequence[np.ndarray]
                  ) -> Tuple[List[dict], List[np.ndarray]]:
    """The RespDiff evaluation (score_recording) of every recording, with the PCC of every 60 s window."""
    rows, filtered = [], []
    for name, output, reference in zip(names, outputs, references):
        scored = rd.score_recording(output, reference)
        filtered.append(scored["prediction"])
        for window in scored["windows"]:
            start = int(round(float(window["Start_Sec"]) * rd.FS))
            part = slice(start, start + int(rd.RR_WINDOW))
            rows.append({"Recording": name, "Window": int(window["Window"]), "Start_Sec": float(window["Start_Sec"]),
                         "RR_Reference": float(window["RR_Reference"]), "RR_Output": float(window["RR_Predicted"]),
                         "AE": float(window["AE"]),
                         "PCC": pearson(scored["prediction"][part], scored["reference"][part])})
    return rows, filtered


# ---------------------------------------------------------------------------
# Inference time and efficiency
# ---------------------------------------------------------------------------

def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def median_seconds(run: Callable[[], None], device: torch.device, repeats: int) -> float:
    run()  # warm-up
    sync(device)
    times = []
    for _ in range(max(1, int(repeats))):
        sync(device)
        started = time.perf_counter()
        run()
        sync(device)
        times.append(time.perf_counter() - started)
    return float(np.median(times))


def proposed_runner(model: torch.nn.Module, inputs: torch.Tensor, device: torch.device) -> Callable[[], None]:
    def run() -> None:
        with torch.no_grad():
            for start in range(0, len(inputs), PROPOSED_BATCH):
                model(inputs[start:start + PROPOSED_BATCH].to(device)).cpu()
    return run


def correncoder_runner(ce, model: torch.nn.Module, inputs: torch.Tensor, device: torch.device) -> Callable[[], None]:
    def run() -> None:
        with torch.no_grad():
            for start in range(0, len(inputs), CORRENCODER_BATCH):
                with ce.autocast_context():
                    out = model(inputs[start:start + CORRENCODER_BATCH].to(device), None)
                out.float().cpu()
    return run


def load_state(model: torch.nn.Module, path: Path, device: torch.device) -> torch.nn.Module:
    try:
        state = torch.load(str(path), map_location=device, weights_only=True)
    except TypeError:  # PyTorch before 1.13
        state = torch.load(str(path), map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()


def efficiency(rr, ce, rd) -> Dict[str, dict]:
    """Parameters and FLOPs per 5 s segment of every network (on the CPU)."""
    width = int(rd.SEGMENT_LEN)
    out = {}
    proposed = rr.ModelOptions().build().eval()
    forward = rr.count_flops(proposed, rr.forward_call(proposed, torch.zeros(1, 1, width)))
    out[PROPOSED] = {"Parameters": rr.count_parameters(proposed), "Forward": forward, "Train_Pass": forward,
                     "Inference": forward, "Counted_From": RR_SCRIPT}
    config = next(c for c in ce.MODEL_CONFIGS if tuple(c["feature_keys"]) == CE_FEATURES)
    correncoder = ce.build_model_from_config(config)[0].cpu().eval()
    forward = rr.count_flops(correncoder, rr.forward_call(correncoder, torch.zeros(1, 1, width)))
    out[CORRENCODER] = {"Parameters": ce.count_trainable_params(correncoder), "Forward": forward, "Train_Pass": forward,
                        "Inference": forward, "Counted_From": CE_SCRIPT}
    pipeline = rd.DiffusionPipeline(rd.VARIANTS[RESPDIFF_VARIANT], torch.device("cpu"))
    network = pipeline.diffusion_model.eval()
    ppg, noise, step = torch.zeros(1, 1, width), torch.zeros(1, 1, width), torch.zeros(1, dtype=torch.long)
    encoders = rr.count_flops(network, lambda: network.ppg_features(ppg))
    with torch.no_grad():
        parts = network.ppg_features(ppg)
    head = rr.count_flops(network, lambda: network.head(network.features(parts, noise, step)))
    out[RESPDIFF] = {"Parameters": rr.count_parameters(pipeline), "Forward": encoders + head,
                     "Train_Pass": encoders + head,
                     "Inference": encoders + int(rd.NUM_STEPS) * int(rd.N_SAMPLES) * head,
                     "Counted_From": RD_SCRIPT}
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def mean_sd(values: Sequence[float], decimals: int) -> str:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return ""
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    return f"{np.mean(values):.{decimals}f} ± {sd:.{decimals}f}"


def groups(frame: pd.DataFrame) -> List[Tuple[str, pd.DataFrame]]:
    present = [d for d in DATASETS if d in set(frame["Dataset"])]
    out = [(d, frame[frame["Dataset"] == d]) for d in present]
    if present:
        out.append((ALL, frame[frame["Dataset"].isin(present)]))
    return out


def blocks(frame: pd.DataFrame, column: str, by: str, order: Sequence) -> pd.DataFrame:
    """Subjects x (models or seeds) of a measure: the columns with values, the subjects every one of them has."""
    table = frame.pivot_table(index=["Dataset", "Subject"], columns=by, values=column, aggfunc="first")
    table = table.reindex(columns=[c for c in order if c in table.columns])
    return table.dropna(axis=1, how="all").dropna()


def friedman_p(table: pd.DataFrame) -> Tuple[float, float]:
    if table.shape[1] < 3 or table.shape[0] < 2:
        return float("nan"), float("nan")
    try:
        statistic, p = friedmanchisquare(*[table[c].to_numpy() for c in table.columns])
        return float(statistic), float(p)
    except ValueError:
        return float("nan"), float("nan")


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    if len(a) < 1 or np.allclose(a, b):
        return float("nan"), float("nan")
    try:
        statistic, p = wilcoxon(a, b)
        return float(statistic), float(p)
    except ValueError:
        return float("nan"), float("nan")


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def compare(subjects: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary, friedman, posthoc = [], [], []
    for group, part in groups(subjects):
        for column, (label, decimals) in MEASURES.items():
            table = blocks(part, column, "Model", MODELS)
            for model in table.columns:
                values = table[model].to_numpy()
                summary.append({"Group": group, "Measure": label, "Model": model, "N_Subjects": len(values),
                                "Mean": float(np.mean(values)) if len(values) else float("nan"),
                                "SD": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                                "Mean ± SD": mean_sd(values, decimals)})
            statistic, p = friedman_p(table)
            friedman.append({"Group": group, "Measure": label, "Models": " / ".join(table.columns),
                             "N_Subjects": len(table), "Chi2": statistic, "P": p, "Significance": stars(p)})
            pairs = list(itertools.combinations(table.columns, 2))
            for first, second in pairs:
                statistic, p = wilcoxon_p(table[first].to_numpy(), table[second].to_numpy())
                corrected = min(1.0, p * len(pairs)) if np.isfinite(p) else float("nan")
                posthoc.append({"Group": group, "Measure": label, "Model_A": first, "Model_B": second,
                                "N_Subjects": len(table), "Median_A": float(table[first].median()),
                                "Median_B": float(table[second].median()), "W": statistic, "P": p,
                                "P_Bonferroni": corrected, "Significance": stars(corrected)})
    return pd.DataFrame(summary), pd.DataFrame(friedman), pd.DataFrame(posthoc)


def seed_tables(seeds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows, tests = [], []
    for group, part in groups(seeds):
        for column in ("MAE", "PCC"):
            label, decimals = MEASURES[column]
            table = blocks(part, column, "Seed", SEEDS)
            means = []
            for seed in table.columns:
                values = table[seed].to_numpy()
                means.append(float(np.mean(values)))
                rows.append({"Group": group, "Measure": label, "Seed": int(seed), "N_Subjects": len(values),
                             "Mean ± SD": mean_sd(values, decimals)})
            if means:
                rows.append({"Group": group, "Measure": label, "Seed": "mean ± SD of the seed means",
                             "N_Subjects": len(table), "Mean ± SD": mean_sd(means, decimals)})
            statistic, p = friedman_p(table)
            tests.append({"Group": group, "Measure": label, "Seeds": " / ".join(str(s) for s in table.columns),
                          "N_Subjects": len(table), "Chi2": statistic, "P": p, "Significance": stars(p)})
    return pd.DataFrame(rows), pd.DataFrame(tests)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--proposed-root", type=Path, default=PROPOSED_ROOT)
    parser.add_argument("--correncoder-root", type=Path, default=CORRENCODER_ROOT)
    parser.add_argument("--respdiff-root", type=Path, default=RESPDIFF_ROOT)
    parser.add_argument("--respdiff-epochs", type=int, default=RESPDIFF_EPOCHS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per subject (median)")
    parser.add_argument("--no-timing", action="store_true", help="no inference time measurement")
    return parser.parse_args(argv)


def runs_of(args: argparse.Namespace, dataset: str, skipped: List[dict]) -> Dict[Tuple[str, Optional[int]], dict]:
    runs = {}
    for seed in SEEDS:
        runs[(PROPOSED, seed)] = own_folds(Path(args.proposed_root) / f"Seed{seed}" / dataset, PROPOSED, dataset,
                                           skipped)
    runs[(CORRENCODER, None)] = own_folds(Path(args.correncoder_root) / dataset, CORRENCODER, dataset, skipped)
    runs[(RESPDIFF, None)] = respdiff_folds(Path(args.respdiff_root), dataset, args.respdiff_epochs, skipped)
    return runs


def same_reference(base: Tuple[List[str], List[np.ndarray]], names: List[str], references: List[np.ndarray]
                   ) -> Tuple[bool, float]:
    base_names, base_refs = base
    if base_names != names or [r.shape for r in base_refs] != [r.shape for r in references]:
        return False, float("nan")
    diff = max((float(np.max(np.abs(a - b))) for a, b in zip(base_refs, references) if a.size), default=0.0)
    return diff <= REFERENCE_TOLERANCE, diff


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out = Path(args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rr, ce, rd = load_modules()
    width = int(rd.SEGMENT_LEN)
    minutes_per_segment = float(rd.SEGMENT_SEC) / 60.0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"{NAME}: RespDiff evaluation for every model; Proposed {args.proposed_root}, Deep Corr-Encoder "
          f"{args.correncoder_root}, RespDiff {args.respdiff_root} ({args.respdiff_epochs} epochs); "
          f"results under {out}; device {device}", flush=True)
    flops = efficiency(rr, ce, rd)
    ce_config = next(c for c in ce.MODEL_CONFIGS if tuple(c["feature_keys"]) == CE_FEATURES)
    skipped: List[dict] = []
    checks: List[dict] = []
    windows: List[dict] = []
    rows: List[dict] = []
    for dataset in DATASETS:
        runs = runs_of(args, dataset, skipped)
        counts = ", ".join(f"{m}{'' if s is None else f' seed {s}'} {len(f)}" for (m, s), f in runs.items())
        print(f"\n{dataset}: folds {counts}", flush=True)
        if not any(runs.values()):
            continue
        base: Dict[str, Tuple[List[str], List[np.ndarray]]] = {}
        order = [(PROPOSED, MAIN_SEED), (CORRENCODER, None), (RESPDIFF, None)] + \
            [(PROPOSED, s) for s in SEEDS if s != MAIN_SEED]
        for model, seed in order:
            for subject, fold in sorted(runs[(model, seed)].items()):
                label = model if seed is None else f"{model} seed {seed}"
                try:
                    names, outputs, references, ppgs, stored = read_series(fold["Predictions"], width)
                except Exception as exc:
                    skipped.append({"Dataset": dataset, "Model": label, "Subject": subject,
                                    "Reason": f"outputs not read: {type(exc).__name__}: {exc}"})
                    continue
                check = {"Dataset": dataset, "Model": label, "Subject": subject, "Recordings": len(names),
                         "Segments": int(sum(len(r) for r in references))}
                if subject not in base:
                    base[subject] = (names, references)
                    check["Reference_Source"] = "this model (first of the order)"
                else:
                    same, diff = same_reference(base[subject], names, references)
                    check.update({"Same_Reference": same, "Reference_Max_Diff": diff})
                    if not same:
                        checks.append(check)
                        skipped.append({"Dataset": dataset, "Model": label, "Subject": subject,
                                        "Reason": "its reference differs from the other models' (other recordings, "
                                                  "segments or values)"})
                        continue
                window_rows, filtered = score_subject(rd, names, outputs, references)
                if model == RESPDIFF:
                    diffs = [float(np.max(np.abs(f - s))) for f, s in zip(filtered, stored) if s is not None and f.size]
                    check["RespDiff_Stored_Output_Max_Diff"] = max(diffs) if diffs else float("nan")
                    errors = [w["AE"] for w in window_rows]
                    check["RespDiff_RR_MAE_Here"] = float(np.mean(errors)) if errors else float("nan")
                    check["RespDiff_RR_MAE_Run"] = fold.get("RR_MAE_Run", float("nan"))
                checks.append(check)
                segments = int(sum(len(r) for r in references))
                inference = fold["Inference_Seconds"]
                if (not args.no_timing and model in (PROPOSED, CORRENCODER) and seed in (None, MAIN_SEED)
                        and all(p is not None for p in ppgs)):
                    inputs = torch.from_numpy(np.concatenate(ppgs, axis=0)[:, None, :].copy())
                    if model == PROPOSED:
                        net = load_state(rr.ModelOptions().build(), fold["Checkpoint"], device)
                        inference = median_seconds(proposed_runner(net, inputs, device), device, args.repeats)
                    else:
                        net = load_state(ce.build_model_from_config(ce_config)[0], fold["Checkpoint"], device)
                        inference = median_seconds(correncoder_runner(ce, net, inputs, device), device, args.repeats)
                    del net
                for row in window_rows:
                    windows.append({"Dataset": dataset, "Model": model, "Seed": seed, "Subject": subject, **row})
                errors = np.asarray([w["AE"] for w in window_rows], dtype=np.float64)
                pccs = np.asarray([w["PCC"] for w in window_rows], dtype=np.float64)
                train_flops = (TRAINING_FLOPS_FACTOR * flops[model]["Train_Pass"] * fold["Train_Segments"]
                               * fold["Epochs"])
                rows.append({
                    "Dataset": dataset, "Model": model, "Seed": seed, "Subject": subject,
                    "MAE": float(errors.mean()) if len(errors) else float("nan"),
                    "PCC": float(np.nanmean(pccs)) if np.isfinite(pccs).any() else float("nan"),
                    "N_Windows": int(len(errors)), "Recordings": len(names), "Segments": segments,
                    "Training_Min_per_Fold": fold["Training_Seconds"] / 60.0,
                    "Training_Time_Estimated": bool(fold["Training_Estimated"]), "Epochs": fold["Epochs"],
                    "Train_Segments": fold["Train_Segments"],
                    "Training_GFLOPs_per_Fold": train_flops / 1e9,
                    "Inference_ms_per_Min": 1000.0 * inference / (segments * minutes_per_segment)
                    if segments else float("nan"),
                    "Inference_Source": "recorded by its run" if model == RESPDIFF else
                    ("measured here" if np.isfinite(inference) else ""),
                })
        if device.type == "cuda":
            torch.cuda.empty_cache()

    subjects = pd.DataFrame(rows)
    if subjects.empty:
        raise RuntimeError("No fold outputs found; check the roots (--proposed-root, --correncoder-root, "
                           "--respdiff-root)")
    main_rows = subjects[subjects["Seed"].isna() | (subjects["Seed"] == MAIN_SEED)].copy()
    summary, friedman, posthoc = compare(main_rows)
    seeds = subjects[(subjects["Model"] == PROPOSED)].copy()
    seeds["Seed"] = seeds["Seed"].astype(int)
    seed_summary, seed_tests = seed_tables(seeds) if not seeds.empty else (pd.DataFrame(), pd.DataFrame())
    efficiency_rows = []
    for model in MODELS:
        f = flops[model]
        part = main_rows[main_rows["Model"] == model]
        efficiency_rows.append({
            "Model": model, "Parameters": f["Parameters"], "Forward_MFLOPs_per_5s_Segment": f["Forward"] / 1e6,
            "Inference_MFLOPs_per_5s_Segment": f["Inference"] / 1e6,
            "Inference_GFLOPs_per_Minute": f["Inference"] / minutes_per_segment / 1e9,
            **{f"Training_GFLOPs_per_Fold_{d}": mean_sd(part.loc[part["Dataset"] == d, "Training_GFLOPs_per_Fold"], 1)
               for d in DATASETS},
            "Counted_From": f["Counted_From"]})
    settings = pd.DataFrame([
        ("Code", NAME), ("Evaluation", f"score_recording / respiratory_rate of {RD_SCRIPT} (as they are): output "
                                       "joined, 1 Hz low-pass; 60 s windows, 20 s hop; largest FFT peak"),
        ("PCC", "Pearson r of the filtered output and the reference per 60 s window; mean per subject"),
        ("Subjects", "every subject and window; Summary and tests on the subjects every model has"),
        ("Statistics", "Friedman; Wilcoxon signed-rank per pair, Bonferroni x 3"),
        ("Proposed in the comparison", f"seed {MAIN_SEED}; seeds {SEEDS} in Seeds / Seed_Friedman"),
        ("Proposed outputs", str(args.proposed_root)), ("Deep Corr-Encoder outputs", str(args.correncoder_root)),
        ("RespDiff outputs", f"{args.respdiff_root} ({RESPDIFF_VARIANT}, {RESPDIFF_SAMPLING}, {args.respdiff_epochs} "
                             "epochs)"),
        ("Inference time", "Proposed, Deep Corr-Encoder: measured here (warm-up, median of "
                           f"{args.repeats}); RespDiff: sampling time recorded by its run"
                           + (" (no measurement: --no-timing)" if args.no_timing else "")),
        ("Training FLOPs per fold", f"{TRAINING_FLOPS_FACTOR:g} x forward x training segments x epochs run"),
        ("Device", f"{device} {torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine()}"),
        ("Torch", torch.__version__), ("Python", platform.python_version()),
        ("Finished", time.strftime("%Y-%m-%d %H:%M:%S")),
    ], columns=["Setting", "Value"])
    sheets = {"Summary": summary, "Friedman": friedman, "Posthoc": posthoc, "Subjects": subjects,
              "Windows": pd.DataFrame(windows), "Seeds": seed_summary, "Seed_Friedman": seed_tests,
              "Efficiency": pd.DataFrame(efficiency_rows), "Data_Check": pd.DataFrame(checks),
              "Skipped": pd.DataFrame(skipped, columns=["Dataset", "Model", "Subject", "Reason"]),
              "Settings": settings}
    csv_dir = out / "CSV"
    csv_dir.mkdir(exist_ok=True)
    for name, frame in sheets.items():
        frame.to_csv(csv_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    workbook = out / f"{NAME}.xlsx"
    try:
        with pd.ExcelWriter(workbook) as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name, index=False)
    except Exception as exc:  # the CSV files are written
        print(f"Workbook not written ({type(exc).__name__}: {exc}); see {csv_dir}", flush=True)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 200):
        print("\n" + summary.pivot_table(index=["Group", "Measure"], columns="Model", values="Mean ± SD",
                                         aggfunc="first").to_string(), flush=True)
        print("\n" + posthoc[["Group", "Measure", "Model_A", "Model_B", "P_Bonferroni", "Significance"]].to_string(
            index=False), flush=True)
        if not seed_summary.empty:
            print("\n" + seed_summary.to_string(index=False), flush=True)
    print(f"\nSkipped: {len(skipped)}; results under {out}", flush=True)


if __name__ == "__main__":
    main()

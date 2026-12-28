# -*- coding: utf-8 -*-
r"""261228_RespDiff_STEAM2_19_KSM_Rerun: the missing RespDiff fold of STEAM2 (held-out subject 19_KSM) made with
the same code and the same settings as the other 43 STEAM2 folds, trained in one uninterrupted run, with a record
that shows it.

Why this fold is missing
------------------------
The 400-epoch RespDiff run (261126_RespDiff_Official_AllDatasets_Epoch100.py, results
D:\PPG2RSP_RRWaveNet_Inspired\261124_RespDiff_Official_AllDatasets_v2) finished 43 of the 44 STEAM2 folds. The fold of
19_KSM was interrupted once and left its training state (Models\19_KSM_training_state.pt); every later run tried to
continue it, and the line that reads that state, torch.load(..., weights_only=False), fails on PyTorch 1.10
("'weights_only' is an invalid keyword argument for Unpickler()": the argument exists from PyTorch 1.13), so the
fold was recorded in failed_folds_STEAM2_respdiff_fft.csv and never finished. The other folds never read such a
state (each was trained in one run), so they are not affected.

What this script does (the RespDiff code itself is not changed: it is loaded from its file and its own main() runs)
----------------------------------------------------------------------------------------------------------------
1. Reads the finished STEAM2 folds (Fold_Results\*_ddpm50.json) and takes their settings: code (Training_Key Code),
   epochs, samples per segment (N_Samples), micro-batches, number of training subjects, and training + test segments
   of a fold (the whole STEAM2 data). They must be the same in every finished fold, else it stops.
2. Moves every file the earlier attempt left for 19_KSM (training state, model, loss log, predictions, fold results)
   to Rerun_19_KSM_<date_time>\Replaced (nothing is deleted) and copies the failed-folds table there, so the fold is
   trained from the start in one run, like the other folds, and not continued from a state of an earlier attempt.
3. Runs the RespDiff code with exactly those settings, held-out subject 19_KSM only (--datasets steam2 --subjects
   19_KSM --epochs/--n-samples/--train-micro-batch/--sample-micro-batch of the finished folds; resume on, as in the
   original run, so no finished fold is trained again). Training uses every other STEAM2 subject, as in every fold;
   the seed of the fold is the code's seed of 19_KSM (it depends on the subject only), so it is the seed the original
   run gave this fold (the same initial weights, batches and noise: a fold trained again this way repeats the
   original training up to floating-point differences of the hardware). Then the RespDiff summary of every dataset
   is written again (--summary-only).
4. Checks and records (Rerun_19_KSM_<date_time>): the new fold has the same code, epochs, samples, micro-batches,
   number of training subjects and training + test segments as the other folds (the same training data); no other
   fold's results or model changed; its training time against the others. Files: provenance.json (code file and its
   SHA-256, PyTorch / Python / GPU, command line, times, files moved, checks), fold_consistency.csv (every STEAM2
   fold), rerun_log.txt (the whole console output), other_folds_before.json (the files of the other folds before
   the run).

If a run stops after the fold was saved (the RespDiff code saves the model, the test waveforms and the fold result
before it writes its failed-folds table and summary; e.g. "PermissionError" when that table is open in Excel): run
this script again. It does not train again: the RespDiff code skips the finished fold and writes its table, the
summary is written, and the fold is checked (other folds against the file list - or, for a run of the first version
of this script, the start time - of the earlier run; the fold's own files not changed by this run). The result tables
of the RespDiff code must not be open in another program: the script checks this first and stops if one is.

After it: run the comparison (261228_ICML_Comparison_v1.py --stage comparison, or v2): STEAM2 then has 44 RespDiff
folds.

Run (GPU, about 5 h: 400 epochs and the sampling of one fold): python 261228_RespDiff_STEAM2_19_KSM_Rerun.py
(Spyder: runfile, no options needed). The RespDiff code is looked for next to this file, in the current folder, in
the RespDiff results folder and in D:\PPG2RSP_RRWaveNet_Inspired and its folders (--respdiff-script to give it).
Options: --respdiff-script, --results-root, --subject, --check-only (steps 1 and 4, nothing moved or trained); other
options (e.g. --steam2-ppg-dir, --steam2-rsp-dir, --threads) are passed to the RespDiff code.
"""

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

NAME = "261228_RespDiff_STEAM2_19_KSM_Rerun"
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
RESULTS_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2"  # the 400-epoch run the comparison reads
RESPDIFF_SCRIPT = "261126_RespDiff_Official_AllDatasets_Epoch100.py"
# SHA-256 of the RespDiff code file shown for this rerun (EPOCHS = 400, results folder ..._v2); another file is
# reported, not refused (the settings of the finished folds are what the fold is made with)
EXPECTED_SHA256 = "e4488295000df14c9a400e6859d7a1b6712060e00dea42419216d873337b4dc1"
DATASET = "steam2"
SUBJECT = "19_KSM"
VARIANT = "respdiff_fft"
SAMPLING = "ddpm50"
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


class Tee:
    """Console output to the screen and to a log file."""

    def __init__(self, stream, path: Path):
        self.stream = stream
        self.file = open(path, "a", encoding="utf-8")

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.file.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_script(given: Optional[Path], results_root: Path) -> Path:
    if given:
        if Path(given).is_file():
            return Path(given).resolve()
        raise SystemExit(f"--respdiff-script {given}: not found")
    folders = [HERE, Path.cwd(), results_root, WORKSPACE]
    if WORKSPACE.is_dir():
        folders += sorted(p for p in WORKSPACE.iterdir() if p.is_dir())
    for folder in folders:
        path = folder / RESPDIFF_SCRIPT
        if path.is_file():
            return path.resolve()
    raise SystemExit(f"{RESPDIFF_SCRIPT} not found ({', '.join(str(f) for f in folders[:4])} and the workspace "
                     "folders); give it with --respdiff-script")


def load_module(path: Path):
    name = "respdiff_rerun_" + hashlib.md5(str(path).encode("utf-8")).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fold_table(root: Path) -> pd.DataFrame:
    """Every finished fold of the dataset: its settings and times."""
    rows = []
    for path in sorted((root / "Fold_Results").glob(f"*_{SAMPLING}.json")):
        summary = read_json(path) or {}
        key = summary.get("Training_Key") or {}
        segments, train = summary.get("Segments"), key.get("Train_Segments")
        rows.append({
            "Subject": str(summary.get("Subject", path.name[: -len(f"_{SAMPLING}.json")])),
            "Code": key.get("Code"), "Epochs": key.get("Epochs"), "Train_Subjects": key.get("Train_Subjects"),
            "Train_Segments": train, "Test_Segments": segments,
            "Train_Plus_Test_Segments": (int(train) + int(segments)) if train is not None and segments is not None
            else None,
            "N_Samples": summary.get("N_Samples"), "Train_Micro_Batch": summary.get("Train_Micro_Batch"),
            "Sample_Micro_Batch": summary.get("Sample_Micro_Batch"),
            "Training_Seconds": summary.get("Training_Seconds"), "Sampling_Seconds": summary.get("Sampling_Seconds"),
            "RR_MAE": summary.get("RR_MAE"), "N_Windows": summary.get("N_Windows"),
            "Prediction_File": (root / "Predictions" / f"{path.name[: -len('.json')]}.npz").is_file(),
        })
    return pd.DataFrame(rows)


SETTINGS = ("Code", "Epochs", "N_Samples", "Train_Micro_Batch", "Sample_Micro_Batch", "Train_Subjects",
            "Train_Plus_Test_Segments")


def reference_settings(table: pd.DataFrame, subject: str) -> Dict[str, object]:
    """The settings every finished fold (other than the subject's) shares; stops when they differ."""
    others = table[table["Subject"] != subject]
    if others.empty:
        raise SystemExit("No finished fold of the dataset: nothing to match")
    settings, problems = {}, []
    for column in SETTINGS:
        values = sorted({str(v) for v in others[column].tolist()})
        if len(values) != 1:
            problems.append(f"{column}: {', '.join(values)}")
        settings[column] = others[column].iloc[0]
    if problems:
        raise SystemExit("The finished folds differ in their settings, so there is no one setting to repeat: "
                         + "; ".join(problems))
    return settings


def subject_files(root: Path, subject: str) -> List[Path]:
    """Every file of the subject's fold (any attempt)."""
    patterns = [("Models", f"{subject}_training_state.pt*"), ("Models", f"{subject}_final.*"),
                ("Training_Logs", f"{subject}_loss.csv"), ("Predictions", f"{subject}_*.npz"),
                ("Fold_Results", f"{subject}_*")]
    found = []
    for folder, pattern in patterns:
        found += sorted((root / folder).glob(pattern))
    return [p for p in found if p.is_file()]


def fingerprints(root: Path, subject: str) -> Dict[str, Tuple[int, int]]:
    """Size and modification time of every result and model file of the other folds."""
    out = {}
    for folder in ("Fold_Results", "Predictions", "Models", "Training_Logs"):
        for path in sorted((root / folder).glob("*")):
            if path.is_file() and not path.name.startswith(f"{subject}_"):
                stat = path.stat()
                out[str(path.relative_to(root))] = (int(stat.st_size), int(stat.st_mtime_ns))
    return out


def subject_fingerprints(root: Path, subject: str) -> Dict[str, Tuple[int, int]]:
    """Size and modification time of the subject's fold files."""
    return {str(p.relative_to(root)): (int(p.stat().st_size), int(p.stat().st_mtime_ns))
            for p in subject_files(root, subject)}


def locked_outputs(results_root: Path, label: str) -> List[str]:
    """Files the RespDiff code writes again at its end that another program holds open (Windows: a CSV open in
    Excel cannot be written)."""
    paths = [results_root / f"failed_folds_{label}_{VARIANT}.csv"]
    paths += [results_root / "Summary" / name for name in ("per_subject.csv", "windows.csv", "respdiff_results.csv",
                                                           "table_respdiff.csv")]
    locked = []
    for path in paths:
        if path.is_file():
            try:
                with open(path, "a", encoding="utf-8"):
                    pass
            except OSError:
                locked.append(str(path))
    return locked


def earlier_record_check(results_root: Path, root: Path, subject: str, record_dir: Path) -> Tuple[bool, str]:
    """Other folds unchanged since the earlier rerun of the subject started: against the file list it saved, else
    against the time it started (no other fold file written after it)."""
    earlier = sorted((p for p in results_root.glob(f"Rerun_{subject}_*") if p.is_dir() and p != record_dir),
                     reverse=True)
    now = fingerprints(root, subject)
    for folder in earlier:
        saved = read_json(folder / "other_folds_before.json")
        if saved:
            changed = sorted(k for k, v in saved.items() if tuple(v) != tuple(now.get(k, ())))
            return (not changed, f"{len(saved)} files against {folder.name}"
                    + (f"; changed: {', '.join(changed[:5])}" if changed else ""))
    for folder in earlier:
        started = (read_json(folder / "provenance.json") or {}).get("Started")
        if started:
            since = time.mktime(time.strptime(started, "%Y-%m-%d %H:%M:%S"))
            changed = sorted(k for k, (_, mtime) in now.items() if mtime / 1e9 >= since)
            return (not changed, f"{len(now)} files, none written after {folder.name} started ({started})"
                    if not changed else f"written after {started}: {', '.join(changed[:5])}")
    return True, "no earlier rerun of this subject: the fold result is the original run's"


def parse_args(argv: Optional[Sequence[str]] = None) -> Tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--respdiff-script", type=Path, default=None, help=f"default: {RESPDIFF_SCRIPT}")
    p.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    p.add_argument("--subject", default=SUBJECT)
    p.add_argument("--check-only", action="store_true", help="only read and check; nothing moved or trained")
    return p.parse_known_args(list(sys.argv[1:] if argv is None else argv))


def run_respdiff(module, argv: List[str]) -> Optional[str]:
    """The RespDiff code's own main(); returns the reason when it stopped."""
    print(f"\n>>> {RESPDIFF_SCRIPT} " + " ".join(argv), flush=True)
    try:
        module.main(argv)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return f"the RespDiff code stopped (exit {exc.code})"
    except Exception as exc:  # e.g. a results table it writes at its end is open in Excel
        return f"the RespDiff code stopped: {type(exc).__name__}: {exc}"
    return None


def check(table: pd.DataFrame, settings: Dict[str, object], subject: str,
          unchanged: Tuple[bool, str]) -> List[Tuple[str, bool, str]]:
    rows = table[table["Subject"] == subject]
    results = []
    if rows.empty:
        return [("fold result written", False, "no Fold_Results json of the subject")]
    row = rows.iloc[0]
    results.append(("fold result written", True, f"RR MAE {row['RR_MAE']}, {row['N_Windows']} windows"))
    results.append(("test waveforms written", bool(row["Prediction_File"]), "Predictions npz"))
    for column in SETTINGS:
        ok = str(row[column]) == str(settings[column])
        results.append((f"same {column}", ok, f"this fold {row[column]}, other folds {settings[column]}"))
    results.append(("other folds unchanged", unchanged[0], unchanged[1]))
    others = pd.to_numeric(table.loc[table["Subject"] != subject, "Training_Seconds"], errors="coerce").dropna()
    seconds = float(row["Training_Seconds"]) if row["Training_Seconds"] is not None else float("nan")
    if len(others) and np.isfinite(seconds):
        share = float((others <= seconds).mean() * 100)
        results.append(("training time", True, f"{seconds / 60:.1f} min; other folds {others.mean() / 60:.1f} ± "
                        f"{others.std() / 60:.1f} min ({others.min() / 60:.1f}-{others.max() / 60:.1f}), "
                        f"{share:.0f}% of them at most this"))
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    args, passthrough = parse_args(argv)
    results_root = Path(args.results_root)
    subject = str(args.subject)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    record_dir = results_root / f"Rerun_{subject}_{stamp}"
    record_dir.mkdir(parents=True, exist_ok=True)
    tee = Tee(sys.stdout, record_dir / "rerun_log.txt")
    sys.stdout = tee
    record: Dict[str, object] = {"Script": NAME, "Started": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "Command_Line": sys.argv, "Subject": subject, "Results_Root": str(results_root)}
    try:
        script = find_script(args.respdiff_script, results_root)
        digest = sha256(script)
        module = load_module(script)
        import torch  # the RespDiff code has imported it

        root = module.fold_root(results_root, module.VARIANTS[VARIANT], DATASET)
        label = module.DATASET_CONFIGS[DATASET]["label"]
        record.update({"RespDiff_Code": str(script), "RespDiff_Code_SHA256": digest,
                       "RespDiff_Code_Is_The_Expected_File": digest == EXPECTED_SHA256,
                       "RespDiff_Code_Name": module.CODE_NAME, "RespDiff_Code_EPOCHS": module.EPOCHS,
                       "PyTorch": torch.__version__, "Python": platform.python_version(),
                       "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
                       "Fold_Folder": str(root)})
        print(f"{NAME}: {label} fold of {subject}\n  RespDiff code {script}\n  SHA-256 {digest}"
              + ("" if digest == EXPECTED_SHA256 else " (not the file this rerun was written for: check it)")
              + f"\n  folds {root}\n  PyTorch {torch.__version__}, Python {platform.python_version()}", flush=True)

        table = fold_table(root)
        settings = reference_settings(table, subject)
        others = int((table["Subject"] != subject).sum())
        record["Settings_Of_The_Other_Folds"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in settings.items()}
        record["Other_Folds"] = others
        print(f"  {others} finished folds besides {subject}, all with: "
              + ", ".join(f"{k} {v}" for k, v in settings.items()), flush=True)
        if str(settings["Code"]) != module.CODE_NAME:
            print(f"  note: the finished folds were made by {settings['Code']}, this code is {module.CODE_NAME} "
                  "(the RespDiff code accepts both as the same training)", flush=True)
        done = table[table["Subject"] == subject]
        before = fingerprints(root, subject)
        common = ["--results-root", str(results_root), "--variants", VARIANT]
        train_argv = (["--datasets", DATASET, "--subjects", subject, "--epochs", str(int(settings["Epochs"])),
                       "--n-samples", str(int(settings["N_Samples"])),
                       "--train-micro-batch", str(int(settings["Train_Micro_Batch"])),
                       "--sample-micro-batch", str(int(settings["Sample_Micro_Batch"]))]
                      + common + list(passthrough))
        summary_argv = ["--summary-only"] + common
        locked = [] if args.check_only else locked_outputs(results_root, label)
        if locked:
            record["Stopped"] = "result tables open in another program"
            print("\nNothing done: close these files first (open in another program, e.g. Excel), then run this "
                  "script again:\n  " + "\n  ".join(locked), flush=True)
            return

        if args.check_only:
            results = (check(table, settings, subject, earlier_record_check(results_root, root, subject, record_dir))
                       if not done.empty else [("fold result written", False, "not run (--check-only)")])
        elif not done.empty:
            # The fold was saved by an earlier run of this script that stopped afterwards (e.g. at the failed-folds
            # table): not trained again; the RespDiff code finishes its failed-folds table (it skips the finished
            # fold) and the summary, and the fold is checked.
            print(f"  {subject} already has its fold result: not trained again; the failed-folds table and the "
                  "summary are written and the fold is checked", flush=True)
            subject_before = subject_fingerprints(root, subject)
            record["RespDiff_Command_Line"] = train_argv
            stopped = run_respdiff(module, train_argv)
            if not stopped:
                record["Summary_Command_Line"] = summary_argv
                stopped = run_respdiff(module, summary_argv)
            if stopped:
                record["Stopped"] = stopped
                print(f"  {stopped}", flush=True)
            table = fold_table(root)
            results = check(table, settings, subject, earlier_record_check(results_root, root, subject, record_dir))
            results.append(("not trained again by this run", subject_fingerprints(root, subject) == subject_before,
                            f"{len(subject_before)} files of {subject} unchanged"))
            results.append(("failed-folds table and summary written", not stopped, stopped or "done"))
        else:
            # 2. the earlier attempt's files of the subject are moved aside (nothing deleted); the files of the other
            # folds are listed first, so a later run can check them even if this one stops
            (record_dir / "other_folds_before.json").write_text(json.dumps(before, indent=1), encoding="utf-8")
            moved = []
            leftovers = subject_files(root, subject)
            replaced = record_dir / "Replaced"
            for path in leftovers:
                target = replaced / path.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(target))
                moved.append(str(path.relative_to(root)))
            failed_table = results_root / f"failed_folds_{label}_{VARIANT}.csv"
            if failed_table.is_file():
                shutil.copy2(failed_table, record_dir / failed_table.name)
            record["Moved_From_The_Earlier_Attempt"] = moved
            print(f"  files of the earlier attempt moved to {replaced}: {', '.join(moved) if moved else 'none'}",
                  flush=True)

            # 3. the RespDiff code with the settings of the finished folds, this subject only
            record["RespDiff_Command_Line"] = train_argv
            started = time.time()
            stopped = run_respdiff(module, train_argv)
            record["RespDiff_Run_Minutes"] = (time.time() - started) / 60.0
            if not stopped:
                record["Summary_Command_Line"] = summary_argv
                stopped = run_respdiff(module, summary_argv)
            if stopped:
                record["Stopped"] = stopped
                print(f"  {stopped}\n  Run this script again: a fold whose result was saved is not trained again "
                      "(only its table, summary and checks are finished); a fold without one starts again.",
                      flush=True)
            table = fold_table(root)
            after = fingerprints(root, subject)
            changed = sorted(k for k in before if before.get(k) != after.get(k))
            results = check(table, settings, subject, (not changed, f"{len(before)} files compared" + (
                f"; changed: {', '.join(changed[:5])}" if changed else "")))
            results.append(("failed-folds table and summary written", not stopped, stopped or "done"))

        # 4. checks and record
        table.to_csv(record_dir / "fold_consistency.csv", index=False, encoding="utf-8-sig")
        record["Checks"] = [{"Check": name, "Passed": ok, "Detail": detail} for name, ok, detail in results]
        record["All_Checks_Passed"] = all(ok for _, ok, _ in results)
        print("\nChecks:")
        for name, ok, detail in results:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        print(f"\nRecord: {record_dir} (provenance.json, fold_consistency.csv, rerun_log.txt)"
              + ("\nNext: the comparison (261228_ICML_Comparison_v1.py --stage comparison, or v2)"
                 if record["All_Checks_Passed"] else ""), flush=True)
    finally:
        record["Finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (record_dir / "provenance.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str),
                                                    encoding="utf-8")
        sys.stdout = tee.stream
        tee.close()


if __name__ == "__main__":
    main()

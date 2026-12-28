r"""261226_RRWaveNet_revised_ICML_fv_v4: RRWaveNet trained exactly as the model m0 of
261007_RRWaveNet_Ensemble_NoEvent (no ensemble) for CapnoBase, BIDMC and STEAM2, and scored by one rule for every
dataset without expert breath labels: the minutes whose reference passes the RRest rule, the rate error from FFT
rates. By default the stored m0 models of the 261007 run are reused (scored, not trained), so its results are
reproduced; a fold without them is trained.

v4 (differences from 261226_RRWaveNet_revised_ICML_fv_v3, nothing else changes)
--------------------------------------------------------------------------------
* training = member m0 of 261007 (its functions; for the same data and seed they give the same model):
  - every subject is trained, nothing is removed when the data are read, as in 261007 and in the runs of the
    Deep Corr-Encoder and RespDiff (v3: BIDMC 27 and CapnoBase 0115 removed);
  - validation: temporal - the last 20% (VAL_WINDOW_RATIO) of the kept windows of every training subject
    (Train_OK windows only) are the validation windows, the first 80% the training windows (v3: 20% of the
    training subjects held out whole). The test subject is never used. Best validation epoch restored; at least
    20 epochs, patience 25, up to 240;
  - weight decay 5e-5 on every parameter (AdamW, decoupled), as 261007 (v3: 0.1 on the convolution weights only);
  - processing of 261007: BIDMC and STEAM2 adult_fixed_band (0.1-0.5 Hz, 6-30 breaths/min, the sign of the
    reference from its zero-lag correlation with the PPG, no lag search); CapnoBase capnography_wide_rr with its
    expert breath labels for the training target (label-phase waveform) and the quality of the training windows,
    and its expert artifact spans, as 261007. The files are read as in v3 (on the STEAM2 data the readers of
    261007 and v3 give the same minutes and reference rates);
  - one model per fold (m0, the seed of m0 in 261007), no ensemble (261007: three members);
* scoring, one rule for every dataset, no expert breath labels: a minute is scored when its reference (CO2,
  impedance or belt after the profile's filter - for CapnoBase not the label-phase target) is structurally
  usable, has no expert artifact span (CapnoBase, as 261007) and passes the RRest rule (count-orig and FFT rate
  within 2 breaths/min, at least 75% of the breathing time in clean cycles, rate within the band); ground truth =
  the FFT rate of that reference (largest FFT peak within the band; capnography_wide_rr with the f/2, f/3 check),
  prediction = the FFT rate of the predicted waveform; AE = |predicted - reference FFT rate| (v3: the number of
  breaths, expert labels for CapnoBase). GT_Breath_Count stays in the minute tables for information only;
* reuse of the 261007 results (default; --rescore-from, REFERENCE_261007_ROOT): for every fold the stored m0 of
  the 261007 run (full\01_w10s_nonoverlap\{dataset}) is scored by this code without training when its
  predictions lie on exactly the test windows of this code (else the fold is trained); its model, learning curve
  and training audit are copied and its recorded training (time, epochs, windows) kept (Fold_Source in the fold
  summary). --train-anew trains every fold instead: a replication of the training (GPU arithmetic is not
  bit-reproducible, so a retrained fold can differ a little, as a model of another seed would);
* the test outputs also hold "references": the scored reference under every test window, so the comparison code
  scores every model against the reference signal (for CapnoBase not the label-phase target);
* summary: every dataset with all subjects and without the MAE issue subjects (REPORT_EXCLUDED_SUBJECTS: STEAM2
  12_YJJ, 22_LMS, 26_CKK; BIDMC 27; CapnoBase 0115; trained and scored as any other), and the comparison with the
  261007 full model m0 (its stored minute tables, FFT rates); no WD_check sheet;
* datasets: CapnoBase, BIDMC and STEAM2 (v3: STEAM2 only);
* results: D:\PPG2RSP_RRWaveNet_Inspired\261226_RRWaveNet_revised_ICML_fv\261226_RRWaveNet_revised_ICML_fv_v4
  (CODE_VERSION of this version); results of another version there - the Processing_ folders of an earlier v4
  among them - are moved to Replaced_<date_time> first; nothing outside the v4 folder is moved or changed.
The same network (9,377 parameters), input, loss, learning rate schedule, epochs, jitter and inference as v3 and
261007. The text below is that of v3 (where it speaks of subject-wise validation, the weight decay 0.1, the v3
processing, breath counts or CapnoBase expert breath labels as ground truth, removed subjects or STEAM2 only: not
in this version; Outputs and Run are those of this version).

261226_RRWaveNet_revised_ICML_fv_v3: 261226_RRWaveNet_revised_ICML_fv for STEAM2 only, with all 44 STEAM2
subjects (no STEAM2 subject removed); everything else is that code, unchanged.

v3 (differences from 261226_RRWaveNet_revised_ICML_fv, nothing else changes)
----------------------------------------------------------------------------
* STEAM2 only: DEFAULT_DATASETS = ("steam2",); CapnoBase and BIDMC are not trained (--datasets still selects
  them; their removed subjects stay as in that code);
* all 44 STEAM2 subjects: no STEAM2 subject is removed (that code removed 12_YJJ, 22_LMS, 26_CKK), so every
  STEAM2 subject is a test subject once and a training or validation subject in the other folds;
* results: a new subfolder of the same name as this code inside the results folder of
  261226_RRWaveNet_revised_ICML_fv, D:\PPG2RSP_RRWaveNet_Inspired\261226_RRWaveNet_revised_ICML_fv\
  261226_RRWaveNet_revised_ICML_fv_v3 (CODE_VERSION of v3); nothing else in that folder is read, moved or
  changed (its fresh-training step only looks inside the subfolder);
* STEAM2 processing: that of the 261013 STEAM2 results (the best STEAM2 results; profile adult_belt_as_recorded,
  as in 261013_RRWaveNet_Adult_SubjectVal_WD): respiratory band 0.1-0.5 Hz, breathing rates 6-30 breaths/min,
  the belt reference with the polarity it was recorded with, no lag search, FFT resampling, PPG beats 40-180 bpm,
  no f/2, f/3 check. CapnoBase and BIDMC, when selected with --datasets, keep the processing of the earlier
  CapnoBase results (capnography_wide_rr). With all 44 subjects, the same validation subjects and the m0 seed,
  the STEAM2 training of a fold is that of m0 with weight decay 0.1 in 261013;
* the same network, weight decay (0.1, fixed), one model per fold, training, seeds and evaluation.
The text below is that of 261226_RRWaveNet_revised_ICML_fv.

261226_RRWaveNet_revised_ICML_fv: RRWaveNet for the ICML comparison - one model per LOSOCV fold with a fixed
weight decay, the processing of the earlier CapnoBase results for CapnoBase, BIDMC and STEAM2 (artifacts removed),
the removed subjects left out (10 s windows, subject-wise validation, LOSOCV).

Revised version (ICML)
----------------------
This file is 261013_RRWaveNet_Final (261013_RRWaveNet_Adult_SubjectVal_WD for CapnoBase, BIDMC and STEAM2, no
ensemble) with only these changes:
1. One model per fold: no ensemble and no weight decay selection. The weight decay is fixed at 0.1
   (FIXED_WEIGHT_DECAY) and every LOSOCV fold trains one model (m0) once. 0.1 is the candidate (1e-2, 1e-1, 1)
   with the lowest mean subject FFT MAE of m0 in the 261013 results (every BIDMC and STEAM2 fold and one CapnoBase
   fold with all three candidates, removed subjects left out; checked on 2026-12-26, WEIGHT_DECAY_CHECK): 0.988
   vs 1.007 (1e-2) and 1.012 (1) breaths/min, PCC 0.517 vs 0.513 and 0.506; the candidates differ by at most
   0.03 breaths/min. --weight-decay sets another value.
2. One processing for every dataset: that of the earlier CapnoBase results (profile "capnography_wide_rr", the
   same values), now for BIDMC and STEAM2 too:
   * respiratory band 0.05 Hz to 0.5 x PPG heart rate (clipped to 0.5-1.0 Hz), breathing rates 3-60 breaths/min,
     PPG beats 40-220 bpm, polyphase resampling, FFT rate with the f/2, f/3 check;
   * the reference is delay-aligned to the PPG respiratory component (lag search over at least 3 s and half a
     breath period, polarity as recorded, never flipped): a window of half a breath period reaches every phase,
     so the BIDMC references of either sign and the capnogram delays are aligned the same way (261013: BIDMC
     zero-lag sign rule, STEAM2 as recorded without alignment);
   * waveform target: the label-phase waveform where expert breath labels exist (CapnoBase), else the aligned
     reference (BIDMC impedance, STEAM2 belt); ground truth: the expert labels (CapnoBase), else the breaths
     detected on the reference;
   * artifacts and data selection as before: the expert artifact labels of CapnoBase (PPG artifacts unusable
     input, CO2 artifacts invalidate the reference) and, for every dataset, the detection of the existing quality
     checks (PPG and reference structural quality, RRest reference quality: count-orig and FFT rate within 2
     breaths/min); windows below the usable share are not used, training windows need a valid reference, and
     only minutes with a valid reference are scored.
3. Removed subjects (EXCLUDED_SUBJECTS: v3: no STEAM2 subject; BIDMC 27; CapnoBase 0115) are left out
   when the data are read, so they are never a test, training or validation subject.
4. File name: 261226_RRWaveNet_revised_ICML_fv.
5. Every result (models, predictions, fold summaries, data quality, summary, run manifest, loading checks) is
   written under PROJECT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\261226_RRWaveNet_revised_ICML_fv\
   261226_RRWaveNet_revised_ICML_fv_v3 (v3: a subfolder of the revised results), the folder of
   the same name as this code.
6. Fresh training: results of an earlier version of this code in that folder (no code_version.json of this
   version) are moved to Replaced_<date_time> in it before training, so every fold is trained anew (none is
   resumed from them); results of this version are resumed as usual. (The results of the version with the
   unified 0.1-0.5 Hz processing are such earlier results.)
Resume (as 261013_RRWaveNet_Final): a fold whose model is stored with the same model, epochs, processing profile
and inference is not trained again, an interrupted one continues from its last epoch; --no-resume trains every
fold again.
The network (the same layers and 9,377 parameters), the input, loss, training (epochs, early stopping,
subject-wise validation), seeds and the evaluation are those of 261013, unchanged. The rest of this text is that
of 261013 (where it speaks of members m1 / m2, the ensemble, the weight decay selection or of the adult
processing of BIDMC and STEAM2: not in this version; the Summary and Outputs sections are those of this version).

261013_RRWaveNet_Adult_SubjectVal_WD: 261007_RRWaveNet_Ensemble_NoEvent
for the adult datasets (BIDMC, STEAM2), 10 s windows, with subject-wise
validation and a larger weight decay; three-model ensemble, LOSOCV.

Why: in 261007 the training loss of BIDMC and STEAM2 kept falling while the
validation loss stayed flat from about epoch 100-120 (train/validation gap
about 0.04 for BIDMC and 0.09 for STEAM2; none for CapnoBase). The adult
targets are the impedance (BIDMC) or belt (STEAM2) respiration signal,
which carries waveform detail that the PPG cannot predict; the model keeps
fitting that detail on its training windows. The 261007 validation set (the
last 20% of every training subject's windows) comes from the same subjects
as the training windows, so it cannot show whether the model still
generalizes to new subjects, which is what the held-out LOSOCV subject is.

Differences from 261007_RRWaveNet_Ensemble_NoEvent (nothing else changes):
* subject-wise validation: in every LOSOCV fold 20% of the training
  subjects (rounded; BIDMC 10 of 52, STEAM2 9 of 43; final version: CapnoBase 8 of 41) are held out whole as
  validation subjects. All windows of the other training subjects are used
  for training (no temporal split). The validation loss of these subjects
  picks the best epoch and stops training (same rule: at least 20 epochs,
  patience 25, best checkpoint restored). The validation subjects are drawn
  once per fold (seeded by dataset and held-out subject), so the three
  ensemble members and every weight decay candidate use the same ones;
* weight decay: AdamW, as in 261007, but on the convolution weights only
  (biases and GroupNorm scale / shift are not decayed, as usual) and larger.
  261007 used 5e-5, which with AdamW decays every weight by learning rate x
  weight decay = 1e-8 per step, i.e. no regularization. The candidates are
  1e-2, 1e-1 and 1 (per-step decay 2e-6, 2e-5 and 2e-4 at the starting
  learning rate 2e-4). In every fold, member m0 is trained with each
  candidate; the candidate with the lowest validation loss (validation
  subjects only, never the test subject) is selected and members m1 and m2
  are trained with it. The ensemble is m0-m2 of the selected candidate;
* only the full model (stem fusion), only 10 s windows, only BIDMC and
  STEAM2 (CapnoBase keeps its 261007 results; final version: CapnoBase too, with this code);
* STEAM2 reading and target polarity (see "STEAM2 data" below);
* every mean in the summary comes with its SD (ddof=1).
The network is exactly the 261007 full model (same layers, shapes, 9,377
parameters and the same initial weights for a seed). The input, loss,
learning rate schedule, epochs, jitter, seeds of the members and the 60 s
evaluation are those of 261007.

STEAM2 data
-----------
Every STEAM2 session (one 2-back block, about 203 s) is an EEGLAB structure
saved as .mat (EEG.data, EEG.srate = 200 Hz, EEG.chanlocs, EEG.event) with
one channel: the PPG file and the RSP (belt) file of a session have the same
name in the PPG and RSP folders (PPG\<subject>\<subject>_Session<k>.mat)
and the same length. Reading:
* the channel is taken by its label (PPG / RSP); a file whose label names
  the other signal is rejected (swapped files), and the sampling rate is
  EEG.srate of each file;
* PPG and RSP files are paired by identical names only (a file without a
  partner is reported and left out, never paired by position); the sessions
  of a subject are ordered by their number and all stay in that subject, so
  a person is never in the training and the test data of one fold. A flat
  folder (<subject>_Session<k>.mat without subject folders) is grouped by the
  subject part of the name;
* EEGLAB "boundary" events inside a recording (removed data) split the
  session into separate pieces, so no window or filter spans a gap; the
  markers at the start (0.5, "New Segment" at 1) and the end are not gaps.
Target polarity: STEAM2 uses the profile adult_belt_as_recorded, i.e. the
belt reference keeps the polarity it was recorded with (one belt type for
every subject) and is not shifted. 261007 used the v16 rule for both adult
datasets: the sign of the zero-lag correlation between the PPG and the
reference in 0.1-0.5 Hz. For the belt this correlation is near zero (the
PPG respiratory modulation lies a variable fraction of a cycle off the chest
movement; in the session checked, r = -0.05 at zero lag and |r| = 0.33 only
at a lag of 3.7 s), so the rule flipped the target at random between
sessions. BIDMC keeps the v16 rule (adult_fixed_band). Breath counts and the
FFT rate do not depend on the polarity. --inspect-steam2 reads every session
without training and writes steam2_loading_check.csv (labels, sampling
rates, lengths, gaps, zero-lag correlation and the sign the v16 rule would
have chosen). Models stored by an earlier version for STEAM2 (without the
recorded profile) are not reused by --resume.

Model (the 260928 layout; no identity channel, no gating, no added module)
---------------------------------------------------------------------------
raw PPG (min-max per 10 s window) at 64 Hz
-> three stem branches: Conv1d with kernels 32 / 64 / 128 samples
   (0.5 / 1 / 2 s), 8 filters each, GroupNorm, GELU  -> 24 channels
-> 1x1 stem fusion (24 -> 24) + GroupNorm
-> four depthwise residual encoder blocks, kernel 15, dilations 1/2/4/8
-> decoder Conv(24 -> 16, k7, dilation 12) -> Conv(16 -> 8, k5, dilation 24)
-> waveform head (1x1 conv + tanh), the only output.
Dropout 0.10; 9,377 parameters.

Training
--------
Raw PPG input; target = respiratory-band reference (impedance or belt);
loss = the v16 waveform loss (SmoothL1 + Pearson + derivative); AdamW,
learning rate 2e-4 with cosine decay, up to 240 epochs, at least 20,
patience 25; v16 jitter of training windows. Every member's learning curve
(training and validation loss per epoch) is stored.

Evaluation (Davies & Mandic 2022 style; no subject is excluded)
-----------------------------------------------------------------
Results are per subject: all sessions of a subject (STEAM2) form one LOSOCV
fold, minutes are scored inside each session (never across sessions), and
the subject MAE pools the subject's minutes over its sessions. Inference is
that of 261007: the held-out subject's 10 s windows without overlap (0%),
their outputs placed one after another.
As in 261007: every complete 60 s minute with a valid reference of the
held-out subject; rate = largest FFT peak of the predicted waveform (6-30
breaths/min); FFT metrics (MAE +- SD, RMSE, bias +- SD, LoA, Pearson r,
within 1 / 2 breaths/min, subject MAE mean +- SD), Davies & Mandic mAE and
mMAE with IQR, waveform PCC mean +- SD.

Summary
-------
(revised version: Summary\)
* fft_davies_overall.csv / fft_davies_overall_mean_sd.csv: the model of every
  fold (weight decay fixed, one model per fold) and, when its results are
  found (--reference-root), the 261007 full model m0;
* reference_comparison.csv: this model vs the 261007 full model m0 (paired
  Wilcoxon on the subject MAE and the minute AE) on the same subjects;
* per_subject_fft.csv, minutes_final.csv, training_gap.csv (best epoch,
  validation loss, train / validation gap, validation subjects per fold);
* learning curves (mean +- SD over folds, training and validation loss).
WD_check (workbook): the check of the 261013 results that fixed the weight
decay at 0.1 (WEIGHT_DECAY_CHECK).

Outputs (v4: PROJECT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\261226_RRWaveNet_revised_ICML_fv\
         261226_RRWaveNet_revised_ICML_fv_v4)
  full_wd5e-05\01_w10s_nonoverlap\{dataset}\Members\m0\   models, learning
      curves, training audits and test predictions
  full_wd5e-05\01_w10s_nonoverlap\{dataset}\Fold_Summaries\   per fold
  Data_Quality\, Summary\ (tables, figures, workbook), run_manifest.json, code_version.json
  Replaced_<date_time>\   results of an earlier version of this code, moved aside

Run (GPU):                       python 261226_RRWaveNet_revised_ICML_fv_v4.py   (Spyder: runfile, no options:
                                 CapnoBase / BIDMC / STEAM2; the stored 261007 m0 models are scored, folds
                                 without them trained; resume is on: stored folds of this code are kept)
261007 results elsewhere:        --rescore-from <its results folder>
Train every fold (replication):  --train-anew
Train every fold again:          --no-resume
Weight decay by hand:            --weight-decay 5e-5
One dataset:                     --datasets capnobase
Parallel workers (e.g. 2):       --resume --shard 0/2, --resume --shard 1/2
                                 (whole folds are shared out), then
                                 --resume --summary-only
Summary of stored results only:  --summary-only
Check the data without training: --dry-run --no-require-cuda
Check how STEAM2 is read:        --inspect-steam2 --no-require-cuda
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
from scipy import stats
from scipy.signal import (
    butter,
    correlate,
    detrend,
    filtfilt,
    find_peaks,
    resample,
    resample_poly,
    sosfiltfilt,
    welch,
)
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Paths, datasets, v16 constants, and requested experiment order
# ---------------------------------------------------------------------------

# Revised version: every result in the folder of the same name as this code.
NAME = "261226_RRWaveNet_revised_ICML_fv_v4"
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
# v3, v4: a subfolder (of the same name as this code) of the results folder of 261226_RRWaveNet_revised_ICML_fv;
# the other results there are left as they are.
PARENT_ROOT = WORKSPACE / "261226_RRWaveNet_revised_ICML_fv"
PROJECT_ROOT = PARENT_ROOT / NAME
# Every result of this script is written under PROJECT_ROOT.
DEFAULT_RESULTS_ROOT = PROJECT_ROOT
# Results of 261007_RRWaveNet_Ensemble_NoEvent (temporal validation, weight
# decay 5e-5) for the paired comparison; skipped when not found.
REFERENCE_261007_ROOT = Path(r"D:\PPG2RSP_RRWaveNet_Inspired\261007_RRWaveNet_NoEvent_v1")

DATASET_CONFIGS = {
    "bidmc": {
        "label": "BIDMC",
        "data_path": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed"
            r"\bidmc-ppg-and-respiration-dataset-1.0.0"
            r"\bidmc-ppg-and-respiration-dataset-1.0.0\bidmc_data.mat"
        ),
        "target_fs": 128,
        "default_fs": 125,
        # v4: the processing of 261007 (v3: capnography_wide_rr).
        "profile": "adult_fixed_band",
    },
    "capnobase": {
        "label": "CapnoBase",
        "data_path": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Opendata"
            r"\Capnobase\data\csv"
        ),
        "target_fs": 128,
        "default_fs": 300,
        "profile": "capnography_wide_rr",
        # Expert CO2 breath annotations ({case}_8min_labels.csv) are the
        # ground truth when present; detection is the fallback.
        # v4: as 261007, the expert breath labels make the training target (label-phase waveform) and decide
        # the quality of the training windows; they do not choose the scored minutes nor give the ground truth.
        "expert_breath_labels": True,
        # Expert artifact spans: PPG artifacts are unusable input samples,
        # CO2 artifacts invalidate the reference (training windows and
        # scored minutes that overlap them are excluded).
        "use_artifact_labels": True,
    },
    "steam2": {
        "label": "STEAM2",
        "ppg_dir": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed"
            r"\PPG\2back_raw_v2"
        ),
        "rsp_dir": (
            r"D:\STEAM\Multimodal_prediction\PPG-RSP\Preprocessed"
            r"\RSP\2back_raw_v2"
        ),
        "target_fs": 128,
        # EEGLAB sessions (EEG.data, EEG.srate = 200 Hz, one channel labelled
        # PPG or RSP); default_fs is used only when a file has no srate.
        "default_fs": 200,
        # v4: the processing of 261007 (v3: adult_belt_as_recorded).
        "profile": "adult_fixed_band",
    },
}

DATASET_ORDER = ("capnobase", "bidmc", "steam2")
# v4: every subject is trained and scored, as in 261007 and in the runs of the other models: nothing is removed
# when the data are read (v3: BIDMC 27 and CapnoBase 0115 removed).
EXCLUDED_SUBJECTS = {"capnobase": (), "bidmc": (), "steam2": ()}
# v4: the MAE issue subjects of the comparisons, left out only of the summary rows reported without them.
REPORT_EXCLUDED_SUBJECTS = {
    "capnobase": ("0115",),
    "bidmc": ("27",),
    "steam2": ("12_YJJ", "22_LMS", "26_CKK"),
}
# Datasets and window conditions run when none are given on the command line.
# Every dataset (261013: BIDMC and STEAM2 only, CapnoBase kept its 261007 results).
# v4: every dataset (v3: STEAM2 only).
DEFAULT_DATASETS = ("capnobase", "bidmc", "steam2")
DEFAULT_WINDOWS = ("w10s_nonoverlap",)


@dataclass(frozen=True)
class WindowSpec:
    order: int
    window_sec: float
    stride_sec: float
    name: str
    label: str


WINDOW_SPECS = (
    WindowSpec(1, 10.0, 10.0, "w10s_nonoverlap", "10 s / 0% overlap"),
)

# Model input: resampled PPG time series, min-max [0, 1] per window (no filter).
PPG_INPUT = "raw"

# v16 input/output and training constants.
TARGET_FS = 64  # model and analysis sampling rate (Hz)
EVAL_WINDOW_SEC = 60.0
EVAL_STRIDE_SEC = 60.0
BATCH_SIZE = 48
# Maximum epochs of the final model (model A: 120).
DEFAULT_EPOCHS = 240
MIN_EPOCHS = 20
PATIENCE = 25
LEARNING_RATE = 2e-4
# Weight decay of 261007 (all parameters; with AdamW the decay per step is
# learning rate x weight decay = 1e-8, i.e. no regularization).
WEIGHT_DECAY_261007 = 5e-5
# Candidates of 261013, applied to the convolution weights only (AdamW,
# decoupled): per-step decay 2e-6, 2e-5 and 2e-4 at the starting learning
# rate. In 261013 member m0 was trained with each candidate in every fold.
WEIGHT_DECAY_CANDIDATES = (1e-2, 1e-1, 1.0)
# v4: the weight decay of 261007 on every parameter, one model per fold (v3: 0.1 on the convolution weights).
FIXED_WEIGHT_DECAY = WEIGHT_DECAY_261007
# Revised version: the version of the results in PROJECT_ROOT (code_version.json); results of another version are
# moved aside before training (fresh training).
CODE_VERSION = ("261226_RRWaveNet_revised_ICML_fv_v4, training of 261007 m0 (every subject, temporal validation, "
                "weight decay 5e-5, processing and CapnoBase label target of 261007), no ensemble, scoring "
                "without breath labels (RRest minutes, FFT rates), stored 261007 m0 reused (2026-12-28)")
# The one model of a fold (m0; its seed is that of 261013's m0).
SELECTION_MEMBER = 0
LOSS_WEIGHTS = (0.45, 0.45, 0.10)
# v4 (261007): share of the kept windows of every training subject (its last part) used for validation.
VAL_WINDOW_RATIO = 0.20
# Inference on the held-out subject: its 10 s windows without overlap (0%),
# as in 261007. Recorded in every summary; results of an earlier version that
# combined overlapping test windows ("sliding_50pct_hann") are not reused.
INFERENCE_PROTOCOL = "stored_windows"


# Breath detection and reference quality (RRest / Charlton et al. 2016).
RESP_BAND_HZ = (0.1, 0.5)
RR_BAND_BPM = (6.0, 30.0)  # RR representable in the 0.1-0.5 Hz analysis band
CTO_PEAK_FRACTION = 0.2  # count-orig: peaks above 0.2 x Q3 of all peak values
CTO_PEAK_QUANTILE = 0.75
FFT_MIN_POINTS = 16384
REF_QC_WINDOW_SEC = 32.0  # RRest window length
REF_QC_HOP_SEC = 8.0
REF_AGREEMENT_BPM = 2.0  # RRest: count-orig RR and FFT RR within 2 bpm
# Share of the breathing time that must lie in clean cycles (exactly one
# sub-zero trough between consecutive breaths). A cycle with more troughs
# skipped a breath below the count-orig threshold, so the count and the RR
# disagree and the reference is ambiguous.
REF_MIN_VALID_CYCLE_FRACTION = 0.75
BREATH_BLOCK_SEC = 60.0  # continuous breath detection in blocks with margins
BREATH_BLOCK_MARGIN_SEC = 10.0
EVENT_SIGMA_SEC = 0.3  # event width when a breath has no neighbour
# Event width proportional to the local breath period (0.12 x period).
EVENT_SIGMA_PERIOD_FRACTION = 0.12
EVENT_SIGMA_LIMITS_SEC = (0.15, 0.5)
# Count loss: heatmap counted above this background level.
EVENT_COUNT_THRESHOLD = 0.1
# v16 jitter of training windows: random shift up to 0.094 s (12 samples
# at 128 Hz), gain 0.95-1.05 and small noise.
SHIFT_AUG_SEC = 0.094
# conv1x1: 1x1 stem fusion + GroupNorm; none: ablation, the concatenated
# stem branches feed the encoder.
STEM_FUSION_MODES = ("conv1x1", "none")

# PPG-only quality rules. These are applied to each candidate input window.
PPG_SQI_THRESHOLD = 0.86
PPG_HR_MIN_BPM = 40.0
PPG_HR_MAX_BPM = 180.0
PPG_MAX_GAP_SEC = 3.0
PPG_MAX_INTERVAL_RATIO = 2.2
PPG_MIN_PULSES = 5
PPG_PULSE_BAND = (0.5, 5.0)
PPG_MIN_PEAK_DISTANCE_SEC = 60.0 / PPG_HR_MAX_BPM
TECHNICAL_MIN_FINITE_RATIO = 0.50
TECHNICAL_MAX_FLAT_FRACTION = 0.995
TECHNICAL_MAX_SATURATION_FRACTION = 0.80

# Dataset analysis profiles. BIDMC and STEAM2 (adults, impedance or belt
# reference) keep the v16 processing. CapnoBase differs in three documented
# ways: RR spans 5-48 bpm (median 11.7; 29 children), the reference is a
# sidestream capnogram (trapezoid waveform, 1-3 s transport delay), and
# infant heart rates can exceed 180 bpm.
ANALYSIS_PROFILES = {
    "adult_fixed_band": {
        "description": "v16 processing: fixed 0.1-0.5 Hz, sign alignment",
        "band_hz": RESP_BAND_HZ,
        "adaptive_upper": False,
        "rr_band_bpm": RR_BAND_BPM,
        "min_breath_interval_sec": 1.5,
        "ppg_hr_range_bpm": (PPG_HR_MIN_BPM, PPG_HR_MAX_BPM),
        "ppg_spectral_beat_distance": False,
        "max_target_lag_sec": 0.0,  # no lag search: v16 zero-lag sign alignment
        "fixed_target_polarity": False,
        "target_polarity": "zero_lag_sign",
        "fft_subharmonic_check": False,
        "resampler": "fft",
    },
    # STEAM2 belt: as adult_fixed_band, but the reference keeps the polarity it
    # was recorded with (one belt type for every subject). The v16 zero-lag
    # sign rule picks the sign from the correlation of the PPG and the belt in
    # the respiratory band at zero lag, which is near zero for the belt (the
    # PPG respiratory modulation is a variable fraction of a cycle off the
    # chest movement), so it flips the target at random between sessions.
    "adult_belt_as_recorded": {
        "description": "v16 processing: fixed 0.1-0.5 Hz, reference polarity as recorded",
        "band_hz": RESP_BAND_HZ,
        "adaptive_upper": False,
        "rr_band_bpm": RR_BAND_BPM,
        "min_breath_interval_sec": 1.5,
        "ppg_hr_range_bpm": (PPG_HR_MIN_BPM, PPG_HR_MAX_BPM),
        "ppg_spectral_beat_distance": False,
        "max_target_lag_sec": 0.0,  # no lag search
        "fixed_target_polarity": True,
        "target_polarity": "as_recorded",
        "fft_subharmonic_check": False,
        "resampler": "fft",
    },
    # Revised version: capnography_wide_rr (below) is the processing of every dataset (CapnoBase, BIDMC, STEAM2).
    "capnography_wide_rr": {
        "description": (
            "0.05 Hz to clip(0.5 x PPG heart rate, 0.5, 1.0) Hz, capnogram "
            "delay alignment with fixed polarity, 40-220 bpm PPG beats"
        ),
        # Lower edge 0.05 Hz keeps 5 bpm breathing; the upper edge follows
        # the PPG heart rate (an octave below it, so the cardiac component
        # stays strongly attenuated) up to 1.0 Hz = 60 bpm.
        "band_hz": (0.05, 1.0),
        "adaptive_upper": True,
        "rr_band_bpm": (3.0, 60.0),
        "min_breath_interval_sec": 0.8,  # up to 75 bpm
        "ppg_hr_range_bpm": (40.0, 220.0),
        "ppg_spectral_beat_distance": True,
        # Lag search window: at least 3 s (sidestream transport delay) and at
        # least half a breath period, because the PPG follows breathing
        # mechanics while CO2 follows gas exchange (about a quarter cycle
        # later), and positive-pressure ventilation inverts the PPG
        # modulation. Polarity is fixed: high CO2 is expiration.
        "max_target_lag_sec": 3.0,
        "fixed_target_polarity": True,
        # Waveform target when expert breath labels exist: "phase" is a
        # respiratory-phase waveform built from the labels (see
        # label_phase_waveform); "co2" is the band-passed capnogram.
        "capnography_target": "phase",
        "fft_subharmonic_check": True,  # trapezoid capnogram harmonics
        "resampler": "poly",
    },
}
MAX_TARGET_LAG_SEC = 15.0  # upper bound of the lag window (half of 4 bpm)
ADAPTIVE_UPPER_HR_FRACTION = 0.5
ADAPTIVE_UPPER_LIMITS_HZ = (0.5, 1.0)
# FFT RR: a spectral peak at f/2 or f/3 with at least this share of the main
# peak's power is taken as the fundamental (trapezoid capnograms have strong
# harmonics, so the largest peak can be the 2nd harmonic at slow rates).
FFT_SUBHARMONIC_POWER_RATIO = 0.3

# Network of the final model (260928 layout). Only the sampling rate
# (TARGET_FS), the decoder dilations and the dropout differ from 260928.
MODEL_CONFIG = {
    # Stem kernels 32 / 64 / 128 samples = 0.5 / 1 / 2 s at 64 Hz, 8 filters each.
    "stem_kernel_sizes": (32, 64, 128),
    "stem_base_channels": 8,
    "hidden_channels": 24,
    "encoder_kernel_size": 15,
    # Encoder receptive field 6.58 s.
    "encoder_dilations": (1, 2, 4, 8),
    "dropout": 0.10,
    "decoder_mid_channels": (16, 8),
    "decoder_kernel_sizes": (7, 5),
    # Decoder receptive field 2.64 s.
    "decoder_dilations": (12, 24),
    "decoder_heads": ("waveform_tanh",),
}
# Post-fusion representation diagnostics written per member.
FEATURE_METRICS = (
    "Feature_OffDiag_SignedMean",
    "Feature_OffDiag_AbsMean",
    "Feature_EffectiveRank",
    "Feature_EffectiveRank_Normalized",
    "Feature_ParticipationRatio",
)


@dataclass(frozen=True)
class ModelOptions:
    stem_fusion: str = "conv1x1"
    dropout: float = MODEL_CONFIG["dropout"]
    decoder_dilations: Tuple[int, ...] = tuple(MODEL_CONFIG["decoder_dilations"])
    # Training setting stored with the model (not part of the network).
    weight_decay: float = FIXED_WEIGHT_DECAY

    @property
    def key(self) -> str:
        return "rrwavenet_fs{}_{}_dec{}_p{:.2f}_wd{:g}_tempval".format(
            TARGET_FS,
            "stemfusion" if self.stem_fusion == "conv1x1" else "nostemfusion",
            "-".join(str(value) for value in self.decoder_dilations),
            self.dropout,
            self.weight_decay,
        )

    @property
    def label(self) -> str:
        fusion = (
            "1x1 stem fusion + GroupNorm"
            if self.stem_fusion == "conv1x1"
            else "no stem fusion (concatenated stem into the encoder)"
        )
        dilations = "/".join(str(value) for value in self.decoder_dilations)
        return (
            f"3 stem branches x 8 filters, {fusion}, residual encoder, "
            f"decoder dilations {dilations}, dropout {self.dropout:.2f}, "
            f"weight decay {self.weight_decay:g} (every parameter), temporal validation"
        )

    def build(self) -> "DeepOnlyV16Decoder":
        return DeepOnlyV16Decoder(
            stem_fusion=self.stem_fusion,
            dropout=self.dropout,
            decoder_dilations=self.decoder_dilations,
        )


@dataclass(frozen=True)
class Variant:
    """The full model trained with one weight decay candidate."""

    name: str
    label: str
    options: ModelOptions
    epochs: int


def variant_name(weight_decay: float) -> str:
    return "full_wd{:g}".format(weight_decay)


def build_variants(candidates: Sequence[float] = WEIGHT_DECAY_CANDIDATES) -> Dict[str, Variant]:
    return {
        variant_name(wd): Variant(
            variant_name(wd),
            "Full model, weight decay {:g}".format(wd),
            ModelOptions(weight_decay=float(wd)),
            DEFAULT_EPOCHS,
        )
        for wd in candidates
    }


VARIANTS = build_variants()


# ---------------------------------------------------------------------------
# Small utilities and signal preprocessing
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def stable_seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def is_report_excluded(dataset_key: str, subject: object) -> bool:
    """v4: a MAE issue subject (REPORT_EXCLUDED_SUBJECTS): trained and scored as any other, left out only of
    the summary rows reported without them."""
    wanted = str(subject).strip().lower()
    return any(wanted == str(name).strip().lower() for name in REPORT_EXCLUDED_SUBJECTS.get(dataset_key, ()))


def is_excluded(dataset_key: str, subject: object) -> bool:
    """Revised version: whether the subject is one of the removed subjects of the dataset."""
    name = str(subject).strip().lower()
    return any(name == str(item).strip().lower() for item in EXCLUDED_SUBJECTS.get(dataset_key, ()))


def safe_tag(value: object) -> str:
    return "".join(
        char if char.isalnum() or char in "-_ ." else "_"
        for char in str(value)
    ).replace(" ", "_")


def sanitize_signal(signal: np.ndarray) -> Tuple[np.ndarray, int]:
    arr = np.asarray(signal, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr, 0
    finite = np.isfinite(arr)
    replaced = int((~finite).sum())
    if not finite.any():
        return np.zeros_like(arr), replaced
    if replaced:
        arr = arr.copy()
        arr[~finite] = float(np.median(arr[finite]))
    return arr, replaced


def bandpass_filter(
    signal: np.ndarray,
    fs: int,
    low: float,
    high: float,
    order: int = 3,
) -> Tuple[np.ndarray, int]:
    arr, replaced = sanitize_signal(signal)
    nyquist = 0.5 * float(fs)
    low = max(float(low), 1e-5)
    high = min(float(high), nyquist * 0.99)
    if arr.size < max(32, order * 6 + 1) or high <= low:
        return arr.astype(np.float64), replaced
    b, a = butter(order, [low / nyquist, high / nyquist], btype="band")
    try:
        filtered = filtfilt(b, a, arr)
    except ValueError:
        filtered = arr
    return np.asarray(filtered, dtype=np.float64), replaced


def maybe_resample(
    signal: np.ndarray,
    source_fs: float,
    target_fs: float,
) -> np.ndarray:
    arr, _ = sanitize_signal(signal)
    if int(round(source_fs)) == int(round(target_fs)):
        return arr.astype(np.float32)
    target_len = max(1, int(round(len(arr) * target_fs / float(source_fs))))
    return resample(arr, target_len).astype(np.float32)


def maybe_resample_with_mask(
    signal: np.ndarray,
    source_fs: float,
    target_fs: float,
    method: str = "fft",
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a signal and retain a finite-sample validity mask.

    "fft" is the v16 resampler. "poly" (anti-aliased polyphase) is used for
    CapnoBase: FFT resampling treats the 8 min record as periodic and rings
    at the sharp edges of the capnogram.
    """
    raw = np.asarray(signal, dtype=np.float64).reshape(-1)
    finite = np.isfinite(raw).astype(np.float64)
    clean, _ = sanitize_signal(raw)
    if int(round(source_fs)) == int(round(target_fs)):
        return clean.astype(np.float32), finite >= 0.5
    if method == "poly":
        source, target = int(round(source_fs)), int(round(target_fs))
        divisor = math.gcd(source, target)
        up, down = target // divisor, source // divisor
        signal_out = resample_poly(clean, up, down).astype(np.float32)
        mask_out = resample_poly(finite, up, down) >= 0.5
        return signal_out, mask_out
    target_len = max(1, int(round(len(clean) * target_fs / float(source_fs))))
    signal_out = resample(clean, target_len).astype(np.float32)
    mask_out = resample(finite, target_len) >= 0.5
    return signal_out, mask_out


def resample_signal_poly(
    signal: np.ndarray,
    source_fs: float,
    target_fs: float,
) -> np.ndarray:
    arr, _ = sanitize_signal(signal)
    source_fs = int(round(float(source_fs)))
    target_fs = int(round(float(target_fs)))
    if source_fs == target_fs:
        return arr.astype(np.float32)
    divisor = math.gcd(source_fs, target_fs)
    return resample_poly(
        arr,
        target_fs // divisor,
        source_fs // divisor,
    ).astype(np.float32)


def align_target_orientation(
    ppg_low: np.ndarray,
    rsp_low: np.ndarray,
) -> np.ndarray:
    """Preserve v16 target orientation without using it for quality selection."""
    x, _ = sanitize_signal(ppg_low)
    y, _ = sanitize_signal(rsp_low)
    length = min(len(x), len(y))
    x = x[:length]
    y = y[:length]
    if length >= 2:
        x_centered = x - float(np.mean(x))
        y_centered = y - float(np.mean(y))
        if float(np.mean(x_centered * y_centered)) < 0.0:
            y = -y
    return y.astype(np.float32)


def sos_bandpass(
    signal: np.ndarray,
    fs: int,
    low: float,
    high: float,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass in second-order sections.

    Used for the wide capnography band: at 0.05 Hz and 128 Hz the transfer
    function form of the v16 filter is numerically fragile.
    """
    arr, _ = sanitize_signal(signal)
    nyquist = 0.5 * float(fs)
    high = min(float(high), nyquist * 0.99)
    if arr.size < max(32, order * 6 + 1) or high <= low:
        return arr.astype(np.float64)
    sos = butter(order, [low / nyquist, high / nyquist], btype="band", output="sos")
    try:
        return np.asarray(sosfiltfilt(sos, arr), dtype=np.float64)
    except ValueError:
        return arr.astype(np.float64)


def estimate_ppg_heart_rate_hz(
    ppg_signal: np.ndarray,
    fs: int,
    hr_range_bpm: Tuple[float, float],
) -> float:
    """Spectral heart rate of the PPG pulse band (Welch, 16 s segments)."""
    pulse, _ = bandpass_filter(ppg_signal, fs, PPG_PULSE_BAND[0], PPG_PULSE_BAND[1])
    if len(pulse) < 4 * fs or float(np.std(pulse)) < 1e-8:
        return np.nan
    freqs, power = welch(pulse, fs=fs, nperseg=min(len(pulse), int(16 * fs)))
    band = (freqs >= hr_range_bpm[0] / 60.0) & (freqs <= hr_range_bpm[1] / 60.0)
    if not band.any():
        return np.nan
    return float(freqs[band][np.argmax(power[band])])


def profile_name(profile: dict) -> str:
    for name, candidate in ANALYSIS_PROFILES.items():
        if candidate is profile:
            return name
    return "custom"


def resolve_respiratory_band(profile: dict, hr_hz: float) -> Tuple[float, float]:
    """Analysis band of one segment, from the profile and the PPG heart rate."""
    low, high = profile["band_hz"]
    if profile["adaptive_upper"]:
        if np.isfinite(hr_hz):
            high = float(
                np.clip(ADAPTIVE_UPPER_HR_FRACTION * hr_hz, *ADAPTIVE_UPPER_LIMITS_HZ)
            )
        else:
            high = ADAPTIVE_UPPER_LIMITS_HZ[0]
    return float(low), float(high)


def respiratory_filter(
    signal: np.ndarray,
    fs: int,
    band: Tuple[float, float],
    profile: dict,
) -> np.ndarray:
    """Respiratory band-pass: the v16 filter for the adult profile, SOS otherwise."""
    if not profile["adaptive_upper"] and tuple(band) == tuple(RESP_BAND_HZ):
        return bandpass_filter(signal, fs, band[0], band[1])[0]
    return sos_bandpass(signal, fs, band[0], band[1])


def label_phase_waveform(labels: np.ndarray, length: int) -> np.ndarray:
    """Respiratory-phase waveform from expert breath onsets.

    The phase rises linearly from 0 to 1 between consecutive labels (and is
    extrapolated with the first and last interval), and the waveform is
    sin(2 pi phase), so every labelled breath is one cycle whose upward zero
    crossing is exactly the label. RR needs only breath timing; the rest of
    a capnogram (trapezoid shape, inspiratory/expiratory split, EtCO2 level)
    varies between subjects and cannot be inferred from the PPG, so this
    target keeps the timing and drops what the model cannot predict.
    """
    labels = np.unique(np.asarray(labels, dtype=np.float64))
    samples = np.arange(length, dtype=np.float64)
    intervals = np.diff(labels)
    index = np.clip(np.searchsorted(labels, samples, side="right") - 1, 0, len(labels) - 2)
    phase = (samples - labels[index]) / intervals[index]
    return np.sin(2.0 * np.pi * phase).astype(np.float32)


def shift_signal(signal: np.ndarray, lag: int, fill=None) -> np.ndarray:
    """Return z with z[t] = signal[t + lag]; edges padded with `fill` or edge values."""
    arr = np.asarray(signal)
    if lag == 0 or len(arr) == 0:
        return arr.copy()
    if lag > 0:
        pad = np.full(lag, arr[-1] if fill is None else fill, dtype=arr.dtype)
        return np.concatenate([arr[lag:], pad])
    pad = np.full(-lag, arr[0] if fill is None else fill, dtype=arr.dtype)
    return np.concatenate([pad, arr[:lag]])


def align_target_lag_and_sign(
    ppg_low: np.ndarray,
    rsp_low: np.ndarray,
    fs: int,
    max_lag_sec: float,
    allow_sign_flip: bool = True,
) -> Tuple[np.ndarray, int, float, float]:
    """Delay-align the reference to the PPG respiratory component.

    The PPG modulation follows breathing mechanics; a capnogram follows gas
    exchange, about a quarter cycle later, plus the sidestream transport
    delay (1-3 s), and positive-pressure ventilation inverts the PPG
    modulation. The zero-lag correlation that v16 used to pick the sign
    therefore changes sign with each subject's RR, delay and ventilation
    mode. The lag within +-max_lag_sec with the best correlation is removed.

    With allow_sign_flip=False (capnography) only positive correlation is
    accepted: a capnogram has a physical polarity (high CO2 = expiration),
    and flipping it would also move the breath-onset targets by about half
    a cycle relative to the PPG for some subjects but not others. A window
    of at least half a breath period lets the lag alone reach every phase.
    Breath counts do not depend on this shift.

    Returns (aligned reference, lag in samples, sign, correlation); a positive
    lag means the reference lagged the PPG.
    """
    x, _ = sanitize_signal(ppg_low)
    y, _ = sanitize_signal(rsp_low)
    length = min(len(x), len(y))
    x = x[:length] - float(np.mean(x[:length]))
    y = y[:length] - float(np.mean(y[:length]))
    scale = float(np.std(x) * np.std(y))
    if length < 2 or scale < 1e-12:
        return y.astype(np.float32), 0, 1.0, np.nan
    full = correlate(y, x, mode="full", method="fft")
    lags = np.arange(-(length - 1), length)
    window = np.abs(lags) <= int(round(max_lag_sec * fs))
    values = full[window] / ((length - np.abs(lags[window])) * scale)
    best = int(np.argmax(np.abs(values) if allow_sign_flip else values))
    lag = int(lags[window][best])
    corr = float(values[best])
    sign = 1.0 if corr >= 0 or not allow_sign_flip else -1.0
    return (sign * shift_signal(y, lag)).astype(np.float32), lag, sign, corr


def instance_minmax_normalize(
    data: np.ndarray,
    feature_range: Tuple[float, float],
) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    min_value = np.min(arr, axis=-1, keepdims=True)
    max_value = np.max(arr, axis=-1, keepdims=True)
    denominator = max_value - min_value
    denominator[denominator < 1e-8] = 1.0
    scaled = (arr - min_value) / denominator
    lower, upper = feature_range
    return (scaled * (upper - lower) + lower).astype(np.float32)


def extract_window_starts(
    signal_length: int,
    fs: int,
    window_sec: float,
    stride_sec: float,
) -> np.ndarray:
    window_len = int(round(window_sec * fs))
    stride_len = int(round(stride_sec * fs))
    if signal_length < window_len:
        return np.empty(0, dtype=np.int64)
    return np.arange(
        0,
        signal_length - window_len + 1,
        stride_len,
        dtype=np.int64,
    )


# ---------------------------------------------------------------------------
# Window-independent PPG and RSP quality maps
# ---------------------------------------------------------------------------

PPG_QC_UNIT_SEC = 10.0
PPG_USABLE_SQI_THRESHOLD = 0.50
MIN_USABLE_PROPORTION = 0.50


def finite_ratio(signal: np.ndarray) -> float:
    arr = np.asarray(signal).reshape(-1)
    return float(np.isfinite(arr).mean()) if arr.size else 0.0


def flat_fraction(signal: np.ndarray) -> float:
    arr, _ = sanitize_signal(signal)
    if len(arr) < 2:
        return 1.0
    robust_range = float(np.percentile(arr, 95) - np.percentile(arr, 5))
    tolerance = max(1e-12, robust_range * 1e-4)
    return float(np.mean(np.abs(np.diff(arr)) <= tolerance))


def saturation_fraction(signal: np.ndarray) -> float:
    arr, _ = sanitize_signal(signal)
    if len(arr) < 2:
        return 1.0
    low = float(np.min(arr))
    high = float(np.max(arr))
    span = max(1e-12, high - low)
    tolerance = span * 1e-6
    saturated = (np.abs(arr - low) <= tolerance) | (
        np.abs(arr - high) <= tolerance
    )
    return float(np.mean(saturated))


def pulse_template_diagnostics(
    ppg_signal: np.ndarray,
    structural_mask: np.ndarray,
    fs: int,
    hr_range_bpm: Tuple[float, float] = (PPG_HR_MIN_BPM, PPG_HR_MAX_BPM),
    min_peak_distance_sec: float = PPG_MIN_PEAK_DISTANCE_SEC,
) -> Tuple[np.ndarray, dict]:
    """Build a continuous beat-quality map from the full PPG segment.

    The defaults are the v16 adult rules. The capnography profile passes a
    40-220 bpm range and a beat spacing derived from the PPG's own spectral
    heart rate, because infants can exceed 180 bpm.
    """
    clean, _ = sanitize_signal(ppg_signal)
    pulse_band, _ = bandpass_filter(
        clean,
        fs,
        PPG_PULSE_BAND[0],
        PPG_PULSE_BAND[1],
    )
    spread = float(np.std(pulse_band))
    quality_map = np.zeros(len(clean), dtype=np.int8)
    if spread < 1e-8:
        return quality_map, {
            "PPG_SQI": np.nan,
            "PPG_Pulse_Count": 0,
            "PPG_Usable_Pulse_Count": 0,
            "PPG_High_Pulse_Count": 0,
            "PPG_Max_Pulse_Gap_Sec": np.nan,
            "PPG_Interval_Ratio": np.nan,
        }
    distance = max(1, int(round(min_peak_distance_sec * fs)))
    peaks, _ = find_peaks(
        pulse_band,
        distance=distance,
        prominence=max(1e-8, 0.10 * spread),
    )
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 2:
        return quality_map, {
            "PPG_SQI": np.nan,
            "PPG_Pulse_Count": int(len(peaks)),
            "PPG_Usable_Pulse_Count": 0,
            "PPG_High_Pulse_Count": 0,
            "PPG_Max_Pulse_Gap_Sec": np.nan,
            "PPG_Interval_Ratio": np.nan,
        }
    intervals = np.diff(peaks).astype(float) / float(fs)
    median_interval = float(np.median(intervals))
    heart_rate = 60.0 / max(1e-8, median_interval)
    max_gap = float(np.max(intervals))
    interval_ratio = float(np.max(intervals) / max(1e-8, np.min(intervals)))

    pulses = []
    for left, right in zip(peaks[:-1], peaks[1:]):
        if right - left < 2:
            continue
        source_x = np.linspace(0.0, 1.0, right - left, endpoint=False)
        target_x = np.linspace(0.0, 1.0, 64, endpoint=False)
        pulse = np.interp(target_x, source_x, pulse_band[left:right])
        pulse = pulse - float(np.mean(pulse))
        pulse_std = float(np.std(pulse))
        if pulse_std >= 1e-8:
            pulses.append(pulse / pulse_std)

    correlations = []
    if len(pulses) >= max(2, PPG_MIN_PULSES - 1):
        matrix = np.stack(pulses, axis=0)
        template = np.mean(matrix, axis=0)
        template_norm = np.linalg.norm(template)
        if template_norm >= 1e-8:
            for pulse in matrix:
                denominator = template_norm * np.linalg.norm(pulse)
                if denominator >= 1e-8:
                    correlations.append(float(np.dot(template, pulse) / denominator))

    correlations = np.asarray(correlations, dtype=float)
    sqi = float(np.mean(correlations)) if len(correlations) else np.nan
    interval_ok = (
        (60.0 / np.maximum(intervals, 1e-8) >= hr_range_bpm[0])
        & (60.0 / np.maximum(intervals, 1e-8) <= hr_range_bpm[1])
        & (intervals <= PPG_MAX_GAP_SEC)
        & (intervals / max(1e-8, median_interval) <= PPG_MAX_INTERVAL_RATIO)
        & (median_interval / np.maximum(intervals, 1e-8) <= PPG_MAX_INTERVAL_RATIO)
    )
    pulse_quality = np.zeros(len(intervals), dtype=np.int8)
    for index in range(len(intervals)):
        corr = correlations[index] if index < len(correlations) else np.nan
        if not interval_ok[index] or not np.isfinite(corr):
            pulse_quality[index] = 0
        elif corr >= PPG_SQI_THRESHOLD:
            pulse_quality[index] = 2
        elif corr >= PPG_USABLE_SQI_THRESHOLD:
            pulse_quality[index] = 1

    for index, (left, right) in enumerate(zip(peaks[:-1], peaks[1:])):
        if pulse_quality[index] > 0:
            quality_map[left:right] = pulse_quality[index]
    quality_map[~np.asarray(structural_mask, dtype=bool)] = 0
    return quality_map, {
        "PPG_SQI": sqi,
        "PPG_Pulse_Count": int(len(peaks)),
        "PPG_Usable_Pulse_Count": int((pulse_quality > 0).sum()),
        "PPG_High_Pulse_Count": int((pulse_quality == 2).sum()),
        "PPG_Max_Pulse_Gap_Sec": max_gap,
        "PPG_Interval_Ratio": interval_ratio,
        "PPG_Median_HR_BPM": heart_rate,
    }


def build_structural_map(
    signal: np.ndarray,
    finite_mask: np.ndarray,
    fs: int,
    unit_sec: float,
) -> np.ndarray:
    clean, _ = sanitize_signal(signal)
    valid = np.asarray(finite_mask, dtype=bool).copy()
    unit_len = max(1, int(round(unit_sec * fs)))
    for start in range(0, len(clean), unit_len):
        end = min(len(clean), start + unit_len)
        block = clean[start:end]
        block_valid = valid[start:end]
        robust_range = (
            float(np.percentile(block, 95) - np.percentile(block, 5))
            if len(block)
            else 0.0
        )
        invalid = bool(
            block_valid.mean() < TECHNICAL_MIN_FINITE_RATIO
            or len(block) < 2
            or float(np.std(block)) < 1e-8
            or robust_range < 1e-8
            or flat_fraction(block) > TECHNICAL_MAX_FLAT_FRACTION
            or saturation_fraction(block) > TECHNICAL_MAX_SATURATION_FRACTION
        )
        if invalid:
            valid[start:end] = False
    return valid


def build_ppg_quality_map(
    ppg_signal: np.ndarray,
    ppg_finite_mask: np.ndarray,
    fs: int,
    hr_range_bpm: Tuple[float, float] = (PPG_HR_MIN_BPM, PPG_HR_MAX_BPM),
    min_peak_distance_sec: float = PPG_MIN_PEAK_DISTANCE_SEC,
) -> Tuple[np.ndarray, dict]:
    structural = build_structural_map(
        ppg_signal,
        ppg_finite_mask,
        fs,
        PPG_QC_UNIT_SEC,
    )
    quality_map, diagnostics = pulse_template_diagnostics(
        ppg_signal,
        structural,
        fs,
        hr_range_bpm,
        min_peak_distance_sec,
    )
    diagnostics.update(
        {
            "PPG_Structural_Valid_Fraction": float(structural.mean())
            if len(structural)
            else 0.0,
            "PPG_Usable_Sample_Fraction": float(
                (quality_map > 0).mean()
            )
            if len(quality_map)
            else 0.0,
            "PPG_High_Sample_Fraction": float(
                (quality_map == 2).mean()
            )
            if len(quality_map)
            else 0.0,
        }
    )
    return quality_map, diagnostics


def build_rsp_quality_map(
    rsp_signal: np.ndarray,
    rsp_finite_mask: np.ndarray,
    fs: int,
) -> Tuple[np.ndarray, dict]:
    quality_map = build_structural_map(
        rsp_signal,
        rsp_finite_mask,
        fs,
        PPG_QC_UNIT_SEC,
    )
    return quality_map.astype(np.int8), {
        "RSP_Structural_Valid_Fraction": float(quality_map.mean())
        if len(quality_map)
        else 0.0,
    }


# ---------------------------------------------------------------------------
# Breath detection, reference quality and breath-event targets
# ---------------------------------------------------------------------------

def _local_extrema(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Strict local maxima and minima, as in RRest ref_cto."""
    slope = np.diff(x)
    peaks = np.flatnonzero((slope[:-1] > 0) & (slope[1:] < 0)) + 1
    troughs = np.flatnonzero((slope[:-1] < 0) & (slope[1:] > 0)) + 1
    return peaks, troughs


def _count_between(events: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """Number of events strictly between consecutive marks."""
    return np.searchsorted(events, marks[1:]) - np.searchsorted(
        events, marks[:-1], side="right"
    )


def count_orig_breaths(
    signal: np.ndarray,
    fs: int,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Count-orig breath detection on one analysis window.

    Follows RRest ref_cto (Schaefer and Kratky 2008): after z-scoring, peaks
    above 0.2 x the 75th percentile of all peak values are candidate breath
    apexes, and consecutive apexes without a dip below zero between them are
    one breath (the higher apex is kept), so a hump is never a breath.

    Two changes make it valid for capnograms as well as impedance signals:
    * a cycle is clean when the signal crosses zero upwards exactly once
      between consecutive apexes (RRest asks for exactly one sub-zero
      trough, which rejects every cycle of a flat-bottomed capnogram whose
      band-passed trough is W-shaped);
    * each breath is timed at its upward zero crossing (onset) rather than
      its apex. On long capnogram plateaus the band-passed apex jumps between
      the start and the end of the plateau, which moves breaths across minute
      edges; the onset is the point RRest uses for CapnoBase (co2_zex) and
      corresponds to the expert "start of expiration" labels.

    Returns (apex indices, onset indices with -1 where the onset lies before
    the window, cycle-based RR from clean cycles, share of the breathing time
    in clean cycles).
    """
    x, _ = sanitize_signal(signal)
    empty = np.empty(0, dtype=np.int64)
    spread = float(np.std(x)) if len(x) else 0.0
    if len(x) < 3 or spread < 1e-8:
        return empty, empty, np.nan, np.nan
    z = (x - float(np.mean(x))) / spread
    peaks, troughs = _local_extrema(z)
    if len(peaks) == 0:
        return empty, empty, np.nan, np.nan
    threshold = CTO_PEAK_FRACTION * float(np.quantile(z[peaks], CTO_PEAK_QUANTILE))
    rel_peaks = peaks[z[peaks] > threshold]
    rel_troughs = troughs[z[troughs] < 0.0]
    if len(rel_peaks) == 0:
        return empty, empty, np.nan, np.nan
    apexes = [int(rel_peaks[0])]
    for peak, n_troughs in zip(rel_peaks[1:], _count_between(rel_troughs, rel_peaks)):
        if n_troughs >= 1:
            apexes.append(int(peak))
        elif z[peak] > z[apexes[-1]]:
            apexes[-1] = int(peak)
    apexes = np.asarray(apexes, dtype=np.int64)
    upward = np.flatnonzero((z[:-1] < 0.0) & (z[1:] >= 0.0)) + 1
    previous = np.concatenate([[-1], apexes[:-1]])
    onsets = np.full(len(apexes), -1, dtype=np.int64)
    for index, (apex, before) in enumerate(zip(apexes, previous)):
        candidates = upward[(upward > before) & (upward <= apex)]
        if len(candidates):
            onsets[index] = int(candidates[-1])
    if len(apexes) < 2:
        return apexes, onsets, np.nan, np.nan
    clean = _count_between(upward, apexes) == 1
    cycles = np.diff(apexes) / float(fs)
    rr = float(60.0 / np.mean(cycles[clean])) if clean.any() else np.nan
    return apexes, onsets, rr, float(cycles[clean].sum() / cycles.sum())


def fft_rr_bpm(
    signal: np.ndarray,
    fs: int,
    rr_band_bpm: Tuple[float, float] = RR_BAND_BPM,
    subharmonic_check: bool = False,
) -> float:
    """Spectral-peak RR (RRest ref_fft: detrend + Hamming) within the RR band.

    With subharmonic_check, a peak at f/2 or f/3 holding at least 30% of the
    main peak's power is taken as the fundamental: a trapezoid capnogram at
    slow rates puts more power in its 2nd harmonic than in its fundamental.
    """
    x, _ = sanitize_signal(signal)
    if len(x) < 8 or float(np.std(x)) < 1e-8:
        return np.nan
    windowed = detrend(x) * np.hamming(len(x))
    n_fft = max(FFT_MIN_POINTS, 1 << int(math.ceil(math.log2(len(x)))))
    power = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    freqs_bpm = np.fft.rfftfreq(n_fft, d=1.0 / float(fs)) * 60.0
    in_band = (freqs_bpm >= rr_band_bpm[0]) & (freqs_bpm <= rr_band_bpm[1])
    if not in_band.any():
        return np.nan
    best = int(np.flatnonzero(in_band)[np.argmax(power[in_band])])
    rr = float(freqs_bpm[best])
    if subharmonic_check:
        resolution = float(freqs_bpm[1] - freqs_bpm[0])
        for divisor in (3, 2):
            target = rr / divisor
            near = in_band & (np.abs(freqs_bpm - target) <= max(2 * resolution, 0.05 * target))
            if near.any() and power[near].max() >= FFT_SUBHARMONIC_POWER_RATIO * power[best]:
                return float(freqs_bpm[near][np.argmax(power[near])])
    return rr


def reference_agreement(
    signal: np.ndarray,
    fs: int,
    rr_band_bpm: Tuple[float, float] = RR_BAND_BPM,
    subharmonic_check: bool = False,
    label_times: Optional[np.ndarray] = None,
) -> Tuple[bool, str, float, float]:
    """Respiratory quality of one reference window (reference signal only).

    Without expert labels this is the RRest agreement rule: count-orig RR and
    FFT RR within 2 bpm. With expert labels (sample indices relative to the
    window) the waveform's count-orig RR must instead agree with the label
    RR, i.e. the band-passed target reproduces the annotated breaths. In both
    cases at least 75% of the breathing time must be in clean cycles and the
    RR must lie in the profile's RR band.

    Returns (valid, exclusion_reason, count-orig RR, comparison RR).
    """
    _, _, rr_cto, clean_time = count_orig_breaths(signal, fs)
    if label_times is not None:
        labels = np.sort(np.asarray(label_times, dtype=np.float64))
        rr_other = (
            float(60.0 * fs / np.mean(np.diff(labels))) if len(labels) >= 2 else np.nan
        )
    else:
        rr_other = fft_rr_bpm(signal, fs, rr_band_bpm, subharmonic_check)
    if not (np.isfinite(rr_cto) and np.isfinite(rr_other)):
        return False, "ref_rr_undefined", rr_cto, rr_other
    if clean_time < REF_MIN_VALID_CYCLE_FRACTION:
        return False, "ref_irregular_cycles", rr_cto, rr_other
    if abs(rr_cto - rr_other) >= REF_AGREEMENT_BPM:
        return False, "ref_disagreement", rr_cto, rr_other
    rr_mean = 0.5 * (rr_cto + rr_other)
    if not (rr_band_bpm[0] <= rr_mean <= rr_band_bpm[1]):
        return False, "ref_out_of_band", rr_cto, rr_other
    return True, "", rr_cto, rr_other


def build_reference_resp_quality_map(
    ref_filtered: np.ndarray,
    fs: int,
    rr_band_bpm: Tuple[float, float] = RR_BAND_BPM,
    subharmonic_check: bool = False,
    label_times: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict]:
    """Sample-level respiratory quality of the reference RSP.

    The quality rule is evaluated on 32 s windows every 8 s; a sample is
    usable when at least half of the windows covering it pass. Only the
    reference (and its expert labels, if any) is used, never the PPG or a
    model output.
    """
    length = len(ref_filtered)
    window = int(round(REF_QC_WINDOW_SEC * fs))
    hop = int(round(REF_QC_HOP_SEC * fs))
    votes = np.zeros(length, dtype=np.float64)
    cover = np.zeros(length, dtype=np.float64)
    reasons = {
        "ref_rr_undefined": 0,
        "ref_irregular_cycles": 0,
        "ref_disagreement": 0,
        "ref_out_of_band": 0,
    }
    passed = 0
    starts = list(range(0, length - window + 1, hop)) if length >= window else []
    if starts and starts[-1] != length - window:
        starts.append(length - window)
    for start in starts:
        window_labels = None
        if label_times is not None:
            inside = label_times[(label_times >= start) & (label_times < start + window)]
            window_labels = inside - start
        valid, reason, _, _ = reference_agreement(
            ref_filtered[start : start + window],
            fs,
            rr_band_bpm,
            subharmonic_check,
            window_labels,
        )
        cover[start : start + window] += 1.0
        if valid:
            votes[start : start + window] += 1.0
            passed += 1
        else:
            reasons[reason] += 1
    quality = (cover > 0) & (votes >= 0.5 * cover)
    diagnostics = {
        "RSP_Resp_QC_Windows": int(len(starts)),
        "RSP_Resp_QC_Pass_Windows": int(passed),
        "RSP_Resp_Quality_Fraction": float(quality.mean()) if length else 0.0,
        **{f"RSP_Resp_QC_{key}": int(value) for key, value in reasons.items()},
    }
    return quality, diagnostics


def detect_breaths_continuous(filtered: np.ndarray, fs: int) -> np.ndarray:
    """Breath onsets of a continuous filtered signal.

    Count-orig runs on 60 s blocks with 10 s of context on each side, so the
    thresholds stay local when breathing depth drifts; a breath belongs to
    the block that contains its onset (upward zero crossing). Detections
    closer than 0.5 s are merged as block-edge duplicates.
    """
    length = len(filtered)
    block = int(round(BREATH_BLOCK_SEC * fs))
    margin = int(round(BREATH_BLOCK_MARGIN_SEC * fs))
    found = []
    for block_start in range(0, length, block):
        block_end = min(length, block_start + block)
        low = max(0, block_start - margin)
        high = min(length, block_end + margin)
        _, onsets, _, _ = count_orig_breaths(filtered[low:high], fs)
        onsets = onsets[onsets >= 0] + low
        found.append(onsets[(onsets >= block_start) & (onsets < block_end)])
    if not found:
        return np.empty(0, dtype=np.int64)
    breaths = np.unique(np.concatenate(found)).astype(np.int64)
    if len(breaths) > 1:
        keep = np.concatenate([[True], np.diff(breaths) >= int(round(0.5 * fs))])
        breaths = breaths[keep]
    return breaths


def _thresholded_bump_area(threshold: float) -> float:
    """Area of max(exp(-x^2/2) - threshold, 0) for unit sigma."""
    x = np.linspace(-8.0, 8.0, 160001)
    y = np.clip(np.exp(-0.5 * x * x) - threshold, 0.0, None)
    return float(np.sum(y) * (x[1] - x[0]))


COUNT_BUMP_AREA_FACTOR = _thresholded_bump_area(EVENT_COUNT_THRESHOLD)


def event_sigmas_samples(peaks: np.ndarray, fs: float) -> np.ndarray:
    """Gaussian width of every breath: a share of its local breath period.

    The period is the mean of the intervals to the neighbouring breaths;
    sigma = EVENT_SIGMA_PERIOD_FRACTION x period, limited to
    EVENT_SIGMA_LIMITS_SEC (0.15-0.5 s), so a slow breath is one broad bump
    and the bumps of fast breaths stay apart.
    """
    peaks = np.asarray(peaks, dtype=np.float64)
    if len(peaks) < 2:
        return np.full(len(peaks), EVENT_SIGMA_SEC * float(fs))
    gaps = np.diff(peaks)
    left = np.concatenate([[gaps[0]], gaps])
    right = np.concatenate([gaps, [gaps[-1]]])
    period_sec = 0.5 * (left + right) / float(fs)
    low, high = EVENT_SIGMA_LIMITS_SEC
    return np.clip(EVENT_SIGMA_PERIOD_FRACTION * period_sec, low, high) * float(fs)


def breath_event_target_and_norm(
    peaks: np.ndarray,
    start: float,
    length: int,
    fs: float,
) -> Tuple[np.ndarray, float]:
    """Breath heatmap of one window and its count normalizer.

    Peaks may be fractional sample positions (speed-augmented windows). The
    normalizer is the thresholded area of one bump with the window's mean
    width, so sum(max(heatmap - threshold, 0)) / normalizer counts breaths.
    """
    peaks = np.sort(np.asarray(peaks, dtype=np.float64))
    default_norm = COUNT_BUMP_AREA_FACTOR * EVENT_SIGMA_SEC * float(fs)
    if len(peaks) == 0:
        return np.zeros(length, dtype=np.float32), default_norm
    sigmas = event_sigmas_samples(peaks, fs)
    reach = 4.0 * sigmas
    near = (peaks + reach >= start) & (peaks - reach < start + length)
    if not np.any(near):
        return np.zeros(length, dtype=np.float32), default_norm
    samples = np.arange(length, dtype=np.float64) + float(start)
    bumps = np.exp(
        -0.5 * ((samples[None, :] - peaks[near, None]) / sigmas[near, None]) ** 2
    )
    norm = COUNT_BUMP_AREA_FACTOR * float(np.mean(sigmas[near]))
    return bumps.max(axis=0).astype(np.float32), norm


def breath_event_target(
    peaks: np.ndarray,
    start: int,
    length: int,
    fs: int,
) -> np.ndarray:
    """Breath heatmap (height 1 at every reference breath onset)."""
    return breath_event_target_and_norm(peaks, start, length, fs)[0]


def preprocess_segment(
    ppg_raw: np.ndarray,
    rsp_raw: np.ndarray,
    fs: int,
    spec: WindowSpec,
    segment_id: int,
    ppg_valid_mask: Optional[np.ndarray] = None,
    rsp_valid_mask: Optional[np.ndarray] = None,
    profile: Optional[dict] = None,
    label_samples: Optional[np.ndarray] = None,
    ppg_artifact_mask: Optional[np.ndarray] = None,
    rsp_artifact_mask: Optional[np.ndarray] = None,
) -> Optional[dict]:
    """Quality maps, fixed ground truth and kept windows of one segment.

    `profile` is the dataset analysis profile; `label_samples` are expert
    breath onsets (sample indices at `fs`) when the dataset provides them;
    the artifact masks mark expert-labelled artifacts (True = artifact).
    """
    profile = ANALYSIS_PROFILES["adult_fixed_band"] if profile is None else profile
    ppg_source = np.asarray(ppg_raw, dtype=np.float64).reshape(-1)
    ppg_raw, _ = sanitize_signal(ppg_source)
    rsp_raw_arr = np.asarray(rsp_raw, dtype=np.float64).reshape(-1)
    length = min(len(ppg_raw), len(rsp_raw_arr))
    ppg_raw = ppg_raw[:length]
    rsp_raw_arr = rsp_raw_arr[:length]
    if ppg_valid_mask is None:
        ppg_valid_mask = np.ones(length, dtype=bool)
    else:
        ppg_valid_mask = np.asarray(ppg_valid_mask, dtype=bool)[:length]
    if rsp_valid_mask is None:
        rsp_valid_mask = np.ones(length, dtype=bool)
    else:
        rsp_valid_mask = np.asarray(rsp_valid_mask, dtype=bool)[:length]
    window_len = int(round(spec.window_sec * fs))
    if length < window_len:
        return None

    def as_artifact_mask(mask: Optional[np.ndarray]) -> np.ndarray:
        out = np.zeros(length, dtype=bool)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)[:length]
            out[: len(mask)] = mask
        return out

    # Expert-labelled artifacts are unusable samples of their signal.
    ppg_artifact = as_artifact_mask(ppg_artifact_mask)
    rsp_artifact = as_artifact_mask(rsp_artifact_mask)
    ppg_valid_mask = ppg_valid_mask & ~ppg_artifact
    rsp_valid_mask = rsp_valid_mask & ~rsp_artifact

    # Analysis band: fixed for the adult profile; for the capnography profile
    # the upper edge follows the PPG heart rate (PPG only, so it is also
    # available at inference).
    ppg_hr_hz = estimate_ppg_heart_rate_hz(ppg_raw, fs, profile["ppg_hr_range_bpm"])
    band = resolve_respiratory_band(profile, ppg_hr_hz)
    ppg_low = respiratory_filter(ppg_raw, fs, band, profile)
    rsp_low = respiratory_filter(rsp_raw_arr, fs, band, profile)
    use_phase_target = bool(
        profile.get("capnography_target") == "phase"
        and label_samples is not None
        and len(label_samples) >= 3
    )
    if profile["max_target_lag_sec"] > 0:
        # Half a breath period from the expert labels (or breaths detected on
        # the unshifted reference), never below the profile minimum.
        if label_samples is not None and len(label_samples) >= 3:
            period_sec = float(np.median(np.diff(np.sort(label_samples)))) / fs
        else:
            onsets = detect_breaths_continuous(rsp_low, fs)
            period_sec = float(np.median(np.diff(onsets))) / fs if len(onsets) >= 3 else 0.0
        max_lag_sec = float(
            np.clip(0.5 * period_sec, profile["max_target_lag_sec"], MAX_TARGET_LAG_SEC)
        )
        # The waveform target (label phase waveform or capnogram) is aligned
        # to the PPG; the capnogram reference moves by the same lag.
        unaligned_target = (
            label_phase_waveform(label_samples, length) if use_phase_target else rsp_low
        )
        target_signal, lag, sign, alignment_corr = align_target_lag_and_sign(
            ppg_low,
            unaligned_target,
            fs,
            max_lag_sec,
            allow_sign_flip=not profile["fixed_target_polarity"],
        )
        rsp_low = target_signal if not use_phase_target else (
            sign * shift_signal(rsp_low, lag)
        ).astype(np.float32)
    elif profile.get("target_polarity") == "as_recorded":
        # Polarity as recorded, no lag: the zero-lag correlation is kept only
        # as a diagnostic.
        sign = 1.0
        target_signal = rsp_low
        lag = 0
        alignment_corr = safe_pcc(ppg_low, rsp_low)
    else:
        centered = (ppg_low - np.mean(ppg_low)) * (rsp_low - np.mean(rsp_low))
        sign = -1.0 if float(np.mean(centered)) < 0.0 else 1.0
        rsp_low = align_target_orientation(ppg_low, rsp_low)
        target_signal = rsp_low
        lag = 0
        alignment_corr = safe_pcc(ppg_low, rsp_low)
    beat_distance = (
        0.6 / ppg_hr_hz
        if profile["ppg_spectral_beat_distance"] and np.isfinite(ppg_hr_hz)
        else PPG_MIN_PEAK_DISTANCE_SEC
    )
    ppg_quality_map, ppg_diagnostics = build_ppg_quality_map(
        ppg_raw,
        ppg_valid_mask,
        fs,
        profile["ppg_hr_range_bpm"],
        beat_distance,
    )
    rsp_quality_map, rsp_diagnostics = build_rsp_quality_map(
        rsp_raw_arr,
        rsp_valid_mask,
        fs,
    )
    # The reference was shifted by `lag`; shift its validity maps with it.
    rsp_quality_map = shift_signal(rsp_quality_map, lag, fill=0)
    rsp_valid_mask = shift_signal(rsp_valid_mask, lag, fill=False)
    rsp_artifact = shift_signal(rsp_artifact, lag, fill=False)

    # Fixed ground truth: expert breath labels when available (shifted with
    # the reference), otherwise breaths detected once on the continuous
    # reference. Its respiratory quality (reference and labels only) decides
    # which windows may be used for training and validation.
    detected_breaths = detect_breaths_continuous(rsp_low, fs)
    labels = None
    if label_samples is not None and len(label_samples) >= 2:
        labels = np.round(np.asarray(label_samples, dtype=np.float64)).astype(np.int64) - lag
        labels = np.unique(labels[(labels >= 0) & (labels < length)])
    label_based = labels is not None and len(labels) >= 2
    reference_breaths = labels if label_based else detected_breaths
    resp_quality_map, resp_diagnostics = build_reference_resp_quality_map(
        rsp_low,
        fs,
        profile["rr_band_bpm"],
        profile["fft_subharmonic_check"],
        reference_breaths if label_based else None,
    )
    reference_structural = rsp_quality_map > 0
    segment_diagnostics = {
        "Segment_ID": int(segment_id),
        "Profile": profile_name(profile),
        "Resp_Band_Low_Hz": band[0],
        "Resp_Band_High_Hz": band[1],
        "PPG_HR_BPM_Spectral": float(60.0 * ppg_hr_hz) if np.isfinite(ppg_hr_hz) else np.nan,
        "Target_Lag_Sec": float(lag / float(fs)),
        "Target_Sign": float(sign),
        "Target_Alignment_Corr": float(alignment_corr),
        "Expert_Labels_Used": bool(label_based),
        "Waveform_Target": "label_phase" if use_phase_target else "reference_signal",
        "GT_Breaths": int(len(reference_breaths)),
        "Detected_Breaths": int(len(detected_breaths)),
        "PPG_Artifact_Label_Sec": float(ppg_artifact.sum() / float(fs)),
        "RSP_Artifact_Label_Sec": float(rsp_artifact.sum() / float(fs)),
    }
    train_quality_map = resp_quality_map & reference_structural
    starts = extract_window_starts(
        length,
        fs,
        spec.window_sec,
        spec.stride_sec,
    )

    model_input = (ppg_raw if PPG_INPUT == "raw" else ppg_low).astype(np.float32)
    low_kept = []
    rsp_kept = []
    event_kept = []
    event_norm_kept = []
    train_ok_kept = []
    kept_starts = []
    quality_rows = []
    for index, start in enumerate(starts):
        end = int(start) + window_len
        ppg_quality = ppg_quality_map[int(start):end]
        rsp_quality = rsp_quality_map[int(start):end]
        ppg_usable_ratio = float((ppg_quality > 0).mean())
        ppg_high_ratio = float((ppg_quality == 2).mean())
        rsp_usable_ratio = float((rsp_quality > 0).mean())
        passed = bool(
            ppg_usable_ratio >= MIN_USABLE_PROPORTION
            and rsp_usable_ratio >= MIN_USABLE_PROPORTION
        )
        resp_usable_ratio = float(train_quality_map[int(start):end].mean())
        ref_artifact_ratio = float(rsp_artifact[int(start):end].mean())
        # Labels may be missing inside a labelled reference artifact, so such
        # windows would teach the event head "no breath" there.
        train_ok = bool(
            passed
            and resp_usable_ratio >= MIN_USABLE_PROPORTION
            and ref_artifact_ratio == 0.0
        )
        diagnostics = {
            **ppg_diagnostics,
            **rsp_diagnostics,
            **resp_diagnostics,
            **segment_diagnostics,
            "PPG_Usable_Proportion": ppg_usable_ratio,
            "PPG_High_Quality_Proportion": ppg_high_ratio,
            "RSP_Usable_Proportion": rsp_usable_ratio,
            "Structural_Invalid_Proportion": float(
                1.0 - min(ppg_usable_ratio, rsp_usable_ratio)
            ),
        }
        diagnostics.update(
            {
                "Segment_ID": int(segment_id),
                "Candidate_Window_Index": int(index),
                "Window_Start_Sec": float(start / float(fs)),
                "Window_End_Sec": float(end / float(fs)),
                "Target_Finite_Ratio": float(
                    rsp_valid_mask[int(start):end].mean()
                ),
                "Target_Technical_Valid": int(
                    rsp_usable_ratio >= MIN_USABLE_PROPORTION
                ),
                "Kept": int(passed),
                "RSP_Resp_Usable_Proportion": resp_usable_ratio,
                "PPG_Artifact_Label_Proportion": float(
                    ppg_artifact[int(start):end].mean()
                ),
                "RSP_Artifact_Label_Proportion": ref_artifact_ratio,
                "Train_OK": int(train_ok),
            }
        )
        quality_rows.append(diagnostics)
        if passed:
            # Model input window: the PPG itself (min-max normalized per
            # window in the dataset) or, with --ppg-input resp_band, the
            # respiratory-band PPG of 261001_RRWaveNet_fv.
            low_kept.append(model_input[int(start):end])
            rsp_kept.append(target_signal[int(start):end])
            event_window, event_norm = breath_event_target_and_norm(
                reference_breaths, int(start), window_len, fs
            )
            event_kept.append(event_window)
            event_norm_kept.append(event_norm)
            train_ok_kept.append(train_ok)
            kept_starts.append(int(start))

    reference = {
        "signal": rsp_low.astype(np.float32),
        "breaths": reference_breaths,
        "detected_breaths": detected_breaths,
        "label_based": bool(label_based),
        "structural_valid": reference_structural,
        "artifact_mask": rsp_artifact if rsp_artifact.any() else None,
        "ppg_artifact_mask": ppg_artifact if ppg_artifact.any() else None,
        "band_hz": band,
        "profile": profile,
        "diagnostics": segment_diagnostics,
        # Continuous arrays for speed augmentation: model input, waveform
        # target and the samples usable for training (reference quality,
        # no labelled reference artifact, usable PPG).
        "model_input": model_input,
        "target_signal": np.asarray(target_signal, dtype=np.float32),
        "train_map": train_quality_map & ~rsp_artifact & (ppg_quality_map > 0),
    }
    if not low_kept:
        return {
            "low": np.empty((0, window_len), dtype=np.float32),
            "rsp": np.empty((0, window_len), dtype=np.float32),
            "event": np.empty((0, window_len), dtype=np.float32),
            "event_norm": np.empty(0, dtype=np.float32),
            "train_ok": np.empty(0, dtype=bool),
            "starts": np.empty(0, dtype=np.int64),
            "segment_ids": np.empty(0, dtype=np.int64),
            "quality": quality_rows,
            "reference": reference,
            "segment_id": int(segment_id),
            "original_length": int(length),
            "fs": int(fs),
        }
    return {
        "low": np.stack(low_kept).astype(np.float32),
        "rsp": np.stack(rsp_kept).astype(np.float32),
        "event": np.stack(event_kept).astype(np.float32),
        "event_norm": np.asarray(event_norm_kept, dtype=np.float32),
        "train_ok": np.asarray(train_ok_kept, dtype=bool),
        "starts": np.asarray(kept_starts, dtype=np.int64),
        "segment_ids": np.full(len(kept_starts), segment_id, dtype=np.int64),
        "quality": quality_rows,
        "reference": reference,
        "segment_id": int(segment_id),
        "original_length": int(length),
        "fs": int(fs),
    }


def subject_reference_diagnostics(references: Dict[int, dict], fs: int) -> dict:
    """Breathing-rate profile of one subject's ground truth.

    Reports where the subject's breathing lies relative to the v16 band
    (6-30 bpm), so subjects whose RR the v16 processing could not represent
    can be identified, and how well breath detection on the reference agrees
    with the expert labels (per-minute count error) when labels exist.
    """
    rates = []
    detection_errors = []
    label_based = False
    for reference in references.values():
        breaths = np.asarray(reference["breaths"], dtype=np.float64)
        if len(breaths) > 1:
            rates.append(60.0 * fs / np.diff(breaths))
        if reference["label_based"]:
            label_based = True
            detected = np.asarray(reference["detected_breaths"])
            minute = int(round(60.0 * fs))
            for start in range(0, len(reference["signal"]) - minute + 1, minute):
                in_labels = int(((breaths >= start) & (breaths < start + minute)).sum())
                in_detected = int(((detected >= start) & (detected < start + minute)).sum())
                detection_errors.append(abs(in_labels - in_detected))
    rates = np.concatenate(rates) if rates else np.empty(0)
    diagnostics = {
        "GT_Source": "expert_labels" if label_based else "detected_breaths",
        "GT_RR_Median_BPM": float(np.median(rates)) if len(rates) else np.nan,
        "GT_RR_P05_BPM": float(np.percentile(rates, 5)) if len(rates) else np.nan,
        "GT_RR_P95_BPM": float(np.percentile(rates, 95)) if len(rates) else np.nan,
        "GT_RR_Below_6_Fraction": float(np.mean(rates < 6.0)) if len(rates) else np.nan,
        "GT_RR_Above_30_Fraction": float(np.mean(rates > 30.0)) if len(rates) else np.nan,
        "Detection_vs_Label_Count_MAE_per_min": (
            float(np.mean(detection_errors)) if detection_errors else np.nan
        ),
    }
    segment_rows = [reference["diagnostics"] for reference in references.values()]
    for key in (
        "Resp_Band_Low_Hz",
        "Resp_Band_High_Hz",
        "PPG_HR_BPM_Spectral",
        "Target_Lag_Sec",
        "Target_Sign",
        "Target_Alignment_Corr",
    ):
        values = [row[key] for row in segment_rows if np.isfinite(row[key])]
        diagnostics[key] = float(np.mean(values)) if values else np.nan
    return diagnostics


def combine_segments(
    segments: Sequence[dict],
    spec: WindowSpec,
    fs: int,
) -> Optional[dict]:
    valid = [segment for segment in segments if len(segment["low"])]
    if not valid:
        return None
    low = np.concatenate([segment["low"] for segment in valid], axis=0)
    rsp = np.concatenate([segment["rsp"] for segment in valid], axis=0)
    event = np.concatenate([segment["event"] for segment in valid], axis=0)
    event_norm = np.concatenate([segment["event_norm"] for segment in valid], axis=0)
    train_ok = np.concatenate([segment["train_ok"] for segment in valid], axis=0)
    starts = np.concatenate([segment["starts"] for segment in valid], axis=0)
    segment_ids = np.concatenate(
        [segment["segment_ids"] for segment in valid], axis=0
    )
    quality = []
    for segment in segments:
        quality.extend(segment["quality"])
    references = {
        int(segment["segment_id"]): segment["reference"] for segment in valid
    }
    return {
        "low": low.astype(np.float32),
        "rsp": rsp.astype(np.float32),
        "event": event.astype(np.float32),
        "event_norm": event_norm.astype(np.float32),
        "train_ok": train_ok.astype(bool),
        "starts": starts.astype(np.int64),
        "segment_ids": segment_ids.astype(np.int64),
        "references": references,
        "reference_diagnostics": subject_reference_diagnostics(references, fs),
        "quality": quality,
        "fs": int(fs),
        "window_sec": float(spec.window_sec),
        "stride_sec": float(spec.stride_sec),
    }


# ---------------------------------------------------------------------------
# Dataset readers
# ---------------------------------------------------------------------------

def _unwrap_mat(value):
    arr = np.asarray(value)
    while arr.dtype == object and arr.size == 1:
        arr = np.asarray(arr.item())
    return arr


def _first_mat_payload(mat: dict):
    keys = [key for key in mat if not key.startswith("_")]
    if not keys:
        raise KeyError("No non-private MATLAB variable found")
    payload = _unwrap_mat(mat[keys[0]])
    if payload.ndim >= 2 and payload.shape[0] == 1 and payload.shape[1] == 1:
        payload = payload[0, 0]
    return payload


def _extract_signal_and_fs(
    payload,
    default_fs: int,
) -> Tuple[np.ndarray, float]:
    signal = np.asarray(
        _unwrap_mat(payload["data"]),
        dtype=np.float64,
    ).reshape(-1)
    try:
        fs = float(np.asarray(_unwrap_mat(payload["srate"])).squeeze())
    except Exception:
        fs = float(default_fs)
    return signal.astype(np.float32), fs


def spans_to_mask(spans_sec: np.ndarray, length: int, fs: float) -> np.ndarray:
    """Boolean mask (True inside any (start, end) span given in seconds)."""
    mask = np.zeros(length, dtype=bool)
    for start, end in np.asarray(spans_sec, dtype=np.float64).reshape(-1, 2):
        low = max(0, int(np.floor(start * fs)))
        high = min(length, int(np.ceil(end * fs)) + 1)
        if high > low:
            mask[low:high] = True
    return mask


def preprocess_subject_from_pairs(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray, float, float]],
    spec: WindowSpec,
    profile: Optional[dict] = None,
    pair_labels: Optional[Sequence[Optional[np.ndarray]]] = None,
    pair_artifacts: Optional[Sequence[Optional[Tuple[np.ndarray, np.ndarray]]]] = None,
) -> Optional[dict]:
    """Preprocess (PPG, RSP, PPG fs, RSP fs) pairs of one subject.

    `pair_labels` holds, per pair, expert breath onsets as sample indices at
    the RSP sampling rate (or None); `pair_artifacts` holds, per pair,
    expert artifact spans in seconds as (PPG spans, RSP spans), each of
    shape (k, 2) (or None).
    """
    profile = ANALYSIS_PROFILES["adult_fixed_band"] if profile is None else profile
    segments = []
    quality_segment_id = 0
    for pair_index, (ppg, rsp, ppg_fs, rsp_fs) in enumerate(pairs):
        labels = None
        if pair_labels is not None and pair_labels[pair_index] is not None:
            labels = np.asarray(pair_labels[pair_index], dtype=np.float64) * (
                TARGET_FS / float(rsp_fs)
            )
        if int(round(ppg_fs)) != int(round(rsp_fs)):
            rsp = resample_signal_poly(rsp, rsp_fs, ppg_fs)
        ppg_target, ppg_mask = maybe_resample_with_mask(
            ppg,
            ppg_fs,
            TARGET_FS,
            profile["resampler"],
        )
        rsp_target, rsp_mask = maybe_resample_with_mask(
            rsp,
            ppg_fs,
            TARGET_FS,
            profile["resampler"],
        )
        ppg_artifact = rsp_artifact = None
        if pair_artifacts is not None and pair_artifacts[pair_index] is not None:
            ppg_spans, rsp_spans = pair_artifacts[pair_index]
            ppg_artifact = spans_to_mask(ppg_spans, len(ppg_target), TARGET_FS)
            rsp_artifact = spans_to_mask(rsp_spans, len(rsp_target), TARGET_FS)
        segment = preprocess_segment(
            ppg_target,
            rsp_target,
            TARGET_FS,
            spec,
            quality_segment_id,
            ppg_valid_mask=ppg_mask,
            rsp_valid_mask=rsp_mask,
            profile=profile,
            label_samples=labels,
            ppg_artifact_mask=ppg_artifact,
            rsp_artifact_mask=rsp_artifact,
        )
        if segment is not None:
            segments.append(segment)
        quality_segment_id += 1
    return combine_segments(segments, spec, TARGET_FS)


def load_bidmc_subjects(spec: WindowSpec) -> Dict[str, dict]:
    cfg = DATASET_CONFIGS["bidmc"]
    data = {}
    mat = sio.loadmat(cfg["data_path"])
    all_data = mat["data"][0]
    for index, subject_record in enumerate(all_data):
        subject = f"{index + 1:02d}"
        if is_excluded("bidmc", subject):
            print(f"[BIDMC {subject}] removed subject, left out")
            continue
        try:
            ppg = np.asarray(subject_record["ppg"][0, 0]["v"]).squeeze()
            rsp = np.asarray(
                subject_record["ref"][0, 0]["resp_sig"][0, 0]
                ["imp"][0, 0]["v"]
            ).squeeze()
            result = preprocess_subject_from_pairs(
                [(ppg, rsp, cfg["default_fs"], cfg["default_fs"])],
                spec,
                ANALYSIS_PROFILES[cfg["profile"]],
            )
            if result is not None:
                data[subject] = result
        except Exception as exc:
            print(f"[BIDMC {subject}] skipped: {exc}")
    return data


# CapnoBase IEEE TBME RR benchmark (Borealis doi:10.5683/SP2/NLB8IT), one
# group of files per case (CSV; Borealis also serves them as .tab):
#   {case}_8min_signal.csv     co2_y, pleth_y (and ecg_y), one row per sample
#   {case}_8min_param.csv      samplingrate_co2, samplingrate_pleth, ...
#   {case}_8min_labels.csv     expert annotations: co2_startexp_x,
#                              co2_startinsp_x, pleth_peak_x, *_artif_x, units_x
#   {case}_8min_meta.csv       demographics and treatment (ventilation)
#   {case}_8min_reference.csv  trends derived from the labels (RR, HR)
# MATLAB structure fields are flattened into names (labels.co2.startexp.x ->
# co2_startexp_x). An annotation field keeps all of its events in one cell
# as space-separated sample numbers with MATLAB (one-based) indexing.
CAPNOBASE_LABEL_INDEX_BASE = 1
CAPNOBASE_RECORD_SEC = 480.0
CAPNOBASE_FILE_SUFFIXES = (".csv", ".tab")
CAPNOBASE_RR_CHECK_BPM = 2.0
_NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def capnobase_file(csv_dir: Path, case_id: str, kind: str) -> Optional[Path]:
    for suffix in CAPNOBASE_FILE_SUFFIXES:
        path = csv_dir / f"{case_id}_8min_{kind}{suffix}"
        if path.exists():
            return path
    return None


def _sniff_delimiter(path: Path) -> str:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        first = handle.readline()
    return "\t" if first.count("\t") > first.count(",") else ","


def _normalize_field_name(name: object) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")


def read_capnobase_fields(path: Path) -> Dict[str, List[str]]:
    """Fields of a CapnoBase param, meta, labels or reference file.

    Fields are read one per column (header row, then value rows) or one per
    row (name in the first cell, values after it), comma or tab separated.
    Every cell is split on whitespace, so a field whose events are stored in
    one cell (" 974 1990 ...") yields one token per event. Names are lower
    case with every non-alphanumeric run replaced by "_".
    """
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = [
            [cell.strip() for cell in row]
            for row in csv.reader(handle, delimiter=_sniff_delimiter(path))
            if any(cell.strip() for cell in row)
        ]
    fields: Dict[str, List[str]] = {}
    if not rows:
        return fields
    header = rows[0]
    column_layout = all(len(row) <= len(header) for row in rows[1:]) and not any(
        _NUMBER_PATTERN.fullmatch(cell) for cell in header if cell
    )
    if column_layout and len(header) == 2 and len(rows) > 2:
        # A two-column "name, value" table is a row layout under a header.
        names = [row[0] for row in rows[1:] if row]
        if names and not any(_NUMBER_PATTERN.fullmatch(name) for name in names if name):
            column_layout = False
            rows = rows[1:]
    if column_layout:
        for index, name in enumerate(header):
            if name:
                fields[_normalize_field_name(name)] = [
                    token
                    for row in rows[1:]
                    if index < len(row)
                    for token in row[index].split()
                ]
    else:
        for row in rows:
            if row and row[0]:
                fields[_normalize_field_name(row[0])] = [
                    token for cell in row[1:] for token in cell.split()
                ]
    return fields


def _field_numbers(tokens: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [float(match) for token in tokens for match in _NUMBER_PATTERN.findall(token)],
        dtype=np.float64,
    )


def _find_field(fields: Dict[str, List[str]], *parts: str, suffix: str = "") -> Optional[str]:
    """Shortest field name containing every part; names ending in `suffix` win."""
    names = [name for name in fields if all(part in name for part in parts)]
    if suffix:
        names = [name for name in names if name.endswith(suffix)] or names
    return min(names, key=len) if names else None


def _sampling_rate(
    fields: Dict[str, List[str]],
    signal_name: str,
    default: float,
) -> Tuple[float, str]:
    name = _find_field(fields, "samplingrate", signal_name) or _find_field(
        fields, "rate", signal_name
    )
    values = _field_numbers(fields[name]) if name else np.empty(0)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values):
        return float(values[0]), name
    return float(default), "default"


def read_capnobase_signals(path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    """PPG (pleth) and capnogram (co2) columns of a signal file."""
    frame = pd.read_csv(path, sep=_sniff_delimiter(path))
    frame.columns = [_normalize_field_name(column) for column in frame.columns]

    def column(signal_name: str) -> str:
        names = [name for name in frame.columns if signal_name in name]
        names = [name for name in names if name.endswith("_y")] or names
        if not names:
            raise KeyError(f"{path.name}: no {signal_name} column in {list(frame.columns)}")
        return min(names, key=len)

    ppg_column, co2_column = column("pleth"), column("co2")
    ppg = pd.to_numeric(frame[ppg_column], errors="coerce").to_numpy(np.float32)
    co2 = pd.to_numeric(frame[co2_column], errors="coerce").to_numpy(np.float32)
    return ppg, co2, f"{ppg_column},{co2_column}"


def _artifact_spans(values: np.ndarray) -> Tuple[np.ndarray, str]:
    """(start, end) rows of an artifact field.

    The bounds are stored either interleaved (start1 end1 start2 end2 ...)
    or as all starts followed by all ends (a column-major N x 2 matrix); the
    interleaved order is the one whose values never decrease.
    """
    values = values[np.isfinite(values)]
    note = ""
    if len(values) % 2:
        values = values[:-1]
        note = "odd number of artifact bounds, last ignored"
    if len(values) < 2:
        return np.empty((0, 2)), note
    half = len(values) // 2
    if np.all(np.diff(values) >= 0):
        return values.reshape(-1, 2), note
    starts, ends = values[:half], values[half:]
    if np.all(ends >= starts) and np.all(np.diff(starts) >= 0):
        return np.column_stack([starts, ends]), note
    note = "; ".join(filter(None, [note, "artifact bounds out of order"]))
    return np.sort(values.reshape(-1, 2), axis=1), note


def read_capnobase_annotations(
    path: Path,
    ppg_fs: float,
    co2_fs: float,
    ppg_length: int,
    co2_length: int,
) -> dict:
    """Expert breaths, pulse peaks and artifact spans of one labels file.

    Event positions become zero-based sample indices of their own signal.
    The unit comes from units_x ("samples" in CapnoBase); without it, a
    breath field ending within the record duration is read as seconds. The
    one-based MATLAB index is removed unless a zero position shows that the
    file is zero-based. Breaths are the starts of expiration (the CO2
    upstroke, where the capnogram crosses zero upward after band-pass
    filtering); starts of inspiration are the fallback.
    """
    fields = read_capnobase_fields(path)
    units_name = _find_field(fields, "unit", suffix="_x")
    units_text = " ".join(fields[units_name]).lower() if units_name else ""
    events = {
        name: _field_numbers(tokens)
        for name, tokens in fields.items()
        if name.endswith("_x") and "unit" not in name
    }
    event_fields = {name: fields[name] for name in events}
    breath_name = None
    for key in ("startexp", "startinsp"):
        name = _find_field(event_fields, "co2", key)
        if name is not None and len(events[name]) >= 2:
            breath_name = name
            break
    if "sample" in units_text:
        units = "samples"
    elif "sec" in units_text or units_text.strip() == "s":
        units = "seconds"
    elif breath_name is not None and events[breath_name].max() <= CAPNOBASE_RECORD_SEC + 1.0:
        units = "seconds (inferred)"
    else:
        units = "samples (inferred)"
    zero_based = any(np.any(values == 0) for values in events.values() if len(values))
    index_base = 0 if (zero_based or units.startswith("seconds")) else CAPNOBASE_LABEL_INDEX_BASE

    warnings_list = []

    def to_samples(values: np.ndarray, fs: float) -> np.ndarray:
        values = values[np.isfinite(values)]
        return values * fs if units.startswith("seconds") else values - index_base

    def events_of(name: Optional[str], fs: float, length: int) -> np.ndarray:
        if name is None:
            return np.empty(0, dtype=np.int64)
        samples = np.round(to_samples(events[name], fs)).astype(np.int64)
        inside = (samples >= 0) & (samples < length)
        if not np.all(inside):
            warnings_list.append(
                f"{name}: {int((~inside).sum())} of {len(samples)} positions outside the record"
            )
        return np.unique(samples[inside])

    breaths = events_of(breath_name, co2_fs, co2_length)
    startinsp_name = _find_field(event_fields, "co2", "startinsp")
    pleth_peak_name = _find_field(event_fields, "pleth", "peak")
    artifacts = {"pleth": [], "co2": []}
    for name, values in events.items():
        if "artif" not in name:
            continue
        signal_name = "pleth" if "pleth" in name else "co2" if "co2" in name else None
        if signal_name is None:
            continue
        fs = ppg_fs if signal_name == "pleth" else co2_fs
        spans, note = _artifact_spans(to_samples(values, fs))
        if note:
            warnings_list.append(f"{name}: {note}")
        if len(spans):
            artifacts[signal_name].append(spans / fs)
    artifacts = {
        key: np.concatenate(spans, axis=0) if spans else np.empty((0, 2))
        for key, spans in artifacts.items()
    }
    if breath_name is None:
        warnings_list.append(f"no co2 startexp/startinsp field (fields: {list(events)[:12]})")
    elif len(breaths) < 2:
        warnings_list.append(f"{breath_name}: fewer than two breaths inside the record")
    return {
        "breaths": breaths if len(breaths) >= 2 else None,
        "breath_field": breath_name or "",
        "startinsp": events_of(startinsp_name, co2_fs, co2_length)
        if startinsp_name != breath_name
        else np.empty(0, dtype=np.int64),
        "pleth_peaks": events_of(pleth_peak_name, ppg_fs, ppg_length),
        "ppg_artifacts_sec": artifacts["pleth"],
        "co2_artifacts_sec": artifacts["co2"],
        "units": units,
        "index_base": index_base,
        "fields": sorted(events),
        "warnings": warnings_list,
    }


def read_capnobase_reference_rr(path: Path) -> Tuple[float, str]:
    """Median of the label-derived CO2 respiratory-rate trend (reference file)."""
    fields = read_capnobase_fields(path)
    name = _find_field(fields, "rr", "co2", suffix="_y")
    values = _field_numbers(fields[name]) if name else np.empty(0)
    values = values[np.isfinite(values) & (values > 0) & (values < 150)]
    return (float(np.median(values)) if len(values) else np.nan), name or ""


def _text_field(fields: Dict[str, List[str]], *parts: str) -> str:
    name = _find_field(fields, *parts)
    return " ".join(fields[name]) if name else ""


def read_capnobase_case(
    csv_dir: Path,
    case_id: str,
    default_fs: float,
    read_labels: bool = True,
) -> dict:
    """Signals, sampling rates, expert annotations and metadata of one case.

    Breath labels are zero-based sample indices at the CO2 rate, artifact
    spans are (start, end) seconds. Every assumption of the conversion
    (field names, units, index base, sampling rate source) is recorded in
    `diagnostics`, inconsistencies in `warnings`.
    """
    signal_path = capnobase_file(csv_dir, case_id, "signal")
    if signal_path is None:
        raise FileNotFoundError(f"{case_id}_8min_signal.csv not found in {csv_dir}")
    ppg, co2, signal_columns = read_capnobase_signals(signal_path)
    warnings_list = []
    param_path = capnobase_file(csv_dir, case_id, "param")
    param = read_capnobase_fields(param_path) if param_path else {}
    if param_path is None:
        warnings_list.append(f"param file missing, {default_fs:g} Hz assumed")
    ppg_fs, ppg_fs_source = _sampling_rate(param, "pleth", default_fs)
    co2_fs, co2_fs_source = _sampling_rate(param, "co2", ppg_fs)
    record_sec = len(ppg) / ppg_fs
    if abs(record_sec - CAPNOBASE_RECORD_SEC) > 2.0:
        warnings_list.append(
            f"record is {record_sec:.1f} s at {ppg_fs:g} Hz "
            f"(CapnoBase cases are {CAPNOBASE_RECORD_SEC:.0f} s): check the sampling rate"
        )
    if int(round(ppg_fs)) != int(round(co2_fs)):
        warnings_list.append(
            f"pleth {ppg_fs:g} Hz and co2 {co2_fs:g} Hz share one table of {len(ppg)} rows"
        )
    meta_path = capnobase_file(csv_dir, case_id, "meta")
    meta = read_capnobase_fields(meta_path) if meta_path else {}

    annotations = None
    labels_path = capnobase_file(csv_dir, case_id, "labels") if read_labels else None
    if read_labels and labels_path is None:
        warnings_list.append("labels file missing, breaths are detected instead")
    if labels_path is not None:
        annotations = read_capnobase_annotations(
            labels_path, ppg_fs, co2_fs, len(ppg), len(co2)
        )
        warnings_list.extend(annotations["warnings"])
    breaths = annotations["breaths"] if annotations else None
    label_rr = (
        float(60.0 * co2_fs / np.median(np.diff(breaths)))
        if breaths is not None
        else np.nan
    )
    reference_path = capnobase_file(csv_dir, case_id, "reference")
    reference_rr, reference_field = (
        read_capnobase_reference_rr(reference_path) if reference_path else (np.nan, "")
    )
    if np.isfinite(label_rr) and np.isfinite(reference_rr):
        if abs(label_rr - reference_rr) > CAPNOBASE_RR_CHECK_BPM:
            warnings_list.append(
                f"label RR {label_rr:.1f} vs reference-file RR {reference_rr:.1f} bpm: "
                "check label units and sampling rate"
            )
    empty_spans = np.empty((0, 2))
    ppg_artifacts = annotations["ppg_artifacts_sec"] if annotations else empty_spans
    co2_artifacts = annotations["co2_artifacts_sec"] if annotations else empty_spans
    age_values = [
        _field_numbers(tokens)
        for name, tokens in meta.items()
        if "age" in name.split("_")
    ]
    age_values = [values[0] for values in age_values if len(values)]
    diagnostics = {
        "CapnoBase_Signal_Columns": signal_columns,
        "CapnoBase_FS_Pleth": ppg_fs,
        "CapnoBase_FS_CO2": co2_fs,
        "CapnoBase_FS_Source": f"{ppg_fs_source},{co2_fs_source}",
        "CapnoBase_Record_Sec": float(record_sec),
        "CapnoBase_Label_Field": annotations["breath_field"] if annotations else "",
        "CapnoBase_Label_Units": annotations["units"] if annotations else "",
        "CapnoBase_Label_Index_Base": annotations["index_base"] if annotations else np.nan,
        "CapnoBase_Breath_Labels": int(len(breaths)) if breaths is not None else 0,
        "CapnoBase_Label_RR_Median_BPM": label_rr,
        "CapnoBase_Reference_RR_Median_BPM": reference_rr,
        "CapnoBase_Reference_RR_Field": reference_field,
        "CapnoBase_PPG_Artifacts": int(len(ppg_artifacts)),
        "CapnoBase_PPG_Artifact_Sec": float(np.sum(ppg_artifacts[:, 1] - ppg_artifacts[:, 0])),
        "CapnoBase_CO2_Artifacts": int(len(co2_artifacts)),
        "CapnoBase_CO2_Artifact_Sec": float(np.sum(co2_artifacts[:, 1] - co2_artifacts[:, 0])),
        "CapnoBase_Ventilation": _text_field(param, "vent") or _text_field(meta, "vent"),
        "CapnoBase_Age": float(age_values[0]) if age_values else np.nan,
        "CapnoBase_Loading_Warnings": " | ".join(warnings_list),
    }
    return {
        "ppg": ppg,
        "co2": co2,
        "ppg_fs": ppg_fs,
        "co2_fs": co2_fs,
        "breaths": breaths,
        "startinsp": annotations["startinsp"] if annotations else np.empty(0, dtype=np.int64),
        "pleth_peaks": annotations["pleth_peaks"] if annotations else np.empty(0, dtype=np.int64),
        "ppg_artifacts_sec": ppg_artifacts,
        "co2_artifacts_sec": co2_artifacts,
        "label_fields": annotations["fields"] if annotations else [],
        "diagnostics": diagnostics,
        "warnings": warnings_list,
    }


def capnobase_case_ids(csv_dir: Path) -> List[str]:
    return sorted(
        {
            path.name.split("_")[0]
            for suffix in CAPNOBASE_FILE_SUFFIXES
            for path in csv_dir.glob(f"*_8min_signal{suffix}")
        }
    )


def load_capnobase_subjects(spec: WindowSpec) -> Dict[str, dict]:
    cfg = DATASET_CONFIGS["capnobase"]
    data = {}
    csv_dir = Path(cfg["data_path"])
    for case_id in capnobase_case_ids(csv_dir):
        if is_excluded("capnobase", case_id):
            print(f"[CapnoBase {case_id}] removed subject, left out")
            continue
        try:
            case = read_capnobase_case(
                csv_dir,
                case_id,
                cfg["default_fs"],
                read_labels=bool(cfg.get("expert_breath_labels")),
            )
            for message in case["warnings"]:
                print(f"[CapnoBase {case_id}] {message}")
            artifacts = (
                [(case["ppg_artifacts_sec"], case["co2_artifacts_sec"])]
                if cfg.get("use_artifact_labels")
                else None
            )
            result = preprocess_subject_from_pairs(
                [(case["ppg"], case["co2"], case["ppg_fs"], case["co2_fs"])],
                spec,
                ANALYSIS_PROFILES[cfg["profile"]],
                [case["breaths"]],
                artifacts,
            )
            if result is not None:
                result["reference_diagnostics"].update(case["diagnostics"])
                data[case_id] = result
        except Exception as exc:
            print(f"[CapnoBase {case_id}] skipped: {exc}")
    return data


def capnobase_label_checks(case: dict) -> dict:
    """Checks that the labels sit where the signals say they should.

    A start of expiration is where CO2 rises (mean of the 0.5 s after the
    label above the 0.5 s before it), a start of inspiration is where it
    falls, the two alternate, and an expert pulse peak is the PPG maximum
    within +-0.1 s (offset 0 means index base and sampling rate agree).
    """
    co2 = np.asarray(case["co2"], dtype=np.float64)
    ppg = np.asarray(case["ppg"], dtype=np.float64)
    half = int(round(0.5 * case["co2_fs"]))

    def co2_step(labels: np.ndarray) -> np.ndarray:
        labels = labels[(labels >= half) & (labels < len(co2) - half)]
        return np.asarray(
            [
                np.nanmean(co2[index : index + half]) - np.nanmean(co2[index - half : index])
                for index in labels
            ]
        )

    breaths = case["breaths"] if case["breaths"] is not None else np.empty(0, dtype=np.int64)
    exp_step = co2_step(breaths)
    insp_step = co2_step(case["startinsp"])
    alternation = np.nan
    if len(breaths) > 1 and len(case["startinsp"]):
        between = np.searchsorted(case["startinsp"], breaths[1:]) - np.searchsorted(
            case["startinsp"], breaths[:-1]
        )
        alternation = float(np.mean(between == 1))
    reach = int(round(0.1 * case["ppg_fs"]))
    offsets = [
        int(np.nanargmax(ppg[p - reach : p + reach + 1])) - reach
        for p in case["pleth_peaks"]
        if reach <= p < len(ppg) - reach and np.any(np.isfinite(ppg[p - reach : p + reach + 1]))
    ]
    offsets = np.asarray(offsets, dtype=np.float64)
    return {
        "Check_CO2_Rises_At_Breath_Label": float(np.mean(exp_step > 0)) if len(exp_step) else np.nan,
        "Check_CO2_Falls_At_StartInsp": float(np.mean(insp_step < 0)) if len(insp_step) else np.nan,
        "Check_One_StartInsp_Per_Breath": alternation,
        "Check_Pleth_Peak_Labels": int(len(case["pleth_peaks"])),
        "Check_Pleth_Peak_Offset_Median_Samples": float(np.median(offsets)) if len(offsets) else np.nan,
        "Check_Pleth_Peak_Within_10ms": float(
            np.mean(np.abs(offsets) <= 0.01 * case["ppg_fs"])
        )
        if len(offsets)
        else np.nan,
        "Check_Label_HR_Median_BPM": float(
            60.0 * case["ppg_fs"] / np.median(np.diff(case["pleth_peaks"]))
        )
        if len(case["pleth_peaks"]) > 1
        else np.nan,
    }


def inspect_capnobase(results_root: Path) -> pd.DataFrame:
    """Print and save how every CapnoBase case is read (no training).

    Writes capnobase_loading_check.csv. A correct load shows 300 Hz, a
    480 s record, label RR equal to the reference-file RR, CO2 rising at
    nearly every breath label, and a median pulse-peak offset of 0 samples.
    """
    cfg = DATASET_CONFIGS["capnobase"]
    csv_dir = Path(cfg["data_path"])
    case_ids = capnobase_case_ids(csv_dir)
    print(f"CapnoBase directory: {csv_dir} ({len(case_ids)} cases)")
    rows = []
    for case_id in case_ids:
        try:
            case = read_capnobase_case(csv_dir, case_id, cfg["default_fs"])
            row = {
                "Case": case_id,
                **case["diagnostics"],
                **capnobase_label_checks(case),
                "CapnoBase_Label_Fields": " ".join(case["label_fields"]),
            }
        except Exception as exc:
            row = {"Case": case_id, "CapnoBase_Loading_Warnings": f"failed: {exc}"}
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        print("No {case}_8min_signal.csv files found.")
        return frame
    results_root.mkdir(parents=True, exist_ok=True)
    path = results_root / "capnobase_loading_check.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    shown = {
        "Case": "case",
        "CapnoBase_FS_Pleth": "fs",
        "CapnoBase_Record_Sec": "sec",
        "CapnoBase_Breath_Labels": "breaths",
        "CapnoBase_Label_RR_Median_BPM": "RR_lab",
        "CapnoBase_Reference_RR_Median_BPM": "RR_ref",
        "Check_CO2_Rises_At_Breath_Label": "CO2up",
        "Check_Pleth_Peak_Offset_Median_Samples": "pk_off",
        "CapnoBase_PPG_Artifact_Sec": "ppg_art_s",
        "CapnoBase_CO2_Artifact_Sec": "co2_art_s",
        "CapnoBase_Ventilation": "vent",
    }
    table = frame[[column for column in shown if column in frame.columns]].rename(columns=shown)
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(table.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    warned = frame[frame["CapnoBase_Loading_Warnings"].fillna("").astype(str) != ""]
    for _, row in warned.iterrows():
        print(f"[CapnoBase {row['Case']}] {row['CapnoBase_Loading_Warnings']}")
    print(f"Saved: {path}")
    return frame


def _mat_stem(filename: str) -> str:
    return os.path.splitext(filename)[0]


def _match_mat_file_pairs(
    ppg_dir: Path,
    rsp_dir: Path,
) -> List[Tuple[str, str]]:
    ppg_files = sorted(path.name for path in ppg_dir.glob("*.mat"))
    rsp_files = sorted(path.name for path in rsp_dir.glob("*.mat"))
    ppg_map = {_mat_stem(name): name for name in ppg_files}
    rsp_map = {_mat_stem(name): name for name in rsp_files}
    common = sorted(set(ppg_map).intersection(rsp_map))
    if common:
        return [(ppg_map[key], rsp_map[key]) for key in common]
    if len(ppg_files) != len(rsp_files):
        raise RuntimeError(
            "PPG/RSP MAT file counts differ and no common stems exist"
        )
    return list(zip(ppg_files, rsp_files))


# STEAM2 sessions are EEGLAB structures saved as .mat files (EEG.data,
# EEG.srate, EEG.chanlocs.labels, EEG.event), one channel per file: the
# PPG file and the RSP (belt) file of a session have the same name in the
# PPG and RSP folders and come from the same recording (same length).
STEAM2_CHANNELS = {"PPG": ("PPG", "PLETH", "BVP"), "RSP": ("RSP", "RESP", "RESPIRATION", "BELT")}
STEAM2_SESSION_PATTERN = re.compile(r"^(?P<subject>.+?)[_\- ]*session[_\- ]*(?P<session>\d+)$", re.IGNORECASE)


def steam2_session_key(stem: str) -> Tuple[str, int]:
    """(subject, session number) from a file stem such as 13_LSB_Session2."""
    match = STEAM2_SESSION_PATTERN.match(stem)
    if match is None:
        return stem, 0
    return match.group("subject"), int(match.group("session"))


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return list(value.ravel()) if value.size else []
    return [value]


def read_eeglab_channel(path: Path, kind: str, default_fs: float) -> dict:
    """One channel of an EEGLAB .mat file.

    The channel is chosen by its label (STEAM2_CHANNELS[kind]); a file with
    one channel is accepted when it has no label, and rejected when its label
    names the other signal (swapped files). EEGLAB "boundary" events inside
    the recording mark discontinuities (removed data); their positions are
    returned so that the session is split there. Files without an EEG
    structure fall back to the generic reader (data and srate fields).
    """
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    names = [key for key in mat if not key.startswith("_")]
    payload = mat["EEG"] if "EEG" in mat else (mat[names[0]] if names else None)
    if payload is None or not hasattr(payload, "data"):
        signal, fs = _extract_signal_and_fs(_first_mat_payload(sio.loadmat(path)), default_fs)
        return {"signal": signal, "fs": fs, "boundaries": [], "label": "", "channels": 1}
    data = np.asarray(payload.data, dtype=np.float64)
    data = data.reshape(1, -1) if data.ndim == 1 else data
    labels = [str(getattr(item, "labels", "")).strip() for item in _as_list(getattr(payload, "chanlocs", None))]
    wanted = {name.upper() for name in STEAM2_CHANNELS[kind]}
    other = {name.upper() for key, names in STEAM2_CHANNELS.items() if key != kind for name in names}
    index = next((i for i, label in enumerate(labels) if label.upper() in wanted), None)
    if index is None:
        if data.shape[0] != 1:
            raise RuntimeError(f"{path.name}: no {kind} channel among {labels}")
        if labels and labels[0].upper() in other:
            raise RuntimeError(f"{path.name}: channel '{labels[0]}' found where {kind} was expected")
        index = 0
    signal = data[index].astype(np.float32)
    try:
        fs = float(np.asarray(payload.srate).squeeze())
    except Exception:
        fs = float(default_fs)
    boundaries = []
    for event in _as_list(getattr(payload, "event", None)):
        if str(getattr(event, "type", "")).strip().lower() != "boundary":
            continue
        try:
            latency = float(getattr(event, "latency"))
        except (TypeError, ValueError):
            continue
        # EEGLAB latencies are 1-based and a boundary at k.5 lies between
        # samples k and k + 1: the next piece starts at 0-based index k. The
        # markers at the start (0.5, "New Segment" at 1) and at the end are
        # not discontinuities inside the data.
        position = int(np.ceil(latency - 1.0))
        if 0 < position < signal.size:
            boundaries.append(position)
    label = labels[index] if index < len(labels) else ""
    return {"signal": signal, "fs": fs, "boundaries": sorted(set(boundaries)), "label": label,
            "channels": int(data.shape[0])}


def steam2_session_files(ppg_root: Path, rsp_root: Path) -> Dict[str, List[Tuple[str, Path, Path]]]:
    """Subject -> [(session name, PPG file, RSP file)], sessions in order.

    Subject folders (PPG\\<subject>\\<session>.mat and RSP\\<subject>\\...) are
    used when present; otherwise the files of one flat folder are grouped by
    the subject part of their name (<subject>_Session<k>.mat). Every session
    of a person stays in one subject, so a person is never in the training
    and the test data of the same fold.
    """
    sessions: Dict[str, List[Tuple[str, Path, Path]]] = {}
    subject_dirs = sorted(path for path in ppg_root.iterdir() if path.is_dir())
    if subject_dirs:
        for subject_dir in subject_dirs:
            rsp_dir = rsp_root / subject_dir.name
            if not rsp_dir.is_dir():
                print(f"[STEAM2 {subject_dir.name}] no RSP folder, skipped")
                continue
            # PPG and RSP files of a session have the same name; files without
            # a partner are reported and left out (never paired by position).
            rsp_files = {path.stem: path for path in rsp_dir.glob("*.mat")}
            for ppg_path in sorted(subject_dir.glob("*.mat")):
                if ppg_path.stem not in rsp_files:
                    print(f"[STEAM2 {subject_dir.name}] {ppg_path.name}: no RSP file of the same name, left out")
                    continue
                sessions.setdefault(subject_dir.name, []).append(
                    (ppg_path.stem, ppg_path, rsp_files[ppg_path.stem])
                )
            for stem in sorted(set(rsp_files) - {path.stem for path in subject_dir.glob("*.mat")}):
                print(f"[STEAM2 {subject_dir.name}] {stem}.mat: no PPG file of the same name, left out")
    else:
        rsp_files = {path.stem: path for path in rsp_root.glob("*.mat")}
        for ppg_path in sorted(ppg_root.glob("*.mat")):
            if ppg_path.stem not in rsp_files:
                print(f"[STEAM2 {ppg_path.name}] no RSP file of the same name, skipped")
                continue
            subject, _ = steam2_session_key(ppg_path.stem)
            sessions.setdefault(subject, []).append((ppg_path.stem, ppg_path, rsp_files[ppg_path.stem]))
    for subject in sessions:
        sessions[subject].sort(key=lambda item: (steam2_session_key(item[0])[1], item[0]))
    return sessions


def steam2_session_pieces(ppg: dict, rsp: dict) -> Tuple[List[Tuple[np.ndarray, np.ndarray, float, float]], dict]:
    """The (PPG, RSP, fs, fs) pieces of one session, split at the boundary
    events of either file, and a description of the session."""
    ppg_sec = ppg["signal"].size / ppg["fs"]
    rsp_sec = rsp["signal"].size / rsp["fs"]
    cuts = sorted({b / ppg["fs"] for b in ppg["boundaries"]} | {b / rsp["fs"] for b in rsp["boundaries"]})
    edges = [0.0] + [cut for cut in cuts if 0.0 < cut < min(ppg_sec, rsp_sec)] + [min(ppg_sec, rsp_sec)]
    pieces = []
    for start, end in zip(edges[:-1], edges[1:]):
        p = ppg["signal"][int(round(start * ppg["fs"])):int(round(end * ppg["fs"]))]
        r = rsp["signal"][int(round(start * rsp["fs"])):int(round(end * rsp["fs"]))]
        if p.size and r.size:
            pieces.append((p, r, ppg["fs"], rsp["fs"]))
    info = {
        "PPG_Label": ppg["label"], "RSP_Label": rsp["label"],
        "PPG_FS": ppg["fs"], "RSP_FS": rsp["fs"],
        "PPG_Sec": ppg_sec, "RSP_Sec": rsp_sec, "Length_Difference_Sec": ppg_sec - rsp_sec,
        "Internal_Boundaries": len(edges) - 2, "Pieces": len(pieces),
        "Piece_Sec": " ".join(f"{end - start:.1f}" for start, end in zip(edges[:-1], edges[1:])),
    }
    return pieces, info


def load_steam2_subjects(spec: WindowSpec) -> Dict[str, dict]:
    cfg = DATASET_CONFIGS["steam2"]
    profile = ANALYSIS_PROFILES[cfg["profile"]]
    data = {}
    sessions = steam2_session_files(Path(cfg["ppg_dir"]), Path(cfg["rsp_dir"]))
    for subject, items in sessions.items():
        if is_excluded("steam2", subject):
            print(f"[STEAM2 {subject}] removed subject, left out")
            continue
        try:
            pairs = []
            for name, ppg_path, rsp_path in items:
                ppg = read_eeglab_channel(ppg_path, "PPG", cfg["default_fs"])
                rsp = read_eeglab_channel(rsp_path, "RSP", cfg["default_fs"])
                pieces, info = steam2_session_pieces(ppg, rsp)
                if abs(info["Length_Difference_Sec"]) > 1.0:
                    print(f"[STEAM2 {subject} {name}] PPG {info['PPG_Sec']:.1f} s vs RSP "
                          f"{info['RSP_Sec']:.1f} s; the common part is used")
                pairs += pieces
            result = preprocess_subject_from_pairs(pairs, spec, profile)
            if result is not None:
                data[subject] = result
        except Exception as exc:
            print(f"[STEAM2 {subject}] skipped: {exc}")
    return data


def inspect_steam2(results_root: Path) -> pd.DataFrame:
    """Read every STEAM2 session, print how it was loaded and save
    steam2_loading_check.csv (no training)."""
    cfg = DATASET_CONFIGS["steam2"]
    rows = []
    sessions = steam2_session_files(Path(cfg["ppg_dir"]), Path(cfg["rsp_dir"]))
    for subject, items in sessions.items():
        for name, ppg_path, rsp_path in items:
            row = {"Subject": subject, "Session": name, "PPG_File": str(ppg_path), "RSP_File": str(rsp_path)}
            try:
                ppg = read_eeglab_channel(ppg_path, "PPG", cfg["default_fs"])
                rsp = read_eeglab_channel(rsp_path, "RSP", cfg["default_fs"])
                pieces, info = steam2_session_pieces(ppg, rsp)
                row.update(info)
                # Zero-lag correlation of PPG and belt in 0.1-0.5 Hz: the sign
                # the v16 rule would have given the target of this session.
                p, r, ppg_fs, rsp_fs = max(pieces, key=lambda piece: piece[0].size)
                if int(round(ppg_fs)) != int(round(rsp_fs)):
                    r = resample_signal_poly(r, rsp_fs, ppg_fs)
                length = min(p.size, r.size)
                band = ANALYSIS_PROFILES[cfg["profile"]]["band_hz"]
                corr = safe_pcc(bandpass_filter(p[:length], ppg_fs, *band)[0],
                                bandpass_filter(r[:length], ppg_fs, *band)[0])
                row.update({"ZeroLag_r_PPG_RSP": corr, "v16_Sign": -1.0 if corr < 0 else 1.0, "Error": ""})
            except Exception as exc:
                row["Error"] = repr(exc)
            rows.append(row)
    frame = pd.DataFrame(rows)
    path = results_root / "steam2_loading_check.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    if frame.empty:
        print("No STEAM2 session found.")
        return frame
    ok = frame[frame["Error"] == ""]
    print(f"STEAM2: {frame['Subject'].nunique()} subjects, {len(frame)} sessions ({len(frame) - len(ok)} unreadable)")
    if not ok.empty:
        print(f"  sampling rate PPG {sorted(ok['PPG_FS'].unique())}, RSP {sorted(ok['RSP_FS'].unique())} Hz; "
              f"session length {ok['PPG_Sec'].median():.1f} s (median); sessions split at internal boundaries: "
              f"{int((ok['Internal_Boundaries'] > 0).sum())}")
        absolute = ok["ZeroLag_r_PPG_RSP"].abs()
        print(f"  zero-lag |r| PPG vs belt: median {absolute.median():.3f}, below 0.2 in "
              f"{int((absolute < 0.2).sum())}/{len(ok)} sessions; the v16 rule would flip "
              f"{int((ok['v16_Sign'] < 0).sum())}/{len(ok)} sessions")
    print(f"Saved: {path}")
    return frame


def load_dataset(dataset_key: str, spec: WindowSpec) -> Dict[str, dict]:
    if dataset_key == "bidmc":
        return load_bidmc_subjects(spec)
    if dataset_key == "capnobase":
        return load_capnobase_subjects(spec)
    if dataset_key == "steam2":
        return load_steam2_subjects(spec)
    raise KeyError(dataset_key)


# ---------------------------------------------------------------------------
# LOSOCV window datasets
# ---------------------------------------------------------------------------

def select_subject_indices(
    n_windows: int,
    split: str,
) -> np.ndarray:
    """v4 (261007): the temporal split of one subject's kept windows - the last
    VAL_WINDOW_RATIO for validation, the rest for training; "test" is every window."""
    if split == "test":
        return np.arange(n_windows, dtype=int)
    val_count = (
        max(1, int(round(n_windows * VAL_WINDOW_RATIO)))
        if n_windows > 1
        else 0
    )
    val_count = min(val_count, max(0, n_windows - 1))
    if split == "train":
        return np.arange(0, n_windows - val_count, dtype=int)
    if split == "val":
        return (
            np.arange(n_windows - val_count, n_windows, dtype=int)
            if val_count
            else np.empty(0, dtype=int)
        )
    raise ValueError(split)


def test_metadata(
    subject_data: Dict[str, dict],
    test_subject: str,
) -> List[dict]:
    record = subject_data[test_subject]
    return [
        {
            "segment_id": int(segment_id),
            "start": int(start),
        }
        for segment_id, start in zip(
            record["segment_ids"],
            record["starts"],
        )
    ]


def reference_windows(record: dict, metadata: Sequence[dict], width: int) -> np.ndarray:
    """v4: the reference the minutes are scored against (the respiratory reference after the profile's filter:
    CO2, impedance or belt - for CapnoBase not the label-phase target) under every test window, so other code
    can score this model against the same reference. NaN where a window runs past its segment."""
    out = np.full((len(metadata), int(width)), np.nan, dtype=np.float32)
    for index, item in enumerate(metadata):
        signal = np.asarray(record["references"][int(item["segment_id"])]["signal"], dtype=np.float32)
        part = signal[int(item["start"]): int(item["start"]) + int(width)]
        out[index, : len(part)] = part
    return out


def release_memory(device: Optional[torch.device] = None) -> None:
    """Release objects from completed folds before the next LOSOCV fold."""
    gc.collect()
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()


class SubjectWindowDataset(Dataset):
    """Lazy window view that avoids train/validation/test array duplication.

    Splits (v4, as 261007): "train"/"val" are the temporal split of every
    subject (last 20% of its kept windows for validation, Train_OK only);
    "test" is every kept window (inference never depends on the reference).
    Training windows get the v16 jitter (random shift up to SHIFT_AUG_SEC,
    gain 0.95-1.05, small noise).
    """

    def __init__(
        self,
        subject_data: Dict[str, dict],
        subjects: Sequence[str],
        split: str,
        augment: bool,
    ):
        self.subject_data = subject_data
        self.samples = []
        for subject in subjects:
            record = subject_data[subject]
            indices = select_subject_indices(len(record["low"]), split)
            if split in ("train", "val"):
                indices = indices[record["train_ok"][indices]]
            self.samples.extend((subject, int(index)) for index in indices)
        if not self.samples:
            raise RuntimeError(f"No windows available for split={split}")
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        subject, window_index = self.samples[index]
        record = self.subject_data[subject]
        x = record["low"][window_index]
        y = record["rsp"][window_index]
        e = record["event"][window_index]
        norm = float(record["event_norm"][window_index])
        x = instance_minmax_normalize(np.asarray(x, dtype=np.float32)[None, :], (0.0, 1.0))
        y = instance_minmax_normalize(np.asarray(y, dtype=np.float32)[None, :], (-1.0, 1.0))[0]
        x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32).copy())
        y_tensor = torch.from_numpy(np.asarray(y, dtype=np.float32).copy())
        e_tensor = torch.from_numpy(np.asarray(e, dtype=np.float32).copy())
        if self.augment:
            reach = int(round(SHIFT_AUG_SEC * float(record["fs"])))
            shift = random.randint(-reach, reach)
            scale = random.uniform(0.95, 1.05)
            noise_std = random.uniform(0.002, 0.01)
            if shift:
                x_tensor = torch.roll(x_tensor, shifts=shift, dims=-1)
                y_tensor = torch.roll(y_tensor, shifts=shift, dims=-1)
                e_tensor = torch.roll(e_tensor, shifts=shift, dims=-1)
            x_tensor = x_tensor * scale + torch.randn_like(x_tensor) * noise_std
        return (
            x_tensor,
            y_tensor.unsqueeze(0),
            e_tensor.unsqueeze(0),
            torch.tensor(norm, dtype=torch.float32),
        )


def make_train_loader(
    dataset: SubjectWindowDataset,
    batch_size: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def make_eval_loader(dataset: SubjectWindowDataset, batch_size: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


# ---------------------------------------------------------------------------
# v16 Deep-only building blocks (unchanged)
# ---------------------------------------------------------------------------

def choose_group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ResidualConvBlock(nn.Module):
    """v16 depthwise dilated encoder block: GELU(block(x) + x)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        padding = int(dilation) * (int(kernel_size) // 2)
        groups = int(channels)
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        self.norm1 = nn.GroupNorm(channels, channels)
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        self.norm2 = nn.GroupNorm(channels, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.act(self.norm1(self.conv1(x))))
        out = self.drop(self.norm2(self.conv2(out)))
        return self.act(out + x)


class Conv1dExplicitSame(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
    ):
        super().__init__()
        total_pad = int(kernel_size) - 1
        self.pad = nn.ConstantPad1d(
            (total_pad // 2, total_pad - total_pad // 2),
            0.0,
        )
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pad(x))


def make_encoder(channels: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        *[
            ResidualConvBlock(
                channels,
                MODEL_CONFIG["encoder_kernel_size"],
                dilation,
                dropout,
            )
            for dilation in MODEL_CONFIG["encoder_dilations"]
        ]
    )


# ---------------------------------------------------------------------------
# Multi-scale stem
# ---------------------------------------------------------------------------

class StemBranch(nn.Module):
    """v16 stem branch: explicit-same Conv1d -> GroupNorm -> GELU."""

    def __init__(self, stem_channels: int, kernel_size: int):
        super().__init__()
        self.conv = Conv1dExplicitSame(1, stem_channels, kernel_size)
        self.norm = nn.GroupNorm(
            choose_group_count(stem_channels),
            stem_channels,
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


# ---------------------------------------------------------------------------
# Decoder and network
# ---------------------------------------------------------------------------

def make_breath_decoder_trunk(
    channels: int,
    dilations: Sequence[int],
    dropout: float,
) -> nn.Sequential:
    """v16 decoder layers (24 -> 16 -> 8 channels) with dilated convolutions."""
    width = int(channels)
    mids = tuple(MODEL_CONFIG["decoder_mid_channels"])
    kernels = tuple(MODEL_CONFIG["decoder_kernel_sizes"])
    dilation_list = tuple(dilations)
    if not len(kernels) == len(dilation_list) == len(mids):
        raise ValueError("decoder channels, kernels and dilations differ in length")
    layers = []
    # Conv -> GroupNorm -> GELU -> Dropout per layer, as in the v16 decoder.
    for out_channels, kernel, dilation in zip(mids, kernels, dilation_list):
        layers += [
            nn.Conv1d(
                width,
                out_channels,
                kernel,
                padding=dilation * (kernel // 2),
                dilation=dilation,
            ),
            nn.GroupNorm(choose_group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
        width = out_channels
    return nn.Sequential(*layers)


class DeepOnlyV16Decoder(nn.Module):
    """260928 early stem fusion network with the dilated decoder.

    three stem branches -> concatenation (24 channels) -> 1x1 fusion +
    GroupNorm (no GELU) -> depthwise residual encoder -> dilated decoder
    trunk -> waveform head (tanh), the only output. With
    stem_fusion="none" (ablation) the concatenated stem channels feed the
    encoder directly.
    """

    def __init__(
        self,
        stem_fusion: str = "conv1x1",
        dropout: Optional[float] = None,
        decoder_dilations: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        if stem_fusion not in STEM_FUSION_MODES:
            raise ValueError(f"stem_fusion must be one of {STEM_FUSION_MODES}")
        self.stem_fusion = stem_fusion
        stem_channels = int(MODEL_CONFIG["stem_base_channels"])
        hidden = MODEL_CONFIG["hidden_channels"]
        kernel_sizes = tuple(MODEL_CONFIG["stem_kernel_sizes"])
        dropout = float(MODEL_CONFIG["dropout"] if dropout is None else dropout)
        dilations = tuple(
            MODEL_CONFIG["decoder_dilations"]
            if decoder_dilations is None
            else decoder_dilations
        )
        self.stem_base_channels = stem_channels
        self.branch_labels = tuple(f"k{size}" for size in kernel_sizes)
        self.stem_branches = nn.ModuleList(
            [StemBranch(stem_channels, size) for size in kernel_sizes]
        )
        stem_width = stem_channels * len(kernel_sizes)
        if stem_fusion == "conv1x1":
            self.stem_fuse = nn.Sequential(
                nn.Conv1d(stem_width, hidden, 1),
                nn.GroupNorm(choose_group_count(hidden), hidden),
            )
            width = hidden
        else:
            # Ablation: no 1x1 fusion and no GroupNorm after it. Every stem
            # branch already ends in GroupNorm + GELU, so the concatenation
            # is the encoder input.
            self.stem_fuse = nn.Identity()
            width = stem_width
        self.feature_channels = width
        self.encoder = make_encoder(width, dropout)
        self.decoder = make_breath_decoder_trunk(width, dilations, dropout)
        decoder_channels = MODEL_CONFIG["decoder_mid_channels"][-1]
        self.wave_head = nn.Conv1d(decoder_channels, 1, 1)
        # 261006_RRWaveNet_Ensemble had a 1x1 breath-event head here. Its
        # random draws (construction, Kaiming and N(0, 0.01) initialization)
        # are made and discarded so that a seed gives the same initial
        # weights, batch order and dropout as in 261006; the head itself is
        # not part of this model.
        removed_head = nn.Conv1d(decoder_channels, 1, 1)
        self._init_weights()
        nn.init.kaiming_normal_(removed_head.weight, mode="fan_out", nonlinearity="relu")
        nn.init.normal_(removed_head.weight, mean=0.0, std=0.01)
        del removed_head

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def fused_representation(self, x: torch.Tensor) -> torch.Tensor:
        stem = torch.cat([branch(x) for branch in self.stem_branches], dim=1)
        return self.stem_fuse(stem)

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (waveform, post-fusion features)."""
        fused = self.fused_representation(x)
        features = self.decoder(self.encoder(fused))
        return torch.tanh(self.wave_head(features)), fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        waveform, _ = self.forward_with_diagnostics(x)
        return waveform


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Exact v16 loss, training, checkpointing, and audit
# ---------------------------------------------------------------------------

class PearsonLoss(nn.Module):
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        pred = pred.squeeze(1)
        target = target.squeeze(1)
        pred_centered = pred - pred.mean(dim=1, keepdim=True)
        target_centered = target - target.mean(dim=1, keepdim=True)
        covariance = (pred_centered * target_centered).sum(dim=1)
        denominator = torch.sqrt(
            (pred_centered**2).sum(dim=1)
            * (target_centered**2).sum(dim=1)
        ) + 1e-6
        return 1.0 - (covariance / denominator).mean()


class DerivativeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.SmoothL1Loss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        return self.base(
            pred[:, :, 1:] - pred[:, :, :-1],
            target[:, :, 1:] - target[:, :, :-1],
        )


class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_loss = nn.SmoothL1Loss()
        self.corr_loss = PearsonLoss()
        self.shape_loss = DerivativeLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        w_time, w_corr, w_shape = LOSS_WEIGHTS
        return (
            w_time * self.time_loss(pred, target)
            + w_corr * self.corr_loss(pred, target)
            + w_shape * self.shape_loss(pred, target)
        )


class WaveformLoss(nn.Module):
    """The v16 hybrid waveform loss (the 260928 loss), with its parts."""

    def __init__(self):
        super().__init__()
        self.wave_loss = HybridLoss()

    def forward(
        self,
        wave_pred: torch.Tensor,
        wave_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        wave = self.wave_loss(wave_pred, wave_target)
        return wave, {"wave": wave.detach()}


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: WaveformLoss,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """Mean validation loss over the loader."""
    model.eval()
    sums = {"total": 0.0, "wave": 0.0}
    batches = 0
    with torch.no_grad():
        for x, y, _, _ in loader:
            wave = model(x.to(device))
            loss, parts = criterion(wave, y.to(device))
            sums["total"] += float(loss.item())
            for key, value in parts.items():
                sums[key] += float(value.item())
            batches += 1
    if batches == 0:
        return np.nan, {key: np.nan for key in sums}
    means = {key: value / batches for key, value in sums.items()}
    return means["total"], means


def atomic_torch_save(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    if path.exists():
        path.unlink()
    os.replace(temporary, path)


def build_training_audit(history: Sequence[dict], checkpoint: Path) -> dict:
    frame = pd.DataFrame(history)
    required = {"Epoch", "Train_Loss", "Val_Loss"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError(f"Invalid training history for {checkpoint}")
    numeric = frame[["Epoch", "Train_Loss", "Val_Loss"]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise RuntimeError(f"Non-finite loss detected: {checkpoint}")
    best_index = int(numeric["Val_Loss"].idxmin())
    best_row = numeric.loc[best_index]
    final_row = numeric.iloc[-1]
    best_position = int(numeric.index.get_loc(best_index))
    after_best = numeric.iloc[best_position + 1 :]
    val_increase = after_best["Val_Loss"] > best_row["Val_Loss"]
    train_decrease = after_best["Train_Loss"] < best_row["Train_Loss"]
    signature = val_increase & train_decrease
    return {
        "History_Epochs": int(len(numeric)),
        "Best_Epoch": int(best_row["Epoch"]),
        "Final_Epoch": int(final_row["Epoch"]),
        "Best_Train_Loss": float(best_row["Train_Loss"]),
        "Best_Val_Loss": float(best_row["Val_Loss"]),
        "Final_Train_Loss": float(final_row["Train_Loss"]),
        "Final_Val_Loss": float(final_row["Val_Loss"]),
        "Late_Val_Degradation": float(
            final_row["Val_Loss"] - best_row["Val_Loss"]
        ),
        "Generalization_Gap_At_Best": float(
            best_row["Val_Loss"] - best_row["Train_Loss"]
        ),
        "Post_Best_Overfit_Signature_Epochs": int(signature.sum()),
        "Post_Best_Overfit_Signature_Observed": int(signature.any()),
        "Losses_Finite": 1,
        "Best_Checkpoint_Exists": int(checkpoint.exists()),
        "Test_Evaluated_From_Best_Validation_Checkpoint": 1,
        "Model_Selection": "lowest_validation_loss_then_restore_checkpoint",
        "Overfit_Control": "early_stopping_plus_best_validation_checkpoint_restore",
        "Audit_Status": (
            "PASS_BEST_VALIDATION_CHECKPOINT"
            if checkpoint.exists()
            else "FAIL_MISSING_CHECKPOINT"
        ),
    }


def convergence_epoch_95pct(history: Sequence[dict]) -> int:
    """Return the first epoch reaching 95% of the initial-to-best val improvement."""
    frame = pd.DataFrame(history)
    if frame.empty:
        return 0
    values = pd.to_numeric(frame["Val_Loss"], errors="coerce").to_numpy(float)
    epochs = pd.to_numeric(frame["Epoch"], errors="coerce").to_numpy(int)
    finite = np.isfinite(values)
    if not finite.any():
        return 0
    values = values[finite]
    epochs = epochs[finite]
    best_index = int(np.argmin(values))
    initial = float(values[0])
    best = float(values[best_index])
    improvement = initial - best
    if improvement <= 1e-12:
        return int(epochs[best_index])
    threshold = initial - 0.95 * improvement
    reached = np.flatnonzero(values <= threshold)
    if len(reached) == 0:
        return int(epochs[best_index])
    return int(epochs[int(reached[0])])


# ---------------------------------------------------------------------------
# Test-time outputs and diagnostics of the fused representation
# ---------------------------------------------------------------------------

def predict_with_diagnostics(
    model: DeepOnlyV16Decoder,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Predicted waveforms, targets and post-fusion features."""
    model.eval()
    chunks = {
        "predictions": [],
        "targets": [],
        "features": [],
    }
    with torch.no_grad():
        for x, y, _, _ in loader:
            wave, fused = model.forward_with_diagnostics(x.to(device))
            chunks["predictions"].append(wave.squeeze(1).cpu().numpy())
            chunks["targets"].append(y.squeeze(1).numpy())
            chunks["features"].append(fused.cpu().numpy().astype(np.float32))
    if not chunks["predictions"]:
        empty = np.empty((0, 0), dtype=np.float32)
        outputs = {key: empty for key in chunks}
        outputs["features"] = np.empty((0, 0, 0), dtype=np.float32)
        return outputs
    return {
        key: np.concatenate(values).astype(np.float32)
        for key, values in chunks.items()
    }


def feature_representation_summary(features: np.ndarray) -> dict:
    """Summarize the 24-channel stem representation for one held-out subject."""
    result = {metric: np.nan for metric in FEATURE_METRICS}
    result["Feature_N_Windows"] = 0
    result["Feature_N_Samples"] = 0
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] == 0:
        return result
    windows, channels, samples = values.shape
    matrix = np.transpose(values, (1, 0, 2)).reshape(channels, -1)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    if channels < 2 or matrix.shape[1] < 3:
        return result
    matrix = matrix - np.mean(matrix, axis=1, keepdims=True)
    covariance = (matrix @ matrix.T) / max(1, matrix.shape[1] - 1)
    covariance = (covariance + covariance.T) / 2.0
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance), 0.0, None)
    total = float(eigenvalues.sum())
    if total > 1e-12:
        probabilities = eigenvalues / total
        positive = probabilities > 0
        effective_rank = float(
            np.exp(-np.sum(probabilities[positive] * np.log(probabilities[positive])))
        )
        result["Feature_EffectiveRank"] = effective_rank
        result["Feature_EffectiveRank_Normalized"] = effective_rank / channels
        denom = float(np.sum(eigenvalues**2))
        if denom > 1e-12:
            result["Feature_ParticipationRatio"] = float(total**2 / denom)
    std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    denominator = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = covariance / denominator
    correlation = np.where(np.isfinite(correlation), correlation, 0.0)
    off_diagonal = correlation[~np.eye(channels, dtype=bool)]
    if off_diagonal.size:
        result["Feature_OffDiag_SignedMean"] = float(np.mean(off_diagonal))
        result["Feature_OffDiag_AbsMean"] = float(np.mean(np.abs(off_diagonal)))
    result["Feature_N_Windows"] = int(windows)
    result["Feature_N_Samples"] = int(matrix.shape[1])
    return result


# ---------------------------------------------------------------------------
# One LOSOCV fold
# ---------------------------------------------------------------------------

def make_optimizer(model: DeepOnlyV16Decoder, epochs: int, weight_decay: float):
    """v4: AdamW (decoupled weight decay) on every parameter, as 261007."""
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters())}],
        lr=LEARNING_RATE,
        weight_decay=float(weight_decay),
    )
    return optimizer, CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)


def fit_model(
    model: DeepOnlyV16Decoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    min_epochs: int,
    patience: int,
    checkpoint: Path,
    state_path: Optional[Path] = None,
    weight_decay: float = FIXED_WEIGHT_DECAY,
) -> List[dict]:
    """Train with early stopping on the validation loss.

    The best validation state is saved to `checkpoint`. The cosine schedule
    spans `epochs`. With `state_path`, the full training state (weights,
    optimizer, schedule, early-stopping counters, history and the random
    number generators) is saved after every epoch, and an existing state is
    continued from, so an interrupted run resumes exactly where it stopped.
    """
    criterion = WaveformLoss()
    optimizer, scheduler = make_optimizer(model, epochs, weight_decay)
    best_val = np.inf
    patience_counter = 0
    history = []
    start_epoch = 0
    if state_path is not None and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_val = float(state["best_val"])
        patience_counter = int(state["patience_counter"])
        history = list(state["history"])
        start_epoch = int(state["epoch"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if state.get("stopped", False):
            return history
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0.0
        for x, y, _, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            wave = model(x.to(device))
            loss, _ = criterion(wave, y.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.item())
        train_loss /= max(1, len(train_loader))
        val_loss, val_parts = evaluate_loader(model, val_loader, criterion, device)
        if not np.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch + 1}")
        row = {
            "Epoch": epoch + 1,
            "Train_Loss": train_loss,
            "Val_Loss": val_loss,
            "Val_Wave_Loss": val_parts["wave"],
        }
        scheduler.step()
        history.append(row)
        if row["Val_Loss"] < best_val - 1e-4:
            best_val = row["Val_Loss"]
            atomic_torch_save(model.state_dict(), checkpoint)
            patience_counter = 0
        elif epoch + 1 >= min_epochs:
            patience_counter += 1
        stop = epoch + 1 >= min_epochs and patience_counter >= patience
        if state_path is not None:
            atomic_torch_save(
                {
                    "epoch": epoch + 1,
                    "stopped": bool(stop),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_val": best_val,
                    "patience_counter": patience_counter,
                    "history": history,
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None,
                },
                state_path,
            )
        if stop:
            break
    return history


def train_one(
    dataset_key: str,
    spec: WindowSpec,
    test_subject: str,
    subject_data: Dict[str, dict],
    train_subjects: Sequence[str],
    member_root: Path,
    device: torch.device,
    epochs: int,
    min_epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    model_options: ModelOptions,
    save_features: bool = False,
    resume: bool = False,
) -> Tuple[Dict[str, np.ndarray], List[dict], dict, Path, dict]:
    """Train one ensemble member of one LOSOCV fold and predict the held-out subject.

    Validation (v4, as 261007): the last 20% of the kept windows of every
    training subject (temporal); the training windows are the first 80%.
    The best validation state is restored before testing. The training state is
    saved after every epoch; with `resume` an interrupted member continues
    from it, otherwise it starts over.
    """
    set_seed(seed)
    model_root = member_root / "Models"
    curve_root = member_root / "Learning_Curves"
    audit_root = member_root / "Training_Audits"
    prediction_root = member_root / "Predictions"
    for path in (model_root, curve_root, audit_root, prediction_root):
        path.mkdir(parents=True, exist_ok=True)

    tag = safe_tag(test_subject)
    checkpoint = model_root / f"{tag}_best.pth"
    history_path = curve_root / f"{tag}_Learning_Curve.csv"
    audit_path = audit_root / f"{tag}_Training_Audit.csv"
    prediction_path = prediction_root / f"{tag}_test_outputs.npz"
    state_path = model_root / f"{tag}_training_state.pt"
    if not resume and state_path.exists():
        state_path.unlink()

    if str(test_subject) in {str(subject) for subject in train_subjects}:
        raise RuntimeError(f"{test_subject}: the test subject is among the training subjects")
    train_dataset = SubjectWindowDataset(subject_data, train_subjects, "train", True)
    val_dataset = SubjectWindowDataset(subject_data, train_subjects, "val", False)
    test_dataset = SubjectWindowDataset(subject_data, [test_subject], "test", False)
    train_loader = make_train_loader(train_dataset, batch_size, device)
    val_loader = make_eval_loader(val_dataset, batch_size, device)
    test_loader = make_eval_loader(test_dataset, batch_size, device)
    metadata = test_metadata(subject_data, test_subject)

    model = model_options.build().to(device)
    history = fit_model(
        model,
        train_loader,
        val_loader,
        device,
        epochs,
        min_epochs,
        patience,
        checkpoint,
        state_path,
        model_options.weight_decay,
    )
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(history_path, index=False, encoding="utf-8-sig")
    audit = build_training_audit(history, checkpoint)
    audit["Convergence_Epoch_95pct"] = convergence_epoch_95pct(history)
    if audit["Audit_Status"] != "PASS_BEST_VALIDATION_CHECKPOINT":
        raise RuntimeError(f"No valid checkpoint: {checkpoint}")
    audit["Validation_Mode"] = f"temporal (last {VAL_WINDOW_RATIO:.0%} of each training subject)"
    pd.DataFrame([audit]).to_csv(audit_path, index=False, encoding="utf-8-sig")

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    outputs = predict_with_diagnostics(model, test_loader, device)
    features = outputs.pop("features")
    best_row = history_frame.loc[history_frame["Epoch"] == audit["Best_Epoch"]].iloc[0]
    diagnostics = {
        "N_Params": count_parameters(model),
        "Weight_Decay": float(model_options.weight_decay),
        "N_Train_Subjects": len(train_subjects),
        "Validation_Mode": f"temporal (last {VAL_WINDOW_RATIO:.0%} of each training subject)",
        "Train_Windows": len(train_loader.dataset),
        "Val_Windows": len(val_loader.dataset),
        "Val_Wave_Loss_At_Best": float(best_row["Val_Wave_Loss"]),
    }
    diagnostics.update(feature_representation_summary(features))
    arrays = {
        "predictions": outputs["predictions"],
        "targets": outputs["targets"],
        "segment_ids": np.asarray(
            [item["segment_id"] for item in metadata],
            dtype=np.int64,
        ),
        "window_starts": np.asarray(
            [item["start"] for item in metadata],
            dtype=np.int64,
        ),
        "fs": np.asarray(TARGET_FS, dtype=np.int32),
        "input_window_sec": np.asarray(spec.window_sec, dtype=np.float32),
        "input_stride_sec": np.asarray(spec.stride_sec, dtype=np.float32),
        "model_key": np.asarray(model_options.key),
        "seed": np.asarray(seed, dtype=np.int64),
        # v4: the scored reference under every test window (see reference_windows)
        "references": reference_windows(
            subject_data[test_subject],
            metadata,
            int(np.asarray(outputs["predictions"]).reshape(len(metadata), -1).shape[1]),
        ),
    }
    if save_features:
        arrays["feature_representation"] = features.astype(np.float32)
        arrays["feature_representation_location"] = np.asarray(
            "post_stem_fusion"
        )
    np.savez_compressed(prediction_path, **arrays)
    if state_path.exists():
        state_path.unlink()
    del features, arrays, train_loader, val_loader, test_loader
    del model
    release_memory(device)
    return outputs, metadata, audit, prediction_path, diagnostics


# ---------------------------------------------------------------------------
# Timeline reconstruction and direct 60-second RR evaluation
# ---------------------------------------------------------------------------

def safe_pcc(x: np.ndarray, y: np.ndarray) -> float:
    x_arr, _ = sanitize_signal(x)
    y_arr, _ = sanitize_signal(y)
    length = min(len(x_arr), len(y_arr))
    x_arr = x_arr[:length]
    y_arr = y_arr[:length]
    if length < 2:
        return np.nan
    if np.std(x_arr) < 1e-8 or np.std(y_arr) < 1e-8:
        return np.nan
    return float(stats.pearsonr(x_arr, y_arr)[0])


def reconstruct_segment(
    predictions: np.ndarray,
    targets: np.ndarray,
    metadata: Sequence[dict],
    segment_id: int,
    fs: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = [
        index
        for index, item in enumerate(metadata)
        if int(item["segment_id"]) == int(segment_id)
    ]
    if not selected:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
        )
    window_len = int(predictions.shape[1])
    max_end = max(int(metadata[index]["start"]) for index in selected)
    max_end += window_len
    pred_sum = np.zeros(max_end, dtype=np.float64)
    true_sum = np.zeros(max_end, dtype=np.float64)
    coverage = np.zeros(max_end, dtype=np.int32)
    for index in selected:
        start = int(metadata[index]["start"])
        end = start + window_len
        pred = np.asarray(predictions[index], dtype=np.float64)
        true = np.asarray(targets[index], dtype=np.float64)
        pred, _ = sanitize_signal(pred)
        true, _ = sanitize_signal(true)
        pred_sum[start:end] += pred[:window_len]
        true_sum[start:end] += true[:window_len]
        coverage[start:end] += 1
    valid = coverage > 0
    pred_out = np.full(max_end, np.nan, dtype=np.float64)
    true_out = np.full(max_end, np.nan, dtype=np.float64)
    pred_out[valid] = pred_sum[valid] / coverage[valid]
    true_out[valid] = true_sum[valid] / coverage[valid]
    return pred_out, true_out, valid


def contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(left), int(right)) for left, right in changes.reshape(-1, 2)]


REFERENCE_EXCLUSION_REASONS = (
    "ref_structural_invalid",
    "ref_artifact_label",
    "ref_rr_undefined",
    "ref_irregular_cycles",
    "ref_disagreement",
    "ref_out_of_band",
)


def _mean_or_nan(values: Sequence[float]) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else np.nan


def summarize_subject_minutes(frame: pd.DataFrame) -> dict:
    """Subject-level summary of the per-minute evaluation table."""
    summary = {
        "N60": 0,
        "N60_RefValid": 0,
        "Ref_Valid_Ratio": np.nan,
        **{f"N60_Excluded_{reason}": 0 for reason in REFERENCE_EXCLUSION_REASONS},
        "RR_MAE_Wave_FFT": np.nan,
        "RR_Bias_Wave_FFT": np.nan,
        "Wave_PCC_Mean": np.nan,
    }
    if frame.empty:
        return summary
    summary["N60"] = int(len(frame))
    for reason in REFERENCE_EXCLUSION_REASONS:
        summary[f"N60_Excluded_{reason}"] = int(
            (frame["Ref_Exclusion_Reason"] == reason).sum()
        )
    valid = frame[frame["Ref_Valid"].astype(bool)]
    summary["N60_RefValid"] = int(len(valid))
    summary["Ref_Valid_Ratio"] = float(len(valid) / len(frame))
    if valid.empty:
        return summary
    # v4: the ground truth is the FFT rate of the reference in the minute.
    error = valid["Pred_Wave_FFT_RR"] - valid["Ref_RR_FFT"]
    summary.update(
        {
            "RR_MAE_Wave_FFT": _mean_or_nan(valid["AE_Wave_FFT"]),
            "RR_Bias_Wave_FFT": _mean_or_nan(error),
            "Wave_PCC_Mean": _mean_or_nan(valid["Wave_PCC"]),
        }
    )
    return summary


def evaluate_subject_minutes(
    outputs: Dict[str, np.ndarray],
    metadata: Sequence[dict],
    references: Dict[int, dict],
    fs: int,
) -> Tuple[dict, pd.DataFrame]:
    """Score every complete 60 s minute of one held-out subject (waveform only).

    Minutes are non-overlapping 60 s slices of each contiguous run of
    reconstructed windows (overlap-add mean of the window outputs). Per minute:

    * reference validity (v4, every dataset, no expert breath labels): the
      minute of the continuous reference (CO2, impedance or belt after the
      profile's filter) must be structurally usable, have no expert artifact
      span (CapnoBase) and pass the RRest agreement rule. Excluded minutes
      keep a reason. Band and rate range follow the segment's profile;
    * ground truth (v4): the FFT rate of the reference in the minute (largest
      FFT peak within the profile's band, with its f/2, f/3 check), so the
      error compares FFT rates only (GT_Breath_Count is kept for information);
    * breathing rate: largest FFT peak of the predicted waveform within the
      profile's rate band, after the profile's respiratory filter is applied
      to the whole run;
    * waveform agreement: Pearson r of the predicted and target waveforms.
    """
    predictions = outputs["predictions"]
    targets = outputs["targets"]
    if len(predictions) == 0:
        return summarize_subject_minutes(pd.DataFrame()), pd.DataFrame()

    eval_len = int(round(EVAL_WINDOW_SEC * fs))
    rows = []
    for segment_id in sorted({int(item["segment_id"]) for item in metadata}):
        pred_series, true_series, coverage = reconstruct_segment(
            predictions, targets, metadata, segment_id, fs
        )
        reference = references[segment_id]
        ref_signal = reference["signal"]
        ref_breaths = reference["breaths"]
        ref_structural = reference["structural_valid"]
        profile = reference["profile"]
        rr_band = profile["rr_band_bpm"]
        subharmonic = profile["fft_subharmonic_check"]
        for run_index, (run_start, run_end) in enumerate(
            contiguous_runs(coverage),
            start=1,
        ):
            if run_end - run_start < eval_len:
                continue
            minute_starts = list(range(run_start, run_end - eval_len + 1, eval_len))
            wave_run = respiratory_filter(
                pred_series[run_start:run_end], fs, reference["band_hz"], profile
            )
            for local_index, start in enumerate(minute_starts, start=1):
                end = start + eval_len
                # Reference validity (v4): the RRest rule on the reference for
                # every dataset; expert breath labels (CapnoBase) are only kept
                # for information (Ref_RR_Label, GT_Breath_Count).
                in_minute = (ref_breaths >= start) & (ref_breaths < end)
                gt_count = int(in_minute.sum())
                minute_labels = ref_breaths[in_minute]
                label_rr = (
                    float(60.0 * fs / np.mean(np.diff(minute_labels)))
                    if reference["label_based"] and len(minute_labels) >= 2
                    else np.nan
                )
                structural = float(np.mean(ref_structural[start:end]))
                ref_artifact = (
                    float(np.mean(reference["artifact_mask"][start:end]))
                    if reference.get("artifact_mask") is not None
                    else 0.0
                )
                ppg_artifact = (
                    float(np.mean(reference["ppg_artifact_mask"][start:end]))
                    if reference.get("ppg_artifact_mask") is not None
                    else 0.0
                )
                _, _, ref_rr_cto, _ = count_orig_breaths(ref_signal[start:end], fs)
                ref_rr_fft = fft_rr_bpm(ref_signal[start:end], fs, rr_band, subharmonic)
                if structural < MIN_USABLE_PROPORTION:
                    ref_valid, reason = False, "ref_structural_invalid"
                elif ref_artifact > 0.0:
                    # Expert-labelled reference artifact: breaths inside it
                    # may be unlabelled, so the minute has no ground truth.
                    ref_valid, reason = False, "ref_artifact_label"
                else:
                    ref_valid, reason, _, _ = reference_agreement(
                        ref_signal[start:end], fs, rr_band, subharmonic
                    )

                # Breathing rate of the predicted waveform. The f/2, f/3 check
                # is for capnogram references; on predicted waveforms it
                # halved fast rates, so it is not used here.
                wave_fft = fft_rr_bpm(
                    wave_run[start - run_start : end - run_start],
                    fs,
                    rr_band,
                    False,
                )
                rows.append(
                    {
                        "Segment_ID": segment_id,
                        "Coverage_Run_Index": run_index,
                        "RR_Window_Index": local_index,
                        "RR_Window_Start_Sec": start / float(fs),
                        "RR_Window_End_Sec": end / float(fs),
                        "Ref_Valid": bool(ref_valid),
                        "Ref_Exclusion_Reason": reason,
                        "Ref_Structural_Fraction": structural,
                        "Ref_Artifact_Label_Fraction": ref_artifact,
                        "PPG_Artifact_Label_Fraction": ppg_artifact,
                        "Ref_RR_CtO": ref_rr_cto,
                        "Ref_RR_FFT": ref_rr_fft,
                        "Ref_RR_Label": label_rr,
                        "GT_Source": "reference_fft",
                        "GT_Breath_Count": gt_count,
                        "Pred_Wave_FFT_RR": wave_fft,
                        "AE_Wave_FFT": abs(wave_fft - ref_rr_fft)
                        if np.isfinite(wave_fft) and np.isfinite(ref_rr_fft)
                        else np.nan,
                        "Wave_PCC": safe_pcc(true_series[start:end], pred_series[start:end]),
                    }
                )
    frame = pd.DataFrame(rows)
    return summarize_subject_minutes(frame), frame


# ---------------------------------------------------------------------------
# Statistics, plots, and output tables
# ---------------------------------------------------------------------------

def safe_pvalue(function, x: np.ndarray, y: np.ndarray) -> float:
    try:
        if len(x) < 2 or len(y) < 2:
            return np.nan
        if np.allclose(np.asarray(x, dtype=float), np.asarray(y, dtype=float)):
            return 1.0
        return float(function(x, y).pvalue)
    except Exception:
        return np.nan


def bh_fdr(values: Sequence[float]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    output = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return output
    raw = values[finite]
    order = np.argsort(raw)
    ranked = raw[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    output[finite] = restored
    return output


MINUTE_KEY = ["Subject", "Segment_ID", "RR_Window_Start_Sec"]


def scored_minutes(frame: pd.DataFrame) -> pd.DataFrame:
    """Reference-valid minutes with the FFT rate error (breaths/min); v4: the
    ground truth is the FFT rate of the reference (Ref_RR_FFT)."""
    if frame.empty:
        return frame.copy()
    valid = frame[frame["Ref_Valid"].astype(bool)].copy()
    valid["Subject"] = valid["Subject"].astype(str)
    valid["GT_RR"] = pd.to_numeric(valid["Ref_RR_FFT"], errors="coerce")
    valid["FFT_RR"] = pd.to_numeric(valid["Pred_Wave_FFT_RR"], errors="coerce")
    valid["FFT_Error"] = valid["FFT_RR"] - valid["GT_RR"]
    valid["FFT_AE"] = valid["FFT_Error"].abs()
    return valid


def sd(values) -> float:
    """Sample SD (ddof=1) of the finite values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if values.size > 1 else np.nan


def fft_davies_metrics(minutes: pd.DataFrame) -> dict:
    """FFT metrics over all minutes and the Davies & Mandic (2022) medians.

    mAE: median absolute error over all minutes; mMAE: median over subjects
    of each subject's mean absolute error. Every mean comes with its SD
    (ddof=1): FFT_MAE_SD and FFT_Bias_SD over the minutes (LoA = bias +- 1.96
    SD), FFT_Subject_MAE_SD over the subjects, Wave_PCC_SD over the minutes.
    Minutes without an FFT peak are counted in N_Minutes_No_FFT and left out
    of the error statistics.
    """
    result = {"N_Subjects": 0, "N_Minutes": 0, "N_Minutes_No_FFT": 0}
    result.update({metric: np.nan for metric in SUMMARY_METRICS})
    if minutes.empty:
        return result
    pcc = pd.to_numeric(minutes["Wave_PCC"], errors="coerce").dropna()
    if len(pcc):
        result["Wave_PCC_Mean"] = float(pcc.mean())
        result["Wave_PCC_SD"] = sd(pcc)
        result["Wave_PCC_Median"] = float(pcc.median())
    have = minutes[np.isfinite(minutes["FFT_AE"])]
    result["N_Minutes"] = int(len(minutes))
    result["N_Minutes_No_FFT"] = int(len(minutes) - len(have))
    if have.empty:
        return result
    errors = have["FFT_Error"].to_numpy(dtype=float)
    absolute = np.abs(errors)
    subject_mae = have.groupby("Subject")["FFT_AE"].mean()
    error_sd = sd(errors)
    result.update(
        {
            "N_Subjects": int(subject_mae.size),
            "FFT_MAE": float(np.mean(absolute)),
            "FFT_MAE_SD": sd(absolute),
            "FFT_RMSE": float(np.sqrt(np.mean(errors**2))),
            "FFT_Bias": float(np.mean(errors)),
            "FFT_Bias_SD": error_sd,
            "FFT_LoA_Lower": float(np.mean(errors) - 1.96 * error_sd),
            "FFT_LoA_Upper": float(np.mean(errors) + 1.96 * error_sd),
            "FFT_Pearson_r": safe_pcc(
                have["FFT_RR"].to_numpy(dtype=float),
                have["GT_RR"].to_numpy(dtype=float),
            ),
            "FFT_Within_1_BPM_Pct": float(np.mean(absolute <= 1.0) * 100.0),
            "FFT_Within_2_BPM_Pct": float(np.mean(absolute <= 2.0) * 100.0),
            "FFT_Subject_MAE_Mean": float(subject_mae.mean()),
            "FFT_Subject_MAE_SD": sd(subject_mae),
            "Davies_mAE": float(np.median(absolute)),
            "Davies_mAE_Q1": float(np.percentile(absolute, 25)),
            "Davies_mAE_Q3": float(np.percentile(absolute, 75)),
            "Davies_mMAE": float(subject_mae.median()),
            "Davies_mMAE_Q1": float(subject_mae.quantile(0.25)),
            "Davies_mMAE_Q3": float(subject_mae.quantile(0.75)),
        }
    )
    return result


SUMMARY_METRICS = (
    "FFT_MAE",
    "FFT_MAE_SD",
    "FFT_RMSE",
    "FFT_Bias",
    "FFT_Bias_SD",
    "FFT_LoA_Lower",
    "FFT_LoA_Upper",
    "FFT_Pearson_r",
    "FFT_Within_1_BPM_Pct",
    "FFT_Within_2_BPM_Pct",
    "FFT_Subject_MAE_Mean",
    "FFT_Subject_MAE_SD",
    "Davies_mAE",
    "Davies_mAE_Q1",
    "Davies_mAE_Q3",
    "Davies_mMAE",
    "Davies_mMAE_Q1",
    "Davies_mMAE_Q3",
    "Wave_PCC_Mean",
    "Wave_PCC_SD",
    "Wave_PCC_Median",
)


def subject_errors(minutes: pd.DataFrame) -> pd.Series:
    """Per-subject FFT MAE; members are averaged per subject first."""
    have = minutes[np.isfinite(minutes["FFT_AE"])]
    if "Member" in have.columns:
        return have.groupby(["Member", "Subject"])["FFT_AE"].mean().groupby("Subject").mean()
    return have.groupby("Subject")["FFT_AE"].mean()


def minute_errors(minutes: pd.DataFrame) -> pd.Series:
    """Per-minute absolute FFT error; members are averaged per minute."""
    have = minutes[np.isfinite(minutes["FFT_AE"])]
    return have.groupby(MINUTE_KEY)["FFT_AE"].mean()


def paired_comparison(full: pd.DataFrame, other: pd.DataFrame) -> dict:
    """Final model vs another model: per-subject and per-minute Wilcoxon tests
    (means with their SD)."""
    a, b = subject_errors(full), subject_errors(other)
    subjects = a.index.intersection(b.index)
    sa, sb = a.loc[subjects].to_numpy(float), b.loc[subjects].to_numpy(float)
    ma, mb = minute_errors(full), minute_errors(other)
    keys = ma.index.intersection(mb.index)
    xa, xb = ma.loc[keys].to_numpy(float), mb.loc[keys].to_numpy(float)
    difference = sb - sa
    return {
        "N_Subjects_Paired": int(len(subjects)),
        "Subject_MAE_Final": float(np.mean(sa)) if len(sa) else np.nan,
        "Subject_MAE_Final_SD": sd(sa),
        "Subject_MAE_Other": float(np.mean(sb)) if len(sb) else np.nan,
        "Subject_MAE_Other_SD": sd(sb),
        "Subject_MAE_Diff_Other_minus_Final": float(np.mean(difference))
        if len(difference)
        else np.nan,
        "Subject_MAE_Diff_SD": sd(difference),
        "N_Subjects_Final_Better": int(np.sum(difference > 1e-9)),
        "N_Subjects_Other_Better": int(np.sum(difference < -1e-9)),
        "N_Subjects_Tied": int(np.sum(np.abs(difference) <= 1e-9)),
        "Subject_Wilcoxon_p": safe_pvalue(stats.wilcoxon, sa, sb),
        "N_Minutes_Paired": int(len(keys)),
        "Minute_MAE_Final": float(np.mean(xa)) if len(xa) else np.nan,
        "Minute_MAE_Final_SD": sd(xa),
        "Minute_MAE_Other": float(np.mean(xb)) if len(xb) else np.nan,
        "Minute_MAE_Other_SD": sd(xb),
        "Minute_Wilcoxon_p": safe_pvalue(stats.wilcoxon, xa, xb),
    }


def per_subject_table(minutes: pd.DataFrame) -> pd.DataFrame:
    """Every subject: minutes, median true and predicted rate, MAE, bias and
    waveform PCC, each mean with its SD over the subject's minutes."""
    have = minutes[np.isfinite(minutes["FFT_AE"])]
    if have.empty:
        return pd.DataFrame()
    if "Member" in have.columns:
        have = have.groupby(["Subject", *MINUTE_KEY[1:]], as_index=False).agg(
            GT_RR=("GT_RR", "first"),
            FFT_RR=("FFT_RR", "mean"),
            FFT_Error=("FFT_Error", "mean"),
            FFT_AE=("FFT_AE", "mean"),
            Wave_PCC=("Wave_PCC", "mean"),
        )
    return (
        have.groupby("Subject")
        .agg(
            N_Minutes=("FFT_AE", "size"),
            GT_RR_Median=("GT_RR", "median"),
            FFT_RR_Median=("FFT_RR", "median"),
            FFT_MAE=("FFT_AE", "mean"),
            FFT_MAE_SD=("FFT_AE", "std"),
            FFT_Bias=("FFT_Error", "mean"),
            FFT_Bias_SD=("FFT_Error", "std"),
            Wave_PCC_Mean=("Wave_PCC", "mean"),
            Wave_PCC_SD=("Wave_PCC", "std"),
        )
        .reset_index()
    )


def save_summary_figures(
    summary_root: Path,
    dataset_label: str,
    spec: WindowSpec,
    rows: Sequence[Tuple[str, pd.DataFrame]],
) -> None:
    """Per-subject FFT MAE of every model, and the full model's per-subject
    median rates against the reference (Davies & Mandic, Fig. 3b)."""
    figure_root = summary_root / "Figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_label}_{spec.name}"
    labels, values = [], []
    for label, minutes in rows:
        errors = subject_errors(minutes)
        if errors.size:
            labels.append(label)
            values.append(errors.to_numpy(float))
    if values:
        fig, axis = plt.subplots(figsize=(max(6.0, 1.6 * len(values)), 4.5))
        axis.boxplot(values, showfliers=False)
        for position, data in enumerate(values, start=1):
            jitter = np.random.default_rng(position).uniform(-0.12, 0.12, len(data))
            axis.scatter(position + jitter, data, s=10, alpha=0.6, color="#4c78a8")
        axis.set_xticks(range(1, len(labels) + 1))
        axis.set_xticklabels(labels, rotation=20, ha="right")
        axis.set_ylabel("Per-subject FFT MAE (breaths/min)")
        axis.set_title(f"{dataset_label}, {spec.label}")
        fig.tight_layout()
        fig.savefig(figure_root / f"{stem}_subject_fft_mae.png", dpi=150)
        plt.close(fig)
    if rows:
        table = per_subject_table(rows[0][1])
        if not table.empty:
            fig, axis = plt.subplots(figsize=(4.8, 4.8))
            low = float(min(table["GT_RR_Median"].min(), table["FFT_RR_Median"].min()))
            high = float(max(table["GT_RR_Median"].max(), table["FFT_RR_Median"].max()))
            axis.plot([low, high], [low, high], color="#888888", linewidth=1)
            axis.scatter(table["GT_RR_Median"], table["FFT_RR_Median"], s=18, color="#4c78a8")
            axis.set_xlabel("Reference median rate (breaths/min)")
            axis.set_ylabel("Predicted median rate (breaths/min)")
            axis.set_title(f"{dataset_label}: {rows[0][0]}")
            fig.tight_layout()
            fig.savefig(figure_root / f"{stem}_subject_median_rate.png", dpi=150)
            plt.close(fig)


def write_results_excel(path: Path, sheets: Dict[str, pd.DataFrame]) -> Path:
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, index=False, sheet_name=name[:31])
    except Exception as exc:
        warnings.warn(f"Excel export failed: {exc}")
    return path


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def write_quality_report(
    quality_root: Path,
    dataset_label: str,
    subject_data: Dict[str, dict],
) -> None:
    rows = []
    quality_root.mkdir(parents=True, exist_ok=True)
    all_window_rows = []
    for subject, record in subject_data.items():
        quality = pd.DataFrame(record["quality"])
        candidate = len(quality)
        kept = int(quality["Kept"].sum()) if not quality.empty else 0
        train_ok = int(quality["Train_OK"].sum()) if not quality.empty else 0
        row = {
            "Dataset": dataset_label,
            "Subject": subject,
            "Candidate_Windows": candidate,
            "Kept_Windows": kept,
            "Kept_Ratio": float(kept / candidate) if candidate else np.nan,
            "Train_OK_Windows": train_ok,
            "Train_OK_Ratio_Of_Kept": float(train_ok / kept) if kept else np.nan,
            "Reference_Breaths": int(
                sum(len(ref["breaths"]) for ref in record["references"].values())
            ),
            **record["reference_diagnostics"],
            "Window_Sec": record["window_sec"],
            "Stride_Sec": record["stride_sec"],
        }
        rows.append(row)
        if not quality.empty:
            quality.insert(0, "Subject", subject)
            all_window_rows.append(quality)
    pd.DataFrame(rows).to_csv(
        quality_root / f"{dataset_label}_subject_quality.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if all_window_rows:
        pd.concat(all_window_rows, ignore_index=True).to_csv(
            quality_root / f"{dataset_label}_window_quality.csv",
            index=False,
            encoding="utf-8-sig",
        )


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)!r}")


def build_manifest(
    args: argparse.Namespace,
    results_root: Path,
    device: torch.device,
    variants: Sequence[Variant],
    window_specs: Sequence[WindowSpec],
    dataset_keys: Sequence[str],
    weight_decay_record: dict,
) -> dict:
    return {
        "script": str(Path(__file__).resolve()),
        "results_root": str(results_root),
        "device": str(device),
        "model": {
            "path": (
                "raw PPG (min-max per window) -> 3 stem branches (kernels "
                f"{list(MODEL_CONFIG['stem_kernel_sizes'])} samples at {TARGET_FS} Hz, "
                f"{MODEL_CONFIG['stem_base_channels']} filters, GroupNorm, GELU) -> "
                "1x1 fusion + GroupNorm -> depthwise residual encoder (kernel "
                f"{MODEL_CONFIG['encoder_kernel_size']}, dilations "
                f"{list(MODEL_CONFIG['encoder_dilations'])}) -> decoder "
                f"(channels {list(MODEL_CONFIG['decoder_mid_channels'])}, kernels "
                f"{list(MODEL_CONFIG['decoder_kernel_sizes'])}, dilations "
                f"{list(MODEL_CONFIG['decoder_dilations'])}) -> waveform head (tanh), "
                "no breath-event head"
            ),
            "identity_channel": False,
            "gating": False,
            "model_config": MODEL_CONFIG,
            "model_fs": TARGET_FS,
        },
        "variants": {
            variant.name: {
                "label": variant.label,
                "model_key": variant.options.key,
                "model_label": variant.options.label,
                "max_epochs": variant.epochs,
                "parameters": count_parameters(variant.options.build()),
            }
            for variant in variants
        },
        "final_model": {
            "model": f"one model (m{SELECTION_MEMBER}) per fold, weight decay fixed",
            "ensemble": "none",
            "weight_decay_selection": "none (fixed value, see weight_decay)",
            "seed": f"stable_seed('261006-ensemble-member', window, dataset, subject, {SELECTION_MEMBER}), "
                    "as m0 of 261007 and 261013",
        },
        "weight_decay": {
            "value": float(variants[0].options.weight_decay),
            "applied_to": "every parameter (AdamW, decoupled), as 261007",
            "how_fixed": weight_decay_record,
        },
        "subjects_reported_also_without": {
            DATASET_CONFIGS[key]["label"]: list(REPORT_EXCLUDED_SUBJECTS.get(key, ())) for key in dataset_keys
        },
        "subjects_removed": {
            DATASET_CONFIGS[key]["label"]: list(EXCLUDED_SUBJECTS.get(key, ())) for key in dataset_keys
        },
        "training": {
            "min_epochs": args.min_epochs,
            "patience": args.patience,
            "epoch_cap": args.epoch_cap,
            "batch_size": args.batch_size,
            "learning_rate": LEARNING_RATE,
            "weight_decay": f"{variants[0].options.weight_decay:g}, fixed (see weight_decay)",
            "loss": "v16 hybrid waveform loss (SmoothL1, Pearson, derivative)",
            "loss_weights": list(LOSS_WEIGHTS),
            "validation": (
                f"temporal (261007): the last {VAL_WINDOW_RATIO:.0%} of the kept windows of every training "
                "subject, best checkpoint"
            ),
            "window_jitter": f"shift up to {SHIFT_AUG_SEC} s, gain 0.95-1.05, noise 0.002-0.01",
            "speed_augmentation": False,
            "rate_balanced_sampling": False,
        },
        "evaluation": {
            "unit": f"complete {EVAL_WINDOW_SEC:g} s minutes with a valid reference",
            "rate_estimate": "largest FFT peak of the predicted waveform",
            "waveform_agreement": "Pearson r of predicted and target waveform per minute",
            "ground_truth": ("FFT rate of the reference in the minute (largest FFT peak within the band of the "
                             "profile, capnography_wide_rr with the f/2, f/3 check); AE = |predicted FFT rate - "
                             "reference FFT rate|"),
            "fft_metrics": list(SUMMARY_METRICS),
            "davies_mandic_2022": "mAE = median minute AE, mMAE = median subject MAE",
            "subjects_excluded": ("none removed (every subject trained and scored); summary rows with every "
                                  "subject and without the MAE issue subjects (subjects_reported_also_without)"),
            "minute_selection": ("RRest rule on the reference (count-orig and FFT rate within 2 breaths/min, "
                                 "75% clean cycles, rate in band), structural quality, CapnoBase artifact spans; "
                                 "no expert breath labels"),
            "smart_fusion": "not used",
        },
        "processing": ("v4: that of 261007 - BIDMC and STEAM2 adult_fixed_band (0.1-0.5 Hz, reference sign from the "
                       "zero-lag correlation with the PPG), CapnoBase capnography_wide_rr with the expert breath "
                       "labels for the training target and the training-window quality and its artifact spans"),
        "analysis_profiles": {
            DATASET_CONFIGS[key]["label"]: {
                "profile": DATASET_CONFIGS[key]["profile"],
                **ANALYSIS_PROFILES[DATASET_CONFIGS[key]["profile"]],
            }
            for key in dataset_keys
        },
        "data_paths": {
            DATASET_CONFIGS[key]["label"]: {
                field: DATASET_CONFIGS[key][field]
                for field in ("data_path", "ppg_dir", "rsp_dir")
                if field in DATASET_CONFIGS[key]
            }
            for key in dataset_keys
        },
        "window_conditions": [spec.name for spec in window_specs],
        "datasets": [DATASET_CONFIGS[key]["label"] for key in dataset_keys],
        "cross_validation": "Leave-One-Subject-Out; each subject is held out once",
    }


def condition_root(results_root: Path, variant: str, spec: WindowSpec, dataset_key: str) -> Path:
    return (
        results_root
        / variant
        / f"{spec.order:02d}_{spec.name}"
        / DATASET_CONFIGS[dataset_key]["label"]
    )


def member_seed(spec: WindowSpec, dataset_key: str, subject: str, member: int) -> int:
    # Final version: unchanged, so m0 is the same model as in 261013 (the name is that of 261006).
    return stable_seed("261006-ensemble-member", spec.name, dataset_key, subject, member)


def member_paths(root: Path, subject: str, member: int) -> Tuple[Path, Path, Path]:
    tag = safe_tag(subject)
    summaries = root / "Fold_Summaries"
    return (
        summaries / f"{tag}_m{member}_summary.json",
        summaries / f"{tag}_m{member}_RR60s_windows.csv",
        root / "Members" / f"m{member}" / "Predictions" / f"{tag}_test_outputs.npz",
    )


def read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def expected_profile(dataset_label: str) -> Optional[str]:
    for config in DATASET_CONFIGS.values():
        if config["label"] == dataset_label:
            return config["profile"]
    return None


def member_done(root: Path, variant: Variant, subject: str, member: int, epochs: int) -> bool:
    """A member is reused only when it was trained with the same model, epochs
    and analysis profile (target handling) of its dataset; summaries written
    before the profile was recorded count as adult_fixed_band."""
    summary_path, window_path, prediction_path = member_paths(root, subject, member)
    summary = read_json(summary_path)
    return bool(
        summary is not None
        and summary.get("Model") == variant.options.key
        and int(summary.get("Max_Epochs", -1)) == int(epochs)
        and summary.get("Analysis_Profile", "adult_fixed_band") == expected_profile(summary.get("Dataset", ""))
        and summary.get("Inference", INFERENCE_PROTOCOL) == INFERENCE_PROTOCOL
        and window_path.exists()
        and prediction_path.exists()
    )


def run_member(
    args: argparse.Namespace,
    results_root: Path,
    variant: Variant,
    spec: WindowSpec,
    dataset_key: str,
    subject_data: Dict[str, dict],
    subjects: Sequence[str],
    test_subject: str,
    member: int,
    device: torch.device,
) -> Optional[dict]:
    """Train and score one member of one fold; returns its summary."""
    root = condition_root(results_root, variant.name, spec, dataset_key)
    summary_path, window_path, _ = member_paths(root, test_subject, member)
    epochs = variant.epochs if args.epoch_cap is None else min(variant.epochs, args.epoch_cap)
    if args.resume and member_done(root, variant, test_subject, member, epochs):
        return None
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_label = DATASET_CONFIGS[dataset_key]["label"]
    seed = member_seed(spec, dataset_key, test_subject, member)
    train_subjects = [subject for subject in subjects if subject != test_subject]
    start_time = time.time()
    outputs, metadata, audit, prediction_path, diagnostics = train_one(
        dataset_key,
        spec,
        test_subject,
        subject_data,
        train_subjects,
        root / "Members" / f"m{member}",
        device,
        epochs,
        args.min_epochs,
        args.patience,
        args.batch_size,
        seed,
        variant.options,
        args.save_features,
        args.resume,
    )
    summary, window_frame = evaluate_subject_minutes(
        outputs,
        metadata,
        subject_data[test_subject]["references"],
        TARGET_FS,
    )
    del outputs
    summary.update(
        {
            "Dataset": dataset_label,
            "Subject": str(test_subject),
            "Variant": variant.name,
            "Member": int(member),
            "Seed": int(seed),
            "LOSO_Fold_Index": subjects.index(test_subject) + 1,
            "Window_Config": spec.name,
            "Model": variant.options.key,
            "Model_Label": variant.options.label,
            "Analysis_Profile": DATASET_CONFIGS[dataset_key]["profile"],
            "Inference": INFERENCE_PROTOCOL,
            "Max_Epochs": int(epochs),
            "Best_Val_Loss": audit["Best_Val_Loss"],
            "Best_Epoch": audit["Best_Epoch"],
            "Convergence_Epoch_95pct": audit["Convergence_Epoch_95pct"],
            "History_Epochs": audit["History_Epochs"],
            "Generalization_Gap_At_Best": audit["Generalization_Gap_At_Best"],
            "Elapsed_Sec": time.time() - start_time,
            "Prediction_File": str(prediction_path),
            "Fold_Source": "trained by this code",
        }
    )
    summary.update(diagnostics)
    summary.update(subject_data[test_subject]["reference_diagnostics"])
    if not window_frame.empty:
        window_frame.insert(0, "Member", int(member))
        window_frame.insert(0, "Variant", variant.name)
        window_frame.insert(0, "Subject", str(test_subject))
        window_frame.insert(0, "Dataset", dataset_label)
    window_frame.to_csv(window_path, index=False, encoding="utf-8-sig")
    # Written last: its presence marks the member as complete.
    summary_path.write_text(
        json.dumps(summary, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return summary


def epoch_limit(args: argparse.Namespace, variant: Variant) -> int:
    return variant.epochs if args.epoch_cap is None else min(variant.epochs, args.epoch_cap)


# Results of a run in PROJECT_ROOT (the code and other files there are never moved).
RESULT_ITEMS = ("Data_Quality", "Summary")
# v4: also the Processing_v3 / Processing_261007 folders of the earlier v4 (two processings).
RESULT_PREFIXES = ("full_wd", "failed_members", "run_manifest", "Processing_")


def start_fresh(results_root: Path) -> None:
    """Revised version (fresh training): results of an earlier version of this code (no code_version.json of
    CODE_VERSION) are moved to Replaced_<date_time> before training, so no fold is reused or resumed from them."""
    marker = results_root / "code_version.json"
    if (read_json(marker) or {}).get("Code_Version") == CODE_VERSION:
        return
    items = sorted(
        path for path in results_root.iterdir()
        if path.name in RESULT_ITEMS or path.name.startswith(RESULT_PREFIXES)
    )
    if items:
        backup = results_root / f"Replaced_{time.strftime('%Y%m%d_%H%M%S')}"
        backup.mkdir(parents=True, exist_ok=True)
        for item in items:
            shutil.move(str(item), str(backup / item.name))
        print(f"Results of an earlier version moved to {backup} ({', '.join(item.name for item in items)}); "
              "every fold is trained anew.")
    marker.write_text(
        json.dumps({"Code_Version": CODE_VERSION, "Started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2),
        encoding="utf-8",
    )


def fold_done(
    args: argparse.Namespace,
    results_root: Path,
    variants: Sequence[Variant],
    spec: WindowSpec,
    dataset_key: str,
    subject: str,
) -> bool:
    """Revised version: the one model (m0) of the fold, with the fixed weight decay (v4: that of 261007)."""
    variant = variants[0]
    return member_done(condition_root(results_root, variant.name, spec, dataset_key), variant, subject,
                       SELECTION_MEMBER, epoch_limit(args, variant))


def stored_member_results(
    results_root: Path,
    variants: Sequence[Variant],
    spec: WindowSpec,
    dataset_key: str,
) -> bool:
    """Final version: whether member summaries of the dataset are stored (whatever made them)."""
    return any(
        any((condition_root(results_root, variant.name, spec, dataset_key) / "Fold_Summaries").glob("*_m*_summary.json"))
        for variant in variants
    )


def run_fold(
    args: argparse.Namespace,
    results_root: Path,
    variants: Sequence[Variant],
    spec: WindowSpec,
    dataset_key: str,
    subject_data: Dict[str, dict],
    subjects: Sequence[str],
    test_subject: str,
    device: torch.device,
) -> Optional[dict]:
    """One LOSOCV fold. Revised version: one model (m0) with the fixed weight
    decay (v4: 5e-5 of 261007, temporal validation), trained once (no weight
    decay selection, no members m1.., no ensemble)."""
    label = DATASET_CONFIGS[dataset_key]["label"]
    variant = variants[0]
    summary = run_member(args, results_root, variant, spec, dataset_key, subject_data, subjects,
                         test_subject, SELECTION_MEMBER, device)
    if summary is not None:
        print(
            f"[{time.strftime('%H:%M:%S')}] {label} {test_subject} wd {variant.options.weight_decay:g}: "
            f"val loss {summary['Best_Val_Loss']:.4f}, FFT MAE={summary['RR_MAE_Wave_FFT']:.3f}, PCC="
            f"{summary['Wave_PCC_Mean']:.3f}, best epoch {summary['Best_Epoch']}/{summary['History_Epochs']}, "
            f"{summary['Elapsed_Sec'] / 60.0:.1f} min"
        )
    return summary


def rescore_fold(
    args: argparse.Namespace,
    source_root: Path,
    results_root: Path,
    variant: Variant,
    spec: WindowSpec,
    dataset_key: str,
    subject_data: Dict[str, dict],
    subjects: Sequence[str],
    test_subject: str,
) -> Optional[dict]:
    """v4: the stored m0 model of one fold of the 261007 run, scored by this code without training.

    The training of this code is that of 261007 m0 (same data, seed and settings), so its stored model is the
    model of this fold. It is used only when its test predictions lie on exactly the test windows of this code
    (number, segments and starts); its model, learning curve and training audit are copied, its recorded training
    (time, epochs, windows) kept. Returns the fold summary, or None (the fold is then trained).
    """
    label = DATASET_CONFIGS[dataset_key]["label"]
    source = condition_root(source_root, args.rescore_variant, spec, dataset_key)
    source_summary, _, source_prediction = member_paths(source, test_subject, SELECTION_MEMBER)
    stored = read_json(source_summary)
    if stored is None or not source_prediction.is_file():
        print(f"{label} {test_subject}: no stored 261007 m0 in {source}; this fold is trained")
        return None
    metadata = test_metadata(subject_data, test_subject)
    with np.load(source_prediction, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    same_windows = (
        "predictions" in arrays
        and len(arrays["predictions"]) == len(metadata)
        and np.array_equal(arrays.get("segment_ids"), [item["segment_id"] for item in metadata])
        and np.array_equal(arrays.get("window_starts"), [item["start"] for item in metadata])
    )
    if not same_windows:
        print(f"{label} {test_subject}: the stored 261007 test windows differ from this code's; this fold is trained")
        return None
    seed = member_seed(spec, dataset_key, test_subject, SELECTION_MEMBER)
    root = condition_root(results_root, variant.name, spec, dataset_key)
    summary_path, window_path, prediction_path = member_paths(root, test_subject, SELECTION_MEMBER)
    member_root = root / "Members" / f"m{SELECTION_MEMBER}"
    tag = safe_tag(test_subject)
    for folder, name in (("Models", f"{tag}_best.pth"), ("Learning_Curves", f"{tag}_Learning_Curve.csv"),
                         ("Training_Audits", f"{tag}_Training_Audit.csv")):
        origin = source / "Members" / f"m{SELECTION_MEMBER}" / folder / name
        if origin.is_file():
            (member_root / folder).mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, member_root / folder / name)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    width = int(np.asarray(arrays["predictions"]).reshape(len(metadata), -1).shape[1])
    arrays["references"] = reference_windows(subject_data[test_subject], metadata, width)
    np.savez_compressed(prediction_path, **arrays)
    summary, window_frame = evaluate_subject_minutes(
        {"predictions": arrays["predictions"], "targets": arrays["targets"]},
        metadata,
        subject_data[test_subject]["references"],
        TARGET_FS,
    )
    summary.update(
        {
            "Dataset": label,
            "Subject": str(test_subject),
            "Variant": variant.name,
            "Member": SELECTION_MEMBER,
            "Seed": stored.get("Seed", seed),
            "Seed_Matches_This_Code": bool(stored.get("Seed") == seed),
            "LOSO_Fold_Index": list(subjects).index(test_subject) + 1,
            "Window_Config": spec.name,
            "Model": variant.options.key,
            "Model_Label": variant.options.label,
            "Analysis_Profile": DATASET_CONFIGS[dataset_key]["profile"],
            "Inference": INFERENCE_PROTOCOL,
            "Max_Epochs": int(epoch_limit(args, variant)),
            "Best_Val_Loss": stored.get("Best_Val_Loss"),
            "Best_Epoch": stored.get("Best_Epoch"),
            "Convergence_Epoch_95pct": stored.get("Convergence_Epoch_95pct"),
            "History_Epochs": stored.get("History_Epochs"),
            "Generalization_Gap_At_Best": stored.get("Generalization_Gap_At_Best"),
            "Elapsed_Sec": stored.get("Elapsed_Sec"),
            "Train_Windows": stored.get("Train_Windows"),
            "Val_Windows": stored.get("Val_Windows"),
            "N_Params": stored.get("N_Params"),
            "Prediction_File": str(prediction_path),
            "Fold_Source": f"stored 261007 m0, scored by this code ({source})",
            "Source_Model_Key": stored.get("Model", ""),
        }
    )
    summary.update(subject_data[test_subject]["reference_diagnostics"])
    if not window_frame.empty:
        window_frame.insert(0, "Member", SELECTION_MEMBER)
        window_frame.insert(0, "Variant", variant.name)
        window_frame.insert(0, "Subject", str(test_subject))
        window_frame.insert(0, "Dataset", label)
    window_frame.to_csv(window_path, index=False, encoding="utf-8-sig")
    # Written last: its presence marks the fold as complete.
    summary_path.write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    print(
        f"[{time.strftime('%H:%M:%S')}] {label} {test_subject}: stored 261007 m0 scored, FFT MAE="
        f"{summary['RR_MAE_Wave_FFT']:.3f}, PCC={summary['Wave_PCC_Mean']:.3f}"
    )
    return summary


def read_minutes(paths: Sequence[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if path.exists() and path.stat().st_size > 0:
            frame = pd.read_csv(path, dtype={"Subject": str}, encoding="utf-8-sig")
            if not frame.empty:
                frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mean_sd_text(mean: float, spread: float, digits: int = 3) -> str:
    if not np.isfinite(mean):
        return "n/a"
    return f"{mean:.{digits}f} ± {spread:.{digits}f}" if np.isfinite(spread) else f"{mean:.{digits}f}"


def mean_sd_table(overall: pd.DataFrame) -> pd.DataFrame:
    """The final performance as "mean ± SD" (medians with IQR for mAE / mMAE)."""
    rows = []
    for _, r in overall.iterrows():
        rows.append(
            {
                "Dataset": r["Dataset"],
                "Window_Config": r["Window_Config"],
                "Row": r["Row"],
                "Model": r["Model"],
                "N_Subjects": int(r["N_Subjects"]),
                "N_Minutes": int(r["N_Minutes"]),
                "MAE (mean ± SD over minutes)": mean_sd_text(r["FFT_MAE"], r["FFT_MAE_SD"]),
                "Subject MAE (mean ± SD over subjects)": mean_sd_text(
                    r["FFT_Subject_MAE_Mean"], r["FFT_Subject_MAE_SD"]
                ),
                "Bias (mean ± SD over minutes)": mean_sd_text(r["FFT_Bias"], r["FFT_Bias_SD"]),
                "LoA": f"{r['FFT_LoA_Lower']:.2f} to {r['FFT_LoA_Upper']:.2f}",
                "RMSE": f"{r['FFT_RMSE']:.3f}",
                "Pearson r": f"{r['FFT_Pearson_r']:.3f}",
                "Within 1 / 2 bpm (%)": f"{r['FFT_Within_1_BPM_Pct']:.1f} / {r['FFT_Within_2_BPM_Pct']:.1f}",
                "mAE [IQR]": f"{r['Davies_mAE']:.3f} [{r['Davies_mAE_Q1']:.3f}-{r['Davies_mAE_Q3']:.3f}]",
                "mMAE [IQR]": f"{r['Davies_mMAE']:.3f} [{r['Davies_mMAE_Q1']:.3f}-{r['Davies_mMAE_Q3']:.3f}]",
                "Wave PCC (mean ± SD over minutes)": mean_sd_text(r["Wave_PCC_Mean"], r["Wave_PCC_SD"]),
            }
        )
    return pd.DataFrame(rows)


def learning_curve_figure(path: Path, title: str, curves: Dict[int, List[pd.DataFrame]], max_epochs: int) -> None:
    """Training and validation loss per epoch, mean +- SD over the folds, one
    panel per member; dashed where fewer than half of the folds still train."""
    members = sorted(curves)
    if not members:
        return
    fig, axes = plt.subplots(1, len(members), figsize=(5.2 * len(members), 4.0), squeeze=False, sharey=True)
    for axis, member in zip(axes[0], members):
        frames = curves[member]
        epochs = np.arange(1, max_epochs + 1)
        for column, color, name in (("Train_Loss", "#1f77b4", "Train"), ("Val_Loss", "#d62728", "Validation")):
            matrix = np.full((len(frames), max_epochs), np.nan)
            for row, frame in enumerate(frames):
                values = frame[column].to_numpy(float)[:max_epochs]
                matrix[row, : len(values)] = values
            count = np.sum(np.isfinite(matrix), axis=0)
            with np.errstate(invalid="ignore"):
                mean = np.nanmean(np.where(count > 0, matrix, np.nan), axis=0)
                spread = np.nanstd(matrix, axis=0, ddof=1) if len(frames) > 1 else np.zeros(max_epochs)
            solid = count >= max(1, len(frames) / 2.0)
            axis.plot(epochs[solid], mean[solid], color=color, linewidth=1.8, label=name)
            dashed = (count > 0) & ~solid
            if dashed.any():
                axis.plot(epochs[dashed], mean[dashed], color=color, linewidth=1.4, linestyle="--")
            axis.fill_between(epochs, mean - spread, mean + spread, where=count > 1, color=color, alpha=0.15,
                              linewidth=0)
        axis.set_title(f"member m{member} (n = {len(frames)} folds)", fontsize=10)
        axis.set_xlabel("Epoch")
        axis.grid(True, color="#eeeeee")
        axis.legend(fontsize=8, loc="upper right")
    axes[0][0].set_ylabel("Loss")
    fig.suptitle(title, fontsize=11)
    fig.text(0.5, 0.005, "Lines: mean over the LOSOCV folds; bands: +-1 SD; dashed: fewer than half of the "
             "folds still training. Validation = last 20% of every training subject's windows (temporal).",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize_results(
    args: argparse.Namespace,
    results_root: Path,
    variants: Sequence[Variant],
    window_specs: Sequence[WindowSpec],
    dataset_keys: Sequence[str],
) -> None:
    """Score the model of every fold (fixed weight decay, one model per fold)
    and write the summary, the learning curves and the comparison with the
    261007 full model m0."""
    variant = variants[0]
    weight_decay = variant.options.weight_decay
    summary_root = results_root / "Summary"
    figure_root = summary_root / "Figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    reference_root = Path(args.reference_root) if args.reference_root else None
    overall_rows, reference_rows, subject_tables = [], [], []
    final_frames, missing_rows, gap_rows = [], [], []
    member = SELECTION_MEMBER
    for spec in window_specs:
        for dataset_key in dataset_keys:
            dataset_label = DATASET_CONFIGS[dataset_key]["label"]
            try:
                subject_data = load_dataset(dataset_key, spec)
            except Exception as exc:
                print(f"{dataset_label}: not summarized ({exc})")
                continue
            subjects = selected_subjects(args, subject_data)
            root = condition_root(results_root, variant.name, spec, dataset_key)
            final_paths, final_subjects = [], []
            curves: Dict[int, List[pd.DataFrame]] = {}
            for subject in subjects:
                if not member_done(root, variant, subject, member, epoch_limit(args, variant)):
                    missing_rows.append({"Dataset": dataset_label, "Window_Config": spec.name,
                                         "Subject": subject, "Missing": f"model m{member}"})
                    continue
                summary_path, window_path, _ = member_paths(root, subject, member)
                final_paths.append(window_path)
                final_subjects.append(subject)
                summary = read_json(summary_path) or {}
                gap_rows.append({
                    "Dataset": dataset_label, "Window_Config": spec.name, "Subject": subject,
                    "Member": member, "Weight_Decay": weight_decay,
                    "Best_Epoch": summary.get("Best_Epoch"), "History_Epochs": summary.get("History_Epochs"),
                    "Best_Val_Loss": summary.get("Best_Val_Loss"),
                    "Generalization_Gap_At_Best": summary.get("Generalization_Gap_At_Best"),
                    "Train_Windows": summary.get("Train_Windows"), "Val_Windows": summary.get("Val_Windows"),
                    "Elapsed_Sec": summary.get("Elapsed_Sec"),
                    "Validation": f"temporal (last {VAL_WINDOW_RATIO:.0%} of each training subject)",
                })
                curve_path = root / "Members" / f"m{member}" / "Learning_Curves" / f"{safe_tag(subject)}_Learning_Curve.csv"
                if curve_path.exists():
                    curves.setdefault(member, []).append(pd.read_csv(curve_path, encoding="utf-8-sig"))
            del subject_data
            release_memory()

            rows: List[Tuple[str, str, pd.DataFrame]] = []
            final = scored_minutes(read_minutes(final_paths))
            if not final.empty:
                final["Window_Config"] = spec.name
                final_frames.append(final)
                rows.append((f"RRWaveNet: model m0 of 261007 (temporal validation, weight decay {weight_decay:g}), "
                             "no ensemble, every subject, MAE from FFT rates", "final", final))
                # v4: the same results without the MAE issue subjects (REPORT_EXCLUDED_SUBJECTS)
                kept = final[[not is_report_excluded(dataset_key, s) for s in final["Subject"]]]
                if 0 < len(kept) < len(final):
                    rows.append((f"RRWaveNet: model m0 of 261007, no ensemble, without the MAE issue subjects "
                                 f"({', '.join(REPORT_EXCLUDED_SUBJECTS.get(dataset_key, ()))})",
                                 "final_without_issue_subjects", kept))
            reference = pd.DataFrame()
            if reference_root is not None and final_subjects:
                ref_root = condition_root(reference_root, "full", spec, dataset_key)
                ref_paths = [member_paths(ref_root, subject, SELECTION_MEMBER)[1] for subject in final_subjects]
                reference = scored_minutes(read_minutes(ref_paths))
                if not reference.empty:
                    rows.append((f"261007 full model m{SELECTION_MEMBER} (temporal validation, weight decay 5e-5, "
                                 "single model)", "reference_261007", reference))
            for label, row_name, minutes in rows:
                metrics = fft_davies_metrics(minutes)
                overall_rows.append({"Dataset": dataset_label, "Window_Config": spec.name, "Row": row_name,
                                     "Model": label, **metrics})
            if not final.empty:
                table = per_subject_table(final)
                if not table.empty:
                    table.insert(0, "Window_Config", spec.name)
                    table.insert(0, "Dataset", dataset_label)
                    table["MAE_Issue_Subject"] = [is_report_excluded(dataset_key, s) for s in table["Subject"]]
                    subject_tables.append(table)
                if not reference.empty:
                    result = paired_comparison(final, reference)
                    result.update({"Dataset": dataset_label, "Window_Config": spec.name,
                                   "Comparison": f"RRWaveNet vs 261007 full model m{SELECTION_MEMBER} (single models)"})
                    reference_rows.append(result)
                save_summary_figures(summary_root, dataset_label, spec,
                                     [(label, minutes) for label, _, minutes in rows])
            if curves:
                learning_curve_figure(
                    figure_root / f"{dataset_label}_{spec.name}_learning_curves.png",
                    f"{dataset_label}, {spec.label}: learning curves (weight decay {weight_decay:g}, "
                    "temporal validation as 261007)",
                    curves,
                    max(int(frame["Epoch"].max()) for frames in curves.values() for frame in frames),
                )

    def ordered(frame: pd.DataFrame, first: Sequence[str]) -> pd.DataFrame:
        if frame.empty:
            return frame
        columns = [c for c in first if c in frame.columns]
        return frame[columns + [c for c in frame.columns if c not in columns]]

    overall = pd.DataFrame(overall_rows)
    mean_sd = mean_sd_table(overall) if not overall.empty else pd.DataFrame()
    reference_table = ordered(pd.DataFrame(reference_rows), ["Dataset", "Window_Config", "Comparison"])
    gaps = pd.DataFrame(gap_rows)
    per_subject = pd.concat(subject_tables, ignore_index=True) if subject_tables else pd.DataFrame()
    final_all = pd.concat(final_frames, ignore_index=True) if final_frames else pd.DataFrame()
    missing = pd.DataFrame(missing_rows)
    tables = {
        "fft_davies_overall": overall,
        "fft_davies_overall_mean_sd": mean_sd,
        "reference_comparison": reference_table,
        "training_gap": gaps,
        "per_subject_fft": per_subject,
        "minutes_final": final_all,
        "incomplete_folds": missing,
    }
    for name, frame in tables.items():
        frame.to_csv(summary_root / f"{name}.csv", index=False, encoding="utf-8-sig")
    excel_path = write_results_excel(
        summary_root / f"{NAME}_results.xlsx",
        {
            "Overall_mean_SD": mean_sd,
            "Overall_FFT_Davies": overall,
            "vs_261007": reference_table,
            "Training_gap": gaps,
            "Per_subject": per_subject,
            "Minutes_final": final_all,
            "Incomplete_folds": missing,
        },
    )
    if overall.empty:
        print("\nNo complete fold to summarize yet.")
        return
    print(f"\nModel m0 of 261007 (weight decay {weight_decay:g}, temporal validation), no ensemble, every subject "
          "trained; MAE = |FFT rate of the output - FFT rate of the reference|. Rows without the MAE issue "
          "subjects leave out: "
          + "; ".join(f"{DATASET_CONFIGS[key]['label']} {', '.join(REPORT_EXCLUDED_SUBJECTS.get(key, ())) or 'none'}"
                      for key in dataset_keys))
    print("\nFFT and Davies & Mandic metrics (breaths/min; mean ± SD, medians with IQR; PCC = waveform r):")
    for _, row in mean_sd.iterrows():
        print(f"  {row['Dataset']:<8s} {str(row['Model'])[:70]:<70s} subj {row['N_Subjects']:>3d}  "
              f"MAE {row['MAE (mean ± SD over minutes)']:<15s} subject MAE "
              f"{row['Subject MAE (mean ± SD over subjects)']:<15s} mAE {row['mAE [IQR]']}  "
              f"mMAE {row['mMAE [IQR]']}  PCC {row['Wave PCC (mean ± SD over minutes)']}")
    if not reference_table.empty:
        print(f"\nRRWaveNet vs 261007 full model m{SELECTION_MEMBER} (single models) "
              "(per-subject MAE, mean ± SD; Wilcoxon):")
        for _, row in reference_table.iterrows():
            print(f"  {row['Dataset']:<8s} final {mean_sd_text(row['Subject_MAE_Final'], row['Subject_MAE_Final_SD'])}"
                  f" vs {mean_sd_text(row['Subject_MAE_Other'], row['Subject_MAE_Other_SD'])}, diff (other - final) "
                  f"{mean_sd_text(row['Subject_MAE_Diff_Other_minus_Final'], row['Subject_MAE_Diff_SD'])}; final "
                  f"better in {row['N_Subjects_Final_Better']}/{row['N_Subjects_Paired']}, "
                  f"p={row['Subject_Wilcoxon_p']:.3g}; minutes p={row['Minute_Wilcoxon_p']:.3g}")
    if not missing.empty:
        print(f"\n{len(missing)} fold(s) incomplete; see {summary_root / 'incomplete_folds.csv'}")
    print(f"\nSaved the summary under: {summary_root}")
    print(f"Excel workbook: {excel_path}")


def selected_subjects(args: argparse.Namespace, subject_data: Dict[str, dict]) -> List[str]:
    subjects = sorted(subject_data)
    if args.subjects:
        wanted = {str(subject) for subject in args.subjects}
        subjects = [subject for subject in subjects if subject in wanted]
    return subjects


def parse_shard(value: Optional[str]) -> Tuple[int, int]:
    if not value:
        return 0, 1
    index, count = (int(part) for part in value.split("/"))
    if count < 1 or not 0 <= index < count:
        raise ValueError("--shard must be K/N with 0 <= K < N")
    return index, count


def run_experiment(args: argparse.Namespace) -> None:
    global VARIANTS, VAL_WINDOW_RATIO
    VAL_WINDOW_RATIO = float(args.val_window_ratio)
    results_root = Path(args.results_root).resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    if args.capnobase_path:
        DATASET_CONFIGS["capnobase"]["data_path"] = str(args.capnobase_path)
    if args.bidmc_path:
        DATASET_CONFIGS["bidmc"]["data_path"] = str(args.bidmc_path)
    if args.steam2_ppg_dir:
        DATASET_CONFIGS["steam2"]["ppg_dir"] = str(args.steam2_ppg_dir)
    if args.steam2_rsp_dir:
        DATASET_CONFIGS["steam2"]["rsp_dir"] = str(args.steam2_rsp_dir)
    if args.inspect_capnobase:
        inspect_capnobase(results_root)
        return
    if args.inspect_steam2:
        inspect_steam2(results_root)
        return
    if args.threads:
        torch.set_num_threads(int(args.threads))
    if args.require_cuda and not torch.cuda.is_available() and not args.summary_only:
        raise RuntimeError(
            "CUDA is required by default. Use --no-require-cuda to run on the CPU."
        )
    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() and not args.force_cpu else "cpu"
    )
    window_specs = [spec for spec in WINDOW_SPECS if spec.name in args.windows]
    dataset_keys = [key for key in DATASET_ORDER if key in args.datasets]
    shard_index, shard_count = parse_shard(args.shard)

    if args.dry_run:
        for spec in window_specs:
            for dataset_key in dataset_keys:
                label = DATASET_CONFIGS[dataset_key]["label"]
                try:
                    data = load_dataset(dataset_key, spec)
                except Exception as exc:
                    print(f"{label}: could not be loaded ({exc})")
                    continue
                print(
                    f"{label} ({spec.label}): "
                    f"{len(data)} valid subjects = {len(data)} LOSOCV folds"
                )
                del data
                release_memory()
        return

    # Revised version: fresh training (results of an earlier version moved aside) and one fixed weight decay.
    if not args.summary_only and shard_index == 0:
        start_fresh(results_root)
    # v4: the stored m0 models of the 261007 run are scored instead of trained (unless --train-anew)
    rescore_root = None
    if not args.summary_only and not args.train_anew and args.rescore_from:
        if Path(args.rescore_from).is_dir():
            rescore_root = Path(args.rescore_from)
            print(f"Stored 261007 m0 models are scored, not trained: {rescore_root}")
        else:
            print(f"No 261007 results at {args.rescore_from}: every fold is trained")
    weight_decay = float(args.weight_decay)
    weight_decay_record = {
        "Weight_Decay": weight_decay,
        "Source": "261007 (WEIGHT_DECAY_261007)" if weight_decay == WEIGHT_DECAY_261007 else "--weight-decay",
        "Code_Version": CODE_VERSION,
    }
    VARIANTS = build_variants((weight_decay,))
    variants = list(VARIANTS.values())
    manifest = build_manifest(args, results_root, device, variants, window_specs, dataset_keys, weight_decay_record)
    manifest_name = "run_manifest.json" if shard_count == 1 else f"run_manifest_shard{shard_index}.json"
    (results_root / manifest_name).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    for variant in variants:
        print(
            f"{variant.name}: {variant.options.label}; up to {variant.epochs} epochs; "
            f"{count_parameters(variant.options.build())} parameters"
        )
    print(
        f"Temporal validation (last {VAL_WINDOW_RATIO:.0%} of every training subject) and weight decay "
        f"{weight_decay:g} on every parameter ({weight_decay_record.get('Source', '')}), as 261007; one model "
        "per fold (no ensemble); processing of 261007: "
        + ", ".join(f"{DATASET_CONFIGS[key]['label']} {DATASET_CONFIGS[key]['profile']}" for key in dataset_keys)
        + f"; MAE from FFT rates (output vs reference); device={device}"
    )

    if not args.summary_only:
        failed_path = results_root / (
            "failed_members.csv" if shard_count == 1 else f"failed_members_shard{shard_index}.csv"
        )
        failed_rows = []
        for spec in window_specs:
            for dataset_key in dataset_keys:
                dataset_label = DATASET_CONFIGS[dataset_key]["label"]
                try:
                    subject_data = load_dataset(dataset_key, spec)
                except Exception as exc:
                    print(f"{dataset_label}: could not be loaded, skipped ({exc})")
                    failed_rows.append(
                        {"Dataset": dataset_label, "Subject": "", "Error": repr(exc)}
                    )
                    continue
                all_subjects = sorted(subject_data)
                if len(all_subjects) < 3:
                    raise RuntimeError(f"{dataset_label}: fewer than three valid subjects")
                if shard_index == 0:
                    write_quality_report(
                        results_root / "Data_Quality" / f"{spec.order:02d}_{spec.name}",
                        dataset_label,
                        subject_data,
                    )
                subjects = selected_subjects(args, subject_data)
                # Whole folds are the jobs (revised version: one model per fold).
                jobs = list(subjects)
                if args.resume:
                    jobs = [
                        subject for subject in jobs
                        if not fold_done(args, results_root, variants, spec, dataset_key, subject)
                    ]
                    # Safety: stored member results of which none matches this code are not
                    # overwritten; the dataset is not trained (--no-resume trains it).
                    if jobs and len(jobs) == len(subjects) and stored_member_results(
                            results_root, variants, spec, dataset_key):
                        print(
                            f"\n{dataset_label} ({spec.label}): stored results in {results_root}, none of them made "
                            "with this code (model, epochs, target profile or inference differ): not trained and "
                            "not overwritten; --no-resume trains this dataset again."
                        )
                        del subject_data
                        release_memory(device)
                        continue
                mine = [job for index, job in enumerate(jobs) if index % shard_count == shard_index]
                print(
                    f"\n{dataset_label} ({spec.label}): {len(all_subjects)} LOSOCV folds, "
                    f"{len(jobs)} folds to do ({len(mine)} in this worker)"
                )
                for subject in mine:
                    try:
                        if rescore_root is not None and rescore_fold(
                                args, rescore_root, results_root, variants[0], spec, dataset_key, subject_data,
                                all_subjects, subject) is not None:
                            continue
                        run_fold(args, results_root, variants, spec, dataset_key, subject_data,
                                 all_subjects, subject, device)
                    except Exception as exc:
                        failed_rows.append(
                            {
                                "Dataset": dataset_label,
                                "Window_Config": spec.name,
                                "Subject": subject,
                                "Error": repr(exc),
                            }
                        )
                        print(f"{dataset_label} {subject}: FAILED {exc}")
                    finally:
                        release_memory(device)
                del subject_data
                release_memory(device)
        pd.DataFrame(failed_rows).to_csv(failed_path, index=False, encoding="utf-8-sig")
        if shard_count > 1:
            print(
                "\nWorker finished. When every worker is done, run with "
                "--resume --summary-only to build the summary."
            )
            return
    summarize_results(args, results_root, variants, window_specs, dataset_keys)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASET_ORDER,
        default=list(DEFAULT_DATASETS),
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        choices=[spec.name for spec in WINDOW_SPECS],
        default=list(DEFAULT_WINDOWS),
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=FIXED_WEIGHT_DECAY,
        help="Weight decay on every parameter (default %(default)s, the value of 261007).",
    )
    parser.add_argument(
        "--val-window-ratio",
        type=float,
        default=VAL_WINDOW_RATIO,
        help="Share of every training subject's kept windows (its last part) used for validation "
             "(default %(default)s, as 261007).",
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=REFERENCE_261007_ROOT,
        help="261007 results root for the paired comparison (skipped when not found).",
    )
    parser.add_argument(
        "--rescore-from",
        type=Path,
        default=REFERENCE_261007_ROOT,
        help="261007 results root whose stored m0 models are scored instead of trained (default %(default)s).",
    )
    parser.add_argument(
        "--rescore-variant",
        default="full",
        help="Variant folder of the stored 261007 models (default %(default)s).",
    )
    parser.add_argument(
        "--train-anew",
        action="store_true",
        help="Train every fold (no stored 261007 model is reused): a replication of the training.",
    )
    parser.add_argument("--min-epochs", type=int, default=MIN_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--epoch-cap",
        type=int,
        default=None,
        help="Upper limit on the epochs (quick tests only).",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Only these held-out subjects (quick tests); training still uses all others.",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="torch CPU threads per process (e.g. 1 with several --shard workers).",
    )
    parser.add_argument(
        "--no-require-cuda",
        dest="require_cuda",
        action="store_false",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        help=(
            "Reuse models whose summary, minutes and predictions already exist "
            "and continue interrupted ones from their last epoch (the default)."
        ),
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Train every fold again (stored results are overwritten).",
    )
    parser.add_argument(
        "--shard",
        default=None,
        help="K/N: run every N-th fold starting at K (parallel workers).",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Do not train; score the stored models and write the summary.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--capnobase-path", type=Path, default=None)
    parser.add_argument("--bidmc-path", type=Path, default=None)
    parser.add_argument("--steam2-ppg-dir", type=Path, default=None)
    parser.add_argument("--steam2-rsp-dir", type=Path, default=None)
    parser.add_argument(
        "--inspect-capnobase",
        action="store_true",
        help=(
            "Only read every CapnoBase case, print how it was loaded and save "
            "capnobase_loading_check.csv (no training, no GPU needed)."
        ),
    )
    parser.add_argument(
        "--inspect-steam2",
        action="store_true",
        help=(
            "Only read every STEAM2 session, print how it was loaded and save "
            "steam2_loading_check.csv (no training, no GPU needed)."
        ),
    )
    parser.add_argument(
        "--save-features",
        action="store_true",
        help="Also store the post-fusion features in each prediction file.",
    )
    parser.set_defaults(
        require_cuda=True,
        resume=True,  # resume by default
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_experiment(parse_args())

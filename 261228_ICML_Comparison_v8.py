# -*- coding: utf-8 -*-
r"""261228_ICML_Comparison_v8: 261228_ICML_Comparison_v7 with the Deep Corr-Encoder scored on every 10 s test window,
as the other models, instead of only the windows its own quality check kept.

v8 (differences from 261228_ICML_Comparison_v7, nothing else changes)
---------------------------------------------------------------------
* why: the quality check of 261106_DeepCorrencoder_PaperStyle_Final keeps a test window only when its 0.1-0.5 Hz PPG
  (the model input) and its polarity-aligned target correlate with r >= 0.03 (and the target is periodic): its test
  windows were chosen with the reference, where the input already follows it (no negative minute PCC on BIDMC and
  In-House), while the other models are scored on all their test windows;
* the Deep Corr-Encoder outputs: those of 261229_DeepCorrEncoder_AllWindows (run it first; nothing is trained): its
  stored model of every fold applied to every 10 s window of the test subject, preprocessed by the 261106 code with its
  quality check not applied, the reference as recorded (the polarity flip of its preprocessing undone), saved in
  <Deep Corr-Encoder root>\Deep_Correncoder\{Dataset}\All_Windows\{subject}_all_windows.npz. A file is used only when
  its checkpoint is the fold's stored model (size and time); a subject without it has no MAE / PCC (Skipped);
* the windows of a recording are contiguous (stride 10 s, none left out), so the 60 s minutes of the Deep
  Corr-Encoder are real minutes of the recording, as for the other models;
* not changed: its training time, inference time (per window), FLOPs and parameters; the other models; the rules
  (minute selection, FFT rates, PCC, PCC_Delay, statistics);
* results in ...\261228_ICML_Comparison_v2\Comparison_v8; kept outputs and inference times of Comparison and
  Comparison_v4 - v7 reused.

Run: python 261229_DeepCorrEncoder_AllWindows.py                 (once: the Deep Corr-Encoder on every window)
     python 261228_ICML_Comparison_v8.py --stage comparison       (seeds 0, 1, 2; nothing trained)

The text of 261228_ICML_Comparison_v7 follows (its comparison folder is Comparison_v7; v8: Comparison_v8).

261228_ICML_Comparison_v7: 261228_ICML_Comparison_v6 with a delay-corrected waveform PCC for every model: in every
scored minute the output is shifted by the delay that matches the reference best, searched within a quarter of the
breath period of that minute, so that a delay is corrected but an inverted waveform stays negative.

v7 (differences from 261228_ICML_Comparison_v6, nothing else changes)
---------------------------------------------------------------------
* PCC_Delay: per scored 60 s minute, the highest Pearson r of the output shifted by d and the reference as recorded,
  |d| <= DELAY_PERIOD_FRACTION (1/4) x 60 / reference rate of the minute (e.g. 1 s at 15 /min), in steps of one
  sample; the shifted output must cover at least 90% of the minute; never the absolute value. At d = 0 it is the
  zero-lag PCC, so PCC_Delay >= PCC. Within a quarter period an inverted sinusoid reaches at most r = 0: the
  delay between the PPG-derived waveform and the reference is corrected, the polarity is not. Subject = mean of its
  minutes; statistics, figures (Fig1 / Fig2 ..._PCC_delay) as for the other measures; Windows: PCC_Delay, Delay_Sec;
* why: the PPG follows breathing with a delay that differs between subjects and recordings (BIDMC median 0.3-0.6 s);
  the lag-aligned PCC of v2 (one shift per continuous part within +-max(3 s, half a breath period)) can turn an
  inverted waveform positive (a half-period shift); the delay-corrected PCC cannot;
* the same rule for every model and dataset (an evaluation rule: nothing is trained); PCC (zero lag) and
  PCC_Aligned stay as before;
* Settings: the Deep Corr-Encoder is scored on the windows its own preprocessing kept (its quality check keeps a
  10 s window only when its 0.1-0.5 Hz PPG and its polarity-aligned target correlate with r >= 0.03), as before;
* results in ...\261228_ICML_Comparison_v2\Comparison_v7; kept outputs and inference times of Comparison,
  Comparison_v4 and Comparison_v6 reused.

Run: python 261228_ICML_Comparison_v7.py --stage comparison        (seeds 0, 1, 2; nothing trained)
     --seed 0 --stage comparison                                    (seed 0)

The text of 261228_ICML_Comparison_v6 follows (its comparison folder is Comparison_v6; v7: Comparison_v7).

261228_ICML_Comparison_v6: 261228_ICML_Comparison_v5 with one rate estimator for the reference and the outputs
of a dataset: the rate of every model's output is estimated as the rate of its reference (CapnoBase: with the f/2, f/3
check); the earlier rule is kept as a second MAE.

v6 (differences from 261228_ICML_Comparison_v5, nothing else changes)
---------------------------------------------------------------------
* why: in v5 the CapnoBase reference rate had the f/2, f/3 check (a peak at f/2 or f/3 with at least 30% of the
  power of the largest peak is taken as the fundamental: a trapezoid capnogram at slow rates puts more power in its
  2nd harmonic), the outputs did not, so an output with the capnogram's shape could be read at 2x or 3x its rate
  (seed 0: Proposed 9 of 297 CapnoBase minutes, 48% of its CapnoBase error, subjects breathing 7-10 /min; RespDiff
  48 of 305; Deep Corr-Encoder 1 of 237; BIDMC and STEAM2 none);
* MAE: the output rate by fft_rr_bpm with the check of the dataset's profile (fft_subharmonic_check: CapnoBase on,
  BIDMC and STEAM2 off), i.e. the estimator of its reference, the same function and values (f/2, f/3, 30%) as
  since 261007; every model alike. BIDMC and STEAM2 do not change;
* MAE_No_Harmonic_Check: the MAE of v5 (output rate without the check), with its own statistics and figures
  (Fig1 / Fig2 ..._MAE_no_harmonic_check), to be reported next to MAE: the check was added after looking at the
  results;
* Windows: Pred_RR (with the check), Pred_RR_No_Check, AE, AE_No_Check, Pred_Harmonic_Corrected; sheet and CSV
  Harmonic_Check: per dataset and model the scored minutes whose output rate the check changed, of them with a
  smaller error, a larger error (e.g. a fast breather read at f/2), the same error, and the change of the summed
  error (printed as well);
* not changed: training (seeds, folds, code version: the folds of v2-v5 are used, nothing trained again where done),
  the references (as recorded, v4), the minute selection, PCC, times, FLOPs, statistics, the RRWaveNet part's own
  summary (RRWaveNet\Summary: its rule of v2);
* results in ...\261228_ICML_Comparison_v2\Comparison_v6 (seed k > 0: folders with _mk); kept outputs and inference
  times of Comparison and Comparison_v4 reused.

Run (GPU): python 261228_ICML_Comparison_v6.py      seeds 0, 1, 2 as v5 (the folds already done are not trained)
           --stage comparison                       only the comparison of seeds 0, 1, 2 (stored results)
           --seed 0 --stage comparison              only the comparison of seed 0

The text of 261228_ICML_Comparison_v5 follows (its comparison folder is Comparison_v4; v6: Comparison_v6).

261228_ICML_Comparison_v5: 261228_ICML_Comparison_v4 for the seeds 0, 1 and 2 in one run: seed 0 evaluated
again with the evaluation of v4 (every fold of it is done: nothing trained), seeds 1 and 2 trained and evaluated.

v5 (differences from 261228_ICML_Comparison_v4, nothing else changes)
---------------------------------------------------------------------
* --seed takes several seeds (default 0 1 2; SEEDS at the top of the settings for runfile without options); they
  run one after the other, each as one run of v4 with that seed: its missing folds trained (seed 0: none; seeds 1
  and 2: every fold, about 8 h each on the RTX 4060 alone), its RRWaveNet summary (Summary, Summary_m1, Summary_m2),
  then its comparison with the evaluation of v4 - every model against its reference as recorded (Comparison_v4\
  Without_issue_subjects, All_subjects; seed k > 0: folders with _mk);
* the results of seed 0 are ready a few minutes after the start, while seeds 1 and 2 train;
* an error in one seed (e.g. in its comparison) is printed and the next seed is run; the seeds with an error are
  listed at the end (an interruption with Ctrl+C stops the run);
* the Deep Corr-Encoder references as recorded (its preprocessing run again on the recordings) are made once per
  dataset and run, and used for every seed;
* --dry-run, --inspect-capnobase and --inspect-steam2 run once (the first seed);
* training, the code version, the evaluation and the folders are those of v4 (and v3: same seeds, same models), so a
  stopped run is continued by running it again: the folds done are kept, an interrupted fold continues from its
  last epoch, the seeds already done only evaluated again (--seed 1 2 leaves seed 0 out).

Run (GPU): python 261228_ICML_Comparison_v5.py      seeds 0, 1, 2 (Spyder: runfile, no options; about 16-17 h)
           --seed 1 2                               only seeds 1 and 2
           --seed 0 --stage comparison              only the evaluation of seed 0

The text of 261228_ICML_Comparison_v4 follows (one seed per run there; v5: several).

261228_ICML_Comparison_v4: 261228_ICML_Comparison_v3 with one reference for the evaluation of every model in
every dataset: the reference as recorded (after the respiratory filter of the dataset), never shifted in time and
never changed in polarity. Training unchanged: the folds of v2 / v3 are used as they are, nothing is trained again.

v4 (differences from 261228_ICML_Comparison_v3, nothing else changes)
---------------------------------------------------------------------
* why: in v3 the three models of a dataset were not scored against the same reference: the Proposed CapnoBase
  reference was the capnogram moved in time per segment to match the PPG (the delay alignment of its training
  target, within +-max(3 s, half a breath period)), and the Deep Corr-Encoder reference was its training target,
  whose polarity its preprocessing flips per recording when the whole-recording 0.1-0.5 Hz PPG and reference
  correlate negatively (align_phase_only of 261106_DeepCorrencoder_PaperStyle_Final.py; not in its paper). Both are
  alignments of the reference to the PPG, made for one model only;
* Proposed: scored against the reference as recorded. BIDMC and STEAM2: as v3 (their stored reference is the
  recording: adult_belt_as_recorded). CapnoBase: the capnogram before the delay alignment, rebuilt with the loader of
  the RRWaveNet part (reference dict "signal_as_recorded"; the training target and training are unchanged) for the
  same test windows; a fold is used only when the loader gives back its stored (aligned) reference exactly, i.e.
  the same data and processing as its training (else left out: Skipped);
* Deep Corr-Encoder: its outputs as before; its reference windows with the polarity flip of its preprocessing
  undone. The sign of every recording (STEAM2: session piece) is recomputed with its own code
  (preprocess_subject_windows, align_phase_only) from the recordings of the RRWaveNet part, and used only when the
  windows recomputed that way equal its stored cache (else no MAE / PCC for that subject: Skipped);
* RespDiff: as v3 (its stored reference is the recording; no shift, no polarity change);
* the Subjects sheet has a column Reference (how the reference of that model and subject was obtained); the
  Settings sheet describes the reference;
* results in ...\261228_ICML_Comparison_v2\Comparison_v4 (seed K > 0: folders with _mK); the Deep Corr-Encoder
  outputs and the inference times kept in ...\Comparison (v3) are reused, so the inference times are those of v3;
* not changed: the RRWaveNet part (training, its folds, its own summary in RRWaveNet\Summary, which still scores
  CapnoBase against the aligned capnogram of training: the comparison is the evaluation of the paper), the band
  and rate range of every dataset (the same for every model), the minute selection, the FFT rate, PCC (zero lag) and
  the lag-aligned PCC column, statistics, figures.

Run: python 261228_ICML_Comparison_v4.py   (Spyder: runfile, no options; seed 0: every fold is done, nothing is
     trained; the comparison is written to Comparison_v4)
     --stage comparison                     only the comparison (the RRWaveNet summary is not written again)
     --seed K                               seed K (as v3)

The text of 261228_ICML_Comparison_v3 follows (its comparison folder is Comparison; v4: Comparison_v4).

261228_ICML_Comparison_v3: 261228_ICML_Comparison_v2 with the seed of the RRWaveNet model chosen per run
(--seed), one seed after the other, each with its full results; the results of v2 are continued, not trained again.

v3 (differences from 261228_ICML_Comparison_v2, nothing else changes)
---------------------------------------------------------------------
* --seed K (default 0; SELECTION_MEMBER at the top of the settings for runfile without options): the one model of
  every fold is member mK, seed stable_seed('261006-ensemble-member', window, dataset, subject, K) - the seeds of
  261007 m0, m1, m2 for K = 0, 1, 2. The seed changes only the initial weights and the order of the training
  batches; data, targets, model, training settings and scoring are those of v2. K = 0 is the run of v2;
* one seed per run: the folds of seed K are trained, then its RRWaveNet summary and its comparison with the Deep
  Corr-Encoder and RespDiff (statistics, figures, workbooks) are written, so a seed can be looked at before the
  next one is run (--seed 1, then --seed 2, ...). Nothing is pooled or averaged over seeds (no ensemble);
* the results of v2 are continued: same folder (D:\PPG2RSP_RRWaveNet_Inspired\261228_ICML_Comparison_v2,
  RESULTS_NAME) and same code version (CODE_VERSION of v2: nothing is moved aside), so with --seed 0 every fold v2
  finished is kept and not trained again, and the fold v2 was training when it was stopped continues from its last
  saved epoch;
* an interrupted fold now continues under PyTorch 1.10 as well: its training state is read with torch.load without
  weights_only when that keyword is not known (v2 and 261007 stopped with "TypeError: 'weights_only' is an invalid
  keyword argument for Unpickler()" on such a fold; a fold trained without interruption is not affected);
* names of the results of a seed: K = 0 keeps the names of v2, K > 0 adds _mK (models and fold results are in
  Members\mK and Fold_Summaries\*_mK_* as before):
    RRWaveNet\Summary\ (K = 0), RRWaveNet\Summary_mK\     summary of seed K (workbook
                                                         261228_ICML_Comparison_v3_RRWaveNet_results[_mK].xlsx;
                                                         vs_261007: 261007 mK, the same seed on the earlier targets)
    RRWaveNet\run_manifest[_mK].json, failed_members[_mK].csv
    Comparison\Without_issue_subjects[_mK]\, Comparison\All_subjects[_mK]\   comparison of seed K
    Comparison\Inference_Times\proposed_261228v2[_mK]\   inference times of seed K (Deep Corr-Encoder outputs and
                                                         times are shared by every seed)
  "Safety" (stored results none of which this code made are not overwritten) looks at the chosen seed only, so a
  new seed is trained next to the results of the others;
* the manifest states the seed and the processing of v2 (v2 still described the processing of 261007 there).

Run (GPU; one seed, about 8 h with every fold to train):
  python 261228_ICML_Comparison_v3.py               seed 0 (continues v2; Spyder: runfile, no options needed)
  python 261228_ICML_Comparison_v3.py --seed 1      seed 1 (Spyder: runfile('261228_ICML_Comparison_v3.py',
                                                    args='--seed 1'), or SELECTION_MEMBER = 1 below)
  --seed K --stage comparison                       the comparison of seed K again (stored results)
  --seed K --summary-only                           the RRWaveNet summary (and comparison) of seed K, no training

The text of 261228_ICML_Comparison_v2 follows (its folder is that of v3; one seed per run, m0 there).

261228_ICML_Comparison_v2: 261228_ICML_Comparison_v1 with the RRWaveNet training targets taken from the
reference signals the models are scored against (CapnoBase: the capnogram, no expert breath labels; BIDMC and
STEAM2: the reference with the polarity it was recorded with); every fold is trained.

v2 (differences from 261228_ICML_Comparison_v1, nothing else changes)
---------------------------------------------------------------------
* CapnoBase training target: the band-passed capnogram (CO2), delay-aligned to the PPG as before (bounded lag,
  fixed polarity: high CO2 is expiration), instead of the respiratory-phase waveform built from the expert breath
  labels. The expert breath labels are not used at all: the lag window and the quality of the training windows
  come from the capnogram, as for BIDMC and STEAM2 (capnography_target "co2", expert_breath_labels False). The
  labels file is still read for its expert artifact spans, which are excluded as before;
* BIDMC and STEAM2 training target: the reference (impedance, belt) with the polarity it was recorded with
  (profile adult_belt_as_recorded: the same 0.1-0.5 Hz band, 6-30 breaths/min, minute selection and FFT scoring
  as adult_fixed_band; only the sign of the target is no longer chosen per segment from its zero-lag correlation
  with the PPG);
* why: the model is trained on the signal it is scored against (zero-lag PCC and FFT rates of the reference): the
  label-phase target differs in shape and timing from the capnogram, and the zero-lag sign rule picks the sign of
  a weakly correlated reference at random between segments;
* everything else as v1: model structure and size (9,377 parameters), temporal validation, weight decay 5e-5 on
  every parameter, learning rate, epochs, early stopping, seeds of m0, minute selection and FFT scoring, the
  comparison and its statistics (the scoring of the Deep Corr-Encoder and RespDiff does not change: the band and
  rate range of adult_belt_as_recorded are those of adult_fixed_band);
* every fold is trained: the stored 261007 m0 models were trained on the earlier targets, so none is scored
  (--rescore-from has no default; give it only for results of this processing). The 261007 m0 results stay in
  the summary as the paired comparison (vs_261007: the earlier targets, an ablation);
* new code version (CODE_VERSION) and folder: D:\PPG2RSP_RRWaveNet_Inspired\261228_ICML_Comparison_v2 (RRWaveNet\
  and Comparison\); the kept Deep Corr-Encoder outputs and inference times of the earlier comparisons (also
  261228_ICML_Comparison_v1\Comparison) are reused.

Run (GPU; every fold trained, about 8 h): python 261228_ICML_Comparison_v2.py   (Spyder: runfile, no options needed)

The text of 261228_ICML_Comparison_v1 follows (where it speaks of the 261007 targets, of the expert breath labels
as CapnoBase training target or of scoring the stored 261007 models by default: not in this version).

261228_ICML_Comparison_v1: one code for the ICML results - RRWaveNet and its comparison with the
Deep Corr-Encoder and RespDiff, with the statistical comparison of the three models (the codes of
261226_RRWaveNet_revised_ICML_fv_v4 and 261226_Comparison_fv_ICML_v4 in one file), for every subject and
without the MAE issue subjects.

One code (differences from the two codes, nothing else changes)
---------------------------------------------------------------
* the two codes in one file, run one after the other (--stage all, the default):
  1. RRWaveNet part (run_experiment: the code of 261226_RRWaveNet_revised_ICML_fv_v4, unchanged): RRWaveNet
     trained as model m0 of 261007 (every subject, temporal validation, weight decay 5e-5 on every parameter,
     processing of 261007, CapnoBase expert breath labels for the training target only), no ensemble, scored
     without expert breath labels (RRest minutes, FFT rates). By default the stored m0 models of the 261007 run
     (REFERENCE_261007_ROOT, --rescore-from) are scored, not trained; a fold without them is trained
     (--train-anew: every fold is trained). Results under PROJECT_ROOT =
     D:\PPG2RSP_RRWaveNet_Inspired\261228_ICML_Comparison_v1\RRWaveNet (summary workbook
     Summary\261228_ICML_Comparison_v1_RRWaveNet_results.xlsx: every subject and without the MAE issue
     subjects, and the paired comparison with 261007 m0);
  2. comparison part (run_comparison: the code of 261226_Comparison_fv_ICML_v4): RRWaveNet from the results of
     step 1 (--results-root; the functions of this file - respiratory filter, RRest rule, FFT rate, model - are
     the proposed code), the Deep Corr-Encoder (261106_DeepCorrencoder_PaperStyle_Final.py: its stored models run
     on its cache when no kept outputs exist) and RespDiff (261126_RespDiff_Official_AllDatasets_Epoch100.py: its
     stored test waveforms) scored by one rule; training time, inference time, FLOPs and parameters. Nothing is
     trained in this part;
* statistical comparison of the three models (the tests of the comparison code) for two sets of subjects, each
  in its own folder with its figures and workbook:
    Comparison\Without_issue_subjects   the MAE issue subjects left out (REPORT_EXCLUDED_SUBJECTS of the
                                        RRWaveNet part: STEAM2 12_YJJ, 22_LMS, 26_CKK; BIDMC 27; CapnoBase 0115)
    Comparison\All_subjects             every subject the three models have
  per dataset and over all datasets (subjects pooled), for MAE, PCC, lag-aligned PCC, training time, inference
  time and training FLOPs: Friedman test (subjects as blocks) and post-hoc two-sided Wilcoxon signed-rank tests
  between every two models with Bonferroni correction (p x 3); sheets Summary (mean +- SD), Friedman and
  Posthoc; * p < 0.05, ** p < 0.01 on the graphs (comparison v4: one set, chosen with --all-subjects);
* the Windows sheet of the comparison has Issue_Subject; the kept Deep Corr-Encoder outputs and inference times
  of the comparisons v1-v4 (261226_Comparison_ICML_v1 and its subfolders) are reused;
* one command line for both parts: --datasets (capnobase bidmc steam2) and --subjects (held-out subjects) for
  both parts, --gpu and --force-cpu for both; --stage all | rrwavenet | comparison; --comparison-root (default
  ...\261228_ICML_Comparison_v1\Comparison); the proposed code and its results are those of this file
  (--results-root; no --root-<run> / --script-<run>); --subjects Dataset:Subject, --all-subjects, --cpu and
  --output-root of the comparison are gone;
* the RRWaveNet part keeps the code version of 261226_RRWaveNet_revised_ICML_fv_v4 (CODE_VERSION), so a results
  folder of that code can be given with --results-root and is used as it is.

Outputs (D:\PPG2RSP_RRWaveNet_Inspired\261228_ICML_Comparison_v1)
  RRWaveNet\     the RRWaveNet part (as 261226_RRWaveNet_revised_ICML_fv_v4: full_wd5e-05\01_w10s_nonoverlap\
                 {dataset}\..., Data_Quality\, Summary\, run_manifest.json, code_version.json)
  Comparison\    Predictions_DeepCorrEncoder\ and Inference_Times\ (kept and reused), and per set of subjects
                 Without_issue_subjects\ and All_subjects\: Figures\ (Fig1-Fig8), 261228_ICML_Comparison_v1_<set>.xlsx
                 and CSV files: Summary, Friedman, Posthoc, Subjects, Windows, Minutes, Parameters, FLOPs,
                 Coverage, Skipped, Settings

Run (GPU):                           python 261228_ICML_Comparison_v1.py   (Spyder: runfile, no options needed)
Only the RRWaveNet part:             --stage rrwavenet
Only the comparison (stored results): --stage comparison
Results of 261226_RRWaveNet_revised_ICML_fv_v4:
                                     --results-root D:\PPG2RSP_RRWaveNet_Inspired\261226_RRWaveNet_revised_ICML_fv\
                                     261226_RRWaveNet_revised_ICML_fv_v4
Further options: those of the two codes below (RRWaveNet part: --rescore-from, --train-anew, --resume /
  --no-resume, --summary-only, --shard, --dry-run, --inspect-*, data paths, ...; comparison part: --repeats,
  --warmup, --remeasure, --no-inference, --proposed-batch, --correncoder-root, --correncoder-script,
  --respdiff-run-root, --respdiff-epochs, --respdiff-variant, --respdiff-script, --scripts-dir, --reuse-root).
  The comparison is not run after --dry-run, --inspect-capnobase, --inspect-steam2 or a --shard worker.

The descriptions of the two codes follow (for the names of this file, its folders and its options: above).

=============================================================================================================
RRWaveNet part: 261226_RRWaveNet_revised_ICML_fv_v4
=============================================================================================================

261226_RRWaveNet_revised_ICML_fv_v4: RRWaveNet trained exactly as the model m0 of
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

=============================================================================================================
Comparison part: 261226_Comparison_fv_ICML_v4
=============================================================================================================

261226_Comparison_fv_ICML_v4: the comparison of 261226_Comparison_fv_ICML_v3 with the proposed model of
261226_RRWaveNet_revised_ICML_fv_v4 for every dataset and one rate estimator and one minute selection for the
three models (RRWaveNet, Deep Corr-Encoder, RespDiff). Nothing is trained.

v4 (differences from 261226_Comparison_fv_ICML_v3, nothing else changes)
-----------------------------------------------------------------------
* proposed model: 261226_RRWaveNet_revised_ICML_fv_v4 for CapnoBase, BIDMC and STEAM2 (the model m0 of 261007, no
  ensemble: every subject trained, CapnoBase expert breath labels for its training target only; by default its
  stored 261007 models, scored; folder
  D:\PPG2RSP_RRWaveNet_Inspired\261226_RRWaveNet_revised_ICML_fv\261226_RRWaveNet_revised_ICML_fv_v4,
  full_wd5e-05, m0 of every fold). Its reference here is the one its code scores against, stored in its test
  outputs ("references": CO2, impedance or belt after the filter of its profile - for CapnoBase not the
  label-phase target it was trained on); outputs without it fall back to the training target;
* one rate estimator and one minute selection for every model, taken from that code (its functions, so the
  three models are scored exactly as the proposed code scores its own minutes):
  - every model's output and its own reference, per continuous part, are band-passed with the respiratory
    filter of the dataset's profile in the proposed code (BIDMC, STEAM2 adult_fixed_band: 0.1-0.5 Hz;
    CapnoBase capnography_wide_rr: 0.05-1.0 Hz, the fixed upper edge as no model but the proposed one has its
    heart rate) and cut into non-overlapping 60 s windows from the start of the part;
  - minute selection (reference only, never the output): the RRest rule of the proposed code
    (reference_agreement): count-orig rate and FFT rate of the reference within 2 breaths/min, at least 75% of
    the breathing time in clean cycles, rate within the band (STEAM2, BIDMC 6-30, CapnoBase 3-60 breaths/min;
    CapnoBase FFT with the f/2, f/3 check). No expert labels (breaths or artifacts) are used for any model;
  - rate: the largest FFT peak within the band (fft_rr_bpm of the proposed code: detrend, Hamming, zero-padded
    FFT of at least 16,384 points), output without and reference with the f/2, f/3 check for CapnoBase;
    AE = |output rate - reference rate|;
  - MAE, PCC and lag-aligned PCC of a subject: means over its selected minutes only (PCC on the waveforms as
    in v3); a subject without a selected minute has no MAE / PCC for that model;
* the minutes differ between the models where their references differ (each model's own reference: its
  sampling rate, filtering and per-window or per-segment scaling; the Deep Corr-Encoder keeps only the windows
  its quality check passed and its cache has no times, so the minutes of the three models cannot be matched in
  time): the rule is the same, the counts per model are in the sheet Minutes;
* outputs: D:\PPG2RSP_RRWaveNet_Inspired\261226_Comparison_ICML_v1\261226_Comparison_fv_ICML_v4; the Windows
  sheet has Ref_Valid, Ref_Exclusion_Reason and Ref_RR_CtO per minute; the sheet Minutes has the minutes and
  selected minutes per dataset and model; kept Deep Corr-Encoder outputs and inference times of v1-v3 reused.
The text below is that of v3 (where it speaks of the proposed runs of 261226_RRWaveNet_revised_ICML_fv / _v3 or of
scoring every 60 s window: not in this version).

261226_Comparison_fv_ICML_v3: the comparison of 261226_Comparison_fv_ICML_v2 with the proposed model's STEAM2
results of 261226_RRWaveNet_revised_ICML_fv_v3 (all 44 STEAM2 subjects trained, the STEAM2 processing of 261013) and
its CapnoBase and BIDMC results of 261226_RRWaveNet_revised_ICML_fv - the proposed model (RRWaveNet), the Deep
Corr-Encoder and RespDiff compared
on STEAM2 (In-House), BIDMC and CapnoBase - respiratory rate error (MAE), waveform agreement (PCC), training time,
inference time, FLOPs and parameters - with bar graphs in the style of the results slide. Nothing is trained.

Models and what is read (D:\PPG2RSP_RRWaveNet_Inspired)
  Proposed            RRWaveNet, the one model (m0) of every LOSOCV fold, trained once with the fixed weight decay
                      (the full_wd{wd} folder of the value in the run's run_manifest.json / FIXED_WEIGHT_DECAY, or the
                      only such folder with results); no ensemble, no weight decay selection (PROPOSED_SOURCES):
                        STEAM2         261226_RRWaveNet_revised_ICML_fv\261226_RRWaveNet_revised_ICML_fv_v3
                                       (261226_RRWaveNet_revised_ICML_fv_v3.py: all 44 subjects trained, the
                                       STEAM2 processing of 261013 - belt as recorded, 0.1-0.5 Hz)
                        CapnoBase, BIDMC  261226_RRWaveNet_revised_ICML_fv (261226_RRWaveNet_revised_ICML_fv.py:
                                       the processing of the earlier CapnoBase results; CapnoBase 0115 and BIDMC 27
                                       not trained)
                      Members\m0\Predictions\{subject}_test_outputs.npz (its 10 s test windows at 64 Hz: output and the
                      target of the run), the member summary (Elapsed_Sec) and the stored model (Members\m0\Models\
                      {subject}_best.pth)
  Deep Corr-Encoder   261106_DeepCorrencoder_PaperStyle_Final.py (CorrEncoderNet 01_low, 0.1-0.5 Hz PPG input):
                      261106_DeepCorrencoder_PaperStyle_All\Deep_Correncoder\{Dataset}: Metrics\
                      LOSO_CorrEncoder_Ablation_PerSubject.csv (a dataset not finished: its running table) -
                      Elapsed_Sec_From_Subject_Start; the stored model Models\{subject}_01_low_best.pth, run here on the
                      subject's 10 s windows of its preprocessing cache (Processed_Subject_Cache: the 0.1-0.5 Hz PPG
                      input and the target y at 125 Hz) as its test does (input z-scored per window, clipped at +-5,
                      batch 32, mixed precision on the GPU); its outputs are kept (Predictions_DeepCorrEncoder)
  RespDiff            261126_RespDiff_Official_AllDatasets_Epoch100.py (official code, EPOCHS = 400):
                      261124_RespDiff_Official_AllDatasets_v2\respdiff_fft\{Dataset}: the folds finished with 400 epochs,
                      Fold_Results\{subject}_ddpm50.json (Training_Seconds, Sampling_Seconds, Segments) and their test
                      waveforms Predictions\{subject}_ddpm50.npz (the joined, 1 Hz low-passed output and reference of
                      every recording at 30 Hz). Run again later to take in the folds it finishes meanwhile.

1-2. MAE and PCC: one evaluation for the three models (FFT based)
  Every model's test output and the reference waveform it was trained to reproduce (RRWaveNet: the target of its run;
  Deep Corr-Encoder: y of its cache; RespDiff: its low-passed reference) are cut into non-overlapping 60 s windows from
  the start of every continuous part (RRWaveNet: every contiguous run of its windows; RespDiff: every recording; Deep
  Corr-Encoder: 6 consecutive 10 s windows of every cache file - the windows its quality check removed are not known,
  so such a window can bridge a removed one). In every 60 s window:
    respiratory rate = 60 x frequency of the largest FFT peak within the dataset's band (STEAM2 and BIDMC 6-30
      breaths/min, CapnoBase 3-60): detrend, Hamming window, zero-padded FFT of at least 16,384 points (ref_fft of
      RRest, as in the proposed code); the same for the output and for the reference (CapnoBase reference: with the f/2,
      f/3 check of the proposed code for the harmonics of a capnogram);
    AE = |rate of the output - rate of the reference| (breaths/min); PCC = Pearson r of output and reference.
  Lag-aligned PCC (v2; the same rule for every model): the proposed code delay-aligns its reference to the PPG,
    the other two models are scored against their references as recorded; so in every continuous part the output
    of every model is shifted by the one lag that gives the highest Pearson r with the reference over the whole
    part (within +-max(3 s, half a breath period of the reference), at most 15 s; polarity never flipped - half a
    breath period reaches every phase, as in the proposed code), then PCC is taken in the same 60 s windows (the
    samples shifted out of the part are left out). Rates and AE do not change.
  Subject MAE / PCC / lag-aligned PCC = mean over the subject's windows; dataset: mean +- SD over its subjects; grand average: the
  subjects of every dataset pooled.
3-4. Training time per fold (min) and inference time per minute of PPG (ms)
  Training: the time every run recorded for one LOSOCV fold - Proposed: Elapsed_Sec of m0, the one model of the fold
  (its training loop and its test prediction and scoring); Deep Corr-Encoder: Elapsed_Sec_From_Subject_Start
  (validation split, training up to 200 epochs with early stopping, learning curve, test prediction and scoring); RespDiff: Training_Seconds (the sum
  of its 400 epoch times).
  Inference: the model on every test window of the held-out subject; per minute of PPG = time per window x windows per
  minute (Proposed and Deep Corr-Encoder: 6 windows of 10 s; RespDiff: 12 segments of 5 s). Proposed and Deep
  Corr-Encoder measured here with their stored models (device synchronised, an untimed warm-up, median of --repeats
  runs; the computation of the proposed model does not depend on the input values, so its stored test windows are
  run as random inputs of their number and shape); RespDiff: the sampling time its run recorded (DDPM 50 steps x 100
  samples per segment, batch 64). Kept and reused (measured again when the stored model changes or --remeasure).
5. Parameters (trainable), counted from the models.
6. FLOPs (2 FLOPs per multiply-add of the convolution, transposed convolution, linear and RNN layers; normalisation and
  element-wise operations are not counted, as usual), counted here from the models with forward hooks (PyTorch 1.10
  has no FLOP counter):
    inference per minute of PPG = forward FLOPs per window x windows per minute (6, 6, 12); RespDiff per 5 s segment:
      its PPG encoders once and the noise network 50 steps x 100 samples (as its sampling does);
    training per window = 3 x forward (forward + backward, the usual estimate); RespDiff: one noise network pass per
      training segment (one random step);
    training per epoch (TFLOPs) = training windows of the fold x training per window + validation windows x forward
      (Proposed: Train_Windows, Val_Windows of the m0 summary; Deep Corr-Encoder: its cache and its validation subjects;
      RespDiff: Train_Segments, no validation);
    training per fold (TFLOPs) = per epoch x epochs trained (Proposed: History_Epochs of m0; RespDiff: 400); the Deep
      Corr-Encoder does not record the epochs it trained (early stopping), so it has no value per fold (that graph and
      its tests have Proposed and RespDiff only).
Statistics, per dataset and over all datasets: Friedman test (subjects as blocks); post-hoc two-sided Wilcoxon
signed-rank tests between every two models with Bonferroni correction (p x 3); only significant pairs are marked on
the graphs (* p < 0.05, ** p < 0.01). Every measure on the subjects all three models have for it.
Subjects: the MAE issue subjects are left out (STEAM2 12_YJJ, 22_LMS, 26_CKK; BIDMC 27; CapnoBase 0115;
--all-subjects keeps them). v3: in STEAM2 only these three are left out (every other STEAM2 subject is compared);
BIDMC 27 and CapnoBase 0115 have no proposed result (not trained), so they are not compared in any case.
PCC is reported as is and lag-aligned (see above); the lag-aligned PCC is the one corrected for the delay or the
reversed polarity of a reference (e.g. a belt recorded upside down), with the same rule for every model.

Graphs (as the results slide): panels In-House (STEAM2), BIDMC, CapnoBase; bars Deep Corr-Encoder, RespDiff, Proposed
(blue, teal, red) = mean, error bar = SD, "mean +- SD" above; legend at the top left; times and parameters on a log
axis.

Outputs (v4: OUTPUT_ROOT = D:\PPG2RSP_RRWaveNet_Inspired\261226_Comparison_ICML_v1\261226_Comparison_fv_ICML_v4,
inside the results of 261226_Comparison_ICML_v1; the kept Deep Corr-Encoder outputs and inference times of v1, v2
and v3 are reused)
  Figures\Fig1_MAE_per_dataset.png, Fig1_PCC_per_dataset.png, Fig1_PCC_aligned_per_dataset.png,
          Fig2_MAE_grand_average.png, Fig2_PCC_grand_average.png, Fig2_PCC_aligned_grand_average.png,
          Fig3_Training_time_per_dataset.png, Fig3_Inference_time_per_dataset.png, Fig4_Training_time_grand_average.png,
          Fig4_Inference_time_grand_average.png, Fig5_Parameters.png,
          Fig6_Training_FLOPs_per_epoch_per_dataset.png, Fig6_Training_FLOPs_per_fold_per_dataset.png,
          Fig7_Training_FLOPs_per_epoch_grand_average.png, Fig7_Training_FLOPs_per_fold_grand_average.png,
          Fig8_Inference_FLOPs_per_minute.png
  261226_Comparison_fv_ICML_v4.xlsx (and CSV): Summary, Friedman, Posthoc, Subjects, Windows, Minutes, Parameters,
          FLOPs, Coverage, Skipped, Settings
  Predictions_DeepCorrEncoder\{Dataset}\{subject}.npz and Inference_Times\{model}\{Dataset}\{subject}.json (kept)

Run (GPU for the inference times): python 261226_Comparison_fv_ICML_v4.py   (Spyder: runfile, no options needed)
Options: --datasets, --subjects Dataset:Subject ..., --all-subjects, --repeats, --warmup, --remeasure, --no-inference
  (only kept inference times; the Deep Corr-Encoder outputs are made on the CPU when missing), --cpu, --gpu,
  --correncoder-root, --respdiff-run-root, --respdiff-epochs, --respdiff-variant, --root-<run>, --script-<run>,
  --correncoder-script, --respdiff-script, --scripts-dir, --output-root, --reuse-root
"""

import argparse
import csv
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter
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
from scipy.stats import friedmanchisquare, wilcoxon
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Paths, datasets, v16 constants, and requested experiment order
# ---------------------------------------------------------------------------

# 261228_ICML_Comparison_v1: every result in the folder of the same name as this code - the RRWaveNet part in
# its subfolder RRWaveNet, the comparison part in its subfolder Comparison.
# v3: the folder of v2 (RESULTS_NAME), whose results are continued (same training, same code version); NAME names
# the workbooks this code writes.
NAME = "261228_ICML_Comparison_v8"
RESULTS_NAME = "261228_ICML_Comparison_v2"
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
ICML_ROOT = WORKSPACE / RESULTS_NAME
PROJECT_ROOT = ICML_ROOT / "RRWaveNet"
# Every result of the RRWaveNet part is written under PROJECT_ROOT (--results-root).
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
        # v2: the impedance with the polarity it was recorded with (v1: adult_fixed_band, the sign chosen per
        # segment from the zero-lag correlation with the PPG); band, rate range and scoring unchanged.
        "profile": "adult_belt_as_recorded",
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
        # v2: not used (v1: the training target - label-phase waveform - and the quality of the training
        # windows); the training target is the capnogram (capnography_target "co2"), the training windows are
        # checked on it as for BIDMC and STEAM2. The labels file is still read for the artifact spans.
        "expert_breath_labels": False,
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
        # v2: the belt with the polarity it was recorded with (v1: adult_fixed_band, the sign chosen per
        # segment from the zero-lag correlation with the PPG); band, rate range and scoring unchanged.
        "profile": "adult_belt_as_recorded",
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
# v3: the code version of v2, unchanged (same data, targets, model, training and scoring; v3 adds the choice of the
# seed), so the results of v2 are kept and continued.
CODE_VERSION = ("261228_ICML_Comparison_v2, training of 261007 m0 with the reference as target (CapnoBase "
                "capnogram, no expert breath labels; BIDMC and STEAM2 polarity as recorded), every fold trained, "
                "no ensemble, scoring without breath labels (RRest minutes, FFT rates) (2026-12-28)")
# The one model of a fold (m0; its seed is that of 261013's m0).
# v3: the seed of this run, member k (mk): default of --seed (runfile without options: set it here); run_experiment
# sets it from --seed. 0 = the run of v2.
SELECTION_MEMBER = 0
# v5: the seeds of a run, one after the other (default of --seed; runfile without options: set them here)
SEEDS = (0, 1, 2)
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
        # v2: "co2", the signal the model is scored against (v1: "phase")
        "capnography_target": "co2",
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
    # v4: the reference as recorded (after the filter; before any delay alignment or sign choice), for the comparison
    rsp_as_recorded = rsp_low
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
        # v4: not shifted, polarity as recorded (equal to "signal" for adult_belt_as_recorded)
        "signal_as_recorded": np.asarray(rsp_as_recorded, dtype=np.float32),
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
            # v2: the labels file is read for its artifact spans; its breath labels are dropped when
            # expert_breath_labels is off (the artifact spans and the breaths share one file).
            case = read_capnobase_case(
                csv_dir,
                case_id,
                cfg["default_fs"],
                read_labels=bool(cfg.get("expert_breath_labels") or cfg.get("use_artifact_labels")),
            )
            if not cfg.get("expert_breath_labels"):
                case["breaths"] = None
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


def reference_windows(record: dict, metadata: Sequence[dict], width: int, field: str = "signal") -> np.ndarray:
    """v4: the reference the minutes are scored against (the respiratory reference after the profile's filter:
    CO2, impedance or belt - for CapnoBase not the label-phase target) under every test window, so other code
    can score this model against the same reference. NaN where a window runs past its segment.
    261228_ICML_Comparison_v4: field "signal_as_recorded" gives the reference as recorded."""
    out = np.full((len(metadata), int(width)), np.nan, dtype=np.float32)
    for index, item in enumerate(metadata):
        signal = np.asarray(record["references"][int(item["segment_id"])][field], dtype=np.float32)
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
        try:
            state = torch.load(state_path, map_location=device, weights_only=False)
        except TypeError:  # v3: PyTorch before 1.13 (e.g. 1.10) has no weights_only; the state is this code's file
            state = torch.load(state_path, map_location=device)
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
                    f"the seed of 261007 m{SELECTION_MEMBER} (v3: --seed {SELECTION_MEMBER})",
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
        "processing": ("v2: the reference as target - BIDMC and STEAM2 adult_belt_as_recorded (0.1-0.5 Hz, the "
                       "polarity as recorded), CapnoBase capnography_wide_rr with the capnogram as target (no expert "
                       "breath labels; the artifact spans of the labels file excluded)"),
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


def seed_suffix(member: int) -> str:
    """v3: the name suffix of the results of a seed: none for m0 (the names of v2), _mk for member k > 0."""
    return "" if int(member) == 0 else f"_m{int(member)}"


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
        return json.loads(Path(path).read_text(encoding="utf-8"))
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
# v3: also the summaries of the other seeds (Summary_mk).
RESULT_PREFIXES = ("full_wd", "failed_members", "run_manifest", "Processing_", "Summary_")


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
    """Final version: whether member summaries of the dataset are stored (whatever made them). v3: of the seed of
    this run (SELECTION_MEMBER) only, so a new seed is trained next to the results of the others."""
    pattern = f"*_m{SELECTION_MEMBER}_summary.json"
    return any(
        any((condition_root(results_root, variant.name, spec, dataset_key) / "Fold_Summaries").glob(pattern))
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
            f"[{time.strftime('%H:%M:%S')}] {label} {test_subject} m{SELECTION_MEMBER} "
            f"wd {variant.options.weight_decay:g}: "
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
        print(f"{label} {test_subject}: no stored m{SELECTION_MEMBER} in {source}; this fold is trained")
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
            "Fold_Source": f"stored m{SELECTION_MEMBER}, scored by this code ({source})",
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
        f"[{time.strftime('%H:%M:%S')}] {label} {test_subject}: stored m{SELECTION_MEMBER} scored, FFT MAE="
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
    261007 full model m0. v3: of the seed of this run (mk, SELECTION_MEMBER) and with 261007 mk, in Summary (m0)
    or Summary_mk."""
    variant = variants[0]
    weight_decay = variant.options.weight_decay
    member = SELECTION_MEMBER
    summary_root = results_root / f"Summary{seed_suffix(member)}"
    figure_root = summary_root / "Figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    reference_root = Path(args.reference_root) if args.reference_root else None
    overall_rows, reference_rows, subject_tables = [], [], []
    final_frames, missing_rows, gap_rows = [], [], []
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
                rows.append((f"RRWaveNet: training of 261007 m{member}, reference as target (CapnoBase CO2, BIDMC / "
                             f"STEAM2 polarity as recorded; temporal validation, weight decay {weight_decay:g}), "
                             "no ensemble, every subject, MAE from FFT rates", "final", final))
                # v4: the same results without the MAE issue subjects (REPORT_EXCLUDED_SUBJECTS)
                kept = final[[not is_report_excluded(dataset_key, s) for s in final["Subject"]]]
                if 0 < len(kept) < len(final):
                    rows.append((f"RRWaveNet: reference as target, no ensemble, without the MAE issue subjects "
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
        summary_root / f"{NAME}_RRWaveNet_results{seed_suffix(member)}.xlsx",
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
    print(f"\nTraining of 261007 m{member} with the reference as target (CapnoBase CO2, BIDMC / STEAM2 polarity as "
          f"recorded; weight decay {weight_decay:g}, temporal validation), no ensemble, every subject trained; "
          "MAE = |FFT rate of the output - FFT rate of the reference|. Rows without the MAE issue "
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
    global VARIANTS, VAL_WINDOW_RATIO, SELECTION_MEMBER
    VAL_WINDOW_RATIO = float(args.val_window_ratio)
    # v3: the seed of this run
    SELECTION_MEMBER = int(args.seed)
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
    suffix = seed_suffix(SELECTION_MEMBER)
    manifest_name = (f"run_manifest{suffix}.json" if shard_count == 1
                     else f"run_manifest{suffix}_shard{shard_index}.json")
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
        f"per fold (seed m{SELECTION_MEMBER}, --seed {SELECTION_MEMBER}; no ensemble); processing (v2: reference as "
        "target): "
        + ", ".join(f"{DATASET_CONFIGS[key]['label']} {DATASET_CONFIGS[key]['profile']}" for key in dataset_keys)
        + f"; MAE from FFT rates (output vs reference); device={device}"
    )

    if not args.summary_only:
        failed_path = results_root / (
            f"failed_members{suffix}.csv" if shard_count == 1 else f"failed_members{suffix}_shard{shard_index}.csv"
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


def add_rrwavenet_arguments(parser: argparse.ArgumentParser) -> None:
    """Options of the RRWaveNet part (those of 261226_RRWaveNet_revised_ICML_fv_v4; --datasets, --subjects, --gpu
    and --force-cpu also for the comparison part; v3: --seed for both parts)."""
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT,
                        help="results of the RRWaveNet part (read by the comparison part)")
    parser.add_argument(
        "--seed",
        type=int,
        nargs="+",
        default=list(SEEDS),
        help="v3: the seed of the one model of every fold, as member k = 0, 1, 2, ... (seed of 261007 mk; 0 = the "
             "run of v2); results of k > 0 are named with _mk. v5: several seeds, run one after the other (default "
             "%(default)s).",
    )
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
        default=None,
        help="v2: none by default (every fold trained); a results root of this processing whose stored m0 models "
             "are scored instead of trained (not the 261007 run: its models were trained on the v1 targets).",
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
        help="Only these held-out subjects (quick tests; both parts); training still uses all others.",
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


# ===========================================================================
# ===========================================================================
# Comparison part (the code of 261226_Comparison_fv_ICML_v4)
# ===========================================================================
# ===========================================================================

# ===========================================================================
# Version settings (261228_ICML_Comparison_v1: the proposed code is the RRWaveNet part of this file)
# ===========================================================================

V1_ROOT = WORKSPACE / "261226_Comparison_ICML_v1"  # the results of 261226_Comparison_ICML_v1
OUTPUT_ROOT = ICML_ROOT / "Comparison_v8"  # the comparison part (--comparison-root), next to the RRWaveNet part
# Proposed (RRWaveNet): the RRWaveNet part of this file and its results (--results-root). "fixed": the one model
# (m0) of every fold with the fixed weight decay of the run (its full_wd{wd} folder).
PROPOSED_RUN = {"run": "261228v2", "selected": False, "fixed": True, "variant": ""}
PROPOSED_SOURCES = {"CapnoBase": dict(PROPOSED_RUN), "BIDMC": dict(PROPOSED_RUN), "STEAM2": dict(PROPOSED_RUN)}
PROPOSED_NOTE = ("RRWaveNet from the RRWaveNet part of this code (261228_ICML_Comparison_v3 = v2 with the seed "
                 "chosen by --seed): the training of 261007 (temporal validation, weight decay 5e-5, every subject "
                 "trained, one seed) with the reference as "
                 "target (CapnoBase capnogram, no expert breath labels; BIDMC and STEAM2 polarity as recorded), no "
                 "ensemble; scored against the reference as recorded (v4: CapnoBase the capnogram before the "
                 "delay alignment of the training target)")
# Further folders whose kept Deep Corr-Encoder outputs and inference times are reused: the v1-v4 results
REUSE_ROOTS: Tuple[Path, ...] = (V1_ROOT, V1_ROOT / "261226_Comparison_fv_ICML_v2",
                                 V1_ROOT / "261226_Comparison_fv_ICML_v3", V1_ROOT / "261226_Comparison_fv_ICML_v4",
                                 WORKSPACE / "261228_ICML_Comparison_v1" / "Comparison",
                                 # 261228_ICML_Comparison_v4: the comparison folder of v3
                                 ICML_ROOT / "Comparison",
                                 # 261228_ICML_Comparison_v6: that of v4 / v5
                                 ICML_ROOT / "Comparison_v4",
                                 # 261228_ICML_Comparison_v7: that of v6
                                 ICML_ROOT / "Comparison_v6",
                                 # 261228_ICML_Comparison_v8: that of v7
                                 ICML_ROOT / "Comparison_v7")
# Statistics and tables for two sets of subjects, each in its own folder: (folder, MAE issue subjects kept, text)
SUBSETS = (("Without_issue_subjects", False, "MAE issue subjects left out"),
           ("All_subjects", True, "every subject"))
# the proposed code whose rate estimator and minute selection score every model (set per dataset: this code)
_RULE: Dict[str, object] = {}

# ===========================================================================
# Settings
# ===========================================================================

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATASETS = ("STEAM2", "BIDMC", "CapnoBase")
DATASET_TITLES = {"STEAM2": "In-House", "BIDMC": "BIDMC", "CapnoBase": "CapnoBase"}
ALL = "All datasets"
KEYS = {"CapnoBase": "capnobase", "BIDMC": "bidmc", "STEAM2": "steam2"}
# the MAE issue subjects: REPORT_EXCLUDED_SUBJECTS of the RRWaveNet part (STEAM2 12_YJJ, 22_LMS, 26_CKK; BIDMC 27;
# CapnoBase 0115)
ISSUE_SUBJECTS = {dataset: tuple(REPORT_EXCLUDED_SUBJECTS[key]) for dataset, key in KEYS.items()}

PROPOSED, CORRENCODER, RESPDIFF = "Proposed", "Deep Corr-Encoder", "RespDiff"
MODELS = (CORRENCODER, RESPDIFF, PROPOSED)  # bar order of the slide
LEGEND_ORDER = (PROPOSED, CORRENCODER, RESPDIFF)  # legend order of the slide
COLORS = {CORRENCODER: "#4C79A9", RESPDIFF: "#7BB5AF", PROPOSED: "#E45757"}  # the slide's bar colours

# Common evaluation (FFT based)
EVAL_SEC = 60.0
RR_BANDS = {"STEAM2": (6.0, 30.0), "BIDMC": (6.0, 30.0), "CapnoBase": (3.0, 60.0)}  # breaths/min (proposed code)
REFERENCE_SUBHARMONIC = {"STEAM2": False, "BIDMC": False, "CapnoBase": True}  # f/2, f/3 check: capnogram reference
# FFT_MIN_POINTS (16384) and FFT_SUBHARMONIC_POWER_RATIO (0.3): those of the RRWaveNet part (the same values)

# Proposed
WINDOW = "w10s_nonoverlap"
PROPOSED_BATCH = 48  # BATCH_SIZE of 261007 / 261013
PROPOSED_WINDOWS_PER_MIN = 6.0  # 10 s windows without overlap

# Deep Corr-Encoder (261106 Final): {root}\Deep_Correncoder\{Dataset}
CORRENCODER_ROOT = WORKSPACE / "261106_DeepCorrencoder_PaperStyle_All"
CORRENCODER_SCRIPT = "261106_DeepCorrencoder_PaperStyle_Final.py"
CORRENCODER_FOLDER = "Deep_Correncoder"
CORRENCODER_FEATURES = ("low",)  # model 01_low
CORRENCODER_TABLES = ("LOSO_CorrEncoder_Ablation_PerSubject.csv", "LOSO_CorrEncoder_Ablation_Running.csv")
CORRENCODER_WINDOWS_PER_MIN = 6.0  # 10 s windows, stride 10 s
CORRENCODER_STORE = "Predictions_DeepCorrEncoder"

# RespDiff (official code, 400 epochs)
RESPDIFF_RUN_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2"
RESPDIFF_SCRIPTS = ("261126_RespDiff_Official_AllDatasets_Epoch100.py", "261124_RespDiff_Official_AllDatasets.py")
RESPDIFF_VARIANT = "respdiff_fft"
RESPDIFF_EPOCHS = 400
RESPDIFF_SAMPLING = "ddpm50"
RESPDIFF_FS = 30
RESPDIFF_WINDOWS_PER_MIN = 12.0  # 5 s segments without overlap

# Measures: label on the graphs, unit, log axis, decimals of the labels
MEASURES = {
    "MAE": {"label": "MAE", "unit": "breaths/min", "log": False, "file": "MAE"},
    # v6: the MAE of v5 (output rate without the f/2, f/3 check of the reference)
    "MAE_No_Harmonic_Check": {"label": "MAE (output without f/2, f/3 check)", "unit": "breaths/min", "log": False,
                              "file": "MAE_no_harmonic_check"},
    "PCC": {"label": "PCC", "unit": "Pearson r", "log": False, "file": "PCC"},
    "PCC_Aligned": {"label": "PCC (lag-aligned)", "unit": "Pearson r", "log": False, "file": "PCC_aligned"},
    # v7: delay corrected per minute within a quarter of the breath period
    "PCC_Delay": {"label": "PCC (delay-corrected)", "unit": "Pearson r", "log": False, "file": "PCC_delay"},
    "Training_Time_min": {"label": "Training time (min / fold)", "unit": "min per fold", "log": True,
                          "file": "Training_time"},
    "Inference_ms_per_min": {"label": "Inference time (ms / min of PPG)", "unit": "ms per minute of PPG",
                             "log": True, "file": "Inference_time"},
    "Training_TFLOPs_per_epoch": {"label": "Training FLOPs (TFLOPs / epoch)", "unit": "TFLOPs per epoch", "log": True,
                                  "file": "Training_FLOPs_per_epoch"},
    "Training_TFLOPs_per_fold": {"label": "Training FLOPs (TFLOPs / fold)", "unit": "TFLOPs per fold", "log": True,
                                 "file": "Training_FLOPs_per_fold"},
}
# figure numbers: measure -> (per dataset, grand average)
FIGURE_NUMBERS = {"MAE": ("1", "2"), "MAE_No_Harmonic_Check": ("1", "2"),  # v6
                  "PCC": ("1", "2"), "PCC_Aligned": ("1", "2"), "PCC_Delay": ("1", "2"),  # v7
                  "Training_Time_min": ("3", "4"),
                  "Inference_ms_per_min": ("3", "4"), "Training_TFLOPs_per_epoch": ("6", "7"),
                  "Training_TFLOPs_per_fold": ("6", "7")}
TRAINING_FLOPS_FACTOR = 3.0  # forward + backward = 3 x forward (the usual estimate)
# Lag-aligned PCC (v2): one lag of the output per continuous part, within +-max(ALIGN_MIN_LAG_SEC, half a breath
# period of the reference), at most ALIGN_MAX_LAG_SEC (the lag search of the proposed code); polarity never flipped
ALIGN_MIN_LAG_SEC = 3.0
ALIGN_MAX_LAG_SEC = 15.0
# v7: delay-corrected PCC: the delay of the output searched per minute within this fraction of its breath period
# (a quarter: an inverted waveform cannot be made positive) and the share of the minute the shifted output must cover
DELAY_PERIOD_FRACTION = 0.25
DELAY_MIN_COVER = 0.90

# PyTorch's defaults: TF32 matrix products on up to PyTorch 1.11 (the runs: 1.10.2), off from 1.12
MATMUL_TF32_DEFAULT = tuple(int(x) for x in re.findall(r"\d+", torch.__version__)[:2]) < (1, 12)
BACKENDS = {  # global GPU settings of each model's own run (set before it is timed)
    "proposed": {"benchmark": True, "matmul_tf32": MATMUL_TF32_DEFAULT, "precision": "highest"},
    "correncoder": {"benchmark": True, "matmul_tf32": True, "precision": "high"},
}

_MODULES: Dict[str, object] = {}
_REUSE: List[Path] = []  # the reuse folders of this run (--reuse-root)
# v5: the Deep Corr-Encoder windows made again from the recordings, per dataset and recordings (every seed of a run)
_CE_RECOMPUTED: Dict[Tuple[str, ...], Dict[str, Tuple[float, np.ndarray]]] = {}


# ===========================================================================
# Helpers
# ===========================================================================

def same_subject(a: object, b: object) -> bool:
    a, b = str(a).strip(), str(b).strip()
    return a == b or (a.isdigit() and b.isdigit() and int(a) == int(b))


def is_issue(dataset: str, subject: object) -> bool:
    return any(same_subject(subject, s) for s in ISSUE_SUBJECTS[dataset])


def subject_key(subject: object) -> str:
    """A key that matches subject names across the models (0009 = 9, 01 = 1)."""
    text = str(subject).strip()
    return str(int(text)) if text.isdigit() else text


def safe_name(text: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))


def subject_wanted(chosen: Dict[str, List[str]], dataset: str, subject: str) -> bool:
    return dataset not in chosen or any(same_subject(subject, s) for s in chosen[dataset])


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def finite_number(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def file_signature(path: Path) -> str:
    """Size and modification time of a file (a kept result is made again when its stored model changes)."""
    try:
        stat = Path(path).stat()
        return f"{stat.st_size}:{int(stat.st_mtime)}"
    except OSError:
        return ""


def load_script(path: Path):
    key = str(path)
    if key not in _MODULES:
        name = "icml_comparison_src_" + re.sub(r"\W", "_", path.stem)
        spec = importlib.util.spec_from_file_location(name, key)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[key] = module
    return _MODULES[key]


def find_script(names: Sequence[str], given: Optional[Path], extra: Sequence[Optional[Path]] = ()) -> Path:
    """The script: the given path, else the folders given (results folders first), this file's folder, the current
    folder, the workspace and its folders."""
    candidates: List[Path] = [Path(given)] if given else []
    folders = [Path(p) for p in extra if p] + [HERE, HERE.parent, Path.cwd(), WORKSPACE]
    if WORKSPACE.is_dir():
        folders += sorted(p for p in WORKSPACE.iterdir() if p.is_dir())
    candidates += [f / name for name in names for f in folders]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"{' / '.join(names)} not found ({HERE}, {Path.cwd()}, {WORKSPACE} and its folders); give "
                            "it with the --script / --scripts-dir options")


def kept_path(out_root: Path, *parts: str) -> Optional[Path]:
    """A kept result in the output folder, else in REUSE_ROOTS."""
    for root in [out_root] + list(_REUSE):
        path = Path(root).joinpath(*parts)
        if path.is_file():
            return path
    return None


def state_parameters(path: Path, buffers: Sequence[str] = ()) -> float:
    """Number of values of a stored model (state dict), without the named buffers."""
    try:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # PyTorch without weights_only
            state = torch.load(path, map_location="cpu")
        return float(sum(v.numel() for k, v in state.items()
                         if torch.is_tensor(v) and not any(k.endswith(b) for b in buffers)))
    except Exception:
        return float("nan")


def forward_call(model: nn.Module, *inputs: torch.Tensor) -> Callable[[], object]:
    """model(*inputs) as a call of no arguments (made at module level, not as a closure in a loop)."""
    def call() -> object:
        return model(*inputs)
    return call


def count_flops(model: nn.Module, call: Callable[[], object]) -> float:
    """FLOPs of one call: 2 per multiply-add of every Conv1d / Conv2d, ConvTranspose1d, Linear and RNN / GRU / LSTM
    layer (forward hooks; PyTorch 1.10 has no FLOP counter). Normalisation and element-wise operations are not
    counted."""
    total = [0.0]

    def conv(module, _inputs, output) -> None:
        total[0] += 2.0 * output.numel() * (module.in_channels // module.groups) * int(np.prod(module.kernel_size))

    def transposed(module, inputs, _output) -> None:
        total[0] += 2.0 * inputs[0].numel() * (module.out_channels // module.groups) * int(np.prod(module.kernel_size))

    def linear(module, _inputs, output) -> None:
        total[0] += 2.0 * output.numel() * module.in_features

    def recurrent(module, inputs, _output) -> None:
        x = inputs[0]
        steps = x.shape[1] if module.batch_first else x.shape[0]
        batch = x.shape[0] if module.batch_first else (x.shape[1] if x.dim() == 3 else 1)
        directions = 2 if module.bidirectional else 1
        gates = {"LSTM": 4, "GRU": 3}.get(type(module).__name__, 1)
        hidden = module.hidden_size
        for layer in range(module.num_layers):
            size = module.input_size if layer == 0 else hidden * directions
            total[0] += 2.0 * batch * steps * directions * gates * (size * hidden + hidden * hidden)

    hooks = []
    for module in model.modules():
        if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d)):
            hooks.append(module.register_forward_hook(transposed))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            hooks.append(module.register_forward_hook(conv))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear))
        elif isinstance(module, (nn.RNN, nn.GRU, nn.LSTM)):
            hooks.append(module.register_forward_hook(recurrent))
    try:
        with torch.no_grad():
            call()
    finally:
        for hook in hooks:
            hook.remove()
    return float(total[0])


# ===========================================================================
# GPU timing
# ===========================================================================

def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def set_backend(model_id: str) -> None:
    settings = BACKENDS[model_id]
    torch.backends.cudnn.benchmark = settings["benchmark"]
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = settings["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision(settings["precision"])
    except Exception:
        pass


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda:{device.index if device.index is not None else 0} {torch.cuda.get_device_name(device)}"
    return f"cpu ({platform.processor() or platform.machine()}, {torch.get_num_threads()} threads)"


def batched(inputs: torch.Tensor, batch: int):
    for start in range(0, len(inputs), int(batch)):
        yield inputs[start:start + int(batch)]


def proposed_runner(model: nn.Module, inputs: torch.Tensor, batch: int, device: torch.device) -> Callable[[], None]:
    """Proposed (single model): every test window in batches of its run, the outputs back to the CPU."""
    def run() -> None:
        with torch.no_grad():
            for x in batched(inputs, batch):
                model(x.to(device)).cpu()
    return run


def correncoder_predict(ce, model: nn.Module, inputs: torch.Tensor, batch: int, device: torch.device) -> np.ndarray:
    """Deep Corr-Encoder: the test prediction of train_one_model of 261106 (batches of 32, AMP on the GPU)."""
    outputs = []
    with torch.no_grad():
        for x in batched(inputs, batch):
            with ce.autocast_context():
                pred = model(x.to(device))
            outputs.append(pred.squeeze(1).float().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), np.float32)


def correncoder_runner(ce, model: nn.Module, inputs: torch.Tensor, batch: int,
                       device: torch.device) -> Callable[[], None]:
    def run() -> None:
        correncoder_predict(ce, model, inputs, batch, device)
    return run


class Timer:
    """An untimed warm-up before the first fold of every model and dataset, then --repeats timed runs (median)."""

    def __init__(self, device: torch.device, repeats: int, warmup: int):
        self.device, self.repeats, self.warmup = device, repeats, warmup
        self.warmed: set = set()

    def __call__(self, key: Tuple[str, str], run: Callable[[], None]) -> Tuple[float, List[float]]:
        if key not in self.warmed:
            for _ in range(max(0, int(self.warmup))):
                run()
            sync(self.device)
            self.warmed.add(key)
        seconds = []
        for _ in range(max(1, int(self.repeats))):
            sync(self.device)
            started = time.perf_counter()
            run()
            sync(self.device)
            seconds.append(time.perf_counter() - started)
        return float(np.median(seconds)), seconds


# ===========================================================================
# Common evaluation: 60 s windows, FFT respiratory rate, PCC
# ===========================================================================

def fft_rate(signal: np.ndarray, fs: float, band: Tuple[float, float], subharmonic: bool = False) -> float:
    """Spectral-peak respiratory rate (ref_fft of RRest: detrend + Hamming, zero-padded FFT) within the band
    (breaths/min); with subharmonic, a peak at f/2 or f/3 with at least 30% of the main peak's power is the
    fundamental (the proposed code's check for a capnogram)."""
    x = np.asarray(signal, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 8 or float(np.std(x)) < 1e-8:
        return float("nan")
    windowed = detrend(x) * np.hamming(len(x))
    n_fft = max(FFT_MIN_POINTS, 1 << int(math.ceil(math.log2(len(x)))))
    power = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fs)) * 60.0
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    if not in_band.any():
        return float("nan")
    best = int(np.flatnonzero(in_band)[np.argmax(power[in_band])])
    rate = float(freqs[best])
    if subharmonic:
        resolution = float(freqs[1] - freqs[0])
        for divisor in (3, 2):
            target = rate / divisor
            near = in_band & (np.abs(freqs - target) <= max(2 * resolution, 0.05 * target))
            if near.any() and power[near].max() >= FFT_SUBHARMONIC_POWER_RATIO * power[best]:
                return float(freqs[near][np.argmax(power[near])])
    return rate


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def part_lag(pred: np.ndarray, ref: np.ndarray, fs: float, dataset: str) -> Tuple[int, float]:
    """Lag-aligned PCC (v2): the lag (samples) by which the output is shifted to match the reference best over one
    continuous part - the highest Pearson r within +-max(3 s, half a breath period of the reference), at most 15 s,
    without flipping the polarity (the lag search of the proposed code). Returns (lag, r at that lag)."""
    n = min(len(pred), len(ref))
    x = np.nan_to_num(np.asarray(pred[:n], dtype=np.float64))
    y = np.nan_to_num(np.asarray(ref[:n], dtype=np.float64))
    x, y = x - x.mean(), y - y.mean()
    scale = float(np.std(x) * np.std(y))
    if n < 3 or scale < 1e-12:
        return 0, float("nan")
    rate = fft_rate(y, fs, RR_BANDS[dataset], REFERENCE_SUBHARMONIC[dataset])
    half_period = 30.0 / rate if finite_number(rate) and rate > 0 else 0.0
    max_lag = min(int(round(min(max(ALIGN_MIN_LAG_SEC, half_period), ALIGN_MAX_LAG_SEC) * fs)), n - 3)
    full = correlate(y, x, mode="full", method="fft")
    lags = np.arange(-(n - 1), n)
    window = np.abs(lags) <= max_lag
    values = full[window] / ((n - np.abs(lags[window])) * scale)
    best = int(np.argmax(values))
    return int(lags[window][best]), float(values[best])


def delay_corrected_pcc(pred: np.ndarray, ref: np.ndarray, start: int, length: int, fs: float,
                        ref_rate: float) -> Tuple[float, float]:
    """v7: the delay-corrected PCC of one minute [start, start + length) of a continuous part: the highest Pearson r of
    the output shifted by d (later for d > 0) and the reference, |d| <= DELAY_PERIOD_FRACTION x the breath period of
    the reference rate, the shifted output covering at least DELAY_MIN_COVER of the minute; never |r|. Returns
    (r, d in s); d = 0 gives the zero-lag PCC."""
    if not (finite_number(ref_rate) and ref_rate > 0):
        return float("nan"), float("nan")
    bound = int(math.floor(DELAY_PERIOD_FRACTION * 60.0 / float(ref_rate) * float(fs)))
    x = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref[start:start + length], dtype=np.float64)
    if len(r) < length or start + length > len(x):
        return float("nan"), float("nan")
    padded = np.concatenate([np.full(bound, np.nan), x, np.full(bound, np.nan)])
    # row k: x[start - d : start - d + length] with d = bound - k (padded index start + k)
    step = int(padded.itemsize)
    rows = np.lib.stride_tricks.as_strided(padded[start:], shape=(2 * bound + 1, length), strides=(step, step),
                                           writeable=False)
    valid = np.isfinite(rows) & np.isfinite(r)[None, :]
    count = valid.sum(axis=1)
    safe = np.maximum(count, 1)
    xm = np.where(valid, rows, 0.0).sum(axis=1) / safe
    rm = np.where(valid, r[None, :], 0.0).sum(axis=1) / safe
    xc = np.where(valid, rows - xm[:, None], 0.0)
    rc = np.where(valid, r[None, :] - rm[:, None], 0.0)
    sx, sr = np.sqrt((xc ** 2).sum(axis=1)), np.sqrt((rc ** 2).sum(axis=1))
    ok = (count >= DELAY_MIN_COVER * length) & (sx > 1e-12) & (sr > 1e-12)
    if not ok.any():
        return float("nan"), float("nan")
    corr = np.where(ok, (xc * rc).sum(axis=1) / np.where(ok, sx * sr, 1.0), -np.inf)
    best = int(np.argmax(corr))
    return float(corr[best]), float((bound - best) / float(fs))


def shifted_output(pred: np.ndarray, lag: int) -> np.ndarray:
    """The output moved later by lag samples (earlier when negative); samples moved out of the part are NaN."""
    pred = np.asarray(pred, dtype=np.float64)
    out = np.full(len(pred), np.nan)
    if lag >= 0:
        out[lag:] = pred[:len(pred) - lag]
    else:
        out[:lag] = pred[-lag:]
    return out


def evaluation_profile(dataset: str) -> Tuple[object, dict, Tuple[float, float], Tuple[float, float], bool]:
    """v4: the proposed code of the dataset and its evaluation settings: the respiratory filter of the dataset's
    profile with a fixed band (capnography_wide_rr: its 0.05-1.0 Hz without the heart-rate upper edge), the rate
    band (breaths/min) and the f/2, f/3 check of the reference."""
    mod = _RULE[dataset]
    profile = dict(mod.ANALYSIS_PROFILES[mod.DATASET_CONFIGS[KEYS[dataset]]["profile"]])
    return (mod, profile, tuple(profile["band_hz"]), tuple(profile["rr_band_bpm"]),
            bool(profile["fft_subharmonic_check"]))


def score_windows(series: Sequence[Tuple[np.ndarray, np.ndarray]], fs: float, dataset: str) -> List[dict]:
    """v4: every non-overlapping 60 s window of every continuous part (output, reference), scored as the proposed
    code scores its minutes: both band-passed by the dataset's respiratory filter, the RRest rule on the reference
    selects the window, rates = largest FFT peak in the band (reference with the f/2, f/3 check for CapnoBase);
    AE, PCC and the lag-aligned PCC only for selected windows (NaN otherwise)."""
    mod, profile, band_hz, rr_band, check = evaluation_profile(dataset)
    rate_fs = int(round(float(fs)))
    length = int(round(EVAL_SEC * fs))
    rows = []
    for part, (pred, ref) in enumerate(series, start=1):
        count = min(len(pred), len(ref)) // length
        if count == 0:
            continue
        n = min(len(pred), len(ref))
        pred_band = mod.respiratory_filter(np.nan_to_num(np.asarray(pred[:n], dtype=np.float64)), rate_fs, band_hz,
                                           profile)
        ref_band = mod.respiratory_filter(np.nan_to_num(np.asarray(ref[:n], dtype=np.float64)), rate_fs, band_hz,
                                          profile)
        lag, lag_r = part_lag(pred, ref, fs, dataset)
        aligned = shifted_output(pred[:n], lag)
        for window in range(count):
            span = slice(window * length, (window + 1) * length)
            p = np.asarray(pred[span], dtype=np.float64)
            r = np.asarray(ref[span], dtype=np.float64)
            valid, reason, ref_cto, _ = mod.reference_agreement(ref_band[span], rate_fs, rr_band, check)
            ref_rate = mod.fft_rr_bpm(ref_band[span], rate_fs, rr_band, check)
            # v6: the output's rate by the estimator of its reference (CapnoBase: with the f/2, f/3 check);
            # without the check as v5 (MAE_No_Harmonic_Check)
            pred_rate = mod.fft_rr_bpm(pred_band[span], rate_fs, rr_band, check)
            pred_plain = mod.fft_rr_bpm(pred_band[span], rate_fs, rr_band, False) if check else pred_rate
            scored = bool(valid) and finite_number(ref_rate) and finite_number(pred_rate)
            rows.append({"Part": part, "Window": window + 1, "Start_Sec": window * EVAL_SEC,
                         "Ref_Valid": bool(valid), "Ref_Exclusion_Reason": reason, "Ref_RR_CtO": ref_cto,
                         "Ref_RR": ref_rate, "Pred_RR": pred_rate, "Pred_RR_No_Check": pred_plain,
                         "AE": abs(pred_rate - ref_rate) if scored else float("nan"),
                         "AE_No_Check": (abs(pred_plain - ref_rate) if scored and finite_number(pred_plain)
                                         else float("nan")),
                         "Pred_Harmonic_Corrected": bool(scored and finite_number(pred_plain)
                                                         and pred_rate != pred_plain),
                         "PCC": pearson(p, r) if scored else float("nan"),
                         "PCC_Aligned": pearson(aligned[span], r) if scored else float("nan"),
                         # v7: delay corrected within a quarter of the breath period of this minute
                         **dict(zip(("PCC_Delay", "Delay_Sec"),
                                    delay_corrected_pcc(pred[:n], ref[:n], span.start, length, fs, ref_rate)
                                    if scored else (float("nan"), float("nan")))),
                         "Part_Lag_Sec": lag / float(fs), "Part_Lag_R": lag_r})
    return rows


def subject_scores(rows: Sequence[dict]) -> dict:
    ae = np.array([r["AE"] for r in rows], dtype=float)
    plain = np.array([r["AE_No_Check"] for r in rows], dtype=float)
    pcc = np.array([r["PCC"] for r in rows], dtype=float)
    aligned = np.array([r["PCC_Aligned"] for r in rows], dtype=float)
    delayed = np.array([r.get("PCC_Delay", np.nan) for r in rows], dtype=float)
    return {"MAE": float(np.nanmean(ae)) if np.isfinite(ae).any() else float("nan"),
            "PCC_Delay": float(np.nanmean(delayed)) if np.isfinite(delayed).any() else float("nan"),
            "MAE_No_Harmonic_Check": float(np.nanmean(plain)) if np.isfinite(plain).any() else float("nan"),
            "PCC": float(np.nanmean(pcc)) if np.isfinite(pcc).any() else float("nan"),
            "PCC_Aligned": float(np.nanmean(aligned)) if np.isfinite(aligned).any() else float("nan"),
            "Windows": int(len(rows)), "Windows_With_AE": int(np.isfinite(ae).sum()),
            "Windows_Selected": int(sum(bool(r.get("Ref_Valid")) for r in rows))}


# ===========================================================================
# Proposed (RRWaveNet, single model m0; v3: mk of --seed k)
# ===========================================================================

class _ThisCode:
    """The RRWaveNet part of this file as the proposed code of the comparison: mod.X is the global X of this file
    (its functions and settings, as the run has set them)."""

    def __getattr__(self, name: str):
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(name) from None


THIS_CODE = _ThisCode()
THIS_FILE = Path(__file__).resolve() if "__file__" in globals() else Path.cwd() / f"{NAME}.py"


def proposed_root(args, _dataset: str) -> Path:
    """The results of the RRWaveNet part (--results-root)."""
    return Path(args.results_root)


def proposed_module(_args, _dataset: str):
    """The proposed code (the RRWaveNet part of this file), its window setting and this file."""
    spec = next(s for s in WINDOW_SPECS if s.name == WINDOW)
    return THIS_CODE, spec, THIS_FILE


def proposed_fixed_variant(root: Path, mod, spec, key: str, member: int = 0) -> Tuple[str, str]:
    """The folder (full_wd{wd}) of the fixed weight decay of a 261226_RRWaveNet_revised_ICML_fv run: the value in its
    run_manifest.json, else its FIXED_WEIGHT_DECAY, when that folder has fold results; else the only full_wd*
    folder with fold results. Returns (variant, "") or ("", the reason)."""
    found = sorted(p.name for p in root.glob("full_wd*")
                   if (mod.condition_root(root, p.name, spec, key) / "Fold_Summaries").is_dir())
    # v3: the manifest of the seed (run_manifest_mk.json for k > 0), else that of v2
    manifest = (read_json(root / f"run_manifest{seed_suffix(member)}.json")
                or read_json(root / "run_manifest.json") or {})
    for value in ((manifest.get("weight_decay") or {}).get("value"), getattr(mod, "FIXED_WEIGHT_DECAY", None)):
        if finite_number(value) and mod.variant_name(float(value)) in found:
            return mod.variant_name(float(value)), ""
    if len(found) == 1:
        return found[0], ""
    return "", (f"no fold results of the fixed weight decay in {root}" if not found
                else f"several weight decay folders with results ({', '.join(found)}) and no recorded value")


def proposed_folds(args, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    """Every fold: m0 (the one model of the fold with "fixed"; of the chosen weight decay with "selected"): its
    recorded time, test outputs and model. v3: mk of --seed k."""
    member = int(args.seed)
    source = PROPOSED_SOURCES[dataset]
    root = proposed_root(args, dataset)
    mod, spec, script = proposed_module(args, dataset)
    key = KEYS[dataset]
    fixed_variant = ""
    if source.get("fixed"):
        fixed_variant, reason = proposed_fixed_variant(root, mod, spec, key, member)
        if not fixed_variant:
            skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": "", "Reason": reason})
            print(f"Proposed {dataset}: 0 folds ({reason})", flush=True)
            return {}
        summaries = mod.condition_root(root, fixed_variant, spec, key) / "Fold_Summaries"
        tags = sorted(p.name[: -len(f"_m{member}_summary.json")] for p in summaries.glob(f"*_m{member}_summary.json"))
    elif source["selected"]:
        selections = mod.selection_path(root, spec, key, "x").parent
        tags = sorted(p.name[: -len("_selection.json")] for p in selections.glob("*_selection.json"))
    else:
        summaries = mod.condition_root(root, source["variant"], spec, key) / "Fold_Summaries"
        tags = sorted(p.name[: -len(f"_m{member}_summary.json")] for p in summaries.glob(f"*_m{member}_summary.json"))
    folds = {}
    for tag in tags:
        variant = fixed_variant or source["variant"]
        if source["selected"]:
            variant = (read_json(mod.selection_path(root, spec, key, tag)) or {}).get("Selected_Variant")
            if not variant:
                skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": tag,
                                "Reason": "no weight decay selection"})
                continue
        condition = mod.condition_root(root, variant, spec, key)
        summary_path, _, prediction_path = mod.member_paths(condition, tag, member)
        summary = read_json(summary_path) or {}
        if not prediction_path.is_file():
            skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": tag,
                            "Reason": f"no test outputs ({prediction_path.name})"})
            continue
        folds[subject_key(tag)] = {
            "Subject": tag, "Variant": variant, "Predictions": prediction_path,
            "Checkpoint": condition / "Members" / f"m{member}" / "Models" / f"{mod.safe_tag(tag)}_best.pth",
            "Training_Seconds": float(summary["Elapsed_Sec"]) if finite_number(summary.get("Elapsed_Sec")) else float("nan"),
            "Epochs": float(summary["History_Epochs"]) if finite_number(summary.get("History_Epochs")) else float("nan"),
            "Train_Windows": float(summary["Train_Windows"]) if finite_number(summary.get("Train_Windows")) else float("nan"),
            "Val_Windows": float(summary["Val_Windows"]) if finite_number(summary.get("Val_Windows")) else 0.0,
            "Source": f"{root} ({script.name}, {variant} m{member})"}
    print(f"Proposed {dataset}: {len(folds)} folds (m{member}{', ' + fixed_variant if fixed_variant else ''}; {root})",
          flush=True)
    return folds


def proposed_series(path: Path, references: Optional[np.ndarray] = None
                    ) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float, int]:
    """The continuous parts of the test output and target (windows placed at their starts, overlaps averaged, as
    reconstruct_segment of the proposed code); also fs and the number of windows. 261228_ICML_Comparison_v4:
    `references` (the reference as recorded under every test window) replaces the stored one when given."""
    with np.load(path, allow_pickle=False) as data:
        predictions = np.asarray(data["predictions"], dtype=np.float64)
        # v4: the scored reference (CO2, impedance or belt after the profile's filter) when the run stored it
        # ("references"; for CapnoBase not the label-phase target), else the training target
        targets = np.asarray(data["references"] if "references" in data.files else data["targets"],
                             dtype=np.float64)
        if references is not None:
            targets = np.asarray(references, dtype=np.float64)
        segments = np.asarray(data["segment_ids"]).astype(int)
        starts = np.asarray(data["window_starts"]).astype(int)
        fs = float(data["fs"])
    predictions = predictions.reshape(len(predictions), -1)
    targets = targets.reshape(len(targets), -1)
    width = predictions.shape[1]
    series = []
    for segment in sorted(set(segments.tolist())):
        index = np.flatnonzero(segments == segment)
        end = int(starts[index].max()) + width
        pred_sum, true_sum, cover = np.zeros(end), np.zeros(end), np.zeros(end, dtype=int)
        for i in index:
            pred_sum[starts[i]:starts[i] + width] += np.nan_to_num(predictions[i])
            true_sum[starts[i]:starts[i] + width] += np.nan_to_num(targets[i])
            cover[starts[i]:starts[i] + width] += 1
        valid = cover > 0
        padded = np.concatenate([[False], valid, [False]])
        changes = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
        for left, right in changes:
            series.append((pred_sum[left:right] / cover[left:right], true_sum[left:right] / cover[left:right]))
    return series, fs, int(len(predictions))


def stored_reference_as_recorded(dataset: str) -> bool:
    """261228_ICML_Comparison_v4: whether the reference the RRWaveNet part stores in its test outputs is the recording
    (after the filter of the dataset's profile): no delay alignment and the polarity as recorded."""
    profile = ANALYSIS_PROFILES[DATASET_CONFIGS[KEYS[dataset]]["profile"]]
    return float(profile["max_target_lag_sec"]) <= 0.0 and profile.get("target_polarity") == "as_recorded"


def proposed_references(dataset: str, folds: Dict[str, dict], skipped: List[dict]) -> None:
    """261228_ICML_Comparison_v4: the reference as recorded of every proposed fold. Where the stored reference is not
    (CapnoBase: the capnogram moved by the delay alignment of the training target), it is rebuilt with the loader of
    the RRWaveNet part for the same test windows (fold["References"]); a fold is kept only when the loader gives back
    its stored reference exactly (the data and processing of its training), else it is left out (Skipped)."""
    if not folds:
        return
    if stored_reference_as_recorded(dataset):
        for fold in folds.values():
            fold["Reference"] = "as recorded (stored with the test outputs)"
        return
    spec = next(s for s in WINDOW_SPECS if s.name == WINDOW)
    subject_data = load_dataset(KEYS[dataset], spec)
    names = {safe_tag(subject): subject for subject in subject_data}
    for key in list(folds):
        fold = folds[key]
        record = subject_data.get(names.get(fold["Subject"], fold["Subject"]))
        with np.load(fold["Predictions"], allow_pickle=False) as data:
            stored = np.asarray(data["references"], dtype=np.float32) if "references" in data.files else None
            segments = np.asarray(data["segment_ids"]).astype(int)
            starts = np.asarray(data["window_starts"]).astype(int)
            width = int(np.asarray(data["predictions"]).reshape(len(segments), -1).shape[1])
        metadata = [{"segment_id": int(s), "start": int(t)} for s, t in zip(segments, starts)]
        reason = ""
        if record is None:
            reason = "not loaded by the loader"
        elif any(int(s) not in record["references"] for s in set(segments.tolist())):
            reason = "its test segments are not those of the loader"
        elif stored is None:
            reason = "no stored reference in its test outputs"
        else:
            aligned = reference_windows(record, metadata, width)
            if aligned.shape != stored.shape or not np.allclose(aligned, stored, rtol=1e-4, atol=1e-4,
                                                                equal_nan=True):
                reason = "the loader does not give back its stored reference (other data or processing)"
        if reason:
            skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": fold["Subject"],
                            "Reason": f"reference as recorded not rebuilt: {reason}"})
            del folds[key]
            continue
        fold["References"] = reference_windows(record, metadata, width, "signal_as_recorded")
        fold["Reference"] = ("as recorded: the capnogram before the delay alignment of the training target "
                             "(rebuilt by the loader, its aligned reference checked against the stored one)")
    del subject_data
    release_memory()


def proposed_inference(args, dataset: str, folds: Dict[str, dict], timer: Timer, device: torch.device,
                       out_root: Path, skipped: List[dict]) -> None:
    """Inference per window of the stored m0 (measured here; kept and reused). v3: of mk (--seed k), kept in
    proposed_{run} for m0 (as v2) and proposed_{run}_mk for k > 0."""
    run = PROPOSED_SOURCES[dataset]["run"] + seed_suffix(args.seed)
    todo = {}
    for key, fold in folds.items():
        parts = ("Inference_Times", f"proposed_{run}", dataset, f"{safe_name(fold['Subject'])}.json")
        found = None if args.remeasure else kept_path(out_root, *parts)
        stored = read_json(found) if found else None
        if stored and stored.get("Checkpoint_Signature") == file_signature(fold["Checkpoint"]):
            fold.update(stored)
        elif not args.no_inference:
            todo[key] = out_root.joinpath(*parts)
    if not todo:
        return
    mod, _, _ = proposed_module(args, dataset)
    source = PROPOSED_SOURCES[dataset]
    variants = mod.VARIANTS
    model = (variants[source["variant"]] if source["variant"] in variants else next(iter(variants.values()))) \
        .options.build().to(device).eval()
    generator = torch.Generator().manual_seed(0)
    for key, path in todo.items():
        fold = folds[key]
        if not Path(fold["Checkpoint"]).is_file():
            skipped.append({"Dataset": dataset, "Model": PROPOSED, "Subject": fold["Subject"],
                            "Reason": f"no stored model ({Path(fold['Checkpoint']).name}): no inference time"})
            continue
        model.load_state_dict(torch.load(fold["Checkpoint"], map_location=device))
        model.eval()
        _, fs, count = proposed_series(fold["Predictions"])
        width = int(round(10.0 * fs))
        inputs = torch.rand((count, 1, width), generator=generator)
        set_backend("proposed")
        seconds, runs = timer((PROPOSED, dataset), proposed_runner(model, inputs, args.proposed_batch, device))
        record = {"Test_Windows": count, "Inference_Seconds": seconds, "Inference_Runs": runs,
                  "Inference_Batch": int(args.proposed_batch), "Inference_Device": device_name(device),
                  "Checkpoint_Signature": file_signature(fold["Checkpoint"]),
                  "Measured": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_json(path, record)
        fold.update(record)
        print(f"  Proposed {dataset} {fold['Subject']}: {count} windows, {seconds / max(count, 1) * 1000:.3f} ms per "
              "window", flush=True)
    del model
    release(device)


# ===========================================================================
# Deep Corr-Encoder (261106 Final, CorrEncoderNet 01_low)
# ===========================================================================

def correncoder_module(args, device: torch.device):
    """The 261106 Final script (model, cache names, normalisation), the copy in its results folder first, set to the
    device used here."""
    in_run = Path(args.correncoder_root) / CORRENCODER_SCRIPT
    script = find_script([CORRENCODER_SCRIPT], args.correncoder_script or (in_run if in_run.is_file() else None),
                         [args.correncoder_root, args.scripts_dir])
    ce = load_script(script)
    ce.device = device
    ce.AMP_ENABLED = bool(ce.USE_AMP) and device.type == "cuda"
    ce.PIN_MEMORY = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return ce, script


def correncoder_config(ce) -> dict:
    return next(c for c in ce.MODEL_CONFIGS if tuple(c["feature_keys"]) == CORRENCODER_FEATURES)


def correncoder_root(args, dataset: str) -> Path:
    return Path(args.correncoder_root) / CORRENCODER_FOLDER / dataset


def correncoder_cache_files(ce, root: Path, dataset: str, subject: str) -> List[Path]:
    """The run's preprocessing cache of a subject (STEAM2: one file per session piece)."""
    cache, key = root / "Processed_Subject_Cache", KEYS[dataset]
    if dataset == "STEAM2":
        return sorted(cache.glob(f"{ce.safe_tag(key)}_{ce.safe_tag(subject)}__*_processed.npz"))
    single = Path(ce.get_cache_path(str(cache), key, subject))
    return [single] if single.is_file() else []


def correncoder_window_counts(ce, root: Path, dataset: str) -> Dict[str, int]:
    """Windows of every subject in the run's preprocessing cache (all its sessions)."""
    counts: Dict[str, int] = {}
    pattern = re.compile(rf"^{re.escape(ce.safe_tag(KEYS[dataset]))}_(.+?)(?:__.+)?_processed\.npz$")
    for path in sorted((root / "Processed_Subject_Cache").glob("*_processed.npz")):
        match = pattern.match(path.name)
        if match:
            with np.load(path, allow_pickle=False) as cached:
                counts[match.group(1)] = counts.get(match.group(1), 0) + int(len(cached["low"]))
    return counts


def correncoder_folds(args, dataset: str, skipped: List[dict], ce) -> Tuple[Dict[str, dict], str]:
    """Every fold of the per-subject table (a dataset not finished: its running table)."""
    root = correncoder_root(args, dataset)
    table = next((root / "Metrics" / name for name in CORRENCODER_TABLES if (root / "Metrics" / name).is_file()), None)
    if table is None:
        print(f"Deep Corr-Encoder {dataset}: no per-subject table in {root / 'Metrics'}", flush=True)
        return {}, "no table"
    frame = pd.read_csv(table, dtype={"Subject": str})
    if "Features" in frame.columns:
        frame = frame[frame["Features"].astype(str) == "+".join(CORRENCODER_FEATURES)]
    frame = frame.drop_duplicates("Subject", keep="last")
    name = correncoder_config(ce)["name"] if ce is not None else "01_low"
    counts = correncoder_window_counts(ce, root, dataset) if ce is not None else {}
    everyone = sorted(counts)
    folds = {}
    for row in frame.itertuples(index=False):
        subject = str(row.Subject)
        seconds = getattr(row, "Elapsed_Sec_From_Subject_Start", float("nan"))
        if not finite_number(seconds):
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
                            "Reason": f"no Elapsed_Sec_From_Subject_Start in {table.name}: no training time"})
        safe = ce.safe_tag(subject) if ce is not None else safe_name(subject)
        train_windows = val_windows = float("nan")
        if safe in counts:  # the run's split: its validation subjects (select_validation_subjects)
            train, val = ce.select_validation_subjects(everyone, safe)
            train_windows = float(sum(counts[s] for s in train))
            val_windows = float(sum(counts[s] for s in val))
        folds[subject_key(subject)] = {
            "Subject": subject, "Training_Seconds": float(seconds) if finite_number(seconds) else float("nan"),
            "Checkpoint": root / "Models" / f"{safe}_{name}_best.pth", "Epochs": float("nan"),
            "Train_Windows": train_windows, "Val_Windows": val_windows, "Source": str(root)}
    final = table.name == CORRENCODER_TABLES[0]
    note = f"{table.name} (final)" if final else f"{table.name} (the dataset has not finished: the folds done so far)"
    print(f"Deep Corr-Encoder {dataset}: {len(folds)} folds ({table.name}" + (")" if final else ", not finished)"),
          flush=True)
    return folds, note


def correncoder_outputs(args, dataset: str, folds: Dict[str, dict], ce, timer: Timer, device: torch.device,
                        out_root: Path, skipped: List[dict]) -> None:
    """The stored model of every fold on the subject's cached windows: its outputs (kept) and its inference time
    (measured here, kept). Both are made again when the stored model changes."""
    root = correncoder_root(args, dataset)
    model = None
    for fold in folds.values():
        subject = fold["Subject"]
        signature = file_signature(fold["Checkpoint"])
        parts = (CORRENCODER_STORE, dataset, f"{safe_name(subject)}.npz")
        timing_parts = ("Inference_Times", "correncoder_261106_final", dataset, f"{safe_name(subject)}.json")
        found = kept_path(out_root, *parts)
        record = read_json(found.with_suffix(".json")) if found else None
        if found and record and record.get("Checkpoint_Signature") == signature:
            fold["Outputs"] = found
        if not args.remeasure:
            timing_found = kept_path(out_root, *timing_parts)
            timing = read_json(timing_found) if timing_found else None
            if timing and timing.get("Checkpoint_Signature") == signature:
                fold.update(timing)
        need_outputs = "Outputs" not in fold
        need_timing = "Inference_Seconds" not in fold and not args.no_inference
        if not need_outputs and not need_timing:
            continue
        files = correncoder_cache_files(ce, root, dataset, subject) if ce is not None else []
        if ce is None or not Path(fold["Checkpoint"]).is_file() or not files:
            reason = (f"{CORRENCODER_SCRIPT} not loaded" if ce is None else
                      f"no stored model ({Path(fold['Checkpoint']).name})" if not Path(fold["Checkpoint"]).is_file()
                      else "no preprocessing cache (Processed_Subject_Cache)")
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
                            "Reason": f"{reason}: no outputs / inference time"})
            continue
        if model is None:
            model = ce.build_model_from_config(correncoder_config(ce))[0].to(device).eval()
        model.load_state_dict(torch.load(fold["Checkpoint"], map_location=device))
        model.eval()
        lows, ys = [], []
        for path in files:
            with np.load(path, allow_pickle=False) as cached:
                lows.append(np.asarray(cached["low"], dtype=np.float32))
                ys.append(np.asarray(cached["y"], dtype=np.float32))
        sizes = [len(x) for x in lows]
        # build_split_arrays of the run: every window z-scored, clipped at +-INPUT_CLIP_VALUE
        inputs = ce.to_channel_tensor(ce.instance_zscore_normalize(np.concatenate(lows, axis=0),
                                                                   clip_value=ce.INPUT_CLIP_VALUE))
        batch = int(ce.BATCH_SIZE)
        set_backend("correncoder")
        if need_outputs:
            predictions = correncoder_predict(ce, model, inputs, batch, device)
            arrays, offset = {}, 0
            for index, (size, y) in enumerate(zip(sizes, ys)):
                arrays[f"part{index}_prediction"] = predictions[offset:offset + size].astype(np.float32)
                arrays[f"part{index}_reference"] = y
                offset += size
            path = out_root.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, fs=np.asarray(float(getattr(ce, "FS_METRIC", 125))),
                                files=np.asarray([p.name for p in files]), **arrays)
            write_json(path.with_suffix(".json"), {"Checkpoint_Signature": signature, "Device": device_name(device),
                                                   "Windows": int(sum(sizes)), "Made": time.strftime("%Y-%m-%d %H:%M:%S")})
            fold["Outputs"] = path
        if need_timing:
            seconds, runs = timer((CORRENCODER, dataset), correncoder_runner(ce, model, inputs, batch, device))
            record = {"Test_Windows": int(len(inputs)), "Inference_Seconds": seconds, "Inference_Runs": runs,
                      "Inference_Batch": batch, "Mixed_Precision": bool(ce.AMP_ENABLED),
                      "Inference_Device": device_name(device), "Checkpoint_Signature": signature,
                      "Measured": time.strftime("%Y-%m-%d %H:%M:%S")}
            write_json(out_root.joinpath(*timing_parts), record)
            fold.update(record)
            print(f"  Deep Corr-Encoder {dataset} {subject}: {len(inputs)} windows, "
                  f"{seconds / max(len(inputs), 1) * 1000:.3f} ms per window", flush=True)
    del model
    release(device)


def correncoder_series(path: Path, signs: Optional[Dict[str, float]] = None
                       ) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float]:
    """Every cache file's 10 s windows joined in order (output, reference y). 261228_ICML_Comparison_v4: with
    `signs` ({cache file name: sign of its preprocessing}) the reference as recorded (y x sign)."""
    with np.load(path, allow_pickle=False) as data:
        fs = float(data["fs"])
        files = [str(name) for name in np.asarray(data["files"]).tolist()] if "files" in data.files else []
        names = sorted((k for k in data.files if re.fullmatch(r"part\d+_prediction", k)),
                       key=lambda k: int(re.findall(r"\d+", k)[0]))
        series = []
        for k in names:
            reference = np.asarray(data[k.replace("_prediction", "_reference")], dtype=np.float64).reshape(-1)
            if signs is not None:
                reference = reference * float(signs[files[int(re.findall(r"\d+", k)[0])]])
            series.append((np.asarray(data[k], dtype=np.float64).reshape(-1), reference))
    return series, fs


# v8: the Deep Corr-Encoder on every 10 s window (261229_DeepCorrEncoder_AllWindows), in {root}\{Dataset}\All_Windows
CORRENCODER_ALL_WINDOWS = "All_Windows"
CORRENCODER_ALL_WINDOWS_CODE = "261229_DeepCorrEncoder_AllWindows.py"


def correncoder_all_windows(args, dataset: str, ce, folds: Dict[str, dict], skipped: List[dict]) -> None:
    """v8: the outputs of the stored model of every fold on every 10 s window of the test subject (fold["All_Windows"]),
    used when the file was made with the fold's stored model (its checkpoint signature); else no MAE / PCC (Skipped)."""
    root = correncoder_root(args, dataset) / CORRENCODER_ALL_WINDOWS
    done = 0
    for fold in folds.values():
        safe = ce.safe_tag(fold["Subject"]) if ce is not None else safe_name(fold["Subject"])
        path = root / f"{safe}_all_windows.npz"
        reason = ""
        if not path.is_file():
            reason = f"no {path.name} (run {CORRENCODER_ALL_WINDOWS_CODE})"
        else:
            with np.load(path, allow_pickle=False) as data:
                stored = str(data["checkpoint_signature"]) if "checkpoint_signature" in data.files else ""
            if stored != file_signature(fold["Checkpoint"]):
                reason = f"{path.name} not made with the fold's stored model (run {CORRENCODER_ALL_WINDOWS_CODE} again)"
        if reason:
            fold.pop("Outputs", None)
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": fold["Subject"],
                            "Reason": f"{reason}: no MAE / PCC"})
            continue
        fold["All_Windows"] = path
        fold["Reference"] = "as recorded, every 10 s window (its quality check not applied; " \
                            f"{CORRENCODER_ALL_WINDOWS_CODE})"
        done += 1
    print(f"Deep Corr-Encoder {dataset}: every 10 s window for {done} of {len(folds)} subjects ({root})", flush=True)


def correncoder_series_all(path: Path) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float]:
    """v8: every recording's windows joined in order (contiguous: stride 10 s, none left out): (output, reference as
    recorded)."""
    with np.load(path, allow_pickle=False) as data:
        fs = float(data["fs"])
        names = sorted((k for k in data.files if re.fullmatch(r"part\d+_prediction", k)),
                       key=lambda k: int(re.findall(r"\d+", k)[0]))
        series = [(np.asarray(data[k], dtype=np.float64).reshape(-1),
                   np.asarray(data[k.replace("_prediction", "_reference")], dtype=np.float64).reshape(-1))
                  for k in names]
    return series, fs


def correncoder_reference_signs(args, dataset: str, ce, folds: Dict[str, dict], skipped: List[dict]) -> None:
    """261228_ICML_Comparison_v4: the polarity its preprocessing gave the reference of every recording (STEAM2: session
    piece) of the compared subjects - align_phase_only of the 261106 code flips it when the whole-recording 0.1-0.5 Hz
    PPG and reference correlate negatively - recomputed with its own code (preprocess_subject_windows) from the
    recordings of the RRWaveNet part, so that its windows are scored against the reference as recorded
    (fold["Reference_Signs"]: {cache file name: sign}). A recording's sign is used only when the windows recomputed
    that way equal those of the run's cache; a subject without every sign has no MAE / PCC (Skipped)."""
    folds = {k: f for k, f in folds.items() if "Outputs" in f}
    if not folds or ce is None:
        return
    key = KEYS[dataset]
    for field in ("data_path", "ppg_dir", "rsp_dir"):
        if field in DATASET_CONFIGS[key] and field in ce.DATASET_CONFIGS[key]:
            ce.DATASET_CONFIGS[key][field] = DATASET_CONFIGS[key][field]
    # v5: made once per run and dataset (the same recordings for every seed)
    recordings = (key,) + tuple(str(DATASET_CONFIGS[key].get(f, "")) for f in ("data_path", "ppg_dir", "rsp_dir"))
    if recordings not in _CE_RECOMPUTED:
        _CE_RECOMPUTED[recordings] = correncoder_recompute(dataset, ce)
    found = _CE_RECOMPUTED[recordings]
    root = correncoder_root(args, dataset)
    flipped = recordings_used = 0
    for fold in folds.values():
        signs, reason = {}, ""
        for path in correncoder_cache_files(ce, root, dataset, fold["Subject"]):
            item = found.get(path.name)
            if item is None:
                reason = f"{path.name} not made again from the recordings"
                break
            with np.load(path, allow_pickle=False) as cached:
                stored = np.asarray(cached["y"], dtype=np.float32)
            if stored.shape != item[1].shape or not np.allclose(stored, item[1], rtol=1e-4, atol=1e-5):
                reason = f"{path.name}: the windows made again differ from the run's cache (other data)"
                break
            signs[path.name] = item[0]
        if not reason and not signs:
            reason = "no preprocessing cache"
        if reason:
            fold.pop("Outputs", None)
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": fold["Subject"],
                            "Reason": f"polarity of its reference not recovered ({reason}): no MAE / PCC"})
            continue
        fold["Reference_Signs"] = signs
        flipped += sum(sign < 0 for sign in signs.values())
        recordings_used += len(signs)
        count = sum(sign < 0 for sign in signs.values())
        fold["Reference"] = (f"as recorded: the polarity flip of its preprocessing undone ({count} of {len(signs)} "
                             "recordings flipped by it)")
    done = sum("Reference_Signs" in f for f in folds.values())
    print(f"Deep Corr-Encoder {dataset}: reference as recorded for {done} of {len(folds)} subjects; its "
          f"preprocessing had flipped {flipped} of {recordings_used} recordings", flush=True)


def correncoder_recompute(dataset: str, ce) -> Dict[str, Tuple[float, np.ndarray]]:
    """v4 (v5: its own function, called once per run and dataset): the preprocessing of the 261106 code run again on
    every recording of the dataset (an empty cache folder, the run's cache not read), with the sign its
    align_phase_only gave the reference; {cache file name: (sign, windows y)}."""
    key = KEYS[dataset]
    prepare, align = ce.preprocess_subject_windows, ce.align_phase_only
    state: Dict[str, object] = {"sign": 1.0, "cache": ""}
    found: Dict[str, Tuple[float, np.ndarray]] = {}

    def align_recorded(ppg_ref, target_sig):
        out = align(ppg_ref, target_sig)
        base = np.asarray(ce.sanitize_signal(target_sig))[: len(out)]
        state["sign"] = -1.0 if np.any(base) and np.array_equal(out, -base) else 1.0
        return out

    def prepare_recorded(dataset_key, subject, ppg_raw, target_raw, fs, cache_dir):
        del cache_dir  # the run's cache is not read: an empty folder instead
        state["sign"] = 1.0
        data = prepare(dataset_key, subject, ppg_raw, target_raw, fs, state["cache"])
        if data is not None:
            found[Path(ce.get_cache_path(str(state["cache"]), dataset_key, subject)).name] = (
                float(state["sign"]), np.asarray(data["y"], dtype=np.float32))
        return None  # nothing kept in memory

    with tempfile.TemporaryDirectory() as scratch:
        state["cache"] = scratch  # empty: every recording is preprocessed again (the run's cache is not read)
        ce.preprocess_subject_windows, ce.align_phase_only = prepare_recorded, align_recorded
        try:
            ce.load_dataset(key, {"cache": scratch})
        except Exception as exc:
            print(f"Deep Corr-Encoder {dataset}: recordings not read again ({type(exc).__name__}: {exc})", flush=True)
        finally:
            ce.preprocess_subject_windows, ce.align_phase_only = prepare, align
    return found


# ===========================================================================
# RespDiff (official code, the 400-epoch run): finished folds only
# ===========================================================================

def respdiff_folds(args, dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    root = Path(args.respdiff_run_root) / args.respdiff_variant / dataset
    folds, other_epochs = {}, 0
    for path in sorted((root / "Fold_Results").glob(f"*_{RESPDIFF_SAMPLING}.json")):
        summary = read_json(path) or {}
        subject = str(summary.get("Subject", path.name[: -len(f"_{RESPDIFF_SAMPLING}.json")]))
        key = summary.get("Training_Key") or {}
        if int(key.get("Epochs", -1)) != int(args.respdiff_epochs):
            other_epochs += 1
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"trained with {key.get('Epochs')} epochs, not {args.respdiff_epochs}"})
            continue
        prediction = root / "Predictions" / f"{subject}_{RESPDIFF_SAMPLING}.npz"
        if not prediction.is_file():
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"no test waveforms ({prediction.name})"})
            continue
        segments = summary.get("Segments")
        sampling = summary.get("Sampling_Seconds")
        folds[subject_key(subject)] = {
            "Subject": subject, "Predictions": prediction,
            "Training_Seconds": float(summary["Training_Seconds"]) if finite_number(summary.get("Training_Seconds"))
            else float("nan"),
            "Test_Windows": int(segments) if finite_number(segments) else float("nan"),
            "Inference_Seconds": float(sampling) if finite_number(sampling) else float("nan"),
            "Inference_Device": "recorded by the run", "Epochs": float(key["Epochs"]),
            "Train_Windows": float(key["Train_Segments"]) if finite_number(key.get("Train_Segments")) else float("nan"),
            "Val_Windows": 0.0, "Source": str(root)}
    print(f"RespDiff {dataset}: {len(folds)} finished {args.respdiff_epochs}-epoch folds ({root})"
          + (f"; {other_epochs} of other epochs left out" if other_epochs else ""), flush=True)
    return folds


def respdiff_series(path: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    with np.load(path, allow_pickle=False) as data:
        names = sorted((k for k in data.files if re.fullmatch(r"recording\d+_prediction", k)),
                       key=lambda k: int(re.findall(r"\d+", k)[0]))
        return [(np.asarray(data[k], dtype=np.float64).reshape(-1),
                 np.asarray(data[k.replace("_prediction", "_reference")], dtype=np.float64).reshape(-1))
                for k in names]


# ===========================================================================
# Parameters
# ===========================================================================

def parameters(args, datasets: Sequence[str], ce) -> pd.DataFrame:
    rows = []
    counts = {}
    for dataset in datasets:
        try:
            mod, _, script = proposed_module(args, dataset)
            source = PROPOSED_SOURCES[dataset]
            variants = mod.VARIANTS
            build = (variants[source["variant"]] if source["variant"] in variants else next(iter(variants.values())))
            counts[f"{dataset} ({script.name})"] = count_parameters(build.options.build())
        except Exception as exc:
            print(f"Proposed parameters ({dataset}) not counted: {exc}", flush=True)
    if counts:
        values = sorted(set(counts.values()))
        rows.append({"Model": PROPOSED, "Parameters": values[0] if len(values) == 1 else float("nan"),
                     "Counted_From": "; ".join(f"{k}: {v:,}" for k, v in counts.items())})
    if ce is not None:
        rows.append({"Model": CORRENCODER, "Parameters": count_parameters(
            ce.build_model_from_config(correncoder_config(ce))[0]), "Counted_From": CORRENCODER_SCRIPT})
    try:
        script = find_script(RESPDIFF_SCRIPTS, args.respdiff_script, [args.respdiff_run_root, args.scripts_dir])
        rd = load_script(script)
        rows.append({"Model": RESPDIFF, "Parameters": count_parameters(
            rd.DiffusionPipeline(rd.VARIANTS[args.respdiff_variant], torch.device("cpu"))), "Counted_From": script.name})
    except Exception as exc:
        found = sorted((Path(args.respdiff_run_root) / args.respdiff_variant).glob("*/Models/*_final.pth"))
        count = state_parameters(found[0], buffers=("alpha_torch",)) if found else float("nan")
        rows.append({"Model": RESPDIFF, "Parameters": count,
                     "Counted_From": (f"the stored model {found[0].name}" if found else "not counted")
                     + f" (script not loaded: {type(exc).__name__}: {exc})"})
    frame = pd.DataFrame(rows)
    frame["Parameters_M"] = pd.to_numeric(frame["Parameters"], errors="coerce") / 1e6
    return frame


def model_flops(args, datasets: Sequence[str], ce) -> Dict[str, dict]:
    """FLOPs of every model (count_flops on the CPU): forward per window, training per window (3 x forward; RespDiff:
    one noise network pass per segment), inference per window (RespDiff: the PPG encoders once and the noise network
    NUM_STEPS x N_SAMPLES times per segment) and per minute of PPG."""
    flops: Dict[str, dict] = {}
    for dataset in datasets:
        try:
            mod, _, script = proposed_module(args, dataset)
            source = PROPOSED_SOURCES[dataset]
            variants = mod.VARIANTS
            model = (variants[source["variant"]] if source["variant"] in variants else next(iter(variants.values()))) \
                .options.build().eval()
            width = int(round(10.0 * float(mod.TARGET_FS)))
            forward = count_flops(model, forward_call(model, torch.zeros(1, 1, width)))
            flops[PROPOSED] = {"Forward": forward, "Training": TRAINING_FLOPS_FACTOR * forward, "Inference": forward,
                               "Windows_per_min": PROPOSED_WINDOWS_PER_MIN,
                               "Window": f"10 s at {mod.TARGET_FS} Hz ({width} samples)", "Counted_From": script.name}
            break
        except Exception as exc:
            print(f"Proposed FLOPs ({dataset}) not counted: {exc}", flush=True)
    if ce is not None:
        model = ce.build_model_from_config(correncoder_config(ce))[0].cpu().eval()
        width = int(round(float(ce.WIN_SEC) * float(getattr(ce, "FS_METRIC", 125))))
        forward = count_flops(model, forward_call(model, torch.zeros(1, 1, width)))
        flops[CORRENCODER] = {"Forward": forward, "Training": TRAINING_FLOPS_FACTOR * forward, "Inference": forward,
                              "Windows_per_min": CORRENCODER_WINDOWS_PER_MIN,
                              "Window": f"{ce.WIN_SEC:g} s at {getattr(ce, 'FS_METRIC', 125)} Hz ({width} samples)",
                              "Counted_From": CORRENCODER_SCRIPT}
    try:
        script = find_script(RESPDIFF_SCRIPTS, args.respdiff_script, [args.respdiff_run_root, args.scripts_dir])
        rd = load_script(script)
        network = rd.DiffusionPipeline(rd.VARIANTS[args.respdiff_variant], torch.device("cpu")).diffusion_model.eval()
        ppg, noise = torch.zeros(1, 1, int(rd.SEGMENT_LEN)), torch.zeros(1, 1, int(rd.SEGMENT_LEN))
        step = torch.zeros(1, dtype=torch.long)
        encoders = count_flops(network, lambda: network.ppg_features(ppg))
        with torch.no_grad():
            parts = network.ppg_features(ppg)
        head = count_flops(network, lambda: network.head(network.features(parts, noise, step)))
        evaluations = int(rd.NUM_STEPS) * int(rd.N_SAMPLES)
        flops[RESPDIFF] = {"Forward": encoders + head, "Training": TRAINING_FLOPS_FACTOR * (encoders + head),
                           "Inference": encoders + evaluations * head, "Windows_per_min": RESPDIFF_WINDOWS_PER_MIN,
                           "Window": f"{rd.SEGMENT_SEC} s at {rd.FS} Hz ({rd.SEGMENT_LEN} samples); sampling: "
                                     f"{rd.NUM_STEPS} steps x {rd.N_SAMPLES} samples",
                           "Counted_From": script.name}
    except Exception as exc:
        print(f"RespDiff FLOPs not counted: {type(exc).__name__}: {exc}", flush=True)
    return flops


def flops_table(flops: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        if model not in flops:
            continue
        f = flops[model]
        rows.append({"Model": model, "Window": f["Window"], "Forward_MFLOPs_per_Window": f["Forward"] / 1e6,
                     "Training_MFLOPs_per_Window": f["Training"] / 1e6,
                     "Inference_MFLOPs_per_Window": f["Inference"] / 1e6, "Windows_per_Minute": f["Windows_per_min"],
                     "Inference_GFLOPs_per_Minute": f["Inference"] * f["Windows_per_min"] / 1e9,
                     "Counted_From": f["Counted_From"]})
    return pd.DataFrame(rows)


# ===========================================================================
# Statistics and tables
# ===========================================================================

def significance(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def blocks(frame: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Subjects x models of a measure: the models with values (the Deep Corr-Encoder has no training FLOPs per fold),
    the subjects every one of them has."""
    part = frame.assign(Block=frame["Dataset"] + ":" + frame["Key"])
    table = part.pivot_table(index="Block", columns="Model", values=measure, aggfunc="first", dropna=False)
    table = table.reindex(columns=list(MODELS))
    return table.dropna(axis=1, how="all").dropna()


def group_frames(subjects: pd.DataFrame) -> List[Tuple[str, pd.DataFrame]]:
    present = [d for d in DATASETS if d in set(subjects["Dataset"])]
    out = [(d, subjects[subjects["Dataset"] == d]) for d in present]
    if present:
        out.append((ALL, subjects[subjects["Dataset"].isin(present)]))
    return out


def statistics(subjects: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows, friedman_rows, posthoc_rows = [], [], []
    for group, frame in group_frames(subjects):
        for measure in MEASURES:
            table = blocks(frame, measure)
            n = int(len(table))
            if n == 0:
                continue
            models = list(table.columns)
            for model in models:
                v = table[model].to_numpy(float)
                q1, median, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
                sd_value = float(np.std(v, ddof=1)) if n > 1 else float("nan")
                summary_rows.append({"Dataset": group, "Measure": measure, "Unit": MEASURES[measure]["unit"],
                                     "Model": model, "Subjects": n, "Mean": float(np.mean(v)), "SD": sd_value,
                                     "Median": median, "Q1": q1, "Q3": q3,
                                     "Mean_SD": label_text(float(np.mean(v)), sd_value, measure)})
            chi2 = p = float("nan")
            if n >= 2 and len(models) >= 3:
                try:
                    chi2, p = (float(x) for x in friedmanchisquare(*[table[m].to_numpy(float) for m in models]))
                except ValueError:
                    pass
            friedman_rows.append({"Dataset": group, "Measure": measure, "Models": " vs ".join(models), "Subjects": n,
                                  "Chi_Square": chi2, "P": p, "Significance": significance(p),
                                  "Note": "" if len(models) >= 3 else "two models: Wilcoxon test only"})
            pairs = list(itertools.combinations(models, 2))
            for a, b in pairs:
                x, y = table[a].to_numpy(float), table[b].to_numpy(float)
                w = pw = float("nan")
                if n >= 2 and np.any(x != y):
                    try:
                        w, pw = (float(v) for v in wilcoxon(x, y, alternative="two-sided"))
                    except ValueError:
                        pass
                adjusted = min(1.0, pw * len(pairs)) if np.isfinite(pw) else float("nan")
                posthoc_rows.append({"Dataset": group, "Measure": measure, "Model_A": a, "Model_B": b,
                                     "Subjects": n, "Wilcoxon_W": w, "P": pw, "P_Bonferroni": adjusted,
                                     "Significance": significance(adjusted),
                                     "Median_A": float(np.median(x)), "Median_B": float(np.median(y)),
                                     "Subjects_A_Lower": int(np.sum(x < y)), "Subjects_B_Lower": int(np.sum(y < x))})
    return pd.DataFrame(summary_rows), pd.DataFrame(friedman_rows), pd.DataFrame(posthoc_rows)


# ===========================================================================
# Graphs (the style of the results slide)
# ===========================================================================

def number_text(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    size = abs(value)
    if size >= 1000:
        return f"{value:,.0f}"
    if size >= 100:
        return f"{value:.0f}"
    if size >= 10:
        return f"{value:.1f}"
    if size >= 0.1 or size == 0:
        return f"{value:.2f}"
    return f"{value:.3g}"


def label_text(mean: float, sd_value: float, measure: str) -> str:
    if np.isfinite(sd_value) and abs(sd_value) <= 1e-9 * max(abs(mean), 1e-300):
        sd_value = 0.0  # equal values (rounding noise)
    if measure in ("MAE", "MAE_No_Harmonic_Check", "PCC", "PCC_Aligned", "PCC_Delay"):
        return f"{mean:.2f} ± {sd_value:.2f}" if np.isfinite(sd_value) else f"{mean:.2f}"
    size = abs(mean)
    # the mean with 3 significant digits (at least 0 decimals), the SD with the same decimals
    decimals = 0 if size >= 100 else 1 if size >= 10 else 2 if size >= 1 or size == 0 else \
        int(math.ceil(-math.log10(size))) + 2
    if not np.isfinite(sd_value):
        return f"{mean:,.{decimals}f}"
    return f"{mean:,.{decimals}f} ± {sd_value:,.{decimals}f}"


def style_axes(ax, log: bool) -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#333333")
        ax.spines[side].set_linewidth(0.8)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8, length=2, color="#333333")
    ax.tick_params(axis="x", length=0, labelbottom=False)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number_text(value)))
        ax.yaxis.set_minor_formatter(NullFormatter())


def shifted(y: float, k: float, span: float, log: bool) -> float:
    """y moved up by k x the axis span (log axis: in decades)."""
    return float(y * 10 ** (k * span)) if log else float(y + k * span)


def draw_panel(ax, table: pd.DataFrame, pairs: pd.DataFrame, measure: str, title: str) -> None:
    """Bars (mean, SD error bar, "mean +- SD" above), brackets of the significant pairs."""
    log = MEASURES[measure]["log"]
    style_axes(ax, log)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=22)
    if table.empty:
        ax.text(0.5, 0.5, "no subjects", transform=ax.transAxes, ha="center", va="center", fontsize=11)
        return
    models = list(table.columns)
    x = np.arange(len(models), dtype=float)
    means = np.array([table[m].mean() for m in models])
    sds = np.array([table[m].std(ddof=1) if len(table) > 1 else 0.0 for m in models])
    sds = np.nan_to_num(sds)
    tops = means + sds
    if log:
        positive = np.concatenate([table[m].to_numpy(float) for m in models])
        positive = positive[positive > 0]
        low = 10 ** math.floor(math.log10(max(positive.min() if len(positive) else 1e-3, 1e-12) / 2))
        lower = np.minimum(sds, means - low * 1.01)
        ax.bar(x, means - low, width=0.62, bottom=low, color=[COLORS[m] for m in models], zorder=2)
        ax.errorbar(x, means, yerr=[np.maximum(lower, 0), sds], fmt="none", ecolor="#1A1A1A", elinewidth=0.9,
                    capsize=3, capthick=0.9, zorder=3)
        span = math.log10(max(tops.max(), low * 10)) - math.log10(low)
    else:
        ax.bar(x, means, width=0.62, color=[COLORS[m] for m in models], zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt="none", ecolor="#1A1A1A", elinewidth=0.9, capsize=3, capthick=0.9,
                    zorder=3)
        low = min(0.0, float(np.min(means)) * 1.15)  # from 0 as the slide (PCC: below 0 when a mean is)
        span = float(max(tops.max(), 1e-9) - low)
    for xi, mean, sd_value, top in zip(x, means, sds, tops):
        text = label_text(mean, sd_value if len(table) > 1 else float("nan"), measure)
        ax.text(xi, shifted(top, 0.03, span, log), text, ha="center", va="bottom",
                fontsize=12 if len(text) <= 14 else 10, fontweight="bold", zorder=4)
    level = shifted(tops.max(), 0.16, span, log)
    significant = pairs[pairs["Significance"].isin(["*", "**"])] if not pairs.empty else pairs
    order = sorted(significant.itertuples(index=False),
                   key=lambda r: abs(models.index(r.Model_A) - models.index(r.Model_B)))
    for row in order:
        i, j = sorted((models.index(row.Model_A), models.index(row.Model_B)))
        leg = shifted(level, -0.05, span, log)
        ax.plot([x[i], x[i], x[j], x[j]], [leg, level, level, leg], color="#1A1A1A", linewidth=1.0, zorder=4)
        ax.text((x[i] + x[j]) / 2, shifted(level, 0.015, span, log), row.Significance, ha="center", va="bottom", fontsize=12,
                zorder=4)
        level = shifted(level, 0.13, span, log)
    if log:  # whole decades, so that the axis has at least two labelled ticks
        ax.set_ylim(low, 10 ** math.ceil(math.log10(shifted(level, 0.05, span, log))))
    else:
        ax.set_ylim(low, shifted(level, 0.02, span, log))
    ax.set_xlim(-0.6, len(models) - 0.4)
    missing = [m for m in MODELS if m not in models]
    if missing:
        why = "epochs trained not recorded" if measure == "Training_TFLOPs_per_fold" else "no value"
        ax.text(0.02, 0.97, f"{', '.join(missing)}: {why}", transform=ax.transAxes, ha="left", va="top",
                fontsize=9, color="#555555")


def legend(fig, anchor: Tuple[float, float]) -> None:
    handles = [Rectangle((0, 0), 1, 1, facecolor=COLORS[m], edgecolor="#333333", linewidth=1.2) for m in LEGEND_ORDER]
    leg = fig.legend(handles, list(LEGEND_ORDER), loc="upper left", bbox_to_anchor=anchor, frameon=False,
                     handlelength=2.2, handleheight=0.7, fontsize=13, labelspacing=0.3)
    for text in leg.get_texts():
        text.set_fontweight("bold")


def figure_per_dataset(subjects: pd.DataFrame, posthoc: pd.DataFrame, measure: str, path: Path) -> Optional[Path]:
    datasets = [d for d in DATASETS if d in set(subjects["Dataset"])]
    if not datasets:
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 5.4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        table = blocks(subjects[subjects["Dataset"] == dataset], measure)
        pairs = posthoc[(posthoc["Dataset"] == dataset) & (posthoc["Measure"] == measure)] if not posthoc.empty \
            else posthoc
        draw_panel(ax, table, pairs, measure, DATASET_TITLES[dataset])
    axes[0][0].set_ylabel(MEASURES[measure]["label"], fontsize=16, fontweight="bold")
    legend(fig, (0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def figure_grand(subjects: pd.DataFrame, posthoc: pd.DataFrame, measure: str, path: Path) -> Optional[Path]:
    if subjects.empty:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    table = blocks(subjects, measure)
    pairs = posthoc[(posthoc["Dataset"] == ALL) & (posthoc["Measure"] == measure)] if not posthoc.empty else posthoc
    present = [DATASET_TITLES[d] for d in DATASETS if d in set(subjects["Dataset"])]
    draw_panel(ax, table, pairs, measure, f"Grand average ({', '.join(present)})")
    ax.title.set_fontsize(12)
    ax.set_ylabel(MEASURES[measure]["label"], fontsize=16, fontweight="bold")
    legend(fig, (0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.76))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def figure_constant(values: Dict[str, float], title: str, ylabel: str, path: Path) -> Optional[Path]:
    """One value per model (parameters, inference FLOPs per minute): bars on a log axis with their values."""
    values = {m: float(v) for m, v in values.items() if finite_number(v) and float(v) > 0}
    if not values:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    style_axes(ax, True)
    models = [m for m in MODELS if m in values]
    x = np.arange(len(models), dtype=float)
    heights = np.array([values[m] for m in models])
    low = 10 ** math.floor(math.log10(heights.min() / 3))
    ax.bar(x, heights - low, bottom=low, width=0.62, color=[COLORS[m] for m in models], zorder=2)
    for xi, value in zip(x, heights):
        ax.text(xi, value * 1.25, f"{value:,.0f}" if value >= 100 else number_text(value), ha="center",
                va="bottom", fontsize=12, fontweight="bold", zorder=4)
    ax.set_ylim(low, heights.max() * 12)
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=22)
    ax.set_ylabel(ylabel, fontsize=16, fontweight="bold")
    legend(fig, (0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.76))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


# ===========================================================================
# Main
# ===========================================================================

def add_comparison_arguments(p: argparse.ArgumentParser) -> None:
    """Options of the comparison part (those of 261226_Comparison_fv_ICML_v4; --datasets, --subjects, --gpu and
    --force-cpu are those of the RRWaveNet part)."""
    p.add_argument("--repeats", type=int, default=3, help="timed runs per fold (median)")
    p.add_argument("--warmup", type=int, default=1, help="untimed runs before the first fold of a model and dataset")
    p.add_argument("--remeasure", action="store_true", help="measure the inference times again")
    p.add_argument("--no-inference", action="store_true", help="only the kept inference times")
    p.add_argument("--proposed-batch", type=int, default=PROPOSED_BATCH)
    p.add_argument("--correncoder-root", type=Path, default=CORRENCODER_ROOT)
    p.add_argument("--correncoder-script", type=Path, default=None, help=f"default: {CORRENCODER_SCRIPT}")
    p.add_argument("--respdiff-run-root", type=Path, default=RESPDIFF_RUN_ROOT)
    p.add_argument("--respdiff-epochs", type=int, default=RESPDIFF_EPOCHS)
    p.add_argument("--respdiff-variant", choices=("respdiff_fft", "respdiff_nofft"), default=RESPDIFF_VARIANT)
    p.add_argument("--respdiff-script", type=Path, default=None, help="for the parameter count")
    p.add_argument("--scripts-dir", type=Path, default=None, help="a further folder to search the scripts in")
    p.add_argument("--comparison-root", type=Path, default=OUTPUT_ROOT, help="results of the comparison part")
    p.add_argument("--reuse-root", nargs="*", type=Path, default=list(REUSE_ROOTS),
                   help="further results folders whose kept Deep Corr-Encoder outputs and inference times are reused")


def write_excel(path: Path, sheets: Dict[str, pd.DataFrame]) -> Optional[Path]:
    """The workbook, built in memory: openpyxl (or xlsxwriter in memory); a workbook open in Excel: written next to it
    with the time in its name. The CSV files (written first) hold the same tables."""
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
            except PermissionError as exc:
                errors.append(f"{target.name}: {exc}")
                break
            except Exception as exc:
                errors.append(f"{engine}: {type(exc).__name__}: {exc}")
    print("Excel file not written (" + "; ".join(errors) + "); the CSV files have the same tables", flush=True)
    return None


def model_rows(dataset: str, key: str, model: str, fold: dict, series, fs: float, windows_per_min: float,
               window_rows: List[dict], flops: Optional[dict]) -> dict:
    """One subject of one model: its scores, training time, inference time per minute of PPG and training FLOPs."""
    rows = score_windows(series, fs, dataset)
    for row in rows:
        window_rows.append({"Dataset": dataset, "Subject": fold["Subject"], "Model": model,
                            "Issue_Subject": is_issue(dataset, fold["Subject"]), **row})
    scores = subject_scores(rows)
    count, seconds = fold.get("Test_Windows"), fold.get("Inference_Seconds")
    per_min = (float(seconds) / float(count) * windows_per_min * 1000.0
               if finite_number(seconds) and finite_number(count) and float(count) > 0 else float("nan"))
    training = fold.get("Training_Seconds", float("nan"))
    per_epoch = per_fold = float("nan")
    if flops and finite_number(fold.get("Train_Windows")):
        per_epoch = (float(fold["Train_Windows"]) * flops["Training"]
                     + float(fold.get("Val_Windows") or 0.0) * flops["Forward"]) / 1e12
        if finite_number(fold.get("Epochs")):
            per_fold = per_epoch * float(fold["Epochs"])
    return {"Dataset": dataset, "Key": key, "Subject": fold["Subject"], "Model": model,
            "MAE": scores["MAE"], "MAE_No_Harmonic_Check": scores["MAE_No_Harmonic_Check"],
            "PCC": scores["PCC"], "PCC_Aligned": scores["PCC_Aligned"], "PCC_Delay": scores["PCC_Delay"],
            "Windows_60s": scores["Windows"],
            "Windows_Selected": scores["Windows_Selected"],
            "Windows_With_AE": scores["Windows_With_AE"],
            "Training_Time_min": float(training) / 60.0 if finite_number(training) else float("nan"),
            "Inference_ms_per_min": per_min, "Training_TFLOPs_per_epoch": per_epoch,
            "Training_TFLOPs_per_fold": per_fold, "Epochs_Trained": fold.get("Epochs", float("nan")),
            "Train_Windows": fold.get("Train_Windows", float("nan")),
            "Val_Windows": fold.get("Val_Windows", float("nan")), "Test_Windows": count,
            "Inference_Device": fold.get("Inference_Device", ""), "Issue_Subject": is_issue(dataset, fold["Subject"]),
            "Reference": fold.get("Reference", ""), "Source": fold.get("Source", "")}


def minutes_table(windows: pd.DataFrame) -> pd.DataFrame:
    """v4: per dataset and model the 60 s windows, the selected ones and the reasons of the others."""
    if windows.empty or "Ref_Valid" not in windows:
        return pd.DataFrame()
    rows = []
    for (dataset, model), part in windows.groupby(["Dataset", "Model"], sort=False):
        valid = part["Ref_Valid"].astype(bool)
        by_subject = valid.groupby(part["Subject"]).any()
        reasons = part.loc[~valid, "Ref_Exclusion_Reason"].fillna("").astype(str).value_counts()
        rows.append({"Dataset": dataset, "Model": model, "Minutes": int(len(part)),
                     "Selected_Minutes": int(valid.sum()),
                     "Selected_Pct": float(100.0 * valid.mean()) if len(part) else float("nan"),
                     "Subjects": int(by_subject.size), "Subjects_With_Selected": int(by_subject.sum()),
                     **{f"Excluded_{k}": int(v) for k, v in reasons.items() if k}})
    return pd.DataFrame(rows).fillna(0)


def harmonic_table(windows: pd.DataFrame) -> pd.DataFrame:
    """v6: per dataset and model the scored minutes whose output rate the f/2, f/3 check changed: of them with a
    smaller, a larger and the same error, and the change of the summed error (breaths/min; negative = smaller)."""
    if windows.empty or "Pred_Harmonic_Corrected" not in windows:
        return pd.DataFrame()
    rows = []
    for (dataset, model), part in windows.groupby(["Dataset", "Model"], sort=False):
        scored = part[part["AE"].notna()]
        changed = scored[scored["Pred_Harmonic_Corrected"].astype(bool)]
        diff = changed["AE"] - changed["AE_No_Check"]
        rows.append({"Dataset": dataset, "Model": model, "Scored_Minutes": int(len(scored)),
                     "Changed_Minutes": int(len(changed)), "Smaller_Error": int((diff < -1e-9).sum()),
                     "Larger_Error": int((diff > 1e-9).sum()), "Same_Error": int((diff.abs() <= 1e-9).sum()),
                     "Summed_Error_Change": float(diff.sum()),
                     "Subjects_Changed": " ".join(sorted(changed["Subject"].astype(str).unique()))})
    return pd.DataFrame(rows)


def coverage_table(coverage: Sequence[dict], keep_issue: bool) -> pd.DataFrame:
    """The folds of every model and the subjects compared in one set of subjects."""
    rows = []
    for row in coverage:
        compared = [s for s in row["Compared"] if keep_issue or not is_issue(row["Dataset"], s)]
        rows.append({**{k: v for k, v in row.items() if k != "Compared"}, "Compared_Subjects": len(compared),
                     "Subjects": " ".join(compared)})
    return pd.DataFrame(rows)


def write_subset(args: argparse.Namespace, out_root: Path, subset: str, subjects: pd.DataFrame,
                 windows: pd.DataFrame, coverage_frame: pd.DataFrame, skipped_frame: pd.DataFrame,
                 params: pd.DataFrame, flops: Dict[str, dict], device: torch.device, ce_script: str) -> None:
    """Statistics, figures and tables of one set of subjects (in its own folder)."""
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {subset}: {out_root} ===", flush=True)
    summary, friedman, posthoc = statistics(subjects)

    figures_dir = out_root / "Figures"
    figures = []
    for measure, (number_per, number_grand) in FIGURE_NUMBERS.items():
        name = MEASURES[measure]["file"]
        figures.append(figure_per_dataset(subjects, posthoc, measure,
                                          figures_dir / f"Fig{number_per}_{name}_per_dataset.png"))
        figures.append(figure_grand(subjects, posthoc, measure,
                                    figures_dir / f"Fig{number_grand}_{name}_grand_average.png"))
    figures.append(figure_constant({r.Model: r.Parameters for r in params.itertuples(index=False)}, "Parameters",
                                   "Number of parameters", figures_dir / "Fig5_Parameters.png"))
    flops_frame = flops_table(flops)
    figures.append(figure_constant({m: f["Inference"] * f["Windows_per_min"] / 1e9 for m, f in flops.items()},
                                   "Inference FLOPs per minute of PPG", "GFLOPs / min",
                                   figures_dir / "Fig8_Inference_FLOPs_per_minute.png"))

    settings = pd.DataFrame([
        ("Nothing trained here", "the comparison part reads stored outputs, recorded times and stored models; "
                                 f"RRWaveNet: the results of the RRWaveNet part of this code ({Path(args.results_root)})"),
        ("Proposed", PROPOSED_NOTE + f"; seed m{args.seed} (--seed {args.seed}); "
                     + f"{Path(args.results_root)} ({THIS_FILE.name})"),
        ("Deep Corr-Encoder", f"{CORRENCODER_SCRIPT} ({ce_script}); results {Path(args.correncoder_root)}"),
        ("RespDiff", f"official code, {args.respdiff_epochs}-epoch folds of {Path(args.respdiff_run_root)} "
                     f"({args.respdiff_variant}, {RESPDIFF_SAMPLING})"),
        ("Reference", "v4: every model and dataset against its reference as recorded - never moved in time, "
                      "polarity never changed: Proposed CapnoBase the capnogram before the delay alignment of its "
                      "training target (rebuilt by its loader), Deep Corr-Encoder its target with the polarity flip "
                      "of its preprocessing undone (v8: in the all-window outputs of "
                      "261229_DeepCorrEncoder_AllWindows), RespDiff and the other Proposed references as stored "
                      "(column Reference)"),
        ("PCC_Delay", "v7: per scored minute the highest Pearson r of the output shifted by d and the reference as "
                      "recorded, |d| <= 1/4 of the breath period of the minute (one-sample steps, >= 90% of the minute "
                      "covered), never |r|: a delay is corrected, an inverted waveform stays negative; subject = mean"),
        ("Deep Corr-Encoder windows", "v8: every 10 s window of the test subject, as the other models (outputs of "
                                      "261229_DeepCorrEncoder_AllWindows: its stored models; its quality check, which "
                                      "keeps a window when its PPG input and polarity-aligned target correlate with "
                                      "r >= 0.03, not applied); reference as recorded"),
        ("Rate of the outputs", "v6: estimated as the rate of the reference of the dataset (fft_rr_bpm with its "
                                "fft_subharmonic_check: CapnoBase f/2, f/3 with 30% of the power, BIDMC and STEAM2 "
                                "none) for every model: MAE; without the check (v5): MAE_No_Harmonic_Check; the "
                                "minutes it changes: Harmonic_Check"),
        ("MAE / PCC", "every model's output and its own reference, band-passed with the respiratory filter of the "
                      "proposed code (BIDMC, STEAM2 0.1-0.5 Hz; CapnoBase 0.05-1.0 Hz), in non-overlapping 60 s "
                      "windows; selected minutes: RRest rule of the proposed code on the reference (count-orig and "
                      "FFT rate within 2 breaths/min, >= 75% clean cycles, rate in band); rate = largest FFT peak "
                      "(fft_rr_bpm of the proposed code) within STEAM2 / BIDMC 6-30, CapnoBase 3-60 breaths/min "
                      "(CapnoBase reference with the f/2, f/3 check); AE = |output rate - reference rate|; PCC = "
                      "Pearson r; subject = mean over its selected minutes; no expert labels"),
        ("Training time", f"per fold as recorded: Proposed Elapsed_Sec of m{args.seed}, Deep Corr-Encoder "
                          "Elapsed_Sec_From_Subject_Start, RespDiff Training_Seconds; minutes"),
        ("Inference time", "per minute of PPG = s per window x windows per minute (6, 6, 12) x 1000; Proposed and Deep "
                           f"Corr-Encoder measured on {device_name(device)} (median of {args.repeats}), RespDiff as "
                           "recorded by its run"),
        ("FLOPs", "2 per multiply-add of the convolution, transposed convolution, linear and RNN layers (forward "
                  "hooks); training = 3 x forward per window; per epoch = training windows x training + validation "
                  "windows x forward; per fold = per epoch x epochs (Deep Corr-Encoder: epochs not recorded); "
                  "inference per minute = per window x windows per minute (RespDiff: encoders + 50 x 100 noise "
                  "network passes per segment)"),
        ("Statistics", "Friedman (subjects as blocks), two-sided Wilcoxon signed-rank, Bonferroni x 3; * p < 0.05, "
                       "** p < 0.01 (only significant pairs drawn)"),
        ("Subjects", f"per dataset the subjects every model has; {subset}; grand average: all of them pooled"),
        ("PyTorch / Python", f"{torch.__version__} / {platform.python_version()}"),
    ], columns=["Item", "Value"])
    minutes = minutes_table(windows)
    subjects_out = subjects.sort_values(["Dataset", "Key", "Model"]).drop(columns=["Key"]).reset_index(drop=True)
    harmonic = harmonic_table(windows)  # v6
    sheets = {"Summary": summary, "Friedman": friedman, "Posthoc": posthoc, "Subjects": subjects_out,
              "Windows": windows, "Minutes": minutes, "Harmonic_Check": harmonic, "Parameters": params,
              "FLOPs": flops_frame, "Coverage": coverage_frame,
              "Skipped": skipped_frame}
    for name, frame in sheets.items():
        frame.to_csv(out_root / f"{name}.csv", index=False, encoding="utf-8-sig")
    path = write_excel(out_root / f"{NAME}_{out_root.name}.xlsx", {**sheets, "Settings": settings})

    print("\nCoverage:")
    for r in coverage_frame.itertuples(index=False):
        print(f"  {r.Dataset:<10} {r.Compared_Subjects:3d} subjects (Proposed {r.Proposed_Folds}, Deep Corr-Encoder "
              f"{r.Deep_CorrEncoder_Folds}, RespDiff {r.RespDiff_Finished_Folds})")
    if not minutes.empty:
        print("\nSelected minutes (RRest rule on each model's reference):")
        for r in minutes.itertuples(index=False):
            print(f"  {r.Dataset:<10} {r.Model:<18} {r.Selected_Minutes:5d} of {r.Minutes:5d} "
                  f"({r.Selected_Pct:.1f}%), {r.Subjects_With_Selected} of {r.Subjects} subjects")
    print(f"\nMean ± SD over subjects ({subset}):")
    for measure in MEASURES:
        part = summary[summary["Measure"] == measure]
        for group in [d for d in DATASETS if d in set(part["Dataset"])] + [ALL]:
            rows = part[part["Dataset"] == group]
            if rows.empty:
                continue
            texts = ", ".join(f"{r.Model} {r.Mean_SD}" for r in rows.itertuples(index=False))
            test = friedman[(friedman["Dataset"] == group) & (friedman["Measure"] == measure)]
            sig = posthoc[(posthoc["Dataset"] == group) & (posthoc["Measure"] == measure)
                          & posthoc["Significance"].isin(["*", "**"])]
            marks = "; ".join(f"{r.Model_A} vs {r.Model_B} {r.Significance}" for r in sig.itertuples(index=False))
            print(f"  {measure:<21} {group:<12} n {int(rows['Subjects'].iloc[0]):3d}: {texts}"
                  + (f" | Friedman p {test['P'].iloc[0]:.3g}" if len(test) and finite_number(test['P'].iloc[0]) else "")
                  + (f" | {marks}" if marks else ""))
    if not harmonic.empty:  # v6
        print("\nOutput rates changed by the f/2, f/3 check (scored minutes; error smaller / larger / same):")
        for r in harmonic.itertuples(index=False):
            if r.Changed_Minutes:
                print(f"  {r.Dataset:<10} {r.Model:<18} {r.Changed_Minutes:4d} of {r.Scored_Minutes:4d} minutes: "
                      f"{r.Smaller_Error} / {r.Larger_Error} / {r.Same_Error}; summed error "
                      f"{r.Summed_Error_Change:+.1f} breaths/min; subjects {r.Subjects_Changed}")
    print("\nParameters: " + ", ".join(f"{r.Model} {r.Parameters:,.0f}" for r in params.itertuples(index=False)
                                       if finite_number(r.Parameters)))
    print("FLOPs (forward per window / inference per minute of PPG): " + ", ".join(
        f"{r.Model} {r.Forward_MFLOPs_per_Window:,.2f} M / {r.Inference_GFLOPs_per_Minute:,.3g} G"
        for r in flops_frame.itertuples(index=False)))
    print(f"\nFigures: {figures_dir}; tables: {path or 'the CSV files'}; {len(skipped_frame)} skipped (Skipped)",
          flush=True)


def run_comparison(args: argparse.Namespace) -> None:
    """The comparison part (the code of 261226_Comparison_fv_ICML_v4): RRWaveNet from the results of the RRWaveNet
    part (--results-root), the Deep Corr-Encoder and RespDiff scored by one rule (that of this code), with times,
    FLOPs and parameters, and the statistics for every set of subjects (SUBSETS: without the MAE issue subjects and
    every subject, a folder each). Nothing is trained here."""
    _REUSE[:] = [Path(p) for p in args.reuse_root or ()]
    # v4: the recordings (the references as recorded are made from them), as the RRWaveNet part reads them
    for key, field, value in (("capnobase", "data_path", args.capnobase_path), ("bidmc", "data_path", args.bidmc_path),
                              ("steam2", "ppg_dir", args.steam2_ppg_dir), ("steam2", "rsp_dir", args.steam2_rsp_dir)):
        if value:
            DATASET_CONFIGS[key][field] = str(value)
    datasets = [d for d in DATASETS if KEYS[d] in args.datasets]
    chosen = {d: [str(s) for s in args.subjects] for d in datasets} if args.subjects else {}
    out_root = Path(args.comparison_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    suffix = seed_suffix(args.seed)
    print(f"\n{NAME}, comparison part: RRWaveNet results {Path(args.results_root)}, seed m{args.seed}; results under "
          f"{out_root} (folders of the sets of subjects{' with ' + suffix if suffix else ''}); "
          f"device {device_name(device)}", flush=True)
    if device.type != "cuda" and not args.no_inference:
        print("No GPU: the inference times are measured on the CPU (the stored RespDiff times are of its GPU run).",
              flush=True)
    timer = Timer(device, args.repeats, args.warmup)
    skipped: List[dict] = []
    try:
        ce, ce_script = correncoder_module(args, device)
    except Exception as exc:
        ce, ce_script = None, f"not loaded ({type(exc).__name__}: {exc})"
        print(f"Deep Corr-Encoder: {CORRENCODER_SCRIPT} {ce_script}", flush=True)
    params = parameters(args, datasets, ce)
    flops = model_flops(args, datasets, ce)
    subject_rows, window_rows, coverage = [], [], []
    for dataset in datasets:
        print(f"\n{dataset}", flush=True)
        _RULE[dataset] = proposed_module(args, dataset)[0]
        try:
            proposed = proposed_folds(args, dataset, skipped)
        except FileNotFoundError as exc:
            print(f"Proposed {dataset}: {exc}", flush=True)
            proposed = {}
        correncoder, table_note = correncoder_folds(args, dataset, skipped, ce) if ce is not None else ({}, "")
        respdiff = respdiff_folds(args, dataset, skipped)
        keys = [k for k in sorted(set(proposed) & set(correncoder) & set(respdiff),
                                  key=lambda k: (0, int(k), "") if k.isdigit() else (1, 0, k))
                if subject_wanted(chosen, dataset, proposed[k]["Subject"])]
        # v4: the proposed reference as recorded (a fold without it is left out: Skipped)
        proposed_references(dataset, {k: proposed[k] for k in keys}, skipped)
        keys = [k for k in keys if "Reference" in proposed[k]]
        coverage.append({"Dataset": dataset, "Proposed_Folds": len(proposed), "Deep_CorrEncoder_Folds": len(correncoder),
                         "Deep_CorrEncoder_Table": table_note, "RespDiff_Finished_Folds": len(respdiff),
                         "Compared": [proposed[k]["Subject"] for k in keys]})
        issue = sum(is_issue(dataset, proposed[k]["Subject"]) for k in keys)
        print(f"{dataset}: {len(keys)} subjects every model has ({issue} of them MAE issue subjects)", flush=True)
        if not keys:
            continue
        correncoder_outputs(args, dataset, {k: correncoder[k] for k in keys}, ce, timer, device, out_root, skipped)
        proposed_inference(args, dataset, {k: proposed[k] for k in keys}, timer, device, out_root, skipped)
        # v8: the Deep Corr-Encoder on every 10 s window, reference as recorded (261229_DeepCorrEncoder_AllWindows)
        correncoder_all_windows(args, dataset, ce, {k: correncoder[k] for k in keys}, skipped)
        for key in keys:
            respdiff[key]["Reference"] = "as recorded (stored with its test waveforms)"
            series, fs, count = proposed_series(proposed[key]["Predictions"], proposed[key].get("References"))
            proposed[key].setdefault("Test_Windows", count)
            subject_rows.append(model_rows(dataset, key, PROPOSED, proposed[key], series, fs,
                                           PROPOSED_WINDOWS_PER_MIN, window_rows, flops.get(PROPOSED)))
            # without its outputs (no stored model or cache) the Deep Corr-Encoder keeps its times, no MAE / PCC
            series, fs = (correncoder_series_all(correncoder[key]["All_Windows"])
                          if "All_Windows" in correncoder[key] else ([], 125.0))
            subject_rows.append(model_rows(dataset, key, CORRENCODER, correncoder[key], series, fs,
                                           CORRENCODER_WINDOWS_PER_MIN, window_rows, flops.get(CORRENCODER)))
            subject_rows.append(model_rows(dataset, key, RESPDIFF, respdiff[key],
                                           respdiff_series(respdiff[key]["Predictions"]), RESPDIFF_FS,
                                           RESPDIFF_WINDOWS_PER_MIN, window_rows, flops.get(RESPDIFF)))
    skipped_frame = pd.DataFrame(skipped, columns=["Dataset", "Model", "Subject", "Reason"])
    subjects_all = pd.DataFrame(subject_rows)
    if subjects_all.empty:
        coverage_table(coverage, True).to_csv(out_root / f"Coverage{suffix}.csv", index=False, encoding="utf-8-sig")
        skipped_frame.to_csv(out_root / f"Skipped{suffix}.csv", index=False, encoding="utf-8-sig")
        raise SystemExit(f"No subject every model has (see Coverage{suffix}.csv and Skipped{suffix}.csv).")
    windows_all = pd.DataFrame(window_rows)
    for folder, keep_issue, subset in SUBSETS:
        subjects = subjects_all if keep_issue else subjects_all[~subjects_all["Issue_Subject"].astype(bool)]
        windows = (windows_all if keep_issue or "Issue_Subject" not in windows_all
                   else windows_all[~windows_all["Issue_Subject"].astype(bool)])
        if subjects.empty:
            print(f"\n{subset}: no subject every model has; {folder}{suffix} not written", flush=True)
            continue
        # v3: one folder per set of subjects and seed (m0: the folders of v2; k > 0: with _mk)
        write_subset(args, out_root / f"{folder}{suffix}", f"{subset}, seed m{args.seed}",
                     subjects.reset_index(drop=True),
                     windows.reset_index(drop=True), coverage_table(coverage, keep_issue), skipped_frame, params,
                     flops, device, ce_script)


# ===========================================================================
# ===========================================================================
# Both parts: command line and run
# ===========================================================================
# ===========================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("all", "rrwavenet", "comparison"), default="all",
                        help="all: the RRWaveNet part, then the comparison part (default); rrwavenet: the RRWaveNet "
                             "part only; comparison: the comparison part only, on the stored results of "
                             "--results-root")
    add_rrwavenet_arguments(parser)
    add_comparison_arguments(parser)
    args = parser.parse_args(argv)
    if any(seed < 0 for seed in args.seed):
        parser.error("--seed must be 0 or more (member k of the seed of 261007 mk)")
    args.seed = list(dict.fromkeys(int(seed) for seed in args.seed))  # v5: each seed once, in the given order
    return args


def comparison_not_run(args: argparse.Namespace) -> str:
    """Why the comparison part does not follow the RRWaveNet part ("" when it does)."""
    if args.dry_run:
        return "--dry-run"
    if args.inspect_capnobase or args.inspect_steam2:
        return "--inspect-capnobase / --inspect-steam2"
    if parse_shard(args.shard)[1] > 1:
        return "a --shard worker: when every worker is done, run --resume --summary-only"
    return ""


def main(argv: Optional[Sequence[str]] = None) -> None:
    """v5: every seed of --seed (default 0, 1, 2) one after the other, each as run_seed; an error in one seed is
    printed and the next seed is run."""
    args = parse_args(argv)
    seeds = args.seed[:1] if args.dry_run or args.inspect_capnobase or args.inspect_steam2 else args.seed
    failed = []
    for number, seed in enumerate(seeds, start=1):
        if len(seeds) > 1:
            print(f"\n{'=' * 40} seed m{seed} ({number} of {len(seeds)}) {'=' * 40}", flush=True)
        try:
            run_seed(argparse.Namespace(**{**vars(args), "seed": int(seed)}))
        except (Exception, SystemExit) as exc:
            failed.append(f"m{seed}: {type(exc).__name__}: {exc}")
            print(f"\nSeed m{seed} stopped by an error ({type(exc).__name__}: {exc}); the next seed is run.",
                  flush=True)
    if len(seeds) > 1:
        print(f"\nSeeds run: {', '.join(f'm{seed}' for seed in seeds)}"
              + (f"; with an error: {'; '.join(failed)}" if failed else "; no errors"), flush=True)


def run_seed(args: argparse.Namespace) -> None:
    """The RRWaveNet part (run_experiment: every fold of the seed of --seed trained - v3; the folds v2 finished kept -
    and its summary), then the comparison part (run_comparison) of that seed - or one of them (--stage)."""
    if args.stage in ("all", "rrwavenet"):
        run_experiment(args)
        if args.stage == "rrwavenet":
            return
        reason = comparison_not_run(args)
        if reason:
            print(f"\nThe comparison part is not run ({reason}); --stage comparison runs it on the stored results.",
                  flush=True)
            return
    run_comparison(args)


if __name__ == "__main__":
    main()

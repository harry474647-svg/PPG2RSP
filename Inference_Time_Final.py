"""Inference_Time_Final: inference time per subject of the three models of the final comparison, measured again
(nothing is trained or scored; F5 once).

Measured here (TIMING_DEVICE "auto": on the GPU when PyTorch finds one, otherwise on the CPU; "cpu": on the
CPU only; the device is reported with every time):
  Proposed           every held-out subject's own fold model on its test windows: In-House (STEAM2) and CapnoBase
                     Proposed_Model_fv A seed 0; BIDMC the 261013 member m0 of the selected weight decay (the
                     model of the BIDMC results; the Proposed_Model_fv A seed 0 fold model is timed instead, and
                     reported, when a 261013 model is missing; both are the same 9,377-parameter network)
  Deep Corr-Encoder  261107 paper version, every fold model on its 9.6 s windows moved by 1 s
The timing is that of Comparison_Final (copied unchanged): zero-valued inputs of the subject's window count, batches
of 48 (Proposed) and 512 (Deep Corr-Encoder), outputs back to the CPU, one warm-up run, median of 3 runs.
RespDiff: the sampling time its own run recorded for each fold (Sampling_Seconds, on the GPU of that run); it is not
run again (about 2.5 min per minute of PPG, about 2 days for every subject).
Inference time per minute of PPG = 1000 x seconds / minutes covered by the subject's windows (as Comparison_Final).

GPU use: the device, its name and, before every subject, the GPU memory used by other programs and the compute
processes nvidia-smi lists are written next to every time. Run it while no training uses the GPU (another program on
the GPU makes the times longer); a warning is printed when one is found.

Results (OUTPUT_ROOT = D:\\PPG2RSP_RRWaveNet_Inspired\\Inference_Time_Final):
  CSV\\ (written first) and Inference_Time_Final.xlsx: Subjects (the subject order of the final tables:
  CapnoBase, BIDMC, In-House; In-House subjects as IH-<number>), Summary (mean +- SD per dataset), Settings (device,
  GPU, versions), Skipped.
"""
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# --- copied unchanged from Comparison_Final.py ---
WORKSPACE = Path(r"D:\PPG2RSP_RRWaveNet_Inspired")
PROPOSED_ROOT = WORKSPACE / "Proposed_Model_fv"
CORRENCODER_ROOT = WORKSPACE / "261107_DeepCorrencoder_PaperVersion_v1"
CORRENCODER_EPOCHS = 80  # the paper
RESPDIFF_ROOT = WORKSPACE / "261124_RespDiff_Official_AllDatasets_v2" / "respdiff_fft"
RESPDIFF_EPOCHS = 400
TIMING_REPEATS = 3
TARGET_FS = 64  # model and analysis sampling rate (Hz)
WEIGHT_DECAY_261007 = 5e-5
FIXED_WEIGHT_DECAY = WEIGHT_DECAY_261007
STEM_FUSION_MODES = ("conv1x1", "none")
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


def safe_tag(value: object) -> str:
    return "".join(
        char if char.isalnum() or char in "-_ ." else "_"
        for char in str(value)
    ).replace(" ", "_")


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
n_in, n_out = 1, 8
n_out2 = 8
n_out3 = 8
kernel_size = 150
kernel_size2 = 75
kernel_size3 = 50
padding = 20
dropout_val = 0.5
padding2 = 20
padding3 = 10
OUTPUT_RELU = True


class Correncoder_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv1d(n_in, n_out, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Dropout(dropout_val)
        )
        self.layer2 = nn.Sequential(
            nn.Conv1d(n_out, n_out2, kernel_size=kernel_size2, padding=padding2),
            nn.ReLU(),
            nn.Dropout(dropout_val)
        )
        self.layer3 = nn.Sequential(
            nn.Conv1d(n_out2, n_out3, kernel_size=kernel_size3, padding=padding3),
            nn.Sigmoid(),
            nn.Dropout(dropout_val)
        )
        self.layer4 = nn.Sequential(
            nn.ConvTranspose1d(n_out3, n_out2, kernel_size=kernel_size3, padding=padding3),
            nn.Sigmoid()
        )
        self.layer5 = nn.Sequential(
            nn.ConvTranspose1d(n_out2, n_out, kernel_size=kernel_size2, padding=padding2),
            nn.ReLU()
        )
        self.layer6 = nn.Sequential(
            nn.ConvTranspose1d(n_out, n_in, kernel_size=kernel_size, padding=padding),
            *([nn.ReLU()] if OUTPUT_RELU else [])
        )

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        return out
TEST_HOP = 30  # test windows shifted by 1 s
PREDICT_BATCH = 512
FS = 30
SEGMENT_SEC = 5
SEGMENT_LEN = FS * SEGMENT_SEC
PROPOSED, CORRENCODER, RESPDIFF = "Proposed", "Deep Corr-Encoder", "RespDiff"
PROPOSED_FS, PROPOSED_WINDOW = int(TARGET_FS), int(10 * TARGET_FS)
CE_WINDOW = 288  # 9.6 s at 30 Hz (the paper)


def number(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def proposed_folds(folder: str, seed: int, dataset: str, skipped: List[dict], label: str) -> Dict[str, dict]:
    root = PROPOSED_ROOT / folder / f"seed{seed}" / dataset
    folds = {}
    for path in sorted((root / "Fold_Results").glob("*.json")):
        info = read_json(path)
        subject = str(info.get("Subject", path.stem))
        npz = root / "Predictions" / f"{path.stem}_test_outputs.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": label, "Subject": subject, "Reason": f"no {npz.name}"})
            continue
        this_run = number(info.get("Training_Seconds_This_Run"))
        epochs_this_run = number(info.get("Epochs_This_Run"))
        resumed = number(info.get("Resumed_From_Epoch")) > 0 and epochs_this_run > 0
        folds[subject] = {
            "npz": npz, "checkpoint": root / "Models" / f"{path.stem}_best.pth",
            "training_seconds": this_run / epochs_this_run * number(info.get("Epochs_Run")) if resumed else this_run,
            "training_estimated": bool(resumed), "train_windows": number(info.get("Train_Windows")),
            "epochs": number(info.get("Epochs_Run")), "inference_seconds": float("nan")}
    return folds


def correncoder_folds(dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    """The folds of 261107 (Fold_Results summary, written last by the run, and its fused outputs)."""
    root = CORRENCODER_ROOT / dataset
    folds = {}
    for path in sorted((root / "Fold_Results").glob("*_summary.json")):
        info = read_json(path)
        subject = str(info.get("Subject", path.name[: -len("_summary.json")]))
        epochs = number((info.get("Settings") or {}).get("Epochs"))
        if epochs != CORRENCODER_EPOCHS:
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject,
                            "Reason": f"trained with {epochs} epochs, not {CORRENCODER_EPOCHS}"})
            continue
        npz = root / "Predictions" / f"{subject}_outputs.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": CORRENCODER, "Subject": subject, "Reason": f"no {npz.name}"})
            continue
        folds[subject] = {"npz": npz, "checkpoint": root / "Models" / f"model_sub{subject}.pth",
                          "training_seconds": number(info.get("Training_Seconds")), "training_estimated": False,
                          "train_windows": number(info.get("Train_Windows")), "epochs": epochs,
                          "inference_seconds": float("nan")}
    return folds


def correncoder_series(npz: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int]:
    """Fused outputs (30 Hz) and the stored 30 Hz recordings of the reference per recording name, and the number of
    9.6 s test windows (moved by 1 s)."""
    outputs, stored, count = {}, {}, 0
    with np.load(npz, allow_pickle=False) as d:
        for k, name in enumerate(str(n) for n in np.asarray(d["recording_names"]).reshape(-1)):
            if f"recording{k}_output" not in d.files:
                continue  # a recording shorter than one window
            output = np.asarray(d[f"recording{k}_output"], dtype=np.float64)
            if not np.all(np.isfinite(output)):
                raise ValueError(f"{npz.name}: recording {name} has gaps in its fused output")
            outputs[name] = output
            stored[name] = np.asarray(d[f"recording{k}_gt"], dtype=np.float64)
            count += (len(output) - CE_WINDOW) // int(TEST_HOP) + 1
    return outputs, stored, count


def respdiff_folds(dataset: str, skipped: List[dict]) -> Dict[str, dict]:
    root = RESPDIFF_ROOT / dataset
    folds = {}
    for path in sorted((root / "Fold_Results").glob("*_ddpm50.json")):
        info = read_json(path)
        subject = str(info.get("Subject", path.name[: -len("_ddpm50.json")]))
        key = info.get("Training_Key") or {}
        if number(key.get("Epochs")) != RESPDIFF_EPOCHS:
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject,
                            "Reason": f"trained with {key.get('Epochs')} epochs, not {RESPDIFF_EPOCHS}"})
            continue
        npz = root / "Predictions" / f"{subject}_ddpm50.npz"
        if not npz.is_file():
            skipped.append({"Dataset": dataset, "Model": RESPDIFF, "Subject": subject, "Reason": f"no {npz.name}"})
            continue
        folds[subject] = {"npz": npz, "checkpoint": None, "training_seconds": number(info.get("Training_Seconds")),
                          "training_estimated": False, "train_windows": number(key.get("Train_Segments")),
                          "epochs": number(key.get("Epochs")),
                          "inference_seconds": number(info.get("Sampling_Seconds"))}
    return folds


def respdiff_series(npz: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int]:
    """Outputs (its 5 s segments as the network gave them, joined) and stored references (scaled per segment) at
    30 Hz per recording name and the number of segments."""
    outputs, stored, offset = {}, {}, 0
    with np.load(npz, allow_pickle=False) as d:
        segments = np.asarray(d["segment_output"], dtype=np.float64).reshape(-1, int(SEGMENT_LEN))
        for i, name in enumerate(str(n) for n in np.asarray(d["recording_names"]).reshape(-1)):
            reference = np.asarray(d[f"recording{i}_reference"], dtype=np.float64).reshape(-1)
            count = len(reference) // int(SEGMENT_LEN)
            outputs[name] = segments[offset:offset + count].reshape(-1)
            stored[name] = reference
            offset += count
    if offset != len(segments):
        raise ValueError(f"{npz.name}: {len(segments)} segments for {offset} reference segments")
    return outputs, stored, offset


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def median_seconds(run: Callable[[], None], device: torch.device) -> float:
    run()  # warm-up
    sync(device)
    times = []
    for _ in range(max(1, int(TIMING_REPEATS))):
        sync(device)
        started = time.perf_counter()
        run()
        sync(device)
        times.append(time.perf_counter() - started)
    return float(np.median(times))


def time_model(model: nn.Module, windows: int, width: int, batch: int, device: torch.device) -> float:
    """Seconds to run the model on `windows` inputs of `width` samples (batches, outputs back to the CPU)."""
    inputs = torch.zeros(windows, 1, width)
    model = model.to(device).eval()

    def run() -> None:
        with torch.no_grad():
            for start in range(0, windows, batch):
                model(inputs[start:start + batch].to(device)).float().cpu()
    return median_seconds(run, device)


def load_weights(model: nn.Module, path: Path) -> nn.Module:
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch before 1.13
        state = torch.load(str(path), map_location="cpu")
    model.load_state_dict(state)
    return model


# ===========================================================================
# Inference_Time_Final
# ===========================================================================
NAME = "Inference_Time_Final"
OUTPUT_ROOT = WORKSPACE / NAME
P261013_ROOT = WORKSPACE / "261013_RRWavNet_STEAM_BIDMC_v1"  # the 261013 run of the BIDMC results
P261013_WINDOWS = "01_w10s_nonoverlap"
PROPOSED_BATCH = 48  # as Comparison_Final
TIMING_DEVICE = "auto"  # "auto": the GPU when PyTorch finds one, else the CPU; "cpu": the CPU only
OTHER_GPU_WARNING_GB = 0.3  # memory used by other programs above which a warning is printed
DATASET_ORDER = ("CapnoBase", "BIDMC", "STEAM2")
DATASET_LABEL = {"CapnoBase": "CapnoBase", "BIDMC": "BIDMC", "STEAM2": "In-House"}
# the subject order of the final tables (In-House: the number before "_" of the subject folder)
SUBJECT_ORDER = {
    "CapnoBase": (9, 15, 16, 18, 23, 28, 29, 30, 31, 32, 35, 38, 103, 104, 105, 121, 122, 123, 125, 127, 128, 133,
                  134, 142, 147, 148, 149, 150, 309, 311, 312, 313, 322, 325, 328, 329, 330, 331, 332, 333, 370),
    "BIDMC": tuple(n for n in range(1, 54) if n != 27),
    "STEAM2": (10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 27, 28, 29, 2, 31, 32, 33, 34, 35, 36, 37, 39,
               3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 4, 50, 5, 9),
}
MODEL_ORDER = (PROPOSED, CORRENCODER, RESPDIFF)


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"{device} {torch.cuda.get_device_name(device)}"
    return f"cpu ({platform.processor() or platform.machine()})"


def gpu_status(device: torch.device) -> dict:
    """GPU memory used by other programs (GB) and the compute processes nvidia-smi lists (not this one)."""
    if device.type != "cuda":
        return {"GPU_Memory_Other_Programs_GB": float("nan"), "Other_GPU_Processes": "no GPU used"}
    free, total = torch.cuda.mem_get_info(device)
    other = max(0.0, (total - free - torch.cuda.memory_reserved(device)) / 1024 ** 3)
    processes = "nvidia-smi not found"
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
                             check=False).stdout
        rows = [r.strip() for r in out.splitlines() if r.strip() and not r.strip().startswith(f"{os.getpid()},")]
        processes = "; ".join(rows) if rows else "none"
    except (OSError, subprocess.SubprocessError):
        pass
    return {"GPU_Memory_Other_Programs_GB": round(other, 3), "Other_GPU_Processes": processes}


def subject_id(dataset: str, position: int, available: List[str]) -> Optional[str]:
    if dataset == "CapnoBase":
        name = f"{position:04d}"
    elif dataset == "BIDMC":
        name = f"{position:02d}"
    else:
        found = [s for s in available if s.split("_")[0] == str(position)]
        name = found[0] if len(found) == 1 else None
    return name if name in available else None


def shown(dataset: str, subject: str) -> str:
    return f"IH-{subject.split('_')[0]}" if dataset == "STEAM2" else str(int(subject))


def bidmc_261013(subject: str) -> Optional[dict]:
    """The 261013 member m0 of the selected weight decay (checkpoint and test outputs), or None."""
    tag = safe_tag(subject)
    selection = P261013_ROOT / "WD_Selection" / P261013_WINDOWS / "BIDMC" / f"{tag}_selection.json"
    if not selection.is_file():
        return None
    variant = json.loads(selection.read_text(encoding="utf-8")).get("Selected_Variant")
    member = P261013_ROOT / str(variant) / P261013_WINDOWS / "BIDMC" / "Members" / "m0"
    checkpoint, npz = member / "Models" / f"{tag}_best.pth", member / "Predictions" / f"{tag}_test_outputs.npz"
    if not (checkpoint.is_file() and npz.is_file()):
        return None
    return {"checkpoint": checkpoint, "npz": npz, "source": f"261013 m0 ({variant})"}


def proposed_windows(npz: Path) -> int:
    with np.load(npz, allow_pickle=False) as d:
        return int(len(d["predictions"]))


def measure(device: torch.device, skipped: List[dict]) -> pd.DataFrame:
    rows = []
    for dataset in DATASET_ORDER:
        folds = {PROPOSED: proposed_folds("A_as_recorded", 0, dataset, skipped, PROPOSED),
                 CORRENCODER: correncoder_folds(dataset, skipped), RESPDIFF: respdiff_folds(dataset, skipped)}
        available = sorted(set().union(*[set(f) for f in folds.values()]))
        for position in SUBJECT_ORDER[dataset]:
            subject = subject_id(dataset, position, available)
            if subject is None:
                skipped.append({"Dataset": dataset, "Model": "every model", "Subject": str(position),
                                "Reason": "no fold of this subject"})
                continue
            row = {"Dataset": DATASET_LABEL[dataset], "Subject": shown(dataset, subject)}
            status = gpu_status(device)
            row.update(status)
            if status["GPU_Memory_Other_Programs_GB"] > OTHER_GPU_WARNING_GB:
                print(f"  warning: other programs use {status['GPU_Memory_Other_Programs_GB']} GB of the GPU "
                      f"({status['Other_GPU_Processes']}); the times can be longer", flush=True)
            for model in MODEL_ORDER:
                fold = folds[model].get(subject)
                if model == PROPOSED and dataset == "BIDMC":
                    fold = bidmc_261013(subject) or (dict(fold, source="Proposed_Model_fv A seed 0 (no 261013 model "
                                                               "found; same network)") if fold else None)
                if fold is None:
                    skipped.append({"Dataset": dataset, "Model": model, "Subject": subject, "Reason": "no fold"})
                    continue
                try:
                    if model == PROPOSED:
                        windows = proposed_windows(fold["npz"])
                        minutes = windows * PROPOSED_WINDOW / PROPOSED_FS / 60.0
                        net = load_weights(ModelOptions().build(), fold["checkpoint"])
                        seconds = time_model(net, windows, PROPOSED_WINDOW, PROPOSED_BATCH, device)
                        source, measured = fold.get("source", "Proposed_Model_fv A seed 0"), device_name(device)
                        del net
                    elif model == CORRENCODER:
                        outputs, _, windows = correncoder_series(fold["npz"])
                        minutes = sum(len(o) for o in outputs.values()) / FS / 60.0
                        net = load_weights(Correncoder_model(), fold["checkpoint"])
                        seconds = time_model(net, windows, CE_WINDOW, PREDICT_BATCH, device)
                        source, measured = "261107 paper version", device_name(device)
                        del net
                    else:
                        outputs, _, windows = respdiff_series(fold["npz"])
                        minutes = sum(len(o) for o in outputs.values()) / FS / 60.0
                        seconds = fold["inference_seconds"]
                        source, measured = "RespDiff official, 400 epochs", "recorded by its run (Sampling_Seconds)"
                except Exception as exc:  # the next model is measured
                    skipped.append({"Dataset": dataset, "Model": model, "Subject": subject,
                                    "Reason": f"not measured: {type(exc).__name__}: {exc}"})
                    continue
                row.update({f"{model} Input_Windows": int(windows), f"{model} Minutes_of_PPG": minutes,
                            f"{model} Inference_Seconds": seconds,
                            f"{model} Inference_ms_per_Min": 1000.0 * seconds / minutes if minutes else float("nan"),
                            f"{model} Measured_On": measured, f"{model} Model_Source": source})
            rows.append(row)
            print(f"  {DATASET_LABEL[dataset]} {row['Subject']}: "
                  + ", ".join(f"{m} {row.get(f'{m} Inference_ms_per_Min', float('nan')):.3f} ms/min"
                              for m in MODEL_ORDER), flush=True)
    return pd.DataFrame(rows)


def summary_of(subjects: pd.DataFrame) -> pd.DataFrame:
    out = []
    groups = [(d, subjects[subjects["Dataset"] == d]) for d in DATASET_LABEL.values()] + [("All datasets", subjects)]
    for group, part in groups:
        for model in MODEL_ORDER:
            values = pd.to_numeric(part.get(f"{model} Inference_ms_per_Min"), errors="coerce").dropna().to_numpy()
            out.append({"Group": group, "Model": model, "N_Subjects": len(values),
                        "Mean_ms_per_Min": float(np.mean(values)) if len(values) else float("nan"),
                        "SD_ms_per_Min": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")})
    return pd.DataFrame(out)


def main() -> None:
    use_gpu = TIMING_DEVICE != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda:0" if use_gpu else "cpu")
    print(f"{NAME}: device {device_name(device)}; results under {OUTPUT_ROOT}", flush=True)
    if device.type != "cuda":
        print("Proposed and Deep Corr-Encoder are timed on the CPU "
              f"({'TIMING_DEVICE = cpu' if TIMING_DEVICE == 'cpu' else 'no GPU found'}).", flush=True)
    start = gpu_status(device)
    print(f"GPU memory used by other programs: {start['GPU_Memory_Other_Programs_GB']} GB; other GPU processes: "
          f"{start['Other_GPU_Processes']}", flush=True)
    skipped: List[dict] = []
    subjects = measure(device, skipped)
    if subjects.empty:
        raise SystemExit("No subject measured; check PROPOSED_ROOT, CORRENCODER_ROOT, RESPDIFF_ROOT and P261013_ROOT.")
    settings = pd.DataFrame([
        ("Device", device_name(device)), ("PyTorch", torch.__version__),
        ("CUDA", str(torch.version.cuda)), ("cuDNN", str(torch.backends.cudnn.version())),
        ("GPU memory used by other programs at the start (GB)", start["GPU_Memory_Other_Programs_GB"]),
        ("Other GPU processes at the start", start["Other_GPU_Processes"]),
        ("Timing", f"zero inputs of the subject's window count; batches {PROPOSED_BATCH} (Proposed) and "
                   f"{PREDICT_BATCH} (Deep Corr-Encoder); outputs back to the CPU; 1 warm-up, median of "
                   f"{TIMING_REPEATS} runs (time_model of Comparison_Final)"),
        ("RespDiff", "Sampling_Seconds recorded by its own run (not run again)"),
        ("Proposed models", "In-House, CapnoBase: Proposed_Model_fv A seed 0; BIDMC: 261013 m0 of the selected "
                            "weight decay (see Model_Source per subject)"),
        ("Measured", time.strftime("%Y-%m-%d %H:%M:%S"))], columns=["Item", "Value"])
    sheets = {"Subjects": subjects, "Summary": summary_of(subjects), "Settings": settings,
              "Skipped": pd.DataFrame(skipped, columns=["Dataset", "Model", "Subject", "Reason"])}
    csv_dir = OUTPUT_ROOT / "CSV"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in sheets.items():
        frame.to_csv(csv_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    try:  # openpyxl writes the file directly (xlsxwriter goes through a file in the temporary folder)
        with pd.ExcelWriter(OUTPUT_ROOT / f"{NAME}.xlsx", engine="openpyxl") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name, index=False)
    except Exception as exc:  # the CSV files hold every result
        print(f"{NAME}.xlsx not written ({type(exc).__name__}: {exc}); every result is in {csv_dir}", flush=True)
    print("\n" + sheets["Summary"].round(3).to_string(index=False), flush=True)
    print(f"\n{NAME}: {len(subjects)} subjects; {len(skipped)} skipped; results under {OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Shared utilities for the original-vs-LR-IR-x4 VideoFusion control experiment."""

from __future__ import annotations

import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from einops import rearrange
from natsort import natsorted
from torch.utils.data import Dataset


WORKSPACE = Path(__file__).resolve().parents[2]
SOURCE_ROOT = WORKSPACE / "VideoFusion-main"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from basicsr.archs.videofusion_Trans_arch import VideoFusion_Trans  # noqa: E402
from basicsr.losses.losses import Fidelity_loss, Fusion_loss, TemporalConsistency_loss  # noqa: E402


VALID_INPUT_MODES = {"original", "lr_ir_x4"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class SequenceFrames:
    sequence: str
    names: list[str]
    lr_ir: list[Path]
    hr_ir: list[Path]
    hr_vi: list[Path]


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def set_reproducible_seed(seed: int, device: torch.device | None = None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device is not None and device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def natural_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"missing directory: {folder}")
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return [Path(p) for p in natsorted([str(p) for p in files])]


def read_manifest(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"missing manifest: {path}")
    names = [line.strip().split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise RuntimeError(f"empty manifest: {path}")
    if len(names) != len(set(names)):
        raise RuntimeError(f"duplicated sequence in manifest: {path}")
    return names


def resolve_split_dir(root: Path, split: str, modality: str) -> Path:
    return root / split / modality


def collect_sequence_frames(config: dict[str, Any], split: str, input_mode: str, manifest: Path | None = None) -> list[SequenceFrames]:
    if input_mode not in VALID_INPUT_MODES:
        raise ValueError(f"input_mode must be one of {sorted(VALID_INPUT_MODES)}, got {input_mode}")
    exp = config["experiment"]
    data_root = Path(exp["m3svd_root"])
    irvsr_root = Path(exp["irvsr_root"])
    m3svd_split = exp.get("m3svd_split_map", {}).get(split, split)
    manifest_path = manifest or Path(exp["manifests"][split])
    sequences = read_manifest(manifest_path)
    records: list[SequenceFrames] = []
    for sequence in sequences:
        lr_dir = resolve_split_dir(irvsr_root, split, "lr_ir") / sequence
        hr_ir_dir = resolve_split_dir(data_root, m3svd_split, exp.get("hr_ir_modality", "infrared_Enhance")) / sequence
        hr_vi_dir = resolve_split_dir(data_root, m3svd_split, exp.get("hr_vi_modality", "visible_Enhance")) / sequence
        lr_ir = natural_files(lr_dir) if input_mode == "lr_ir_x4" else natural_files(hr_ir_dir)
        hr_ir = natural_files(hr_ir_dir)
        hr_vi = natural_files(hr_vi_dir)
        names_lr = [p.name for p in lr_ir]
        names_ir = [p.name for p in hr_ir]
        names_vi = [p.name for p in hr_vi]
        if names_lr != names_ir or names_lr != names_vi:
            raise RuntimeError(
                f"frame-name mismatch in {split}/{sequence}: "
                f"input_ir={len(names_lr)}, target_ir={len(names_ir)}, target_vi={len(names_vi)}"
            )
        records.append(SequenceFrames(sequence=sequence, names=names_ir, lr_ir=lr_ir, hr_ir=hr_ir, hr_vi=hr_vi))
    return records


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def read_gray_replicated(path: Path, size_hw: tuple[int, int] | None = None) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to decode image: {path}")
    if size_hw is not None and image.shape[:2] != size_hw:
        image = cv2.resize(image, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_CUBIC)
    image = image.astype(np.float32) / 255.0
    return np.repeat(image[:, :, None], 3, axis=2)


def to_tensor(frames: list[np.ndarray]) -> torch.Tensor:
    array = np.stack(frames, axis=0)
    return torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().float()


def crop_frames(frames: list[np.ndarray], top: int, left: int, size: int) -> list[np.ndarray]:
    return [frame[top : top + size, left : left + size, :] for frame in frames]


def augment_frames(frames: list[np.ndarray], hflip: bool, vflip: bool, rot90: bool) -> list[np.ndarray]:
    output = []
    for frame in frames:
        if hflip:
            frame = np.flip(frame, axis=1)
        if vflip:
            frame = np.flip(frame, axis=0)
        if rot90:
            frame = np.transpose(frame, (1, 0, 2))
        output.append(np.ascontiguousarray(frame))
    return output


class M3SVDControlDataset(Dataset):
    """Manifest-driven VideoFusion control dataset returning decoupled input/target tensors."""

    def __init__(
        self,
        config: dict[str, Any],
        split: str,
        input_mode: str | None = None,
        crop_size: int | None = None,
        num_frame: int | None = None,
        training: bool = True,
        max_sequences: int | None = None,
    ) -> None:
        self.config = config
        self.split = split
        self.input_mode = input_mode or config["experiment"]["input_mode"]
        self.training = training
        train_opt = config.get("train", {})
        self.crop_size = crop_size if crop_size is not None else (train_opt.get("crop_size") if training else None)
        self.num_frame = int(num_frame if num_frame is not None else train_opt.get("num_frame", 7))
        self.scale = int(config["experiment"].get("scale", 4))
        self.use_flip = bool(train_opt.get("use_flip", False)) and training
        self.use_rot = bool(train_opt.get("use_rot", False)) and training
        self.records = collect_sequence_frames(config, split, self.input_mode)
        if max_sequences is not None:
            self.records = self.records[:max_sequences]
        self.index: list[tuple[int, int]] = []
        for seq_idx, record in enumerate(self.records):
            if len(record.names) < self.num_frame:
                raise RuntimeError(f"{split}/{record.sequence} has {len(record.names)} frames < num_frame={self.num_frame}")
            for start in range(0, len(record.names) - self.num_frame + 1):
                self.index.append((seq_idx, start))
        if not self.index:
            raise RuntimeError(f"no windows built for {split}/{self.input_mode}")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seq_idx, start = self.index[idx]
        record = self.records[seq_idx]
        end = start + self.num_frame
        names = record.names[start:end]
        target_ir = [read_rgb(path) for path in record.hr_ir[start:end]]
        target_vi = [read_rgb(path) for path in record.hr_vi[start:end]]
        if self.input_mode == "original":
            input_ir = [frame.copy() for frame in target_ir]
        else:
            input_ir = [
                read_gray_replicated(path, size_hw=target_ir[i].shape[:2])
                for i, path in enumerate(record.lr_ir[start:end])
            ]
        input_vi = [frame.copy() for frame in target_vi]
        shape = target_ir[0].shape[:2]
        if any(frame.shape[:2] != shape for frame in [*input_ir, *input_vi, *target_ir, *target_vi]):
            raise RuntimeError(f"image size mismatch in {self.split}/{record.sequence}/{names[0]}")
        crop = self.crop_size
        crop_top = crop_left = 0
        if crop is not None:
            h, w = shape
            if h < crop or w < crop:
                raise RuntimeError(f"crop_size={crop} exceeds image size {(h, w)} in {record.sequence}")
            if self.training:
                crop_top = random.randint(0, h - crop)
                crop_left = random.randint(0, w - crop)
            else:
                crop_top = (h - crop) // 2
                crop_left = (w - crop) // 2
            input_ir = crop_frames(input_ir, crop_top, crop_left, crop)
            input_vi = crop_frames(input_vi, crop_top, crop_left, crop)
            target_ir = crop_frames(target_ir, crop_top, crop_left, crop)
            target_vi = crop_frames(target_vi, crop_top, crop_left, crop)
        hflip = random.random() < 0.5 if self.use_flip else False
        vflip = random.random() < 0.5 if self.use_rot else False
        rot90 = random.random() < 0.5 if self.use_rot else False
        joined = augment_frames([*input_ir, *input_vi, *target_ir, *target_vi], hflip, vflip, rot90)
        n = len(input_ir)
        input_ir = joined[:n]
        input_vi = joined[n : 2 * n]
        target_ir = joined[2 * n : 3 * n]
        target_vi = joined[3 * n : 4 * n]
        return {
            "input_ir": to_tensor(input_ir),
            "input_vi": to_tensor(input_vi),
            "target_ir": to_tensor(target_ir),
            "target_vi": to_tensor(target_vi),
            "lq_ir": to_tensor(input_ir),
            "lq_vi": to_tensor(input_vi),
            "gt_ir": to_tensor(target_ir),
            "gt_vi": to_tensor(target_vi),
            "sequence": record.sequence,
            "frame_names": names,
            "scale": self.scale,
            "input_mode": self.input_mode,
            "crop_top": crop_top,
            "crop_left": crop_left,
            "source_input_ir": "hr_ir" if self.input_mode == "original" else "lr_ir_bicubic_upsampled",
            "source_target_ir": "hr_ir",
            "source_target_vi": "hr_rgb_visible_Enhance",
        }


def build_model(config: dict[str, Any], device: torch.device) -> torch.nn.Module:
    net_opt = dict(config["network_g"])
    net_opt.pop("type", None)
    return VideoFusion_Trans(**net_opt).to(device)


def load_checkpoint_into_model(model: torch.nn.Module, checkpoint: Path, device: torch.device) -> dict[str, Any]:
    raw = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "model" in raw:
        state = raw["model"]
        selected = "model"
    elif isinstance(raw, dict) and "params_ema" in raw:
        state = raw["params_ema"]
        selected = "params_ema"
    elif isinstance(raw, dict) and "params" in raw:
        state = raw["params"]
        selected = "params"
    else:
        state = raw
        selected = "raw_state_dict"
    state = {str(k).removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return {"checkpoint": str(checkpoint.resolve()), "selected_key": selected}


def build_losses(device: torch.device) -> tuple[Fusion_loss, Fidelity_loss, TemporalConsistency_loss]:
    return Fusion_loss().to(device), Fidelity_loss().to(device), TemporalConsistency_loss().to(device)


def compute_losses(
    result: dict[str, torch.Tensor],
    target_ir: torch.Tensor,
    target_vi: torch.Tensor,
    losses: tuple[Fusion_loss, Fidelity_loss, TemporalConsistency_loss],
    temporal_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    fusion_loss, fidelity_loss, temporal_loss = losses
    flat = lambda x: rearrange(x, "b t c h w -> (b t) c h w")
    fus = fusion_loss(flat(result["fusion"]), flat(target_ir), flat(target_vi))
    fid_ir = fidelity_loss(flat(result["ir"]), flat(target_ir), type="ir")
    fid_vi = fidelity_loss(flat(result["vi"]), flat(target_vi), type="vi")
    temporal = {
        "l_cons_ir": temporal_weight * temporal_loss(result["ir"], target_ir),
        "l_cons_vi": temporal_weight * temporal_loss(result["vi"], target_vi),
        "l_cons_fusion": temporal_weight * (temporal_loss(result["fusion"], target_ir) + temporal_loss(result["fusion"], target_vi)),
    }
    total = fus["loss_fusion"] + fid_ir["ir_loss_fid"] + fid_vi["vi_loss_fid"] + sum(temporal.values())
    scalars = {k: float(v.detach().item()) for group in (fus, fid_ir, fid_vi, temporal) for k, v in group.items()}
    scalars["total_loss"] = float(total.detach().item())
    return total, scalars


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def save_rgb_tensor(tensor: torch.Tensor, path: Path) -> None:
    image = (tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"failed to write image: {path}")

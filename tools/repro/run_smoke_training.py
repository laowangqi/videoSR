#!/usr/bin/env python3
"""在独立输出目录中执行两步 VideoFusion 冒烟训练，并验证保存、恢复与样例推理。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from einops import rearrange
from torch.utils.data import DataLoader


WORKSPACE = Path(__file__).resolve().parents[2]
SOURCE_ROOT = WORKSPACE / "VideoFusion-main"
sys.path.insert(0, str(SOURCE_ROOT))

from basicsr.archs.videofusion_Trans_arch import VideoFusion_Trans  # noqa: E402
from basicsr.data.videofusion_dataset import VideoFusionDataset  # noqa: E402
from basicsr.losses.losses import Fidelity_loss, Fusion_loss, TemporalConsistency_loss  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(WORKSPACE / "options/repro/train_smoke.yml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-json", default=str(WORKSPACE / "reproduction/metrics/smoke_training.json"))
    return parser.parse_args()


def build_model(net_opt: dict, device: torch.device) -> VideoFusion_Trans:
    options = dict(net_opt)
    options.pop("type", None)
    return VideoFusion_Trans(**options).to(device)


def save_rgb(tensor: torch.Tensor, path: Path) -> None:
    rgb = (tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"failed to write {path}")


def main() -> None:
    args = parse_args()
    started = datetime.now(timezone.utc).astimezone()
    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    torch.manual_seed(config["manual_seed"])
    torch.cuda.manual_seed_all(config["manual_seed"])

    dataset_opt = dict(config["datasets"]["train"])
    dataset_opt["scale"] = config["scale"]
    dataset = VideoFusionDataset(dataset_opt)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    iterator = iter(loader)
    model = build_model(config["network_g"], device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2, eta_min=1e-6)
    fusion_loss = Fusion_loss().to(device)
    fidelity_loss = Fidelity_loss().to(device)
    temporal_loss = TemporalConsistency_loss().to(device)
    temporal_weight = config["train"]["consistency_opt"].get("weight", 10)
    output_root = Path(config["path"]["repro_output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    resume_verified = False
    flat = lambda x: rearrange(x, "b t c h w -> (b t) c h w")

    for iteration in range(1, config["repro_max_iters"] + 1):
        batch = next(iterator)
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        before = next(model.parameters()).detach().clone()
        optimizer.zero_grad(set_to_none=True)
        begin = time.perf_counter()
        result = model(batch["lq_ir"], batch["lq_vi"])
        fus = fusion_loss(flat(result["fusion"]), flat(batch["gt_ir"]), flat(batch["gt_vi"]))
        fid_ir = fidelity_loss(flat(result["ir"]), flat(batch["gt_ir"]), type="ir")
        fid_vi = fidelity_loss(flat(result["vi"]), flat(batch["gt_vi"]), type="vi")
        temporal_parts = {
            "ir": temporal_loss(result["ir"], batch["gt_ir"]),
            "vi": temporal_loss(result["vi"], batch["gt_vi"]),
            "fusion_ir": temporal_loss(result["fusion"], batch["gt_ir"]),
            "fusion_vi": temporal_loss(result["fusion"], batch["gt_vi"]),
        }
        total = fus["loss_fusion"] + fid_ir["ir_loss_fid"] + fid_vi["vi_loss_fid"]
        total = total + temporal_weight * sum(temporal_parts.values())
        if not torch.isfinite(total):
            raise FloatingPointError(f"non-finite total loss at iteration {iteration}")
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f"non-finite gradients at iteration {iteration}")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)
        optimizer.step()
        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        updated = not torch.equal(before, next(model.parameters()).detach())
        if not updated:
            raise AssertionError(f"optimizer failed to update parameters at iteration {iteration}")
        elapsed = time.perf_counter() - begin
        records.append({
            "iteration": iteration,
            "key": batch["key"][0],
            "output_shapes": {k: list(v.shape) for k, v in result.items()},
            "fusion_losses": {k: float(v.detach()) for k, v in fus.items()},
            "ir_fidelity": {k: float(v.detach()) for k, v in fid_ir.items()},
            "vi_fidelity": {k: float(v.detach()) for k, v in fid_vi.items()},
            "temporal": {k: float(v.detach()) for k, v in temporal_parts.items()},
            "total_loss": float(total.detach()),
            "gradient_norm_before_clip": float(grad_norm),
            "optimizer_updated": updated,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": elapsed,
        })

        model_path = output_root / f"checkpoint_iter_{iteration}.pth"
        state_path = output_root / f"training_state_iter_{iteration}.pth"
        torch.save({"params": model.state_dict()}, model_path)
        torch.save({
            "iteration": iteration,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        }, state_path)
        if not model_path.is_file() or not state_path.is_file():
            raise RuntimeError("checkpoint or training state was not saved")

        if iteration == 1:
            saved_model = torch.load(model_path, map_location=device, weights_only=False)
            saved_state = torch.load(state_path, map_location=device, weights_only=False)
            model = build_model(config["network_g"], device).train()
            model.load_state_dict(saved_model["params"], strict=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5, betas=(0.9, 0.999))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2, eta_min=1e-6)
            optimizer.load_state_dict(saved_state["optimizer"])
            scheduler.load_state_dict(saved_state["scheduler"])
            resume_verified = saved_state["iteration"] == 1

    model.eval()
    with torch.inference_mode():
        validation = model(batch["lq_ir"], batch["lq_vi"])
    for key, tensor in validation.items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"non-finite validation output: {key}")
        folder = {"fusion": "fusion", "ir": "ir_restored", "vi": "vi_restored"}[key]
        save_rgb(tensor[0, 0], output_root / "validation" / folder / "frame_000.png")

    finished = datetime.now(timezone.utc).astimezone()
    report = {
        "config": str(config_path.resolve()),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dataset_length": len(dataset),
        "iterations": records,
        "checkpoint_saved": True,
        "training_state_saved": True,
        "resume_verified": resume_verified,
        "validation_inference_verified": True,
        "output_root": str(output_root.resolve()),
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

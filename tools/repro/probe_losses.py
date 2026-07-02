#!/usr/bin/env python3
"""VideoFusion 损失、反向传播、optimizer 与 checkpoint 往返探针。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from einops import rearrange


WORKSPACE = Path(__file__).resolve().parents[2]
SOURCE_ROOT = WORKSPACE / "VideoFusion-main"
sys.path.insert(0, str(SOURCE_ROOT))

from basicsr.archs.videofusion_Trans_arch import VideoFusion_Trans  # noqa: E402
from basicsr.losses.losses import Fidelity_loss, Fusion_loss, TemporalConsistency_loss  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(WORKSPACE / "options/repro/train_code_faithful.yml"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--time", type=int, default=3)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--checkpoint-out", required=True)
    return parser.parse_args()


def scalar_dict(values: dict) -> dict:
    return {key: float(value.detach().item()) for key, value in values.items()}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    net_opt = dict(config["network_g"])
    net_opt.pop("type", None)
    torch.manual_seed(3047)
    model = VideoFusion_Trans(**net_opt).to(device).train()
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device.index if device.index is not None else torch.cuda.current_device())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999))
    fusion_loss = Fusion_loss().to(device)
    fidelity_loss = Fidelity_loss().to(device)
    temporal_loss = TemporalConsistency_loss().to(device)

    lq_ir = torch.rand(args.batch, args.time, 3, args.size, args.size, device=device)
    lq_vi = torch.rand_like(lq_ir)
    gt_ir = torch.rand_like(lq_ir)
    gt_vi = torch.rand_like(lq_ir)
    started = time.perf_counter()
    result = model(lq_ir, lq_vi)
    flat = lambda x: rearrange(x, "b t c h w -> (b t) c h w")
    fus = fusion_loss(flat(result["fusion"]), flat(gt_ir), flat(gt_vi))
    fid_ir = fidelity_loss(flat(result["ir"]), flat(gt_ir), type="ir")
    fid_vi = fidelity_loss(flat(result["vi"]), flat(gt_vi), type="vi")
    temporal = {
        "ir": temporal_loss(result["ir"], gt_ir),
        "vi": temporal_loss(result["vi"], gt_vi),
        "fusion_ir": temporal_loss(result["fusion"], gt_ir),
        "fusion_vi": temporal_loss(result["fusion"], gt_vi),
    }
    total = fus["loss_fusion"] + fid_ir["ir_loss_fid"] + fid_vi["vi_loss_fid"] + 10 * sum(temporal.values())
    if not torch.isfinite(total):
        raise FloatingPointError("total loss contains NaN or Inf")
    before = next(model.parameters()).detach().clone()
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    grad_tensors = [p.grad for p in model.parameters() if p.grad is not None]
    grads_finite = bool(grad_tensors) and all(torch.isfinite(g).all().item() for g in grad_tensors)
    if not grads_finite:
        raise FloatingPointError("model gradients contain NaN or Inf")
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01).item())
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    step_seconds = time.perf_counter() - started
    optimizer_updated = not torch.equal(before, next(model.parameters()).detach())
    if not optimizer_updated:
        raise AssertionError("optimizer did not update the first parameter tensor")

    checkpoint_path = Path(args.checkpoint_out)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": model.state_dict(), "optimizer": optimizer.state_dict(), "meta": {"probe": True}}, checkpoint_path)
    reloaded = VideoFusion_Trans(**net_opt).to(device)
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    incompatible = reloaded.load_state_dict(saved["params"], strict=True)
    checkpoint_reload_ok = not incompatible.missing_keys and not incompatible.unexpected_keys

    report = {
        "device": str(device),
        "batch": args.batch,
        "time_window": args.time,
        "spatial_size": args.size,
        "fusion_losses": scalar_dict(fus),
        "infrared_fidelity_losses": scalar_dict(fid_ir),
        "visible_fidelity_losses": scalar_dict(fid_vi),
        "temporal_losses": scalar_dict(temporal),
        "total_loss": float(total.detach().item()),
        "backward_ok": True,
        "gradient_tensor_count": len(grad_tensors),
        "gradients_finite": grads_finite,
        "gradient_norm_before_clip": grad_norm,
        "optimizer_step_updated_parameters": optimizer_updated,
        "step_seconds": step_seconds,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device.index if device.index is not None else torch.cuda.current_device()) if device.type == "cuda" else None,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_reload_strict_ok": checkpoint_reload_ok,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

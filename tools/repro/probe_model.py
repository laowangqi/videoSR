#!/usr/bin/env python3
"""VideoFusion 前向传播探针：检查导入、形状、有限性、耗时、显存和 checkpoint。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml


WORKSPACE = Path(__file__).resolve().parents[2]
SOURCE_ROOT = WORKSPACE / "VideoFusion-main"
sys.path.insert(0, str(SOURCE_ROOT))

from basicsr.archs.videofusion_Trans_arch import VideoFusion_Trans  # noqa: E402
from basicsr.data.videofusion_dataset import VideoFusionDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(WORKSPACE / "options/repro/test_code_faithful.yml"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--time", type=int, default=3)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--real-data", action="store_true")
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def load_checkpoint(model: torch.nn.Module, checkpoint: str) -> dict:
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    container_keys = list(raw.keys()) if isinstance(raw, dict) else []
    if isinstance(raw, dict) and "params_ema" in raw:
        state, selected = raw["params_ema"], "params_ema"
    elif isinstance(raw, dict) and "params" in raw:
        state, selected = raw["params"], "params"
    else:
        state, selected = raw, "raw_state_dict"
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint state must be dict, got {type(state)!r}")
    state = {k.removeprefix("module."): v for k, v in state.items()}
    incompatible = model.load_state_dict(state, strict=False)
    strict_ok = not incompatible.missing_keys and not incompatible.unexpected_keys
    if strict_ok:
        model.load_state_dict(state, strict=True)
    return {
        "path": str(Path(checkpoint).resolve()),
        "container_keys": container_keys,
        "selected_key": selected,
        "state_tensor_count": len(state),
        "strict_load_ok": strict_ok,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def tensor_summary(x: torch.Tensor) -> dict:
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
        "mean": float(x.mean().item()),
        "finite": bool(torch.isfinite(x).all().item()),
    }


def real_sample(time_window: int, crop: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
    root = WORKSPACE / "reproduction/data/M3SVD/train"
    opt = {
        "dataroot_gt_ir": str(root / "infrared_Enhance"),
        "dataroot_lq_ir": str(root / "infrared_noise"),
        "dataroot_gt_vi": str(root / "visible_Enhance"),
        "dataroot_lq_vi": str(root / "visible_Blur"),
        "num_frame": time_window,
        "gt_size": crop,
        "scale": 1,
        "test_mode": False,
        "io_backend": {"type": "disk"},
        "interval_list": [1],
        "random_reverse": False,
        "use_flip": False,
        "use_rot": False,
    }
    sample = VideoFusionDataset(opt)[0]
    ir, vi = sample["lq_ir"].unsqueeze(0), sample["lq_vi"].unsqueeze(0)
    meta = {"key": sample["key"], "ir": tensor_summary(ir), "vi": tensor_summary(vi)}
    return ir, vi, meta


def main() -> None:
    args = parse_args()
    if args.height % 4 or args.width % 4:
        raise ValueError("height and width must be divisible by 4")
    if args.time < 2:
        raise ValueError("BiCAM requires time >= 2")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    net_opt = dict(config["network_g"])
    net_opt.pop("type", None)
    model = VideoFusion_Trans(**net_opt)
    checkpoint_info = None
    if args.checkpoint:
        checkpoint_info = load_checkpoint(model, args.checkpoint)
    model = model.to(device).eval()

    torch.manual_seed(3047)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(3047)
    real_meta = None
    if args.real_data:
        ir, vi, real_meta = real_sample(args.time, min(args.height, args.width))
    else:
        ir = torch.rand(1, args.time, 3, args.height, args.width)
        vi = torch.rand_like(ir)
    ir, vi = ir.to(device), vi.to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for _ in range(args.warmup):
            _ = model(ir, vi)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        durations = []
        output = None
        for _ in range(args.runs):
            start = time.perf_counter()
            output = model(ir, vi)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            durations.append(time.perf_counter() - start)
    assert output is not None
    expected = [1, args.time, 3, args.height, args.width]
    for key in ("fusion", "ir", "vi"):
        if list(output[key].shape) != expected:
            raise AssertionError(f"{key} shape {list(output[key].shape)} != {expected}")
        if not torch.isfinite(output[key]).all():
            raise FloatingPointError(f"{key} contains NaN or Inf")

    report = {
        "config": str(Path(args.config).resolve()),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "input": {"ir": tensor_summary(ir), "vi": tensor_summary(vi)},
        "real_sample": real_meta,
        "outputs": {k: tensor_summary(v) for k, v in output.items()},
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "forward_seconds": durations,
        "forward_mean_seconds": sum(durations) / len(durations),
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "checkpoint": checkpoint_info,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

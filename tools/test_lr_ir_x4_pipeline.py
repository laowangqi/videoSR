#!/usr/bin/env python3
"""Smoke test the LR-IR-x4 control experiment pipeline on tiny data slices."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools/repro"))

from lr_ir_x4_control_common import (  # noqa: E402
    M3SVDControlDataset,
    batch_to_device,
    build_losses,
    build_model,
    compute_losses,
    load_yaml,
    save_rgb_tensor,
    set_reproducible_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(REPO_ROOT / "options/repro/train_lr_ir_x4_control.yml"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "reproduction/results/lr_ir_x4_control_smoke"))
    parser.add_argument("--metrics_dir", default=str(REPO_ROOT / "reproduction/metrics/lr_ir_x4_control_smoke"))
    parser.add_argument("--crop_size", type=int, default=32)
    parser.add_argument("--num_frame", type=int, default=3)
    parser.add_argument("--overfit_iters", type=int, default=4)
    return parser.parse_args()


def tensor_stats(tensor: torch.Tensor) -> dict:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": float(tensor.min().item()),
        "max": float(tensor.max().item()),
    }


def run_command(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def save_inference_outputs(model: torch.nn.Module, config: dict, mode: str, output_root: Path, device: torch.device, num_frame: int) -> dict:
    local_config = json.loads(json.dumps(config))
    local_config["experiment"]["input_mode"] = mode
    dataset = M3SVDControlDataset(local_config, "test", input_mode=mode, crop_size=None, num_frame=num_frame, training=False, max_sequences=1)
    sample = dataset[0]
    batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in sample.items()}
    batch = batch_to_device(batch, device)
    begin = time.perf_counter()
    with torch.inference_mode():
        result = model(batch["input_ir"], batch["input_vi"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - begin
    seq_dir = output_root / mode / sample["sequence"]
    for idx, name in enumerate(sample["frame_names"]):
        for key, folder in (("fusion", "fusion"), ("ir", "ir_restored"), ("vi", "vi_restored")):
            save_rgb_tensor(result[key][0, idx], seq_dir / folder / name)
    return {
        "mode": mode,
        "sequence": sample["sequence"],
        "frames": sample["frame_names"],
        "output_dir": str((output_root / mode).resolve()),
        "seconds": elapsed,
        "all_finite": all(torch.isfinite(v).all().item() for v in result.values()),
    }


def main() -> None:
    args = parse_args()
    config = load_yaml(Path(args.config))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    set_reproducible_seed(int(config["experiment"]["seed"]), device)
    output_dir = Path(args.output_dir)
    metrics_dir = Path(args.metrics_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    if metrics_dir.exists():
        shutil.rmtree(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    x4_set = M3SVDControlDataset(config, "train", input_mode="lr_ir_x4", crop_size=args.crop_size, num_frame=args.num_frame, training=True, max_sequences=1)
    original_set = M3SVDControlDataset(config, "train", input_mode="original", crop_size=args.crop_size, num_frame=args.num_frame, training=True, max_sequences=1)
    set_reproducible_seed(123, device)
    x4_sample = x4_set[0]
    set_reproducible_seed(123, device)
    original_sample = original_set[0]
    x4_mae = float(torch.mean(torch.abs(x4_sample["input_ir"] - x4_sample["target_ir"])).item())
    original_equal = bool(torch.equal(original_sample["input_ir"], original_sample["target_ir"]))
    if x4_mae <= 0:
        raise AssertionError("lr_ir_x4 input_ir and target_ir are unexpectedly identical")
    if not original_equal:
        raise AssertionError("original mode regression failed: input_ir != target_ir")

    model = build_model(config, device).train()
    losses = build_losses(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5, betas=(0.9, 0.999))
    temporal_weight = float(config["train"]["losses"]["temporal_consistency_weight"])
    batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in x4_sample.items()}
    batch = batch_to_device(batch, device)
    result = model(batch["input_ir"], batch["input_vi"])
    output_ok = {key: {"shape": list(value.shape), "finite": bool(torch.isfinite(value).all().item())} for key, value in result.items()}
    total, scalars = compute_losses(result, batch["target_ir"], batch["target_vi"], losses, temporal_weight)
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite smoke loss")
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    grad_tensors = [p.grad for p in model.parameters() if p.grad is not None]
    nonzero_grad = any(torch.count_nonzero(g).item() > 0 for g in grad_tensors)
    if not nonzero_grad:
        raise AssertionError("no non-zero trainable gradient found")
    grad_finite = all(torch.isfinite(g).all().item() for g in grad_tensors)
    if not grad_finite:
        raise FloatingPointError("non-finite smoke gradient")
    optimizer.step()

    checkpoint = output_dir / "checkpoints" / "smoke_step.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config}, checkpoint)
    reloaded = build_model(config, device).eval()
    raw = torch.load(checkpoint, map_location=device, weights_only=False)
    reloaded.load_state_dict(raw["model"], strict=True)
    with torch.inference_mode():
        reload_result = reloaded(batch["input_ir"], batch["input_vi"])
    reload_forward_ok = all(torch.isfinite(v).all().item() for v in reload_result.values())

    model.train()
    overfit_losses = []
    for _ in range(args.overfit_iters):
        optimizer.zero_grad(set_to_none=True)
        overfit_result = model(batch["input_ir"], batch["input_vi"])
        overfit_total, _ = compute_losses(overfit_result, batch["target_ir"], batch["target_vi"], losses, temporal_weight)
        overfit_losses.append(float(overfit_total.detach().item()))
        overfit_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)
        optimizer.step()
    loss_decreased = min(overfit_losses[1:] or overfit_losses) < overfit_losses[0]
    if not loss_decreased:
        raise AssertionError(f"tiny overfit did not reduce loss: {overfit_losses}")

    reloaded.eval()
    inference_reports = [
        save_inference_outputs(reloaded, config, "original", output_dir, device, args.num_frame),
        save_inference_outputs(reloaded, config, "lr_ir_x4", output_dir, device, args.num_frame),
    ]
    original_metrics = metrics_dir / "original"
    x4_metrics = metrics_dir / "lr_ir_x4"
    run_command(
        [
            sys.executable,
            "tools/repro/evaluate_lr_ir_x4_control.py",
            "--config",
            "options/repro/test_original_control.yml",
            "--results_root",
            str(output_dir / "original"),
            "--output_dir",
            str(original_metrics),
            "--input_mode",
            "original",
            "--max_sequences",
            "1",
            "--max_frames",
            str(args.num_frame),
        ]
    )
    run_command(
        [
            sys.executable,
            "tools/repro/evaluate_lr_ir_x4_control.py",
            "--config",
            "options/repro/test_lr_ir_x4_control.yml",
            "--results_root",
            str(output_dir / "lr_ir_x4"),
            "--output_dir",
            str(x4_metrics),
            "--input_mode",
            "lr_ir_x4",
            "--max_sequences",
            "1",
            "--max_frames",
            str(args.num_frame),
        ]
    )
    compare_dir = metrics_dir / "compare"
    run_command(
        [
            sys.executable,
            "tools/compare_original_vs_lr_ir_x4.py",
            "--original_metrics",
            str(original_metrics),
            "--x4_metrics",
            str(x4_metrics),
            "--output_dir",
            str(compare_dir),
        ]
    )
    report = {
        "dataset_x4": {
            "input_ir": tensor_stats(x4_sample["input_ir"]),
            "input_vi": tensor_stats(x4_sample["input_vi"]),
            "target_ir": tensor_stats(x4_sample["target_ir"]),
            "target_vi": tensor_stats(x4_sample["target_vi"]),
            "sequence": x4_sample["sequence"],
            "frame_names": x4_sample["frame_names"],
            "mae_input_ir_target_ir": x4_mae,
            "source_input_ir": x4_sample["source_input_ir"],
            "source_target_ir": x4_sample["source_target_ir"],
        },
        "original_regression": {"input_ir_equals_target_ir": original_equal},
        "forward": output_ok,
        "loss": scalars,
        "backward": {"grad_tensor_count": len(grad_tensors), "gradients_finite": grad_finite, "nonzero_gradient_found": nonzero_grad},
        "checkpoint": {"path": str(checkpoint.resolve()), "reload_forward_ok": reload_forward_ok},
        "tiny_overfit": {"losses": overfit_losses, "loss_decreased": loss_decreased},
        "inference": inference_reports,
        "evaluation": {
            "original_summary": str((original_metrics / "original_summary.json").resolve()),
            "x4_summary": str((x4_metrics / "lr_ir_x4_summary.json").resolve()),
        },
        "compare": str((compare_dir / "original_vs_lr_ir_x4.json").resolve()),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    write_json(metrics_dir / "smoke_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


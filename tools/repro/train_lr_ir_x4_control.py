#!/usr/bin/env python3
"""Train VideoFusion for the original/lr_ir_x4 control experiment without changing the model."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from lr_ir_x4_control_common import (
    M3SVDControlDataset,
    WORKSPACE,
    batch_to_device,
    build_losses,
    build_model,
    compute_losses,
    load_yaml,
    set_reproducible_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--output_dir")
    parser.add_argument("--max_train_batches", type=int)
    parser.add_argument("--max_val_batches", type=int)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--crop_size", type=int)
    parser.add_argument("--num_frame", type=int)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def make_optimizer(config: dict[str, Any], model: torch.nn.Module) -> torch.optim.Optimizer:
    opt_cfg = dict(config["train"]["optimizer"])
    opt_type = opt_cfg.pop("type")
    if opt_type != "AdamW":
        raise ValueError(f"unsupported optimizer for control script: {opt_type}")
    return torch.optim.AdamW(model.parameters(), **opt_cfg)


def make_scheduler(config: dict[str, Any], optimizer: torch.optim.Optimizer, steps_per_epoch: int) -> torch.optim.lr_scheduler._LRScheduler:
    sched_cfg = dict(config["train"].get("scheduler", {}))
    sched_type = sched_cfg.get("type", "CosineAnnealingLR")
    eta_min = float(sched_cfg.get("eta_min", 1e-5))
    periods = sched_cfg.get("periods")
    t_max = int(periods[0]) if periods else max(1, steps_per_epoch * int(config["train"]["total_epoch"]))
    if sched_type not in {"CosineAnnealingLR", "CosineAnnealingRestartLR"}:
        raise ValueError(f"unsupported scheduler for control script: {sched_type}")
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    global_step: int,
    best_val: float | None,
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val": best_val,
            "config": config,
        },
        path,
    )


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_validation(
    model: torch.nn.Module,
    loader: DataLoader,
    losses,
    temporal_weight: float,
    device: torch.device,
    max_batches: int | None,
) -> dict[str, Any]:
    model.eval()
    totals: list[float] = []
    accum: dict[str, list[float]] = {}
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader, start=1):
            if max_batches is not None and batch_idx > max_batches:
                break
            batch = batch_to_device(batch, device)
            result = model(batch["input_ir"], batch["input_vi"])
            total, scalars = compute_losses(result, batch["target_ir"], batch["target_vi"], losses, temporal_weight)
            if not torch.isfinite(total):
                raise FloatingPointError("non-finite validation loss")
            totals.append(float(total.item()))
            for key, value in scalars.items():
                accum.setdefault(key, []).append(value)
    if not totals:
        raise RuntimeError("validation produced no batches")
    model.train()
    return {
        "loss": sum(totals) / len(totals),
        "batches": len(totals),
        "losses": {key: sum(values) / len(values) for key, values in accum.items()},
    }


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = load_yaml(config_path)
    if args.output_dir:
        config["experiment"]["output_dir"] = args.output_dir
    if args.num_workers is not None:
        config["train"]["num_workers"] = args.num_workers
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.crop_size is not None:
        config["train"]["crop_size"] = args.crop_size
    if args.num_frame is not None:
        config["train"]["num_frame"] = args.num_frame
    output_dir = Path(config["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_snapshot.yml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    shutil.copy2(config_path, output_dir / "config_used.yml")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    set_reproducible_seed(int(config["experiment"]["seed"]), device)

    train_set = M3SVDControlDataset(config, "train", crop_size=config["train"].get("crop_size"), num_frame=config["train"].get("num_frame"), training=True)
    val_set = M3SVDControlDataset(config, "val", crop_size=config["train"].get("crop_size"), num_frame=config["train"].get("num_frame"), training=False)
    batch_size = int(config["train"]["batch_size"])
    num_workers = int(config["train"].get("num_workers", 0))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=bool(config["train"].get("shuffle", True)), num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(config, device).train()
    optimizer = make_optimizer(config, model)
    effective_steps = args.max_train_batches or len(train_loader)
    scheduler = make_scheduler(config, optimizer, effective_steps)
    losses = build_losses(device)
    temporal_weight = float(config["train"]["losses"]["temporal_consistency_weight"])
    start_epoch, global_step, best_val = 1, 0, None
    if args.resume:
        raw = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(raw["model"], strict=True)
        optimizer.load_state_dict(raw["optimizer"])
        scheduler.load_state_dict(raw["scheduler"])
        start_epoch = int(raw["epoch"]) + 1
        global_step = int(raw["global_step"])
        best_val = raw.get("best_val")

    run_info = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(config_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "input_mode": config["experiment"]["input_mode"],
        "m3svd_root": str(Path(config["experiment"]["m3svd_root"]).resolve()),
        "irvsr_root": str(Path(config["experiment"]["irvsr_root"]).resolve()),
        "train_manifest": config["experiment"]["manifests"]["train"],
        "val_manifest": config["experiment"]["manifests"]["val"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "train_windows": len(train_set),
        "val_windows": len(val_set),
        "dry_run": args.dry_run,
    }
    write_json(output_dir / "run_info.json", run_info)
    if args.dry_run:
        print(json.dumps(run_info, ensure_ascii=False, indent=2))
        return

    log_path = output_dir / "train_log.jsonl"
    total_epoch = int(config["train"]["total_epoch"])
    save_freq = int(config["train"].get("save_checkpoint_freq", 1000))
    print_freq = int(config["train"].get("print_freq", 50))
    for epoch in range(start_epoch, total_epoch + 1):
        model.train()
        epoch_losses: list[float] = []
        epoch_start = time.perf_counter()
        for batch_idx, batch in enumerate(train_loader, start=1):
            if args.max_train_batches is not None and batch_idx > args.max_train_batches:
                break
            batch = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            result = model(batch["input_ir"], batch["input_vi"])
            total, scalars = compute_losses(result, batch["target_ir"], batch["target_vi"], losses, temporal_weight)
            if not torch.isfinite(total):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}, batch {batch_idx}")
            total.backward()
            grad_tensors = [p.grad for p in model.parameters() if p.grad is not None]
            if not grad_tensors or not all(torch.isfinite(g).all().item() for g in grad_tensors):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}, batch {batch_idx}")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["train"].get("grad_clip", 0.01)))
            optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_losses.append(float(total.detach().item()))
            row = {
                "type": "train",
                "epoch": epoch,
                "batch": batch_idx,
                "global_step": global_step,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm_before_clip": float(grad_norm),
                "input_mode": config["experiment"]["input_mode"],
                **scalars,
            }
            append_jsonl(log_path, row)
            if global_step % save_freq == 0:
                save_checkpoint(output_dir / "checkpoints" / f"step_{global_step}.pth", model, optimizer, scheduler, epoch, global_step, best_val, config)
            if batch_idx % print_freq == 0 or batch_idx == 1:
                print(json.dumps(row, ensure_ascii=False))
        val_report = run_validation(model, val_loader, losses, temporal_weight, device, args.max_val_batches)
        val_loss = float(val_report["loss"])
        if best_val is None or val_loss < best_val:
            best_val = val_loss
            save_checkpoint(output_dir / "checkpoints" / "best.pth", model, optimizer, scheduler, epoch, global_step, best_val, config)
        save_checkpoint(output_dir / "checkpoints" / "last.pth", model, optimizer, scheduler, epoch, global_step, best_val, config)
        append_jsonl(
            log_path,
            {
                "type": "val",
                "epoch": epoch,
                "global_step": global_step,
                "lr": optimizer.param_groups[0]["lr"],
                "input_mode": config["experiment"]["input_mode"],
                "epoch_train_loss": sum(epoch_losses) / max(1, len(epoch_losses)),
                "epoch_seconds": time.perf_counter() - epoch_start,
                **val_report,
            },
        )
    summary = {
        **run_info,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "global_step": global_step,
        "best_val": best_val,
        "last_checkpoint": str((output_dir / "checkpoints" / "last.pth").resolve()),
        "best_checkpoint": str((output_dir / "checkpoints" / "best.pth").resolve()),
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    write_json(output_dir / "training_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

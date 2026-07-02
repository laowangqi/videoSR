#!/usr/bin/env python3
"""Run ordered VideoFusion inference for original/lr_ir_x4 control inputs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from lr_ir_x4_control_common import (
    M3SVDControlDataset,
    batch_to_device,
    build_model,
    load_checkpoint_into_model,
    load_yaml,
    save_rgb_tensor,
    set_reproducible_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir")
    parser.add_argument("--input_mode", choices=("original", "lr_ir_x4"))
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--max_sequences", type=int)
    parser.add_argument("--max_frames", type=int)
    parser.add_argument("--window", type=int)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(Path(args.config))
    if args.input_mode:
        config["experiment"]["input_mode"] = args.input_mode
    if args.output_dir:
        config.setdefault("inference", {})["output_dir"] = args.output_dir
    output_dir = Path(config.get("inference", {}).get("output_dir", config["experiment"]["output_dir"].replace("/training/", "/inference/")))
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    set_reproducible_seed(int(config["experiment"]["seed"]), device)
    model = build_model(config, device)
    checkpoint_info = load_checkpoint_into_model(model, Path(args.checkpoint), device)
    model.eval()

    window = int(args.window or config.get("inference", {}).get("window", config["train"]["num_frame"]))
    dataset = M3SVDControlDataset(
        config,
        args.split,
        input_mode=config["experiment"]["input_mode"],
        crop_size=None,
        num_frame=window,
        training=False,
        max_sequences=args.max_sequences,
    )
    reports: list[dict[str, Any]] = []
    with torch.inference_mode():
        for record in dataset.records:
            total = len(record.names)
            if args.max_frames is not None:
                total = min(total, args.max_frames)
            if total < 1:
                continue
            seq_dir = output_dir / record.sequence
            expected = record.names[:total]
            sequence_seconds: list[float] = []
            saved = 0
            starts = list(range(0, max(1, total - window + 1), window))
            if not starts:
                starts = [0]
            if starts[-1] + window < total:
                starts.append(max(0, total - window))
            covered: set[int] = set()
            for start in starts:
                sample_idx = next(
                    i for i, (seq_idx, sample_start) in enumerate(dataset.index)
                    if dataset.records[seq_idx].sequence == record.sequence and sample_start == min(start, len(record.names) - window)
                )
                batch = dataset[sample_idx]
                valid = min(window, total - start)
                batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in batch.items()}
                batch = batch_to_device(batch, device)
                begin = time.perf_counter()
                result = model(batch["input_ir"], batch["input_vi"])
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                sequence_seconds.append(time.perf_counter() - begin)
                for local in range(valid):
                    global_idx = start + local
                    if global_idx >= total or global_idx in covered:
                        continue
                    name = expected[global_idx]
                    for key, folder in (("fusion", "fusion"), ("ir", "ir_restored"), ("vi", "vi_restored")):
                        tensor = result[key][0, local]
                        if not torch.isfinite(tensor).all():
                            raise FloatingPointError(f"non-finite output: {record.sequence}/{name}/{key}")
                        save_rgb_tensor(tensor, seq_dir / folder / name)
                    covered.add(global_idx)
                    saved += 1
            if sorted(covered) != list(range(total)):
                raise RuntimeError(f"frame coverage mismatch for {record.sequence}: {len(covered)}/{total}")
            reports.append(
                {
                    "sequence": record.sequence,
                    "input_frames": total,
                    "output_frames": saved,
                    "window": window,
                    "window_seconds": sequence_seconds,
                    "total_seconds": sum(sequence_seconds),
                    "avg_seconds_per_frame": sum(sequence_seconds) / max(1, saved),
                    "state_reset": True,
                }
            )
    report = {
        "config": str(Path(args.config).resolve()),
        "checkpoint_info": checkpoint_info,
        "input_mode": config["experiment"]["input_mode"],
        "split": args.split,
        "output_dir": str(output_dir.resolve()),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "sequences": reports,
        "total_frames": sum(r["output_frames"] for r in reports),
        "mean_seconds_per_frame": sum(r["total_seconds"] for r in reports) / max(1, sum(r["output_frames"] for r in reports)),
    }
    write_json(output_dir / "inference_config.json", config)
    write_json(output_dir / "inference_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


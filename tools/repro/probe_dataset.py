#!/usr/bin/env python3
"""使用 VideoFusion 官方 build_dataset/build_dataloader 读取一个真实样本。"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch


def tensor_summary(tensor: torch.Tensor) -> Dict[str, object]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": float(tensor.min().item()),
        "max": float(tensor.max().item()),
        "finite": bool(torch.isfinite(tensor).all().item()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--num-frame", type=int, default=7)
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    code_root = args.code_root.resolve()
    split_root = args.split_root.resolve()
    sys.path.insert(0, str(code_root))

    from basicsr import __file__ as basicsr_file
    from basicsr.data import build_dataloader, build_dataset

    random.seed(3047)
    np.random.seed(3047)
    torch.manual_seed(3047)

    dataset_opt = {
        "name": "M3SVD-probe",
        "type": "VideoFusionDataset",
        "phase": "train",
        "scale": 1,
        "dataroot_gt_vi": str(split_root / "visible_Enhance"),
        "dataroot_lq_vi": str(split_root / "visible_Blur"),
        "dataroot_gt_ir": str(split_root / "infrared_Enhance"),
        "dataroot_lq_ir": str(split_root / "infrared_noise"),
        "test_mode": False,
        "io_backend": {"type": "disk"},
        "num_frame": args.num_frame,
        "gt_size": args.crop_size,
        "interval_list": [1],
        "random_reverse": False,
        "use_flip": False,
        "use_rot": False,
        "use_shuffle": False,
        "num_worker_per_gpu": 0,
        "batch_size_per_gpu": 1,
        "dataset_enlarge_ratio": 1,
        "prefetch_mode": None,
        "pin_memory": False,
    }
    dataset = build_dataset(dataset_opt)
    loader = build_dataloader(dataset, dataset_opt, num_gpu=1, dist=False, sampler=None, seed=3047)
    batch = next(iter(loader))
    result = {
        "basicsr_file": str(Path(basicsr_file).resolve()),
        "split_root": str(split_root),
        "dataset_length": len(dataset),
        "batch_keys": sorted(batch.keys()),
        "key": list(batch["key"]),
        "sequence": batch["key"][0].split("/")[0],
        "frame_index": int(batch["key"][0].split("/")[1]),
        "num_frame": args.num_frame,
        "lq_ir": tensor_summary(batch["lq_ir"]),
        "lq_vi": tensor_summary(batch["lq_vi"]),
        "gt_ir": tensor_summary(batch["gt_ir"]),
        "gt_vi": tensor_summary(batch["gt_vi"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate one VideoFusion control-result directory with the existing reference protocol."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from natsort import natsorted
from skimage.metrics import structural_similarity

from lr_ir_x4_control_common import WORKSPACE, load_yaml, write_csv, write_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_metrics import entropy, flow_discrepancy, mutual_information, vifp  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--input_mode", choices=("original", "lr_ir_x4"))
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--max_sequences", type=int)
    parser.add_argument("--max_frames", type=int)
    return parser.parse_args()


def gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to decode {path}")
    return image.astype(np.float64)


def finite_mean(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def main() -> None:
    args = parse_args()
    config = load_yaml(Path(args.config))
    input_mode = args.input_mode or config["experiment"]["input_mode"]
    m3svd_split = config["experiment"].get("m3svd_split_map", {}).get(args.split, args.split)
    data_root = Path(config["experiment"]["m3svd_root"]) / m3svd_split
    ir_mod = config["experiment"].get("hr_ir_modality", "infrared_Enhance")
    vi_mod = config["experiment"].get("hr_vi_modality", "visible_Enhance")
    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    sequences = [p.name for p in results_root.iterdir() if p.is_dir() and (p / "fusion").is_dir()]
    sequences = natsorted(sequences)
    if args.max_sequences is not None:
        sequences = sequences[: args.max_sequences]
    frame_rows: list[dict[str, Any]] = []
    video_rows: list[dict[str, Any]] = []
    for sequence in sequences:
        fusion_paths = [Path(p) for p in natsorted([str(p) for p in (results_root / sequence / "fusion").glob("*")])]
        if args.max_frames is not None:
            fusion_paths = fusion_paths[: args.max_frames]
        metric_values = {key: [] for key in ("EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback")}
        prev = None
        for index, fusion_path in enumerate(fusion_paths):
            ir = gray(data_root / ir_mod / sequence / fusion_path.name)
            vi = gray(data_root / vi_mod / sequence / fusion_path.name)
            fused = gray(fusion_path)
            if ir.shape != fused.shape or vi.shape != fused.shape:
                raise RuntimeError(f"metric shape mismatch for {sequence}/{fusion_path.name}")
            en = entropy(fused)
            mi = mutual_information(fused, ir) + mutual_information(fused, vi)
            sd = float(fused.std(ddof=0))
            ssim = float((structural_similarity(fused, ir, data_range=255) + structural_similarity(fused, vi, data_range=255)) / 2)
            vif = float((vifp(ir, fused) + vifp(vi, fused)) / 2)
            current = (ir, vi, fused)
            flowd = float("nan") if prev is None else flow_discrepancy(prev, current)
            prev = current
            row = {
                "input_mode": input_mode,
                "sequence": sequence,
                "frame": fusion_path.name,
                "frame_index": index,
                "EN": en,
                "MI": mi,
                "SD": sd,
                "SSIM": ssim,
                "VIF": vif,
                "flowD_ref_farneback": flowd,
            }
            frame_rows.append(row)
            for key in metric_values:
                metric_values[key].append(row[key])
        video_row = {"input_mode": input_mode, "sequence": sequence, "frame_count": len(fusion_paths)}
        for key, values in metric_values.items():
            video_row[key] = finite_mean(values)
        video_rows.append(video_row)
    if not frame_rows:
        raise RuntimeError(f"no result frames found under {results_root}")
    prefix = "lr_ir_x4" if input_mode == "lr_ir_x4" else "original"
    per_frame = output_dir / f"{prefix}_per_frame.csv"
    per_video = output_dir / f"{prefix}_per_video.csv"
    summary_path = output_dir / f"{prefix}_summary.json"
    frame_fields = ["input_mode", "sequence", "frame", "frame_index", "EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback"]
    video_fields = ["input_mode", "sequence", "frame_count", "EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback"]
    write_csv(per_frame, frame_fields, frame_rows)
    write_csv(per_video, video_fields, video_rows)
    summary = {
        "input_mode": input_mode,
        "results_root": str(results_root.resolve()),
        "data_root": str(data_root.resolve()),
        "video_count": len(video_rows),
        "frame_count": sum(int(row["frame_count"]) for row in video_rows),
        "metrics": {key: finite_mean([float(row[key]) for row in video_rows]) for key in ("EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback")},
        "protocol": {
            "source": "tools/repro/evaluate_metrics.py reference implementation",
            "color_space": "8-bit grayscale for metrics; visible target is HR RGB loaded as grayscale for metrics",
            "aggregation": "per frame, then per video mean, then video-equal summary mean",
        },
        "files": {"per_frame": str(per_frame.resolve()), "per_video": str(per_video.resolve())},
    }
    write_json(summary_path, summary)
    write_json(output_dir / "metric_implementation.json", summary["protocol"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

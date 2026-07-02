#!/usr/bin/env python3
"""Compare original-control metrics with lr_ir_x4-control metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from natsort import natsorted


METRICS = ("EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original_metrics", required=True)
    parser.add_argument("--x4_metrics", required=True)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def locate_metrics(path: Path) -> tuple[Path, Path | None]:
    if path.is_dir():
        summary = next(path.glob("*summary.json"), None)
        per_video = next(path.glob("*per_video.csv"), None)
        if summary is None:
            raise FileNotFoundError(f"no *summary.json under {path}")
        return summary, per_video
    if path.suffix.lower() == ".json":
        per_video = path.with_name(path.name.replace("_summary.json", "_per_video.csv"))
        return path, per_video if per_video.is_file() else None
    raise ValueError(f"metrics path must be a directory or summary json: {path}")


def read_summary(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    metrics = raw.get("metrics", raw)
    return {metric: float(metrics[metric]) for metric in METRICS if metric in metrics}


def delta_row(metric: str, original: float, x4: float) -> dict[str, Any]:
    absolute = x4 - original
    relative = float("nan") if original == 0 else absolute / abs(original) * 100.0
    return {
        "metric": metric,
        "original": original,
        "lr_ir_x4": x4,
        "absolute_delta": absolute,
        "relative_delta_percent": relative,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    original_summary_path, original_video_path = locate_metrics(Path(args.original_metrics))
    x4_summary_path, x4_video_path = locate_metrics(Path(args.x4_metrics))
    original_summary = read_summary(original_summary_path)
    x4_summary = read_summary(x4_summary_path)
    summary_rows = [delta_row(metric, original_summary[metric], x4_summary[metric]) for metric in METRICS if metric in original_summary and metric in x4_summary]
    video_rows: list[dict[str, Any]] = []
    if original_video_path and x4_video_path and original_video_path.is_file() and x4_video_path.is_file():
        orig_by_seq = {row["sequence"]: row for row in read_csv(original_video_path)}
        x4_by_seq = {row["sequence"]: row for row in read_csv(x4_video_path)}
        for sequence in natsorted(set(orig_by_seq) & set(x4_by_seq)):
            for metric in METRICS:
                original = float(orig_by_seq[sequence][metric])
                x4 = float(x4_by_seq[sequence][metric])
                row = {"sequence": sequence, **delta_row(metric, original, x4)}
                video_rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "original_vs_lr_ir_x4.csv"
    json_path = output_dir / "original_vs_lr_ir_x4.json"
    md_path = (output_dir.parent if output_dir.name == "metrics" else output_dir) / "08_original_vs_lr_ir_x4_template.md"
    write_csv(csv_path, ["metric", "original", "lr_ir_x4", "absolute_delta", "relative_delta_percent"], summary_rows)
    if video_rows:
        write_csv(output_dir / "original_vs_lr_ir_x4_per_video.csv", ["sequence", "metric", "original", "lr_ir_x4", "absolute_delta", "relative_delta_percent"], video_rows)
    payload = {
        "original_metrics": str(original_summary_path.resolve()),
        "x4_metrics": str(x4_summary_path.resolve()),
        "summary": summary_rows,
        "per_video_rows": len(video_rows),
        "notes": "Deltas are lr_ir_x4 - original. No formal values are fabricated; outputs reflect supplied metrics only.",
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(
        "# Original vs LR IR x4 对比模板\n\n"
        "## 汇总差异\n\n"
        "见 `original_vs_lr_ir_x4.csv`。\n\n"
        "## 按视频分析建议\n\n"
        "- 退化最大的视频：按 `relative_delta_percent` 排序后填写。\n"
        "- 几乎不受影响的视频：筛选绝对差值接近 0 的视频。\n"
        "- 动态/静态、夜间/白天、纹理丰富/贫乏：结合视频内容人工标注后再解释。\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

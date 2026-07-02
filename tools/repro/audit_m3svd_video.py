#!/usr/bin/env python3
"""审计 M3SVD-Video 四路 MP4 的集合、元数据及首尾帧可解码性。"""

from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import cv2


MODALITIES = ("infrared_Enhance", "visible_Enhance", "infrared_noise", "visible_Blur")


def natural_key(value: str) -> List[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def probe_video(path: Path) -> Dict[str, object]:
    capture = cv2.VideoCapture(str(path))
    opened = bool(capture.isOpened())
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    fps = float(capture.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    first_ok = False
    last_ok = False
    first_shape = None
    last_shape = None
    if opened:
        first_ok, first = capture.read()
        if first_ok:
            first_shape = list(first.shape)
        if frame_count > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
            last_ok, last = capture.read()
            if last_ok:
                last_shape = list(last.shape)
    capture.release()
    return {
        "path": str(path.resolve()),
        "opened": opened,
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "first_frame_ok": bool(first_ok),
        "last_frame_ok": bool(last_ok),
        "first_shape": first_shape,
        "last_shape": last_shape,
        "ok": opened and frame_count > 0 and first_ok and last_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    parser.add_argument("--csv", dest="csv_path", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = args.root.resolve()
    split_dirs = sorted(
        [path for path in root.iterdir() if path.is_dir() and any((path / name).is_dir() for name in MODALITIES)],
        key=lambda path: natural_key(path.name),
    )
    records: List[Dict[str, object]] = []
    split_summary: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for split_dir in split_dirs:
            by_modality: Dict[str, Dict[str, Path]] = {}
            for modality in MODALITIES:
                modality_dir = split_dir / modality
                by_modality[modality] = {
                    path.stem: path
                    for path in modality_dir.iterdir()
                    if path.is_file() and path.suffix.lower() == ".mp4"
                } if modality_dir.is_dir() else {}
            all_sequences = set().union(*(set(items) for items in by_modality.values()))
            split_errors: List[str] = []
            reference = set(by_modality[MODALITIES[0]])
            for modality in MODALITIES[1:]:
                if set(by_modality[modality]) != reference:
                    split_errors.append(f"{modality} 序列集合与 {MODALITIES[0]} 不一致")

            for sequence in sorted(all_sequences, key=natural_key):
                paths = [by_modality[modality].get(sequence) for modality in MODALITIES]
                present_paths = [path for path in paths if path is not None]
                probed = list(executor.map(probe_video, present_paths))
                modality_results: Dict[str, object] = {}
                probe_index = 0
                errors: List[str] = []
                # MODALITIES 与 paths 均固定为四项，仍使用显式索引避免任何 zip 截断语义。
                for modality_index in range(len(MODALITIES)):
                    modality = MODALITIES[modality_index]
                    path = paths[modality_index]
                    if path is None:
                        modality_results[modality] = None
                        errors.append(f"缺少 {modality}")
                    else:
                        result = probed[probe_index]
                        probe_index += 1
                        modality_results[modality] = result
                        if not result["ok"]:
                            errors.append(f"{modality} 打开或首尾帧解码失败")
                frame_counts = [
                    int(result["frame_count"])
                    for result in modality_results.values()
                    if result is not None
                ]
                if len(frame_counts) == len(MODALITIES) and len(set(frame_counts)) != 1:
                    errors.append(f"四路视频帧数不一致: {frame_counts}")
                records.append(
                    {
                        "split": split_dir.name,
                        "sequence": sequence,
                        "modalities": modality_results,
                        "frame_count_equal": len(frame_counts) == len(MODALITIES) and len(set(frame_counts)) == 1,
                        "errors": errors,
                        "ok": not errors,
                    }
                )
                print(f"[{'通过' if not errors else '失败'}] {split_dir.name}/{sequence}", flush=True)
            split_summary.append(
                {
                    "split": split_dir.name,
                    "path": str(split_dir.resolve()),
                    "video_counts": {modality: len(by_modality[modality]) for modality in MODALITIES},
                    "sequence_set_errors": split_errors,
                }
            )

    failures = [record for record in records if not record["ok"]]
    report = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "root": str(root),
        "splits": split_summary,
        "records": records,
        "video_count": sum(
            1 for record in records for result in record["modalities"].values() if result is not None
        ),
        "sequence_count": len(records),
        "failure_count": len(failures) + sum(bool(item["sequence_set_errors"]) for item in split_summary),
    }
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    args.json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    args.csv_path.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["split", "sequence", "modality", "frame_count", "fps", "width", "height", "first_frame_ok", "last_frame_ok", "ok"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for modality, result in record["modalities"].items():
                result = result or {}
                writer.writerow(
                    {
                        "split": record["split"],
                        "sequence": record["sequence"],
                        "modality": modality,
                        "frame_count": result.get("frame_count"),
                        "fps": result.get("fps"),
                        "width": result.get("width"),
                        "height": result.get("height"),
                        "first_frame_ok": result.get("first_frame_ok"),
                        "last_frame_ok": result.get("last_frame_ok"),
                        "ok": result.get("ok", False),
                    }
                )

    lines = [
        "# M3SVD-Video 审计",
        "",
        f"根目录：`{root}`",
        "",
        f"视频文件：{report['video_count']}；split/序列记录：{report['sequence_count']}；失败：{report['failure_count']}。",
        "",
        "| split | 每路视频数 | 序列集合错误 |",
        "|---|---:|---|",
    ]
    for split in split_summary:
        counts = sorted(set(split["video_counts"].values()))
        count_text = str(counts[0]) if len(counts) == 1 else json.dumps(split["video_counts"], ensure_ascii=False)
        error_text = "；".join(split["sequence_set_errors"]) or "无"
        lines.append(f"| {split['split']} | {count_text} | {error_text} |")
    lines.extend(["", "每个 MP4 均通过 OpenCV 打开，并验证首帧和按元数据定位的末帧可解码；四路视频帧数逐序列比较。", ""])
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text("\n".join(lines), encoding="utf-8")
    return 0 if report["failure_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

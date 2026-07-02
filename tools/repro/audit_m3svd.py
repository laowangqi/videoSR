#!/usr/bin/env python3
"""审计 M3SVD 四路图像数据的目录、配对关系和逐帧可解码性。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


MODALITIES = (
    "infrared_Enhance",
    "visible_Enhance",
    "infrared_noise",
    "visible_Blur",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def natural_key(value: str) -> List[object]:
    """返回自然排序键，确保 2.png 位于 10.png 之前。"""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def image_files(folder: Path) -> List[Path]:
    return sorted(
        [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES],
        key=lambda path: natural_key(path.name),
    )


@dataclass(frozen=True)
class SplitLocation:
    root: Path
    split_name: str
    path: Path

    @property
    def split_id(self) -> str:
        return f"{self.root.resolve()}::{self.split_name}"


def discover_splits(roots: Sequence[Path]) -> List[SplitLocation]:
    """发现包含任意目标模态目录的位置，不假定 split 名称。"""
    discovered: List[SplitLocation] = []
    seen: set[Path] = set()
    for raw_root in roots:
        root = raw_root.resolve()
        if not root.exists():
            raise FileNotFoundError(f"数据根目录不存在: {root}")
        candidates = [root]
        candidates.extend(path for path in root.rglob("*") if path.is_dir())
        for candidate in candidates:
            if candidate in seen:
                continue
            child_names = {path.name for path in candidate.iterdir() if path.is_dir()}
            if child_names.intersection(MODALITIES):
                relative = candidate.relative_to(root)
                split_name = str(relative) if str(relative) != "." else candidate.name
                discovered.append(SplitLocation(root=root, split_name=split_name, path=candidate))
                seen.add(candidate)
    return sorted(discovered, key=lambda item: (str(item.root), natural_key(item.split_name)))


def decode_image(path: Path) -> Dict[str, object]:
    size = path.stat().st_size
    if size == 0:
        return {"path": str(path), "ok": False, "zero_byte": True, "error": "zero-byte file"}
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return {"path": str(path), "ok": False, "zero_byte": False, "error": "cv2.imread returned None"}
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    replicated_three_channel = bool(
        channels == 3
        and np.array_equal(image[..., 0], image[..., 1])
        and np.array_equal(image[..., 1], image[..., 2])
    )
    return {
        "path": str(path),
        "ok": True,
        "zero_byte": False,
        "shape": [int(value) for value in image.shape],
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "channels": channels,
        "replicated_three_channel": replicated_three_channel,
        "dtype": str(image.dtype),
        "min": float(np.min(image)),
        "max": float(np.max(image)),
    }


def summarize_decodes(results: Iterable[Dict[str, object]]) -> Dict[str, object]:
    shapes: Counter[str] = Counter()
    channels: Counter[str] = Counter()
    dtypes: Counter[str] = Counter()
    errors: List[Dict[str, object]] = []
    decoded = 0
    zero_bytes = 0
    replicated_three_channel_files = 0
    non_replicated_three_channel_files = 0
    value_min: Optional[float] = None
    value_max: Optional[float] = None
    for result in results:
        if not result["ok"]:
            errors.append(result)
            zero_bytes += int(bool(result.get("zero_byte")))
            continue
        decoded += 1
        shape = result["shape"]
        shapes["x".join(str(value) for value in shape)] += 1
        channels[str(result["channels"])] += 1
        if int(result["channels"]) == 3:
            if bool(result["replicated_three_channel"]):
                replicated_three_channel_files += 1
            else:
                non_replicated_three_channel_files += 1
        dtypes[str(result["dtype"])] += 1
        current_min = float(result["min"])
        current_max = float(result["max"])
        value_min = current_min if value_min is None else min(value_min, current_min)
        value_max = current_max if value_max is None else max(value_max, current_max)
    return {
        "decoded": decoded,
        "decode_errors": len(errors),
        "zero_byte_files": zero_bytes,
        "replicated_three_channel_files": replicated_three_channel_files,
        "non_replicated_three_channel_files": non_replicated_three_channel_files,
        "shape_counts": dict(sorted(shapes.items())),
        "channel_counts": dict(sorted(channels.items())),
        "dtype_counts": dict(sorted(dtypes.items())),
        "value_min": value_min,
        "value_max": value_max,
        "errors": errors,
    }


def audit_split(split: SplitLocation, workers: int, train_window: int, test_window: int) -> Dict[str, object]:
    modality_roots = {name: split.path / name for name in MODALITIES}
    modality_sequences: Dict[str, set[str]] = {}
    for name, modality_root in modality_roots.items():
        modality_sequences[name] = (
            {path.name for path in modality_root.iterdir() if path.is_dir()} if modality_root.is_dir() else set()
        )

    all_sequences = set().union(*modality_sequences.values()) if modality_sequences else set()
    records: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for sequence in sorted(all_sequences, key=natural_key):
            present = {name: sequence in modality_sequences[name] for name in MODALITIES}
            files: Dict[str, List[Path]] = {}
            names: Dict[str, List[str]] = {}
            decode_summary: Dict[str, Dict[str, object]] = {}
            for name in MODALITIES:
                sequence_dir = modality_roots[name] / sequence
                modality_files = image_files(sequence_dir) if sequence_dir.is_dir() else []
                files[name] = modality_files
                names[name] = [path.name for path in modality_files]

            counts = {name: len(files[name]) for name in MODALITIES}
            count_equal = len(set(counts.values())) == 1
            filenames_equal = all(names[name] == names[MODALITIES[0]] for name in MODALITIES[1:])
            name_sets_equal = all(set(names[name]) == set(names[MODALITIES[0]]) for name in MODALITIES[1:])

            # 不使用 zip；每路独立解码，数量不一致不会被截断。
            for name in MODALITIES:
                decoded = executor.map(decode_image, files[name])
                decode_summary[name] = summarize_decodes(decoded)

            frame_count = counts[MODALITIES[0]] if count_equal else min(counts.values(), default=0)
            integrity_errors: List[str] = []
            missing_modalities = [name for name, exists in present.items() if not exists]
            if missing_modalities:
                integrity_errors.append("缺少模态目录: " + ", ".join(missing_modalities))
            if not count_equal:
                integrity_errors.append("四路帧数不一致: " + json.dumps(counts, ensure_ascii=False))
            if not name_sets_equal:
                integrity_errors.append("四路文件名集合不一致")
            elif not filenames_equal:
                integrity_errors.append("四路自然排序后未一一对应")
            for name in MODALITIES:
                summary = decode_summary[name]
                if summary["zero_byte_files"]:
                    integrity_errors.append(f"{name} 存在 {summary['zero_byte_files']} 个空文件")
                if summary["decode_errors"]:
                    integrity_errors.append(f"{name} 存在 {summary['decode_errors']} 个解码错误")

            records.append(
                {
                    "split_id": split.split_id,
                    "split": split.split_name,
                    "split_path": str(split.path.resolve()),
                    "sequence": sequence,
                    "modalities_present": present,
                    "frame_counts": counts,
                    "frame_count_equal": count_equal,
                    "filename_sets_equal": name_sets_equal,
                    "natural_order_equal": filenames_equal,
                    "clean_degraded_paired": filenames_equal and count_equal,
                    "supports_train_window": frame_count >= train_window,
                    "supports_test_window": frame_count >= test_window,
                    "decode": decode_summary,
                    "integrity_errors": integrity_errors,
                    "integrity_ok": not integrity_errors,
                }
            )
            status = "通过" if not integrity_errors else "失败"
            print(f"[{status}] {split.split_name}/{sequence}: {counts}", flush=True)

    return {
        "split_id": split.split_id,
        "name": split.split_name,
        "path": str(split.path.resolve()),
        "modality_paths": {name: str(path.resolve()) for name, path in modality_roots.items()},
        "sequence_counts": {name: len(modality_sequences[name]) for name in MODALITIES},
        "sequence_sets": {name: sorted(modality_sequences[name], key=natural_key) for name in MODALITIES},
        "records": records,
    }


def aggregate_report(splits: Sequence[Dict[str, object]], train_window: int, test_window: int) -> Dict[str, object]:
    overlap: List[Dict[str, object]] = []
    split_sequences: Dict[str, set[str]] = {}
    for split in splits:
        union = set().union(*(set(values) for values in split["sequence_sets"].values()))
        split_sequences[split["split_id"]] = union
    split_ids = list(split_sequences)
    for left_index in range(len(split_ids)):
        for right_index in range(left_index + 1, len(split_ids)):
            left = split_ids[left_index]
            right = split_ids[right_index]
            duplicated = sorted(split_sequences[left].intersection(split_sequences[right]), key=natural_key)
            overlap.append({"left": left, "right": right, "count": len(duplicated), "sequences": duplicated})

    all_records = [record for split in splits for record in split["records"]]
    modality_totals = {name: 0 for name in MODALITIES}
    decoded_totals = {name: 0 for name in MODALITIES}
    for record in all_records:
        for name in MODALITIES:
            modality_totals[name] += int(record["frame_counts"][name])
            decoded_totals[name] += int(record["decode"][name]["decoded"])
    failures = [
        {"split": record["split"], "sequence": record["sequence"], "errors": record["integrity_errors"]}
        for record in all_records
        if not record["integrity_ok"]
    ]
    return {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "modalities": list(MODALITIES),
        "train_window": train_window,
        "test_window": test_window,
        "split_count": len(splits),
        "sequence_records": len(all_records),
        "modality_frame_totals": modality_totals,
        "modality_decoded_totals": decoded_totals,
        "integrity_failure_count": len(failures),
        "integrity_failures": failures,
        "split_overlap": overlap,
        "splits": splits,
    }


def write_csv(path: Path, report: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "split",
        "split_path",
        "sequence",
        "infrared_Enhance_frames",
        "visible_Enhance_frames",
        "infrared_noise_frames",
        "visible_Blur_frames",
        "frame_count_equal",
        "filename_sets_equal",
        "natural_order_equal",
        "clean_degraded_paired",
        "supports_train_window",
        "supports_test_window",
        "ir_enhance_channels",
        "ir_noise_channels",
        "integrity_ok",
        "integrity_errors",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split in report["splits"]:
            for record in split["records"]:
                writer.writerow(
                    {
                        "split": record["split"],
                        "split_path": record["split_path"],
                        "sequence": record["sequence"],
                        **{f"{name}_frames": record["frame_counts"][name] for name in MODALITIES},
                        "frame_count_equal": record["frame_count_equal"],
                        "filename_sets_equal": record["filename_sets_equal"],
                        "natural_order_equal": record["natural_order_equal"],
                        "clean_degraded_paired": record["clean_degraded_paired"],
                        "supports_train_window": record["supports_train_window"],
                        "supports_test_window": record["supports_test_window"],
                        "ir_enhance_channels": json.dumps(
                            record["decode"]["infrared_Enhance"]["channel_counts"], ensure_ascii=False
                        ),
                        "ir_noise_channels": json.dumps(
                            record["decode"]["infrared_noise"]["channel_counts"], ensure_ascii=False
                        ),
                        "integrity_ok": record["integrity_ok"],
                        "integrity_errors": " | ".join(record["integrity_errors"]),
                    }
                )


def counter_union(report: Dict[str, object], modality: str, field: str) -> Counter[str]:
    counter: Counter[str] = Counter()
    for split in report["splits"]:
        for record in split["records"]:
            counter.update(record["decode"][modality][field])
    return counter


def write_markdown(path: Path, roots: Sequence[Path], report: Dict[str, object]) -> None:
    lines = [
        "# M3SVD 数据集审计",
        "",
        f"生成时间：`{report['generated_at']}`",
        "",
        "## 审计范围",
        "",
    ]
    for root in roots:
        lines.append(f"- `{root.resolve()}`")
    lines.extend(
        [
            "",
            "脚本不预设 split 名称，按四类模态目录自动发现。四路列表独立计数和比较，不使用 `zip(...)` 配对。",
            "",
            "## 总体结论",
            "",
            f"- 发现 split：{report['split_count']} 个",
            f"- 序列记录：{report['sequence_records']} 个",
            f"- 完整性失败：{report['integrity_failure_count']} 个",
            f"- 训练窗口：T={report['train_window']}；测试窗口：T={report['test_window']}",
            "",
            "| 模态 | 文件数 | 成功解码数 | 通道统计 | 三通道复制/非复制 | dtype 统计 | 尺寸统计 |",
            "|---|---:|---:|---|---|---|---|",
        ]
    )
    for modality in MODALITIES:
        channels = dict(counter_union(report, modality, "channel_counts"))
        dtypes = dict(counter_union(report, modality, "dtype_counts"))
        shapes = dict(counter_union(report, modality, "shape_counts"))
        replicated = sum(
            int(record["decode"][modality]["replicated_three_channel_files"])
            for split in report["splits"]
            for record in split["records"]
        )
        non_replicated = sum(
            int(record["decode"][modality]["non_replicated_three_channel_files"])
            for split in report["splits"]
            for record in split["records"]
        )
        lines.append(
            f"| {modality} | {report['modality_frame_totals'][modality]} | "
            f"{report['modality_decoded_totals'][modality]} | `{json.dumps(channels, ensure_ascii=False)}` | "
            f"{replicated}/{non_replicated} | "
            f"`{json.dumps(dtypes, ensure_ascii=False)}` | `{json.dumps(shapes, ensure_ascii=False)}` |"
        )

    lines.extend(["", "## Split 统计", ""])
    for split in report["splits"]:
        records = split["records"]
        ok_count = sum(bool(record["integrity_ok"]) for record in records)
        lines.extend(
            [
                f"### `{split['name']}`",
                "",
                f"实际路径：`{split['path']}`",
                "",
                "| 模态 | 序列数 |",
                "|---|---:|",
            ]
        )
        for modality in MODALITIES:
            lines.append(f"| {modality} | {split['sequence_counts'][modality]} |")
        lines.extend(["", f"序列完整性通过：{ok_count}/{len(records)}。", ""])

    lines.extend(["## Split 重复序列", ""])
    if report["split_overlap"]:
        lines.extend(["| 左侧 | 右侧 | 重复数 | 重复序列 |", "|---|---|---:|---|"])
        for item in report["split_overlap"]:
            names = ", ".join(item["sequences"]) if item["sequences"] else "无"
            lines.append(f"| `{item['left']}` | `{item['right']}` | {item['count']} | {names} |")
    else:
        lines.append("仅发现一个 split，无跨 split 重复项可比较。")

    lines.extend(["", "## 完整性错误", ""])
    if report["integrity_failures"]:
        for failure in report["integrity_failures"]:
            lines.append(
                f"- `{failure['split']}/{failure['sequence']}`：" + "；".join(failure["errors"])
            )
    else:
        lines.append("未发现缺失模态、帧数不等、文件名不等、空文件或解码失败。")

    lines.extend(
        [
            "",
            "## 红外通道说明",
            "",
            "本表记录磁盘图像的原始通道数。官方 dataloader 使用 OpenCV color 模式读取，实际张量通道数另由真实 dataloader 探针记录。若论文单通道红外与代码三通道输入不一致，不在审计阶段静默复制或转换通道。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True, type=Path, help="可重复指定的数据根目录")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    parser.add_argument("--csv", dest="csv_path", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--train-window", type=int, default=7)
    parser.add_argument("--test-window", type=int, default=25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    splits = discover_splits(args.root)
    if not splits:
        print("错误：未发现包含目标四类模态目录的 split。", file=sys.stderr)
        return 2
    print("发现以下 split：", flush=True)
    for split in splits:
        print(f"- {split.split_name}: {split.path.resolve()}", flush=True)
    audited = [
        audit_split(split, workers=args.workers, train_window=args.train_window, test_window=args.test_window)
        for split in splits
    ]
    report = aggregate_report(audited, train_window=args.train_window, test_window=args.test_window)
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    args.json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(args.csv_path, report)
    write_markdown(args.markdown, args.root, report)
    print(f"完整性失败数：{report['integrity_failure_count']}", flush=True)
    return 0 if report["integrity_failure_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

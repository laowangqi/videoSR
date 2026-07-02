#!/usr/bin/env python3
"""审计 M3SVD IRVSR 目标数据集。"""

from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = WORKSPACE / "reproduction/data/M3SVD_IRVSR"
HR_IR = "hr_ir"
HR_RGB = "hr_rgb"
LR_IR = "lr_ir"


def natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def read_manifest(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def list_pngs(path: Path, max_frames: int | None = None) -> list[Path]:
    frames = sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".png"], key=lambda p: natural_key(p.name))
    return frames[:max_frames] if max_frames else frames


def decode(path: Path) -> tuple[np.ndarray, tuple[int, int], str]:
    with Image.open(path) as img:
        return np.array(img), img.size, img.mode


def check_lr(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "文件不存在"
    if path.stat().st_size == 0:
        return False, "零字节文件"
    arr, size, mode = decode(path)
    if size != (160, 120):
        return False, f"尺寸错误 actual={size}, expected=(160,120)"
    if arr.dtype != np.uint8:
        return False, f"dtype 错误 actual={arr.dtype}, expected=uint8"
    if arr.ndim != 2:
        return False, f"通道错误 shape={arr.shape}, mode={mode}, expected=单通道"
    if int(arr.min()) == 0 and int(arr.max()) == 0:
        return False, "全黑帧"
    if int(arr.min()) == 255 and int(arr.max()) == 255:
        return False, "全白帧"
    return True, "ok"


def check_hr_ir(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "文件不存在"
    if path.stat().st_size == 0:
        return False, "零字节文件"
    arr, size, mode = decode(path)
    if size != (640, 480):
        return False, f"尺寸错误 actual={size}, expected=(640,480)"
    if arr.dtype != np.uint8:
        return False, f"dtype 错误 actual={arr.dtype}, expected=uint8"
    if arr.ndim == 2:
        return True, "ok"
    if arr.ndim == 3 and arr.shape[2] == 3:
        if np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]):
            return True, "ok"
        return False, "红外三通道不完全相同"
    return False, f"通道错误 shape={arr.shape}, mode={mode}"


def check_hr_rgb(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "文件不存在"
    if path.stat().st_size == 0:
        return False, "零字节文件"
    arr, size, mode = decode(path)
    if size != (640, 480):
        return False, f"尺寸错误 actual={size}, expected=(640,480)"
    if arr.dtype != np.uint8:
        return False, f"dtype 错误 actual={arr.dtype}, expected=uint8"
    if arr.ndim != 3 or arr.shape[2] != 3:
        return False, f"RGB 通道错误 shape={arr.shape}, mode={mode}"
    return True, "ok"


def audit_sequence_task(task: tuple[str, str, str, int | None]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root_text, split, sequence, max_frames = task
    root = Path(root_text)
    errors: list[dict[str, Any]] = []
    split_root = root / "x4/BI" / split
    lr_dir = split_root / LR_IR / sequence
    hr_ir_dir = split_root / HR_IR / sequence
    hr_rgb_dir = split_root / HR_RGB / sequence
    row = {
        "split": split,
        "sequence": sequence,
        "lr_count": 0,
        "hr_ir_count": 0,
        "hr_rgb_count": 0,
        "status": "ok",
        "error_count": 0,
        "hr_ir_is_symlink": hr_ir_dir.is_symlink(),
        "hr_rgb_is_symlink": hr_rgb_dir.is_symlink(),
    }
    for modality, path in ((LR_IR, lr_dir), (HR_IR, hr_ir_dir), (HR_RGB, hr_rgb_dir)):
        if path.is_symlink() and not path.exists():
            errors.append({"split": split, "sequence": sequence, "frame": "", "modality": modality, "expected": "valid path", "actual": str(path), "error_type": "broken_symlink"})
        if not path.exists() or not path.is_dir():
            errors.append({"split": split, "sequence": sequence, "frame": "", "modality": modality, "expected": "directory", "actual": str(path), "error_type": "missing_directory"})
    if errors:
        row["status"] = "failed"
        row["error_count"] = len(errors)
        return row, errors

    lr_frames = list_pngs(lr_dir, max_frames)
    hr_ir_frames = list_pngs(hr_ir_dir, max_frames)
    hr_rgb_frames = list_pngs(hr_rgb_dir, max_frames)
    lr_names = [p.name for p in lr_frames]
    hr_ir_names = [p.name for p in hr_ir_frames]
    hr_rgb_names = [p.name for p in hr_rgb_frames]
    row["lr_count"] = len(lr_frames)
    row["hr_ir_count"] = len(hr_ir_frames)
    row["hr_rgb_count"] = len(hr_rgb_frames)
    if lr_names != hr_ir_names or lr_names != hr_rgb_names:
        errors.append({
            "split": split,
            "sequence": sequence,
            "frame": "",
            "modality": "all",
            "expected": "三路文件名集合一致",
            "actual": f"lr={len(lr_names)}, hr_ir={len(hr_ir_names)}, hr_rgb={len(hr_rgb_names)}",
            "error_type": "filename_mismatch",
        })
    for frame_name in sorted(set(lr_names) & set(hr_ir_names) & set(hr_rgb_names), key=natural_key):
        checks = (
            (LR_IR, lr_dir / frame_name, check_lr),
            (HR_IR, hr_ir_dir / frame_name, check_hr_ir),
            (HR_RGB, hr_rgb_dir / frame_name, check_hr_rgb),
        )
        for modality, path, checker in checks:
            try:
                ok, message = checker(path)
            except Exception as exc:  # noqa: BLE001
                ok, message = False, repr(exc)
            if not ok:
                errors.append({
                    "split": split,
                    "sequence": sequence,
                    "frame": frame_name,
                    "modality": modality,
                    "expected": "IRVSR 数据规格",
                    "actual": message,
                    "error_type": "decode_or_spec_error",
                })
    row["error_count"] = len(errors)
    row["status"] = "failed" if errors else "ok"
    return row, errors


def audit_split(root: Path, split: str, manifest: Path, max_sequences: int | None, max_frames: int | None, workers: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sequences = read_manifest(manifest)
    if max_sequences:
        sequences = sequences[:max_sequences]
    tasks = [(str(root), split, sequence, max_frames) for sequence in sequences]
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if workers <= 1:
        iterator = map(audit_sequence_task, tasks)
    else:
        executor = ProcessPoolExecutor(max_workers=workers)
        iterator = executor.map(audit_sequence_task, tasks, chunksize=4)
    try:
        for row, seq_errors in iterator:
            rows.append(row)
            errors.extend(seq_errors)
    finally:
        if workers > 1:
            executor.shutdown()
    rows.sort(key=lambda r: natural_key(r["sequence"]))
    return rows, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="审计 M3SVD IRVSR 目标数据集")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--split", choices=("train", "val", "test"), action="append")
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--json", type=Path, default=WORKSPACE / "reproduction/metrics/irvsr_data_audit.json")
    parser.add_argument("--csv", type=Path, default=WORKSPACE / "reproduction/metrics/irvsr_data_audit.csv")
    parser.add_argument("--markdown", type=Path, default=WORKSPACE / "reproduction/03_irvsr_dataset_audit.md")
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = args.root.resolve()
    manifest_dir = args.manifest_dir.resolve() if args.manifest_dir else root / "manifests"
    splits = args.split or ["train", "val", "test"]
    all_rows: list[dict[str, Any]] = []
    all_errors: list[dict[str, Any]] = []
    for split in splits:
        rows, errors = audit_split(root, split, manifest_dir / f"{split}.txt", args.max_sequences, args.max_frames, args.workers)
        all_rows.extend(rows)
        all_errors.extend(errors)

    split_sets = {split: set(read_manifest(manifest_dir / f"{split}.txt")) for split in ("train", "val", "test") if (manifest_dir / f"{split}.txt").exists()}
    overlap = {
        "train_val": sorted(split_sets.get("train", set()) & split_sets.get("val", set()), key=natural_key),
        "train_test": sorted(split_sets.get("train", set()) & split_sets.get("test", set()), key=natural_key),
        "val_test": sorted(split_sets.get("val", set()) & split_sets.get("test", set()), key=natural_key),
    }
    for key, values in overlap.items():
        if values:
            all_errors.append({"split": key, "sequence": ",".join(values), "frame": "", "modality": "manifest", "expected": "无重叠", "actual": str(values), "error_type": "split_overlap"})

    payload = {
        "root": str(root),
        "manifest_dir": str(manifest_dir),
        "splits": splits,
        "max_sequences": args.max_sequences,
        "max_frames": args.max_frames,
        "workers": args.workers,
        "status": "failed" if all_errors else "ok",
        "sequence_records": all_rows,
        "overlap": overlap,
        "error_count": len(all_errors),
        "errors": all_errors[:500],
    }
    write_json(args.json, payload)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "sequence", "lr_count", "hr_ir_count", "hr_rgb_count", "status", "error_count", "hr_ir_is_symlink", "hr_rgb_is_symlink"])
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    report = [
        "# M3SVD IRVSR 目标数据集审计",
        "",
        f"- 数据根目录：`{root}`",
        f"- 审计 split：{', '.join(splits)}",
        f"- 审计状态：`{payload['status']}`",
        f"- 序列记录数：{len(all_rows)}",
        f"- 错误数：{len(all_errors)}",
        f"- JSON：`{args.json}`",
        f"- CSV：`{args.csv}`",
        "",
        "| split | 序列数 | LR IR 帧数 | HR IR 帧数 | HR RGB 帧数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in splits:
        rows = [r for r in all_rows if r["split"] == split]
        report.append(f"| {split} | {len(rows)} | {sum(r['lr_count'] for r in rows)} | {sum(r['hr_ir_count'] for r in rows)} | {sum(r['hr_rgb_count'] for r in rows)} |")
    report.extend(["", "## 判定", "", "目标数据集审计通过。" if not all_errors else "目标数据集审计失败，详见 JSON/CSV。"])
    write_text(args.markdown, "\n".join(report) + "\n")
    if all_errors:
        raise SystemExit("目标数据集审计失败。")


if __name__ == "__main__":
    main()

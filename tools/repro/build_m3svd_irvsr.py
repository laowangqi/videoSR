#!/usr/bin/env python3
"""构建 M3SVD RGB 引导红外视频超分辨率数据集。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import PIL


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_ROOT = WORKSPACE / "reproduction/data/M3SVD/train_no_test_overlap"
DEFAULT_TEST_ROOT = WORKSPACE / "reproduction/data/M3SVD/test"
DEFAULT_OUTPUT_ROOT = WORKSPACE / "reproduction/data/M3SVD_IRVSR"
DEFAULT_SMOKE_ROOT = WORKSPACE / "reproduction/data/M3SVD_IRVSR_smoke"
METRICS_DIR = WORKSPACE / "reproduction/metrics"

HR_IR = "infrared_Enhance"
HR_RGB = "visible_Enhance"
FORBIDDEN_MODALITIES = ("infrared_noise", "visible_Blur")


def natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_manifest(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_text(path: Path, text: str) -> None:
    ensure_parent(path)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def list_sequence_dirs(root: Path, modality: str) -> tuple[list[str], list[str]]:
    mod_root = root / modality
    errors: list[str] = []
    if not mod_root.exists():
        return [], [f"缺少模态目录: {mod_root}"]
    if not mod_root.is_dir():
        return [], [f"模态路径不是目录: {mod_root}"]
    names: list[str] = []
    for item in mod_root.iterdir():
        if item.is_symlink() and not item.exists():
            errors.append(f"失效符号链接: {item}")
            continue
        if item.is_dir():
            names.append(item.name)
    return sorted(names, key=natural_key), errors


def list_pngs(seq_dir: Path) -> list[Path]:
    return sorted([p for p in seq_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"], key=lambda p: natural_key(p.name))


def decode_image(path: Path) -> tuple[np.ndarray, str, tuple[int, int]]:
    with Image.open(path) as img:
        arr = np.array(img)
        mode = img.mode
        size = img.size
    return arr, mode, size


def check_ir_array(arr: np.ndarray) -> tuple[bool, str, int]:
    if arr.dtype != np.uint8:
        return False, f"dtype={arr.dtype}, 期望 uint8", 0
    if arr.ndim == 2:
        return True, "ok", 1
    if arr.ndim == 3 and arr.shape[2] == 3:
        if not np.array_equal(arr[..., 0], arr[..., 1]) or not np.array_equal(arr[..., 1], arr[..., 2]):
            return False, "红外 PNG 为 3 通道但三个通道不完全相同", 3
        return True, "ok", 3
    return False, f"红外通道异常 shape={arr.shape}", arr.shape[2] if arr.ndim == 3 else 0


def check_rgb_array(arr: np.ndarray) -> tuple[bool, str]:
    if arr.dtype != np.uint8:
        return False, f"dtype={arr.dtype}, 期望 uint8"
    if arr.ndim != 3 or arr.shape[2] != 3:
        return False, f"RGB 通道异常 shape={arr.shape}"
    return True, "ok"


def audit_sequence(args: tuple[str, str, str]) -> dict[str, Any]:
    split, root_text, sequence = args
    root = Path(root_text)
    ir_dir = root / HR_IR / sequence
    rgb_dir = root / HR_RGB / sequence
    record: dict[str, Any] = {
        "split": split,
        "sequence": sequence,
        "ir_dir": str(ir_dir),
        "rgb_dir": str(rgb_dir),
        "frame_count": 0,
        "status": "ok",
        "errors": [],
        "ir_channel_counts": {},
        "rgb_channel_counts": {},
    }
    errors: list[dict[str, Any]] = []

    for modality, seq_dir in ((HR_IR, ir_dir), (HR_RGB, rgb_dir)):
        if seq_dir.is_symlink() and not seq_dir.exists():
            errors.append({"modality": modality, "error_type": "broken_symlink", "path": str(seq_dir)})
        if not seq_dir.exists() or not seq_dir.is_dir():
            errors.append({"modality": modality, "error_type": "missing_sequence_dir", "path": str(seq_dir)})
    if errors:
        record["status"] = "failed"
        record["errors"] = errors
        return record

    ir_frames = list_pngs(ir_dir)
    rgb_frames = list_pngs(rgb_dir)
    ir_names = [p.name for p in ir_frames]
    rgb_names = [p.name for p in rgb_frames]
    if not ir_frames:
        errors.append({"modality": HR_IR, "error_type": "empty_sequence", "path": str(ir_dir)})
    if not rgb_frames:
        errors.append({"modality": HR_RGB, "error_type": "empty_sequence", "path": str(rgb_dir)})
    if ir_names != rgb_names:
        errors.append({
            "modality": "pair",
            "error_type": "filename_mismatch",
            "ir_count": len(ir_names),
            "rgb_count": len(rgb_names),
        })

    for frame_name in sorted(set(ir_names) & set(rgb_names), key=natural_key):
        ir_path = ir_dir / frame_name
        rgb_path = rgb_dir / frame_name
        for modality, path in ((HR_IR, ir_path), (HR_RGB, rgb_path)):
            if path.stat().st_size == 0:
                errors.append({"modality": modality, "frame": frame_name, "error_type": "zero_byte", "path": str(path)})
                continue
            try:
                arr, mode, size = decode_image(path)
            except Exception as exc:  # noqa: BLE001
                errors.append({
                    "modality": modality,
                    "frame": frame_name,
                    "error_type": "decode_error",
                    "path": str(path),
                    "message": repr(exc),
                })
                continue
            if size != (640, 480):
                errors.append({
                    "modality": modality,
                    "frame": frame_name,
                    "error_type": "size_error",
                    "expected": "640x480",
                    "actual": f"{size[0]}x{size[1]}",
                })
            if modality == HR_IR:
                ok, message, channels = check_ir_array(arr)
                record["ir_channel_counts"][str(channels)] = record["ir_channel_counts"].get(str(channels), 0) + 1
                if not ok:
                    errors.append({
                        "modality": modality,
                        "frame": frame_name,
                        "error_type": "ir_channel_or_dtype_error",
                        "actual": message,
                        "mode": mode,
                    })
            else:
                ok, message = check_rgb_array(arr)
                channels = arr.shape[2] if arr.ndim == 3 else 0
                record["rgb_channel_counts"][str(channels)] = record["rgb_channel_counts"].get(str(channels), 0) + 1
                if not ok:
                    errors.append({
                        "modality": modality,
                        "frame": frame_name,
                        "error_type": "rgb_channel_or_dtype_error",
                        "actual": message,
                        "mode": mode,
                    })

    record["frame_count"] = len(ir_frames)
    if errors:
        record["status"] = "failed"
    record["errors"] = errors[:200]
    record["error_count"] = len(errors)
    return record


def inventory_report(train_root: Path, test_root: Path, output_path: Path) -> dict[str, Any]:
    rows = []
    for split, root in (("train_source", train_root), ("test_source", test_root)):
        for modality in (HR_IR, HR_RGB):
            seqs, errors = list_sequence_dirs(root, modality)
            frame_count = 0
            for seq in seqs:
                frame_count += len(list_pngs(root / modality / seq))
            rows.append({
                "split": split,
                "root": str(root.resolve()),
                "modality": modality,
                "exists": (root / modality).exists(),
                "is_symlink_root": (root / modality).is_symlink(),
                "sequence_count": len(seqs),
                "frame_count": frame_count,
                "errors": errors,
            })
    payload = {
        "workspace": str(WORKSPACE),
        "train_root": str(train_root.resolve()),
        "test_root": str(test_root.resolve()),
        "forbidden_modalities_not_used": list(FORBIDDEN_MODALITIES),
        "rows": rows,
        "disk_usage_note": "磁盘占用使用外部命令 du/df 记录；本清单不复制原始数据。",
    }
    lines = [
        "# M3SVD IRVSR 数据源清单",
        "",
        f"- 当前工作目录：`{WORKSPACE}`",
        f"- 训练源：`{train_root.resolve()}`",
        f"- 测试源：`{test_root.resolve()}`",
        f"- 本阶段使用模态：`{HR_IR}`、`{HR_RGB}`",
        f"- 本阶段禁用模态：`{FORBIDDEN_MODALITIES[0]}`、`{FORBIDDEN_MODALITIES[1]}`",
        "",
        "| split | modality | exists | sequence_count | frame_count | modality_dir_is_symlink |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['modality']} | {row['exists']} | "
            f"{row['sequence_count']} | {row['frame_count']} | {row['is_symlink_root']} |"
        )
    write_text(output_path, "\n".join(lines) + "\n")
    return payload


def run_source_audit(args: argparse.Namespace) -> None:
    train_root = args.train_root.resolve()
    test_root = args.test_root.resolve()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    inventory_payload = inventory_report(train_root, test_root, WORKSPACE / "reproduction/00_irvsr_dataset_inventory.md")

    all_records: list[dict[str, Any]] = []
    all_errors: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "train_root": str(train_root),
        "test_root": str(test_root),
        "modalities_used": [HR_IR, HR_RGB],
        "modalities_forbidden": list(FORBIDDEN_MODALITIES),
        "inventory": inventory_payload,
        "splits": {},
        "overlap": {},
        "status": "ok",
    }

    split_roots = {"train_no_test_overlap": train_root, "test": test_root}
    split_sequences: dict[str, list[str]] = {}
    for split, root in split_roots.items():
        ir_seqs, ir_errors = list_sequence_dirs(root, HR_IR)
        rgb_seqs, rgb_errors = list_sequence_dirs(root, HR_RGB)
        if ir_errors or rgb_errors:
            all_errors.extend({"split": split, "error": e} for e in ir_errors + rgb_errors)
        if ir_seqs != rgb_seqs:
            all_errors.append({
                "split": split,
                "error_type": "sequence_set_mismatch",
                "ir_only": sorted(set(ir_seqs) - set(rgb_seqs), key=natural_key),
                "rgb_only": sorted(set(rgb_seqs) - set(ir_seqs), key=natural_key),
            })
        sequences = sorted(set(ir_seqs) & set(rgb_seqs), key=natural_key)
        split_sequences[split] = sequences
        summary["splits"][split] = {
            "root": str(root),
            "sequence_count": len(sequences),
            "sequences": sequences,
        }

    overlap = sorted(set(split_sequences.get("train_no_test_overlap", [])) & set(split_sequences.get("test", [])), key=natural_key)
    summary["overlap"] = {"train_test_overlap_count": len(overlap), "sequences": overlap, "contains_0112_1705": "0112_1705" in overlap}
    if overlap:
        all_errors.append({"error_type": "train_test_overlap", "sequences": overlap})

    tasks = []
    for split, root in split_roots.items():
        for sequence in split_sequences.get(split, []):
            tasks.append((split, str(root), sequence))

    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(audit_sequence, task) for task in tasks]
        for future in as_completed(futures):
            record = future.result()
            all_records.append(record)
            for error in record.get("errors", []):
                all_errors.append({"split": record["split"], "sequence": record["sequence"], **error})

    all_records.sort(key=lambda r: (r["split"], natural_key(r["sequence"])))
    elapsed = time.time() - started
    summary["elapsed_seconds"] = elapsed
    summary["record_count"] = len(all_records)
    summary["error_count"] = len(all_errors)
    summary["status"] = "failed" if all_errors else "ok"
    summary["records"] = all_records
    summary["errors"] = all_errors[:500]

    json_path = METRICS_DIR / "irvsr_source_audit.json"
    csv_path = METRICS_DIR / "irvsr_source_audit.csv"
    write_json(json_path, summary)
    ensure_parent(csv_path)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "sequence", "frame_count", "status", "error_count", "ir_channel_counts", "rgb_channel_counts"])
        writer.writeheader()
        for record in all_records:
            writer.writerow({
                "split": record["split"],
                "sequence": record["sequence"],
                "frame_count": record["frame_count"],
                "status": record["status"],
                "error_count": record.get("error_count", 0),
                "ir_channel_counts": json.dumps(record["ir_channel_counts"], ensure_ascii=False),
                "rgb_channel_counts": json.dumps(record["rgb_channel_counts"], ensure_ascii=False),
            })

    total_train_frames = sum(r["frame_count"] for r in all_records if r["split"] == "train_no_test_overlap")
    total_test_frames = sum(r["frame_count"] for r in all_records if r["split"] == "test")
    report = [
        "# M3SVD IRVSR 源数据完整性审计",
        "",
        f"- 审计状态：`{summary['status']}`",
        f"- 训练源：`{train_root}`",
        f"- 测试源：`{test_root}`",
        f"- 使用模态：`{HR_IR}`、`{HR_RGB}`",
        f"- 未使用模态：`{FORBIDDEN_MODALITIES[0]}`、`{FORBIDDEN_MODALITIES[1]}`",
        f"- 训练序列数：{len(split_sequences.get('train_no_test_overlap', []))}",
        f"- 测试序列数：{len(split_sequences.get('test', []))}",
        f"- 训练帧数：{total_train_frames}",
        f"- 测试帧数：{total_test_frames}",
        f"- train/test 重叠序列数：{len(overlap)}",
        f"- `0112_1705` 是否仍在重叠中：{summary['overlap']['contains_0112_1705']}",
        f"- 错误数：{len(all_errors)}",
        f"- 机器可读 JSON：`{json_path}`",
        f"- CSV：`{csv_path}`",
        "",
        "## 判定",
        "",
        "源数据审计通过，可以固定 manifest。" if not all_errors else "源数据审计失败，必须停止后续构建。",
    ]
    write_text(WORKSPACE / "reproduction/01_irvsr_source_audit.md", "\n".join(report) + "\n")
    if all_errors:
        raise SystemExit("源数据审计失败，已停止。")


def manifest_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode("utf-8"))
        h.update(b"\n")
        h.update(path.read_bytes())
        h.update(b"\n")
    return h.hexdigest()


def run_manifest(args: argparse.Namespace) -> None:
    output_root = args.output_root.resolve()
    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    train_path = manifest_dir / "train.txt"
    val_path = manifest_dir / "val.txt"
    test_path = manifest_dir / "test.txt"
    info_path = manifest_dir / "split_info.json"

    existing = all(path.exists() for path in (train_path, val_path, test_path, info_path))
    if existing and not args.overwrite:
        train_sequences = read_manifest(train_path)
        val_sequences = read_manifest(val_path)
        test_sequences = read_manifest(test_path)
        mode = "读取已有 manifest"
    else:
        train_root = args.train_root.resolve()
        test_root = args.test_root.resolve()
        train_sequences, train_errors = list_sequence_dirs(train_root, HR_IR)
        rgb_train_sequences, rgb_train_errors = list_sequence_dirs(train_root, HR_RGB)
        test_sequences, test_errors = list_sequence_dirs(test_root, HR_IR)
        rgb_test_sequences, rgb_test_errors = list_sequence_dirs(test_root, HR_RGB)
        errors = train_errors + rgb_train_errors + test_errors + rgb_test_errors
        if train_sequences != rgb_train_sequences:
            errors.append("训练源 IR/RGB 序列集合不一致")
        if test_sequences != rgb_test_sequences:
            errors.append("测试源 IR/RGB 序列集合不一致")
        overlap = sorted(set(train_sequences) & set(test_sequences), key=natural_key)
        if overlap:
            errors.append(f"训练源与测试源存在重叠: {overlap}")
        if errors:
            raise SystemExit("manifest 生成前验证失败: " + "; ".join(errors))

        pool = list(train_sequences)
        rng = random.Random(args.seed)
        rng.shuffle(pool)
        if len(pool) == 189:
            train_count = 170
        else:
            train_count = max(1, int(round(len(pool) * 0.9)))
        train_sequences = sorted(pool[:train_count], key=natural_key)
        val_sequences = sorted(pool[train_count:], key=natural_key)
        test_sequences = sorted(test_sequences, key=natural_key)
        write_text(train_path, "\n".join(train_sequences) + "\n")
        write_text(val_path, "\n".join(val_sequences) + "\n")
        write_text(test_path, "\n".join(test_sequences) + "\n")
        mode = "新建 manifest"

    overlap_detected = {
        "train_val": sorted(set(train_sequences) & set(val_sequences), key=natural_key),
        "train_test": sorted(set(train_sequences) & set(test_sequences), key=natural_key),
        "val_test": sorted(set(val_sequences) & set(test_sequences), key=natural_key),
    }
    hash_value = manifest_hash([train_path, val_path, test_path])
    info = {
        "seed": args.seed,
        "mode": mode,
        "source_train_root": str(args.train_root.resolve()),
        "source_test_root": str(args.test_root.resolve()),
        "train_count": len(train_sequences),
        "val_count": len(val_sequences),
        "test_count": len(test_sequences),
        "train_sequences": train_sequences,
        "val_sequences": val_sequences,
        "test_sequences": test_sequences,
        "overlap_detected": overlap_detected,
        "manifest_hash": hash_value,
        "manifest_files": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "split_info": str(info_path),
        },
    }
    write_json(info_path, info)
    if any(overlap_detected.values()):
        raise SystemExit("manifest 存在 split 重叠，已停止。")


def valid_existing_lr(path: Path, size: tuple[int, int]) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        arr, _mode, image_size = decode_image(path)
    except Exception:  # noqa: BLE001
        return False
    return image_size == size and arr.dtype == np.uint8 and arr.ndim == 2


def ensure_sequence_link(link_path: Path, target: Path, overwrite: bool, dry_run: bool) -> str:
    if dry_run:
        return "dry_run"
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        if link_path.is_symlink() and link_path.resolve() == target.resolve():
            return "exists"
        if not overwrite:
            raise RuntimeError(f"已有路径不是目标符号链接: {link_path}")
        if link_path.is_dir() and not link_path.is_symlink():
            raise RuntimeError(f"拒绝覆盖真实目录: {link_path}")
        link_path.unlink()
    os.symlink(target.resolve(), link_path)
    return "created"


def downsample_ir_frame(src: Path, dst: Path, scale: int, overwrite: bool, dry_run: bool) -> str:
    output_size = (640 // scale, 480 // scale)
    if dst.exists() and not overwrite and valid_existing_lr(dst, output_size):
        return "skipped"
    arr, _mode, size = decode_image(src)
    if size != (640, 480):
        raise RuntimeError(f"源红外尺寸异常: {src} actual={size}")
    ok, message, _channels = check_ir_array(arr)
    if not ok:
        raise RuntimeError(f"源红外通道异常: {src} {message}")
    gray = arr if arr.ndim == 2 else arr[..., 0]
    if dry_run:
        return "dry_run"
    dst.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(gray, mode="L")
    lr = image.resize(output_size, resample=Image.Resampling.BICUBIC)
    lr.save(dst)
    return "generated"


def downsample_task(task: tuple[str, str, int, bool, bool]) -> tuple[str, str | None]:
    src_text, dst_text, scale, overwrite, dry_run = task
    try:
        status = downsample_ir_frame(Path(src_text), Path(dst_text), scale, overwrite, dry_run)
        return status, None
    except Exception as exc:  # noqa: BLE001
        return "failed", f"{src_text} -> {dst_text}: {repr(exc)}"


def run_build(args: argparse.Namespace) -> None:
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    manifest = read_manifest(args.manifest.resolve())
    sequences = manifest[: args.max_sequences] if args.max_sequences else manifest
    split_root = output_root / f"x{args.scale}" / args.mode / args.split
    stats = {
        "split": args.split,
        "source_root": str(source_root),
        "output_root": str(output_root),
        "scale": args.scale,
        "mode": args.mode,
        "manifest": str(args.manifest.resolve()),
        "sequence_count": len(sequences),
        "max_frames": args.max_frames,
        "generated_count": 0,
        "skipped_count": 0,
        "dry_run_count": 0,
        "link_created_count": 0,
        "link_exists_count": 0,
        "failure_count": 0,
        "failures": [],
        "workers": args.workers,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    started = time.time()
    frame_tasks: list[tuple[str, str, int, bool, bool]] = []
    for sequence in sequences:
        try:
            ir_dir = source_root / HR_IR / sequence
            rgb_dir = source_root / HR_RGB / sequence
            link_status = ensure_sequence_link(split_root / "hr_ir" / sequence, ir_dir, args.overwrite, args.dry_run)
            stats[f"hr_ir_link_{link_status}_count"] = stats.get(f"hr_ir_link_{link_status}_count", 0) + 1
            link_status = ensure_sequence_link(split_root / "hr_rgb" / sequence, rgb_dir, args.overwrite, args.dry_run)
            stats[f"hr_rgb_link_{link_status}_count"] = stats.get(f"hr_rgb_link_{link_status}_count", 0) + 1
            frames = list_pngs(ir_dir)
            if args.max_frames:
                frames = frames[: args.max_frames]
            for frame in frames:
                frame_tasks.append((str(frame), str(split_root / "lr_ir" / sequence / frame.name), args.scale, args.overwrite, args.dry_run))
        except Exception as exc:  # noqa: BLE001
            stats["failure_count"] += 1
            stats["failures"].append({"sequence": sequence, "message": repr(exc)})
    if frame_tasks:
        if args.workers <= 1:
            iterator = map(downsample_task, frame_tasks)
        else:
            executor = ProcessPoolExecutor(max_workers=args.workers)
            iterator = executor.map(downsample_task, frame_tasks, chunksize=64)
        try:
            for status, message in iterator:
                if status == "generated":
                    stats["generated_count"] += 1
                elif status == "skipped":
                    stats["skipped_count"] += 1
                elif status == "dry_run":
                    stats["dry_run_count"] += 1
                elif status == "failed":
                    stats["failure_count"] += 1
                    stats["failures"].append({"message": message})
        finally:
            if args.workers > 1:
                executor.shutdown()
    stats["elapsed_seconds"] = time.time() - started
    stats["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    metadata_dir = output_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    write_json(metadata_dir / f"build_{args.split}.json", stats)
    config = {
        "library": "Pillow",
        "library_version": PIL.__version__,
        "resize_method": "Image.Resampling.BICUBIC",
        "input_size": [640, 480],
        "output_size": [640 // args.scale, 480 // args.scale],
        "scale": args.scale,
        "mode": args.mode,
        "channel_conversion": "infrared_Enhance RGB-replicated or L -> first channel L",
        "dtype": "uint8",
        "forbidden_degradations": ["infrared_noise", "visible_Blur", "blur", "noise", "stripe"],
    }
    write_json(metadata_dir / "generation_config.json", config)
    if stats["failure_count"]:
        raise SystemExit(f"{args.split} 构建存在失败: {stats['failure_count']}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建 M3SVD IRVSR 数据集")
    subparsers = parser.add_subparsers(dest="command", required=True)

    source = subparsers.add_parser("source-audit", help="审计源数据")
    source.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    source.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    source.add_argument("--workers", type=int, default=8)
    source.set_defaults(func=run_source_audit)

    manifest = subparsers.add_parser("manifest", help="固定 train/val/test manifest")
    manifest.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    manifest.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    manifest.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    manifest.add_argument("--seed", type=int, default=3047)
    manifest.add_argument("--overwrite", action="store_true")
    manifest.set_defaults(func=run_manifest)

    build = subparsers.add_parser("build", help="生成 LR IR 并链接 HR")
    build.add_argument("--source-root", type=Path, required=True)
    build.add_argument("--output-root", type=Path, required=True)
    build.add_argument("--scale", type=int, default=4)
    build.add_argument("--mode", choices=("BI",), default="BI")
    build.add_argument("--split", choices=("train", "val", "test"), required=True)
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--overwrite", action="store_true")
    build.add_argument("--dry-run", action="store_true")
    build.add_argument("--max-sequences", type=int)
    build.add_argument("--max-frames", type=int)
    build.add_argument("--workers", type=int, default=8)
    build.add_argument("--link-mode", choices=("symlink", "path-map"), default="symlink")
    build.set_defaults(func=run_build)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if getattr(args, "link_mode", "symlink") != "symlink":
        raise SystemExit("当前实现仅启用符号链接模式；未复制 HR 数据。")
    args.func(args)


if __name__ == "__main__":
    main()

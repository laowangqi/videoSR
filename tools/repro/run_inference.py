#!/usr/bin/env python3
"""使用本地 VideoFusion checkpoint 进行可审计的窗口化推理。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from natsort import natsorted


WORKSPACE = Path(__file__).resolve().parents[2]
SOURCE_ROOT = WORKSPACE / "VideoFusion-main"
sys.path.insert(0, str(SOURCE_ROOT))

from basicsr.archs.videofusion_Trans_arch import VideoFusion_Trans  # noqa: E402


MODALITIES = ("infrared_noise", "visible_Blur", "infrared_Enhance", "visible_Enhance")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(WORKSPACE / "options/repro/test_paper_faithful.yml"))
    parser.add_argument("--checkpoint", default=str(SOURCE_ROOT / "experiments/VideoFusion/net_g_latest.pth"))
    parser.add_argument("--data-root", default=str(WORKSPACE / "reproduction/data/M3SVD/test"))
    parser.add_argument("--output-root", default=str(WORKSPACE / "reproduction/results/inference"))
    parser.add_argument("--sequence")
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--limit-frames", type=int)
    parser.add_argument("--window", type=int, default=25)
    parser.add_argument("--ir-input-modality", choices=("infrared_noise", "infrared_Enhance"), default="infrared_noise")
    parser.add_argument("--vi-input-modality", choices=("visible_Blur", "visible_Enhance"), default="visible_Blur")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    net_opt = dict(config["network_g"])
    net_opt.pop("type", None)
    model = VideoFusion_Trans(**net_opt)
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    container_keys = list(raw.keys()) if isinstance(raw, dict) else []
    if isinstance(raw, dict) and "params_ema" in raw:
        state, selected = raw["params_ema"], "params_ema"
    elif isinstance(raw, dict) and "params" in raw:
        state, selected = raw["params"], "params"
    else:
        state, selected = raw, "raw_state_dict"
    state = {k.removeprefix("module."): v for k, v in state.items()}
    incompatible = model.load_state_dict(state, strict=False)
    strict_ok = not incompatible.missing_keys and not incompatible.unexpected_keys
    if not strict_ok:
        raise RuntimeError(
            f"strict checkpoint load failed: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), {
        "container_keys": container_keys,
        "selected_key": selected,
        "strict_load_ok": True,
        "missing_keys": [],
        "unexpected_keys": [],
    }


def list_sequences(root: Path, requested: str | None, max_sequences: int | None) -> list[str]:
    sets = []
    for modality in MODALITIES:
        folder = root / modality
        sets.append({p.name for p in folder.iterdir() if p.is_dir()})
    if not sets or any(s != sets[0] for s in sets[1:]):
        raise RuntimeError("four modality sequence sets are not identical")
    names = natsorted(sets[0])
    if requested:
        if requested not in sets[0]:
            raise FileNotFoundError(f"sequence not found: {requested}")
        names = [requested]
    if max_sequences is not None:
        names = names[:max_sequences]
    return names


def frame_paths(root: Path, sequence: str) -> dict[str, list[Path]]:
    paths = {}
    names = None
    for modality in MODALITIES:
        items = [p for p in (root / modality / sequence).iterdir() if p.is_file()]
        items = [Path(p) for p in natsorted([str(p) for p in items])]
        current = [p.name for p in items]
        if names is None:
            names = current
        elif current != names:
            raise RuntimeError(f"filename mismatch in sequence {sequence}, modality {modality}")
        paths[modality] = items
    return paths


def read_rgb(paths: list[Path]) -> tuple[torch.Tensor, tuple[int, int]]:
    frames = []
    size = None
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"failed to decode image: {path}")
        if size is None:
            size = bgr.shape[:2]
        elif bgr.shape[:2] != size:
            raise RuntimeError(f"image size mismatch: {path}")
        frames.append(torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0)
    assert size is not None
    return torch.stack(frames, dim=0), size


def windows(total: int, window: int) -> list[tuple[int, int]]:
    if window < 2:
        raise ValueError("BiCAM requires window >= 2")
    if total < window:
        return [(0, total)]
    starts = list(range(0, total - window + 1, window))
    if starts[-1] + window < total:
        starts.append(total - window)
    return [(start, min(start + window, total)) for start in starts]


def save_rgb_tensor(tensor: torch.Tensor, path: Path) -> tuple[float, float, bool, bytes]:
    finite = bool(torch.isfinite(tensor).all().item())
    if not finite:
        raise FloatingPointError(f"non-finite output for {path}")
    minimum, maximum = float(tensor.min().item()), float(tensor.max().item())
    rgb = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"failed to write image: {path}")
    return minimum, maximum, finite, bgr.tobytes()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    torch.manual_seed(3047)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(3047)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    data_root, output_root = Path(args.data_root), Path(args.output_root)
    model, checkpoint_info = load_model(Path(args.config), Path(args.checkpoint), device)
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sequence_reports = []
    report = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_info": checkpoint_info,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "deterministic_mode": True,
        "ir_input_modality": args.ir_input_modality,
        "vi_input_modality": args.vi_input_modality,
        "streaming_window_io": True,
        "sequences": sequence_reports,
    }
    for sequence in list_sequences(data_root, args.sequence, args.max_sequences):
        paths = frame_paths(data_root, sequence)
        if args.limit_frames is not None:
            paths = {k: v[: args.limit_frames] for k, v in paths.items()}
        total = len(paths["infrared_noise"])
        if total < 2:
            raise RuntimeError(f"sequence {sequence} has fewer than two frames")
        first = cv2.imread(str(paths[args.ir_input_modality][0]), cv2.IMREAD_COLOR)
        first_vi = cv2.imread(str(paths[args.vi_input_modality][0]), cv2.IMREAD_COLOR)
        if first is None or first_vi is None:
            raise RuntimeError(f"failed to decode first frame in {sequence}")
        height, width = first.shape[:2]
        if first_vi.shape[:2] != (height, width):
            raise RuntimeError(f"IR/VI size mismatch in {sequence}")
        seq_root = output_root / sequence
        expected_names = [p.name for p in paths[args.ir_input_modality]]
        folder_map = {"fusion": "fusion", "ir": "ir_restored", "vi": "vi_restored"}
        existing_complete = True
        for folder in folder_map.values():
            out_dir = seq_root / folder
            existing_names = natsorted([p.name for p in out_dir.iterdir() if p.is_file()]) if out_dir.is_dir() else []
            if existing_names != expected_names:
                existing_complete = False
                break
        preview_path = seq_root / "preview.mp4"
        if existing_complete:
            capture = cv2.VideoCapture(str(preview_path))
            existing_complete = capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == total
            capture.release()
        if existing_complete:
            sequence_reports.append({
                "sequence": sequence, "input_frames": total, "output_frames": total,
                "height": height, "width": width, "window": args.window,
                "windows_processed": 0, "window_seconds": [], "output_ranges": None,
                "all_finite": True, "output_sha256": None,
                "peak_memory_bytes": None, "preview": str(preview_path.resolve()),
                "resume_skipped_complete_sequence": True,
            })
            output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            continue

        existing_sets = []
        for folder in folder_map.values():
            out_dir = seq_root / folder
            existing_sets.append({p.name for p in out_dir.iterdir() if p.is_file()} if out_dir.is_dir() else set())
        existing_all = set.intersection(*existing_sets) if existing_sets else set()
        processed: set[int] = {index for index, name in enumerate(expected_names) if name in existing_all}
        resumed_existing_frames = len(processed)
        elapsed = []
        ranges = {"fusion": [1.0, 0.0], "ir": [1.0, 0.0], "vi": [1.0, 0.0]}
        digest = hashlib.sha256()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device.index if device.index is not None else torch.cuda.current_device())
        with torch.inference_mode():
            for start, end in windows(total, args.window):
                if all(index in processed for index in range(start, end)):
                    continue
                ir_clip, ir_size = read_rgb(paths[args.ir_input_modality][start:end])
                vi_clip, vi_size = read_rgb(paths[args.vi_input_modality][start:end])
                if ir_size != (height, width) or vi_size != (height, width):
                    raise RuntimeError(f"window image size mismatch in {sequence}: {start}:{end}")
                valid = end - start
                if valid < args.window:
                    pad = args.window - valid
                    ir_clip = torch.cat([ir_clip, ir_clip[-1:].repeat(pad, 1, 1, 1)], dim=0)
                    vi_clip = torch.cat([vi_clip, vi_clip[-1:].repeat(pad, 1, 1, 1)], dim=0)
                begin = time.perf_counter()
                result = model(ir_clip.unsqueeze(0).to(device), vi_clip.unsqueeze(0).to(device))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed.append(time.perf_counter() - begin)
                for local_idx in range(valid):
                    global_idx = start + local_idx
                    if global_idx in processed:
                        continue
                    name = expected_names[global_idx]
                    for key in ("fusion", "ir", "vi"):
                        tensor = result[key][0, local_idx].detach().cpu()
                        minimum, maximum, _, raw_bytes = save_rgb_tensor(tensor, seq_root / folder_map[key] / name)
                        ranges[key][0] = min(ranges[key][0], minimum)
                        ranges[key][1] = max(ranges[key][1], maximum)
                        digest.update(key.encode())
                        digest.update(name.encode())
                        digest.update(raw_bytes)
                    processed.add(global_idx)
                del result, ir_clip, vi_clip
        if sorted(processed) != list(range(total)):
            raise RuntimeError(f"output frame coverage mismatch for {sequence}")

        preview_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"failed to open video writer: {preview_path}")
        try:
            for idx in range(total):
                name = expected_names[idx]
                fusion_bgr = cv2.imread(str(seq_root / "fusion" / name), cv2.IMREAD_COLOR)
                if fusion_bgr is None:
                    raise RuntimeError(f"failed to decode saved fusion frame: {seq_root / 'fusion' / name}")
                writer.write(fusion_bgr)
        finally:
            writer.release()
        sequence_reports.append({
            "sequence": sequence,
            "input_frames": total,
            "output_frames": len(processed),
            "height": height,
            "width": width,
            "window": args.window,
            "windows_processed": len(elapsed),
            "window_seconds": elapsed,
            "output_ranges": ranges,
            "all_finite": True,
            "output_sha256": digest.hexdigest(),
            "peak_memory_bytes": torch.cuda.max_memory_allocated(device.index if device.index is not None else torch.cuda.current_device()) if device.type == "cuda" else None,
            "preview": str(preview_path.resolve()),
            "resume_skipped_complete_sequence": False,
            "resume_reused_existing_frames": resumed_existing_frames,
        })
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

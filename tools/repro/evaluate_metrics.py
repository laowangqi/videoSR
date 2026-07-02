#!/usr/bin/env python3
"""计算明确标为参考实现的 VideoFusion 图像与时序指标，并生成 CSV/可视化。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from natsort import natsorted
from skimage.metrics import structural_similarity


WORKSPACE = Path(__file__).resolve().parents[2]
PAPER = {
    "degraded": {"EN": 7.167, "MI": 4.008, "SD": 52.465, "SSIM": 0.632, "VIF": 0.526, "flowD": 3.294},
    "normal": {"EN": 7.199, "MI": 4.191, "SD": 53.375, "SSIM": 0.646, "VIF": 0.605, "flowD": 3.494},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(WORKSPACE / "reproduction/data/M3SVD/test"))
    parser.add_argument("--degraded-results", default=str(WORKSPACE / "reproduction/results/inference"))
    parser.add_argument("--normal-results", default=str(WORKSPACE / "reproduction/results/inference_normal"))
    parser.add_argument("--metrics-root", default=str(WORKSPACE / "reproduction/metrics"))
    parser.add_argument("--visual-root", default=str(WORKSPACE / "reproduction/results/evaluation"))
    parser.add_argument("--max-sequences", type=int)
    return parser.parse_args()


def gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to decode {path}")
    return image.astype(np.float64)


def entropy(image: np.ndarray) -> float:
    hist = np.bincount(image.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    hist, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=256, range=((0, 256), (0, 256)))
    pxy = hist / hist.sum()
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    denom = px[:, None] * py[None, :]
    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log2(pxy[mask] / denom[mask])))


def vifp(reference: np.ndarray, distorted: np.ndarray, sigma_nsq: float = 2.0) -> float:
    """常见 VIF-P 多尺度参考实现；不是论文作者代码。"""
    ref, dist = reference.astype(np.float32), distorted.astype(np.float32)
    numerator = 0.0
    denominator = 0.0
    eps = 1e-10
    for scale in range(1, 5):
        n = 2 ** (5 - scale) + 1
        sigma = n / 5.0
        if scale > 1:
            ref = cv2.GaussianBlur(ref, (n, n), sigma)[::2, ::2]
            dist = cv2.GaussianBlur(dist, (n, n), sigma)[::2, ::2]
        mu1 = cv2.GaussianBlur(ref, (n, n), sigma)
        mu2 = cv2.GaussianBlur(dist, (n, n), sigma)
        sigma1_sq = cv2.GaussianBlur(ref * ref, (n, n), sigma) - mu1 * mu1
        sigma2_sq = cv2.GaussianBlur(dist * dist, (n, n), sigma) - mu2 * mu2
        sigma12 = cv2.GaussianBlur(ref * dist, (n, n), sigma) - mu1 * mu2
        sigma1_sq = np.maximum(sigma1_sq, 0)
        sigma2_sq = np.maximum(sigma2_sq, 0)
        g = sigma12 / (sigma1_sq + eps)
        sv_sq = sigma2_sq - g * sigma12
        g[sigma1_sq < eps] = 0
        sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
        sigma1_sq[sigma1_sq < eps] = 0
        g[sigma2_sq < eps] = 0
        sv_sq[sigma2_sq < eps] = 0
        sv_sq[g < 0] = sigma2_sq[g < 0]
        g[g < 0] = 0
        sv_sq = np.maximum(sv_sq, eps)
        numerator += np.log10(1 + g * g * sigma1_sq / (sv_sq + sigma_nsq)).sum()
        denominator += np.log10(1 + sigma1_sq / sigma_nsq).sum()
    return float(numerator / (denominator + eps))


def flow(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        gray_a.astype(np.uint8), gray_b.astype(np.uint8), None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )


def flow_discrepancy(prev: tuple[np.ndarray, np.ndarray, np.ndarray], cur: tuple[np.ndarray, np.ndarray, np.ndarray]) -> float:
    """Farneback 参考版：fusion flow 到 IR/VI flow 的平均端点距离。"""
    f_flow = flow(prev[2], cur[2])
    ir_flow = flow(prev[0], cur[0])
    vi_flow = flow(prev[1], cur[1])
    ir_epe = np.sqrt(np.sum((f_flow - ir_flow) ** 2, axis=2)).mean()
    vi_epe = np.sqrt(np.sum((f_flow - vi_flow) ** 2, axis=2)).mean()
    return float((ir_epe + vi_epe) / 2)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def chart(values: list[float], path: Path, title: str, color=(60, 180, 255)) -> None:
    width, height, margin = 1200, 420, 55
    canvas = np.full((height, width, 3), 248, np.uint8)
    finite = [(i, v) for i, v in enumerate(values) if math.isfinite(v)]
    if finite:
        ys = [v for _, v in finite]
        lo, hi = min(ys), max(ys)
        if hi <= lo:
            hi = lo + 1
        points = []
        for i, value in finite:
            x = margin + int(i / max(1, len(values) - 1) * (width - 2 * margin))
            y = height - margin - int((value - lo) / (hi - lo) * (height - 2 * margin))
            points.append((x, y))
        if len(points) > 1:
            cv2.polylines(canvas, [np.asarray(points, np.int32)], False, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"min={lo:.4f} max={hi:.4f}", (margin, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1)
    cv2.putText(canvas, title, (margin, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def scenario_records(scenario: str, result_root: Path, data_root: Path, max_sequences: int | None) -> tuple[list[dict], list[dict]]:
    ir_mod, vi_mod = ("infrared_noise", "visible_Blur") if scenario == "degraded" else ("infrared_Enhance", "visible_Enhance")
    sequences = [p.name for p in result_root.iterdir() if p.is_dir() and (p / "fusion").is_dir()]
    sequences = natsorted(sequences)
    if max_sequences is not None:
        sequences = sequences[:max_sequences]
    frame_rows, video_rows = [], []
    for sequence in sequences:
        fusion_paths = [Path(p) for p in natsorted([str(p) for p in (result_root / sequence / "fusion").glob("*")])]
        metric_values = {key: [] for key in ("EN", "MI", "SD", "SSIM", "VIF", "flowD")}
        prev = None
        column_values, frame_diff_values = [], []
        for index, fusion_path in enumerate(fusion_paths):
            ir = gray(data_root / ir_mod / sequence / fusion_path.name)
            vi = gray(data_root / vi_mod / sequence / fusion_path.name)
            fused = gray(fusion_path)
            en = entropy(fused)
            mi = mutual_information(fused, ir) + mutual_information(fused, vi)
            sd = float(fused.std(ddof=0))
            ssim = (structural_similarity(fused, ir, data_range=255) + structural_similarity(fused, vi, data_range=255)) / 2
            vif = (vifp(ir, fused) + vifp(vi, fused)) / 2
            current = (ir, vi, fused)
            flowd = float("nan") if prev is None else flow_discrepancy(prev, current)
            frame_diff = float("nan") if prev is None else float(np.abs(fused - prev[2]).mean())
            center_column = float(fused[:, fused.shape[1] // 2].mean())
            prev = current
            row = {"scenario": scenario, "sequence": sequence, "frame": fusion_path.name, "frame_index": index,
                   "EN": en, "MI": mi, "SD": sd, "SSIM": ssim, "VIF": vif, "flowD_ref_farneback": flowd}
            frame_rows.append(row)
            for key, value in (("EN", en), ("MI", mi), ("SD", sd), ("SSIM", ssim), ("VIF", vif), ("flowD", flowd)):
                metric_values[key].append(value)
            column_values.append(center_column)
            frame_diff_values.append(frame_diff)
        video_row = {"scenario": scenario, "sequence": sequence, "frame_count": len(fusion_paths)}
        for key, values in metric_values.items():
            finite = [v for v in values if math.isfinite(v)]
            video_row[key if key != "flowD" else "flowD_ref_farneback"] = float(np.mean(finite)) if finite else float("nan")
        video_rows.append(video_row)
        visual_dir = WORKSPACE / "reproduction/results/evaluation" / scenario / sequence
        chart(frame_diff_values, visual_dir / "frame_difference_curve.png", "Frame difference (fusion)")
        chart(column_values, visual_dir / "center_column_temporal_curve.png", "Center-column mean intensity")
        chart(metric_values["SSIM"], visual_dir / "ssim_temporal_curve.png", "Reference SSIM over time")
        if sequence == sequences[0] and fusion_paths:
            sample_indices = sorted({0, len(fusion_paths) // 2, len(fusion_paths) - 1})
            montage_rows = []
            for sample_index in sample_indices:
                name = fusion_paths[sample_index].name
                panels = [
                    cv2.imread(str(data_root / ir_mod / sequence / name), cv2.IMREAD_COLOR),
                    cv2.imread(str(data_root / vi_mod / sequence / name), cv2.IMREAD_COLOR),
                    cv2.imread(str(fusion_paths[sample_index]), cv2.IMREAD_COLOR),
                ]
                for panel, label in zip(panels, ("IR", "VI", "Fusion")):
                    cv2.putText(panel, f"{label} t={sample_index}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                montage_rows.append(np.concatenate(panels, axis=1))
            cv2.imwrite(str(visual_dir / "start_middle_end.png"), np.concatenate(montage_rows, axis=0))

            first = cv2.imread(str(fusion_paths[0]), cv2.IMREAD_COLOR)
            writer = cv2.VideoWriter(
                str(visual_dir / "flicker_comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0,
                (first.shape[1] * 3, first.shape[0]),
            )
            if not writer.isOpened():
                raise RuntimeError(f"failed to open flicker video for {scenario}/{sequence}")
            try:
                for fusion_path in fusion_paths:
                    name = fusion_path.name
                    panels = [
                        cv2.imread(str(data_root / ir_mod / sequence / name), cv2.IMREAD_COLOR),
                        cv2.imread(str(data_root / vi_mod / sequence / name), cv2.IMREAD_COLOR),
                        cv2.imread(str(fusion_path), cv2.IMREAD_COLOR),
                    ]
                    for panel, label in zip(panels, ("IR", "VI", "Fusion")):
                        cv2.putText(panel, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                    writer.write(np.concatenate(panels, axis=1))
            finally:
                writer.release()
    return frame_rows, video_rows


def main() -> None:
    args = parse_args()
    cv2.setNumThreads(16)
    metrics_root = Path(args.metrics_root)
    data_root = Path(args.data_root)
    frame_rows, video_rows = [], []
    for scenario, root in (("degraded", Path(args.degraded_results)), ("normal", Path(args.normal_results))):
        if root.is_dir():
            frames, videos = scenario_records(scenario, root, data_root, args.max_sequences)
            frame_rows.extend(frames)
            video_rows.extend(videos)
    if not frame_rows:
        raise RuntimeError("no inference frames found")
    per_frame_fields = ["scenario", "sequence", "frame", "frame_index", "EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback"]
    per_video_fields = ["scenario", "sequence", "frame_count", "EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback"]
    write_csv(metrics_root / "per_frame.csv", per_frame_fields, frame_rows)
    write_csv(metrics_root / "per_video.csv", per_video_fields, video_rows)
    summary_rows = []
    comparison_rows = []
    for scenario in ("degraded", "normal"):
        rows = [r for r in video_rows if r["scenario"] == scenario]
        if not rows:
            continue
        summary = {"scenario": scenario, "video_count": len(rows), "frame_count": sum(int(r["frame_count"]) for r in rows)}
        for key in ("EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback"):
            summary[key] = float(np.mean([float(r[key]) for r in rows]))
        summary_rows.append(summary)
        for metric in ("EN", "MI", "SD", "SSIM", "VIF", "flowD"):
            local_key = "flowD_ref_farneback" if metric == "flowD" else metric
            local = summary[local_key]
            paper = PAPER[scenario][metric]
            comparison_rows.append({
                "scenario": scenario, "metric": metric, "paper_result": paper, "local_reference_result": local,
                "absolute_difference": abs(local - paper), "relative_difference": abs(local - paper) / abs(paper),
                "strictly_comparable": "否",
                "non_comparable_reason": "本地未发现作者指标代码且数据 split 为 30 个视频而非论文 20 个视频；flowD 另为 Farneback 参考实现" if metric == "flowD" else "本地未发现作者指标代码，输入颜色空间/汇总细节无法与论文完全确认，且数据 split 不同",
            })
    write_csv(metrics_root / "summary.csv", ["scenario", "video_count", "frame_count", "EN", "MI", "SD", "SSIM", "VIF", "flowD_ref_farneback"], summary_rows)
    write_csv(metrics_root / "paper_comparison.csv", ["scenario", "metric", "paper_result", "local_reference_result", "absolute_difference", "relative_difference", "strictly_comparable", "non_comparable_reason"], comparison_rows)
    metadata = {
        "metrics": {
            "EN": "8-bit grayscale fused frame Shannon entropy, base 2",
            "MI": "MI(fusion, IR) + MI(fusion, VI), 256x256 joint histogram",
            "SD": "8-bit grayscale population standard deviation",
            "SSIM": "mean of skimage SSIM(fusion, IR/VI), grayscale [0,255]",
            "VIF": "mean multi-scale VIF-P(fusion relative to IR/VI), local reference implementation",
            "flowD_ref_farneback": "mean endpoint discrepancy between fused Farneback flow and IR/VI Farneback flows",
        },
        "aggregation": "先逐帧，再逐视频求均值，最终对视频等权平均；flowD 跳过每个视频第一帧",
        "strictly_comparable": False,
    }
    (metrics_root / "metric_implementation.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"per_frame_rows": len(frame_rows), "per_video_rows": len(video_rows), "summary": summary_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

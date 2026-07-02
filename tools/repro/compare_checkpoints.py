#!/usr/bin/env python3
"""Compare official and newly trained VideoFusion inference folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from natsort import natsorted


SCENARIOS = {
    "degraded": {"ir": "infrared_noise", "vi": "visible_Blur"},
    "normal": {"ir": "infrared_Enhance", "vi": "visible_Enhance"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--official-degraded", required=True)
    parser.add_argument("--official-normal", required=True)
    parser.add_argument("--trained-degraded", required=True)
    parser.add_argument("--trained-normal", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--sequence", action="append", required=True)
    parser.add_argument("--trained-label", default="Quick 2-epoch checkpoint")
    parser.add_argument("--comparison-name", default="quick 2-epoch")
    return parser.parse_args()


def read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to decode image: {path}")
    return image


def label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(out, text, (9, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def fit(image: np.ndarray, width: int = 300) -> np.ndarray:
    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    y = (height - image.shape[0]) // 2
    x = (width - image.shape[1]) // 2
    canvas[y:y + image.shape[0], x:x + image.shape[1]] = image
    return canvas


def hstack(images: list[np.ndarray]) -> np.ndarray:
    height = max(image.shape[0] for image in images)
    return cv2.hconcat([pad(image, height, image.shape[1]) for image in images])


def vstack(images: list[np.ndarray]) -> np.ndarray:
    width = max(image.shape[1] for image in images)
    return cv2.vconcat([pad(image, image.shape[0], width) for image in images])


def common_frames(official: Path, trained: Path, sequence: str) -> list[str]:
    official_names = {path.name for path in (official / sequence / "fusion").glob("*.png")}
    trained_names = {path.name for path in (trained / sequence / "fusion").glob("*.png")}
    names = natsorted(official_names & trained_names)
    if not names:
        raise RuntimeError(f"no common output frames for {sequence}")
    return names


def difference_map(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, float]:
    diff = cv2.absdiff(first, second)
    mean_abs = float(np.mean(diff))
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    heat = cv2.applyColorMap(np.clip(gray.astype(np.float32) * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return heat, mean_abs


def curve_panel(
    scenario: str,
    series: dict[str, list[float]],
    comparison_name: str,
    width: int = 1600,
    height: int = 500,
) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    left, right, top, bottom = 90, 35, 55, 65
    plot_width = width - left - right
    plot_height = height - top - bottom
    maximum_x = max(len(values) - 1 for values in series.values())
    maximum_y = max(max(values) for values in series.values())
    maximum_y = max(maximum_y, 1.0)
    colors = [(31, 119, 180), (44, 160, 44), (214, 39, 40), (148, 103, 189)]

    for tick in range(6):
        y = top + round(plot_height * tick / 5)
        cv2.line(canvas, (left, y), (width - right, y), (225, 225, 225), 1)
        value = maximum_y * (1 - tick / 5)
        cv2.putText(canvas, f"{value:.1f}", (16, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.line(canvas, (left, top), (left, height - bottom), (50, 50, 50), 2)
    cv2.line(canvas, (left, height - bottom), (width - right, height - bottom), (50, 50, 50), 2)

    for index, (sequence, values) in enumerate(series.items()):
        points = []
        for frame_index, value in enumerate(values):
            x = left + round(plot_width * frame_index / max(1, maximum_x))
            y = top + round(plot_height * (1 - value / maximum_y))
            points.append((x, y))
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, colors[index % len(colors)], 2, cv2.LINE_AA)
        legend_x = left + index * 255
        cv2.line(canvas, (legend_x, 32), (legend_x + 30, 32), colors[index % len(colors)], 3)
        cv2.putText(canvas, sequence, (legend_x + 38, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (45, 45, 45), 1, cv2.LINE_AA)

    title = f"{scenario.capitalize()}: official vs {comparison_name} fusion | y: mean absolute difference (8-bit)"
    cv2.putText(canvas, title, (left, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Frame index (0-{maximum_x})", (width - 255, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 35, 35), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    official_roots = {"degraded": Path(args.official_degraded), "normal": Path(args.official_normal)}
    trained_roots = {"degraded": Path(args.trained_degraded), "normal": Path(args.trained_normal)}

    rows = []
    records = []
    curve_data: dict[str, list[float]] = {}
    for scenario, spec in SCENARIOS.items():
        for sequence in args.sequence:
            names = common_frames(official_roots[scenario], trained_roots[scenario], sequence)
            selected = names[len(names) // 2]
            official = read(official_roots[scenario] / sequence / "fusion" / selected)
            trained = read(trained_roots[scenario] / sequence / "fusion" / selected)
            heat, midpoint_mae = difference_map(official, trained)
            panels = [
                label(fit(read(data_root / spec["ir"] / sequence / selected)), f"{scenario} IR {sequence}"),
                label(fit(read(data_root / spec["vi"] / sequence / selected)), "VI"),
                label(fit(official), "Official checkpoint"),
                label(fit(trained), args.trained_label),
                label(fit(heat), f"Diff x4 | MAE {midpoint_mae:.1f}"),
            ]
            rows.append(hstack(panels))

            maes = []
            for name in names:
                first = read(official_roots[scenario] / sequence / "fusion" / name)
                second = read(trained_roots[scenario] / sequence / "fusion" / name)
                maes.append(float(np.mean(cv2.absdiff(first, second))))
            key = f"{scenario}/{sequence}"
            curve_data[key] = maes
            records.append({
                "scenario": scenario,
                "sequence": sequence,
                "frames": len(names),
                "midpoint_frame": selected,
                "midpoint_mae_8bit": midpoint_mae,
                "mean_temporal_mae_8bit": float(np.mean(maes)),
            })

    grid_path = output_root / "fusion_before_after_grid.png"
    if not cv2.imwrite(str(grid_path), vstack(rows)):
        raise RuntimeError(f"failed to write {grid_path}")

    curve_path = output_root / "checkpoint_difference_curves.png"
    curve_panels = []
    for scenario in SCENARIOS:
        series = {sequence: curve_data[f"{scenario}/{sequence}"] for sequence in args.sequence}
        curve_panels.append(curve_panel(scenario, series, args.comparison_name))
    if not cv2.imwrite(str(curve_path), cv2.vconcat(curve_panels)):
        raise RuntimeError(f"failed to write {curve_path}")

    manifest = {
        "official_roots": {key: str(value.resolve()) for key, value in official_roots.items()},
        "trained_roots": {key: str(value.resolve()) for key, value in trained_roots.items()},
        "sequences": args.sequence,
        "trained_label": args.trained_label,
        "comparison_name": args.comparison_name,
        "records": records,
        "figures": [str(grid_path.resolve()), str(curve_path.resolve())],
    }
    (output_root / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"output_root": str(output_root), "records": len(records)}, indent=2))


if __name__ == "__main__":
    main()

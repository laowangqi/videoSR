#!/usr/bin/env python3
"""Build paper-style qualitative figures from VideoFusion inference folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from natsort import natsorted


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = WORKSPACE / "reproduction/data/M3SVD/test"


SCENARIOS = {
    "degraded": {
        "ir": "infrared_noise",
        "vi": "visible_Blur",
        "ir_ref": "infrared_Enhance",
        "vi_ref": "visible_Enhance",
    },
    "normal": {
        "ir": "infrared_Enhance",
        "vi": "visible_Enhance",
        "ir_ref": "infrared_Enhance",
        "vi_ref": "visible_Enhance",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--degraded-results", required=True)
    parser.add_argument("--normal-results", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--eval-root", help="Optional root containing precomputed temporal curve figures")
    parser.add_argument("--samples-per-scenario", type=int, default=4)
    parser.add_argument("--sequence", action="append", default=[])
    return parser.parse_args()


def read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to decode image: {path}")
    return image


def put_label(image: np.ndarray, label: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def fit_width(image: np.ndarray, width: int) -> np.ndarray:
    height = int(round(image.shape[0] * width / image.shape[1]))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def pad_to(image: np.ndarray, height: int, width: int, value: int = 245) -> np.ndarray:
    canvas = np.full((height, width, 3), value, dtype=np.uint8)
    y = (height - image.shape[0]) // 2
    x = (width - image.shape[1]) // 2
    canvas[y:y + image.shape[0], x:x + image.shape[1]] = image
    return canvas


def hstack(images: list[np.ndarray]) -> np.ndarray:
    height = max(image.shape[0] for image in images)
    padded = [pad_to(image, height, image.shape[1]) for image in images]
    return cv2.hconcat(padded)


def vstack(images: list[np.ndarray]) -> np.ndarray:
    width = max(image.shape[1] for image in images)
    padded = [pad_to(image, image.shape[0], width) for image in images]
    return cv2.vconcat(padded)


def available_sequences(result_root: Path) -> list[str]:
    return natsorted([p.name for p in result_root.iterdir() if (p / "fusion").is_dir()])


def choose_sequences(result_roots: dict[str, Path], requested: list[str], samples_per_scenario: int) -> dict[str, list[str]]:
    chosen: dict[str, list[str]] = {}
    for scenario, root in result_roots.items():
        sequences = available_sequences(root)
        if requested:
            selected = [seq for seq in requested if seq in sequences]
        else:
            count = min(samples_per_scenario, len(sequences))
            positions = sorted({round(i * (len(sequences) - 1) / max(1, count - 1)) for i in range(count)})
            selected = [sequences[position] for position in positions]
        if not selected:
            raise RuntimeError(f"no sequences selected for {scenario} from {root}")
        chosen[scenario] = selected
    return chosen


def frame_names(result_root: Path, sequence: str) -> list[str]:
    return [Path(p).name for p in natsorted([str(p) for p in (result_root / sequence / "fusion").glob("*.png")])]


def sample_indices(total: int) -> list[int]:
    return sorted({0, total // 2, total - 1})


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to write image: {path}")


def build_qualitative(data_root: Path, result_roots: dict[str, Path], chosen: dict[str, list[str]], output_root: Path) -> list[dict]:
    records = []
    rows = []
    panel_width = 320
    for scenario, sequences in chosen.items():
        spec = SCENARIOS[scenario]
        for sequence in sequences:
            names = frame_names(result_roots[scenario], sequence)
            index = sample_indices(len(names))[1]
            name = names[index]
            panels = [
                put_label(fit_width(read(data_root / spec["ir"] / sequence / name), panel_width), f"{scenario} IR {sequence} t={index}"),
                put_label(fit_width(read(data_root / spec["vi"] / sequence / name), panel_width), "VI"),
                put_label(fit_width(read(result_roots[scenario] / sequence / "fusion" / name), panel_width), "Fusion"),
            ]
            rows.append(hstack(panels))
            records.append({"figure": "qualitative_grid", "scenario": scenario, "sequence": sequence, "frame": name})
    output = output_root / "qualitative_grid.png"
    write_image(output, vstack(rows))
    records.append({"figure": "qualitative_grid", "output": str(output)})
    return records


def build_restoration(data_root: Path, result_root: Path, sequences: list[str], output_root: Path) -> list[dict]:
    records = []
    rows = []
    panel_width = 280
    for sequence in sequences:
        names = frame_names(result_root, sequence)
        index = sample_indices(len(names))[1]
        name = names[index]
        panels = [
            put_label(fit_width(read(data_root / "infrared_noise" / sequence / name), panel_width), f"noisy IR {sequence}"),
            put_label(fit_width(read(result_root / sequence / "ir_restored" / name), panel_width), "restored IR"),
            put_label(fit_width(read(data_root / "infrared_Enhance" / sequence / name), panel_width), "IR reference"),
            put_label(fit_width(read(data_root / "visible_Blur" / sequence / name), panel_width), "blurred VI"),
            put_label(fit_width(read(result_root / sequence / "vi_restored" / name), panel_width), "restored VI"),
            put_label(fit_width(read(data_root / "visible_Enhance" / sequence / name), panel_width), "VI reference"),
        ]
        rows.append(hstack(panels))
        records.append({"figure": "restoration_grid", "sequence": sequence, "frame": name})
    output = output_root / "restoration_grid.png"
    write_image(output, vstack(rows))
    records.append({"figure": "restoration_grid", "output": str(output)})
    return records


def temporal_slice(paths: list[Path]) -> np.ndarray:
    columns = []
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"failed to decode image: {path}")
        columns.append(gray[:, gray.shape[1] // 2])
    stripe = np.stack(columns, axis=1)
    stripe = cv2.cvtColor(stripe, cv2.COLOR_GRAY2BGR)
    width = min(900, max(320, len(paths) * 3))
    return cv2.resize(stripe, (width, stripe.shape[0]), interpolation=cv2.INTER_NEAREST)


def build_temporal(data_root: Path, result_roots: dict[str, Path], chosen: dict[str, list[str]], output_root: Path) -> list[dict]:
    records = []
    rows = []
    for scenario, sequences in chosen.items():
        sequence = sequences[0]
        spec = SCENARIOS[scenario]
        names = frame_names(result_roots[scenario], sequence)
        path_sets = [
            ("IR slice", [data_root / spec["ir"] / sequence / name for name in names]),
            ("VI slice", [data_root / spec["vi"] / sequence / name for name in names]),
            ("Fusion slice", [result_roots[scenario] / sequence / "fusion" / name for name in names]),
        ]
        panels = [put_label(temporal_slice(paths), f"{scenario} {label} {sequence}") for label, paths in path_sets]
        rows.append(hstack(panels))
        records.append({"figure": "temporal_slices", "scenario": scenario, "sequence": sequence, "frames": len(names)})
    output = output_root / "temporal_slices.png"
    write_image(output, vstack(rows))
    records.append({"figure": "temporal_slices", "output": str(output)})
    return records


def build_curve_summary(eval_root: Path, chosen: dict[str, list[str]], output_root: Path) -> list[dict]:
    records = []
    rows = []
    for scenario, sequences in chosen.items():
        sequence = sequences[0]
        curve_dir = eval_root / scenario / sequence
        panels = []
        for name, label in [
            ("frame_difference_curve.png", "Frame difference"),
            ("center_column_temporal_curve.png", "Center-column mean"),
            ("ssim_temporal_curve.png", "SSIM"),
        ]:
            path = curve_dir / name
            if path.is_file():
                panels.append(put_label(fit_width(read(path), 420), f"{scenario} {label}"))
        if panels:
            rows.append(hstack(panels))
            records.append({"figure": "temporal_curve_summary", "scenario": scenario, "sequence": sequence})
    if rows:
        output = output_root / "temporal_curve_summary.png"
        write_image(output, vstack(rows))
        records.append({"figure": "temporal_curve_summary", "output": str(output)})
    return records


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    result_roots = {
        "degraded": Path(args.degraded_results),
        "normal": Path(args.normal_results),
    }
    chosen = choose_sequences(result_roots, args.sequence, args.samples_per_scenario)
    records = []
    records.extend(build_qualitative(data_root, result_roots, chosen, output_root))
    records.extend(build_restoration(data_root, result_roots["degraded"], chosen["degraded"], output_root))
    records.extend(build_temporal(data_root, result_roots, chosen, output_root))
    if args.eval_root:
        records.extend(build_curve_summary(Path(args.eval_root), chosen, output_root))
    report = {
        "data_root": str(data_root.resolve()),
        "result_roots": {k: str(v.resolve()) for k, v in result_roots.items()},
        "output_root": str(output_root.resolve()),
        "chosen": chosen,
        "records": records,
    }
    report_path = output_root / "figure_pack_manifest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_root": str(output_root), "chosen": chosen, "figures": len(records)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

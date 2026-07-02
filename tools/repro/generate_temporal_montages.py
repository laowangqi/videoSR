#!/usr/bin/env python3
"""为每个完整推理视频生成首帧、中帧、尾帧的 IR/VI/Fusion 对照图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from natsort import natsorted


WORKSPACE = Path(__file__).resolve().parents[2]
DATA_ROOT = WORKSPACE / "reproduction/data/M3SVD/test"
VISUAL_ROOT = WORKSPACE / "reproduction/results/evaluation"
SCENARIOS = {
    "degraded": {
        "result_root": WORKSPACE / "reproduction/results/inference",
        "ir": "infrared_noise",
        "vi": "visible_Blur",
    },
    "normal": {
        "result_root": WORKSPACE / "reproduction/results/inference_normal",
        "ir": "infrared_Enhance",
        "vi": "visible_Enhance",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-scenario", type=int, default=3)
    return parser.parse_args()


def read(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to decode {path}")
    return image


def main() -> None:
    args = parse_args()
    if args.samples_per_scenario < 1:
        raise ValueError("--samples-per-scenario must be positive")
    records = []
    for scenario, spec in SCENARIOS.items():
        result_root = spec["result_root"]
        sequences = natsorted([p.name for p in result_root.iterdir() if (p / "fusion").is_dir()])
        count = min(args.samples_per_scenario, len(sequences))
        sample_positions = sorted({round(i * (len(sequences) - 1) / max(1, count - 1)) for i in range(count)})
        for sequence in [sequences[position] for position in sample_positions]:
            fusion_paths = [Path(p) for p in natsorted([str(p) for p in (result_root / sequence / "fusion").glob("*.png")])]
            if not fusion_paths:
                raise RuntimeError(f"no fusion frames for {scenario}/{sequence}")
            indices = sorted({0, len(fusion_paths) // 2, len(fusion_paths) - 1})
            rows = []
            for index in indices:
                name = fusion_paths[index].name
                panels = [
                    read(DATA_ROOT / spec["ir"] / sequence / name),
                    read(DATA_ROOT / spec["vi"] / sequence / name),
                    read(fusion_paths[index]),
                ]
                for panel, label in zip(panels, ("IR", "VI", "Fusion")):
                    cv2.putText(panel, f"{label} t={index}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                rows.append(cv2.hconcat(panels))
            output = VISUAL_ROOT / scenario / sequence / "start_middle_end.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(output), cv2.vconcat(rows)):
                raise RuntimeError(f"failed to write {output}")
            records.append({
                "scenario": scenario,
                "sequence": sequence,
                "frame_count": len(fusion_paths),
                "sample_indices": indices,
                "output": str(output),
            })

    report = {
        "record_count": len(records),
        "sampling": "Each scenario is sampled at evenly spaced sequence positions; each montage uses start/middle/end frames.",
        "samples_per_scenario": args.samples_per_scenario,
        "expected_record_count": sum(min(args.samples_per_scenario, len([p for p in spec["result_root"].iterdir() if (p / "fusion").is_dir()])) for spec in SCENARIOS.values()),
        "all_outputs_exist": all(Path(record["output"]).is_file() for record in records),
        "records": records,
    }
    report_path = WORKSPACE / "reproduction/metrics/temporal_montage_audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("record_count", "expected_record_count", "all_outputs_exist")}, ensure_ascii=False))
    if report["record_count"] != report["expected_record_count"] or not report["all_outputs_exist"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

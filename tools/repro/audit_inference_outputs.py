#!/usr/bin/env python3
"""核对 degraded/normal 推理输出帧数、文件名、尺寸、可解码性和 preview。"""

import csv
import json
from pathlib import Path

import cv2
from natsort import natsorted


WORKSPACE = Path(__file__).resolve().parents[2]
DATA = WORKSPACE / "reproduction/data/M3SVD/test/infrared_Enhance"
SCENARIOS = {
    "degraded": WORKSPACE / "reproduction/results/inference",
    "normal": WORKSPACE / "reproduction/results/inference_normal",
}


rows = []
failures = []
expected_sequences = natsorted([p.name for p in DATA.iterdir() if p.is_dir()])
for scenario, root in SCENARIOS.items():
    actual_sequences = natsorted([p.name for p in root.iterdir() if p.is_dir()]) if root.is_dir() else []
    if actual_sequences != expected_sequences:
        failures.append({"scenario": scenario, "type": "sequence_set_mismatch", "expected": expected_sequences, "actual": actual_sequences})
    for sequence in expected_sequences:
        expected_names = natsorted([p.name for p in (DATA / sequence).iterdir() if p.is_file()])
        seq_root = root / sequence
        modality_names = {}
        decoded = 0
        sizes = set()
        for folder in ("fusion", "ir_restored", "vi_restored"):
            out_dir = seq_root / folder
            names = natsorted([p.name for p in out_dir.iterdir() if p.is_file()]) if out_dir.is_dir() else []
            modality_names[folder] = names
            if names != expected_names:
                failures.append({"scenario": scenario, "sequence": sequence, "type": "frame_name_mismatch", "folder": folder,
                                 "expected_count": len(expected_names), "actual_count": len(names)})
            for name in names:
                image = cv2.imread(str(out_dir / name), cv2.IMREAD_UNCHANGED)
                if image is None:
                    failures.append({"scenario": scenario, "sequence": sequence, "type": "decode_failure", "path": str(out_dir / name)})
                    continue
                decoded += 1
                sizes.add(tuple(image.shape))
        preview = seq_root / "preview.mp4"
        capture = cv2.VideoCapture(str(preview))
        preview_open = capture.isOpened()
        preview_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if preview_open else 0
        capture.release()
        if not preview_open or preview_frames != len(expected_names):
            failures.append({"scenario": scenario, "sequence": sequence, "type": "preview_mismatch",
                             "expected_count": len(expected_names), "actual_count": preview_frames})
        rows.append({
            "scenario": scenario,
            "sequence": sequence,
            "expected_frames": len(expected_names),
            "fusion_frames": len(modality_names.get("fusion", [])),
            "ir_restored_frames": len(modality_names.get("ir_restored", [])),
            "vi_restored_frames": len(modality_names.get("vi_restored", [])),
            "decoded_images": decoded,
            "image_shapes": ";".join(map(str, sorted(sizes))),
            "preview_frames": preview_frames,
            "passed": not any(f.get("scenario") == scenario and f.get("sequence") == sequence for f in failures),
        })

metrics = WORKSPACE / "reproduction/metrics"
metrics.mkdir(parents=True, exist_ok=True)
with (metrics / "inference_output_audit.csv").open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
report = {
    "expected_sequences_per_scenario": len(expected_sequences),
    "expected_frames_per_scenario": sum(len([p for p in (DATA / s).iterdir() if p.is_file()]) for s in expected_sequences),
    "records": rows,
    "failure_count": len(failures),
    "failures": failures,
}
(metrics / "inference_output_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"records": len(rows), "failure_count": len(failures)}, ensure_ascii=False, indent=2))
if failures:
    raise SystemExit(1)

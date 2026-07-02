#!/usr/bin/env python3
"""合并 degraded/normal 两个并行评估进程的 CSV，并保留场景分列。"""

import csv
import shutil
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
ROOT = WORKSPACE / "reproduction/metrics"
SOURCES = [ROOT / "degraded_reference", ROOT / "normal_reference"]


for filename in ("per_frame.csv", "per_video.csv", "summary.csv", "paper_comparison.csv"):
    all_rows = []
    fieldnames = None
    for source in SOURCES:
        with (source / filename).open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            elif reader.fieldnames != fieldnames:
                raise RuntimeError(f"CSV field mismatch: {source / filename}")
            all_rows.extend(reader)
    with (ROOT / filename).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

shutil.copy2(SOURCES[0] / "metric_implementation.json", ROOT / "metric_implementation.json")
print("combined degraded and normal reference metrics")

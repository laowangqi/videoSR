#!/usr/bin/env python3
"""Render compact training diagnostics from a VideoFusion BasicSR log."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


ITER_RE = re.compile(r"iter:\s+(\d[\d,]*).*?lr:\(([^,]+),\).*?time \(data\): ([0-9.]+) \(([0-9.]+)\)")
VALUE_RE = re.compile(r"([A-Za-z_]+): ([0-9.eE+-]+)")
COLORS = [(31, 119, 180), (44, 160, 44), (214, 39, 40), (148, 103, 189), (23, 190, 207)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--title", default="VideoFusion training diagnostics")
    return parser.parse_args()


def parse_log(path: Path) -> list[dict[str, float]]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = ITER_RE.search(line)
        if not match:
            continue
        record = {
            "iter": int(match.group(1).replace(",", "")),
            "lr": float(match.group(2)),
            "iter_time": float(match.group(3)),
            "data_time": float(match.group(4)),
        }
        record.update({name: float(value) for name, value in VALUE_RE.findall(line)})
        records.append(record)
    if not records:
        raise RuntimeError(f"no iteration records found in {path}")
    return records


def panel(
    records: list[dict[str, float]],
    keys: list[str],
    title: str,
    width: int = 1600,
    height: int = 390,
) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    left, right, top, bottom = 100, 35, 62, 58
    plot_width = width - left - right
    plot_height = height - top - bottom
    x_values = [record["iter"] for record in records]
    x_min, x_max = min(x_values), max(x_values)
    available = {key: [record[key] for record in records if key in record] for key in keys}
    available = {key: values for key, values in available.items() if values}
    y_min = min(min(values) for values in available.values())
    y_max = max(max(values) for values in available.values())
    if y_max == y_min:
        y_max = y_min + 1
    margin = (y_max - y_min) * 0.06
    y_min = max(0.0, y_min - margin)
    y_max += margin

    for tick in range(6):
        y = top + round(plot_height * tick / 5)
        cv2.line(canvas, (left, y), (width - right, y), (225, 225, 225), 1)
        value = max(0.0, y_max - (y_max - y_min) * tick / 5)
        cv2.putText(canvas, f"{value:.3g}", (15, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (45, 45, 45), 1, cv2.LINE_AA)
    cv2.line(canvas, (left, top), (left, height - bottom), (45, 45, 45), 2)
    cv2.line(canvas, (left, height - bottom), (width - right, height - bottom), (45, 45, 45), 2)

    for index, key in enumerate(available):
        points = []
        for record in records:
            if key not in record:
                continue
            x = left + round(plot_width * (record["iter"] - x_min) / max(1, x_max - x_min))
            y = top + round(plot_height * (y_max - record[key]) / (y_max - y_min))
            points.append((x, y))
        color = COLORS[index % len(COLORS)]
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
        legend_x = left + index * 285
        cv2.line(canvas, (legend_x, 35), (legend_x + 28, 35), color, 3)
        cv2.putText(canvas, key, (legend_x + 36, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 40), 1, cv2.LINE_AA)

    cv2.putText(canvas, title, (left, height - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Logged iterations {x_min}-{x_max}", (width - 275, height - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 35, 35), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    args = parse_args()
    log_path = Path(args.log)
    records = parse_log(log_path)
    panels = [
        panel(records, ["loss_fusion", "ir_loss_fid", "vi_loss_fid"], "Primary training losses"),
        panel(records, ["l_cons_ir", "l_cons_vi", "l_cons_fusion"], "Temporal consistency losses"),
        panel(records, ["lr"], "Learning rate schedule"),
        panel(records, ["iter_time", "data_time"], "Measured iteration and data time"),
    ]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), cv2.vconcat(panels)):
        raise RuntimeError(f"failed to write {output_path}")

    keys = ["lr", "iter_time", "data_time", "loss_fusion", "ir_loss_fid", "vi_loss_fid", "l_cons_ir", "l_cons_vi", "l_cons_fusion"]
    summary = {
        "log": str(log_path.resolve()),
        "records": len(records),
        "first_logged_iteration": records[0]["iter"],
        "last_logged_iteration": records[-1]["iter"],
        "series": {},
    }
    for key in keys:
        values = [record[key] for record in records if key in record]
        if values:
            summary["series"][key] = {
                "first": values[0],
                "last": values[-1],
                "min": min(values),
                "max": max(values),
                "mean": float(np.mean(values)),
            }
    Path(args.summary_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"records": len(records), "output": str(output_path)}, indent=2))


if __name__ == "__main__":
    main()

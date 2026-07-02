#!/usr/bin/env python3
"""记录 VideoFusion 在指定输入形状下的参数量和 THOP MACs/FLOPs。"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from thop import profile


WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "VideoFusion-main"))
from basicsr.archs.videofusion_Trans_arch import VideoFusion_Trans  # noqa: E402


parser = argparse.ArgumentParser()
parser.add_argument("--config", default=str(WORKSPACE / "options/repro/test_paper_faithful.yml"))
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--batch", type=int, default=1)
parser.add_argument("--time", type=int, default=7)
parser.add_argument("--height", type=int, default=128)
parser.add_argument("--width", type=int, default=128)
parser.add_argument("--output-json", required=True)
args = parser.parse_args()

device = torch.device(args.device)
options = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["network_g"]
options.pop("type", None)
model = VideoFusion_Trans(**options).to(device).eval()
ir = torch.zeros(args.batch, args.time, 3, args.height, args.width, device=device)
vi = torch.zeros_like(ir)
macs, params = profile(model, inputs=(ir, vi), verbose=False)
report = {
    "input_shape_each_modality": list(ir.shape),
    "parameter_count_thop": int(params),
    "parameter_count_torch": sum(p.numel() for p in model.parameters()),
    "macs": float(macs),
    "macs_g": float(macs / 1e9),
    "flops_if_two_per_mac": float(2 * macs),
    "flops_g_if_two_per_mac": float(2 * macs / 1e9),
    "note": "THOP 常将 multiply-accumulate 记为一次 MAC；论文 FLOPs 计数口径和输入形状未在正文明确，不能直接等同。",
}
path = Path(args.output_json)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))

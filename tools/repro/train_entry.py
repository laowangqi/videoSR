#!/usr/bin/env python3
"""将官方 train_pipeline 的输出根安全重定向到 reproduction/，不修改官方源码。"""

import sys
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
SOURCE_ROOT = WORKSPACE / "VideoFusion-main"
sys.path.insert(0, str(SOURCE_ROOT))

from train import train_pipeline  # noqa: E402
from basicsr.models import video_fusion_model  # noqa: E402


def patch_temporal_consistency_weight() -> None:
    """Keep YAML loss weight usable without passing it into the loss constructor."""

    original_build_loss = video_fusion_model.build_loss
    if getattr(original_build_loss, "_repro_patched", False):
        return

    def build_loss_without_temporal_weight(opt):
        if opt.get("type") == "TemporalConsistency_loss" and "weight" in opt:
            opt = dict(opt)
            opt.pop("weight")
        return original_build_loss(opt)

    build_loss_without_temporal_weight._repro_patched = True
    video_fusion_model.build_loss = build_loss_without_temporal_weight


if __name__ == "__main__":
    patch_temporal_consistency_weight()
    output_root = WORKSPACE / "reproduction/results/training"
    output_root.mkdir(parents=True, exist_ok=True)
    train_pipeline(str(output_root))

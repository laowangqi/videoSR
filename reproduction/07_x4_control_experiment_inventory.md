# ×4 低分辨率红外控制实验审计记录

审计时间：2026-06-27。项目根目录：`/home/csusai2/桌面/M3S`。

## 现有复现入口

1. 原论文模型代码：`VideoFusion-main/basicsr/archs/videofusion_Trans_arch.py`，主类 `VideoFusion_Trans`。
2. 原训练入口：官方 `VideoFusion-main/train.py`；复现 wrapper 为 `tools/repro/train_entry.py`。
3. 原推理入口：`tools/repro/run_inference.py`。
4. 原评价入口：`tools/repro/evaluate_metrics.py`。
5. 原实验配置：主要为 `options/repro/train_paper_adapted_1epoch_crop120.yml`、`options/repro/train_paper_exact_1epoch.yml`、`options/repro/test_paper_faithful.yml`。
6. 原 checkpoint/结果路径：
   - 官方权重：`VideoFusion-main/experiments/VideoFusion/net_g_latest.pth`；
   - 已完成 1 epoch adapted：`reproduction/results/training/experiments/VideoFusion_paper_adapted_1epoch_crop120_20260622/models/net_g_latest.pth`；
   - 已有推理结果：`reproduction/results/inference_normal/`、`reproduction/results/inference/`。

## 数据与 manifest

1. ×4 数据集实际路径：`reproduction/data/M3SVD_IRVSR/x4/BI/`。
2. ×4 LR IR 路径：
   - train：`reproduction/data/M3SVD_IRVSR/x4/BI/train/lr_ir/`；
   - val：`reproduction/data/M3SVD_IRVSR/x4/BI/val/lr_ir/`；
   - test：`reproduction/data/M3SVD_IRVSR/x4/BI/test/lr_ir/`。
3. `x4/BI/{split}/hr_ir` 和 `x4/BI/{split}/hr_rgb` 目录存在但当前没有序列文件；本控制实验的 HR IR/HR visible 从 `reproduction/data/M3SVD/` 读取。
4. manifest：
   - train：`reproduction/data/M3SVD_IRVSR/manifests/train.txt`；
   - val：`reproduction/data/M3SVD_IRVSR/manifests/val.txt`；
   - test：`reproduction/data/M3SVD_IRVSR/manifests/test.txt`。
5. 当前 HR 数据组织：
   - train/test 位于 `reproduction/data/M3SVD/{train,test}/{infrared_Enhance,visible_Enhance,...}`；
   - 没有 `reproduction/data/M3SVD/val`，val manifest 对应的 HR 帧从 `M3SVD/train` 读取，配置中用 `m3svd_split_map: {val: train}` 记录。

## 通道、loss 与 smoke

1. 原模型输入为 `[B,T,3,H,W]`。
2. 原模型实际读取 visible 为 RGB 三通道；新控制实验保持 HR visible RGB 三通道。
3. IR 在原复现中以三通道兼容模型；×4 LR IR 为单通道，读取后 bicubic 上采样到 HR 尺寸并复制为三通道。
4. 原 `VideoFusionModel.optimize_parameters` 已使用 `gt_ir/gt_vi` 作为 fusion/fidelity/temporal 监督源，没有把 `lq_ir` 直接当 HR IR 监督。
5. 新增数据集继续显式返回 `input_ir/input_vi/target_ir/target_vi`，并兼容 `lq_ir/lq_vi/gt_ir/gt_vi`。
6. 已有 smoke 脚本：`tools/repro/run_smoke_training.py`、`tools/repro/probe_losses.py`。
7. 本阶段新增 smoke 总入口：`tools/test_lr_ir_x4_pipeline.py`。

## 裁剪顺序

采用方式 A：先将 LR IR bicubic 上采样到同帧 HR IR 的实际尺寸，再对 `input_ir/input_vi/target_ir/target_vi` 使用同一 HR crop 和同一增强参数。不会修改或写回 LR IR 数据。


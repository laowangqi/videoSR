# ×4 低分辨率红外控制实验代码与 smoke test

## 新增/修改代码

- `tools/repro/lr_ir_x4_control_common.py`：manifest 数据集、LR IR bicubic 上采样、模型/loss/checkpoint 共享工具。
- `tools/repro/train_lr_ir_x4_control.py`：original/lr_ir_x4 训练入口，支持 resume、best/last checkpoint、日志、dry run、batch 限制。
- `tools/repro/run_lr_ir_x4_control_inference.py`：original/lr_ir_x4 推理入口，支持 `--max_sequences`、`--max_frames`、逐视频状态重置和耗时记录。
- `tools/repro/evaluate_lr_ir_x4_control.py`：单场景评价入口，复用 `tools/repro/evaluate_metrics.py` 的参考指标实现。
- `tools/compare_original_vs_lr_ir_x4.py`：原实验与 ×4 指标对比脚本。
- `tools/test_lr_ir_x4_pipeline.py`：端到端 smoke test。
- `options/repro/train_original_control.yml`、`options/repro/train_lr_ir_x4_control.yml`。
- `options/repro/test_original_control.yml`、`options/repro/test_lr_ir_x4_control.yml`。

未修改 `VideoFusion-main/basicsr/archs/videofusion_Trans_arch.py`，未增加网络模块。

## Smoke 命令

```bash
conda run -n videofusion python -u tools/test_lr_ir_x4_pipeline.py --device cuda --crop_size 32 --num_frame 3 --overfit_iters 4
```

训练入口单独 smoke：

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py --config options/repro/train_lr_ir_x4_control.yml --output_dir reproduction/results/training/lr_ir_x4_control_entry_smoke --batch_size 1 --crop_size 32 --num_frame 3 --max_train_batches 2 --max_val_batches 1 --num_workers 0 --device cuda
```

推理入口单独 smoke：

```bash
conda run -n videofusion python -u tools/repro/run_lr_ir_x4_control_inference.py --config options/repro/test_lr_ir_x4_control.yml --checkpoint reproduction/results/training/lr_ir_x4_control_entry_smoke/checkpoints/last.pth --output_dir reproduction/results/lr_ir_x4_control_inference_entry_smoke --input_mode lr_ir_x4 --split test --max_sequences 1 --max_frames 3 --window 3 --device cuda
```

## Smoke 结果

- 数据集测试通过：`input_ir/input_vi/target_ir/target_vi` 为 `[3,3,32,32]`，`float32`，范围在 `[0,1]`。
- ×4 模式确认：`input_ir` 来自 `lr_ir_bicubic_upsampled`，`target_ir` 来自 `hr_ir`，`MAE(input_ir,target_ir)=0.0016876020 > 0`。
- original 回归通过：`input_ir == target_ir`。
- forward 通过：`fusion/ir/vi` 输出均为 `[1,3,3,32,32]` 且有限。
- loss 通过：总 loss 有限，使用 `target_ir/target_vi` 计算。
- backward 通过：450 个梯度张量有限，存在非零梯度。
- checkpoint 通过：保存并严格恢复后再次 forward 有限。
- tiny overfit 通过：loss `[16.5841, 15.9390, 15.8565, 15.6613]`，出现下降。
- smoke 推理通过：original 与 lr_ir_x4 各保存 `0111_1716` 的 3 帧结果。
- smoke 评价通过：
  - `reproduction/metrics/lr_ir_x4_control_smoke/original/original_summary.json`
  - `reproduction/metrics/lr_ir_x4_control_smoke/lr_ir_x4/lr_ir_x4_summary.json`
- 对比脚本通过：
  - `reproduction/metrics/lr_ir_x4_control_smoke/compare/original_vs_lr_ir_x4.csv`
  - `reproduction/metrics/lr_ir_x4_control_smoke/compare/original_vs_lr_ir_x4.json`

本 smoke 使用随机/极短训练 checkpoint，只验证接口和数值流程，不代表正式指标。


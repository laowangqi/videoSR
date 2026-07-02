# ×4 低分辨率红外控制实验运行命令

以下命令均在 `/home/csusai2/桌面/M3S` 执行。不要把 smoke 结果当正式结果。

## 正式训练

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py \
  --config options/repro/train_lr_ir_x4_control.yml \
  --device cuda \
  --num_workers 4
```

## 从 checkpoint 恢复训练

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py \
  --config options/repro/train_lr_ir_x4_control.yml \
  --resume reproduction/results/training/lr_ir_x4_control/checkpoints/last.pth \
  --device cuda \
  --num_workers 4
```

## 正式验证

```bash
conda run -n videofusion python -u tools/repro/run_lr_ir_x4_control_inference.py \
  --config options/repro/test_lr_ir_x4_control.yml \
  --checkpoint reproduction/results/training/lr_ir_x4_control/checkpoints/best.pth \
  --output_dir reproduction/results/lr_ir_x4_control_val \
  --input_mode lr_ir_x4 \
  --split val \
  --window 7 \
  --device cuda
```

## 正式测试

```bash
conda run -n videofusion python -u tools/repro/run_lr_ir_x4_control_inference.py \
  --config options/repro/test_lr_ir_x4_control.yml \
  --checkpoint reproduction/results/training/lr_ir_x4_control/checkpoints/best.pth \
  --output_dir reproduction/results/lr_ir_x4_control \
  --input_mode lr_ir_x4 \
  --split test \
  --window 7 \
  --device cuda
```

## 计算评价指标

```bash
conda run -n videofusion python -u tools/repro/evaluate_lr_ir_x4_control.py \
  --config options/repro/test_lr_ir_x4_control.yml \
  --results_root reproduction/results/lr_ir_x4_control \
  --output_dir reproduction/metrics/lr_ir_x4_control \
  --input_mode lr_ir_x4 \
  --split test
```

## 生成 original control 测试指标

如果需要严格同脚本对比，先用 original control checkpoint 或官方/已有 checkpoint 生成 original control 结果。示例使用已有 1 epoch adapted checkpoint：

```bash
conda run -n videofusion python -u tools/repro/run_lr_ir_x4_control_inference.py \
  --config options/repro/test_original_control.yml \
  --checkpoint reproduction/results/training/experiments/VideoFusion_paper_adapted_1epoch_crop120_20260622/models/net_g_latest.pth \
  --output_dir reproduction/results/original_control \
  --input_mode original \
  --split test \
  --window 7 \
  --device cuda

conda run -n videofusion python -u tools/repro/evaluate_lr_ir_x4_control.py \
  --config options/repro/test_original_control.yml \
  --results_root reproduction/results/original_control \
  --output_dir reproduction/metrics/original_control \
  --input_mode original \
  --split test
```

## 与原实验结果对比

```bash
conda run -n videofusion python -u tools/compare_original_vs_lr_ir_x4.py \
  --original_metrics reproduction/metrics/original_control \
  --x4_metrics reproduction/metrics/lr_ir_x4_control \
  --output_dir reproduction/metrics
```

## 小规模安全测试命令

```bash
conda run -n videofusion python -u tools/test_lr_ir_x4_pipeline.py \
  --device cuda \
  --crop_size 32 \
  --num_frame 3 \
  --overfit_iters 4
```

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py \
  --config options/repro/train_lr_ir_x4_control.yml \
  --output_dir reproduction/results/training/lr_ir_x4_control_entry_smoke \
  --batch_size 1 \
  --crop_size 32 \
  --num_frame 3 \
  --max_train_batches 2 \
  --max_val_batches 1 \
  --num_workers 0 \
  --device cuda
```

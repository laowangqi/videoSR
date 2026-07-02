# VideoFusion ×4 低分辨率红外控制实验手册

本文档说明当前 workspace 中 VideoFusion 复现实验的完整流程，重点覆盖 `original` 与 `lr_ir_x4` 两种控制实验：数据集配置、参数含义、训练、恢复训练、推理、评估和结果对比。

所有命令默认在项目根目录执行：

```bash
cd /home/csusai2/桌面/M3S
```

不要把 smoke test 结果当作正式实验结果。

## 1. 实验目标

当前实验不是改模型结构，而是验证红外输入降为 ×4 低分辨率后，VideoFusion 的融合和恢复性能变化。

核心对照如下：

| 模式 | 红外输入 | 可见光输入 | 红外监督 | 可见光监督 | 用途 |
| --- | --- | --- | --- | --- | --- |
| `original` | HR `infrared_Enhance` | HR `visible_Enhance` | HR `infrared_Enhance` | HR `visible_Enhance` | 原始高清输入对照 |
| `lr_ir_x4` | ×4 LR IR bicubic 上采样后复制成 3 通道 | HR `visible_Enhance` | HR `infrared_Enhance` | HR `visible_Enhance` | 低分辨率红外控制实验 |

两种模式使用同一个模型结构：`VideoFusion_Trans`。这样可以把差异主要归因到红外输入分辨率，而不是网络结构变化。

## 2. 当前实验状态

最新的正式训练目录：

```text
reproduction/results/training/lr_ir_x4_control_20epoch_fresh
```

已有文件：

```text
checkpoints/best.pth
checkpoints/last.pth
config_snapshot.yml
config_used.yml
run_info.json
train_log.jsonl
```

当前没有 `training_summary.json`，说明 20 epoch 没有完整结束。

checkpoint 元信息：

```text
epoch: 5
global_step: 193300
best_val: 6.1047373795911595
```

日志中存在 epoch 6 的部分训练记录，但 `last.pth` 是 epoch 5 结束时保存的 checkpoint。因此恢复训练会从 epoch 6 重新开始。

## 3. 数据集结构

高清数据根目录：

```text
reproduction/data/M3SVD
```

×4 低分辨率红外数据根目录：

```text
reproduction/data/M3SVD_IRVSR/x4/BI
```

高清数据常用模态：

```text
infrared_Enhance   高清红外
visible_Enhance    高清可见光
infrared_noise     带噪红外
visible_Blur       模糊可见光
```

本控制实验主要使用：

```text
reproduction/data/M3SVD/{train,test}/infrared_Enhance
reproduction/data/M3SVD/{train,test}/visible_Enhance
reproduction/data/M3SVD_IRVSR/x4/BI/{train,val,test}/lr_ir
```

manifest 文件决定每个 split 使用哪些视频序列：

```text
reproduction/data/M3SVD_IRVSR/manifests/train.txt
reproduction/data/M3SVD_IRVSR/manifests/val.txt
reproduction/data/M3SVD_IRVSR/manifests/test.txt
```

当前数量：

```text
train: 170 个序列
val:   19 个序列
test:  30 个序列
```

注意：本地没有 `reproduction/data/M3SVD/val`，所以配置中使用：

```yaml
m3svd_split_map: {train: train, val: train, test: test}
```

含义是：验证集的 HR 红外和 HR 可见光从 `M3SVD/train` 中读取，但 LR 红外仍从 `M3SVD_IRVSR/x4/BI/val` 中读取。

## 4. 关键配置文件

训练配置：

```text
options/repro/train_lr_ir_x4_control.yml
options/repro/train_original_control.yml
```

测试配置：

```text
options/repro/test_lr_ir_x4_control.yml
options/repro/test_original_control.yml
```

核心脚本：

```text
tools/repro/lr_ir_x4_control_common.py
tools/repro/train_lr_ir_x4_control.py
tools/repro/run_lr_ir_x4_control_inference.py
tools/repro/evaluate_lr_ir_x4_control.py
tools/compare_original_vs_lr_ir_x4.py
tools/test_lr_ir_x4_pipeline.py
```

## 5. 实验配置参数

### 5.1 experiment

示例：

```yaml
experiment:
  input_mode: lr_ir_x4
  scale: 4
  seed: 3047
  m3svd_root: /home/csusai2/桌面/M3S/reproduction/data/M3SVD
  irvsr_root: /home/csusai2/桌面/M3S/reproduction/data/M3SVD_IRVSR/x4/BI
  hr_ir_modality: infrared_Enhance
  hr_vi_modality: visible_Enhance
  manifests:
    train: /home/csusai2/桌面/M3S/reproduction/data/M3SVD_IRVSR/manifests/train.txt
    val: /home/csusai2/桌面/M3S/reproduction/data/M3SVD_IRVSR/manifests/val.txt
    test: /home/csusai2/桌面/M3S/reproduction/data/M3SVD_IRVSR/manifests/test.txt
  m3svd_split_map: {train: train, val: train, test: test}
  output_dir: /home/csusai2/桌面/M3S/reproduction/results/training/lr_ir_x4_control
```

参数含义：

| 参数 | 含义 |
| --- | --- |
| `input_mode` | 输入模式，取 `original` 或 `lr_ir_x4` |
| `scale` | 低分辨率倍率，本实验为 4 |
| `seed` | 随机种子 |
| `m3svd_root` | HR M3SVD 数据根目录 |
| `irvsr_root` | ×4 LR IR 数据根目录 |
| `hr_ir_modality` | HR 红外监督模态 |
| `hr_vi_modality` | HR 可见光监督模态 |
| `manifests` | train/val/test 序列列表 |
| `m3svd_split_map` | manifest split 到 HR 数据 split 的映射 |
| `output_dir` | 训练输出目录 |

### 5.2 network_g

示例：

```yaml
network_g:
  type: VideoFusion_Trans
  in_channels: 3
  out_channels: 3
  num_features: 32
  num_blocks: [2, 2, 4]
  num_decoder_blocks: 2
  num_heads: [2, 4, 8]
  ffn_expansion_factor: 1
  bias: false
  LayerNorm_type: WithBias
  embed_dim: 32
  groups: [4, 8, 16]
```

这些参数定义模型结构。做红外低分辨率控制实验时，通常不要修改它们，否则会混入模型结构变量。

| 参数 | 含义 |
| --- | --- |
| `type` | 网络类名 |
| `in_channels` | 输入通道数，当前模型期望 3 通道 |
| `out_channels` | 输出通道数 |
| `num_features` / `embed_dim` | 基础特征维度 |
| `num_blocks` | 多尺度模块数量 |
| `num_decoder_blocks` | 解码器模块数量 |
| `num_heads` | 注意力头数 |
| `ffn_expansion_factor` | FFN 扩展倍率 |
| `bias` | 是否使用 bias |
| `LayerNorm_type` | LayerNorm 类型 |
| `groups` | 分组相关参数 |

### 5.3 train

示例：

```yaml
train:
  total_epoch: 20
  batch_size: 3
  num_frame: 7
  crop_size: 120
  use_flip: true
  use_rot: true
  shuffle: true
  num_workers: 4
  grad_clip: 0.01
  print_freq: 100
  save_checkpoint_freq: 773200
```

参数含义：

| 参数 | 含义 |
| --- | --- |
| `total_epoch` | 总训练轮数 |
| `batch_size` | 每个 batch 的视频窗口数 |
| `num_frame` | 每个样本连续帧数，当前为 7 |
| `crop_size` | 训练裁剪尺寸，当前为 120 x 120 |
| `use_flip` | 是否随机水平翻转 |
| `use_rot` | 是否随机垂直翻转和转置 |
| `shuffle` | 是否打乱训练窗口 |
| `num_workers` | DataLoader worker 数 |
| `grad_clip` | 梯度裁剪阈值 |
| `print_freq` | 训练日志打印间隔 |
| `save_checkpoint_freq` | step 级 checkpoint 保存间隔 |

当前完整训练集窗口数：

```text
train_windows: 115979
val_windows: 13157
```

在 `batch_size=3` 时，每个 epoch 大约：

```text
115979 / 3 = 38660 steps
```

20 epoch 总 step 约为：

```text
38660 * 20 = 773200 steps
```

### 5.4 optimizer

示例：

```yaml
optimizer:
  type: AdamW
  lr: 1.0e-4
  weight_decay: 1.0e-5
  betas: [0.9, 0.999]
```

| 参数 | 含义 |
| --- | --- |
| `type` | 优化器类型，当前只支持 AdamW |
| `lr` | 初始学习率 |
| `weight_decay` | 权重衰减 |
| `betas` | AdamW 动量参数 |

### 5.5 scheduler

示例：

```yaml
scheduler:
  type: CosineAnnealingRestartLR
  periods: [773200]
  restart_weights: [1]
  eta_min: 1.0e-5
```

当前脚本会用 PyTorch `CosineAnnealingLR` 执行余弦退火。

| 参数 | 含义 |
| --- | --- |
| `periods` | 学习率周期步数 |
| `eta_min` | 最低学习率 |
| `restart_weights` | 保留在配置中，但当前控制脚本不实际使用 restart |

### 5.6 losses

示例：

```yaml
losses:
  fusion: Fusion_loss
  fidelity: Fidelity_loss
  temporal: TemporalConsistency_loss
  temporal_consistency_weight: 100
```

训练总 loss：

```text
loss_fusion
+ ir_loss_fid
+ vi_loss_fid
+ l_cons_ir
+ l_cons_vi
+ l_cons_fusion
```

其中时序一致性项会乘以 `temporal_consistency_weight`。

训练日志常见字段：

| 字段 | 含义 |
| --- | --- |
| `loss_fusion` | 融合图损失 |
| `ir_loss_fid` | 红外恢复分支 fidelity loss |
| `vi_loss_fid` | 可见光恢复分支 fidelity loss |
| `l_cons_ir` | 红外恢复时序一致性 |
| `l_cons_vi` | 可见光恢复时序一致性 |
| `l_cons_fusion` | 融合图时序一致性 |
| `total_loss` | 总损失 |
| `grad_norm_before_clip` | 梯度裁剪前范数 |
| `lr` | 当前学习率 |

## 6. 数据读取逻辑

核心实现位于：

```text
tools/repro/lr_ir_x4_control_common.py
```

训练样本返回：

```text
input_ir
input_vi
target_ir
target_vi
lq_ir
lq_vi
gt_ir
gt_vi
sequence
frame_names
```

张量形状：

```text
[T, C, H, W]
```

DataLoader 组合后进入模型：

```text
[B, T, C, H, W]
```

`lr_ir_x4` 模式下：

1. 读取 LR IR 灰度图。
2. 用 bicubic resize 到 HR 红外尺寸。
3. 归一化到 `[0, 1]`。
4. 复制为 3 通道。
5. 与 HR visible、HR IR、HR visible 使用同一个 crop 和同一个增强参数。

这样保证输入和监督严格空间对齐。

## 7. 训练前检查

每次修改配置后，先 dry run：

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py \
  --config options/repro/train_lr_ir_x4_control.yml \
  --dry_run \
  --device cuda
```

检查输出中的：

```text
train_windows
val_windows
m3svd_root
irvsr_root
device
gpu_name
```

如果路径错误、manifest 为空、帧名不匹配，dry run 会提前报错。

## 8. Smoke Test

正式训练前先跑端到端 smoke：

```bash
conda run -n videofusion python -u tools/test_lr_ir_x4_pipeline.py \
  --device cuda \
  --crop_size 32 \
  --num_frame 3 \
  --overfit_iters 4
```

该命令验证：

```text
数据能读取
LR IR 能上采样
original 模式中 input_ir == target_ir
模型 forward 正常
loss 有限
梯度有限
checkpoint 保存和恢复正常
短训练 loss 能下降
推理和评价入口能跑通
```

smoke 结果只验证流程，不代表正式指标。

## 9. 正式训练

推荐显式指定输出目录，避免覆盖旧结果：

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py \
  --config options/repro/train_lr_ir_x4_control.yml \
  --output_dir reproduction/results/training/lr_ir_x4_control_20epoch_fresh \
  --device cuda \
  --num_workers 4
```

训练输出：

```text
config_snapshot.yml
config_used.yml
run_info.json
train_log.jsonl
checkpoints/best.pth
checkpoints/last.pth
training_summary.json
```

其中：

| 文件 | 含义 |
| --- | --- |
| `config_snapshot.yml` | 原始配置文本快照 |
| `config_used.yml` | 使用的配置副本 |
| `run_info.json` | 运行信息 |
| `train_log.jsonl` | 逐 batch/epoch 日志 |
| `best.pth` | 当前验证 loss 最好的 checkpoint |
| `last.pth` | 最近一个 epoch 结束 checkpoint |
| `training_summary.json` | 完整训练结束摘要 |

## 10. 恢复训练

当前未完成训练从 epoch 5 的 `last.pth` 恢复：

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py \
  --config options/repro/train_lr_ir_x4_control.yml \
  --output_dir reproduction/results/training/lr_ir_x4_control_20epoch_fresh \
  --resume reproduction/results/training/lr_ir_x4_control_20epoch_fresh/checkpoints/last.pth \
  --device cuda \
  --num_workers 4
```

恢复逻辑：

```text
start_epoch = checkpoint_epoch + 1
global_step = checkpoint_global_step
best_val = checkpoint_best_val
```

当前 checkpoint：

```text
checkpoint_epoch = 5
global_step = 193300
```

所以会从 epoch 6 重新开始。

## 11. 推理

测试配置：

```text
options/repro/test_lr_ir_x4_control.yml
```

正式 test 推理：

```bash
conda run -n videofusion python -u tools/repro/run_lr_ir_x4_control_inference.py \
  --config options/repro/test_lr_ir_x4_control.yml \
  --checkpoint reproduction/results/training/lr_ir_x4_control_20epoch_fresh/checkpoints/best.pth \
  --output_dir reproduction/results/lr_ir_x4_control_20epoch_fresh \
  --input_mode lr_ir_x4 \
  --split test \
  --window 7 \
  --device cuda
```

参数含义：

| 参数 | 含义 |
| --- | --- |
| `--config` | 推理配置 |
| `--checkpoint` | 加载的权重，通常用 `best.pth` |
| `--output_dir` | 推理输出目录 |
| `--input_mode` | `original` 或 `lr_ir_x4` |
| `--split` | `train`、`val` 或 `test` |
| `--window` | 每次送入模型的连续帧数 |
| `--max_sequences` | 只跑前 N 个视频，用于调试 |
| `--max_frames` | 每个视频只跑前 N 帧，用于调试 |
| `--device` | `cuda` 或 `cpu` |

输出结构：

```text
reproduction/results/lr_ir_x4_control_20epoch_fresh/
  inference_config.json
  inference_report.json
  <sequence>/
    fusion/
    ir_restored/
    vi_restored/
```

评价指标默认使用 `fusion/` 下的融合图。

## 12. 评估

正式 test 评估：

```bash
conda run -n videofusion python -u tools/repro/evaluate_lr_ir_x4_control.py \
  --config options/repro/test_lr_ir_x4_control.yml \
  --results_root reproduction/results/lr_ir_x4_control_20epoch_fresh \
  --output_dir reproduction/metrics/lr_ir_x4_control_20epoch_fresh \
  --input_mode lr_ir_x4 \
  --split test
```

输出文件：

```text
lr_ir_x4_per_frame.csv
lr_ir_x4_per_video.csv
lr_ir_x4_summary.json
metric_implementation.json
```

指标含义：

| 指标 | 含义 |
| --- | --- |
| `EN` | 熵，信息量 |
| `MI` | fused 与 IR/VI 的互信息之和 |
| `SD` | 标准差，反映对比度 |
| `SSIM` | fused 与 IR/VI 的结构相似度均值 |
| `VIF` | 视觉信息保真度 |
| `flowD_ref_farneback` | 基于 Farneback 光流的时序差异参考实现 |

注意：`flowD_ref_farneback` 是本地参考实现，不一定等于论文作者的官方 `flowD`。因此它适合用于本实验内部对比，不应直接宣称为论文表格的完全复现。

## 13. Original 对照实验

推理：

```bash
conda run -n videofusion python -u tools/repro/run_lr_ir_x4_control_inference.py \
  --config options/repro/test_original_control.yml \
  --checkpoint reproduction/results/training/experiments/VideoFusion_paper_adapted_1epoch_crop120_20260622/models/net_g_latest.pth \
  --output_dir reproduction/results/original_control \
  --input_mode original \
  --split test \
  --window 7 \
  --device cuda
```

评估：

```bash
conda run -n videofusion python -u tools/repro/evaluate_lr_ir_x4_control.py \
  --config options/repro/test_original_control.yml \
  --results_root reproduction/results/original_control \
  --output_dir reproduction/metrics/original_control \
  --input_mode original \
  --split test
```

如果要严格比较，最好使用同一训练策略得到的 `original` checkpoint，而不是混用不同训练轮数或不同训练设置的 checkpoint。

## 14. 指标对比

对比 `original` 和 `lr_ir_x4`：

```bash
conda run -n videofusion python -u tools/compare_original_vs_lr_ir_x4.py \
  --original_metrics reproduction/metrics/original_control \
  --x4_metrics reproduction/metrics/lr_ir_x4_control_20epoch_fresh \
  --output_dir reproduction/metrics
```

输出：

```text
original_vs_lr_ir_x4.csv
original_vs_lr_ir_x4.json
original_vs_lr_ir_x4_per_video.csv
```

阅读结果时优先看：

```text
每个指标 original 与 lr_ir_x4 的差值
每个视频上的变化是否一致
是否存在个别视频异常拖累平均值
```

## 15. 自己做新实验的推荐流程

每次新实验按这个顺序：

1. 复制或新建配置文件。
2. 修改 `experiment.output_dir` 或命令行 `--output_dir`。
3. 明确 `input_mode` 是 `original` 还是 `lr_ir_x4`。
4. 运行 dry run 检查路径和窗口数。
5. 运行 smoke test 或小批量训练。
6. 正式训练。
7. 用 `best.pth` 跑 test 推理。
8. 计算 metrics。
9. 与对照组比较。
10. 记录配置、checkpoint、推理结果目录和指标目录。

推荐新实验命名：

```text
reproduction/results/training/<experiment_name>
reproduction/results/<experiment_name>
reproduction/metrics/<experiment_name>
```

例如：

```text
lr_ir_x4_control_20epoch_fresh
lr_ir_x4_control_crop160
lr_ir_x4_control_window25_test
original_control_20epoch
```

## 16. 常见错误

| 问题 | 后果 | 建议 |
| --- | --- | --- |
| 覆盖旧 `output_dir` | 旧 checkpoint 和日志混杂 | 每次实验使用新目录 |
| 把 smoke 指标当正式指标 | 结论无效 | smoke 只验证流程 |
| 混用 `original` config 和 `lr_ir_x4` checkpoint | 结果解释混乱 | config、checkpoint、input_mode 保持一致 |
| 忘记 `val -> train` 映射 | HR 验证数据找不到 | 保留 `m3svd_split_map` |
| 只看训练 loss | 可能过拟合或验证不佳 | 同时看 `best_val` 和 test metrics |
| 用不完整训练 checkpoint 做结论 | 指标偏低或不稳定 | 记录 checkpoint epoch |
| 直接对齐论文 flowD | 可能口径不一致 | 标注本地参考实现 |

## 17. 快速命令清单

Dry run：

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py \
  --config options/repro/train_lr_ir_x4_control.yml \
  --dry_run \
  --device cuda
```

Smoke test：

```bash
conda run -n videofusion python -u tools/test_lr_ir_x4_pipeline.py \
  --device cuda \
  --crop_size 32 \
  --num_frame 3 \
  --overfit_iters 4
```

恢复当前训练：

```bash
conda run -n videofusion python -u tools/repro/train_lr_ir_x4_control.py \
  --config options/repro/train_lr_ir_x4_control.yml \
  --output_dir reproduction/results/training/lr_ir_x4_control_20epoch_fresh \
  --resume reproduction/results/training/lr_ir_x4_control_20epoch_fresh/checkpoints/last.pth \
  --device cuda \
  --num_workers 4
```

推理：

```bash
conda run -n videofusion python -u tools/repro/run_lr_ir_x4_control_inference.py \
  --config options/repro/test_lr_ir_x4_control.yml \
  --checkpoint reproduction/results/training/lr_ir_x4_control_20epoch_fresh/checkpoints/best.pth \
  --output_dir reproduction/results/lr_ir_x4_control_20epoch_fresh \
  --input_mode lr_ir_x4 \
  --split test \
  --window 7 \
  --device cuda
```

评估：

```bash
conda run -n videofusion python -u tools/repro/evaluate_lr_ir_x4_control.py \
  --config options/repro/test_lr_ir_x4_control.yml \
  --results_root reproduction/results/lr_ir_x4_control_20epoch_fresh \
  --output_dir reproduction/metrics/lr_ir_x4_control_20epoch_fresh \
  --input_mode lr_ir_x4 \
  --split test
```

对比：

```bash
conda run -n videofusion python -u tools/compare_original_vs_lr_ir_x4.py \
  --original_metrics reproduction/metrics/original_control \
  --x4_metrics reproduction/metrics/lr_ir_x4_control_20epoch_fresh \
  --output_dir reproduction/metrics
```

## 18. 判断一次实验是否可用于报告

至少需要满足：

```text
1. 训练配置明确保存
2. checkpoint epoch 明确
3. 推理 split 明确
4. input_mode 明确
5. metrics 目录完整
6. metric_implementation.json 存在
7. 对照实验口径一致
8. 没有把 smoke 或半程训练结果包装成最终结论
```

一句话总结：

```text
配置决定数据和模型，checkpoint 决定权重，推理结果决定评估对象，metrics 目录决定最后能比较什么。
```

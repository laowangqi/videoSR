# VideoFusion 训练验证与资源评估

## 冒烟训练

使用 `options/repro/train_smoke.yml`，数据为 `reproduction/data/smoke/` 下指向序列 `1204_1128` 的四路符号链接，没有复制完整数据集。

- GPU：1× RTX 4090（`cuda:0`）
- 输入：batch 1、`T=3`、crop 32×32
- iteration：2
- 两步三路输出均为 `[1,3,3,32,32]`，所有 loss 和梯度有限。
- 两步 optimizer 均实际更新参数。
- iteration 1 保存模型和 training state 后，重建模型/optimizer/scheduler 并严格恢复；iteration 2 从恢复状态继续成功。
- iteration 2 后样例验证推理成功，三路图片保存成功。
- 峰值分配显存：748,662,272 bytes。

输出与证据：

- `reproduction/metrics/smoke_training.json`
- `reproduction/results/training/smoke/checkpoint_iter_1.pth`
- `reproduction/results/training/smoke/checkpoint_iter_2.pth`
- `reproduction/results/training/smoke/training_state_iter_1.pth`
- `reproduction/results/training/smoke/training_state_iter_2.pth`
- `reproduction/results/training/smoke/validation/`

## 论文规格单步实测

使用 `options/repro/train_paper_faithful.yml` 的网络和损失行为，实测 batch 3、`T=7`、crop 128×128：

- 完整 forward + loss + backward + optimizer step：2.718 秒。
- 峰值分配显存：24,105,509,376 bytes（约 22.45 GiB）。
- 450 个梯度张量全部有限；checkpoint 严格重载成功。
- 证据：`reproduction/metrics/paper_training_step_probe.json`。

## 官方训练循环 1 epoch 验证

按继续复现要求，对耗时训练任务执行降参验证，没有启动 20 epochs 长训练。新增 `options/repro/train_paper_faithful_1epoch.yml`，使用 paper-faithful 网络、`T=7`、`TemporalConsistency_loss weight=100`、AdamW 和 `eta_min=1e-5`，但把数据缩为 `reproduction/data/smoke_epoch10/` 中同一训练序列前 10 帧的符号链接视图，batch 1、crop 64×64、1 epoch。

运行命令：

```bash
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/train_entry.py -opt options/repro/train_paper_faithful_1epoch.yml --launcher none
```

结果：

- 官方 `train_pipeline()` 完整执行 1 epoch，共 10 iterations。
- `VideoFusionDataset` 训练集长度 10；`VideoFusionTestDataset` 验证集被切成 2 个 `T=7` clips。
- 10 个 iteration 的 fusion/fidelity/temporal loss 均正常记录，无 NaN/Inf 报错。
- iteration 10 保存 checkpoint 和 training state，训练结束后保存 latest 模型。
- validation 在 iteration 10 和训练结束后各执行一次，三路 `Fusion/IR/VI` 图像均已写出。
- 日志记录训练耗时 `0:00:12`。

证据：

- 日志：`reproduction/results/training/experiments/VideoFusion_paper_faithful_1epoch/train_VideoFusion_paper_faithful_1epoch_20260622_101121.log`
- 模型：`reproduction/results/training/experiments/VideoFusion_paper_faithful_1epoch/models/net_g_10.pth`
- latest：`reproduction/results/training/experiments/VideoFusion_paper_faithful_1epoch/models/net_g_latest.pth`
- state：`reproduction/results/training/experiments/VideoFusion_paper_faithful_1epoch/training_states/10.state`
- TensorBoard：`reproduction/results/training/tb_logger/VideoFusion_paper_faithful_1epoch/20260622-101121/`
- 验证图像：`reproduction/results/training/experiments/VideoFusion_paper_faithful_1epoch/visualization/`
- dataloader 探针：`reproduction/metrics/dataloader_probe_smoke_epoch10.json`

为保持原始源码不变，`tools/repro/train_entry.py` 增加了一个窄范围 wrapper 补丁：构建 `TemporalConsistency_loss` 时从传给 loss constructor 的配置中移除 `weight`，但保留 `VideoFusionModel.weight_consist=100` 的后续乘法行为。否则官方 `build_loss()` 会把 `weight` 传给不接收参数的 `TemporalConsistency_loss.__init__()` 并直接失败。

## 完整训练时间估计

论文忠实无泄漏训练视图约 130,270 帧样本。两卡 DDP、每卡 batch 3 时，每 epoch 约 21,712 iteration，20 epochs 约 434,240 iteration。按单步 2.718 秒粗估纯计算约 327.8 小时，即 13.7 天；验证、checkpoint 和 I/O 会进一步延长。

单卡 batch 3 约需 27 天。单卡峰值显存已接近 4090 上限，GPU 1 还承担桌面显存，双卡每卡 batch 3 的余量很小。

## 论文忠实训练状态

尚未启动 20 epochs 长训练。原因不是流程失败，而是已测资源成本约两周。当前证据支持“目标配置已建立且单步可训练、断点流程可用、官方训练循环可在降参 1 epoch 下完整跑通”，不支持声称完整训练完成，也不达到 R4。

目前完整推理已结束，GPU 占用不再是启动长训练的直接阻塞；但估算约 13.7 天的双卡任务仍属于昂贵操作，未在本次继续阶段自动启动。

配置哈希：

- paper-faithful train：`7b2216c6c0f43cc2896049c40e314a76c774f82142f808e84b50d04f7bee09cf`；
- code-faithful train：`284562b58443684b8a6b4bd6c9513774d0524701f273a0ca07a8e0915db44da5`；
- 环境冻结文件：`84c6be5eb027ca4aee471d8a09915b2efb1a07b3c7fa034798eab96e84e287f3`；
- 数据审计 JSON：`f16b4120e25874e04c0985a499caaf5e7bc041e8cdcc0fd70021c6641cc34b49`。

## 源码忠实训练状态

`options/repro/train_code_faithful.yml` 已建立但未执行 10 epochs 对照实验。该配置保留官方 `T=6`、val `T=10`、10 epochs、`eta_min=1e-6` 及额外损失行为。

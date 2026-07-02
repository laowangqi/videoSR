# VideoFusion 复现最终报告

报告日期：2026-06-22  
工作区：`/home/csusai2/桌面/M3S`

## 1. 执行结论

已达到 **R3（预训练推理复现）**，并完成降参官方训练循环验证：本地资源、环境、数据、模型前反向、checkpoint 恢复、冒烟训练、官方 `train_pipeline()` 1 epoch 验证，以及官方预训练权重在完整本地 test split 上的 degraded/normal 推理均已完成。

本次是部分复现，不是论文数值严格复现：20 epochs 完整训练未运行，只按用户要求做了降参 1 epoch 训练验证；本地 190/30 split 与论文 200/20 split 不同，且工作区中缺少作者 EN/MI/SD/SSIM/VIF/flowD 指标实现。因此不达 R4、R5 或 R6。

## 2. 本地资源

| 资源 | 实际路径/标识 |
|---|---|
| 论文 | `Tang_VideoFusion-A Spatio-Temporal Collaborative Network for Multi-modal Video Fusion-CVPR2026.PDF` |
| 源码 | `VideoFusion-main/` |
| 完整图像训练集 | `reproduction/data/M3SVD/train/` |
| 无 test 重叠训练视图 | `reproduction/data/M3SVD/train_no_test_overlap/` |
| 完整图像测试集 | `reproduction/data/M3SVD/test/` |
| M3SVD-Video | `reproduction/data/M3SVD-Video/` |
| 预训练权重 | `VideoFusion-main/experiments/VideoFusion/net_g_latest.pth` |
| checkpoint SHA-256 | `56f72001da123f2fcd69295dfcac03086c2fc3593b8a5dc4ddb847928de09db7` |

工作区没有有效 Git 元数据，源码只能由本地 ZIP SHA-256 和文件快照标识，无法声称对应某个 commit。

## 3. 环境

- Conda 环境名严格为 `videofusion`，Python 3.9.25。
- PyTorch 2.5.1 + CUDA 11.8，2×RTX 4090；本地 `basicsr` 实际导入路径已验证。
- `pip check` 无破损依赖，Conda/pip/系统信息已冻结在 `reproduction/environment/`。
- 未盲目安装原始 `requirements.txt`；使用已审计的 `requirements.repro.txt`，避免外部 BasicSR 遮蔽本地实现。

## 4. 数据完整性

- M3SVD 原始 train/test 每路共 153,797 帧，与论文数量一致。
- train 190 个视频/131,526 帧，test 30 个视频/22,271 帧；四路模态文件名、帧数、尺寸、dtype 和解码完整性全部通过。
- 本地红外 PNG 为三通道逐像素复制，与源码的 3 通道输入兼容，但与论文的单通道张量描述不同。
- 发现 train/test 共有 clean 场景 `0112_1705`；paper-faithful 训练视图显式排除该序列，剩余 189 个训练视频。
- 不能从本地 190/30 分割唯一还原论文 200/20 分割。

## 5. 论文与源码对齐

Conv3D、CmDRM、CMGF、BiCAM、Transformer enhancement、modality unmixing 和三分支解码均已映射到实际类和 `forward()` 数据流，详见 `03_paper_code_alignment.md`。

最重要的实现差异是训练目标不能仅靠 YAML 严格对齐论文：源码额外加入 SSIM 和 intensity-consistency loss，`weight_fus`/`weight_fid` 被读取但求和时没有使用，而原 YAML 的 temporal-consistency 缺省权重 10 与论文 100 不同。其他差异见 `07_discrepancies.md`。

## 6. 功能、训练与推理证据

- 合成与真实数据前向、所有损失、反向传播、optimizer step、checkpoint strict reload 全部通过；参数量 6,750,742。
- 两步冒烟训练完成，包含 iteration 1 保存/恢复、iteration 2 继训和样例验证。
- paper-faithful 规格 batch=3、T=7、128×128 的单步前反向完成，用时 2.718 s，峰值分配显存 24.11 GB。
- 官方 `train_pipeline()` 降参验证完成：`options/repro/train_paper_faithful_1epoch.yml`，T=7、batch=1、64×64、1 epoch/10 iterations，保存 `net_g_10.pth`、`net_g_latest.pth` 和 `10.state`，并完成两次验证图像输出。
- 预训练 checkpoint 含 `params`，464 个 state tensor，strict load 的 missing/unexpected keys 均为 0。
- degraded 和 normal 完整推理均为 30 视频、22,271 输入帧和 22,271 输出帧。独立输出审计覆盖 60 条记录，失败 0。

## 7. 配置模式

- `*_code_faithful.yml`：保留官方当前行为，仅调整本地路径、输出位置和平台兼容项。
- `*_paper_faithful.yml`：将可表达设置对齐到论文，包括 train T=7、test T=25、20 epochs、`eta_min=1e-5`、temporal weight=100，并使用无已知 test 重叠的训练视图。
- paper-faithful 仅表示“论文超参数忠实+官方实现兼容”，不代表 Eq. (13) 损失的严格等价实现。

## 8. 参考指标与时序检查

| 场景 | EN | MI | SD | SSIM | VIF | flowD_ref_farneback |
|---|---:|---:|---:|---:|---:|---:|
| degraded | 7.0834 | 2.9614 | 49.4626 | 0.4497 | 0.1732 | 0.5281 |
| normal | 7.1556 | 3.9596 | 52.8049 | 0.6232 | 0.2944 | 0.1562 |

这些是明确标注的非作者参考实现，不得与论文表格做严格数值结论。逐帧、逐视频、汇总和论文差值已分层保存在 `reproduction/metrics/`。

时序曲线覆盖 60 个“场景×视频”。图片按用户要求指定抽查 6 个视频，人工复核 degraded/normal 各一组，未见空帧、明显颜色翻转或帧索引错位。

## 9. 效率

- 参数量 6.750742 M，与论文 6.743 M 差约 0.115%。
- `[1,7,3,128,128]`×2 输入上 THOP 为 99.971 G MACs，若按 2 FLOPs/MAC 为 199.943 G FLOPs；论文 267.78 G 的形状和口径不明，不做严格对比。
- T=25、480×640 单窗实测 2.311 s，峰值分配显存 17.86 GB；与论文 0.067 s 的环境/输入/计时口径未对齐。

## 10. 未完成项与继续命令

未完成：

1. paper-faithful 20 epochs 完整训练，估算 2×RTX 4090 约 13.7 天；本轮已按要求用降参 1 epoch 验证官方训练循环；
2. 作者原始指标实现和论文 200/20 split 的严格数值评估；
3. w/o BiCAM/CmDRM/CMGF 及损失消融。

当用户明确接受约两周双卡占用后，完整训练的现有入口为：

```bash
/home/csusai2/miniconda3/envs/videofusion/bin/torchrun --nproc_per_node=2 \
  tools/repro/train_entry.py -opt options/repro/train_paper_faithful.yml --launcher pytorch
```

输出将被 wrapper 限定在 `reproduction/results/training/`，不覆盖官方源码内的 checkpoint。

## 11. 主要交付物

- 阶段报告：`reproduction/00_inventory.md` 至 `reproduction/09_final_report.md`；
- 完整命令台账：`reproduction/commands.sh`；
- 复现脚本：`tools/repro/`；
- 四套主配置、冒烟配置和 1-epoch 官方训练验证配置：`options/repro/`；
- 训练/推理/时序产物：`reproduction/results/`；
- 审计、profile、逐帧/逐视频/汇总指标：`reproduction/metrics/`。

结论：**功能管线、降参官方训练循环和完整预训练推理已复现；20 epochs 完整训练与论文可比数值未复现。**

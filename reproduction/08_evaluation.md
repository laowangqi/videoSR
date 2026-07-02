# VideoFusion 指标评估报告

## 作者指标实现定位结果

已递归搜索官方源码、工作区脚本、配置和报告，搜索项包括 `EN`、`MI`、`SD`、`SSIM`、`VIF`、`flowD` 及其全称。

- 官方源码仅包含 BasicSR 的通用 `calculate_ssim`/PSNR 实现：`VideoFusion-main/basicsr/metrics/psnr_ssim.py`。
- 未发现论文作者用于 Table 2/3 的 EN、MI、SD、VIF、flowD 评测脚本、颜色空间约定或汇总代码。
- checkpoint 中只包含模型 `params`，不包含评估实现。
- 尝试联网定位 TemCoCo `flowD` 官方实现时返回原始错误 `Fatal error: http 403 Forbidden`；中文分析：当前搜索服务被上游访问控制拒绝，不能据此取得作者实现。没有重新下载论文、源码、数据或权重。

因此，本地数值使用 `tools/repro/evaluate_metrics.py` 的参考实现，所有 CSV 都明确把 flowD 列命名为 `flowD_ref_farneback`。这些结果不得冒充作者严格指标。

## 参考实现定义

| 指标 | 实现文件 | 输入颜色空间/范围 | 归一化与边界 | 粒度与汇总 | 严格可比 |
|---|---|---|---|---|---|
| EN | `tools/repro/evaluate_metrics.py` | fusion 8-bit grayscale `[0,255]` | 256-bin 直方图，log2 | 逐帧；逐视频均值；视频等权总均值 | 否 |
| MI | 同上 | fusion/IR/VI grayscale `[0,255]` | 两个 256×256 联合直方图；`MI(F,IR)+MI(F,VI)` | 同上 | 否 |
| SD | 同上 | fusion grayscale `[0,255]` | population std，`ddof=0` | 同上 | 否 |
| SSIM | scikit-image 0.24.0，经本脚本调用 | grayscale `[0,255]` | `data_range=255`；默认窗口边界 | `mean(SSIM(F,IR),SSIM(F,VI))`，再逐视频/视频等权 | 否 |
| VIF | 本脚本多尺度 VIF-P 参考实现 | grayscale `[0,255]` float32 | 4 尺度 Gaussian filtering，noise variance 2 | `mean(VIF(IR,F),VIF(VI,F))` | 否 |
| flowD | 本脚本 Farneback 参考实现 | 相邻 grayscale uint8 | fusion flow 到 IR/VI flow 的平均 endpoint discrepancy；每视频首帧跳过 | 逐帧间隔、逐视频、视频等权 | 否，且不能与论文 flowD 混用 |

## 场景划分

- degraded：推理输入和指标源图像使用 `infrared_noise + visible_Blur`。
- normal：推理输入和指标源图像使用 `infrared_Enhance + visible_Enhance`。
- 两种场景分别推理、分别记录，不混合汇总。

## 论文数值

| 场景 | EN | MI | SD | SSIM | VIF | flowD |
|---|---:|---:|---:|---:|---:|---:|
| degraded（Table 2 M3SVD） | 7.167 | 4.008 | 52.465 | 0.632 | 0.526 | 3.294 |
| normal（Table 3 M3SVD） | 7.199 | 4.191 | 53.375 | 0.646 | 0.605 | 3.494 |

## 完整参考评估结果

两个场景均已完成 30 个视频、22,271 帧的参考评估。最终按“先逐帧、再每视频均值、最后视频等权”汇总：

| 场景 | EN | MI | SD | SSIM | VIF | flowD_ref_farneback |
|---|---:|---:|---:|---:|---:|---:|
| degraded | 7.0834 | 2.9614 | 49.4626 | 0.4497 | 0.1732 | 0.5281 |
| normal | 7.1556 | 3.9596 | 52.8049 | 0.6232 | 0.2944 | 0.1562 |

合并后的标准产物位于：

- `reproduction/metrics/per_frame.csv`：44,542 行；
- `reproduction/metrics/per_video.csv`：60 行；
- `reproduction/metrics/summary.csv`：2 行；
- `reproduction/metrics/paper_comparison.csv`：12 行；
- `reproduction/metrics/metric_implementation.json`。

所有 `paper_comparison.csv` 记录的严格可比性均为“否”。不能根据差值宣称论文数值复现，主要原因为：作者指标实现缺失；本地 30-video split 不是论文 20-video split；`flowD_ref_farneback` 不是论文 flowD。

## 时序检查与图片抽查

- 60 个“场景×视频”均生成了帧间差分曲线、中心列强度曲线和 SSIM 时序曲线。
- degraded 和 normal 各生成 1 个 IR/VI/Fusion flicker 对比视频。
- 按用户要求仅指定抽查 6 个视频：每场景取序列列表首/中/尾位置，每个视频再取首/中/尾帧。清单见 `reproduction/metrics/temporal_montage_audit.json`。
- 人工查看 `0115_1831` 的 degraded/normal 拼图：degraded IR 的条纹退化可见，normal IR 无该条纹；融合图保留可见光颜色和红外显著目标，未见空帧、明显 RGB/BGR 翻转或首中尾帧错位。这是定性抽查，不替代客观指标。

## 效率参考

- PyTorch 参数量：6,750,742；论文报告约 6.743 M，差异约 0.115%。
- THOP 在两路 `[1,7,3,128,128]` 输入上计得 99.971 G MACs；按 2 FLOPs/MAC 为 199.943 G FLOPs。论文 267.78 G 的输入形状和计数口径不明，不做严格对比。
- `T=25`、480×640 的单窗短测为 2.311 s，峰值分配显存 17.86 GB。该数据与论文 0.067 s 的硬件、窗口和计时口径未对齐，不可直接比较。

因严格指标与 split 不匹配，当前不达 R5。
